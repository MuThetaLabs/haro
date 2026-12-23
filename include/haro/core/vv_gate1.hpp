#pragma once
// Phase 3 R3 Gate 1: True Async PCIe (pinned H2D + 64 MiB D2H on cudaStreamNonBlocking)
// overlapped with real Haro Qwen4-35B-A3B CUDA-Graph + MTP decode.
// Zero overhead when HARO_VV_GATE1_H2D_MIB is unset.

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace haro::vv_gate1 {

struct Gate1Pumper {
    bool active = false;
    bool dual_stream = false;
    int async_engines = 0;
    int64_t h2d_mib = 0;
    int64_t d2h_mib = 64;
    size_t chunk_bytes = 0;
    size_t h2d_bytes = 0;
    size_t d2h_bytes = 0;

    void* h_h2d = nullptr;
    void* h_d2h = nullptr;
    void* d_h2d = nullptr;
    void* d_d2h = nullptr;
    cudaStream_t s_h2d = nullptr;
    cudaStream_t s_d2h = nullptr;

    std::atomic<bool> stop_flag{false};
    std::atomic<bool> started_flag{false};
    std::thread thr;

    int cycles = 0;
    double sum_h2d_ms = 0.0;
    double sum_d2h_ms = 0.0;
    double sum_total_ms = 0.0;
    double min_total_ms = 1e9;
    double max_total_ms = 0.0;

    void start(int64_t max_new_tokens) {
        const char* eh = std::getenv("HARO_VV_GATE1_H2D_MIB");
        if (!eh || eh[0] == '\0') return;
        h2d_mib = std::atoll(eh);
        if (h2d_mib <= 0 || max_new_tokens < 64) return;
        if (const char* ed = std::getenv("HARO_VV_GATE1_D2H_MIB"); ed && ed[0] != '\0')
            d2h_mib = std::max<int64_t>(0, std::atoll(ed));
        if (const char* edu = std::getenv("HARO_VV_GATE1_DUAL_STREAM"); edu && edu[0] == '1')
            dual_stream = true;

        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);
        async_engines = prop.asyncEngineCount;

        h2d_bytes = (size_t) h2d_mib << 20;
        d2h_bytes = (size_t) d2h_mib << 20;

        // Size Slot-B device buffer to fit comfortably inside free VRAM (even at 1M where ~400 MiB is free),
        // while issuing exact total h2d_bytes over PCIe per cycle.
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const size_t reserve_b = (size_t) 128 << 20;
        const size_t avail_b = free_b > (reserve_b + d2h_bytes) ? (free_b - reserve_b - d2h_bytes) : ((size_t) 64 << 20);
        chunk_bytes = std::min<size_t>(h2d_bytes, std::min<size_t>((size_t) 256 << 20, avail_b & ~(((size_t) 16 << 20) - 1)));
        if (chunk_bytes < ((size_t) 16 << 20)) chunk_bytes = (size_t) 16 << 20;

        if (cudaHostAlloc(&h_h2d, chunk_bytes, cudaHostAllocDefault) != cudaSuccess ||
            (d2h_bytes > 0 && cudaHostAlloc(&h_d2h, d2h_bytes, cudaHostAllocDefault) != cudaSuccess) ||
            cudaMalloc(&d_h2d, chunk_bytes) != cudaSuccess ||
            (d2h_bytes > 0 && cudaMalloc(&d_d2h, d2h_bytes) != cudaSuccess) ||
            cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking) != cudaSuccess ||
            (dual_stream && cudaStreamCreateWithFlags(&s_d2h, cudaStreamNonBlocking) != cudaSuccess)) {
            std::fprintf(stderr, "haro vv_gate1: ERROR allocating Gate1 buffers (free_mib=%.1f chunk_mib=%.1f)\n",
                         (double) free_b / (1024.0 * 1024.0), (double) chunk_bytes / (1024.0 * 1024.0));
            cleanup();
            return;
        }
        std::memset(h_h2d, 0x5A, chunk_bytes);
        if (d2h_bytes > 0) {
            std::memset(h_d2h, 0x3C, d2h_bytes);
            cudaMemsetAsync(d_d2h, 0x2B, d2h_bytes, s_h2d);
        }
        cudaStreamSynchronize(s_h2d);

        active = true;
        stop_flag.store(false, std::memory_order_release);
        started_flag.store(false, std::memory_order_release);

        thr = std::thread([this, dev]() {
            cudaSetDevice(dev);
            cudaEvent_t e_h0, e_h1, e_d0, e_d1;
            cudaEventCreate(&e_h0);
            cudaEventCreate(&e_h1);
            cudaEventCreate(&e_d0);
            cudaEventCreate(&e_d1);
            cudaStream_t d2h_st = (dual_stream && s_d2h) ? s_d2h : s_h2d;

            while (!stop_flag.load(std::memory_order_acquire)) {
                auto t0 = std::chrono::steady_clock::now();
                cudaEventRecord(e_h0, s_h2d);
                size_t rem = h2d_bytes;
                while (rem > 0) {
                    const size_t n = std::min(rem, chunk_bytes);
                    cudaMemcpyAsync(d_h2d, h_h2d, n, cudaMemcpyHostToDevice, s_h2d);
                    rem -= n;
                }
                cudaEventRecord(e_h1, s_h2d);

                if (d2h_bytes > 0) {
                    cudaEventRecord(e_d0, d2h_st);
                    cudaMemcpyAsync(h_d2h, d_d2h, d2h_bytes, cudaMemcpyDeviceToHost, d2h_st);
                    cudaEventRecord(e_d1, d2h_st);
                }

                started_flag.store(true, std::memory_order_release);

                cudaEventSynchronize(e_h1);
                if (d2h_bytes > 0 && dual_stream) cudaEventSynchronize(e_d1);
                else if (d2h_bytes > 0) cudaEventSynchronize(e_d1);
                auto t1 = std::chrono::steady_clock::now();

                float h_ms = 0.0f, d_ms = 0.0f;
                cudaEventElapsedTime(&h_ms, e_h0, e_h1);
                if (d2h_bytes > 0) cudaEventElapsedTime(&d_ms, e_d0, e_d1);
                const double tot_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                ++cycles;
                sum_h2d_ms += (double) h_ms;
                sum_d2h_ms += (double) d_ms;
                sum_total_ms += tot_ms;
                if (tot_ms < min_total_ms) min_total_ms = tot_ms;
                if (tot_ms > max_total_ms) max_total_ms = tot_ms;
            }
            cudaEventDestroy(e_h0);
            cudaEventDestroy(e_h1);
            cudaEventDestroy(e_d0);
            cudaEventDestroy(e_d1);
        });

        // Wait until first async DMA is in flight before decode loop begins
        while (!started_flag.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void stop(int64_t produced_n, double decode_ms) {
        if (!active) return;
        stop_flag.store(true, std::memory_order_release);
        if (thr.joinable()) thr.join();
        const double mean_h2d = cycles > 0 ? sum_h2d_ms / cycles : 0.0;
        const double mean_d2h = cycles > 0 ? sum_d2h_ms / cycles : 0.0;
        const double mean_tot = cycles > 0 ? sum_total_ms / cycles : 0.0;
        const double h2d_gbps = mean_h2d > 0.0 ? ((double) h2d_bytes / 1e9) / (mean_h2d / 1e3) : 0.0;
        const double d2h_gbps = (d2h_bytes > 0 && mean_d2h > 0.0) ? ((double) d2h_bytes / 1e9) / (mean_d2h / 1e3) : 0.0;
        const double tps = decode_ms > 0.0 ? 1000.0 * (double) produced_n / decode_ms : 0.0;
        std::fprintf(
            stderr,
            "haro vv_gate1: async_engines=%d dual=%d h2d_mib=%lld d2h_mib=%lld chunk_mib=%zu cycles=%d "
            "mean_h2d_ms=%.3f mean_d2h_ms=%.3f mean_total_ms=%.3f min_total_ms=%.3f max_total_ms=%.3f "
            "h2d_gbps=%.2f d2h_gbps=%.2f decode_tokens=%lld decode_ms=%.2f decode_tok_s=%.2f\n",
            async_engines, dual_stream ? 1 : 0, (long long) h2d_mib, (long long) d2h_mib,
            chunk_bytes >> 20, cycles, mean_h2d, mean_d2h, mean_tot,
            cycles > 0 ? min_total_ms : 0.0, max_total_ms,
            h2d_gbps, d2h_gbps, (long long) produced_n, decode_ms, tps);
        std::fflush(stderr);
        cleanup();
    }

    void cleanup() {
        if (s_h2d) { cudaStreamDestroy(s_h2d); s_h2d = nullptr; }
        if (s_d2h) { cudaStreamDestroy(s_d2h); s_d2h = nullptr; }
        if (d_h2d) { cudaFree(d_h2d); d_h2d = nullptr; }
        if (d_d2h) { cudaFree(d_d2h); d_d2h = nullptr; }
        if (h_h2d) { cudaFreeHost(h_h2d); h_h2d = nullptr; }
        if (h_d2h) { cudaFreeHost(h_d2h); h_d2h = nullptr; }
        active = false;
    }

    ~Gate1Pumper() {
        if (active) {
            stop_flag.store(true, std::memory_order_release);
            if (thr.joinable()) thr.join();
            cleanup();
        }
    }
};

} // namespace haro::vv_gate1

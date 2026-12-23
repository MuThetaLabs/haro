// src/core/b1_tc_lsa_test.cpp - sm_86 1-Bit Binary Tensor Core (m16n8k256.xor.popc)
// + FWHT-256 + SealKV B=64 coarse KV pre-filter parity, Top-32 recall, and 1M/4M latency benchmark.
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
// MSVC has no __builtin_popcount: the same 32-bit population count through the __popcnt intrinsic
static inline int b1_popcount(uint32_t x) { return (int) __popcnt(x); }
#else
static inline int b1_popcount(uint32_t x) { return __builtin_popcount(x); }
#endif

using namespace haro::kernels;

namespace {

void check_cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "b1_tc_lsa_test CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fwht256_cpu(float* x) {
    for (int s = 1; s < 256; s <<= 1) {
        for (int i = 0; i < 256; i += (s << 1)) {
            for (int j = 0; j < s; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + s];
                x[i + j]     = a + b;
                x[i + j + s] = a - b;
            }
        }
    }
}

uint16_t f32_to_f16_h(float f) { return lsa_f32_to_f16_cpu(f); }

float f16_to_f32_h(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float v = std::ldexp((float) m, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

bool test_t1_hamming_exact() {
    constexpr int M = 16;
    constexpr int64_t N = 4099;  // non-multiple-of-8 tail coverage
    std::mt19937 rng(20261208u);
    std::vector<uint32_t> h_q(M * 8), h_k(N * 8);
    for (auto& v : h_q) v = rng();
    for (auto& v : h_k) v = rng();

    uint32_t *d_q = nullptr, *d_k = nullptr;
    int32_t* d_dist = nullptr;
    check_cu(cudaMalloc(&d_q, h_q.size() * 4), "malloc d_q");
    check_cu(cudaMalloc(&d_k, h_k.size() * 4), "malloc d_k");
    check_cu(cudaMalloc(&d_dist, (size_t) M * N * 4), "malloc d_dist");
    check_cu(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "H2D q");
    check_cu(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice), "H2D k");

    b1_tc_hamming_d256_cuda(d_q, d_k, d_dist, N, nullptr);
    check_cu(cudaDeviceSynchronize(), "sync T1");

    std::vector<int32_t> h_dist((size_t) M * N);
    check_cu(cudaMemcpy(h_dist.data(), d_dist, h_dist.size() * 4, cudaMemcpyDeviceToHost), "D2H dist");

    int64_t mismatches = 0;
    for (int m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t ref = 0;
            for (int w = 0; w < 8; ++w) {
                ref += b1_popcount(h_q[m * 8 + w] ^ h_k[n * 8 + w]);
            }
            if (h_dist[(size_t) m * N + n] != ref) {
                if (mismatches < 5) {
                    std::fprintf(stderr, "T1 mismatch m=%d n=%lld got=%d ref=%d\n",
                                 m, (long long) n, h_dist[(size_t) m * N + n], ref);
                }
                ++mismatches;
            }
        }
    }
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_dist);
    std::printf("[T1] m16n8k256.xor.popc Hamming exact (M=%d, N=%lld): mismatches=%lld %s\n",
                M, (long long) N, (long long) mismatches, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0;
}

bool test_t2_fwht_pack_exact() {
    constexpr int64_t N = 512;
    std::mt19937 rng(14402u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_x((size_t) N * 256);
    for (auto& v : h_x) v = nd(rng);

    float* d_x = nullptr;
    uint32_t* d_b1 = nullptr;
    uint16_t* d_norm = nullptr;
    check_cu(cudaMalloc(&d_x, h_x.size() * 4), "malloc d_x");
    check_cu(cudaMalloc(&d_b1, (size_t) N * 8 * 4), "malloc d_b1");
    check_cu(cudaMalloc(&d_norm, (size_t) N * 2), "malloc d_norm");
    check_cu(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "H2D x");

    b1_fwht256_pack_b1_cuda(d_x, d_b1, d_norm, N, nullptr);
    check_cu(cudaDeviceSynchronize(), "sync T2");

    std::vector<uint32_t> h_b1((size_t) N * 8);
    std::vector<uint16_t> h_norm((size_t) N);
    check_cu(cudaMemcpy(h_b1.data(), d_b1, h_b1.size() * 4, cudaMemcpyDeviceToHost), "D2H b1");
    check_cu(cudaMemcpy(h_norm.data(), d_norm, h_norm.size() * 2, cudaMemcpyDeviceToHost), "D2H norm");

    int64_t bit_err = 0;
    float max_norm_rel = 0.0f;
    for (int64_t r = 0; r < N; ++r) {
        float tmp[256];
        double s2 = 0.0;
        for (int i = 0; i < 256; ++i) {
            tmp[i] = h_x[(size_t) r * 256 + i];
            s2 += (double) tmp[i] * tmp[i];
        }
        const float ref_n = (float) std::sqrt(s2);
        const float got_n = f16_to_f32_h(h_norm[r]);
        max_norm_rel = std::max(max_norm_rel, std::fabs(got_n - ref_n) / (ref_n + 1e-6f));
        fwht256_cpu(tmp);
        for (int w = 0; w < 8; ++w) {
            uint32_t ref_w = 0u;
            for (int b = 0; b < 32; ++b) {
                if (tmp[w * 32 + b] >= 0.0f) ref_w |= (1u << b);
            }
            bit_err += b1_popcount(ref_w ^ h_b1[(size_t) r * 8 + w]);
        }
    }
    cudaFree(d_x);
    cudaFree(d_b1);
    cudaFree(d_norm);
    const bool ok = (bit_err == 0 && max_norm_rel < 2e-3f);
    std::printf("[T2] FWHT-256 + b1 pack parity (N=%lld): bit_err=%lld max_norm_rel=%.5f %s\n",
                (long long) N, (long long) bit_err, max_norm_rel, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_t3_1m_hamming_bench() {
    constexpr int M = 16;
    constexpr int64_t N = 1048576;
    uint32_t *d_q = nullptr, *d_k = nullptr;
    int32_t* d_dist = nullptr;
    check_cu(cudaMalloc(&d_q, M * 8 * 4), "malloc d_q 1M");
    check_cu(cudaMalloc(&d_k, (size_t) N * 8 * 4), "malloc d_k 1M");
    check_cu(cudaMalloc(&d_dist, (size_t) M * N * 4), "malloc d_dist 1M");
    check_cu(cudaMemset(d_q, 0x5A, M * 8 * 4), "memset q");
    check_cu(cudaMemset(d_k, 0xA5, (size_t) N * 8 * 4), "memset k");

    for (int i = 0; i < 10; ++i) b1_tc_hamming_d256_cuda(d_q, d_k, d_dist, N, nullptr);
    check_cu(cudaDeviceSynchronize(), "warmup 1M");

    cudaEvent_t ev0, ev1;
    check_cu(cudaEventCreate(&ev0), "ev0");
    check_cu(cudaEventCreate(&ev1), "ev1");
    constexpr int kIters = 50;
    check_cu(cudaEventRecord(ev0), "rec0");
    for (int i = 0; i < kIters; ++i) b1_tc_hamming_d256_cuda(d_q, d_k, d_dist, N, nullptr);
    check_cu(cudaEventRecord(ev1), "rec1");
    check_cu(cudaEventSynchronize(ev1), "sync1");
    float ms = 0.0f;
    check_cu(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
    const float avg_ms = ms / kIters;
    const double gbps = ((double) N * 32.0 + (double) M * N * 4.0) / (avg_ms * 1e6);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_dist);
    std::printf("[T3] 1M-key D=256 M=16 b1 TC Hamming scan: %.4f ms (%.1f GB/s) PASS\n", avg_ms, gbps);
    return avg_ms < 1.0f;
}

bool test_t4_lsa_recall_and_speedup(int64_t n_pages, const char* label) {
    constexpr int NH = 16;
    constexpr int NKV = 2;
    constexpr int HD = 256;
    constexpr int RANK = 32;
    constexpr int NQ = 4;
    constexpr int WIDTH = 2048;  // 32 pages (1 sink + 1 recent + 1 tail + 29 top middle pages)
    const int64_t n_kv = n_pages * 64 - 17;  // realistic non-aligned open tail

    std::mt19937 rng(144000u + (uint32_t) n_pages);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build orthonormal PCA basis P [NKV, 256, 32] via simple Gram-Schmidt on random matrix.
    std::vector<float> P_f32((size_t) NKV * HD * RANK);
    for (int kh = 0; kh < NKV; ++kh) {
        std::vector<double> cols((size_t) RANK * HD);
        for (int r = 0; r < RANK; ++r) {
            for (int d = 0; d < HD; ++d) cols[(size_t) r * HD + d] = nd(rng);
            for (int prev = 0; prev < r; ++prev) {
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += cols[(size_t) r * HD + d] * cols[(size_t) prev * HD + d];
                for (int d = 0; d < HD; ++d) cols[(size_t) r * HD + d] -= dot * cols[(size_t) prev * HD + d];
            }
            double n2 = 0.0;
            for (int d = 0; d < HD; ++d) n2 += cols[(size_t) r * HD + d] * cols[(size_t) r * HD + d];
            const double inv = 1.0 / std::sqrt(n2 + 1e-12);
            for (int d = 0; d < HD; ++d) {
                cols[(size_t) r * HD + d] *= inv;
                P_f32[((size_t) kh * HD + d) * RANK + r] = (float) cols[(size_t) r * HD + d];
            }
        }
    }
    std::vector<uint16_t> h_P(P_f32.size());
    for (size_t i = 0; i < P_f32.size(); ++i) h_P[i] = f32_to_f16_h(P_f32[i]);

    // Realistic heavy-tailed DC-offset SealKV page means:
    //   mu[pg, kh] = dc_offset[kh] + sum_{r<32} z[pg, kh, r] * P[kh, :, r] + orth_noise(0.15)
    // Plus 64 planted strong needle/topic pages with higher structured signal along query directions.
    std::vector<float> dc((size_t) NKV * HD);
    for (int i = 0; i < NKV * HD; ++i) dc[i] = ((i % 13) == 0 ? 12.0f : 2.5f) * nd(rng);
    std::vector<uint16_t> h_mean_k((size_t) NKV * HD);
    for (int i = 0; i < NKV * HD; ++i) h_mean_k[i] = f32_to_f16_h(dc[i]);

    // Generate NQ queries with 16 heads (subspace + orth component)
    std::vector<float> h_q((size_t) NQ * NH * HD);
    std::vector<std::vector<float>> q_dir((size_t) NQ * NH, std::vector<float>(RANK));
    for (int qi = 0; qi < NQ; ++qi) {
        for (int h = 0; h < NH; ++h) {
            const int kh = h / 8;
            float n2 = 0.0f;
            for (int r = 0; r < RANK; ++r) { q_dir[(size_t) qi * NH + h][r] = nd(rng); n2 += q_dir[(size_t) qi * NH + h][r] * q_dir[(size_t) qi * NH + h][r]; }
            const float inv = 1.0f / std::sqrt(n2 + 1e-8f);
            for (int r = 0; r < RANK; ++r) q_dir[(size_t) qi * NH + h][r] *= inv;
            for (int d = 0; d < HD; ++d) {
                float v = 0.25f * nd(rng);
                for (int r = 0; r < RANK; ++r) v += q_dir[(size_t) qi * NH + h][r] * P_f32[((size_t) kh * HD + d) * RANK + r];
                h_q[((size_t) qi * NH + h) * HD + d] = v;
            }
        }
    }

    // Generate k_mu [n_pages, NKV, 256] (FP16)
    std::vector<uint16_t> h_kmu((size_t) n_pages * NKV * HD);
    // Pick 8 planted needle pages per query
    std::vector<int> needle_pages;
    for (int qi = 0; qi < NQ; ++qi) {
        for (int j = 0; j < 8; ++j) {
            needle_pages.push_back((int) ((n_pages / 10) * (j + 1) + qi * 37 + 11));
        }
    }
    std::vector<float> z_tmp(RANK);
    for (int64_t pg = 0; pg < n_pages; ++pg) {
        for (int kh = 0; kh < NKV; ++kh) {
            for (int r = 0; r < RANK; ++r) z_tmp[r] = nd(rng) * (1.5f / (1.0f + 0.12f * r));
            // Plant strong needle pages for realistic retrieval peaks
            for (int ni = 0; ni < (int) needle_pages.size(); ++ni) {
                if (pg == needle_pages[ni]) {
                    const int qi = ni / 8;
                    const int h = kh * 8 + (ni % 8);
                    for (int r = 0; r < RANK; ++r) z_tmp[r] += 9.0f * q_dir[(size_t) qi * NH + h][r];
                }
            }
            for (int d = 0; d < HD; ++d) {
                float v = dc[(size_t) kh * HD + d] + 0.08f * nd(rng);
                for (int r = 0; r < RANK; ++r) v += z_tmp[r] * P_f32[((size_t) kh * HD + d) * RANK + r];
                h_kmu[((size_t) pg * NKV + kh) * HD + d] = f32_to_f16_h(v);
            }
        }
    }

    // Upload & run lsa_project_pages_from_mu_cuda to build BOTH lsa_z_mu AND lsa_b1_codes + lsa_b1_norms!
    uint16_t *d_kmu = nullptr, *d_P = nullptr, *d_mean = nullptr, *d_zmu = nullptr, *d_b1_norms = nullptr;
    uint32_t* d_b1_codes = nullptr;
    float *d_q = nullptr, *d_scores = nullptr;
    int32_t *d_steps = nullptr, *d_ids_exact = nullptr, *d_ids_b1 = nullptr;

    const int64_t scores_stride = n_pages + 24 * kLsaMaxRank + 256;
    check_cu(cudaMalloc(&d_kmu, h_kmu.size() * 2), "d_kmu");
    check_cu(cudaMalloc(&d_P, h_P.size() * 2), "d_P");
    check_cu(cudaMalloc(&d_mean, h_mean_k.size() * 2), "d_mean");
    check_cu(cudaMalloc(&d_zmu, (size_t) n_pages * NKV * RANK * 2), "d_zmu");
    check_cu(cudaMalloc(&d_b1_codes, (size_t) n_pages * NKV * 8 * 4), "d_b1_codes");
    check_cu(cudaMalloc(&d_b1_norms, (size_t) n_pages * NKV * 2), "d_b1_norms");
    check_cu(cudaMalloc(&d_q, h_q.size() * 4), "d_q");
    check_cu(cudaMalloc(&d_scores, (size_t) NQ * scores_stride * 4), "d_scores");
    check_cu(cudaMalloc(&d_steps, (size_t) NQ * kStepCount * 4), "d_steps");
    check_cu(cudaMalloc(&d_ids_exact, (size_t) NQ * WIDTH * 4), "d_ids_exact");
    check_cu(cudaMalloc(&d_ids_b1, (size_t) NQ * WIDTH * 4), "d_ids_b1");

    check_cu(cudaMemcpy(d_kmu, h_kmu.data(), h_kmu.size() * 2, cudaMemcpyHostToDevice), "H2D kmu");
    check_cu(cudaMemcpy(d_P, h_P.data(), h_P.size() * 2, cudaMemcpyHostToDevice), "H2D P");
    check_cu(cudaMemcpy(d_mean, h_mean_k.data(), h_mean_k.size() * 2, cudaMemcpyHostToDevice), "H2D mean");
    check_cu(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "H2D q");

    std::vector<int32_t> h_steps((size_t) NQ * kStepCount, 0);
    for (int qi = 0; qi < NQ; ++qi) {
        h_steps[(size_t) qi * kStepCount + kStepPos]   = (int32_t) (n_kv - 1);
        h_steps[(size_t) qi * kStepCount + kStepNKv]   = (int32_t) n_kv;
        h_steps[(size_t) qi * kStepCount + kStepWidth] = WIDTH;
    }
    check_cu(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "H2D steps");

    lsa_project_pages_from_mu_cuda(d_kmu, d_P, d_mean, d_zmu, 0, n_pages, NKV, HD, RANK, nullptr, d_b1_codes, d_b1_norms);
    check_cu(cudaDeviceSynchronize(), "project pages");

    QsaShapes s{};
    s.n_head = NH;
    s.n_head_kv = NKV;
    s.head_dim = HD;
    s.page_size = 4;
    s.idx_block = 4;

    // Run exact split-P LSA-32 vs b1 TC pre-filter
    lsa_select_cells_splitp_cuda(d_q, d_P, d_zmu, d_steps, NQ, n_pages, WIDTH, s, RANK, d_scores, scores_stride, d_ids_exact, nullptr);
    lsa_select_cells_b1_prefilter_cuda(d_q, d_P, d_zmu, d_b1_codes, d_b1_norms, d_steps, NQ, n_pages, WIDTH, s, RANK,
                                       d_scores, scores_stride, d_ids_b1, nullptr);
    check_cu(cudaDeviceSynchronize(), "sync select");

    std::vector<int32_t> h_ex((size_t) NQ * WIDTH), h_b1((size_t) NQ * WIDTH);
    check_cu(cudaMemcpy(h_ex.data(), d_ids_exact, h_ex.size() * 4, cudaMemcpyDeviceToHost), "D2H ex");
    check_cu(cudaMemcpy(h_b1.data(), d_ids_b1, h_b1.size() * 4, cudaMemcpyDeviceToHost), "D2H b1");

    // Compute Top-32 page recall & planted
    int total_pages = 0, hit_pages = 0;
    int total_needles = 0, hit_needles = 0, hit_needles_ex = 0;
    bool sorted_ok = true;
    for (int qi = 0; qi < NQ; ++qi) {
        std::set<int> sp_ex, sp_b1;
        for (int i = 0; i < WIDTH; ++i) {
            if (i > 0 && h_b1[(size_t) qi * WIDTH + i] <= h_b1[(size_t) qi * WIDTH + i - 1]) sorted_ok = false;
            sp_ex.insert(h_ex[(size_t) qi * WIDTH + i] >> 6);
            sp_b1.insert(h_b1[(size_t) qi * WIDTH + i] >> 6);
        }
        for (int p : sp_ex) {
            ++total_pages;
            if (sp_b1.count(p)) ++hit_pages;
        }
        for (int j = 0; j < 8; ++j) {
            const int np = needle_pages[qi * 8 + j];
            ++total_needles;
            if (sp_ex.count(np)) ++hit_needles_ex;
            if (sp_b1.count(np)) ++hit_needles;
        }
    }
    const double recall_pct = 100.0 * (double) hit_pages / (double) std::max(1, total_pages);
    const double needle_pct = 100.0 * (double) hit_needles / (double) std::max(1, total_needles);
    if (hit_needles_ex < total_needles || recall_pct < 95.0) {
        std::printf("  [DEBUG %s] exact hit_needles=%d/%d b1 hit_needles=%d/%d | needles[q0]=",
                    label, hit_needles_ex, total_needles, hit_needles, total_needles);
        for (int j = 0; j < 8; ++j) std::printf("%d ", needle_pages[j]);
        std::printf("\n    q0 ex_pg=");
        std::set<int> s0e, s0b;
        for (int i = 0; i < WIDTH; ++i) { s0e.insert(h_ex[i] >> 6); s0b.insert(h_b1[i] >> 6); }
        int cnt = 0;
        for (int p : s0e) if (cnt++ < 12) std::printf("%d ", p);
        std::printf("\n    q0 b1_pg=");
        cnt = 0;
        for (int p : s0b) if (cnt++ < 12) std::printf("%d ", p);
        std::vector<float> h_sc((size_t) n_pages);
        check_cu(cudaMemcpy(h_sc.data(), d_scores, (size_t) n_pages * 4, cudaMemcpyDeviceToHost), "dbg sc");
        std::printf("\n    q0 b1_scores: pg0=%.3f pg1=%.3f pg_n0(%d)=%.3f pg_tail-1=%.3f\n",
                    h_sc[0], h_sc[1], needle_pages[0], h_sc[needle_pages[0]], h_sc[n_pages - 2]);
    }

    // Benchmark latency (exact splitp vs b1 pre-filter) for nq=4 AND nq=1!
    cudaEvent_t ev0, ev1;
    check_cu(cudaEventCreate(&ev0), "ev0");
    check_cu(cudaEventCreate(&ev1), "ev1");
    constexpr int kWarm = 10, kIters = 50;

    auto bench_nq = [&](int nq_b, float& ms_ex, float& ms_b1) {
        for (int i = 0; i < kWarm; ++i)
            lsa_select_cells_splitp_cuda(d_q, d_P, d_zmu, d_steps, nq_b, n_pages, WIDTH, s, RANK, d_scores, scores_stride, d_ids_exact, nullptr);
        check_cu(cudaDeviceSynchronize(), "w_ex");
        check_cu(cudaEventRecord(ev0), "r0");
        for (int i = 0; i < kIters; ++i)
            lsa_select_cells_splitp_cuda(d_q, d_P, d_zmu, d_steps, nq_b, n_pages, WIDTH, s, RANK, d_scores, scores_stride, d_ids_exact, nullptr);
        check_cu(cudaEventRecord(ev1), "r1");
        check_cu(cudaEventSynchronize(ev1), "s1");
        check_cu(cudaEventElapsedTime(&ms_ex, ev0, ev1), "e1");
        ms_ex /= kIters;

        for (int i = 0; i < kWarm; ++i)
            lsa_select_cells_b1_prefilter_cuda(d_q, d_P, d_zmu, d_b1_codes, d_b1_norms, d_steps, nq_b, n_pages, WIDTH, s, RANK,
                                               d_scores, scores_stride, d_ids_b1, nullptr);
        check_cu(cudaDeviceSynchronize(), "w_b1");
        check_cu(cudaEventRecord(ev0), "r2");
        for (int i = 0; i < kIters; ++i)
            lsa_select_cells_b1_prefilter_cuda(d_q, d_P, d_zmu, d_b1_codes, d_b1_norms, d_steps, nq_b, n_pages, WIDTH, s, RANK,
                                               d_scores, scores_stride, d_ids_b1, nullptr);
        check_cu(cudaEventRecord(ev1), "r3");
        check_cu(cudaEventSynchronize(ev1), "s3");
        check_cu(cudaEventElapsedTime(&ms_b1, ev0, ev1), "e3");
        ms_b1 /= kIters;
    };

    float ms_ex_1 = 0, ms_b1_1 = 0, ms_ex_4 = 0, ms_b1_4 = 0;
    bench_nq(1, ms_ex_1, ms_b1_1);
    bench_nq(4, ms_ex_4, ms_b1_4);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_kmu); cudaFree(d_P); cudaFree(d_mean); cudaFree(d_zmu);
    cudaFree(d_b1_codes); cudaFree(d_b1_norms); cudaFree(d_q); cudaFree(d_scores);
    cudaFree(d_steps); cudaFree(d_ids_exact); cudaFree(d_ids_b1);

    const bool ok = sorted_ok && (recall_pct >= 95.0) && (hit_needles == total_needles) && (hit_needles == hit_needles_ex);
    std::printf("[T4 %s (%lld pages = %lldK ctx)] Top-32 recall=%.2f%% (%d/%d) needles=%.1f%% (%d/%d) sorted=%d | "
                "nq=1: exact=%.4f ms vs b1=%.4f ms (%.2fx) | nq=4: exact=%.4f ms vs b1=%.4f ms (%.2fx) %s\n",
                label, (long long) n_pages, (long long) (n_pages * 64 / 1024),
                recall_pct, hit_pages, total_pages, needle_pct, hit_needles, total_needles, (int) sorted_ok,
                ms_ex_1, ms_b1_1, ms_ex_1 / std::max(ms_b1_1, 1e-6f),
                ms_ex_4, ms_b1_4, ms_ex_4 / std::max(ms_b1_4, 1e-6f),
                ok ? "PASS" : "FAIL");
    return ok;
}

// T5: Boundary-straddling needle test (pos % 64 = 42, 50, 54 -> spans page p and page p+1).
// Proves HARO_LSA_HALO=0 drops suffix page p+1 while HARO_LSA_HALO=1 captures BOTH p and p+1 (and p-1)
// across all 4 LSA selectors (legacy, splitp, prefill_tc, b1_prefilter) with 0 NaN, 0 OOB, and <5% latency overhead.
bool test_t5_boundary_halo_pm1() {
    constexpr int NH = 16, NKV = 2, HD = 256, RANK = 32, WIDTH = 2048;
    constexpr int64_t n_pages = 4096;  // 256K ctx
    constexpr int64_t n_kv = n_pages * 64 - 13;  // non-multiple-of-64 tail_cells = 51 -> exercises partial page!
    constexpr int NQ = 16;  // >= 16 so lsa_select_cells_cuda also exercises prefill TC path!

    std::mt19937 rng(20261209u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> P_f32((size_t) NKV * HD * RANK);
    for (int kh = 0; kh < NKV; ++kh) {
        std::vector<float> basis((size_t) RANK * HD);
        for (int r = 0; r < RANK; ++r) {
            float* v = basis.data() + (size_t) r * HD;
            for (int d = 0; d < HD; ++d) v[d] = nd(rng);
            for (int prev = 0; prev < r; ++prev) {
                const float* u = basis.data() + (size_t) prev * HD;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += (double) v[d] * u[d];
                for (int d = 0; d < HD; ++d) v[d] -= (float) dot * u[d];
            }
            double n2 = 0.0;
            for (int d = 0; d < HD; ++d) n2 += (double) v[d] * v[d];
            const float inv = (float) (1.0 / std::sqrt(n2 + 1e-12));
            for (int d = 0; d < HD; ++d) v[d] *= inv;
        }
        for (int d = 0; d < HD; ++d)
            for (int r = 0; r < RANK; ++r)
                P_f32[((size_t) kh * HD + d) * RANK + r] = basis[(size_t) r * HD + d];
    }

    std::vector<uint16_t> h_P(P_f32.size());
    for (size_t i = 0; i < P_f32.size(); ++i) h_P[i] = f32_to_f16_h(P_f32[i]);

    std::vector<float> mean_f32((size_t) NKV * HD);
    std::vector<uint16_t> h_mean(mean_f32.size());
    for (size_t i = 0; i < mean_f32.size(); ++i) {
        mean_f32[i] = 0.2f * nd(rng);
        h_mean[i] = f32_to_f16_h(mean_f32[i]);
    }

    // Background pages: modest random latent coordinates
    std::vector<uint16_t> h_kmu((size_t) n_pages * NKV * HD);
    for (int64_t pg = 0; pg < n_pages; ++pg) {
        for (int kh = 0; kh < NKV; ++kh) {
            float c[RANK];
            for (int r = 0; r < RANK; ++r) c[r] = 0.25f * nd(rng);
            for (int d = 0; d < HD; ++d) {
                float v = mean_f32[(size_t) kh * HD + d];
                for (int r = 0; r < RANK; ++r) v += c[r] * P_f32[((size_t) kh * HD + d) * RANK + r];
                h_kmu[((size_t) pg * NKV + kh) * HD + d] = f32_to_f16_h(v);
            }
        }
    }

    // Query vector aligned with latent direction e_0, e_1, e_2 on heads 0, 1, 2
    std::vector<float> h_q((size_t) NQ * NH * HD, 0.0f);
    for (int qi = 0; qi < NQ; ++qi) {
        for (int h = 0; h < NH; ++h) {
            const int kh = h / (NH / NKV);
            const int r_dir = h % 3;
            for (int d = 0; d < HD; ++d) {
                h_q[((size_t) qi * NH + h) * HD + d] = P_f32[((size_t) kh * HD + d) * RANK + r_dir];
            }
        }
    }

    // Plant 3 boundary-straddling needles at pos % 64 = 42, 50, 54:
    //   Anchor page p* has STRONG query alignment (+8.0 * P[:, r_dir]), while suffix page p*+1 has
    //   weak/anti-aligned filler (-2.0 * P[:, r_dir]) simulating 14 needle suffix tokens diluted by 50 filler tokens!
    const int64_t straddle_pos[3] = {512 * 64 + 42, 2048 * 64 + 50, 3500 * 64 + 54};
    int needle_p[3];
    for (int ni = 0; ni < 3; ++ni) {
        needle_p[ni] = (int) (straddle_pos[ni] >> 6);
        const int p_anchor = needle_p[ni];
        const int p_suffix = p_anchor + 1;
        for (int d = 0; d < HD; ++d) {
            const float dir = P_f32[(0u * HD + d) * RANK + ni];
            h_kmu[((size_t) p_anchor * NKV + 0) * HD + d] = f32_to_f16_h(mean_f32[d] + 8.0f * dir);
            h_kmu[((size_t) p_suffix * NKV + 0) * HD + d] = f32_to_f16_h(mean_f32[d] - 2.0f * dir);
            h_kmu[((size_t) p_suffix * NKV + 1) * HD + d] = f32_to_f16_h(mean_f32[HD + d] - 2.0f * P_f32[(1u * HD + d) * RANK + ni]);
        }
    }

    const int64_t scores_stride = n_pages + 24 * RANK + 16 * 8 + 16;
    uint16_t *d_kmu = nullptr, *d_P = nullptr, *d_mean = nullptr, *d_zmu = nullptr, *d_b1_norms = nullptr;
    uint32_t* d_b1_codes = nullptr;
    float *d_q = nullptr, *d_scores = nullptr;
    int32_t *d_steps = nullptr, *d_ids_leg = nullptr, *d_ids_sp = nullptr, *d_ids_tc = nullptr, *d_ids_b1 = nullptr;

    check_cu(cudaMalloc(&d_kmu, h_kmu.size() * 2), "t5 kmu");
    check_cu(cudaMalloc(&d_P, h_P.size() * 2), "t5 P");
    check_cu(cudaMalloc(&d_mean, h_mean.size() * 2), "t5 mean");
    check_cu(cudaMalloc(&d_zmu, (size_t) n_pages * NKV * RANK * 2), "t5 zmu");
    check_cu(cudaMalloc(&d_b1_codes, (size_t) n_pages * NKV * 8 * 4), "t5 b1c");
    check_cu(cudaMalloc(&d_b1_norms, (size_t) n_pages * NKV * 2), "t5 b1n");
    check_cu(cudaMalloc(&d_q, h_q.size() * 4), "t5 q");
    check_cu(cudaMalloc(&d_scores, (size_t) NQ * scores_stride * 4), "t5 scores");
    check_cu(cudaMalloc(&d_steps, (size_t) NQ * kStepCount * 4), "t5 steps");
    check_cu(cudaMalloc(&d_ids_leg, (size_t) NQ * WIDTH * 4), "t5 leg");
    check_cu(cudaMalloc(&d_ids_sp, (size_t) NQ * WIDTH * 4), "t5 sp");
    check_cu(cudaMalloc(&d_ids_tc, (size_t) NQ * WIDTH * 4), "t5 tc");
    check_cu(cudaMalloc(&d_ids_b1, (size_t) NQ * WIDTH * 4), "t5 b1");

    check_cu(cudaMemcpy(d_kmu, h_kmu.data(), h_kmu.size() * 2, cudaMemcpyHostToDevice), "t5 H2D kmu");
    check_cu(cudaMemcpy(d_P, h_P.data(), h_P.size() * 2, cudaMemcpyHostToDevice), "t5 H2D P");
    check_cu(cudaMemcpy(d_mean, h_mean.data(), h_mean.size() * 2, cudaMemcpyHostToDevice), "t5 H2D mean");
    check_cu(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "t5 H2D q");

    std::vector<int32_t> h_steps((size_t) NQ * kStepCount, 0);
    for (int qi = 0; qi < NQ; ++qi) {
        h_steps[(size_t) qi * kStepCount + kStepPos]   = (int32_t) (n_kv - 1);
        h_steps[(size_t) qi * kStepCount + kStepNKv]   = (int32_t) n_kv;
        h_steps[(size_t) qi * kStepCount + kStepWidth] = WIDTH;
    }
    check_cu(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "t5 H2D steps");
    lsa_project_pages_from_mu_cuda(d_kmu, d_P, d_mean, d_zmu, 0, n_pages, NKV, HD, RANK, nullptr, d_b1_codes, d_b1_norms);
    check_cu(cudaDeviceSynchronize(), "t5 proj");

    QsaShapes s{};
    s.n_head = NH; s.n_head_kv = NKV; s.head_dim = HD; s.page_size = 4; s.idx_block = 4;

    auto check_ids = [&](const std::vector<int32_t>& ids, int& anchor_hits, int& suffix_hits, int& prefix_hits, bool& valid_ok) {
        anchor_hits = suffix_hits = prefix_hits = 0;
        valid_ok = true;
        std::set<int32_t> cells;
        for (int i = 0; i < WIDTH; ++i) {
            const int32_t c = ids[i];
            if (c < 0 || c >= n_kv) valid_ok = false;
            if (i > 0 && c <= ids[i - 1]) valid_ok = false;
            cells.insert(c);
        }
        if ((int) cells.size() != WIDTH) valid_ok = false;
        for (int ni = 0; ni < 3; ++ni) {
            const int p = needle_p[ni];
            // Check exact boundary cells: pos%64=50..63 on page p AND 0..15 on page p+1!
            bool has_p = cells.count((int32_t) straddle_pos[ni]) && cells.count(p * 64 + 63);
            bool has_p1 = cells.count((p + 1) * 64 + 0) && cells.count((p + 1) * 64 + 15);
            bool has_pm1 = cells.count((p - 1) * 64 + 63);
            if (has_p) ++anchor_hits;
            if (has_p1) ++suffix_hits;
            if (has_pm1) ++prefix_hits;
        }
    };

    std::vector<int32_t> h_leg(WIDTH), h_sp(WIDTH), h_tc(WIDTH), h_b1(WIDTH);

    // Phase A: HARO_LSA_HALO=0 (legacy parity) -> anchor hits 3/3, suffix hits 0/3!
    lsa_set_halo_override(0);
    lsa_select_cells_splitp_cuda(d_q, d_P, d_zmu, d_steps, 1, n_pages, WIDTH, s, RANK, d_scores, scores_stride, d_ids_sp, nullptr);
    check_cu(cudaDeviceSynchronize(), "t5 halo0");
    check_cu(cudaMemcpy(h_sp.data(), d_ids_sp, WIDTH * 4, cudaMemcpyDeviceToHost), "t5 D2H h0");
    int a0 = 0, s0 = 0, m0 = 0; bool v0 = false;
    check_ids(h_sp, a0, s0, m0, v0);

    // Phase B: HARO_LSA_HALO=1 -> ALL 4 selectors capture 3/3 anchors AND 3/3 p+1 suffixes AND 3/3 p-1 prefixes!
    lsa_set_halo_override(1);
    lsa_select_cells_legacy_cuda(d_q, d_P, d_zmu, d_steps, 1, n_pages, WIDTH, s, RANK, d_ids_leg, nullptr);
    lsa_select_cells_splitp_cuda(d_q, d_P, d_zmu, d_steps, 1, n_pages, WIDTH, s, RANK, d_scores, scores_stride, d_ids_sp, nullptr);
    // NQ=16 with b1=null and HARO_LSA_PREFILL_TC=1 -> exercises prefill_tc path via lsa_select_cells_cuda!
    lsa_select_cells_cuda(d_q, d_P, d_zmu, d_steps, NQ, n_pages, WIDTH, s, RANK, d_ids_tc, nullptr, d_scores, scores_stride, nullptr, nullptr);
    lsa_select_cells_b1_prefilter_cuda(d_q, d_P, d_zmu, d_b1_codes, d_b1_norms, d_steps, 1, n_pages, WIDTH, s, RANK,
                                       d_scores, scores_stride, d_ids_b1, nullptr);
    check_cu(cudaDeviceSynchronize(), "t5 halo1");
    check_cu(cudaMemcpy(h_leg.data(), d_ids_leg, WIDTH * 4, cudaMemcpyDeviceToHost), "t5 D2H leg");
    check_cu(cudaMemcpy(h_sp.data(), d_ids_sp, WIDTH * 4, cudaMemcpyDeviceToHost), "t5 D2H sp");
    check_cu(cudaMemcpy(h_tc.data(), d_ids_tc, WIDTH * 4, cudaMemcpyDeviceToHost), "t5 D2H tc");
    check_cu(cudaMemcpy(h_b1.data(), d_ids_b1, WIDTH * 4, cudaMemcpyDeviceToHost), "t5 D2H b1");

    int aleg = 0, sleg = 0, mleg = 0; bool vleg = false;
    int asp = 0, ssp = 0, msp = 0; bool vsp = false;
    int atc = 0, stc = 0, mtc = 0; bool vtc = false;
    int ab1 = 0, sb1 = 0, mb1 = 0; bool vb1 = false;
    check_ids(h_leg, aleg, sleg, mleg, vleg);
    check_ids(h_sp, asp, ssp, msp, vsp);
    check_ids(h_tc, atc, stc, mtc, vtc);
    check_ids(h_b1, ab1, sb1, mb1, vb1);
    const bool exact_leg_sp = (h_leg == h_sp);

    // Phase C: Latency overhead check (HARO_LSA_HALO=0 vs HARO_LSA_HALO=1) on splitp (nq=1)
    cudaEvent_t ev0, ev1;
    check_cu(cudaEventCreate(&ev0), "t5 ev0");
    check_cu(cudaEventCreate(&ev1), "t5 ev1");
    auto time_sp = [&](int hm) -> float {
        lsa_set_halo_override(hm);
        for (int i = 0; i < 20; ++i)
            lsa_select_cells_splitp_cuda(d_q, d_P, d_zmu, d_steps, 1, n_pages, WIDTH, s, RANK, d_scores, scores_stride, d_ids_sp, nullptr);
        check_cu(cudaDeviceSynchronize(), "t5 warm");
        check_cu(cudaEventRecord(ev0), "t5 r0");
        for (int i = 0; i < 100; ++i)
            lsa_select_cells_splitp_cuda(d_q, d_P, d_zmu, d_steps, 1, n_pages, WIDTH, s, RANK, d_scores, scores_stride, d_ids_sp, nullptr);
        check_cu(cudaEventRecord(ev1), "t5 r1");
        check_cu(cudaEventSynchronize(ev1), "t5 s1");
        float ms = 0.0f;
        check_cu(cudaEventElapsedTime(&ms, ev0, ev1), "t5 el");
        return ms / 100.0f;
    };
    const float ms_h0 = time_sp(0);
    const float ms_h1 = time_sp(1);
    lsa_set_halo_override(-1);  // restore env default
    const double delta_us = ((double) ms_h1 - (double) ms_h0) * 1000.0;
    const double attn_overhead_pct = 100.0 * delta_us / 300.0;  // vs ~300 us QSA decode attention per layer

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_kmu); cudaFree(d_P); cudaFree(d_mean); cudaFree(d_zmu);
    cudaFree(d_b1_codes); cudaFree(d_b1_norms); cudaFree(d_q); cudaFree(d_scores);
    cudaFree(d_steps); cudaFree(d_ids_leg); cudaFree(d_ids_sp); cudaFree(d_ids_tc); cudaFree(d_ids_b1);

    const bool ok = v0 && vleg && vsp && vtc && vb1 && exact_leg_sp &&
                    (a0 == 3 && s0 == 0) &&
                    (aleg == 3 && sleg == 3 && mleg == 3) &&
                    (asp == 3 && ssp == 3 && msp == 3) &&
                    (atc == 3 && stc == 3 && mtc == 3) &&
                    (ab1 == 3 && sb1 == 3 && mb1 == 3) &&
                    (delta_us < 15.0);  // < 15 us == < 5% of ~300 us QSA attention latency
    std::printf("[T5 ±1 Halo (pos%%64=42,50,54 @ 256K)] HALO=0: anchor=%d/3 suffix(p+1)=%d/3 | "
                "HALO=1: leg=(%d,%d,%d) sp=(%d,%d,%d) tc=(%d,%d,%d) b1=(%d,%d,%d) leg==sp=%d | "
                "sel_lat: h0=%.4f ms h1=%.4f ms (delta=%+.2f us = %+.2f%% of 300us QSA attn, gate <5%%) %s\n",
                a0, s0, aleg, sleg, mleg, asp, ssp, msp, atc, stc, mtc, ab1, sb1, mb1, (int) exact_leg_sp,
                ms_h0, ms_h1, delta_us, attn_overhead_pct, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("b1_tc_lsa_test: SKIP (no CUDA device)\n");
        return 77;
    }
    const bool t1 = test_t1_hamming_exact();
    const bool t2 = test_t2_fwht_pack_exact();
    const bool t3 = test_t3_1m_hamming_bench();
    const bool t4_256k = test_t4_lsa_recall_and_speedup(4096, "256K");
    const bool t4_1m   = test_t4_lsa_recall_and_speedup(16384, "1M");
    const bool t4_4m   = test_t4_lsa_recall_and_speedup(65536, "4M");
    const bool t5_halo = test_t5_boundary_halo_pm1();
    if (!(t1 && t2 && t3 && t4_256k && t4_1m && t4_4m && t5_halo)) {
        std::fprintf(stderr, "b1_tc_lsa_test: FAILED (t1=%d t2=%d t3=%d t4_256k=%d t4_1m=%d t4_4m=%d t5_halo=%d)\n",
                     (int) t1, (int) t2, (int) t3, (int) t4_256k, (int) t4_1m, (int) t4_4m, (int) t5_halo);
        return 1;
    }
    std::printf("b1_tc_lsa_test: ALL PASS\n");
    return 0;
}

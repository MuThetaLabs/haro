// tests/core/lora_router_test.cpp - CPU+GPU+CUDA-Graph unit test for <50us hot-swap multi-LoRA & dynamic [40][256] router masking.
#include "haro/core/lora_router.hpp"
#include "haro/kernels/native_router.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

int g_fails = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void write_synthetic_safetensors(const std::string& path, int layer, int r, int in_d, int out_d,
                                 const std::vector<float>& A, const std::vector<float>& B) {
    const size_t a_bytes = A.size() * sizeof(float);
    const size_t b_bytes = B.size() * sizeof(float);
    std::string hdr = "{\"base_model.model.model.language_model.layers." + std::to_string(layer) +
                      ".self_attn.q_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[" +
                      std::to_string(r) + "," + std::to_string(in_d) + "],\"data_offsets\":[0," +
                      std::to_string(a_bytes) + "]},"
                      "\"base_model.model.model.language_model.layers." + std::to_string(layer) +
                      ".self_attn.q_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[" +
                      std::to_string(out_d) + "," + std::to_string(r) + "],\"data_offsets\":[" +
                      std::to_string(a_bytes) + "," + std::to_string(a_bytes + b_bytes) + "]}}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    std::ofstream f(path, std::ios::binary);
    uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    f.write(reinterpret_cast<const char*>(A.data()), (std::streamsize) a_bytes);
    f.write(reinterpret_cast<const char*>(B.data()), (std::streamsize) b_bytes);
}

}  // namespace

int main() {
    using namespace haro::core;
    using namespace haro::kernels;

    // 1. CPU parser tests (named adapters + @ syntax for GEN router_mask)
    {
        std::vector<LoraSpec> specs;
        std::string err;
        check(parse_lora_specs("hh_pi=/tmp/a:1.0,hh_omp=/tmp/b:0.5,/tmp/c:0.0", specs, err) && specs.size() == 3,
              "parse_lora_specs named count");
        check(specs[0].name == "hh_pi" && specs[1].name == "hh_omp" && specs[2].name == "c",
              "parse_lora_specs names");
        check(std::fabs(specs[0].scale - 1.0f) < 1e-6f && std::fabs(specs[1].scale - 0.5f) < 1e-6f && specs[2].scale == 0.0f,
              "parse_lora_specs scales");

        std::vector<float> bias;
        bool any = false;
        check(parse_router_mask_spec("20:5,12,44;20:7@+2.5;21:9=+1.5", 40, 256, bias, any, err) && any,
              "parse_router_mask_spec with @ and =");
        check(bias[20 * 256 + 5] <= -1e8f && bias[20 * 256 + 12] <= -1e8f && bias[20 * 256 + 44] <= -1e8f,
              "hard mask -1e9f");
        check(std::fabs(bias[20 * 256 + 7] - 2.5f) < 1e-6f && std::fabs(bias[21 * 256 + 9] - 1.5f) < 1e-6f &&
                  bias[19 * 256 + 5] == 0.0f,
              "positive bias & layer isolation");
    }

    // 2. GPU LoRA parity + CUDA-Graph <50us Hot-Swap (ZERO recapture, scale=0.0 bit-exact) + Dynamic Router Masking
    {
        namespace fs = std::filesystem;
        const fs::path tmpd = fs::temp_directory_path() / "haro_r23_lora_test";
        fs::create_directories(tmpd);
        const fs::path stp = tmpd / "adapter_model.safetensors";
        const fs::path cfgp = tmpd / "adapter_config.json";
        {
            std::ofstream cf(cfgp);
            cf << "{\"r\": 8, \"lora_alpha\": 16, \"use_rslora\": false}\n";
        }
        const int r = 8, in_d = 256, out_d = 512, n_tok = 4, layer = 3;
        std::vector<float> A((size_t) r * in_d), B((size_t) out_d * r);
        for (size_t i = 0; i < A.size(); ++i) A[i] = 0.03f * std::sin((float) (i + 1) * 0.13f);
        for (size_t i = 0; i < B.size(); ++i) B[i] = 0.04f * std::cos((float) (i + 1) * 0.17f);
        write_synthetic_safetensors(stp.string(), layer, r, in_d, out_d, A, B);

        // Static zero-scale bit-exact test
        {
            LoraRouterRuntime rt0;
            std::string err;
            check(rt0.init_loras({LoraSpec{"a0", tmpd.string(), 0.0f}}, 40, 16, 64, err, false), "init_loras static scale=0.0");
            check(!rt0.lora_active() && !rt0.has_lora(layer, LoraTarget::Q), "static scale=0.0 disables active flag");
        }

        // Dynamic Hot-Swap Pool (initialized at 0.0f, hot-swapped inside ONE captured CUDA graph!)
        LoraRouterRuntime rt;
        std::string err;
        check(rt.init_loras({LoraSpec{"alpha", tmpd.string(), 0.0f}}, 40, 16, 64, err, true) && rt.lora_active() &&
                  rt.lora_hotswap_ready(),
              "init_loras hotswap_enabled=true");
        check(rt.init_router_bias({}, 40, 256, false, err, true) && rt.router_dynamic_ready(),
              "init_router_bias dynamic_enabled=true");

        std::vector<float> x((size_t) n_tok * in_d), y0((size_t) n_tok * out_d), y_ref075((size_t) n_tok * out_d);
        std::vector<uint16_t> x16((size_t) n_tok * in_d);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = std::sin((float) (i + 3) * 0.07f);
            __half h = __float2half(x[i]);
            std::memcpy(&x16[i], &h, 2);
        }
        for (size_t i = 0; i < y0.size(); ++i) y0[i] = 0.5f * std::cos((float) i * 0.05f);
        const float eff075 = 0.75f * (16.0f / 8.0f);
        y_ref075 = y0;
        for (int t = 0; t < n_tok; ++t) {
            std::vector<float> tmp(r, 0.0f);
            for (int k = 0; k < r; ++k)
                for (int i = 0; i < in_d; ++i) tmp[k] += x[(size_t) t * in_d + i] * A[(size_t) k * in_d + i];
            for (int o = 0; o < out_d; ++o) {
                float s = 0.0f;
                for (int k = 0; k < r; ++k) s += tmp[k] * B[(size_t) o * r + k];
                y_ref075[(size_t) t * out_d + o] += eff075 * s;
            }
        }

        float *dx = nullptr, *dy = nullptr;
        uint16_t* dx16 = nullptr;
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dx16, x16.size() * 2);
        cudaMalloc(&dy, y0.size() * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dx16, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice);

        std::vector<float> logits(4 * 256, 0.0f);
        for (int t = 0; t < 4; ++t)
            for (int e = 0; e < 256; ++e) logits[(size_t) t * 256 + e] = 10.0f - 0.05f * (float) e;
        float *d_log = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_log, logits.size() * 4);
        cudaMalloc(&d_ids, 4 * 8 * 4);
        cudaMalloc(&d_w, 4 * 8 * 4);

        cudaStream_t cs = nullptr;
        cudaStreamCreate(&cs);

        // Capture ONE single CUDA Graph containing BOTH LoRA decode_f32 + dynamic router_bias + topk!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal) == cudaSuccess, "cudaStreamBeginCapture");
        rt.apply_decode_f32(layer, LoraTarget::Q, dx, in_d, dy, out_d, n_tok, cs);
        rt.apply_router_bias(20, d_log, 4, 256, cs);
        native_router_topk(d_log, d_ids, d_w, 256, 8, 4, cs);
        check(cudaStreamEndCapture(cs, &graph) == cudaSuccess, "cudaStreamEndCapture");
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "cudaGraphInstantiate");

        std::vector<float> y_got(y0.size());
        std::vector<int32_t> h_ids(4 * 8);
        std::vector<float> h_w(4 * 8);

        // Phase A: Graph replay with scale=0.0 & router=off -> 0.000e+00 bit-exact LoRA, top0=0 router!
        cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_log, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        check(cudaGraphLaunch(exec, cs) == cudaSuccess, "cudaGraphLaunch phase A (off)");
        cudaStreamSynchronize(cs);
        cudaMemcpy(y_got.data(), dy, y_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * 4, cudaMemcpyDeviceToHost);
        double max_off = 0.0;
        for (size_t i = 0; i < y_got.size(); ++i) max_off = std::max(max_off, (double) std::fabs(y_got[i] - y0[i]));
        std::printf("[lora_router_test] graph_off max_abs=%.3e (gate == 0.0) router_top0=%d\n", max_off, h_ids[0]);
        check(max_off == 0.0, "CUDA-graph LoRA off is bit-exact 0.0");
        check(h_ids[0] == 0 && h_ids[1] == 1 && h_ids[2] == 2, "CUDA-graph router off preserves top-3 [0,1,2]");

        // Phase B: Hot-swap LoRA -> alpha:0.75 & Router -> mask 0,1,2 + boost 250@+20.0 (NO graph recapture!)
        double lora_us = 0.0, rtr_us = 0.0;
        check(rt.set_lora_scales_spec("alpha:0.75", cs, err, &lora_us), "hot-swap alpha:0.75");
        check(rt.set_router_mask_spec("20:0,1,2;20:250@+20.0", cs, err, &rtr_us), "hot-swap router mask+boost");
        cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_log, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        check(cudaGraphLaunch(exec, cs) == cudaSuccess, "cudaGraphLaunch phase B (on)");
        cudaStreamSynchronize(cs);
        cudaMemcpy(y_got.data(), dy, y_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_w.data(), d_w, h_w.size() * 4, cudaMemcpyDeviceToHost);

        double max_on = 0.0;
        for (size_t i = 0; i < y_got.size(); ++i) max_on = std::max(max_on, (double) std::fabs(y_got[i] - y_ref075[i]));
        int masked_hits = 0, boost_top0 = 0, nonfin = 0;
        for (int t = 0; t < 4; ++t) {
            if (h_ids[(size_t) t * 8] == 250) ++boost_top0;
            for (int k = 0; k < 8; ++k) {
                const int id = h_ids[(size_t) t * 8 + k];
                if (id == 0 || id == 1 || id == 2) ++masked_hits;
                if (!std::isfinite(h_w[(size_t) t * 8 + k])) ++nonfin;
            }
        }
        std::printf("[lora_router_test] graph_on max_abs=%.3e masked=%d/32 boost_top0=%d/4 nonfin=%d\n",
                    max_on, masked_hits, boost_top0, nonfin);
        check(max_on < 2e-3, "CUDA-graph hot-swapped LoRA alpha:0.75 parity");
        check(masked_hits == 0 && boost_top0 == 4 && nonfin == 0, "CUDA-graph hot-swapped router mask+boost");

        // Phase C: Prefill FP16 parity while hot-swapped to alpha:0.75
        cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        rt.apply_prefill_f16(layer, LoraTarget::Q, dx16, in_d, dy, out_d, n_tok, cs);
        cudaStreamSynchronize(cs);
        cudaMemcpy(y_got.data(), dy, y_got.size() * 4, cudaMemcpyDeviceToHost);
        double max_pf = 0.0;
        for (size_t i = 0; i < y_got.size(); ++i) max_pf = std::max(max_pf, (double) std::fabs(y_got[i] - y_ref075[i]));
        std::printf("[lora_router_test] prefill_f16 max_abs=%.3e (gate < 3e-3)\n", max_pf);
        check(max_pf < 3e-3, "prefill_f16 hot-swapped LoRA parity");

        // Phase D: Hot-swap back OFF inside the SAME CUDA graph -> bit-exact 0.0 + original router restored!
        check(rt.set_lora_scales_spec("off", cs, err, &lora_us), "hot-swap lora off");
        check(rt.set_router_mask_spec("off", cs, err, &rtr_us), "hot-swap router off");
        cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_log, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        check(cudaGraphLaunch(exec, cs) == cudaSuccess, "cudaGraphLaunch phase D (restored off)");
        cudaStreamSynchronize(cs);
        cudaMemcpy(y_got.data(), dy, y_got.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * 4, cudaMemcpyDeviceToHost);
        double max_back = 0.0;
        for (size_t i = 0; i < y_got.size(); ++i) max_back = std::max(max_back, (double) std::fabs(y_got[i] - y0[i]));
        check(max_back == 0.0, "CUDA-graph LoRA off restore bit-exact 0.0");
        check(h_ids[0] == 0 && h_ids[1] == 1 && h_ids[2] == 2, "CUDA-graph router off restore [0,1,2]");

        // Phase E: 100x Hot-Swap Latency Benchmark (gate < 50 us median)
        std::vector<double> l_lat, r_lat;
        l_lat.reserve(100);
        r_lat.reserve(100);
        for (int it = 0; it < 100; ++it) {
            double lu = 0.0, ru = 0.0;
            check(rt.set_lora_scales_spec((it & 1) ? "alpha:0.5" : "off", cs, err, &lu), "bench lora swap");
            check(rt.set_router_mask_spec((it & 1) ? "20:0,1,2;20:250@+2.0" : "off", cs, err, &ru), "bench router swap");
            l_lat.push_back(lu);
            r_lat.push_back(ru);
        }
        std::sort(l_lat.begin(), l_lat.end());
        std::sort(r_lat.begin(), r_lat.end());
        std::printf("[lora_router_test] 100x hot-swap latency: lora_p50=%.2f us lora_p99=%.2f us | router_p50=%.2f us router_p99=%.2f us (gate < 50 us)\n",
                    l_lat[50], l_lat[98], r_lat[50], r_lat[98]);
        check(l_lat[50] < 50.0, "LoRA hot-swap p50 < 50 us");
        check(r_lat[50] < 50.0, "Router hot-swap p50 < 50 us");

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_log); cudaFree(d_ids); cudaFree(d_w);
        cudaFree(dx); cudaFree(dx16); cudaFree(dy);
        cudaStreamDestroy(cs);
        fs::remove_all(tmpd);
    }

    if (g_fails == 0) {
        std::puts("lora_router_test: PASS");
        return 0;
    }
    std::fprintf(stderr, "lora_router_test: %d FAIL(s)\n", g_fails);
    return 1;
}

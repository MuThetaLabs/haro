// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "haro/kernels/native_router.hpp"
#include "haro/kernels/haro_moe_adaptive_topp.hpp"
#include "haro/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace haro::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * 512; ids += (size_t) tk * 10; weights += (size_t) tk * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    // Top-K directly on logits (exp is monotonic; 1/sum_all cancels identically in top-K renorm).
    // Unrolled register mask avoids dynamic values[expert/32] local-memory spill!
#pragma unroll
    for (int i = 0; i < V; ++i) {
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
            ids[rank] = expert;
        }
        if (rank == lane) sel_logit = best;
    }
    // Softmax only over the K selected logits (8 expf instead of 256!)
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }
namespace {
std::atomic<bool> g_topp_enabled{false};
std::atomic<float> g_topp_thresh{0.90f};
std::atomic<int> g_topp_kmin{4};
unsigned long long* g_topp_stats_host = nullptr;
unsigned long long* g_topp_stats_dev = nullptr;

void ensure_topp_stats_buf() {
    if (g_topp_stats_host != nullptr) return;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;
    unsigned long long* h = nullptr;
    if (cudaHostAlloc(&h, 7 * sizeof(unsigned long long), cudaHostAllocMapped) == cudaSuccess && h != nullptr) {
        for (int i = 0; i < 7; ++i) h[i] = 0ULL;
        unsigned long long* d = nullptr;
        if (cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess && d != nullptr) {
            g_topp_stats_host = h;
            g_topp_stats_dev = d;
        } else {
            cudaFreeHost(h);
        }
    }
}

__global__ __launch_bounds__(32)
void haro_ri465_apply_topp_inplace_kernel(
    float* __restrict__ weights,
    int n_tokens,
    float p_thresh,
    int k_min,
    unsigned long long* __restrict__ stats_3)
{
    const int tok = blockIdx.x;
    const int lane = threadIdx.x;
    if (tok >= n_tokens) return;
    const int base = tok * 8;
    const float p = (lane < 8) ? weights[base + lane] : 0.0f;

    int kmin_c = k_min;
    if (kmin_c < 1) kmin_c = 1;
    if (kmin_c > 8) kmin_c = 8;

    float cum = p;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        const float n = __shfl_up_sync(0xFFFFFFFFu, cum, off);
        if (lane >= off && lane < 8) cum += n;
    }
    const float total = __shfl_sync(0xFFFFFFFFu, cum, 7);
    if (total <= 0.0f) return;

    const float prev_cum = __shfl_up_sync(0xFFFFFFFFu, cum, 1);
    const float cum_before = (lane == 0) ? 0.0f : prev_cum;
    const float target = p_thresh * total;
    const unsigned need_mask = __ballot_sync(0xFFFFFFFFu, (lane < 8) && (cum_before < target));
    int k_eff = __popc(need_mask);
    if (k_eff < kmin_c) k_eff = kmin_c;
    if (k_eff > 8) k_eff = 8;

    const float kept_sum = __shfl_sync(0xFFFFFFFFu, cum, k_eff - 1);
    if (kept_sum <= 0.0f) return;

    const float scale = total / kept_sum;
    if (lane < 8) {
        weights[base + lane] = (lane < k_eff) ? (p * scale) : 0.0f;
    }
    if (lane == 0 && stats_3 != nullptr) {
        atomicAdd(&stats_3[0], 1ULL);
        atomicAdd(&stats_3[1], static_cast<unsigned long long>(k_eff));
        atomicAdd(&stats_3[2], static_cast<unsigned long long>(8 - k_eff));
    }
}
}  // namespace

extern "C" void haro_moe_topp_set_config(int en, float p_thresh, int k_min) {
    const float pt = (p_thresh < 0.0f) ? 0.0f : ((p_thresh > 1.0f) ? 1.0f : p_thresh);
    const int km = haro::moe::topp::clamp_k_min(k_min);
    g_topp_thresh.store(pt, std::memory_order_relaxed);
    g_topp_kmin.store(km, std::memory_order_relaxed);
    g_topp_enabled.store(en != 0, std::memory_order_relaxed);
    if (en != 0 && pt < 1.0f) {
        ensure_topp_stats_buf();
    }
}

extern "C" int haro_moe_topp_is_enabled() {
    return g_topp_enabled.load(std::memory_order_relaxed) ? 1 : 0;
}

extern "C" float haro_moe_topp_get_thresh() {
    return g_topp_thresh.load(std::memory_order_relaxed);
}

extern "C" int haro_moe_topp_get_kmin() {
    return g_topp_kmin.load(std::memory_order_relaxed);
}

extern "C" void haro_moe_topp_get_stats(uint64_t* tokens_routed, uint64_t* experts_active, uint64_t* experts_skipped) {
    if (g_topp_stats_host != nullptr) {
        if (tokens_routed) *tokens_routed = static_cast<uint64_t>(g_topp_stats_host[0]);
        if (experts_active) *experts_active = static_cast<uint64_t>(g_topp_stats_host[1]);
        if (experts_skipped) *experts_skipped = static_cast<uint64_t>(g_topp_stats_host[2]);
    } else {
        if (tokens_routed) *tokens_routed = 0ULL;
        if (experts_active) *experts_active = 0ULL;
        if (experts_skipped) *experts_skipped = 0ULL;
    }
}

extern "C" void haro_moe_topp_get_plan_stats(
    uint64_t* groups_before, uint64_t* groups_after, uint64_t* groups_skipped, uint64_t* slabs_skipped) {
    if (g_topp_stats_host != nullptr) {
        if (groups_before) *groups_before = static_cast<uint64_t>(g_topp_stats_host[3]);
        if (groups_after) *groups_after = static_cast<uint64_t>(g_topp_stats_host[4]);
        if (groups_skipped) *groups_skipped = static_cast<uint64_t>(g_topp_stats_host[5]);
        if (slabs_skipped) *slabs_skipped = static_cast<uint64_t>(g_topp_stats_host[6]);
    } else {
        if (groups_before) *groups_before = 0ULL;
        if (groups_after) *groups_after = 0ULL;
        if (groups_skipped) *groups_skipped = 0ULL;
        if (slabs_skipped) *slabs_skipped = 0ULL;
    }
}

extern "C" unsigned long long* haro_moe_topp_plan_stats_dev_ptr() {
    return (g_topp_stats_dev != nullptr) ? (g_topp_stats_dev + 3) : nullptr;
}

extern "C" unsigned long long* haro_moe_topp_stats_dev_ptr() {
    return g_topp_stats_dev;
}

extern "C" void haro_moe_topp_reset_stats() {
    if (g_topp_stats_host != nullptr) {
        for (int i = 0; i < 7; ++i) g_topp_stats_host[i] = 0ULL;
    }
}

extern "C" int haro_moe_topp_run_selftest(char* out_json, int cap) {
    using namespace haro::moe::topp;
    Config cfg_off{};
    Config cfg_p1{};
    cfg_p1.enabled = true;
    cfg_p1.p_thresh = 1.0f;
    cfg_p1.k_min = 4;
    Config cfg_on{};
    cfg_on.enabled = true;
    cfg_on.p_thresh = 0.90f;
    cfg_on.k_min = 4;

    const float sharp[8] = {0.70f, 0.15f, 0.06f, 0.03f, 0.02f, 0.02f, 0.01f, 0.01f};
    const float unif[8] = {0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f, 0.125f};
    float out_p1[8] = {}, out_s[8] = {}, out_u[8] = {};
    const int k_p1 = resolve_k_eff_host(sharp, cfg_p1, out_p1);
    const int k_s = resolve_k_eff_host(sharp, cfg_on, out_s);
    const int k_u = resolve_k_eff_host(unif, cfg_on, out_u);
    float max_diff_p1 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const float d = std::fabs(out_p1[i] - sharp[i]);
        if (d > max_diff_p1) max_diff_p1 = d;
    }
    float sum_s = 0.0f;
    for (int i = 0; i < 8; ++i) sum_s += out_s[i];
    const bool tail_zero = (out_s[4] == 0.0f && out_s[5] == 0.0f && out_s[6] == 0.0f && out_s[7] == 0.0f);
    const bool host_ok = (extra_scratch_bytes(cfg_off) == 0ULL) && (k_p1 == 8) && (max_diff_p1 == 0.0f)
                         && (k_s == 4) && tail_zero && (std::fabs(sum_s - 1.0f) < 1e-5f) && (k_u == 8);

    int plan_groups_before = 8;
    int plan_groups_after = k_s;
    int plan_groups_skipped = 8 - k_s;
    int plan_slabs_skipped = 8 - k_s;
    bool plan_skip_ok = (plan_groups_skipped > 0);
    bool gpu_checked = false;
    bool gpu_ok = true;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
        gpu_checked = true;
        float* d_in = nullptr;
        float* d_out = nullptr;
        int* d_keff = nullptr;
        int32_t* d_ids = nullptr;
        int32_t* d_res = nullptr;
        int32_t* d_plan = nullptr;
        unsigned long long* d_pstats = nullptr;
        int h_keff = 0;
        float h_out[8] = {};
        int32_t h_ids[8] = {3, 7, 11, 15, 19, 23, 27, 31};
        int32_t h_res[256];
        for (int i = 0; i < 256; ++i) h_res[i] = i;
        int32_t h_counts[4] = {};
        unsigned long long h_pstats[4] = {};
        if (cudaMalloc(&d_in, 8 * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_out, 8 * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&d_keff, sizeof(int)) == cudaSuccess &&
            cudaMalloc(&d_ids, 8 * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_res, 256 * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_plan, 256 * sizeof(int32_t)) == cudaSuccess &&
            cudaMalloc(&d_pstats, 4 * sizeof(unsigned long long)) == cudaSuccess) {
            cudaMemcpy(d_in, sharp, 8 * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ids, h_ids, 8 * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_res, h_res, 256 * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemset(d_plan, 0, 256 * sizeof(int32_t));
            cudaMemset(d_pstats, 0, 4 * sizeof(unsigned long long));
            const int lrc = launch_haro_ri465_router_topp_select(
                reinterpret_cast<uint64_t>(d_in),
                reinterpret_cast<uint64_t>(d_out),
                reinterpret_cast<uint64_t>(d_keff),
                1, 1, 0.90f, 4, 0);
            resident_plan_topp(d_ids, d_out, 8, 8, d_res, 256, nullptr, nullptr, 4096,
                               d_plan, 8, nullptr, 0, nullptr, nullptr, false, d_pstats);
            cudaMemcpy(h_out, d_out, 8 * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&h_keff, d_keff, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_counts, d_plan, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_pstats, d_pstats, 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
            cudaDeviceSynchronize();
            float gdiff = 0.0f;
            for (int i = 0; i < 8; ++i) {
                const float d = std::fabs(h_out[i] - out_s[i]);
                if (d > gdiff) gdiff = d;
            }
            plan_groups_before = (int)h_pstats[0];
            plan_groups_after = (int)h_counts[0];
            plan_groups_skipped = (int)h_pstats[2];
            plan_slabs_skipped = (int)h_pstats[3];
            plan_skip_ok = (plan_groups_before == 8 && plan_groups_after == 4 &&
                            h_counts[1] == 4 && plan_groups_skipped == 4 && plan_slabs_skipped == 4);
            gpu_ok = (lrc == 0) && (h_keff == 4) && (gdiff < 1e-6f) && plan_skip_ok;
        } else {
            gpu_ok = false;
        }
        cudaFree(d_in);
        cudaFree(d_out);
        cudaFree(d_keff);
        cudaFree(d_ids);
        cudaFree(d_res);
        cudaFree(d_plan);
        cudaFree(d_pstats);
    }

    const bool ok = host_ok && gpu_ok && plan_skip_ok;
    if (out_json && cap > 0) {
        std::snprintf(out_json, cap,
            "{\"pass\":%s,\"default_off_bytes\":0,\"p1_k_eff\":%d,\"p1_max_diff\":%.6f,"
            "\"sharp_k_eff\":%d,\"sharp_tail_zero\":%s,\"sharp_sum\":%.6f,\"uniform_k_eff\":%d,"
            "\"plan_groups_before\":%d,\"plan_groups_after\":%d,\"plan_groups_skipped\":%d,"
            "\"vram_slabs_skipped\":%d,\"gpu_checked\":%s,\"gpu_pass\":%s}",
            ok ? "true" : "false", k_p1, max_diff_p1, k_s, tail_zero ? "true" : "false",
            sum_s, k_u, plan_groups_before, plan_groups_after, plan_groups_skipped,
            plan_slabs_skipped, gpu_checked ? "true" : "false", gpu_ok ? "true" : "false");
    }
    return ok ? 0 : 1;
}

void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, n_tok < 8 ? n_tok : 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    if (g_topp_enabled.load(std::memory_order_relaxed)) {
        const float pt = g_topp_thresh.load(std::memory_order_relaxed);
        if (pt < 1.0f) {
            const int km = g_topp_kmin.load(std::memory_order_relaxed);
            haro_ri465_apply_topp_inplace_kernel<<<(unsigned) n_tok, 32u, 0u, static_cast<cudaStream_t>(stream)>>>(
                weights, n_tok, pt, km, g_topp_stats_dev);
        }
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// HARO_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, float margin, int lo, int hi,
                                 unsigned long long* __restrict__ stats) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int lane = (int) threadIdx.x;
    const float* l = logits + (size_t) t * 512;
    int32_t* id = ids + (size_t) t * 10;
    int32_t my[10];
    for (int r = 0; r < 10; ++r) my[r] = id[r];
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) before += res[my[r]] < 0;
    for (int r = lo; r <= hi && r < 10; ++r) {
        const int e = my[r];
        if (res[e] >= 0) continue;                      // already resident: uniform across the warp
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < 512; f += 32) {
            if (res[f] < 0) continue;
            bool used = false;
            for (int q = 0; q < 10; ++q) used |= my[q] == f;
            if (used) continue;
            if (l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0 && bi >= 0 && l[e] - bv <= margin) { my[r] = bi; ++swaps; }
        my[r] = __shfl_sync(0xffffffffu, my[r], 0);     // all lanes keep the same picked set
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < 10; ++r) after += res[my[r]] < 0;
    const int sw = __shfl_sync(0xffffffffu, swaps, 0);
    if (sw) {
        float m = -INFINITY;
        for (int r = 0; r < 10; ++r) m = fmaxf(m, l[my[r]]);
        float ex[10], sum = 0.0f;
        for (int r = 0; r < 10; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < 10; ++r) weights[(size_t) t * 10 + r] = ex[r] / sum;
    }
    if (lane == 0) {
        for (int r = 0; r < 10; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) sw);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
        }
    }
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}

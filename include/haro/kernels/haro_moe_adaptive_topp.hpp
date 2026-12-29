#pragma once
// haro_moe_adaptive_topp.hpp - RI-465 Adaptive Top-P MoE Expert Skipping (Dynamic k=8 -> 4..8).
//
// Strictly default-OFF header-only C++17/CUDA module:
//   CLI flags : --haro-moe-topp-skip 0|1
//               --haro-moe-topp-thresh 0.90
//               --haro-moe-topp-kmin 4
//               --haro-moe-topp-selftest
//   Env vars  : HARO_MOE_TOPP_SKIP=0, HARO_MOE_TOPP_THRESH=0.90, HARO_MOE_TOPP_KMIN=4
//
// Contracts:
//   - kDefaultOffBytes == 0ULL (zero extra memory when disabled or p_thresh >= 1.0f).
//   - When disabled or p_thresh >= 1.0f: bit-exact k=8 identity (0.0 max abs diff).
//   - When enabled and p_thresh < 1.0f: selects minimal k_eff in [k_min..8] with
//     cumulative top-8 probability >= p_thresh, zeros skipped tail weights, and
//     renormalizes kept weights to preserve exact sum.
//   - Single-warp zero-spill CUDA kernel using warp shuffle + __ballot_sync + __popc.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace haro::moe::topp {

inline constexpr uint64_t kDefaultOffBytes = 0ULL;
inline constexpr const char* kFlagEnable = "--haro-moe-topp-skip";
inline constexpr const char* kFlagThresh = "--haro-moe-topp-thresh";
inline constexpr const char* kFlagKMin = "--haro-moe-topp-kmin";
inline constexpr const char* kEnvEnable = "HARO_MOE_TOPP_SKIP";

inline constexpr int kTopKBase = 8;
inline constexpr int kDefaultKMin = 4;
inline constexpr float kDefaultThresh = 0.90f;

// Qwen4 MoE reference layer geometry (256 experts, D=2048, I=512, top-8 base).
inline constexpr int kQwen4NumExperts = 256;
inline constexpr int kQwen4HiddenDim = 2048;
inline constexpr int kQwen4InterDim = 512;

struct Config {
    bool enabled = false;       // Strictly default-OFF.
    float p_thresh = kDefaultThresh;
    int k_min = kDefaultKMin;
};

inline int clamp_k_min(int k_min) {
    if (k_min < 1) return 1;
    if (k_min > kTopKBase) return kTopKBase;
    return k_min;
}

inline uint64_t extra_scratch_bytes(const Config& cfg) {
    if (!cfg.enabled || cfg.p_thresh >= 1.0f) {
        return kDefaultOffBytes;
    }
    return kDefaultOffBytes;
}

inline bool env_flag_enabled() {
    const char* v = std::getenv(kEnvEnable);
    if (!v || v[0] == '\0') return false;
    return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0);
}

inline int resolve_k_eff_host(const float probs_sorted[kTopKBase], const Config& cfg, float out_weights[kTopKBase]) {
    if (!cfg.enabled || cfg.p_thresh >= 1.0f) {
        for (int i = 0; i < kTopKBase; ++i) {
            out_weights[i] = probs_sorted[i];
        }
        return kTopKBase;
    }

    const int kmin = clamp_k_min(cfg.k_min);
    float total = 0.0f;
    for (int i = 0; i < kTopKBase; ++i) {
        total += probs_sorted[i];
    }
    if (total <= 0.0f) {
        for (int i = 0; i < kTopKBase; ++i) {
            out_weights[i] = 0.0f;
        }
        return kTopKBase;
    }

    const float target = cfg.p_thresh * total;
    float cum = 0.0f;
    int needed = 0;
    for (int i = 0; i < kTopKBase; ++i) {
        if (cum < target) {
            ++needed;
        }
        cum += probs_sorted[i];
    }
    int k_eff = needed;
    if (k_eff < kmin) k_eff = kmin;
    if (k_eff > kTopKBase) k_eff = kTopKBase;

    float kept_sum = 0.0f;
    for (int i = 0; i < k_eff; ++i) {
        kept_sum += probs_sorted[i];
    }
    if (kept_sum <= 0.0f) {
        for (int i = 0; i < kTopKBase; ++i) {
            out_weights[i] = 0.0f;
        }
        return kTopKBase;
    }

    const float inv_sum = 1.0f / kept_sum;
    for (int i = 0; i < kTopKBase; ++i) {
        out_weights[i] = (i < k_eff) ? (probs_sorted[i] * inv_sum) : 0.0f;
    }
    return k_eff;
}

inline uint64_t active_expert_weight_bytes_bf16(int k_eff, int d = kQwen4HiddenDim, int inter = kQwen4InterDim) {
    // 3 matrices per expert: W_gate[I, D], W_up[I, D], W_down[D, I], BF16 (2 bytes).
    return static_cast<uint64_t>(k_eff) * 3ULL * static_cast<uint64_t>(d) * static_cast<uint64_t>(inter) * 2ULL;
}

}  // namespace haro::moe::topp

extern "C" {
void haro_moe_topp_set_config(int enabled, float p_thresh, int k_min);
int haro_moe_topp_is_enabled();
float haro_moe_topp_get_thresh();
int haro_moe_topp_get_kmin();
void haro_moe_topp_get_stats(uint64_t* tokens_routed, uint64_t* experts_active, uint64_t* experts_skipped);
void haro_moe_topp_get_plan_stats(uint64_t* groups_before, uint64_t* groups_after, uint64_t* groups_skipped, uint64_t* slabs_skipped);
unsigned long long* haro_moe_topp_plan_stats_dev_ptr();
unsigned long long* haro_moe_topp_stats_dev_ptr();
void haro_moe_topp_reset_stats();
int haro_moe_topp_run_selftest(char* out_json, int cap);
}

#ifdef __CUDACC__

__global__ __launch_bounds__(32)
inline void haro_ri465_router_topp_select_kernel(
    const float* __restrict__ probs_in,
    float* __restrict__ weights_out,
    int* __restrict__ k_eff_out,
    int n_tokens,
    int enabled,
    float p_thresh,
    int k_min)
{
    const int tok = blockIdx.x;
    const int lane = threadIdx.x;
    if (tok >= n_tokens) return;

    const int base = tok * 8;
    const float p = (lane < 8) ? probs_in[base + lane] : 0.0f;

    if (!enabled || p_thresh >= 1.0f) {
        if (lane < 8) {
            weights_out[base + lane] = p;
        }
        if (lane == 0) {
            k_eff_out[tok] = 8;
        }
        return;
    }

    int kmin_c = k_min;
    if (kmin_c < 1) kmin_c = 1;
    if (kmin_c > 8) kmin_c = 8;

    float cum = p;
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        const float n = __shfl_up_sync(0xFFFFFFFFu, cum, off);
        if (lane >= off && lane < 8) {
            cum += n;
        }
    }

    const float total = __shfl_sync(0xFFFFFFFFu, cum, 7);
    if (total <= 0.0f) {
        if (lane < 8) {
            weights_out[base + lane] = 0.0f;
        }
        if (lane == 0) {
            k_eff_out[tok] = 8;
        }
        return;
    }

    const float prev_cum = __shfl_up_sync(0xFFFFFFFFu, cum, 1);
    const float cum_before = (lane == 0) ? 0.0f : prev_cum;
    const float target = p_thresh * total;
    const unsigned need_mask = __ballot_sync(0xFFFFFFFFu, (lane < 8) && (cum_before < target));
    int k_eff = __popc(need_mask);
    if (k_eff < kmin_c) k_eff = kmin_c;
    if (k_eff > 8) k_eff = 8;

    const float kept_sum = __shfl_sync(0xFFFFFFFFu, cum, k_eff - 1);
    if (kept_sum <= 0.0f) {
        if (lane < 8) {
            weights_out[base + lane] = 0.0f;
        }
        if (lane == 0) {
            k_eff_out[tok] = 8;
        }
        return;
    }

    const float inv_sum = 1.0f / kept_sum;
    if (lane < 8) {
        weights_out[base + lane] = (lane < k_eff) ? (p * inv_sum) : 0.0f;
    }
    if (lane == 0) {
        k_eff_out[tok] = k_eff;
    }
}

extern "C" inline int launch_haro_ri465_router_topp_select(
    uint64_t probs_in_ptr,
    uint64_t weights_out_ptr,
    uint64_t k_eff_out_ptr,
    int n_tokens,
    int enabled,
    float p_thresh,
    int k_min,
    uint64_t stream_ptr)
{
    cudaError_t err = cudaSuccess;
    if (n_tokens <= 0 || !probs_in_ptr || !weights_out_ptr || !k_eff_out_ptr) {
        err = cudaErrorInvalidValue;
        goto cleanup;
    }
    haro_ri465_router_topp_select_kernel<<<n_tokens, 32, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const float*>(probs_in_ptr),
        reinterpret_cast<float*>(weights_out_ptr),
        reinterpret_cast<int*>(k_eff_out_ptr),
        n_tokens, enabled, p_thresh, k_min);
    err = cudaGetLastError();
cleanup:
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

#endif  // __CUDACC__

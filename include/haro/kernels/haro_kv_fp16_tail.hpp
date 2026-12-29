#pragma once
/*
 * haro_kv_fp16_tail.hpp - RI-462 Rolling FP16 Precision Tail Ahead of Haro TQT/Splat-KV.
 *
 * Strictly default-OFF (`--haro-kv-fp16-tail 0|1`, `HARO_KV_FP16_TAIL=0`, kDefaultOffBytes = 0ULL).
 * Maintains a rolling FP16/BF16 ring buffer of `tail_tokens` (default 1024 -> +20.000 MiB exact
 * for Qwen4-35B-A3B: 10 GQA layers x 2 (K+V) x 2 KV heads x 256 head_dim x 2 B x 1024 tokens).
 * Aged tokens (`pos >= tail_tokens`) flush cleanly into symmetric Q4/TQT 32-element groups
 * (16 B packed nibbles + 2 B FP16 scale = 18 B / 32 elems = 4.5 bpw) before overwrite.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

namespace haro {
namespace kv_tail {

constexpr uint64_t kDefaultOffBytes = 0ULL;
constexpr int kDefaultTailTokens = 1024;
constexpr int kQwen4GqaLayers = 10;
constexpr int kQwen4KvHeads = 2;
constexpr int kQwen4HeadDim = 256;
constexpr int kQ4GroupElems = 32;
constexpr int kQ4GroupBytes = 18;  /* 16 packed nibble bytes + 2 B FP16 scale */
constexpr int kQ4MaxMag = 7;

static inline uint64_t ring_bytes_for_config(
    int n_layers, int n_kv_heads, int head_dim, int tail_tokens, int elem_bytes = 2) {
    if (tail_tokens <= 0 || n_layers <= 0 || n_kv_heads <= 0 || head_dim <= 0 || elem_bytes <= 0) {
        return kDefaultOffBytes;
    }
    return static_cast<uint64_t>(n_layers) * 2ULL
         * static_cast<uint64_t>(n_kv_heads)
         * static_cast<uint64_t>(head_dim)
         * static_cast<uint64_t>(elem_bytes)
         * static_cast<uint64_t>(tail_tokens);
}

static inline int ring_slot_index(int64_t pos, int tail_tokens) {
    if (tail_tokens <= 0) return 0;
    if ((tail_tokens & (tail_tokens - 1)) == 0) {
        return static_cast<int>(pos & static_cast<int64_t>(tail_tokens - 1));
    }
    return static_cast<int>(pos % static_cast<int64_t>(tail_tokens));
}

struct Config {
    bool enabled = false;  /* strictly default-OFF */
    int tail_tokens = kDefaultTailTokens;
    int n_layers = kQwen4GqaLayers;
    int n_kv_heads = kQwen4KvHeads;
    int head_dim = kQwen4HeadDim;

    uint64_t allocated_bytes() const {
        if (!enabled) return kDefaultOffBytes;
        return ring_bytes_for_config(n_layers, n_kv_heads, head_dim, tail_tokens, 2);
    }
};

static inline void quantize_q4_group_host(
    const float* x32, uint8_t* out18, float scale_f32, uint16_t scale_f16_bits) {
    const float inv_s = (scale_f32 > 0.0f) ? (1.0f / scale_f32) : 0.0f;
    uint8_t codes[32];
    for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(rintf(x32[i] * inv_s));
        if (q > kQ4MaxMag) q = kQ4MaxMag;
        if (q < -kQ4MaxMag) q = -kQ4MaxMag;
        codes[i] = static_cast<uint8_t>(q + kQ4MaxMag);
    }
    for (int b = 0; b < 16; ++b) {
        out18[b] = static_cast<uint8_t>((codes[b * 2] & 0x0Fu) | ((codes[b * 2 + 1] & 0x0Fu) << 4));
    }
    out18[16] = static_cast<uint8_t>(scale_f16_bits & 0xFFu);
    out18[17] = static_cast<uint8_t>((scale_f16_bits >> 8) & 0xFFu);
}

#ifdef __CUDACC__
static __device__ __forceinline__ float haro_kv_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__global__ __launch_bounds__(128)
void haro_ri462_kv_ring_append_flush_q4_kernel(
    const __half* __restrict__ K_new,
    const __half* __restrict__ V_new,
    __half* __restrict__ Ring_K,
    __half* __restrict__ Ring_V,
    uint8_t* __restrict__ Q4_K,
    uint8_t* __restrict__ Q4_V,
    int64_t pos,
    int64_t max_aged_tokens,
    int tail_tokens,
    int n_kv_heads,
    int head_dim)
{
    __shared__ uint8_t s_qk[4][32];
    __shared__ uint8_t s_qv[4][32];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups_per_head = head_dim >> 5;
    const int n_total_groups = n_kv_heads * groups_per_head;
    const int g_idx = (blockIdx.x << 2) + warp_id;
    if (g_idx >= n_total_groups) return;

    const int head = g_idx / groups_per_head;
    const int grp = g_idx - head * groups_per_head;
    const int d_off = grp << 5;
    const size_t new_off = static_cast<size_t>(head) * static_cast<size_t>(head_dim) + static_cast<size_t>(d_off) + static_cast<size_t>(lane);

    const int slot = ((tail_tokens & (tail_tokens - 1)) == 0)
        ? static_cast<int>(pos & static_cast<int64_t>(tail_tokens - 1))
        : static_cast<int>(pos % static_cast<int64_t>(tail_tokens));
    const size_t ring_off = (static_cast<size_t>(head) * static_cast<size_t>(tail_tokens) + static_cast<size_t>(slot)) * static_cast<size_t>(head_dim)
                          + static_cast<size_t>(d_off) + static_cast<size_t>(lane);

    if (pos >= static_cast<int64_t>(tail_tokens)) {
        const float ak = __half2float(Ring_K[ring_off]);
        const float av = __half2float(Ring_V[ring_off]);
        const float amax_k = haro_kv_warp_max_f32(fabsf(ak));
        const float amax_v = haro_kv_warp_max_f32(fabsf(av));
        const __half sck_h = __float2half((amax_k > 0.0f) ? (amax_k / 7.0f) : 0.0f);
        const __half scv_h = __float2half((amax_v > 0.0f) ? (amax_v / 7.0f) : 0.0f);
        const float sck_f = __half2float(sck_h);
        const float scv_f = __half2float(scv_h);
        const float inv_k = (sck_f > 0.0f) ? (1.0f / sck_f) : 0.0f;
        const float inv_v = (scv_f > 0.0f) ? (1.0f / scv_f) : 0.0f;
        int qk = static_cast<int>(rintf(ak * inv_k));
        int qv = static_cast<int>(rintf(av * inv_v));
        if (qk > 7) qk = 7; if (qk < -7) qk = -7;
        if (qv > 7) qv = 7; if (qv < -7) qv = -7;
        s_qk[warp_id][lane] = static_cast<uint8_t>(qk + 7);
        s_qv[warp_id][lane] = static_cast<uint8_t>(qv + 7);
        __syncwarp();

        const int64_t aged_pos = pos - static_cast<int64_t>(tail_tokens);
        if (aged_pos < max_aged_tokens) {
            const size_t q_base = (((static_cast<size_t>(head) * static_cast<size_t>(max_aged_tokens)) + static_cast<size_t>(aged_pos))
                                * static_cast<size_t>(groups_per_head) + static_cast<size_t>(grp)) * 18u;
            if (lane < 16) {
                Q4_K[q_base + lane] = static_cast<uint8_t>((s_qk[warp_id][lane * 2] & 0x0Fu) | ((s_qk[warp_id][lane * 2 + 1] & 0x0Fu) << 4));
                Q4_V[q_base + lane] = static_cast<uint8_t>((s_qv[warp_id][lane * 2] & 0x0Fu) | ((s_qv[warp_id][lane * 2 + 1] & 0x0Fu) << 4));
            }
            if (lane == 0) {
                const uint16_t uk = *reinterpret_cast<const uint16_t*>(&sck_h);
                const uint16_t uv = *reinterpret_cast<const uint16_t*>(&scv_h);
                Q4_K[q_base + 16] = static_cast<uint8_t>(uk & 0xFFu);
                Q4_K[q_base + 17] = static_cast<uint8_t>((uk >> 8) & 0xFFu);
                Q4_V[q_base + 16] = static_cast<uint8_t>(uv & 0xFFu);
                Q4_V[q_base + 17] = static_cast<uint8_t>((uv >> 8) & 0xFFu);
            }
        }
    }

    Ring_K[ring_off] = K_new[new_off];
    Ring_V[ring_off] = V_new[new_off];
}
#endif

}  /* namespace kv_tail */
}  /* namespace haro */

extern "C" int haro_kv_tail_run_selftest(char* out_json, int cap);

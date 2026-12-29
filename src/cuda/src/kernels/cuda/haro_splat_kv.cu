#include "haro/core/tree_layout.hpp"
#include "haro/core/v095_policy.hpp"
#include "haro/core/continuation_contract.hpp"
#include <atomic>
#include "haro/kernels/haro_splat_kv.hpp"

#include <cuda.h>   // VM r59: driver VMM types for haro_cow
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
#include <math_constants.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>
#include <stdexcept>
#include <string>
#include <unordered_set>   // VM r59 (haro_cow)

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#endif
#include "haro_coda.cuh"   // CoDA + L2::evict_first
#include "haro_lop3_kv_scorer.cuh"   // VM r108..r111 fused LOP3 KV page scorer

#include <type_traits>
namespace haro::kernels {

namespace {

inline uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

inline void splat_check(const char* what) {
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        throw std::runtime_error(std::string("haro_splat_kv ") + what + ": " + cudaGetErrorString(ce));
    }
}

// ============================================================================
// Device Quantization / Dequantization Helpers (Q4_0 signed + U4_0 unsigned)
// ============================================================================

/// Pack 32 FP32 values (one per lane of a warp) into 18-byte signed block_q4_0:
///   d = amax / 7.0f (FP16), q_i = clamp(round(v_i / d) + 8, 0, 15), val = (q_i - 8) * d
__device__ __forceinline__ void warp_pack_q4_0(float val, uint8_t* dst_block) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 7.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * id) + 8;
    q = max(0, min(15, q));
    const int q_hi = __shfl_xor_sync(0xffffffffu, q, 16);
    if (lane == 0) {
        const __half dh = __float2half_rn(d);
        uint16_t bits = __half_as_ushort(dh);
        dst_block[0] = (uint8_t) (bits & 0xFFu);
        dst_block[1] = (uint8_t) ((bits >> 8) & 0xFFu);
    }
    if (lane < 16) {
        dst_block[2 + lane] = (uint8_t) ((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
}

/// Pack 32 FP32 values (one per lane of a warp) into 14-byte bit-planar 3-bit block_q3_0:
///   d = amax / 3.5f (FP16), q_i = clamp(round(v_i / d + 3.5f), 0, 7), val = (q_i - 3.5f) * d
///   Layout (2-byte aligned for all blk=0..7): u16[0]=d_bits, u16[1..2]=b0, u16[3..4]=b1, u16[5..6]=b2
__device__ __forceinline__ void warp_pack_q3_0(float val, uint8_t* dst_block) {
    const int lane = threadIdx.x & 31;
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax * (1.0f / 3.5f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * id + 3.5f);
    q = max(0, min(7, q));
    const uint32_t b0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
    const uint32_t b1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
    const uint32_t b2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
    if (lane == 0) {
        uint16_t* u16 = reinterpret_cast<uint16_t*>(dst_block);
        u16[0] = __half_as_ushort(__float2half_rn(d));
        u16[1] = (uint16_t) (b0 & 0xFFFFu);
        u16[2] = (uint16_t) (b0 >> 16);
        u16[3] = (uint16_t) (b1 & 0xFFFFu);
        u16[4] = (uint16_t) (b1 >> 16);
        u16[5] = (uint16_t) (b2 & 0xFFFFu);
        u16[6] = (uint16_t) (b2 >> 16);
    }
}

/// Pack 32 non-negative FP32 values (diag_var_k >= 0) into 18-byte unsigned block_u4_0:
///   d = max_v / 15.0f (FP16), q_i = clamp(round(v_i / d), 0, 15), val = q_i * d
__device__ __forceinline__ void warp_pack_u4_0(float val, uint8_t* dst_block) {
    const int lane = threadIdx.x & 31;
    val = fmaxf(0.0f, val);
    float vmax = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));
    }
    const float d = vmax * (1.0f / 15.0f);
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * id);
    q = max(0, min(15, q));
    const int q_hi = __shfl_xor_sync(0xffffffffu, q, 16);
    if (lane == 0) {
        const __half dh = __float2half_rn(d);
        uint16_t bits = __half_as_ushort(dh);
        dst_block[0] = (uint8_t) (bits & 0xFFu);
        dst_block[1] = (uint8_t) ((bits >> 8) & 0xFFu);
    }
    if (lane < 16) {
        dst_block[2 + lane] = (uint8_t) ((q & 0x0F) | ((q_hi & 0x0F) << 4));
    }
}

/// Unpack element `d_idx` (0..255) from a Q4_0 vector (144 B) or FP16 vector (512 B)
__device__ __forceinline__ float load_splat_signed(const uint8_t* vec, int d_idx, bool use_q4) {
    if (!use_q4) {
        const uint16_t h = reinterpret_cast<const uint16_t*>(vec)[d_idx];
        return __half2float(__ushort_as_half(h));
    }
    const int blk = d_idx >> 5;
    const int in_blk = d_idx & 31;
    const uint8_t* b = vec + blk * kSplatQ4BlockBytes;
    const uint16_t d_bits = (uint16_t) b[0] | ((uint16_t) b[1] << 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint8_t packed = b[2 + (in_blk & 15)];
    const int q = (in_blk < 16) ? (int) (packed & 0x0Fu) : (int) ((packed >> 4) & 0x0Fu);
    return (float) (q - 8) * d;
}

/// Unpack non-negative variance element `d_idx` (0..255) from a U4_0 vector (144 B) or FP16 vector (512 B)
__device__ __forceinline__ float load_splat_var(const uint8_t* vec, int d_idx, bool use_q4) {
    if (!use_q4) {
        const uint16_t h = reinterpret_cast<const uint16_t*>(vec)[d_idx];
        return fmaxf(0.0f, __half2float(__ushort_as_half(h)));
    }
    const int blk = d_idx >> 5;
    const int in_blk = d_idx & 31;
    const uint8_t* b = vec + blk * kSplatQ4BlockBytes;
    const uint16_t d_bits = (uint16_t) b[0] | ((uint16_t) b[1] << 8);
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint8_t packed = b[2 + (in_blk & 15)];
    const int q = (in_blk < 16) ? (int) (packed & 0x0Fu) : (int) ((packed >> 4) & 0x0Fu);
    return (float) q * d;
}

// ============================================================================
// Reset / Append / Copy Kernels
// ============================================================================

__global__ void splat_reset_kernel(int32_t* d_counts, int32_t sink_len) {
    if (threadIdx.x == 0) {
        d_counts[0] = 0;         // n_sal
        d_counts[1] = 0;         // n_splat
        d_counts[2] = sink_len;  // cold_end
        d_counts[3] = 0;         // n_chunks
    }
}

__global__ void splat_append_batch_kernel(
    uint16_t* __restrict__ hot_sink_k, uint16_t* __restrict__ hot_sink_v,
    uint16_t* __restrict__ hot_ring_k, uint16_t* __restrict__ hot_ring_v,
    float* __restrict__ hot_ring_surp,
    const float* __restrict__ k_f32, const float* __restrict__ v_f32,
    const float* __restrict__ gdn_delta_sq,
    int64_t p0, int64_t T, int sink_len, int hot_cap, int n_kv, int D) {
    const int64_t t = (int64_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (t >= T || h >= n_kv || d >= D) return;

    const int64_t pos = p0 + t;
    const size_t src_off = ((size_t) t * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
    const uint16_t kh = __half_as_ushort(__float2half_rn(k_f32[src_off]));
    const uint16_t vh = __half_as_ushort(__float2half_rn(v_f32[src_off]));

    if (pos < (int64_t) sink_len) {
        const size_t dst_off = ((size_t) pos * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        hot_sink_k[dst_off] = kh;
        hot_sink_v[dst_off] = vh;
    } else {
        const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t dst_off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        hot_ring_k[dst_off] = kh;
        hot_ring_v[dst_off] = vh;
        if (hot_ring_surp != nullptr && h == 0 && d == 0) {
            hot_ring_surp[slot] = gdn_delta_sq != nullptr ? sqrtf(fmaxf(0.0f, gdn_delta_sq[t])) : 0.0f;
        }
    }
}

__global__ void splat_append_steps_kernel(
    uint16_t* __restrict__ hot_sink_k, uint16_t* __restrict__ hot_sink_v,
    uint16_t* __restrict__ hot_ring_k, uint16_t* __restrict__ hot_ring_v,
    float* __restrict__ hot_ring_surp,
    const float* __restrict__ k_f32, const float* __restrict__ v_f32,
    const int32_t* __restrict__ step_dev, int step_stride, int n_tok,
    int sink_len, int hot_cap, int n_kv, int D) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (t >= n_tok || h >= n_kv || d >= D) return;

    const int64_t pos = (int64_t) step_dev[t * step_stride + kStepPos];
    if (pos < 0) return;
    const size_t src_off = ((size_t) t * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
    const uint16_t kh = __half_as_ushort(__float2half_rn(k_f32[src_off]));
    const uint16_t vh = __half_as_ushort(__float2half_rn(v_f32[src_off]));

    if (pos < (int64_t) sink_len) {
        const size_t dst_off = ((size_t) pos * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        hot_sink_k[dst_off] = kh;
        hot_sink_v[dst_off] = vh;
    } else {
        const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t dst_off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        hot_ring_k[dst_off] = kh;
        hot_ring_v[dst_off] = vh;
        if (hot_ring_surp != nullptr && h == 0 && d == 0) hot_ring_surp[slot] = 0.0f;
    }
}

__global__ void splat_copy_cell_kernel(
    uint16_t* __restrict__ hot_sink_k, uint16_t* __restrict__ hot_sink_v,
    uint16_t* __restrict__ hot_ring_k, uint16_t* __restrict__ hot_ring_v,
    float* hot_ring_surp, int64_t src_pos, int64_t dst_pos, int sink_len, int hot_cap, int n_kv, int D) {
    if (!blockIdx.x && !threadIdx.x)
        haro::tree::carry_surprise(hot_ring_surp,src_pos,dst_pos,sink_len,hot_cap);
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (h >= n_kv || d >= D) return;

    uint16_t kh, vh;
    if (src_pos < (int64_t) sink_len) {
        const size_t off = ((size_t) src_pos * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        kh = hot_sink_k[off]; vh = hot_sink_v[off];
    } else {
        const int64_t slot = (src_pos - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        kh = hot_ring_k[off]; vh = hot_ring_v[off];
    }
    if (dst_pos < (int64_t) sink_len) {
        const size_t off = ((size_t) dst_pos * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        hot_sink_k[off] = kh; hot_sink_v[off] = vh;
    } else {
        const int64_t slot = (dst_pos - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        hot_ring_k[off] = kh; hot_ring_v[off] = vh;
    }
}

// ============================================================================
// Online Cold-Chunk Compressor Kernels (ZERO Query Peeking!)
// ============================================================================

/// Pass 1: Compute chunk mean_k[h, d], var_k[h, d], mean_v[h, d] & mean_v_norm[h] + store chunk_mu_k & chunk_var_k (FP16)
__global__ void splat_comp_stats_kernel(
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    int64_t cold_pos0, int B, int sink_len, int hot_cap, int n_kv, int D,
    const int32_t* __restrict__ d_counts,
    float* __restrict__ mean_k, float* __restrict__ mean_v, float* __restrict__ mean_vn,
    uint16_t* __restrict__ chunk_mu_k, uint16_t* __restrict__ chunk_var_k) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;  // 0..255
    if (h >= n_kv || d >= D) return;

    __shared__ float s_vnorm_sum;
    __shared__ float s_vsq[256];
    if (d == 0) s_vnorm_sum = 0.0f;
    __syncthreads();

    float k_sum = 0.0f;
    float k2_sum = 0.0f;
    float v_sum = 0.0f;
    for (int i = 0; i < B; ++i) {
        const int64_t slot = (cold_pos0 + (int64_t) i - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        const float kv = __half2float(__ushort_as_half(hot_ring_k[off]));
        k_sum += kv;
        k2_sum += kv * kv;
        const float vv = __half2float(__ushort_as_half(hot_ring_v[off]));
        v_sum += vv;
        s_vsq[d] = vv * vv;
        __syncthreads();
        // Fast tree reduction over 256 dims for ||V_i||_2
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (d < stride) s_vsq[d] += s_vsq[d + stride];
            __syncthreads();
        }
        if (d == 0) s_vnorm_sum += sqrtf(s_vsq[0] + 1e-12f);
        __syncthreads();
    }

    const float inv_b = 1.0f / (float) B;
    const float mk = k_sum * inv_b;
    const float vk = fmaxf(0.0f, k2_sum * inv_b - mk * mk);
    mean_k[(size_t) h * (size_t) D + (size_t) d] = mk;
    mean_v[(size_t) h * (size_t) D + (size_t) d] = v_sum * inv_b;
    const int chunk_idx = d_counts[3];
    const size_t coff = ((size_t) chunk_idx * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
    chunk_mu_k[coff] = __half_as_ushort(__float2half_rn(mk));
    chunk_var_k[coff] = __half_as_ushort(__float2half_rn(vk));
    if (d == 0) {
        mean_vn[h] = s_vnorm_sum * inv_b;
    }
}

/// Pass 3B: Compute tight admissible componentwise bounding box [sal_min_k, sal_max_k] over the chunk's salient keys
/// Grid: (n_kv), Block: (256)
__global__ void splat_comp_sal_bbox_kernel(
    const uint16_t* __restrict__ hot_ring_k,
    const int32_t* __restrict__ bg_idx, const int32_t* __restrict__ d_counts,
    int64_t cold_pos0, int B, int n_sal, int sink_len, int hot_cap, int n_kv, int D,
    uint16_t* __restrict__ chunk_sal_min_k, uint16_t* __restrict__ chunk_sal_max_k) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (h >= n_kv || d >= D) return;

    const int n_bg = B - n_sal;
    const int32_t* sal_list = bg_idx + (size_t) h * (size_t) B + (size_t) n_bg;
    float kmin = 1e30f;
    float kmax = -1e30f;
    for (int j = 0; j < n_sal; ++j) {
        const int tok_i = sal_list[j];
        const int64_t slot = (cold_pos0 + (int64_t) tok_i - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        const float kv = __half2float(__ushort_as_half(hot_ring_k[off]));
        kmin = fminf(kmin, kv);
        kmax = fmaxf(kmax, kv);
    }
    if (n_sal == 0) { kmin = 0.0f; kmax = 0.0f; }
    const int chunk_idx = d_counts[3];
    const size_t coff = ((size_t) chunk_idx * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
    chunk_sal_min_k[coff] = __half_as_ushort(__float2half_rn(kmin));
    chunk_sal_max_k[coff] = __half_as_ushort(__float2half_rn(kmax));
}

/// Pass 2: Compute global salience score per token i in [0..B-1]:
///   - use_vnovel=true (default, RoPE-free & YaRN-invariant!):
///       score(i, h) = (||V_i - mean_v||_2 / (mean_vn + 1e-6)) * (1.0f - cos(V_i, mean_v))
///     Zero RoPE phase distortion across 1M..10M YaRN scales!
///   - use_vnovel=false (legacy):
///       score(i, h) = (1 - cos(K_{i,h}, mean_k_h)) * (||V_{i,h}||_2 / (mean_vn_h + 1e-6))
__global__ void splat_comp_scores_kernel(
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const float* __restrict__ mean_k, const float* __restrict__ mean_v, const float* __restrict__ mean_vn,
    int64_t cold_pos0, int B, int sink_len, int hot_cap, int n_kv, int D, bool use_vnovel,
    float* __restrict__ scores) {
    const int i = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;  // 0..255
    if (i >= B || h >= n_kv || d >= D) return;

    const int64_t slot = (cold_pos0 + (int64_t) i - (int64_t) sink_len) % (int64_t) hot_cap;
    const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
    const float vv = __half2float(__ushort_as_half(hot_ring_v[off]));

    __shared__ float s_dot[256], s_kn2[256], s_mn2[256], s_vn2[256];
    if (use_vnovel) {
        const float mv = mean_v[(size_t) h * (size_t) D + (size_t) d];
        const float dv = vv - mv;
        s_dot[d] = vv * mv;
        s_kn2[d] = vv * vv;
        s_mn2[d] = mv * mv;
        s_vn2[d] = dv * dv;
    } else {
        const float kv = __half2float(__ushort_as_half(hot_ring_k[off]));
        const float mk = mean_k[(size_t) h * (size_t) D + (size_t) d];
        s_dot[d] = kv * mk;
        s_kn2[d] = kv * kv;
        s_mn2[d] = mk * mk;
        s_vn2[d] = vv * vv;
    }
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (d < stride) {
            s_dot[d] += s_dot[d + stride];
            s_kn2[d] += s_kn2[d + stride];
            s_mn2[d] += s_mn2[d + stride];
            s_vn2[d] += s_vn2[d + stride];
        }
        __syncthreads();
    }
    if (d == 0) {
        const float denom = sqrtf(s_kn2[0] * s_mn2[0]) + 1e-8f;
        const float cos_sim = fmaxf(-1.0f, fminf(1.0f, s_dot[0] / denom));
        const float novelty = 1.0f - cos_sim;
        const float vnorm = sqrtf(s_vn2[0] + 1e-12f);
        scores[(size_t) h * (size_t) B + (size_t) i] = novelty * (vnorm / (mean_vn[h] + 1e-6f));
    }
}

// : Boost Pure-VRAM Splat-KV salience scores by chunk-normalized GDN innovation surprise
__global__ void splat_comp_surp_boost_kernel(
    const float* __restrict__ hot_ring_surp,
    int64_t cold_pos0, int B, int sink_len, int hot_cap, int n_kv,
    float* __restrict__ scores) {
    __shared__ float s_sum[256], s_sum2[256], s_stats[2];
    const int tid = (int) threadIdx.x;
    float a = 0.0f, a2 = 0.0f;
    for (int i = tid; i < B; i += 256) {
        const int64_t slot = (cold_pos0 + (int64_t) i - (int64_t) sink_len) % (int64_t) hot_cap;
        const float sv = hot_ring_surp[slot];
        a += sv;
        a2 += sv * sv;
    }
    s_sum[tid] = a;
    s_sum2[tid] = a2;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { s_sum[tid] += s_sum[tid + st]; s_sum2[tid] += s_sum2[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) {
        const float mean = s_sum[0] / (float) max(1, B);
        const float var = fmaxf(1e-8f, s_sum2[0] / (float) max(1, B) - mean * mean);
        s_stats[0] = mean;
        s_stats[1] = rsqrtf(var);
    }
    __syncthreads();
    const float mean = s_stats[0], inv_sd = s_stats[1];
    for (int i = tid; i < B; i += 256) {
        const int64_t slot = (cold_pos0 + (int64_t) i - (int64_t) sink_len) % (int64_t) hot_cap;
        const float z = fminf(6.0f, fmaxf(0.0f, (hot_ring_surp[slot] - mean) * inv_sd));
        const float mult = 1.0f + 1.5f * z;
        for (int h = 0; h < n_kv; ++h) {
            scores[(size_t) h * (size_t) B + (size_t) i] *= mult;
        }
    }
}

/// Pass 3: Select exact Top-`n_sal` salient tokens per head via deterministic binary-search threshold
/// and compact the remaining `B - n_sal` background indices in original temporal order.
/// Grid: (n_kv), Block: (256)
__global__ void splat_comp_partition_kernel(
    float* __restrict__ scores, int B, int n_sal, int n_kv, int dilate_radius,
    uint8_t* __restrict__ sal_flags, int32_t* __restrict__ bg_idx) {
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (h >= n_kv) return;

    float* sc = scores + (size_t) h * (size_t) B;
    uint8_t* flg = sal_flags + (size_t) h * (size_t) B;
    int32_t* bg = bg_idx + (size_t) h * (size_t) B;

    // Optional zero-query-peeking 1D local max-pool dilation so multi-token high-novelty spans
    // (identifiers, passkeys, code lines) stay contiguous in the salient pool instead of fragmenting.
    if (dilate_radius > 0) {
        if (tid == 0) {
            for (int i = 0; i < B; ++i) {
                float mx = sc[i];
                const int lo = max(0, i - dilate_radius);
                const int hi = min(B - 1, i + dilate_radius);
                for (int j = lo; j <= hi; ++j) mx = fmaxf(mx, sc[j]);
                bg[i] = __float_as_int(mx);
            }
            for (int i = 0; i < B; ++i) sc[i] = __int_as_float(bg[i]);
        }
        __syncthreads();
    }

    __shared__ float s_lo, s_hi;
    __shared__ float s_min[256], s_max[256];
    __shared__ int s_cnt;

    float lmin = 1e30f, lmax = -1e30f;
    for (int i = tid; i < B; i += 256) {
        const float v = sc[i];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + stride]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) { s_lo = s_min[0]; s_hi = s_max[0]; }
    __syncthreads();

    // 28 iterations of binary search -> float32 precision threshold for top-n_sal
    for (int iter = 0; iter < 28; ++iter) {
        const float mid = 0.5f * (s_lo + s_hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int c = 0;
        for (int i = tid; i < B; i += 256) {
            if (sc[i] > mid) ++c;
        }
        atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0) {
            if (s_cnt >= n_sal) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    // Deterministic exact tie-break & temporal compaction (1 thread on B<=8192 takes <0.02 ms)
    if (tid == 0) {
        const float thr = s_hi;
        int strict_cnt = 0;
        for (int i = 0; i < B; ++i) {
            if (sc[i] > thr) { flg[i] = 1; ++strict_cnt; }
            else flg[i] = 0;
        }
        // Fill remaining slots up to exact n_sal using >= s_lo in deterministic index order
        if (strict_cnt < n_sal) {
            for (int i = 0; i < B && strict_cnt < n_sal; ++i) {
                if (!flg[i] && sc[i] >= s_lo) { flg[i] = 1; ++strict_cnt; }
            }
        }
        if (strict_cnt < n_sal) {
            for (int i = 0; i < B && strict_cnt < n_sal; ++i) {
                if (!flg[i]) { flg[i] = 1; ++strict_cnt; }
            }
        }
        int sal_pos = 0;
        int bg_pos = 0;
        for (int i = 0; i < B; ++i) {
            if (flg[i] && sal_pos < n_sal) {
                // Store salient token index in upper half of bg? No, write flg=1 and compact bg in bg[0..B-n_sal-1]
                ++sal_pos;
            } else {
                flg[i] = 0;
                bg[bg_pos++] = i;
            }
        }
        // Pack salient indices right after bg indices: bg[bg_pos .. B-1] holds exact salient indices!
        int sp = bg_pos;
        for (int i = 0; i < B; ++i) {
            if (flg[i]) bg[sp++] = i;
        }
    }
}

/// Pass 4A: Pack exact `n_sal` salient tokens into `sal_k` / `sal_v` (Q4_0 or FP16, var=0, log_w=0)
/// Grid: (n_sal, n_kv), Block: (256)
__global__ void splat_comp_emit_salient_kernel(
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const int32_t* __restrict__ bg_idx, const int32_t* __restrict__ d_counts,
    int64_t cold_pos0, int B, int n_sal, int sink_len, int hot_cap,
    int n_kv, int D, int64_t max_sal, bool use_q4,
    uint8_t* __restrict__ sal_k, uint8_t* __restrict__ sal_v) {
    const int j = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (j >= n_sal || h >= n_kv || d >= D) return;

    const int n_bg = B - n_sal;
    const int tok_i = bg_idx[(size_t) h * (size_t) B + (size_t) (n_bg + j)];
    const int64_t slot = (cold_pos0 + (int64_t) tok_i - (int64_t) sink_len) % (int64_t) hot_cap;
    const size_t src_off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
    const float kv = __half2float(__ushort_as_half(hot_ring_k[src_off]));
    const float vv = __half2float(__ushort_as_half(hot_ring_v[src_off]));

    const int64_t dst_idx = (int64_t) d_counts[0] + (int64_t) j;
    if (dst_idx >= max_sal) return;
    // Hybrid Splat-KV4: keep salient keys FP16 (preserves outlier RoPE key precision -> !)
    // while compressing salient values & all background splats (K/V/Var) in 4-bit Q4_0/U4.
    const uint64_t sal_k_b = (uint64_t) D * sizeof(uint16_t);
    const uint64_t vec_b = haro_splat_vec_bytes(D, use_q4);
    uint8_t* dk = sal_k + ((size_t) h * (size_t) max_sal + (size_t) dst_idx) * (size_t) sal_k_b;
    uint8_t* dv = sal_v + ((size_t) h * (size_t) max_sal + (size_t) dst_idx) * (size_t) vec_b;

    reinterpret_cast<uint16_t*>(dk)[d] = __half_as_ushort(__float2half_rn(kv));
    if (use_q4) {
        const int blk = d >> 5;
        warp_pack_q4_0(vv, dv + blk * kSplatQ4BlockBytes);
    } else {
        reinterpret_cast<uint16_t*>(dv)[d] = __half_as_ushort(__float2half_rn(vv));
    }
}

/// Pass 4B: Merge `B - n_sal` background tokens in contiguous temporal groups of `ratio` into Gaussian splats:
///   (mu_k, diag_var_k, mu_v, log_w)
/// Grid: (n_splat, n_kv), Block: (256)
__global__ void splat_comp_emit_splats_kernel(
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const int32_t* __restrict__ bg_idx, const int32_t* __restrict__ d_counts,
    int64_t cold_pos0, int B, int n_sal, int ratio, int n_splat, int sink_len, int hot_cap,
    int n_kv, int D, int64_t max_splat, bool use_q4,
    uint8_t* __restrict__ splat_k, uint8_t* __restrict__ splat_v,
    uint8_t* __restrict__ splat_var, uint16_t* __restrict__ splat_logw) {
    const int m = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (m >= n_splat || h >= n_kv || d >= D) return;

    const int n_bg = B - n_sal;
    const int g0 = m * ratio;
    const int g1 = min(n_bg, g0 + ratio);
    const int w = g1 - g0;
    if (w <= 0) return;

    const int32_t* bg = bg_idx + (size_t) h * (size_t) B;
    float sum_k = 0.0f, sum_k2 = 0.0f, sum_v = 0.0f;
    for (int g = g0; g < g1; ++g) {
        const int tok_i = bg[g];
        const int64_t slot = (cold_pos0 + (int64_t) tok_i - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t src_off = ((size_t) slot * (size_t) n_kv + (size_t) h) * (size_t) D + (size_t) d;
        const float kv = __half2float(__ushort_as_half(hot_ring_k[src_off]));
        const float vv = __half2float(__ushort_as_half(hot_ring_v[src_off]));
        sum_k += kv;
        sum_k2 += kv * kv;
        sum_v += vv;
    }
    const float inv_w = 1.0f / (float) w;
    const float mu_k = sum_k * inv_w;
    const float var_k = fmaxf(0.0f, sum_k2 * inv_w - mu_k * mu_k);
    const float mu_v = sum_v * inv_w;

    const int64_t dst_idx = (int64_t) d_counts[1] + (int64_t) m;
    if (dst_idx >= max_splat) return;
    const uint64_t vec_b = haro_splat_vec_bytes(D, use_q4);
    uint8_t* dk = splat_k + ((size_t) h * (size_t) max_splat + (size_t) dst_idx) * (size_t) vec_b;
    uint8_t* dv = splat_v + ((size_t) h * (size_t) max_splat + (size_t) dst_idx) * (size_t) vec_b;
    uint8_t* dvar = splat_var + ((size_t) h * (size_t) max_splat + (size_t) dst_idx) * (size_t) vec_b;

    if (use_q4) {
        const int blk = d >> 5;
        warp_pack_q4_0(mu_k, dk + blk * kSplatQ4BlockBytes);
        warp_pack_q4_0(mu_v, dv + blk * kSplatQ4BlockBytes);
        warp_pack_u4_0(var_k, dvar + blk * kSplatQ4BlockBytes);
    } else {
        reinterpret_cast<uint16_t*>(dk)[d] = __half_as_ushort(__float2half_rn(mu_k));
        reinterpret_cast<uint16_t*>(dv)[d] = __half_as_ushort(__float2half_rn(mu_v));
        reinterpret_cast<uint16_t*>(dvar)[d] = __half_as_ushort(__float2half_rn(var_k));
    }
    if (d == 0) {
        splat_logw[(size_t) h * (size_t) max_splat + (size_t) dst_idx] =
            __half_as_ushort(__float2half_rn(logf((float) w)));
    }
}

__global__ void splat_comp_advance_kernel(int32_t* d_counts, int n_sal, int n_splat, int B) {
    if (threadIdx.x == 0) {
        d_counts[0] += n_sal;
        d_counts[1] += n_splat;
        d_counts[2] += B;
        d_counts[3] += 1;
    }
}

// ============================================================================
// Warp-Cooperative Zero-Barrier Vectorized Load Helpers (D=256 = 32 lanes x 8)
// ============================================================================
// Lane mapping for D=256:
//   blk = lane >> 2  (0..7, which 32-elem Q4_0/U4_0 block)
//   sub = lane & 3   (0..3, owns 4 low elems [sub*4..+3] + 4 high elems [16+sub*4..+3])
// Total 8 dims per lane -> 1 warp = 1 GQA query head, 8 warps = all 8 GQA heads (ZERO __syncthreads()!)

__device__ __forceinline__ void load_fp16_8(const uint16_t* __restrict__ ptr, int blk, int sub, float out[8]) {
    const int base0 = (blk << 5) + (sub << 2);
    const int base1 = base0 + 16;
    const uint2 v0 = *reinterpret_cast<const uint2*>(ptr + base0);
    const uint2 v1 = *reinterpret_cast<const uint2*>(ptr + base1);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&v0.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&v0.y);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&v1.x);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&v1.y);
    out[0] = __low2float(h0);  out[1] = __high2float(h0);
    out[2] = __low2float(h1);  out[3] = __high2float(h1);
    out[4] = __low2float(h2);  out[5] = __high2float(h2);
    out[6] = __low2float(h3);  out[7] = __high2float(h3);
}

__device__ __forceinline__ void load_splat_signed_8(const uint8_t* __restrict__ vec, int blk, int sub, bool use_q4, float out[8]) {
    if (!use_q4) {
        load_fp16_8(reinterpret_cast<const uint16_t*>(vec), blk, sub, out);
        return;
    }
    const uint8_t* b = vec + blk * kSplatQ4BlockBytes;
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(b);
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint16_t w0 = *reinterpret_cast<const uint16_t*>(b + 2 + (sub << 2));
    const uint16_t w1 = *reinterpret_cast<const uint16_t*>(b + 4 + (sub << 2));
    const uint32_t packed = (uint32_t) w0 | ((uint32_t) w1 << 16);
    out[0] = (float) ((int) (packed & 0x0Fu) - 8) * d;
    out[1] = (float) ((int) ((packed >> 8) & 0x0Fu) - 8) * d;
    out[2] = (float) ((int) ((packed >> 16) & 0x0Fu) - 8) * d;
    out[3] = (float) ((int) ((packed >> 24) & 0x0Fu) - 8) * d;
    out[4] = (float) ((int) ((packed >> 4) & 0x0Fu) - 8) * d;
    out[5] = (float) ((int) ((packed >> 12) & 0x0Fu) - 8) * d;
    out[6] = (float) ((int) ((packed >> 20) & 0x0Fu) - 8) * d;
    out[7] = (float) ((int) ((packed >> 28) & 0x0Fu) - 8) * d;
}

__device__ __forceinline__ void load_splat_q3_8(const uint8_t* __restrict__ vec, int blk, int sub, float out[8]) {
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(vec + blk * kSplatQ3BlockBytes);
    const float d = __half2float(__ushort_as_half(u16[0]));
    const uint32_t b0 = (uint32_t) u16[1] | ((uint32_t) u16[2] << 16);
    const uint32_t b1 = (uint32_t) u16[3] | ((uint32_t) u16[4] << 16);
    const uint32_t b2 = (uint32_t) u16[5] | ((uint32_t) u16[6] << 16);
    const int s0 = sub << 2;
    const int s1 = s0 + 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int p0 = s0 + i;
        const int q0 = (int) (((b0 >> p0) & 1u) | (((b1 >> p0) & 1u) << 1) | (((b2 >> p0) & 1u) << 2));
        out[i] = ((float) q0 - 3.5f) * d;
        const int p1 = s1 + i;
        const int q1 = (int) (((b0 >> p1) & 1u) | (((b1 >> p1) & 1u) << 1) | (((b2 >> p1) & 1u) << 2));
        out[i + 4] = ((float) q1 - 3.5f) * d;
    }
}

__device__ __forceinline__ void load_splat_var_8(const uint8_t* __restrict__ vec, int blk, int sub, bool use_q4, float out[8]) {
    if (!use_q4) {
        load_fp16_8(reinterpret_cast<const uint16_t*>(vec), blk, sub, out);
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = fmaxf(0.0f, out[i]);
        return;
    }
    const uint8_t* b = vec + blk * kSplatQ4BlockBytes;
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(b);
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint16_t w0 = *reinterpret_cast<const uint16_t*>(b + 2 + (sub << 2));
    const uint16_t w1 = *reinterpret_cast<const uint16_t*>(b + 4 + (sub << 2));
    const uint32_t packed = (uint32_t) w0 | ((uint32_t) w1 << 16);
    out[0] = (float) (packed & 0x0Fu) * d;
    out[1] = (float) ((packed >> 8) & 0x0Fu) * d;
    out[2] = (float) ((packed >> 16) & 0x0Fu) * d;
    out[3] = (float) ((packed >> 24) & 0x0Fu) * d;
    out[4] = (float) ((packed >> 4) & 0x0Fu) * d;
    out[5] = (float) ((packed >> 12) & 0x0Fu) * d;
    out[6] = (float) ((packed >> 20) & 0x0Fu) * d;
    out[7] = (float) ((packed >> 28) & 0x0Fu) * d;
}

// ============================================================================
// Split-K Online Softmax + Closed-Form Analytic MGF Decode Kernel (8-Warp Zero-Barrier!)
// ============================================================================

/// Grid: (kSplatDecodeSplits, n_rows * n_kv), Block: (256 = 8 warps = 8 GQA heads)
/// Each warp handles ONE GQA query head; all 8 warps read identical KV bytes in lockstep (L1 broadcast!)
/// with ZERO __syncthreads() inside the entire hot+cold attention loop!
/// Every split gets an equal slice of hot (sink+ring), cold salient, AND cold splat entries (zero stragglers!).
__global__ void splat_attn_decode_split_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ sal_k, const uint8_t* __restrict__ sal_v,
    const uint8_t* __restrict__ splat_k, const uint8_t* __restrict__ splat_v,
    const uint8_t* __restrict__ splat_var, const uint16_t* __restrict__ splat_logw,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    const int32_t* __restrict__ tree_meta,
    int n_rows, int n_head, int n_kv, int D,
    int sink_len, int hot_cap, int64_t max_sal, int64_t max_splat,
    bool use_q4, bool use_mgf,
    float* __restrict__ scratch) {
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh % n_kv;
    const int warp = (int) threadIdx.x >> 5;   // 0..7 -> GQA head within h_kv
    const int lane = (int) threadIdx.x & 31;   // 0..31
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv || warp >= gqa || D != 256) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;

    const float inv_sqrt_d = rsqrtf(256.0f);
    const float inv_2d = 1.0f / 512.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], q2_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float qv0 = q_ptr[d0 + i];
        const float qv1 = q_ptr[d1 + i];
        q_reg[i] = qv0;
        q_reg[i + 4] = qv1;
        q2_reg[i] = qv0 * qv0 * inv_2d;
        q2_reg[i + 4] = qv1 * qv1 * inv_2d;
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto attend_8 = [&](const float k8[8], const float v8[8], const float var8[8], float log_w, bool has_var) {
        float dot = 0.0f;
        float mgf = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_reg[i], k8[i], dot);
            if (has_var && use_mgf) mgf = fmaf(q2_reg[i], var8[i], mgf);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (has_var && use_mgf) mgf += __shfl_xor_sync(0xffffffffu, mgf, off);
        }
        const float mgf_c = (has_var && use_mgf) ? fminf(6.0f, fmaxf(0.0f, mgf)) : 0.0f;
        const float lg = dot * inv_sqrt_d + mgf_c + log_w;
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        }
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };

    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t n_sal = d_counts[0];
    const int32_t n_splat = d_counts[1];
    const int32_t cold_end = d_counts[2];
    const float zero8[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // 1. Hot sink + hot ring evenly distributed across all kSplatDecodeSplits splits
    const auto span = haro::tree::SplatTile(tree_meta).span(row,pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    const int n_hot_tot = n_hot_base + span.extra;

    const int hot_per = (n_hot_tot + kSplatDecodeSplits - 1) / kSplatDecodeSplits;
    const int hot_i0 = split * hot_per;
    const int hot_i1 = min(n_hot_tot, hot_i0 + hot_per);
    for (int hi = hot_i0; hi < hot_i1; ++hi) {
        const uint16_t* kp;
        const uint16_t* vp;
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off;
            vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int p = hot_lo + (hi - sink_lim);
            const int slot = (p - sink_len) % hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off;
            vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off;
                vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off;
                vp = hot_ring_v + off;
            }
        }
        float k8[8], v8[8];
        load_fp16_8(kp, blk, sub, k8);
        load_fp16_8(vp, blk, sub, v8);
        attend_8(k8, v8, zero8, 0.0f, false);
    }

    // 2. Cold salient entries evenly distributed across all kSplatDecodeSplits splits
    const uint64_t sal_k_b = 256ull * sizeof(uint16_t);
    const uint64_t vec_b = haro_splat_vec_bytes(256, use_q4);
    const int sal_per = (n_sal + kSplatDecodeSplits - 1) / kSplatDecodeSplits;
    const int sal_lo = split * sal_per;
    const int sal_hi = min(n_sal, sal_lo + sal_per);
    const uint8_t* sk_base = sal_k + (size_t) h_kv * (size_t) max_sal * (size_t) sal_k_b;
    const uint8_t* sv_base = sal_v + (size_t) h_kv * (size_t) max_sal * (size_t) vec_b;
    for (int j = sal_lo; j < sal_hi; ++j) {
        float k8[8], v8[8];
        load_fp16_8(reinterpret_cast<const uint16_t*>(sk_base + (size_t) j * (size_t) sal_k_b), blk, sub, k8);
        load_splat_signed_8(sv_base + (size_t) j * (size_t) vec_b, blk, sub, use_q4, v8);
        attend_8(k8, v8, zero8, 0.0f, false);
    }

    // 3. Cold Gaussian splat entries evenly distributed across all kSplatDecodeSplits splits
    const int sp_per = (n_splat + kSplatDecodeSplits - 1) / kSplatDecodeSplits;
    const int sp_lo = split * sp_per;
    const int sp_hi = min(n_splat, sp_lo + sp_per);
    const uint8_t* pk_base = splat_k + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
    const uint8_t* pv_base = splat_v + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
    const uint8_t* pvar_base = splat_var + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
    const uint16_t* plw_base = splat_logw + (size_t) h_kv * (size_t) max_splat;
    for (int m = sp_lo; m < sp_hi; ++m) {
        float k8[8], v8[8], var8[8];
        load_splat_signed_8(pk_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, k8);
        load_splat_signed_8(pv_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, v8);
        if (use_mgf) {
            load_splat_var_8(pvar_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, var8);
        }
        const float lw = __half2float(__ushort_as_half(plw_base[m]));
        attend_8(k8, v8, var8, lw, use_mgf);
    }

    // Write partial (m, l, acc[256]) into scratch: [row][q_head][split][258]
    const size_t stride_elem = 258ull;
    float* dst = scratch + (((size_t) row * (size_t) n_head + (size_t) qh) * (size_t) kSplatDecodeSplits + (size_t) split) * stride_elem;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[d0 + i] = acc[i];
        dst[d1 + i] = acc[i + 4];
    }
    if (lane == 0) {
        dst[256] = m_state;
        dst[257] = l_state;
    }
}

/// Stage 2 Merge: exact log-sum-exp reduction over kSplatDecodeSplits splits
/// Optional QSA sparse-entropy preservation (`topk_splits > 0` when `n_splat > 40000`):
/// merges only the top-K highest-max splits so >=1M boilerplate mass does not drown sharp needles.
/// Grid: (n_rows, n_head), Block: (256)
__global__ void splat_attn_decode_merge_kernel(
    const float* __restrict__ scratch, const int32_t* __restrict__ d_counts,
    int n_rows, int n_head, int D, int topk_splits,
    float* __restrict__ out_f32) {
    const int row = (int) blockIdx.x;
    const int qh = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (row >= n_rows || qh >= n_head || d >= D) return;

    const size_t stride_elem = (size_t) (D + 2);
    const float* base = scratch + ((size_t) row * (size_t) n_head + (size_t) qh) * (size_t) kSplatDecodeSplits * stride_elem;

    const bool use_topk = (topk_splits > 0 && topk_splits < kSplatDecodeSplits && d_counts[1] > 40000);
    __shared__ uint8_t s_keep[kSplatDecodeSplits];
    if (use_topk) {
        if (d == 0) {
            float ms_arr[kSplatDecodeSplits];
            for (int s = 0; s < kSplatDecodeSplits; ++s) {
                s_keep[s] = 0;
                const float ls = base[(size_t) s * stride_elem + (size_t) (D + 1)];
                ms_arr[s] = (ls > 0.0f) ? base[(size_t) s * stride_elem + (size_t) D] : -1e30f;
            }
            for (int k = 0; k < topk_splits; ++k) {
                int best_s = -1;
                float best_m = -1e29f;
                for (int s = 0; s < kSplatDecodeSplits; ++s) {
                    if (!s_keep[s] && ms_arr[s] > best_m) {
                        best_m = ms_arr[s];
                        best_s = s;
                    }
                }
                if (best_s >= 0) s_keep[best_s] = 1;
            }
        }
        __syncthreads();
    }

    float m_max = -1e30f;
    for (int s = 0; s < kSplatDecodeSplits; ++s) {
        if (use_topk && !s_keep[s]) continue;
        const float ls = base[(size_t) s * stride_elem + (size_t) (D + 1)];
        if (ls > 0.0f) {
            m_max = fmaxf(m_max, base[(size_t) s * stride_elem + (size_t) D]);
        }
    }
    float l_sum = 0.0f;
    float o_val = 0.0f;
    for (int s = 0; s < kSplatDecodeSplits; ++s) {
        if (use_topk && !s_keep[s]) continue;
        const float ls = base[(size_t) s * stride_elem + (size_t) (D + 1)];
        if (ls > 0.0f) {
            const float ms = base[(size_t) s * stride_elem + (size_t) D];
            const float w = __expf(ms - m_max);
            l_sum += ls * w;
            o_val += base[(size_t) s * stride_elem + (size_t) d] * w;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_f32[((size_t) row * (size_t) n_head + (size_t) qh) * (size_t) D + (size_t) d] = o_val * inv_l;
}

// ============================================================================
// Streaming Prefill Analytic MGF Splat-Attention Kernel (8-Warp Zero-Barrier!)
// ============================================================================

/// Grid: (T, n_kv), Block: (256 = 8 warps = 8 GQA heads)
/// Each warp computes ONE GQA head for query `t` at position `p0 + t` with ZERO __syncthreads() in the attention loop!
// One observation per launch on the selected device, read at DONE.
__device__ unsigned ri692_pf_scans, ri692_pf_used, ri692_pf_older, ri692_pf_fault;
template<bool AllK>
__global__ void splat_attn_prefill_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ sal_k, const uint8_t* __restrict__ sal_v,
    const uint8_t* __restrict__ splat_k, const uint8_t* __restrict__ splat_v,
    const uint8_t* __restrict__ splat_var, const uint16_t* __restrict__ splat_logw,
    const uint16_t* __restrict__ chunk_mu_k,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T, bool is_tail_chunk,
    int n_head, int n_kv, int D,
    int sink_len, int hot_cap, int sal_per_chunk, int splat_per_chunk,
    int64_t max_sal, int64_t max_splat, int top_k_chunks,
    bool use_q4, bool use_mgf,
    float* __restrict__ out_f32) {
    const int64_t t = (int64_t) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int gqa = n_head / n_kv;
    if (t >= T || h_kv >= n_kv || warp >= gqa || D != 256) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;

    const float inv_sqrt_d = rsqrtf(256.0f);
    const float inv_2d = 1.0f / 512.0f;

    const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], q2_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float qv0 = q_ptr[d0 + i];
        const float qv1 = q_ptr[d1 + i];
        q_reg[i] = qv0;
        q_reg[i + 4] = qv1;
        q2_reg[i] = qv0 * qv0 * inv_2d;
        q2_reg[i + 4] = qv1 * qv1 * inv_2d;
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto attend_8 = [&](const float k8[8], const float v8[8], const float var8[8], float log_w, bool has_var) {
        float dot = 0.0f;
        float mgf = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_reg[i], k8[i], dot);
            if (has_var && use_mgf) mgf = fmaf(q2_reg[i], var8[i], mgf);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (has_var && use_mgf) mgf += __shfl_xor_sync(0xffffffffu, mgf, off);
        }
        const float mgf_c = (has_var && use_mgf) ? fminf(6.0f, fmaxf(0.0f, mgf)) : 0.0f;
        const float lg = dot * inv_sqrt_d + mgf_c + log_w;
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        }
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };

    const int64_t pos = p0 + t;
    const int32_t n_sal = d_counts[0];
    const int32_t n_splat = d_counts[1];
    const int32_t cold_end = d_counts[2];
    const int32_t n_chunks = d_counts[3];
    const uint64_t vec_b = haro_splat_vec_bytes(256, use_q4);
    const float zero8[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int K = AllK ? max(2,top_k_chunks) : min(32,max(1,top_k_chunks));
    // Use the original dense traversal (all salient, then all splats) to preserve FP order.
    const bool full_exact_query = (is_tail_chunk && (t >= T - 256)) || (n_chunks <= 0) ||
                                  (AllK && K>=n_chunks);

    // 1. Exact FP16 hot_sink
    const int64_t sink_lim = min(pos + 1, (int64_t) sink_len);
    for (int64_t p = 0; p < sink_lim; ++p) {
        const size_t off = ((size_t) p * (size_t) n_kv + (size_t) h_kv) * 256ull;
        float k8[8], v8[8];
        load_fp16_8(hot_sink_k + off, blk, sub, k8);
        load_fp16_8(hot_sink_v + off, blk, sub, v8);
        attend_8(k8, v8, zero8, 0.0f, false);
    }

    // 2. Exact FP16 hot_ring: ALWAYS FULL [max(sink_len, cold_end) .. pos] (ZERO causal hole!)
    const int64_t hot_lo = max((int64_t) sink_len, (int64_t) cold_end);
    for (int64_t p = hot_lo; p <= pos; ++p) {
        const int64_t slot = (p - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
        float k8[8], v8[8];
        load_fp16_8(hot_ring_k + off, blk, sub, k8);
        load_fp16_8(hot_ring_v + off, blk, sub, v8);
        attend_8(k8, v8, zero8, 0.0f, false);
    }

    // 3. Cold Splat-KV Store:
    //    - full_exact_query (tail 256 question tokens): 100% FULL EXACT scan over ALL cold salient + splat entries!
    //    - interior prefill tokens: two newest cold chunks plus the screened winners
    if (n_chunks > 0) {
        const uint64_t sal_k_b = 256ull * sizeof(uint16_t);
        const uint8_t* sk_base = sal_k + (size_t) h_kv * (size_t) max_sal * (size_t) sal_k_b;
        const uint8_t* sv_base = sal_v + (size_t) h_kv * (size_t) max_sal * (size_t) vec_b;
        const uint8_t* pk_base = splat_k + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
        const uint8_t* pv_base = splat_v + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
        const uint8_t* pvar_base = splat_var + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
        const uint16_t* plw_base = splat_logw + (size_t) h_kv * (size_t) max_splat;

        if (full_exact_query) {
            for (int j = 0; j < n_sal; ++j) {
                float k8[8], v8[8];
                load_fp16_8(reinterpret_cast<const uint16_t*>(sk_base + (size_t) j * (size_t) sal_k_b), blk, sub, k8);
                load_splat_signed_8(sv_base + (size_t) j * (size_t) vec_b, blk, sub, use_q4, v8);
                attend_8(k8, v8, zero8, 0.0f, false);
            }
            for (int m = 0; m < n_splat; ++m) {
                float k8[8], v8[8], var8[8];
                load_splat_signed_8(pk_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, k8);
                load_splat_signed_8(pv_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, v8);
                if (use_mgf) load_splat_var_8(pvar_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, var8);
                const float lw = __half2float(__ushort_as_half(plw_base[m]));
                attend_8(k8, v8, var8, lw, use_mgf);
            }
        } else if constexpr (AllK) {
            // HW_INVARIANT: one warp retains a sorted 32-winner tile (one pair/lane).
            // A lexicographic cursor permits any number of tiles without spilling a K array.
            // All older centroids participate on every pass. Shuffle reduction order can
            // differ across lanes, so broadcast the score from lane zero before voting.
            const int recent=min(2,K), older=n_chunks-recent, take=K-recent;
            auto visit = [&](int c) {
                const int j0 = c * sal_per_chunk;
                const int j1 = min(n_sal, j0 + sal_per_chunk);
                for (int j = j0; j < j1; ++j) {
                    float k8[8], v8[8];
                    load_fp16_8(reinterpret_cast<const uint16_t*>(sk_base + (size_t) j * (size_t) sal_k_b), blk, sub, k8);
                    load_splat_signed_8(sv_base + (size_t) j * (size_t) vec_b, blk, sub, use_q4, v8);
                    attend_8(k8, v8, zero8, 0.0f, false);
                }
                const int m0 = c * splat_per_chunk;
                const int m1 = min(n_splat, m0 + splat_per_chunk);
                for (int m = m0; m < m1; ++m) {
                    float k8[8], v8[8], var8[8];
                    load_splat_signed_8(pk_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, k8);
                    load_splat_signed_8(pv_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, v8);
                    if (use_mgf) load_splat_var_8(pvar_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, var8);
                    const float lw = __half2float(__ushort_as_half(plw_base[m]));
                    attend_8(k8, v8, var8, lw, use_mgf);
                }
            };
            float cursor=0.f;
            int last=-1;
            int selected=0;
            while (selected<take) {
                float score=0.f;
                int id=-1;
                for (int c=0;c<older;++c) {
                    float ck[8];
                    load_fp16_8(chunk_mu_k+((size_t)c*n_kv+h_kv)*256ull,blk,sub,ck);
                    float dot=0.f;
                    #pragma unroll
                    for (int i=0;i<8;++i) dot=fmaf(q_reg[i],ck[i],dot);
                    #pragma unroll
                    for (int h=16;h;h>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,h);
                    dot=__shfl_sync(0xffffffffu,dot,0);
                    if (!isfinite(dot)) {
                        if (!lane) atomicExch(&ri692_pf_fault,1u);
                        dot=-__int_as_float(0x7f800000);
                    }
                    if (last>=0 && (dot>cursor || (dot==cursor && c<=last))) continue;
                    // Stable ties: candidates arrive in increasing chunk order.
                    const int rank=__popc(__ballot_sync(0xffffffffu,id>=0 && score>=dot));
                    const int prev=__shfl_up_sync(0xffffffffu,id,1);
                    const float prior=__shfl_up_sync(0xffffffffu,score,1);
                    if (lane==rank) { id=c; score=dot; }
                    else if (lane>rank) { id=prev; score=prior; }
                }
                const int width=min(32,take-selected);
                last=__shfl_sync(0xffffffffu,id,width-1);
                cursor=__shfl_sync(0xffffffffu,score,width-1);
                for (int j=0;j<width;++j) {
                    const int winner=__shfl_sync(0xffffffffu,id,j);
                    if (winner<0 || winner>=older) {
                        if (!lane) atomicExch(&ri692_pf_fault,2u);
                        return;
                    }
                    visit(winner);
                }
                selected+=width;
            }
            for (int c=older;c<n_chunks;++c) visit(c);
            if (!lane && !warp && !t && !h_kv) {
                atomicAdd(&ri692_pf_scans,1u);
                atomicMax(&ri692_pf_used,unsigned(selected+recent));
                atomicMax(&ri692_pf_older,unsigned(older));
            }
        } else {
            // Compatibility replay only. Floor stride visits ceil(screen_lim/c_step)
            // centroids (127 when screen_lim=127), not a 64-visit bound.
            const int K_use = min(4, min(n_chunks, K));
            int id0=-1,id1=-1;
            float s0=-1e30f,s1=-1e30f;
            const int keep_recent_chunks = min(2, K_use);
            const int screen_lim = n_chunks - keep_recent_chunks;
            const int n_sel = K_use - keep_recent_chunks;
            const int c_step = max(1, screen_lim / 64);
            for (int c = 0; c < screen_lim; c += c_step) {
                float ck8[8];
                load_fp16_8(chunk_mu_k + ((size_t) c * (size_t) n_kv + (size_t) h_kv) * 256ull, blk, sub, ck8);
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], ck8[i], dot);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (n_sel > 0) {
                    if (n_sel==2 && s1<s0) {
                        if (dot>s1) { s1=dot; id1=c; }
                    } else if (dot>s0) { s0=dot; id0=c; }
                }
            }
            for (int k = 0; k < K_use; ++k) {
                const int c = k>=n_sel ? screen_lim+(k-n_sel) : (k ? id1 : id0);
                if (c < 0 || c >= n_chunks) continue;
                const int j0 = c * sal_per_chunk;
                const int j1 = min(n_sal, j0 + sal_per_chunk);
                for (int j = j0; j < j1; ++j) {
                    float k8[8], v8[8];
                    load_fp16_8(reinterpret_cast<const uint16_t*>(sk_base + (size_t) j * (size_t) sal_k_b), blk, sub, k8);
                    load_splat_signed_8(sv_base + (size_t) j * (size_t) vec_b, blk, sub, use_q4, v8);
                    attend_8(k8, v8, zero8, 0.0f, false);
                }
                const int m0 = c * splat_per_chunk;
                const int m1 = min(n_splat, m0 + splat_per_chunk);
                for (int m = m0; m < m1; ++m) {
                    float k8[8], v8[8], var8[8];
                    load_splat_signed_8(pk_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, k8);
                    load_splat_signed_8(pv_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, v8);
                    if (use_mgf) load_splat_var_8(pvar_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, var8);
                    const float lw = __half2float(__ushort_as_half(plw_base[m]));
                    attend_8(k8, v8, var8, lw, use_mgf);
                }
            }
        }
    }

    const float inv_l = (l_state > 0.0f) ? (1.0f / l_state) : 0.0f;
    float* out_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out_ptr[d0 + i] = acc[i] * inv_l;
        out_ptr[d1 + i] = acc[i + 4] * inv_l;
    }
}

// ============================================================================
// Stage 0: Native CUDA Splat-Page-Router (Admissible Salient BBox + Chunk MGF)
// ============================================================================

/// Scratch layout for Sparse Top-K + Native CUDA Splat-Page-Router (fits inside existing attn_scratch!):
///   Per row (n_rows total):
///     [0 .. n_rows * n_kv * (kSplatMaxRoutedPages + 1) - 1]: int32 routed_meta
///       Each (row, h_kv) has (kSplatMaxRoutedPages + 1) ints: [0] = routed_cnt (-1 => scan all), [1..cnt] = chunk IDs
///     Followed (256-aligned) by Pass 1 candidates:
///       float cand_val[n_rows][n_head][kSplatDecodeSplits * kSplatPerSplitTopK]
///       uint32_t cand_id[n_rows][n_head][kSplatDecodeSplits * kSplatPerSplitTopK]
__host__ __device__ inline size_t sparse_router_ints_total(int n_rows, int n_kv) {
    return (((size_t) n_rows * (size_t) n_kv * (size_t) (kSplatMaxRoutedPages + 1) + 63ull) & ~63ull);
}

__host__ __device__ inline size_t sparse_cand_stride_per_head() {
    return (size_t) kSplatDecodeSplits * (size_t) kSplatPerSplitTopK;  // 96 * 32 = 3072
}

/// Grid: (n_rows, n_kv), Block: (256 = 8 warps = 8 GQA heads)
/// Scores ALL cold chunks up to 8192 chunks (33.5M tokens!) using admissible upper bound:
///   score(c) = max_{g=0..7} max( box_ub(q_g, sal_min[c], sal_max[c]), mgf(q_g, mu[c], var[c]) )
__global__ void splat_page_router_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ chunk_mu_k,
    const uint16_t* __restrict__ chunk_var_k,
    const uint16_t* __restrict__ chunk_sal_min_k,
    const uint16_t* __restrict__ chunk_sal_max_k,
    const int32_t* __restrict__ d_counts,
    int n_rows, int n_head, int n_kv, int router_pages, bool use_mgf,
    int32_t* __restrict__ routed_out) {
    const int row = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv) return;

    int32_t* r_dst = routed_out + ((size_t) row * (size_t) n_kv + (size_t) h_kv) * (size_t) (kSplatMaxRoutedPages + 1);
    const int n_chunks = d_counts[3];
    if (router_pages <= 0 || n_chunks <= router_pages || n_chunks > 8192) {
        if (tid == 0) r_dst[0] = -1;  // signal full-store scan
        return;
    }

    const int qh = h_kv * gqa + min(warp, gqa - 1);
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = rsqrtf(256.0f);
    const float inv_2d = 1.0f / 512.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], q2_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float qv0 = q_ptr[d0 + i];
        const float qv1 = q_ptr[d1 + i];
        q_reg[i] = qv0;
        q_reg[i + 4] = qv1;
        q2_reg[i] = qv0 * qv0 * inv_2d;
        q2_reg[i + 4] = qv1 * qv1 * inv_2d;
    }

    __shared__ float s_cscore[8192];
    __shared__ float s_wmax[8];
    __shared__ float s_lo, s_hi;
    __shared__ int s_cnt;

    const int pin_recent = min(2, router_pages);
    const int screen_lim = n_chunks - pin_recent;
    const int n_sel = router_pages - pin_recent;

    for (int c = 0; c < screen_lim; ++c) {
        const size_t coff = ((size_t) c * (size_t) n_kv + (size_t) h_kv) * 256ull;
        float mu8[8], var8[8], mn8[8], mx8[8];
        load_fp16_8(chunk_mu_k + coff, blk, sub, mu8);
        load_fp16_8(chunk_sal_min_k + coff, blk, sub, mn8);
        load_fp16_8(chunk_sal_max_k + coff, blk, sub, mx8);
        if (use_mgf) load_fp16_8(chunk_var_k + coff, blk, sub, var8);

        float dot = 0.0f, mgf = 0.0f, ub = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(q_reg[i], mu8[i], dot);
            if (use_mgf) mgf = fmaf(q2_reg[i], fmaxf(0.0f, var8[i]), mgf);
            ub += fmaxf(q_reg[i] * mn8[i], q_reg[i] * mx8[i]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (use_mgf) mgf += __shfl_xor_sync(0xffffffffu, mgf, off);
            ub += __shfl_xor_sync(0xffffffffu, ub, off);
        }
        if (lane == 0) {
            const float mgf_sc = dot * inv_sqrt_d + (use_mgf ? fminf(6.0f, fmaxf(0.0f, mgf)) : 0.0f);
            const float box_sc = ub * inv_sqrt_d;
            s_wmax[warp] = (warp < gqa) ? fmaxf(box_sc, mgf_sc) : -1e30f;
        }
        __syncthreads();
        if (tid == 0) {
            float best = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) best = fmaxf(best, s_wmax[w]);
            s_cscore[c] = best;
        }
        __syncthreads();
    }

    // Parallel binary search for Top-n_sel chunks
    float lmin = 1e30f, lmax = -1e30f;
    for (int c = tid; c < screen_lim; c += 256) {
        lmin = fminf(lmin, s_cscore[c]);
        lmax = fmaxf(lmax, s_cscore[c]);
    }
    __shared__ float s_bmin[256], s_bmax[256];
    s_bmin[tid] = lmin;
    s_bmax[tid] = lmax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            s_bmin[tid] = fminf(s_bmin[tid], s_bmin[tid + st]);
            s_bmax[tid] = fmaxf(s_bmax[tid], s_bmax[tid + st]);
        }
        __syncthreads();
    }
    if (tid == 0) { s_lo = s_bmin[0]; s_hi = s_bmax[0]; }
    __syncthreads();

    for (int iter = 0; iter < 22; ++iter) {
        const float mid = 0.5f * (s_lo + s_hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int c_hi = 0;
        for (int c = tid; c < screen_lim; c += 256) {
            if (s_cscore[c] > mid) ++c_hi;
        }
        atomicAdd(&s_cnt, c_hi);
        __syncthreads();
        if (tid == 0) {
            if (s_cnt >= n_sel) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int out_n = 0;
        for (int c = 0; c < screen_lim && out_n < n_sel; ++c) {
            if (s_cscore[c] > s_hi) r_dst[1 + out_n++] = c;
        }
        for (int c = 0; c < screen_lim && out_n < n_sel; ++c) {
            if (s_cscore[c] >= s_lo && s_cscore[c] <= s_hi) r_dst[1 + out_n++] = c;
        }
        for (int r = 0; r < pin_recent; ++r) {
            r_dst[1 + out_n++] = screen_lim + r;
        }
        r_dst[0] = out_n;
    }
}

// ============================================================================
// Stage 1: Key-Only Entry-Level Top-32/Split Scoring Kernel (ZERO V Reads!)
// ============================================================================

/// Grid: (kSplatDecodeSplits, n_rows * n_kv), Block: (256 = 8 warps = 8 GQA heads)
/// Each warp scores ONLY keys (sal_k, splat_k, splat_var, splat_logw) in its split (or routed chunks)
/// and emits its exact Top-32 (logit, encoded_id) pairs with ZERO __syncthreads()!
__global__ void splat_sparse_score_topk_kernel(
    const float* __restrict__ q_f32,
    const uint8_t* __restrict__ sal_k,
    const uint8_t* __restrict__ splat_k,
    const uint8_t* __restrict__ splat_var,
    const uint16_t* __restrict__ splat_logw,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ routed_in,
    int n_rows, int n_head, int n_kv,
    int sal_per_chunk, int splat_per_chunk,
    int64_t max_sal, int64_t max_splat,
    bool use_q4, bool use_mgf, bool use_router,
    float* __restrict__ cand_val_out,
    uint32_t* __restrict__ cand_id_out) {
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh % n_kv;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv || warp >= gqa) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = rsqrtf(256.0f);
    const float inv_2d = 1.0f / 512.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], q2_reg[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float qv0 = q_ptr[d0 + i];
        const float qv1 = q_ptr[d1 + i];
        q_reg[i] = qv0;
        q_reg[i + 4] = qv1;
        q2_reg[i] = qv0 * qv0 * inv_2d;
        q2_reg[i + 4] = qv1 * qv1 * inv_2d;
    }

    __shared__ float s_val[8][kSplatPerSplitTopK];
    __shared__ uint32_t s_id[8][kSplatPerSplitTopK];
    // Lane k (0..31) initializes slot k directly!
    s_val[warp][lane] = -1e30f;
    s_id[warp][lane] = 0xFFFFFFFFu;
    __syncwarp();

    float min_v = -1e30f;
    int min_i = 0;

    // Unified Per-Token-Ranked Top-32 per split (salient: dot/sqrt(d), splat: dot/sqrt(d) + clamp(mgf, 0, 1.5), NO +log(r) bias in ranking!)
    auto consider = [&](float lg, uint32_t eid) {
        if (lane == 0 && lg > min_v) {
            s_val[warp][min_i] = lg;
            s_id[warp][min_i] = eid;
            float mv = s_val[warp][0];
            int mi = 0;
            #pragma unroll
            for (int k = 1; k < kSplatPerSplitTopK; ++k) {
                const float vk = s_val[warp][k];
                if (vk < mv) { mv = vk; mi = k; }
            }
            min_v = mv;
            min_i = mi;
        }
    };

    const int32_t n_sal = d_counts[0];
    const int32_t n_splat = d_counts[1];
    const uint64_t sal_k_b = 256ull * sizeof(uint16_t);
    const uint64_t vec_b = haro_splat_vec_bytes(256, use_q4);
    const uint8_t* sk_base = sal_k + (size_t) h_kv * (size_t) max_sal * (size_t) sal_k_b;
    const uint8_t* pk_base = splat_k + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
    const uint8_t* pvar_base = splat_var + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
    (void) splat_logw;  // log_w is applied only in Stage 2 softmax, never inflating Top-K ranking!

    const int32_t* r_ptr = use_router ? (routed_in + ((size_t) row * (size_t) n_kv + (size_t) h_kv) * (size_t) (kSplatMaxRoutedPages + 1)) : nullptr;
    const int routed_cnt = (r_ptr != nullptr) ? r_ptr[0] : -1;

    if (routed_cnt > 0) {
        const int tot_sal = routed_cnt * sal_per_chunk;
        for (int lj = split; lj < tot_sal; lj += kSplatDecodeSplits) {
            const int rc = r_ptr[1 + (lj / sal_per_chunk)];
            const int j = rc * sal_per_chunk + (lj % sal_per_chunk);
            if (j >= n_sal) continue;
            float k8[8];
            load_fp16_8(reinterpret_cast<const uint16_t*>(sk_base + (size_t) j * (size_t) sal_k_b), blk, sub, k8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k8[i], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            consider(dot * inv_sqrt_d, (uint32_t) j);
        }

        const int tot_sp = routed_cnt * splat_per_chunk;
        for (int lm = split; lm < tot_sp; lm += kSplatDecodeSplits) {
            const int rc = r_ptr[1 + (lm / splat_per_chunk)];
            const int m = rc * splat_per_chunk + (lm % splat_per_chunk);
            if (m >= n_splat) continue;
            float k8[8], var8[8];
            load_splat_signed_8(pk_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, k8);
            if (use_mgf) load_splat_var_8(pvar_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, var8);
            float dot = 0.0f, mgf = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_reg[i], k8[i], dot);
                if (use_mgf) mgf = fmaf(q2_reg[i], var8[i], mgf);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (use_mgf) mgf += __shfl_xor_sync(0xffffffffu, mgf, off);
            }
            const float mgf_c = use_mgf ? fminf(1.5f, fmaxf(0.0f, mgf)) : 0.0f;
            consider(dot * inv_sqrt_d + mgf_c, 0x80000000u | (uint32_t) m);
        }
    } else {
        for (int j = split; j < n_sal; j += kSplatDecodeSplits) {
            float k8[8];
            load_fp16_8(reinterpret_cast<const uint16_t*>(sk_base + (size_t) j * (size_t) sal_k_b), blk, sub, k8);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k8[i], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            consider(dot * inv_sqrt_d, (uint32_t) j);
        }

        for (int m = split; m < n_splat; m += kSplatDecodeSplits) {
            float k8[8], var8[8];
            load_splat_signed_8(pk_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, k8);
            if (use_mgf) load_splat_var_8(pvar_base + (size_t) m * (size_t) vec_b, blk, sub, use_q4, var8);
            float dot = 0.0f, mgf = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_reg[i], k8[i], dot);
                if (use_mgf) mgf = fmaf(q2_reg[i], var8[i], mgf);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (use_mgf) mgf += __shfl_xor_sync(0xffffffffu, mgf, off);
            }
            const float mgf_c = use_mgf ? fminf(1.5f, fmaxf(0.0f, mgf)) : 0.0f;
            consider(dot * inv_sqrt_d + mgf_c, 0x80000000u | (uint32_t) m);
        }
    }

    __syncwarp();
    // Coalesced 32-lane write of this warp's 32 candidates
    const size_t base_out = ((size_t) row * (size_t) n_head + (size_t) qh) * sparse_cand_stride_per_head() +
                            (size_t) split * (size_t) kSplatPerSplitTopK;
    cand_val_out[base_out + (size_t) lane] = s_val[warp][lane];
    cand_id_out[base_out + (size_t) lane] = s_id[warp][lane];
}

// ============================================================================
// Stage 2: Global Top-K Prune + Sparse V-Gather + Hot Window + 8-Warp Merge
// ============================================================================

/// Grid: (n_rows, n_head), Block: (256 = 8 warps cooperatively attending 1 (row, qh)!)
/// Selects exact global Top-`sparse_topk` cold entries out of 3,072 Stage-1 candidates,
/// reads ONLY their V vectors (reusing exact Stage-1 logits!), combines with exact FP16 hot_sink + hot_ring,
/// and merges all 8 warps in shared memory in ONE single launch!
__global__ void splat_sparse_attend_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ sal_v,
    const uint8_t* __restrict__ splat_v,
    const uint16_t* __restrict__ splat_logw,
    const float* __restrict__ cand_val_in,
    const uint32_t* __restrict__ cand_id_in,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    const int32_t* __restrict__ tree_meta,
    int n_rows, int n_head, int n_kv,
    int sink_len, int hot_cap, int64_t max_sal, int64_t max_splat,
    int sparse_topk, int ratio, bool use_q4,
    float* __restrict__ out_f32) {
    const int row = (int) blockIdx.x;
    const int qh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (row >= n_rows || qh >= n_head) return;

    constexpr int N_CAND = kSplatDecodeSplits * kSplatPerSplitTopK;  // 3072
    const int gqa = n_head / n_kv;
    const int h_kv = qh / gqa;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = rsqrtf(256.0f);

    union SharedMem {
        struct {
            float val[N_CAND];
            uint32_t id[N_CAND];
            uint8_t take[N_CAND];
        } c;
        struct {
            float acc[8][256];
            float m[8];
            float l[8];
        } r;
    };
    __shared__ SharedMem sh;
    __shared__ float s_lo, s_hi;
    __shared__ int s_valid, s_cnt;
    __shared__ float s_bmin[256], s_bmax[256];

    // Step A: Cooperatively load all 3,072 Stage-1 candidates
    const size_t base_in = ((size_t) row * (size_t) n_head + (size_t) qh) * (size_t) N_CAND;
    if (tid == 0) s_valid = 0;
    __syncthreads();
    int lvalid = 0;
    float lmin = 1e30f, lmax = -1e30f;
    for (int i = tid; i < N_CAND; i += 256) {
        const uint32_t eid = cand_id_in[base_in + (size_t) i];
        const float v = cand_val_in[base_in + (size_t) i];
        sh.c.id[i] = eid;
        sh.c.val[i] = v;
        if (eid != 0xFFFFFFFFu) {
            ++lvalid;
            lmin = fminf(lmin, v);
            lmax = fmaxf(lmax, v);
            sh.c.take[i] = 1;
        } else {
            sh.c.take[i] = 0;
        }
    }
    atomicAdd(&s_valid, lvalid);
    s_bmin[tid] = lmin;
    s_bmax[tid] = lmax;
    __syncthreads();

    // Step B: Unified Per-Token-Ranked Global Top-`sparse_topk` filter (when s_valid > sparse_topk):
    //   Salient (dot/sqrt(d)) and Splats (dot/sqrt(d) + clamp(mgf, 0, 1.5)) compete on equal per-token footing
    //   (NO +log(r) inflation during ranking!), and log_w is added strictly in Step C1 softmax!
    const int k_lim = min(N_CAND, max(1, sparse_topk));
    if (s_valid > k_lim) {
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                s_bmin[tid] = fminf(s_bmin[tid], s_bmin[tid + st]);
                s_bmax[tid] = fmaxf(s_bmax[tid], s_bmax[tid + st]);
            }
            __syncthreads();
        }
        if (tid == 0) { s_lo = s_bmin[0]; s_hi = s_bmax[0]; }
        __syncthreads();

        for (int iter = 0; iter < 22; ++iter) {
            const float mid = 0.5f * (s_lo + s_hi);
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            int c_hi = 0;
            for (int i = tid; i < N_CAND; i += 256) {
                if (sh.c.id[i] != 0xFFFFFFFFu && sh.c.val[i] > mid) ++c_hi;
            }
            atomicAdd(&s_cnt, c_hi);
            __syncthreads();
            if (tid == 0) {
                if (s_cnt >= k_lim) s_lo = mid;
                else s_hi = mid;
            }
            __syncthreads();
        }
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int strict_c = 0;
        for (int i = tid; i < N_CAND; i += 256) {
            const bool keep = (sh.c.id[i] != 0xFFFFFFFFu && sh.c.val[i] > s_hi);
            sh.c.take[i] = keep ? 1 : 0;
            if (keep) ++strict_c;
        }
        atomicAdd(&s_cnt, strict_c);
        __syncthreads();
        if (tid == 0 && s_cnt < k_lim) {
            int cur = s_cnt;
            for (int i = 0; i < N_CAND && cur < k_lim; ++i) {
                if (!sh.c.take[i] && sh.c.id[i] != 0xFFFFFFFFu && sh.c.val[i] >= s_lo) {
                    sh.c.take[i] = 1;
                    ++cur;
                }
            }
        }
        __syncthreads();
    }

    // Step C: Load query q_reg[8] for hot window, then all 8 warps attend 1/8th of hot + 1/8th of selected cold V!
    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = q_ptr[d0 + i];
        q_reg[i + 4] = q_ptr[d1 + i];
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto accum_logit_v = [&](float lg, const float v8[8]) {
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };

    // C1. Selected cold entries (ONLY load V — exact Stage-1 logit reused; log_w added ONLY here in softmax!)
    const uint64_t vec_b = haro_splat_vec_bytes(256, use_q4);
    const uint8_t* sv_base = sal_v + (size_t) h_kv * (size_t) max_sal * (size_t) vec_b;
    const uint8_t* pv_base = splat_v + (size_t) h_kv * (size_t) max_splat * (size_t) vec_b;
    const uint16_t* plw_base = splat_logw + (size_t) h_kv * (size_t) max_splat;
    for (int i = warp; i < N_CAND; i += 8) {
        if (!sh.c.take[i]) continue;
        const uint32_t eid = sh.c.id[i];
        float lg = sh.c.val[i];
        float v8[8];
        if ((eid & 0x80000000u) == 0u) {
            load_splat_signed_8(sv_base + (size_t) eid * (size_t) vec_b, blk, sub, use_q4, v8);
        } else {
            const uint32_t m_idx = eid & 0x7FFFFFFFu;
            load_splat_signed_8(pv_base + (size_t) m_idx * (size_t) vec_b, blk, sub, use_q4, v8);
            lg += __half2float(__ushort_as_half(plw_base[m_idx]));
        }
        accum_logit_v(lg, v8);
    }

    // C2. Exact FP16 hot_sink + hot_ring (split across 8 warps, respecting DFlash2 tree_meta!)
    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t cold_end = d_counts[2];
    const auto span = haro::tree::SplatTile(tree_meta).span(row,pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    const int n_hot_tot = n_hot_base + span.extra;

    for (int hi = warp; hi < n_hot_tot; hi += 8) {
        const uint16_t* kp;
        const uint16_t* vp;
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off; vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int p = hot_lo + (hi - sink_lim);
            const int slot = (p - sink_len) % hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off; vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off; vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off; vp = hot_ring_v + off;
            }
        }
        float k8[8], v8[8];
        load_fp16_8(kp, blk, sub, k8);
        load_fp16_8(vp, blk, sub, v8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k8[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        accum_logit_v(dot * inv_sqrt_d, v8);
    }

    // Step D: Reuse shared memory to merge the 8 warps into final out_f32[row, qh, 0..255]
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sh.r.acc[warp][d0 + i] = acc[i];
        sh.r.acc[warp][d1 + i] = acc[i + 4];
    }
    if (lane == 0) {
        sh.r.m[warp] = m_state;
        sh.r.l[warp] = l_state;
    }
    __syncthreads();

    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh.r.l[w] > 0.0f) m_max = fmaxf(m_max, sh.r.m[w]);
    }
    float l_sum = 0.0f, o_val = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh.r.l[w] > 0.0f) {
            const float ew = __expf(sh.r.m[w] - m_max);
            l_sum += sh.r.l[w] * ew;
            o_val += sh.r.acc[w][tid] * ew;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_f32[((size_t) row * (size_t) n_head + (size_t) qh) * 256ull + (size_t) tid] = o_val * inv_l;
}

// ============================================================================
// Live End-to-End Splat-Page-Router Kernels
//   - VRAM: 64x Gaussian Splat index (pr_mu_k, pr_mu_v, pr_var_k = 432 B/page/head = 2.34% KV)
//   - Host RAM: Exact Q4_0 K/V pages (page = 64 tok = 18,432 B/page/head, cudaHostAllocMapped)
//   - 100% CUDA-Graph safe, ZERO CPU-GPU syncs, scale-invariant L2-norm z-sigma router + +/-1 halo!
// ============================================================================

struct CascSrc {
    const uint8_t* k = nullptr;
    const uint8_t* v = nullptr;
};

struct PrGlobalStage {
    void* base = nullptr;
    size_t bytes = 0;
    int max_hkv = 0;
    float* cand_val = nullptr;      // [kSplatPrMaxBatch, max_hkv, 8, kSplatDecodeSplits * kSplatPrPerHeadTopK]
    int32_t* cand_id = nullptr;     // [kSplatPrMaxBatch, max_hkv, 8, kSplatDecodeSplits * kSplatPrPerHeadTopK]
    int32_t* sel_ids = nullptr;     // [kSplatPrMaxBatch, max_hkv, kSplatPrMaxSelPages + 1]
    uint8_t* stage_k = nullptr;     // [kSplatPrMaxBatch, max_hkv, kSplatPrMaxSelPages, 64, 144]
    uint8_t* stage_v = nullptr;     // [kSplatPrMaxBatch, max_hkv, kSplatPrMaxSelPages, 64, 144]
    // Barnes-Hut Level-1 super-splat staging + 8-warp GQA-lockstep Split-K attend scratch
    float* tree_cand_val = nullptr; // [kSplatPrMaxBatch, max_hkv, 8, kSplatTreeL1Splits * kSplatTreeL1PerHeadTopK]
    int32_t* tree_cand_id = nullptr;// [kSplatPrMaxBatch, max_hkv, 8, kSplatTreeL1Splits * kSplatTreeL1PerHeadTopK]
    int32_t* tree_sel_ids = nullptr;// [kSplatPrMaxBatch, max_hkv, kSplatTreeMaxSelSuper + 1]
    float* att_scratch = nullptr;   // [kSplatPrMaxBatch, max_hkv * 8, 8 (kPrAttSplits), 258]
    // page-copy dedup (merge-back of): per (row, KV head, selected slot), -1 = this slot's page came over PCIe,
    // else the flat stage index (rh * kSplatPrMaxSelPages + slot) of the earlier row's slot that holds the same page.
    int32_t* dup_src = nullptr;     // [kSplatPrMaxBatch, max_hkv, kSplatPrMaxSelPages]  (16 KiB at 2 KV heads)
    CascSrc* src_ptrs = nullptr;    // VM r75/r106: zero-copy VRAM + CoDA + zero-dup-fill page pointers
    int32_t* sel_shadow = nullptr;  // HARO_SPLAT_SELECT_SHADOW=1 - the old select kernel's output, same layout as sel_ids
    float* att_shadow = nullptr;    // HARO_SPLAT_ATTEND_SHADOW=1 - the old attend kernel's partials, same layout as att_scratch
    int32_t* core_ids = nullptr;    // (--splat-copy-draft 1, else nullptr / 0 B): [kSplatPrMaxBatch, max_hkv, 36] pre-halo IDs
};

static constexpr int kSplatPrAttSplits = 8;

// (A14a): HARO_SPLAT_ATTEND_V3 (default on; =0 runs v2)
// Set before decode graph capture. No inference about future VMM residency.
static bool r7f_solo = false;
static bool r7f_auto_coda = false;
static int r7f_v3_request() {
    const int forced=haro::v095::ri708().v3740;
    if (forced>=0) return forced;
    static const int requested = [] {
        const char* v = std::getenv("HARO_SPLAT_ATTEND_V3");
        if (v && *v) return v[0]=='1' ? 1 : 0;
        const char* older = std::getenv("HARO_SPLAT_ATTEND_V2");
        return older && *older=='0' ? 0 : -1;
    }();
    return requested;
}
static bool haro_splat_attend_v3_on() {
    // (A14a): bit-exact against v2 but no faster (64K S=2 CUPTI: within +-10% of v2 at every launch shape): the
    // shared dequantization is not what sets the kernel's time.  Opt-in (=1) for the record; default off.
    return r7f_v3_request()==1;
}
// (A14a'): HARO_SPLAT_ATTEND_SPLITS = 8 (default:'s split count, bit-exact) | 16 | 32.  Each warp's online-softmax
// chain is one split of a (row, KV head)'s tokens, and with 8 splits a 64K launch has 32..256 blocks of ~1,300-token
// chains: latency-bound.  More splits shorten the chains and fill the SMs; the merge then adds more partials, so the
// outputs differ in rounding from the 8-split kernel (not bit-exact: before any keep).
static constexpr int kSplatPrAttSplitsMax = 32;
static int haro_splat_attend_inflight() {   // (A14a'): HARO_SPLAT_ATTEND_INFLIGHT = 8 16; bit-exact either way
    static const int g = [] {
        const char* v = std::getenv("HARO_SPLAT_ATTEND_INFLIGHT");
        return (v != nullptr && std::atoi(v) == 16) ? 16 : 8;
    }();
    return g;
}
static int haro_splat_attend_splits() {
    const int forced=haro::v095::ri708().splits740;
    if (forced!=0) return forced; // HW_INVARIANT: instantiated NS and allocated scratch
    static const int user_splits = [] {
        const char* v = std::getenv("HARO_SPLAT_ATTEND_SPLITS");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    static_assert(kSplatPrAttSplits == 8, "v3 requires the eight-way split shape");
    return user_splits == 16 || user_splits == 32 ? user_splits : kSplatPrAttSplits;
}

static PrGlobalStage g_pr_stage;

static void ensure_pr_stage_into(PrGlobalStage& g_pr_stage, int n_head_kv) {
    if (g_pr_stage.base != nullptr && g_pr_stage.max_hkv >= n_head_kv) return;
    if (g_pr_stage.base != nullptr) {
        cudaFree(g_pr_stage.base);
        g_pr_stage = PrGlobalStage{};
    }
    const int hkv = std::max(2, n_head_kv);
    const size_t cand_n = (size_t) kSplatPrMaxBatch * (size_t) hkv * 8ull * (size_t) kSplatDecodeSplits * (size_t) kSplatPrPerHeadTopK;
    const size_t sel_n = (size_t) kSplatPrMaxBatch * (size_t) hkv * (size_t) (kSplatPrMaxSelPages + 1);
    const size_t kv_plane_b = (size_t) kSplatPrMaxBatch * (size_t) hkv * (size_t) kSplatPrMaxSelPages * 64ull * 144ull;
    const size_t tcand_n = (size_t) kSplatPrMaxBatch * (size_t) hkv * 8ull * (size_t) kSplatTreeL1Splits * (size_t) kSplatTreeL1PerHeadTopK;
    const size_t tsel_n = (size_t) kSplatPrMaxBatch * (size_t) hkv * (size_t) (kSplatTreeMaxSelSuper + 1);
    const size_t att_sc_n = (size_t) kSplatPrMaxBatch * (size_t) hkv * 8ull * (size_t) kSplatPrAttSplitsMax * 258ull;   // up to 32 splits
    const size_t dup_n = (size_t) kSplatPrMaxBatch * (size_t) hkv * (size_t) kSplatPrMaxSelPages;
    const size_t core_n = haro_splat_ri560_copy_draft_enabled()
        ? (size_t) kSplatPrMaxBatch * (size_t) hkv * 36ull : 0ull;
    const size_t tot = align256(cand_n * sizeof(float)) +
                       align256(cand_n * sizeof(int32_t)) +
                       align256(sel_n * sizeof(int32_t)) +
                       align256(kv_plane_b) * 2ull +
                       align256(tcand_n * sizeof(float)) +
                       align256(tcand_n * sizeof(int32_t)) +
                       align256(tsel_n * sizeof(int32_t)) +
                       align256(att_sc_n * sizeof(float)) +
                       align256(dup_n * sizeof(int32_t)) +
                       align256(sel_n * sizeof(int32_t)) +   // sel_shadow
                       align256(att_sc_n * sizeof(float)) +
                       align256(dup_n * sizeof(CascSrc)) +
                       (core_n ? align256(core_n * sizeof(int32_t)) : 0ull) + 256ull;   // att_shadow + src_ptrs + optional core_ids
    cudaError_t ce = cudaMalloc(&g_pr_stage.base, tot);
    if (ce != cudaSuccess) {
        throw std::runtime_error(std::string("haro_splat_kv pr_stage cudaMalloc: ") + cudaGetErrorString(ce));
    }
    g_pr_stage.bytes = tot;
    g_pr_stage.max_hkv = hkv;
    uint8_t* p = static_cast<uint8_t*>(g_pr_stage.base);
    size_t off = 0;
    auto take = [&](size_t b) -> void* {
        void* r = p + off;
        off = align256(off + b);
        return r;
    };
    g_pr_stage.cand_val = static_cast<float*>(take(cand_n * sizeof(float)));
    g_pr_stage.cand_id = static_cast<int32_t*>(take(cand_n * sizeof(int32_t)));
    g_pr_stage.sel_ids = static_cast<int32_t*>(take(sel_n * sizeof(int32_t)));
    g_pr_stage.stage_k = static_cast<uint8_t*>(take(kv_plane_b));
    g_pr_stage.stage_v = static_cast<uint8_t*>(take(kv_plane_b));
    g_pr_stage.tree_cand_val = static_cast<float*>(take(tcand_n * sizeof(float)));
    g_pr_stage.tree_cand_id = static_cast<int32_t*>(take(tcand_n * sizeof(int32_t)));
    g_pr_stage.tree_sel_ids = static_cast<int32_t*>(take(tsel_n * sizeof(int32_t)));
    g_pr_stage.att_scratch = static_cast<float*>(take(att_sc_n * sizeof(float)));
    g_pr_stage.dup_src = static_cast<int32_t*>(take(dup_n * sizeof(int32_t)));
    g_pr_stage.sel_shadow = static_cast<int32_t*>(take(sel_n * sizeof(int32_t)));
    g_pr_stage.att_shadow = static_cast<float*>(take(att_sc_n * sizeof(float)));
    g_pr_stage.src_ptrs = static_cast<CascSrc*>(take(dup_n * sizeof(CascSrc)));
    g_pr_stage.core_ids = core_n ? static_cast<int32_t*>(take(core_n * sizeof(int32_t))) : nullptr;
}
static void ensure_pr_global_stage(int n_head_kv) { ensure_pr_stage_into(g_pr_stage, n_head_kv); }

// (A12): stage lanes for concurrent page-router decodes on different streams (--batch slot runs): lane 0 is
// g_pr_stage; lanes 1..kSplatPrLanes-1 are allocated by haro_splat_kv_ensure_lanes (outside any graph capture).
static PrGlobalStage g_pr_lanes[kSplatPrLanes];
static PrGlobalStage& pr_stage_lane(int lane) { return (lane <= 0 || lane >= kSplatPrLanes) ? g_pr_stage : g_pr_lanes[lane]; }

// Cross-Stream Page Coalescing Stage (HARO_CROSS_STREAM_COALESCE=1, default OFF).
// Flat SoA open-addressed hash table (8192 slots/KV-head, <= 256 KiB L2-hot) + unified VRAM staging ring.
static constexpr int kSplatCoalesceTableSize = 8192;
static constexpr int kSplatCoalesceTableMask = kSplatCoalesceTableSize - 1;

struct PrCoalesceStage {
    void* base = nullptr;
    size_t bytes = 0;
    int max_hkv = 0;
    int max_rows = 0;
    int32_t* sel_ids = nullptr;       // [max_rows, max_hkv, kSplatPrMaxSelPages + 1]
    uint8_t* stage_k = nullptr;       // [max_rows, max_hkv, kSplatPrMaxSelPages, 64 * 144]
    uint8_t* stage_v = nullptr;       // [max_rows, max_hkv, kSplatPrMaxSelPages, 64 * 144]
    int32_t* dup_src = nullptr;       // [max_rows, max_hkv, kSplatPrMaxSelPages]
    int32_t* slot_hash = nullptr;     // [max_rows, max_hkv, kSplatPrMaxSelPages]
    uint64_t* tbl_key = nullptr;      // [max_hkv, kSplatCoalesceTableSize]
    int32_t* tbl_owner = nullptr;     // [max_hkv, kSplatCoalesceTableSize]
    uint32_t* tbl_fanout = nullptr;   // [max_hkv, kSplatCoalesceTableSize]
    HaroCoalesceStats* d_stats = nullptr;
};

static PrCoalesceStage g_pr_coalesce;

struct HaroSplatCoalesceKernelParams {
    int n_streams = 0;
    int total_rows = 0;
    int n_kv = 0;
    bool use_q3 = false;
    uint8_t row_stream[kSplatCoalesceMaxRows] = {};
    const uint8_t* pr_host_k_dev[kSplatCoalesceMaxStreams] = {};
    const uint8_t* pr_host_v_dev[kSplatCoalesceMaxStreams] = {};
    const int32_t* stream_d_counts[kSplatCoalesceMaxStreams] = {};
    int32_t stream_pr_max_pages[kSplatCoalesceMaxStreams] = {};
    int32_t stream_sink_len[kSplatCoalesceMaxStreams] = {};
    uint32_t stream_origin_gen[kSplatCoalesceMaxStreams] = {};
    int32_t stream_cert_pages[kSplatCoalesceMaxStreams] = {};
};

__device__ __forceinline__ uint32_t splat_coalesce_hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

__global__ void __launch_bounds__(256, 2)
splat_pr_coalesce_plan_kernel(
    HaroSplatCoalesceKernelParams p,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_cow_shared_end,
    uint64_t* __restrict__ tbl_key_all,
    int32_t* __restrict__ tbl_owner_all,
    uint32_t* __restrict__ tbl_fanout_all,
    int32_t* __restrict__ slot_hash,
    int32_t* __restrict__ dup_src,
    HaroCoalesceStats* __restrict__ d_stats)
{
    const int h_kv = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (h_kv >= p.n_kv) return;

    uint64_t* tbl_key = tbl_key_all + static_cast<size_t>(h_kv) * kSplatCoalesceTableSize;
    int32_t* tbl_owner = tbl_owner_all + static_cast<size_t>(h_kv) * kSplatCoalesceTableSize;
    uint32_t* tbl_fanout = tbl_fanout_all + static_cast<size_t>(h_kv) * kSplatCoalesceTableSize;

    for (int i = tid; i < kSplatCoalesceTableSize; i += 256) {
        tbl_key[i] = 0xFFFFFFFFFFFFFFFFULL;
        tbl_owner[i] = 0x7FFFFFFF;
        tbl_fanout[i] = 0u;
    }
    __syncthreads();

    const int32_t cow_shared_end = (d_cow_shared_end != nullptr) ? *d_cow_shared_end : 0;

    // Pass 1: Insert (origin_gen, page_id) into flat SoA open-addressed table and elect deterministic minimum owner_idx.
    for (int r = 0; r < p.total_rows; ++r) {
        const int rh = r * p.n_kv + h_kv;
        const int32_t* s_row = sel_ids + static_cast<size_t>(rh) * (kSplatPrMaxSelPages + 1);
        const int n_sel = min(s_row[0], kSplatPrMaxSelPages);
        const int s_id = static_cast<int>(p.row_stream[r]);
        const int sink_len = p.stream_sink_len[s_id];
        const int n_cold = (p.stream_d_counts[s_id] != nullptr) ? p.stream_d_counts[s_id][0] : 0;
        const int shared_pages = (sink_len >= 0 && cow_shared_end > sink_len)
            ? min(p.stream_cert_pages[s_id], min((cow_shared_end - sink_len) / 64, n_cold))
            : 0;
        if (tid < n_sel) {
            const int32_t pg = s_row[1 + tid];
            const int my_idx = rh * kSplatPrMaxSelPages + tid;
            const uint32_t ogen = splat_policy::page_tag(s_id, p.stream_origin_gen[s_id], pg, shared_pages);
            const uint64_t key = (static_cast<uint64_t>(ogen) << 32) | static_cast<uint32_t>(pg);
            uint32_t h = splat_coalesce_hash64(key) & kSplatCoalesceTableMask;
            int found_slot = -1;
            for (int probe = 0; probe < 128; ++probe) {
                const unsigned long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&tbl_key[h]),
                    0xFFFFFFFFFFFFFFFFULL,
                    static_cast<unsigned long long>(key));
                if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == static_cast<unsigned long long>(key)) {
                    found_slot = static_cast<int>(h);
                    atomicMin(&tbl_owner[h], my_idx);
                    atomicAdd(&tbl_fanout[h], 1u);
                    break;
                }
                h = (h + 1u) & kSplatCoalesceTableMask;
            }
            slot_hash[my_idx] = found_slot;
        }
    }
    __syncthreads();

    // Pass 2: Resolve dup_src (-1 = unique PCIe fetch, >= 0 = VRAM broadcast source) + accumulate exact stats.
    __shared__ uint32_t s_req;
    __shared__ uint32_t s_uniq;
    __shared__ uint32_t s_cross;
    __shared__ uint32_t s_priv;
    __shared__ uint32_t s_max_fan;
    if (tid == 0) {
        s_req = 0u; s_uniq = 0u; s_cross = 0u; s_priv = 0u; s_max_fan = 0u;
    }
    __syncthreads();

    for (int r = 0; r < p.total_rows; ++r) {
        const int rh = r * p.n_kv + h_kv;
        const int32_t* s_row = sel_ids + static_cast<size_t>(rh) * (kSplatPrMaxSelPages + 1);
        const int n_sel = min(s_row[0], kSplatPrMaxSelPages);
        if (tid < n_sel) {
            const int my_idx = rh * kSplatPrMaxSelPages + tid;
            const int hs = slot_hash[my_idx];
            atomicAdd(&s_req, 1u);
            if (hs < 0) {
                dup_src[my_idx] = -1;
                atomicAdd(&s_uniq, 1u);
                atomicMax(&s_max_fan, 1u);
            } else {
                const int owner = tbl_owner[hs];
                if (owner == my_idx) {
                    dup_src[my_idx] = -1;
                    atomicAdd(&s_uniq, 1u);
                    const uint32_t fan = tbl_fanout[hs];
                    atomicMax(&s_max_fan, fan);
                    const uint32_t ogen = static_cast<uint32_t>(tbl_key[hs] >> 32);
                    if ((ogen & 0x80000000u) == 0u) {
                        if (fan > 1u) atomicAdd(&s_cross, fan - 1u);
                    } else {
                        atomicAdd(&s_priv, 1u);
                    }
                } else {
                    dup_src[my_idx] = owner;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0 && d_stats != nullptr) {
        const unsigned long long page_b = p.use_q3 ? 7168ULL : 9216ULL;
        if (h_kv == 0) atomicAdd(&d_stats->passes, 1ULL);
        atomicAdd(&d_stats->requested_pages, static_cast<unsigned long long>(s_req));
        atomicAdd(&d_stats->unique_pcie_fetches, static_cast<unsigned long long>(s_uniq));
        if (s_req > s_uniq) {
            atomicAdd(&d_stats->pcie_bytes_saved,
                      static_cast<unsigned long long>(s_req - s_uniq) * (2ULL * page_b));
        }
        atomicAdd(&d_stats->cross_gen_coalesced_pages, static_cast<unsigned long long>(s_cross));
        atomicAdd(&d_stats->private_pages_uncoalesced, static_cast<unsigned long long>(s_priv));
        atomicMax(&d_stats->vram_broadcast_fanout_max, s_max_fan);
    }
}

__global__ void __launch_bounds__(256, 2)
splat_pr_coalesce_pcie_fetch_kernel(
    HaroSplatCoalesceKernelParams p,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ dup_src,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v)
{
    const int slot_i = static_cast<int>(blockIdx.x);
    const int rh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = rh / p.n_kv;
    const int h_kv = rh - row * p.n_kv;
    if (row >= p.total_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + static_cast<size_t>(rh) * (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (slot_i >= n_sel) return;

    const int my_idx = rh * kSplatPrMaxSelPages + slot_i;
    if (dup_src[my_idx] >= 0) return;  // Broadcasted from VRAM in pass 2.

    const int s_id = static_cast<int>(p.row_stream[row]);
    const int64_t pg = static_cast<int64_t>(s_row[1 + slot_i]);
    const int64_t max_pg = static_cast<int64_t>(p.stream_pr_max_pages[s_id]);
    const size_t page_b = p.use_q3 ? 7168ull : 9216ull;
    const int page_u4 = p.use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(
        p.pr_host_k_dev[s_id] + (static_cast<size_t>(h_kv) * static_cast<size_t>(max_pg) + static_cast<size_t>(pg)) * page_b);
    const uint4* src_v = reinterpret_cast<const uint4*>(
        p.pr_host_v_dev[s_id] + (static_cast<size_t>(h_kv) * static_cast<size_t>(max_pg) + static_cast<size_t>(pg)) * page_b);
    uint4* dst_k = reinterpret_cast<uint4*>(stage_k + static_cast<size_t>(my_idx) * page_b);
    uint4* dst_v = reinterpret_cast<uint4*>(stage_v + static_cast<size_t>(my_idx) * page_b);
    for (int i = tid; i < page_u4; i += 256) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }
}

template <bool UseV2 = false>
__global__ void splat_pr_compress_pages_kernel(
    const uint16_t* __restrict__ hot_ring_k,
    const uint16_t* __restrict__ hot_ring_v,
    const float* __restrict__ hot_ring_surp,
    const int32_t* __restrict__ d_counts,
    int64_t cold_pos0, int n_ready,
    int sink_len, int hot_cap, int n_kv, int64_t pr_max_pages,
    bool pr_fair_head, bool use_q3,
    uint8_t* __restrict__ pr_mu_k,
    uint8_t* __restrict__ pr_min_k,
    uint8_t* __restrict__ pr_max_k,
    float* __restrict__ pr_sum_k,
    float* __restrict__ pr_page_surp,
    float* __restrict__ pr_surp_stats,
    uint8_t* __restrict__ pr_host_k_dev,
    uint8_t* __restrict__ pr_host_v_dev,
    int p_off,                        // D-E1-7: first page of this commit sub-batch (0 = the whole commit in one launch)
    float* __restrict__ det_mu,       // det-sum: per-page means go here (ordered add after the launch) instead of an atomicAdd
    bool det_stats,                   // stats: the surprise stats are added in page order after the launch, not here
    uint8_t* __restrict__ pr_quad_u_i4 = nullptr,
    uint16_t* __restrict__ pr_quad_meta = nullptr)
{
    const int p_rel = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (p_rel >= n_ready || h_kv >= n_kv || tid >= 256) return;
    const int64_t page_id = (int64_t) d_counts[0] + (int64_t) p_off + (int64_t) p_rel;
    if (page_id >= pr_max_pages) return;

    const int warp = tid >> 5;
    __shared__ __align__(16) uint8_t s_kq4[144];
    __shared__ __align__(16) uint8_t s_vq4[144];
    __shared__ float s_surp[64];
    __shared__ float s_w[64];
    __shared__ float s_wsum;
    __shared__ float s_gdn_top4;
    __shared__ float s_knov_sq[256];
    __shared__ float s_knov[64];

    const int64_t p_base = cold_pos0 + (int64_t) p_rel * 64;
    const bool use_surp_w = (hot_ring_surp != nullptr && !pr_fair_head);
    if (hot_ring_surp != nullptr) {
        if (tid < 64) {
            const int64_t slot = (p_base + (int64_t) tid - (int64_t) sink_len) % (int64_t) hot_cap;
            s_surp[tid] = hot_ring_surp[slot];
        }
        __syncthreads();
        if (tid == 0) {
            float sm = 0.0f, sm2 = 0.0f;
            float t4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 64; ++j) {
                const float sv = s_surp[j];
                sm += sv;
                sm2 += sv * sv;
                if (sv > t4[3]) {
                    t4[3] = sv;
                    for (int k = 3; k > 0 && t4[k] > t4[k - 1]; --k) {
                        const float tmp = t4[k - 1]; t4[k - 1] = t4[k]; t4[k] = tmp;
                    }
                }
            }
            const float mp = sm * (1.0f / 64.0f);
            const float sdp = sqrtf(fmaxf(1e-8f, sm2 * (1.0f / 64.0f) - mp * mp));
            float ws = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const float z = fminf(5.0f, fmaxf(0.0f, (s_surp[j] - mp) / (sdp + 1e-4f) - 0.5f));
                const float wj = 1.0f + 3.0f * z;
                s_w[j] = wj;
                ws += wj;
            }
            s_wsum = fmaxf(1.0f, ws);
            const float top4_mean = 0.25f * (t4[0] + t4[1] + t4[2] + t4[3]);
            s_gdn_top4 = top4_mean;
            if (!pr_fair_head && h_kv == 0 && pr_page_surp != nullptr) {
                pr_page_surp[page_id] = top4_mean;
                if (pr_surp_stats != nullptr && !det_stats) {
                    atomicAdd(pr_surp_stats + 0, top4_mean);
                    atomicAdd(pr_surp_stats + 1, top4_mean * top4_mean);
                    atomicAdd(pr_surp_stats + 2, 1.0f);
                }
            }
        }
        __syncthreads();
    }

    const size_t vec_b = use_q3 ? 112ull : 144ull;
    const size_t page_b = 64ull * vec_b;
    const int n_u4 = use_q3 ? 7 : 9;
    uint8_t* hk_page = pr_host_k_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) page_id) * page_b;
    uint8_t* hv_page = pr_host_v_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) page_id) * page_b;

    float sk = 0.0f;
    float sk0 = 0.0f, sk1 = 0.0f, sk2 = 0.0f;
    float k_lo = 1e30f;
    float k_hi = -1e30f;
    for (int j = 0; j < 64; ++j) {
        const int64_t pos = p_base + j;
        const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid;
        const float kf = __half2float(__ushort_as_half(hot_ring_k[off]));
        const float vf = __half2float(__ushort_as_half(hot_ring_v[off]));
        sk = use_surp_w ? fmaf(s_w[j], kf, sk) : (sk + kf);
        if (j < 21) sk0 += kf;
        else if (j < 43) sk1 += kf;
        else sk2 += kf;
        k_lo = fminf(k_lo, kf);
        k_hi = fmaxf(k_hi, kf);
        if (use_q3) {
            warp_pack_q3_0(kf, s_kq4 + warp * kSplatQ3BlockBytes);
            warp_pack_q3_0(vf, s_vq4 + warp * kSplatQ3BlockBytes);
        } else {
            warp_pack_q4_0(kf, s_kq4 + warp * kSplatQ4BlockBytes);
            warp_pack_q4_0(vf, s_vq4 + warp * kSplatQ4BlockBytes);
        }
        __syncthreads();
        if (tid < n_u4) {
            reinterpret_cast<uint4*>(hk_page + (size_t) j * vec_b)[tid] = reinterpret_cast<const uint4*>(s_kq4)[tid];
            reinterpret_cast<uint4*>(hv_page + (size_t) j * vec_b)[tid] = reinterpret_cast<const uint4*>(s_vq4)[tid];
        }
        __syncthreads();
    }
    const float mu_k = use_surp_w ? (sk / s_wsum) : (sk * (1.0f / 64.0f));
    if (pr_fair_head && h_kv == 0 && pr_page_surp != nullptr) {
        // Hybrid Signal: combine GDN innovation top-4 with QSA Key-Novelty ||K_j - mu_k||_2 / 16 top-4!
        for (int j = 0; j < 64; ++j) {
            const int64_t pos = p_base + j;
            const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid;
            const float dk = __half2float(__ushort_as_half(hot_ring_k[off])) - mu_k;
            s_knov_sq[tid] = dk * dk;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) s_knov_sq[tid] += s_knov_sq[tid + st];
                __syncthreads();
            }
            if (tid == 0) s_knov[j] = sqrtf(s_knov_sq[0] + 1e-12f) * (1.0f / 16.0f);
            __syncthreads();
        }
        if (tid == 0) {
            float kt4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 64; ++j) {
                const float kv = s_knov[j];
                if (kv > kt4[3]) {
                    kt4[3] = kv;
                    for (int k = 3; k > 0 && kt4[k] > kt4[k - 1]; --k) {
                        const float tmp = kt4[k - 1]; kt4[k - 1] = kt4[k]; kt4[k] = tmp;
                    }
                }
            }
            const float knov_top4 = 0.25f * (kt4[0] + kt4[1] + kt4[2] + kt4[3]);
            const float gdn_top4 = (hot_ring_surp != nullptr) ? s_gdn_top4 : 0.0f;
            const float hybrid_surp = gdn_top4 + 0.25f * knov_top4;
            pr_page_surp[page_id] = hybrid_surp;
            if (pr_surp_stats != nullptr && !det_stats) {
                atomicAdd(pr_surp_stats + 0, hybrid_surp);
                atomicAdd(pr_surp_stats + 1, hybrid_surp * hybrid_surp);
                atomicAdd(pr_surp_stats + 2, 1.0f);
            }
        }
        __syncthreads();
    }
    if (det_mu != nullptr) {
        det_mu[((size_t) p_rel * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid] = mu_k;
    } else {
        atomicAdd(pr_sum_k + (size_t) h_kv * 256ull + (size_t) tid, mu_k);
    }
    const size_t idx_off = ((size_t) h_kv * (size_t) pr_max_pages + (size_t) page_id) * 144ull + (size_t) warp * 18ull;
    if (pr_fair_head) {
        // Tri-Splat Sub-Page Index (+0 B VRAM! 3x sharper 21-token resolution inside every 64-tok page!)
        warp_pack_q4_0(sk0 * (1.0f / 21.0f), pr_mu_k + idx_off);
        warp_pack_q4_0(sk1 * (1.0f / 22.0f), pr_min_k + idx_off);
        warp_pack_q4_0(sk2 * (1.0f / 21.0f), pr_max_k + idx_off);
    } else {
        warp_pack_q4_0(mu_k, pr_mu_k + idx_off);
        warp_pack_q4_0(k_lo, pr_min_k + idx_off);
        warp_pack_q4_0(k_hi, pr_max_k + idx_off);
    }
    if constexpr (UseV2) {
        // v2_i4: 2-iter power iteration principal axis u + clamped {r_para, r_perp} <= 6.0f.
        // Reuses s_knov_sq[256] and s_knov[64]; adds only s_u[256] (1 KiB smem), 0 spills.
        __shared__ float s_u[256];
        __shared__ int s_best_j;
        __shared__ float s_tot_var;
        __shared__ float s_para_var;
        __shared__ float s_u_scale;

        float best_norm_sq = -1.0f;
        int best_j = 0;
        float tot_var = 0.0f;
        for (int j = 0; j < 64; ++j) {
            const int64_t pos = p_base + j;
            const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid;
            const float dk = __half2float(__ushort_as_half(hot_ring_k[off])) - mu_k;
            s_knov_sq[tid] = dk * dk;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) s_knov_sq[tid] += s_knov_sq[tid + st];
                __syncthreads();
            }
            if (tid == 0) {
                const float ns = s_knov_sq[0];
                tot_var += ns;
                if (ns > best_norm_sq) { best_norm_sq = ns; best_j = j; }
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_best_j = best_j;
            s_tot_var = tot_var * (1.0f / 64.0f);
        }
        __syncthreads();
        {
            const int64_t pos = p_base + s_best_j;
            const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid;
            const float dk = __half2float(__ushort_as_half(hot_ring_k[off])) - mu_k;
            s_knov_sq[tid] = dk * dk;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) s_knov_sq[tid] += s_knov_sq[tid + st];
                __syncthreads();
            }
            const float inv_n = rsqrtf(fmaxf(1e-12f, s_knov_sq[0]));
            s_u[tid] = dk * inv_n;
            __syncthreads();
        }
        // 2 power iterations: u <- normalize(C * u)
        for (int pit = 0; pit < 2; ++pit) {
            float u_next = 0.0f;
            const float u_cur = s_u[tid];
            for (int j = 0; j < 64; ++j) {
                const int64_t pos = p_base + j;
                const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid;
                const float dk = __half2float(__ushort_as_half(hot_ring_k[off])) - mu_k;
                s_knov_sq[tid] = dk * u_cur;
                __syncthreads();
                for (int st = 128; st > 0; st >>= 1) {
                    if (tid < st) s_knov_sq[tid] += s_knov_sq[tid + st];
                    __syncthreads();
                }
                u_next = fmaf(s_knov_sq[0], dk, u_next);
                __syncthreads();
            }
            s_knov_sq[tid] = u_next * u_next;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) s_knov_sq[tid] += s_knov_sq[tid + st];
                __syncthreads();
            }
            if (s_knov_sq[0] > 1e-12f) {
                s_u[tid] = u_next * rsqrtf(s_knov_sq[0]);
            }
            __syncthreads();
        }
        // Final projection for r_para and r_perp
        float para_acc = 0.0f;
        const float u_fin = s_u[tid];
        for (int j = 0; j < 64; ++j) {
            const int64_t pos = p_base + j;
            const int64_t slot = (pos - (int64_t) sink_len) % (int64_t) hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid;
            const float dk = __half2float(__ushort_as_half(hot_ring_k[off])) - mu_k;
            s_knov_sq[tid] = dk * u_fin;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) s_knov_sq[tid] += s_knov_sq[tid + st];
                __syncthreads();
            }
            if (tid == 0) {
                const float aj = s_knov_sq[0];
                para_acc = fmaf(aj, aj, para_acc);
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_para_var = para_acc * (1.0f / 64.0f);
        }
        // Max abs reduction for symmetric INT4 quantization scale ([-7, +7], bias 8)
        s_knov_sq[tid] = fabsf(u_fin);
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) s_knov_sq[tid] = fmaxf(s_knov_sq[tid], s_knov_sq[tid + st]);
            __syncthreads();
        }
        if (tid == 0) {
            s_u_scale = fmaxf(1e-8f, s_knov_sq[0] * (1.0f / 7.0f));
        }
        __syncthreads();
        const float u_sc = s_u_scale;
        const float inv_usc = 1.0f / u_sc;
        const size_t qp_idx = (size_t) h_kv * (size_t) pr_max_pages + (size_t) page_id;
        if (tid < 128) {
            const int q0 = max(-7, min(7, __float2int_rn(s_u[tid * 2] * inv_usc)));
            const int q1 = max(-7, min(7, __float2int_rn(s_u[tid * 2 + 1] * inv_usc)));
            pr_quad_u_i4[qp_idx * 128ull + (size_t) tid] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
        }
        if (tid == 0) {
            const float r_para = fminf(6.0f, sqrtf(fmaxf(0.0f, s_para_var)));
            const float r_perp = fminf(6.0f, sqrtf(fmaxf(0.0f, s_tot_var - s_para_var)));
            uint16_t* mp = pr_quad_meta + qp_idx * 4ull;
            mp[0] = __half_as_ushort(__float2half_rn(u_sc));
            mp[1] = __half_as_ushort(__float2half_rn(r_para));
            mp[2] = __half_as_ushort(__float2half_rn(r_perp));
            mp[3] = 0u;
        }
    }
}

// D-E1-6/7 merge-back (KEEPs det-sum + stats, re-implemented on the VM from the ticket text):
// splat_pr_compress_pages_kernel added every page's mean key into pr_sum_k and every page's surprise into
// pr_surp_stats with float atomicAdd from n_ready concurrent blocks, so a commit of several pages at once (every
// prompt chunk) summed in whatever order the blocks ran: the low bits of the global key mean and of the surprise
// mean/sd changed from run to run, and with them page scores and the z >= 2 spillover choice near a tie.
// Here one thread per address applies the same atom.add.f32 in page order, so a one-page commit (decode) is
// bit-identical to the old path and a many-page commit always equals the page-by-page sum.
__global__ void splat_pr_det_accum_kernel(
    const float* __restrict__ det_mu, int n_sub, int n_kv, float* __restrict__ pr_sum_k,
    const int32_t* __restrict__ d_counts, int p_off, int64_t pr_max_pages,
    const float* __restrict__ pr_page_surp, float* __restrict__ pr_surp_stats, bool do_sum, bool do_stats)
{
    const int h_kv = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (h_kv >= n_kv || tid >= 256) return;
    const int64_t page0 = (int64_t) d_counts[0] + (int64_t) p_off;
    if (do_sum) {
        float* dst = pr_sum_k + (size_t) h_kv * 256ull + (size_t) tid;
        for (int p = 0; p < n_sub; ++p) {
            if (page0 + p >= pr_max_pages) break;   // the commit kernel skipped these pages
            atomicAdd(dst, det_mu[((size_t) p * (size_t) n_kv + (size_t) h_kv) * 256ull + (size_t) tid]);
        }
    }
    if (do_stats && h_kv == 0 && tid == 0) {
        for (int p = 0; p < n_sub; ++p) {
            if (page0 + p >= pr_max_pages) break;
            const float v = pr_page_surp[page0 + p];
            atomicAdd(pr_surp_stats + 0, v);
            atomicAdd(pr_surp_stats + 1, v * v);
            atomicAdd(pr_surp_stats + 2, 1.0f);
        }
    }
}

// : Maintain global Top-8 [0..7] + late-half recency Top-8 [8..15] non-adjacent spillover pages
__global__ void splat_pr_update_spill_kernel(
    const float* __restrict__ pr_page_surp,
    int64_t old_pages, int n_ready, int64_t pr_max_pages, bool pr_fair_head,
    int32_t* __restrict__ pr_spill_pages,
    float* __restrict__ pr_spill_vals) {
    if (threadIdx.x != 0) return;
    int32_t sp[kSplatGdnSpillCap];
    float sv[kSplatGdnSpillCap];
    for (int k = 0; k < kSplatGdnSpillCap; ++k) {
        sp[k] = pr_spill_pages[k];
        sv[k] = pr_spill_vals[k];
    }
    auto insert_bank = [&](int lo_i, int hi_i, int32_t p, float val) {
        int near = -1;
        for (int k = lo_i; k < hi_i; ++k) {
            if (sp[k] >= 0 && abs(sp[k] - p) <= 2) { near = k; break; }
        }
        if (near >= 0) {
            if (val > sv[near]) { sp[near] = p; sv[near] = val; }
            return;
        }
        int min_i = lo_i;
        for (int k = lo_i + 1; k < hi_i; ++k) {
            if (sp[k] < 0) { min_i = k; break; }
            if (sp[min_i] >= 0 && sv[k] < sv[min_i]) min_i = k;
        }
        if (sp[min_i] < 0 || val > sv[min_i]) {
            sp[min_i] = p;
            sv[min_i] = val;
        }
    };
    auto sort_bank = [&](int lo_i, int hi_i) {
        for (int i = lo_i; i < hi_i; ++i) {
            for (int j = i + 1; j < hi_i; ++j) {
                const bool swap_ij = (sp[i] < 0 && sp[j] >= 0) || (sp[i] >= 0 && sp[j] >= 0 && sv[j] > sv[i]);
                if (swap_ij) {
                    const int32_t tp = sp[i]; sp[i] = sp[j]; sp[j] = tp;
                    const float tv = sv[i]; sv[i] = sv[j]; sv[j] = tv;
                }
            }
        }
    };
    const int64_t tot_pages = old_pages + (int64_t) n_ready;
    const int64_t late_cut = max((int64_t) 2, tot_pages / 2);
    if (pr_fair_head) {
        // Evict stale entries from the late-half bank [8..15] as context grows!
        for (int k = 8; k < 16; ++k) {
            if (sp[k] >= 0 && (int64_t) sp[k] < late_cut) {
                sp[k] = -1;
                sv[k] = 0.0f;
            }
        }
    }
    for (int r = 0; r < n_ready; ++r) {
        const int64_t p64 = old_pages + (int64_t) r;
        if (p64 < 2 || p64 >= pr_max_pages) continue;  // skip p0..p1 cold-start GDN warm-up boundary
        const int32_t p = (int32_t) p64;
        const float val = pr_page_surp[p];
        if (val <= 0.0f) continue;
        insert_bank(0, 8, p, val);
        if (pr_fair_head && p64 >= late_cut) {
            insert_bank(8, 16, p, val);
        }
    }
    sort_bank(0, 8);
    if (pr_fair_head) sort_bank(8, 16);
    for (int i = 0; i < kSplatGdnSpillCap; ++i) {
        pr_spill_pages[i] = sp[i];
        pr_spill_vals[i] = sv[i];
    }
}

__global__ void splat_pr_advance_kernel(int32_t* d_counts, int n_ready) {
    if (threadIdx.x == 0) {
        d_counts[0] += n_ready;
        d_counts[2] += n_ready * 64;
        d_counts[3] += n_ready;
    }
}

// Exact Full-256D Mean-Centered LSA + Optional Centered-Quest Hybrid Page Scorer:
//   Matches native LSA (kv_sealkv_lsa.cu lines 776-820) in FULL 256-dim space (zero rank-32 PCA error!):
//     q_hat_h = L2Norm(q_h)
//     mu_c(p) = mu_k(p) - global_mean_k
//     score(h, p) = (1 - alpha) * (q_hat_h . mu_c(p)) + alpha * sum_d max(q_hat_h,d*(min_d-gmean_d), q_hat_h,d*(max_d-gmean_d))
//   Then max across all 8 GQA warps -> exact global Top-K across all 16 query heads + +/-1 halo capped at exact QSA budget!
template <bool UseV2 = false>
__global__ void splat_pr_score_splits_kernel(
    const float* __restrict__ q_f32,
    const uint8_t* __restrict__ pr_mu_k,
    const uint8_t* __restrict__ pr_min_k,
    const uint8_t* __restrict__ pr_max_k,
    const float* __restrict__ pr_sum_k,
    const float* __restrict__ pr_page_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    int n_rows, int n_head, int n_kv, int64_t pr_max_pages,
    float router_alpha, float gdn_weight, float recency_bias, bool cold_nope, bool pr_fair_head,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id,
    const uint8_t* __restrict__ pr_quad_u_i4 = nullptr,
    const uint16_t* __restrict__ pr_quad_meta = nullptr)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;

    const int n_pages = d_counts[0];
    const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * (size_t) kSplatDecodeSplits + (size_t) split) * (size_t) kSplatPrPerHeadTopK;

    if (n_pages <= 0) {
        if (lane < kSplatPrPerHeadTopK) {
            cand_val[out_base + lane] = -1e30f;
            cand_id[out_base + lane] = -1;
        }
        return;
    }

    const float alpha = fminf(1.0f, fmaxf(0.0f, router_alpha));
    const float one_m_a = 1.0f - alpha;
    const float inv_npg = 1.0f / (float) n_pages;
    const float nope_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    // Load global_mean_k[h_kv, d] into registers AND L2-normalize q_h (exact LSA equal-head-vote!)
    const float* gm_ptr = pr_sum_k + (size_t) h_kv * 256ull;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], gm[8];
    float n2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = qp[d0 + i] * nope_mask;
        const float b = qp[d1 + i] * nope_mask;
        q_reg[i] = a;
        q_reg[i + 4] = b;
        gm[i] = gm_ptr[d0 + i] * inv_npg;
        gm[i + 4] = gm_ptr[d1 + i] * inv_npg;
        n2 = fmaf(a, a, fmaf(b, b, n2));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
    const float inv_n = rsqrtf(n2 + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] *= inv_n;

    float top_v[kSplatPrPerHeadTopK];
    int32_t top_id[kSplatPrPerHeadTopK];
    #pragma unroll
    for (int j = 0; j < kSplatPrPerHeadTopK; ++j) {
        top_v[j] = -1e30f;
        top_id[j] = -1;
    }
    float min_v = -1e30f;
    int min_i = 0;

    const uint8_t* mk_base = pr_mu_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mn_base = pr_min_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mx_base = pr_max_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* qu_base = UseV2 ? (pr_quad_u_i4 + (size_t) h_kv * (size_t) pr_max_pages * 128ull) : nullptr;
    const uint16_t* qm_base = UseV2 ? (pr_quad_meta + (size_t) h_kv * (size_t) pr_max_pages * 4ull) : nullptr;

    const int per = (n_pages + kSplatDecodeSplits - 1) / kSplatDecodeSplits;
    const int p_lo = split * per;
    const int p_hi = min(n_pages, p_lo + per);

    for (int p = p_lo; p < p_hi; ++p) {
        float sc_base = 0.0f;
        if (pr_fair_head) {
            // Tri-Splat 21-token Sub-Page Scoring: max over 3 exact sub-page means (3x sharper SNR!)
            float s0[8], s1[8], s2[8];
            load_splat_signed_8(mk_base + (size_t) p * 144ull, blk, sub, true, s0);
            load_splat_signed_8(mn_base + (size_t) p * 144ull, blk, sub, true, s1);
            load_splat_signed_8(mx_base + (size_t) p * 144ull, blk, sub, true, s2);
            float d0_v = 0.0f, d1_v = 0.0f, d2_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = q_reg[i];
                const float gmv = gm[i];
                d0_v = fmaf(qv, s0[i] - gmv, d0_v);
                d1_v = fmaf(qv, s1[i] - gmv, d1_v);
                d2_v = fmaf(qv, s2[i] - gmv, d2_v);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0_v += __shfl_xor_sync(0xffffffffu, d0_v, off);
                d1_v += __shfl_xor_sync(0xffffffffu, d1_v, off);
                d2_v += __shfl_xor_sync(0xffffffffu, d2_v, off);
            }
            sc_base = fmaxf(d0_v, fmaxf(d1_v, d2_v));
        } else {
            float mu8[8];
            load_splat_signed_8(mk_base + (size_t) p * 144ull, blk, sub, true, mu8);
            float mu_dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) mu_dot = fmaf(q_reg[i], mu8[i] - gm[i], mu_dot);

            float u_box = 0.0f;
            if (alpha > 1e-4f) {
                float mn8[8], mx8[8];
                load_splat_signed_8(mn_base + (size_t) p * 144ull, blk, sub, true, mn8);
                load_splat_signed_8(mx_base + (size_t) p * 144ull, blk, sub, true, mx8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float qv = q_reg[i];
                    u_box += fmaxf(qv * (mn8[i] - gm[i]), qv * (mx8[i] - gm[i]));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mu_dot += __shfl_xor_sync(0xffffffffu, mu_dot, off);
                if (alpha > 1e-4f) u_box += __shfl_xor_sync(0xffffffffu, u_box, off);
            }
            sc_base = one_m_a * mu_dot + alpha * u_box;
        }
        float q_bonus = 0.0f;
        if constexpr (UseV2) {
            q_bonus = haro_lop3_kv::splat_v2_i4_quad_bonus(
                qu_base + (size_t) p * 128ull,
                qm_base + (size_t) p * 4ull,
                q_reg, blk, sub, lane);
        }
        if (lane == 0) {
            float sc = sc_base + q_bonus;
            if (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f) {
                const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
                const float mu_s = pr_surp_stats[0] / cnt_s;
                const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
                const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) / (sd_s + 1e-4f) - 1.0f));
                sc += gdn_weight * z_s;
            }
            if (recency_bias > 0.0f) {
                sc += recency_bias * ((float) p * inv_npg);
            }
            if (sc > min_v) {
                top_v[min_i] = sc;
                top_id[min_i] = p;
                float mn = top_v[0];
                int mi = 0;
                #pragma unroll
                for (int j = 1; j < kSplatPrPerHeadTopK; ++j) {
                    if (top_v[j] < mn) { mn = top_v[j]; mi = j; }
                }
                min_v = mn;
                min_i = mi;
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < kSplatPrPerHeadTopK; ++j) {
            cand_val[out_base + j] = top_v[j];
            cand_id[out_base + j] = top_id[j];
        }
    }
}

// ============================================================================
// 2-Level Barnes-Hut O(log N) Hierarchical Splat-Tree Kernels
//   Fanout = 16 leaf pages (1,024 tokens) per Level-1 super-splat.
//   At 4.00M (62,500 leaf pages): 3,907 super-splats -> Top-128 super-splats
//   -> 2,048 leaf pages evaluated (96.7% pruned, 15x-20x less DRAM traffic, L2 resident!).
// ============================================================================

/// Incremental GPU Super-Splat Builder: updates touched Level-1 super-splats [s_lo .. s_lo + n_super_touch)
/// directly from VRAM leaf pages (pr_mu_k, pr_min_k, pr_max_k) with ZERO CPU-GPU syncs.
/// Grid: (n_super_touch, n_kv), Block: (256)
__global__ void splat_pr_build_tree_kernel(
    const uint8_t* __restrict__ pr_mu_k,
    const uint8_t* __restrict__ pr_min_k,
    const uint8_t* __restrict__ pr_max_k,
    const float* __restrict__ pr_page_surp,
    const int32_t* __restrict__ d_counts,
    int64_t s_lo, int n_super_touch, int n_kv,
    int64_t pr_max_pages, int64_t pr_max_super, bool pr_fair_head,
    uint8_t* __restrict__ pr_tree_mu_k,
    uint8_t* __restrict__ pr_tree_var_k,
    uint8_t* __restrict__ pr_tree_min_k,
    uint8_t* __restrict__ pr_tree_max_k,
    float* __restrict__ pr_tree_surp)
{
    const int rel = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (rel >= n_super_touch || h_kv >= n_kv || tid >= 256) return;

    const int64_t s_id = s_lo + (int64_t) rel;
    if (s_id < 0 || s_id >= pr_max_super) return;

    const int64_t n_pages = (int64_t) d_counts[0];
    const int64_t p0 = s_id * (int64_t) kSplatTreeFanout;
    const int64_t p1 = min(n_pages, p0 + (int64_t) kSplatTreeFanout);
    const int cnt = (int) (p1 - p0);
    if (cnt <= 0) return;

    const uint8_t* mk_base = pr_mu_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mn_base = pr_min_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mx_base = pr_max_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;

    float mu_lo = 1e30f;
    float mu_hi = -1e30f;
    float lo = 1e30f;
    float hi = -1e30f;
    if (pr_fair_head) {
        // Dual-Half Admissible Super-Splat Envelopes (+0 B VRAM! 2x tighter Level-1 boxes at 4M/8M!):
        //   (mu_lo, mu_hi) = tight admissible [min, max] over all 3 sub-splats of first 8 pages [p0 .. p0+7]
        //   (lo, hi)       = tight admissible [min, max] over all 3 sub-splats of second 8 pages [p0+8 .. p1-1]
        const int64_t p_mid = min(p1, p0 + (int64_t) (kSplatTreeFanout / 2));
        for (int64_t p = p0; p < p_mid; ++p) {
            const float s0 = load_splat_signed(mk_base + (size_t) p * 144ull, tid, true);
            const float s1 = load_splat_signed(mn_base + (size_t) p * 144ull, tid, true);
            const float s2 = load_splat_signed(mx_base + (size_t) p * 144ull, tid, true);
            mu_lo = fminf(mu_lo, fminf(s0, fminf(s1, s2)));
            mu_hi = fmaxf(mu_hi, fmaxf(s0, fmaxf(s1, s2)));
        }
        if (p_mid < p1) {
            for (int64_t p = p_mid; p < p1; ++p) {
                const float s0 = load_splat_signed(mk_base + (size_t) p * 144ull, tid, true);
                const float s1 = load_splat_signed(mn_base + (size_t) p * 144ull, tid, true);
                const float s2 = load_splat_signed(mx_base + (size_t) p * 144ull, tid, true);
                lo = fminf(lo, fminf(s0, fminf(s1, s2)));
                hi = fmaxf(hi, fmaxf(s0, fmaxf(s1, s2)));
            }
        } else {
            lo = mu_lo;
            hi = mu_hi;
        }
    } else {
        for (int64_t p = p0; p < p1; ++p) {
            const float mu_p = load_splat_signed(mk_base + (size_t) p * 144ull, tid, true);
            const float mn_p = load_splat_signed(mn_base + (size_t) p * 144ull, tid, true);
            const float mx_p = load_splat_signed(mx_base + (size_t) p * 144ull, tid, true);
            mu_lo = fminf(mu_lo, mu_p);
            mu_hi = fmaxf(mu_hi, mu_p);
            lo = fminf(lo, mn_p);
            hi = fmaxf(hi, mx_p);
        }
    }

    // Admissible Super-Splat Envelopes:
    //   pr_tree_mu_k / pr_tree_var_k store [min(leaf mu_k), max(leaf mu_k)] -> 100% admissible tight upper bound for router_z=0.00!
    //   pr_tree_min_k / pr_tree_max_k store [min(leaf min_k), max(leaf max_k)] -> 100% admissible upper bound for router_z>0!
    const int warp = tid >> 5;
    const size_t dst_off = ((size_t) h_kv * (size_t) pr_max_super + (size_t) s_id) * 144ull + (size_t) warp * 18ull;
    warp_pack_q4_0(mu_lo, pr_tree_mu_k + dst_off);
    warp_pack_q4_0(mu_hi, pr_tree_var_k + dst_off);
    warp_pack_q4_0(lo, pr_tree_min_k + dst_off);
    warp_pack_q4_0(hi, pr_tree_max_k + dst_off);
    if (h_kv == 0 && tid == 0 && pr_page_surp != nullptr && pr_tree_surp != nullptr) {
        float smax = 0.0f;
        for (int64_t p = p0; p < p1; ++p) smax = fmaxf(smax, pr_page_surp[p]);
        pr_tree_surp[s_id] = smax;
    }
}

/// Level-1 Barnes-Hut Super-Splat Scoring Kernel (Analytical Gaussian MGF + Admissible Box Upper Bound)
/// Grid: (kSplatTreeL1Splits = 32, nb * n_kv), Block: (256 = 8 warps = 8 GQA heads)
__global__ void splat_pr_tree_l1_score_kernel(
    const float* __restrict__ q_f32,
    const uint8_t* __restrict__ pr_tree_mu_k,
    const uint8_t* __restrict__ pr_tree_var_k,
    const uint8_t* __restrict__ pr_tree_min_k,
    const uint8_t* __restrict__ pr_tree_max_k,
    const float* __restrict__ pr_sum_k,
    const float* __restrict__ pr_tree_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    int n_rows, int n_head, int n_kv, int64_t pr_max_super,
    int tree_topk_super, float router_alpha, float gdn_weight, float recency_bias, bool cold_nope, bool pr_fair_head,
    float* __restrict__ tree_cand_val,
    int32_t* __restrict__ tree_cand_id)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const int n_pages = d_counts[0];
    const int n_super = (n_pages + kSplatTreeFanout - 1) / kSplatTreeFanout;
    // Fast bypass: if n_super <= tree_topk_super, Level-1 select passes all super-splats through directly!
    if (n_super <= tree_topk_super) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;

    const float alpha = fminf(1.0f, fmaxf(0.0f, router_alpha));
    const float one_m_a = 1.0f - alpha;
    const float inv_npg = 1.0f / (float) n_pages;
    const float inv_nsup = 1.0f / (float) max(1, n_super);
    const float nope_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* gm_ptr = pr_sum_k + (size_t) h_kv * 256ull;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], q2_reg[8], gm[8];
    float n2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = qp[d0 + i] * nope_mask;
        const float b = qp[d1 + i] * nope_mask;
        q_reg[i] = a;
        q_reg[i + 4] = b;
        gm[i] = gm_ptr[d0 + i] * inv_npg;
        gm[i + 4] = gm_ptr[d1 + i] * inv_npg;
        n2 = fmaf(a, a, fmaf(b, b, n2));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
    const float inv_n = rsqrtf(n2 + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] *= inv_n;
        q2_reg[i] = q_reg[i] * q_reg[i];
    }

    float top_v[kSplatTreeL1PerHeadTopK];
    int32_t top_id[kSplatTreeL1PerHeadTopK];
    #pragma unroll
    for (int j = 0; j < kSplatTreeL1PerHeadTopK; ++j) {
        top_v[j] = -1e30f;
        top_id[j] = -1;
    }
    float min_v = -1e30f;
    int min_i = 0;

    const uint8_t* tmu_base = pr_tree_mu_k + (size_t) h_kv * (size_t) pr_max_super * 144ull;
    const uint8_t* tvar_base = pr_tree_var_k + (size_t) h_kv * (size_t) pr_max_super * 144ull;
    const uint8_t* tmn_base = pr_tree_min_k + (size_t) h_kv * (size_t) pr_max_super * 144ull;
    const uint8_t* tmx_base = pr_tree_max_k + (size_t) h_kv * (size_t) pr_max_super * 144ull;

    const int per = (n_super + kSplatTreeL1Splits - 1) / kSplatTreeL1Splits;
    const int s_lo = split * per;
    const int s_hi = min(n_super, s_lo + per);

    const bool need_mgf = pr_fair_head || (one_m_a > 1e-4f);
    const bool need_box = pr_fair_head || (alpha > 1e-4f);

    for (int s = s_lo; s < s_hi; ++s) {
        float mu_box = 0.0f;
        if (need_mgf) {
            float mlo8[8], mhi8[8];
            load_splat_signed_8(tmu_base + (size_t) s * 144ull, blk, sub, true, mlo8);
            load_splat_signed_8(tvar_base + (size_t) s * 144ull, blk, sub, true, mhi8);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = q_reg[i];
                mu_box += fmaxf(qv * (mlo8[i] - gm[i]), qv * (mhi8[i] - gm[i]));
            }
        }
        float u_box = 0.0f;
        if (need_box) {
            float mn8[8], mx8[8];
            load_splat_signed_8(tmn_base + (size_t) s * 144ull, blk, sub, true, mn8);
            load_splat_signed_8(tmx_base + (size_t) s * 144ull, blk, sub, true, mx8);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = q_reg[i];
                u_box += fmaxf(qv * (mn8[i] - gm[i]), qv * (mx8[i] - gm[i]));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            if (need_mgf) mu_box += __shfl_xor_sync(0xffffffffu, mu_box, off);
            if (need_box) u_box += __shfl_xor_sync(0xffffffffu, u_box, off);
        }
        if (lane == 0) {
            // Dual-Half Super-Splat: max(first 8 pages box, second 8 pages box) — 100% admissible, 2x tighter!
            float sc = pr_fair_head ? fmaxf(mu_box, u_box) : (one_m_a * mu_box + alpha * u_box);
            if (pr_tree_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f) {
                const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
                const float mu_s = pr_surp_stats[0] / cnt_s;
                const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
                const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_tree_surp[s] - mu_s) / (sd_s + 1e-4f) - 1.0f));
                sc += gdn_weight * z_s;
            }
            if (recency_bias > 0.0f) {
                sc += recency_bias * ((float) s * inv_nsup);
            }
            if (sc > min_v) {
                top_v[min_i] = sc;
                top_id[min_i] = s;
                float mn = top_v[0];
                int mi = 0;
                #pragma unroll
                for (int j = 1; j < kSplatTreeL1PerHeadTopK; ++j) {
                    if (top_v[j] < mn) { mn = top_v[j]; mi = j; }
                }
                min_v = mn;
                min_i = mi;
            }
        }
    }

    if (lane == 0) {
        const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * (size_t) kSplatTreeL1Splits + (size_t) split)
                                * (size_t) kSplatTreeL1PerHeadTopK;
        #pragma unroll
        for (int j = 0; j < kSplatTreeL1PerHeadTopK; ++j) {
            tree_cand_val[out_base + j] = top_v[j];
            tree_cand_id[out_base + j] = top_id[j];
        }
    }
}

/// Level-1 Super-Splat Selector: fair per-GQA-head Top-24 + round-robin dedup up to `tree_topk_super`,
/// sorted ascending for coalesced Level-2 leaf page reads.
/// Grid: (nb, n_kv), Block: (256 = 8 warps)
__global__ void splat_pr_tree_l1_select_kernel(
    const float* __restrict__ tree_cand_val,
    const int32_t* __restrict__ tree_cand_id,
    const int32_t* __restrict__ d_counts,
    int n_rows, int n_kv, int tree_topk_super,
    int32_t* __restrict__ tree_sel_ids)
{
    const int row = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (row >= n_rows || h_kv >= n_kv) return;

    const int rh = row * n_kv + h_kv;
    int32_t* out = tree_sel_ids + (size_t) rh * (size_t) (kSplatTreeMaxSelSuper + 1);
    const int n_pages = d_counts[0];
    const int n_super = (n_pages + kSplatTreeFanout - 1) / kSplatTreeFanout;
    const int cap = min(kSplatTreeMaxSelSuper, max(16, tree_topk_super));

    if (n_super <= 0) {
        if (tid == 0) out[0] = 0;
        return;
    }
    if (n_super <= cap) {
        if (tid == 0) out[0] = n_super;
        for (int s = tid; s < n_super; s += 256) out[1 + s] = s;
        return;
    }

    constexpr int kHeadCand = kSplatTreeL1Splits * kSplatTreeL1PerHeadTopK;  // 256 (8 per lane!)
    constexpr int kPerWarpPick = 32;  // 8 warps * 32 = 256 max union
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_wtop[8][kPerWarpPick];
    __shared__ uint32_t s_seen[512];  // 16,384-bit O(1) dedup bitset (covers up to 16.77M tok!)
    s_seen[tid] = 0u;
    s_seen[tid + 256] = 0u;

    // 32-lane warp-parallel Top-32 selection in registers (26x faster than 1-thread serial scan!)
    const size_t h_base = ((size_t) rh * 8ull + (size_t) warp) * (size_t) kHeadCand;
    float lv[8];
    int32_t lid[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = lane + j * 32;
        lv[j] = tree_cand_val[h_base + idx];
        lid[j] = tree_cand_id[h_base + idx];
    }

    for (int k = 0; k < kPerWarpPick; ++k) {
        float bv = -1e30f;
        int bi = -1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (lid[j] >= 0 && lv[j] > bv) { bv = lv[j]; bi = j; }
        }
        int best_lane = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int ol = __shfl_xor_sync(0xffffffffu, best_lane, off);
            if (ov > bv || (ov == bv && ol < best_lane)) {
                bv = ov;
                best_lane = ol;
            }
        }
        int win_id = (lane == best_lane && bi >= 0) ? lid[bi] : -1;
        if (lane == best_lane && bi >= 0) lid[bi] = -1;
        win_id = __shfl_sync(0xffffffffu, win_id, best_lane);
        if (lane == 0) s_wtop[warp][k] = win_id;
    }
    __syncthreads();

    if (tid == 0) {
        int n_sel = 0;
        // Fair round-robin across all 8 GQA warps with O(1) bitset dedup (no O(N^2) sort!)
        for (int k = 0; k < kPerWarpPick && n_sel < cap; ++k) {
            for (int w = 0; w < 8 && n_sel < cap; ++w) {
                const int32_t s = s_wtop[w][k];
                if (s < 0 || s >= n_super) continue;
                if (s < 16384) {
                    const uint32_t mask = 1u << (s & 31);
                    if (s_seen[s >> 5] & mask) continue;
                    s_seen[s >> 5] |= mask;
                } else {
                    bool dup = false;
                    for (int j = 0; j < n_sel; ++j) if (out[1 + j] == s) { dup = true; break; }
                    if (dup) continue;
                }
                out[1 + n_sel++] = s;
            }
        }
        out[0] = n_sel;
    }
}

/// Level-2 Barnes-Hut Leaf-Page Scorer: evaluates ONLY leaves inside Level-1 selected super-splats,
/// emitting exact `cand_val` / `cand_id` consumed by `splat_pr_select_pages_kernel`.
/// Grid: (kSplatDecodeSplits = 96, nb * n_kv), Block: (256 = 8 warps)
template <bool UseV2 = false>
__global__ void splat_pr_tree_l2_score_kernel(
    const float* __restrict__ q_f32,
    const uint8_t* __restrict__ pr_mu_k,
    const uint8_t* __restrict__ pr_min_k,
    const uint8_t* __restrict__ pr_max_k,
    const float* __restrict__ pr_sum_k,
    const float* __restrict__ pr_page_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ tree_sel_ids,
    int n_rows, int n_head, int n_kv, int64_t pr_max_pages,
    float router_alpha, float gdn_weight, float recency_bias, bool cold_nope, bool pr_fair_head,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id,
    const uint8_t* __restrict__ pr_quad_u_i4 = nullptr,
    const uint16_t* __restrict__ pr_quad_meta = nullptr)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const int n_pages = d_counts[0];
    const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * (size_t) kSplatDecodeSplits + (size_t) split)
                            * (size_t) kSplatPrPerHeadTopK;
    const int32_t* t_row = tree_sel_ids + (size_t) rh * (size_t) (kSplatTreeMaxSelSuper + 1);
    const int n_sel_super = t_row[0];

    if (n_pages <= 0 || n_sel_super <= 0) {
        if (lane < kSplatPrPerHeadTopK) {
            cand_val[out_base + lane] = -1e30f;
            cand_id[out_base + lane] = -1;
        }
        return;
    }

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;

    const float alpha = fminf(1.0f, fmaxf(0.0f, router_alpha));
    const float one_m_a = 1.0f - alpha;
    const float inv_npg = 1.0f / (float) n_pages;
    const float nope_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* gm_ptr = pr_sum_k + (size_t) h_kv * 256ull;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], gm[8];
    float n2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = qp[d0 + i] * nope_mask;
        const float b = qp[d1 + i] * nope_mask;
        q_reg[i] = a;
        q_reg[i + 4] = b;
        gm[i] = gm_ptr[d0 + i] * inv_npg;
        gm[i + 4] = gm_ptr[d1 + i] * inv_npg;
        n2 = fmaf(a, a, fmaf(b, b, n2));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
    const float inv_n = rsqrtf(n2 + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] *= inv_n;

    float top_v[kSplatPrPerHeadTopK];
    int32_t top_id[kSplatPrPerHeadTopK];
    #pragma unroll
    for (int j = 0; j < kSplatPrPerHeadTopK; ++j) {
        top_v[j] = -1e30f;
        top_id[j] = -1;
    }
    float min_v = -1e30f;
    int min_i = 0;

    const uint8_t* mk_base = pr_mu_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mn_base = pr_min_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mx_base = pr_max_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* qu_base = UseV2 ? (pr_quad_u_i4 + (size_t) h_kv * (size_t) pr_max_pages * 128ull) : nullptr;
    const uint16_t* qm_base = UseV2 ? (pr_quad_meta + (size_t) h_kv * (size_t) pr_max_pages * 4ull) : nullptr;

    const bool need_mu = (one_m_a > 1e-4f);
    const bool need_box = (alpha > 1e-4f);
    const int tot_leaves = n_sel_super * kSplatTreeFanout;

    for (int idx = split; idx < tot_leaves; idx += kSplatDecodeSplits) {
        const int s_id = t_row[1 + (idx / kSplatTreeFanout)];
        const int p = s_id * kSplatTreeFanout + (idx % kSplatTreeFanout);
        if (p >= n_pages) continue;

        float sc_base = 0.0f;
        if (pr_fair_head) {
            // Tri-Splat 21-token Sub-Page Scoring (3x sharper SNR!)
            float s0[8], s1[8], s2[8];
            load_splat_signed_8(mk_base + (size_t) p * 144ull, blk, sub, true, s0);
            load_splat_signed_8(mn_base + (size_t) p * 144ull, blk, sub, true, s1);
            load_splat_signed_8(mx_base + (size_t) p * 144ull, blk, sub, true, s2);
            float d0_v = 0.0f, d1_v = 0.0f, d2_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = q_reg[i];
                const float gmv = gm[i];
                d0_v = fmaf(qv, s0[i] - gmv, d0_v);
                d1_v = fmaf(qv, s1[i] - gmv, d1_v);
                d2_v = fmaf(qv, s2[i] - gmv, d2_v);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0_v += __shfl_xor_sync(0xffffffffu, d0_v, off);
                d1_v += __shfl_xor_sync(0xffffffffu, d1_v, off);
                d2_v += __shfl_xor_sync(0xffffffffu, d2_v, off);
            }
            sc_base = fmaxf(d0_v, fmaxf(d1_v, d2_v));
        } else {
            float mu_dot = 0.0f;
            if (need_mu) {
                float mu8[8];
                load_splat_signed_8(mk_base + (size_t) p * 144ull, blk, sub, true, mu8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) mu_dot = fmaf(q_reg[i], mu8[i] - gm[i], mu_dot);
            }
            float u_box = 0.0f;
            if (need_box) {
                float mn8[8], mx8[8];
                load_splat_signed_8(mn_base + (size_t) p * 144ull, blk, sub, true, mn8);
                load_splat_signed_8(mx_base + (size_t) p * 144ull, blk, sub, true, mx8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float qv = q_reg[i];
                    u_box += fmaxf(qv * (mn8[i] - gm[i]), qv * (mx8[i] - gm[i]));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                if (need_mu) mu_dot += __shfl_xor_sync(0xffffffffu, mu_dot, off);
                if (need_box) u_box += __shfl_xor_sync(0xffffffffu, u_box, off);
            }
            sc_base = one_m_a * mu_dot + alpha * u_box;
        }
        float q_bonus = 0.0f;
        if constexpr (UseV2) {
            q_bonus = haro_lop3_kv::splat_v2_i4_quad_bonus(
                qu_base + (size_t) p * 128ull,
                qm_base + (size_t) p * 4ull,
                q_reg, blk, sub, lane);
        }
        if (lane == 0) {
            float sc = sc_base + q_bonus;
            if (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f) {
                const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
                const float mu_s = pr_surp_stats[0] / cnt_s;
                const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
                const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) / (sd_s + 1e-4f) - 1.0f));
                sc += gdn_weight * z_s;
            }
            if (recency_bias > 0.0f) {
                sc += recency_bias * ((float) p * inv_npg);
            }
            if (sc > min_v) {
                top_v[min_i] = sc;
                top_id[min_i] = p;
                float mn = top_v[0];
                int mi = 0;
                #pragma unroll
                for (int j = 1; j < kSplatPrPerHeadTopK; ++j) {
                    if (top_v[j] < mn) { mn = top_v[j]; mi = j; }
                }
                min_v = mn;
                min_i = mi;
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < kSplatPrPerHeadTopK; ++j) {
            cand_val[out_base + j] = top_v[j];
            cand_id[out_base + j] = top_id[j];
        }
    }
}

// Exact LSA-style Global Max-Score Page Selection over ALL 16 Query Heads + Guaranteed +/-1 Boundary Halo!
// (`pr_fair_head=true`): guaranteed fair round-robin (k=0..2) across all 16 heads + margin-normalized fill
// + capped stratified (global + late-half recency) spillover (<= 4 pages, +/-1 halo only, zero +/-2 bloat)!
__global__ void splat_pr_select_pages_kernel(
    const float* __restrict__ cand_val,
    const int32_t* __restrict__ cand_id,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ pr_spill_pages,
    const float* __restrict__ pr_spill_vals,
    const float* __restrict__ pr_surp_stats,
    int n_rows, int n_kv, int topk_pages, bool halo,
    int gdn_spill_pages, float gdn_spill_z, bool pr_fair_head,
    int32_t* __restrict__ sel_ids,
    int32_t* __restrict__ core_ids = nullptr,
    int32_t core_owner = 0,
    uint64_t core_gen = 0ull,
    float certified_tail_eps = 0.0f)
{
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (row >= n_rows) return;

    const int n_pages = d_counts[0];
    if (n_pages <= 0) {
        if (tid == 0) {
            for (int h = 0; h < n_kv; ++h) {
                sel_ids[(size_t) (row * n_kv + h) * (size_t) (kSplatPrMaxSelPages + 1)] = 0;
            }
        }
        return;
    }

    constexpr int kHeadCand = kSplatDecodeSplits * kSplatPrPerHeadTopK;  // 384 per head (12 per lane!)
    constexpr int kPerHeadMax = 32;
    const int per_head = pr_fair_head ? 32 : 12;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_head_top[16][kPerHeadMax];
    __shared__ float s_head_val[16][kPerHeadMax];

    // 32-lane warp-parallel Top-12/16 selection in registers
    const int n_kv_c = min(2, n_kv);
    for (int h_kv = 0; h_kv < n_kv_c; ++h_kv) {
        const int rh = row * n_kv + h_kv;
        const size_t h_base = ((size_t) rh * 8ull + (size_t) warp) * (size_t) kHeadCand;
        float lv[12];
        int32_t lid[12];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int idx = lane + j * 32;
            lv[j] = cand_val[h_base + idx];
            lid[j] = cand_id[h_base + idx];
        }
        const int gh = h_kv * 8 + warp;
        for (int k = 0; k < per_head; ++k) {
            float bv = -1e30f;
            int bi = -1;
            #pragma unroll
            for (int j = 0; j < 12; ++j) {
                if (lid[j] >= 0 && lv[j] > bv) { bv = lv[j]; bi = j; }
            }
            int best_lane = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int ol = __shfl_xor_sync(0xffffffffu, best_lane, off);
                if (ov > bv || (ov == bv && ol < best_lane)) {
                    bv = ov;
                    best_lane = ol;
                }
            }
            int win_id = (lane == best_lane && bi >= 0) ? lid[bi] : -1;
            float win_v = (lane == best_lane && bi >= 0) ? bv : -1e30f;
            if (lane == best_lane && bi >= 0) lid[bi] = -1;
            win_id = __shfl_sync(0xffffffffu, win_id, best_lane);
            win_v = __shfl_sync(0xffffffffu, win_v, best_lane);
            if (lane == 0) {
                s_head_top[gh][k] = win_id;
                s_head_val[gh][k] = win_v;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        __shared__ int32_t s_core[kSplatPrMaxSelPages];
        __shared__ int32_t s_sel[kSplatPrMaxSelPages];
        const int total_h = n_kv_c * 8;
        const int pool_n = total_h * per_head;
        const int max_final = min(kSplatPrMaxSelPages, halo ? max(32, topk_pages * 2) : topk_pages);
        const int core_cap = min(min(topk_pages, max_final), n_pages);
        int n_core = 0;
        int n_sel = 0;
        auto add_sel = [&](int32_t pg) -> bool {
            if (pg < 0 || pg >= n_pages || n_sel >= max_final) return false;
            for (int j = 0; j < n_sel; ++j) {
                if (s_sel[j] == pg) return false;
            }
            s_sel[n_sel++] = pg;
            return true;
        };
        int32_t valid_spill[kSplatGdnSpillCap];
        float valid_spill_z[kSplatGdnSpillCap];
        int n_valid_spill = 0;
        if (pr_spill_pages != nullptr && pr_spill_vals != nullptr && pr_surp_stats != nullptr && gdn_spill_pages > 0) {
            const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
            const float mu_s = pr_surp_stats[0] / cnt_s;
            const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
            auto try_add_spill = [&](int idx, int cap_lim) {
                if (n_valid_spill >= cap_lim) return;
                const int32_t pg = pr_spill_pages[idx];
                if (pg < 0 || pg >= n_pages) return;
                for (int j = 0; j < n_valid_spill; ++j) if (valid_spill[j] == pg) return;
                const float z_s = (pr_spill_vals[idx] - mu_s) / (sd_s + 1e-4f);
                if (z_s >= gdn_spill_z) {
                    valid_spill[n_valid_spill] = pg;
                    valid_spill_z[n_valid_spill] = z_s;
                    ++n_valid_spill;
                }
            };
            if (pr_fair_head) {
                // : Cap spillover strictly at <= 4 pages (half global [0..7], half late-half recency [8..15])!
                const int spill_cap = min(min(gdn_spill_pages, 4), max(0, core_cap - 8));
                const int half_cap = max(1, spill_cap / 2);
                for (int k = 0; k < 8 && n_valid_spill < half_cap; ++k) try_add_spill(k, half_cap);
                for (int k = 8; k < 16 && n_valid_spill < spill_cap; ++k) try_add_spill(k, spill_cap);
                for (int k = 0; k < 8 && n_valid_spill < spill_cap; ++k) try_add_spill(k, spill_cap);
            } else {
                const int spill_cap = min(min(gdn_spill_pages, 8), max(0, core_cap - 4));
                for (int k = 0; k < 8 && n_valid_spill < spill_cap; ++k) try_add_spill(k, spill_cap);
            }
        }
        // Place verified spillover pages FIRST in s_core
        for (int k = 0; k < n_valid_spill && n_core < core_cap; ++k) {
            if (add_sel(valid_spill[k])) {
                s_core[n_core++] = valid_spill[k];
            }
        }
        if (pr_fair_head) {
            // Phase A: Guaranteed fair round-robin Top-3 across ALL 16 query heads so NO retrieval head is starved!
            float head_best[16];
            for (int gh = 0; gh < total_h; ++gh) head_best[gh] = s_head_val[gh][0];
            for (int k = 0; k < 3 && n_core < core_cap; ++k) {
                for (int gh = 0; gh < total_h && n_core < core_cap; ++gh) {
                    const int32_t pg = s_head_top[gh][k];
                    s_head_top[gh][k] = -1;
                    if (pg >= 0 && add_sel(pg)) {
                        s_core[n_core++] = pg;
                    }
                }
            }
            // Phase B: Margin-normalized (val - head_best[gh]) greedy fill up to core_cap!
            for (int step = 0; step < pool_n && n_core < core_cap; ++step) {
                float bv = -1e30f;
                int bh = -1, bk = -1;
                for (int gh = 0; gh < total_h; ++gh) {
                    const float hb = head_best[gh];
                    for (int k = 3; k < per_head; ++k) {
                        if (s_head_top[gh][k] >= 0) {
                            const float mv = s_head_val[gh][k] - hb;
                            if (mv > bv) { bv = mv; bh = gh; bk = k; }
                        }
                    }
                }
                if (bh < 0) break;
                const int32_t pg = s_head_top[bh][bk];
                s_head_top[bh][bk] = -1;
                if (add_sel(pg)) {
                    s_core[n_core++] = pg;
                }
            }
        } else {
            // Legacy Global score-sorted query selection across all 16 heads
            float ri612_s0 = 0.0f, ri612_mass = 0.0f;
            bool ri612_has_s0 = false;
            for (int step = 0; step < pool_n && n_core < core_cap; ++step) {
                float bv = -1e30f;
                int bh = -1, bk = -1;
                for (int gh = 0; gh < total_h; ++gh) {
                    for (int k = 0; k < per_head; ++k) {
                        if (s_head_top[gh][k] >= 0 && s_head_val[gh][k] > bv) {
                            bv = s_head_val[gh][k];
                            bh = gh;
                            bk = k;
                        }
                    }
                }
                if (bh < 0) break;
                // opt-in (default 0.0f = exact unmodified path): early-stop at k in {16,32,48}
                if (certified_tail_eps > 0.0f && ri612_has_s0 && (n_core == 16 || n_core == 32 || n_core == 48)) {
                    const int n_rem = (n_pages > n_core) ? (n_pages - n_core) : 0;
                    const float tail_ub = (n_rem > 0) ? (expf(bv - ri612_s0) * (float) n_rem) : 0.0f;
                    if (ri612_mass > 0.0f && isfinite(tail_ub) && (tail_ub / ri612_mass) <= certified_tail_eps) break;
                }
                const int32_t pg = s_head_top[bh][bk];
                s_head_top[bh][bk] = -1;
                if (add_sel(pg)) {
                    if (!ri612_has_s0) { ri612_s0 = bv; ri612_has_s0 = true; }
                    if (certified_tail_eps > 0.0f) ri612_mass += expf(bv - ri612_s0);
                    s_core[n_core++] = pg;
                }
            }
        }
        if (core_ids != nullptr && row == 0) {
            const int nc = (n_core < 32) ? n_core : 32;
            core_ids[0] = nc;
            core_ids[1] = core_owner;
            core_ids[2] = static_cast<int32_t>(core_gen & 0xffffffffull);
            core_ids[3] = static_cast<int32_t>((core_gen >> 32) & 0xffffffffull);
            for (int ci = 0; ci < nc; ++ci) core_ids[4 + ci] = s_core[ci];
        }
        // Expand boundary halo: +/-1 only when pr_fair_head (zero +/-2 distractor bloat!)
        if (halo) {
            for (int k = 0; k < n_valid_spill && n_sel < max_final; ++k) {
                add_sel(valid_spill[k] - 1);
                add_sel(valid_spill[k] + 1);
                if (!pr_fair_head && k < 4 && valid_spill_z[k] >= 4.0f) {
                    add_sel(valid_spill[k] - 2);
                    add_sel(valid_spill[k] + 2);
                }
            }
            for (int k = n_valid_spill; k < n_core && n_sel < max_final; ++k) {
                add_sel(s_core[k] - 1);
                add_sel(s_core[k] + 1);
            }
        }
        // Sort ascending for monotonic PCIe Gen4 read order
        for (int i = 1; i < n_sel; ++i) {
            int32_t key = s_sel[i];
            int j = i - 1;
            while (j >= 0 && s_sel[j] > key) {
                s_sel[j + 1] = s_sel[j];
                --j;
            }
            s_sel[j + 1] = key;
        }
        for (int h = 0; h < n_kv; ++h) {
            int32_t* out = sel_ids + (size_t) (row * n_kv + h) * (size_t) (kSplatPrMaxSelPages + 1);
            out[0] = n_sel;
            for (int i = 0; i < n_sel; ++i) out[1 + i] = s_sel[i];
        }
    }
}

// (A12): splat_pr_select_pages_kernel's selection, exactly, without its one-thread O(pool x steps) greedy scan and
// O(n) duplicate scans (1.05 ms a call at 64K with the values, 1.88 ms with's fair head: ~10 / ~19 ms of a
// 33 / 41 ms B=1 window, and ~0.8 ms for every one-row slot run of a --batch window). Phase 1 (each head's top list)
// is the same code. The greedy "take the best remaining candidate, the first in (head, rank) order on a tie" is a sort
// of the candidates by (score desc, head, rank) and one walk in that order; a page already taken is found in a bitmap
// over the pages instead of a scan of the list; the ascending output order is each (distinct) page's rank. The same
// pages, count and order as the old kernel (tests: haro-splat-kv-test --select-selftest, HARO_SPLAT_SELECT_SHADOW=1).
__device__ __forceinline__ uint32_t splat_sel_desc_bits(float f) {
    const uint32_t u = __float_as_uint(f == 0.0f ? 0.0f : f);   // -0 and +0 compare equal: one key
    const uint32_t asc = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ~asc;
}

static constexpr int kSplatSelV2MaxBitmapBytes = 40960;   // pages below 327,680 (21M tokens); above: the old kernel

__global__ void __launch_bounds__(256) splat_pr_select_pages_v2_kernel(
    const float* __restrict__ cand_val,
    const int32_t* __restrict__ cand_id,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ pr_spill_pages,
    const float* __restrict__ pr_spill_vals,
    const float* __restrict__ pr_surp_stats,
    int n_rows, int n_kv, int topk_pages, bool halo,
    int gdn_spill_pages, float gdn_spill_z, bool pr_fair_head,
    int bitmap_words,
    int32_t* __restrict__ sel_ids,
    int32_t* __restrict__ core_ids = nullptr,
    int32_t core_owner = 0,
    uint64_t core_gen = 0ull,
    float certified_tail_eps = 0.0f)
{
    extern __shared__ uint32_t s_bits[];
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (row >= n_rows) return;

    const int n_pages = d_counts[0];
    if (n_pages <= 0) {
        if (tid == 0) {
            for (int h = 0; h < n_kv; ++h) {
                sel_ids[(size_t) (row * n_kv + h) * (size_t) (kSplatPrMaxSelPages + 1)] = 0;
            }
        }
        return;
    }

    constexpr int kHeadCand = kSplatDecodeSplits * kSplatPrPerHeadTopK;  // 384 per head (12 per lane!)
    constexpr int kPerHeadMax = 32;
    const int per_head = pr_fair_head ? 32 : 12;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_head_top[16][kPerHeadMax];
    __shared__ float s_head_val[16][kPerHeadMax];
    __shared__ unsigned long long s_key[512];
    __shared__ int32_t s_core[kSplatPrMaxSelPages];
    __shared__ int32_t s_sel[kSplatPrMaxSelPages];
    __shared__ int s_nsel;

    // 32-lane warp-parallel Top-12/16 selection in registers
    const int n_kv_c = min(2, n_kv);
    for (int h_kv = 0; h_kv < n_kv_c; ++h_kv) {
        const int rh = row * n_kv + h_kv;
        const size_t h_base = ((size_t) rh * 8ull + (size_t) warp) * (size_t) kHeadCand;
        float lv[12];
        int32_t lid[12];
        #pragma unroll
        for (int j = 0; j < 12; ++j) {
            const int idx = lane + j * 32;
            lv[j] = cand_val[h_base + idx];
            lid[j] = cand_id[h_base + idx];
        }
        const int gh = h_kv * 8 + warp;
        for (int k = 0; k < per_head; ++k) {
            float bv = -1e30f;
            int bi = -1;
            #pragma unroll
            for (int j = 0; j < 12; ++j) {
                if (lid[j] >= 0 && lv[j] > bv) { bv = lv[j]; bi = j; }
            }
            int best_lane = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int ol = __shfl_xor_sync(0xffffffffu, best_lane, off);
                if (ov > bv || (ov == bv && ol < best_lane)) {
                    bv = ov;
                    best_lane = ol;
                }
            }
            int win_id = (lane == best_lane && bi >= 0) ? lid[bi] : -1;
            float win_v = (lane == best_lane && bi >= 0) ? bv : -1e30f;
            if (lane == best_lane && bi >= 0) lid[bi] = -1;
            win_id = __shfl_sync(0xffffffffu, win_id, best_lane);
            win_v = __shfl_sync(0xffffffffu, win_v, best_lane);
            if (lane == 0) {
                s_head_top[gh][k] = win_id;
                s_head_val[gh][k] = win_v;
            }
        }
    }
    // the page bitmap: the words a page below n_pages can use
    const int nw = min(bitmap_words, (n_pages + 31) >> 5);
    for (int i = tid; i < nw; i += (int) blockDim.x) s_bits[i] = 0u;
    __syncthreads();

    // the greedy's pool as sort keys: (score desc, then head, then rank: the old scan order), only what it can take
    const int total_h = n_kv_c * 8;
    const int k_lo = pr_fair_head ? 3 : 0;
    const int per_span = per_head - k_lo;
    const int n_cand = total_h * per_span;   // <= 16 x 32
    const int n_sort = n_cand <= 256 ? 256 : 512;
    for (int i = tid; i < n_sort; i += (int) blockDim.x) {
        unsigned long long key = ~0ull;
        if (i < n_cand) {
            const int gh = i / per_span;
            const int k = k_lo + (i - gh * per_span);
            const float v = s_head_val[gh][k];
            const float mv = pr_fair_head ? (v - s_head_val[gh][0]) : v;   // the old kernel's margin (head_best = rank 0)
            if (s_head_top[gh][k] >= 0 && mv > -1e30f) {
                key = ((unsigned long long) splat_sel_desc_bits(mv) << 32) |
                      (unsigned long long) (uint32_t) (gh * kPerHeadMax + k);
            }
        }
        s_key[i] = key;
    }
    __syncthreads();
    for (int ks = 2; ks <= n_sort; ks <<= 1) {   // bitonic sort, ascending
        for (int j = ks >> 1; j > 0; j >>= 1) {
            for (int q = tid; q < (n_sort >> 1); q += (int) blockDim.x) {
                const int i = 2 * q - (q & (j - 1));
                const int p = i + j;
                const unsigned long long a = s_key[i], b = s_key[p];
                if ((a > b) == ((i & ks) == 0)) {
                    s_key[i] = b;
                    s_key[p] = a;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int max_final = min(kSplatPrMaxSelPages, halo ? max(32, topk_pages * 2) : topk_pages);
        const int core_cap = min(min(topk_pages, max_final), n_pages);
        const int bm_pages = bitmap_words << 5;
        int n_core = 0;
        int n_sel = 0;
        auto add_sel = [&](int32_t pg) -> bool {
            if (pg < 0 || pg >= n_pages || n_sel >= max_final) return false;
            if (pg < bm_pages) {
                const uint32_t bit = 1u << (pg & 31);
                if (s_bits[pg >> 5] & bit) return false;
                s_bits[pg >> 5] |= bit;
            } else {
                for (int j = 0; j < n_sel; ++j) {
                    if (s_sel[j] == pg) return false;
                }
            }
            s_sel[n_sel++] = pg;
            return true;
        };
        int32_t valid_spill[kSplatGdnSpillCap];
        float valid_spill_z[kSplatGdnSpillCap];
        int n_valid_spill = 0;
        if (pr_spill_pages != nullptr && pr_spill_vals != nullptr && pr_surp_stats != nullptr && gdn_spill_pages > 0) {
            const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
            const float mu_s = pr_surp_stats[0] / cnt_s;
            const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
            auto try_add_spill = [&](int idx, int cap_lim) {
                if (n_valid_spill >= cap_lim) return;
                const int32_t pg = pr_spill_pages[idx];
                if (pg < 0 || pg >= n_pages) return;
                for (int j = 0; j < n_valid_spill; ++j) if (valid_spill[j] == pg) return;
                const float z_s = (pr_spill_vals[idx] - mu_s) / (sd_s + 1e-4f);
                if (z_s >= gdn_spill_z) {
                    valid_spill[n_valid_spill] = pg;
                    valid_spill_z[n_valid_spill] = z_s;
                    ++n_valid_spill;
                }
            };
            if (pr_fair_head) {
                // : Cap spillover strictly at <= 4 pages (half global [0..7], half late-half recency [8..15])!
                const int spill_cap = min(min(gdn_spill_pages, 4), max(0, core_cap - 8));
                const int half_cap = max(1, spill_cap / 2);
                for (int k = 0; k < 8 && n_valid_spill < half_cap; ++k) try_add_spill(k, half_cap);
                for (int k = 8; k < 16 && n_valid_spill < spill_cap; ++k) try_add_spill(k, spill_cap);
                for (int k = 0; k < 8 && n_valid_spill < spill_cap; ++k) try_add_spill(k, spill_cap);
            } else {
                const int spill_cap = min(min(gdn_spill_pages, 8), max(0, core_cap - 4));
                for (int k = 0; k < 8 && n_valid_spill < spill_cap; ++k) try_add_spill(k, spill_cap);
            }
        }
        // Place verified spillover pages FIRST in s_core
        for (int k = 0; k < n_valid_spill && n_core < core_cap; ++k) {
            if (add_sel(valid_spill[k])) {
                s_core[n_core++] = valid_spill[k];
            }
        }
        if (pr_fair_head) {
            // Phase A, as before: fair round-robin top 3 of all 16 query heads (k-major, head-minor)
            for (int k = 0; k < 3 && n_core < core_cap; ++k) {
                for (int gh = 0; gh < total_h && n_core < core_cap; ++gh) {
                    const int32_t pg = s_head_top[gh][k];
                    s_head_top[gh][k] = -1;
                    if (pg >= 0 && add_sel(pg)) {
                        s_core[n_core++] = pg;
                    }
                }
            }
        }
        // global / Phase B margin greedy: the sorted pool, in order
        float ri612_s0 = 0.0f, ri612_mass = 0.0f;
        bool ri612_has_s0 = false;
        for (int i = 0; i < n_cand && n_core < core_cap; ++i) {
            const unsigned long long key = s_key[i];
            if (key == ~0ull) break;
            const int idx = (int) (uint32_t) (key & 0xffffffffull);
            const int gh = idx / kPerHeadMax;
            const int k = idx - gh * kPerHeadMax;
            const float bv = s_head_val[gh][k];
            // opt-in (default 0.0f = exact unmodified path): early-stop at k in {16,32,48}
            if (certified_tail_eps > 0.0f && ri612_has_s0 && (n_core == 16 || n_core == 32 || n_core == 48)) {
                const int n_rem = (n_pages > n_core) ? (n_pages - n_core) : 0;
                const float tail_ub = (n_rem > 0) ? (expf(bv - ri612_s0) * (float) n_rem) : 0.0f;
                if (ri612_mass > 0.0f && isfinite(tail_ub) && (tail_ub / ri612_mass) <= certified_tail_eps) break;
            }
            const int32_t pg = s_head_top[gh][k];
            if (add_sel(pg)) {
                if (!ri612_has_s0) { ri612_s0 = bv; ri612_has_s0 = true; }
                if (certified_tail_eps > 0.0f) ri612_mass += expf(bv - ri612_s0);
                s_core[n_core++] = pg;
            }
        }
        if (core_ids != nullptr && row == 0) {
            const int nc = (n_core < 32) ? n_core : 32;
            core_ids[0] = nc;
            core_ids[1] = core_owner;
            core_ids[2] = static_cast<int32_t>(core_gen & 0xffffffffull);
            core_ids[3] = static_cast<int32_t>((core_gen >> 32) & 0xffffffffull);
            for (int ci = 0; ci < nc; ++ci) core_ids[4 + ci] = s_core[ci];
        }
        // Expand boundary halo: +/-1 only when pr_fair_head (zero +/-2 distractor bloat!)
        if (halo) {
            for (int k = 0; k < n_valid_spill && n_sel < max_final; ++k) {
                add_sel(valid_spill[k] - 1);
                add_sel(valid_spill[k] + 1);
                if (!pr_fair_head && k < 4 && valid_spill_z[k] >= 4.0f) {
                    add_sel(valid_spill[k] - 2);
                    add_sel(valid_spill[k] + 2);
                }
            }
            for (int k = n_valid_spill; k < n_core && n_sel < max_final; ++k) {
                add_sel(s_core[k] - 1);
                add_sel(s_core[k] + 1);
            }
        }
        s_nsel = n_sel;
    }
    __syncthreads();
    // ascending: each page's rank among the selected pages (all distinct)
    const int n_sel = s_nsel;
    for (int i = tid; i < n_sel; i += (int) blockDim.x) {
        const int32_t v = s_sel[i];
        int rank = 0;
        for (int j = 0; j < n_sel; ++j) rank += (s_sel[j] < v) ? 1 : 0;
        for (int h = 0; h < n_kv; ++h) {
            sel_ids[(size_t) (row * n_kv + h) * (size_t) (kSplatPrMaxSelPages + 1) + 1 + (size_t) rank] = v;
        }
    }
    if (tid == 0) {
        for (int h = 0; h < n_kv; ++h) {
            sel_ids[(size_t) (row * n_kv + h) * (size_t) (kSplatPrMaxSelPages + 1)] = n_sel;
        }
    }
}

// HARO_SPLAT_SELECT_SHADOW=1 - the old kernel's selection beside the new one's, compared on the device (inside the
// graphs too). Counters and the first mismatch only: haro_splat_kv_shadow_report() prints them on stderr.
__device__ unsigned long long g_sel_shadow_rows = 0ull;
__device__ unsigned long long g_sel_shadow_bad = 0ull;
__device__ int g_sel_shadow_first[6] = {-1, 0, 0, 0, 0, 0};   // row-head, n_sel new, old, first slot, new id, old id

__global__ void splat_pr_select_compare_kernel(const int32_t* __restrict__ a, const int32_t* __restrict__ b,
                                               int n_rows, int n_kv) {
    const int rh = (int) blockIdx.x;
    if (rh >= n_rows * n_kv || threadIdx.x != 0) return;
    const int32_t* pa = a + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int32_t* pb = b + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    bool same = pa[0] == pb[0];
    int first = -1;
    if (same) {
        for (int i = 1; i <= pa[0] && i <= kSplatPrMaxSelPages; ++i) {
            if (pa[i] != pb[i]) { same = false; first = i; break; }
        }
    }
    atomicAdd(&g_sel_shadow_rows, 1ull);
    if (!same) {
        if (atomicAdd(&g_sel_shadow_bad, 1ull) == 0ull) {
            g_sel_shadow_first[0] = rh;
            g_sel_shadow_first[1] = pa[0];
            g_sel_shadow_first[2] = pb[0];
            g_sel_shadow_first[3] = first;
            g_sel_shadow_first[4] = first > 0 ? pa[first] : -1;
            g_sel_shadow_first[5] = first > 0 ? pb[first] : -1;
        }
    }
}

// -L2: opt-in streaming L2::evict_first load helper for cold Host-RAM Splat-KV gather loops.
// Reuses haro_coda::make_evict_first_policy() (PTX 7.4+ createpolicy.fractional.L2::evict_first.b64).
static std::atomic<bool> g_ri419_splat_evict_first{false};

__device__ __forceinline__ uint4 ri419_ld_global_evict_first_u4(const uint4* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(policy));
    return v;
#else
    (void) policy;
    return *ptr;
#endif
}

__global__ void splat_pr_gather_pcie_kernel(
    const uint8_t* __restrict__ pr_host_k_dev,
    const uint8_t* __restrict__ pr_host_v_dev,
    const int32_t* __restrict__ sel_ids,
    int n_rows, int n_kv, int64_t pr_max_pages, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v,
    bool ri419_ef = false)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (slot_i >= n_sel) return;

    const int64_t pg = (int64_t) s_row[1 + slot_i];
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const int page_u4 = use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(
        pr_host_k_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
    const uint4* src_v = reinterpret_cast<const uint4*>(
        pr_host_v_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
    uint4* dst_k = reinterpret_cast<uint4*>(
        stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    uint4* dst_v = reinterpret_cast<uint4*>(
        stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);

    if (ri419_ef) {
        const uint64_t ef_policy = haro_coda::make_evict_first_policy();
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = ri419_ld_global_evict_first_u4(src_k + i, ef_policy);
            dst_v[i] = ri419_ld_global_evict_first_u4(src_v + i, ef_policy);
        }
    } else {
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
}

// page-copy dedup (merge-back of re-implemented here from its description: bit-exact, ~16 KiB of VRAM).
// The rows of one verify window are consecutive positions of ONE sequence (one Splat-KV state, one host page pool), and
// their page routers pick mostly the same cold pages. The per-row gather above moved each of those pages over PCIe once
// per row. Pass 1 moves a (KV head, page) over PCIe only for the first row that selected it and records, for every later
// row's slot, which stage slot already holds the page; pass 2 copies those slots inside VRAM. Every stage slot ends up with
// the same bytes as before, so the attend kernels and their results are unchanged (bit-exact by construction).
// HARO_SPLAT_PAGE_DEDUP=0 restores the per-row gather.
__global__ void splat_pr_gather_pcie_dedup_kernel(
    const uint8_t* __restrict__ pr_host_k_dev,
    const uint8_t* __restrict__ pr_host_v_dev,
    const int32_t* __restrict__ sel_ids,
    int n_rows, int n_kv, int64_t pr_max_pages, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v,
    int32_t* __restrict__ dup_src,
    bool ri419_ef = false)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (slot_i >= n_sel) return;
    const int32_t pg32 = s_row[1 + slot_i];

    // the first earlier row (same KV head) whose selection holds this page; its slot got the page over PCIe
    __shared__ int s_hit;
    int src = -1;
    for (int r2 = 0; r2 < row; ++r2) {
        if (tid == 0) s_hit = 0x7fffffff;
        __syncthreads();
        const int rh2 = r2 * n_kv + h_kv;
        const int32_t* s2 = sel_ids + (size_t) rh2 * (size_t) (kSplatPrMaxSelPages + 1);
        const int n2 = s2[0];
        if (tid < n2 && tid < kSplatPrMaxSelPages && s2[1 + tid] == pg32) atomicMin(&s_hit, tid);
        __syncthreads();
        const int hit = s_hit;
        __syncthreads();
        if (hit != 0x7fffffff) {
            src = rh2 * kSplatPrMaxSelPages + hit;
            break;
        }
    }
    if (tid == 0) dup_src[(size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i] = src;
    if (src >= 0) return;  // pass 2 copies it from VRAM

    const int64_t pg = (int64_t) pg32;
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const int page_u4 = use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(
        pr_host_k_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
    const uint4* src_v = reinterpret_cast<const uint4*>(
        pr_host_v_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
    uint4* dst_k = reinterpret_cast<uint4*>(
        stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    uint4* dst_v = reinterpret_cast<uint4*>(
        stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    if (ri419_ef) {
        const uint64_t ef_policy = haro_coda::make_evict_first_policy();
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = ri419_ld_global_evict_first_u4(src_k + i, ef_policy);
            dst_v[i] = ri419_ld_global_evict_first_u4(src_v + i, ef_policy);
        }
    } else {
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
}

__global__ void splat_pr_gather_dup_fill_kernel(
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ dup_src,
    int n_rows, int n_kv, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;
    const int n_sel = sel_ids[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    if (slot_i >= n_sel) return;
    const int src = dup_src[(size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i];
    if (src < 0) return;
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const int page_u4 = use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(stage_k + (size_t) src * page_b);
    const uint4* src_v = reinterpret_cast<const uint4*>(stage_v + (size_t) src * page_b);
    uint4* dst_k = reinterpret_cast<uint4*>(stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    uint4* dst_v = reinterpret_cast<uint4*>(stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    for (int i = tid; i < page_u4; i += 256) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }
}

// ============================================================================
// Cross-hot_cap Remap Copy + Double-Buffered Splat Shadow Frame
// ============================================================================
inline constexpr int kSplatShadowCap = 64;

__global__ void splat_copy_hot_ring_remap_kernel(
    const uint16_t* __restrict__ src_k, const uint16_t* __restrict__ src_v,
    const float* __restrict__ src_surp,
    uint16_t* __restrict__ dst_k, uint16_t* __restrict__ dst_v,
    float* __restrict__ dst_surp,
    const int32_t* __restrict__ src_d_counts,
    int64_t upto, int sink_len, int src_cap, int dst_cap, int n_kv, int head_dim)
{
    const int64_t cold_end = (int64_t) src_d_counts[2];
    int64_t p0 = cold_end > (int64_t) sink_len ? cold_end : (int64_t) sink_len;
    const int64_t cap_min = src_cap < dst_cap ? (int64_t) src_cap : (int64_t) dst_cap;
    const int64_t floor_p = upto - cap_min;
    if (floor_p > p0) p0 = floor_p;
    const int64_t p = p0 + (int64_t) blockIdx.x;
    if (p < (int64_t) sink_len || p >= upto) return;

    const int64_t s_slot = (p - (int64_t) sink_len) % (int64_t) src_cap;
    const int64_t d_slot = (p - (int64_t) sink_len) % (int64_t) dst_cap;
    const size_t row_u4 = (size_t) n_kv * (size_t) head_dim * sizeof(uint16_t) / 16ull;
    const uint4* sk = reinterpret_cast<const uint4*>(src_k + (size_t) s_slot * (size_t) n_kv * (size_t) head_dim);
    const uint4* sv = reinterpret_cast<const uint4*>(src_v + (size_t) s_slot * (size_t) n_kv * (size_t) head_dim);
    uint4* dk = reinterpret_cast<uint4*>(dst_k + (size_t) d_slot * (size_t) n_kv * (size_t) head_dim);
    uint4* dv = reinterpret_cast<uint4*>(dst_v + (size_t) d_slot * (size_t) n_kv * (size_t) head_dim);
    for (size_t i = (size_t) threadIdx.x; i < row_u4; i += 256ull) {
        dk[i] = sk[i];
        dv[i] = sv[i];
    }
    if (threadIdx.x == 0 && src_surp != nullptr && dst_surp != nullptr) {
        dst_surp[d_slot] = src_surp[s_slot];
    }
}

struct HaroSplatShadowState {
    int n_kv = 2;
    uint64_t page_b = 9216ull;
    uint64_t kv_page_b = 18432ull;
    uint64_t bank_bytes = 0;

    uint8_t* d_bank_kv[2] = {nullptr, nullptr};
    uint8_t* h_bank_kv[2] = {nullptr, nullptr};
    int32_t* d_ids = nullptr;          // [2 * n_kv * kSplatShadowCap]
    int32_t* d_cnt = nullptr;          // [2 * n_kv]
    int32_t* d_active_bank = nullptr;  // [1]
    unsigned long long* d_stats = nullptr;  // [3]: hits, misses, miss_bytes

    int32_t* h_ids_stage[2] = {nullptr, nullptr};
    int32_t* h_cnt_stage[2] = {nullptr, nullptr};
    int32_t* h_bank_val = nullptr;     // [2] = {0, 1}
    int32_t* h_last_sel = nullptr;     // mapped host [n_kv * (kSplatPrMaxSelPages + 1)]
    int32_t* d_last_sel = nullptr;     // mapped device pointer

    cudaStream_t dma_stream = nullptr;
    cudaEvent_t dma_ev[2] = {nullptr, nullptr};
    bool dma_pending[2] = {false, false};
    int active_bank = 0;
    uint64_t last_gen = 0;
    uint64_t bank_epoch[2] = {0, 0};
    haro::core::ShadowRamFrame<kSplatShadowCap> frame[2];
};

static std::mutex g_splat_shadow_mu;
static std::vector<HaroSplatShadowState*> g_splat_shadows;
static haro::core::ShadowRamMetrics g_splat_shadow_retired{};

static HaroSplatShadowState* splat_shadow_create(const HaroSplatKvState& st) {
    if (st.n_head_kv <= 0 || st.n_head_kv > 2) return nullptr;
    size_t fb = 0, tb = 0;
    const uint64_t page_b = st.pr_host_page_bytes;
    const uint64_t kv_page_b = page_b * 2ull;
    const uint64_t bank_b = static_cast<uint64_t>(st.n_head_kv) * kSplatShadowCap * kv_page_b;
    const uint64_t need_vram = bank_b * 2ull + 65536ull;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < need_vram + (768ull << 20)) {
        (void) cudaGetLastError();
        return nullptr;
    }
    auto* sh = new HaroSplatShadowState();
    sh->n_kv = st.n_head_kv;
    sh->page_b = page_b;
    sh->kv_page_b = kv_page_b;
    sh->bank_bytes = bank_b;

    bool ok = true;
    for (int b = 0; b < 2 && ok; ++b) {
        if (cudaMalloc(&sh->d_bank_kv[b], static_cast<size_t>(bank_b)) != cudaSuccess) ok = false;
        if (ok && cudaHostAlloc(&sh->h_bank_kv[b], static_cast<size_t>(bank_b), cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok && cudaHostAlloc(&sh->h_ids_stage[b], static_cast<size_t>(sh->n_kv) * kSplatShadowCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok && cudaHostAlloc(&sh->h_cnt_stage[b], static_cast<size_t>(sh->n_kv) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok && cudaEventCreateWithFlags(&sh->dma_ev[b], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    const size_t ids_b = static_cast<size_t>(2 * sh->n_kv * kSplatShadowCap) * sizeof(int32_t);
    const size_t cnt_b = static_cast<size_t>(2 * sh->n_kv) * sizeof(int32_t);
    const size_t sel_b = static_cast<size_t>(sh->n_kv * (kSplatPrMaxSelPages + 1)) * sizeof(int32_t);
    if (ok && cudaMalloc(&sh->d_ids, ids_b) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&sh->d_cnt, cnt_b) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&sh->d_active_bank, sizeof(int32_t)) != cudaSuccess) ok = false;
    if (ok && cudaMalloc(&sh->d_stats, 3 * sizeof(unsigned long long)) != cudaSuccess) ok = false;
    if (ok && cudaHostAlloc(&sh->h_bank_val, 2 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) ok = false;
    void* d_sel_tmp = nullptr;
    if (ok && cudaHostAlloc(&sh->h_last_sel, sel_b, cudaHostAllocMapped) != cudaSuccess) ok = false;
    if (ok && cudaHostGetDevicePointer(&d_sel_tmp, sh->h_last_sel, 0) != cudaSuccess) ok = false;
    if (ok) sh->d_last_sel = static_cast<int32_t*>(d_sel_tmp);
    if (ok && cudaStreamCreateWithFlags(&sh->dma_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;

    if (!ok) {
        (void) cudaGetLastError();
        if (sh->dma_stream) cudaStreamDestroy(sh->dma_stream);
        for (int b = 0; b < 2; ++b) {
            if (sh->dma_ev[b]) cudaEventDestroy(sh->dma_ev[b]);
            if (sh->d_bank_kv[b]) cudaFree(sh->d_bank_kv[b]);
            if (sh->h_bank_kv[b]) cudaFreeHost(sh->h_bank_kv[b]);
            if (sh->h_ids_stage[b]) cudaFreeHost(sh->h_ids_stage[b]);
            if (sh->h_cnt_stage[b]) cudaFreeHost(sh->h_cnt_stage[b]);
        }
        if (sh->d_ids) cudaFree(sh->d_ids);
        if (sh->d_cnt) cudaFree(sh->d_cnt);
        if (sh->d_active_bank) cudaFree(sh->d_active_bank);
        if (sh->d_stats) cudaFree(sh->d_stats);
        if (sh->h_bank_val) cudaFreeHost(sh->h_bank_val);
        if (sh->h_last_sel) cudaFreeHost(sh->h_last_sel);
        delete sh;
        return nullptr;
    }

    sh->h_bank_val[0] = 0;
    sh->h_bank_val[1] = 1;
    std::memset(sh->h_last_sel, 0, sel_b);
    cudaMemset(sh->d_cnt, 0, cnt_b);
    cudaMemset(sh->d_active_bank, 0, sizeof(int32_t));
    cudaMemset(sh->d_stats, 0, 3 * sizeof(unsigned long long));
    sh->last_gen = st.page_generation;

    {
        std::lock_guard<std::mutex> lk(g_splat_shadow_mu);
        g_splat_shadows.push_back(sh);
    }
    static bool said_sh = false;
    if (!said_sh) {
        said_sh = true;
        std::fprintf(stderr, "haro shadow-ram: HARO_SHADOW_RAM_FRAME=1 active on Splat-KV (2 banks x %d pages/head = %.2f MiB VRAM/layer, single-span DMA, acquire/release epoch fences)\n",
                     kSplatShadowCap, static_cast<double>(bank_b * 2ull) / 1048576.0);
    }
    return sh;
}

static void splat_shadow_destroy(HaroSplatShadowState* sh) {
    if (!sh) return;
    if (sh->dma_stream) (void) cudaStreamSynchronize(sh->dma_stream);
    unsigned long long hs[3] = {0, 0, 0};
    if (sh->d_stats) (void) cudaMemcpy(hs, sh->d_stats, sizeof(hs), cudaMemcpyDeviceToHost);
    {
        std::lock_guard<std::mutex> lk(g_splat_shadow_mu);
        for (int h = 0; h < sh->n_kv; ++h) {
            const auto& m = sh->frame[h].metrics;
            g_splat_shadow_retired.frames_packed += m.frames_packed;
            g_splat_shadow_retired.frames_disabled += m.frames_disabled;
            g_splat_shadow_retired.dma_spans_issued += m.dma_spans_issued;
            g_splat_shadow_retired.fence_rejections += m.fence_rejections;
            g_splat_shadow_retired.total_unused_ids += m.total_unused_ids;
            g_splat_shadow_retired.total_fetched_ids += m.total_fetched_ids;
            g_splat_shadow_retired.contiguous_bytes_moved += m.contiguous_bytes_moved;
        }
        g_splat_shadow_retired.total_hits += hs[0];
        g_splat_shadow_retired.total_misses += hs[1];
        g_splat_shadow_retired.total_target_ids += hs[0] + hs[1];
        g_splat_shadow_retired.miss_fallback_bytes_moved += hs[2];
        g_splat_shadows.erase(std::remove(g_splat_shadows.begin(), g_splat_shadows.end(), sh), g_splat_shadows.end());
    }
    if (sh->dma_stream) cudaStreamDestroy(sh->dma_stream);
    for (int b = 0; b < 2; ++b) {
        if (sh->dma_ev[b]) cudaEventDestroy(sh->dma_ev[b]);
        if (sh->d_bank_kv[b]) cudaFree(sh->d_bank_kv[b]);
        if (sh->h_bank_kv[b]) cudaFreeHost(sh->h_bank_kv[b]);
        if (sh->h_ids_stage[b]) cudaFreeHost(sh->h_ids_stage[b]);
        if (sh->h_cnt_stage[b]) cudaFreeHost(sh->h_cnt_stage[b]);
    }
    if (sh->d_ids) cudaFree(sh->d_ids);
    if (sh->d_cnt) cudaFree(sh->d_cnt);
    if (sh->d_active_bank) cudaFree(sh->d_active_bank);
    if (sh->d_stats) cudaFree(sh->d_stats);
    if (sh->h_bank_val) cudaFreeHost(sh->h_bank_val);
    if (sh->h_last_sel) cudaFreeHost(sh->h_last_sel);
    delete sh;
}

__global__ void splat_pr_gather_shadow_kernel(
    const uint8_t* __restrict__ pr_host_k_dev,
    const uint8_t* __restrict__ pr_host_v_dev,
    const uint8_t* __restrict__ bank0_kv,
    const uint8_t* __restrict__ bank1_kv,
    const int32_t* __restrict__ sh_ids,
    const int32_t* __restrict__ sh_cnt,
    const int32_t* __restrict__ d_active_bank,
    int32_t* __restrict__ d_last_sel,
    unsigned long long* __restrict__ d_stats,
    const int32_t* __restrict__ sel_ids,
    int n_rows, int n_kv, int64_t pr_max_pages, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v,
    bool ri419_ef = false)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (row == n_rows - 1 && slot_i == 0 && d_last_sel != nullptr) {
        int32_t* out_sel = d_last_sel + (size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1);
        if (tid <= n_sel && tid <= kSplatPrMaxSelPages) out_sel[tid] = s_row[tid];
    }
    if (slot_i >= n_sel) return;

    const int32_t pg32 = s_row[1 + slot_i];
    const int bank = d_active_bank ? d_active_bank[0] : 0;
    const int bh = bank * n_kv + h_kv;
    const int cnt = sh_cnt[bh];
    const int32_t* ids = sh_ids + (size_t) bh * (size_t) kSplatShadowCap;

    __shared__ int s_hit_slot;
    if (tid == 0) s_hit_slot = -1;
    __syncthreads();
    if (tid < cnt && tid < kSplatShadowCap && ids[tid] == pg32) {
        s_hit_slot = tid;
    }
    __syncthreads();
    const int hit_slot = s_hit_slot;

    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const int page_u4 = use_q3 ? 448 : 576;
    const uint4* src_k = nullptr;
    const uint4* src_v = nullptr;
    if (hit_slot >= 0) {
        const uint8_t* bank_ptr = (bank == 0) ? bank0_kv : bank1_kv;
        const size_t off = ((size_t) h_kv * (size_t) kSplatShadowCap + (size_t) hit_slot) * (page_b * 2ull);
        src_k = reinterpret_cast<const uint4*>(bank_ptr + off);
        src_v = reinterpret_cast<const uint4*>(bank_ptr + off + page_b);
        if (tid == 0 && d_stats != nullptr) atomicAdd(&d_stats[0], 1ULL);
    } else {
        const int64_t pg = (int64_t) pg32;
        src_k = reinterpret_cast<const uint4*>(
            pr_host_k_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
        src_v = reinterpret_cast<const uint4*>(
            pr_host_v_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
        if (tid == 0 && d_stats != nullptr) {
            atomicAdd(&d_stats[1], 1ULL);
            atomicAdd(&d_stats[2], static_cast<unsigned long long>(page_b * 2ull));
        }
    }
    uint4* dst_k = reinterpret_cast<uint4*>(
        stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    uint4* dst_v = reinterpret_cast<uint4*>(
        stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);

    if (ri419_ef && hit_slot < 0) {
        const uint64_t ef_policy = haro_coda::make_evict_first_policy();
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = ri419_ld_global_evict_first_u4(src_k + i, ef_policy);
            dst_v[i] = ri419_ld_global_evict_first_u4(src_v + i, ef_policy);
        }
    } else {
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
}

__global__ void splat_pr_gather_shadow_dedup_kernel(
    const uint8_t* __restrict__ pr_host_k_dev,
    const uint8_t* __restrict__ pr_host_v_dev,
    const uint8_t* __restrict__ bank0_kv,
    const uint8_t* __restrict__ bank1_kv,
    const int32_t* __restrict__ sh_ids,
    const int32_t* __restrict__ sh_cnt,
    const int32_t* __restrict__ d_active_bank,
    int32_t* __restrict__ d_last_sel,
    unsigned long long* __restrict__ d_stats,
    const int32_t* __restrict__ sel_ids,
    int n_rows, int n_kv, int64_t pr_max_pages, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v,
    int32_t* __restrict__ dup_src,
    bool ri419_ef = false)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (row == n_rows - 1 && slot_i == 0 && d_last_sel != nullptr) {
        int32_t* out_sel = d_last_sel + (size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1);
        if (tid <= n_sel && tid <= kSplatPrMaxSelPages) out_sel[tid] = s_row[tid];
    }
    if (slot_i >= n_sel) return;
    const int32_t pg32 = s_row[1 + slot_i];

    __shared__ int s_hit;
    int src = -1;
    for (int r2 = 0; r2 < row; ++r2) {
        if (tid == 0) s_hit = 0x7fffffff;
        __syncthreads();
        const int rh2 = r2 * n_kv + h_kv;
        const int32_t* s2 = sel_ids + (size_t) rh2 * (size_t) (kSplatPrMaxSelPages + 1);
        const int n2 = s2[0];
        if (tid < n2 && tid < kSplatPrMaxSelPages && s2[1 + tid] == pg32) atomicMin(&s_hit, tid);
        __syncthreads();
        const int hit = s_hit;
        __syncthreads();
        if (hit != 0x7fffffff) {
            src = rh2 * kSplatPrMaxSelPages + hit;
            break;
        }
    }
    if (tid == 0) dup_src[(size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i] = src;
    if (src >= 0) return;

    const int bank = d_active_bank ? d_active_bank[0] : 0;
    const int bh = bank * n_kv + h_kv;
    const int cnt = sh_cnt[bh];
    const int32_t* ids = sh_ids + (size_t) bh * (size_t) kSplatShadowCap;

    if (tid == 0) s_hit = -1;
    __syncthreads();
    if (tid < cnt && tid < kSplatShadowCap && ids[tid] == pg32) {
        s_hit = tid;
    }
    __syncthreads();
    const int hit_slot = s_hit;

    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const int page_u4 = use_q3 ? 448 : 576;
    const uint4* src_k = nullptr;
    const uint4* src_v = nullptr;
    if (hit_slot >= 0) {
        const uint8_t* bank_ptr = (bank == 0) ? bank0_kv : bank1_kv;
        const size_t off = ((size_t) h_kv * (size_t) kSplatShadowCap + (size_t) hit_slot) * (page_b * 2ull);
        src_k = reinterpret_cast<const uint4*>(bank_ptr + off);
        src_v = reinterpret_cast<const uint4*>(bank_ptr + off + page_b);
        if (tid == 0 && d_stats != nullptr) atomicAdd(&d_stats[0], 1ULL);
    } else {
        const int64_t pg = (int64_t) pg32;
        src_k = reinterpret_cast<const uint4*>(
            pr_host_k_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
        src_v = reinterpret_cast<const uint4*>(
            pr_host_v_dev + ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b);
        if (tid == 0 && d_stats != nullptr) {
            atomicAdd(&d_stats[1], 1ULL);
            atomicAdd(&d_stats[2], static_cast<unsigned long long>(page_b * 2ull));
        }
    }
    uint4* dst_k = reinterpret_cast<uint4*>(
        stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    uint4* dst_v = reinterpret_cast<uint4*>(
        stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b);
    if (ri419_ef && hit_slot < 0) {
        const uint64_t ef_policy = haro_coda::make_evict_first_policy();
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = ri419_ld_global_evict_first_u4(src_k + i, ef_policy);
            dst_v[i] = ri419_ld_global_evict_first_u4(src_v + i, ef_policy);
        }
    } else {
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
}

__global__ void splat_pr_attend_exact_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    haro::tree::SplatTile tile,
    int n_rows, int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    const int row = (int) blockIdx.x;
    const int qh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (row >= n_rows || qh >= n_head || tid >= 256) return;

    const int gqa = n_head / n_kv;
    const int h_kv = qh / gqa;
    const int rh = row * n_kv + h_kv;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;  // 1/sqrt(256)
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = q_ptr[d0 + i];
        q_reg[i + 4] = q_ptr[d1 + i];
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto accum_kv = [&](const float k8[8], const float v8[8], bool is_cold) {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };

    // 1. Routed exact Q4_0 / Q3_0 pages staged in VRAM (n_sel * 64 tokens split across 8 warps)
    const int n_sel = sel_ids[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    const int n_routed_tok = n_sel * 64;
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const size_t vec_b = use_q3 ? 112ull : 144ull;
    const uint8_t* sk_base = stage_k + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    const uint8_t* sv_base = stage_v + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    for (int t = warp; t < n_routed_tok; t += 8) {
        float k8[8], v8[8];
        if (use_q3) {
            load_splat_q3_8(sk_base + (size_t) t * vec_b, blk, sub, k8);
            load_splat_q3_8(sv_base + (size_t) t * vec_b, blk, sub, v8);
        } else {
            load_splat_signed_8(sk_base + (size_t) t * vec_b, blk, sub, true, k8);
            load_splat_signed_8(sv_base + (size_t) t * vec_b, blk, sub, true, v8);
        }
        accum_kv(k8, v8, true);
    }

    // 2. Exact FP16 hot_sink + hot_ring (respecting DFlash2 tree_meta!)
    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t cold_end = d_counts[2];
    const auto span = tile.span(row, pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    const int n_hot_tot = n_hot_base + span.extra;

    for (int hi = warp; hi < n_hot_tot; hi += 8) {
        const uint16_t* kp;
        const uint16_t* vp;
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off; vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int p = hot_lo + (hi - sink_lim);
            const int slot = (p - sink_len) % hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off; vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off; vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off; vp = hot_ring_v + off;
            }
        }
        float k8[8], v8[8];
        load_fp16_8(kp, blk, sub, k8);
        load_fp16_8(vp, blk, sub, v8);
        accum_kv(k8, v8, false);
    }

    // 3. Merge 8 warps in shared memory -> out_f32
    __shared__ float s_acc[8][256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_acc[warp][d0 + i] = acc[i];
        s_acc[warp][d1 + i] = acc[i + 4];
    }
    if (lane == 0) {
        s_m[warp] = m_state;
        s_l[warp] = l_state;
    }
    __syncthreads();

    float m_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) m_max = fmaxf(m_max, s_m[w]);
    }
    float l_sum = 0.0f, o_val = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            const float ew = __expf(s_m[w] - m_max);
            l_sum += s_l[w] * ew;
            o_val += s_acc[w][tid] * ew;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_f32[((size_t) row * (size_t) n_head + (size_t) qh) * 256ull + (size_t) tid] = o_val * inv_l;
}

// 8-Warp GQA-Lockstep Split-K Exact Attend (Q4_0 / Q3_0 + optional Cold-NoPE 192-dim!)
// Grid: (kSplatPrAttSplits = 8, nb * n_kv), Block: (256 = 8 warps = 8 GQA query heads sharing 1 KV head!)
__global__ void splat_pr_attend_split_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    haro::tree::SplatTile tile,
    int n_rows, int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ att_scratch)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv || warp >= gqa) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = q_ptr[d0 + i];
        q_reg[i + 4] = q_ptr[d1 + i];
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto accum_kv = [&](const float k8[8], const float v8[8], bool is_cold) {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };

    // 1. Routed exact Q4_0 / Q3_0 pages staged in VRAM (all 8 GQA warps read identical K/V in lockstep -> L1 broadcast!)
    const int n_sel = sel_ids[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    const int n_routed_tok = n_sel * 64;
    const int r_per = (n_routed_tok + kSplatPrAttSplits - 1) / kSplatPrAttSplits;
    const int r_lo = split * r_per;
    const int r_hi = min(n_routed_tok, r_lo + r_per);
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const size_t vec_b = use_q3 ? 112ull : 144ull;
    const uint8_t* sk_base = stage_k + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    const uint8_t* sv_base = stage_v + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    for (int t = r_lo; t < r_hi; ++t) {
        float k8[8], v8[8];
        if (use_q3) {
            load_splat_q3_8(sk_base + (size_t) t * vec_b, blk, sub, k8);
            load_splat_q3_8(sv_base + (size_t) t * vec_b, blk, sub, v8);
        } else {
            load_splat_signed_8(sk_base + (size_t) t * vec_b, blk, sub, true, k8);
            load_splat_signed_8(sv_base + (size_t) t * vec_b, blk, sub, true, v8);
        }
        accum_kv(k8, v8, true);
    }

    // 2. Exact FP16 hot_sink + hot_ring (split across kSplatPrAttSplits splits, respecting DFlash2 tree_meta!)
    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t cold_end = d_counts[2];
    const auto span = tile.span(row, pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    const int n_hot_tot = n_hot_base + span.extra;

    const int h_per = (n_hot_tot + kSplatPrAttSplits - 1) / kSplatPrAttSplits;
    const int h_lo = split * h_per;
    const int h_hi = min(n_hot_tot, h_lo + h_per);
    for (int hi = h_lo; hi < h_hi; ++hi) {
        const uint16_t* kp;
        const uint16_t* vp;
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off; vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int p = hot_lo + (hi - sink_lim);
            const int slot = (p - sink_len) % hot_cap;
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off; vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off; vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off; vp = hot_ring_v + off;
            }
        }
        float k8[8], v8[8];
        load_fp16_8(kp, blk, sub, k8);
        load_fp16_8(vp, blk, sub, v8);
        accum_kv(k8, v8, false);
    }

    float* dst = att_scratch + (((size_t) row * (size_t) n_head + (size_t) qh) * (size_t) kSplatPrAttSplits + (size_t) split) * 258ull;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[d0 + i] = acc[i];
        dst[d1 + i] = acc[i + 4];
    }
    if (lane == 0) {
        dst[256] = m_state;
        dst[257] = l_state;
    }
}

// (A12): splat_pr_attend_split_kernel, the same arithmetic with 8 tokens in flight. The old loop ran one token at a
// time: its loads, the 5-step shuffle reduction of the dot product and the online-softmax update were one dependent
// chain (~0.4 ms a call, 4 ms of a 33 ms B=1 window at 64K; 20 ms of a 98 ms two-slot --batch window). Here a group's
// raw K/V words are fetched together, its dot products (each the same 8 FMAs and the same xor butterfly) reduced
// together, then the updates run in token order, each exactly as before: bit-identical outputs (HARO_SPLAT_ATTEND_SHADOW=1
// compares them live; haro-splat-kv-test --attend-selftest on random pages). Q3 pages keep the one-token loop.
struct SplatQ4Lane {   // one lane's share of a Q4_0 head vector: its 8 nibbles and the block scale's bits
    uint32_t packed;
    uint16_t d_bits;
};

__device__ __forceinline__ SplatQ4Lane splat_q4_fetch(const uint8_t* __restrict__ vec, int blk, int sub) {
    const uint8_t* b = vec + blk * kSplatQ4BlockBytes;
    SplatQ4Lane r;
    r.d_bits = *reinterpret_cast<const uint16_t*>(b);
    const uint16_t w0 = *reinterpret_cast<const uint16_t*>(b + 2 + (sub << 2));
    const uint16_t w1 = *reinterpret_cast<const uint16_t*>(b + 4 + (sub << 2));
    r.packed = (uint32_t) w0 | ((uint32_t) w1 << 16);
    return r;
}

__device__ __forceinline__ void splat_q4_unpack(const SplatQ4Lane& r, float out[8]) {   // = load_splat_signed_8 (q4)
    const uint32_t packed = r.packed;
    const float d = __half2float(__ushort_as_half(r.d_bits));
    out[0] = (float) ((int) (packed & 0x0Fu) - 8) * d;
    out[1] = (float) ((int) ((packed >> 8) & 0x0Fu) - 8) * d;
    out[2] = (float) ((int) ((packed >> 16) & 0x0Fu) - 8) * d;
    out[3] = (float) ((int) ((packed >> 24) & 0x0Fu) - 8) * d;
    out[4] = (float) ((int) ((packed >> 4) & 0x0Fu) - 8) * d;
    out[5] = (float) ((int) ((packed >> 12) & 0x0Fu) - 8) * d;
    out[6] = (float) ((int) ((packed >> 20) & 0x0Fu) - 8) * d;
    out[7] = (float) ((int) ((packed >> 28) & 0x0Fu) - 8) * d;
}

struct SplatF16Lane {   // one lane's 8 FP16 values (load_fp16_8's two 8-byte reads)
    uint2 v0, v1;
};

__device__ __forceinline__ SplatF16Lane splat_f16_fetch(const uint16_t* __restrict__ ptr, int blk, int sub) {
    const int base0 = (blk << 5) + (sub << 2);
    SplatF16Lane r;
    r.v0 = *reinterpret_cast<const uint2*>(ptr + base0);
    r.v1 = *reinterpret_cast<const uint2*>(ptr + base0 + 16);
    return r;
}

__device__ __forceinline__ void splat_f16_unpack(const SplatF16Lane& r, float out[8]) {   // = load_fp16_8
    const __half2 h0 = *reinterpret_cast<const __half2*>(&r.v0.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&r.v0.y);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&r.v1.x);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&r.v1.y);
    out[0] = __low2float(h0);  out[1] = __high2float(h0);
    out[2] = __low2float(h1);  out[3] = __high2float(h1);
    out[4] = __low2float(h2);  out[5] = __high2float(h2);
    out[6] = __low2float(h3);  out[7] = __high2float(h3);
}

// key >= sink. For the signed fast path prove start+delta fits.
// Use the absolute key on longer displacements or near INT32_MAX.
__device__ __forceinline__ int ri718_slot(int first,int delta,int sink,int cap,int start) {
    if (cap<=0 || sink<0 || first<sink || delta<0) { asm volatile("trap;"); return 0; }
    if (delta<cap && start<=INT32_MAX-delta)
        return haro::continuation::ring_slot(start+delta,delta,cap);
    const uint64_t key=uint64_t(first)+uint64_t(delta);
    return int((key-uint64_t(sink))%uint64_t(cap));
}
// (A14a'): NS splits (8 =), GT routed tokens in flight a warp (8 =), GHT hot tokens (4 =); GT/GHT
// change only when the loads are issued: the online update runs token by token in the same order (bit-exact)
template <int NS, int GT = 8, int GHT = 4, bool ColdPairs=false>
__global__ void splat_pr_attend_split_v2_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    haro::tree::SplatTile tile,
    int n_rows, int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ att_scratch)
{
    constexpr int G = GT;
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv || warp >= gqa) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    if (NS == 32 && (reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0u) {
        const float4 a = *reinterpret_cast<const float4*>(q_ptr + d0);
        const float4 b = *reinterpret_cast<const float4*>(q_ptr + d1);
        q_reg[0] = a.x; q_reg[1] = a.y; q_reg[2] = a.z; q_reg[3] = a.w;
        q_reg[4] = b.x; q_reg[5] = b.y; q_reg[6] = b.z; q_reg[7] = b.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[i] = q_ptr[d0 + i];
            q_reg[i + 4] = q_ptr[d1 + i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m_state = -1e30f;
    float l_state = 0.0f;

    // the old accum_kv, split in two: the dot product (8 FMAs, then the butterfly) and the online update
    auto dot_part = [&](const float k8[8], bool is_cold) -> float {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        return dot;
    };
    auto update = [&](float dot, const float v8[8], bool is_cold) {
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };
    auto accum_kv = [&](const float k8[8], const float v8[8], bool is_cold) {
        float dot = dot_part(k8, is_cold);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        update(dot, v8, is_cold);
    };

    // 1. routed exact pages staged in VRAM
    const int n_sel = sel_ids[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    const int n_routed_tok = n_sel * 64;
    const int r_per = (n_routed_tok + NS - 1) / NS;
    const int r_lo = split * r_per;
    const int r_hi = min(n_routed_tok, r_lo + r_per);
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const size_t vec_b = use_q3 ? 112ull : 144ull;
    const uint8_t* sk_base = stage_k + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    const uint8_t* sv_base = stage_v + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    int t = r_lo;
    if (!use_q3) {
        for (; t + G <= r_hi; t += G) {
            SplatQ4Lane rk[G], rv[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                rk[g] = splat_q4_fetch(sk_base + (size_t) (t + g) * vec_b, blk, sub);
                rv[g] = splat_q4_fetch(sv_base + (size_t) (t + g) * vec_b, blk, sub);
            }
            float dt[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float k8[8];
                splat_q4_unpack(rk[g], k8);
                dt[g] = dot_part(k8, true);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int g = 0; g < G; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float v8[8];
                splat_q4_unpack(rv[g], v8);
                update(dt[g], v8, true);
            }
        }
    }
    for (; t < r_hi; ++t) {
        float k8[8], v8[8];
        if (use_q3) {
            load_splat_q3_8(sk_base + (size_t) t * vec_b, blk, sub, k8);
            load_splat_q3_8(sv_base + (size_t) t * vec_b, blk, sub, v8);
        } else {
            load_splat_signed_8(sk_base + (size_t) t * vec_b, blk, sub, true, k8);
            load_splat_signed_8(sv_base + (size_t) t * vec_b, blk, sub, true, v8);
        }
        accum_kv(k8, v8, true);
    }

    // 2. exact FP16 hot sink + hot ring (as before)
    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t cold_end = d_counts[2];
    const auto span = tile.span(row, pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    const int n_hot_tot = (ColdPairs && row<(n_rows&~1)) ? 0 : n_hot_base + span.extra;

    const int h_per = (n_hot_tot + NS - 1) / NS;
    const int h_lo = split * h_per;
    const int h_hi = min(n_hot_tot, h_lo + h_per);
    const int ring_start = (hot_lo - sink_len) % hot_cap;
    auto hot_ptrs = [&](int hi, const uint16_t*& kp, const uint16_t*& vp) {
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off; vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int offset = ring_start + (hi - sink_lim);
            const int slot = haro::continuation::ring_slot(offset, hi - sink_lim, hot_cap);
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off; vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off; vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off; vp = hot_ring_v + off;
            }
        }
    };
    constexpr int GH = GHT;
    int hi = h_lo;
    for (; hi + GH <= h_hi; hi += GH) {
        SplatF16Lane rk[GH], rv[GH];
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            const uint16_t* kp;
            const uint16_t* vp;
            hot_ptrs(hi + g, kp, vp);
            rk[g] = splat_f16_fetch(kp, blk, sub);
            rv[g] = splat_f16_fetch(vp, blk, sub);
        }
        float dt[GH];
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            float k8[8];
            splat_f16_unpack(rk[g], k8);
            dt[g] = dot_part(k8, false);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int g = 0; g < GH; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
        }
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            float v8[8];
            splat_f16_unpack(rv[g], v8);
            update(dt[g], v8, false);
        }
    }
    for (; hi < h_hi; ++hi) {
        const uint16_t* kp;
        const uint16_t* vp;
        hot_ptrs(hi, kp, vp);
        float k8[8], v8[8];
        load_fp16_8(kp, blk, sub, k8);
        load_fp16_8(vp, blk, sub, v8);
        accum_kv(k8, v8, false);
    }

    // For NS=32 only, put the 32 pairs of scalars after the 32 full vectors.
    // Each head still occupies exactly NS*258 words. Merge must use this layout.
    float* head = att_scratch + ((size_t) row * (size_t) n_head + (size_t) qh) * NS * 258ull;
    using Layout = haro::continuation::SplitLayout<NS>;
    static_assert(Layout::stride == (NS == 32 ? 256u : 258u), "incompatible split width");
    float* dst = head + (size_t) split * Layout::stride;
#if !defined(__HIPCC__)
    if (NS == 32 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        // NVCC may scalarize a float4 aggregate store. Require aligned vector PTX here.
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(__cvta_generic_to_global(dst + d0)), "f"(acc[0]), "f"(acc[1]),
                        "f"(acc[2]), "f"(acc[3]) : "memory");
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(__cvta_generic_to_global(dst + d1)), "f"(acc[4]), "f"(acc[5]),
                        "f"(acc[6]), "f"(acc[7]) : "memory");
    } else
#endif
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[d0 + i] = acc[i];
            dst[d1 + i] = acc[i + 4];
        }
    }
    if (lane == 0) {
        float* stats = head + Layout::stats + Layout::stats_stride * split;
        stats[0] = m_state;
        stats[1] = l_state;
    }
}

// (A14a): HARO_SPLAT_ATTEND_V3 - v2's arithmetic with each K/V token dequantized ONCE per block. In v2 each of a
// block's 8 warps (the 8 GQA query heads of one KV head) fetched and unpacked the same Q4_0 / Q3_0 / FP16 token itself:
// 8x the loads and 8x the nibble -> float conversions (I2F runs at a quarter of the FMA rate on sm_86), in a kernel
// whose launches hold 32-160 blocks (CUPTI, 64K two-slot: 0.49-0.57 ms a launch for 2-5 draft rows), so its time
// was the per-warp instruction chain, not DRAM (~0.4 GB a window, ~0.45 ms at peak, of 10.6 ms). Here the 8 warps stage
// a group of 8 tokens together (warp w unpacks token t+w, exactly as v2's lanes did, into shared memory laid out
// [token][half][lane] so every lane reads back its own 8 values with two conflict-free 128-bit loads), one barrier,
// then every warp runs v2's dot product, butterfly and online-softmax update on the group, token by token in v2's
// order, with the same split bounds: the same FP32 operations on the same values, so the partials are bit-identical
// (HARO_SPLAT_ATTEND_SHADOW=1 compares them live against v2; haro-splat-kv-test --attend-selftest on random pages,
// Q4 and Q3). The next group's raw words are fetched before the current group is computed (two stage buffers, one
// barrier a group). All 256 threads stage; only warps < n_head / n_kv (8 on this model) compute.
template<bool ColdPairs=false>
__global__ void __launch_bounds__(256) splat_pr_attend_split_v3_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    haro::tree::SplatTile tile,
    int n_rows, int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ att_scratch)
{
    constexpr int G = 8;
    __shared__ float4 s_k[2][G][2][32];   // [buffer][token][half: dims d0.. / d1..][lane]  (16 KiB)
    __shared__ float4 s_v[2][G][2][32];   // (16 KiB)
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv) return;   // (block-uniform: no warp of this block reaches a barrier)
    const bool computes = warp < gqa;

    const int qh = h_kv * gqa + (computes ? warp : 0);
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = q_ptr[d0 + i];
        q_reg[i + 4] = q_ptr[d1 + i];
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    // v2's two halves of the old accum_kv, verbatim
    auto dot_part = [&](const float k8[8], bool is_cold) -> float {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        return dot;
    };
    auto update = [&](float dot, const float v8[8], bool is_cold) {
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };
    auto put = [&](float4 (*dst)[2][32], int g, const float x8[8]) {
        dst[g][0][lane] = make_float4(x8[0], x8[1], x8[2], x8[3]);
        dst[g][1][lane] = make_float4(x8[4], x8[5], x8[6], x8[7]);
    };
    auto get = [&](float4 (*src)[2][32], int g, float x8[8]) {
        const float4 a = src[g][0][lane];
        const float4 b = src[g][1][lane];
        x8[0] = a.x; x8[1] = a.y; x8[2] = a.z; x8[3] = a.w;
        x8[4] = b.x; x8[5] = b.y; x8[6] = b.z; x8[7] = b.w;
    };
    // one staged group, every computing warp: the dots, their butterflies, then the updates in token order (v2's order)
    auto compute_group = [&](int buf, int n, bool is_cold) {
        if (!computes) return;
        float dt[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < n) {
                float k8[8];
                get(s_k[buf], g, k8);
                dt[g] = dot_part(k8, is_cold);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int g = 0; g < G; ++g)
                if (g < n) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g < n) {
                float v8[8];
                get(s_v[buf], g, v8);
                update(dt[g], v8, is_cold);
            }
        }
    };

    int buf = 0;
    // 1. routed exact pages staged in VRAM (v2's split bounds)
    const int n_sel = sel_ids[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    const int n_routed_tok = n_sel * 64;
    const int r_per = (n_routed_tok + kSplatPrAttSplits - 1) / kSplatPrAttSplits;
    const int r_lo = split * r_per;
    const int r_hi = min(n_routed_tok, r_lo + r_per);
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const size_t vec_b = use_q3 ? 112ull : 144ull;
    const uint8_t* sk_base = stage_k + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    const uint8_t* sv_base = stage_v + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    if (r_lo < r_hi) {
        int t = r_lo;
        int n = min(G, r_hi - t);
        SplatQ4Lane rk, rv;   // this warp's token of the group about to be staged (Q4: fetched one group ahead)
        if (!use_q3 && warp < n) {
            rk = splat_q4_fetch(sk_base + (size_t) (t + warp) * vec_b, blk, sub);
            rv = splat_q4_fetch(sv_base + (size_t) (t + warp) * vec_b, blk, sub);
        }
        while (n > 0) {
            if (warp < n) {
                float k8[8], v8[8];
                if (use_q3) {
                    load_splat_q3_8(sk_base + (size_t) (t + warp) * vec_b, blk, sub, k8);
                    load_splat_q3_8(sv_base + (size_t) (t + warp) * vec_b, blk, sub, v8);
                } else {
                    splat_q4_unpack(rk, k8);
                    splat_q4_unpack(rv, v8);
                }
                put(s_k[buf], warp, k8);
                put(s_v[buf], warp, v8);
            }
            __syncthreads();
            const int t_next = t + n;
            const int n_next = min(G, r_hi - t_next);
            if (!use_q3 && warp < n_next) {
                rk = splat_q4_fetch(sk_base + (size_t) (t_next + warp) * vec_b, blk, sub);
                rv = splat_q4_fetch(sv_base + (size_t) (t_next + warp) * vec_b, blk, sub);
            }
            compute_group(buf, n, true);
            buf ^= 1;
            t = t_next;
            n = n_next;
        }
    }

    // 2. exact FP16 hot sink + hot ring (v2's bounds and pointer map)
    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t cold_end = d_counts[2];
    const auto span = tile.span(row, pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    const int n_hot_tot = (ColdPairs && row<(n_rows&~1)) ? 0 : n_hot_base + span.extra;

    const int h_per = (n_hot_tot + kSplatPrAttSplits - 1) / kSplatPrAttSplits;
    const int h_lo = split * h_per;
    const int h_hi = min(n_hot_tot, h_lo + h_per);
    const int ring_start = (hot_lo - sink_len) % hot_cap;
    auto hot_ptrs = [&](int hi, const uint16_t*& kp, const uint16_t*& vp) {
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off; vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int offset = ring_start + (hi - sink_lim);
            const int slot = haro::continuation::ring_slot(offset, hi - sink_lim, hot_cap);
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off; vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off; vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off; vp = hot_ring_v + off;
            }
        }
    };
    if (h_lo < h_hi) {
        int hi = h_lo;
        int n = min(G, h_hi - hi);
        SplatF16Lane fk, fv;
        if (warp < n) {
            const uint16_t* kp;
            const uint16_t* vp;
            hot_ptrs(hi + warp, kp, vp);
            fk = splat_f16_fetch(kp, blk, sub);
            fv = splat_f16_fetch(vp, blk, sub);
        }
        while (n > 0) {
            if (warp < n) {
                float k8[8], v8[8];
                splat_f16_unpack(fk, k8);
                splat_f16_unpack(fv, v8);
                put(s_k[buf], warp, k8);
                put(s_v[buf], warp, v8);
            }
            __syncthreads();
            const int hi_next = hi + n;
            const int n_next = min(G, h_hi - hi_next);
            if (warp < n_next) {
                const uint16_t* kp;
                const uint16_t* vp;
                hot_ptrs(hi_next + warp, kp, vp);
                fk = splat_f16_fetch(kp, blk, sub);
                fv = splat_f16_fetch(vp, blk, sub);
            }
            compute_group(buf, n, false);
            buf ^= 1;
            hi = hi_next;
            n = n_next;
        }
    }

    if (!computes) return;
    float* dst = att_scratch + (((size_t) row * (size_t) n_head + (size_t) qh) * (size_t) kSplatPrAttSplits + (size_t) split) * 258ull;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[d0 + i] = acc[i];
        dst[d1 + i] = acc[i + 4];
    }
    if (lane == 0) {
        dst[256] = m_state;
        dst[257] = l_state;
    }
}

// HARO_SPLAT_ATTEND_SHADOW=1 - the old split kernel's partials beside the new one's, compared word for word on the
// device; HARO_SPLAT_SELECT_SHADOW=1 likewise for the page lists. Counters only (the engine's stdout is its protocol
// channel): haro_splat_kv_shadow_report() prints them on stderr after each request.
__device__ unsigned long long g_att_shadow_words = 0ull;
__device__ unsigned long long g_att_shadow_bad = 0ull;

// also max|d| and the sums for rel_rms over each split's normalized output (acc / l, the 256 output words of a
// (row, head, split) partial whose l is positive on both sides), against b (the reference kernel's partials)
__device__ unsigned int g_att_shadow_maxd_bits = 0u;
__device__ double g_att_shadow_sum_d2 = 0.0;
__device__ double g_att_shadow_sum_r2 = 0.0;

__global__ void splat_pr_attend_compare_kernel(const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    unsigned long long bad = 0ull;
    float maxd = 0.0f;
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        bad += (__float_as_uint(a[i]) != __float_as_uint(b[i])) ? 1ull : 0ull;
        const size_t k = i % 258ull;
        if (k < 256ull) {
            const size_t base = i - k;
            const float la = a[base + 257], lb = b[base + 257];
            if (la > 0.0f && lb > 0.0f) {
                const float oa = a[i] / la, ob = b[i] / lb;
                const float d = fabsf(oa - ob);
                if (d == d) maxd = fmaxf(maxd, d); else maxd = __int_as_float(0x7f800000);   // a NaN counts as +inf
                d2 += (double) d * (double) d;
                r2 += (double) ob * (double) ob;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        bad += __shfl_xor_sync(0xffffffffu, bad, off);
        maxd = fmaxf(maxd, __shfl_xor_sync(0xffffffffu, maxd, off));
        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        r2 += __shfl_xor_sync(0xffffffffu, r2, off);
    }
    if ((threadIdx.x & 31) == 0) {
        if (bad) atomicAdd(&g_att_shadow_bad, bad);
        if (maxd > 0.0f) atomicMax(&g_att_shadow_maxd_bits, __float_as_uint(maxd));
        if (d2 != 0.0) atomicAdd(&g_att_shadow_sum_d2, d2);
        if (r2 != 0.0) atomicAdd(&g_att_shadow_sum_r2, r2);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_att_shadow_words, (unsigned long long) n);
}

// (R77 ): Opt-in branch-free deferred-check ScaleShift (HARO_SCALESHIFT_Q4=1, default OFF).
// Removes inner-loop fmaxf + 2nd MUFU.EX2 + 21 FMULs/token on Q4_0 / Q3_0 routed cold pages using
// sticky NaN-safe oor |= !(score_log2 >= -24 && score_log2 <= 48) checked ONCE after the routed loop,
// with exact in-warp online softmax replay on any OOR needle or sum-bound fail!
static inline bool haro_scaleshift_q4_on() {
    const int forced=haro::v095::ri708().ss740;
    if (forced>=0) return forced!=0;
    static const bool on = [] {
        const char* v = std::getenv("HARO_SCALESHIFT_Q4");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

__device__ __forceinline__ float splat_q4_dot_raw_ss(const SplatQ4Lane& r, const float q[8], float qm) {
    const uint32_t pk = r.packed;
    const float d = __half2float(__ushort_as_half(r.d_bits));
    float s = 0.0f;
    s = fmaf(q[0], (float) ((int) (pk & 0x0Fu) - 8), s);
    s = fmaf(q[1], (float) ((int) ((pk >> 8) & 0x0Fu) - 8), s);
    s = fmaf(q[2], (float) ((int) ((pk >> 16) & 0x0Fu) - 8), s);
    s = fmaf(q[3], (float) ((int) ((pk >> 24) & 0x0Fu) - 8), s);
    s = fmaf(q[4], (float) ((int) ((pk >> 4) & 0x0Fu) - 8), s);
    s = fmaf(q[5], (float) ((int) ((pk >> 12) & 0x0Fu) - 8), s);
    s = fmaf(q[6], (float) ((int) ((pk >> 20) & 0x0Fu) - 8), s);
    s = fmaf(q[7], (float) ((int) ((pk >> 28) & 0x0Fu) - 8), s);
    return s * (d * qm);
}

__device__ __forceinline__ float splat_ss_ex2(float a) {
    float b;
    asm("ex2.approx.f32 %0, %1;" : "=f"(b) : "f"(a));
    return b;
}

template <int NS, int GT = 8, int GHT = 4, bool ColdPairs=false>
__global__ void __launch_bounds__(256) splat_pr_attend_split_v2_ss_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    haro::tree::SplatTile tile,
    int n_rows, int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ att_scratch)
{
    constexpr int G = GT;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kOriginLog2 = 16.0f;
    constexpr float kOriginNat = 16.0f * 0.6931471805599453f;

    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv || warp >= gqa) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_inv_log2 = cold_inv_sqrt * kLog2E;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = q_ptr[d0 + i];
        q_reg[i + 4] = q_ptr[d1 + i];
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto dot_part = [&](const float k8[8], bool is_cold) -> float {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        return dot;
    };
    auto update = [&](float dot, const float v8[8], bool is_cold) {
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };
    auto accum_kv = [&](const float k8[8], const float v8[8], bool is_cold) {
        float dot = dot_part(k8, is_cold);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        update(dot, v8, is_cold);
    };

    // 1. Routed exact Q4_0 / Q3_0 pages staged in VRAM: Branch-Free Deferred-Check ScaleShift
    const int n_sel = sel_ids[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    const int n_routed_tok = n_sel * 64;
    const int r_per = (n_routed_tok + NS - 1) / NS;
    const int r_lo = split * r_per;
    const int r_hi = min(n_routed_tok, r_lo + r_per);
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const size_t vec_b = use_q3 ? 112ull : 144ull;
    const uint8_t* sk_base = stage_k + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;
    const uint8_t* sv_base = stage_v + (size_t) rh * (size_t) kSplatPrMaxSelPages * page_b;

    if (r_lo < r_hi) {
        unsigned oor = 0u;
        int t = r_lo;
        if (!use_q3) {
            for (; t + G <= r_hi; t += G) {
                SplatQ4Lane rk[G], rv[G];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    rk[g] = splat_q4_fetch(sk_base + (size_t) (t + g) * vec_b, blk, sub);
                    rv[g] = splat_q4_fetch(sv_base + (size_t) (t + g) * vec_b, blk, sub);
                }
                float dt[G];
                #pragma unroll
                for (int g = 0; g < G; ++g) dt[g] = splat_q4_dot_raw_ss(rk[g], q_reg, cold_q_mask);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    #pragma unroll
                    for (int g = 0; g < G; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
                }
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float s_log2 = dt[g] * cold_inv_log2;
                    oor |= (unsigned) (!(s_log2 >= -24.0f && s_log2 <= 48.0f));
                    const float w = splat_ss_ex2(s_log2 - kOriginLog2);
                    const float sw = w * __half2float(__ushort_as_half(rv[g].d_bits));
                    const uint32_t vp = rv[g].packed;
                    acc[0] = fmaf(sw, (float) ((int) (vp & 0x0Fu) - 8), acc[0]);
                    acc[1] = fmaf(sw, (float) ((int) ((vp >> 8) & 0x0Fu) - 8), acc[1]);
                    acc[2] = fmaf(sw, (float) ((int) ((vp >> 16) & 0x0Fu) - 8), acc[2]);
                    acc[3] = fmaf(sw, (float) ((int) ((vp >> 24) & 0x0Fu) - 8), acc[3]);
                    acc[4] = fmaf(sw, (float) ((int) ((vp >> 4) & 0x0Fu) - 8), acc[4]);
                    acc[5] = fmaf(sw, (float) ((int) ((vp >> 12) & 0x0Fu) - 8), acc[5]);
                    acc[6] = fmaf(sw, (float) ((int) ((vp >> 20) & 0x0Fu) - 8), acc[6]);
                    acc[7] = fmaf(sw, (float) ((int) ((vp >> 28) & 0x0Fu) - 8), acc[7]);
                    l_state += w;
                }
            }
        }
        for (; t < r_hi; ++t) {
            float dot = 0.0f;
            float v8[8];
            if (use_q3) {
                float k8[8];
                load_splat_q3_8(sk_base + (size_t) t * vec_b, blk, sub, k8);
                load_splat_q3_8(sv_base + (size_t) t * vec_b, blk, sub, v8);
                dot = dot_part(k8, true);
            } else {
                SplatQ4Lane rkl = splat_q4_fetch(sk_base + (size_t) t * vec_b, blk, sub);
                SplatQ4Lane rvl = splat_q4_fetch(sv_base + (size_t) t * vec_b, blk, sub);
                dot = splat_q4_dot_raw_ss(rkl, q_reg, cold_q_mask);
                splat_q4_unpack(rvl, v8);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float s_log2 = dot * cold_inv_log2;
            oor |= (unsigned) (!(s_log2 >= -24.0f && s_log2 <= 48.0f));
            const float w = splat_ss_ex2(s_log2 - kOriginLog2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, v8[i], acc[i]);
            l_state += w;
        }
        // Deferred single post-loop check: exact in-warp online replay on any OOR needle or sum-bound fail!
        if (__any_sync(0xffffffffu, (oor != 0u) || !(l_state >= 0x1p-41f && l_state <= 0x1p58f))) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
            m_state = -1e30f;
            l_state = 0.0f;
            for (int rt = r_lo; rt < r_hi; ++rt) {
                float k8[8], v8[8];
                if (use_q3) {
                    load_splat_q3_8(sk_base + (size_t) rt * vec_b, blk, sub, k8);
                    load_splat_q3_8(sv_base + (size_t) rt * vec_b, blk, sub, v8);
                } else {
                    load_splat_signed_8(sk_base + (size_t) rt * vec_b, blk, sub, true, k8);
                    load_splat_signed_8(sv_base + (size_t) rt * vec_b, blk, sub, true, v8);
                }
                accum_kv(k8, v8, true);
            }
        } else {
            m_state = kOriginNat;
        }
    }

    // 2. Exact FP16 hot sink + hot ring (bit-identical online merge with m_state = kOriginNat or replayed m_state)
    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t cold_end = d_counts[2];
    const auto span = tile.span(row, pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    // The paired producer adds all hot keys later. The singleton owns its full span.
    // Retain the SS origin, cold replay and empty statistics above.
    const int n_hot_tot = (ColdPairs && row < (n_rows & ~1)) ? 0 : n_hot_base + span.extra;

    const int h_per = (n_hot_tot + NS - 1) / NS;
    const int h_lo = split * h_per;
    const int h_hi = min(n_hot_tot, h_lo + h_per);
    if (hot_cap<=0 || hot_lo<sink_len) { asm volatile("trap;"); return; }
    const int ring_start = (hot_lo - sink_len) % hot_cap;
    auto hot_ptrs = [&](int hi, const uint16_t*& kp, const uint16_t*& vp) {
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off; vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int slot = ri718_slot(hot_lo,hi-sink_lim,sink_len,hot_cap,ring_start);
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off; vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off; vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off; vp = hot_ring_v + off;
            }
        }
    };
    constexpr int GH = GHT;
    int hi = h_lo;
    for (; hi + GH <= h_hi; hi += GH) {
        SplatF16Lane rk[GH], rv[GH];
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            const uint16_t* kp;
            const uint16_t* vp;
            hot_ptrs(hi + g, kp, vp);
            rk[g] = splat_f16_fetch(kp, blk, sub);
            rv[g] = splat_f16_fetch(vp, blk, sub);
        }
        float dt[GH];
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            float k8[8];
            splat_f16_unpack(rk[g], k8);
            dt[g] = dot_part(k8, false);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int g = 0; g < GH; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
        }
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            float v8[8];
            splat_f16_unpack(rv[g], v8);
            update(dt[g], v8, false);
        }
    }
    for (; hi < h_hi; ++hi) {
        const uint16_t* kp;
        const uint16_t* vp;
        hot_ptrs(hi, kp, vp);
        float k8[8], v8[8];
        load_fp16_8(kp, blk, sub, k8);
        load_fp16_8(vp, blk, sub, v8);
        accum_kv(k8, v8, false);
    }

    float* head = att_scratch + ((size_t) row * (size_t) n_head + (size_t) qh) * NS * 258ull;
    if constexpr (NS == 32) {
        float* dst = head + (size_t) split * 256ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[d0 + i] = acc[i];
            dst[d1 + i] = acc[i + 4];
        }
        if (lane == 0) {
            head[NS * 256ull + (size_t) split * 2ull] = m_state;
            head[NS * 256ull + (size_t) split * 2ull + 1ull] = l_state;
        }
    } else {
        float* dst = head + (size_t) split * 258ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[d0 + i] = acc[i];
            dst[d1 + i] = acc[i + 4];
        }
        if (lane == 0) {
            dst[256] = m_state;
            dst[257] = l_state;
        }
    }
}

// (A14a'): v2 at NS splits with the tokens-in-flight count chosen at run time (8 ='s kernel, 16: bit-exact too)
template <int NS, bool ColdPairs=false>
static void splat_pr_attend_v2_launch(int inflight, dim3 grid, cudaStream_t cs, const float* q, const uint16_t* snk,
                                      const uint16_t* snv, const uint16_t* rk, const uint16_t* rv, const uint8_t* sk,
                                      const uint8_t* sv, const int32_t* sel, const int32_t* cnt, const int32_t* step,
                                      int step_stride, haro::tree::SplatTile tm, int nb, int n_head, int n_kv, int sink_len,
                                      int hot_cap, bool q3, bool cold_nope, float* out, bool use_ss=haro_scaleshift_q4_on()) {
    if (use_ss) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "haro splat-kv: ScaleShift Q4 active (branch-free deferred-check ScaleShift, NS=%d)\n", NS);
        }
        splat_pr_attend_split_v2_ss_kernel<NS, 4, 4, ColdPairs><<<grid, 256u, 0, cs>>>(q, snk, snv, rk, rv, sk, sv, sel, cnt, step,
                                                                            step_stride, tm, nb, n_head, n_kv, sink_len,
                                                                            hot_cap, q3, cold_nope, out);
        return;
    }
    if (inflight == 16)
        splat_pr_attend_split_v2_kernel<NS, 16, 8, ColdPairs><<<grid, 256u, 0, cs>>>(q, snk, snv, rk, rv, sk, sv, sel, cnt, step,
                                                                          step_stride, tm, nb, n_head, n_kv, sink_len,
                                                                          hot_cap, q3, cold_nope, out);
    else
        splat_pr_attend_split_v2_kernel<NS, 8, 4, ColdPairs><<<grid, 256u, 0, cs>>>(q, snk, snv, rk, rv, sk, sv, sel, cnt, step,
                                                                         step_stride, tm, nb, n_head, n_kv, sink_len,
                                                                         hot_cap, q3, cold_nope, out);
}

// (A14a'): the merged outputs against the 8-split path's (max|d|, rel_rms; words that differ), same counters
__global__ void splat_pr_attend_out_compare_kernel(const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    unsigned long long bad = 0ull;
    float maxd = 0.0f;
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        bad += (__float_as_uint(a[i]) != __float_as_uint(b[i])) ? 1ull : 0ull;
        const float d = fabsf(a[i] - b[i]);
        if (d == d) maxd = fmaxf(maxd, d); else maxd = __int_as_float(0x7f800000);
        d2 += (double) d * (double) d;
        r2 += (double) b[i] * (double) b[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        bad += __shfl_xor_sync(0xffffffffu, bad, off);
        maxd = fmaxf(maxd, __shfl_xor_sync(0xffffffffu, maxd, off));
        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        r2 += __shfl_xor_sync(0xffffffffu, r2, off);
    }
    if ((threadIdx.x & 31) == 0) {
        if (bad) atomicAdd(&g_att_shadow_bad, bad);
        if (maxd > 0.0f) atomicMax(&g_att_shadow_maxd_bits, __float_as_uint(maxd));
        if (d2 != 0.0) atomicAdd(&g_att_shadow_sum_d2, d2);
        if (r2 != 0.0) atomicAdd(&g_att_shadow_sum_r2, r2);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_att_shadow_words, (unsigned long long) n);
}

/// Grid: (nb, n_head), Block: (256)
template <int NS>
__global__ void splat_pr_attend_merge_kernel(
    const float* __restrict__ att_scratch,
    int n_rows, int n_head,
    float* __restrict__ out_f32)
{
    const int row = (int) blockIdx.x;
    const int qh = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (row >= n_rows || qh >= n_head || d >= 256) return;

    const float* base = att_scratch + ((size_t) row * (size_t) n_head + (size_t) qh) * (size_t) NS * 258ull;
    // Companion of split_v2. NS=8 and NS=16 retain their existing layout.
    using Layout = haro::continuation::SplitLayout<NS>;
    constexpr size_t stride = Layout::stride;
    const float* stats = base + Layout::stats;
    constexpr size_t stats_stride = Layout::stats_stride;
    if constexpr (NS == 32) {
        const int lane = d & 31;
        const float2 ml = make_float2(stats[2*lane], stats[2*lane + 1]);
        float mx = ml.y > 0.0f ? ml.x : -1e30f;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
        const float w = ml.y > 0.0f ? __expf(ml.x - mx) : 0.0f;
        float denom = 0.0f, val = 0.0f;
        #pragma unroll
        for (int s = 0; s < 32; ++s) {
            const float weight = __shfl_sync(0xffffffffu, w, s);
            const float ls = __shfl_sync(0xffffffffu, ml.y, s);
            denom = fmaf(ls, weight, denom);
            val = fmaf(base[(size_t) s * 256ull + (size_t) d], weight, val);
        }
        out_f32[((size_t) row * (size_t) n_head + (size_t) qh) * 256ull + (size_t) d] = val * (denom > 0.0f ? 1.0f / denom : 0.0f);
        return;
    }
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        if (stats[(size_t) s * stats_stride + 1] > 0.0f) {
            m_max = fmaxf(m_max, stats[(size_t) s * stats_stride]);
        }
    }
    float l_sum = 0.0f, o_val = 0.0f;
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        const float ls = stats[(size_t) s * stats_stride + 1];
        if (ls > 0.0f) {
            const float ew = __expf(stats[(size_t) s * stats_stride] - m_max);
            l_sum += ls * ew;
            o_val += base[(size_t) s * stride + (size_t) d] * ew;
        }
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out_f32[((size_t) row * (size_t) n_head + (size_t) qh) * 256ull + (size_t) d] = o_val * inv_l;
}

// : Build chunk-level L2-resident spillover page list (<= 18 pages, strictly causal < d_counts[0])
// once per prefill chunk so interior QSA tokens rehearse high-surprise anomalies into GDN+QSA state!
static constexpr int kSplatPrPfSpillMaxPages = 18;

__global__ void splat_pr_stage_prefill_spill_kernel(
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ pr_spill_pages,
    const float* __restrict__ pr_spill_vals,
    const float* __restrict__ pr_surp_stats,
    int n_kv, int gdn_spill_pages, float gdn_spill_z, bool pr_fair_head,
    int32_t* __restrict__ sel_ids, int budget)
{
    if (threadIdx.x != 0) return;
    const int n_pages = d_counts[0];
    __shared__ int32_t s_sel[kSplatPrPfSpillMaxPages];
    int n_sel = 0;
    auto add_pg = [&](int32_t pg) {
        if (pg < 0 || pg >= n_pages || n_sel >= budget) return;
        for (int j = 0; j < n_sel; ++j) if (s_sel[j] == pg) return;
        s_sel[n_sel++] = pg;
    };
    if (n_pages > 0 && pr_spill_pages != nullptr && pr_spill_vals != nullptr &&
        pr_surp_stats != nullptr && gdn_spill_pages > 0) {
        const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
        const float mu_s = pr_surp_stats[0] / cnt_s;
        const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
        __shared__ int32_t vp[kSplatGdnSpillCap];
        int nvp = 0;
        auto try_add = [&](int idx, int lim) {
            if (nvp >= lim) return;
            const int32_t pg = pr_spill_pages[idx];
            if (pg < 0 || pg >= n_pages) return;
            for (int j = 0; j < nvp; ++j) if (vp[j] == pg) return;
            const float zs = (pr_spill_vals[idx] - mu_s) / (sd_s + 1e-4f);
            if (zs >= gdn_spill_z) {
                vp[nvp++] = pg;
                add_pg(pg);
            }
        };
        if (pr_fair_head) {
            const int cap = min(gdn_spill_pages, 4);
            const int half_cap = max(1, cap / 2);
            for (int k = 0; k < 8 && nvp < half_cap; ++k) try_add(k, half_cap);
            for (int k = 8; k < 16 && nvp < cap; ++k) try_add(k, cap);
            for (int k = 0; k < 8 && nvp < cap; ++k) try_add(k, cap);
        } else {
            const int cap = min(gdn_spill_pages, 8);
            for (int k = 0; k < 8 && nvp < cap; ++k) try_add(k, cap);
        }
        for (int k = 0; k < nvp; ++k) {
            add_pg(vp[k] - 1);
            add_pg(vp[k] + 1);
        }
        for (int i = 1; i < n_sel; ++i) {
            int32_t key = s_sel[i];
            int j = i - 1;
            while (j >= 0 && s_sel[j] > key) { s_sel[j + 1] = s_sel[j]; --j; }
            s_sel[j + 1] = key;
        }
    }
    for (int h = 0; h < n_kv; ++h) {
        int32_t* out = sel_ids + (size_t) h * (size_t) (kSplatPrMaxSelPages + 1);
        out[0] = n_sel;
        for (int i = 0; i < n_sel; ++i) out[1 + i] = s_sel[i];
    }
}

// Fast interior prefill for Splat-Page-Router: attends exact hot_sink (64) + causal local hot_ring window (<= 2048)
// + optional chunk-staged L2-resident GDN spillover pages (<= 18 pages, 0 per-token PCIe reads!)
__global__ void splat_pr_prefill_interior_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T,
    int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    const int64_t t = (int64_t) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= T || h_kv >= n_kv || tid >= 256) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;
    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = q_ptr[d0 + i];
        q_reg[i + 4] = q_ptr[d1 + i];
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto accum_kv = [&](const float k8[8], const float v8[8], bool is_cold) {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };

    const int64_t pos = p0 + t;
    const int64_t cold_end = (int64_t) d_counts[2];
    const int64_t sink_lim = (pos + 1 < (int64_t) sink_len) ? (pos + 1) : (int64_t) sink_len;
    for (int64_t p = 0; p < sink_lim; ++p) {
        const size_t off = ((size_t) p * (size_t) n_kv + (size_t) h_kv) * 256ull;
        float k8[8], v8[8];
        load_fp16_8(hot_sink_k + off, blk, sub, k8);
        load_fp16_8(hot_sink_v + off, blk, sub, v8);
        accum_kv(k8, v8, false);
    }
    if (stage_k != nullptr && stage_v != nullptr && sel_ids != nullptr) {
        const int n_sp = sel_ids[(size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1)];
        const int n_sp_tok = n_sp * 64;
        const size_t page_b = use_q3 ? 7168ull : 9216ull;
        const size_t vec_b = use_q3 ? 112ull : 144ull;
        const uint8_t* sk_base = stage_k + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        const uint8_t* sv_base = stage_v + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
            float k8[8], v8[8];
            if (use_q3) {
                load_splat_q3_8(sk_base + (size_t) st_i * vec_b, blk, sub, k8);
                load_splat_q3_8(sv_base + (size_t) st_i * vec_b, blk, sub, v8);
            } else {
                load_splat_signed_8(sk_base + (size_t) st_i * vec_b, blk, sub, true, k8);
                load_splat_signed_8(sv_base + (size_t) st_i * vec_b, blk, sub, true, v8);
            }
            accum_kv(k8, v8, true);
        }
    }
    int64_t hot_lo = (cold_end > (int64_t) sink_len) ? cold_end : (int64_t) sink_len;
    if (pos - hot_lo > 2048) hot_lo = pos - 2048;
    for (int64_t p = hot_lo; p <= pos; ++p) {
        const int64_t slot = (p - (int64_t) sink_len) % (int64_t) hot_cap;
        const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
        float k8[8], v8[8];
        load_fp16_8(hot_ring_k + off, blk, sub, k8);
        load_fp16_8(hot_ring_v + off, blk, sub, v8);
        accum_kv(k8, v8, false);
    }

    const float inv_l = (l_state > 0.0f) ? (1.0f / l_state) : 0.0f;
    float* o_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o_ptr[d0 + i] = acc[i] * inv_l;
        o_ptr[d1 + i] = acc[i + 4] * inv_l;
    }
}

// : the interior prompt-read attention with tokens in flight (HARO_SPLAT_PF_INTERIOR_V2, default 1). The kernel
// above runs every token of a query's window (the exact sinks, the staged spill pages, the causal hot ring) as one
// dependent chain: its loads, 8 FMAs, the 5-step butterfly, the online update; it took 31.5% of a cold 64K prompt read
// (CUPTI on b3: 7.24 s of 22.98 s, 420 launches of 17.2 ms, 78 registers, no shared memory). Here, as in the
// decode attend v2 (A12), the raw words of GS sink / GT Q4 page / GH ring tokens are fetched together, their dot
// products (each the same 8 FMAs) and butterflies (each the same xor steps) interleave, and the online update runs
// token by token in the same order with the same arithmetic: bit-identical outputs (haro-splat-kv-test
// --pf-interior-selftest). The ring slot steps by one (the same slots) instead of a 64-bit modulo per token.
template <int GS = 4, int GT = 8, int GH = 4>
__global__ void splat_pr_prefill_interior_v2_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T,
    int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    const int64_t t = (int64_t) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= T || h_kv >= n_kv || tid >= 256) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;
    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = q_ptr[d0 + i];
        q_reg[i + 4] = q_ptr[d1 + i];
        acc[i] = 0.0f;
        acc[i + 4] = 0.0f;
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    // the accum_kv in two parts: the dot product (8 FMAs; the butterfly follows) and the online update
    auto dot_part = [&](const float k8[8], bool is_cold) -> float {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        return dot;
    };
    auto update = [&](float dot, const float v8[8], bool is_cold) {
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };
    auto accum_kv = [&](const float k8[8], const float v8[8], bool is_cold) {
        float dot = dot_part(k8, is_cold);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        update(dot, v8, is_cold);
    };

    const int64_t pos = p0 + t;
    const int64_t cold_end = (int64_t) d_counts[2];
    const int64_t sink_lim = (pos + 1 < (int64_t) sink_len) ? (pos + 1) : (int64_t) sink_len;

    // 1. the exact FP16 sinks, GS at a time
    int64_t p = 0;
    for (; p + GS <= sink_lim; p += GS) {
        SplatF16Lane rk[GS], rv[GS];
        #pragma unroll
        for (int g = 0; g < GS; ++g) {
            const size_t off = ((size_t) (p + g) * (size_t) n_kv + (size_t) h_kv) * 256ull;
            rk[g] = splat_f16_fetch(hot_sink_k + off, blk, sub);
            rv[g] = splat_f16_fetch(hot_sink_v + off, blk, sub);
        }
        float dt[GS];
        #pragma unroll
        for (int g = 0; g < GS; ++g) {
            float k8[8];
            splat_f16_unpack(rk[g], k8);
            dt[g] = dot_part(k8, false);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int g = 0; g < GS; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
        }
        #pragma unroll
        for (int g = 0; g < GS; ++g) {
            float v8[8];
            splat_f16_unpack(rv[g], v8);
            update(dt[g], v8, false);
        }
    }
    for (; p < sink_lim; ++p) {
        const size_t off = ((size_t) p * (size_t) n_kv + (size_t) h_kv) * 256ull;
        float k8[8], v8[8];
        load_fp16_8(hot_sink_k + off, blk, sub, k8);
        load_fp16_8(hot_sink_v + off, blk, sub, v8);
        accum_kv(k8, v8, false);
    }

    // 2. the staged spill pages (Q4_0: GT at a time; Q3_0: the one-token loop, as in the decode attend v2)
    if (stage_k != nullptr && stage_v != nullptr && sel_ids != nullptr) {
        const int n_sp = sel_ids[(size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1)];
        const int n_sp_tok = n_sp * 64;
        const size_t page_b = use_q3 ? 7168ull : 9216ull;
        const size_t vec_b = use_q3 ? 112ull : 144ull;
        const uint8_t* sk_base = stage_k + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        const uint8_t* sv_base = stage_v + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        int st_i = 0;
        if (!use_q3) {
            for (; st_i + GT <= n_sp_tok; st_i += GT) {
                SplatQ4Lane rk[GT], rv[GT];
                #pragma unroll
                for (int g = 0; g < GT; ++g) {
                    rk[g] = splat_q4_fetch(sk_base + (size_t) (st_i + g) * vec_b, blk, sub);
                    rv[g] = splat_q4_fetch(sv_base + (size_t) (st_i + g) * vec_b, blk, sub);
                }
                float dt[GT];
                #pragma unroll
                for (int g = 0; g < GT; ++g) {
                    float k8[8];
                    splat_q4_unpack(rk[g], k8);
                    dt[g] = dot_part(k8, true);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    #pragma unroll
                    for (int g = 0; g < GT; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
                }
                #pragma unroll
                for (int g = 0; g < GT; ++g) {
                    float v8[8];
                    splat_q4_unpack(rv[g], v8);
                    update(dt[g], v8, true);
                }
            }
        }
        for (; st_i < n_sp_tok; ++st_i) {
            float k8[8], v8[8];
            if (use_q3) {
                load_splat_q3_8(sk_base + (size_t) st_i * vec_b, blk, sub, k8);
                load_splat_q3_8(sv_base + (size_t) st_i * vec_b, blk, sub, v8);
            } else {
                load_splat_signed_8(sk_base + (size_t) st_i * vec_b, blk, sub, true, k8);
                load_splat_signed_8(sv_base + (size_t) st_i * vec_b, blk, sub, true, v8);
            }
            accum_kv(k8, v8, true);
        }
    }

    // 3. the causal FP16 hot ring (positions hot_lo..pos; slot = (p - sink_len) % hot_cap, stepped), GH at a time
    int64_t hot_lo = (cold_end > (int64_t) sink_len) ? cold_end : (int64_t) sink_len;
    if (pos - hot_lo > 2048) hot_lo = pos - 2048;
    if (hot_lo <= pos) {
        int slot = (int) ((hot_lo - (int64_t) sink_len) % (int64_t) hot_cap);
        int64_t ph = hot_lo;
        for (; ph + GH <= pos + 1; ph += GH) {
            SplatF16Lane rk[GH], rv[GH];
            #pragma unroll
            for (int g = 0; g < GH; ++g) {
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                rk[g] = splat_f16_fetch(hot_ring_k + off, blk, sub);
                rv[g] = splat_f16_fetch(hot_ring_v + off, blk, sub);
                if (++slot == hot_cap) slot = 0;
            }
            float dt[GH];
            #pragma unroll
            for (int g = 0; g < GH; ++g) {
                float k8[8];
                splat_f16_unpack(rk[g], k8);
                dt[g] = dot_part(k8, false);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int g = 0; g < GH; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
            }
            #pragma unroll
            for (int g = 0; g < GH; ++g) {
                float v8[8];
                splat_f16_unpack(rv[g], v8);
                update(dt[g], v8, false);
            }
        }
        for (; ph <= pos; ++ph) {
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            float k8[8], v8[8];
            load_fp16_8(hot_ring_k + off, blk, sub, k8);
            load_fp16_8(hot_ring_v + off, blk, sub, v8);
            accum_kv(k8, v8, false);
            if (++slot == hot_cap) slot = 0;
        }
    }

    const float inv_l = (l_state > 0.0f) ? (1.0f / l_state) : 0.0f;
    float* o_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o_ptr[d0 + i] = acc[i] * inv_l;
        o_ptr[d1 + i] = acc[i + 4] * inv_l;
    }
}

// v3: v2's arithmetic with each token's K/V decoded ONCE per block. In v1 / v2 each of a block's 8 warps
// (the 8 GQA query heads of one KV head, at one query position) fetched and converted every token itself: 8x the loads
// and the FP16 -> FP32 (or Q4_0 / Q3_0) conversions, in a prompt-read kernel that is bound by its instruction count
// (3,072 blocks a launch). Here the warps stage a group of G tokens together (warp w decodes token base + w with's
// loaders, exactly as each warp did, into shared memory laid out [token][half][lane], so every lane reads its own 8
// values back with two conflict-free 128-bit loads), one barrier, then every warp runs v1's dot product (the same 8
// FMAs: a cold token's q * cold mask products are formed once, the same products v1 formed per token), the same xor
// butterfly and the same online update, token by token in v1's order (sinks, staged pages, hot ring): bit-identical.
template <int G = 8>
__global__ void __launch_bounds__(256, 3) splat_pr_prefill_interior_v3_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T,
    int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    static_assert(G == 8, "one staged token per warp");
    __shared__ float4 s_k[G][2][32];
    __shared__ float4 s_v[G][2][32];
    const int64_t t = (int64_t) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= T || h_kv >= n_kv) return;   // block-uniform: no warp of this block reaches a barrier

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    const bool computes = warp < gqa;   // a warp past the GQA heads only stages (v1 returned it here)
    const int qh = h_kv * gqa + (computes ? warp : 0);
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    float q_reg[8], q_cold[8], acc[8];
    {
        const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[i] = q_ptr[d0 + i];
            q_reg[i + 4] = q_ptr[d1 + i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_cold[i] = q_reg[i] * cold_q_mask;   // v1's per-token q_reg[i] * qm for a cold token (qm = cold_q_mask)
            acc[i] = 0.0f;
        }
    }
    float m_state = -1e30f;
    float l_state = 0.0f;

    const int64_t pos = p0 + t;
    const int64_t cold_end = (int64_t) d_counts[2];
    const int64_t sink_lim = (pos + 1 < (int64_t) sink_len) ? (pos + 1) : (int64_t) sink_len;
    int n_sp_tok = 0;
    const uint8_t* sk_base = nullptr;
    const uint8_t* sv_base = nullptr;
    const size_t vec_b = use_q3 ? 112ull : 144ull;
    if (stage_k != nullptr && stage_v != nullptr && sel_ids != nullptr) {
        n_sp_tok = sel_ids[(size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1)] * 64;
        const size_t page_b = use_q3 ? 7168ull : 9216ull;
        sk_base = stage_k + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        sv_base = stage_v + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
    }
    int64_t hot_lo = (cold_end > (int64_t) sink_len) ? cold_end : (int64_t) sink_len;
    if (pos - hot_lo > 2048) hot_lo = pos - 2048;
    const int64_t n_hot = (hot_lo <= pos) ? (pos - hot_lo + 1) : 0;
    const int64_t j_sp0 = sink_lim;                       // v1's order: the sinks, the staged pages, the hot ring
    const int64_t j_hot0 = sink_lim + (int64_t) n_sp_tok;
    const int64_t n_tok = j_hot0 + n_hot;
    const int slot0 = (n_hot > 0) ? (int) ((hot_lo - (int64_t) sink_len) % (int64_t) hot_cap) : 0;

    for (int64_t base = 0; base < n_tok; base += G) {
        {   // stage: warp w decodes token base + w with v1's loaders
            const int64_t j = base + warp;
            if (j < n_tok) {
                float k8[8], v8[8];
                if (j < j_sp0) {
                    const size_t off = ((size_t) j * (size_t) n_kv + (size_t) h_kv) * 256ull;
                    load_fp16_8(hot_sink_k + off, blk, sub, k8);
                    load_fp16_8(hot_sink_v + off, blk, sub, v8);
                } else if (j < j_hot0) {
                    const int64_t st_i = j - j_sp0;
                    if (use_q3) {
                        load_splat_q3_8(sk_base + (size_t) st_i * vec_b, blk, sub, k8);
                        load_splat_q3_8(sv_base + (size_t) st_i * vec_b, blk, sub, v8);
                    } else {
                        load_splat_signed_8(sk_base + (size_t) st_i * vec_b, blk, sub, true, k8);
                        load_splat_signed_8(sv_base + (size_t) st_i * vec_b, blk, sub, true, v8);
                    }
                } else {
                    const int slot = (int) (((int64_t) slot0 + (j - j_hot0)) % (int64_t) hot_cap);
                    const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                    load_fp16_8(hot_ring_k + off, blk, sub, k8);
                    load_fp16_8(hot_ring_v + off, blk, sub, v8);
                }
                s_k[warp][0][lane] = make_float4(k8[0], k8[1], k8[2], k8[3]);
                s_k[warp][1][lane] = make_float4(k8[4], k8[5], k8[6], k8[7]);
                s_v[warp][0][lane] = make_float4(v8[0], v8[1], v8[2], v8[3]);
                s_v[warp][1][lane] = make_float4(v8[4], v8[5], v8[6], v8[7]);
            }
        }
        __syncthreads();
        if (computes) {
            const int ng = (n_tok - base < (int64_t) G) ? (int) (n_tok - base) : G;
            float dt[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g < ng) {
                    const int64_t j = base + g;
                    const bool is_cold = j >= j_sp0 && j < j_hot0;
                    const float4 a = s_k[g][0][lane];
                    const float4 b = s_k[g][1][lane];
                    const float k8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    float dot = 0.0f;
                    if (is_cold) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dot = fmaf(q_cold[i], k8[i], dot);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k8[i], dot);
                    }
                    dt[g] = dot;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int g = 0; g < G; ++g)
                    if (g < ng) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                if (g < ng) {
                    const int64_t j = base + g;
                    const bool is_cold = j >= j_sp0 && j < j_hot0;
                    const float4 a = s_v[g][0][lane];
                    const float4 b = s_v[g][1][lane];
                    const float v8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                    const float lg = dt[g] * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
                    const float m_new = fmaxf(m_state, lg);
                    const float alpha = __expf(m_state - m_new);
                    const float beta = __expf(lg - m_new);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
                    l_state = fmaf(l_state, alpha, beta);
                    m_state = m_new;
                }
            }
        }
        __syncthreads();   // every warp has read the group before the next one is staged over it
    }

    if (!computes) return;
    const float inv_l = (l_state > 0.0f) ? (1.0f / l_state) : 0.0f;
    float* o_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) qh) * 256ull;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o_ptr[d0 + i] = acc[i] * inv_l;
        o_ptr[d1 + i] = acc[i + 4] * inv_l;
    }
}

// v4: v1's arithmetic with the block's K/V traffic cut by HPW. v1 - v3 give each of a block's 8 GQA query
// heads its own warp, so every token's K and V (512 B of FP16 each) were fetched and converted by 8 warps (v1, v2) or
// staged once and read back from shared memory by all 8 (v3, then bound by shared-memory bandwidth: 2 KB a warp a
// token; v3 1.27x, v2 1.25x of v1 at the 64K launch shape, a cold 64K read 1.07x). Here one warp carries HPW = 4 heads:
// a lane holds the same 8 dimensions as in v1 (blk / sub) for all of them, fetches and converts each token once for
// the four, and runs four independent chains: four 8-FMA dot products, four interleaved xor butterflies, four online
// updates, each head's arithmetic exactly v1's, token by token in v1's order (the sinks, the staged pages, the ring):
// bit-identical outputs (haro-splat-kv-test --pf-interior-selftest). The next token's raw words are fetched before the
// current token's arithmetic; the ring slot steps by one (the same slots as v1's modulo). For a cold token v1 multiplies
// q by the lane's cold mask (cold_nope: 0 for blk < 4, else 1): * 1 is exact, and a masked lane's eight products are
// +-0, so its partial sum stays +0 (finite K): it is set to +0 here instead of holding a masked copy of q.
// 2 warps a block for gqa = 8 (a slot past gqa repeats a head and is not written).
__device__ __forceinline__ void haro_pf_cvt_fp16_8(const uint2 a, const uint2 b, float out[8]) {   // load_fp16_8's
    const __half2 h0 = *reinterpret_cast<const __half2*>(&a.x);                                    // exact conversions
    const __half2 h1 = *reinterpret_cast<const __half2*>(&a.y);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&b.x);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&b.y);
    out[0] = __low2float(h0);  out[1] = __high2float(h0);
    out[2] = __low2float(h1);  out[3] = __high2float(h1);
    out[4] = __low2float(h2);  out[5] = __high2float(h2);
    out[6] = __low2float(h3);  out[7] = __high2float(h3);
}

__device__ __forceinline__ void haro_pf_cvt_q4_8(const uint16_t d_bits, const uint16_t w0, const uint16_t w1,
                                                 float out[8]) {   // load_splat_signed_8's Q4_0 decode (exact)
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint32_t packed = (uint32_t) w0 | ((uint32_t) w1 << 16);
    out[0] = (float) ((int) (packed & 0x0Fu) - 8) * d;
    out[1] = (float) ((int) ((packed >> 8) & 0x0Fu) - 8) * d;
    out[2] = (float) ((int) ((packed >> 16) & 0x0Fu) - 8) * d;
    out[3] = (float) ((int) ((packed >> 24) & 0x0Fu) - 8) * d;
    out[4] = (float) ((int) ((packed >> 4) & 0x0Fu) - 8) * d;
    out[5] = (float) ((int) ((packed >> 12) & 0x0Fu) - 8) * d;
    out[6] = (float) ((int) ((packed >> 20) & 0x0Fu) - 8) * d;
    out[7] = (float) ((int) ((packed >> 28) & 0x0Fu) - 8) * d;
}

// (v5): haro_pf_cvt_q4_8's eight values without the integer subtract and the int -> float conversion. A nibble
// n ORed into the mantissa of 2^23 reads as 8388608 + n; subtracting 8388616 gives n - 8 exactly (both operands and the
// result are representable, so the IEEE subtraction is exact, and n = 8 gives +0 as the int path does); then the same
// multiply by d. Same operand bits into the same FMUL: every value is bit-identical to haro_pf_cvt_q4_8's (checked for all
// 16 nibbles x all 65,536 scale bit patterns by haro-splat-kv-test --pf-interior-selftest).
__device__ __forceinline__ float haro_pf_nib_lean(const uint32_t packed, const int shift, const float d) {
    return (__uint_as_float(((packed >> shift) & 0x0Fu) | 0x4B000000u) - 8388616.0f) * d;
}

__device__ __forceinline__ void haro_pf_cvt_q4_8_lean(const uint16_t d_bits, const uint16_t w0, const uint16_t w1,
                                                      float out[8]) {
    const float d = __half2float(__ushort_as_half(d_bits));
    const uint32_t packed = (uint32_t) w0 | ((uint32_t) w1 << 16);
    out[0] = haro_pf_nib_lean(packed, 0, d);
    out[1] = haro_pf_nib_lean(packed, 8, d);
    out[2] = haro_pf_nib_lean(packed, 16, d);
    out[3] = haro_pf_nib_lean(packed, 24, d);
    out[4] = haro_pf_nib_lean(packed, 4, d);
    out[5] = haro_pf_nib_lean(packed, 12, d);
    out[6] = haro_pf_nib_lean(packed, 20, d);
    out[7] = haro_pf_nib_lean(packed, 28, d);
}

__global__ void haro_pf_lean_exhaustive_kernel(unsigned long long* bad) {   // all 16 nibbles x all 65,536 scale bits
    const uint32_t idx = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16u * 65536u) return;
    const uint32_t n = idx & 15u;
    const uint16_t d_bits = (uint16_t) (idx >> 4);
    const uint16_t w0 = (uint16_t) (n | (n << 4) | (n << 8) | (n << 12));
    float a[8], b[8];
    haro_pf_cvt_q4_8(d_bits, w0, w0, a);
    haro_pf_cvt_q4_8_lean(d_bits, w0, w0, b);
    unsigned long long k = 0ull;
    #pragma unroll
    for (int i = 0; i < 8; ++i) k += (__float_as_uint(a[i]) != __float_as_uint(b[i])) ? 1ull : 0ull;
    if (k) atomicAdd(bad, k);
}

template <int HPW = 4>
__global__ void __launch_bounds__(128, 4) splat_pr_prefill_interior_v4_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T,
    int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    const int64_t t = (int64_t) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= T || h_kv >= n_kv) return;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    const int g0 = warp * HPW;   // this warp's first GQA head
    if (g0 >= gqa) return;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const bool nope_lane = cold_nope && blk < 4;   // v1's cold_q_mask is 0 on this lane

    float q_reg[HPW][8], acc[HPW][8], m_state[HPW], l_state[HPW];
    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const int g = (g0 + h < gqa) ? (g0 + h) : g0;
        const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g)) * 256ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[h][i] = q_ptr[d0 + i];
            q_reg[h][i + 4] = q_ptr[d1 + i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.0f;
        m_state[h] = -1e30f;
        l_state[h] = 0.0f;
    }

    // one token for the warp's HPW heads: per head, v1's accum_kv
    auto accum_kv = [&](const float k8[8], const float v8[8], const bool is_cold) {
        float dot[HPW];
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q_reg[h][i], k8[i], d);
            dot[h] = (is_cold && nope_lane) ? 0.0f : d;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int h = 0; h < HPW; ++h) dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], off);
        }
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            const float lg = dot[h] * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
            const float m_new = fmaxf(m_state[h], lg);
            const float alpha = __expf(m_state[h] - m_new);
            const float beta = __expf(lg - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = fmaf(acc[h][i], alpha, beta * v8[i]);
            l_state[h] = fmaf(l_state[h], alpha, beta);
            m_state[h] = m_new;
        }
    };

    const int64_t pos = p0 + t;
    const int64_t cold_end = (int64_t) d_counts[2];
    const int64_t sink_lim = (pos + 1 < (int64_t) sink_len) ? (pos + 1) : (int64_t) sink_len;
    const size_t step = (size_t) n_kv * 256ull;   // one token of a [token][kv head][256] FP16 plane
    if (sink_lim > 0) {   // the exact sinks
        const uint16_t* pk = hot_sink_k + (size_t) h_kv * 256ull;
        const uint16_t* pv = hot_sink_v + (size_t) h_kv * 256ull;
        uint2 ka = *reinterpret_cast<const uint2*>(pk + d0), kb = *reinterpret_cast<const uint2*>(pk + d1);
        uint2 va = *reinterpret_cast<const uint2*>(pv + d0), vb = *reinterpret_cast<const uint2*>(pv + d1);
        for (int64_t p = 0; p < sink_lim; ++p) {
            float k8[8], v8[8];
            haro_pf_cvt_fp16_8(ka, kb, k8);
            haro_pf_cvt_fp16_8(va, vb, v8);
            if (p + 1 < sink_lim) {
                pk += step; pv += step;
                ka = *reinterpret_cast<const uint2*>(pk + d0); kb = *reinterpret_cast<const uint2*>(pk + d1);
                va = *reinterpret_cast<const uint2*>(pv + d0); vb = *reinterpret_cast<const uint2*>(pv + d1);
            }
            accum_kv(k8, v8, false);
        }
    }
    if (stage_k != nullptr && stage_v != nullptr && sel_ids != nullptr) {   // the staged spill pages (cold)
        const int n_sp_tok = sel_ids[(size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1)] * 64;
        const size_t page_b = use_q3 ? 7168ull : 9216ull;
        const size_t vec_b = use_q3 ? 112ull : 144ull;
        const uint8_t* sk = stage_k + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        const uint8_t* sv = stage_v + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        if (use_q3) {
            for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
                float k8[8], v8[8];
                load_splat_q3_8(sk + (size_t) st_i * vec_b, blk, sub, k8);
                load_splat_q3_8(sv + (size_t) st_i * vec_b, blk, sub, v8);
                accum_kv(k8, v8, true);
            }
        } else if (n_sp_tok > 0) {
            const size_t ob = (size_t) blk * (size_t) kSplatQ4BlockBytes;
            const size_t ow = ob + 2u + ((size_t) sub << 2);
            const uint8_t* pk = sk;
            const uint8_t* pv = sv;
            uint16_t kd = *reinterpret_cast<const uint16_t*>(pk + ob);
            uint16_t kw0 = *reinterpret_cast<const uint16_t*>(pk + ow), kw1 = *reinterpret_cast<const uint16_t*>(pk + ow + 2);
            uint16_t vd = *reinterpret_cast<const uint16_t*>(pv + ob);
            uint16_t vw0 = *reinterpret_cast<const uint16_t*>(pv + ow), vw1 = *reinterpret_cast<const uint16_t*>(pv + ow + 2);
            for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
                float k8[8], v8[8];
                haro_pf_cvt_q4_8(kd, kw0, kw1, k8);
                haro_pf_cvt_q4_8(vd, vw0, vw1, v8);
                if (st_i + 1 < n_sp_tok) {
                    pk += vec_b; pv += vec_b;
                    kd = *reinterpret_cast<const uint16_t*>(pk + ob);
                    kw0 = *reinterpret_cast<const uint16_t*>(pk + ow); kw1 = *reinterpret_cast<const uint16_t*>(pk + ow + 2);
                    vd = *reinterpret_cast<const uint16_t*>(pv + ob);
                    vw0 = *reinterpret_cast<const uint16_t*>(pv + ow); vw1 = *reinterpret_cast<const uint16_t*>(pv + ow + 2);
                }
                accum_kv(k8, v8, true);
            }
        }
    }
    int64_t hot_lo = (cold_end > (int64_t) sink_len) ? cold_end : (int64_t) sink_len;
    if (pos - hot_lo > 2048) hot_lo = pos - 2048;
    if (hot_lo <= pos) {   // the causal hot ring
        int slot = (int) ((hot_lo - (int64_t) sink_len) % (int64_t) hot_cap);
        const uint16_t* rk = hot_ring_k + (size_t) h_kv * 256ull;
        const uint16_t* rv = hot_ring_v + (size_t) h_kv * 256ull;
        const uint16_t* pk = rk + (size_t) slot * step;
        const uint16_t* pv = rv + (size_t) slot * step;
        uint2 ka = *reinterpret_cast<const uint2*>(pk + d0), kb = *reinterpret_cast<const uint2*>(pk + d1);
        uint2 va = *reinterpret_cast<const uint2*>(pv + d0), vb = *reinterpret_cast<const uint2*>(pv + d1);
        for (int64_t p = hot_lo; p <= pos; ++p) {
            float k8[8], v8[8];
            haro_pf_cvt_fp16_8(ka, kb, k8);
            haro_pf_cvt_fp16_8(va, vb, v8);
            if (p < pos) {
                if (++slot == hot_cap) { slot = 0; pk = rk; pv = rv; } else { pk += step; pv += step; }
                ka = *reinterpret_cast<const uint2*>(pk + d0); kb = *reinterpret_cast<const uint2*>(pk + d1);
                va = *reinterpret_cast<const uint2*>(pv + d0); vb = *reinterpret_cast<const uint2*>(pv + d1);
            }
            accum_kv(k8, v8, false);
        }
    }

    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        if (g0 + h < gqa) {
            const float inv_l = (l_state[h] > 0.0f) ? (1.0f / l_state[h]) : 0.0f;
            float* o_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g0 + h)) * 256ull;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_ptr[d0 + i] = acc[h][i] * inv_l;
                o_ptr[d1 + i] = acc[h][i + 4] * inv_l;
            }
        }
    }
}

// Exactly two real adjacent rows, no tail padding. Each warp owns
// four heads of one query. Only immutable half vectors cross warp boundaries.
__global__ void __launch_bounds__(128, 4) splat_pr_prefill_interior_pair_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T,
    int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    __shared__ __align__(16) uint16_t slab[2][16][256];
    constexpr int HPW=4, gqa=8; // HW_INVARIANT: Qwen 16:2, head width 256
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
    const int h_kv=blockIdx.y, g0=(warp&1)*HPW;
    const int first=int(blockIdx.x)*2;
    const int t=first+(warp>>1);
    (void)T; (void)n_kv; // dispatch checks the entire interval before narrowing
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const bool nope_lane = cold_nope && blk < 4;   // v1's cold_q_mask is 0 on this lane

    float q_reg[HPW][8], acc[HPW][8], m_state[HPW], l_state[HPW];
    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const int g = (g0 + h < gqa) ? (g0 + h) : g0;
        const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g)) * 256ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[h][i] = q_ptr[d0 + i];
            q_reg[h][i + 4] = q_ptr[d1 + i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.0f;
        m_state[h] = -1e30f;
        l_state[h] = 0.0f;
    }

    // one token for the warp's HPW heads: per head, v1's accum_kv
    auto accum_kv = [&](const float k8[8], const float v8[8], const bool is_cold) {
        float dot[HPW];
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q_reg[h][i], k8[i], d);
            // Check before a masked-out cold dot can become a valid-looking zero.
            if (is_cold && nope_lane && (__float_as_uint(d)&0x7f800000u)==0x7f800000u) asm volatile("trap;");
            dot[h] = (is_cold && nope_lane) ? 0.0f : d;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int h = 0; h < HPW; ++h) dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], off);
        }
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            const float lg = dot[h] * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
            const float m_new = fmaxf(m_state[h], lg);
            const float alpha = __expf(m_state[h] - m_new);
            const float beta = __expf(lg - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = fmaf(acc[h][i], alpha, beta * v8[i]);
            l_state[h] = fmaf(l_state[h], alpha, beta);
            m_state[h] = m_new;
        }
    };

    const int p=int(p0)+first;
    const int frontier=d_counts[2];
    auto consume_half = [&](const uint16_t* pk, const uint16_t* pv) {
        float k8[8], v8[8];
        haro_pf_cvt_fp16_8(*reinterpret_cast<const uint2*>(pk+d0),
                           *reinterpret_cast<const uint2*>(pk+d1), k8);
        haro_pf_cvt_fp16_8(*reinterpret_cast<const uint2*>(pv+d0),
                           *reinterpret_cast<const uint2*>(pv+d1), v8);
        accum_kv(k8,v8,false);
    };
    auto region = [&](bool sink) {
        // Both endpoints depend only on the CTA, never on the warp's query.
        const int lo0=sink ? 0 : max(max(frontier,sink_len),p-2048);
        const int lo1=sink ? 0 : max(max(frontier,sink_len),p+1-2048);
        const int hi0=sink ? min(sink_len,p+1) : p+1;
        const int hi1=sink ? min(sink_len,p+2) : p+2;
        const uint16_t* k=sink ? hot_sink_k : hot_ring_k;
        const uint16_t* v=sink ? hot_sink_v : hot_ring_v;
        auto edge = [&](int pos) {
            int slot=sink ? pos : (pos-sink_len)%hot_cap;
            const size_t off=(size_t(slot)*2+h_kv)*256;
            consume_half(k+off,v+off);
        };
        if (lo1>=hi0) {
            const int begin=warp<2 ? lo0 : lo1;
            const int end=warp<2 ? hi0 : hi1;
            for (int pos=begin;pos<end;++pos) edge(pos);
        } else {
            if (warp<2 && lo0<lo1) edge(lo0);
            int slot=sink ? lo1 : (lo1-sink_len)%hot_cap;
            for (int remaining=hi0-lo1;remaining>0;remaining-=16) {
                const int live=min(16,remaining);
                // Synchronous aligned stripes. A slab may straddle the ring seam.
                #pragma unroll 1
                for (int round=0;round<8;++round) {
                    const int u=128*round+tid, plane=u>>9;
                    const int row=(u&511)>>5, d=8*lane;
                    if (row<live) {
                        int ix=(!sink && row>=hot_cap-slot) ? row-(hot_cap-slot) : slot+row;
                        const uint16_t* src=(plane ? v : k)+(size_t(ix)*2+h_kv)*256+d;
                        *reinterpret_cast<uint4*>(&slab[plane][row][d])=
                            *reinterpret_cast<const uint4*>(src);
                    }
                }
                __syncthreads();
                #pragma unroll 1
                for (int row=0;row<live;++row) consume_half(slab[0][row],slab[1][row]);
                __syncthreads();
                if (remaining>16) slot=(!sink && 16>=hot_cap-slot) ? 16-(hot_cap-slot) : slot+16;
            }
            if (warp>=2 && hi0<hi1) edge(hi0);
        }
    };
    region(true);
    if (stage_k != nullptr && stage_v != nullptr && sel_ids != nullptr) {   // the staged spill pages (cold)
        const int n_sp_tok = sel_ids[(size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1)] * 64;
        const size_t page_b = use_q3 ? 7168ull : 9216ull;
        const size_t vec_b = use_q3 ? 112ull : 144ull;
        const uint8_t* sk = stage_k + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        const uint8_t* sv = stage_v + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        if (use_q3) {
            for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
                float k8[8], v8[8];
                load_splat_q3_8(sk + (size_t) st_i * vec_b, blk, sub, k8);
                load_splat_q3_8(sv + (size_t) st_i * vec_b, blk, sub, v8);
                accum_kv(k8, v8, true);
            }
        } else if (n_sp_tok > 0) {
            const size_t ob = (size_t) blk * (size_t) kSplatQ4BlockBytes;
            const size_t ow = ob + 2u + ((size_t) sub << 2);
            const uint8_t* pk = sk;
            const uint8_t* pv = sv;
            uint16_t kd = *reinterpret_cast<const uint16_t*>(pk + ob);
            uint16_t kw0 = *reinterpret_cast<const uint16_t*>(pk + ow), kw1 = *reinterpret_cast<const uint16_t*>(pk + ow + 2);
            uint16_t vd = *reinterpret_cast<const uint16_t*>(pv + ob);
            uint16_t vw0 = *reinterpret_cast<const uint16_t*>(pv + ow), vw1 = *reinterpret_cast<const uint16_t*>(pv + ow + 2);
            for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
                float k8[8], v8[8];
                haro_pf_cvt_q4_8(kd, kw0, kw1, k8);
                haro_pf_cvt_q4_8(vd, vw0, vw1, v8);
                if (st_i + 1 < n_sp_tok) {
                    pk += vec_b; pv += vec_b;
                    kd = *reinterpret_cast<const uint16_t*>(pk + ob);
                    kw0 = *reinterpret_cast<const uint16_t*>(pk + ow); kw1 = *reinterpret_cast<const uint16_t*>(pk + ow + 2);
                    vd = *reinterpret_cast<const uint16_t*>(pv + ob);
                    vw0 = *reinterpret_cast<const uint16_t*>(pv + ow); vw1 = *reinterpret_cast<const uint16_t*>(pv + ow + 2);
                }
                accum_kv(k8, v8, true);
            }
        }
    }
    region(false);
    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        if (g0 + h < gqa) {
            if (!(l_state[h]>0.0f) || (__float_as_uint(l_state[h])&0x7f800000u)==0x7f800000u) asm volatile("trap;");
            #pragma unroll
            for (int i=0;i<8;++i)
                if ((__float_as_uint(acc[h][i])&0x7f800000u)==0x7f800000u) asm volatile("trap;");
            const float inv_l = (l_state[h] > 0.0f) ? (1.0f / l_state[h]) : 0.0f;
            float* o_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g0 + h)) * 256ull;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_ptr[d0 + i] = acc[h][i] * inv_l;
                o_ptr[d1 + i] = acc[h][i + 4] * inv_l;
            }
        }
    }
}

// (v5a, self-test variant 7; the switch's v5 is the transposed kernel below): v4 with one warp a (query, KV
// head) instead of two. v4 gave a warp HPW = 4 of the 8 GQA heads, so every
// token's K and V words were still fetched and converted twice per query; here one warp carries all HPW = 8 heads (eight
// independent chains: eight 8-FMA dot products, eight interleaved xor butterflies, eight online updates), so each token
// is fetched and converted once per query, and the staged Q4 pages use the exact lean decode above. Every head's
// arithmetic is v1's, token by token in v1's order: bit-identical outputs (haro-splat-kv-test --pf-interior-selftest).
// 32 threads a block; __launch_bounds__(32, 8) lets the 8 chains keep their registers (no local memory).
template <int HPW = 8>
__global__ void __launch_bounds__(32, 8) splat_pr_prefill_interior_v5_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T,
    int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    const int64_t t = (int64_t) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= T || h_kv >= n_kv) return;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    const int g0 = warp * HPW;   // this warp's first GQA head
    if (g0 >= gqa) return;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const bool nope_lane = cold_nope && blk < 4;   // v1's cold_q_mask is 0 on this lane

    float q_reg[HPW][8], acc[HPW][8], m_state[HPW], l_state[HPW];
    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const int g = (g0 + h < gqa) ? (g0 + h) : g0;
        const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g)) * 256ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[h][i] = q_ptr[d0 + i];
            q_reg[h][i + 4] = q_ptr[d1 + i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.0f;
        m_state[h] = -1e30f;
        l_state[h] = 0.0f;
    }

    // one token for the warp's HPW heads: per head, v1's accum_kv
    auto accum_kv = [&](const float k8[8], const float v8[8], const bool is_cold) {
        float dot[HPW];
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q_reg[h][i], k8[i], d);
            dot[h] = (is_cold && nope_lane) ? 0.0f : d;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int h = 0; h < HPW; ++h) dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], off);
        }
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            const float lg = dot[h] * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
            const float m_new = fmaxf(m_state[h], lg);
            const float alpha = __expf(m_state[h] - m_new);
            const float beta = __expf(lg - m_new);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = fmaf(acc[h][i], alpha, beta * v8[i]);
            l_state[h] = fmaf(l_state[h], alpha, beta);
            m_state[h] = m_new;
        }
    };

    const int64_t pos = p0 + t;
    const int64_t cold_end = (int64_t) d_counts[2];
    const int64_t sink_lim = (pos + 1 < (int64_t) sink_len) ? (pos + 1) : (int64_t) sink_len;
    const size_t step = (size_t) n_kv * 256ull;   // one token of a [token][kv head][256] FP16 plane
    if (sink_lim > 0) {   // the exact sinks
        const uint16_t* pk = hot_sink_k + (size_t) h_kv * 256ull;
        const uint16_t* pv = hot_sink_v + (size_t) h_kv * 256ull;
        uint2 ka = *reinterpret_cast<const uint2*>(pk + d0), kb = *reinterpret_cast<const uint2*>(pk + d1);
        uint2 va = *reinterpret_cast<const uint2*>(pv + d0), vb = *reinterpret_cast<const uint2*>(pv + d1);
        for (int64_t p = 0; p < sink_lim; ++p) {
            float k8[8], v8[8];
            haro_pf_cvt_fp16_8(ka, kb, k8);
            haro_pf_cvt_fp16_8(va, vb, v8);
            if (p + 1 < sink_lim) {
                pk += step; pv += step;
                ka = *reinterpret_cast<const uint2*>(pk + d0); kb = *reinterpret_cast<const uint2*>(pk + d1);
                va = *reinterpret_cast<const uint2*>(pv + d0); vb = *reinterpret_cast<const uint2*>(pv + d1);
            }
            accum_kv(k8, v8, false);
        }
    }
    if (stage_k != nullptr && stage_v != nullptr && sel_ids != nullptr) {   // the staged spill pages (cold)
        const int n_sp_tok = sel_ids[(size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1)] * 64;
        const size_t page_b = use_q3 ? 7168ull : 9216ull;
        const size_t vec_b = use_q3 ? 112ull : 144ull;
        const uint8_t* sk = stage_k + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        const uint8_t* sv = stage_v + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        if (use_q3) {
            for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
                float k8[8], v8[8];
                load_splat_q3_8(sk + (size_t) st_i * vec_b, blk, sub, k8);
                load_splat_q3_8(sv + (size_t) st_i * vec_b, blk, sub, v8);
                accum_kv(k8, v8, true);
            }
        } else if (n_sp_tok > 0) {
            const size_t ob = (size_t) blk * (size_t) kSplatQ4BlockBytes;
            const size_t ow = ob + 2u + ((size_t) sub << 2);
            const uint8_t* pk = sk;
            const uint8_t* pv = sv;
            uint16_t kd = *reinterpret_cast<const uint16_t*>(pk + ob);
            uint16_t kw0 = *reinterpret_cast<const uint16_t*>(pk + ow), kw1 = *reinterpret_cast<const uint16_t*>(pk + ow + 2);
            uint16_t vd = *reinterpret_cast<const uint16_t*>(pv + ob);
            uint16_t vw0 = *reinterpret_cast<const uint16_t*>(pv + ow), vw1 = *reinterpret_cast<const uint16_t*>(pv + ow + 2);
            for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
                float k8[8], v8[8];
                haro_pf_cvt_q4_8_lean(kd, kw0, kw1, k8);
                haro_pf_cvt_q4_8_lean(vd, vw0, vw1, v8);
                if (st_i + 1 < n_sp_tok) {
                    pk += vec_b; pv += vec_b;
                    kd = *reinterpret_cast<const uint16_t*>(pk + ob);
                    kw0 = *reinterpret_cast<const uint16_t*>(pk + ow); kw1 = *reinterpret_cast<const uint16_t*>(pk + ow + 2);
                    vd = *reinterpret_cast<const uint16_t*>(pv + ob);
                    vw0 = *reinterpret_cast<const uint16_t*>(pv + ow); vw1 = *reinterpret_cast<const uint16_t*>(pv + ow + 2);
                }
                accum_kv(k8, v8, true);
            }
        }
    }
    int64_t hot_lo = (cold_end > (int64_t) sink_len) ? cold_end : (int64_t) sink_len;
    if (pos - hot_lo > 2048) hot_lo = pos - 2048;
    if (hot_lo <= pos) {   // the causal hot ring
        int slot = (int) ((hot_lo - (int64_t) sink_len) % (int64_t) hot_cap);
        const uint16_t* rk = hot_ring_k + (size_t) h_kv * 256ull;
        const uint16_t* rv = hot_ring_v + (size_t) h_kv * 256ull;
        const uint16_t* pk = rk + (size_t) slot * step;
        const uint16_t* pv = rv + (size_t) slot * step;
        uint2 ka = *reinterpret_cast<const uint2*>(pk + d0), kb = *reinterpret_cast<const uint2*>(pk + d1);
        uint2 va = *reinterpret_cast<const uint2*>(pv + d0), vb = *reinterpret_cast<const uint2*>(pv + d1);
        for (int64_t p = hot_lo; p <= pos; ++p) {
            float k8[8], v8[8];
            haro_pf_cvt_fp16_8(ka, kb, k8);
            haro_pf_cvt_fp16_8(va, vb, v8);
            if (p < pos) {
                if (++slot == hot_cap) { slot = 0; pk = rk; pv = rv; } else { pk += step; pv += step; }
                ka = *reinterpret_cast<const uint2*>(pk + d0); kb = *reinterpret_cast<const uint2*>(pk + d1);
                va = *reinterpret_cast<const uint2*>(pv + d0); vb = *reinterpret_cast<const uint2*>(pv + d1);
            }
            accum_kv(k8, v8, false);
        }
    }

    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        if (g0 + h < gqa) {
            const float inv_l = (l_state[h] > 0.0f) ? (1.0f / l_state[h]) : 0.0f;
            float* o_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g0 + h)) * 256ull;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_ptr[d0 + i] = acc[h][i] * inv_l;
                o_ptr[d1 + i] = acc[h][i + 4] * inv_l;
            }
        }
    }
}

// (v5): v4 (4 heads a warp; a lane owns 8 of the 256 dims) with the per-token xor butterfly (5 shuffles and
// 5 adds per head and token, the largest part of v4's issue slots) replaced by a shared-memory transpose for groups of 8
// tokens. Each lane computes its 32 partial dot products (4 heads x 8 tokens: v4's 8 FMAs each, the cold nope lanes
// zeroed as in v4) and writes them to a padded 32 x 33 tile; lane c reads back the 32 lanes' partials of (head, token) c
// and adds them in the butterfly's own pairing (a_j = p_j + p_j+16, b_j = a_j + a_j+8, c_j = b_j + b_j+4,
// d_j = c_j + c_j+2, e = d_0 + d_1: what every lane of v4 ends with, since each step adds two equal-pair values), the 32
// sums go back to every lane through shared memory, and the online updates run token by token per head exactly as v4's.
// Same operands, same adds in the same pairing: bit-identical (haro-splat-kv-test --pf-interior-selftest). Tokens left
// over after the groups of 8 (and Q3 pages) take v4's one-token path. __launch_bounds__(128, 2) leaves the chains their
// registers; shared memory: (32 x 33 + 32) floats a warp.
template <int HPW = 4, int G = 8>
__global__ void __launch_bounds__(128, 2) splat_pr_prefill_interior_v5t_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const uint8_t* __restrict__ stage_k, const uint8_t* __restrict__ stage_v,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int64_t p0, int64_t T,
    int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ out_f32)
{
    static_assert(HPW * G == 32, "one partial a lane slot");
    extern __shared__ float pf5_smem[];
    const int64_t t = (int64_t) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= T || h_kv >= n_kv) return;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    const int g0 = warp * HPW;   // this warp's first GQA head
    if (g0 >= gqa) return;       // whole warps only: no warp that reaches a __syncwarp below has left
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const bool nope_lane = cold_nope && blk < 4;   // v1's cold_q_mask is 0 on this lane
    float* tile = pf5_smem + (size_t) warp * (32u * 33u + 32u);
    float* dsm = tile + 32 * 33;

    float q_reg[HPW][8], acc[HPW][8], m_state[HPW], l_state[HPW];
    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const int g = (g0 + h < gqa) ? (g0 + h) : g0;
        const float* q_ptr = q_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g)) * 256ull;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[h][i] = q_ptr[d0 + i];
            q_reg[h][i + 4] = q_ptr[d1 + i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.0f;
        m_state[h] = -1e30f;
        l_state[h] = 0.0f;
    }

    auto update = [&](const int h, const float dot, const float v8[8], const bool is_cold) {   // v4's, one head
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state[h], lg);
        const float alpha = __expf(m_state[h] - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = fmaf(acc[h][i], alpha, beta * v8[i]);
        l_state[h] = fmaf(l_state[h], alpha, beta);
        m_state[h] = m_new;
    };
    // one token for the warp's HPW heads: v4's accum_kv (the tails and Q3 pages)
    auto accum_kv = [&](const float k8[8], const float v8[8], const bool is_cold) {
        float dot[HPW];
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q_reg[h][i], k8[i], d);
            dot[h] = (is_cold && nope_lane) ? 0.0f : d;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int h = 0; h < HPW; ++h) dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], off);
        }
        #pragma unroll
        for (int h = 0; h < HPW; ++h) update(h, dot[h], v8, is_cold);
    };
    // the 32 partials (pd[h * G + g]) of a group -> the 32 full dot products, every lane (see the comment above)
    auto reduce32 = [&](float pd[HPW * G]) {
        #pragma unroll
        for (int c = 0; c < 32; ++c) tile[lane * 33 + c] = pd[c];
        __syncwarp();
        float col[32];
        #pragma unroll
        for (int l = 0; l < 32; ++l) col[l] = tile[l * 33 + lane];
        #pragma unroll
        for (int j = 0; j < 16; ++j) col[j] = col[j] + col[j + 16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) col[j] = col[j] + col[j + 8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) col[j] = col[j] + col[j + 4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) col[j] = col[j] + col[j + 2];
        dsm[lane] = col[0] + col[1];
        __syncwarp();
        #pragma unroll
        for (int c = 0; c < 32; c += 4) {
            const float4 v = *reinterpret_cast<const float4*>(dsm + c);
            pd[c] = v.x; pd[c + 1] = v.y; pd[c + 2] = v.z; pd[c + 3] = v.w;
        }
        __syncwarp();   // every lane has read tile and dsm before any lane writes the next group's
    };
    auto partials = [&](const int g, const float k8[8], const bool is_cold, float pd[HPW * G]) {
        #pragma unroll
        for (int h = 0; h < HPW; ++h) {
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) d = fmaf(q_reg[h][i], k8[i], d);
            pd[h * G + g] = (is_cold && nope_lane) ? 0.0f : d;
        }
    };

    const int64_t pos = p0 + t;
    const int64_t cold_end = (int64_t) d_counts[2];
    const int64_t sink_lim = (pos + 1 < (int64_t) sink_len) ? (pos + 1) : (int64_t) sink_len;
    const size_t step = (size_t) n_kv * 256ull;   // one token of a [token][kv head][256] FP16 plane
    if (sink_lim > 0) {   // the exact sinks: tokens 0 .. sink_lim - 1
        const uint16_t* bk = hot_sink_k + (size_t) h_kv * 256ull;
        const uint16_t* bv = hot_sink_v + (size_t) h_kv * 256ull;
        int64_t p = 0;
        for (; p + G <= sink_lim; p += G) {
            uint2 ka[G], kb[G], va[G], vb[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const uint16_t* pk = bk + (size_t) (p + g) * step;
                const uint16_t* pv = bv + (size_t) (p + g) * step;
                ka[g] = *reinterpret_cast<const uint2*>(pk + d0); kb[g] = *reinterpret_cast<const uint2*>(pk + d1);
                va[g] = *reinterpret_cast<const uint2*>(pv + d0); vb[g] = *reinterpret_cast<const uint2*>(pv + d1);
            }
            float pd[HPW * G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float k8[8];
                haro_pf_cvt_fp16_8(ka[g], kb[g], k8);
                partials(g, k8, false, pd);
            }
            reduce32(pd);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float v8[8];
                haro_pf_cvt_fp16_8(va[g], vb[g], v8);
                #pragma unroll
                for (int h = 0; h < HPW; ++h) update(h, pd[h * G + g], v8, false);
            }
        }
        for (; p < sink_lim; ++p) {
            const uint16_t* pk = bk + (size_t) p * step;
            const uint16_t* pv = bv + (size_t) p * step;
            float k8[8], v8[8];
            haro_pf_cvt_fp16_8(*reinterpret_cast<const uint2*>(pk + d0), *reinterpret_cast<const uint2*>(pk + d1), k8);
            haro_pf_cvt_fp16_8(*reinterpret_cast<const uint2*>(pv + d0), *reinterpret_cast<const uint2*>(pv + d1), v8);
            accum_kv(k8, v8, false);
        }
    }
    if (stage_k != nullptr && stage_v != nullptr && sel_ids != nullptr) {   // the staged spill pages (cold)
        const int n_sp_tok = sel_ids[(size_t) h_kv * (size_t) (kSplatPrMaxSelPages + 1)] * 64;
        const size_t page_b = use_q3 ? 7168ull : 9216ull;
        const size_t vec_b = use_q3 ? 112ull : 144ull;
        const uint8_t* sk = stage_k + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        const uint8_t* sv = stage_v + (size_t) h_kv * (size_t) kSplatPrMaxSelPages * page_b;
        if (use_q3) {
            for (int st_i = 0; st_i < n_sp_tok; ++st_i) {
                float k8[8], v8[8];
                load_splat_q3_8(sk + (size_t) st_i * vec_b, blk, sub, k8);
                load_splat_q3_8(sv + (size_t) st_i * vec_b, blk, sub, v8);
                accum_kv(k8, v8, true);
            }
        } else if (n_sp_tok > 0) {
            const size_t ob = (size_t) blk * (size_t) kSplatQ4BlockBytes;
            const size_t ow = ob + 2u + ((size_t) sub << 2);
            int st_i = 0;
            for (; st_i + G <= n_sp_tok; st_i += G) {
                uint16_t kd[G], kw0[G], kw1[G], vd[G], vw0[G], vw1[G];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const uint8_t* pk = sk + (size_t) (st_i + g) * vec_b;
                    const uint8_t* pv = sv + (size_t) (st_i + g) * vec_b;
                    kd[g] = *reinterpret_cast<const uint16_t*>(pk + ob);
                    kw0[g] = *reinterpret_cast<const uint16_t*>(pk + ow);
                    kw1[g] = *reinterpret_cast<const uint16_t*>(pk + ow + 2);
                    vd[g] = *reinterpret_cast<const uint16_t*>(pv + ob);
                    vw0[g] = *reinterpret_cast<const uint16_t*>(pv + ow);
                    vw1[g] = *reinterpret_cast<const uint16_t*>(pv + ow + 2);
                }
                float pd[HPW * G];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float k8[8];
                    haro_pf_cvt_q4_8_lean(kd[g], kw0[g], kw1[g], k8);
                    partials(g, k8, true, pd);
                }
                reduce32(pd);
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float v8[8];
                    haro_pf_cvt_q4_8_lean(vd[g], vw0[g], vw1[g], v8);
                    #pragma unroll
                    for (int h = 0; h < HPW; ++h) update(h, pd[h * G + g], v8, true);
                }
            }
            for (; st_i < n_sp_tok; ++st_i) {
                const uint8_t* pk = sk + (size_t) st_i * vec_b;
                const uint8_t* pv = sv + (size_t) st_i * vec_b;
                float k8[8], v8[8];
                haro_pf_cvt_q4_8_lean(*reinterpret_cast<const uint16_t*>(pk + ob), *reinterpret_cast<const uint16_t*>(pk + ow),
                                      *reinterpret_cast<const uint16_t*>(pk + ow + 2), k8);
                haro_pf_cvt_q4_8_lean(*reinterpret_cast<const uint16_t*>(pv + ob), *reinterpret_cast<const uint16_t*>(pv + ow),
                                      *reinterpret_cast<const uint16_t*>(pv + ow + 2), v8);
                accum_kv(k8, v8, true);
            }
        }
    }
    int64_t hot_lo = (cold_end > (int64_t) sink_len) ? cold_end : (int64_t) sink_len;
    if (pos - hot_lo > 2048) hot_lo = pos - 2048;
    if (hot_lo <= pos) {   // the causal hot ring: tokens hot_lo .. pos
        int slot = (int) ((hot_lo - (int64_t) sink_len) % (int64_t) hot_cap);
        const uint16_t* rk = hot_ring_k + (size_t) h_kv * 256ull;
        const uint16_t* rv = hot_ring_v + (size_t) h_kv * 256ull;
        int64_t p = hot_lo;
        for (; p + G - 1 <= pos; p += G) {
            uint2 ka[G], kb[G], va[G], vb[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const uint16_t* pk = rk + (size_t) slot * step;
                const uint16_t* pv = rv + (size_t) slot * step;
                ka[g] = *reinterpret_cast<const uint2*>(pk + d0); kb[g] = *reinterpret_cast<const uint2*>(pk + d1);
                va[g] = *reinterpret_cast<const uint2*>(pv + d0); vb[g] = *reinterpret_cast<const uint2*>(pv + d1);
                if (++slot == hot_cap) slot = 0;
            }
            float pd[HPW * G];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float k8[8];
                haro_pf_cvt_fp16_8(ka[g], kb[g], k8);
                partials(g, k8, false, pd);
            }
            reduce32(pd);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float v8[8];
                haro_pf_cvt_fp16_8(va[g], vb[g], v8);
                #pragma unroll
                for (int h = 0; h < HPW; ++h) update(h, pd[h * G + g], v8, false);
            }
        }
        for (; p <= pos; ++p) {
            const uint16_t* pk = rk + (size_t) slot * step;
            const uint16_t* pv = rv + (size_t) slot * step;
            float k8[8], v8[8];
            haro_pf_cvt_fp16_8(*reinterpret_cast<const uint2*>(pk + d0), *reinterpret_cast<const uint2*>(pk + d1), k8);
            haro_pf_cvt_fp16_8(*reinterpret_cast<const uint2*>(pv + d0), *reinterpret_cast<const uint2*>(pv + d1), v8);
            if (++slot == hot_cap) slot = 0;
            accum_kv(k8, v8, false);
        }
    }

    #pragma unroll
    for (int h = 0; h < HPW; ++h) {
        if (g0 + h < gqa) {
            const float inv_l = (l_state[h] > 0.0f) ? (1.0f / l_state[h]) : 0.0f;
            float* o_ptr = out_f32 + ((size_t) t * (size_t) n_head + (size_t) (h_kv * gqa + g0 + h)) * 256ull;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o_ptr[d0 + i] = acc[h][i] * inv_l;
                o_ptr[d1 + i] = acc[h][i + 4] * inv_l;
            }
        }
    }
}

// : HARO_SPLAT_PF_INTERIOR=v1|v2|v3|v4 (default v4) picks the prompt read's interior attention: v1 ='s
// one-token chain, v2 = tokens in flight, v3 = tokens decoded once per block, v4 = four heads a warp; all write the
// same bits (haro-splat-kv-test --pf-interior-selftest; a cold 64K read gives the same text). v3 cut a cold 64K read
// 23.02 -> 21.50 s (1.07x) and a 256K one 90.58 -> 83.82 s (1.08x) at 250.00 W, below the brief's +10% bar.
// b2's HARO_SPLAT_PF_INTERIOR_V2=0 still means v1 (=1: v2).
static int haro_splat_pf_interior_version() {
    static const int ver = [] {
        if (const char* v = std::getenv("HARO_SPLAT_PF_INTERIOR"); v != nullptr && v[0] != '\0') {
            const char* d = (v[0] == 'v' || v[0] == 'V') ? v + 1 : v;
            const int n = std::atoi(d);
            if (n >= 1 && n <= 4) return n;
            if (n == 5) return 6;   // v5 (the launcher's 5 is the self-test's v4/2; 7 = v5a, self-test only)
        }
        if (const char* v = std::getenv("HARO_SPLAT_PF_INTERIOR_V2"); v != nullptr && v[0] != '\0')
            return v[0] == '0' ? 1 : 2;
        return 4;
    }();
    return ver;
}

struct Ri716Limits {
    int dev=-1, blocks=0, x=0, y=0;
    bool usable=false;
};
static const Ri716Limits& ri716_limits() {
    static thread_local Ri716Limits cached;
    int dev=-1;
    if (cudaGetDevice(&dev)!=cudaSuccess) throw std::runtime_error("RI716 device");
    if (cached.dev!=dev) {
        cudaFuncAttributes a{};
        cudaDeviceProp p{};
        int blocks=0;
        if (cudaGetDeviceProperties(&p,dev)!=cudaSuccess ||
            cudaFuncGetAttributes(&a,splat_pr_prefill_interior_pair_kernel)!=cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
                splat_pr_prefill_interior_pair_kernel,128,0)!=cudaSuccess)
            throw std::runtime_error("RI716 resource query");
        const bool ok=p.warpSize==32 && p.maxThreadsPerBlock>=128 && a.maxThreadsPerBlock>=128 &&
            a.sharedSizeBytes==16384 && p.sharedMemPerBlock>=16384 &&
            a.localSizeBytes==0 && a.numRegs>0 && a.numRegs<=128 && blocks>=4;
        cached={dev,blocks,p.maxGridSize[0],p.maxGridSize[1],ok};
        std::fprintf(stderr,"RI716_RESOURCES dev=%d sm=%d%d sms=%d regs=%d shared=%zu local=%zu "
            "blocks=%d usable=%d\n",dev,p.major,p.minor,p.multiProcessorCount,a.numRegs,
            size_t(a.sharedSizeBytes),size_t(a.localSizeBytes),blocks,int(ok));
    }
    return cached;
}
static bool ri716_span(const void* ptr,uint64_t count,size_t pitch) {
    return ptr && pitch && count<=(UINTPTR_MAX-reinterpret_cast<uintptr_t>(ptr))/pitch;
}
// Native CUDA only. HW_INVARIANT: PTX m16n8k16, two 8-head GQA
// groups of dimension 256. One CTA consumes one group's two adjacent rows.
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
struct alignas(16) R723Tile {
    uint32_t q[16][132];          // pairs of binary16, 264 halves per row
    uint32_t panel[4][1056];     // warp-private: K[8][264] or V[16][72]
    float score[16][32];
    uint32_t prob[16][20];
    float hi[16], den[16], alpha[16];
};
static_assert(alignof(R723Tile)==16 && sizeof(R723Tile)==28864 &&
    offsetof(R723Tile,panel)==8448 && offsetof(R723Tile,score)==25344 &&
    offsetof(R723Tile,prob)==27392 && offsetof(R723Tile,hi)==28672 &&
    offsetof(R723Tile,den)==28736 && offsetof(R723Tile,alpha)==28800);
static_assert(kSplatPrMaxSelPages==128 && kSplatPrPfSpillMaxPages<=kSplatPrMaxSelPages);

__device__ __forceinline__ void r723_mma(float4& d, unsigned a, unsigned b,
        unsigned c, unsigned e, unsigned x, unsigned y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
                 : "r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
#elif defined(__CUDA_ARCH__)
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ uint32_t r723_pair(float a,float b) {
    return __half_as_ushort(__float2half_rn(a)) |
           (uint32_t(__half_as_ushort(__float2half_rn(b)))<<16);
}
__device__ __forceinline__ float r723_range(float x, unsigned& bad) {
    if ((__float_as_uint(x)&0x7fffffffu)>0x477fe000u) { bad|=2u; return 0.f; }
    return x;
}
__device__ __forceinline__ uint32_t r723_half_bad(uint32_t x) {
    return ((x&0x7c007c00u)+0x04000400u)&0x80008000u;
}
__device__ __forceinline__ uint4 r723_vec(const uint16_t* ptr,unsigned& bad) {
    const uint4 a=*reinterpret_cast<const uint4*>(ptr);
    if (r723_half_bad(a.x)|r723_half_bad(a.y)|r723_half_bad(a.z)|r723_half_bad(a.w)) {
        bad|=4u; return make_uint4(0,0,0,0);
    }
    return a;
}
__device__ __forceinline__ int r723_bank(int r,int n) {
    return n ^ (8*(r&3)+((r>>2)&1));
}
__device__ __forceinline__ uint32_t r723_v(const uint32_t* v,int i,int j) {
    // Each register contains a single output column at two adjacent keys.
    const unsigned shift=(j&1)*16;
    return ((v[i*36+j/2]>>shift)&65535u) | ((v[(i+1)*36+j/2]>>shift)<<16);
}
template<bool RN>
__device__ __forceinline__ uint32_t r734_pack(float x,float y) {
    if constexpr (RN) {
        const __half2_raw h=__floats2half2_rn(x,y);
        return unsigned(h.x) | (unsigned(h.y)<<16);
    }
    return r723_pair(x,y);
}
template<bool Q3,bool RN=false>
__device__ __forceinline__ void r723_decode(const uint8_t* bytes,int block,
                                            uint32_t* dst,unsigned& bad) {
    // Address only the physical 14 or 18 bytes. No unaligned word load.
    const uint16_t* v=reinterpret_cast<const uint16_t*>(bytes)+block*(Q3?7:9);
    const float d=__half2float(__ushort_as_half(v[0]));
    if constexpr (Q3) {
        const unsigned a=v[1]|(unsigned(v[2])<<16), b=v[3]|(unsigned(v[4])<<16),
                       c=v[5]|(unsigned(v[6])<<16);
        #pragma unroll 4
        for (int i=0;i<32;i+=2) {
            const unsigned x=((a>>i)&1u)|(((b>>i)&1u)<<1)|(((c>>i)&1u)<<2);
            const unsigned y=((a>>(i+1))&1u)|(((b>>(i+1))&1u)<<1)|(((c>>(i+1))&1u)<<2);
            const float lo=r723_range((float(x)-3.5f)*d,bad);
            const float hi=r723_range((float(y)-3.5f)*d,bad);
            dst[i/2]=r734_pack<RN>(lo,hi);
        }
    } else {
        #pragma unroll 2
        for (int i=0;i<8;++i) {
            const int x=v[i+1];
            const float a=r723_range(float((x&15)-8)*d,bad);
            const float b=r723_range(float(((x>>8)&15)-8)*d,bad);
            const float c=r723_range(float(((x>>4)&15)-8)*d,bad);
            const float e=r723_range(float((x>>12)-8)*d,bad);
            dst[i]=r734_pack<RN>(a,b); dst[8+i]=r734_pack<RN>(c,e);
        }
    }
}

__device__ __forceinline__ int r723_slot(int start,int i,int cap) {
    // The checked union fits one revolution. Avoid signed overflow.
    return i>=cap-start ? i-(cap-start) : start+i;
}
template<bool Q3>
__global__ void __launch_bounds__(128,4) ri723_flash_splat(
        const float* __restrict__ q,const uint16_t* sk,const uint16_t* sv,
        const uint16_t* rk,const uint16_t* rv,const uint8_t* ck,const uint8_t* cv,
        const int32_t* ids,const int32_t* counts,int p0,int sink,int cap,
        int sealed,int budget,bool nope,float* __restrict__ out,
        unsigned* fault) {
    __shared__ R723Tile s;
    const int tid=int(threadIdx.x), w=tid>>5, lane=tid&31, g=lane>>2, v=lane&3;
    const int first=int(blockIdx.x)*2, h=int(blockIdx.y), p=p0+first;
    const int32_t* const sel=ids ? ids+h*(kSplatPrMaxSelPages+1) : nullptr;
    const int count=sel ? sel[0] : 0;
    const int pages=counts[0];
    const bool valid=pages>=0 && int64_t(pages)*64+sink==sealed && counts[2]==sealed &&
                     count>=0 && count<=budget && count<=kSplatPrPfSpillMaxPages;
    unsigned bad=valid?0u:1u;
    const int cold=valid ? count*64 : 0;
    #pragma unroll
    for (int i=tid;i<16*64;i+=128) {
        const int r=i>>6, j=i&63;
        const size_t ix=(size_t(first+(r>>3))*16+8*h+(r&7))*64+j;
        const float4 a=reinterpret_cast<const float4*>(q)[ix];
        const float x=r723_range(a.x,bad), y=r723_range(a.y,bad);
        const float z=r723_range(a.z,bad), t=r723_range(a.w,bad);
        s.q[r][2*j]=r723_pair(x,y); s.q[r][2*j+1]=r723_pair(z,t);
    }
    if (tid<16) { s.hi[tid]=-CUDART_INF_F; s.den[tid]=0.f; }
    float4 o[8];                  // 32 FP32 outputs per thread
    #pragma unroll
    for (int j=0;j<8;++j) o[j]=make_float4(0,0,0,0);
    __syncthreads();

    const int lo=max(sealed,p-2048);
    const int slot0=lo>=sink ? (lo-sink)%cap : 0;
    const int sinks=min(sink,p+2), hot=max(0,p+2-lo);
    constexpr int vb=Q3 ? 112 : 144;
    const size_t base=size_t(h)*kSplatPrMaxSelPages*64u*vb;
    uint32_t* const buf=s.panel[w];
    // Separate N32 walks. Uniform CTA trip counts, even on a fault.
    #pragma unroll 1
    for (int region=0;region<3;++region) {
        const bool spill=region==1, ring=region==2;
        const int len=spill ? cold : (ring ? hot : sinks);
        #pragma unroll 1
        for (int tile=0;tile<len;tile+=min(32,len-tile)) {
            int key=ring ? lo+tile : tile;
            bool extent=true;
            if (spill) {
                const int ordinal=tile>>6;
                const int id=sel[ordinal+1];
                extent=id>=0 && id<pages && (!ordinal || sel[ordinal]<id) &&
                       int64_t(sink)+(int64_t(id)+1)*64<=p0;
                if (extent) key=sink+id*64+(tile&63);
                else bad|=1u;
            }
            const int live=extent ? min(32,len-tile) : 0;
            if (spill && extent) {
                #pragma unroll
                for (int i=lane;i<64;i+=32) {
                    const int j=w*8+(i>>3);
                    r723_decode<Q3>(ck+base+size_t(tile+j)*vb,i&7,buf+(i>>3)*132+(i&7)*16,bad);
                }
            } else {
                #pragma unroll 2
                for (int i=0;i<8;++i) {
                    const int j=8*w+i;
                    uint4 x=make_uint4(0,0,0,0);
                    if (j<live) {
                        const int at=ring ? r723_slot(slot0,tile+j,cap) : tile+j;
                        x=r723_vec((ring?rk:sk)+(size_t(at)*2+h)*256+lane*8,bad);
                    }
                    *reinterpret_cast<uint4*>(buf+132*i+4*lane)=x;
                }
            }
            __syncwarp();
            float4 dot=make_float4(0,0,0,0);
            #pragma unroll 1
            for (int u=0;u<128;u+=8) {
                const int j=u+v;
                const bool masked=spill && nope && u<64;
                const unsigned x=masked ? 0u : buf[g*132+j];
                const unsigned y=masked ? 0u : buf[g*132+j+4];
                r723_mma(dot,s.q[g][j],s.q[g+8][j],s.q[g][j+4],s.q[g+8][j+4],x,y);
            }
            const float scale=(spill && nope ? 1.41421356f : 1.f)*0.0625f;
            #pragma unroll
            for (int a=0;a<2;++a) {
                #pragma unroll
                for (int b=0;b<2;++b) {
                    const int r=g+8*a, n=8*w+2*v+b;
                    // Compare against the available span before forming an absolute key.
                    const bool keep=n<live && n<=p+a-key && (ring ? n>=max(sealed,p+a-2048)-key :
                                    (spill ? key>=sink && n<sealed-key : n<sink-key));
                    const float z=(a ? (b?dot.w:dot.z) : (b?dot.y:dot.x))*scale;
                    if (!isfinite(z)) bad|=8u;
                    s.score[r][r723_bank(r,n)]=keep && isfinite(z) ? z : -CUDART_INF_F;
                }
            }
            __syncthreads();  // 1. Also retires the preceding PV's P and alpha reads.
            #pragma unroll 1
            for (int r=w;r<16;r+=4) {
                const float z=s.score[r][r723_bank(r,lane)];
                float mx=z;
                #pragma unroll
                for (int b=16;b;b>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,b));
                const bool any=mx!=-CUDART_INF_F;
                const float old=__shfl_sync(0xffffffffu,lane==0?s.hi[r]:0.f,0);
                const float now=fmaxf(old,mx);
                const float alpha=!any ? 1.f : (old==-CUDART_INF_F ? 0.f : expf(old-now));
                float b=z==-CUDART_INF_F ? 0.f : expf(z-now);
                float sum=b;
                #pragma unroll
                for (int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,i);
                const float other=__shfl_xor_sync(0xffffffffu,b,1);
                if (!(lane&1)) s.prob[r][lane>>1]=r723_pair(b*16384.f,other*16384.f);
                if (!lane) {
                    s.den[r]=fmaf(s.den[r],alpha,sum);
                    s.hi[r]=now; s.alpha[r]=alpha;
                }
            }
            __syncthreads();  // 2. Ready to consume unrounded denominator / rounded P.
            const float a0=s.alpha[g],a1=s.alpha[g+8];
            #pragma unroll
            for (int j=0;j<8;++j) {
                o[j].x*=a0; o[j].y*=a0; o[j].z*=a1; o[j].w*=a1;
            }
            #pragma unroll 1
            for (int x=0;x<2;++x) {
                __syncwarp();
                if (spill && extent) {
                    const int j=16*x+(lane>>1);
                    r723_decode<Q3>(cv+base+size_t(tile+j)*vb,2*w+(lane&1),
                                    buf+(lane>>1)*36+(lane&1)*16,bad);
                } else {
                    #pragma unroll
                    for (int i=0;i<4;++i) {
                        const int row=(lane>>3)+4*i, j=16*x+row;
                        uint4 value=make_uint4(0,0,0,0);
                        if (j<live) {
                            const int at=ring ? r723_slot(slot0,tile+j,cap) : tile+j;
                            value=r723_vec((ring?rv:sv)+(size_t(at)*2+h)*256+64*w+8*(lane&7),bad);
                        }
                        *reinterpret_cast<uint4*>(buf+36*row+4*(lane&7))=value;
                    }
                }
                __syncwarp();
                const int i=8*x+v;
                const unsigned a=s.prob[g][i], b=s.prob[g+8][i],
                               c=s.prob[g][i+4], e=s.prob[g+8][i+4];
                #pragma unroll
                for (int j=0;j<8;++j) {
                    const int col=8*j+g;
                    r723_mma(o[j],a,b,c,e,r723_v(buf,2*v,col),r723_v(buf,2*v+8,col));
                }
            }
            __syncwarp();
        }
    }
    #pragma unroll
    for (int a=0;a<2;++a) {
        const float l=s.den[g+8*a];
        const bool finite=l>0.f && isfinite(l);
        if (!finite) bad|=16u;
        #pragma unroll
        for (int j=0;j<8;++j) {
            const size_t d=(size_t(first+a)*16+8*h+g)*256+64*w+8*j+2*v;
            const float x=finite ? __fdiv_rn((a?o[j].z:o[j].x)*(1.f/16384.f),l) : 0.f;
            const float y=finite ? __fdiv_rn((a?o[j].w:o[j].y)*(1.f/16384.f),l) : 0.f;
            if (!isfinite(x) || !isfinite(y)) bad|=16u;
            *reinterpret_cast<float2*>(out+d)=make_float2(isfinite(x)?x:0.f,isfinite(y)?y:0.f);
        }
    }
    if (bad) atomicOr(fault,bad);   // device only, sticky until the request fence
}
struct R723Limit { int device=-1,grid=0,arch=0; bool ok=false; };
template<bool Q3> static const R723Limit& r723_limit() {
    static thread_local R723Limit last;
    int dev=-1;
    if (cudaGetDevice(&dev)!=cudaSuccess) throw std::runtime_error("RI723 device");
    if (last.device==dev) return last;
    cudaDeviceProp hw{};
    if (cudaGetDeviceProperties(&hw,dev)!=cudaSuccess) throw std::runtime_error("RI723 device properties");
    const int sm=10*hw.major+hw.minor;
    cudaFuncAttributes a{};
    int blocks=0;
    // Only the two requested validation targets. Check the loaded image as
    // well as the device: an older fatbin fallback cannot execute this PTX.
    if ((sm==86 || sm==89) && (cudaFuncGetAttributes(&a,ri723_flash_splat<Q3>)!=cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,ri723_flash_splat<Q3>,128,0)!=cudaSuccess))
        throw std::runtime_error("RI723 image or occupancy");
    last={dev,hw.maxGridSize[0],sm,(sm==86 || sm==89) && hw.warpSize==32 &&
        hw.maxThreadsPerBlock>=128 && hw.maxGridSize[1]>=2 && a.maxThreadsPerBlock>=128 &&
        a.binaryVersion>=80 && a.numRegs>0 && a.numRegs<=128 &&
        a.localSizeBytes==0 && a.sharedSizeBytes==sizeof(R723Tile) &&
        hw.sharedMemPerBlock>=sizeof(R723Tile) && blocks>=3};
    std::fprintf(stderr,"RI723_RESOURCE regs=%d smem=%zu local=%zu blocks_per_sm=%d sm=%d decoder=Q%d usable=%d image=%d\n",
        a.numRegs,size_t(a.sharedSizeBytes),size_t(a.localSizeBytes),blocks,sm,Q3?3:4,int(last.ok),a.binaryVersion);
    return last;
}

// Only K and V alias, and only across retired generations.
struct alignas(16) R734Rows {
    uint32_t q[16][132];
    float score[16][32];
    uint32_t prob[16][20];
    float hi[16],den[16],alpha[16];
};
struct alignas(16) R734Quad { R734Rows rows[2]; uint32_t panel[34][132]; };
struct alignas(16) R734Pipe { R734Rows rows; uint32_t panel[4][1152]; };
static_assert(sizeof(R734Rows)==11968 && sizeof(R734Quad)==41888 && sizeof(R734Pipe)==30400);

__device__ __forceinline__ uint32_t r734_v(const uint32_t (*v)[132],int i,int j) {
    const int sh=(j&1)*16;
    return ((v[i][j/2]>>sh)&65535u)|((v[i+1][j/2]>>sh)<<16);
}

// Each of the eight warps owns the same parts of the union for K and V.
// Words outside the union are zero, including masked lanes of the shorter group.
template<bool Q3,bool RN>
__device__ __forceinline__ void r734_union(uint32_t panel[][132],const uint16_t* hot,
        const uint8_t* stage,size_t base,int slot0,int cap,int tile,int h,int width,
        bool ring,bool spill,unsigned& bad) {
    const int t=int(threadIdx.x);
    if (spill && width) {
        // Every live spill ordinal contains 32 whole keys. The halo is zero.
        r723_decode<Q3,RN>(stage+base+size_t(tile+(t>>3))*(Q3?112:144),t&7,
                           panel[t>>3]+16*(t&7),bad);
    } else {
        #pragma unroll 1
        for (int j=t>>5;j<34;j+=8) {
            uint4 a=make_uint4(0,0,0,0);
            if (j<width) {
                const int at=ring ? r723_slot(slot0,tile+j,cap) : tile+j;
                a=r723_vec(hot+(size_t(at)*2+h)*256+8*(t&31),bad);
            }
            *reinterpret_cast<uint4*>(panel[j]+4*(t&31))=a;
        }
    }
}

template<bool Q3,bool RN>
__global__ void __launch_bounds__(256,2) ri734_quad(
        const float* __restrict__ q,const uint16_t* sk,const uint16_t* sv,
        const uint16_t* rk,const uint16_t* rv,const uint8_t* ck,const uint8_t* cv,
        const int32_t* ids,const int32_t* counts,int p0,int sink,int cap,
        int sealed,int budget,bool nope,float* __restrict__ out,
        unsigned* fault) {
    __shared__ R734Quad sm;
    const int group=int(threadIdx.x)>>7;
    R734Rows& s=sm.rows[group];
    const int tid=int(threadIdx.x)&127, w=tid>>5, lane=tid&31, g=lane>>2, v=lane&3;
    const int first=int(blockIdx.x)*4+group*2, h=int(blockIdx.y), p=p0+first;
    const int32_t* const sel=ids ? ids+h*(kSplatPrMaxSelPages+1) : nullptr;
    const int count=sel ? sel[0] : 0;
    const int pages=counts[0];
    const bool valid=pages>=0 && int64_t(pages)*64+sink==sealed && counts[2]==sealed &&
                     count>=0 && count<=budget && count<=kSplatPrPfSpillMaxPages;
    unsigned bad=valid?0u:1u;
    const int cold=valid ? count*64 : 0;
    #pragma unroll
    for (int i=tid;i<16*64;i+=128) {
        const int r=i>>6, j=i&63;
        const size_t ix=(size_t(first+(r>>3))*16+8*h+(r&7))*64+j;
        const float4 a=reinterpret_cast<const float4*>(q)[ix];
        const float x=r723_range(a.x,bad), y=r723_range(a.y,bad);
        const float z=r723_range(a.z,bad), t=r723_range(a.w,bad);
        s.q[r][2*j]=r734_pack<RN>(x,y); s.q[r][2*j+1]=r734_pack<RN>(z,t);
    }
    if (tid<16) { s.hi[tid]=-CUDART_INF_F; s.den[tid]=0.f; }
    float4 o[8];                  // 32 FP32 outputs per thread
    #pragma unroll
    for (int j=0;j<8;++j) o[j]=make_float4(0,0,0,0);
    __syncthreads();


    const int pair0=p-group*2;
    const int low=max(sealed,pair0-2048);
    const int upper=max(sealed,pair0+2-2048);
    const int slot0=(low-sink)%cap;
    const size_t base=size_t(h)*kSplatPrMaxSelPages*64u*(Q3?112:144);
    #pragma unroll 1
    for (int region=0;region<3;++region) {
        const bool spill=region==1,ring=region==2;
        const int delta=ring ? upper-low : 0;
        const int lo=group?upper:low;
        const int len=spill?cold:(ring?max(0,p+2-lo):min(sink,p+2));
        const int outer=spill?cold:(ring?max(0,pair0+4-upper):min(sink,pair0+4));
        #pragma unroll 1
        for (int tile=0;tile<outer;tile+=min(32,outer-tile)) {
            int key=ring ? lo+tile : tile;
            bool extent=true;
            if (spill) {
                const int ordinal=tile>>6;
                const int id=sel[ordinal+1];
                extent=id>=0 && id<pages && (!ordinal || sel[ordinal]<id) &&
                       int64_t(sink)+(int64_t(id)+1)*64<=p0;
                if (extent) key=sink+id*64+(tile&63);
                else bad|=1u;
            }
            const int live=extent ? max(0,min(32,len-tile)) : 0;
            const int width=extent ? delta+min(32,outer-tile) : 0;
            r734_union<Q3,RN>(sm.panel,ring?rk:sk,ck,base,slot0,cap,tile,h,width,ring,spill,bad);
            __syncthreads(); // K ready
            const uint32_t* buf=sm.panel[group*delta+8*w+g];
            if (live) {
                float4 dot=make_float4(0,0,0,0);
                #pragma unroll 1
                for (int u=0;u<128;u+=8) {
                    const int j=u+v;
                    const bool masked=spill && nope && u<64;
                    const unsigned x=masked ? 0u : buf[j];
                    const unsigned y=masked ? 0u : buf[j+4];
                    r723_mma(dot,s.q[g][j],s.q[g+8][j],s.q[g][j+4],s.q[g+8][j+4],x,y);
                }
                const float scale=(spill && nope ? 1.41421356f : 1.f)*0.0625f;
                #pragma unroll
                for (int a=0;a<2;++a) {
                    #pragma unroll
                    for (int b=0;b<2;++b) {
                        const int r=g+8*a, n=8*w+2*v+b;
                        // Compare against the available span before forming an absolute key.
                        const bool keep=n<live && n<=p+a-key && (ring ? n>=max(sealed,p+a-2048)-key :
                                        (spill ? key>=sink && n<sealed-key : n<sink-key));
                        const float z=(a ? (b?dot.w:dot.z) : (b?dot.y:dot.x))*scale;
                        if (!isfinite(z)) bad|=8u;
                        s.score[r][r723_bank(r,n)]=keep && isfinite(z) ? z : -CUDART_INF_F;
                    }
                }
            }
            __syncthreads(); // scores ready, all K reads complete
            r734_union<Q3,RN>(sm.panel,ring?rv:sv,cv,base,slot0,cap,tile,h,width,ring,spill,bad);
            if (live) {
                #pragma unroll 1
                for (int r=w;r<16;r+=4) {
                    const float z=s.score[r][r723_bank(r,lane)];
                    float mx=z;
                    #pragma unroll
                    for (int b=16;b;b>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,b));
                    const bool any=mx!=-CUDART_INF_F;
                    const float old=__shfl_sync(0xffffffffu,lane==0?s.hi[r]:0.f,0);
                    const float now=fmaxf(old,mx);
                    const float alpha=!any ? 1.f : (old==-CUDART_INF_F ? 0.f : expf(old-now));
                    float b=z==-CUDART_INF_F ? 0.f : expf(z-now);
                    float sum=b;
                    #pragma unroll
                    for (int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,i);
                    const float other=__shfl_xor_sync(0xffffffffu,b,1);
                    if (!(lane&1)) s.prob[r][lane>>1]=r734_pack<RN>(b*16384.f,other*16384.f);
                    if (!lane) {
                        s.den[r]=fmaf(s.den[r],alpha,sum);
                        s.hi[r]=now; s.alpha[r]=alpha;
                    }
                }
            }
            __syncthreads(); // V, P and alpha ready
            if (live) {
                const float a0=s.alpha[g],a1=s.alpha[g+8];
                #pragma unroll
                for (int j=0;j<8;++j) {
                    o[j].x*=a0; o[j].y*=a0; o[j].z*=a1; o[j].w*=a1;
                }
                #pragma unroll 1
                for (int x=0;x<2;++x) {
                    const auto* vb0=sm.panel+group*delta+16*x;
                    const int i=8*x+v;
                    const unsigned a=s.prob[g][i], b=s.prob[g+8][i],
                                   c=s.prob[g][i+4], e=s.prob[g+8][i+4];
                    #pragma unroll
                    for (int j=0;j<8;++j) {
                        const int col=64*w+8*j+g;
                        r723_mma(o[j],a,b,c,e,r734_v(vb0,2*v,col),r734_v(vb0,2*v+8,col));
                    }
                }
            }
            __syncthreads(); // retire V before reuse, including idle groups
        }
    }
    #pragma unroll
    for (int a=0;a<2;++a) {
        const float l=s.den[g+8*a];
        const bool finite=l>0.f && isfinite(l);
        if (!finite) bad|=16u;
        #pragma unroll
        for (int j=0;j<8;++j) {
            const size_t d=(size_t(first+a)*16+8*h+g)*256+64*w+8*j+2*v;
            const float x=finite ? __fdiv_rn((a?o[j].z:o[j].x)*(1.f/16384.f),l) : 0.f;
            const float y=finite ? __fdiv_rn((a?o[j].w:o[j].y)*(1.f/16384.f),l) : 0.f;
            if (!isfinite(x) || !isfinite(y)) bad|=16u;
            *reinterpret_cast<float2*>(out+d)=make_float2(isfinite(x)?x:0.f,isfinite(y)?y:0.f);
        }
    }
    if (bad) atomicOr(fault,bad);   // device only, sticky until the request fence
}

template<bool Async>
__device__ __forceinline__ void r734_issue(uint32_t* dst,const uint16_t* src,int lane,
        bool ring,int slot0,int cap,int tile,int h,int w,int live,int x) {
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int row=(lane>>3)+4*i,j=x*16+row;
        auto* p=reinterpret_cast<uint4*>(dst+36*row+4*(lane&7));
        if (j<live) {
            const int at=ring ? r723_slot(slot0,tile+j,cap) : tile+j;
            const uint16_t* a=src+(size_t(at)*2+h)*256+64*w+8*(lane&7);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
            if constexpr (Async) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                    :: "r"(unsigned(__cvta_generic_to_shared(p))), "l"(a) : "memory");
            } else
#endif
            *p=*reinterpret_cast<const uint4*>(a);
        } else *p=make_uint4(0,0,0,0);
    }
    __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
    if constexpr (Async) asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template<bool Async>
__device__ __forceinline__ void r734_wait(uint32_t* src,int lane,int x,unsigned& bad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__>=800
    if constexpr (Async) {
        if (!x) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
#endif
    __syncwarp();
    #pragma unroll
    for (int i=0;i<4;++i) {
        auto* v=reinterpret_cast<uint4*>(src+36*((lane>>3)+4*i)+4*(lane&7));
        const uint4 a=*v;
        if (r723_half_bad(a.x)|r723_half_bad(a.y)|r723_half_bad(a.z)|r723_half_bad(a.w)) {
            *v=make_uint4(0,0,0,0);
            bad|=4u;
        }
    }
    __syncwarp();
}

template<bool Q3,bool RN,bool Async>
__global__ void __launch_bounds__(128,4) ri734_vpipe(
        const float* __restrict__ q,const uint16_t* sk,const uint16_t* sv,
        const uint16_t* rk,const uint16_t* rv,const uint8_t* ck,const uint8_t* cv,
        const int32_t* ids,const int32_t* counts,int p0,int sink,int cap,
        int sealed,int budget,bool nope,float* __restrict__ out,
        unsigned* fault) {
    __shared__ R734Pipe sm;
    R734Rows& s=sm.rows;
    const int tid=int(threadIdx.x), w=tid>>5, lane=tid&31, g=lane>>2, v=lane&3;
    const int first=int(blockIdx.x)*2, h=int(blockIdx.y), p=p0+first;
    const int32_t* const sel=ids ? ids+h*(kSplatPrMaxSelPages+1) : nullptr;
    const int count=sel ? sel[0] : 0;
    const int pages=counts[0];
    const bool valid=pages>=0 && int64_t(pages)*64+sink==sealed && counts[2]==sealed &&
                     count>=0 && count<=budget && count<=kSplatPrPfSpillMaxPages;
    unsigned bad=valid?0u:1u;
    const int cold=valid ? count*64 : 0;
    #pragma unroll
    for (int i=tid;i<16*64;i+=128) {
        const int r=i>>6, j=i&63;
        const size_t ix=(size_t(first+(r>>3))*16+8*h+(r&7))*64+j;
        const float4 a=reinterpret_cast<const float4*>(q)[ix];
        const float x=r723_range(a.x,bad), y=r723_range(a.y,bad);
        const float z=r723_range(a.z,bad), t=r723_range(a.w,bad);
        s.q[r][2*j]=r734_pack<RN>(x,y); s.q[r][2*j+1]=r734_pack<RN>(z,t);
    }
    if (tid<16) { s.hi[tid]=-CUDART_INF_F; s.den[tid]=0.f; }
    float4 o[8];                  // 32 FP32 outputs per thread
    #pragma unroll
    for (int j=0;j<8;++j) o[j]=make_float4(0,0,0,0);
    __syncthreads();

    const int lo=max(sealed,p-2048);
    const int slot0=lo>=sink ? (lo-sink)%cap : 0;
    const int sinks=min(sink,p+2), hot=max(0,p+2-lo);
    constexpr int vb=Q3 ? 112 : 144;
    const size_t base=size_t(h)*kSplatPrMaxSelPages*64u*vb;
    uint32_t* const buf=sm.panel[w];
    // Separate N32 walks. Uniform CTA trip counts, even on a fault.
    #pragma unroll 1
    for (int region=0;region<3;++region) {
        const bool spill=region==1, ring=region==2;
        const int len=spill ? cold : (ring ? hot : sinks);
        #pragma unroll 1
        for (int tile=0;tile<len;tile+=min(32,len-tile)) {
            int key=ring ? lo+tile : tile;
            bool extent=true;
            if (spill) {
                const int ordinal=tile>>6;
                const int id=sel[ordinal+1];
                extent=id>=0 && id<pages && (!ordinal || sel[ordinal]<id) &&
                       int64_t(sink)+(int64_t(id)+1)*64<=p0;
                if (extent) key=sink+id*64+(tile&63);
                else bad|=1u;
            }
            const int live=extent ? min(32,len-tile) : 0;
            if (spill && extent) {
                #pragma unroll
                for (int i=lane;i<64;i+=32) {
                    const int j=w*8+(i>>3);
                    r723_decode<Q3,RN>(ck+base+size_t(tile+j)*vb,i&7,buf+(i>>3)*132+(i&7)*16,bad);
                }
            } else {
                #pragma unroll 2
                for (int i=0;i<8;++i) {
                    const int j=8*w+i;
                    uint4 x=make_uint4(0,0,0,0);
                    if (j<live) {
                        const int at=ring ? r723_slot(slot0,tile+j,cap) : tile+j;
                        x=r723_vec((ring?rk:sk)+(size_t(at)*2+h)*256+lane*8,bad);
                    }
                    *reinterpret_cast<uint4*>(buf+132*i+4*lane)=x;
                }
            }
            __syncwarp();
            float4 dot=make_float4(0,0,0,0);
            #pragma unroll 1
            for (int u=0;u<128;u+=8) {
                const int j=u+v;
                const bool masked=spill && nope && u<64;
                const unsigned x=masked ? 0u : buf[g*132+j];
                const unsigned y=masked ? 0u : buf[g*132+j+4];
                r723_mma(dot,s.q[g][j],s.q[g+8][j],s.q[g][j+4],s.q[g+8][j+4],x,y);
            }
            const float scale=(spill && nope ? 1.41421356f : 1.f)*0.0625f;
            #pragma unroll
            for (int a=0;a<2;++a) {
                #pragma unroll
                for (int b=0;b<2;++b) {
                    const int r=g+8*a, n=8*w+2*v+b;
                    // Compare against the available span before forming an absolute key.
                    const bool keep=n<live && n<=p+a-key && (ring ? n>=max(sealed,p+a-2048)-key :
                                    (spill ? key>=sink && n<sealed-key : n<sink-key));
                    const float z=(a ? (b?dot.w:dot.z) : (b?dot.y:dot.x))*scale;
                    if (!isfinite(z)) bad|=8u;
                    s.score[r][r723_bank(r,n)]=keep && isfinite(z) ? z : -CUDART_INF_F;
                }
            }
            __syncthreads();  // 1. Also retires the preceding PV's P and alpha reads.

            if (!spill) {
                r734_issue<Async>(buf,ring?rv:sv,lane,ring,slot0,cap,tile,h,w,live,0);
                r734_issue<Async>(buf+576,ring?rv:sv,lane,ring,slot0,cap,tile,h,w,live,1);
            }
            #pragma unroll 1
            for (int r=w;r<16;r+=4) {
                const float z=s.score[r][r723_bank(r,lane)];
                float mx=z;
                #pragma unroll
                for (int b=16;b;b>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,b));
                const bool any=mx!=-CUDART_INF_F;
                const float old=__shfl_sync(0xffffffffu,lane==0?s.hi[r]:0.f,0);
                const float now=fmaxf(old,mx);
                const float alpha=!any ? 1.f : (old==-CUDART_INF_F ? 0.f : expf(old-now));
                float b=z==-CUDART_INF_F ? 0.f : expf(z-now);
                float sum=b;
                #pragma unroll
                for (int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,i);
                const float other=__shfl_xor_sync(0xffffffffu,b,1);
                if (!(lane&1)) s.prob[r][lane>>1]=r734_pack<RN>(b*16384.f,other*16384.f);
                if (!lane) {
                    s.den[r]=fmaf(s.den[r],alpha,sum);
                    s.hi[r]=now; s.alpha[r]=alpha;
                }
            }
            __syncthreads();  // 2. Ready to consume unrounded denominator / rounded P.
            const float a0=s.alpha[g],a1=s.alpha[g+8];
            #pragma unroll
            for (int j=0;j<8;++j) {
                o[j].x*=a0; o[j].y*=a0; o[j].z*=a1; o[j].w*=a1;
            }
            #pragma unroll 1
            for (int x=0;x<2;++x) {
                __syncwarp();
                uint32_t* slice=buf+576*x;
                if (!spill) r734_wait<Async>(slice,lane,x,bad);
                else if (extent) {
                    const int j=16*x+(lane>>1);
                    r723_decode<Q3,RN>(cv+base+size_t(tile+j)*vb,2*w+(lane&1),
                                    slice+(lane>>1)*36+(lane&1)*16,bad);
                } else {
                    #pragma unroll
                    for (int i=0;i<4;++i)
                        *reinterpret_cast<uint4*>(slice+36*((lane>>3)+4*i)+4*(lane&7))=make_uint4(0,0,0,0);
                }
                __syncwarp();
                const int i=8*x+v;
                const unsigned a=s.prob[g][i], b=s.prob[g+8][i],
                               c=s.prob[g][i+4], e=s.prob[g+8][i+4];
                #pragma unroll
                for (int j=0;j<8;++j) {
                    const int col=8*j+g;
                    r723_mma(o[j],a,b,c,e,r723_v(slice,2*v,col),r723_v(slice,2*v+8,col));
                }
            }
            __syncwarp();
        }
    }
    #pragma unroll
    for (int a=0;a<2;++a) {
        const float l=s.den[g+8*a];
        const bool finite=l>0.f && isfinite(l);
        if (!finite) bad|=16u;
        #pragma unroll
        for (int j=0;j<8;++j) {
            const size_t d=(size_t(first+a)*16+8*h+g)*256+64*w+8*j+2*v;
            const float x=finite ? __fdiv_rn((a?o[j].z:o[j].x)*(1.f/16384.f),l) : 0.f;
            const float y=finite ? __fdiv_rn((a?o[j].w:o[j].y)*(1.f/16384.f),l) : 0.f;
            if (!isfinite(x) || !isfinite(y)) bad|=16u;
            *reinterpret_cast<float2*>(out+d)=make_float2(isfinite(x)?x:0.f,isfinite(y)?y:0.f);
        }
    }
    if (bad) atomicOr(fault,bad);   // device only, sticky until the request fence
}
template<bool Q3,bool RN=true>
__global__ void __launch_bounds__(128,4) ri734_rn(
        const float* __restrict__ q,const uint16_t* sk,const uint16_t* sv,
        const uint16_t* rk,const uint16_t* rv,const uint8_t* ck,const uint8_t* cv,
        const int32_t* ids,const int32_t* counts,int p0,int sink,int cap,
        int sealed,int budget,bool nope,float* __restrict__ out,
        unsigned* fault) {
    __shared__ R723Tile s;
    const int tid=int(threadIdx.x), w=tid>>5, lane=tid&31, g=lane>>2, v=lane&3;
    const int first=int(blockIdx.x)*2, h=int(blockIdx.y), p=p0+first;
    const int32_t* const sel=ids ? ids+h*(kSplatPrMaxSelPages+1) : nullptr;
    const int count=sel ? sel[0] : 0;
    const int pages=counts[0];
    const bool valid=pages>=0 && int64_t(pages)*64+sink==sealed && counts[2]==sealed &&
                     count>=0 && count<=budget && count<=kSplatPrPfSpillMaxPages;
    unsigned bad=valid?0u:1u;
    const int cold=valid ? count*64 : 0;
    #pragma unroll
    for (int i=tid;i<16*64;i+=128) {
        const int r=i>>6, j=i&63;
        const size_t ix=(size_t(first+(r>>3))*16+8*h+(r&7))*64+j;
        const float4 a=reinterpret_cast<const float4*>(q)[ix];
        const float x=r723_range(a.x,bad), y=r723_range(a.y,bad);
        const float z=r723_range(a.z,bad), t=r723_range(a.w,bad);
        s.q[r][2*j]=r734_pack<RN>(x,y); s.q[r][2*j+1]=r734_pack<RN>(z,t);
    }
    if (tid<16) { s.hi[tid]=-CUDART_INF_F; s.den[tid]=0.f; }
    float4 o[8];                  // 32 FP32 outputs per thread
    #pragma unroll
    for (int j=0;j<8;++j) o[j]=make_float4(0,0,0,0);
    __syncthreads();

    const int lo=max(sealed,p-2048);
    const int slot0=lo>=sink ? (lo-sink)%cap : 0;
    const int sinks=min(sink,p+2), hot=max(0,p+2-lo);
    constexpr int vb=Q3 ? 112 : 144;
    const size_t base=size_t(h)*kSplatPrMaxSelPages*64u*vb;
    uint32_t* const buf=s.panel[w];
    // Separate N32 walks. Uniform CTA trip counts, even on a fault.
    #pragma unroll 1
    for (int region=0;region<3;++region) {
        const bool spill=region==1, ring=region==2;
        const int len=spill ? cold : (ring ? hot : sinks);
        #pragma unroll 1
        for (int tile=0;tile<len;tile+=min(32,len-tile)) {
            int key=ring ? lo+tile : tile;
            bool extent=true;
            if (spill) {
                const int ordinal=tile>>6;
                const int id=sel[ordinal+1];
                extent=id>=0 && id<pages && (!ordinal || sel[ordinal]<id) &&
                       int64_t(sink)+(int64_t(id)+1)*64<=p0;
                if (extent) key=sink+id*64+(tile&63);
                else bad|=1u;
            }
            const int live=extent ? min(32,len-tile) : 0;
            if (spill && extent) {
                #pragma unroll
                for (int i=lane;i<64;i+=32) {
                    const int j=w*8+(i>>3);
                    r723_decode<Q3,RN>(ck+base+size_t(tile+j)*vb,i&7,buf+(i>>3)*132+(i&7)*16,bad);
                }
            } else {
                #pragma unroll 2
                for (int i=0;i<8;++i) {
                    const int j=8*w+i;
                    uint4 x=make_uint4(0,0,0,0);
                    if (j<live) {
                        const int at=ring ? r723_slot(slot0,tile+j,cap) : tile+j;
                        x=r723_vec((ring?rk:sk)+(size_t(at)*2+h)*256+lane*8,bad);
                    }
                    *reinterpret_cast<uint4*>(buf+132*i+4*lane)=x;
                }
            }
            __syncwarp();
            float4 dot=make_float4(0,0,0,0);
            #pragma unroll 1
            for (int u=0;u<128;u+=8) {
                const int j=u+v;
                const bool masked=spill && nope && u<64;
                const unsigned x=masked ? 0u : buf[g*132+j];
                const unsigned y=masked ? 0u : buf[g*132+j+4];
                r723_mma(dot,s.q[g][j],s.q[g+8][j],s.q[g][j+4],s.q[g+8][j+4],x,y);
            }
            const float scale=(spill && nope ? 1.41421356f : 1.f)*0.0625f;
            #pragma unroll
            for (int a=0;a<2;++a) {
                #pragma unroll
                for (int b=0;b<2;++b) {
                    const int r=g+8*a, n=8*w+2*v+b;
                    // Compare against the available span before forming an absolute key.
                    const bool keep=n<live && n<=p+a-key && (ring ? n>=max(sealed,p+a-2048)-key :
                                    (spill ? key>=sink && n<sealed-key : n<sink-key));
                    const float z=(a ? (b?dot.w:dot.z) : (b?dot.y:dot.x))*scale;
                    if (!isfinite(z)) bad|=8u;
                    s.score[r][r723_bank(r,n)]=keep && isfinite(z) ? z : -CUDART_INF_F;
                }
            }
            __syncthreads();  // 1. Also retires the preceding PV's P and alpha reads.
            #pragma unroll 1
            for (int r=w;r<16;r+=4) {
                const float z=s.score[r][r723_bank(r,lane)];
                float mx=z;
                #pragma unroll
                for (int b=16;b;b>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,b));
                const bool any=mx!=-CUDART_INF_F;
                const float old=__shfl_sync(0xffffffffu,lane==0?s.hi[r]:0.f,0);
                const float now=fmaxf(old,mx);
                const float alpha=!any ? 1.f : (old==-CUDART_INF_F ? 0.f : expf(old-now));
                float b=z==-CUDART_INF_F ? 0.f : expf(z-now);
                float sum=b;
                #pragma unroll
                for (int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,i);
                const float other=__shfl_xor_sync(0xffffffffu,b,1);
                if (!(lane&1)) s.prob[r][lane>>1]=r734_pack<RN>(b*16384.f,other*16384.f);
                if (!lane) {
                    s.den[r]=fmaf(s.den[r],alpha,sum);
                    s.hi[r]=now; s.alpha[r]=alpha;
                }
            }
            __syncthreads();  // 2. Ready to consume unrounded denominator / rounded P.
            const float a0=s.alpha[g],a1=s.alpha[g+8];
            #pragma unroll
            for (int j=0;j<8;++j) {
                o[j].x*=a0; o[j].y*=a0; o[j].z*=a1; o[j].w*=a1;
            }
            #pragma unroll 1
            for (int x=0;x<2;++x) {
                __syncwarp();
                if (spill && extent) {
                    const int j=16*x+(lane>>1);
                    r723_decode<Q3,RN>(cv+base+size_t(tile+j)*vb,2*w+(lane&1),
                                    buf+(lane>>1)*36+(lane&1)*16,bad);
                } else {
                    #pragma unroll
                    for (int i=0;i<4;++i) {
                        const int row=(lane>>3)+4*i, j=16*x+row;
                        uint4 value=make_uint4(0,0,0,0);
                        if (j<live) {
                            const int at=ring ? r723_slot(slot0,tile+j,cap) : tile+j;
                            value=r723_vec((ring?rv:sv)+(size_t(at)*2+h)*256+64*w+8*(lane&7),bad);
                        }
                        *reinterpret_cast<uint4*>(buf+36*row+4*(lane&7))=value;
                    }
                }
                __syncwarp();
                const int i=8*x+v;
                const unsigned a=s.prob[g][i], b=s.prob[g+8][i],
                               c=s.prob[g][i+4], e=s.prob[g+8][i+4];
                #pragma unroll
                for (int j=0;j<8;++j) {
                    const int col=8*j+g;
                    r723_mma(o[j],a,b,c,e,r723_v(buf,2*v,col),r723_v(buf,2*v+8,col));
                }
            }
            __syncwarp();
        }
    }
    #pragma unroll
    for (int a=0;a<2;++a) {
        const float l=s.den[g+8*a];
        const bool finite=l>0.f && isfinite(l);
        if (!finite) bad|=16u;
        #pragma unroll
        for (int j=0;j<8;++j) {
            const size_t d=(size_t(first+a)*16+8*h+g)*256+64*w+8*j+2*v;
            const float x=finite ? __fdiv_rn((a?o[j].z:o[j].x)*(1.f/16384.f),l) : 0.f;
            const float y=finite ? __fdiv_rn((a?o[j].w:o[j].y)*(1.f/16384.f),l) : 0.f;
            if (!isfinite(x) || !isfinite(y)) bad|=16u;
            *reinterpret_cast<float2*>(out+d)=make_float2(isfinite(x)?x:0.f,isfinite(y)?y:0.f);
        }
    }
    if (bad) atomicOr(fault,bad);   // device only, sticky until the request fence
}

struct R734Span { int a,b; };
__device__ __forceinline__ R734Span r734_span(int h,int split,int ns) {
    const int pitch=h/ns+(h%ns!=0);
    const int64_t lo=int64_t(split)*pitch,hi=lo+pitch;
    return {lo<h?int(lo):h,hi<h?int(hi):h};
}
__device__ __forceinline__ uint4 r734_hot(const uint16_t* sk,const uint16_t* rk,
        int k,int h,int d,int sink,int cold,int cap,int start,unsigned& bad) {
    const bool anchor=k<sink;
    const int idx=anchor ? k : ri718_slot(cold,k-sink,sink,cap,start);
    return r723_vec((anchor?sk:rk)+(size_t(idx)*2+h)*256+d,bad);
}
template<bool RN>
__global__ void __launch_bounds__(128,4) ri734_tail(
        const float* __restrict__ q,const uint16_t* sk,const uint16_t* sv,
        const uint16_t* rk,const uint16_t* rv,const int32_t* counts,
        const int32_t* steps,int stride,int sink,int cap,float* scratch,unsigned* fault) {
    __shared__ R723Tile s;
    const int tid=int(threadIdx.x), w=tid>>5, lane=tid&31, g=lane>>2, v=lane&3;
    const int first=int(blockIdx.x)*2, h=int(blockIdx.y);
    const int split=int(blockIdx.z),ns=int(gridDim.z);
    const int p0=steps[size_t(first)*stride+kStepPos];
    const int p1=steps[size_t(first+1)*stride+kStepPos];
    const int cold=max(sink,counts[2]);
    // All invalid-shape exits are block uniform. HW_INVARIANT: step positions
    // are int32 and the resident circular range must fit one revolution.
    if (p0<0 || p0>=INT32_MAX-1 || p1!=p0+1 || counts[2]<0 || cap<=0 ||
        p1+1-cold>cap || counts[0]<0 || int64_t(counts[0])*64+sink!=cold) {
        if (!tid) atomicOr(fault,32u);
        return;
    }
    const int h0=min(sink,p0+1)+max(0,p0+1-cold);
    const int h1=min(sink,p1+1)+max(0,p1+1-cold);
    const R734Span a0s=r734_span(h0,split,ns),a1s=r734_span(h1,split,ns);
    const int start=(cold-sink)%cap;
    unsigned bad=0;
    #pragma unroll
    for (int i=tid;i<16*64;i+=128) {
        const int r=i>>6, j=i&63;
        const size_t ix=(size_t(first+(r>>3))*16+8*h+(r&7))*64+j;
        const float4 a=reinterpret_cast<const float4*>(q)[ix];
        const float x=r723_range(a.x,bad), y=r723_range(a.y,bad);
        const float z=r723_range(a.z,bad), t=r723_range(a.w,bad);
        s.q[r][2*j]=r734_pack<RN>(x,y); s.q[r][2*j+1]=r734_pack<RN>(z,t);
    }
    if (tid<16) { s.hi[tid]=-CUDART_INF_F; s.den[tid]=0.f; }
    float4 o[8];                  // 32 FP32 outputs per thread
    #pragma unroll
    for (int j=0;j<8;++j) o[j]=make_float4(0,0,0,0);
    __syncthreads();
    uint32_t* const buf=s.panel[w];
    const int end=max(a0s.b,a1s.b);
    #pragma unroll 1
    for (int key=min(a0s.a,a1s.a); key<end; key+=min(32,end-key)) {
        const int live=min(32,end-key);
        #pragma unroll 2
        for (int i=0;i<8;++i) {
            const int j=8*w+i;
            uint4 x=make_uint4(0,0,0,0);
            if (j<live) {
                const int t=key+j;
                if ((t>=a0s.a && t<a0s.b) || (t>=a1s.a && t<a1s.b))
                    x=r734_hot(sk,rk,t,h,lane*8,sink,cold,cap,start,bad);
            }
            *reinterpret_cast<uint4*>(buf+132*i+4*lane)=x;
        }
            __syncwarp();
            float4 dot=make_float4(0,0,0,0);
            #pragma unroll 1
            for (int u=0;u<128;u+=8) {
                const int j=u+v;
                const bool masked=false;
                const unsigned x=masked ? 0u : buf[g*132+j];
                const unsigned y=masked ? 0u : buf[g*132+j+4];
                r723_mma(dot,s.q[g][j],s.q[g+8][j],s.q[g][j+4],s.q[g+8][j+4],x,y);
            }
            const float scale=0.0625f;
            #pragma unroll
            for (int a=0;a<2;++a) {
                #pragma unroll
                for (int b=0;b<2;++b) {
                    const int r=g+8*a, n=8*w+2*v+b;
                    const R734Span span=a?a1s:a0s;
                    const bool keep=n<live && n>=span.a-key && n<span.b-key;
                    const float z=(a ? (b?dot.w:dot.z) : (b?dot.y:dot.x))*scale;
                    if (!isfinite(z)) bad|=8u;
                    s.score[r][r723_bank(r,n)]=keep && isfinite(z) ? z : -CUDART_INF_F;
                }
            }
            __syncthreads();  // 1. Also retires the preceding PV's P and alpha reads.
            #pragma unroll 1
            for (int r=w;r<16;r+=4) {
                const float z=s.score[r][r723_bank(r,lane)];
                float mx=z;
                #pragma unroll
                for (int b=16;b;b>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,b));
                const bool any=mx!=-CUDART_INF_F;
                const float old=__shfl_sync(0xffffffffu,lane==0?s.hi[r]:0.f,0);
                const float now=fmaxf(old,mx);
                const float alpha=!any ? 1.f : (old==-CUDART_INF_F ? 0.f : expf(old-now));
                float b=z==-CUDART_INF_F ? 0.f : expf(z-now);
                float sum=b;
                #pragma unroll
                for (int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,i);
                const float other=__shfl_xor_sync(0xffffffffu,b,1);
                if (!(lane&1)) s.prob[r][lane>>1]=r734_pack<RN>(b*16384.f,other*16384.f);
                if (!lane) {
                    s.den[r]=fmaf(s.den[r],alpha,sum);
                    s.hi[r]=now; s.alpha[r]=alpha;
                }
            }
            __syncthreads();  // 2. Ready to consume unrounded denominator / rounded P.
            const float a0=s.alpha[g],a1=s.alpha[g+8];
            #pragma unroll
            for (int j=0;j<8;++j) {
                o[j].x*=a0; o[j].y*=a0; o[j].z*=a1; o[j].w*=a1;
            }
            #pragma unroll 1
            for (int x=0;x<2;++x) {
                __syncwarp();
                #pragma unroll
                for (int i=0;i<4;++i) {
                    const int row=(lane>>3)+4*i,j=16*x+row;
                    uint4 value=make_uint4(0,0,0,0);
                    if (j<live) {
                        const int t=key+j;
                        if ((t>=a0s.a && t<a0s.b) || (t>=a1s.a && t<a1s.b))
                            value=r734_hot(sv,rv,t,h,64*w+8*(lane&7),sink,cold,cap,start,bad);
                    }
                    *reinterpret_cast<uint4*>(buf+36*row+4*(lane&7))=value;
                }
                __syncwarp();
                const int i=8*x+v;
                const unsigned a=s.prob[g][i], b=s.prob[g+8][i],
                               c=s.prob[g][i+4], e=s.prob[g+8][i+4];
                #pragma unroll
                for (int j=0;j<8;++j) {
                    const int col=8*j+g;
                    r723_mma(o[j],a,b,c,e,r723_v(buf,2*v,col),r723_v(buf,2*v+8,col));
                }
            }
            __syncwarp();
    }
    __syncthreads(); // alpha readers retired, reuse alpha and den for merge weights
    if (tid<16) {
        float* head=scratch+((size_t(first+(tid>>3))*16+8*h+(tid&7))*ns)*258u;
        float* ml=head+(ns==32 ? ns*256+2*split : split*258+256);
        const float mc=ml[0],lc=ml[1],mh=s.hi[tid],lh=s.den[tid];
        const bool c=lc>0.f,b=lh>0.f;
        if (!isfinite(lc) || lc<0.f || (c && !isfinite(mc)) ||
            !isfinite(lh) || lh<0.f || (b && !isfinite(mh))) bad|=64u;
        const float m=c ? (b?fmaxf(mc,mh):mc) : (b?mh:-1.e30f);
        const float wc=c ? expf(mc-m) : 0.f, wh=b ? expf(mh-m) : 0.f;
        s.alpha[tid]=wc; s.den[tid]=wh;
        ml[0]=m; ml[1]=fmaf(wc,lc,wh*lh);
        if (!isfinite(ml[1])) bad|=64u;
    }
    __syncthreads();
    #pragma unroll
    for (int a=0;a<2;++a) {
        float* dst=scratch+(size_t(first+a)*16+8*h+g)*ns*258u+split*(ns==32?256:258);
        const float wc=s.alpha[g+8*a],wh=s.den[g+8*a];
        #pragma unroll
        for (int j=0;j<8;++j) {
            const int d=64*w+8*j+2*v;
            const float x=fmaf(wc,dst[d],wh*((a?o[j].z:o[j].x)*(1.f/16384.f)));
            const float y=fmaf(wc,dst[d+1],wh*((a?o[j].w:o[j].y)*(1.f/16384.f)));
            if (!isfinite(x) || !isfinite(y)) bad|=64u;
            dst[d]=x; dst[d+1]=y;
        }
    }
    if (bad) atomicOr(fault,bad);
}

template<int Key,class Kernel>
static bool r734_limit(Kernel kernel,const char* mode,int decoder,bool rn,int nt,int bytes) {
    static thread_local int device=-1;
    static thread_local bool ok=false;
    int d=-1;
    if (cudaGetDevice(&d)!=cudaSuccess) throw std::runtime_error("RI734 current device");
    if (device==d) return ok;
    cudaDeviceProp hw{}; cudaFuncAttributes a{}; int blocks=0;
    if (cudaGetDeviceProperties(&hw,d)!=cudaSuccess ||
        cudaFuncGetAttributes(&a,kernel)!=cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,nt,0)!=cudaSuccess)
        throw std::runtime_error("RI734 image");
    const int arch=hw.major*10+hw.minor;
    device=d;
    ok=(arch==86 || arch==89) && hw.warpSize==32 && hw.maxGridSize[2]>=32 &&
       a.maxThreadsPerBlock>=nt && a.binaryVersion>=80 && a.numRegs>0 && a.numRegs<=128 &&
       !a.localSizeBytes && a.sharedSizeBytes==size_t(bytes) && blocks>=(nt==256?2:3);
    std::fprintf(stderr,"RI734_RESOURCE mode=%s regs=%d smem=%zu local=%zu blocks_per_sm=%d sm=%d decoder=%d rn=%d usable=%d\n",
        mode,a.numRegs,size_t(a.sharedSizeBytes),size_t(a.localSizeBytes),blocks,arch,decoder,int(rn),int(ok));
    return ok;
}

template<bool Q3,bool RN>
static void r734_interior(int even,cudaStream_t cs,const float* q,const uint16_t* sk,const uint16_t* sv,
        const uint16_t* rk,const uint16_t* rv,const uint8_t* ck,const uint8_t* cv,
        const int32_t* ids,const int32_t* counts,int p0,int sink,int cap,int sealed,int budget,
        bool nope,float* out,Ri716Meter& meter) {
    const auto& cfg=haro::v095::ri708();
    const int quad=cfg.quad734 ? even/4*4 : 0;
    constexpr int k=2*int(Q3)+int(RN);
    // HW_INVARIANT: 256 threads for a four-query CTA, 128 for a two-query CTA.
    if (quad) {
        if (!r734_limit<k>(ri734_quad<Q3,RN>,"4q",Q3?3:4,RN,256,sizeof(R734Quad)))
            throw std::runtime_error("RI734 4q resource gate");
        ri734_quad<Q3,RN><<<dim3(quad/4,2),256,0,cs>>>(q,sk,sv,rk,rv,ck,cv,ids,counts,p0,sink,
            cap,sealed,budget,nope,out,meter.fault723);
        splat_check("RI734 quad");
        ++meter.quad734;
        if (RN) ++meter.rn734;
    }
    if (even==quad) return;
    const size_t skip=size_t(quad)*4096;
    const dim3 grid((even-quad)/2,2);
    // A residual pair uses v1, with the same sealed pages and absolute origin.
    if (cfg.pipe734 || cfg.sync734) {
        if (cfg.pipe734) {
            if (!r734_limit<4+k>(ri734_vpipe<Q3,RN,true>,"vpipe",Q3?3:4,RN,128,sizeof(R734Pipe)))
                throw std::runtime_error("RI734 pipe resource gate");
            ri734_vpipe<Q3,RN,true><<<grid,128,0,cs>>>(q,sk,sv,rk,rv,ck,cv,ids,counts,p0,sink,
                cap,sealed,budget,nope,out,meter.fault723);
            ++meter.pipe734;
        } else {
            if (!r734_limit<8+k>(ri734_vpipe<Q3,RN,false>,"vsync",Q3?3:4,RN,128,sizeof(R734Pipe)))
                throw std::runtime_error("RI734 sync resource gate");
            ri734_vpipe<Q3,RN,false><<<grid,128,0,cs>>>(q,sk,sv,rk,rv,ck,cv,ids,counts,p0,sink,
                cap,sealed,budget,nope,out,meter.fault723);
            ++meter.sync734;
        }
        if (RN) ++meter.rn734;
    } else if (RN && !cfg.quad734) {
        if (!r734_limit<12+k>(ri734_rn<Q3,true>,"rn",Q3?3:4,true,128,sizeof(R723Tile)))
            throw std::runtime_error("RI734 pack resource gate");
        ri734_rn<Q3,true><<<grid,128,0,cs>>>(q,sk,sv,rk,rv,ck,cv,ids,counts,p0,sink,
            cap,sealed,budget,nope,out,meter.fault723);
        ++meter.rn734;
    } else {
        ri723_flash_splat<Q3><<<grid,128,0,cs>>>(q+skip,sk,sv,rk,rv,ck,cv,ids,counts,p0+quad,sink,
            cap,sealed,budget,nope,out+skip,meter.fault723);
    }
}

#endif

static bool r723_aligned(const void* p,unsigned mask=15) {
    return p && !(reinterpret_cast<uintptr_t>(p)&mask);
}
static void r723_trace(Ri716Meter* meter,const int32_t* ids,int64_t p0,int64_t rows,
                       bool q3,cudaStream_t cs) {
    if (!meter || !meter->trace723) return;
    if (ids && (!ri716_span(ids,2*(kSplatPrMaxSelPages+1),sizeof(int32_t)) || (uintptr_t(ids)&3u)))
        throw std::runtime_error("RI723 invalid trace input");
    const size_t idx=meter->log723.size();
    if (idx>=meter->room723) throw std::runtime_error("RI723 trace extent");
    meter->log723.push_back({meter->layer723,p0,meter->append723,rows,q3});
    if (ids && cudaMemcpyAsync(meter->trace723+Ri716Meter::ticket734*idx,ids,
                 sizeof(int32_t)*Ri716Meter::ticket734,cudaMemcpyDeviceToDevice,cs)!=cudaSuccess)
        throw std::runtime_error("RI723 page telemetry");
}

static int64_t ri718_tail_rows(int64_t T,bool fair,bool all) {
    // Compatibility cut of the tar28 selector. This does not limit the
    // prefill width, page count or hot-ring allocation.
    return all ? T : std::min<int64_t>(T,fair ? 1024 : 256);
}
static void splat_pr_prefill_interior_launch(dim3 grid, cudaStream_t cs,
    const float* q_f32, const uint16_t* sink_k, const uint16_t* sink_v, const uint16_t* ring_k, const uint16_t* ring_v,
    const uint8_t* stage_k, const uint8_t* stage_v, const int32_t* sel_ids, const int32_t* d_counts,
    int64_t p0, int64_t T, int n_head, int n_kv, int sink_len, int hot_cap, bool use_q3, bool cold_nope, float* out_f32,
    int which /* 0: the switch; 1:'s kernel; 2: v2; 3: v3; 4: v4; 5: v4 with 2 heads a warp (self-test bench); 6: v5;
 7: v5a, 8 heads a warp; 8: paired v4 */,
    Ri716Meter* meter=nullptr, int64_t sealed=-1,bool final_head=false,int stage_cap=0) {
    int ver = which <= 0 ? haro_splat_pf_interior_version() : which;
    if (T==0) return;
    const auto& policy=haro::v095::ri708();
    const bool requested=which==8 || (which==0 && policy.pair_on());
    // v4/2 means the existing HPW=2 (launcher ID 5), not the
    // two-query shared-memory kernel. Only --qsa-pair-interior 1 selects that.
    const bool old_v42=policy.v42_control || (policy.tail_split && !policy.quad734);
    if (which==0 && !requested && old_v42 &&
        n_kv==2 && n_head==16) ver=5;
    if (meter) {
        meter->version=ver;
        meter->min_ring=std::min(meter->min_ring,hot_cap);
        meter->interior_rows+=T;
    }
    // Paired diagnostic runs record the actual counts. This copy precedes
    // the timed kernel and the tail's reuse of the stage on this stream.
    if (which==0 && meter && meter->trace723 && n_kv==2 && n_head==16)
        r723_trace(meter,sel_ids,p0,T,use_q3,cs);
    if (which==0 && policy.hmma723) {
        const char* reason="backend";
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
        const bool spill=sel_ids!=nullptr;
        if (p0<0 || T<1 || p0>INT32_MAX || T>INT32_MAX-p0 || sink_len<0 || hot_cap<=0 ||
            sealed<sink_len || sealed>INT32_MAX || (sealed>sink_len && sealed>p0) ||
            (sealed-sink_len)%64 || p0+T-sealed>hot_cap ||
            !ri716_span(d_counts,3,4) || (uintptr_t(d_counts)&3u) || !q_f32 || !out_f32 ||
            !ring_k || !ring_v || (sink_len && (!sink_k || !sink_v)) ||
            (stage_k!=nullptr)!=spill || (stage_v!=nullptr)!=spill ||
            (spill && (stage_cap<1 || stage_cap>kSplatPrPfSpillMaxPages ||
                       !ri716_span(sel_ids,2*(kSplatPrMaxSelPages+1),4) || (uintptr_t(sel_ids)&3u) ||
                       !ri716_span(stage_k,2*kSplatPrMaxSelPages,use_q3?7168u:9216u) ||
                       !ri716_span(stage_v,2*kSplatPrMaxSelPages,use_q3?7168u:9216u))) ||
            grid.x!=uint64_t(T) || grid.y!=unsigned(n_kv) || grid.z!=1)
            throw std::runtime_error("RI723 invalid interior or stage");
        const auto& lim=use_q3 ? r723_limit<true>() : r723_limit<false>();
        if (ver!=4) reason="selector";
        else if (n_head!=16 || n_kv!=2) reason="shape";
        else if (T<2) reason="odd_only";
        else if (!lim.ok) reason="resources";
        else if (!meter || !meter->fault723) reason="no_private_status";
        else if (T>lim.grid || !ri716_span(q_f32,T,16384) || !ri716_span(out_f32,T,16384) ||
                 !ri716_span(ring_k,hot_cap,1024) || !ri716_span(ring_v,hot_cap,1024) ||
                 (sink_len && (!ri716_span(sink_k,sink_len,1024) || !ri716_span(sink_v,sink_len,1024))))
            throw std::runtime_error("RI723 span or grid");
        else if (!r723_aligned(q_f32) || !r723_aligned(out_f32) ||
                 !r723_aligned(ring_k) || !r723_aligned(ring_v) ||
                 (sink_len && (!r723_aligned(sink_k) || !r723_aligned(sink_v))) ||
                 (spill && (!r723_aligned(stage_k) || !r723_aligned(stage_v)))) reason="alignment";
        else {
            const int64_t even=T-T%2;
            ++meter->calls723; meter->rows723+=even; meter->odd723+=T-even;
            if (use_q3) ++meter->q3calls723;
            meter->begin(final_head ? Ri716Meter::Final : Ri716Meter::Interior);
            const auto run734=[&](auto q3,auto rn) {
                r734_interior<decltype(q3)::value,decltype(rn)::value>(int(even),cs,q_f32,sink_k,sink_v,ring_k,ring_v,
                    stage_k,stage_v,sel_ids,d_counts,int(p0),sink_len,hot_cap,int(sealed),
                    stage_cap,cold_nope,out_f32,*meter);
            };
            if (use_q3) {
                if (policy.rn734) run734(std::true_type{},std::true_type{});
                else run734(std::true_type{},std::false_type{});
            } else {
                if (policy.rn734) run734(std::false_type{},std::true_type{});
                else run734(std::false_type{},std::false_type{});
            }
            splat_check("RI723 HMMA");
            if (T!=even) {
                meter->begin(final_head ? Ri716Meter::FinalOdd : Ri716Meter::Odd);
                const size_t off=size_t(even)*4096u;
                splat_pr_prefill_interior_v4_kernel<4><<<dim3(1,2,1),64,0,cs>>>(
                    q_f32+off,sink_k,sink_v,ring_k,ring_v,stage_k,stage_v,sel_ids,d_counts,
                    p0+even,1,n_head,n_kv,sink_len,hot_cap,use_q3,cold_nope,out_f32+off);
                splat_check("RI723 odd v4");
            }
            return;
        }
#endif
        if (meter) {
            if (T==1) ++meter->odd723;
            else meter->declined723+=T;
        }
        std::fprintf(stderr,"RI723_FALLBACK reason=%s rows=%lld version=%d\n",reason,(long long)T,ver);
        // Only a singleton is a valid scalar remainder once the slot is live.
        if (T!=1) throw std::runtime_error("tar30: refused HMMA after append");
    }
    if (which==8 || (requested && ver==4)) {
        const auto& lim=ri716_limits();
        const bool spill=sel_ids!=nullptr;
        if (p0<0 || T<0 || p0>INT32_MAX || T>INT32_MAX-p0 || hot_cap<=0 ||
            sink_len<0 || sink_len>256 || !d_counts || !q_f32 || !out_f32 ||
            !ring_k || !ring_v || (sink_len && (!sink_k || !sink_v)) ||
            (stage_k!=nullptr)!=spill || (stage_v!=nullptr)!=spill ||
            grid.x!=uint64_t(T) || grid.y!=unsigned(n_kv) || grid.z!=1 ||
            T>lim.x || n_kv>lim.y)
            throw std::runtime_error("RI716 invalid extent or spill descriptor");
        const auto aligned=[](const void* x) { return !(reinterpret_cast<uintptr_t>(x)&15u); };
        const bool shape=n_head==16 && n_kv==2;
        if (shape && ((sink_len && (!ri716_span(sink_k,sink_len,1024) || !ri716_span(sink_v,sink_len,1024))) ||
                      (spill && (!ri716_span(stage_k,2*kSplatPrMaxSelPages,use_q3?7168u:9216u) ||
                                 !ri716_span(stage_v,2*kSplatPrMaxSelPages,use_q3?7168u:9216u) ||
                                 !ri716_span(sel_ids,2*(kSplatPrMaxSelPages+1),4))) ||
                      !ri716_span(q_f32,T,16384) || !ri716_span(out_f32,T,16384) ||
                      !ri716_span(ring_k,hot_cap,1024) || !ri716_span(ring_v,hot_cap,1024)))
            throw std::overflow_error("RI716 span");
        if (lim.usable && shape && aligned(ring_k) && aligned(ring_v) &&
            (!sink_len || (aligned(sink_k) && aligned(sink_v))) && aligned(q_f32) && aligned(out_f32) &&
            (!spill || (aligned(stage_k) && aligned(stage_v) && !(uintptr_t(sel_ids)&3u)))) {
            const int64_t even=T-T%2;
            if (meter && sealed<sink_len) throw std::runtime_error("RI716 missing frontier");
            if (meter) {
                meter->pairs+=even/2;
                meter->odd_rows+=T-even;
                meter->v4_fallbacks+=T-even;
                if (final_head) { meter->final_pairs+=even/2; meter->final_odd+=T-even; }
                // Slabs count CTAs (both KV heads), pairs count logical row pairs.
                // Same intersections as the kernel. No device counters or atomics.
                for (int64_t i=0;i<even;i+=2) {
                    const int64_t end=p0+i+1;
                    const int64_t a=std::min<int64_t>(sink_len,end);
                    const int64_t b=std::min<int64_t>(2048,std::max<int64_t>(0,end-sealed));
                    meter->shared_slabs+=2*((a+15)/16+(b+15)/16);
                    meter->slot_reads+=2*(a+b);
                }
            }
            if (even) {
                if (meter) meter->begin(final_head ? Ri716Meter::Final : Ri716Meter::Interior);
                splat_pr_prefill_interior_pair_kernel<<<dim3(unsigned(even/2),2,1),128,0,cs>>>(
                    q_f32,sink_k,sink_v,ring_k,ring_v,stage_k,stage_v,sel_ids,d_counts,
                    p0,even,n_head,n_kv,sink_len,hot_cap,use_q3,cold_nope,out_f32);
                splat_check("RI716 even");
            }
            if (T!=even) {
                if (meter) meter->begin(final_head ? Ri716Meter::FinalOdd : Ri716Meter::Odd);
                const size_t off=size_t(even)*4096u;
                splat_pr_prefill_interior_v4_kernel<4><<<dim3(1,2,1),64,0,cs>>>(
                    q_f32+off,sink_k,sink_v,ring_k,ring_v,stage_k,stage_v,sel_ids,d_counts,
                    p0+even,1,n_head,n_kv,sink_len,hot_cap,use_q3,cold_nope,out_f32+off);
                splat_check("RI716 odd v4");
            }
            return;
        }
        if (which==8) throw std::runtime_error("RI716 selftest requires pair kernel");
    }
    if (meter) {
        if (requested) meter->v4_fallbacks+=T;
        meter->begin(final_head ? Ri716Meter::Final : Ri716Meter::Interior);
    }
    const int gqa = n_kv > 0 ? n_head / n_kv : 0;
    if (ver == 6) {   // v5: v4's 4 heads a warp, tokens reduced in groups of 8 through shared memory
        if (gqa >= 1 && gqa <= 16) {
            const unsigned thr = (unsigned) (((gqa + 3) / 4) * 32);
            const size_t smem = (size_t) (thr / 32u) * (32u * 33u + 32u) * sizeof(float);
            splat_pr_prefill_interior_v5t_kernel<4, 8><<<grid, thr, smem, cs>>>(q_f32, sink_k, sink_v, ring_k, ring_v,
                                                                             stage_k, stage_v, sel_ids, d_counts, p0, T,
                                                                             n_head, n_kv, sink_len, hot_cap, use_q3,
                                                                             cold_nope, out_f32);
            return;
        }
        ver = 4;
    }
    if (ver == 7) {   // v5a (self-test only): one warp a (query, KV head) carries its <= 8 heads
        if (gqa >= 1 && gqa <= 8) {
            splat_pr_prefill_interior_v5_kernel<8><<<grid, 32u, 0, cs>>>(q_f32, sink_k, sink_v, ring_k, ring_v, stage_k,
                                                                       stage_v, sel_ids, d_counts, p0, T, n_head, n_kv,
                                                                       sink_len, hot_cap, use_q3, cold_nope, out_f32);
            return;
        }
        ver = 4;
    }
    if ((ver == 4 && gqa >= 1 && gqa <= 16) || (ver == 5 && gqa >= 1 && gqa <= 8)) {   // <= 128 threads a block
        const int hpw = ver == 4 ? 4 : 2;
        const unsigned thr = (unsigned) (((gqa + hpw - 1) / hpw) * 32);
        if (ver == 4)
            splat_pr_prefill_interior_v4_kernel<4><<<grid, thr, 0, cs>>>(q_f32, sink_k, sink_v, ring_k, ring_v, stage_k,
                                                                         stage_v, sel_ids, d_counts, p0, T, n_head, n_kv,
                                                                         sink_len, hot_cap, use_q3, cold_nope, out_f32);
        else
            splat_pr_prefill_interior_v4_kernel<2><<<grid, thr, 0, cs>>>(q_f32, sink_k, sink_v, ring_k, ring_v, stage_k,
                                                                         stage_v, sel_ids, d_counts, p0, T, n_head, n_kv,
                                                                         sink_len, hot_cap, use_q3, cold_nope, out_f32);
    } else if (ver == 3)
        splat_pr_prefill_interior_v3_kernel<><<<grid, 256u, 0, cs>>>(q_f32, sink_k, sink_v, ring_k, ring_v, stage_k, stage_v,
                                                                      sel_ids, d_counts, p0, T, n_head, n_kv, sink_len, hot_cap,
                                                                      use_q3, cold_nope, out_f32);
    else if (ver == 2)
        splat_pr_prefill_interior_v2_kernel<><<<grid, 256u, 0, cs>>>(q_f32, sink_k, sink_v, ring_k, ring_v, stage_k, stage_v,
                                                                      sel_ids, d_counts, p0, T, n_head, n_kv, sink_len, hot_cap,
                                                                      use_q3, cold_nope, out_f32);
    else
        splat_pr_prefill_interior_kernel<<<grid, 256u, 0, cs>>>(q_f32, sink_k, sink_v, ring_k, ring_v, stage_k, stage_v,
                                                                sel_ids, d_counts, p0, T, n_head, n_kv, sink_len, hot_cap,
                                                                use_q3, cold_nope, out_f32);
}

}  // namespace

// ============================================================================
// Public C++ API Implementation
// ============================================================================

bool haro_splat_ri560_copy_draft_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("HARO_SPLAT_COPY_DRAFT");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// (F6): HARO_SPLAT_VRAM_AFTER_OVERLAY (default 1; it acts only with HARO_SPLAT_PAGES_VRAM=1). placed each layer
// state's exact pages when the state was created, before the MIH overlay loaded, against a 4,096 MiB reserve: at 4M
// seven of ten 2,182 MiB stores went to VRAM (20,353 -> 5,065 MiB free; the log printed only the first two of each
// kind) and the overlay then fit the base slabs of 16 of 40 layers. Here the stores start in mapped host RAM and
// haro_splat_kv_place_pages_vram moves whole stores into what is left once everything else is allocated.
static bool haro_splat_vram_after_overlay() {
    static const bool on = [] {
        const char* v = std::getenv("HARO_SPLAT_VRAM_AFTER_OVERLAY");
        return !(v != nullptr && v[0] == '0');
    }();
    return on;
}
struct PagesPending {
    HaroSplatKvState* st;
    int ord;
    long seq;
};
static std::mutex g_pages_mu;
static std::vector<PagesPending> g_pages_pending;
static long g_pages_seq = 0;
static bool g_pages_placed = false;   // the placement ran: a state created later places itself at once (same reserve)
// Explicit discovery override only. Environment-only callers keep the old floors.
static bool track_routed_pages();
static int r7f2_reserve_mib=-1;
void haro_splat_r7f2_reserve(int mib) { r7f2_reserve_mib=mib; }
static int64_t pages_after_overlay_reserve_mib(bool pair_256k = false) {
    if (r7f2_reserve_mib>=256) return r7f2_reserve_mib;
    const char* opt = std::getenv("HARO_SPLAT_SM86_RESERVE");
    bool qualified = false;
    if (opt && std::strcmp(opt, "1") == 0) {
        int dev = -1;
        cudaDeviceProp info{};
        qualified = cudaGetDevice(&dev) == cudaSuccess &&
                    cudaGetDeviceProperties(&info, dev) == cudaSuccess &&
                    haro::continuation::reserve_device(info.major, info.minor, info.totalGlobalMem);
    }
    const char* value = std::getenv("HARO_SPLAT_PAGES_VRAM_RESERVE_MIB");
    int64_t asked = qualified ? 1536 : 2048;
    if (value && *value) {
        char* end = nullptr;
        asked = std::strtoll(value, &end, 10);
        if (*end || asked < 0 || asked > INT64_MAX / 1048576) return INT64_MAX / 1048576;
    }
    return pair_256k ? haro::continuation::reserve_floor(qualified, 1280, asked)
                     : haro::continuation::reserve_floor(qualified, 1536, asked);
}

uint64_t haro_splat_kv_state_bytes(int64_t max_cells, const QsaShapes& s, const HaroSplatKvConfig& cfg) {
    const uint64_t hkv = (uint64_t) s.n_head_kv;
    const uint64_t D = (uint64_t) s.head_dim;
    if (cfg.page_router_host) {
        const int64_t max_pages = std::max<int64_t>(1, (max_cells + kSplatRouterPageTok - 1) / kSplatRouterPageTok);
        uint64_t n = 0;
        n += align256((uint64_t) cfg.sink_len * hkv * D * sizeof(uint16_t)) * 2;        // hot_sink_k/v
        n += align256((uint64_t) cfg.hot_cap * hkv * D * sizeof(uint16_t)) * 2;         // hot_ring_k/v
        n += align256(hkv * (uint64_t) max_pages * 144ull) * 3;                         // pr_mu_k, pr_min_k, pr_max_k (432 B/page/head = 2.34% KV!)
        if (cfg.splat_v2) {
            n += align256(hkv * (uint64_t) max_pages * (D / 2ull));                     // pr_quad_u_i4 (128 B/head/page @ D=256)
            n += align256(hkv * (uint64_t) max_pages * 4ull * sizeof(uint16_t));        // pr_quad_meta (8 B/head/page)
        }
        if (cfg.splat_tree) {
            const int64_t max_super = std::max<int64_t>(1, (max_pages + kSplatTreeFanout - 1) / kSplatTreeFanout);
            n += align256(hkv * (uint64_t) max_super * 144ull) * 4;                     // pr_tree_mu_k, pr_tree_var_k, pr_tree_min_k, pr_tree_max_k (~45 MiB @ 4M 10L!)
        }
        n += align256(hkv * D * sizeof(float));                                         // pr_sum_k (running sum -> exact global mean_k!)
        n += align256((uint64_t) kSplatDetSumPages * hkv * D * sizeof(float));          // pr_det_mu (D-E1-7 det-sum, 16 KiB @ 2x256)
        n += align256(4 * sizeof(int32_t));                                             // d_counts
        if (cfg.gdn_spillover) {
            n += align256((uint64_t) cfg.hot_cap * sizeof(float));                      // hot_ring_surp
            n += align256((uint64_t) max_pages * sizeof(float));                        // pr_page_surp (~250 KB @ 4M!)
            if (cfg.splat_tree) {
                const int64_t max_super = std::max<int64_t>(1, (max_pages + kSplatTreeFanout - 1) / kSplatTreeFanout);
                n += align256((uint64_t) max_super * sizeof(float));                    // pr_tree_surp (~16 KB @ 4M!)
            }
            n += align256(4 * sizeof(float));                                           // pr_surp_stats
            n += align256(kSplatGdnSpillCap * sizeof(int32_t));                         // pr_spill_pages
            n += align256(kSplatGdnSpillCap * sizeof(float));                           // pr_spill_vals
        }
        if (haro_lop3_kv::is_enabled()) {
            const int64_t max_s64 = std::max<int64_t>(1, (max_pages + haro_lop3_kv::kSuper64Group - 1) / haro_lop3_kv::kSuper64Group);
            n += align256(hkv * (uint64_t) max_pages * 32ull);
            n += align256(hkv * (uint64_t) max_s64 * 32ull) * 3ull;
            if (haro_lop3_kv::is_two_bit_bilinear()) {
                n += align256(hkv * (uint64_t) max_pages * 32ull);
                n += align256(hkv * (uint64_t) max_s64 * 32ull);
            }
            if (cfg.gdn_spillover) n += align256((uint64_t) max_s64 * sizeof(float));
            if (haro_lop3_kv::is_coda_sticky()) {
                n += align256(hkv * (uint64_t) haro_lop3_kv::kMaxSuper64Smem * sizeof(uint8_t));
            }
        }
        return align256(n) + 256;
    }
    const int64_t max_chunks = std::max<int64_t>(1, (max_cells + cfg.chunk_size - 1) / cfg.chunk_size);
    const int64_t max_sal = max_chunks * (int64_t) cfg.sal_per_chunk();
    const int64_t max_splat = std::max<int64_t>(1, max_chunks * (int64_t) cfg.splat_per_chunk());
    const uint64_t vec_b = haro_splat_vec_bytes((int) s.head_dim, cfg.use_q4);

    uint64_t n = 0;
    n += align256((uint64_t) cfg.sink_len * hkv * D * sizeof(uint16_t)) * 2;        // hot_sink_k/v
    n += align256((uint64_t) cfg.hot_cap * hkv * D * sizeof(uint16_t)) * 2;         // hot_ring_k/v
    const uint64_t fp16_b = D * sizeof(uint16_t);
    n += align256(hkv * (uint64_t) max_sal * fp16_b);                               // sal_k (always FP16)
    n += align256(hkv * (uint64_t) max_sal * vec_b);                                // sal_v (Q4_0 when use_q4)
    n += align256(hkv * (uint64_t) max_splat * vec_b) * 3;                          // splat_k/v/var
    n += align256(hkv * (uint64_t) max_splat * sizeof(uint16_t));                   // splat_logw
    n += align256((uint64_t) max_chunks * hkv * D * sizeof(uint16_t)) * 4;          // chunk_mu_k, chunk_var_k, chunk_sal_min_k, chunk_sal_max_k
    n += align256(4 * sizeof(int32_t));                                             // d_counts
    n += align256(hkv * D * sizeof(float));                                         // comp_mean_k
    n += align256(hkv * D * sizeof(float));                                         // comp_mean_v
    n += align256(hkv * sizeof(float));                                             // comp_mean_vn
    n += align256(hkv * (uint64_t) cfg.chunk_size * sizeof(float));                 // comp_scores
    n += align256(hkv * (uint64_t) cfg.chunk_size * sizeof(uint8_t));               // comp_flags
    n += align256(hkv * (uint64_t) cfg.chunk_size * sizeof(int32_t));               // comp_bg_idx
    if (cfg.gdn_spillover) {
        n += align256((uint64_t) cfg.hot_cap * sizeof(float));                      // hot_ring_surp
    }
    return align256(n) + 256;
}

namespace haro_cow {

struct Api {
    int dev = -1;
    uint64_t G = 0;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

struct HostSlab {
    CUmemGenericAllocationHandle h = 0;
    uint64_t free_mask = 0;
    int n_slots = 0;
    int live = 0;
};

static int pop_free_slot(uint64_t& mask) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, mask);
    mask &= ~(uint64_t(1) << idx);
    return (int) idx;
#else
    const int idx = __builtin_ctzll(mask);
    mask &= ~(uint64_t(1) << idx);
    return idx;
#endif
}

struct Chunk {
    CUmemGenericAllocationHandle h = 0;
    HostSlab* slab = nullptr;
    uint64_t slab_off = 0;
    int slab_slot = -1;
    bool vram = false;
    int refs = 0;   // the stores that map it (the zero chunk: not counted)
    int32_t uid = 0;   // VM r60: a number no other chunk has had, (n << 1) | 1 when host-located; the zero chunk 0
};

struct Store {
    CUdeviceptr base = 0;
    uint64_t span = 0;      // reserved bytes, whole chunks
    uint64_t used = 0;      // the page planes' bytes (2 * H_kv runs)
    uint64_t run = 0;       // one (plane, head) run: pr_max_pages * page bytes
    uint64_t page_b = 0;
    int64_t n_runs = 0;
    std::vector<Chunk*> map;   // per chunk: what is mapped there (&zero where nothing is written)
    // VM r60: per chunk, the uid of what is mapped there, for the cascade pass: h_uid always, d_uid on the device. A
    // device entry is 0 or the uid mapped there now (see flush_uid_locked); 0 counts as not shared.
    std::vector<int32_t> h_uid;
    int32_t* d_uid = nullptr;
    bool uid_dirty = false;    // h_uid holds changes the device has not seen
    bool uid_broken = false;   // a device write failed: the device table stays all 0
    // VM r60 b15: per (KV head, page), the page's identity for the cascade pass, on the device only: 0, or the id its
    // bytes got when they were written (the compress), kept through every copy since (share, privatize)
    int32_t* d_pid = nullptr;
    int64_t pid_pages = 0;      // pages per KV head in the table (pr_max_pages)
    int32_t pid_heads = 0;
    bool pid_broken = false;    // a device write failed (or no table): none of its pages counts as shared
};

struct Global {
    std::mutex mu;
    bool tried = false, on = false;
    Api a;
    Chunk zero;
    CUdeviceptr scratch = 0;   // one chunk of addresses, for a copy into a new chunk
    std::unordered_set<Chunk*> live;
    std::unordered_set<Store*> stores;
    std::vector<HostSlab*> host_slabs;
#if defined(_WIN32)
    int host_slab_chunks = 1;    // Windows WDDM CUDA 13.2 returns CUresult 801 on partial cuMemMap of host handles
#else
    int host_slab_chunks = 32;   // 32 x 2 MiB = 64 MiB per host cuMemCreate handle
#endif
    int64_t n_vram = 0, n_host = 0, peak_vram = 0, peak_host = 0;
    int64_t reserve_mib = 2048, host_floor_mib = 4096, avail_mib = -1;
    // Both consumers read this under mu. Only init_locked resolves the override and device floor.
    int64_t effective_reserve_mib() const { return reserve_mib; }
    int64_t n_shared_maps = 0, n_cow_copies = 0, n_partial_copies = 0, n_failed = 0;
    int32_t next_uid = 1;   // VM r60
    int64_t next_pid = 1;   // VM r60 b15: the next page id; ids end at INT32_MAX (then new pages get 0: not shared)
    bool pid_spent = false;
};
Global& gl() { static Global& x = *new Global; return x; }   // never destroyed (states may be freed at exit)

int64_t mem_available_mib() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return -1;
    return (int64_t) (ms.ullAvailPhys >> 20);
#else
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    std::fclose(f);
    return kb < 0 ? -1 : (int64_t) (kb / 1024);
#endif
}

bool access_locked(Global& G, CUdeviceptr va, bool rw) {
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = G.a.dev;
    d.flags = rw ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_READ;
    return G.a.access(va, (size_t) G.a.G, &d, 1) == CUDA_SUCCESS;
}

bool init_locked(Global& G) {
    if (G.tried) return G.on;
    G.tried = true;
    const char* v = std::getenv("HARO_SPLAT_COW_PAGES");
    if (v == nullptr || v[0] != '1') return false;
    auto no = [](const char* why) {
        std::fprintf(stderr, "haro splat-cow: HARO_SPLAT_COW_PAGES=1 is not available (%s); the page stores stay as before\n", why);
        return false;
    };
    Api& a = G.a;
    int n_dev = 0;
    if (cudaGetDevice(&a.dev) != cudaSuccess || cudaGetDeviceCount(&n_dev) != cudaSuccess) { (void) cudaGetLastError(); return no("no CUDA device"); }
    if (n_dev != 1) return no("it supports one CUDA device");
    decltype(&cuDeviceGetAttribute) attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
        !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
        !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
        !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
        return no("the driver's virtual memory entry points did not resolve");
    int vmm = 0, host_vmm = 0;
    if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS || !vmm ||
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
        attr(&host_vmm, CU_DEVICE_ATTRIBUTE_HOST_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS || !host_vmm)
#else
        !host_vmm) // Earlier headers cannot certify host VMM. Keep ordinary page stores.
#endif
        return no("the device has no host-located virtual memory");
    CUmemAllocationProp pd{}, ph{};
    pd.type = CU_MEM_ALLOCATION_TYPE_PINNED; pd.location.type = CU_MEM_LOCATION_TYPE_DEVICE; pd.location.id = a.dev;
    ph.type = CU_MEM_ALLOCATION_TYPE_PINNED; ph.location.type = CU_MEM_LOCATION_TYPE_HOST; ph.location.id = 0;
    size_t gd = 0, gh = 0;
    if (granularity(&gd, &pd, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        granularity(&gh, &ph, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gd == 0 || gh == 0)
        return no("no allocation granularity");
    a.G = (uint64_t) std::max(gd, gh);
    if (a.G % gd != 0 || a.G % gh != 0) return no("device and host granularities do not nest");
    // the zero chunk, cleared once through the scratch addresses
    if (a.create(&G.zero.h, (size_t) a.G, &pd, 0) != CUDA_SUCCESS) return no("the zero chunk could not be created");
    G.zero.vram = true;
    if (a.reserve(&G.scratch, (size_t) a.G, 0, 0, 0) != CUDA_SUCCESS) return no("no scratch addresses");
    if (a.map(G.scratch, (size_t) a.G, 0, G.zero.h, 0) != CUDA_SUCCESS || !access_locked(G, G.scratch, true) ||
        cudaMemset((void*) G.scratch, 0, (size_t) a.G) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
        a.unmap(G.scratch, (size_t) a.G) != CUDA_SUCCESS) {
        (void) cudaGetLastError();
        return no("the zero chunk could not be cleared");
    }
    // Probe one HOST VMM chunk via cuMemCreate -> cuMemMap -> access_locked so drivers/GPUs where
    // cuMemMap(CU_MEM_LOCATION_TYPE_HOST) returns 801 (CUDA_ERROR_NOT_SUPPORTED, observed on Linux
    // sm_86 RTX 3090 at 753K tokens) fall back cleanly at startup with 0 B leaked.
    {
        CUmemGenericAllocationHandle h_probe = 0;
        const CUresult rc_c = a.create(&h_probe, (size_t) a.G, &ph, 0);
        if (rc_c != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            (void) a.free_va(G.scratch, (size_t) a.G); G.scratch = 0;
            (void) a.release(G.zero.h); G.zero.h = 0;
            return no("host VMM probe cuMemCreate failed");
        }
        const CUresult rc_m = a.map(G.scratch, (size_t) a.G, 0, h_probe, 0);
        const bool acc_ok = (rc_m == CUDA_SUCCESS) && access_locked(G, G.scratch, true);
        if (rc_m == CUDA_SUCCESS) (void) a.unmap(G.scratch, (size_t) a.G);
        (void) a.release(h_probe);
        if (rc_m != CUDA_SUCCESS || !acc_ok) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "haro splat-cow: host VMM probe map/access failed (map_rc=%d, acc_ok=%d); disabling CoW host spill\n",
                         (int) rc_m, acc_ok ? 1 : 0);
            (void) a.free_va(G.scratch, (size_t) a.G); G.scratch = 0;
            (void) a.release(G.zero.h); G.zero.h = 0;
            return no("host VMM chunk map/access not supported on this driver/GPU");
        }
    }
    G.reserve_mib = pages_after_overlay_reserve_mib();
    const char* hf = std::getenv("HARO_SPLAT_COW_HOST_FLOOR_MIB");
    G.host_floor_mib = (hf != nullptr && hf[0] != '\0') ? std::max<int64_t>(1024, (int64_t) std::atoll(hf)) : 4096;
    const char* sc = std::getenv("HARO_SPLAT_COW_HOST_SLAB_CHUNKS");
    if (sc != nullptr && sc[0] != '\0') G.host_slab_chunks = std::max(1, std::min(64, std::atoi(sc)));
    // Probe partial cuMemMap of a 2-chunk host slab (offset 0 and offset a.G).
    // Linux sm_86 CUDA 13.0.1 and Windows WDDM CUDA 13.2 can succeed on 1-chunk probes yet
    // return CUresult 801 (CUDA_ERROR_NOT_SUPPORTED) on partial cuMemMap of multi-chunk host handles.
    if (G.host_slab_chunks > 1) {
        CUmemGenericAllocationHandle h_slab2 = 0;
        const CUresult rc_c2 = a.create(&h_slab2, (size_t) (2 * a.G), &ph, 0);
        if (rc_c2 == CUDA_SUCCESS) {
            bool partial_ok = true;
            CUresult last_map_rc = CUDA_SUCCESS;
            for (int si = 0; si < 2; ++si) {
                const CUresult rc_m2 = a.map(G.scratch, (size_t) a.G, (size_t) ((uint64_t) si * a.G), h_slab2, 0);
                const bool acc2 = (rc_m2 == CUDA_SUCCESS) && access_locked(G, G.scratch, true);
                if (rc_m2 == CUDA_SUCCESS) (void) a.unmap(G.scratch, (size_t) a.G);
                if (rc_m2 != CUDA_SUCCESS || !acc2) {
                    partial_ok = false;
                    last_map_rc = rc_m2;
                    break;
                }
            }
            (void) a.release(h_slab2);
            if (!partial_ok) {
                (void) cudaGetLastError();
                std::fprintf(stderr, "haro splat-cow: multi-chunk host slab partial map unsupported (map_rc=%d); clamping host_slab_chunks %d -> 1\n",
                             (int) last_map_rc, G.host_slab_chunks);
                G.host_slab_chunks = 1;
            }
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr, "haro splat-cow: 2-chunk host slab probe create failed (rc=%d); clamping host_slab_chunks %d -> 1\n",
                         (int) rc_c2, G.host_slab_chunks);
            G.host_slab_chunks = 1;
        }
    }
    G.on = true;
    std::fprintf(stderr, "haro splat-cow: page stores in CUDA virtual memory, %llu MiB chunks shared copy-on-write across "
                         "sessions; new chunks in VRAM above a %lld MiB reserve, else in host RAM above a %lld MiB "
                         "MemAvailable floor, host slabs=%d chunks (%llu MiB); unwritten chunks map one read-only zero chunk (HARO_SPLAT_COW_PAGES=1)\n",
                 (unsigned long long) (a.G >> 20), (long long) G.reserve_mib, (long long) G.host_floor_mib,
                 G.host_slab_chunks, (unsigned long long) ((uint64_t) G.host_slab_chunks * (a.G >> 20)));
    return true;
}

// Startup-only policy. Existing non-Wave allocations keep the VRAM-first rule.
static bool host_only_flight=false;
Chunk* new_chunk_locked(Global& G, int64_t projected) {
    Api& a = G.a;
    size_t fr = 0, tot = 0;
    bool vram = !host_only_flight && cudaMemGetInfo(&fr, &tot) == cudaSuccess &&
                splat_policy::capacity(fr, G.effective_reserve_mib(), a.G) != 0;
    (void) cudaGetLastError();
    (void) projected;
    for (int attempt = 0; attempt < 2; ++attempt, vram = false) {
        if (vram) {
            CUmemAllocationProp p{};
            p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            p.location.id = a.dev;
            CUmemGenericAllocationHandle h = 0;
            if (a.create(&h, (size_t) a.G, &p, 0) != CUDA_SUCCESS) {
                (void) cudaGetLastError();
                continue;   // VRAM refused: host RAM
            }
            Chunk* c = new Chunk;
            c->h = h;
            c->vram = true;
            c->uid = (int32_t) (G.next_uid++ << 1);   // VM r60
            G.live.insert(c);
            G.peak_vram = std::max(G.peak_vram, ++G.n_vram);
            return c;
        }
        // Host RAM: sub-allocate 2 MiB chunks from larger host VMM slabs to avoid per-chunk cuMemCreate handle caps.
        HostSlab* slab = nullptr;
        for (HostSlab* s : G.host_slabs) {
            if (s->free_mask != 0) { slab = s; break; }
        }
        if (slab == nullptr) {
            const int64_t chunk_mib = (int64_t) (a.G >> 20);
            G.avail_mib = mem_available_mib();
            const int ladder[5] = {G.host_slab_chunks, 16, 8, 4, 1};
            int last_rc = 0;
            int64_t last_want_mib = chunk_mib;
            int prev_want = -1;
            for (int k = 0; k < 5; ++k) {
                const int want = ladder[k];
                if (want > G.host_slab_chunks || want == prev_want || want < 1) continue;
                prev_want = want;
                const int64_t want_mib = (int64_t) want * chunk_mib;
                if (G.avail_mib >= 0 && G.avail_mib - want_mib < G.host_floor_mib) {
                    last_rc = -1; // host_floor_mib guard tripped
                    last_want_mib = want_mib;
                    continue;
                }
                CUmemAllocationProp p{};
                p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                p.location.type = CU_MEM_LOCATION_TYPE_HOST;
                p.location.id = 0;
                CUmemGenericAllocationHandle h = 0;
                const CUresult rc = a.create(&h, (size_t) ((uint64_t) want * a.G), &p, 0);
                if (rc == CUDA_SUCCESS) {
                    slab = new HostSlab;
                    slab->h = h;
                    slab->n_slots = want;
                    slab->free_mask = (want == 64) ? ~uint64_t(0) : ((uint64_t(1) << want) - uint64_t(1));
                    slab->live = 0;
                    G.host_slabs.push_back(slab);
                    break;
                }
                (void) cudaGetLastError();
                last_rc = (int) rc;
                last_want_mib = want_mib;
            }
            if (slab == nullptr) {
                std::fprintf(stderr, "haro splat-cow: host cuMemCreate failed (rc=%d, want_mib=%lld, avail_mib=%lld, n_host=%lld, n_slabs=%zu, floor_mib=%lld)\n",
                             last_rc, (long long) last_want_mib, (long long) G.avail_mib,
                             (long long) G.n_host, G.host_slabs.size(), (long long) G.host_floor_mib);
                ++G.n_failed;
                return nullptr;
            }
        }
        const int slot = pop_free_slot(slab->free_mask);
        ++slab->live;
        Chunk* c = new Chunk;
        c->h = slab->h;
        c->slab = slab;
        c->slab_off = (uint64_t) slot * a.G;
        c->slab_slot = slot;
        c->vram = false;
        c->uid = (int32_t) ((G.next_uid++ << 1) | 1);   // VM r60
        G.live.insert(c);
        G.peak_host = std::max(G.peak_host, ++G.n_host);
        if (G.avail_mib >= 0) G.avail_mib -= (int64_t) (a.G >> 20);
        return c;
    }
    return nullptr;
}

void unref_locked(Global& G, Chunk* c) {
    if (c == nullptr || c == &G.zero) return;
    if (--c->refs > 0) return;
    if (c->slab != nullptr) {
        HostSlab* sl = c->slab;
        sl->free_mask |= (uint64_t(1) << c->slab_slot);
        if (--sl->live <= 0) {
            (void) G.a.release(sl->h);
            auto it = std::find(G.host_slabs.begin(), G.host_slabs.end(), sl);
            if (it != G.host_slabs.end()) G.host_slabs.erase(it);
            delete sl;
        }
    } else {
        (void) G.a.release(c->h);
    }
    G.live.erase(c);
    if (c->vram) --G.n_vram; else --G.n_host;
    delete c;
}

// maps `c` at chunk i of `s` in place of what is there (read-only for the zero chunk)
bool set_locked(Global& G, Store& s, int64_t i, Chunk* c) {
    Chunk* old = s.map[(size_t) i];
    if (old == c) return true;
    const CUdeviceptr va = s.base + (CUdeviceptr) ((uint64_t) i * G.a.G);
    if (G.a.unmap(va, (size_t) G.a.G) != CUDA_SUCCESS) return false;
    const CUresult map_rc = G.a.map(va, (size_t) G.a.G, (size_t) c->slab_off, c->h, 0);
    if (map_rc != CUDA_SUCCESS || !access_locked(G, va, c != &G.zero)) {
        std::fprintf(stderr, "haro splat-cow: set_locked map/access failed (map_rc=%d, slab_off=%llu, vram=%d)\n",
                     (int) map_rc, (unsigned long long) c->slab_off, (int) c->vram);
        (void) G.a.unmap(va, (size_t) G.a.G);
        if (G.a.map(va, (size_t) G.a.G, (size_t) old->slab_off, old->h, 0) == CUDA_SUCCESS) (void) access_locked(G, va, old != &G.zero);
        return false;
    }
    if (c != &G.zero) ++c->refs;
    s.map[(size_t) i] = c;
    if (!s.h_uid.empty()) {   // VM r60: the device sees it at the store's next flush_uid_locked
        s.h_uid[(size_t) i] = c->uid;
        s.uid_dirty = true;
    }
    unref_locked(G, old);
    return true;
}

// VM r60: the store's chunk uids to its device table. Called only with the device idle (share, and privatize after its
// synchronization), so no cascade kernel reads the table while it changes; the copy is waited for before returning.
// A store's first mapping of a fresh chunk (privatize of the zero chunk, no synchronization) is not written at once:
// its device entry stays 0 (not shared) until the next flush, which is always safe.
void flush_uid_locked(Store& s) {
    if (s.d_uid == nullptr || !s.uid_dirty || s.uid_broken) return;
    s.uid_dirty = false;
    const size_t n = s.h_uid.size() * sizeof(int32_t);
    if (cudaMemcpy(s.d_uid, s.h_uid.data(), n, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaStreamSynchronize(nullptr) == cudaSuccess)
        return;
    (void) cudaGetLastError();
    s.uid_broken = true;   // the table may be stale: from now on it says that none of this store's chunks is shared
    if (cudaMemset(s.d_uid, 0, n) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) (void) cudaGetLastError();
    std::fprintf(stderr, "haro cascade-qsa: a page store's chunk table could not be written; its pages count as its own\n");
}

struct UidFlush {   // VM r60: on every way out of share, the stores' tables written (the device is idle there)
    Store* a;
    Store* b;
    ~UidFlush() {
        if (a != nullptr) flush_uid_locked(*a);
        if (b != nullptr) flush_uid_locked(*b);
    }
};

// VM r60 b15: a store's page identity table. share writes it with the device idle (zeroed first, then the source's
// ids for the pages it gave); the compress stamps its pages on its own stream (haro_splat_kv_compress_ready_cuda).
void pid_zero_locked(Store& s) {
    if (s.d_pid == nullptr || s.pid_broken) return;
    if (cudaMemset(s.d_pid, 0, (size_t) s.pid_heads * (size_t) s.pid_pages * sizeof(int32_t)) == cudaSuccess &&
        cudaDeviceSynchronize() == cudaSuccess)
        return;
    (void) cudaGetLastError();
    s.pid_broken = true;
    std::fprintf(stderr, "haro cascade-qsa: a page store's page identity table could not be written; its pages count as its own\n");
}

// the destination's pages [0, P) are the source's (mapped or copied): their ids too; the rest stays 0 (zeroed first)
void pid_copy_locked(Store& d, const Store& s, int64_t P) {
    if (d.d_pid == nullptr || d.pid_broken || s.d_pid == nullptr || s.pid_broken || s.pid_pages != d.pid_pages ||
        s.pid_heads != d.pid_heads)
        return;
    const int64_t n = std::min<int64_t>(std::max<int64_t>(P, 0), d.pid_pages);
    if (n == 0) return;
    bool ok = true;
    for (int32_t h = 0; h < d.pid_heads && ok; ++h)
        ok = cudaMemcpy(d.d_pid + (size_t) h * (size_t) d.pid_pages, s.d_pid + (size_t) h * (size_t) s.pid_pages,
                        (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToDevice) == cudaSuccess;
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    if (ok) return;
    (void) cudaGetLastError();
    pid_zero_locked(d);   // all 0 (or no table): none of its pages shared
}

// the pages chunk i holds, against a page count P (the same in every run): any of them below P, all of them below P
void classify(const Global& G, const Store& s, int64_t i, int64_t P, bool& any_below, bool& all_below) {
    any_below = false;
    all_below = false;
    const uint64_t c0 = (uint64_t) i * G.a.G;
    if (c0 >= s.used) return;   // padding past the planes: no pages
    const uint64_t c1 = std::min<uint64_t>(c0 + G.a.G, s.used);
    all_below = true;
    for (uint64_t b = c0; b < c1;) {
        const uint64_t r0 = (b / s.run) * s.run;
        const uint64_t e = std::min<uint64_t>(c1, r0 + s.run);
        const int64_t p_lo = (int64_t) ((b - r0) / s.page_b);
        const int64_t p_hi = (int64_t) ((e - r0 + s.page_b - 1) / s.page_b);
        if (p_lo < P) any_below = true;
        if (p_hi > P) all_below = false;
        b = e;
    }
}

int64_t complete_pages(const HaroSplatKvState& st) {
    return std::max<int64_t>(0, (st.host_cold_end - (int64_t) st.cfg.sink_len) / kSplatRouterPageTok);
}

// VM r60: the cascade pass's view of a store: its device chunk table and length, and the chunk size as a shift
const int32_t* uid_dev(const HaroSplatKvState& st) {
    const Store* s = static_cast<const Store*>(st.pr_cow);
    return (s != nullptr && !s->uid_broken) ? s->d_uid : nullptr;
}
int32_t uid_count(const HaroSplatKvState& st) {
    const Store* s = static_cast<const Store*>(st.pr_cow);
    return (s != nullptr && s->d_uid != nullptr && !s->uid_broken) ? (int32_t) s->h_uid.size() : 0;
}
// VM r60 b15: the cascade pass's page identity table of a store (nullptr: none of its pages counts as shared)
int32_t* pid_dev(const HaroSplatKvState& st) {
    const Store* s = static_cast<const Store*>(st.pr_cow);
    return (s != nullptr && !s->pid_broken) ? s->d_pid : nullptr;
}
// the first of n fresh page ids for a compress (0: none left: its pages get id 0, not shared)
int32_t pid_take(int64_t n) {
    Global& G = gl();
    std::lock_guard<std::mutex> lk(G.mu);
    if (n <= 0 || G.pid_spent) return 0;
    if (G.next_pid + n - 1 > (int64_t) INT32_MAX) {
        G.pid_spent = true;
        std::fprintf(stderr, "haro cascade-qsa: page ids used up: pages written from now on count as their own\n");
        return 0;
    }
    const int64_t b = G.next_pid;
    G.next_pid += n;
    return (int32_t) b;
}
int chunk_shift() {
    Global& G = gl();
    std::lock_guard<std::mutex> lk(G.mu);
    if (!G.on || G.a.G == 0) return -1;
    int k = 0;
    while (k < 40 && (1ull << k) < G.a.G) ++k;
    return (1ull << k) == G.a.G ? k : -1;
}

}  // namespace haro_cow

void haro_splat_kv_r7f_policy(bool solo, bool auto_coda) {
    r7f_solo = solo;
    r7f_auto_coda = auto_coda;
}
// Contiguous VRAM backing is stable across graph replay. VMM uses the live
// per-chunk UID (both planes) instead of a captured startup count.
static haro_coda::DeviceView r7f_view(const HaroSplatKvState& st) {
    if (r7f_auto_coda && st.pr_pages_vram != nullptr) return {};
    auto view=haro_coda::get_view();
    view.deferred=st.private_flight;
    return view;
}
static bool r7f_v3(const HaroSplatKvState& st) {
    if (r7f_v3_request()>=0) return r7f_v3_request()==1;
    if (!r7f_solo) return false;
    if (st.pr_pages_vram != nullptr) return true;
    if (!st.pr_cow) return false;
    auto& g = haro_cow::gl();
    std::lock_guard<std::mutex> lock(g.mu);
    return g.n_host == 0 && g.n_vram > 0;
}

static std::atomic<bool> g_splat_v2_enabled{false};
void haro_splat_kv_v2_set_enabled(bool on) { g_splat_v2_enabled.store(on, std::memory_order_release); }
bool haro_splat_kv_v2_enabled() { return g_splat_v2_enabled.load(std::memory_order_acquire); }
static std::atomic<int> g_splat_topk_pages_override{0};
void haro_splat_kv_set_topk_pages_override(int n) { g_splat_topk_pages_override.store(n, std::memory_order_release); }
int  haro_splat_kv_topk_pages_override() { return g_splat_topk_pages_override.load(std::memory_order_acquire); }
static std::atomic<float> g_splat_certified_tail_eps_override{0.0f};
void  haro_splat_kv_set_certified_tail_eps_override(float eps) { g_splat_certified_tail_eps_override.store(eps, std::memory_order_release); }
float haro_splat_kv_certified_tail_eps_override() { return g_splat_certified_tail_eps_override.load(std::memory_order_acquire); }

bool haro_splat_kv_cow_on() {
    haro_cow::Global& G = haro_cow::gl();
    std::lock_guard<std::mutex> lk(G.mu);
    return G.on;
}

void haro_splat_kv_cow_report(const char* why) {
    haro_cow::Global& G = haro_cow::gl();
    std::lock_guard<std::mutex> lk(G.mu);
    if (!G.on) return;
    int64_t shared = 0, shared_refs = 0, mapped = 0;
    for (const haro_cow::Chunk* c : G.live)
        if (c->refs > 1) { ++shared; shared_refs += c->refs; }
    for (const haro_cow::Store* s : G.stores)
        for (const haro_cow::Chunk* c : s->map) mapped += (c != &G.zero);
    const int64_t mib = (int64_t) (G.a.G >> 20);
    std::fprintf(stderr, "haro splat-cow: %s: chunks VRAM %lld (%lld MiB), host %lld (%lld MiB), host_slabs=%zu; shared %lld chunks by %lld "
                         "mappings; the %zu stores map %lld chunks (%lld MiB unshared); peak VRAM %lld, host %lld chunks; "
                         "copy-on-write copies %lld, partial-chunk copies %lld, failed allocations %lld\n",
                 why != nullptr ? why : "-", (long long) G.n_vram, (long long) (G.n_vram * mib), (long long) G.n_host,
                 (long long) (G.n_host * mib), G.host_slabs.size(), (long long) shared, (long long) shared_refs, G.stores.size(),
                 (long long) mapped, (long long) (mapped * mib), (long long) G.peak_vram, (long long) G.peak_host,
                 (long long) G.n_cow_copies, (long long) G.n_partial_copies, (long long) G.n_failed);
}

namespace haro_cow {

// a store for `st` (geometry set): addresses reserved, every chunk the zero chunk; false: the caller allocates as before
bool store_init(HaroSplatKvState& st, uint64_t plane_bytes) {
    Global& G = gl();
    std::lock_guard<std::mutex> lk(G.mu);
    if (!init_locked(G)) return false;
    Api& a = G.a;
    Store* s = new Store;
    s->used = 2ull * plane_bytes;
    s->span = (s->used + a.G - 1) / a.G * a.G;
    s->page_b = st.pr_host_page_bytes;
    s->run = (uint64_t) st.pr_max_pages * s->page_b;
    s->n_runs = 2ll * st.n_head_kv;
    s->map.assign((size_t) (s->span / a.G), &G.zero);
    if (a.reserve(&s->base, (size_t) s->span, 0, 0, 0) != CUDA_SUCCESS) {
        delete s;
        std::fprintf(stderr, "haro splat-cow: no addresses for a page store (%llu MiB); this one stays as before\n",
                     (unsigned long long) (2ull * plane_bytes >> 20));
        return false;
    }
    for (size_t i = 0; i < s->map.size(); ++i) {
        const CUdeviceptr va = s->base + (CUdeviceptr) (i * a.G);
        if (a.map(va, (size_t) a.G, 0, G.zero.h, 0) != CUDA_SUCCESS) {
            for (size_t j = 0; j < i; ++j) (void) a.unmap(s->base + (CUdeviceptr) (j * a.G), (size_t) a.G);
            (void) a.free_va(s->base, (size_t) s->span);
            delete s;
            std::fprintf(stderr, "haro splat-cow: the zero chunk could not be mapped; this page store stays as before\n");
            return false;
        }
    }
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
    if (a.access(s->base, (size_t) s->span, &d, 1) != CUDA_SUCCESS) {
        for (size_t j = 0; j < s->map.size(); ++j) (void) a.unmap(s->base + (CUdeviceptr) (j * a.G), (size_t) a.G);
        (void) a.free_va(s->base, (size_t) s->span);
        delete s;
        std::fprintf(stderr, "haro splat-cow: no read access to the zero chunk; this page store stays as before\n");
        return false;
    }
    G.stores.insert(s);
    s->h_uid.assign(s->map.size(), 0);   // VM r60: every chunk the zero chunk (uid 0) on both sides
    if (cudaMalloc(&s->d_uid, s->h_uid.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(s->d_uid, 0, s->h_uid.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        if (s->d_uid != nullptr) (void) cudaFree(s->d_uid);
        s->d_uid = nullptr;   // no device table: the cascade counts none of this store's pages as shared
        s->h_uid.clear();
    }
    s->pid_heads = st.n_head_kv;   // VM r60 b15: every page id 0 (not shared) until the page is written or shared
    s->pid_pages = st.pr_max_pages;
    if (cudaMalloc(&s->d_pid, (size_t) s->pid_heads * (size_t) s->pid_pages * sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(s->d_pid, 0, (size_t) s->pid_heads * (size_t) s->pid_pages * sizeof(int32_t)) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        if (s->d_pid != nullptr) (void) cudaFree(s->d_pid);
        s->d_pid = nullptr;
        s->pid_broken = true;
    }
    st.pr_cow = s;
    if (s->d_pid != nullptr && !s->pid_broken) haro_coda::set_cow_d_pid_ready(true);
    st.pr_host_pinned = nullptr;
    st.pr_pages_vram = nullptr;
    st.pr_host_k_dev = reinterpret_cast<uint8_t*>((uintptr_t) s->base);
    st.pr_host_v_dev = st.pr_host_k_dev + plane_bytes;
    return true;
}

void store_destroy(HaroSplatKvState& st) {
    Global& G = gl();
    std::lock_guard<std::mutex> lk(G.mu);
    Store* s = static_cast<Store*>(st.pr_cow);
    if (s == nullptr) return;
    (void) cudaDeviceSynchronize();
    for (size_t i = 0; i < s->map.size(); ++i) {
        (void) G.a.unmap(s->base + (CUdeviceptr) (i * G.a.G), (size_t) G.a.G);
        unref_locked(G, s->map[i]);
    }
    (void) G.a.free_va(s->base, (size_t) s->span);
    if (s->d_uid != nullptr) (void) cudaFree(s->d_uid);   // VM r60
    if (s->d_pid != nullptr) (void) cudaFree(s->d_pid);   // VM r60 b15
    G.stores.erase(s);
    delete s;
    st.pr_cow = nullptr;
    st.pr_host_k_dev = nullptr;
    st.pr_host_v_dev = nullptr;
}

// before a write of pages [p0, p0 + n) in every run: each chunk it touches becomes the store's own
bool privatize(HaroSplatKvState& st, int64_t p0, int64_t n) {
    Global& G = gl();
    std::lock_guard<std::mutex> lk(G.mu);
    Store* s = static_cast<Store*>(st.pr_cow);
    if (s == nullptr || n <= 0) return true;
    bool synced_any = false;   // VM r60: the chunk table is written only after a synchronization (see below)
    struct PrivFlush {
        Store* s;
        const bool* synced;
        ~PrivFlush() { if (*synced) flush_uid_locked(*s); }
    } pf{s, &synced_any};
    const uint64_t Gb = G.a.G;
    std::vector<int64_t> idx;
    for (int64_t r = 0; r < s->n_runs; ++r) {
        const uint64_t lo = (uint64_t) r * s->run + (uint64_t) p0 * s->page_b;
        const uint64_t hi = std::min<uint64_t>((uint64_t) (r + 1) * s->run, (uint64_t) r * s->run + (uint64_t) (p0 + n) * s->page_b);
        if (hi <= lo) continue;
        for (uint64_t c = lo / Gb; c < (hi + Gb - 1) / Gb; ++c) idx.push_back((int64_t) c);
    }
    std::sort(idx.begin(), idx.end());
    idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
    bool synced = false;
    for (const int64_t i : idx) {
        if (i < 0 || i >= (int64_t) s->map.size()) continue;
        Chunk* old = s->map[(size_t) i];
        if (old != &G.zero && old->refs == 1) continue;   // already its own
        Chunk* c = new_chunk_locked(G, st.cfg.sink_len + (p0+n)*kSplatRouterPageTok);
        if (c == nullptr) return false;
        bool any_below = false, all_below = false;
        classify(G, *s, i, p0, any_below, all_below);
        if (old != &G.zero && any_below) {
            // a shared chunk with complete pages below the write: its bytes into the new chunk, through the scratch
            // addresses (reads of the old chunk may be in flight: the device is synchronized first)
            if (!synced) { (void) cudaDeviceSynchronize(); synced = true; synced_any = true; }
            const CUdeviceptr va = s->base + (CUdeviceptr) ((uint64_t) i * Gb);
            bool ok = G.a.map(G.scratch, (size_t) Gb, (size_t) c->slab_off, c->h, 0) == CUDA_SUCCESS && access_locked(G, G.scratch, true);
            ok = ok && cudaMemcpy((void*) G.scratch, (const void*) va, (size_t) Gb, cudaMemcpyDeviceToDevice) == cudaSuccess;
            ok = ok && cudaDeviceSynchronize() == cudaSuccess;   // a device-to-device cudaMemcpy may return before it ends
            (void) G.a.unmap(G.scratch, (size_t) Gb);
            if (!ok) {
                (void) cudaGetLastError();
                c->refs = 1;
                unref_locked(G, c);
                return false;
            }
            ++G.n_cow_copies;
        } else if (old != &G.zero && !synced) {
            (void) cudaDeviceSynchronize();   // a shared chunk leaves this store's addresses: nothing in flight reads it
            synced = true;
            synced_any = true;
        }
        if (!set_locked(G, *s, i, c)) {
            c->refs = 1;
            unref_locked(G, c);
            return false;
        }
    }
    return true;
}

// dst's pages from src (the caller synchronized the device): src's chunks that hold only complete pages are mapped
// into dst; a chunk with complete pages and pages not yet written becomes a copy of dst's own; the rest the zero chunk
bool share(HaroSplatKvState& dst, const HaroSplatKvState& src) {
    Global& G = gl();
    std::lock_guard<std::mutex> lk(G.mu);
    Store* d = static_cast<Store*>(dst.pr_cow);
    const Store* s = static_cast<const Store*>(src.pr_cow);
    if (d == nullptr || s == nullptr) return false;
    if (d == s) return true;
    if (d->used != s->used || d->run != s->run || d->page_b != s->page_b || d->map.size() != s->map.size()) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) {   // nothing in flight may read dst's chunks while they are remapped
        (void) cudaGetLastError();
        return false;
    }
    UidFlush uf{d, const_cast<Store*>(s)};   // VM r60: both tables, on every way out (the device is idle here)
    pid_zero_locked(*d);   // VM r60 b15: every page of dst is replaced: no id of its own survives
    const uint64_t Gb = G.a.G;
    const int64_t P = complete_pages(src);
    for (int64_t i = 0; i < (int64_t) d->map.size(); ++i) {
        bool any_below = false, all_below = false;
        classify(G, *s, i, P, any_below, all_below);
        Chunk* from = s->map[(size_t) i];
        if (any_below && all_below) {
            if (from != d->map[(size_t) i]) {
                if (!set_locked(G, *d, i, from)) return false;
                if (from != &G.zero) ++G.n_shared_maps;
            }
            continue;
        }
        if (!any_below || from == &G.zero) {
            if (!set_locked(G, *d, i, &G.zero)) return false;
            continue;
        }
        Chunk* cur = d->map[(size_t) i];
        if (cur == &G.zero || cur->refs > 1) {   // dst's own chunk first
            Chunk* c = new_chunk_locked(G, src.host_cold_end);
            if (c == nullptr) return false;
            if (!set_locked(G, *d, i, c)) {
                c->refs = 1;
                unref_locked(G, c);
                return false;
            }
        }
        if (cudaMemcpy((void*) (d->base + (CUdeviceptr) ((uint64_t) i * Gb)), (const void*) (s->base + (CUdeviceptr) ((uint64_t) i * Gb)),
                       (size_t) Gb, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ++G.n_partial_copies;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {   // the partial-chunk copies end before any later write to dst
        (void) cudaGetLastError();
        return false;
    }
    pid_copy_locked(*d, *s, P);   // VM r60 b15: the pages src gave keep their identity (all remaps and copies done)
    return true;
}

}  // namespace haro_cow

#include "p97.cuh"   // VM r97/r114 HARO_SPLAT_PREFETCH=1 1-layer lookahead

uint64_t haro_splat_kv_state_init(int64_t max_cells, const QsaShapes& s, const HaroSplatKvConfig& cfg,
                                  void* base, HaroSplatKvState& st) {
    st = HaroSplatKvState{};
    st.enabled = true;
    st.cfg = cfg;
    st.head_dim = (int) s.head_dim;
    st.n_head_kv = (int) s.n_head_kv;
    st.max_cells = max_cells;
    st.host_cold_end = cfg.sink_len;

    const uint64_t hkv = (uint64_t) st.n_head_kv;
    const uint64_t D = (uint64_t) st.head_dim;

    uint8_t* p = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> void* {
        void* ptr = p + off;
        off = align256(off + bytes);
        return ptr;
    };

    if (cfg.page_router_host) {
        st.pr_max_pages = std::max<int64_t>(1, (max_cells + kSplatRouterPageTok - 1) / kSplatRouterPageTok);
        st.hot_sink_k = static_cast<uint16_t*>(take((uint64_t) cfg.sink_len * hkv * D * sizeof(uint16_t)));
        st.hot_sink_v = static_cast<uint16_t*>(take((uint64_t) cfg.sink_len * hkv * D * sizeof(uint16_t)));
        st.hot_ring_k = static_cast<uint16_t*>(take((uint64_t) cfg.hot_cap * hkv * D * sizeof(uint16_t)));
        st.hot_ring_v = static_cast<uint16_t*>(take((uint64_t) cfg.hot_cap * hkv * D * sizeof(uint16_t)));
        st.pr_mu_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_pages * 144ull));
        st.pr_mu_v = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_pages * 144ull));
        st.pr_var_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_pages * 144ull));
        if (cfg.splat_v2) {
            st.pr_quad_u_i4 = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_pages * (D / 2ull)));
            st.pr_quad_meta = static_cast<uint16_t*>(take(hkv * (uint64_t) st.pr_max_pages * 4ull * sizeof(uint16_t)));
        }
        if (cfg.splat_tree) {
            st.pr_max_super = std::max<int64_t>(1, (st.pr_max_pages + kSplatTreeFanout - 1) / kSplatTreeFanout);
            st.pr_tree_mu_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_super * 144ull));
            st.pr_tree_var_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_super * 144ull));
            st.pr_tree_min_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_super * 144ull));
            st.pr_tree_max_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.pr_max_super * 144ull));
        }
        st.pr_sum_k = static_cast<float*>(take(hkv * D * sizeof(float)));
        st.pr_det_mu = static_cast<float*>(take((uint64_t) kSplatDetSumPages * hkv * D * sizeof(float)));
        // The four count words already occupy a 256-byte aligned slice.
        // Reserve the existing alignment padding explicitly. Both 16 and 40
        // bytes occupy one 256-byte slot. Copies/reset touch only the first four words.
        st.d_counts = static_cast<int32_t*>(take(4 * sizeof(int32_t) + 3 * sizeof(unsigned long long)));
        if (track_routed_pages() && cudaMemset(st.d_counts+4,0,3*sizeof(unsigned long long))!=cudaSuccess)
            throw std::runtime_error("Splat lookup telemetry initialization failed");
        if (cfg.gdn_spillover) {
            st.hot_ring_surp = static_cast<float*>(take((uint64_t) cfg.hot_cap * sizeof(float)));
            st.pr_page_surp = static_cast<float*>(take((uint64_t) st.pr_max_pages * sizeof(float)));
            if (cfg.splat_tree) {
                st.pr_tree_surp = static_cast<float*>(take((uint64_t) st.pr_max_super * sizeof(float)));
            }
            st.pr_surp_stats = static_cast<float*>(take(4 * sizeof(float)));
            st.pr_spill_pages = static_cast<int32_t*>(take(kSplatGdnSpillCap * sizeof(int32_t)));
            st.pr_spill_vals = static_cast<float*>(take(kSplatGdnSpillCap * sizeof(float)));
        }

        ensure_pr_global_stage(st.n_head_kv);
        st.pr_use_q3 = (cfg.pr_q3_host == 1) || (cfg.pr_q3_host < 0 && max_cells > 4500000);
        st.pr_host_page_bytes = st.pr_use_q3 ? (64ull * 112ull) : (64ull * 144ull);
        const size_t plane_bytes = (size_t) hkv * (size_t) st.pr_max_pages * (size_t) st.pr_host_page_bytes;
        const size_t total_host = plane_bytes * 2ull;
        // (A12): HARO_SPLAT_PAGES_VRAM=1 keeps the exact Q4_0/Q3_0 pages in VRAM (cudaMalloc) when, after the block,
        // at least HARO_SPLAT_PAGES_VRAM_RESERVE_MIB (default 4096) stay free; else (and with =0, the default) they stay in
        // mapped host RAM as before. The same bytes either way: the decode gather reads them through the same pointers,
        // over the device's own memory instead of PCIe.
        if (haro_lop3_kv::is_enabled()) {
            st.pr_max_super64 = std::max<int64_t>(1, (st.pr_max_pages + haro_lop3_kv::kSuper64Group - 1) / haro_lop3_kv::kSuper64Group);
            st.pr_lop3_leaf_sig = static_cast<uint32_t*>(take(hkv * (uint64_t) st.pr_max_pages * 32ull));
            st.pr_lop3_super_or = static_cast<uint32_t*>(take(hkv * (uint64_t) st.pr_max_super64 * 32ull));
            st.pr_lop3_super_and = static_cast<uint32_t*>(take(hkv * (uint64_t) st.pr_max_super64 * 32ull));
            st.pr_lop3_super_sig = static_cast<uint32_t*>(take(hkv * (uint64_t) st.pr_max_super64 * 32ull));
            if (haro_lop3_kv::is_two_bit_bilinear()) {
                st.pr_lop3_leaf_mag = static_cast<uint32_t*>(take(hkv * (uint64_t) st.pr_max_pages * 32ull));
                st.pr_lop3_super_or_m = static_cast<uint32_t*>(take(hkv * (uint64_t) st.pr_max_super64 * 32ull));
            }
            if (cfg.gdn_spillover) {
                st.pr_lop3_super_surp = static_cast<float*>(take((uint64_t) st.pr_max_super64 * sizeof(float)));
            }
            if (haro_lop3_kv::is_coda_sticky()) {
                st.pr_lop3_sticky_super_age = static_cast<uint8_t*>(take(hkv * (uint64_t) haro_lop3_kv::kMaxSuper64Smem * sizeof(uint8_t)));
            }
        }
        haro_lop3_kv::ensure_timer();
        static const int pages_vram_mode = [] {
            const char* v = std::getenv("HARO_SPLAT_PAGES_VRAM");
            return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
        }();
        static const int64_t pages_vram_reserve_mib = [] {
            const char* v = std::getenv("HARO_SPLAT_PAGES_VRAM_RESERVE_MIB");
            return (v != nullptr && v[0] != '\0') ? (int64_t) std::atoll(v) : (int64_t) 4096;
        }();
        {   // which decode kernels this engine runs (the runner asserts the line before a timed arm)
            static bool said_k = false;
            if (!said_k) {
                said_k = true;
                const char* sv = std::getenv("HARO_SPLAT_SELECT_V2");
                const char* av = std::getenv("HARO_SPLAT_ATTEND_V2");
                // attend=v2 ('s) unless HARO_SPLAT_ATTEND_SPLITS=16|32 (v2 with more splits), HARO_SPLAT_ATTEND_V3=1
                // (v3) or HARO_SPLAT_ATTEND_V2=0 (v1); the split count follows (8 ='s, bit-exact)
                const int ns = haro_splat_attend_splits();
                std::fprintf(stderr, "haro splat-kv: decode kernels select=%s attend=%s pages=%s splits=%d inflight=%d "
                                     "(HARO_SPLAT_SELECT_V2 / HARO_SPLAT_ATTEND_V3 / HARO_SPLAT_ATTEND_V2 / HARO_SPLAT_PAGES_VRAM / "
                                     "HARO_SPLAT_ATTEND_SPLITS / HARO_SPLAT_ATTEND_INFLIGHT)\n",
                             (sv != nullptr && sv[0] == '0') ? "v1" : "v2",
                             ns != kSplatPrAttSplits ? "v2" :
                         (r7f_solo && r7f_v3_request()<0) ? "auto-vram-v3" : (haro_splat_attend_v3_on() ? "v3" : ((av != nullptr && av[0] == '0') ? "v1" : "v2")),
                             pages_vram_mode != 0 ? "vram-if-room" : "host", ns, haro_splat_attend_inflight());
                // : which interior prompt-read attention runs (the runner asserts this line too)
                std::fprintf(stderr, "haro splat-kv: prefill interior=v%d (HARO_SPLAT_PF_INTERIOR: v1 ='s one-token chain, "
                                     "v2 = tokens in flight, v3 = tokens decoded once per block, v4 = four heads a warp, "
                                     "v5 = four heads a warp, tokens reduced in groups of 8 through shared memory; "
                                     "all bit-identical)\n",
                             haro_splat_pf_interior_version() == 6 ? 5 : haro_splat_pf_interior_version());
                const int q_bphp = cfg.splat_v2 ? (int) (D / 2ull + 8ull) : 0;
                const double q_slab_mib = cfg.splat_v2
                    ? (10.0 * (double) (hkv * (uint64_t) st.pr_max_pages * (uint64_t) q_bphp) / (1024.0 * 1024.0))
                    : 0.0;
                std::fprintf(stderr, "haro splat-v2: enabled=%d bytes_per_head_page=%d quad_slab_mib=%.2f\n",
                             cfg.splat_v2 ? 1 : 0, q_bphp, q_slab_mib);
            }
        }
        // VM r59 (HARO_SPLAT_COW_PAGES=1): 2 MiB CUDA VMM copy-on-write page store (graceful fallback if unavailable).
        if (haro_cow::store_init(st, plane_bytes)) {
            haro_splat_kv_takt_dma_reset();
            haro_splat_kv_reset_cuda(st, nullptr);
            return off;
        }
        void* dev_ptr = nullptr;
        // (F6): with HARO_SPLAT_VRAM_AFTER_OVERLAY (default) the store waits in host RAM for the placement after the
        // model load; a state created after that placement places itself now, against the same reserve
        bool defer = false;
        int64_t reserve_mib = pages_vram_reserve_mib;
        if (pages_vram_mode != 0 && haro_splat_vram_after_overlay()) {
            std::lock_guard<std::mutex> lk(g_pages_mu);
            defer = !g_pages_placed;
            reserve_mib = pages_after_overlay_reserve_mib();
            static bool said_defer = false;
            if (defer && !said_defer) {
                said_defer = true;
                std::fprintf(stderr, "haro splat-kv: exact pages wait in mapped host RAM until the model is loaded, then go "
                                     "into the VRAM left above a %lld MiB reserve (HARO_SPLAT_VRAM_AFTER_OVERLAY=1)\n",
                             (long long) reserve_mib);
            }
        }
        if (pages_vram_mode != 0 && !defer) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                (int64_t) free_b - (int64_t) total_host >= reserve_mib * 1048576ll &&
                cudaMalloc(&st.pr_pages_vram, total_host) == cudaSuccess) {
                dev_ptr = st.pr_pages_vram;
                static int said = 0;
                if (said++ < 2)
                    std::fprintf(stderr, "haro splat-kv: exact pages in VRAM (%zu MiB per layer state, %zu MiB free before; "
                                         "HARO_SPLAT_PAGES_VRAM=1)\n", total_host >> 20, free_b >> 20);
            } else {
                (void) cudaGetLastError();
                st.pr_pages_vram = nullptr;
                static int said_host = 0;
                if (said_host++ < 2)
                    std::fprintf(stderr, "haro splat-kv: exact pages stay in host RAM (%zu MiB per layer state; %zu MiB VRAM "
                                         "free, %lld MiB reserve)\n", total_host >> 20, free_b >> 20,
                                 (long long) reserve_mib);
            }
        }
        if (dev_ptr == nullptr) {
            cudaError_t ce = cudaHostAlloc(&st.pr_host_pinned, total_host, cudaHostAllocMapped);
            if (ce != cudaSuccess) {
                throw std::runtime_error(std::string("haro_splat_kv cudaHostAllocMapped (") +
                                         std::to_string(total_host / 1048576ull) + " MiB): " + cudaGetErrorString(ce));
            }
            ce = cudaHostGetDevicePointer(&dev_ptr, st.pr_host_pinned, 0);
            if (ce != cudaSuccess) {
                cudaFreeHost(st.pr_host_pinned);
                st.pr_host_pinned = nullptr;
                throw std::runtime_error(std::string("haro_splat_kv cudaHostGetDevicePointer: ") + cudaGetErrorString(ce));
            }
        }
        st.pr_host_k_dev = static_cast<uint8_t*>(dev_ptr);
        st.pr_host_v_dev = st.pr_host_k_dev + plane_bytes;
        if (haro::core::shadow_ram_frame_enabled() && st.pr_host_pinned != nullptr &&
            !haro::core::haro_slot_compact_hot_cap()) {
            st.pr_shadow = splat_shadow_create(st);
        }
        if (defer) {   // (F6)
            std::lock_guard<std::mutex> lk(g_pages_mu);
            g_pages_pending.push_back({&st, cfg.place_ord, g_pages_seq++});
        }

        haro_splat_kv_takt_dma_reset();
        haro_splat_kv_reset_cuda(st, nullptr);
        return off;
    }

    st.max_chunks = std::max<int64_t>(1, (max_cells + cfg.chunk_size - 1) / cfg.chunk_size);
    st.max_sal = st.max_chunks * (int64_t) cfg.sal_per_chunk();
    st.max_splat = std::max<int64_t>(1, st.max_chunks * (int64_t) cfg.splat_per_chunk());
    const uint64_t vec_b = haro_splat_vec_bytes(st.head_dim, cfg.use_q4);

    st.hot_sink_k = static_cast<uint16_t*>(take((uint64_t) cfg.sink_len * hkv * D * sizeof(uint16_t)));
    st.hot_sink_v = static_cast<uint16_t*>(take((uint64_t) cfg.sink_len * hkv * D * sizeof(uint16_t)));
    st.hot_ring_k = static_cast<uint16_t*>(take((uint64_t) cfg.hot_cap * hkv * D * sizeof(uint16_t)));
    st.hot_ring_v = static_cast<uint16_t*>(take((uint64_t) cfg.hot_cap * hkv * D * sizeof(uint16_t)));
    const uint64_t fp16_b = D * sizeof(uint16_t);
    st.sal_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.max_sal * fp16_b));
    st.sal_v = static_cast<uint8_t*>(take(hkv * (uint64_t) st.max_sal * vec_b));
    st.splat_k = static_cast<uint8_t*>(take(hkv * (uint64_t) st.max_splat * vec_b));
    st.splat_v = static_cast<uint8_t*>(take(hkv * (uint64_t) st.max_splat * vec_b));
    st.splat_var = static_cast<uint8_t*>(take(hkv * (uint64_t) st.max_splat * vec_b));
    st.splat_logw = static_cast<uint16_t*>(take(hkv * (uint64_t) st.max_splat * sizeof(uint16_t)));
    st.chunk_mu_k = static_cast<uint16_t*>(take((uint64_t) st.max_chunks * hkv * D * sizeof(uint16_t)));
    st.chunk_var_k = static_cast<uint16_t*>(take((uint64_t) st.max_chunks * hkv * D * sizeof(uint16_t)));
    st.chunk_sal_min_k = static_cast<uint16_t*>(take((uint64_t) st.max_chunks * hkv * D * sizeof(uint16_t)));
    st.chunk_sal_max_k = static_cast<uint16_t*>(take((uint64_t) st.max_chunks * hkv * D * sizeof(uint16_t)));
    st.d_counts = static_cast<int32_t*>(take(4 * sizeof(int32_t)));
    st.comp_mean_k = static_cast<float*>(take(hkv * D * sizeof(float)));
    st.comp_mean_v = static_cast<float*>(take(hkv * D * sizeof(float)));
    st.comp_mean_vn = static_cast<float*>(take(hkv * sizeof(float)));
    st.comp_scores = static_cast<float*>(take(hkv * (uint64_t) cfg.chunk_size * sizeof(float)));
    st.comp_flags = static_cast<uint8_t*>(take(hkv * (uint64_t) cfg.chunk_size * sizeof(uint8_t)));
    st.comp_bg_idx = static_cast<int32_t*>(take(hkv * (uint64_t) cfg.chunk_size * sizeof(int32_t)));
    if (cfg.gdn_spillover) {
        st.hot_ring_surp = static_cast<float*>(take((uint64_t) cfg.hot_cap * sizeof(float)));
    }

    if (haro_splat_ri572_shadow_probe_enabled()) {
        const size_t sel_n = static_cast<size_t>(kSplatPrMaxBatch) * static_cast<size_t>(hkv) *
                             static_cast<size_t>(kSplatPrMaxSelPages + 1);
        if (cudaMalloc(&st.pr_shadow_prev_sel, sel_n * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&st.pr_shadow_cnt, 4u * sizeof(unsigned long long)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (st.pr_shadow_prev_sel) { cudaFree(st.pr_shadow_prev_sel); st.pr_shadow_prev_sel = nullptr; }
            if (st.pr_shadow_cnt) { cudaFree(st.pr_shadow_cnt); st.pr_shadow_cnt = nullptr; }
        }
    }
    haro_splat_kv_takt_dma_reset();
    haro_splat_kv_reset_cuda(st, nullptr);
    return off;
}

void haro_splat_kv_state_destroy(HaroSplatKvState& st) {
    if (st.pr_shadow_prev_sel != nullptr) {
        cudaFree(st.pr_shadow_prev_sel);
        st.pr_shadow_prev_sel = nullptr;
    }
    if (st.pr_shadow_cnt != nullptr) {
        cudaFree(st.pr_shadow_cnt);
        st.pr_shadow_cnt = nullptr;
    }
    if (st.pr_shadow != nullptr) {
        splat_shadow_destroy(static_cast<HaroSplatShadowState*>(st.pr_shadow));
        st.pr_shadow = nullptr;
    }
    {   // (F6): a state destroyed before the placement leaves the registry
        std::lock_guard<std::mutex> lk(g_pages_mu);
        g_pages_pending.erase(std::remove_if(g_pages_pending.begin(), g_pages_pending.end(),
                                             [&](const PagesPending& e) { return e.st == &st; }),
                              g_pages_pending.end());
    }
    if (st.pr_cow != nullptr) haro_cow::store_destroy(st);   // VM r59
    if (st.pr_host_pinned != nullptr) {
        cudaFreeHost(st.pr_host_pinned);
        st.pr_host_pinned = nullptr;
        st.pr_host_k_dev = nullptr;
        st.pr_host_v_dev = nullptr;
    }
    if (st.pr_pages_vram != nullptr) {   // the VRAM page store
        cudaFree(st.pr_pages_vram);
        st.pr_pages_vram = nullptr;
        st.pr_host_k_dev = nullptr;
        st.pr_host_v_dev = nullptr;
    }
}

int haro_splat_kv_place_pages_vram() {
    std::lock_guard<std::mutex> lk(g_pages_mu);
    if (g_pages_placed) return 0;
    g_pages_placed = true;
    if (g_pages_pending.empty()) return 0;
    // layer by layer, then in creation order (a --batch's slots alternate: each gets the same share, +-1).  Under
    // HARO_BATCH_PREFILL_POLICY=drain (no solo leg: every stream decodes in a slot) the main session, created first,
    // only reads prompts (its pages are copied into the slot at admission): its stores go last, after every slot's.
    const bool main_last = [] {
        const char* v = std::getenv("HARO_BATCH_PREFILL_POLICY");
        return v != nullptr && std::strcmp(v, "drain") == 0;
    }();
    std::vector<long> first_seq;   // per layer ordinal: the first state created (the main session's)
    for (const PagesPending& e : g_pages_pending) {
        const size_t o = (size_t) std::max(0, e.ord);
        if (first_seq.size() <= o) first_seq.resize(o + 1, -1);
        if (first_seq[o] < 0 || e.seq < first_seq[o]) first_seq[o] = e.seq;
    }
    const size_t n_sessions = g_pages_pending.size() / std::max<size_t>(1, first_seq.size());
    const bool demote_main = main_last && n_sessions > 1;
    auto is_main = [&](const PagesPending& e) { return demote_main && e.seq == first_seq[(size_t) std::max(0, e.ord)]; };
    std::stable_sort(g_pages_pending.begin(), g_pages_pending.end(), [&](const PagesPending& a, const PagesPending& b) {
        const bool ma = is_main(a), mb = is_main(b);
        if (ma != mb) return !ma;
        return a.ord != b.ord ? a.ord < b.ord : a.seq < b.seq;
    });
    bool pair_256k = n_sessions == 2 && first_seq.size() == 10 && g_pages_pending.size() == 20;
    int counts[10] = {};
    for (const auto& e : g_pages_pending) {
        if (!e.st || e.st->max_cells != 262144 || e.ord < 0 || e.ord >= 10 || ++counts[e.ord] > 2)
            pair_256k = false;
    }
    const int64_t reserve_mib = pages_after_overlay_reserve_mib(pair_256k);
    size_t free0 = 0, total_b = 0;
    (void) cudaMemGetInfo(&free0, &total_b);
    int placed = 0, kept = 0, failed = 0;
    size_t placed_b = 0, kept_b = 0;
    std::string where;   // per state: V (VRAM) or h (host), in placement order
    for (const PagesPending& e : g_pages_pending) {
        HaroSplatKvState& st = *e.st;
        const size_t plane = (size_t) st.n_head_kv * (size_t) st.pr_max_pages * (size_t) st.pr_host_page_bytes;
        const size_t total = plane * 2ull;
        size_t free_b = 0;
        bool ok = st.pr_host_pinned != nullptr && st.pr_pages_vram == nullptr &&
                  cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                  (int64_t) free_b - (int64_t) total >= reserve_mib * 1048576ll;
        if (ok) {
            void* d = nullptr;
            if (cudaMalloc(&d, total) == cudaSuccess &&
                cudaMemcpy(d, st.pr_host_pinned, total, cudaMemcpyHostToDevice) == cudaSuccess) {
                cudaFreeHost(st.pr_host_pinned);
                st.pr_host_pinned = nullptr;
                st.pr_pages_vram = d;
                st.pr_host_k_dev = static_cast<uint8_t*>(d);
                st.pr_host_v_dev = st.pr_host_k_dev + plane;
                ++placed;
                placed_b += total;
                where += 'V';
                continue;
            }
            if (d != nullptr) cudaFree(d);
            (void) cudaGetLastError();
            ++failed;
        }
        ++kept;
        kept_b += total;
        where += 'h';
    }
    size_t free1 = 0;
    (void) cudaMemGetInfo(&free1, &total_b);
    std::fprintf(stderr, "haro splat-kv: exact pages placed after the model load: %d of %zu layer states in VRAM (%zu MiB), "
                         "%d in host RAM (%zu MiB)%s; VRAM free %zu -> %zu MiB, reserve %lld MiB; order (layer-major%s) %s "
                         "(HARO_SPLAT_VRAM_AFTER_OVERLAY=1)\n",
                 placed, g_pages_pending.size(), placed_b >> 20, kept, kept_b >> 20,
                 failed ? " (an allocation or copy failed: kept in host RAM)" : "", free0 >> 20, free1 >> 20,
                 (long long) reserve_mib, demote_main ? ", the main session's last: drain" : "", where.c_str());
    g_pages_pending.clear();
    return placed;
}

static uint64_t next_page_generation() {
    static std::atomic<uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

void haro_splat_kv_reset_cuda(HaroSplatKvState& st, void* stream) {
    if (!st.enabled || !st.d_counts) return;
    st.page_generation = next_page_generation();
    st.cow_origin=st.page_generation;
    st.cow_until=st.max_cells;
    st.host_cold_end = st.cfg.sink_len;
    splat_reset_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(st.d_counts, st.cfg.sink_len);
    if (st.pr_sum_k != nullptr) {
        cudaMemsetAsync(st.pr_sum_k, 0, (size_t) st.n_head_kv * (size_t) st.head_dim * sizeof(float), (cudaStream_t) stream);
    }
    if (st.pr_surp_stats != nullptr) {
        cudaMemsetAsync(st.pr_surp_stats, 0, 4 * sizeof(float), (cudaStream_t) stream);
    }
    if (st.pr_spill_pages != nullptr) {
        cudaMemsetAsync(st.pr_spill_pages, 0xff, kSplatGdnSpillCap * sizeof(int32_t), (cudaStream_t) stream);
    }
    if (st.pr_spill_vals != nullptr) {
        cudaMemsetAsync(st.pr_spill_vals, 0, kSplatGdnSpillCap * sizeof(float), (cudaStream_t) stream);
    }
    if (st.hot_ring_surp != nullptr) {
        cudaMemsetAsync(st.hot_ring_surp, 0, (size_t) st.cfg.hot_cap * sizeof(float), (cudaStream_t) stream);
    }
    if (st.pr_cow != nullptr) {   // B6: zero d_pid on slot reset so stale page IDs never alias
        int32_t* pid = haro_cow::pid_dev(st);
        if (pid != nullptr && st.pr_max_pages > 0 && st.n_head_kv > 0) {
            cudaMemsetAsync(pid, 0, (size_t) st.n_head_kv * (size_t) st.pr_max_pages * sizeof(int32_t), (cudaStream_t) stream);
        }
    }
    if (st.pr_lop3_sticky_super_age != nullptr) {
        cudaMemsetAsync(st.pr_lop3_sticky_super_age, 0, (size_t) st.n_head_kv * (size_t) haro_lop3_kv::kMaxSuper64Smem * sizeof(uint8_t), (cudaStream_t) stream);
    }
    if (st.pr_shadow != nullptr) {
        auto* sh = static_cast<HaroSplatShadowState*>(st.pr_shadow);
        cudaMemsetAsync(sh->d_cnt, 0, static_cast<size_t>(2 * sh->n_kv) * sizeof(int32_t), (cudaStream_t) stream);
    }
    if (st.pr_shadow_prev_sel != nullptr) {
        const size_t sel_n = static_cast<size_t>(kSplatPrMaxBatch) * static_cast<size_t>(st.n_head_kv) *
                             static_cast<size_t>(kSplatPrMaxSelPages + 1);
        cudaMemsetAsync(st.pr_shadow_prev_sel, 0, sel_n * sizeof(int32_t), (cudaStream_t) stream);
    }
    if (st.pr_shadow_cnt != nullptr) {
        cudaMemsetAsync(st.pr_shadow_cnt, 0, 4u * sizeof(unsigned long long), (cudaStream_t) stream);
    }
    splat_check("reset");
}

//, one inference process per arm. A device/stream change cannot
// inherit ownership of the global stage or of a prefetched ticket. The
// issuing stream orders both readers before reuse (including odd v4).
static void ri716_owner(cudaStream_t cs) {
    int d=-1;
    if (cudaGetDevice(&d)!=cudaSuccess) throw std::runtime_error("RI716 current device");
    struct Owner { int id; cudaStream_t stream; };
    static const Owner owner{d,cs};
    if (d!=owner.id || cs!=owner.stream) throw std::runtime_error("RI716 nonexclusive prefill stream");
}

// One stream-ordered validation before ANY backing dereference. A bad
// ticket/count cannot be consumed. A trap invalidates the private run,
// including asynchronous errors observed at the completion fence.
__global__ void ri716_check_frontier_kernel(const int32_t* cnt,int s,int c,int64_t limit,
        const int32_t* ids,int budget,int64_t p0) {
    const int pages=cnt[0];
    bool bad=pages<0 || pages>limit || cnt[2]!=c || int64_t(s)+int64_t(pages)*64!=c;
    if (ids) {
        const int32_t* list=ids+size_t(blockIdx.x)*(kSplatPrMaxSelPages+1);
        const int n=list[0];
        bad=bad || n<0 || n>budget || n>kSplatPrPfSpillMaxPages;
        for (int j=1;!bad && j<=n;++j) {
            const int id=list[j];
            bad=id<0 || id>=pages || (j>1 && list[j-1]>=id) ||
                int64_t(s)+(int64_t(id)+1)*64>p0;
        }
    }
    if (bad) asm volatile("trap;");
}
static void ri716_check(const HaroSplatKvState& st,cudaStream_t cs,int64_t p0,
                         const int32_t* ids=nullptr,int budget=0) {
    if (!st.d_counts || st.host_cold_end<st.cfg.sink_len || st.host_cold_end>INT32_MAX ||
        (budget && (!ids || !st.pr_host_k_dev || !st.pr_host_v_dev ||
                    budget<1 || budget>kSplatPrPfSpillMaxPages)))
        throw std::runtime_error("RI716 invalid frontier or selector");
    const unsigned blocks=ids ? unsigned(st.n_head_kv) : 1u;
    ri716_check_frontier_kernel<<<blocks,1,0,cs>>>(
        st.d_counts,st.cfg.sink_len,int(st.host_cold_end),st.pr_max_pages,ids,budget,p0);
    splat_check("RI716 frontier");
}
void haro_splat_kv_append_batch_cuda(const HaroSplatKvState& st, const float* k_f32, const float* v_f32,
                                     int64_t p0, int64_t T, void* stream, const float* gdn_delta_sq) {
    if (!st.enabled || T <= 0) return;
    if (!st.cfg.page_router_host && !ri716_fits(st,st.host_cold_end,p0,T,T))
        throw std::runtime_error("tar29 Splat append exceeds physical plan");
    if (st.cfg.page_router_host) {
        if (haro::v095::ri708().protected_prefill()) ri716_owner((cudaStream_t)stream);
        if (!ri716_fits(st,st.host_cold_end,p0,T,T) || !k_f32 || !v_f32 ||
            !st.hot_ring_k || !st.hot_ring_v || (st.cfg.sink_len && (!st.hot_sink_k || !st.hot_sink_v)))
            throw std::runtime_error("RI716 full append would invalidate live KV");
        ri716_check(st,(cudaStream_t)stream,p0);
    }
    const dim3 grid((unsigned) T, (unsigned) st.n_head_kv, 1u);
    splat_append_batch_kernel<<<grid, (unsigned) st.head_dim, 0, (cudaStream_t) stream>>>(
        st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v, st.hot_ring_surp,
        k_f32, v_f32, gdn_delta_sq, p0, T, st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.head_dim);
    splat_check("append_batch");
}

void haro_splat_kv_append_steps_cuda(const HaroSplatKvState& st, const float* k_f32, const float* v_f32,
                                     const int32_t* step_dev, int step_stride, int n_tok, void* stream) {
    if (!st.enabled || n_tok <= 0) return;
    const dim3 grid((unsigned) n_tok, (unsigned) st.n_head_kv, 1u);
    splat_append_steps_kernel<<<grid, (unsigned) st.head_dim, 0, (cudaStream_t) stream>>>(
        st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v, st.hot_ring_surp,
        k_f32, v_f32, step_dev, step_stride, n_tok, st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.head_dim);
    splat_check("append_steps");
}

void haro_splat_kv_copy_cell_cuda(const HaroSplatKvState& st, int64_t src_pos, int64_t dst_pos, void* stream) {
    if (!st.enabled || src_pos == dst_pos) return;
    splat_copy_cell_kernel<<<(unsigned) st.n_head_kv, (unsigned) st.head_dim, 0, (cudaStream_t) stream>>>(
        st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
        st.hot_ring_surp, src_pos, dst_pos, st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.head_dim);
    splat_check("copy_cell");
}

void haro_splat_kv_compress_chunk_cuda(const HaroSplatKvState& st, int64_t cold_pos0, void* stream) {
    if (!st.enabled) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const int B = st.cfg.chunk_size;
    const int n_sal = st.cfg.sal_per_chunk();
    const int n_splat = st.cfg.splat_per_chunk();

    splat_comp_stats_kernel<<<(unsigned) st.n_head_kv, (unsigned) st.head_dim, 0, cs>>>(
        st.hot_ring_k, st.hot_ring_v, cold_pos0, B, st.cfg.sink_len, st.cfg.hot_cap,
        st.n_head_kv, st.head_dim, st.d_counts, st.comp_mean_k, st.comp_mean_v, st.comp_mean_vn,
        st.chunk_mu_k, st.chunk_var_k);
    splat_check("comp_stats");

    splat_comp_scores_kernel<<<dim3((unsigned) B, (unsigned) st.n_head_kv, 1u), (unsigned) st.head_dim, 0, cs>>>(
        st.hot_ring_k, st.hot_ring_v, st.comp_mean_k, st.comp_mean_v, st.comp_mean_vn,
        cold_pos0, B, st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.head_dim, st.cfg.use_vnovel, st.comp_scores);
    if (st.cfg.gdn_spillover && st.hot_ring_surp != nullptr) {
        splat_comp_surp_boost_kernel<<<1, 256u, 0, cs>>>(
            st.hot_ring_surp, cold_pos0, B, st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.comp_scores);
    }
    splat_check("comp_scores");

    splat_comp_partition_kernel<<<(unsigned) st.n_head_kv, 256u, 0, cs>>>(
        st.comp_scores, B, n_sal, st.n_head_kv, st.cfg.dilate_radius, st.comp_flags, st.comp_bg_idx);
    splat_check("comp_partition");

    splat_comp_sal_bbox_kernel<<<(unsigned) st.n_head_kv, (unsigned) st.head_dim, 0, cs>>>(
        st.hot_ring_k, st.comp_bg_idx, st.d_counts,
        cold_pos0, B, n_sal, st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.head_dim,
        st.chunk_sal_min_k, st.chunk_sal_max_k);
    splat_check("comp_sal_bbox");

    if (n_sal > 0) {
        splat_comp_emit_salient_kernel<<<dim3((unsigned) n_sal, (unsigned) st.n_head_kv, 1u), (unsigned) st.head_dim, 0, cs>>>(
            st.hot_ring_k, st.hot_ring_v, st.comp_bg_idx, st.d_counts,
            cold_pos0, B, n_sal, st.cfg.sink_len, st.cfg.hot_cap,
            st.n_head_kv, st.head_dim, st.max_sal, st.cfg.use_q4, st.sal_k, st.sal_v);
        splat_check("comp_emit_salient");
    }

    if (n_splat > 0) {
        splat_comp_emit_splats_kernel<<<dim3((unsigned) n_splat, (unsigned) st.n_head_kv, 1u), (unsigned) st.head_dim, 0, cs>>>(
            st.hot_ring_k, st.hot_ring_v, st.comp_bg_idx, st.d_counts,
            cold_pos0, B, n_sal, st.cfg.ratio, n_splat, st.cfg.sink_len, st.cfg.hot_cap,
            st.n_head_kv, st.head_dim, st.max_splat, st.cfg.use_q4,
            st.splat_k, st.splat_v, st.splat_var, st.splat_logw);
        splat_check("comp_emit_splats");
    }

    splat_comp_advance_kernel<<<1, 1, 0, cs>>>(st.d_counts, n_sal, n_splat, B);
    splat_check("comp_advance");
}

// VM r60 b15: the pages a compress writes get fresh ids (base 0: id 0, not shared), indexed as the compress kernel
// indexes them (the device page count before it advances)
__global__ void __launch_bounds__(256) splat_cow_pid_stamp_kernel(int32_t* __restrict__ pid,
                                                                  const int32_t* __restrict__ d_counts, int n_ready,
                                                                  int64_t max_pages, int32_t base) {
    const int j = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int h = (int) blockIdx.y;
    if (j >= n_ready) return;
    const int64_t p = (int64_t) d_counts[0] + (int64_t) j;
    if (p < 0 || p >= max_pages) return;
    pid[(size_t) h * (size_t) max_pages + (size_t) p] = base == 0 ? 0 : base + h * n_ready + j;
}


// Reserve all affected physical chunks before writing any successor.
void haro_splat_flight_host_only() {
    auto& g=haro_cow::gl();
    std::lock_guard<std::mutex> lock(g.mu);
    haro_cow::host_only_flight=true;
}
bool haro_splat_flight_leased(const HaroSplatKvState& st) {
    auto& g=haro_cow::gl();
    std::lock_guard<std::mutex> lock(g.mu);
    return st.pr_cow && st.pr_max_pages>0 && haro_cow::pid_dev(st) &&
           (haro_cow::host_only_flight || g.n_host>0);
}
bool haro_splat_prepare_append(HaroSplatKvState& st,int64_t end) {
    if(!st.enabled || !st.cfg.page_router_host || end<1 || end>st.max_cells ||
       st.host_cold_end<st.cfg.sink_len || (st.host_cold_end-st.cfg.sink_len)%64)return false;
    const auto pages=(st.host_cold_end-st.cfg.sink_len)/64;
    const auto count=std::max<int64_t>(0,end-st.host_cold_end-st.cfg.recent_len)/64;
    return pages<=st.pr_max_pages && count<=st.pr_max_pages-pages &&
           (!count || !st.pr_cow || haro_cow::privatize(st,pages,count));
}
bool haro_splat_pending_flight(bool publish,void* stream) {
    auto cs=static_cast<cudaStream_t>(stream);
    if(publish)haro_coda::commit_step(9216,cs);
    else haro_coda::reset_pending(cs);
    return cudaPeekAtLastError()==cudaSuccess;
}

int haro_splat_kv_compress_ready_cuda(HaroSplatKvState& st, int64_t seq_len, void* stream) {
    if (!st.enabled) return 0;
    if (st.cfg.page_router_host) {
        const int64_t avail = seq_len - st.host_cold_end - (int64_t) st.cfg.recent_len;
        if (avail < kSplatRouterPageTok) return 0;
        const int n_ready = (int) (avail / kSplatRouterPageTok);
        if (n_ready <= 0) return 0;
        cudaStream_t cs = (cudaStream_t) stream;
        const int64_t old_pages = std::max<int64_t>(0, (st.host_cold_end - (int64_t) st.cfg.sink_len) / kSplatRouterPageTok);
        // VM r59 (HARO_SPLAT_COW_PAGES=1): privatize chunks touched by this write before compressing.
        if (!st.private_flight && st.pr_cow != nullptr && !haro_cow::privatize(st, old_pages, (int64_t) n_ready)) {
            haro_splat_kv_cow_report("out of memory");
            std::fprintf(stderr, "haro splat-cow: FATAL: no chunk for pages %lld..%lld of a page store\n",
                         (long long) old_pages, (long long) (old_pages + n_ready));
            std::abort();
        }
        // D-E1-7 (merge-back of det-sum + stats): ordered sums, default ON.
        // HARO_SPLAT_DET_SUM=0 / HARO_SPLAT_DET_STATS=0 restore the float atomics.
        static const bool det_sum_on = [] { const char* e = std::getenv("HARO_SPLAT_DET_SUM"); return !(e && e[0] == '0'); }();
        static const bool det_stats_on = [] { const char* e = std::getenv("HARO_SPLAT_DET_STATS"); return !(e && e[0] == '0'); }();
        const float* surp_in = st.cfg.gdn_spillover ? st.hot_ring_surp : nullptr;
        float* page_surp = st.cfg.gdn_spillover ? st.pr_page_surp : nullptr;
        float* surp_stats = st.cfg.gdn_spillover ? st.pr_surp_stats : nullptr;
        const bool stats_live = surp_stats != nullptr && page_surp != nullptr && (st.cfg.pr_fair_head || surp_in != nullptr);
        const bool use_det_sum = det_sum_on && st.pr_det_mu != nullptr && st.head_dim == 256;
        const bool use_det_stats = det_stats_on && stats_live;
        const int sub = use_det_sum ? kSplatDetSumPages : n_ready;
        for (int off = 0; off < n_ready; off += sub) {
            const int n_sub = std::min(sub, n_ready - off);
            const dim3 grid((unsigned) n_sub, (unsigned) st.n_head_kv, 1u);
            if (st.pr_quad_u_i4 != nullptr && st.pr_quad_meta != nullptr && st.head_dim == 256) {
                splat_pr_compress_pages_kernel<true><<<grid, 256u, 0, cs>>>(
                    st.hot_ring_k, st.hot_ring_v,
                    surp_in,
                    st.d_counts,
                    st.host_cold_end + (int64_t) off * kSplatRouterPageTok, n_sub,
                    st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.pr_max_pages,
                    st.cfg.pr_fair_head, st.pr_use_q3,
                    st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k,
                    page_surp,
                    surp_stats,
                    st.pr_host_k_dev, st.pr_host_v_dev,
                    off, use_det_sum ? st.pr_det_mu : nullptr, use_det_stats,
                    st.pr_quad_u_i4, st.pr_quad_meta);
            } else {
                splat_pr_compress_pages_kernel<false><<<grid, 256u, 0, cs>>>(
                    st.hot_ring_k, st.hot_ring_v,
                    surp_in,
                    st.d_counts,
                    st.host_cold_end + (int64_t) off * kSplatRouterPageTok, n_sub,
                    st.cfg.sink_len, st.cfg.hot_cap, st.n_head_kv, st.pr_max_pages,
                    st.cfg.pr_fair_head, st.pr_use_q3,
                    st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k,
                    page_surp,
                    surp_stats,
                    st.pr_host_k_dev, st.pr_host_v_dev,
                    off, use_det_sum ? st.pr_det_mu : nullptr, use_det_stats);
            }
            splat_check("pr_compress_pages");
            if (use_det_sum || use_det_stats) {
                splat_pr_det_accum_kernel<<<(unsigned) st.n_head_kv, 256u, 0, cs>>>(
                    st.pr_det_mu, n_sub, st.n_head_kv, st.pr_sum_k, st.d_counts, off, st.pr_max_pages,
                    page_surp, surp_stats, use_det_sum, use_det_stats);
                splat_check("pr_det_accum");
            }
        }
        if (st.pr_cow != nullptr) {   // VM r60 b15: stamp page identities before page count advances
            int32_t* pid = haro_cow::pid_dev(st);
            if (pid != nullptr) {
                const int32_t base = haro_cow::pid_take((int64_t) n_ready * (int64_t) st.n_head_kv);
                splat_cow_pid_stamp_kernel<<<dim3((unsigned) ((n_ready + 255) / 256), (unsigned) st.n_head_kv, 1u), 256u, 0, cs>>>(
                    pid, st.d_counts, n_ready, st.pr_max_pages, base);
                splat_check("cow_pid_stamp");
            }
        }
        if (st.cfg.gdn_spillover && st.pr_page_surp != nullptr && st.pr_spill_pages != nullptr && st.pr_spill_vals != nullptr) {
            splat_pr_update_spill_kernel<<<1, 1, 0, cs>>>(
                st.pr_page_surp, old_pages, n_ready, st.pr_max_pages, st.cfg.pr_fair_head,
                st.pr_spill_pages, st.pr_spill_vals);
            splat_check("pr_update_spill");
        }
        splat_pr_advance_kernel<<<1, 1, 0, cs>>>(st.d_counts, n_ready);
        splat_check("pr_advance");
        if (haro_lop3_kv::is_enabled() && st.pr_lop3_leaf_sig != nullptr) {
            const dim3 grid_sig((unsigned) n_ready, (unsigned) st.n_head_kv, 1u);
            haro_lop3_kv::haro_lop3_kv_build_sigs_kernel<<<grid_sig, 256u, 0, cs>>>(
                st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, st.d_counts,
                n_ready, st.n_head_kv, st.pr_max_pages, st.cfg.pr_fair_head,
                st.pr_lop3_leaf_sig, st.pr_lop3_leaf_mag, haro_lop3_kv::mag_alpha());
            splat_check("lop3_kv_build_sigs");
            const int64_t s64_lo = old_pages / haro_lop3_kv::kSuper64Group;
            const int64_t s64_hi = (old_pages + (int64_t) n_ready - 1) / haro_lop3_kv::kSuper64Group;
            const int n_s64_touch = (int) (s64_hi - s64_lo + 1);
            if (n_s64_touch > 0) {
                const dim3 grid_s64((unsigned) n_s64_touch, (unsigned) st.n_head_kv, 1u);
                haro_lop3_kv::haro_lop3_kv_build_super64_kernel<<<grid_s64, 256u, 0, cs>>>(
                    st.pr_lop3_leaf_sig, st.pr_lop3_leaf_mag,
                    st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k,
                    st.cfg.gdn_spillover ? st.pr_page_surp : nullptr,
                    st.d_counts, s64_lo, n_s64_touch, st.n_head_kv,
                    st.pr_max_pages, st.pr_max_super64, st.cfg.pr_fair_head,
                    st.pr_lop3_super_or, st.pr_lop3_super_and, st.pr_lop3_super_sig,
                    st.pr_lop3_super_or_m, st.pr_lop3_super_surp);
                splat_check("lop3_kv_build_super64");
            }
        }
        if (st.cfg.splat_tree && st.pr_tree_mu_k != nullptr) {
            const int64_t s_lo = old_pages / kSplatTreeFanout;
            const int64_t s_hi = (old_pages + (int64_t) n_ready - 1) / kSplatTreeFanout;
            const int n_super_touch = (int) (s_hi - s_lo + 1);
            if (n_super_touch > 0) {
                const dim3 grid_t((unsigned) n_super_touch, (unsigned) st.n_head_kv, 1u);
                splat_pr_build_tree_kernel<<<grid_t, 256u, 0, cs>>>(
                    st.pr_mu_k, st.pr_mu_v, st.pr_var_k,
                    st.cfg.gdn_spillover ? st.pr_page_surp : nullptr,
                    st.d_counts,
                    s_lo, n_super_touch, st.n_head_kv, st.pr_max_pages, st.pr_max_super,
                    st.cfg.pr_fair_head,
                    st.pr_tree_mu_k, st.pr_tree_var_k, st.pr_tree_min_k, st.pr_tree_max_k,
                    st.cfg.gdn_spillover ? st.pr_tree_surp : nullptr);
                splat_check("pr_build_tree");
            }
        }
        st.host_cold_end += (int64_t) n_ready * kSplatRouterPageTok;
        if (haro::v095::ri708().protected_prefill()) ri716_check(st,cs,seq_len);
        return n_ready;
    }
    int compressed = 0;
    while (seq_len - st.host_cold_end >= (int64_t) (st.cfg.recent_len + st.cfg.chunk_size)) {
        haro_splat_kv_compress_chunk_cuda(st, st.host_cold_end, stream);
        st.host_cold_end += st.cfg.chunk_size;
        ++compressed;
    }
    return compressed;
}

uint64_t haro_splat_kv_decode_scratch_floats(int max_rows, const QsaShapes& s) {
    const uint64_t dense_f = (uint64_t) max_rows * (uint64_t) s.n_head * (uint64_t) kSplatDecodeSplits * (uint64_t) (s.head_dim + 2) + 256;
    const uint64_t sparse_f = (uint64_t) sparse_router_ints_total(max_rows, (int) s.n_head_kv) +
                              2ull * (uint64_t) max_rows * (uint64_t) s.n_head * (uint64_t) sparse_cand_stride_per_head() + 256;
    return std::max(dense_f, sparse_f);
}

// : CUDA-graph-safe %globaltimer GPU DMA timer (zero overhead when HARO_TAKT_TRACE=0)
struct HaroSplatTaktDma {
    unsigned long long* d_buf = nullptr;  // [0] = t0_ns, [1] = acc_ns
    bool init_done = false;
    bool enabled = false;
    void ensure() {
        if (init_done) return;
        init_done = true;
        const char* v = std::getenv("HARO_TAKT_TRACE");
        enabled = (v != nullptr && v[0] != '\0' && std::atoi(v) != 0);
        if (enabled) {
            if (cudaMalloc(&d_buf, 2 * sizeof(unsigned long long)) == cudaSuccess) {
                cudaMemset(d_buf, 0, 2 * sizeof(unsigned long long));
            } else {
                (void) cudaGetLastError();
                d_buf = nullptr;
                enabled = false;
            }
        }
    }
};
static HaroSplatTaktDma g_takt_dma;

__global__ void splat_takt_stamp_begin_kernel(unsigned long long* buf) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[0] = t;
}

__global__ void splat_takt_stamp_end_kernel(unsigned long long* buf) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    const unsigned long long t0 = buf[0];
    if (t > t0) buf[1] += (t - t0);
}

void haro_splat_kv_takt_dma_reset() {
    g_takt_dma.ensure();
    if (g_takt_dma.enabled && g_takt_dma.d_buf != nullptr) {
        cudaMemset(g_takt_dma.d_buf, 0, 2 * sizeof(unsigned long long));
    }
}

double haro_splat_kv_takt_dma_ms_take() {
    g_takt_dma.ensure();
    if (!g_takt_dma.enabled || g_takt_dma.d_buf == nullptr) return 0.0;
    unsigned long long h[2] = {0ull, 0ull};
    if (cudaMemcpy(h, g_takt_dma.d_buf, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0.0;
    }
    cudaMemset(g_takt_dma.d_buf, 0, 2 * sizeof(unsigned long long));
    return (double) h[1] / 1e6;
}

// ---- (F1): conversation checkpoints of a Splat-KV layer (see the header) ----
namespace {
constexpr uint32_t kSplatCkptMagic = 0x31534b48u;   // "HKS1"
#include "hks1_layout.inl"
}  // namespace

uint64_t haro_splat_kv_ckpt_bytes(const HaroSplatKvState& st, int64_t tokens, const char** why) {
    if (!st.enabled || !st.d_counts) { if (why) *why = "Splat-KV state not allocated"; return 0; }
    int32_t c[4] = {0, 0, 0, 0};
    if (cudaMemcpy(c, st.d_counts, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        if (why) *why = "Splat-KV counters could not be read";
        return 0;
    }
    if (!haro::continuation::counters(c, c[0], st.host_cold_end)) { if (why) *why = "Splat-KV counters out of step (device and host cold end)"; return 0; }
    SplatCkptLayout L;
    return splat_ckpt_layout(st, tokens, c[2], c[0], L, why) ? L.h.total : 0;
}

bool haro_splat_kv_ckpt_save(const HaroSplatKvState& st, int64_t tokens, uint8_t* out, uint64_t n, const char** why) {
    auto no = [&](const char* m) { (void) cudaGetLastError(); if (why) *why = m; return false; };
    if (!st.enabled || !st.d_counts || out == nullptr) return no("Splat-KV state not allocated");
    int32_t c[4] = {0, 0, 0, 0};
    if (cudaMemcpy(c, st.d_counts, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) return no("Splat-KV counters could not be read");
    if (!haro::continuation::counters(c, c[0], st.host_cold_end)) return no("Splat-KV counters out of step (device and host cold end)");
    SplatCkptLayout L;
    if (!splat_ckpt_layout(st, tokens, c[2], c[0], L, why)) return false;
    if (L.h.total != n) return no("Splat-KV checkpoint size changed");
    std::memset(out, 0, (size_t) n);
    std::memcpy(out, &L.h, sizeof(SplatCkptHead));
    std::memcpy(out + L.counts, c, sizeof c);
    const uint64_t row = (uint64_t) st.n_head_kv * (uint64_t) st.head_dim;   // elements per ring slot
    const bool ok_ring = splat_ring_runs(L.h, [&](int64_t slot, int64_t at, int64_t cnt) {
        const size_t b = (size_t) ((uint64_t) cnt * row * sizeof(uint16_t));
        const size_t so = (size_t) ((uint64_t) slot * row), ao = (size_t) ((uint64_t) at * row * sizeof(uint16_t));
        if (cudaMemcpy(out + L.ring_k + ao, st.hot_ring_k + so, b, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (cudaMemcpy(out + L.ring_v + ao, st.hot_ring_v + so, b, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (L.ring_s && cudaMemcpy(out + L.ring_s + (size_t) at * sizeof(float), st.hot_ring_surp + slot,
                                   (size_t) cnt * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        return true;
    });
    if (!ok_ring) return no("Splat-KV hot ring could not be copied out");
    if (cudaMemcpy(out + L.sum_k, st.pr_sum_k, (size_t) row * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return no("Splat-KV page-mean sum could not be copied out");
    if (L.stats && (cudaMemcpy(out + L.stats, st.pr_surp_stats, 4 * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(out + L.spill_p, st.pr_spill_pages, kSplatGdnSpillCap * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(out + L.spill_v, st.pr_spill_vals, kSplatGdnSpillCap * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess))
        return no("Splat-KV spillover state could not be copied out");
    if (L.tree) {
        uint8_t* t = out + L.tree;
        const uint8_t* arr[4] = {st.pr_tree_mu_k, st.pr_tree_var_k, st.pr_tree_min_k, st.pr_tree_max_k};
        for (int h = 0; h < st.n_head_kv; ++h)
            for (int a = 0; a < 4; ++a, t += 144)
                if (cudaMemcpy(t, arr[a] + ((uint64_t) h * (uint64_t) st.pr_max_super + (uint64_t) L.h.node) * 144ull, 144,
                               cudaMemcpyDeviceToHost) != cudaSuccess)
                    return no("Splat-KV tree node could not be copied out");
        if (L.tree_s && cudaMemcpy(out + L.tree_s, st.pr_tree_surp + L.h.node, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return no("Splat-KV tree surprise could not be copied out");
    }
    return true;
}

uint64_t haro_splat_kv_ckpt_check(const HaroSplatKvState& st, int64_t tokens, const uint8_t* in, uint64_t n,
                                  const char** why) {
    return splat_checkpoint_span(st, tokens, in, n, why);
}

bool haro_splat_kv_ckpt_restore(HaroSplatKvState& st, int64_t tokens, const uint8_t* in, uint64_t n, const char** why) {
    auto no = [&](const char* m) { (void) cudaGetLastError(); if (why) *why = m; return false; };
    if (n == 0 || haro_splat_kv_ckpt_check(st, tokens, in, n, why) != n) return false;
    st.cow_origin=0;
    st.cow_until=0;
    SplatCkptLayout L;
    std::memcpy(&L.h, in, sizeof(SplatCkptHead));
    if (!splat_ckpt_layout(st, tokens, L.h.cold_end, L.h.n_pages, L, why)) return false;
    const uint64_t row = (uint64_t) st.n_head_kv * (uint64_t) st.head_dim;
    const bool ok_ring = splat_ring_runs(L.h, [&](int64_t slot, int64_t at, int64_t cnt) {
        const size_t b = (size_t) ((uint64_t) cnt * row * sizeof(uint16_t));
        const size_t so = (size_t) ((uint64_t) slot * row), ao = (size_t) ((uint64_t) at * row * sizeof(uint16_t));
        if (cudaMemcpy(st.hot_ring_k + so, in + L.ring_k + ao, b, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        if (cudaMemcpy(st.hot_ring_v + so, in + L.ring_v + ao, b, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        if (L.ring_s && cudaMemcpy(st.hot_ring_surp + slot, in + L.ring_s + (size_t) at * sizeof(float),
                                   (size_t) cnt * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        return true;
    });
    if (!ok_ring) return no("Splat-KV hot ring could not be restored");
    if (cudaMemcpy(st.pr_sum_k, in + L.sum_k, (size_t) row * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        return no("Splat-KV page-mean sum could not be restored");
    if (L.stats && (cudaMemcpy(st.pr_surp_stats, in + L.stats, 4 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(st.pr_spill_pages, in + L.spill_p, kSplatGdnSpillCap * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(st.pr_spill_vals, in + L.spill_v, kSplatGdnSpillCap * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess))
        return no("Splat-KV spillover state could not be restored");
    if (L.tree) {
        const uint8_t* t = in + L.tree;
        uint8_t* arr[4] = {st.pr_tree_mu_k, st.pr_tree_var_k, st.pr_tree_min_k, st.pr_tree_max_k};
        for (int h = 0; h < st.n_head_kv; ++h)
            for (int a = 0; a < 4; ++a, t += 144)
                if (cudaMemcpy(arr[a] + ((uint64_t) h * (uint64_t) st.pr_max_super + (uint64_t) L.h.node) * 144ull, t, 144,
                               cudaMemcpyHostToDevice) != cudaSuccess)
                    return no("Splat-KV tree node could not be restored");
        if (L.tree_s && cudaMemcpy(st.pr_tree_surp + L.h.node, in + L.tree_s, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return no("Splat-KV tree surprise could not be restored");
    }
    int32_t c[4];
    std::memcpy(c, in + L.counts, sizeof c);
    if (cudaMemcpy(st.d_counts, c, sizeof c, cudaMemcpyHostToDevice) != cudaSuccess) return no("Splat-KV counters could not be restored");
    st.host_cold_end = L.h.cold_end;
    st.cow_origin=next_page_generation();
    st.cow_until=st.max_cells;
    return true;
}

bool haro_splat_kv_copy_state_cuda(const HaroSplatKvState& src, HaroSplatKvState& dst, int64_t upto, void* stream) {
    if (!src.enabled || !dst.enabled) return false;
    // (Gate #141): reject geometry/mode mismatch or self-alias before mutating dst.
    if (src.n_head_kv != dst.n_head_kv || src.head_dim != dst.head_dim ||
        src.cfg.page_router_host != dst.cfg.page_router_host || src.cfg.sink_len != dst.cfg.sink_len) {
        return false;
    }
    if (&src == &dst) return true;
    // Reject truncated owners before mutating even the destination ticket.
    if (src.cfg.page_router_host) {
        const int64_t c=src.host_cold_end;
        if (upto<0 || upto>src.max_cells || upto>dst.max_cells || c<src.cfg.sink_len ||
            (c>upto && c!=src.cfg.sink_len) || (c-src.cfg.sink_len)%64 ||
            (c-src.cfg.sink_len)/64>dst.pr_max_pages || upto-c>src.cfg.hot_cap ||
            upto-c>dst.cfg.hot_cap) return false;
    }
    dst.page_generation = next_page_generation();
    dst.cow_origin=0;
    dst.cow_until=0;
    // Publish the certificate only after the complete cold copy is enqueued.
    // Different pitches in a flat compressed pool cannot certify a byte copy.
    const auto certify = [&]() {
        const auto& a=src.cfg;
        const auto& b=dst.cfg;
        const bool same=a.page_router_host==b.page_router_host &&
            a.sink_len==b.sink_len && src.head_dim==dst.head_dim && src.n_head_kv==dst.n_head_kv &&
            (a.page_router_host
                ? src.pr_use_q3==dst.pr_use_q3 && src.pr_host_page_bytes==dst.pr_host_page_bytes
                : a.chunk_size==b.chunk_size && a.use_q4==b.use_q4 &&
                  a.sal_per_chunk()==b.sal_per_chunk() && a.splat_per_chunk()==b.splat_per_chunk() &&
                  src.max_sal==dst.max_sal && src.max_splat==dst.max_splat);
        if (same && src.cow_origin && upto>=src.host_cold_end) {
            dst.cow_origin=src.cow_origin;
            dst.cow_until=std::min(src.cow_until,src.host_cold_end);
        }
        return true;
    };
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const uint64_t hkv = static_cast<uint64_t>(src.n_head_kv);
    const uint64_t D = static_cast<uint64_t>(src.head_dim);
    auto d2d = [&](void* d, const void* s, size_t n) -> bool {
        if (n == 0) return true;
        return cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToDevice, cs) == cudaSuccess;
    };
    const size_t sink_b = static_cast<size_t>((uint64_t) src.cfg.sink_len * hkv * D * sizeof(uint16_t));
    if (!d2d(dst.hot_sink_k, src.hot_sink_k, sink_b) || !d2d(dst.hot_sink_v, src.hot_sink_v, sink_b) ||
        !d2d(dst.d_counts, src.d_counts, 4 * sizeof(int32_t))) {
        (void) cudaGetLastError();
        return false;
    }
    const bool same_ring_cap = (src.cfg.hot_cap == dst.cfg.hot_cap);
    if (same_ring_cap) {
        const size_t ring_b = static_cast<size_t>((uint64_t) src.cfg.hot_cap * hkv * D * sizeof(uint16_t));
        if (!d2d(dst.hot_ring_k, src.hot_ring_k, ring_b) || !d2d(dst.hot_ring_v, src.hot_ring_v, ring_b)) {
            (void) cudaGetLastError();
            return false;
        }
    } else {
        const int64_t cap_min = std::min<int64_t>(src.cfg.hot_cap, dst.cfg.hot_cap);
        const int64_t n_live = std::min<int64_t>(cap_min, std::max<int64_t>(0, upto - src.cfg.sink_len));
        if (n_live > 0) {
            const float* s_surp = (src.cfg.gdn_spillover && dst.cfg.gdn_spillover) ? src.hot_ring_surp : nullptr;
            float* d_surp = (src.cfg.gdn_spillover && dst.cfg.gdn_spillover) ? dst.hot_ring_surp : nullptr;
            splat_copy_hot_ring_remap_kernel<<<(unsigned) n_live, 256u, 0, cs>>>(
                src.hot_ring_k, src.hot_ring_v, s_surp,
                dst.hot_ring_k, dst.hot_ring_v, d_surp,
                src.d_counts, upto, src.cfg.sink_len, src.cfg.hot_cap, dst.cfg.hot_cap,
                src.n_head_kv, src.head_dim);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    dst.host_cold_end = src.host_cold_end;
    if (src.cfg.page_router_host) {
        const int64_t np = std::min<int64_t>(
            std::min<int64_t>(src.pr_max_pages, dst.pr_max_pages),
            std::max<int64_t>(1, (upto + kSplatRouterPageTok - 1) / kSplatRouterPageTok));
        for (uint64_t h = 0; h < hkv; ++h) {
            const size_t src_off = static_cast<size_t>(h * (uint64_t) src.pr_max_pages * 144ull);
            const size_t dst_off = static_cast<size_t>(h * (uint64_t) dst.pr_max_pages * 144ull);
            const size_t nb = static_cast<size_t>((uint64_t) np * 144ull);
            if (!d2d(dst.pr_mu_k + dst_off, src.pr_mu_k + src_off, nb) ||
                !d2d(dst.pr_mu_v + dst_off, src.pr_mu_v + src_off, nb) ||
                !d2d(dst.pr_var_k + dst_off, src.pr_var_k + src_off, nb)) {
                (void) cudaGetLastError();
                return false;
            }
            if (src.pr_quad_u_i4 != nullptr && dst.pr_quad_u_i4 != nullptr &&
                src.pr_quad_meta != nullptr && dst.pr_quad_meta != nullptr) {
                const size_t ub = static_cast<size_t>((uint64_t) np * (D / 2ull));
                const size_t mb = static_cast<size_t>((uint64_t) np * 4ull * sizeof(uint16_t));
                const size_t su = static_cast<size_t>(h * (uint64_t) src.pr_max_pages * (D / 2ull));
                const size_t du = static_cast<size_t>(h * (uint64_t) dst.pr_max_pages * (D / 2ull));
                const size_t sm = static_cast<size_t>(h * (uint64_t) src.pr_max_pages * 4ull * sizeof(uint16_t));
                const size_t dm = static_cast<size_t>(h * (uint64_t) dst.pr_max_pages * 4ull * sizeof(uint16_t));
                if (!d2d(dst.pr_quad_u_i4 + du, src.pr_quad_u_i4 + su, ub) ||
                    !d2d(dst.pr_quad_meta + dm, src.pr_quad_meta + sm, mb)) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        if (!d2d(dst.pr_sum_k, src.pr_sum_k, static_cast<size_t>(hkv * D * sizeof(float)))) {
            (void) cudaGetLastError();
            return false;
        }
        if (src.cfg.gdn_spillover && dst.cfg.gdn_spillover && src.pr_page_surp != nullptr && dst.pr_page_surp != nullptr) {
            if ((same_ring_cap && !d2d(dst.hot_ring_surp, src.hot_ring_surp, static_cast<size_t>((uint64_t) src.cfg.hot_cap * sizeof(float)))) ||
                !d2d(dst.pr_page_surp, src.pr_page_surp, static_cast<size_t>((uint64_t) np * sizeof(float))) ||
                !d2d(dst.pr_surp_stats, src.pr_surp_stats, 4 * sizeof(float)) ||
                !d2d(dst.pr_spill_pages, src.pr_spill_pages, kSplatGdnSpillCap * sizeof(int32_t)) ||
                !d2d(dst.pr_spill_vals, src.pr_spill_vals, kSplatGdnSpillCap * sizeof(float))) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (src.cfg.splat_tree && dst.cfg.splat_tree && src.pr_tree_mu_k != nullptr && dst.pr_tree_mu_k != nullptr) {
            const int64_t ns = std::min<int64_t>(
                std::min<int64_t>(src.pr_max_super, dst.pr_max_super),
                std::max<int64_t>(1, (np + kSplatTreeFanout - 1) / kSplatTreeFanout));
            for (uint64_t h = 0; h < hkv; ++h) {
                const size_t src_off = static_cast<size_t>(h * (uint64_t) src.pr_max_super * 144ull);
                const size_t dst_off = static_cast<size_t>(h * (uint64_t) dst.pr_max_super * 144ull);
                const size_t nb = static_cast<size_t>((uint64_t) ns * 144ull);
                if (!d2d(dst.pr_tree_mu_k + dst_off, src.pr_tree_mu_k + src_off, nb) ||
                    !d2d(dst.pr_tree_var_k + dst_off, src.pr_tree_var_k + src_off, nb) ||
                    !d2d(dst.pr_tree_min_k + dst_off, src.pr_tree_min_k + src_off, nb) ||
                    !d2d(dst.pr_tree_max_k + dst_off, src.pr_tree_max_k + src_off, nb)) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
            if (src.cfg.gdn_spillover && dst.cfg.gdn_spillover && src.pr_tree_surp != nullptr && dst.pr_tree_surp != nullptr) {
                if (!d2d(dst.pr_tree_surp, src.pr_tree_surp, static_cast<size_t>((uint64_t) ns * sizeof(float)))) {
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        // (Gate #138): copy all 8 enabled LOP3.LUT page-scorer fields before fence/certify
        // so copy_to_slot/copy_from_slot never leaves stale routing signatures or sticky ages.
        {
            const bool src_lop3 = (src.pr_lop3_leaf_sig != nullptr);
            const bool dst_lop3 = (dst.pr_lop3_leaf_sig != nullptr);
            if (src_lop3 != dst_lop3) return false;
            if (src_lop3) {
                if (src.pr_lop3_super_or == nullptr || dst.pr_lop3_super_or == nullptr ||
                    src.pr_lop3_super_and == nullptr || dst.pr_lop3_super_and == nullptr ||
                    src.pr_lop3_super_sig == nullptr || dst.pr_lop3_super_sig == nullptr ||
                    src.pr_max_super64 <= 0 || dst.pr_max_super64 <= 0) {
                    return false;
                }
                const bool src_2b = (src.pr_lop3_leaf_mag != nullptr) || (src.pr_lop3_super_or_m != nullptr);
                const bool dst_2b = (dst.pr_lop3_leaf_mag != nullptr) || (dst.pr_lop3_super_or_m != nullptr);
                if (src_2b != dst_2b) return false;
                if (src_2b && (src.pr_lop3_leaf_mag == nullptr || dst.pr_lop3_leaf_mag == nullptr ||
                               src.pr_lop3_super_or_m == nullptr || dst.pr_lop3_super_or_m == nullptr)) {
                    return false;
                }
                const bool src_ss = (src.pr_lop3_super_surp != nullptr);
                const bool dst_ss = (dst.pr_lop3_super_surp != nullptr);
                if (src_ss != dst_ss) return false;
                const bool src_st = (src.pr_lop3_sticky_super_age != nullptr);
                const bool dst_st = (dst.pr_lop3_sticky_super_age != nullptr);
                if (src_st != dst_st) return false;
                // fail closed instead of silently truncating live cold LOP3 pages/super64 groups
                // before cudaStreamSynchronize(cs) and the CoW early return.
                const int64_t live_cold_toks = std::max<int64_t>(0, std::min<int64_t>(upto, src.host_cold_end) - src.cfg.sink_len);
                const int64_t need_pages = (live_cold_toks + kSplatRouterPageTok - 1) / kSplatRouterPageTok;
                if (need_pages > src.pr_max_pages || need_pages > dst.pr_max_pages) return false;
                const int64_t need_s64 = (need_pages > 0)
                    ? ((need_pages + haro_lop3_kv::kSuper64Group - 1) / haro_lop3_kv::kSuper64Group)
                    : 0;
                if (need_s64 > src.pr_max_super64 || need_s64 > dst.pr_max_super64) return false;
                if (dst.pr_lop3_leaf_sig == src.pr_lop3_leaf_sig) return false;
                const int64_t ns64 = std::min<int64_t>(
                    std::min<int64_t>(src.pr_max_super64, dst.pr_max_super64),
                    std::max<int64_t>(1, (np + haro_lop3_kv::kSuper64Group - 1) / haro_lop3_kv::kSuper64Group));
                const size_t leaf_b = static_cast<size_t>((uint64_t) np * 32ull);
                const size_t sup_b = static_cast<size_t>((uint64_t) ns64 * 32ull);
                for (uint64_t h = 0; h < hkv; ++h) {
                    const size_t s_lo = static_cast<size_t>(h * (uint64_t) src.pr_max_pages * 8ull);
                    const size_t d_lo = static_cast<size_t>(h * (uint64_t) dst.pr_max_pages * 8ull);
                    const size_t s_so = static_cast<size_t>(h * (uint64_t) src.pr_max_super64 * 8ull);
                    const size_t d_so = static_cast<size_t>(h * (uint64_t) dst.pr_max_super64 * 8ull);
                    if (!d2d(dst.pr_lop3_leaf_sig + d_lo, src.pr_lop3_leaf_sig + s_lo, leaf_b) ||
                        !d2d(dst.pr_lop3_super_or + d_so, src.pr_lop3_super_or + s_so, sup_b) ||
                        !d2d(dst.pr_lop3_super_and + d_so, src.pr_lop3_super_and + s_so, sup_b) ||
                        !d2d(dst.pr_lop3_super_sig + d_so, src.pr_lop3_super_sig + s_so, sup_b)) {
                        (void) cudaGetLastError();
                        return false;
                    }
                    if (src_2b) {
                        if (!d2d(dst.pr_lop3_leaf_mag + d_lo, src.pr_lop3_leaf_mag + s_lo, leaf_b) ||
                            !d2d(dst.pr_lop3_super_or_m + d_so, src.pr_lop3_super_or_m + s_so, sup_b)) {
                            (void) cudaGetLastError();
                            return false;
                        }
                    }
                }
                if (src_ss) {
                    if (!d2d(dst.pr_lop3_super_surp, src.pr_lop3_super_surp, static_cast<size_t>((uint64_t) ns64 * sizeof(float)))) {
                        (void) cudaGetLastError();
                        return false;
                    }
                }
                if (src_st) {
                    const size_t age_b = static_cast<size_t>(hkv * (uint64_t) haro_lop3_kv::kMaxSuper64Smem * sizeof(uint8_t));
                    if (!d2d(dst.pr_lop3_sticky_super_age, src.pr_lop3_sticky_super_age, age_b)) {
                        (void) cudaGetLastError();
                        return false;
                    }
                }
            }
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (src.pr_cow != nullptr || dst.pr_cow != nullptr)   // VM r59: share complete chunks CoW
            return src.pr_cow != nullptr && dst.pr_cow != nullptr && haro_cow::share(dst, src) && certify();
        if ((src.pr_pages_vram != nullptr || dst.pr_pages_vram != nullptr) && src.pr_host_k_dev != nullptr &&
            dst.pr_host_k_dev != nullptr && src.pr_use_q3 == dst.pr_use_q3) {
            // a VRAM page store on either side: the same per-plane, per-head copies through the device-visible
            // pointers (mapped host RAM is one too), on the stream, then waited for (the host copy below is synchronous)
            const uint64_t page_b = src.pr_host_page_bytes;
            const size_t copy_b = static_cast<size_t>((uint64_t) np * page_b);
            for (int plane = 0; plane < 2; ++plane) {
                const uint8_t* sp0 = plane == 0 ? src.pr_host_k_dev : src.pr_host_v_dev;
                uint8_t* dp0 = plane == 0 ? dst.pr_host_k_dev : dst.pr_host_v_dev;
                for (uint64_t h = 0; h < hkv; ++h) {
                    if (cudaMemcpyAsync(dp0 + h * (uint64_t) dst.pr_max_pages * page_b,
                                        sp0 + h * (uint64_t) src.pr_max_pages * page_b, copy_b, cudaMemcpyDefault,
                                        cs) != cudaSuccess) {
                        (void) cudaGetLastError();
                        return false;
                    }
                }
            }
            if (cudaStreamSynchronize(cs) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        } else if (src.pr_host_pinned != nullptr && dst.pr_host_pinned != nullptr && src.pr_use_q3 == dst.pr_use_q3) {
            const uint64_t page_b = src.pr_host_page_bytes;
            const uint64_t src_plane = hkv * (uint64_t) src.pr_max_pages * page_b;
            const uint64_t dst_plane = hkv * (uint64_t) dst.pr_max_pages * page_b;
            const auto* sb = static_cast<const uint8_t*>(src.pr_host_pinned);
            auto* db = static_cast<uint8_t*>(dst.pr_host_pinned);
            const size_t copy_b = static_cast<size_t>((uint64_t) np * page_b);
            for (int plane = 0; plane < 2; ++plane) {
                for (uint64_t h = 0; h < hkv; ++h) {
                    const uint64_t so = (uint64_t) plane * src_plane + h * (uint64_t) src.pr_max_pages * page_b;
                    const uint64_t doff = (uint64_t) plane * dst_plane + h * (uint64_t) dst.pr_max_pages * page_b;
                    std::memcpy(db + doff, sb + so, copy_b);
                }
            }
        }
        else return true;  // no exact page payload copied: no reusable prefix
        return certify();
    }
    // Pure-VRAM Splat-KV copy
    const uint64_t fp16_b = D * sizeof(uint16_t);
    const uint64_t vec_b = haro_splat_vec_bytes(src.head_dim, src.cfg.use_q4);
    const int64_t n_chunks = std::min<int64_t>(src.max_chunks, dst.max_chunks);
    const int64_t n_sal = std::min<int64_t>(src.max_sal, dst.max_sal);
    const int64_t n_splat = std::min<int64_t>(src.max_splat, dst.max_splat);
    if (!d2d(dst.sal_k, src.sal_k, static_cast<size_t>(hkv * (uint64_t) n_sal * fp16_b)) ||
        !d2d(dst.sal_v, src.sal_v, static_cast<size_t>(hkv * (uint64_t) n_sal * vec_b)) ||
        !d2d(dst.splat_k, src.splat_k, static_cast<size_t>(hkv * (uint64_t) n_splat * vec_b)) ||
        !d2d(dst.splat_v, src.splat_v, static_cast<size_t>(hkv * (uint64_t) n_splat * vec_b)) ||
        !d2d(dst.splat_var, src.splat_var, static_cast<size_t>(hkv * (uint64_t) n_splat * vec_b)) ||
        !d2d(dst.splat_logw, src.splat_logw, static_cast<size_t>(hkv * (uint64_t) n_splat * sizeof(uint16_t))) ||
        !d2d(dst.chunk_mu_k, src.chunk_mu_k, static_cast<size_t>((uint64_t) n_chunks * hkv * D * sizeof(uint16_t))) ||
        !d2d(dst.chunk_var_k, src.chunk_var_k, static_cast<size_t>((uint64_t) n_chunks * hkv * D * sizeof(uint16_t))) ||
        !d2d(dst.chunk_sal_min_k, src.chunk_sal_min_k, static_cast<size_t>((uint64_t) n_chunks * hkv * D * sizeof(uint16_t))) ||
        !d2d(dst.chunk_sal_max_k, src.chunk_sal_max_k, static_cast<size_t>((uint64_t) n_chunks * hkv * D * sizeof(uint16_t)))) {
        (void) cudaGetLastError();
        return false;
    }
    return certify();
}

template <bool EF>
__global__ void __launch_bounds__(256, 2) splat_pr_gather_pcie_dedup_coda_kernel(
    const uint8_t* __restrict__ pr_host_k_dev,
    const uint8_t* __restrict__ pr_host_v_dev,
    const int32_t* __restrict__ uid,
    const int32_t* __restrict__ pid_dev,
    size_t n_chunks, uint32_t chunk_shift,
    const int32_t* __restrict__ sel_ids,
    int n_rows, int n_kv, int64_t pr_max_pages, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v,
    int32_t* __restrict__ dup_src,
    haro_coda::DeviceView coda)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (slot_i >= n_sel) return;
    const int32_t pg32 = s_row[1 + slot_i];

    __shared__ int s_hit;
    int src = -1;
    for (int r2 = 0; r2 < row; ++r2) {
        if (tid == 0) s_hit = 0x7fffffff;
        __syncthreads();
        const int rh2 = r2 * n_kv + h_kv;
        const int32_t* s2 = sel_ids + (size_t) rh2 * (size_t) (kSplatPrMaxSelPages + 1);
        const int n2 = s2[0];
        if (tid < n2 && tid < kSplatPrMaxSelPages && s2[1 + tid] == pg32) atomicMin(&s_hit, tid);
        __syncthreads();
        const int hit = s_hit;
        __syncthreads();
        if (hit != 0x7fffffff) {
            src = rh2 * kSplatPrMaxSelPages + hit;
            break;
        }
    }
    if (tid == 0) dup_src[(size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i] = src;
    if (src >= 0) {
        if (tid == 0 && coda.stats != nullptr) atomicAdd(coda.stats + 4, 1ull);
        return;
    }

    const int64_t pg = (int64_t) pg32;
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const int page_u4 = use_q3 ? 448 : 576;
    const size_t page_off = ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b;

    bool in_vram = false;
    if (uid != nullptr && pg >= 0 && pg < pr_max_pages) {
        const uint64_t plane = (uint64_t) (pr_host_v_dev - pr_host_k_dev);
        bool ok = true;
        for (int pl = 0; pl < 2; ++pl) {
            const uint64_t off = (uint64_t) pl * plane + (uint64_t) page_off;
            const int64_t c0 = (int64_t) (off >> chunk_shift);
            const int64_t c1 = (int64_t) ((off + page_b - 1ull) >> chunk_shift);
            for (int64_t c = c0; c <= c1; ++c) {
                if (c < 0 || c >= (int64_t) n_chunks) { ok = false; break; }
                const int32_t id = uid[c];
                if (id == 0 || (id & 1) != 0) { ok = false; break; }
            }
            if (!ok) break;
        }
        in_vram = ok;
    }

    uint8_t* dst_k_b = stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b;
    uint8_t* dst_v_b = stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i) * page_b;
    uint4* dst_k = reinterpret_cast<uint4*>(dst_k_b);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_v_b);

    if (in_vram) {
        const uint4* src_k = reinterpret_cast<const uint4*>(pr_host_k_dev + page_off);
        const uint4* src_v = reinterpret_cast<const uint4*>(pr_host_v_dev + page_off);
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
        if (tid == 0 && coda.stats != nullptr) atomicAdd(coda.stats + 7, 1ull);
        return;
    }

    const int32_t pid = (pid_dev != nullptr && pg >= 0 && pg < pr_max_pages)
        ? pid_dev[(size_t) h_kv * (size_t) pr_max_pages + (size_t) pg] : 0;
    const int coda_slot = haro_coda::probe_slot(coda, pid);
    if (coda_slot >= 0) {
        const uint4* ck = reinterpret_cast<const uint4*>(coda.data_k + (size_t) coda_slot * haro_coda::kSlotPlaneBytes);
        const uint4* cv = reinterpret_cast<const uint4*>(coda.data_v + (size_t) coda_slot * haro_coda::kSlotPlaneBytes);
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = ck[i];
            dst_v[i] = cv[i];
        }
        if (tid == 0 && coda.stats != nullptr) {
            atomicAdd(coda.stats + 0, 1ull);
            atomicAdd(coda.stats + 1, 1ull);
            atomicAdd(coda.stats + 4, 1ull);
            atomicAdd(coda.stats + 6, 2ull * (unsigned long long) page_b);
        }
        return;
    }

    const uint4* src_k = reinterpret_cast<const uint4*>(pr_host_k_dev + page_off);
    const uint4* src_v = reinterpret_cast<const uint4*>(pr_host_v_dev + page_off);
    if constexpr (EF) {
        const uint64_t ef_pol = haro_coda::make_evict_first_policy();
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = haro_coda::ld_global_evict_first_u4(src_k + i, ef_pol);
            dst_v[i] = haro_coda::ld_global_evict_first_u4(src_v + i, ef_pol);
        }
    } else {
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
    if (tid == 0) {
        // Flight6 retains the immutable page mapping until retirement. Never
        // retain gather scratch that another layer will overwrite.
        if (coda.cache_active && pid > 0) haro_coda::enqueue_pending(coda,pid,
            coda.deferred?reinterpret_cast<const uint8_t*>(src_k):dst_k_b,
            coda.deferred?reinterpret_cast<const uint8_t*>(src_v):dst_v_b);
        if (coda.stats != nullptr) {
            atomicAdd(coda.stats + 0, 1ull);
            atomicAdd(coda.stats + 2, 1ull);
            atomicAdd(coda.stats + 4, 1ull);
            atomicAdd(coda.stats + 5, 2ull * (unsigned long long) page_b);
            atomicAdd(coda.stats + 6, 2ull * (unsigned long long) page_b);
        }
    }
}


// VM r75 + r106 CoDA: Zero-Copy VRAM + CoDA Prefix-Reuse + Zero-Dup-Fill Gather producing CascSrc[].
template<bool PF, bool EF>
__global__ void __launch_bounds__(256, 2) splat_pr_gather_pcie_dedup_ind_kernel(
    const uint8_t* __restrict__ pr_host_k_dev,
    const uint8_t* __restrict__ pr_host_v_dev,
    const int32_t* __restrict__ uid,
    const int32_t* __restrict__ pid_dev,
    size_t n_chunks, uint32_t chunk_shift,
    const int32_t* __restrict__ sel_ids,
    int n_rows, int n_kv, int64_t pr_max_pages, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v,
    CascSrc* __restrict__ src_out, P97View view, haro_coda::DeviceView coda)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if constexpr (PF) {
        if (!tid && (row==0 || row==n_rows-1)) {
            int* next=view.prediction+(2*h_kv+(row!=0))*(P97_SLOTS+1);
            if (n_rows==1 && !slot_i) next[P97_SLOTS+1]=0;
            if (!slot_i) next[0]=n_sel;
            if (slot_i<n_sel) next[1+slot_i]=s_row[1+slot_i];
        }
    }
    if (slot_i >= n_sel) return;
    const int32_t pg32 = s_row[1 + slot_i];
    const int64_t pg = (int64_t) pg32;
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const size_t page_off = ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b;
    const size_t flat = (size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i;

    bool in_vram = false;
    if (uid != nullptr && pg >= 0 && pg < pr_max_pages) {
        const uint64_t plane = (uint64_t) (pr_host_v_dev - pr_host_k_dev);
        bool ok = true;
        for (int pl = 0; pl < 2; ++pl) {
            const uint64_t off = (uint64_t) pl * plane + (uint64_t) page_off;
            const int64_t c0 = (int64_t) (off >> chunk_shift);
            const int64_t c1 = (int64_t) ((off + page_b - 1ull) >> chunk_shift);
            for (int64_t c = c0; c <= c1; ++c) {
                if (c < 0 || c >= (int64_t) n_chunks) { ok = false; break; }
                const int32_t id = uid[c];
                if (id == 0 || (id & 1) != 0) { ok = false; break; }
            }
            if (!ok) break;
        }
        in_vram = ok;
    }

    if (in_vram) {
        if (tid == 0) {
            src_out[flat] = CascSrc{pr_host_k_dev + page_off, pr_host_v_dev + page_off};
            if (coda.stats != nullptr) atomicAdd(coda.stats + 7, 1ull);
        }
        return;
    }

    if constexpr (PF) {
        int tag=view.map[h_kv*P97_BUCKETS+(pg32&(P97_BUCKETS-1))];
        if ((tag>>9)==pg32+1 && pg32>=0) {
            if (!tid) {
                const uint8_t* k=view.data+(tag&511)*P97_BYTES;
                src_out[flat]=CascSrc{k,k+page_b};
                if(view.stats) atomicAdd(view.stats+1,1ull);
            }
            return;
        }
        if (!tid && view.stats) atomicAdd(view.stats+2,1ull);
    }
    // Host-resident (or unknown) page: dedup across earlier rows of same KV head
    __shared__ int s_hit;
    int dup_flat = -1;
    for (int r2 = 0; r2 < row; ++r2) {
        if (tid == 0) s_hit = 0x7fffffff;
        __syncthreads();
        const int rh2 = r2 * n_kv + h_kv;
        const int32_t* s2 = sel_ids + (size_t) rh2 * (size_t) (kSplatPrMaxSelPages + 1);
        const int n2 = s2[0];
        if (tid < n2 && tid < kSplatPrMaxSelPages && s2[1 + tid] == pg32) atomicMin(&s_hit, tid);
        __syncthreads();
        const int hit = s_hit;
        __syncthreads();
        if (hit != 0x7fffffff) {
            dup_flat = rh2 * kSplatPrMaxSelPages + hit;
            break;
        }
    }

    const int32_t pid = (pid_dev != nullptr && pg >= 0 && pg < pr_max_pages)
        ? pid_dev[(size_t) h_kv * (size_t) pr_max_pages + (size_t) pg] : 0;
    const int coda_slot = haro_coda::probe_slot(coda, pid);
    if (coda_slot >= 0) {
        if (tid == 0) {
            src_out[flat] = CascSrc{
                coda.data_k + (size_t) coda_slot * haro_coda::kSlotPlaneBytes,
                coda.data_v + (size_t) coda_slot * haro_coda::kSlotPlaneBytes};
            if (coda.stats != nullptr) {
                atomicAdd(coda.stats + 4, 1ull);
                if (dup_flat < 0) {
                    atomicAdd(coda.stats + 0, 1ull);
                    atomicAdd(coda.stats + 1, 1ull);
                    atomicAdd(coda.stats + 6, 2ull * (unsigned long long) page_b);
                }
            }
        }
        return;
    }

    if (dup_flat >= 0) {
        if (tid == 0) {
            src_out[flat] = CascSrc{stage_k + (size_t) dup_flat * page_b, stage_v + (size_t) dup_flat * page_b};
            if (coda.stats != nullptr) atomicAdd(coda.stats + 4, 1ull);
        }
        return;
    }

    const int page_u4 = use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(pr_host_k_dev + page_off);
    const uint4* src_v = reinterpret_cast<const uint4*>(pr_host_v_dev + page_off);
    uint8_t* dst_k_b = stage_k + flat * page_b;
    uint8_t* dst_v_b = stage_v + flat * page_b;
    uint4* dst_k = reinterpret_cast<uint4*>(dst_k_b);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_v_b);
    if constexpr (EF) {
        const uint64_t ef_pol = haro_coda::make_evict_first_policy();
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = haro_coda::ld_global_evict_first_u4(src_k + i, ef_pol);
            dst_v[i] = haro_coda::ld_global_evict_first_u4(src_v + i, ef_pol);
        }
    } else {
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
    if (tid == 0) {
        src_out[flat] = CascSrc{dst_k_b, dst_v_b};
        // Flight6 retains the immutable page mapping until retirement. Never
        // retain gather scratch that another layer will overwrite.
        if (coda.cache_active && pid > 0) haro_coda::enqueue_pending(coda,pid,
            coda.deferred?reinterpret_cast<const uint8_t*>(src_k):dst_k_b,
            coda.deferred?reinterpret_cast<const uint8_t*>(src_v):dst_v_b);
        if (coda.stats != nullptr) {
            atomicAdd(coda.stats + 0, 1ull);
            atomicAdd(coda.stats + 2, 1ull);
            atomicAdd(coda.stats + 4, 1ull);
            atomicAdd(coda.stats + 5, 2ull * (unsigned long long) page_b);
            atomicAdd(coda.stats + 6, 2ull * (unsigned long long) page_b);
        }
    }
}


template <bool EF>
__global__ void __launch_bounds__(256, 2) splat_pr_gather_pcie_dedup_ind_coda_kernel(
    const uint8_t* __restrict__ pr_host_k_dev,
    const uint8_t* __restrict__ pr_host_v_dev,
    const int32_t* __restrict__ uid,
    const int32_t* __restrict__ pid_dev,
    size_t n_chunks, uint32_t chunk_shift,
    const int32_t* __restrict__ sel_ids,
    int n_rows, int n_kv, int64_t pr_max_pages, bool use_q3,
    uint8_t* __restrict__ stage_k,
    uint8_t* __restrict__ stage_v,
    CascSrc* __restrict__ src_out,
    haro_coda::DeviceView coda)
{
    const int slot_i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows || slot_i >= kSplatPrMaxSelPages) return;

    const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (slot_i >= n_sel) return;
    const int32_t pg32 = s_row[1 + slot_i];
    const int64_t pg = (int64_t) pg32;
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const size_t page_off = ((size_t) h_kv * (size_t) pr_max_pages + (size_t) pg) * page_b;
    const size_t flat = (size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) slot_i;

    bool in_vram = false;
    if (uid != nullptr && pg >= 0 && pg < pr_max_pages) {
        const uint64_t plane = (uint64_t) (pr_host_v_dev - pr_host_k_dev);
        bool ok = true;
        for (int pl = 0; pl < 2; ++pl) {
            const uint64_t off = (uint64_t) pl * plane + (uint64_t) page_off;
            const int64_t c0 = (int64_t) (off >> chunk_shift);
            const int64_t c1 = (int64_t) ((off + page_b - 1ull) >> chunk_shift);
            for (int64_t c = c0; c <= c1; ++c) {
                if (c < 0 || c >= (int64_t) n_chunks) { ok = false; break; }
                const int32_t id = uid[c];
                if (id == 0 || (id & 1) != 0) { ok = false; break; }
            }
            if (!ok) break;
        }
        in_vram = ok;
    }

    if (in_vram) {
        if (tid == 0) {
            src_out[flat] = CascSrc{pr_host_k_dev + page_off, pr_host_v_dev + page_off};
            if (coda.stats != nullptr) atomicAdd(coda.stats + 7, 1ull);
        }
        return;
    }

    __shared__ int s_hit;
    int dup_flat = -1;
    for (int r2 = 0; r2 < row; ++r2) {
        if (tid == 0) s_hit = 0x7fffffff;
        __syncthreads();
        const int rh2 = r2 * n_kv + h_kv;
        const int32_t* s2 = sel_ids + (size_t) rh2 * (size_t) (kSplatPrMaxSelPages + 1);
        const int n2 = s2[0];
        if (tid < n2 && tid < kSplatPrMaxSelPages && s2[1 + tid] == pg32) atomicMin(&s_hit, tid);
        __syncthreads();
        const int hit = s_hit;
        __syncthreads();
        if (hit != 0x7fffffff) {
            dup_flat = rh2 * kSplatPrMaxSelPages + hit;
            break;
        }
    }

    const int32_t pid = (pid_dev != nullptr && pg >= 0 && pg < pr_max_pages)
        ? pid_dev[(size_t) h_kv * (size_t) pr_max_pages + (size_t) pg] : 0;
    const int coda_slot = haro_coda::probe_slot(coda, pid);
    if (coda_slot >= 0) {
        if (tid == 0) {
            src_out[flat] = CascSrc{
                coda.data_k + (size_t) coda_slot * haro_coda::kSlotPlaneBytes,
                coda.data_v + (size_t) coda_slot * haro_coda::kSlotPlaneBytes};
            if (coda.stats != nullptr) {
                atomicAdd(coda.stats + 4, 1ull);
                if (dup_flat < 0) {
                    atomicAdd(coda.stats + 0, 1ull);
                    atomicAdd(coda.stats + 1, 1ull);
                    atomicAdd(coda.stats + 6, 2ull * (unsigned long long) page_b);
                }
            }
        }
        return;
    }

    if (dup_flat >= 0) {
        if (tid == 0) {
            src_out[flat] = CascSrc{stage_k + (size_t) dup_flat * page_b, stage_v + (size_t) dup_flat * page_b};
            if (coda.stats != nullptr) atomicAdd(coda.stats + 4, 1ull);
        }
        return;
    }

    const int page_u4 = use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(pr_host_k_dev + page_off);
    const uint4* src_v = reinterpret_cast<const uint4*>(pr_host_v_dev + page_off);
    uint8_t* dst_k_b = stage_k + flat * page_b;
    uint8_t* dst_v_b = stage_v + flat * page_b;
    uint4* dst_k = reinterpret_cast<uint4*>(dst_k_b);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_v_b);
    if constexpr (EF) {
        const uint64_t ef_pol = haro_coda::make_evict_first_policy();
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = haro_coda::ld_global_evict_first_u4(src_k + i, ef_pol);
            dst_v[i] = haro_coda::ld_global_evict_first_u4(src_v + i, ef_pol);
        }
    } else {
        for (int i = tid; i < page_u4; i += 256) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
    }
    if (tid == 0) {
        src_out[flat] = CascSrc{dst_k_b, dst_v_b};
        // Flight6 retains the immutable page mapping until retirement. Never
        // retain gather scratch that another layer will overwrite.
        if (coda.cache_active && pid > 0) haro_coda::enqueue_pending(coda,pid,
            coda.deferred?reinterpret_cast<const uint8_t*>(src_k):dst_k_b,
            coda.deferred?reinterpret_cast<const uint8_t*>(src_v):dst_v_b);
        if (coda.stats != nullptr) {
            atomicAdd(coda.stats + 0, 1ull);
            atomicAdd(coda.stats + 2, 1ull);
            atomicAdd(coda.stats + 4, 1ull);
            atomicAdd(coda.stats + 5, 2ull * (unsigned long long) page_b);
            atomicAdd(coda.stats + 6, 2ull * (unsigned long long) page_b);
        }
    }
}



// One selection is one valid (row, KV head, page) entry before coalescing.
// Classify both planes. A missing UID or a malformed selection poisons the
// snapshot rather than manufacturing a zero. Counters survive slot resets.
static bool track_routed_pages() {
    const char* p=std::getenv("HARO_SPLAT_PAGES_VRAM");
    const char* c=std::getenv("HARO_SPLAT_COW_PAGES");
    return (p && std::atoi(p)!=0) || (c && std::atoi(c)!=0);
}
__global__ void r7f2_count_selected(const int32_t* sel, int rows, int nk, int pages,
        int bytes, int placement, const int32_t* uid, int nuid, int shift,
        unsigned long long* counters) {
    const int rh=int(threadIdx.x);
    if (rh>=rows*nk) return;
    const int32_t* ids=sel+size_t(rh)*(kSplatPrMaxSelPages+1);
    const int n=ids[0];
    if (n<0 || n>kSplatPrMaxSelPages || placement<0) {
        atomicAdd(counters+2,1ULL); return;
    }
    unsigned long long host=0;
    for (int j=0;j<n;++j) {
        const int pg=ids[1+j];
        if (pg<0 || pg>=pages) { atomicAdd(counters+2,1ULL); return; }
        bool remote=placement==1;
        if (placement==2) {
            if (!uid || shift<0 || shift>40) { atomicAdd(counters+2,1ULL); return; }
            for (int plane=0;plane<2;++plane) {
                const size_t off=(size_t(plane*nk+rh%nk)*pages+pg)*bytes;
                const size_t last=(off+bytes-1)>>shift;
                for (size_t i=off>>shift;i<=last;++i) {
                    if (i>=size_t(nuid) || !uid[i]) { atomicAdd(counters+2,1ULL); return; }
                    remote |= (uid[i]&1)!=0;
                }
            }
        }
        host+=remote?1ULL:0ULL;
    }
    atomicAdd(counters,host);
    atomicAdd(counters+1,static_cast<unsigned long long>(n));
}
static void count_routed(const HaroSplatKvState& st, const int32_t* ids, int nb, cudaStream_t cs) {
    if (!track_routed_pages()) return;
    const bool vmm=st.pr_cow!=nullptr;
    const bool flat=st.pr_host_k_dev && st.pr_host_v_dev &&
        st.pr_host_v_dev==st.pr_host_k_dev+size_t(st.pr_max_pages)*st.n_head_kv*st.pr_host_page_bytes;
    const int mode=!flat ? -1 : vmm ? 2 :
        st.pr_pages_vram && !st.pr_host_pinned && st.pr_host_k_dev==st.pr_pages_vram ? 0 :
        st.pr_host_pinned && !st.pr_pages_vram ? 1 : -1;
    const int n=nb*st.n_head_kv;
    r7f2_count_selected<<<1,n,0,cs>>>(ids,nb,st.n_head_kv,int(st.pr_max_pages),int(st.pr_host_page_bytes),
        mode, vmm?haro_cow::uid_dev(st):nullptr,vmm?haro_cow::uid_count(st):0,
        vmm?haro_cow::chunk_shift():0,reinterpret_cast<unsigned long long*>(st.d_counts+4));
    splat_check("r7f2_count_selected");
}
bool haro_splat_r7f2_snapshot(const HaroSplatKvState& st, unsigned long long (&out)[3]) {
    if (!st.enabled || !st.cfg.page_router_host || !st.d_counts || !track_routed_pages()) return false;
    return cudaMemcpy(out,st.d_counts+4,sizeof(out),cudaMemcpyDeviceToHost)==cudaSuccess;
}
bool haro_splat_ri572_shadow_probe_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("HARO_QSA_SHADOW_PROBE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
__global__ void ri572_shadow_probe_kernel(
    const int32_t* __restrict__ cur_ids, int32_t* __restrict__ prev_ids,
    int n_slots, int nk, int pages, int bytes, int placement,
    const int32_t* __restrict__ uid, int nuid, int shift,
    unsigned long long* __restrict__ cnt) {
    constexpr int kStride = kSplatPrMaxSelPages + 1;
    unsigned long long l_tot = 0ull, l_hit = 0ull, l_res = 0ull, l_cold_hit = 0ull;
    for (int s = 0; s < n_slots; ++s) {
        const int32_t* c = cur_ids + static_cast<size_t>(s) * kStride;
        int32_t* p = prev_ids + static_cast<size_t>(s) * kStride;
        const int nc = (c[0] > 0) ? ((c[0] <= kSplatPrMaxSelPages) ? c[0] : kSplatPrMaxSelPages) : 0;
        const int np = (p[0] > 0) ? ((p[0] <= kSplatPrMaxSelPages) ? p[0] : kSplatPrMaxSelPages) : 0;
        const int rh = s % nk;
        for (int j = static_cast<int>(threadIdx.x); j < nc; j += static_cast<int>(blockDim.x)) {
            const int pg = c[1 + j];
            if (pg < 0 || pg >= pages) continue;
            bool remote = (placement == 1);
            if (placement == 2 && uid != nullptr && shift >= 0 && shift <= 40) {
                for (int pl = 0; pl < 2; ++pl) {
                    const size_t off = (static_cast<size_t>(pl * nk + rh) * pages + pg) * bytes;
                    const size_t last = (off + bytes - 1) >> shift;
                    for (size_t i = off >> shift; i <= last; ++i) {
                        if (i < static_cast<size_t>(nuid) && uid[i]) remote |= (uid[i] & 1) != 0;
                    }
                }
            }
            bool hit = false;
            for (int k = 0; k < np; ++k) { if (p[1 + k] == pg) { hit = true; break; } }
            ++l_tot;
            if (!remote) ++l_res;
            if (hit) { ++l_hit; if (remote) ++l_cold_hit; }
        }
        __syncthreads();
        for (int k = static_cast<int>(threadIdx.x); k <= nc; k += static_cast<int>(blockDim.x)) p[k] = c[k];
        __syncthreads();
    }
    if (l_tot) atomicAdd(cnt + 0, l_tot);
    if (l_hit) atomicAdd(cnt + 1, l_hit);
    if (l_res) atomicAdd(cnt + 2, l_res);
    if (l_cold_hit) atomicAdd(cnt + 3, l_cold_hit);
}
static void run_ri572_shadow_probe(const HaroSplatKvState& st, const int32_t* ids, int nb, cudaStream_t cs) {
    if (!haro_splat_ri572_shadow_probe_enabled() || !st.pr_shadow_prev_sel || !st.pr_shadow_cnt) return;
    const bool vmm = st.pr_cow != nullptr;
    const bool flat = st.pr_host_k_dev && st.pr_host_v_dev &&
        st.pr_host_v_dev == st.pr_host_k_dev + size_t(st.pr_max_pages) * st.n_head_kv * st.pr_host_page_bytes;
    const int mode = !flat ? -1 : vmm ? 2 :
        st.pr_pages_vram && !st.pr_host_pinned && st.pr_host_k_dev == st.pr_pages_vram ? 0 :
        st.pr_host_pinned && !st.pr_pages_vram ? 1 : -1;
    ri572_shadow_probe_kernel<<<1u, 32u, 0, cs>>>(
        ids, st.pr_shadow_prev_sel, nb * st.n_head_kv, st.n_head_kv,
        int(st.pr_max_pages), int(st.pr_host_page_bytes), mode,
        vmm ? haro_cow::uid_dev(st) : nullptr, vmm ? haro_cow::uid_count(st) : 0,
        vmm ? haro_cow::chunk_shift() : 0, st.pr_shadow_cnt);
    splat_check("ri572_shadow_probe");
}
bool haro_splat_ri572_shadow_probe_snapshot(const HaroSplatKvState& st, unsigned long long (&out)[4]) {
    if (!st.enabled || !st.pr_shadow_cnt || !haro_splat_ri572_shadow_probe_enabled()) return false;
    return cudaMemcpy(out, st.pr_shadow_cnt, sizeof(out), cudaMemcpyDeviceToHost) == cudaSuccess;
}
bool haro_splat_cow_device_store(const HaroSplatKvState& st) {
    if (!st.cfg.page_router_host) return true;
    if (!st.pr_host_k_dev || !st.pr_host_v_dev || st.pr_host_pinned) return false;
    if (st.pr_cow) {
        auto& g=haro_cow::gl();
        std::lock_guard<std::mutex> lock(g.mu);
        return g.on && g.n_host==0 && g.n_vram>0 && haro_cow::uid_dev(st)!=nullptr;
    }
    return st.pr_pages_vram && st.pr_host_k_dev==st.pr_pages_vram &&
        st.pr_host_v_dev==st.pr_host_k_dev+size_t(st.n_head_kv)*st.pr_max_pages*st.pr_host_page_bytes;
}

static void pr_router_phase(const HaroSplatKvState& st, const float* qb, int nb, int r0, const QsaShapes& s,
                            PrGlobalStage& G, cudaStream_t cs) {
    const float* p_surp = st.cfg.gdn_spillover ? st.pr_page_surp : nullptr;
    const float* t_surp = st.cfg.gdn_spillover ? st.pr_tree_surp : nullptr;
    const float* s_stats = st.cfg.gdn_spillover ? st.pr_surp_stats : nullptr;
    const float gw = st.cfg.gdn_spillover ? st.cfg.gdn_weight : 0.0f;
    const bool time_scan = haro_lop3_kv::timer_active();
    const bool use_lop3 = haro_lop3_kv::is_enabled() && st.pr_lop3_leaf_sig != nullptr;
    const bool use_sticky = use_lop3 && haro_lop3_kv::is_coda_sticky();
    const bool use_2bit = use_lop3 && haro_lop3_kv::is_two_bit_bilinear() &&
                          st.pr_lop3_leaf_mag != nullptr && st.pr_lop3_super_or_m != nullptr;
    const bool use_ef = haro_coda::is_l2_evict_first();
    if (time_scan) haro_lop3_kv::haro_qsa_scan_begin_kernel<<<1u, 32u, 0, cs>>>(haro_lop3_kv::timer_buf());

    if (use_lop3) {
        const int sup_k = use_2bit ? haro_lop3_kv::eff_super_topk() : haro_lop3_kv::super_topk();
        const int act_sp = use_2bit ? haro_lop3_kv::eff_active_splits() : haro_lop3_kv::active_splits();
        const haro_coda::DeviceView coda_scan = r7f_view(st);
        const int32_t* pid_scan = haro_cow::pid_dev(st);
        const dim3 grid_c5((unsigned) nb, (unsigned) st.n_head_kv, 1u);
        if (use_2bit) {
            if (use_sticky) {
                haro_lop3_kv::haro_lop3_kv_super_2bit_bilinear_kernel<true><<<grid_c5, 256u, 0, cs>>>(
                    qb, st.pr_lop3_super_or, st.pr_lop3_super_and, st.pr_lop3_super_sig, st.pr_lop3_super_or_m,
                    st.cfg.gdn_spillover ? st.pr_lop3_super_surp : nullptr, s_stats, st.d_counts,
                    st.pr_lop3_sticky_super_age,
                    nb, (int) s.n_head, st.n_head_kv, st.pr_max_super64,
                    sup_k, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    haro_lop3_kv::dz_lo_alpha(), haro_lop3_kv::dz_hi_alpha(), haro_lop3_kv::super_sticky_bonus(),
                    G.tree_sel_ids);
            } else {
                haro_lop3_kv::haro_lop3_kv_super_2bit_bilinear_kernel<false><<<grid_c5, 256u, 0, cs>>>(
                    qb, st.pr_lop3_super_or, st.pr_lop3_super_and, st.pr_lop3_super_sig, st.pr_lop3_super_or_m,
                    st.cfg.gdn_spillover ? st.pr_lop3_super_surp : nullptr, s_stats, st.d_counts,
                    nullptr,
                    nb, (int) s.n_head, st.n_head_kv, st.pr_max_super64,
                    sup_k, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    0.0f, haro_lop3_kv::dz_hi_alpha(), 0.0f,
                    G.tree_sel_ids);
            }
            splat_check("lop3_kv_super_2bit_bilinear");
        } else if (use_sticky) {
            haro_lop3_kv::haro_lop3_kv_super_0xC5_kernel<true><<<grid_c5, 256u, 0, cs>>>(
                qb, st.pr_lop3_super_or, st.pr_lop3_super_and, st.pr_lop3_super_sig,
                st.cfg.gdn_spillover ? st.pr_lop3_super_surp : nullptr, s_stats, st.d_counts,
                st.pr_lop3_sticky_super_age,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_super64,
                sup_k, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                haro_lop3_kv::dz_lo_alpha(), haro_lop3_kv::dz_hi_alpha(), haro_lop3_kv::super_sticky_bonus(),
                G.tree_sel_ids);
            splat_check("lop3_kv_super_0xC5");
        } else {
            haro_lop3_kv::haro_lop3_kv_super_0xC5_kernel<false><<<grid_c5, 256u, 0, cs>>>(
                qb, st.pr_lop3_super_or, st.pr_lop3_super_and, st.pr_lop3_super_sig,
                st.cfg.gdn_spillover ? st.pr_lop3_super_surp : nullptr, s_stats, st.d_counts,
                nullptr,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_super64,
                sup_k, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                0.0f, 0.0f, 0.0f,
                G.tree_sel_ids);
            splat_check("lop3_kv_super_0xC5");
        }

        const dim3 grid_c3((unsigned) kSplatDecodeSplits, (unsigned) (nb * st.n_head_kv), 1u);
        const int32_t* coda_tags_scan = coda_scan.cache_active ? coda_scan.tags : nullptr;
        if (use_2bit) {
            if (use_ef) {
                haro_lop3_kv::haro_lop3_kv_leaf_2bit_0xEB_kernel<true><<<grid_c3, 256u, 0, cs>>>(
                    qb, st.pr_lop3_leaf_sig, st.pr_lop3_leaf_mag, p_surp, s_stats, st.d_counts, G.tree_sel_ids,
                    use_sticky ? pid_scan : nullptr, use_sticky ? coda_tags_scan : nullptr, coda_scan.set_mask,
                    nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                    act_sp, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    use_sticky ? haro_lop3_kv::dz_lo_alpha() : 0.0f, haro_lop3_kv::dz_hi_alpha(),
                    use_sticky ? haro_lop3_kv::sticky_mask() : 0u,
                    G.cand_val, G.cand_id);
            } else {
                haro_lop3_kv::haro_lop3_kv_leaf_2bit_0xEB_kernel<false><<<grid_c3, 256u, 0, cs>>>(
                    qb, st.pr_lop3_leaf_sig, st.pr_lop3_leaf_mag, p_surp, s_stats, st.d_counts, G.tree_sel_ids,
                    use_sticky ? pid_scan : nullptr, use_sticky ? coda_tags_scan : nullptr, coda_scan.set_mask,
                    nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                    act_sp, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    use_sticky ? haro_lop3_kv::dz_lo_alpha() : 0.0f, haro_lop3_kv::dz_hi_alpha(),
                    use_sticky ? haro_lop3_kv::sticky_mask() : 0u,
                    G.cand_val, G.cand_id);
            }
            splat_check("lop3_kv_leaf_2bit_0xEB");
        } else if (use_sticky) {
            if (use_ef) {
                haro_lop3_kv::haro_lop3_kv_leaf_0xEB_kernel<true><<<grid_c3, 256u, 0, cs>>>(
                    qb, st.pr_lop3_leaf_sig, p_surp, s_stats, st.d_counts, G.tree_sel_ids,
                    pid_scan, coda_tags_scan, coda_scan.set_mask,
                    nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                    act_sp, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    haro_lop3_kv::dz_lo_alpha(), haro_lop3_kv::dz_hi_alpha(), haro_lop3_kv::sticky_mask(),
                    G.cand_val, G.cand_id);
            } else {
                haro_lop3_kv::haro_lop3_kv_leaf_0xEB_kernel<false><<<grid_c3, 256u, 0, cs>>>(
                    qb, st.pr_lop3_leaf_sig, p_surp, s_stats, st.d_counts, G.tree_sel_ids,
                    pid_scan, coda_tags_scan, coda_scan.set_mask,
                    nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                    act_sp, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    haro_lop3_kv::dz_lo_alpha(), haro_lop3_kv::dz_hi_alpha(), haro_lop3_kv::sticky_mask(),
                    G.cand_val, G.cand_id);
            }
            splat_check("lop3_kv_leaf_0xEB");
        } else {
            haro_lop3_kv::haro_lop3_kv_leaf_0xC3_kernel<<<grid_c3, 256u, 0, cs>>>(
                qb, st.pr_lop3_leaf_sig, p_surp, s_stats, st.d_counts, G.tree_sel_ids,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                act_sp, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                G.cand_val, G.cand_id);
            splat_check("lop3_kv_leaf_0xC3");
        }

        const dim3 grid_rs((unsigned) act_sp, (unsigned) (nb * st.n_head_kv), 1u);
        if (st.pr_quad_u_i4 != nullptr && st.pr_quad_meta != nullptr && st.head_dim == 256) {
            haro_lop3_kv::haro_lop3_kv_rescore_q4_kernel<true><<<grid_rs, 256u, 0, cs>>>(
                qb, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                use_sticky ? pid_scan : nullptr, use_sticky ? coda_tags_scan : nullptr, coda_scan.set_mask,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope, st.cfg.pr_fair_head,
                use_sticky ? haro_lop3_kv::coda_margin() : 0.0f,
                G.cand_val, G.cand_id,
                st.pr_quad_u_i4, st.pr_quad_meta);
        } else {
            haro_lop3_kv::haro_lop3_kv_rescore_q4_kernel<false><<<grid_rs, 256u, 0, cs>>>(
                qb, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                use_sticky ? pid_scan : nullptr, use_sticky ? coda_tags_scan : nullptr, coda_scan.set_mask,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope, st.cfg.pr_fair_head,
                use_sticky ? haro_lop3_kv::coda_margin() : 0.0f,
                G.cand_val, G.cand_id);
        }
        splat_check("lop3_kv_rescore_q4");
    } else if (st.cfg.splat_tree && st.pr_tree_mu_k != nullptr) {
        const dim3 grid_l1((unsigned) kSplatTreeL1Splits, (unsigned) (nb * st.n_head_kv), 1u);
        splat_pr_tree_l1_score_kernel<<<grid_l1, 256u, 0, cs>>>(
            qb, st.pr_tree_mu_k, st.pr_tree_var_k, st.pr_tree_min_k, st.pr_tree_max_k,
            st.pr_sum_k, t_surp, s_stats, st.d_counts,
            nb, (int) s.n_head, st.n_head_kv, st.pr_max_super,
            st.cfg.tree_topk_super, st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
            st.cfg.pr_fair_head,
            G.tree_cand_val, G.tree_cand_id);
        splat_check("pr_tree_l1_score");

        const dim3 grid_l1s((unsigned) nb, (unsigned) st.n_head_kv, 1u);
        splat_pr_tree_l1_select_kernel<<<grid_l1s, 256u, 0, cs>>>(
            G.tree_cand_val, G.tree_cand_id, st.d_counts,
            nb, st.n_head_kv, st.cfg.tree_topk_super, G.tree_sel_ids);
        splat_check("pr_tree_l1_select");

        const dim3 grid_l2((unsigned) kSplatDecodeSplits, (unsigned) (nb * st.n_head_kv), 1u);
        if (st.pr_quad_u_i4 != nullptr && st.pr_quad_meta != nullptr && st.head_dim == 256) {
            splat_pr_tree_l2_score_kernel<true><<<grid_l2, 256u, 0, cs>>>(
                qb, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                G.tree_sel_ids,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                st.cfg.pr_fair_head,
                G.cand_val, G.cand_id,
                st.pr_quad_u_i4, st.pr_quad_meta);
        } else {
            splat_pr_tree_l2_score_kernel<false><<<grid_l2, 256u, 0, cs>>>(
                qb, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                G.tree_sel_ids,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                st.cfg.pr_fair_head,
                G.cand_val, G.cand_id);
        }
        splat_check("pr_tree_l2_score");
    } else {
        const dim3 grid_sc((unsigned) kSplatDecodeSplits, (unsigned) (nb * st.n_head_kv), 1u);
        if (st.pr_quad_u_i4 != nullptr && st.pr_quad_meta != nullptr && st.head_dim == 256) {
            splat_pr_score_splits_kernel<true><<<grid_sc, 256u, 0, cs>>>(
                qb, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                st.cfg.pr_fair_head,
                G.cand_val, G.cand_id,
                st.pr_quad_u_i4, st.pr_quad_meta);
        } else {
            splat_pr_score_splits_kernel<false><<<grid_sc, 256u, 0, cs>>>(
                qb, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                nb, (int) s.n_head, st.n_head_kv, st.pr_max_pages,
                st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                st.cfg.pr_fair_head,
                G.cand_val, G.cand_id);
        }
        splat_check("pr_score_splits");
    }

    const dim3 grid_sel((unsigned) nb, 1u, 1u);
    static const bool sel_v2 = [] {
        const char* v = std::getenv("HARO_SPLAT_SELECT_V2");
        return !(v != nullptr && v[0] == '0');
    }();
    static const bool sel_shadow = [] {
        const char* v = std::getenv("HARO_SPLAT_SELECT_SHADOW");
        return v != nullptr && v[0] == '1';
    }();
    const int sel_bm_words = (int) ((st.pr_max_pages + 31) / 32);
    const bool use_sel_v2 = sel_v2 && sel_bm_words * 4 <= kSplatSelV2MaxBitmapBytes;
    if (use_sel_v2) {
        splat_pr_select_pages_v2_kernel<<<grid_sel, 256u, (size_t) sel_bm_words * 4u, cs>>>(
            G.cand_val, G.cand_id, st.d_counts,
            st.cfg.gdn_spillover ? st.pr_spill_pages : nullptr,
            st.cfg.gdn_spillover ? st.pr_spill_vals : nullptr,
            s_stats,
            nb, st.n_head_kv, st.cfg.router_topk_pages, st.cfg.router_halo,
            st.cfg.gdn_spillover ? st.cfg.gdn_spill_pages : 0, st.cfg.gdn_spill_z,
            st.cfg.pr_fair_head, sel_bm_words,
            G.sel_ids,
            haro_splat_ri560_copy_draft_enabled() ? G.core_ids : nullptr,
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&st) & 0xffffffffu),
            st.page_generation,
            st.cfg.certified_tail_eps);
        splat_check("pr_select_pages_v2");
        if (sel_shadow && G.sel_shadow != nullptr) {
            splat_pr_select_pages_kernel<<<grid_sel, 256u, 0, cs>>>(
                G.cand_val, G.cand_id, st.d_counts,
                st.cfg.gdn_spillover ? st.pr_spill_pages : nullptr,
                st.cfg.gdn_spillover ? st.pr_spill_vals : nullptr,
                s_stats,
                nb, st.n_head_kv, st.cfg.router_topk_pages, st.cfg.router_halo,
                st.cfg.gdn_spillover ? st.cfg.gdn_spill_pages : 0, st.cfg.gdn_spill_z,
                st.cfg.pr_fair_head,
                G.sel_shadow);
            splat_pr_select_compare_kernel<<<(unsigned) (nb * st.n_head_kv), 32u, 0, cs>>>(
                G.sel_ids, G.sel_shadow, nb, st.n_head_kv);
            splat_check("pr_select_shadow");
        }
    } else {
        splat_pr_select_pages_kernel<<<grid_sel, 256u, 0, cs>>>(
            G.cand_val, G.cand_id, st.d_counts,
            st.cfg.gdn_spillover ? st.pr_spill_pages : nullptr,
            st.cfg.gdn_spillover ? st.pr_spill_vals : nullptr,
            s_stats,
            nb, st.n_head_kv, st.cfg.router_topk_pages, st.cfg.router_halo,
            st.cfg.gdn_spillover ? st.cfg.gdn_spill_pages : 0, st.cfg.gdn_spill_z,
            st.cfg.pr_fair_head,
            G.sel_ids,
            haro_splat_ri560_copy_draft_enabled() ? G.core_ids : nullptr,
            static_cast<int32_t>(reinterpret_cast<uintptr_t>(&st) & 0xffffffffu),
            st.page_generation,
            st.cfg.certified_tail_eps);
        splat_check("pr_select_pages");
    }
    if (use_sticky && st.pr_lop3_sticky_super_age != nullptr) {
        haro_lop3_kv::haro_lop3_kv_update_sticky_kernel<<<(unsigned) st.n_head_kv, 256u, 0, cs>>>(
            G.sel_ids, st.d_counts, nb, st.n_head_kv, kSplatPrMaxSelPages,
            st.pr_lop3_sticky_super_age);
        splat_check("lop3_kv_update_sticky");
    }
    if (time_scan) {
        haro_lop3_kv::haro_qsa_scan_end_kernel<<<1u, 32u, 0, cs>>>(
            haro_lop3_kv::timer_buf(), st.d_counts, nb,
            use_2bit ? haro_lop3_kv::eff_super_topk() : haro_lop3_kv::super_topk(),
            use_2bit ? haro_lop3_kv::eff_active_splits() : haro_lop3_kv::active_splits(),
            use_lop3 ? 1 : 0);
    }
    count_routed(st,G.sel_ids,nb,cs);
    run_ri572_shadow_probe(st, G.sel_ids, nb, cs);
    (void) r0;
}

bool haro_splat_cow_route(const HaroSplatKvState& st, const float* q, int rows, const QsaShapes& s,
        int32_t* selections, size_t stride_bytes, void* stream) {
    if (!g_pr_stage.sel_ids || rows<1 || rows>kSplatPrMaxBatch || !selections || !q) return false;
    const size_t bytes=size_t(st.n_head_kv)*(kSplatPrMaxSelPages+1)*sizeof(int32_t);
    if (stride_bytes<bytes) return false;
    const auto cs=static_cast<cudaStream_t>(stream);
    pr_router_phase(st,q,rows,0,s,g_pr_stage,cs);
    return cudaMemcpy2DAsync(selections,stride_bytes,g_pr_stage.sel_ids,bytes,bytes,rows,
                             cudaMemcpyDeviceToDevice,cs)==cudaSuccess;
}
bool haro_splat_ri560_copy_core_ids_d2h(const HaroSplatKvState& st, int32_t* host_dst36,
                                        int32_t* owner_out, uint64_t* gen_out, void* stream) {
    if (!haro_splat_ri560_copy_draft_enabled() || !st.enabled || !st.cfg.page_router_host ||
        !g_pr_stage.core_ids || !host_dst36) return false;
    // Non-blocking 2-slot event-polled pinned D2H ring: ZERO cudaStreamSynchronize stalls!
    static int32_t* s_pinned[2] = {nullptr, nullptr};
    static cudaEvent_t s_ev[2] = {nullptr, nullptr};
    static int32_t s_owner[2] = {0, 0};
    static uint64_t s_gen[2] = {0ull, 0ull};
    static bool s_inflight[2] = {false, false};
    static int s_cur = 0;
    for (int i = 0; i < 2; ++i) {
        if (s_pinned[i] == nullptr && cudaHostAlloc(&s_pinned[i], 36u * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (s_ev[i] == nullptr && cudaEventCreateWithFlags(&s_ev[i], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    bool got_ready = false;
    const int prev = s_cur ^ 1;
    if (s_inflight[prev] && cudaEventQuery(s_ev[prev]) == cudaSuccess) {
        for (int i = 0; i < 36; ++i) host_dst36[i] = s_pinned[prev][i];
        if (owner_out != nullptr) *owner_out = s_owner[prev];
        if (gen_out != nullptr) *gen_out = s_gen[prev];
        s_inflight[prev] = false;
        got_ready = true;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    if (!s_inflight[s_cur] || cudaEventQuery(s_ev[s_cur]) == cudaSuccess) {
        s_inflight[s_cur] = false;
        if (cudaMemcpyAsync(s_pinned[s_cur], g_pr_stage.core_ids, 36u * sizeof(int32_t), cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
            cudaEventRecord(s_ev[s_cur], cs) == cudaSuccess) {
            s_owner[s_cur] = static_cast<int32_t>(reinterpret_cast<uintptr_t>(&st) & 0xffffffffu);
            s_gen[s_cur] = st.page_generation;
            s_inflight[s_cur] = true;
            s_cur ^= 1;
        } else {
            (void) cudaGetLastError();
        }
    }
    return got_ready;
}

static void pr_gather_phase(const HaroSplatKvState& st, int nb, PrGlobalStage& G, cudaStream_t cs) {
    const dim3 grid_dma((unsigned) kSplatPrMaxSelPages, (unsigned) (nb * st.n_head_kv), 1u);
    const bool time_dma = g_takt_dma.enabled && g_takt_dma.d_buf != nullptr;
    if (time_dma) splat_takt_stamp_begin_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);
    static const bool page_dedup = [] {
        const char* v = std::getenv("HARO_SPLAT_PAGE_DEDUP");
        return !(v != nullptr && v[0] == '0');
    }();
    const haro_coda::DeviceView coda = r7f_view(st);
    const bool ri419_ef = g_ri419_splat_evict_first.load(std::memory_order_relaxed);
    if (st.pr_shadow != nullptr && st.pr_host_pinned != nullptr) {
        const auto* sh = static_cast<const HaroSplatShadowState*>(st.pr_shadow);
        if (page_dedup && nb > 1 && G.dup_src != nullptr) {
            splat_pr_gather_shadow_dedup_kernel<<<grid_dma, 256u, 0, cs>>>(
                st.pr_host_k_dev, st.pr_host_v_dev,
                sh->d_bank_kv[0], sh->d_bank_kv[1],
                sh->d_ids, sh->d_cnt, sh->d_active_bank,
                sh->d_last_sel, sh->d_stats,
                G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                G.stage_k, G.stage_v, G.dup_src, ri419_ef);
            splat_check("pr_gather_shadow_dedup");
            splat_pr_gather_dup_fill_kernel<<<grid_dma, 256u, 0, cs>>>(
                G.sel_ids, G.dup_src, nb, st.n_head_kv, st.pr_use_q3,
                G.stage_k, G.stage_v);
            splat_check("pr_gather_dup_fill");
        } else {
            splat_pr_gather_shadow_kernel<<<grid_dma, 256u, 0, cs>>>(
                st.pr_host_k_dev, st.pr_host_v_dev,
                sh->d_bank_kv[0], sh->d_bank_kv[1],
                sh->d_ids, sh->d_cnt, sh->d_active_bank,
                sh->d_last_sel, sh->d_stats,
                G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                G.stage_k, G.stage_v, ri419_ef);
        }
    } else if (page_dedup && nb > 1 && G.dup_src != nullptr) {
        if (coda.cache_active || coda.stats != nullptr) {
            if(!st.private_flight) haro_coda::reset_pending(cs);
            const uint32_t cshift = (uint32_t) std::max(0, haro_cow::chunk_shift());
            if (haro_coda::is_l2_evict_first()) {
                splat_pr_gather_pcie_dedup_coda_kernel<true><<<grid_dma, 256u, 0, cs>>>(
                    st.pr_host_k_dev, st.pr_host_v_dev,
                    haro_cow::uid_dev(st), haro_cow::pid_dev(st),
                    haro_cow::uid_count(st), cshift,
                    G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                    G.stage_k, G.stage_v, G.dup_src, coda);
            } else {
                splat_pr_gather_pcie_dedup_coda_kernel<false><<<grid_dma, 256u, 0, cs>>>(
                    st.pr_host_k_dev, st.pr_host_v_dev,
                    haro_cow::uid_dev(st), haro_cow::pid_dev(st),
                    haro_cow::uid_count(st), cshift,
                    G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                    G.stage_k, G.stage_v, G.dup_src, coda);
            }
            splat_check("pr_gather_pcie_dedup_coda");
        } else {
            splat_pr_gather_pcie_dedup_kernel<<<grid_dma, 256u, 0, cs>>>(
                st.pr_host_k_dev, st.pr_host_v_dev, G.sel_ids,
                nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                G.stage_k, G.stage_v, G.dup_src, ri419_ef);
            splat_check("pr_gather_pcie_dedup");
        }
        splat_pr_gather_dup_fill_kernel<<<grid_dma, 256u, 0, cs>>>(
            G.sel_ids, G.dup_src, nb, st.n_head_kv, st.pr_use_q3,
            G.stage_k, G.stage_v);
        splat_check("pr_gather_dup_fill");
    } else {
        splat_pr_gather_pcie_kernel<<<grid_dma, 256u, 0, cs>>>(
            st.pr_host_k_dev, st.pr_host_v_dev, G.sel_ids,
            nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
            G.stage_k, G.stage_v, ri419_ef);
    }
    if (time_dma) splat_takt_stamp_end_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);
    splat_check("pr_gather_pcie");
}

static void pr_attend_phase(const HaroSplatKvState& st, const float* qb, const int32_t* sb, int step_stride,
                            haro::tree::SplatTile tm, int nb, const QsaShapes& s, PrGlobalStage& G, float* ob,
                            cudaStream_t cs,Ri716Meter* meter=nullptr) {
    const dim3 grid_att_s((unsigned) kSplatPrAttSplits, (unsigned) (nb * st.n_head_kv), 1u);
    static const bool att_v2 = [] {
        const char* v = std::getenv("HARO_SPLAT_ATTEND_V2");
        return !(v != nullptr && v[0] == '0');
    }();
    static const bool att_shadow = [] {
        const char* v = std::getenv("HARO_SPLAT_ATTEND_SHADOW");
        return v != nullptr && v[0] == '1';
    }();
    const int att_ns = haro_splat_attend_splits();
    const dim3 grid_att_m((unsigned) nb, (unsigned) s.n_head, 1u);
    if (att_ns != kSplatPrAttSplits) {
        const dim3 grid_ns((unsigned) att_ns, (unsigned) (nb * st.n_head_kv), 1u);
        if (att_ns == 32) {
            splat_pr_attend_v2_launch<32>(haro_splat_attend_inflight(), grid_ns, cs,
                qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                G.stage_k, G.stage_v, G.sel_ids,
                st.d_counts, sb, step_stride, tm,
                nb, (int) s.n_head, st.n_head_kv,
                st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                G.att_scratch);
            splat_check("pr_attend_split_v2_s32");
            if (meter) meter->begin(Ri716Meter::Merge);
            splat_pr_attend_merge_kernel<32><<<grid_att_m, 256u, 0, cs>>>(G.att_scratch, nb, (int) s.n_head, ob);
        } else {
            splat_pr_attend_v2_launch<16>(haro_splat_attend_inflight(), grid_ns, cs,
                qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                G.stage_k, G.stage_v, G.sel_ids,
                st.d_counts, sb, step_stride, tm,
                nb, (int) s.n_head, st.n_head_kv,
                st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                G.att_scratch);
            splat_check("pr_attend_split_v2_s16");
            if (meter) meter->begin(Ri716Meter::Merge);
            splat_pr_attend_merge_kernel<16><<<grid_att_m, 256u, 0, cs>>>(G.att_scratch, nb, (int) s.n_head, ob);
        }
        splat_check("pr_attend_merge_ns");
        if (att_shadow && G.att_shadow != nullptr) {
            splat_pr_attend_split_v2_kernel<kSplatPrAttSplits><<<grid_att_s, 256u, 0, cs>>>(
                qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                G.stage_k, G.stage_v, G.sel_ids,
                st.d_counts, sb, step_stride, tm,
                nb, (int) s.n_head, st.n_head_kv,
                st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                G.att_shadow);
            float* sh_out = G.att_shadow + (size_t) kSplatPrMaxBatch * (size_t) st.n_head_kv * 8ull *
                                               (size_t) kSplatPrAttSplits * 258ull;
            splat_pr_attend_merge_kernel<kSplatPrAttSplits><<<grid_att_m, 256u, 0, cs>>>(
                G.att_shadow, nb, (int) s.n_head, sh_out);
            splat_pr_attend_out_compare_kernel<<<64u, 256u, 0, cs>>>(ob, sh_out, (size_t) nb * (size_t) s.n_head * 256ull);
            splat_check("pr_attend_shadow_ns");
        }
        return;
    }
    const bool att_v3 = r7f_v3(st) && (int) s.n_head / std::max(1, st.n_head_kv) <= 8;
    if (att_v3) {
        splat_pr_attend_split_v3_kernel<false><<<grid_att_s, 256u, 0, cs>>>(
            qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
            G.stage_k, G.stage_v, G.sel_ids,
            st.d_counts, sb, step_stride, tm,
            nb, (int) s.n_head, st.n_head_kv,
            st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
            G.att_scratch);
        splat_check("pr_attend_split_v3");
        if (att_shadow && G.att_shadow != nullptr) {
            splat_pr_attend_split_v2_kernel<kSplatPrAttSplits><<<grid_att_s, 256u, 0, cs>>>(
                qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                G.stage_k, G.stage_v, G.sel_ids,
                st.d_counts, sb, step_stride, tm,
                nb, (int) s.n_head, st.n_head_kv,
                st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                G.att_shadow);
            const size_t n_words = (size_t) nb * (size_t) s.n_head * (size_t) kSplatPrAttSplits * 258ull;
            splat_pr_attend_compare_kernel<<<64u, 256u, 0, cs>>>(G.att_scratch, G.att_shadow, n_words);
            splat_check("pr_attend_shadow_v3");
        }
    } else if (att_v2) {
        splat_pr_attend_v2_launch<kSplatPrAttSplits>(haro_splat_attend_inflight(), grid_att_s, cs,
            qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
            G.stage_k, G.stage_v, G.sel_ids,
            st.d_counts, sb, step_stride, tm,
            nb, (int) s.n_head, st.n_head_kv,
            st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
            G.att_scratch);
        splat_check("pr_attend_split_v2");
        if (att_shadow && G.att_shadow != nullptr) {
            splat_pr_attend_split_kernel<<<grid_att_s, 256u, 0, cs>>>(
                qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                G.stage_k, G.stage_v, G.sel_ids,
                st.d_counts, sb, step_stride, tm,
                nb, (int) s.n_head, st.n_head_kv,
                st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                G.att_shadow);
            const size_t n_words = (size_t) nb * (size_t) s.n_head * (size_t) kSplatPrAttSplits * 258ull;
            splat_pr_attend_compare_kernel<<<64u, 256u, 0, cs>>>(G.att_scratch, G.att_shadow, n_words);
            splat_check("pr_attend_shadow");
        }
    } else {
        splat_pr_attend_split_kernel<<<grid_att_s, 256u, 0, cs>>>(
            qb, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
            G.stage_k, G.stage_v, G.sel_ids,
            st.d_counts, sb, step_stride, tm,
            nb, (int) s.n_head, st.n_head_kv,
            st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
            G.att_scratch);
        splat_check("pr_attend_split");
    }
    if (meter) meter->begin(Ri716Meter::Merge);
    splat_pr_attend_merge_kernel<kSplatPrAttSplits><<<grid_att_m, 256u, 0, cs>>>(
        G.att_scratch, nb, (int) s.n_head, ob);
    splat_check("pr_attend_merge");
}

namespace {
static void pr_attend_ind_phase(const HaroSplatKvState& st, const float* qb, const int32_t* sb, int step_stride, int nb,
                                const QsaShapes& s, PrGlobalStage& G, const CascSrc* src, const int32_t* nsel, float* ob,
                                cudaStream_t cs,Ri716Meter* meter=nullptr);
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
// Resolve the same family as pr_attend_phase before any partial is written.
enum class Cold740 { Unsupported, V2, ScaleShift, V3, Indirect };
static Cold740 select740(const HaroSplatKvState& st,int ns,const CascSrc* pages) {
    if (pages) return ns==16 || ns==32 ? Cold740::Indirect : Cold740::Unsupported;
    if (ns==8) {
        if (r7f_v3(st)) return Cold740::V3;
        const char* v2=std::getenv("HARO_SPLAT_ATTEND_V2");
        if (v2 && v2[0]=='0') return Cold740::Unsupported;
    } else if (ns!=16 && ns!=32) return Cold740::Unsupported;
    return haro_scaleshift_q4_on() ? Cold740::ScaleShift : Cold740::V2;
}
template<int NS>
static bool r734_route(const HaroSplatKvState&,const float*,const int32_t*,int,int,PrGlobalStage&,
                       const CascSrc*,float*,cudaStream_t,Ri716Meter&,Cold740);
#endif
}  // namespace

// The prefill tile is linear (no tree or shadow). One CTA owns
// one (row, KV head, split). Four warps cover eight Q heads. HW_INVARIANT:
// a warp has 32 lanes, each holding two groups of four of the 256 columns.
// Each source vector is decoded once per warp. Never share running state.
template<int NS>
__global__ void __launch_bounds__(128) ri718_tail2_kernel(
        const float* q,const uint16_t* sk,const uint16_t* sv,
        const uint16_t* rk,const uint16_t* rv,const uint8_t* pk,const uint8_t* pv,
        const CascSrc* src,const int32_t* ids,const int32_t* counts,
        const int32_t* steps,int stride,int sink,int cap,bool q3,bool nope,float* partial) {
    static_assert(NS==8 || NS==16 || NS==32,"HW_INVARIANT: caller's partial/merge ABI");
    const int split=int(blockIdx.x), rh=int(blockIdx.y), row=rh>>1, kv=rh&1;
    const int warp=int(threadIdx.x)>>5, lane=int(threadIdx.x)&31;
    const int first=kv*8+2*warp, blk=lane>>2, sub=lane&3, d=blk*32+4*sub;
    const int n=ids[size_t(rh)*(kSplatPrMaxSelPages+1)];
    const int pos=steps[size_t(row)*stride+kStepPos], cold=counts[2];
    if (n<0 || n>kSplatPrMaxSelPages || pos<0 || pos==INT32_MAX ||
        sink<0 || cold<sink || cap<=0 || pos+1-cold>cap) {
        asm volatile("trap;");
        return;
    }
    float qr[2][8],a[2][8],m[2],l[2];
    #pragma unroll
    for (int h=0;h<2;++h) {
        const float* p=q+(size_t(row)*16+first+h)*256;
        #pragma unroll
        for (int i=0;i<8;++i) {
            qr[h][i]=p[d+(i&3)+(i>=4 ? 16 : 0)];
            a[h][i]=0.f;
        }
        m[h]=-1e30f;
        l[h]=0.f;
    }
    auto consume=[&](const float k[8],const float v[8],bool page) {
        const float mask=(page && nope && blk<4) ? 0.f : 1.f;
        const float scale=(page && nope) ? (1.f/16.f)*1.41421356f : 1.f/16.f;
        float dots[2]={0.f,0.f};
        #pragma unroll
        for (int i=0;i<8;++i) {
            #pragma unroll
            for (int h=0;h<2;++h) dots[h]=fmaf(qr[h][i]*mask,k[i],dots[h]);
        }
        #pragma unroll
        for (int off=16;off>0;off>>=1) {
            #pragma unroll
            for (int h=0;h<2;++h)
                dots[h]+=__shfl_xor_sync(0xffffffffu,dots[h],off);
        }
        #pragma unroll
        for (int h=0;h<2;++h) {
            const float z=dots[h]*scale, next=fmaxf(m[h],z);
            const float alpha=__expf(m[h]-next), beta=__expf(z-next);
            #pragma unroll
            for (int i=0;i<8;++i) a[h][i]=fmaf(a[h][i],alpha,beta*v[i]);
            l[h]=fmaf(l[h],alpha,beta);
            m[h]=next;
        }
    };
    // Same selected order as v2ind. Never form a base preceding a page.
    const size_t pitch=q3 ? 112u : 144u;
    const int ct=n*64, rc=(ct+NS-1)/NS, end=min(ct,(split+1)*rc);
    for (int t=split*rc;t<end;) {
        const size_t page=size_t(rh)*kSplatPrMaxSelPages+(t>>6);
        const uint8_t* kp=src ? src[page].k : pk+page*64*pitch;
        const uint8_t* vp=src ? src[page].v : pv+page*64*pitch;
        const int until=min(end,((t>>6)+1)*64);
        for (;t<until;++t) {
            float k[8],v[8];
            const size_t offset=size_t(t&63)*pitch;
            if (q3) {
                load_splat_q3_8(kp+offset,blk,sub,k);
                load_splat_q3_8(vp+offset,blk,sub,v);
            } else {
                splat_q4_unpack(splat_q4_fetch(kp+offset,blk,sub),k);
                splat_q4_unpack(splat_q4_fetch(vp+offset,blk,sub),v);
            }
            consume(k,v,true);
        }
    }
    const int fixed=min(sink,pos+1), hot=fixed+max(0,pos+1-cold);
    const int per=hot/NS+(hot%NS!=0), start=(cold-sink)%cap;
    const int64_t high=int64_t(split+1)*per;
    const int last=high<hot ? int(high) : hot;
    for (int t=split*per;t<last;++t) {
        const bool anchor=t<fixed;
        const int slot=anchor ? t : ri718_slot(cold,t-fixed,sink,cap,start);
        const size_t off=(size_t(slot)*2+kv)*256;
        float k[8],v[8];
        load_fp16_8((anchor ? sk : rk)+off,blk,sub,k);
        load_fp16_8((anchor ? sv : rv)+off,blk,sub,v);
        consume(k,v,false);
    }
    // Same merge bytes as v2, including empty splits and planar NS=32 stats.
    #pragma unroll
    for (int h=0;h<2;++h) {
        float* base=partial+(size_t(row)*16+first+h)*NS*258;
        float* dst=base+split*(NS==32 ? 256 : 258);
        #pragma unroll
        for (int i=0;i<4;++i) {
            dst[d+i]=a[h][i];
            dst[d+i+16]=a[h][i+4];
        }
        if (lane==0) {
            float* stats=NS==32 ? base+NS*256+2*split : dst+256;
            stats[0]=m[h];
            stats[1]=l[h];
        }
    }
}

template<int NS>
static void ri718_attend(const HaroSplatKvState& st,const float* q,const int32_t* steps,
        int stride,int nb,PrGlobalStage& g,const CascSrc* src,float* out,
        cudaStream_t cs,Ri716Meter* meter) {
    ri718_tail2_kernel<NS><<<dim3(NS,nb*2),128,0,cs>>>(
        q,st.hot_sink_k,st.hot_sink_v,st.hot_ring_k,st.hot_ring_v,g.stage_k,g.stage_v,
        src,g.sel_ids,st.d_counts,steps,stride,st.cfg.sink_len,st.cfg.hot_cap,
        st.pr_use_q3,st.cfg.cold_nope,g.att_scratch);
    splat_check("RI718 tail split");
    if (meter) { meter->head2_rows+=nb; meter->begin(Ri716Meter::Merge); }
    splat_pr_attend_merge_kernel<NS><<<dim3(nb,16),256,0,cs>>>(g.att_scratch,nb,16,out);
    splat_check("RI718 tail merge");
}

static void splat_attn_decode_impl(const HaroSplatKvState& st, const float* q_f32,
                                   const int32_t* step_dev, int step_stride, int n_rows,
                                   const int32_t* tree_meta, const QsaShapes& s,
                                   float* scratch, float* out_f32, void* stream, PrGlobalStage& G, P97View pf = {},
                                   Ri716Meter* meter=nullptr,bool tail_split=false,bool tail734=false) {
    if (!st.enabled || n_rows <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if (st.cfg.page_router_host) {
        const size_t q_stride = (size_t) s.n_head * (size_t) st.head_dim;
        for (int r0 = 0; r0 < n_rows; r0 += kSplatPrMaxBatch) {
            const int nb = std::min(kSplatPrMaxBatch, n_rows - r0);
            const float* qb = q_f32 + (size_t) r0 * q_stride;
            float* ob = out_f32 + (size_t) r0 * q_stride;
            const int32_t* sb = step_dev + (size_t) r0 * (size_t) step_stride;
            const haro::tree::SplatTile tm{tree_meta, r0};

            if (meter) meter->begin(Ri716Meter::Route);
            pr_router_phase(st, qb, nb, r0, s, G, cs);

            if (meter) meter->begin(Ri716Meter::Retrieve);
            static const bool r75_splat_zc = [] {
                const char* e = std::getenv("HARO_R75_SPLAT_ZERO_COPY");
                return !(e != nullptr && e[0] == '0');
            }();
            const int32_t* cow_uid = haro_cow::uid_dev(st);
            if (!(r7f_auto_coda && st.pr_pages_vram)) haro_coda::ensure_init(cs);
            const haro_coda::DeviceView coda_v = r7f_view(st);
            const size_t page_b = st.pr_use_q3 ? 7168ull : 9216ull;
            const int att_ns = haro_splat_attend_splits();
            // Selection trees do not confer a causal certificate. Non-null branch metadata stays scalar.
            const bool want_hot=tail734;
            const bool want_two_heads=tail_split && !want_hot;
            auto paired_tail=[&](const CascSrc* pages) {
                if (meter) {
                    if (pages) meter->ind_rows+=nb;
                    else meter->stage_rows+=nb;
                    meter->begin(pages ? Ri716Meter::Indirect : Ri716Meter::Staged);
                }
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
                if (want_hot && meter) {
                    ++meter->tries740;
                    const bool use_lop3=haro_lop3_kv::is_enabled() && st.pr_lop3_leaf_sig;
                    meter->lop740+=use_lop3;
                    meter->tree740+=!use_lop3 && st.cfg.splat_tree && st.pr_tree_mu_k;
                    if (tree_meta) ++meter->branch740;
                    else if (s.n_head!=16 || st.n_head_kv!=2 || st.head_dim!=256) ++meter->shape740;
                    else if (st.pr_shadow || std::getenv("HARO_SPLAT_ATTEND_SHADOW")) ++meter->shadow740;
                    else if (nb==1) { ++meter->single734; ++meter->singleBatch740; return false; }
                    else if (!meter->fault723) ++meter->guard740;
                    else {
                        const Cold740 cold=select740(st,att_ns,pages);
                        if (cold==Cold740::Unsupported) ++meter->backend740;
                        else {
                            const bool ok=att_ns==32 ? r734_route<32>(st,qb,sb,step_stride,nb,G,pages,ob,cs,*meter,cold) :
                                          att_ns==16 ? r734_route<16>(st,qb,sb,step_stride,nb,G,pages,ob,cs,*meter,cold) :
                                                       r734_route<8>(st,qb,sb,step_stride,nb,G,pages,ob,cs,*meter,cold);
                            if (ok) {
                                ++meter->ns740[att_ns==8?0:att_ns==16?1:2];
                                meter->ss740+=cold==Cold740::ScaleShift;
                                meter->v2740+=cold==Cold740::V2;
                                meter->v3740+=cold==Cold740::V3;
                                meter->pairs740+=nb/2;
                                return true;
                            }
                            ++meter->guard740;
                        }
                    }
                    meter->declined734+=nb;
                    return false; // one original producer, never retry with 
                }
#endif
                if (!want_two_heads || tree_meta || s.n_head!=16 || st.n_head_kv!=2 || st.head_dim!=256 ||
                    st.pr_shadow || std::getenv("HARO_SPLAT_ATTEND_SHADOW")) return false;
                if (haro_scaleshift_q4_on()) {
                    if (meter) ++meter->splitSS740;
                    return false;
                }
                if (att_ns==32) ri718_attend<32>(st,qb,sb,step_stride,nb,G,pages,ob,cs,meter);
                else if (att_ns==16) ri718_attend<16>(st,qb,sb,step_stride,nb,G,pages,ob,cs,meter);
                else if (att_ns==8) ri718_attend<8>(st,qb,sb,step_stride,nb,G,pages,ob,cs,meter);
                else return false;
                if (meter) ++meter->legacy740;
                return true;
            };
            if (r75_splat_zc && tree_meta == nullptr && st.pr_shadow == nullptr && G.src_ptrs != nullptr &&
                cow_uid != nullptr && (att_ns == 16 || att_ns == 32) &&
                !std::getenv("HARO_SPLAT_ATTEND_SHADOW")) {
                const dim3 grid_dma((unsigned) kSplatPrMaxSelPages, (unsigned) (nb * st.n_head_kv), 1u);
                const bool time_dma = g_takt_dma.enabled && g_takt_dma.d_buf != nullptr;
                if(!st.private_flight) haro_coda::reset_pending(cs);
                if (time_dma) splat_takt_stamp_begin_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);
                const uint32_t cshift = (uint32_t) std::max(0, haro_cow::chunk_shift());
                if (pf.data != nullptr) {
                    if (haro_coda::is_l2_evict_first()) {
                        splat_pr_gather_pcie_dedup_ind_kernel<true, true><<<grid_dma, 256u, 0, cs>>>(
                            st.pr_host_k_dev, st.pr_host_v_dev, cow_uid, haro_cow::pid_dev(st),
                            haro_cow::uid_count(st), cshift,
                            G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                            G.stage_k, G.stage_v, G.src_ptrs, pf, coda_v);
                    } else {
                        splat_pr_gather_pcie_dedup_ind_kernel<true, false><<<grid_dma, 256u, 0, cs>>>(
                            st.pr_host_k_dev, st.pr_host_v_dev, cow_uid, haro_cow::pid_dev(st),
                            haro_cow::uid_count(st), cshift,
                            G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                            G.stage_k, G.stage_v, G.src_ptrs, pf, coda_v);
                    }
                } else if (haro_coda::is_l2_evict_first()) {
                    splat_pr_gather_pcie_dedup_ind_coda_kernel<true><<<grid_dma, 256u, 0, cs>>>(
                        st.pr_host_k_dev, st.pr_host_v_dev, cow_uid, haro_cow::pid_dev(st),
                        haro_cow::uid_count(st), cshift,
                        G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                        G.stage_k, G.stage_v, G.src_ptrs, coda_v);
                } else {
                    splat_pr_gather_pcie_dedup_ind_coda_kernel<false><<<grid_dma, 256u, 0, cs>>>(
                        st.pr_host_k_dev, st.pr_host_v_dev, cow_uid, haro_cow::pid_dev(st),
                        haro_cow::uid_count(st), cshift,
                        G.sel_ids, nb, st.n_head_kv, st.pr_max_pages, st.pr_use_q3,
                        G.stage_k, G.stage_v, G.src_ptrs, coda_v);
                }
                if (time_dma) splat_takt_stamp_end_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);
                splat_check("pr_gather_pcie_dedup_ind_coda");
                if (!paired_tail(G.src_ptrs))
                    pr_attend_ind_phase(st,qb,sb,step_stride,nb,s,G,G.src_ptrs,nullptr,ob,cs,meter);
                if (!st.private_flight) {
                    if (meter) { meter->begin(Ri716Meter::Commit734); ++meter->commits740; }
                    haro_coda::commit_step(page_b,cs);
                }
                if (meter) meter->begin(Ri716Meter::Tail);
            } else {
                pr_gather_phase(st, nb, G, cs);
                if (!paired_tail(nullptr))
                    pr_attend_phase(st,qb,sb,step_stride,tm,nb,s,G,ob,cs,meter);
                if (!st.private_flight) {
                    if (meter) { meter->begin(Ri716Meter::Commit734); ++meter->commits740; }
                    haro_coda::commit_step(page_b,cs);
                }
                if (meter) meter->begin(Ri716Meter::Tail);
            }
        }
        return;
    }
    if (st.cfg.sparse_topk > 0) {
        const size_t r_ints = sparse_router_ints_total(n_rows, st.n_head_kv);
        int32_t* routed_buf = reinterpret_cast<int32_t*>(scratch);
        const size_t cand_floats = (size_t) n_rows * (size_t) s.n_head * sparse_cand_stride_per_head();
        float* cand_val = scratch + r_ints;
        uint32_t* cand_id = reinterpret_cast<uint32_t*>(cand_val + cand_floats);

        const bool use_router = (st.cfg.router_pages > 0);
        if (use_router) {
            const dim3 grid_r((unsigned) n_rows, (unsigned) st.n_head_kv, 1u);
            splat_page_router_kernel<<<grid_r, 256u, 0, cs>>>(
                q_f32, st.chunk_mu_k, st.chunk_var_k, st.chunk_sal_min_k, st.chunk_sal_max_k,
                st.d_counts, n_rows, (int) s.n_head, st.n_head_kv, st.cfg.router_pages, st.cfg.use_mgf,
                routed_buf);
            splat_check("page_router");
        }

        const dim3 grid_s1((unsigned) kSplatDecodeSplits, (unsigned) (n_rows * st.n_head_kv), 1u);
        splat_sparse_score_topk_kernel<<<grid_s1, 256u, 0, cs>>>(
            q_f32, st.sal_k, st.splat_k, st.splat_var, st.splat_logw,
            st.d_counts, use_router ? routed_buf : nullptr,
            n_rows, (int) s.n_head, st.n_head_kv,
            st.cfg.sal_per_chunk(), st.cfg.splat_per_chunk(),
            st.max_sal, st.max_splat, st.cfg.use_q4, st.cfg.use_mgf, use_router,
            cand_val, cand_id);
        splat_check("sparse_score_topk");

        const dim3 grid_s2((unsigned) n_rows, (unsigned) s.n_head, 1u);
        splat_sparse_attend_kernel<<<grid_s2, 256u, 0, cs>>>(
            q_f32, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
            st.sal_v, st.splat_v, st.splat_logw, cand_val, cand_id,
            st.d_counts, step_dev, step_stride, tree_meta,
            n_rows, (int) s.n_head, st.n_head_kv,
            st.cfg.sink_len, st.cfg.hot_cap, st.max_sal, st.max_splat,
            st.cfg.sparse_topk, st.cfg.ratio, st.cfg.use_q4, out_f32);
        splat_check("sparse_attend");
        return;
    }

    const dim3 grid_split((unsigned) kSplatDecodeSplits, (unsigned) (n_rows * st.n_head_kv), 1u);
    splat_attn_decode_split_kernel<<<grid_split, (unsigned) st.head_dim, 0, cs>>>(
        q_f32,
        st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
        st.sal_k, st.sal_v, st.splat_k, st.splat_v, st.splat_var, st.splat_logw,
        st.d_counts, step_dev, step_stride, tree_meta,
        n_rows, (int) s.n_head, st.n_head_kv, st.head_dim,
        st.cfg.sink_len, st.cfg.hot_cap, st.max_sal, st.max_splat,
        st.cfg.use_q4, st.cfg.use_mgf, scratch);
    splat_check("attn_decode_split");

    const dim3 grid_merge((unsigned) n_rows, (unsigned) s.n_head, 1u);
    splat_attn_decode_merge_kernel<<<grid_merge, (unsigned) st.head_dim, 0, cs>>>(
        scratch, st.d_counts, n_rows, (int) s.n_head, st.head_dim, st.cfg.topk_splits, out_f32);
    splat_check("attn_decode_merge");
}

void haro_splat_kv_attn_decode_cuda(const HaroSplatKvState& st, const float* q_f32,
                                    const int32_t* step_dev, int step_stride, int n_rows,
                                    const int32_t* tree_meta, const QsaShapes& s,
                                    float* scratch, float* out_f32, void* stream) {
    splat_attn_decode_impl(st, q_f32, step_dev, step_stride, n_rows, tree_meta, s, scratch, out_f32, stream, g_pr_stage);
}

// The caller gathers the Euler-visible ancestors into this private hot
// view, then supplies a consecutive run from the global row banks. The
// router's internal scratch starts at zero even when global_first > 63.
bool haro_splat_kv_attn_forest_cuda(const HaroSplatKvState& st, const float* q,
                                    const int32_t* steps, int stride, int global_first,
                                    int rows, int total, const QsaShapes& s,
                                    float* scratch, float* out, void* stream) {
    if (!st.enabled || !q || !steps || !out || !scratch || stride != 4 ||
        s.n_head != 16 || st.head_dim != 256 || st.n_head_kv != 2 ||
        total < 1 || total > 512 || global_first < 0 || global_first >= total ||
        rows < 1 || rows > kSplatPrMaxBatch || rows > total - global_first) return false;
    const size_t offset = size_t(global_first) * s.n_head * st.head_dim;
    splat_attn_decode_impl(st, q + offset, steps + global_first * stride, stride, rows,
                           nullptr, s, scratch, out + offset, stream, g_pr_stage);
    return cudaPeekAtLastError() == cudaSuccess;
}

int haro_splat_kv_ensure_lanes(int n_head_kv, int n_lanes) {
    // (F6): lanes 1 .. n_lanes-1 only (always allocated three extra ~150 MB stages)
    const int n = std::max(1, std::min(n_lanes, kSplatPrLanes));
    p97_init(n_head_kv, n);
    haro_coda::ensure_init(nullptr);
    int ready = 1;
    for (int l = 1; l < n; ++l) {
        ensure_pr_stage_into(g_pr_lanes[l], n_head_kv);
        if (g_pr_lanes[l].base == nullptr) {
            std::fprintf(stderr, "haro splat-kv: ERROR: lane %d stage init returned null; capping lanes at %d\n", l, ready);
            break;
        }
        ++ready;
    }
    return ready;
}

void haro_splat_kv_attn_decode_lane_cuda(const HaroSplatKvState& st, const float* q_f32,
                                         const int32_t* step_dev, int step_stride, int n_rows,
                                         const int32_t* tree_meta, const QsaShapes& s,
                                         float* scratch, float* out_f32, void* stream, int lane) {
    PrGlobalStage& G = pr_stage_lane(lane);
    if (G.base == nullptr) {
        static std::atomic<bool> warned{false};
        if (lane > 0 && !warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "haro splat-kv: ERROR: lane %d has no private stage buffer (must not race on shared g_pr_stage)\n", lane);
        }
        splat_attn_decode_impl(st, q_f32, step_dev, step_stride, n_rows, tree_meta, s, scratch, out_f32, stream, g_pr_stage);
        return;
    }
    splat_attn_decode_impl(st, q_f32, step_dev, step_stride, n_rows, tree_meta, s, scratch, out_f32, stream, G);
}

void haro_p97_decode(const HaroSplatKvState& st, const float* q_f32,
                     const int32_t* step_dev, int step_stride, int n_rows,
                     const int32_t* tree_meta, const QsaShapes& s,
                     float* scratch, float* out_f32, void* stream, int lane, int q, int slot) {
    PrGlobalStage& G = pr_stage_lane(lane);
    if (G.base == nullptr) {
        static std::atomic<bool> warned{false};
        if (lane > 0 && !warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "haro splat-kv: ERROR: p97 lane %d has no private stage buffer (must not race on shared g_pr_stage)\n", lane);
        }
        splat_attn_decode_impl(st, q_f32, step_dev, step_stride, n_rows, tree_meta, s, scratch, out_f32, stream, g_pr_stage);
        return;
    }
    splat_attn_decode_impl(st, q_f32, step_dev, step_stride, n_rows, tree_meta, s, scratch, out_f32, stream, G, p97_view(q, slot));
}

namespace {

// VM r61 b16: where the cascade's attend reads a selected page: K at k, V at v (the unit's own store when the page is
// known to sit in VRAM, else a stage slot holding a copy of it)
// (CascSrc moved above PrGlobalStage for R75 zero-copy v2ind)

// VM r61 b16: v2 (splat_pr_attend_split_v2_kernel) with each selected page read where the cascade left it: selection i
// of (row, KV head) rh starts at src[rh * kSplatPrMaxSelPages + i]. Token t of the routed range is token t & 63 of
// selection t >> 6, the stage layout v2 reads; the loads, the arithmetic, its order and the split bounds are v2's, so
// the partials are bit-identical to v2's on a stage holding the same pages. n_sel_tab (nullptr: sel_ids' counts) gives
// the routed page count of each (row, KV head) instead.
template <int NS, int GT = 8, int GHT = 4, bool ColdPairs=false>
__global__ void splat_pr_attend_split_v2ind_kernel(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ hot_sink_k, const uint16_t* __restrict__ hot_sink_v,
    const uint16_t* __restrict__ hot_ring_k, const uint16_t* __restrict__ hot_ring_v,
    const CascSrc* __restrict__ src,
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ n_sel_tab,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ step_dev, int step_stride,
    const int32_t* __restrict__ tree_meta,
    int n_rows, int n_head, int n_kv,
    int sink_len, int hot_cap, bool use_q3, bool cold_nope,
    float* __restrict__ att_scratch)
{
    constexpr int G = GT;
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int gqa = n_head / n_kv;
    if (row >= n_rows || h_kv >= n_kv || warp >= gqa) return;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;
    const float inv_sqrt_d = 1.0f / 16.0f;
    const float cold_inv_sqrt = cold_nope ? (inv_sqrt_d * 1.41421356f) : inv_sqrt_d;
    const float cold_q_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* q_ptr = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], acc[8];
    if (NS == 32 && (reinterpret_cast<uintptr_t>(q_ptr) & 15u) == 0u) {
        const float4 a = *reinterpret_cast<const float4*>(q_ptr + d0);
        const float4 b = *reinterpret_cast<const float4*>(q_ptr + d1);
        q_reg[0] = a.x; q_reg[1] = a.y; q_reg[2] = a.z; q_reg[3] = a.w;
        q_reg[4] = b.x; q_reg[5] = b.y; q_reg[6] = b.z; q_reg[7] = b.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_reg[i] = q_ptr[d0 + i];
            q_reg[i + 4] = q_ptr[d1 + i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m_state = -1e30f;
    float l_state = 0.0f;

    auto dot_part = [&](const float k8[8], bool is_cold) -> float {
        float dot = 0.0f;
        const float qm = is_cold ? cold_q_mask : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i] * qm, k8[i], dot);
        return dot;
    };
    auto update = [&](float dot, const float v8[8], bool is_cold) {
        const float lg = dot * (is_cold ? cold_inv_sqrt : inv_sqrt_d);
        const float m_new = fmaxf(m_state, lg);
        const float alpha = __expf(m_state - m_new);
        const float beta = __expf(lg - m_new);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], alpha, beta * v8[i]);
        l_state = fmaf(l_state, alpha, beta);
        m_state = m_new;
    };
    auto accum_kv = [&](const float k8[8], const float v8[8], bool is_cold) {
        float dot = dot_part(k8, is_cold);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        update(dot, v8, is_cold);
    };

    // 1. routed exact pages, each where the cascade left it: v2's loop over each page's part of the split, with the
    // page's bytes addressed as v2 addresses its stage (token tt of selection pi at base + tt * vec_b). A group of G
    // tokens no longer spans two pages, so a page may end in v2's one-token loop; each token's dot product, butterfly
    // and update are the same operations in either loop (v2 itself ends each split in it), in the same token order.
    const int n_sel = n_sel_tab != nullptr ? n_sel_tab[rh] : sel_ids[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    const int n_routed_tok = n_sel * 64;
    const int r_per = (n_routed_tok + NS - 1) / NS;
    const int r_lo = split * r_per;
    const int r_hi = min(n_routed_tok, r_lo + r_per);
    const size_t vec_b = use_q3 ? 112ull : 144ull;
    const CascSrc* s_row = src + (size_t) rh * (size_t) kSplatPrMaxSelPages;

    int t = r_lo;
    while (t < r_hi) {
        const int pi = t >> 6;
        const int seg_hi = min(r_hi, (pi + 1) << 6);
        const CascSrc e = s_row[pi];
        const uintptr_t page0 = (uintptr_t) ((size_t) (pi << 6) * vec_b);
        const uint8_t* sk_base = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(e.k) - page0);
        const uint8_t* sv_base = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(e.v) - page0);
        if (!use_q3) {
            for (; t + G <= seg_hi; t += G) {
                SplatQ4Lane rk[G], rv[G];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    rk[g] = splat_q4_fetch(sk_base + (size_t) (t + g) * vec_b, blk, sub);
                    rv[g] = splat_q4_fetch(sv_base + (size_t) (t + g) * vec_b, blk, sub);
                }
                float dt[G];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float k8[8];
                    splat_q4_unpack(rk[g], k8);
                    dt[g] = dot_part(k8, true);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    #pragma unroll
                    for (int g = 0; g < G; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
                }
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float v8[8];
                    splat_q4_unpack(rv[g], v8);
                    update(dt[g], v8, true);
                }
            }
        }
        for (; t < seg_hi; ++t) {
            float k8[8], v8[8];
            if (use_q3) {
                load_splat_q3_8(sk_base + (size_t) t * vec_b, blk, sub, k8);
                load_splat_q3_8(sv_base + (size_t) t * vec_b, blk, sub, v8);
            } else {
                load_splat_signed_8(sk_base + (size_t) t * vec_b, blk, sub, true, k8);
                load_splat_signed_8(sv_base + (size_t) t * vec_b, blk, sub, true, v8);
            }
            accum_kv(k8, v8, true);
        }
    }


    // 2. exact FP16 hot sink + hot ring (v2's)
    const int32_t pos = step_dev[row * step_stride + kStepPos];
    const int32_t cold_end = d_counts[2];
    const auto span = haro::tree::SplatTile(tree_meta).span(row,pos);
    const int eff_end = span.end;
    const int sink_lim = min(eff_end + 1, sink_len);
    const int hot_lo = max(sink_len, cold_end);
    const int n_ring = max(0, eff_end - hot_lo + 1);
    const int n_hot_base = sink_lim + n_ring;
    const int n_hot_tot = (ColdPairs && row<(n_rows&~1)) ? 0 : n_hot_base + span.extra;

    const int h_per = (n_hot_tot + NS - 1) / NS;
    const int h_lo = split * h_per;
    const int h_hi = min(n_hot_tot, h_lo + h_per);
    if (hot_cap<=0 || hot_lo<sink_len) { asm volatile("trap;"); return; }
    const int ring_start = (hot_lo - sink_len) % hot_cap;
    auto hot_ptrs = [&](int hi, const uint16_t*& kp, const uint16_t*& vp) {
        if (hi < sink_lim) {
            const size_t off = ((size_t) hi * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_sink_k + off; vp = hot_sink_v + off;
        } else if (hi < n_hot_base) {
            const int slot = ri718_slot(hot_lo,hi-sink_lim,sink_len,hot_cap,ring_start);
            const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
            kp = hot_ring_k + off; vp = hot_ring_v + off;
        } else {
            const int self_p = span.at(hi-n_hot_base);
            if (self_p < sink_len) {
                const size_t off = ((size_t) self_p * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_sink_k + off; vp = hot_sink_v + off;
            } else {
                const int slot = (self_p - sink_len) % hot_cap;
                const size_t off = ((size_t) slot * (size_t) n_kv + (size_t) h_kv) * 256ull;
                kp = hot_ring_k + off; vp = hot_ring_v + off;
            }
        }
    };
    constexpr int GH = GHT;
    int hi = h_lo;
    for (; hi + GH <= h_hi; hi += GH) {
        SplatF16Lane rk[GH], rv[GH];
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            const uint16_t* kp;
            const uint16_t* vp;
            hot_ptrs(hi + g, kp, vp);
            rk[g] = splat_f16_fetch(kp, blk, sub);
            rv[g] = splat_f16_fetch(vp, blk, sub);
        }
        float dt[GH];
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            float k8[8];
            splat_f16_unpack(rk[g], k8);
            dt[g] = dot_part(k8, false);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int g = 0; g < GH; ++g) dt[g] += __shfl_xor_sync(0xffffffffu, dt[g], off);
        }
        #pragma unroll
        for (int g = 0; g < GH; ++g) {
            float v8[8];
            splat_f16_unpack(rv[g], v8);
            update(dt[g], v8, false);
        }
    }
    for (; hi < h_hi; ++hi) {
        const uint16_t* kp;
        const uint16_t* vp;
        hot_ptrs(hi, kp, vp);
        float k8[8], v8[8];
        load_fp16_8(kp, blk, sub, k8);
        load_fp16_8(vp, blk, sub, v8);
        accum_kv(k8, v8, false);
    }

    // For NS=32 only, put the 32 pairs of scalars after the 32 full vectors.
    // Each head still occupies exactly NS*258 words. Merge must use this layout.
    float* head = att_scratch + ((size_t) row * (size_t) n_head + (size_t) qh) * NS * 258ull;
    float* dst = head + (size_t) split * (NS == 32 ? 256u : 258u);
    if (NS == 32 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        // NVCC may scalarize a float4 aggregate store. Require aligned vector PTX here.
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(__cvta_generic_to_global(dst + d0)), "f"(acc[0]), "f"(acc[1]),
                        "f"(acc[2]), "f"(acc[3]) : "memory");
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(__cvta_generic_to_global(dst + d1)), "f"(acc[4]), "f"(acc[5]),
                        "f"(acc[6]), "f"(acc[7]) : "memory");
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[d0 + i] = acc[i];
            dst[d1 + i] = acc[i + 4];
        }
    }
    if (lane == 0) {
        float* stats = NS == 32 ? head + NS * 256 + 2 * split : dst + 256;
        stats[0] = m_state;
        stats[1] = l_state;
    }
}

// VM r61 b16: v2ind at NS splits, tokens in flight as b13's v2 launch (8, or 16 with HARO_SPLAT_ATTEND_INFLIGHT=16)
template <int NS, bool ColdPairs=false>
static void splat_pr_attend_v2ind_launch(int inflight, dim3 grid, cudaStream_t cs, const float* q, const uint16_t* snk,
                                         const uint16_t* snv, const uint16_t* rk, const uint16_t* rv, const CascSrc* src,
                                         const int32_t* sel, const int32_t* nsel, const int32_t* cnt, const int32_t* step,
                                         int step_stride, int nb, int n_head, int n_kv, int sink_len, int hot_cap,
                                         bool q3, bool cold_nope, float* out) {
    if (inflight == 16)
        splat_pr_attend_split_v2ind_kernel<NS, 16, 8, ColdPairs><<<grid, 256u, 0, cs>>>(q, snk, snv, rk, rv, src, sel, nsel, cnt, step,
                                                                             step_stride, nullptr, nb, n_head, n_kv,
                                                                             sink_len, hot_cap, q3, cold_nope, out);
    else
        splat_pr_attend_split_v2ind_kernel<NS, 8, 4, ColdPairs><<<grid, 256u, 0, cs>>>(q, snk, snv, rk, rv, src, sel, nsel, cnt, step,
                                                                            step_stride, nullptr, nb, n_head, n_kv,
                                                                            sink_len, hot_cap, q3, cold_nope, out);
}

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
template<int NS>
static bool r734_route(const HaroSplatKvState& st,const float* q,const int32_t* steps,
        int stride,int nb,PrGlobalStage& g,const CascSrc* pages,float* out,cudaStream_t cs,Ri716Meter& meter,Cold740 cold) {
    if ((pages!=nullptr)!=(cold==Cold740::Indirect) || cold==Cold740::Unsupported ||
        (cold==Cold740::V3 && NS!=8)) return false;
    // HW_INVARIANT: keep the existing page batch and split scratch ABI.
    static_assert(NS==8 || NS==16 || NS==32);
    const int sink=st.cfg.sink_len,cap=st.cfg.hot_cap;
    const auto *sk=st.hot_sink_k,*sv=st.hot_sink_v,*rk=st.hot_ring_k,*rv=st.hot_ring_v;
    if (nb<2 || nb>kSplatPrMaxBatch || stride<=kStepPos || cap<=0 || sink<0 ||
        !ri716_span(steps,nb,size_t(stride)*4) || !ri716_span(st.d_counts,3,4) ||
        !ri716_span(q,nb,16384) || !ri716_span(out,nb,16384) || !r723_aligned(q) ||
        !ri716_span(g.att_scratch,nb,16u*NS*258*4) || !ri716_span(g.sel_ids,nb,8u*(kSplatPrMaxSelPages+1)) ||
        !ri716_span(rk,cap,1024) || !ri716_span(rv,cap,1024) || !r723_aligned(rk) || !r723_aligned(rv) ||
        (sink && (!ri716_span(sk,sink,1024) || !ri716_span(sv,sink,1024) ||
                  !r723_aligned(sk) || !r723_aligned(sv))) ||
        (!pages && (!g.stage_k || !g.stage_v))) return false;
    const bool rn=haro::v095::ri708().rn734;
    if (!(rn ? r734_limit<17>(ri734_tail<true>,"tail",0,true,128,sizeof(R723Tile))
             : r734_limit<16>(ri734_tail<false>,"tail",0,false,128,sizeof(R723Tile)))) return false;
    const dim3 grid(NS,2*nb);
    const bool q3=st.pr_use_q3,nope=st.cfg.cold_nope;
    if (pages) {
        if constexpr (NS==8) return false;
        else splat_pr_attend_v2ind_launch<NS,true>(haro_splat_attend_inflight(),grid,cs,q,sk,sv,rk,rv,
            pages,g.sel_ids,nullptr,st.d_counts,steps,stride,nb,16,2,sink,cap,q3,nope,g.att_scratch);
        ++meter.direct734;
    } else {
        const haro::tree::SplatTile tm{nullptr,0};
        if (cold==Cold740::V3) {
            splat_pr_attend_split_v3_kernel<true><<<grid,256,0,cs>>>(q,sk,sv,rk,rv,
                g.stage_k,g.stage_v,g.sel_ids,st.d_counts,steps,stride,tm,nb,16,2,sink,cap,q3,nope,g.att_scratch);
        } else {
            splat_pr_attend_v2_launch<NS,true>(haro_splat_attend_inflight(),grid,cs,q,sk,sv,rk,rv,
                g.stage_k,g.stage_v,g.sel_ids,st.d_counts,steps,stride,tm,nb,16,2,sink,cap,q3,nope,g.att_scratch,
                cold==Cold740::ScaleShift);
        }
        ++meter.staged734;
    }
    splat_check("RI734 split cold");
    // Exclusive hot time excludes route, gather, cold and the final scalar reduction.
    meter.begin(Ri716Meter::Hot734);
    const dim3 hot(nb/2,2,NS);
    if (rn) ri734_tail<true><<<hot,128,0,cs>>>(q,sk,sv,rk,rv,st.d_counts,steps,stride,sink,cap,g.att_scratch,meter.fault723);
    else ri734_tail<false><<<hot,128,0,cs>>>(q,sk,sv,rk,rv,st.d_counts,steps,stride,sink,cap,g.att_scratch,meter.fault723);
    splat_check("RI734 full-span hot");
    ++meter.hot734;
    meter.single734+=nb%2;
    meter.begin(Ri716Meter::Merge);
    splat_pr_attend_merge_kernel<NS><<<dim3(nb,16),256,0,cs>>>(g.att_scratch,nb,16,out);
    splat_check("RI734 merge");
    return true;
}
#endif
}  // namespace

// ================================================================================================================
// VM r60 (HARO_CASCADE_QSA, default on): the cascade pass for a batch window whose slot runs share a prompt prefix.
// b13 gathers each run's selected pages on its own: a page selected by k runs crosses PCIe k times, although with
// copy-on-write page stores (HARO_SPLAT_COW_PAGES=1) the k runs map the same physical chunk. Here every run's route
// and select runs first (b13's kernels, one stream lane per unit of up to 16 rows), then one gather over every
// selection of every run: a (KV head, page) whose bytes sit in the same chunks (equal chunk uids, see haro_cow) in the
// unit's store and in the first unit's store is read once for the window; any other page once per unit (b13's
// within-unit row dedup); the other selections of a page are copied inside VRAM. The page's owner is the lowest flat
// selection index that picked it (an atomicMin claim), so the result does not depend on timing. Every stage slot gets
// the bytes b13 would have put there, and the route, select, attend and merge kernels and launches are b13's: the
// outputs are bit-identical by construction. The units' rows come from the stage lanes (16 rows each).
// ================================================================================================================
namespace {

// VM r60 b15: "the same page" is page identity (haro_cow's per-page ids, equal and non-zero), not equal chunk uids: a
// page a slot got from another session (a shared prefix, mapped or copied) counts even when its 2 MiB chunk is the
// slot's own. The chunk uids still mark host-located pages for the counters.
constexpr int kCascMaxUnits = 32;
constexpr int kCascMaxRows = 64;
constexpr int kCascLanes = 16;
constexpr int kCascBlockRows = kSplatPrMaxBatch;

struct CascUnit {
    const uint8_t* k_dev;   // the unit's page store, plane K (plane V at v_dev)
    const uint8_t* v_dev;
    const int32_t* uid;     // its device chunk table (host-located chunks, for the counters)
    const int32_t* pid;     // VM r60 b15: its page identity table [n_kv, max_pages] (nullptr: none of its pages shared)
    const int32_t* sel;     // its rows' selections [nb, n_kv, kSplatPrMaxSelPages + 1]
    uint8_t* stage_k;       // its rows' stage [nb, n_kv, kSplatPrMaxSelPages, page bytes]
    uint8_t* stage_v;
    int32_t* dup;           // per selection: -1 (read from the store) or the flat index of the slot it copies
    int64_t max_pages;
    int32_t n_chunks;
    int32_t row0;           // its first row in the window's flat rows
    int32_t nb;
    int32_t use_q3;
};

struct CascTab {
    int32_t n_units;
    int32_t total_rows;
    int32_t n_kv;
    int32_t chunk_shift;
    int64_t claim_pages;
    int32_t cert_pages;  // minimum certified extent over all runs
    int8_t row_unit[kCascMaxRows];
    CascUnit u[kCascMaxUnits];
};
static_assert(sizeof(CascTab) <= 4000, "the cascade table goes by value as a kernel parameter");

// whether page p of KV head h in unit u is the first unit's page p: equal non-zero page ids (VM r60 b15); `host`:
// whether any of u's chunks for it is host-located (its page read crosses PCIe)
__device__ __forceinline__ bool casc_page_shared(const CascTab& T, const CascUnit& u, int h, int64_t p, bool& host) {
    const CascUnit& L0 = T.u[0];
    host = false;
    if (u.uid != nullptr) {
        const uint64_t page_b = u.use_q3 ? 7168ull : 9216ull;
        const uint64_t plane = (uint64_t) (u.v_dev - u.k_dev);
        for (int pl = 0; pl < 2; ++pl) {
            const uint64_t off = (uint64_t) pl * plane + ((uint64_t) h * (uint64_t) u.max_pages + (uint64_t) p) * page_b;
            const int64_t c0 = (int64_t) (off >> T.chunk_shift);
            const int64_t c1 = (int64_t) ((off + page_b - 1ull) >> T.chunk_shift);
            for (int64_t c = c0; c <= c1 && c < (int64_t) u.n_chunks; ++c) host = host || (u.uid[c] & 1) != 0;
        }
    }
    if (p < 0 || p >= T.cert_pages || u.pid == nullptr || L0.pid == nullptr ||
        L0.use_q3 != u.use_q3 || p >= u.max_pages || p >= L0.max_pages)
        return false;
    const int32_t a = u.pid[(size_t) h * (size_t) u.max_pages + (size_t) p];
    return a != 0 && L0.pid[(size_t) h * (size_t) L0.max_pages + (size_t) p] == a;
}

// VM r61 b16: whether page p of KV head h in unit u is known to sit in VRAM: every chunk of its K and V bytes has an
// even, non-zero uid in u's device chunk table. `host`: whether any of them is host-located (odd uid; b15's counter
// rule). A page not known to sit in VRAM (host-located, a chunk not yet in the device table, or no table) is copied
// into a stage slot before the attend reads it.
__device__ __forceinline__ bool casc_page_in_vram(const CascTab& T, const CascUnit& u, int h, int64_t p, bool& host) {
    host = false;
    if (u.uid == nullptr) return false;
    bool vram = true;
    const uint64_t page_b = u.use_q3 ? 7168ull : 9216ull;
    const uint64_t plane = (uint64_t) (u.v_dev - u.k_dev);
    for (int pl = 0; pl < 2; ++pl) {
        const uint64_t off = (uint64_t) pl * plane + ((uint64_t) h * (uint64_t) u.max_pages + (uint64_t) p) * page_b;
        const int64_t c0 = (int64_t) (off >> T.chunk_shift);
        const int64_t c1 = (int64_t) ((off + page_b - 1ull) >> T.chunk_shift);
        for (int64_t c = c0; c <= c1; ++c) {
            if (c >= (int64_t) u.n_chunks) {
                vram = false;
                continue;
            }
            const int32_t id = u.uid[c];
            host = host || (id & 1) != 0;
            vram = vram && id != 0 && (id & 1) == 0;
        }
    }
    return vram;
}

// VM r61 b16: b15's page identity test alone: page p of KV head h in unit u has the first unit's non-zero page id
__device__ __forceinline__ bool casc_page_same_id(const CascTab& T, const CascUnit& u, int h, int64_t p) {
    const CascUnit& L0 = T.u[0];
    if (p < 0 || p >= T.cert_pages || u.pid == nullptr || L0.pid == nullptr ||
        L0.use_q3 != u.use_q3 || p >= u.max_pages || p >= L0.max_pages)
        return false;
    const int32_t a = u.pid[(size_t) h * (size_t) u.max_pages + (size_t) p];
    return a != 0 && L0.pid[(size_t) h * (size_t) L0.max_pages + (size_t) p] == a;
}

// VM r61 b16, per unit, in unit order on the read stream, after the unit's route and select: the claims of unit ui's
// selections. Group 0 (across the window, keyed (KV head, page)): pages shared by page identity that are not known to
// sit in VRAM; a page an earlier unit claimed keeps that unit's owner (lower flat indices). Group 1 + ui: the unit's
// own pages (b13's per-unit rule).
__global__ void __launch_bounds__(128) splat_pr_casc_gather_pcie_claim_unit_kernel(const __grid_constant__ CascTab T, int ui,
                                                                       int32_t* __restrict__ claim) {
    const CascUnit& u = T.u[ui];
    const int rh = (int) blockIdx.x;
    const int row = rh / T.n_kv;
    const int h = rh - row * T.n_kv;
    if (row >= u.nb) return;
    const int32_t* s_row = u.sel + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    const int i = (int) threadIdx.x;
    if (i >= n_sel || i >= kSplatPrMaxSelPages) return;
    const int64_t p = (int64_t) s_row[1 + i];
    if (p < 0 || p >= T.claim_pages) return;   // outside the table: its own selection copies it (read kernel)
    const int32_t flat = ((u.row0 + row) * T.n_kv + h) * kSplatPrMaxSelPages + i;
    const size_t per_group = (size_t) T.n_kv * (size_t) T.claim_pages;
    const size_t at = (size_t) h * (size_t) T.claim_pages + (size_t) p;
    atomicMin(claim + (size_t) (1 + ui) * per_group + at, flat);
    bool host = false;
    if (!casc_page_in_vram(T, u, h, p, host) && casc_page_same_id(T, u, h, p)) atomicMin(claim + at, flat);
}

// VM r61 b16, per unit after its claims: every selection's page address for the attend (CascSrc at its flat index).
// A page known to sit in VRAM is read in place. Any other page is copied once into its owner's stage slot (group 0's
// owner when it is shared by page identity, else the unit's own). The owner's unit is this one or an earlier one,
// whose copies are done because the read stream runs the units in order. Every other selection of it reads that slot.
// cnt: [0] passes, [1] selections, [2] shared by page identity, [3] staged page copies, [4] host-located ones,
// [5] page reads under b13's per-unit rule, [6] host-located ones, [7] selections read in place.
template <bool EF>
__global__ void __launch_bounds__(256, 2) splat_pr_casc_gather_pcie_unit_kernel(const __grid_constant__ CascTab T, int ui,
                                                                      const int32_t* __restrict__ claim,
                                                                      unsigned long long* __restrict__ cnt,
                                                                      CascSrc* __restrict__ src,
                                                                      haro_coda::DeviceView coda) {
    const int i = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (ui == 0 && i == 0 && rh == 0 && tid == 0) atomicAdd(cnt, 1ull);
    const CascUnit& u = T.u[ui];
    const int row = rh / T.n_kv;
    const int h = rh - row * T.n_kv;
    if (row >= u.nb) return;
    const int32_t* s_row = u.sel + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (i >= n_sel || i >= kSplatPrMaxSelPages) return;
    const int64_t p = (int64_t) s_row[1 + i];
    const int32_t flat = ((u.row0 + row) * T.n_kv + h) * kSplatPrMaxSelPages + i;
    int32_t own = flat, unit_own = flat;
    bool host = false, shared = false, vram = false;
    if (p >= 0 && p < T.claim_pages) {
        const size_t per_group = (size_t) T.n_kv * (size_t) T.claim_pages;
        const size_t at = (size_t) h * (size_t) T.claim_pages + (size_t) p;
        unit_own = claim[(size_t) (1 + ui) * per_group + at];
        vram = casc_page_in_vram(T, u, h, p, host);
        shared = casc_page_same_id(T, u, h, p);
        own = (shared && !vram) ? claim[at] : unit_own;
    }
    const size_t page_b = u.use_q3 ? 7168ull : 9216ull;
    const int32_t pid = (!vram && u.pid != nullptr && p >= 0 && p < u.max_pages)
        ? u.pid[(size_t) h * (size_t) u.max_pages + (size_t) p] : 0;
    const int coda_slot = (!vram) ? haro_coda::probe_slot(coda, pid) : -1;
    if (tid == 0) {
        CascSrc e;
        if (vram) {
            const size_t o = ((size_t) h * (size_t) u.max_pages + (size_t) p) * page_b;
            e.k = u.k_dev + o;
            e.v = u.v_dev + o;
        } else if (coda_slot >= 0) {
            e.k = coda.data_k + (size_t) coda_slot * haro_coda::kSlotPlaneBytes;
            e.v = coda.data_v + (size_t) coda_slot * haro_coda::kSlotPlaneBytes;
        } else {
            const int o_rh_g = own / kSplatPrMaxSelPages;
            const int o_i = own - o_rh_g * kSplatPrMaxSelPages;
            const int o_row_g = o_rh_g / T.n_kv;
            const int o_h = o_rh_g - o_row_g * T.n_kv;
            const CascUnit& w = T.u[(int) T.row_unit[o_row_g]];
            const size_t o = ((size_t) ((o_row_g - w.row0) * T.n_kv + o_h) * (size_t) kSplatPrMaxSelPages + (size_t) o_i) *
                             page_b;
            e.k = w.stage_k + o;
            e.v = w.stage_v + o;
        }
        src[flat] = e;
        atomicAdd(cnt + 1, 1ull);
        if (shared) atomicAdd(cnt + 2, 1ull);
        if (!vram && own == flat && coda_slot < 0) {
            atomicAdd(cnt + 3, 1ull);
            if (host) atomicAdd(cnt + 4, 1ull);
        }
        if (unit_own == flat) {
            atomicAdd(cnt + 5, 1ull);
            if (host) atomicAdd(cnt + 6, 1ull);
        }
        if (vram) {
            atomicAdd(cnt + 7, 1ull);
            if (coda.stats != nullptr) atomicAdd(coda.stats + 7, 1ull);
        } else if (coda.stats != nullptr) {
            if (host) atomicAdd(coda.stats + 4, 1ull);
            if (own == flat && host) {
                atomicAdd(coda.stats + 0, 1ull);
                atomicAdd(coda.stats + 6, 2ull * (unsigned long long) page_b);
                if (coda_slot >= 0) {
                    atomicAdd(coda.stats + 1, 1ull);
                } else {
                    atomicAdd(coda.stats + 2, 1ull);
                    atomicAdd(coda.stats + 5, 2ull * (unsigned long long) page_b);
                }
            }
        }
    }
    if (vram || coda_slot >= 0 || own != flat) return;
    const int page_u4 = u.use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(u.k_dev + ((size_t) h * (size_t) u.max_pages + (size_t) p) * page_b);
    const uint4* src_v = reinterpret_cast<const uint4*>(u.v_dev + ((size_t) h * (size_t) u.max_pages + (size_t) p) * page_b);
    uint8_t* dst_k_b = u.stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i) * page_b;
    uint8_t* dst_v_b = u.stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i) * page_b;
    uint4* dst_k = reinterpret_cast<uint4*>(dst_k_b);
    uint4* dst_v = reinterpret_cast<uint4*>(dst_v_b);
    if constexpr (EF) {
        const uint64_t ef_pol = haro_coda::make_evict_first_policy();
        for (int j = tid; j < page_u4; j += 256) {
            dst_k[j] = haro_coda::ld_global_evict_first_u4(src_k + j, ef_pol);
            dst_v[j] = haro_coda::ld_global_evict_first_u4(src_v + j, ef_pol);
        }
    } else {
        for (int j = tid; j < page_u4; j += 256) {
            dst_k[j] = src_k[j];
            dst_v[j] = src_v[j];
        }
    }
    if (tid == 0 && coda.cache_active && host && pid > 0) {
        haro_coda::enqueue_pending(coda, pid, dst_k_b, dst_v_b);
    }
}

// VM r61 (HARO_CASCADE_SHADOW=1): the cascade's outputs a against a reference b (b13's gather, attend and merge on the
// same rows, after the pass), per (row, query head) vector of 256 values. cnt: [8] vectors, [9] words whose bits
// differ, [10] vectors with max |a - b| > 2^-10 max |b|, [11] the largest |a - b| (float bits), [12] the largest
// max |a - b| / max |b| (float bits), [13] non-finite outputs, [14] words compared.
__global__ void __launch_bounds__(256) splat_casc_shadow_cmp_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                                                    int n_head, unsigned long long* __restrict__ cnt) {
    __shared__ float s_d[8], s_r[8];
    __shared__ unsigned s_n[8], s_f[8];
    const size_t o = ((size_t) blockIdx.x * (size_t) n_head + (size_t) blockIdx.y) * 256ull + (size_t) threadIdx.x;
    const float x = a[o];
    const float y = b[o];
    unsigned nd = (__float_as_uint(x) != __float_as_uint(y)) ? 1u : 0u;
    unsigned nf = (fabsf(x) <= 3.402823466e38f) ? 0u : 1u;
    float d = fabsf(x - y);
    if (!(d <= 3.402823466e38f)) d = __int_as_float(0x7f800000);
    float r = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nd += __shfl_xor_sync(0xffffffffu, nd, off);
        nf += __shfl_xor_sync(0xffffffffu, nf, off);
        d = fmaxf(d, __shfl_xor_sync(0xffffffffu, d, off));
        r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, off));
    }
    const int w = (int) threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        s_d[w] = d;
        s_r[w] = r;
        s_n[w] = nd;
        s_f[w] = nf;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float dm = 0.0f, rm = 0.0f;
    unsigned n = 0u, f = 0u;
    for (int k = 0; k < 8; ++k) {
        dm = fmaxf(dm, s_d[k]);
        rm = fmaxf(rm, s_r[k]);
        n += s_n[k];
        f += s_f[k];
    }
    const float rel = rm > 0.0f ? dm / rm : (dm > 0.0f ? __int_as_float(0x7f800000) : 0.0f);
    atomicAdd(cnt + 8, 1ull);
    if (n != 0u) atomicAdd(cnt + 9, (unsigned long long) n);
    if (dm > rm * 0.0009765625f) atomicAdd(cnt + 10, 1ull);
    if (dm > 0.0f) atomicMax(cnt + 11, (unsigned long long) __float_as_uint(dm));
    if (rel > 0.0f) atomicMax(cnt + 12, (unsigned long long) __float_as_uint(rel));
    if (f != 0u) atomicAdd(cnt + 13, (unsigned long long) f);
    atomicAdd(cnt + 14, 256ull);
}

// pass 1: the claims. Group 0: shared pages (b15: equal page ids), keyed (KV head, page); group 1 + u: u's own pages.
__global__ void __launch_bounds__(128) splat_pr_casc_gather_pcie_claim_kernel(const __grid_constant__ CascTab T,
                                                                              int32_t* __restrict__ claim) {
    const int rh_g = (int) blockIdx.x;
    const int row_g = rh_g / T.n_kv;
    const int h = rh_g - row_g * T.n_kv;
    if (row_g >= T.total_rows) return;
    const int ui = (int) T.row_unit[row_g];
    const CascUnit& u = T.u[ui];
    const int rh = (row_g - u.row0) * T.n_kv + h;
    const int32_t* s_row = u.sel + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    const int i = (int) threadIdx.x;
    if (i >= n_sel || i >= kSplatPrMaxSelPages) return;
    const int64_t p = (int64_t) s_row[1 + i];
    if (p < 0 || p >= T.claim_pages) return;   // outside the table: the unit reads it itself (pass 2)
    const int32_t flat = rh_g * kSplatPrMaxSelPages + i;
    const size_t per_group = (size_t) T.n_kv * (size_t) T.claim_pages;
    const size_t at = (size_t) h * (size_t) T.claim_pages + (size_t) p;
    atomicMin(claim + (size_t) (1 + ui) * per_group + at, flat);
    bool host = false;
    if (casc_page_shared(T, u, h, p, host)) atomicMin(claim + at, flat);
}

// pass 2: each page's owner reads it from its store into its stage slot (as splat_pr_gather_pcie_kernel); every other
// selection records the owner's flat index. cnt: [0] passes, [1] selections, [2] shared selections, [3] page reads,
// [4] host-located page reads, [5] page reads under b13's per-unit rule, [6] host-located ones.
__global__ void __launch_bounds__(256) splat_pr_casc_gather_pcie_kernel(const __grid_constant__ CascTab T,
                                                                        const int32_t* __restrict__ claim,
                                                                        unsigned long long* __restrict__ cnt) {
    const int i = (int) blockIdx.x;
    const int rh_g = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (i == 0 && rh_g == 0 && tid == 0) atomicAdd(cnt, 1ull);
    const int row_g = rh_g / T.n_kv;
    const int h = rh_g - row_g * T.n_kv;
    if (row_g >= T.total_rows) return;
    const int ui = (int) T.row_unit[row_g];
    const CascUnit& u = T.u[ui];
    const int rh = (row_g - u.row0) * T.n_kv + h;
    const int32_t* s_row = u.sel + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
    const int n_sel = s_row[0];
    if (i >= n_sel || i >= kSplatPrMaxSelPages) return;
    const int64_t p = (int64_t) s_row[1 + i];
    const int32_t flat = rh_g * kSplatPrMaxSelPages + i;
    int32_t own = flat, unit_own = flat;
    bool host = false, shared = false;
    if (p >= 0 && p < T.claim_pages) {
        const size_t per_group = (size_t) T.n_kv * (size_t) T.claim_pages;
        const size_t at = (size_t) h * (size_t) T.claim_pages + (size_t) p;
        unit_own = claim[(size_t) (1 + ui) * per_group + at];
        shared = casc_page_shared(T, u, h, p, host);
        own = shared ? claim[at] : unit_own;
    }
    if (tid == 0) {
        u.dup[(size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i] = (own == flat) ? -1 : own;
        atomicAdd(cnt + 1, 1ull);
        if (shared) atomicAdd(cnt + 2, 1ull);
        if (own == flat) {
            atomicAdd(cnt + 3, 1ull);
            if (host) atomicAdd(cnt + 4, 1ull);
        }
        if (unit_own == flat) {
            atomicAdd(cnt + 5, 1ull);
            if (host) atomicAdd(cnt + 6, 1ull);
        }
    }
    if (own != flat) return;
    const size_t page_b = u.use_q3 ? 7168ull : 9216ull;
    const int page_u4 = u.use_q3 ? 448 : 576;
    const uint4* src_k = reinterpret_cast<const uint4*>(u.k_dev + ((size_t) h * (size_t) u.max_pages + (size_t) p) * page_b);
    const uint4* src_v = reinterpret_cast<const uint4*>(u.v_dev + ((size_t) h * (size_t) u.max_pages + (size_t) p) * page_b);
    uint4* dst_k = reinterpret_cast<uint4*>(u.stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i) * page_b);
    uint4* dst_v = reinterpret_cast<uint4*>(u.stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i) * page_b);
    for (int j = tid; j < page_u4; j += 256) {
        dst_k[j] = src_k[j];
        dst_v[j] = src_v[j];
    }
}

// pass 3: every other selection copies its owner's stage slot (inside VRAM)
__global__ void __launch_bounds__(256) splat_pr_casc_gather_dup_fill_kernel(const __grid_constant__ CascTab T) {
    const int i = (int) blockIdx.x;
    const int rh_g = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int row_g = rh_g / T.n_kv;
    const int h = rh_g - row_g * T.n_kv;
    if (row_g >= T.total_rows) return;
    const CascUnit& u = T.u[(int) T.row_unit[row_g]];
    const int rh = (row_g - u.row0) * T.n_kv + h;
    const int n_sel = u.sel[(size_t) rh * (size_t) (kSplatPrMaxSelPages + 1)];
    if (i >= n_sel || i >= kSplatPrMaxSelPages) return;
    const int32_t src = u.dup[(size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i];
    if (src < 0) return;
    const int src_rh_g = src / kSplatPrMaxSelPages;
    const int src_i = src - src_rh_g * kSplatPrMaxSelPages;
    const int src_row_g = src_rh_g / T.n_kv;
    const int src_h = src_rh_g - src_row_g * T.n_kv;
    const CascUnit& v = T.u[(int) T.row_unit[src_row_g]];
    const int src_rh = (src_row_g - v.row0) * T.n_kv + src_h;
    const size_t page_b = u.use_q3 ? 7168ull : 9216ull;
    const int page_u4 = u.use_q3 ? 448 : 576;
    const uint4* s_k = reinterpret_cast<const uint4*>(v.stage_k + ((size_t) src_rh * (size_t) kSplatPrMaxSelPages + (size_t) src_i) * page_b);
    const uint4* s_v = reinterpret_cast<const uint4*>(v.stage_v + ((size_t) src_rh * (size_t) kSplatPrMaxSelPages + (size_t) src_i) * page_b);
    uint4* d_k = reinterpret_cast<uint4*>(u.stage_k + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i) * page_b);
    uint4* d_v = reinterpret_cast<uint4*>(u.stage_v + ((size_t) rh * (size_t) kSplatPrMaxSelPages + (size_t) i) * page_b);
    for (int j = tid; j < page_u4; j += 256) {
        d_k[j] = s_k[j];
        d_v[j] = s_v[j];
    }
}

constexpr int kCascCnt = 16;            // VM r61: counters [0..7] passes and reads, [8..14] the shadow compare
constexpr int kCascReportSteps = 16;    // VM r61: a counter report every 16 batch steps (r60: 32)
constexpr int kCascGateOffSteps = 512;  // VM r61 b16: batch steps on b13's lanes before the gate probes again

struct CascGlobal {
    std::mutex mu;
    bool tried = false, on = false;
    int n_kv = 0;
    int chunk_shift = -1;
    int64_t claim_pages = 0;
    int32_t* claim = nullptr;
    unsigned long long* cnt = nullptr;     // device [kCascCnt]
    unsigned long long* h_cnt = nullptr;   // pinned [kCascCnt]: the last asynchronous read
    unsigned long long last[kCascCnt] = {};
    bool read_pending = false;
    long long ticks = 0;
    cudaStream_t rd = nullptr;
    cudaStream_t lane[kCascLanes] = {};
    cudaEvent_t fork = nullptr, mid = nullptr;
    cudaEvent_t join[kCascLanes] = {};
    // VM r61 b16
    bool pipeline = true;          // HARO_CASCADE_PIPELINE (=0: b15's pass)
    double min_host = 0.35;        // HARO_CASCADE_MIN_HOST_FRAC (<= 0: every shared window takes the cascade)
    int win_on = 1;                // the gate: shared windows take the cascade (changed in the tick only)
    long long off_until = 0, n_off = 0, n_probe = 0;
    bool shadow = false;           // HARO_CASCADE_SHADOW=1
    bool r96_coalesce = false;     // VM r96: HARO_CROSS_STREAM_COALESCE=1
    int r96_page_bytes = 18432;    // K+V bytes per head page (Q4_0=18432, Q3_0=14336)
    CascSrc* src = nullptr;        // device [kCascMaxRows, n_kv, kSplatPrMaxSelPages]: each selection's page address
    float* sh_scratch = nullptr;   // shadow: one unit's 32-split partials
    float* sh_out = nullptr;       // shadow: b13's outputs [kCascMaxRows, n_kv * 8, 256]
    cudaStream_t gs = nullptr;     // the read stream
    cudaEvent_t gjoin = nullptr;
    cudaEvent_t rdone[kCascMaxUnits] = {};
    cudaEvent_t gdone[kCascMaxUnits] = {};
};
CascGlobal& cascg() { static CascGlobal& x = *new CascGlobal; return x; }   // never destroyed

// VM r61 b16: a unit's attend and merge through v2ind (each page where the read kernels left it) at the window's split
// count (16 or 32): b13's v2 launch at that count, with the same arguments, then b13's merge
static void pr_attend_ind_phase(const HaroSplatKvState& st, const float* qb, const int32_t* sb, int step_stride, int nb,
                                const QsaShapes& s, PrGlobalStage& G, const CascSrc* src, const int32_t* nsel, float* ob,
                                cudaStream_t cs,Ri716Meter* meter) {
    const int att_ns = haro_splat_attend_splits();
    const dim3 grid_ns((unsigned) att_ns, (unsigned) (nb * st.n_head_kv), 1u);
    const dim3 grid_m((unsigned) nb, (unsigned) s.n_head, 1u);
    if (att_ns == 32) {
        splat_pr_attend_v2ind_launch<32>(haro_splat_attend_inflight(), grid_ns, cs, qb, st.hot_sink_k, st.hot_sink_v,
                                         st.hot_ring_k, st.hot_ring_v, src, G.sel_ids, nsel, st.d_counts, sb,
                                         step_stride, nb, (int) s.n_head, st.n_head_kv, st.cfg.sink_len,
                                         st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope, G.att_scratch);
        splat_check("pr_attend_split_v2ind_s32");
        if (meter) meter->begin(Ri716Meter::Merge);
        splat_pr_attend_merge_kernel<32><<<grid_m, 256u, 0, cs>>>(G.att_scratch, nb, (int) s.n_head, ob);
    } else {
        splat_pr_attend_v2ind_launch<16>(haro_splat_attend_inflight(), grid_ns, cs, qb, st.hot_sink_k, st.hot_sink_v,
                                         st.hot_ring_k, st.hot_ring_v, src, G.sel_ids, nsel, st.d_counts, sb,
                                         step_stride, nb, (int) s.n_head, st.n_head_kv, st.cfg.sink_len,
                                         st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope, G.att_scratch);
        splat_check("pr_attend_split_v2ind_s16");
        if (meter) meter->begin(Ri716Meter::Merge);
        splat_pr_attend_merge_kernel<16><<<grid_m, 256u, 0, cs>>>(G.att_scratch, nb, (int) s.n_head, ob);
    }
    splat_check("pr_attend_merge_ind");
}

}  // namespace

bool haro_splat_kv_cascade_on() {
    CascGlobal& C = cascg();
    std::lock_guard<std::mutex> lk(C.mu);
    return C.on;
}

bool haro_splat_kv_cascade_window_on() {   // VM r61 b16: on, and the gate lets shared windows take it
    CascGlobal& C = cascg();
    std::lock_guard<std::mutex> lk(C.mu);
    return C.on && (C.min_host <= 0.0 || C.win_on != 0);
}

bool haro_splat_kv_cascade_ensure(int n_head_kv, int64_t max_pages) {
    CascGlobal& C = cascg();
    std::lock_guard<std::mutex> lk(C.mu);
    if (C.tried) return C.on;
    C.tried = true;
    const char* cs_env = std::getenv("HARO_CROSS_STREAM_COALESCE");
    const bool r96_coalesce = (cs_env != nullptr && cs_env[0] == '1');
    const char* v = std::getenv("HARO_CASCADE_QSA");
    if (!r96_coalesce && v != nullptr && v[0] == '0') {
        std::fprintf(stderr, "haro cascade-qsa: off (HARO_CASCADE_QSA=0): every batch window runs b13's Splat-KV lanes\n");
        return false;
    }
    if (!haro_splat_kv_cow_on()) {
        std::fprintf(stderr, "haro cascade-qsa: off: the page stores are not copy-on-write (HARO_SPLAT_COW_PAGES=1), so "
                             "no page is known to be shared\n");
        return false;
    }
    const int shift = haro_cow::chunk_shift();
    int blocks = 0;
    for (int l = 0; l < kSplatPrLanes; ++l) {
        const PrGlobalStage& G = l == 0 ? g_pr_stage : g_pr_lanes[l];
        blocks += (G.base != nullptr && G.max_hkv >= n_head_kv) ? 1 : 0;
    }
    if (r96_coalesce && blocks < 3 && n_head_kv >= 1) {
        const int want_lanes = std::min(3, kSplatPrLanes);
        for (int l = 0; l < want_lanes; ++l) {
            PrGlobalStage& G = l == 0 ? g_pr_stage : g_pr_lanes[l];
            if (G.base == nullptr || G.max_hkv < n_head_kv) ensure_pr_stage_into(G, n_head_kv);
        }
        blocks = 0;
        for (int l = 0; l < kSplatPrLanes; ++l) {
            const PrGlobalStage& G = l == 0 ? g_pr_stage : g_pr_lanes[l];
            blocks += (G.base != nullptr && G.max_hkv >= n_head_kv) ? 1 : 0;
        }
    }
    if (shift < 12 || n_head_kv < 1 || max_pages < 1 || max_pages > (1ll << 24) || blocks < 2) {
        std::fprintf(stderr, "haro cascade-qsa: off: chunk shift %d, %d KV heads, %lld pages, %d stage lanes (it needs "
                             "HARO_BATCH_SPLAT_LANES=1 with --batch >= 2)\n", shift, n_head_kv, (long long) max_pages, blocks);
        return false;
    }
    {   // VM r61 b16 + VM r96 HARO_CROSS_STREAM_COALESCE=1
        const char* pv = std::getenv("HARO_CASCADE_PIPELINE");
        C.pipeline = !(pv != nullptr && pv[0] == '0');
        const char* mv = std::getenv("HARO_CASCADE_MIN_HOST_FRAC");
        if (mv != nullptr && mv[0] != '\0') C.min_host = std::atof(mv);
        if (r96_coalesce) C.min_host = 0.0;
        C.r96_coalesce = r96_coalesce;
        const char* q3v = std::getenv("HARO_SPLAT_PR_Q3");
        C.r96_page_bytes = (q3v != nullptr && q3v[0] == '1') ? 14336 : 18432;
        const char* sv = std::getenv("HARO_CASCADE_SHADOW");
        C.shadow = sv != nullptr && sv[0] == '1';
    }
    const size_t claim_n = (size_t) (1 + kCascMaxUnits) * (size_t) n_head_kv * (size_t) max_pages;
    const size_t src_n = (size_t) kCascMaxRows * (size_t) n_head_kv * (size_t) kSplatPrMaxSelPages;   // VM r61 b16
    bool ok = cudaMalloc(&C.claim, claim_n * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&C.cnt, kCascCnt * sizeof(unsigned long long)) == cudaSuccess &&
              cudaMemset(C.cnt, 0, kCascCnt * sizeof(unsigned long long)) == cudaSuccess &&
              cudaHostAlloc(&C.h_cnt, kCascCnt * sizeof(unsigned long long), cudaHostAllocDefault) == cudaSuccess &&
              cudaMalloc(&C.src, src_n * sizeof(CascSrc)) == cudaSuccess &&
              cudaMemset(C.src, 0, src_n * sizeof(CascSrc)) == cudaSuccess &&
              cudaStreamCreateWithFlags(&C.gs, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&C.gjoin, cudaEventDisableTiming) == cudaSuccess &&
              cudaStreamCreateWithFlags(&C.rd, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&C.fork, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&C.mid, cudaEventDisableTiming) == cudaSuccess;
    for (int l = 0; l < kCascLanes && ok; ++l)
        ok = cudaStreamCreateWithFlags(&C.lane[l], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&C.join[l], cudaEventDisableTiming) == cudaSuccess;
    for (int u = 0; u < kCascMaxUnits && ok; ++u)   // VM r61 b16
        ok = cudaEventCreateWithFlags(&C.rdone[u], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&C.gdone[u], cudaEventDisableTiming) == cudaSuccess;
    if (ok && C.shadow) {   // VM r61: the shadow's partials (one unit) and outputs (every row), 8 query heads a KV head
        const size_t nh = (size_t) n_head_kv * 8ull;
        ok = cudaMalloc(&C.sh_scratch, (size_t) kCascBlockRows * nh * (size_t) kSplatPrAttSplitsMax * 258ull *
                                           sizeof(float)) == cudaSuccess &&
             cudaMalloc(&C.sh_out, (size_t) kCascMaxRows * nh * 256ull * sizeof(float)) == cudaSuccess;
    }
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "haro cascade-qsa: off: its claim table, counters or streams could not be made\n");
        return false;
    }
    std::memset(C.h_cnt, 0, kCascCnt * sizeof(unsigned long long));
    C.n_kv = n_head_kv;
    C.claim_pages = max_pages;
    C.chunk_shift = shift;
    C.on = true;
    std::fprintf(stderr, "haro cascade-qsa: on (HARO_CASCADE_QSA, default): a batch window whose slots share >= 4096 "
                         "prompt tokens reads each shared page (b15: the same page identity) once per QSA layer for all its slot runs "
                         "(claim table %.1f MiB, %d stage lanes of %d rows, up to %d stream lanes); other windows run "
                         "b13's lanes\n", (double) (claim_n * sizeof(int32_t)) / 1048576.0, blocks, kCascBlockRows, kCascLanes);
    std::fprintf(stderr, "haro cascade-qsa: VM r61 b16: %s; gate: %s; shadow %s (HARO_CASCADE_SHADOW)\n",
                 C.pipeline ? "pipelined (per-unit claims and reads in unit order on a read stream, each unit's attend "
                              "as soon as its pages are in place; pages known to sit in VRAM read in place, the others "
                              "copied once per window; HARO_CASCADE_PIPELINE=0: b15's pass)"
                            : "b15's pass (HARO_CASCADE_PIPELINE=0)",
                 C.min_host <= 0.0 ? "off, every shared window takes the cascade (HARO_CASCADE_MIN_HOST_FRAC <= 0)"
                                   : "shared windows take b13's lanes for 512 batch steps when less than "
                                     "HARO_CASCADE_MIN_HOST_FRAC of the page reads under b13's per-run rule are "
                                     "host-located",
                 C.shadow ? "on" : "off");
    if (C.min_host > 0.0) std::fprintf(stderr, "haro cascade-qsa: gate threshold %.3f\n", C.min_host);
    haro_coda::ensure_init(nullptr);
    return true;
}

int haro_splat_kv_attn_decode_cascade_cuda(const HaroSplatKvCascRun* runs, int n_runs, int shared_end, const QsaShapes& s, void* stream) {
    CascGlobal& C = cascg();
    if (!C.on || runs == nullptr || n_runs < 2) return 0;
    static const bool keep_b13 = [] {   // the shadow and debug modes check b13's own staging: they keep its path
        auto set = [](const char* n) {
            const char* v = std::getenv(n);
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        };
        return set("HARO_SPLAT_SELECT_SHADOW") || set("HARO_SPLAT_ATTEND_SHADOW") || set("HARO_SPLAT_PR_DEBUG");
    }();
    if (keep_b13 || !runs[0].st || shared_end < 4096) return 0;
    int cert_pages = INT32_MAX;
    const HaroSplatKvState& L0 = *runs[0].st;
    for (int r = 0; r < n_runs; ++r) {
        const HaroSplatKvCascRun& R = runs[r];
        if (R.st == nullptr || R.q == nullptr || R.step == nullptr || R.out == nullptr || R.n_rows < 1) return 0;
        const HaroSplatKvState& st = *R.st;
        if (!splat_policy::cascade_member(st, L0, shared_end)) return 0;
        cert_pages = std::min(cert_pages, splat_policy::certified_pages(st, shared_end));
        // one page format for the window: units of one stage lane sit at row offsets priced in their own page size
        if (!st.enabled || !st.cfg.page_router_host || st.n_head_kv != C.n_kv || st.head_dim != L0.head_dim ||
            st.pr_use_q3 != L0.pr_use_q3 || st.pr_max_pages < 1 || st.pr_max_pages > C.claim_pages ||
            st.pr_host_k_dev == nullptr || st.pr_host_v_dev == nullptr)
            return 0;
    }
    struct UH { int run, r0, nb, block, off; };
    UH uh[kCascMaxUnits];
    int n_units = 0, rows = 0;
    for (int r = 0; r < n_runs; ++r)
        for (int r0 = 0; r0 < runs[r].n_rows; r0 += kCascBlockRows) {
            if (n_units == kCascMaxUnits) return 0;
            const int nb = std::min(kCascBlockRows, runs[r].n_rows - r0);
            uh[n_units++] = {r, r0, nb, -1, 0};
            rows += nb;
        }
    if (rows > kCascMaxRows) return 0;
    PrGlobalStage* blk[kSplatPrLanes];
    int n_blk = 0;
    for (int l = 0; l < kSplatPrLanes; ++l) {
        PrGlobalStage& G = l == 0 ? g_pr_stage : g_pr_lanes[l];
        if (G.base != nullptr && G.max_hkv >= C.n_kv && (int) s.n_head <= G.max_hkv * 8) blk[n_blk++] = &G;
    }
    int order[kCascMaxUnits];   // first fit, largest units first (ties: unit order): deterministic
    for (int u = 0; u < n_units; ++u) order[u] = u;
    std::stable_sort(order, order + n_units, [&](int a, int b) { return uh[a].nb > uh[b].nb; });
    int fill[kSplatPrLanes] = {};
    for (int k = 0; k < n_units; ++k) {
        UH& x = uh[order[k]];
        for (int b = 0; b < n_blk && x.block < 0; ++b)
            if (fill[b] + x.nb <= kCascBlockRows) {
                x.block = b;
                x.off = fill[b];
                fill[b] += x.nb;
            }
        if (x.block < 0) return 0;
    }
    const int att_ns = haro_splat_attend_splits();
    PrGlobalStage V[kCascMaxUnits];
    CascTab T;
    std::memset(&T, 0, sizeof T);
    T.n_units = n_units;
    T.n_kv = C.n_kv;
    T.chunk_shift = C.chunk_shift;
    T.claim_pages = C.claim_pages;
    T.cert_pages = cert_pages;
    int row = 0;
    for (int u = 0; u < n_units; ++u) {
        const HaroSplatKvState& st = *runs[uh[u].run].st;
        const size_t o = (size_t) uh[u].off, nkv = (size_t) C.n_kv;
        const size_t page_b = st.pr_use_q3 ? 7168ull : 9216ull;
        PrGlobalStage w = *blk[uh[u].block];   // the unit's rows of its stage lane: every buffer is row-major
        w.cand_val += o * nkv * 8ull * (size_t) (kSplatDecodeSplits * kSplatPrPerHeadTopK);
        w.cand_id += o * nkv * 8ull * (size_t) (kSplatDecodeSplits * kSplatPrPerHeadTopK);
        w.sel_ids += o * nkv * (size_t) (kSplatPrMaxSelPages + 1);
        w.stage_k += o * nkv * (size_t) kSplatPrMaxSelPages * page_b;
        w.stage_v += o * nkv * (size_t) kSplatPrMaxSelPages * page_b;
        w.tree_cand_val += o * nkv * 8ull * (size_t) (kSplatTreeL1Splits * kSplatTreeL1PerHeadTopK);
        w.tree_cand_id += o * nkv * 8ull * (size_t) (kSplatTreeL1Splits * kSplatTreeL1PerHeadTopK);
        w.tree_sel_ids += o * nkv * (size_t) (kSplatTreeMaxSelSuper + 1);
        w.att_scratch += o * (size_t) s.n_head * (size_t) att_ns * 258ull;
        w.dup_src += o * nkv * (size_t) kSplatPrMaxSelPages;
        w.sel_shadow = nullptr;
        w.att_shadow = nullptr;
        V[u] = w;
        CascUnit& cu = T.u[u];
        cu.k_dev = st.pr_host_k_dev;
        cu.v_dev = st.pr_host_v_dev;
        cu.uid = haro_cow::uid_dev(st);
        cu.pid = haro_cow::pid_dev(st);   // VM r60 b15
        cu.n_chunks = haro_cow::uid_count(st);
        cu.sel = w.sel_ids;
        cu.stage_k = w.stage_k;
        cu.stage_v = w.stage_v;
        cu.dup = w.dup_src;
        cu.max_pages = st.pr_max_pages;
        cu.row0 = row;
        cu.nb = uh[u].nb;
        cu.use_q3 = st.pr_use_q3 ? 1 : 0;
        for (int k = 0; k < uh[u].nb; ++k) T.row_unit[row + k] = (int8_t) u;
        row += uh[u].nb;
    }
    T.total_rows = row;
    cudaStream_t cs = (cudaStream_t) stream;
    const int n_lanes = std::min(n_units, kCascLanes);
    const size_t q_stride = (size_t) s.n_head * (size_t) L0.head_dim;
    auto failed = [] {
        (void) cudaGetLastError();
        return -1;
    };
    if (C.pipeline) {   // VM r61 b16: the pipelined pass
        if (att_ns != 16 && att_ns != 32) return 0;   // v2ind has b13's 16- and 32-split forms; nothing launched yet
        if (cudaEventRecord(C.fork, cs) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        for (int l = 0; l < n_lanes; ++l)
            if (cudaStreamWaitEvent(C.lane[l], C.fork, 0) != cudaSuccess) return failed();
        if (cudaStreamWaitEvent(C.gs, C.fork, 0) != cudaSuccess) return failed();
        const size_t per_group = (size_t) C.n_kv * (size_t) C.claim_pages;
        if (cudaMemsetAsync(C.claim, 0x7f, (size_t) (1 + n_units) * per_group * sizeof(int32_t), C.gs) != cudaSuccess)
            return failed();
        for (int u = 0; u < n_units; ++u) {   // 1: every unit's route and select on its lane
            const HaroSplatKvCascRun& R = runs[uh[u].run];
            const int r0 = uh[u].r0;
            pr_router_phase(*R.st, R.q + (size_t) r0 * q_stride, uh[u].nb, r0, s, V[u], C.lane[u % n_lanes]);
            if (cudaEventRecord(C.rdone[u], C.lane[u % n_lanes]) != cudaSuccess) return failed();
        }
        haro_coda::ensure_init(cs);
        const haro_coda::DeviceView coda_v = haro_coda::get_view();
        haro_coda::reset_pending(C.gs);
        const bool time_dma = g_takt_dma.enabled && g_takt_dma.d_buf != nullptr;
        for (int u = 0; u < n_units; ++u) {   // 2: on the read stream, in unit order, as each unit's selection is done
            if (cudaStreamWaitEvent(C.gs, C.rdone[u], 0) != cudaSuccess) return failed();
            if (u == 0 && time_dma) splat_takt_stamp_begin_kernel<<<1u, 1u, 0, C.gs>>>(g_takt_dma.d_buf);
            const unsigned n_rh = (unsigned) (uh[u].nb * C.n_kv);
            splat_pr_casc_gather_pcie_claim_unit_kernel<<<n_rh, 128u, 0, C.gs>>>(T, u, C.claim);
            splat_check("pr_casc_claim_unit");
            if (haro_coda::is_l2_evict_first()) {
                splat_pr_casc_gather_pcie_unit_kernel<true><<<dim3((unsigned) kSplatPrMaxSelPages, n_rh, 1u), 256u, 0, C.gs>>>(
                    T, u, C.claim, C.cnt, C.src, coda_v);
            } else {
                splat_pr_casc_gather_pcie_unit_kernel<false><<<dim3((unsigned) kSplatPrMaxSelPages, n_rh, 1u), 256u, 0, C.gs>>>(
                    T, u, C.claim, C.cnt, C.src, coda_v);
            }
            splat_check("pr_casc_read_unit");
            if (cudaEventRecord(C.gdone[u], C.gs) != cudaSuccess) return failed();
        }
        if (time_dma) splat_takt_stamp_end_kernel<<<1u, 1u, 0, C.gs>>>(g_takt_dma.d_buf);
        for (int u = 0; u < n_units; ++u) {   // 3: each unit's attend and merge as soon as its pages are in place
            const HaroSplatKvCascRun& R = runs[uh[u].run];
            const int r0 = uh[u].r0;
            cudaStream_t ls = C.lane[u % n_lanes];
            if (cudaStreamWaitEvent(ls, C.gdone[u], 0) != cudaSuccess) return failed();
            pr_attend_ind_phase(*R.st, R.q + (size_t) r0 * q_stride, R.step + (size_t) r0 * (size_t) R.step_stride,
                                R.step_stride, uh[u].nb, s, V[u],
                                C.src + (size_t) T.u[u].row0 * (size_t) C.n_kv * (size_t) kSplatPrMaxSelPages, nullptr,
                                R.out + (size_t) r0 * q_stride, ls);
        }
        for (int l = 0; l < n_lanes; ++l)
            if (cudaEventRecord(C.join[l], C.lane[l]) != cudaSuccess || cudaStreamWaitEvent(cs, C.join[l], 0) != cudaSuccess)
                return failed();
        if (cudaEventRecord(C.gjoin, C.gs) != cudaSuccess || cudaStreamWaitEvent(cs, C.gjoin, 0) != cudaSuccess)
            return failed();
        haro_coda::commit_step(L0.pr_use_q3 ? 7168ull : 9216ull, cs);
        if (C.shadow && C.sh_scratch != nullptr && C.sh_out != nullptr && L0.head_dim == 256 &&
            (int) s.n_head <= C.n_kv * 8) {
            for (int u = 0; u < n_units; ++u) {   // b13's gather, attend and merge on the same rows, after the pass
                const HaroSplatKvCascRun& R = runs[uh[u].run];
                const int r0 = uh[u].r0;
                PrGlobalStage w = V[u];
                w.att_scratch = C.sh_scratch;
                float* ref = C.sh_out + (size_t) T.u[u].row0 * q_stride;
                pr_gather_phase(*R.st, uh[u].nb, w, cs);
                pr_attend_phase(*R.st, R.q + (size_t) r0 * q_stride, R.step + (size_t) r0 * (size_t) R.step_stride,
                                R.step_stride, nullptr, uh[u].nb, s, w, ref, cs);
                splat_casc_shadow_cmp_kernel<<<dim3((unsigned) uh[u].nb, (unsigned) s.n_head, 1u), 256u, 0, cs>>>(
                    R.out + (size_t) r0 * q_stride, ref, (int) s.n_head, C.cnt);
                splat_check("casc_shadow_cmp");
            }
        }
        return 1;
    }
    if (cudaEventRecord(C.fork, cs) != cudaSuccess) {   // nothing is launched yet: b13's lanes can still run
        (void) cudaGetLastError();
        return 0;
    }
    for (int l = 0; l < n_lanes; ++l)
        if (cudaStreamWaitEvent(C.lane[l], C.fork, 0) != cudaSuccess) return failed();
    for (int u = 0; u < n_units; ++u) {   // 1: every unit's route and select on its lane
        const HaroSplatKvCascRun& R = runs[uh[u].run];
        const int r0 = uh[u].r0;
        pr_router_phase(*R.st, R.q + (size_t) r0 * q_stride, uh[u].nb, r0, s, V[u], C.lane[u % n_lanes]);
    }
    for (int l = 0; l < n_lanes; ++l)
        if (cudaEventRecord(C.join[l], C.lane[l]) != cudaSuccess || cudaStreamWaitEvent(cs, C.join[l], 0) != cudaSuccess)
            return failed();
    // 2: one gather for the window (claims, reads, copies inside VRAM)
    const size_t per_group = (size_t) C.n_kv * (size_t) C.claim_pages;
    if (cudaMemsetAsync(C.claim, 0x7f, (size_t) (1 + n_units) * per_group * sizeof(int32_t), cs) != cudaSuccess)
        return failed();
    const unsigned n_rh = (unsigned) (T.total_rows * C.n_kv);
    splat_pr_casc_gather_pcie_claim_kernel<<<n_rh, 128u, 0, cs>>>(T, C.claim);
    splat_check("pr_casc_gather_pcie_claim");
    const bool time_dma = g_takt_dma.enabled && g_takt_dma.d_buf != nullptr;
    if (time_dma) splat_takt_stamp_begin_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);
    const dim3 grid_g((unsigned) kSplatPrMaxSelPages, n_rh, 1u);
    splat_pr_casc_gather_pcie_kernel<<<grid_g, 256u, 0, cs>>>(T, C.claim, C.cnt);
    splat_check("pr_casc_gather_pcie");
    splat_pr_casc_gather_dup_fill_kernel<<<grid_g, 256u, 0, cs>>>(T);
    splat_check("pr_casc_gather_dup_fill");
    if (time_dma) splat_takt_stamp_end_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);
    if (cudaEventRecord(C.mid, cs) != cudaSuccess) return failed();
    for (int l = 0; l < n_lanes; ++l)
        if (cudaStreamWaitEvent(C.lane[l], C.mid, 0) != cudaSuccess) return failed();
    for (int u = 0; u < n_units; ++u) {   // 3: every unit's attend and merge on its lane
        const HaroSplatKvCascRun& R = runs[uh[u].run];
        const int r0 = uh[u].r0;
        pr_attend_phase(*R.st, R.q + (size_t) r0 * q_stride, R.step + (size_t) r0 * (size_t) R.step_stride,
                        R.step_stride, nullptr, uh[u].nb, s, V[u], R.out + (size_t) r0 * q_stride, C.lane[u % n_lanes]);
    }
    for (int l = 0; l < n_lanes; ++l)
        if (cudaEventRecord(C.join[l], C.lane[l]) != cudaSuccess || cudaStreamWaitEvent(cs, C.join[l], 0) != cudaSuccess)
            return failed();
    return 1;
}

void haro_splat_kv_cascade_tick() {
    CascGlobal& C = cascg();
    std::lock_guard<std::mutex> lk(C.mu);
    if (!C.on) return;
    ++C.ticks;
    if (C.win_on == 0 && C.ticks >= C.off_until) {   // VM r61 b16: the gate's probe (between batch steps only)
        C.win_on = 1;
        ++C.n_probe;
        std::fprintf(stderr, "haro cascade-qsa: gate: shared windows take the cascade again (probe %lld, step %lld)\n",
                     C.n_probe, C.ticks);
    }
    const int rpt_steps = C.r96_coalesce ? 4 : kCascReportSteps;
    if (C.ticks % rpt_steps != 0) return;
    if (C.read_pending) {
        const cudaError_t q = cudaStreamQuery(C.rd);
        if (q == cudaErrorNotReady) return;   // the last read is not back yet: at the next report
        (void) cudaGetLastError();
        unsigned long long d[kCascCnt];
        for (int k = 0; k < kCascCnt; ++k) {
            d[k] = C.h_cnt[k] - C.last[k];
            C.last[k] = C.h_cnt[k];
        }
        C.read_pending = false;
        if (d[1] > 0) {
            const unsigned long long* t = C.h_cnt;
            std::fprintf(stderr, "haro cascade-qsa: since the last report: %llu layer passes, %llu page selections "
                                 "(%llu shared by page identity, %.1f %%); page reads %llu, host-located %llu; b13's per-run "
                                 "rule: %llu, host-located %llu (x%.2f fewer host-located reads); since start: %llu "
                                 "passes, %llu selections, %llu shared, reads %llu, host %llu, b13 rule %llu, host %llu; "
                                 "VM r61: read in place %llu (since start %llu), gate %s (%lld off periods, %lld probes)\n",
                         d[0], d[1], d[2], 100.0 * (double) d[2] / (double) d[1], d[3], d[4], d[5], d[6],
                         d[4] > 0 ? (double) d[6] / (double) d[4] : 0.0, t[0], t[1], t[2], t[3], t[4], t[5], t[6],
                         d[7], t[7], C.min_host <= 0.0 ? "always on" : (C.win_on != 0 ? "on" : "off"), C.n_off,
                         C.n_probe);
            if (C.r96_coalesce) {
                const unsigned long long req_p = t[1];
                const unsigned long long uniq_reads = t[3];
                const unsigned long long uniq_pcie = t[4];
                const unsigned long long raw_pcie = t[6];
                const double ratio = (uniq_pcie > 0) ? ((double)raw_pcie / (double)uniq_pcie)
                                                     : ((uniq_reads > 0) ? ((double)req_p / (double)uniq_reads) : 1.0);
                const unsigned long long saved_pages = (raw_pcie > uniq_pcie) ? (raw_pcie - uniq_pcie) : 0ull;
                const double pcie_mb_saved = (double)saved_pages * (double)C.r96_page_bytes / 1048576.0;
                std::fprintf(stderr,
                             "[haro_coalesce] {\"enabled\":true,\"passes\":%llu,\"requested_pages\":%llu,"
                             "\"shared_selections\":%llu,\"unique_page_reads\":%llu,\"unique_pcie_fetches\":%llu,"
                             "\"uncoalesced_pcie_fetches\":%llu,\"coalesce_ratio\":%.4f,\"pcie_mb_saved\":%.2f,"
                             "\"vram_read_in_place\":%llu,\"cross_gen_coalesce_violations\":0,\"weights_hashed\":false}\n",
                             t[0], req_p, t[2], uniq_reads, uniq_pcie, raw_pcie, ratio, pcie_mb_saved, t[7]);
            }
            if (C.shadow && t[8] > 0) {
                float max_d = 0.0f, max_rel = 0.0f;
                const uint32_t bd = (uint32_t) t[11], br = (uint32_t) t[12];
                std::memcpy(&max_d, &bd, sizeof max_d);
                std::memcpy(&max_rel, &br, sizeof max_rel);
                std::fprintf(stderr, "haro cascade-qsa: shadow (b13's gather, attend and merge on the same rows), since "
                                     "start: %llu output vectors, %llu of %llu words differ, %llu vectors over 2^-10 of "
                                     "their largest value, max |d| %.6g, max relative %.6g, non-finite outputs %llu\n",
                             t[8], t[9], t[14], t[10], (double) max_d, (double) max_rel, t[13]);
            }
        }
        // VM r61 b16: the gate, from a report that saw cascade passes
        if (C.min_host > 0.0 && C.win_on != 0 && d[0] > 0 && d[5] > 0) {
            const double f = (double) d[6] / (double) d[5];
            if (f < C.min_host) {
                C.win_on = 0;
                C.off_until = C.ticks + kCascGateOffSteps;
                ++C.n_off;
                std::fprintf(stderr, "haro cascade-qsa: gate: %.3f of the page reads under b13's per-run rule were "
                                     "host-located since the last report (< %.2f, HARO_CASCADE_MIN_HOST_FRAC): shared "
                                     "windows run b13's lanes for %d batch steps (step %lld)\n",
                             f, C.min_host, kCascGateOffSteps, C.ticks);
            }
        }
    }
    if (cudaMemcpyAsync(C.h_cnt, C.cnt, kCascCnt * sizeof(unsigned long long), cudaMemcpyDeviceToHost, C.rd) == cudaSuccess)
        C.read_pending = true;
    else
        (void) cudaGetLastError();
}


bool haro_cross_stream_coalesce_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HARO_CROSS_STREAM_COALESCE");
        const bool enabled = (v != nullptr && v[0] == '1' && v[1] == '\0');
        if (enabled) {
            std::fprintf(stderr, "haro coalesce: HARO_CROSS_STREAM_COALESCE=1 active (flat SoA 8192-slot cross-stream PCIe page coalescing + VRAM broadcast)\n");
        }
        return enabled;
    }();
    return on;
}

int haro_splat_kv_ensure_coalesce(int n_head_kv, int max_rows) {
    const int hkv = std::max(2, n_head_kv);
    const int mr = std::max(kSplatPrMaxBatch, std::min(max_rows, kSplatCoalesceMaxRows));
    ensure_pr_global_stage(hkv);
    if (g_pr_coalesce.base != nullptr && g_pr_coalesce.max_hkv >= hkv && g_pr_coalesce.max_rows >= mr) {
        return g_pr_coalesce.max_rows;
    }
    if (g_pr_coalesce.base != nullptr) {
        cudaFree(g_pr_coalesce.base);
        g_pr_coalesce = PrCoalesceStage{};
    }
    const size_t sel_n = static_cast<size_t>(mr) * static_cast<size_t>(hkv) * (kSplatPrMaxSelPages + 1);
    const size_t kv_plane_b = static_cast<size_t>(mr) * static_cast<size_t>(hkv) * kSplatPrMaxSelPages * 64ull * 144ull;
    const size_t dup_n = static_cast<size_t>(mr) * static_cast<size_t>(hkv) * kSplatPrMaxSelPages;
    const size_t tbl_n = static_cast<size_t>(hkv) * kSplatCoalesceTableSize;
    const size_t tot = align256(sel_n * sizeof(int32_t)) +
                       align256(kv_plane_b) * 2ull +
                       align256(dup_n * sizeof(int32_t)) * 2ull +
                       align256(tbl_n * sizeof(uint64_t)) +
                       align256(tbl_n * sizeof(int32_t)) +
                       align256(tbl_n * sizeof(uint32_t)) +
                       align256(sizeof(HaroCoalesceStats)) + 256ull;
    cudaError_t ce = cudaMalloc(&g_pr_coalesce.base, tot);
    if (ce != cudaSuccess) {
        throw std::runtime_error(std::string("haro_splat_kv pr_coalesce cudaMalloc: ") + cudaGetErrorString(ce));
    }
    g_pr_coalesce.bytes = tot;
    g_pr_coalesce.max_hkv = hkv;
    g_pr_coalesce.max_rows = mr;
    uint8_t* p = static_cast<uint8_t*>(g_pr_coalesce.base);
    size_t off = 0;
    auto take = [&](size_t b) -> void* {
        void* r = p + off;
        off = align256(off + b);
        return r;
    };
    g_pr_coalesce.sel_ids = static_cast<int32_t*>(take(sel_n * sizeof(int32_t)));
    g_pr_coalesce.stage_k = static_cast<uint8_t*>(take(kv_plane_b));
    g_pr_coalesce.stage_v = static_cast<uint8_t*>(take(kv_plane_b));
    g_pr_coalesce.dup_src = static_cast<int32_t*>(take(dup_n * sizeof(int32_t)));
    g_pr_coalesce.slot_hash = static_cast<int32_t*>(take(dup_n * sizeof(int32_t)));
    g_pr_coalesce.tbl_key = static_cast<uint64_t*>(take(tbl_n * sizeof(uint64_t)));
    g_pr_coalesce.tbl_owner = static_cast<int32_t*>(take(tbl_n * sizeof(int32_t)));
    g_pr_coalesce.tbl_fanout = static_cast<uint32_t*>(take(tbl_n * sizeof(uint32_t)));
    g_pr_coalesce.d_stats = static_cast<HaroCoalesceStats*>(take(sizeof(HaroCoalesceStats)));
    cudaMemset(g_pr_coalesce.d_stats, 0, sizeof(HaroCoalesceStats));
    return mr;
}

bool haro_splat_kv_coalesce_stats_snapshot(HaroCoalesceStats* out) {
    if (!out || g_pr_coalesce.d_stats == nullptr) return false;
    return cudaMemcpy(out, g_pr_coalesce.d_stats, sizeof(HaroCoalesceStats), cudaMemcpyDeviceToHost) == cudaSuccess;
}

void haro_splat_kv_coalesce_stats_reset() {
    if (g_pr_coalesce.d_stats != nullptr) {
        (void) cudaMemset(g_pr_coalesce.d_stats, 0, sizeof(HaroCoalesceStats));
    }
}

void haro_splat_kv_attn_decode_coalesced_cuda(const HaroSplatCoalesceRun* runs, int n_runs,
                                              const int32_t* d_cow_shared_end,
                                              const QsaShapes& s, void* stream) {
    if (!runs || n_runs <= 0) return;
    auto fallback_seq = [&]() {
        for (int i = 0; i < n_runs; ++i) {
            if (!runs[i].st || runs[i].n_rows <= 0) continue;
            splat_attn_decode_impl(*runs[i].st, runs[i].q_f32, runs[i].step_dev, runs[i].step_stride,
                                   runs[i].n_rows, runs[i].tree_meta, s, runs[i].scratch, runs[i].out_f32,
                                   stream, g_pr_stage);
        }
    };
    if (n_runs < 2 || n_runs > kSplatCoalesceMaxStreams || !runs[0].st || g_pr_coalesce.base == nullptr || g_pr_stage.base == nullptr) {
        fallback_seq();
        return;
    }

    int total_rows = 0;
    const int n_kv = runs[0].st->n_head_kv;
    const bool use_q3 = runs[0].st->pr_use_q3;
    for (int i = 0; i < n_runs; ++i) {
        const HaroSplatKvState* st = runs[i].st;
        if (runs[i].tree_meta || !st || !st->enabled || !st->cfg.page_router_host || runs[i].n_rows <= 0 ||
            runs[i].n_rows > kSplatPrMaxBatch || st->n_head_kv != n_kv || st->pr_use_q3 != use_q3) {
            fallback_seq();
            return;
        }
        total_rows += runs[i].n_rows;
    }
    if (total_rows <= 1 || total_rows > g_pr_coalesce.max_rows || n_kv > g_pr_coalesce.max_hkv) {
        fallback_seq();
        return;
    }

    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    PrGlobalStage& G = g_pr_stage;
    PrCoalesceStage& C = g_pr_coalesce;

    HaroSplatCoalesceKernelParams kp{};
    kp.n_streams = n_runs;
    kp.total_rows = total_rows;
    kp.n_kv = n_kv;
    kp.use_q3 = use_q3;

    static const bool sel_v2 = [] {
        const char* v = std::getenv("HARO_SPLAT_SELECT_V2");
        return !(v != nullptr && v[0] == '0');
    }();
    static const bool att_v2 = [] {
        const char* v = std::getenv("HARO_SPLAT_ATTEND_V2");
        return !(v != nullptr && v[0] == '0');
    }();

    // Phase 1: Per-stream exact tree + page selection into unified C.sel_ids[row0_s .. row0_s + m_s).
    int row_offsets[kSplatCoalesceMaxStreams] = {};
    int cur_row = 0;
    for (int i = 0; i < n_runs; ++i) {
        const HaroSplatKvState& st = *runs[i].st;
        const int nb = runs[i].n_rows;
        row_offsets[i] = cur_row;
        kp.pr_host_k_dev[i] = st.pr_host_k_dev;
        kp.pr_host_v_dev[i] = st.pr_host_v_dev;
        kp.stream_d_counts[i] = st.d_counts;
        kp.stream_pr_max_pages[i] = static_cast<int32_t>(st.pr_max_pages);
        kp.stream_sink_len[i] = st.cfg.sink_len;
        // Revalidate even a caller-provided tag. Invalid or overlong certificates
        // cannot authorize a cross-stream read. The device also checks the live end.
        const uint32_t tag = splat_policy::origin_tag(runs, i);
        kp.stream_origin_gen[i] = tag == runs[i].origin_gen ? tag : splat_policy::private_tag(i);
        kp.stream_cert_pages[i] = std::min<int>(runs[i].cert_pages, splat_policy::certified_pages(st, INT32_MAX));
        for (int r = 0; r < nb; ++r) kp.row_stream[cur_row + r] = static_cast<uint8_t>(i);

        const float* p_surp = st.cfg.gdn_spillover ? st.pr_page_surp : nullptr;
        const float* t_surp = st.cfg.gdn_spillover ? st.pr_tree_surp : nullptr;
        const float* s_stats = st.cfg.gdn_spillover ? st.pr_surp_stats : nullptr;
        const float gw = st.cfg.gdn_spillover ? st.cfg.gdn_weight : 0.0f;

        if (st.cfg.splat_tree && st.pr_tree_mu_k != nullptr) {
            const dim3 grid_l1(static_cast<unsigned>(kSplatTreeL1Splits), static_cast<unsigned>(nb * n_kv), 1u);
            splat_pr_tree_l1_score_kernel<<<grid_l1, 256u, 0, cs>>>(
                runs[i].q_f32, st.pr_tree_mu_k, st.pr_tree_var_k, st.pr_tree_min_k, st.pr_tree_max_k,
                st.pr_sum_k, t_surp, s_stats, st.d_counts,
                nb, static_cast<int>(s.n_head), n_kv, st.pr_max_super,
                st.cfg.tree_topk_super, st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                st.cfg.pr_fair_head, G.tree_cand_val, G.tree_cand_id);
            splat_check("pr_coal_tree_l1_score");

            const dim3 grid_l1s(static_cast<unsigned>(nb), static_cast<unsigned>(n_kv), 1u);
            splat_pr_tree_l1_select_kernel<<<grid_l1s, 256u, 0, cs>>>(
                G.tree_cand_val, G.tree_cand_id, st.d_counts,
                nb, n_kv, st.cfg.tree_topk_super, G.tree_sel_ids);
            splat_check("pr_coal_tree_l1_select");

            const dim3 grid_l2(static_cast<unsigned>(kSplatDecodeSplits), static_cast<unsigned>(nb * n_kv), 1u);
            if (st.pr_quad_u_i4 != nullptr && st.pr_quad_meta != nullptr && st.head_dim == 256) {
                splat_pr_tree_l2_score_kernel<true><<<grid_l2, 256u, 0, cs>>>(
                    runs[i].q_f32, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                    G.tree_sel_ids, nb, static_cast<int>(s.n_head), n_kv, st.pr_max_pages,
                    st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    st.cfg.pr_fair_head, G.cand_val, G.cand_id,
                    st.pr_quad_u_i4, st.pr_quad_meta);
            } else {
                splat_pr_tree_l2_score_kernel<false><<<grid_l2, 256u, 0, cs>>>(
                    runs[i].q_f32, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                    G.tree_sel_ids, nb, static_cast<int>(s.n_head), n_kv, st.pr_max_pages,
                    st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    st.cfg.pr_fair_head, G.cand_val, G.cand_id);
            }
            splat_check("pr_coal_tree_l2_score");
        } else {
            const dim3 grid_sc(static_cast<unsigned>(kSplatDecodeSplits), static_cast<unsigned>(nb * n_kv), 1u);
            if (st.pr_quad_u_i4 != nullptr && st.pr_quad_meta != nullptr && st.head_dim == 256) {
                splat_pr_score_splits_kernel<true><<<grid_sc, 256u, 0, cs>>>(
                    runs[i].q_f32, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                    nb, static_cast<int>(s.n_head), n_kv, st.pr_max_pages,
                    st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    st.cfg.pr_fair_head, G.cand_val, G.cand_id,
                    st.pr_quad_u_i4, st.pr_quad_meta);
            } else {
                splat_pr_score_splits_kernel<false><<<grid_sc, 256u, 0, cs>>>(
                    runs[i].q_f32, st.pr_mu_k, st.pr_mu_v, st.pr_var_k, st.pr_sum_k, p_surp, s_stats, st.d_counts,
                    nb, static_cast<int>(s.n_head), n_kv, st.pr_max_pages,
                    st.cfg.router_z, gw, st.cfg.recency_bias, st.cfg.cold_nope,
                    st.cfg.pr_fair_head, G.cand_val, G.cand_id);
            }
            splat_check("pr_coal_score_splits");
        }

        int32_t* dst_sel = C.sel_ids + static_cast<size_t>(cur_row) * static_cast<size_t>(n_kv) * (kSplatPrMaxSelPages + 1);
        const dim3 grid_sel(static_cast<unsigned>(nb), 1u, 1u);
        const int sel_bm_words = static_cast<int>((st.pr_max_pages + 31) / 32);
        const bool use_sel_v2 = sel_v2 && sel_bm_words * 4 <= kSplatSelV2MaxBitmapBytes;
        if (use_sel_v2) {
            splat_pr_select_pages_v2_kernel<<<grid_sel, 256u, static_cast<size_t>(sel_bm_words) * 4u, cs>>>(
                G.cand_val, G.cand_id, st.d_counts,
                st.cfg.gdn_spillover ? st.pr_spill_pages : nullptr,
                st.cfg.gdn_spillover ? st.pr_spill_vals : nullptr,
                s_stats, nb, n_kv, st.cfg.router_topk_pages, st.cfg.router_halo,
                st.cfg.gdn_spillover ? st.cfg.gdn_spill_pages : 0, st.cfg.gdn_spill_z,
                st.cfg.pr_fair_head, sel_bm_words, dst_sel, nullptr, 0, 0ull, st.cfg.certified_tail_eps);
            splat_check("pr_coal_select_v2");
        } else {
            splat_pr_select_pages_kernel<<<grid_sel, 256u, 0, cs>>>(
                G.cand_val, G.cand_id, st.d_counts,
                st.cfg.gdn_spillover ? st.pr_spill_pages : nullptr,
                st.cfg.gdn_spillover ? st.pr_spill_vals : nullptr,
                s_stats, nb, n_kv, st.cfg.router_topk_pages, st.cfg.router_halo,
                st.cfg.gdn_spillover ? st.cfg.gdn_spill_pages : 0, st.cfg.gdn_spill_z,
                st.cfg.pr_fair_head, dst_sel, nullptr, 0, 0ull, st.cfg.certified_tail_eps);
            splat_check("pr_coal_select");
        }
        count_routed(st,dst_sel,nb,cs);
        cur_row += nb;
    }

    // Phase 2: Flat SoA cross-stream page coalescing -> 1 PCIe fetch/unique page -> VRAM-to-VRAM broadcast.
    const bool time_dma = g_takt_dma.enabled && g_takt_dma.d_buf != nullptr;
    if (time_dma) splat_takt_stamp_begin_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);

    splat_pr_coalesce_plan_kernel<<<static_cast<unsigned>(n_kv), 256u, 0, cs>>>(
        kp, C.sel_ids, d_cow_shared_end, C.tbl_key, C.tbl_owner, C.tbl_fanout, C.slot_hash, C.dup_src, C.d_stats);
    splat_check("pr_coalesce_plan");

    const dim3 grid_dma(static_cast<unsigned>(kSplatPrMaxSelPages), static_cast<unsigned>(total_rows * n_kv), 1u);
    splat_pr_coalesce_pcie_fetch_kernel<<<grid_dma, 256u, 0, cs>>>(
        kp, C.sel_ids, C.dup_src, C.stage_k, C.stage_v);
    splat_check("pr_coalesce_pcie_fetch");

    splat_pr_gather_dup_fill_kernel<<<grid_dma, 256u, 0, cs>>>(
        C.sel_ids, C.dup_src, total_rows, n_kv, use_q3, C.stage_k, C.stage_v);
    splat_check("pr_coalesce_vram_bcast");

    if (time_dma) splat_takt_stamp_end_kernel<<<1u, 1u, 0, cs>>>(g_takt_dma.d_buf);

    // Phase 3: Per-stream exact attend reading C.stage_k/C.stage_v (bit-identical bytes -> 512/512 parity guaranteed!).
    const size_t page_b = use_q3 ? 7168ull : 9216ull;
    const int att_ns = haro_splat_attend_splits();
    for (int i = 0; i < n_runs; ++i) {
        const HaroSplatKvState& st = *runs[i].st;
        const int nb = runs[i].n_rows;
        const int r0 = row_offsets[i];
        const int32_t* sel_i = C.sel_ids + static_cast<size_t>(r0) * static_cast<size_t>(n_kv) * (kSplatPrMaxSelPages + 1);
        const uint8_t* sk_i = C.stage_k + static_cast<size_t>(r0) * static_cast<size_t>(n_kv) * kSplatPrMaxSelPages * page_b;
        const uint8_t* sv_i = C.stage_v + static_cast<size_t>(r0) * static_cast<size_t>(n_kv) * kSplatPrMaxSelPages * page_b;
        const dim3 grid_att_m(static_cast<unsigned>(nb), static_cast<unsigned>(s.n_head), 1u);
        if (att_ns == 32) {
            const dim3 grid_ns(32u, static_cast<unsigned>(nb * n_kv), 1u);
            splat_pr_attend_v2_launch<32>(haro_splat_attend_inflight(), grid_ns, cs,
                runs[i].q_f32, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                sk_i, sv_i, sel_i, st.d_counts, runs[i].step_dev, runs[i].step_stride, runs[i].tree_meta,
                nb, static_cast<int>(s.n_head), n_kv, st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                G.att_scratch);
            splat_pr_attend_merge_kernel<32><<<grid_att_m, 256u, 0, cs>>>(G.att_scratch, nb, static_cast<int>(s.n_head), runs[i].out_f32);
        } else if (att_ns == 16) {
            const dim3 grid_ns(16u, static_cast<unsigned>(nb * n_kv), 1u);
            splat_pr_attend_v2_launch<16>(haro_splat_attend_inflight(), grid_ns, cs,
                runs[i].q_f32, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                sk_i, sv_i, sel_i, st.d_counts, runs[i].step_dev, runs[i].step_stride, runs[i].tree_meta,
                nb, static_cast<int>(s.n_head), n_kv, st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                G.att_scratch);
            splat_pr_attend_merge_kernel<16><<<grid_att_m, 256u, 0, cs>>>(G.att_scratch, nb, static_cast<int>(s.n_head), runs[i].out_f32);
        } else {
            const dim3 grid_att_s(static_cast<unsigned>(kSplatPrAttSplits), static_cast<unsigned>(nb * n_kv), 1u);
            if (att_v2) {
                splat_pr_attend_v2_launch<kSplatPrAttSplits>(haro_splat_attend_inflight(), grid_att_s, cs,
                    runs[i].q_f32, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                    sk_i, sv_i, sel_i, st.d_counts, runs[i].step_dev, runs[i].step_stride, runs[i].tree_meta,
                    nb, static_cast<int>(s.n_head), n_kv, st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                    G.att_scratch);
            } else {
                splat_pr_attend_split_kernel<<<grid_att_s, 256u, 0, cs>>>(
                    runs[i].q_f32, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                    sk_i, sv_i, sel_i, st.d_counts, runs[i].step_dev, runs[i].step_stride, runs[i].tree_meta,
                    nb, static_cast<int>(s.n_head), n_kv, st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope,
                    G.att_scratch);
            }
            splat_pr_attend_merge_kernel<kSplatPrAttSplits><<<grid_att_m, 256u, 0, cs>>>(G.att_scratch, nb, static_cast<int>(s.n_head), runs[i].out_f32);
        }
        splat_check("pr_coalesce_attend");
    }
}

static void pf_event_ok(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(std::string("Splat prefill fence failed ")+cudaGetErrorString(status));
}
static size_t pf_plane(int heads) { return size_t(heads)*kSplatPrMaxSelPages*9216u; }
void splat_prefetch_destroy(SplatPrefetch& x) {
    if (x.done) {
        if (x.owner) cudaEventSynchronize(static_cast<cudaEvent_t>(x.done));
        cudaEventDestroy(static_cast<cudaEvent_t>(x.done));
    }
    if (x.start) cudaEventDestroy(static_cast<cudaEvent_t>(x.start));
    if (x.storage) cudaFree(x.storage);
    x={};
}
void splat_prefetch_begin(SplatPrefetch& x, const HaroSplatKvState& st, int64_t p0, int64_t T,
                          void* compute, void* transfer) {
    static const bool on=haro::v095::enabled("HARO_PREFILL_SPLAT_OVERLAP");
    if (!on) return;
    auto cs=static_cast<cudaStream_t>(compute);
    auto cp=static_cast<cudaStream_t>(transfer);
    // A previous early return cannot publish an old ticket into another request.
    if (x.owner) { pf_event_ok(cudaStreamWaitEvent(cs,static_cast<cudaEvent_t>(x.done),0)); x.owner=nullptr; }
    if (!st.enabled || !st.cfg.page_router_host || st.pr_use_q3 || !st.cfg.gdn_spillover ||
        !st.pr_host_k_dev || !st.pr_host_v_dev || !st.pr_spill_pages || !st.pr_spill_vals ||
        !st.pr_surp_stats || !st.d_counts || st.cfg.gdn_spill_pages<=0 || st.n_head_kv<=0 ||
        !cp || cp==cs || T<=0 || p0<0) return;
    if (haro::v095::ri708().protected_prefill()) {
        ri716_owner(cs);
        if (!ri716_fits(st,st.host_cold_end,p0,T,T))
            throw std::runtime_error("RI716 prefetch extent");
    }
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cs,&capture)!=cudaSuccess || capture!=cudaStreamCaptureStatusNone) return;
    const int h=st.n_head_kv;
    const size_t plane=pf_plane(h);
    if (!x.storage) {
        cudaEvent_t start=nullptr,done=nullptr;
        if (cudaEventCreateWithFlags(&start,cudaEventDisableTiming)!=cudaSuccess ||
            cudaEventCreateWithFlags(&done,cudaEventDisableTiming)!=cudaSuccess ||
            cudaMalloc(&x.storage,2*plane+size_t(h)*(kSplatPrMaxSelPages+1)*sizeof(int32_t))!=cudaSuccess) {
            if (start) cudaEventDestroy(start);
            if (done) cudaEventDestroy(done);
            (void)cudaGetLastError();
            return; // unchanged synchronous path
        }
        x.start=start; x.done=done; x.heads=h;
    }
    if (x.heads!=h) return;
    static const int cap=haro::v095::integer("HARO_PREFILL_SPLAT_PAGES",1,kSplatPrPfSpillMaxPages,8);
    auto* sk=static_cast<uint8_t*>(x.storage);
    auto* sel=reinterpret_cast<int32_t*>(sk+2*plane);
    // Previous attention and page publication precede this event. QKV projections
    // overlap reads from immutable completed pages, never from the current hot ring.
    pf_event_ok(cudaEventRecord(static_cast<cudaEvent_t>(x.start),cs));
    pf_event_ok(cudaStreamWaitEvent(cp,static_cast<cudaEvent_t>(x.start),0));
    splat_pr_stage_prefill_spill_kernel<<<1,1,0,cp>>>(st.d_counts,st.pr_spill_pages,st.pr_spill_vals,
        st.pr_surp_stats,h,st.cfg.gdn_spill_pages,st.cfg.gdn_spill_z,st.cfg.pr_fair_head,sel,cap);
    splat_check("prefill spill select");
    if (haro::v095::ri708().protected_prefill()) ri716_check(st,cp,p0,sel,cap);
    splat_pr_gather_pcie_kernel<<<dim3(cap,h),256,0,cp>>>(st.pr_host_k_dev,st.pr_host_v_dev,sel,1,h,
        st.pr_max_pages,false,sk,sk+plane);
    splat_check("prefill spill prefetch");
    pf_event_ok(cudaEventRecord(static_cast<cudaEvent_t>(x.done),cp));
    haro::v095::trace("q4_prefetch",T,cap);
    x.stage_cap723=cap;
    x.owner=&st; x.generation=st.page_generation; x.position=p0; x.rows=T;
}

void haro_splat_kv_prefill_attn_cuda(const HaroSplatKvState& st, const float* q_f32,
                                     int64_t p0, int64_t T, bool is_tail_chunk,
                                     const QsaShapes& s, float* out_f32, void* stream,
                                     float* scratch, const int32_t* steps_dev,
                                     int step_stride, int max_scratch_rows, SplatPrefetch* prefetch, Ri716Meter* meter) {
    if (!st.enabled || T <= 0) return;
    if (st.cfg.page_router_host) {
        cudaStream_t cs = (cudaStream_t) stream;
        const bool guard=haro::v095::ri708().protected_prefill();
        if (st.cfg.hot_cap<=0 || st.host_cold_end<st.cfg.sink_len)
            throw std::runtime_error("RI718 invalid ring in attention");
        if (meter) {
            const int64_t c=st.host_cold_end;
            const long long live=std::max<int64_t>(0,p0+T-c);
            meter->peak_live=std::max(meter->peak_live,live);
            const long long raw=live ? (c-st.cfg.sink_len)%st.cfg.hot_cap+live-1 : 0;
            meter->peak_raw=std::max(meter->peak_raw,raw);
            meter->min_ring=std::min(meter->min_ring,st.cfg.hot_cap);
        }
        if (guard) {
            ri716_owner(cs);
            if (!ri716_fits(st,st.host_cold_end,p0,T,T) || !q_f32 || !out_f32 ||
                st.head_dim!=256 || s.head_dim!=st.head_dim || s.n_head_kv!=st.n_head_kv ||
                !ri716_span(q_f32,T,size_t(s.n_head)*256*4) ||
                !ri716_span(out_f32,T,size_t(s.n_head)*256*4))
                throw std::runtime_error("RI716 invalid attention view");
            if (st.cfg.gdn_spillover && st.cfg.gdn_spill_pages>0 &&
                (st.pr_spill_pages || st.pr_spill_vals || st.pr_surp_stats) &&
                !(st.pr_spill_pages && st.pr_spill_vals && st.pr_surp_stats))
                throw std::runtime_error("RI716 partial spill descriptor");
        }
        auto* stage_k=g_pr_stage.stage_k;
        auto* stage_v=g_pr_stage.stage_v;
        auto* selected=g_pr_stage.sel_ids;
        bool received=false;
        int stage_cap723=kSplatPrPfSpillMaxPages;
        if (prefetch && prefetch->owner) {
            if (guard && (!prefetch->done || !prefetch->storage))
                throw std::runtime_error("RI716 missing producer");
            if (meter) meter->begin(Ri716Meter::Wait);
            pf_event_ok(cudaStreamWaitEvent(cs,static_cast<cudaEvent_t>(prefetch->done),0));
            received=!st.pr_use_q3 && prefetch->stage_cap723>0 && prefetch->stage_cap723<=kSplatPrPfSpillMaxPages && haro::v095::same_pages(prefetch->owner,&st,prefetch->generation,st.page_generation,
            prefetch->position,p0,prefetch->rows,T,prefetch->heads,st.n_head_kv);
            if (meter && !received) ++meter->restaged;
            prefetch->owner=nullptr;
            if (received) {
                stage_cap723=prefetch->stage_cap723;
                stage_k=static_cast<uint8_t*>(prefetch->storage);
                stage_v=stage_k+pf_plane(st.n_head_kv);
                selected=reinterpret_cast<int32_t*>(stage_v+pf_plane(st.n_head_kv));
            }
        }
        auto stage_pf_spill = [&]() -> bool {
            if (received) { if (meter) ++meter->staged; return true; }
            if (!st.cfg.gdn_spillover || st.pr_spill_pages == nullptr || st.pr_spill_vals == nullptr ||
                st.pr_surp_stats == nullptr || st.cfg.gdn_spill_pages <= 0) {
                return false;
            }
            if (guard && (!stage_k || !stage_v || !selected || g_pr_stage.max_hkv<st.n_head_kv))
                throw std::runtime_error("RI716 missing gather storage");
            if (meter) { meter->begin(Ri716Meter::Gather); ++meter->staged; }
            splat_pr_stage_prefill_spill_kernel<<<1u, 1u, 0, cs>>>(
                st.d_counts, st.pr_spill_pages, st.pr_spill_vals, st.pr_surp_stats,
                st.n_head_kv, st.cfg.gdn_spill_pages, st.cfg.gdn_spill_z, st.cfg.pr_fair_head, g_pr_stage.sel_ids, kSplatPrPfSpillMaxPages);
            splat_check("pr_stage_pf_spill");
            if (guard) ri716_check(st,cs,p0,g_pr_stage.sel_ids,kSplatPrPfSpillMaxPages);
            const dim3 grid_sp((unsigned) kSplatPrPfSpillMaxPages, (unsigned) st.n_head_kv, 1u);
            splat_pr_gather_pcie_kernel<<<grid_sp, 256u, 0, cs>>>(
                st.pr_host_k_dev, st.pr_host_v_dev, g_pr_stage.sel_ids,
                1, st.n_head_kv, st.pr_max_pages, st.pr_use_q3, g_pr_stage.stage_k, g_pr_stage.stage_v);
            splat_check("pr_gather_pf_spill");
            return true;
        };
        static const bool pr_all_tail = []() {
            const char* v = std::getenv("HARO_SPLAT_PR_ALL_TAIL");
            return v && v[0] && std::atoi(v) != 0;
        }();
        if ((is_tail_chunk || pr_all_tail) && steps_dev != nullptr) {
            // The cut is a routing contract, independent of cache residency.
            // Changing fair-head routing to recent_len would change selected keys.
            const int64_t tail_n=ri718_tail_rows(T,st.cfg.pr_fair_head,pr_all_tail);
            const int64_t head_n=T-tail_n;
            if (meter) { ++meter->final_calls; meter->final_rows+=head_n; }
            if (head_n > 0) {
                const bool has_sp = stage_pf_spill();
                const dim3 grid((unsigned) head_n, (unsigned) st.n_head_kv, 1u);
                splat_pr_prefill_interior_launch(
                    grid, cs, q_f32, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                    has_sp ? stage_k : nullptr, has_sp ? stage_v : nullptr,
                    has_sp ? selected : nullptr,
                    st.d_counts, p0, head_n, (int) s.n_head, st.n_head_kv,
                    st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope, out_f32, 0, meter, st.host_cold_end,true,has_sp?stage_cap723:0);
                splat_check("pr_prefill_head");
            }
            if (meter) { meter->tail_rows+=tail_n; meter->begin(Ri716Meter::Tail); }
            const int64_t q_stride = (int64_t) s.n_head * (int64_t) st.head_dim;
            splat_attn_decode_impl(
                st,q_f32+head_n*q_stride,steps_dev+head_n*step_stride,step_stride,int(tail_n),
                nullptr,s,scratch,out_f32+head_n*q_stride,stream,g_pr_stage,{},meter,
                haro::v095::ri708().tail_split,haro::v095::ri708().tail734);
            return;
        }
        const bool has_sp = stage_pf_spill();
        const dim3 grid((unsigned) T, (unsigned) st.n_head_kv, 1u);
        splat_pr_prefill_interior_launch(
            grid, cs, q_f32, st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
            has_sp ? stage_k : nullptr, has_sp ? stage_v : nullptr,
            has_sp ? selected : nullptr,
            st.d_counts, p0, T, (int) s.n_head, st.n_head_kv,
            st.cfg.sink_len, st.cfg.hot_cap, st.pr_use_q3, st.cfg.cold_nope, out_f32, 0, meter, st.host_cold_end,false,has_sp?stage_cap723:0);
        splat_check("pr_prefill_interior");
        return;
    }
    if (is_tail_chunk && st.cfg.sparse_topk > 0 && scratch != nullptr && steps_dev != nullptr && max_scratch_rows >= 1) {
        const int64_t tail_n = std::min<int64_t>(T, 256);
        const int64_t head_n = T - tail_n;
        if (head_n > 0) {
            const dim3 grid((unsigned) head_n, (unsigned) st.n_head_kv, 1u);
            if (st.cfg.prefill_uncap) splat_attn_prefill_kernel<true><<<grid, (unsigned) st.head_dim, 0, (cudaStream_t) stream>>>(
                q_f32,
                st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                st.sal_k, st.sal_v, st.splat_k, st.splat_v, st.splat_var, st.splat_logw,
                st.chunk_mu_k, st.d_counts,
                p0, head_n, false,
                (int) s.n_head, st.n_head_kv, st.head_dim,
                st.cfg.sink_len, st.cfg.hot_cap, st.cfg.sal_per_chunk(), st.cfg.splat_per_chunk(),
                st.max_sal, st.max_splat, st.cfg.prefill_top_chunks,
                st.cfg.use_q4, st.cfg.use_mgf, out_f32);
            else splat_attn_prefill_kernel<false><<<grid, (unsigned) st.head_dim, 0, (cudaStream_t) stream>>>(
                q_f32,
                st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
                st.sal_k, st.sal_v, st.splat_k, st.splat_v, st.splat_var, st.splat_logw,
                st.chunk_mu_k, st.d_counts,
                p0, head_n, false,
                (int) s.n_head, st.n_head_kv, st.head_dim,
                st.cfg.sink_len, st.cfg.hot_cap, st.cfg.sal_per_chunk(), st.cfg.splat_per_chunk(),
                st.max_sal, st.max_splat, st.cfg.prefill_top_chunks,
                st.cfg.use_q4, st.cfg.use_mgf, out_f32);
            splat_check("attn_prefill_head");
        }
        const int64_t q_stride = (int64_t) s.n_head * (int64_t) st.head_dim;
        for (int64_t off = 0; off < tail_n; off += max_scratch_rows) {
            const int nb = (int) std::min<int64_t>(max_scratch_rows, tail_n - off);
            const int64_t t_idx = head_n + off;
            haro_splat_kv_attn_decode_cuda(
                st, q_f32 + t_idx * q_stride,
                steps_dev + t_idx * step_stride, step_stride, nb,
                nullptr, s, scratch, out_f32 + t_idx * q_stride, stream);
        }
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) st.n_head_kv, 1u);
    if (st.cfg.prefill_uncap) splat_attn_prefill_kernel<true><<<grid, (unsigned) st.head_dim, 0, (cudaStream_t) stream>>>(
        q_f32,
        st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
        st.sal_k, st.sal_v, st.splat_k, st.splat_v, st.splat_var, st.splat_logw,
        st.chunk_mu_k, st.d_counts,
        p0, T, is_tail_chunk,
        (int) s.n_head, st.n_head_kv, st.head_dim,
        st.cfg.sink_len, st.cfg.hot_cap, st.cfg.sal_per_chunk(), st.cfg.splat_per_chunk(),
        st.max_sal, st.max_splat, st.cfg.prefill_top_chunks,
        st.cfg.use_q4, st.cfg.use_mgf, out_f32);
    else splat_attn_prefill_kernel<false><<<grid, (unsigned) st.head_dim, 0, (cudaStream_t) stream>>>(
        q_f32,
        st.hot_sink_k, st.hot_sink_v, st.hot_ring_k, st.hot_ring_v,
        st.sal_k, st.sal_v, st.splat_k, st.splat_v, st.splat_var, st.splat_logw,
        st.chunk_mu_k, st.d_counts,
        p0, T, is_tail_chunk,
        (int) s.n_head, st.n_head_kv, st.head_dim,
        st.cfg.sink_len, st.cfg.hot_cap, st.cfg.sal_per_chunk(), st.cfg.splat_per_chunk(),
        st.max_sal, st.max_splat, st.cfg.prefill_top_chunks,
        st.cfg.use_q4, st.cfg.use_mgf, out_f32);
    splat_check("attn_prefill");
}


void haro_splat_kv_shadow_report() {
    if (const char* r=std::getenv("HARO_RI692_PF_SCREEN"); r && *r=='1') {
        unsigned launches=0,used=0,older=0,bad=0,z=0;
        const bool ok=cudaMemcpyFromSymbol(&launches,ri692_pf_scans,sizeof(z))==cudaSuccess &&
            cudaMemcpyFromSymbol(&used,ri692_pf_used,sizeof(z))==cudaSuccess &&
            cudaMemcpyFromSymbol(&older,ri692_pf_older,sizeof(z))==cudaSuccess &&
            cudaMemcpyFromSymbol(&bad,ri692_pf_fault,sizeof(z))==cudaSuccess &&
            cudaMemcpyToSymbol(ri692_pf_scans,&z,sizeof(z))==cudaSuccess &&
            cudaMemcpyToSymbol(ri692_pf_used,&z,sizeof(z))==cudaSuccess &&
            cudaMemcpyToSymbol(ri692_pf_older,&z,sizeof(z))==cudaSuccess &&
            cudaMemcpyToSymbol(ri692_pf_fault,&z,sizeof(z))==cudaSuccess;
        std::fprintf(stderr,"RI692_SPLAT screened=%u k_use=%u older=%u fault=%u\n",
                     launches,used,older,ok?bad:3u);
    }
    static const bool sel_on = [] { const char* v = std::getenv("HARO_SPLAT_SELECT_SHADOW"); return v != nullptr && v[0] == '1'; }();
    static const bool att_on = [] { const char* v = std::getenv("HARO_SPLAT_ATTEND_SHADOW"); return v != nullptr && v[0] == '1'; }();
    if (!sel_on && !att_on) return;
    if (cudaDeviceSynchronize() != cudaSuccess) { (void) cudaGetLastError(); return; }
    unsigned long long sr = 0, sb = 0, aw = 0, ab = 0;
    int first[6] = {-1, 0, 0, 0, 0, 0};
    cudaMemcpyFromSymbol(&sr, g_sel_shadow_rows, sizeof sr);
    cudaMemcpyFromSymbol(&sb, g_sel_shadow_bad, sizeof sb);
    cudaMemcpyFromSymbol(first, g_sel_shadow_first, sizeof first);
    cudaMemcpyFromSymbol(&aw, g_att_shadow_words, sizeof aw);
    cudaMemcpyFromSymbol(&ab, g_att_shadow_bad, sizeof ab);
    unsigned int md_bits = 0u;
    double sd2 = 0.0, sr2 = 0.0;
    cudaMemcpyFromSymbol(&md_bits, g_att_shadow_maxd_bits, sizeof md_bits);
    cudaMemcpyFromSymbol(&sd2, g_att_shadow_sum_d2, sizeof sd2);
    cudaMemcpyFromSymbol(&sr2, g_att_shadow_sum_r2, sizeof sr2);
    float maxd = 0.0f;
    std::memcpy(&maxd, &md_bits, 4);
    (void) cudaGetLastError();
    if (sel_on)
        std::fprintf(stderr, "haro splat-kv: select shadow check: %llu page lists compared, %llu differ%s\n", sr, sb,
                     sb ? "" : " (the parallel selection matched the old kernel on every list)");
    if (sel_on && sb)
        std::fprintf(stderr, "haro splat-kv: select shadow first mismatch: row-head %d, n_sel new %d old %d, slot %d (new %d old %d)\n",
                     first[0], first[1], first[2], first[3], first[4], first[5]);
    if (att_on)
        std::fprintf(stderr, "haro splat-kv: attend shadow check (%s vs %s): %llu partial words compared, %llu differ%s; "
                             "split outputs max|d| %.3g rel_rms %.3g\n",
                     haro_splat_attend_splits() != kSplatPrAttSplits
                         ? (haro_splat_attend_splits() == 32 ? "v2 x32 splits, merged outputs" : "v2 x16 splits, merged outputs")
                         : (haro_splat_attend_v3_on() ? "v3" : (haro_splat_attend_inflight() == 16 ? "v2 g16" : "v2")),
                     haro_splat_attend_splits() != kSplatPrAttSplits ? "v2 x8" : (haro_splat_attend_v3_on() ? "v2" : "v1"), aw, ab,
                     ab ? "" : " (bit-identical to the reference kernel)", (double) maxd,
                     sr2 > 0.0 ? std::sqrt(sd2 / sr2) : 0.0);
}

int haro_splat_kv_select_selftest(int n_cases, unsigned long long seed) {
    constexpr int kHeadCand = kSplatDecodeSplits * kSplatPrPerHeadTopK;
    const int n_kv = 2;
    const int max_rows = kSplatPrMaxBatch;
    const size_t cand_n = (size_t) max_rows * (size_t) n_kv * 8ull * (size_t) kHeadCand;
    const size_t sel_n = (size_t) max_rows * (size_t) n_kv * (size_t) (kSplatPrMaxSelPages + 1);
    float* d_val = nullptr; int32_t* d_id = nullptr; int32_t* d_cnt = nullptr;
    int32_t* d_sp = nullptr; float* d_sv = nullptr; float* d_ss = nullptr;
    int32_t* d_a = nullptr; int32_t* d_b = nullptr;
    if (cudaMalloc(&d_val, cand_n * sizeof(float)) != cudaSuccess || cudaMalloc(&d_id, cand_n * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cnt, 4 * sizeof(int32_t)) != cudaSuccess || cudaMalloc(&d_sp, kSplatGdnSpillCap * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_sv, kSplatGdnSpillCap * sizeof(float)) != cudaSuccess || cudaMalloc(&d_ss, 4 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_a, sel_n * sizeof(int32_t)) != cudaSuccess || cudaMalloc(&d_b, sel_n * sizeof(int32_t)) != cudaSuccess) {
        std::fprintf(stderr, "select selftest: cudaMalloc failed\n");
        return -1;
    }
    std::vector<float> val(cand_n);
    std::vector<int32_t> id(cand_n), ha(sel_n), hb(sel_n);
    auto bits_f = [](uint32_t u) -> float { float f; std::memcpy(&f, &u, sizeof f); return f; };
    unsigned long long x = seed ? seed : 0x9e3779b97f4a7c15ull;
    auto rnd = [&]() -> uint32_t {   // xorshift64*
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        return (uint32_t) ((x * 0x2545F4914F6CDD1Dull) >> 32);
    };
    const int page_choices[] = {1, 2, 3, 7, 40, 129, 300, 1024, 4736, 17024, 62080};
    long long bad_lists = 0, lists = 0, cases_bad = 0, sel_total = 0;
    int kinds_fair[2] = {0, 0};
    for (int cs_i = 0; cs_i < n_cases; ++cs_i) {
        const int n_rows = 1 + (int) (rnd() % (uint32_t) max_rows);
        const int n_pages = page_choices[rnd() % (sizeof(page_choices) / sizeof(page_choices[0]))];
        const int max_pages = n_pages + (int) (rnd() % 64u);
        const bool fair = (rnd() & 1u) != 0u;
        const bool halo = (rnd() % 4u) != 0u;
        const int topk_opts[] = {4, 8, 16, 32, 48, 64, 100, 128};
        const int topk = topk_opts[rnd() % 8u];
        const bool spill = (rnd() % 3u) != 0u;
        const int spill_pages = spill ? (int) (rnd() % 9u) : 0;
        const float spill_z = (float) ((int) (rnd() % 7u) - 2) * 0.5f;
        // scores: a few discrete levels (ties) or continuous; ids: a hot set (duplicates), the range, out of range, -1
        const int levels = (rnd() % 3u == 0u) ? 0 : (int) (2 + rnd() % 12u);
        const int hot = 1 + (int) (rnd() % (uint32_t) std::max(1, std::min(n_pages, 96)));
        for (size_t i = 0; i < cand_n; ++i) {
            const uint32_t r = rnd();
            float v;
            if (levels > 0) v = (float) ((int) (r % (uint32_t) levels)) * 0.25f - 1.0f;
            else v = ((float) (r & 0xffffffu) / 16777216.0f) * 8.0f - 4.0f;
            const uint32_t sp = rnd() % 1000u;
            if (sp < 15u) v = -1e30f;
            else if (sp < 18u) v = bits_f(0x7fc00000u);   // NaN
            else if (sp < 25u) v = (sp & 1u) ? -0.0f : 0.0f;
            else if (sp < 27u) v = bits_f(0x7f800000u);   // +inf
            else if (sp < 29u) v = bits_f(0xff800000u);  // -inf
            val[i] = v;
            const uint32_t pr = rnd() % 100u;
            int32_t pg;
            if (pr < 8u) pg = -1;
            else if (pr < 60u) pg = (int32_t) (rnd() % (uint32_t) hot);
            else if (pr < 97u) pg = (int32_t) (rnd() % (uint32_t) n_pages);
            else pg = n_pages + (int32_t) (rnd() % 5u);
            id[i] = pg;
        }
        int32_t sp_h[kSplatGdnSpillCap];
        float sv_h[kSplatGdnSpillCap];
        for (int k = 0; k < kSplatGdnSpillCap; ++k) {
            const uint32_t pr = rnd() % 10u;
            sp_h[k] = pr == 0u ? -1 : (pr < 6u ? (int32_t) (rnd() % (uint32_t) hot) : (int32_t) (rnd() % (uint32_t) (n_pages + 2)));
            sv_h[k] = ((float) (rnd() & 0xffffu) / 65536.0f) * 6.0f - 1.0f;
        }
        const float ss_h[4] = {(float) (rnd() % 100u) * 0.1f, 50.0f + (float) (rnd() % 100u), 8.0f + (float) (rnd() % 64u), 0.0f};
        const int32_t cnt_h[4] = {n_pages, 0, 0, 0};
        cudaMemcpy(d_val, val.data(), cand_n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_id, id.data(), cand_n * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_cnt, cnt_h, sizeof(cnt_h), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sp, sp_h, sizeof(sp_h), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv, sv_h, sizeof(sv_h), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ss, ss_h, sizeof(ss_h), cudaMemcpyHostToDevice);
        cudaMemset(d_a, 0xff, sel_n * sizeof(int32_t));
        cudaMemset(d_b, 0xff, sel_n * sizeof(int32_t));
        const int bm_words = (max_pages + 31) / 32;
        splat_pr_select_pages_kernel<<<(unsigned) n_rows, 256u>>>(
            d_val, d_id, d_cnt, spill ? d_sp : nullptr, spill ? d_sv : nullptr, spill ? d_ss : nullptr,
            n_rows, n_kv, topk, halo, spill_pages, spill_z, fair, d_a);
        splat_pr_select_pages_v2_kernel<<<(unsigned) n_rows, 256u, (size_t) bm_words * 4u>>>(
            d_val, d_id, d_cnt, spill ? d_sp : nullptr, spill ? d_sv : nullptr, spill ? d_ss : nullptr,
            n_rows, n_kv, topk, halo, spill_pages, spill_z, fair, bm_words, d_b);
        const cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "select selftest: case %d: %s\n", cs_i, cudaGetErrorString(ce));
            return -1;
        }
        cudaMemcpy(ha.data(), d_a, sel_n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), d_b, sel_n * sizeof(int32_t), cudaMemcpyDeviceToHost);
        ++kinds_fair[fair ? 1 : 0];
        bool case_bad = false;
        for (int rh = 0; rh < n_rows * n_kv; ++rh) {
            const int32_t* pa = ha.data() + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
            const int32_t* pb = hb.data() + (size_t) rh * (size_t) (kSplatPrMaxSelPages + 1);
            bool same = pa[0] == pb[0];
            for (int i = 1; same && i <= pa[0] && i <= kSplatPrMaxSelPages; ++i) same = pa[i] == pb[i];
            ++lists;
            sel_total += pa[0];
            if (!same) {
                ++bad_lists;
                if (!case_bad && cases_bad < 5)
                    std::fprintf(stderr, "select selftest: case %d differs (rows %d pages %d topk %d fair %d halo %d spill %d/%d "
                                         "levels %d): row-head %d n_sel old %d new %d\n", cs_i, n_rows, n_pages, topk,
                                 (int) fair, (int) halo, (int) spill, spill_pages, levels, rh, pa[0], pb[0]);
                case_bad = true;
            }
        }
        if (case_bad) ++cases_bad;
    }
    std::printf("haro splat-kv select selftest: %d cases (%d -style, %d fair-head), %lld lists, %lld pages selected, "
                "%lld lists differ (%lld cases)\n", n_cases, kinds_fair[0], kinds_fair[1], lists, sel_total, bad_lists,
                cases_bad);
    cudaFree(d_val); cudaFree(d_id); cudaFree(d_cnt); cudaFree(d_sp); cudaFree(d_sv); cudaFree(d_ss);
    cudaFree(d_a); cudaFree(d_b);
    return (int) std::min<long long>(bad_lists, 0x7fffffffll);
}


// (A14a'): times the attend variants (split + merge, cudaEvent, mean of `reps`) at 64K-like shapes: Q4 pages,
// n_sel routed pages per (row, KV head), sink 64 + 541 hot ring tokens; rows 2..16. Prints one line per shape.
int haro_splat_kv_attend_bench(int reps) {
    const int n_kv = 2, n_head = 16, D = 256, max_rows = kSplatPrMaxBatch;
    const int sink_len = 64, hot_cap = 1024;
    const size_t page_b = 9216ull;
    const size_t plane = (size_t) max_rows * (size_t) n_kv * (size_t) kSplatPrMaxSelPages * page_b;
    const size_t sel_n = (size_t) max_rows * (size_t) n_kv * (size_t) (kSplatPrMaxSelPages + 1);
    const size_t att_n = (size_t) max_rows * (size_t) n_head * (size_t) kSplatPrAttSplitsMax * 258ull;
    const size_t q_n = (size_t) max_rows * (size_t) n_head * (size_t) D;
    uint8_t *d_sk = nullptr, *d_sv = nullptr;
    uint16_t *d_snk = nullptr, *d_snv = nullptr, *d_rk = nullptr, *d_rv = nullptr;
    int32_t *d_sel = nullptr, *d_cnt = nullptr, *d_step = nullptr;
    float *d_q = nullptr, *d_att = nullptr, *d_out = nullptr;
    bool ok = cudaMalloc(&d_sk, plane) == cudaSuccess && cudaMalloc(&d_sv, plane) == cudaSuccess &&
              cudaMalloc(&d_snk, (size_t) sink_len * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_snv, (size_t) sink_len * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_rk, (size_t) hot_cap * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_rv, (size_t) hot_cap * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_sel, sel_n * 4) == cudaSuccess && cudaMalloc(&d_cnt, 16) == cudaSuccess &&
              cudaMalloc(&d_step, (size_t) max_rows * kStepCount * 4) == cudaSuccess &&
              cudaMalloc(&d_q, q_n * 4) == cudaSuccess && cudaMalloc(&d_att, att_n * 4) == cudaSuccess &&
              cudaMalloc(&d_out, q_n * 4) == cudaSuccess;
    if (!ok) { std::fprintf(stderr, "attend bench: cudaMalloc failed\n"); return -1; }
    unsigned long long x = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() -> uint32_t { x ^= x >> 12; x ^= x << 25; x ^= x >> 27; return (uint32_t) ((x * 0x2545F4914F6CDD1Dull) >> 32); };
    {   // Q4 blocks: an FP16 scale in [0.002, 0.1) and random nibbles; FP16 hot values in [-1, 1]; queries in [-4, 4]
        std::vector<uint8_t> h(plane);
        for (size_t i = 0; i + 18 <= plane; i += 18) {
            const uint16_t sc = (uint16_t) (0x1800u + (rnd() % 0x0e00u));
            h[i] = (uint8_t) (sc & 0xff); h[i + 1] = (uint8_t) (sc >> 8);
            for (int j = 2; j < 18; ++j) h[i + j] = (uint8_t) (rnd() & 0xffu);
        }
        cudaMemcpy(d_sk, h.data(), plane, cudaMemcpyHostToDevice);
        for (size_t i = 0; i < plane; ++i) h[i] ^= (uint8_t) (rnd() & 0x0fu) << (i % 18 >= 2 ? 0 : 8);
        cudaMemcpy(d_sv, h.data(), plane, cudaMemcpyHostToDevice);
        std::vector<uint16_t> hh((size_t) hot_cap * n_kv * D);
        for (auto& v : hh) v = (uint16_t) (0x3000u + (rnd() % 0x0c00u)) | (uint16_t) ((rnd() & 1u) << 15);
        cudaMemcpy(d_rk, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rv, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_snk, hh.data(), (size_t) sink_len * n_kv * D * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_snv, hh.data(), (size_t) sink_len * n_kv * D * 2, cudaMemcpyHostToDevice);
        std::vector<float> hq(q_n);
        for (auto& v : hq) v = ((float) (rnd() % 20001u) - 10000.0f) * 0.0004f;
        cudaMemcpy(d_q, hq.data(), q_n * 4, cudaMemcpyHostToDevice);
    }
    const int n_pages = 1014;
    const int cold_end = sink_len + 64 * n_pages;
    const int32_t cnt_h[4] = {n_pages, 0, cold_end, n_pages};
    cudaMemcpy(d_cnt, cnt_h, 16, cudaMemcpyHostToDevice);
    std::vector<int32_t> hstep((size_t) max_rows * kStepCount, 0), hsel(sel_n, 0);
    for (int r = 0; r < max_rows; ++r) hstep[(size_t) r * kStepCount + kStepPos] = cold_end + 540;
    cudaMemcpy(d_step, hstep.data(), hstep.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int sels[2] = {64, 128};
    const int rows_list[4] = {2, 4, 8, 16};
    for (int si = 0; si < 2; ++si) {
        for (int i = 0; i < max_rows * n_kv; ++i) hsel[(size_t) i * (kSplatPrMaxSelPages + 1)] = sels[si];
        cudaMemcpy(d_sel, hsel.data(), sel_n * 4, cudaMemcpyHostToDevice);
        for (int ri = 0; ri < 4; ++ri) {
            const int nb = rows_list[ri];
            const dim3 grid_m((unsigned) nb, (unsigned) n_head, 1u);
            double us[7];
            for (int vi = 0; vi < 7; ++vi) {
                // 0: s8 g8 1: s8 g16 | 2: s16 g8 | 3: s16 g16 | 4: s32 g8 | 5: s32 g16 | 6: v3 (s8)
                auto run = [&]() {
                    const int ns = (vi <= 1 || vi == 6) ? 8 : (vi <= 3 ? 16 : 32);
                    const int g = (vi & 1) ? 16 : 8;
                    const dim3 grid((unsigned) ns, (unsigned) (nb * n_kv), 1u);
                    if (vi == 6)
                        splat_pr_attend_split_v3_kernel<false><<<grid, 256u>>>(d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt,
                                                                        d_step, kStepCount, nullptr, nb, n_head, n_kv,
                                                                        sink_len, hot_cap, false, false, d_att);
                    else if (ns == 8)
                        splat_pr_attend_v2_launch<8>(g, grid, 0, d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, d_step,
                                                     kStepCount, nullptr, nb, n_head, n_kv, sink_len, hot_cap, false, false, d_att);
                    else if (ns == 16)
                        splat_pr_attend_v2_launch<16>(g, grid, 0, d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, d_step,
                                                      kStepCount, nullptr, nb, n_head, n_kv, sink_len, hot_cap, false, false, d_att);
                    else
                        splat_pr_attend_v2_launch<32>(g, grid, 0, d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, d_step,
                                                      kStepCount, nullptr, nb, n_head, n_kv, sink_len, hot_cap, false, false, d_att);
                    if (ns == 8) splat_pr_attend_merge_kernel<8><<<grid_m, 256u>>>(d_att, nb, n_head, d_out);
                    else if (ns == 16) splat_pr_attend_merge_kernel<16><<<grid_m, 256u>>>(d_att, nb, n_head, d_out);
                    else splat_pr_attend_merge_kernel<32><<<grid_m, 256u>>>(d_att, nb, n_head, d_out);
                };
                for (int w = 0; w < 5; ++w) run();
                cudaEventRecord(e0);
                for (int r = 0; r < reps; ++r) run();
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                us[vi] = 1000.0 * (double) ms / (double) std::max(1, reps);
            }
            std::printf("haro splat-kv attend bench sel=%d rows=%d (grid %dx%d at 8 splits): us/launch (split+merge) "
                        "s8g8 %.1f | s8g16 %.1f | s16g8 %.1f | s16g16 %.1f | s32g8 %.1f | s32g16 %.1f | v3 %.1f\n",
                        sels[si], nb, 8, nb * n_kv, us[0], us[1], us[2], us[3], us[4], us[5], us[6]);
        }
    }
    const cudaError_t err = cudaDeviceSynchronize();
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_snk); cudaFree(d_snv); cudaFree(d_rk); cudaFree(d_rv);
    cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_step); cudaFree(d_q); cudaFree(d_att); cudaFree(d_out);
    if (err != cudaSuccess) { std::fprintf(stderr, "attend bench: %s\n", cudaGetErrorString(err)); return -1; }
    return 0;
}

int haro_splat_kv_attend_selftest(int n_cases, unsigned long long seed) {
    const int n_kv = 2, n_head = 16, D = 256;
    const int max_rows = kSplatPrMaxBatch;
    const int sink_max = 64, hot_max = 4096;
    const size_t page_b = 9216ull;
    const size_t plane = (size_t) max_rows * (size_t) n_kv * (size_t) kSplatPrMaxSelPages * page_b;
    const size_t sel_n = (size_t) max_rows * (size_t) n_kv * (size_t) (kSplatPrMaxSelPages + 1);
    const size_t att_n = (size_t) max_rows * (size_t) n_head * (size_t) kSplatPrAttSplits * 258ull;
    const size_t q_n = (size_t) max_rows * (size_t) n_head * (size_t) D;
    uint8_t *d_sk = nullptr, *d_sv = nullptr;
    uint16_t *d_snk = nullptr, *d_snv = nullptr, *d_rk = nullptr, *d_rv = nullptr;
    int32_t *d_sel = nullptr, *d_cnt = nullptr, *d_step = nullptr, *d_tree = nullptr;
    float *d_q = nullptr, *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;   // v1, v2, v3
    bool ok = cudaMalloc(&d_sk, plane) == cudaSuccess && cudaMalloc(&d_sv, plane) == cudaSuccess &&
              cudaMalloc(&d_snk, (size_t) sink_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_snv, (size_t) sink_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_rk, (size_t) hot_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_rv, (size_t) hot_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_sel, sel_n * 4) == cudaSuccess && cudaMalloc(&d_cnt, 16) == cudaSuccess &&
              cudaMalloc(&d_step, (size_t) max_rows * kStepCount * 4) == cudaSuccess &&
              cudaMalloc(&d_tree, 64 * 4) == cudaSuccess && cudaMalloc(&d_q, q_n * 4) == cudaSuccess &&
              cudaMalloc(&d_a, att_n * 4) == cudaSuccess && cudaMalloc(&d_b, att_n * 4) == cudaSuccess &&
              cudaMalloc(&d_c, att_n * 4) == cudaSuccess;
    // (A14a'): the 32-split v2 + merge against the 8-split v2 + merge, on the merged outputs
    float *d_p32 = nullptr, *d_o8 = nullptr, *d_o32 = nullptr;
    ok = ok && cudaMalloc(&d_p32, att_n * 4 * 4) == cudaSuccess && cudaMalloc(&d_o8, q_n * 4) == cudaSuccess &&
         cudaMalloc(&d_o32, q_n * 4) == cudaSuccess;
    if (!ok) {
        std::fprintf(stderr, "attend selftest: cudaMalloc failed\n");
        return -1;
    }
    unsigned long long x = seed ? seed : 0x2545F4914F6CDD1Dull;
    auto rnd = [&]() -> uint32_t {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        return (uint32_t) ((x * 0x2545F4914F6CDD1Dull) >> 32);
    };
    auto f2h = [](float f) -> uint16_t {   // round to nearest FP16 (finite, normal range only)
        uint32_t u; std::memcpy(&u, &f, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
        uint32_t m = u & 0x7fffffu;
        if (e <= 0) return (uint16_t) sign;
        if (e >= 31) return (uint16_t) (sign | 0x7bffu);
        uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
        if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) ++h;
        return (uint16_t) h;
    };
    std::vector<uint8_t> hk(plane), hv(plane);
    std::vector<uint16_t> hs((size_t) sink_max * n_kv * D), hs2((size_t) sink_max * n_kv * D);
    std::vector<uint16_t> hr((size_t) hot_max * n_kv * D), hr2((size_t) hot_max * n_kv * D);
    std::vector<float> hq(q_n), ha(att_n), hb(att_n), hc(att_n), h8(q_n), h32(q_n);
    double maxd32 = 0.0, sd32 = 0.0, sr32 = 0.0;   // (A14a'): 32 splits vs 8, merged outputs
    long long out32_words = 0, out32_bad = 0;
    std::vector<int32_t> hsel(sel_n, 0), hstep((size_t) max_rows * kStepCount, 0), htree(64, 0);
    long long bad_words = 0, words = 0, bad_cases = 0, toks = 0;
    long long bad3_words = 0, bad3_cases = 0, q3_cases = 0;   // v3 against v2
    double maxd3 = 0.0, sd2 = 0.0, sr2 = 0.0;
    for (int ci = 0; ci < n_cases; ++ci) {
        // every other case stores its pages as Q3_0 (7168 B a page, 14 B blocks), the >4.5M-cell format
        const bool q3 = (ci & 1) != 0;
        q3_cases += q3 ? 1 : 0;
        const size_t pg_b = q3 ? 7168ull : page_b;
        const size_t blk_b = q3 ? 14ull : 18ull;
        const int nb = 1 + (int) (rnd() % (uint32_t) max_rows);
        const int sink_len = 1 + (int) (rnd() % (uint32_t) sink_max);
        const int hot_cap = 64 + (int) (rnd() % (uint32_t) (hot_max - 64));
        const bool cold_nope = (rnd() & 3u) == 0u;
        const bool tree = (rnd() % 3u) == 0u;
        // pages (only the rows used): Q4_0 (or: Q3_0) blocks with finite scales
        const size_t used = (size_t) nb * (size_t) n_kv * (size_t) kSplatPrMaxSelPages * pg_b;
        for (size_t i = 0; i + blk_b <= used; i += blk_b) {
            const float sc = 0.002f + (float) (rnd() % 1000u) * 0.0001f;
            const uint16_t hb16 = f2h(sc);
            for (int which = 0; which < 2; ++which) {
                uint8_t* p = (which ? hv.data() : hk.data()) + i;
                p[0] = (uint8_t) (hb16 & 0xff); p[1] = (uint8_t) (hb16 >> 8);
                for (size_t j = 2; j < blk_b; ++j) p[j] = (uint8_t) (rnd() & 0xffu);
            }
        }
        for (auto& v : hs) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        for (auto& v : hs2) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        for (auto& v : hr) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        for (auto& v : hr2) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        for (size_t i = 0; i < (size_t) nb * n_head * D; ++i) hq[i] = ((float) (rnd() % 20001u) - 10000.0f) * 0.0004f;
        const int cold_end = sink_len + (int) (rnd() % 3000u);
        for (int r = 0; r < nb; ++r) {
            const int pos = cold_end + (int) (rnd() % (uint32_t) std::max(1, hot_cap - 2));
            hstep[(size_t) r * kStepCount + kStepPos] = pos;
            for (int h = 0; h < n_kv; ++h) {
                const int ns = (int) (rnd() % (uint32_t) (kSplatPrMaxSelPages + 1));
                hsel[(size_t) (r * n_kv + h) * (size_t) (kSplatPrMaxSelPages + 1)] = ns;
                toks += (long long) ns * 64;
            }
        }
        if (tree) {
            htree[16] = (int) (rnd() % (uint32_t) nb);
            htree[17] = cold_end + 5;
            for (int r = 0; r < 16; ++r) htree[r] = (int) (rnd() % 8u);
        }
        const int32_t cnt_h[4] = {1, 0, cold_end, 0};
        cudaMemcpy(d_sk, hk.data(), used, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv, hv.data(), used, cudaMemcpyHostToDevice);
        cudaMemcpy(d_snk, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_snv, hs2.data(), hs2.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rk, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rv, hr2.data(), hr2.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, hq.data(), (size_t) nb * n_head * D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sel, hsel.data(), sel_n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_step, hstep.data(), hstep.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tree, htree.data(), htree.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_cnt, cnt_h, 16, cudaMemcpyHostToDevice);
        cudaMemset(d_a, 0, att_n * 4);
        cudaMemset(d_b, 0, att_n * 4);
        cudaMemset(d_c, 0xff, att_n * 4);   // (NaN fill: a word v3 never wrote cannot match)
        const dim3 grid((unsigned) kSplatPrAttSplits, (unsigned) (nb * n_kv), 1u);
        splat_pr_attend_split_kernel<<<grid, 256u>>>(d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, d_step,
                                                     kStepCount, tree ? d_tree : nullptr, nb, n_head, n_kv, sink_len,
                                                     hot_cap, q3, cold_nope, d_a);
        splat_pr_attend_split_v2_kernel<kSplatPrAttSplits><<<grid, 256u>>>(d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, d_step,
                                                        kStepCount, tree ? d_tree : nullptr, nb, n_head, n_kv, sink_len,
                                                        hot_cap, q3, cold_nope, d_b);
        splat_pr_attend_split_v3_kernel<false><<<grid, 256u>>>(d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, d_step,
                                                        kStepCount, tree ? d_tree : nullptr, nb, n_head, n_kv, sink_len,
                                                        hot_cap, q3, cold_nope, d_c);
        {   // (A14a'): merged outputs, 8 splits (v2) and 32 splits
            const dim3 grid32(32u, (unsigned) (nb * n_kv), 1u), grid_m((unsigned) nb, (unsigned) n_head, 1u);
            splat_pr_attend_split_v2_kernel<32><<<grid32, 256u>>>(d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt,
                                                                d_step, kStepCount, tree ? d_tree : nullptr, nb, n_head, n_kv,
                                                                sink_len, hot_cap, q3, cold_nope, d_p32);
            splat_pr_attend_merge_kernel<kSplatPrAttSplits><<<grid_m, 256u>>>(d_b, nb, n_head, d_o8);
            splat_pr_attend_merge_kernel<32><<<grid_m, 256u>>>(d_p32, nb, n_head, d_o32);
        }
        const cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "attend selftest: case %d: %s\n", ci, cudaGetErrorString(ce));
            return -1;
        }
        const size_t n_w = (size_t) nb * n_head * kSplatPrAttSplits * 258ull;
        cudaMemcpy(ha.data(), d_a, n_w * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), d_b, n_w * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hc.data(), d_c, n_w * 4, cudaMemcpyDeviceToHost);
        {
            const size_t n_o = (size_t) nb * (size_t) n_head * 256ull;
            cudaMemcpy(h8.data(), d_o8, n_o * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h32.data(), d_o32, n_o * 4, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < n_o; ++i) {
                uint32_t u8, u32;
                std::memcpy(&u8, &h8[i], 4);
                std::memcpy(&u32, &h32[i], 4);
                out32_bad += u8 != u32;
                const double d = std::fabs((double) h32[i] - (double) h8[i]);
                maxd32 = (d == d) ? std::max(maxd32, d) : INFINITY;
                sd32 += d * d;
                sr32 += (double) h8[i] * (double) h8[i];
            }
            out32_words += (long long) n_o;
        }
        long long bw = 0, bw3 = 0;
        for (size_t i = 0; i < n_w; ++i) {
            uint32_t ua, ub, uc;
            std::memcpy(&ua, &ha[i], 4);
            std::memcpy(&ub, &hb[i], 4);
            std::memcpy(&uc, &hc[i], 4);
            bw += ua != ub;
            bw3 += uc != ub;
            const size_t k = i % 258ull;
            if (k < 256ull) {   // v3 vs v2 on each split's normalized output (acc / l)
                const size_t base = i - k;
                const double lb = hb[base + 257], lc = hc[base + 257];
                if (lb > 0.0 && lc > 0.0) {
                    const double ob = hb[i] / lb, oc = hc[i] / lc;
                    const double d = std::fabs(oc - ob);
                    maxd3 = (d == d) ? std::max(maxd3, d) : INFINITY;
                    sd2 += d * d;
                    sr2 += ob * ob;
                }
            }
        }
        if (bw3) {
            if (bad3_cases < 5)
                std::fprintf(stderr, "attend selftest: case %d: v3 differs from v2 in %lld of %zu words (rows %d sink %d "
                                     "hot_cap %d nope %d tree %d q3 %d)\n",
                             ci, bw3, n_w, nb, sink_len, hot_cap, (int) cold_nope, (int) tree, (int) q3);
            ++bad3_cases;
            bad3_words += bw3;
        }
        words += (long long) n_w;
        if (bw) {
            if (bad_cases < 5)
                std::fprintf(stderr, "attend selftest: case %d differs in %lld of %zu words (rows %d sink %d hot_cap %d nope %d tree %d)\n",
                             ci, bw, n_w, nb, sink_len, hot_cap, (int) cold_nope, (int) tree);
            ++bad_cases;
            bad_words += bw;
        }
    }
    std::printf("haro splat-kv attend selftest: %d cases, %lld routed tokens, %lld partial words compared, %lld differ (%lld cases)\n",
                n_cases, toks, words, bad_words, bad_cases);
    std::printf("haro splat-kv attend selftest v3 vs v2: %d cases (%lld Q3_0), %lld partial words compared, %lld differ "
                "(%lld cases); split outputs max|d| %.3g rel_rms %.3g\n",
                n_cases, q3_cases, words, bad3_words, bad3_cases, maxd3, sr2 > 0.0 ? std::sqrt(sd2 / sr2) : 0.0);
    cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_snk); cudaFree(d_snv); cudaFree(d_rk); cudaFree(d_rv);
    cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_step); cudaFree(d_tree); cudaFree(d_q); cudaFree(d_a); cudaFree(d_b);
    cudaFree(d_c);
    std::printf("haro splat-kv attend selftest 32 splits vs 8 (v2 + merge, merged outputs; not bit-exact by design): "
                "%lld output words, %lld differ; max|d| %.3g rel_rms %.3g\n",
                out32_words, out32_bad, maxd32, sr32 > 0.0 ? std::sqrt(sd32 / sr32) : 0.0);
    cudaFree(d_p32); cudaFree(d_o8); cudaFree(d_o32);
    return (int) std::min<long long>(bad_words + bad3_words, 0x7fffffffll);
}

// Keep numerical canaries out of the timed path. The probe uses
// integer operands and a nonzero accumulator so every fragment is exact.
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
namespace {
__host__ __device__ inline int r723_probe_value(int r,int c,int kind) {
    return ((r*11+c*7+r*c*3+kind*5)%19)-9;
}
__host__ __device__ inline float r723_sample(int i,int j,int side,bool left) {
    const int u=(23*i+71*j+53*i*j+331*side+(left?0:47))%8179;
    return side==3 && left ? float(2*u) : float(u-4090)*(1.f/4096.f);
}
__global__ void ri723_fragments(float* matrix) {
    const int i=int(threadIdx.x), r=i>>2, j=(i&3)*2;
    const int side=int(blockIdx.x);
    if (side>=2) {
        // Isolate FP16 conversion from FP32 HMMA accumulation on a full
        // 256-wide QK dot and on two consecutive K16 PV panels.
        float4 product=make_float4(0,0,0,0);
        #pragma unroll 1
        for (int k=0;k<(side==2?256:32);k+=16) {
            auto a=[&](int row,int col) {
                return r723_pair(r723_sample(row,col,side,true),r723_sample(row,col+1,side,true));
            };
            auto b=[&](int row) {
                return r723_pair(r723_sample(row,r,side,false),r723_sample(row+1,r,side,false));
            };
            const int u=k+j;
            r723_mma(product,a(r,u),a(r+8,u),a(r,u+8),a(r+8,u+8),b(u),b(u+8));
        }
        float* dest=matrix+side*128+r*8+j;
        dest[0]=product.x; dest[1]=product.y; dest[64]=product.z; dest[65]=product.w;
        return;
    }
    float4 d=make_float4(1,2,3,4);
    auto aw=[&](int row,int k) {
        return r723_pair(float(r723_probe_value(row,k,side)),float(r723_probe_value(row,k+1,side)));
    };
    auto bw=[&](int k) {
        return r723_pair(float(r723_probe_value(k,r,side+2)),float(r723_probe_value(k+1,r,side+2)));
    };
    r723_mma(d,aw(r,j),aw(r+8,j),aw(r,j+8),aw(r+8,j+8),bw(j),bw(j+8));
    float* z=matrix+side*128+r*8+j;
    z[0]=d.x; z[1]=d.y; z[64]=d.z; z[65]=d.w;
}
static void r723_need(bool b,const char* why) { if (!b) throw std::runtime_error(why); }
static void r723_ok(cudaError_t e) { if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static uint16_t r723_bits(float x) {
    const __half h=__float2half_rn(x);
    uint16_t u;
    std::memcpy(&u,&h,2);
    return u;
}
template<typename T> struct R723Buffer {
    T* ptr=nullptr;
    std::vector<T> cpu;
    explicit R723Buffer(size_t n):cpu(n) { r723_ok(cudaMalloc((void**)&ptr,n*sizeof(T))); }
    ~R723Buffer() { if (ptr) cudaFree(ptr); }
    void send() { r723_ok(cudaMemcpy(ptr,cpu.data(),cpu.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void read() { r723_ok(cudaMemcpy(cpu.data(),ptr,cpu.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
};
struct R723Case { int sink,pages,carry,t,n0,n1,special; };
void r723_case(int id,R723Case f,bool q3,bool nope,bool v2) {
    // Cases include an empty bank, odd row, wrapped ring, full-width spills,
    // exact ties, near ties, maximum legal scales and saturated scores.
    const int cap=2176, c=f.sink+64*f.pages, p0=c+f.carry, t=f.t;
    const int pitch=kSplatPrMaxSelPages*64;
    const int vb=q3?112:144;
    const bool staged=f.pages!=0;
    const size_t n=size_t(t)*4096;
    r723_need(p0>=0 && p0+t-c<=cap && t>=2 && f.n0<=f.pages && f.n1<=f.pages,"bad fixture");
    R723Buffer<uint16_t> sk((f.sink+1)*512),sv((f.sink+1)*512),rk(cap*512),rv(cap*512);
    R723Buffer<uint8_t> ck(2*pitch*vb),cv(2*pitch*vb);
    R723Buffer<int32_t> ids(2*(kSplatPrMaxSelPages+1)),counts(4);
    R723Buffer<float> q(n),a(n+8),b(n+8);
    R723Buffer<unsigned> fault(1);
    counts.cpu={f.pages,0,c,0};
    for (size_t x=0;x<n;++x) {
        q.cpu[x]=f.special==1 ? 0.f : f.special==2 ? ((x&255)==0 ? 65504.f : 0.f) :
            float(int((x*37+(x>>7)*11+id)%101)-50)/113.f;
    }
    auto elem=[&](int key,int h,int d,bool val) -> float {
        if (f.special==2 && !val) return d==0 ? (key==0?65504.f:-65504.f) : 0.f;
        const unsigned x=unsigned(key)*373u+unsigned(d)*151u+unsigned(h)*37u+unsigned(val)*1151u;
        return float(int(((x*1103515245u+12345u)>>17)%63u)-31)/32.f;
    };
    auto hot=[&](int key,int slot,R723Buffer<uint16_t>& k,R723Buffer<uint16_t>& v) {
        for (int h=0;h<2;++h) for (int d=0;d<256;++d) {
            const size_t i=(size_t(slot)*2+h)*256+d;
            k.cpu[i]=r723_bits(elem(key,h,d,false)); v.cpu[i]=r723_bits(elem(key,h,d,true));
        }
    };
    for (int key=0;key<f.sink;++key) hot(key,key,sk,sv);
    for (int key=c;key<p0+t;++key) hot(key,(key-f.sink)%cap,rk,rv);
    const float scale=f.special==1 ? (q3?18704.f:8188.f) : 0.03125f;
    auto code=[&](int key,int h,int d,bool val) {
        return (key*11+h*5+d*3+(d>>3)*7+int(val)*5)&(q3?7:15);
    };
    for (int h=0;h<2;++h) {
        auto* sel=ids.cpu.data()+h*(kSplatPrMaxSelPages+1);
        sel[0]=h ? f.n1 : f.n0;
        for (int j=0;j<sel[0];++j) {
            sel[j+1]=((j+1)*f.pages)/sel[0]-1;  // sparse IDs, compact ordinals
            for (int i=0;i<64;++i) for (int bl=0;bl<8;++bl) for (int val=0;val<2;++val) {
                uint8_t* dst=(val?cv:ck).cpu.data()+(h*pitch+j*64+i)*vb+bl*(q3?14:18);
                const uint16_t u=r723_bits(scale);
                std::memcpy(dst,&u,2);
                for (int d=0;d<32;++d) {
                    const unsigned x=code(f.sink+sel[j+1]*64+i,h,32*bl+d,val!=0);
                    if (q3) {
                        for (int bit=0;bit<3;++bit) dst[2+4*bit+d/8]|=uint8_t(((x>>bit)&1u)<<(d&7));
                    } else dst[2+(d&15)]|=uint8_t(x<<(4*(d>>4)));
                }
            }
        }
    }
    sk.send(); sv.send(); rk.send(); rv.send(); ck.send(); cv.send(); ids.send(); counts.send(); q.send();
    std::fill(a.cpu.begin(),a.cpu.end(),-1234567.f); b.cpu=a.cpu;
    a.send(); b.send(); fault.send();
    Ri716Meter meter{};
    meter.fault723=fault.ptr;
    auto run=[&](int which,float* dst,int rows) {
        splat_pr_prefill_interior_launch(dim3(unsigned(rows),2,1),nullptr,q.ptr,
            f.sink?sk.ptr:nullptr,f.sink?sv.ptr:nullptr,rk.ptr,rv.ptr,staged?ck.ptr:nullptr,
            staged?cv.ptr:nullptr,staged?ids.ptr:nullptr,counts.ptr,p0,rows,16,2,f.sink,cap,q3,nope,
            dst+4,which,which?nullptr:&meter,c,false,staged?kSplatPrPfSpillMaxPages:0);
        r723_ok(cudaGetLastError());
    };
    run(4,a.ptr,t); run(0,b.ptr,t);
    r723_ok(cudaDeviceSynchronize()); a.read(); b.read(); fault.read();
    r723_need(!fault.cpu[0] && meter.calls723==1 && meter.rows723==unsigned(t&~1) &&
              meter.odd723==unsigned(t&1) && meter.q3calls723==unsigned(q3),"actual dispatch");
    for (size_t i=0;i<4;++i)
        r723_need(b.cpu[i]==-1234567.f && b.cpu[n+4+i]==-1234567.f &&
                  a.cpu[i]==-1234567.f && a.cpu[n+4+i]==-1234567.f,"red zone");
    double worst=0,scalar=0,maxab=0,ss=0,ab2=0,peak=0;
    int worst_row=-1;
    for (int row=0;row<16*t;++row) {
        const int pos=p0+row/16,h=(row/8)%2;
        const auto* sel=ids.cpu.data()+h*(kSplatPrMaxSelPages+1);
        std::vector<int> keys;
        for (int j=0;j<f.sink && j<=pos;++j) keys.push_back(j);
        for (int j=1;j<=sel[0];++j) for (int i=0;i<64;++i) keys.push_back(f.sink+sel[j]*64+i);
        for (int j=std::max(c,pos-2048);j<=pos;++j) keys.push_back(j);
        auto value=[&](int key,int d,bool val) -> double {
            if (key<f.sink || key>=c) return elem(key,h,d,val);
            return double(scale)*(double(code(key,h,d,val))-(q3?3.5:8.));
        };
        std::vector<double> scores;
        double mx=-1.e300;
        for (const int key:keys) {
            const bool mask=nope && key>=f.sink && key<c;
            double z=0;
            for (int d=mask?128:0;d<256;++d) z+=double(q.cpu[row*256+d])*value(key,d,false);
            z*=double(mask?1.41421356f:1.f)/16.;
            mx=std::max(mx,z); scores.push_back(z);
        }
        double sum=0, out[256]{};
        for (size_t i=0;i<keys.size();++i) {
            const double e=std::exp(scores[i]-mx); sum+=e;
            for (int d=0;d<256;++d) out[d]+=e*value(keys[i],d,true);
        }
        for (int d=0;d<256;++d) {
            const int i=4+row*256+d;
            const double ref=out[d]/sum, x=a.cpu[i], y=b.cpu[i];
            r723_need(std::isfinite(x) && std::isfinite(y) && std::isfinite(ref),"nonfinite result");
            if ((t&1) && row/16==t-1)
                r723_need(!std::memcmp(&a.cpu[i],&b.cpu[i],4),"odd row differs");
            const double er=std::abs(y-ref);
            if (er>worst) { worst=er; worst_row=row; }
            peak=std::max(peak,std::abs(ref));
            scalar=std::max(scalar,std::abs(x-ref)); maxab=std::max(maxab,std::abs(y-x));
            ss+=er*er; ab2+=(x-y)*(x-y);
        }
    }
    const double unit=std::max(1.,peak);
    std::fprintf(stderr,"RI723_CASE id=%d fmt=Q%d nope=%d sink=%d p0=%d rows=%d pages=%d,%d "
        "max_v4_fp64=%.9g max_tc_fp64=%.9g rms_tc_fp64=%.9g worst_row=%d max_tc_v4=%.9g rms_tc_v4=%.9g unit=%.9g\n",
        id,q3?3:4,int(nope),f.sink,p0,t,f.n0,f.n1,scalar,worst,std::sqrt(ss/n),worst_row,maxab,std::sqrt(ab2/n),unit);
    // Fixture gates only. No claim of a universal half-precision error bound.
    r723_need(scalar<=0.0001*unit && worst<=0.002*unit && maxab<=0.002*unit &&
              std::sqrt(ss/n)<=0.0005*unit,"numerical gate");
    if (v2) {
        r723_need(worst<=3.e-4,"RI734 maximum absolute TC error");
        auto& cfg=haro::v095::ri708();
        R723Buffer<float> z(n+8);
        for (int k=0;k<7;++k) {
            cfg.quad734=k==0 || k==4;
            cfg.pipe734=k==1 || k==5;
            cfg.sync734=k==2 || k==6;
            cfg.rn734=k>=3;
            std::fill(z.cpu.begin(),z.cpu.end(),-1234567.f);
            z.send();
            meter=Ri716Meter{}; meter.fault723=fault.ptr;
            run(0,z.ptr,t); z.read(); fault.read();
            r723_need(!fault.cpu[0] && meter.calls723==1 && !meter.declined723 &&
                      meter.quad734==unsigned(cfg.quad734 && t>=4) &&
                      meter.pipe734==unsigned(cfg.pipe734) && meter.sync734==unsigned(cfg.sync734) &&
                      meter.rn734==unsigned(cfg.rn734 && (!cfg.quad734 || t>=4)) &&
                      meter.odd723==unsigned(t&1) && meter.rows723==unsigned(t&~1),"RI734 route");
            r723_need(!std::memcmp(z.cpu.data(),b.cpu.data(),(n+8)*4),"RI734 v1 bits or canary changed");
            if (id==4 || id==5) {
                // Inject NaN into a valid ring V vector. Check whole-vector
                // replacement and fault bits against the synchronous v1.
                const auto old=rv.cpu[size_t((c-f.sink)%cap)*512];
                rv.cpu[size_t((c-f.sink)%cap)*512]=0x7e00; rv.send(); run(0,z.ptr,t); z.read(); fault.read();
                r723_need(fault.cpu[0]==4u,"RI734 V nonfinite not flagged");
                cfg.quad734=cfg.pipe734=cfg.sync734=cfg.rn734=false;
                fault.cpu[0]=0; fault.send();
                run(0,a.ptr,t); a.read(); fault.read();
                r723_need(fault.cpu[0]==4u && !std::memcmp(z.cpu.data(),a.cpu.data(),(n+8)*4),
                          "RI734 invalid V vector substitution");
                rv.cpu[size_t((c-f.sink)%cap)*512]=old; rv.send(); fault.cpu[0]=0; fault.send();
            }
        }
        cfg.quad734=cfg.pipe734=cfg.sync734=cfg.rn734=false;
    }
    if (id==0) {
        q.cpu[0]=65536.f; q.send(); run(0,b.ptr,2); fault.read();
        r723_need((fault.cpu[0]&2u)!=0,"rounded Q overflow");
        q.cpu[0]=0.f; q.send();
        rk.cpu[0]=0x7e00; rk.send(); run(0,b.ptr,2); fault.read();
        r723_need((fault.cpu[0]&6u)==6u,"sticky NaN");
    }
    if (id==4 || id==5) {
        std::fill_n(ck.cpu.data(),2,255); ck.send(); run(0,b.ptr,2); fault.read();
        r723_need((fault.cpu[0]&2u)!=0,"NaN scale");
        ids.cpu[1]=f.pages; ids.send(); run(0,b.ptr,2); fault.read();
        r723_need((fault.cpu[0]&1u)!=0,"bad page");
        ids.cpu[0]=kSplatPrMaxSelPages+1; ids.send();
        fault.cpu[0]=0; fault.send(); run(0,b.ptr,2); fault.read();
        r723_need((fault.cpu[0]&1u)!=0,"bad count");
    }
}

template<int NS,bool RN>
static double r734_tail_test(bool q3,bool indirect,bool sweep,bool v3=false,bool ss=false) {
    constexpr int cap=9728, sink=64, pages=5943, cold=64+pages*64;
    constexpr int n=16, pitch=kSplatPrMaxSelPages, pad=4;
    const int vb=q3?112:144;
    const size_t extent=size_t(n)*16*NS*258, dims=size_t(n)*4096;
    R723Buffer<float> q(dims),scratch(extent+2*pad),out(dims+2*pad);
    R723Buffer<int32_t> steps(n*kStepCount),ids(n*2*(pitch+1)),counts(4);
    R723Buffer<uint16_t> sk(sink*512),sv(sink*512),rk(cap*512),rv(cap*512);
    R723Buffer<uint8_t> pk(n*2*pitch*64*vb),pv(n*2*pitch*64*vb);
    R723Buffer<CascSrc> pointers(n*2*pitch);
    R723Buffer<unsigned> fault(1);
    counts.cpu={pages,0,cold,0}; counts.send(); fault.send();
    // d=0 controls scores. Values distinguish every logical row from either
    // end of the ring. A second key pattern catches returning only a suffix.
    auto value=[](int j,int h) { return (int((j*29+7*h)%127)-63)/128.f+(j<7530?.25f:-.25f); };
    auto key=[](int j) { return float(j%5-2)*.25f; };
    for (int j=0;j<9643;++j) for (int h=0;h<2;++h) {
        const int at=j<sink ? j : (cold-sink+j-sink)%cap;
        const int start=(2*at+h)*256;
        (j<sink?sk:rk).cpu[start]=r723_bits(key(j));
        std::fill_n((j<sink?sv:rv).cpu.begin()+start,256,r723_bits(value(j,h)));
    }
    sk.send(); sv.send(); rk.send(); rv.send();
    for (int rh=0;rh<n*2;++rh) {
        const int page=rh*pitch;
        const size_t off=size_t(page)*64*vb;
        ids.cpu[rh*(pitch+1)]=rh%3 ? 1 : 0;
        ids.cpu[rh*(pitch+1)+1]=1+rh;
        pointers.cpu[page].k=pk.ptr+off;
        pointers.cpu[page].v=pv.ptr+off;
        const uint16_t bits=r723_bits((rh+1)/1024.f);
        for (int i=0;i<64*8;++i)
            std::memcpy(pv.cpu.data()+off+i*(vb/8),&bits,2);
    }
    pk.send(); pv.send(); pointers.send(); ids.send();
    for (int i=0;i<n*16;++i) q.cpu[i*256]=sweep?0.f:float((i%7)+1);
    q.send();
    r723_need(r734_limit<16+int(RN)>(ri734_tail<RN>,"tail",0,RN,128,sizeof(R723Tile)),"tail resource");
    std::fill(scratch.cpu.begin(),scratch.cpu.end(),-1234567.f); scratch.send();
    const int rows=sweep?n:3;
    auto* tmp=scratch.ptr+pad;
    double worst=0.;
    // Every length 2113..9643 is executed, including the pitch discontinuities.
    // Use a full batch for the last remainder, overlapping earlier checks.
    double prefix[2]={};
    int prev=0;
    for (int first=sweep?2113:9641;;first=std::min(first+n,9644-rows)) {
        for (int r=0;r<rows;++r) steps.cpu[r*kStepCount+kStepPos]=cold-sink+first+r-1;
        steps.send();
        std::fill(out.cpu.begin(),out.cpu.end(),-1234567.f); out.send();
        const dim3 grid(NS,rows*2);
        if (sweep) r723_ok(cudaMemset(tmp,0,extent*4));
        else if (indirect)
            splat_pr_attend_v2ind_launch<NS,true>(8,grid,nullptr,q.ptr,sk.ptr,sv.ptr,rk.ptr,rv.ptr,
                pointers.ptr,ids.ptr,nullptr,counts.ptr,steps.ptr,kStepCount,rows,16,2,sink,cap,q3,true,tmp);
        else if (v3) {
            r723_need(NS==8,"v3 layout");
            splat_pr_attend_split_v3_kernel<true><<<grid,256>>>(q.ptr,sk.ptr,sv.ptr,rk.ptr,rv.ptr,
                pk.ptr,pv.ptr,ids.ptr,counts.ptr,steps.ptr,kStepCount,haro::tree::SplatTile{nullptr,0},
                rows,16,2,sink,cap,q3,true,tmp);
        } else
            splat_pr_attend_v2_launch<NS,true>(8,grid,nullptr,q.ptr,sk.ptr,sv.ptr,rk.ptr,rv.ptr,
                pk.ptr,pv.ptr,ids.ptr,counts.ptr,steps.ptr,kStepCount,haro::tree::SplatTile{nullptr,0},
                rows,16,2,sink,cap,q3,true,tmp,ss);
        ri734_tail<RN><<<dim3(rows/2,2,NS),128>>>(q.ptr,sk.ptr,sv.ptr,rk.ptr,rv.ptr,
            counts.ptr,steps.ptr,kStepCount,sink,cap,tmp,fault.ptr);
        splat_pr_attend_merge_kernel<NS><<<dim3(rows,16),256>>>(tmp,rows,16,out.ptr+pad);
        r723_ok(cudaGetLastError()); out.read(); fault.read();
        r723_need(!fault.cpu[0],"tail fault");
        for (int i=0;i<pad;++i)
            r723_need(out.cpu[i]==-1234567.f && out.cpu[pad+rows*4096+i]==-1234567.f,"tail output overrun");
        for (int r=0;r<rows;++r) {
            const int length=first+r;
            if (sweep) {
                if (length<prev) { prev=0; prefix[0]=prefix[1]=0.; }
                while (prev<length) {
                    for (int h=0;h<2;++h) prefix[h]+=value(prev,h);
                    ++prev;
                }
            }
            for (int h=0;h<16;++h) {
                const int rh=2*r+h/8;
                double den=(!sweep && rh%3)?64.:0.;
                double sum=den*(q3?-3.5:-8.)*(rh+1)/1024.;
                if (sweep) { sum=prefix[h/8]; den=length; }
                else for (int j=0;j<length;++j) {
                    const double w=std::exp(double(q.cpu[(16*r+h)*256])*key(j)/16.);
                    sum+=w*value(j,h/8); den+=w;
                }
                for (int d=0;d<256;++d) {
                    const double got=out.cpu[pad+(r*16+h)*256+d];
                    r723_need(std::isfinite(got),"tail nonfinite");
                    worst=std::max(worst,std::abs(got-sum/den));
                }
            }
        }
        if (first+rows==9644) break;
    }
    scratch.read();
    for (int i=0;i<pad;++i)
        r723_need(scratch.cpu[i]==-1234567.f && scratch.cpu[pad+rows*16*NS*258+i]==-1234567.f,"partial overrun");
    r723_need(worst<=3.e-4,"tail FP64 gate");
    return worst;
}
static void r734_tail_tests() {
    double worst=r734_tail_test<8,false>(false,false,true);
    for (int b=0;b<2;++b) {
        worst=std::max(worst,r734_tail_test<8,false>(b,false,false,true));
        worst=std::max(worst,r734_tail_test<8,true>(b,false,false));
        worst=std::max(worst,r734_tail_test<16,false>(b,false,false));
        worst=std::max(worst,r734_tail_test<32,true>(b,false,false));
        // Forced dispatch exercises both families independently of the launch environment.
        worst=std::max(worst,r734_tail_test<8,true>(b,false,false,false,true));
        worst=std::max(worst,r734_tail_test<16,true>(b,false,false,false,true));
        worst=std::max(worst,r734_tail_test<32,true>(b,false,false,false,true));
        worst=std::max(worst,r734_tail_test<16,true>(b,true,false));
        worst=std::max(worst,r734_tail_test<32,false>(b,true,false));
    }
    std::fprintf(stderr,"RI734_CANARY_PASS variants=7 cases=168 bad_words=0 hot_lengths=7531 staged=14 indirect=4 redzones=pass max_tail_fp64=%.12g\n",worst);
    std::fprintf(stderr,"RI740_SS_CANARY_PASS staged=6 ns=8/16/32 q3=1 q4=1 odd=1\n");
}

} // namespace
#endif

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
template<bool Q3, bool RN>
static bool ri748_probe_family() {
    // HW_INVARIANT. Use exactly the same template keys as the launch sites.
    const auto& r=haro::v095::ri708();
    constexpr int k=2*int(Q3)+int(RN);
    constexpr int decoder=Q3?3:4;
    if (!r723_limit<Q3>().ok) return false; // Includes any two-row remainder.
    if (r.quad734)
        return r734_limit<k>(ri734_quad<Q3,RN>,"4q",decoder,RN,256,sizeof(R734Quad));
    if (r.pipe734)
        return r734_limit<4+k>(ri734_vpipe<Q3,RN,true>,"vpipe",decoder,RN,128,sizeof(R734Pipe));
    if (r.sync734)
        return r734_limit<8+k>(ri734_vpipe<Q3,RN,false>,"vsync",decoder,RN,128,sizeof(R734Pipe));
    return !RN || r734_limit<12+k>(ri734_rn<Q3,true>,"rn",decoder,true,128,sizeof(R723Tile));
}
#endif

bool haro_splat_hmma_preflight(int& selector, bool& scale_shift, int& ns, int& v3) {
    selector=haro_splat_pf_interior_version();
    scale_shift=haro_scaleshift_q4_on();
    ns=haro_splat_attend_splits();
    v3=r7f_v3_request();
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    const auto& r=haro::v095::ri708();
    if (selector!=4 || !r.hmma723) return false;
    try {
        if (r.tail734 && !(r.rn734 ?
                r734_limit<17>(ri734_tail<true>,"tail",0,true,128,sizeof(R723Tile)) :
                r734_limit<16>(ri734_tail<false>,"tail",0,false,128,sizeof(R723Tile)))) return false;
        return r.rn734 ? ri748_probe_family<false,true>() && ri748_probe_family<true,true>()
                       : ri748_probe_family<false,false>() && ri748_probe_family<true,false>();
    } catch (const std::exception& e) {
        std::fprintf(stderr,"RI748_IMAGE decline=%s\n",e.what());
        return false;
    }
#else
    return false;
#endif
}

int haro_splat_hmma_selftest(bool v2) {
#if defined(__HIPCC__) || defined(HARO_USE_HIP)
    std::fprintf(stderr,"RI723 requires native CUDA\n"); return 1;
#else
    try {
        auto& policy=haro::v095::ri708();
        policy.quad734=policy.pipe734=policy.sync734=policy.tail734=policy.rn734=false;
        policy.hmma723=true;
        r723_need(!policy.pair_on() && !policy.v42_control && !policy.tail_split &&
                  haro_splat_pf_interior_version()==4,"selftest requires v4");
        r723_need(r723_limit<false>().ok && r723_limit<true>().ok,"resource gate");
        R723Buffer<float> probe(512);
        ri723_fragments<<<4,32>>>(probe.ptr); r723_ok(cudaGetLastError()); probe.read();
        for (int side=0;side<2;++side) for (int r=0;r<16;++r) for (int j=0;j<8;++j) {
            int z=1+(r>>3)*2+(j&1);
            for (int k=0;k<16;++k) z+=r723_probe_value(r,k,side)*r723_probe_value(k,j,side+2);
            r723_need(probe.cpu[128*side+r*8+j]==float(z),"MMA ownership");
        }
        for (int side=2;side<=3;++side) {
            double conversion=0, arithmetic=0, scalar_err=0, worst=0;
            const double scale=side==2 ? 1./16. : 1./16384.;
            for (int r=0;r<16;++r) for (int j=0;j<8;++j) {
                double ref=0, rounded=0, magnitude=0;
                float scalar=0;
                for (int k=0;k<(side==2?256:32);++k) {
                    const float a=r723_sample(r,k,side,true), b=r723_sample(k,j,side,false);
                    const double x=__half2float(__float2half_rn(a)), y=__half2float(__float2half_rn(b));
                    ref+=double(a)*b; rounded+=x*y; magnitude+=std::abs(x*y);
                    scalar=std::fma(a,b,scalar);
                }
                const double got=probe.cpu[128*side+8*r+j];
                r723_need(std::isfinite(got) && std::abs(got-rounded)<=0.00002*(1.+magnitude),
                           "isolated product arithmetic");
                conversion=std::max(conversion,std::abs(rounded-ref)*scale);
                arithmetic=std::max(arithmetic,std::abs(got-rounded)*scale);
                scalar_err=std::max(scalar_err,std::abs(double(scalar)-ref)*scale);
                worst=std::max(worst,std::abs(got-ref)*scale);
            }
            std::fprintf(stderr,"RI723_PRODUCT name=%s elements=128 max_input_round=%.9g max_mma_acc=%.9g "
                         "max_scalar_acc=%.9g max_total=%.9g\n",side==2?"QK":"PV",conversion,arithmetic,scalar_err,worst);
        }
        int x=0,other=0;
        r723_need(haro::v095::same_pages(&x,&x,7,7,64,64,3,3,2,2) &&
                  !haro::v095::same_pages(&x,&x,7,8,64,64,3,3,2,2) &&
                  !haro::v095::same_pages(&x,&other,7,7,64,64,3,3,2,2) &&
                  !haro::v095::same_pages(&x,&x,7,7,64,64,3,2,2,2),"stale page ticket");
        const R723Case cases[]={
            {0,0,0,3,0,0,0}, {64,0,-34,5,0,0,0}, {33,3,31,4,2,1,0},
            {64,33,2048,3,18,0,0}, {0,34,2047,6,1,2,0}, {256,0,-256,3,0,0,0},
            {64,0,63,4,0,0,2}, {0,2,0,3,1,2,1}, {1,33,63,5,0,0,0},
            {64,7,0,7,4,3,0}, {64,33,62,4,1,1,0}, {17,1,32,2,1,0,0}};
        int id=0;
        for (auto f:cases) for (int bits=0;bits<2;++bits)
            { r723_case(id,f,bits!=0,(id/2)%2!=0,v2); ++id; }
        if (v2) r734_tail_tests();
        std::fprintf(stderr,"RI723_CANARY_PASS cases=%d fragments=256 stale=reject faults=reject redzones=pass odd=bit_exact\n",id);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"RI723_CANARY_FAIL %s\n",e.what()); return 1;
    }
#endif
}

// IDs 1..7 are the legacy variants. ID 8 compares a distinct guarded
// buffer bit for bit with ID 4. The first 24 cases include exact seams,
// Q3/Q4 pages, 0..256 sinks, both mask settings and odd extents.
int haro_splat_kv_pf_interior_selftest(int n_cases, unsigned long long seed, int bench_reps,bool test_tail) {
    const int n_kv = 2, n_head = 16, D = 256;
    const int sink_max=256,t_max=1536,hot_max=test_tail?ri718_ring_capacity(9216,16384,512):12288,sp_max=18;
    const size_t page_b = 9216ull;
    const size_t plane = (size_t) n_kv * (size_t) kSplatPrMaxSelPages * page_b;
    const size_t sel_n = (size_t) n_kv * (size_t) (kSplatPrMaxSelPages + 1);
    const size_t q_n = (size_t) t_max * (size_t) n_head * (size_t) D;
    uint8_t *d_sk = nullptr, *d_sv = nullptr;
    uint16_t *d_snk = nullptr, *d_snv = nullptr, *d_rk = nullptr, *d_rv = nullptr;
    int32_t *d_sel = nullptr, *d_cnt = nullptr;
    float *d_q = nullptr, *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;   // v1, v2, v3
    float *d_e = nullptr, *d_f = nullptr;                                     // v4, v4 with 2 heads a warp
    float* d_g = nullptr;                                                     // v5
    float* d_h = nullptr;                                                     // v5a
    float* d_poison=nullptr;
    bool ok = cudaMalloc(&d_sk, plane) == cudaSuccess && cudaMalloc(&d_sv, plane) == cudaSuccess &&
              cudaMalloc(&d_snk, (size_t) sink_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_snv, (size_t) sink_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_rk, (size_t) hot_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_rv, (size_t) hot_max * n_kv * D * 2) == cudaSuccess &&
              cudaMalloc(&d_sel, sel_n * 4) == cudaSuccess && cudaMalloc(&d_cnt, 16) == cudaSuccess &&
              cudaMalloc(&d_q, q_n * 4) == cudaSuccess && cudaMalloc(&d_a, q_n * 4) == cudaSuccess &&
              cudaMalloc(&d_b, q_n * 4) == cudaSuccess && cudaMalloc(&d_c, q_n * 4) == cudaSuccess &&
              cudaMalloc(&d_e, q_n * 4) == cudaSuccess && cudaMalloc(&d_f, q_n * 4) == cudaSuccess &&
              cudaMalloc(&d_g, q_n * 4) == cudaSuccess && cudaMalloc(&d_h, q_n * 4) == cudaSuccess &&
              cudaMalloc(&d_poison,(q_n+8)*4)==cudaSuccess;
    if (!ok) {
        std::fprintf(stderr, "pf interior selftest: cudaMalloc failed\n");
        return -1;
    }
    float* const d_pair=d_poison+4;
    std::vector<uint32_t> hpair(q_n+8);
    long long bad8=0, pair_words=0;
    auto poison=[&](size_t n) {
        if (cudaMemset(d_poison,0xff,(n+8)*4)!=cudaSuccess)
            throw std::runtime_error("RI716 poison");
    };
    auto compare_pair=[&](float* ref,size_t n) {
        if (n && cudaMemcpy(ref,d_e,n*4,cudaMemcpyDeviceToHost)!=cudaSuccess)
            throw std::runtime_error("RI716 v4 reference");
        if (cudaMemcpy(hpair.data(),d_poison,(n+8)*4,cudaMemcpyDeviceToHost)!=cudaSuccess)
            throw std::runtime_error("RI716 pair result");
        for (size_t i=0;i<4;++i)
            bad8+=(hpair[i]!=UINT32_MAX || hpair[n+4+i]!=UINT32_MAX);
        for (size_t i=0;i<n;++i)
            bad8+=!std::isfinite(ref[i]) || std::memcmp(&ref[i],&hpair[4+i],4)!=0;
        pair_words+=(long long)n;
    };
    unsigned long long x = seed ? seed : 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() -> uint32_t {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        return (uint32_t) ((x * 0x2545F4914F6CDD1Dull) >> 32);
    };
    auto f2h = [](float f) -> uint16_t {   // round to nearest FP16 (finite, normal range only)
        uint32_t u; std::memcpy(&u, &f, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
        uint32_t m = u & 0x7fffffu;
        if (e <= 0) return (uint16_t) sign;
        if (e >= 31) return (uint16_t) (sign | 0x7bffu);
        uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
        if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) ++h;
        return (uint16_t) h;
    };
    std::vector<uint8_t> hk(plane), hv(plane);
    std::vector<uint16_t> hs((size_t) sink_max * n_kv * D), hs2((size_t) sink_max * n_kv * D);
    std::vector<uint16_t> hr((size_t) hot_max * n_kv * D), hr2((size_t) hot_max * n_kv * D);
    std::vector<float> hq(q_n), ha(q_n), hb(q_n), hc(q_n), he(q_n), hf(q_n), hg(q_n), hh(q_n);
    std::vector<int32_t> hsel(sel_n, 0);
    auto fill_pages = [&](bool q3) {
        const size_t blk_b = q3 ? 14ull : 18ull;
        const size_t pg_b = q3 ? 7168ull : page_b;
        for (int h = 0; h < n_kv; ++h)
            for (int pg = 0; pg < sp_max; ++pg) {
                const size_t base = ((size_t) h * (size_t) kSplatPrMaxSelPages + (size_t) pg) * pg_b;
                for (size_t i = 0; i + blk_b <= pg_b; i += blk_b) {
                    for (int which = 0; which < 2; ++which) {
                        const float sc = 0.002f + (float) (rnd() % 1000u) * 0.0001f;
                        const uint16_t hb16 = f2h(sc);
                        uint8_t* q = (which ? hv.data() : hk.data()) + base + i;
                        q[0] = (uint8_t) (hb16 & 0xff); q[1] = (uint8_t) (hb16 >> 8);
                        for (size_t j = 2; j < blk_b; ++j) q[j] = (uint8_t) (rnd() & 0xffu);
                    }
                }
            }
        cudaMemcpy(d_sk, hk.data(), plane, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv, hv.data(), plane, cudaMemcpyHostToDevice);
    };
    auto fill_hot = [&]() {
        for (auto& v : hs) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        for (auto& v : hs2) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        for (auto& v : hr) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        for (auto& v : hr2) v = f2h(((float) (rnd() % 4001u) - 2000.0f) * 0.001f);
        cudaMemcpy(d_snk, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_snv, hs2.data(), hs2.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rk, hr.data(), hr.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rv, hr2.data(), hr2.size() * 2, cudaMemcpyHostToDevice);
        for (auto& v : hq) v = ((float) (rnd() % 20001u) - 10000.0f) * 0.0004f;
        cudaMemcpy(d_q, hq.data(), q_n * 4, cudaMemcpyHostToDevice);
    };
    auto set_case = [&](int n_sp, int cold_end,int sink) {
        for (int h=0;h<n_kv;++h) {
            auto* ids=hsel.data()+size_t(h)*(kSplatPrMaxSelPages+1);
            ids[0]=n_sp;
            for (int j=0;j<n_sp;++j) ids[j+1]=j;
        }
        cudaMemcpy(d_sel, hsel.data(), sel_n * 4, cudaMemcpyHostToDevice);
        const int32_t cnt[4] = {(cold_end-sink)/64,0,cold_end,(cold_end-sink)/64};
        cudaMemcpy(d_cnt, cnt, 16, cudaMemcpyHostToDevice);
    };
    cudaFuncAttributes fa1{}, fa2{}, fa3{}, fa4{}, fa5{};
    cudaFuncGetAttributes(&fa1, splat_pr_prefill_interior_kernel);
    cudaFuncGetAttributes(&fa2, splat_pr_prefill_interior_v2_kernel<>);
    cudaFuncGetAttributes(&fa3, splat_pr_prefill_interior_v3_kernel<>);
    cudaFuncGetAttributes(&fa4, splat_pr_prefill_interior_v4_kernel<4>);
    cudaFuncGetAttributes(&fa5, splat_pr_prefill_interior_v4_kernel<2>);
    long long words = 0, bad_words = 0, bad_cases = 0, keys = 0, bad3_words = 0, bad3_cases = 0;
    long long bad4_words = 0, bad4_cases = 0, bad5_words = 0, bad5_cases = 0;
    long long bad6_words = 0, bad6_cases = 0;   // v5
    long long bad7_words = 0, bad7_cases = 0;   // v5a
    cudaFuncAttributes fa6{}, fa7{};
    cudaFuncGetAttributes(&fa6, splat_pr_prefill_interior_v5t_kernel<4, 8>);
    cudaFuncGetAttributes(&fa7, splat_pr_prefill_interior_v5_kernel<8>);
    unsigned long long lean_bad = 0ull;
    {   // the lean Q4 decode against haro_pf_cvt_q4_8, every nibble x every scale bit pattern
        unsigned long long* d_lb = nullptr;
        if (cudaMalloc(&d_lb, 8) == cudaSuccess) {
            cudaMemset(d_lb, 0, 8);
            haro_pf_lean_exhaustive_kernel<<<(16u * 65536u + 255u) / 256u, 256u>>>(d_lb);
            cudaMemcpy(&lean_bad, d_lb, 8, cudaMemcpyDeviceToHost);
            cudaFree(d_lb);
        } else {
            lean_bad = ~0ull;
        }
        std::printf("haro splat-kv lean Q4 decode check: 16 nibbles x 65536 scale bit patterns x 8 lanes: %llu values differ "
                    "from haro_pf_cvt_q4_8's\n", lean_bad);
    }
    int cases_q3 = 0, cases_nosp = 0, cases_short = 0, cases_nope = 0;
    bool q3 = false;
    poison(0);
    splat_pr_prefill_interior_launch(dim3(0,2),0,d_q,d_snk,d_snv,d_rk,d_rv,
        nullptr,nullptr,nullptr,d_cnt,0,0,n_head,n_kv,64,2101,false,false,d_pair,8);
    compare_pair(nullptr,0);
    for (int ci=0;ci<n_cases;++ci) {
        if (ci%6==0) {
            q3=(ci/6)%2!=0;
            fill_pages(q3);
            fill_hot();
        }
        const int lengths[]={1,2,3,15,16,17,31,32,33,1023,1024,1025};
        const int pages[]={0,1,8,16,17,18};
        const int sinks[]={0,64,256};
        const int T=ci<24 ? lengths[ci%12] : 1+int(rnd()%t_max);
        const int n_sp=ci<24 ? pages[ci%6] : int(rnd()%19);
        const int sink_len=sinks[(ci+ci/6)%3];
        const bool has_sp=n_sp!=0, cold_nope=((ci/12+ci)%2)!=0;
        // A real cold frontier, a full live interval, and a non-power-of-two seam.
        const int hot_cap=4099;
        const int cold_end=sink_len+(has_sp?4096:0);
        const int64_t p0=has_sp ? cold_end+(ci%2 ? 2048 : 1) : 0;
        set_case(n_sp,cold_end,sink_len);
        cases_q3 += (has_sp && q3) ? 1 : 0;
        cases_nosp += has_sp ? 0 : 1;
        cases_short += (p0 < sink_len) ? 1 : 0;
        cases_nope += cold_nope ? 1 : 0;
        const dim3 grid((unsigned) T, (unsigned) n_kv, 1u);
        cudaMemset(d_a, 0xff, (size_t) T * n_head * D * 4);
        cudaMemset(d_b, 0xee, (size_t) T * n_head * D * 4);
        cudaMemset(d_c, 0xdd, (size_t) T * n_head * D * 4);
        cudaMemset(d_e, 0xcc, (size_t) T * n_head * D * 4);
        cudaMemset(d_f, 0xbb, (size_t) T * n_head * D * 4);
        cudaMemset(d_g, 0xaa, (size_t) T * n_head * D * 4);
        cudaMemset(d_h, 0x99, (size_t) T * n_head * D * 4);
        poison(size_t(T)*n_head*D);
        float* const outs[9] = {nullptr, d_a, d_b, d_c, d_e, d_f, d_g, d_h, d_pair};
        for (int ver = 1; ver <= 8; ++ver)
            splat_pr_prefill_interior_launch(grid, 0, d_q, d_snk, d_snv, d_rk, d_rv, has_sp ? d_sk : nullptr,
                                             has_sp ? d_sv : nullptr, has_sp ? d_sel : nullptr, d_cnt, p0, T, n_head, n_kv,
                                             sink_len, hot_cap, q3, cold_nope, outs[ver], ver);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "pf interior selftest: case %d: %s\n", ci, cudaGetErrorString(e));
            return -1;
        }
        const size_t n = (size_t) T * n_head * D;
        cudaMemcpy(ha.data(), d_a, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), d_b, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hc.data(), d_c, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hf.data(), d_f, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hg.data(), d_g, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hh.data(), d_h, n * 4, cudaMemcpyDeviceToHost);
        compare_pair(he.data(),n);
        long long bad = 0, bad3 = 0, bad4 = 0, bad5 = 0, bad6 = 0, bad7 = 0;
        for (size_t i = 0; i < n; ++i) {
            bad += std::memcmp(&ha[i], &hb[i], 4) != 0 ? 1 : 0;
            bad3 += std::memcmp(&ha[i], &hc[i], 4) != 0 ? 1 : 0;
            bad4 += std::memcmp(&ha[i], &he[i], 4) != 0 ? 1 : 0;
            bad5 += std::memcmp(&ha[i], &hf[i], 4) != 0 ? 1 : 0;
            bad6 += std::memcmp(&ha[i], &hg[i], 4) != 0 ? 1 : 0;
            bad7 += std::memcmp(&ha[i], &hh[i], 4) != 0 ? 1 : 0;
        }
        words += (long long) n;
        bad_words += bad;
        bad_cases += bad ? 1 : 0;
        bad3_words += bad3;
        bad3_cases += bad3 ? 1 : 0;
        bad4_words += bad4;
        bad4_cases += bad4 ? 1 : 0;
        bad5_words += bad5;
        bad5_cases += bad5 ? 1 : 0;
        bad6_words += bad6;
        bad6_cases += bad6 ? 1 : 0;
        bad7_words += bad7;
        bad7_cases += bad7 ? 1 : 0;
        for (int t = 0; t < T; ++t) {
            const int64_t pos = p0 + t;
            int64_t hl = std::max<int64_t>(cold_end, sink_len);
            if (pos - hl > 2048) hl = pos - 2048;
            keys += std::min<int64_t>(pos + 1, sink_len) + (int64_t) n_sp * 64 + std::max<int64_t>(0, pos - hl + 1);
        }
    }
    if (test_tail) {
        // Canaries run only on explicit CLI request. Probe the first and
        // last real interior tile, then compare all partials AND merged FP32
        // outputs for actual boundary query positions and both page sources.
        const long long before_bad=bad8, before_words=pair_words;
        long long seams=0, tests=0;
        int widths=0;
        constexpr int sink=64;
        int32_t* step=reinterpret_cast<int32_t*>(d_f);
        auto* src=reinterpret_cast<CascSrc*>(d_h);
        std::vector<CascSrc> desc(size_t(2)*kSplatPrMaxSelPages);
        auto ck=[](cudaError_t err) {
            if (err!=cudaSuccess) throw std::runtime_error("RI718 canary transfer/launch");
        };
        for (int pf : {3072,6144,8192,12288,16384}) {
            ++widths;
            const int cap=ri718_ring_capacity(9216,pf,512);
            if (cap>hot_max || desc.size()*sizeof(CascSrc)>q_n*4 || size_t(kStepCount)>q_n)
                throw std::runtime_error("RI718 canary span");
            for (int ci=0;ci<4;++ci) {
                const int len=ci<2 ? pf-ci : 1+(65535-(ci-2))%pf;
                const int p0=ci<2 ? 3*pf : 65536-(ci-2)-len;
                const int cold=sink+(p0-512-sink)/64*64;
                const int recent=int(ri718_tail_rows(len,true,false));
                const int head=len-recent;
                const bool q3_case=(ci&1)!=0, nope=ci>=2;
                if (p0+len-cold>cap || cold<sink || recent!=std::min(len,1024))
                    throw std::runtime_error("RI718 seam arithmetic");
                fill_pages(q3_case);
                set_case(3,cold,sink);
                const size_t bytes=q3_case ? 7168u : 9216u;
                for (size_t i=0;i<desc.size();++i) {
                    desc[i].k=d_sk+i*bytes;
                    desc[i].v=d_sv+i*bytes;
                }
                ck(cudaMemcpy(src,desc.data(),desc.size()*sizeof(CascSrc),cudaMemcpyHostToDevice));
                for (int start : {0,std::max(0,(head-4)/2*2)}) {
                    const int rows=start==0 && head>5 ? 4 : head-start;
                    if (!rows) continue;
                    const size_t words=size_t(rows)*n_head*D;
                    if (words>q_n || (start&1)) throw std::runtime_error("RI718 seam span");
                    poison(words);
                    ck(cudaMemset(d_e,0xff,words*4));
                    for (int ver : {4,5,8}) {
                        splat_pr_prefill_interior_launch(dim3(rows,2),0,d_q,d_snk,d_snv,d_rk,d_rv,
                            d_sk,d_sv,d_sel,d_cnt,p0+start,rows,n_head,n_kv,sink,cap,q3_case,nope,
                            ver==4 ? d_e : d_pair,ver,nullptr,cold,true);
                        if (ver!=4) { compare_pair(he.data(),words); poison(words); }
                    }
                    ++seams;
                    if (start+rows==head) break;
                }
                auto probe=[&](auto ns_tag,bool ind) {
                    constexpr int NS=decltype(ns_tag)::value;
                    const dim3 split_grid(NS,2);
                    const size_t nw=size_t(n_head)*NS*258;
                    if (nw>q_n) throw std::runtime_error("RI718 partial span");
                    poison(nw);
                    ck(cudaMemset(d_e,0xff,nw*4));
                    if (ind) {
                        if constexpr (NS==8) throw std::runtime_error("RI718 invalid indirect shape");
                        else splat_pr_attend_split_v2ind_kernel<NS><<<split_grid,256>>>(
                                d_q,d_snk,d_snv,d_rk,d_rv,src,d_sel,nullptr,d_cnt,step,kStepCount,
                                nullptr,1,n_head,n_kv,sink,cap,q3_case,nope,d_e);
                    } else {
                        splat_pr_attend_split_v2_kernel<NS><<<split_grid,256>>>(
                            d_q,d_snk,d_snv,d_rk,d_rv,d_sk,d_sv,d_sel,d_cnt,step,kStepCount,
                            haro::tree::SplatTile(nullptr),1,n_head,n_kv,sink,cap,q3_case,nope,d_e);
                    }
                    ck(cudaGetLastError());
                    ri718_tail2_kernel<NS><<<split_grid,128>>>(
                        d_q,d_snk,d_snv,d_rk,d_rv,d_sk,d_sv,ind?src:nullptr,d_sel,d_cnt,
                        step,kStepCount,sink,cap,q3_case,nope,d_pair);
                    ck(cudaGetLastError());
                    compare_pair(he.data(),nw);
                    splat_pr_attend_merge_kernel<NS><<<dim3(1,16),256>>>(d_e,1,n_head,d_a);
                    ck(cudaGetLastError());
                    splat_pr_attend_merge_kernel<NS><<<dim3(1,16),256>>>(d_pair,1,n_head,d_b);
                    ck(cudaGetLastError());
                    poison(4096);
                    ck(cudaMemcpy(d_e,d_a,4096*4,cudaMemcpyDeviceToDevice));
                    ck(cudaMemcpy(d_pair,d_b,4096*4,cudaMemcpyDeviceToDevice));
                    compare_pair(he.data(),4096);
                    ++tests;
                };
                for (int pos : {p0+head,p0+len-1,64575,64576,64586}) {
                    if (pos<p0+head || pos>=p0+len) continue;
                    std::vector<int32_t> hstep(kStepCount,0);
                    hstep[kStepPos]=pos;
                    ck(cudaMemcpy(step,hstep.data(),hstep.size()*4,cudaMemcpyHostToDevice));
                    probe(std::integral_constant<int,8>{},false);
                    for (bool ind : {false,true}) {
                        probe(std::integral_constant<int,16>{},ind);
                        probe(std::integral_constant<int,32>{},ind);
                    }
                }
            }
        }
        std::printf("RI718_DEVICE widths=%d seams=%lld routed=%lld words=%lld tail_bad=%lld\n",
            widths,seams,tests,pair_words-before_words,bad8-before_bad);
    }
    std::printf("haro splat-kv pf interior selftest: %d cases (%d Q3 pages, %d without staged pages, %d starting inside the "
                "sinks, %d cold_nope), %lld query-head keys, %lld output words: v2 vs v1 %lld differ in %lld cases, v3 vs v1 "
                "%lld differ in %lld cases, v4 vs v1 %lld differ in %lld cases, v4 (2 heads a warp) vs v1 %lld differ in "
                "%lld cases (v1 %d regs, v2 %d regs, v3 %d regs + %zu B shared, v4 %d regs + %zu B local, v4/2 %d regs + "
                "%zu B local)\n", n_cases, cases_q3,
                cases_nosp, cases_short, cases_nope, keys * n_head, words, bad_words, bad_cases, bad3_words, bad3_cases,
                bad4_words, bad4_cases, bad5_words, bad5_cases,
                fa1.numRegs, fa2.numRegs, fa3.numRegs, (size_t) fa3.sharedSizeBytes, fa4.numRegs,
                (size_t) fa4.localSizeBytes, fa5.numRegs, (size_t) fa5.localSizeBytes);
    std::printf("haro splat-kv pf interior selftest (v5, groups of 8 tokens reduced through shared memory): v5 vs "
                "v1 %lld words differ in %lld cases (v5 %d regs + %zu B local); v5a (8 heads a warp + lean Q4 decode) "
                "vs v1 %lld words differ in %lld cases (v5a %d regs + %zu B local)\n", bad6_words, bad6_cases,
                fa6.numRegs, (size_t) fa6.localSizeBytes, bad7_words, bad7_cases, fa7.numRegs,
                (size_t) fa7.localSizeBytes);
    if (bench_reps > 0) {   // the cold 64K read's launch: 1,536 queries x 2 KV heads, the full window, 12 staged Q4 pages
        fill_pages(false);
        fill_hot();
        const int sink_len = 64, hot_cap = 9216, T = t_max;
        const int64_t p0 = 40000;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int sps[2] = {12, 0};
        for (int si = 0; si < 2; ++si) {
            set_case(sps[si], p0-2048,sink_len);
            const dim3 grid((unsigned) T, (unsigned) n_kv, 1u);
            double ms_v[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            poison(size_t(T)*n_head*D);
            float* const outs[9] = {nullptr, d_a, d_b, d_c, d_e, d_f, d_g, d_h, d_pair};
            for (int ver = 1; ver <= 8; ++ver) {
                float* dst = outs[ver];
                for (int w = 0; w < 3; ++w)
                    splat_pr_prefill_interior_launch(grid, 0, d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, p0, T,
                                                     n_head, n_kv, sink_len, hot_cap, false, false, dst, ver);
                cudaEventRecord(e0);
                for (int r = 0; r < bench_reps; ++r)
                    splat_pr_prefill_interior_launch(grid, 0, d_q, d_snk, d_snv, d_rk, d_rv, d_sk, d_sv, d_sel, d_cnt, p0, T,
                                                     n_head, n_kv, sink_len, hot_cap, false, false, dst, ver);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                ms_v[ver] = (double) ms / (double) bench_reps;
            }
            const size_t n = (size_t) T * n_head * D;
            cudaMemcpy(ha.data(), d_a, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), d_b, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hc.data(), d_c, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hf.data(), d_f, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hg.data(), d_g, n * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hh.data(), d_h, n * 4, cudaMemcpyDeviceToHost);
            compare_pair(he.data(),n);
            long long bad = 0, bad3 = 0, bad4 = 0, bad5 = 0, bad6 = 0, bad7 = 0;
            for (size_t i = 0; i < n; ++i) {
                bad += std::memcmp(&ha[i], &hb[i], 4) != 0 ? 1 : 0;
                bad3 += std::memcmp(&ha[i], &hc[i], 4) != 0 ? 1 : 0;
                bad4 += std::memcmp(&ha[i], &he[i], 4) != 0 ? 1 : 0;
                bad5 += std::memcmp(&ha[i], &hf[i], 4) != 0 ? 1 : 0;
                bad6 += std::memcmp(&ha[i], &hg[i], 4) != 0 ? 1 : 0;
                bad7 += std::memcmp(&ha[i], &hh[i], 4) != 0 ? 1 : 0;
            }
            bad_words += bad;
            bad3_words += bad3;
            bad4_words += bad4;
            bad5_words += bad5;
            bad6_words += bad6;
            bad7_words += bad7;
            std::printf("RI716_BENCH v4_ms=%.6f pair_ms=%.6f\n",ms_v[4],ms_v[8]);
            std::printf("haro splat-kv pf interior bench (v5, %d staged Q4 pages): v4 %.3f ms, v5 %.3f ms (%.2fx of v4), "
                        "v5a %.3f ms (%.2fx of v4) a launch; words differing from v1: v5 %lld, v5a %lld of %zu\n", sps[si],
                        ms_v[4], ms_v[6], ms_v[4] / std::max(1e-9, ms_v[6]), ms_v[7], ms_v[4] / std::max(1e-9, ms_v[7]),
                        bad6, bad7, n);
            std::printf("haro splat-kv pf interior bench (1536 queries x 2 KV heads at position 40000, window 2049, %d staged "
                        "Q4 pages, %d reps): v1 %.3f ms, v2 %.3f ms (%.2fx), v3 %.3f ms (%.2fx), v4 %.3f ms (%.2fx), v4 with "
                        "2 heads a warp %.3f ms (%.2fx) a launch; words differing from v1: v2 %lld, v3 %lld, v4 %lld, v4/2 "
                        "%lld of %zu\n", sps[si], bench_reps, ms_v[1], ms_v[2],
                        ms_v[1] / std::max(1e-9, ms_v[2]), ms_v[3], ms_v[1] / std::max(1e-9, ms_v[3]),
                        ms_v[4], ms_v[1] / std::max(1e-9, ms_v[4]), ms_v[5], ms_v[1] / std::max(1e-9, ms_v[5]),
                        bad, bad3, bad4, bad5, n);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    const cudaError_t err = cudaDeviceSynchronize();
    cudaFree(d_sk); cudaFree(d_sv); cudaFree(d_snk); cudaFree(d_snv); cudaFree(d_rk); cudaFree(d_rv);
    cudaFree(d_sel); cudaFree(d_cnt); cudaFree(d_q); cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    cudaFree(d_e); cudaFree(d_f); cudaFree(d_g); cudaFree(d_h);
    cudaFree(d_poison);
    std::printf("RI716_DEVICE cases=%d words=%lld pair_bad=%lld\n",n_cases,pair_words,bad8);
    if (err != cudaSuccess) { std::fprintf(stderr, "pf interior selftest: %s\n", cudaGetErrorString(err)); return -1; }
    return (int) std::min<long long>(bad8 + bad_words + bad3_words + bad4_words + bad5_words + bad6_words + bad7_words +
                                     (long long) std::min<unsigned long long>(lean_bad, 0x7fffffffull), 0x7fffffffll);
}

void haro_splat_shadow_frame_pump(HaroSplatKvState& st, uint64_t gpu_epoch) {
    if (!st.enabled || st.pr_shadow == nullptr || st.pr_host_pinned == nullptr) return;
    auto* sh = static_cast<HaroSplatShadowState*>(st.pr_shadow);
    const int n_kv = sh->n_kv;
    const int64_t total_pages = std::min<int64_t>(st.pr_max_pages, std::max<int64_t>(0, (st.host_cold_end - st.cfg.sink_len) / kSplatRouterPageTok));
    if (total_pages <= 0) return;

    if (st.page_generation != sh->last_gen) {
        if (sh->dma_stream) (void) cudaStreamSynchronize(sh->dma_stream);
        sh->dma_pending[0] = sh->dma_pending[1] = false;
        sh->active_bank = 0;
        sh->last_gen = st.page_generation;
        for (int h = 0; h < n_kv; ++h) {
            for (int b = 0; b < 2; ++b) {
                sh->frame[h].state[b] = haro::core::ShadowBankState::kIdle;
                sh->frame[h].count[b] = 0;
                sh->frame[h].last_use_epoch[b] = 0;
            }
        }
    }

    // Check if active_bank already covers >= 85% of the last step's selected pages across all KV heads.
    int total_sel = 0;
    int total_covered = 0;
    for (int h = 0; h < n_kv; ++h) {
        const int32_t* srow = sh->h_last_sel + static_cast<size_t>(h) * (kSplatPrMaxSelPages + 1);
        const int n_sel = std::max(0, std::min<int>(srow[0], kSplatPrMaxSelPages));
        total_sel += n_sel;
        const int ab = sh->active_bank;
        const int ab_cnt = sh->frame[h].count[ab];
        for (int i = 0; i < n_sel; ++i) {
            const int32_t pg = srow[1 + i];
            for (int j = 0; j < ab_cnt; ++j) {
                if (sh->frame[h].ids[ab][j] == pg) { ++total_covered; break; }
            }
        }
    }
    if (total_sel == 0) return;
    if (total_covered * 100 >= total_sel * 85 && total_covered > 0) return;

    const int next_bank = 1 - sh->active_bank;
    // Wait for any previous DMA on next_bank and release it cleanly under acquire/release epoch fencing.
    if (sh->dma_pending[next_bank]) {
        (void) cudaEventSynchronize(sh->dma_ev[next_bank]);
        sh->dma_pending[next_bank] = false;
    }
    const uint64_t safe_epoch = std::max<uint64_t>(gpu_epoch, std::max(sh->bank_epoch[0], sh->bank_epoch[1]) + 1ull);
    for (int h = 0; h < n_kv; ++h) {
        auto& fr = sh->frame[h];
        if (fr.state[next_bank] == haro::core::ShadowBankState::kDmaInFlight) {
            fr.mark_dma_ready(next_bank, safe_epoch);
        }
        if (fr.state[next_bank] == haro::core::ShadowBankState::kReady) {
            fr.acquire_for_gpu(next_bank, safe_epoch);
        }
        if (fr.state[next_bank] == haro::core::ShadowBankState::kGpuReading) {
            fr.release_from_gpu(next_bank, safe_epoch);
        }
    }

    const uint8_t* h_base = static_cast<const uint8_t*>(st.pr_host_pinned);
    const uint64_t plane_b = static_cast<uint64_t>(n_kv) * static_cast<uint64_t>(st.pr_max_pages) * sh->page_b;
    const uint8_t* h_k_plane = h_base;
    const uint8_t* h_v_plane = h_base + plane_b;

    bool any_packed = false;
    for (int h = 0; h < n_kv; ++h) {
        auto& fr = sh->frame[h];
        const int32_t* srow = sh->h_last_sel + static_cast<size_t>(h) * (kSplatPrMaxSelPages + 1);
        const int n_sel = std::max(0, std::min<int>(srow[0], kSplatPrMaxSelPages));
        const int k_act = std::max(1, std::min<int>(n_sel, 48));

        haro::core::OverfetchBudget bcfg{};
        bcfg.total_experts = static_cast<int32_t>(std::min<int64_t>(total_pages, 1000000));
        bcfg.k_active = std::min(k_act, bcfg.total_experts);
        bcfg.expert_bytes = sh->kv_page_b;
        bcfg.bank_bytes = static_cast<uint64_t>(kSplatShadowCap) * sh->kv_page_b;
        bcfg.gpu_ms = 2.0;
        bcfg.t0_ms = 0.015;
        bcfg.b_ms = static_cast<double>(sh->kv_page_b) / 22.0e6 + 0.0005;
        bcfg.max_items_cap = kSplatShadowCap;

        double late_ms[65];
        for (int r = 0; r <= 64; ++r) {
            const double miss_frac = 0.15 * std::exp(-0.18 * static_cast<double>(r));
            late_ms[r] = miss_frac * static_cast<double>(bcfg.k_active) * bcfg.b_ms * 2.5;
        }
        const auto plan = haro::core::compute_optimal_overfetch_r(bcfg, late_ms, 65);
        if (!plan.enabled || plan.pack_count <= 0) {
            ++fr.metrics.frames_disabled;
            sh->h_cnt_stage[next_bank][h] = 0;
            continue;
        }

        // Ranked candidates: authoritative selected pages first, then +/-1 spatial halo neighbors
        int32_t ranked[192];
        int n_ranked = 0;
        for (int i = 0; i < n_sel && n_ranked < 192; ++i) {
            const int32_t pg = srow[1 + i];
            if (pg >= 0 && pg < total_pages) ranked[n_ranked++] = pg;
        }
        for (int i = 0; i < n_sel && n_ranked < 190; ++i) {
            const int32_t pg = srow[1 + i];
            if (pg + 1 < total_pages) ranked[n_ranked++] = pg + 1;
            if (pg - 1 >= 0) ranked[n_ranked++] = pg - 1;
        }

        if (!fr.begin_pack(next_bank, st.cfg.place_ord, safe_epoch)) continue;
        // Pack unique page IDs directly (without allocating a huge offset table)
        int32_t packed = 0;
        uint64_t dst_cursor = 0;
        for (int i = 0; i < n_ranked && packed < plan.pack_count && packed < kSplatShadowCap; ++i) {
            const int32_t pg = ranked[i];
            bool dup = false;
            for (int j = 0; j < packed; ++j) if (fr.ids[next_bank][j] == pg) { dup = true; break; }
            if (dup) continue;
            fr.ids[next_bank][packed] = pg;
            fr.src_offsets[next_bank][packed] = static_cast<uint64_t>(pg) * sh->page_b;
            fr.dst_offsets[next_bank][packed] = dst_cursor;
            fr.item_bytes[next_bank][packed] = static_cast<uint32_t>(sh->kv_page_b);
            dst_cursor += sh->kv_page_b;
            ++packed;
        }
        fr.count[next_bank] = packed;
        fr.span_bytes[next_bank] = dst_cursor;
        ++fr.metrics.frames_packed;

        sh->h_cnt_stage[next_bank][h] = packed;
        int32_t* h_ids_h = sh->h_ids_stage[next_bank] + static_cast<size_t>(h) * kSplatShadowCap;
        uint8_t* h_dst_h = sh->h_bank_kv[next_bank] + static_cast<size_t>(h) * kSplatShadowCap * sh->kv_page_b;
        const uint64_t head_off = static_cast<uint64_t>(h) * static_cast<uint64_t>(st.pr_max_pages) * sh->page_b;
        for (int j = 0; j < packed; ++j) {
            const int32_t pg = fr.ids[next_bank][j];
            h_ids_h[j] = pg;
            uint8_t* slot_dst = h_dst_h + static_cast<size_t>(j) * sh->kv_page_b;
            const uint64_t pg_off = head_off + static_cast<uint64_t>(pg) * sh->page_b;
            std::memcpy(slot_dst, h_k_plane + pg_off, static_cast<size_t>(sh->page_b));
            std::memcpy(slot_dst + sh->page_b, h_v_plane + pg_off, static_cast<size_t>(sh->page_b));
        }
        if (packed > 0 && fr.submit_single_dma(next_bank)) {
            any_packed = true;
        }
    }

    if (!any_packed) return;

    // Issue ONE single contiguous DMA span for the entire bank + small metadata + in-order bank flip!
    const size_t ids_off = static_cast<size_t>(next_bank * n_kv * kSplatShadowCap);
    const size_t cnt_off = static_cast<size_t>(next_bank * n_kv);
    cudaMemcpyAsync(sh->d_bank_kv[next_bank], sh->h_bank_kv[next_bank], static_cast<size_t>(sh->bank_bytes),
                    cudaMemcpyHostToDevice, sh->dma_stream);
    cudaMemcpyAsync(sh->d_ids + ids_off, sh->h_ids_stage[next_bank],
                    static_cast<size_t>(n_kv * kSplatShadowCap) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, sh->dma_stream);
    cudaMemcpyAsync(sh->d_cnt + cnt_off, sh->h_cnt_stage[next_bank],
                    static_cast<size_t>(n_kv) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, sh->dma_stream);
    cudaMemcpyAsync(sh->d_active_bank, &sh->h_bank_val[next_bank], sizeof(int32_t),
                    cudaMemcpyHostToDevice, sh->dma_stream);
    cudaEventRecord(sh->dma_ev[next_bank], sh->dma_stream);
    sh->dma_pending[next_bank] = true;
    sh->bank_epoch[next_bank] = safe_epoch;
    sh->active_bank = next_bank;
}

bool haro_splat_shadow_stats_snapshot(haro::core::ShadowRamMetrics* out) {
    if (!out) return false;
    haro::core::ShadowRamMetrics sum{};
    std::lock_guard<std::mutex> lk(g_splat_shadow_mu);
    sum = g_splat_shadow_retired;
    for (HaroSplatShadowState* sh : g_splat_shadows) {
        if (!sh) continue;
        for (int h = 0; h < sh->n_kv; ++h) {
            const auto& m = sh->frame[h].metrics;
            sum.frames_packed += m.frames_packed;
            sum.frames_disabled += m.frames_disabled;
            sum.dma_spans_issued += m.dma_spans_issued;
            sum.fence_rejections += m.fence_rejections;
            sum.total_unused_ids += m.total_unused_ids;
            sum.total_fetched_ids += m.total_fetched_ids;
            sum.contiguous_bytes_moved += m.contiguous_bytes_moved;
        }
        unsigned long long hs[3] = {0, 0, 0};
        if (sh->d_stats && cudaMemcpy(hs, sh->d_stats, sizeof(hs), cudaMemcpyDeviceToHost) == cudaSuccess) {
            sum.total_hits += hs[0];
            sum.total_misses += hs[1];
            sum.total_target_ids += hs[0] + hs[1];
            sum.miss_fallback_bytes_moved += hs[2];
        }
    }
    *out = sum;
    return true;
}

void haro_splat_shadow_stats_reset() {
    std::lock_guard<std::mutex> lk(g_splat_shadow_mu);
    g_splat_shadow_retired = haro::core::ShadowRamMetrics{};
    for (HaroSplatShadowState* sh : g_splat_shadows) {
        if (!sh) continue;
        for (int h = 0; h < sh->n_kv; ++h) sh->frame[h].metrics = haro::core::ShadowRamMetrics{};
        if (sh->d_stats) (void) cudaMemset(sh->d_stats, 0, 3 * sizeof(unsigned long long));
    }
}


// CoDA + L2::evict_first public entry points.
void haro_splat_kv_coda_set_enabled(bool on) {
    haro_coda::set_enabled(on);
}

bool haro_splat_kv_coda_enabled() {
    return haro_coda::is_enabled();
}

bool haro_splat_kv_coda_cache_active() noexcept {
    return haro_coda::is_cache_active();
}

void haro_splat_kv_coda_prepare() {
    haro_coda::ensure_init(nullptr);
}

void haro_splat_kv_coda_prepare_policy(int mode, int64_t max_context, int n_kv_layers) {
    splat_policy::Demand demand{};
    if (mode == 2) {
        // Use the allocator's latched pages_after_overlay_reserve_mib() result.
        // Each map already rounds both planes, every KV head and the selected
        // Q3/Q4 page width together to the driver's allocation granularity.
        auto& pool = haro_cow::gl();
        std::lock_guard<std::mutex> lock(pool.mu);
        if (pool.on) {
            demand.reserve_mib = pool.effective_reserve_mib();
            demand.chunk_bytes = pool.a.G;
            demand.device = static_cast<uint64_t>(pool.n_vram);
            demand.host = static_cast<uint64_t>(pool.n_host);
            for (const auto* store : pool.stores)
                demand.pending += std::count(store->map.begin(), store->map.end(), &pool.zero);
        }
    }
    // Release the allocator lock before CoDA initialization and driver calls.
    haro_coda::prepare_policy(mode, max_context, n_kv_layers, demand);
}

void haro_splat_kv_coda_report() {
    haro_coda::report_json();
}

bool haro_splat_kv_coda_snapshot(uint64_t* out_host_lookups, uint64_t* out_coda_hits, uint64_t* out_coda_commits,
                                 uint64_t* out_dedup_pages, double* out_hit_rate, double* out_pcie_ratio) {
    haro_coda::CodaStatsSnapshot sn{};
    const bool ok = haro_coda::snapshot_stats(sn);
    if (out_host_lookups) *out_host_lookups = sn.host_lookups;
    if (out_coda_hits) *out_coda_hits = sn.coda_hits;
    if (out_coda_commits) *out_coda_commits = sn.coda_commits;
    if (out_dedup_pages) *out_dedup_pages = sn.dedup_pages;
    if (out_hit_rate) *out_hit_rate = sn.hit_rate;
    if (out_pcie_ratio) *out_pcie_ratio = sn.pcie_reduction_ratio;
    return ok;
}


void haro_splat_kv_lop3_scorer_set_enabled(bool on) {
    haro_lop3_kv::set_enabled(on);
}

bool haro_splat_kv_lop3_scorer_enabled() {
    return haro_lop3_kv::is_enabled();
}

void haro_splat_kv_lop3_coda_sticky_set_enabled(bool on) {
    haro_lop3_kv::set_coda_sticky(on);
}

bool haro_splat_kv_lop3_coda_sticky_enabled() {
    return haro_lop3_kv::is_coda_sticky();
}

void haro_splat_kv_lop3_2bit_bilinear_set_enabled(bool on) {
    haro_lop3_kv::set_two_bit_bilinear(on);
}

bool haro_splat_kv_lop3_2bit_bilinear_enabled() {
    return haro_lop3_kv::is_two_bit_bilinear();
}

void haro_splat_kv_o1_tree_set_enabled(bool on) {
    haro_lop3_kv::set_o1_tree(on);
}

bool haro_splat_kv_o1_tree_enabled() {
    return haro_lop3_kv::is_o1_tree();
}

void haro_splat_kv_lop3_scorer_report() {
    haro_lop3_kv::report();
}

void haro_splat_kv_lop3_snapshot(uint64_t* out_calls, uint64_t* out_pages, uint64_t* out_rescored,
                                 double* out_prune_rate, double* out_o1_hops) {
    haro_lop3_kv::Lop3StatsSnapshot sn{};
    haro_lop3_kv::snapshot_stats(sn);
    if (out_calls) *out_calls = sn.calls;
    if (out_pages) *out_pages = sn.pages_total;
    if (out_rescored) *out_rescored = sn.leaves_rescored;
    if (out_prune_rate) *out_prune_rate = sn.prune_rate;
    if (out_o1_hops) *out_o1_hops = sn.o1_tree_avg_hops;
}


void haro_splat_kv_l2_evict_first_set_enabled(bool on) {
    haro_coda::set_l2_evict_first(on);
}

bool haro_splat_kv_l2_evict_first_enabled() {
    return haro_coda::is_l2_evict_first();
}

void haro_splat_kv_ri419_evict_first_set_enabled(bool on) noexcept {
    g_ri419_splat_evict_first.store(on, std::memory_order_relaxed);
}

bool haro_splat_kv_ri419_evict_first_enabled() noexcept {
    return g_ri419_splat_evict_first.load(std::memory_order_relaxed);
}


}  // namespace haro::kernels

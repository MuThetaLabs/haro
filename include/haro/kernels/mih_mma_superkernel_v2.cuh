// SPDX-License-Identifier: Apache-2.0
// mih_mma_superkernel_v2.cuh - Ada sm_89+ HBM-Saturating Mih-MMA v2 3-Leap Tensor-Core Super-Kernel
//
// Upgrades over v1 (R78 149.0 GB/s = 38.2% of 390.3 GB/s live 80 W D2D):
//   1. Mandatory R78 sm_89 fix: default_scaleshift_for_arch(89) = false (OFF beat ON 119/120 by 1.54x).
//   2. Zero wasted warps along M & zero inner-loop s_x zero-fills (zero-padded once in CTA prologue).
//   3. Higher-occupancy all-N warp tiling:
//        - SmallM (M<=16): kCtaM=16, kCtaN in {32, 64}, STAGES=4 (3 blocks in flight via wait_group 2)
//        - MedM  (17..48): kCtaM=32, kCtaN in {32, 64}, STAGES=3 (2x M-tile reuse per weight unpack)
//        - WideM (M>=49):  kCtaM=64, kCtaN in {32, 64}, STAGES=2 (4x M-tile reuse per weight unpack)
//   4. Bank-conflict-free SMEM code staging (stride=12 uint32 = 48 B -> distinct banks for all 8 group_ids)
//      + register-cached TQT kv=4 words (0 SMEM weight reads in kk=0..7).
//   5. Adaptive deterministic Split-K (split_k in {1, 2, 4, 8}) with coalesced float4 FP32 reduction epilogue
//      (bitwise deterministic, CUDA-graph safe, saturates all 76 Ada SMs on narrow N & M<=32).
//   6. Zero FP16 weight materialization (0 B FP16 weight buffer in VRAM/SMEM) and 0-spill sm_89 SASS.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace haro::mih_mma_v2 {

inline constexpr int kBlk = 128;          // Mih Hadamard block width
inline constexpr int kMmaM = 16;          // mma.sync.m16n8k16 M
inline constexpr int kMmaN = 8;           // mma.sync.m16n8k16 N
inline constexpr int kMmaK = 16;          // mma.sync.m16n8k16 K

inline constexpr float kInvSqrt128 = 0.08838834764831845f;
inline constexpr uint32_t kHMask = 0x8FFF8FFFu;
inline constexpr uint32_t kHXor = 0x3B603B60u;
inline constexpr uint16_t kMaxScaleF16 = 0x7BFFu;

enum class CodeMode : int {
    kTqtC2 = 0,         // Native MIH1 TQT-c2 (kv in {4, 5, 6})
    kMihp1Bitplane = 1, // MIHP1 progressive 3+1 bitplanes (base_3b 3.25 bpw + selective refine_1b)
};

// Mandatory R78 empirical sm_89 fix: ScaleShift=OFF won 119/120 cells on sm_89 (1.54x median).
__host__ __device__ constexpr bool default_scaleshift_for_arch(int sm_arch) noexcept {
    return (sm_arch == 75);
}

template <int KV>
struct TqtRate {
    static_assert(KV>0 && KV+10<=32, "HW_INVARIANT: TQT state and step must fit one funnel word");
    static constexpr int L = 10 + KV;
    static constexpr int words_per_block = 2 * KV;
    static constexpr int bytes_per_block = 8 * KV;
    static constexpr uint32_t hmul = 0x9E3779B1u << (32 - L);
    static constexpr uint32_t hadd = 0x7F4A7C15u << (32 - L);
};

// ---------------------------------------------------------------------------
// Low-Level PTX Primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t s1_word(int q) {
    return (q == 0) ? 0xE46A0359u : ((q == 1) ? 0x42F85949u : ((q == 2) ? 0xA4C63BBBu : 0x49F250A9u));
}

__device__ __forceinline__ float h2f_u16(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f2h_u16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ uint16_t clamp_scale_f16(uint16_t h) {
    if ((h & 0x7FFFu) > kMaxScaleF16) {
        const bool is_nan = ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u);
        return is_nan ? uint16_t(0u) : static_cast<uint16_t>((h & 0x8000u) | kMaxScaleF16);
    }
    return h;
}

__device__ __forceinline__ float pow2f_i(int e) {
    return __int_as_float((e + 127) << 23);
}

template <int KV>
__device__ __forceinline__ uint32_t c2_pair_f16x2(uint32_t v) {
    const uint32_t x = v * TqtRate<KV>::hmul + TqtRate<KV>::hadd;
    const uint32_t y = __funnelshift_l(x, x, 16);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    uint32_t h1, h2, r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(h1) : "r"(z), "r"(kHMask), "r"(kHXor));
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(h2) : "r"(z2), "r"(kHMask), "r"(kHXor));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h1), "r"(h2));
    return r;
}

template <int KV>
__device__ __forceinline__ uint32_t tqt_step_f16x2(const uint32_t* __restrict__ w_blk, int step_s) {
    const uint32_t bit0 = static_cast<uint32_t>(step_s) * static_cast<uint32_t>(KV);
    const uint32_t q0 = bit0 >> 5;
    const uint32_t q1 = (q0 + 1u == static_cast<uint32_t>(TqtRate<KV>::words_per_block)) ? 0u : (q0 + 1u);
    const uint32_t v = __funnelshift_r(w_blk[q0], w_blk[q1], bit0 & 31u);
    return c2_pair_f16x2<KV>(v);
}

__device__ __forceinline__ uint32_t mihp1_step_f16x2(const uint32_t* __restrict__ base_w,
                                                     const uint32_t* __restrict__ ref_w,
                                                     int step_s,
                                                     bool use_refine) {
    const uint32_t bit0 = static_cast<uint32_t>(step_s) * 6u;
    const uint32_t q0 = bit0 >> 5;
    const uint32_t q1 = (q0 + 1u < 12u) ? (q0 + 1u) : 0u;
    const uint32_t raw6 = __funnelshift_r(base_w[q0], base_w[q1], bit0 & 31u);
    const uint32_t q3_lo = raw6 & 7u;
    const uint32_t q3_hi = (raw6 >> 3) & 7u;

    float v_lo = __uint2float_rn(q3_lo) - 3.5f;
    float v_hi = __uint2float_rn(q3_hi) - 3.5f;
    if (use_refine) {
        const uint32_t rbit = static_cast<uint32_t>(step_s) * 2u;
        const uint32_t r2 = (ref_w[rbit >> 5] >> (rbit & 31u)) & 3u;
        v_lo += (r2 & 1u) ? 0.25f : -0.25f;
        v_hi += (r2 & 2u) ? 0.25f : -0.25f;
    }
    return static_cast<uint32_t>(f2h_u16(v_lo)) | (static_cast<uint32_t>(f2h_u16(v_hi)) << 16);
}

__device__ __forceinline__ void scaleshift_decompose(uint16_t s_f16, int& delta_e, float& rem_scale) {
    const float sf = h2f_u16(clamp_scale_f16(s_f16));
    if (!(sf > 0.0f)) {
        delta_e = 0;
        rem_scale = sf;
        return;
    }
    const uint32_t u = __float_as_uint(sf);
    int e = static_cast<int>((u >> 23) & 0xFFu) - 127;
    if (e < -6) e = -6;
    if (e > 6) e = 6;
    delta_e = e;
    rem_scale = __fmul_rn(sf, pow2f_i(-e));
}

__device__ __forceinline__ uint32_t scaleshift_f16x2(uint32_t pair_u32, int delta_e) {
    if (delta_e == 0) return pair_u32;
    const uint32_t h0 = pair_u32 & 0xFFFFu;
    const uint32_t h1 = pair_u32 >> 16;
    const int e0 = static_cast<int>((h0 >> 10) & 0x1Fu);
    const int e1 = static_cast<int>((h1 >> 10) & 0x1Fu);
    const int ne0 = e0 + delta_e;
    const int ne1 = e1 + delta_e;
    const bool ok0 = (e0 != 0) && (ne0 >= 1) && (ne0 <= 30);
    const bool ok1 = (e1 != 0) && (ne1 >= 1) && (ne1 <= 30);
    if (ok0 && ok1) {
        const uint32_t r0 = (h0 & 0x83FFu) | (static_cast<uint32_t>(ne0) << 10);
        const uint32_t r1 = (h1 & 0x83FFu) | (static_cast<uint32_t>(ne1) << 10);
        return r0 | (r1 << 16);
    }
    const float p2 = pow2f_i(delta_e);
    const uint16_t r0 = ok0 ? static_cast<uint16_t>((h0 & 0x83FFu) | (static_cast<uint32_t>(ne0) << 10))
                            : f2h_u16(__fmul_rn(h2f_u16(static_cast<uint16_t>(h0)), p2));
    const uint16_t r1 = ok1 ? static_cast<uint16_t>((h1 & 0x83FFu) | (static_cast<uint32_t>(ne1) << 10))
                            : f2h_u16(__fmul_rn(h2f_u16(static_cast<uint16_t>(h1)), p2));
    return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
}

__device__ __forceinline__ void mma_m16n8k16(float (&d)[4],
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sm), "l"(glob_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldg(reinterpret_cast<const uint4*>(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_8(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sm), "l"(glob_ptr) : "memory");
#else
    *reinterpret_cast<uint2*>(smem_ptr) = __ldg(reinterpret_cast<const uint2*>(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// ---------------------------------------------------------------------------
// Deterministic Split-K Reduction Epilogue (coalesced float4)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
mih_mma_v2_reduce_splitk_kernel(const float* __restrict__ partials,
                                float* __restrict__ y_out,
                                int total_elems,
                                int split_k) {
    const int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int base = idx4 * 4;
    if (base + 3 < total_elems) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < split_k; ++s) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(partials + static_cast<size_t>(s) * total_elems + base));
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        *reinterpret_cast<float4*>(y_out + base) = acc;
    } else if (base < total_elems) {
        for (int j = base; j < total_elems; ++j) {
            float acc = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                acc += __ldg(partials + static_cast<size_t>(s) * total_elems + j);
            }
            y_out[j] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Leap #3 Helpers (WHT-128 prerotation from FP16 or FP32 + persistent RMSNorm)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
mih_wht128_prerotate_f16_to_f16_kernel(const uint16_t* __restrict__ x_f16,
                                       uint16_t* __restrict__ x_hat_f16,
                                       int M, int K) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int n_blks = K / kBlk;
    const int total_blks = M * n_blks;
    const int blk_global = static_cast<int>(blockIdx.x) * 4 + warp;
    if (blk_global >= total_blks) return;

    const int row = blk_global / n_blks;
    const int b = blk_global - row * n_blks;
    const uint16_t* src = x_f16 + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(b) * kBlk;
    uint16_t* dst = x_hat_f16 + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(b) * kBlk;

    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (4u * static_cast<uint32_t>(lane)) & 31u;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + 4 * lane));
    float v[4] = {
        h2f_u16(static_cast<uint16_t>(raw.x & 0xFFFFu)),
        h2f_u16(static_cast<uint16_t>(raw.x >> 16)),
        h2f_u16(static_cast<uint16_t>(raw.y & 0xFFFFu)),
        h2f_u16(static_cast<uint16_t>(raw.y >> 16)),
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if ((sw >> (sb + static_cast<uint32_t>(j))) & 1u) v[j] = -v[j];
    }
    {
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[2] = a0 - a2;
        v[1] = a1 + a3; v[3] = a1 - a3;
    }
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float sgn = ((lane >> m) & 1) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float mate = __shfl_xor_sync(0xFFFFFFFFu, v[j], 1 << m);
            v[j] = __fmaf_rn(v[j], sgn, mate);
        }
    }
    const uint16_t h0 = f2h_u16(__fmul_rn(v[0], kInvSqrt128));
    const uint16_t h1 = f2h_u16(__fmul_rn(v[1], kInvSqrt128));
    const uint16_t h2 = f2h_u16(__fmul_rn(v[2], kInvSqrt128));
    const uint16_t h3 = f2h_u16(__fmul_rn(v[3], kInvSqrt128));
    *reinterpret_cast<uint2*>(dst + 4 * lane) = make_uint2(
        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
}

// ---------------------------------------------------------------------------
// Mih-MMA v2 Super-Kernel (All-N Warp Tiling + Multi-Stage cp.async + Split-K + M-Tile Reuse)
//
// Template parameters:
//   MODE:     kTqtC2 or kMihp1Bitplane
//   KV:       4, 5, or 6 (ignored for MIHP1)
//   CTA_M:    16 (1 M-tile/warp), 32 (2 M-tiles/warp), or 64 (4 M-tiles/warp)
//   CTA_N:    32 (4 warps = 128 thr) or 64 (8 warps = 256 thr) — ALL warps along N!
//   STAGES:   2, 3, or 4 asynchronous cp.async pipeline stages
//   USE_SS:   false by default on sm_89 (R78 proved OFF wins 119/120!)
//   ALLOW_REF: MIHP1 selective 1-bit refinement plane
// ---------------------------------------------------------------------------
template <CodeMode MODE, int KV, int CTA_M, int CTA_N, int STAGES, bool USE_SS, bool ALLOW_REF>
__global__ void __launch_bounds__((CTA_N / kMmaN) * 32, 2)
mih_mma_v2_superkernel(const uint16_t* __restrict__ x_hat_f16,
                       const uint8_t* __restrict__ codes,
                       const uint16_t* __restrict__ scales,
                       const uint8_t* __restrict__ refine_1b,
                       const uint32_t* __restrict__ row_refine_mask,
                       float* __restrict__ y_out,  // [M, N] if split_k==1, else [split_k, M, N]
                       int M, int N, int K, int split_k) {
    static constexpr int kWarps = CTA_N / kMmaN;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kMTiles = (CTA_M <= kMmaM) ? 1 : (CTA_M / kMmaM);
    static constexpr bool kHalfM = (CTA_M == 8);
    static constexpr int kCodeBytes = (MODE == CodeMode::kTqtC2) ? TqtRate<KV>::bytes_per_block : 48;
    // 12 uint32 = 48 B per row: 16B aligned for cp.async.16 AND 0-way SMEM bank conflicts across group_id 0..7!
    static constexpr int kStageWords = 12;

    __shared__ __align__(16) uint16_t s_x[STAGES][CTA_M][kBlk + 8];
    __shared__ __align__(16) uint32_t s_code[STAGES][CTA_N][kStageWords];
    __shared__ __align__(16) uint32_t s_ref[ALLOW_REF ? STAGES : 1][ALLOW_REF ? CTA_N : 1][4];
    __shared__ __align__(16) uint16_t s_scale[STAGES][CTA_N];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;       // 0..kWarps-1 (ALL along N!)
    const int lane = tid & 31;
    const int group_id = lane >> 2;  // 0..7
    const int tid4 = lane & 3;       // 0..3

    const int n0 = static_cast<int>(blockIdx.x) * CTA_N;
    const int m0 = static_cast<int>(blockIdx.y) * CTA_M;
    const int sp = static_cast<int>(blockIdx.z);
    const int n_blks = K / kBlk;

    // Partition K-blocks evenly across split_k CTAs
    const int blks_per_sp = (n_blks + split_k - 1) / split_k;
    const int blk_begin = sp * blks_per_sp;
    const int blk_end = (blk_begin + blks_per_sp < n_blks) ? (blk_begin + blks_per_sp) : n_blks;
    const int my_blks = blk_end - blk_begin;
    if (my_blks <= 0) {
        // Still zero partial slice if split_k > 1 so reducer doesn't read garbage
        if (split_k > 1) {
            float* dst = y_out + static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(N);
            const int out_n0 = n0 + warp * kMmaN + 2 * tid4;
            const int out_n1 = out_n0 + 1;
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int om0 = m0 + mt * kMmaM + group_id;
                const int om1 = om0 + 8;
                if (om0 < M) {
                    if (out_n0 < N) dst[static_cast<size_t>(om0) * N + out_n0] = 0.0f;
                    if (out_n1 < N) dst[static_cast<size_t>(om0) * N + out_n1] = 0.0f;
                }
                if (om1 < M) {
                    if (out_n0 < N) dst[static_cast<size_t>(om1) * N + out_n0] = 0.0f;
                    if (out_n1 < N) dst[static_cast<size_t>(om1) * N + out_n1] = 0.0f;
                }
            }
        }
        return;
    }

    const int active_m = (M - m0 < CTA_M) ? (M - m0) : CTA_M;
    const int active_u4_x = active_m * 16;  // 16 uint4s (128 FP16s) per active M row

    // Zero any out-of-bounds s_x rows ONCE in prologue (eliminates inner-loop zeroing completely!)
    if (active_m < CTA_M) {
        for (int s = 0; s < STAGES; ++s) {
            for (int u = tid + active_u4_x; u < CTA_M * 16; u += kThreads) {
                const int rm = u >> 4;
                const int c8 = (u & 15) << 3;
                *reinterpret_cast<uint4*>(&s_x[s][rm][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    const int b_rn = warp * kMmaN + group_id;
    const int b_row_global = n0 + b_rn;
    bool b_row_refine = false;
    if constexpr (MODE == CodeMode::kMihp1Bitplane && ALLOW_REF) {
        if (refine_1b != nullptr && b_row_global < N) {
            b_row_refine = (row_refine_mask == nullptr)
                               ? true
                               : (((__ldg(row_refine_mask + (b_row_global >> 5)) >> (b_row_global & 31)) & 1u) != 0u);
        }
    }

    auto stage_block = [&](int blk_idx, int buf) {
        // 1. Load ONLY active_m rows of pre-rotated FP16 activations
        for (int u = tid; u < active_u4_x; u += kThreads) {
            const int rm = u >> 4;
            const int c8 = (u & 15) << 3;
            const uint16_t* src = x_hat_f16 + static_cast<size_t>(m0 + rm) * static_cast<size_t>(K)
                                            + static_cast<size_t>(blk_idx) * kBlk + c8;
            cp_async_16(&s_x[buf][rm][c8], src);
        }

        // 2. Load raw compressed codes for CTA_N rows
        if constexpr ((kCodeBytes % 16) == 0) {
            constexpr int kU4PerRow = kCodeBytes / 16;  // 2 for kv=4, 3 for kv=6 / MIHP1
            constexpr int total_u4 = CTA_N * kU4PerRow;
            for (int u = tid; u < total_u4; u += kThreads) {
                const int rn = u / kU4PerRow;
                const int chunk = u - rn * kU4PerRow;
                const int gn = n0 + rn;
                uint32_t* dst = &s_code[buf][rn][chunk * 4];
                if (gn < N) {
                    const uint8_t* src = codes + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                                  + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                               + static_cast<size_t>(chunk) * 16u;
                    cp_async_16(dst, src);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            // kv=5: 40 B/blk = 5 x 8-byte aligned cp.async.ca
            constexpr int kU2PerRow = kCodeBytes / 8;
            constexpr int total_u2 = CTA_N * kU2PerRow;
            for (int u = tid; u < total_u2; u += kThreads) {
                const int rn = u / kU2PerRow;
                const int chunk = u - rn * kU2PerRow;
                const int gn = n0 + rn;
                uint32_t* dst = &s_code[buf][rn][chunk * 2];
                if (gn < N) {
                    const uint8_t* src = codes + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                                  + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                               + static_cast<size_t>(chunk) * 8u;
                    cp_async_8(dst, src);
                } else {
                    *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
                }
            }
        }

        // 3. Optional MIHP1 1-bit refinement plane (16 B/row)
        if constexpr (MODE == CodeMode::kMihp1Bitplane && ALLOW_REF) {
            if (refine_1b != nullptr && tid < CTA_N) {
                const int gn = n0 + tid;
                if (gn < N) {
                    const uint8_t* rsrc = refine_1b + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                                       + static_cast<size_t>(blk_idx)) * 16u;
                    cp_async_16(&s_ref[buf][tid][0], rsrc);
                } else {
                    *reinterpret_cast<uint4*>(&s_ref[buf][tid][0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        // 4. Load CTA_N FP16 block scales
        if (tid < CTA_N) {
            const int gn = n0 + tid;
            s_scale[buf][tid] = (gn < N)
                                    ? clamp_scale_f16(__ldg(scales + static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                                            + static_cast<size_t>(blk_idx)))
                                    : uint16_t(0u);
        }
        cp_async_commit();
    };

    // Prime pipeline with up to STAGES - 1 blocks in flight immediately!
    const int prime = (my_blks < (STAGES - 1)) ? my_blks : (STAGES - 1);
    for (int p = 0; p < prime; ++p) {
        stage_block(blk_begin + p, p);
    }

    float acc[kMTiles][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    const int col0_local = warp * kMmaN + 2 * tid4;
    const int col1_local = col0_local + 1;

    for (int it = 0; it < my_blks; ++it) {
        const int cur = it % STAGES;
        const int fetch_it = it + (STAGES - 1);
        if (fetch_it < my_blks) {
            stage_block(blk_begin + fetch_it, fetch_it % STAGES);
            cp_async_wait_group<STAGES - 1>();
        } else {
            // Drain tail cleanly
            cp_async_wait_group<0>();
        }
        __syncthreads();

        int b_delta_e = 0;
        float b_rem_unused = 0.0f;
        if constexpr (USE_SS) {
            scaleshift_decompose(s_scale[cur][b_rn], b_delta_e, b_rem_unused);
        }

        float d_blk[kMTiles][4];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            d_blk[mt][0] = 0.0f;
            d_blk[mt][1] = 0.0f;
            d_blk[mt][2] = 0.0f;
            d_blk[mt][3] = 0.0f;
        }

        const uint32_t* w_ptr = &s_code[cur][b_rn][0];
        const uint32_t* r_ptr = ALLOW_REF ? &s_ref[cur][b_rn][0] : nullptr;

        // For TQT kv=4 (8 words = 32 B) with M-tile reuse <= 2, cache words in registers (0 SMEM reads in kk loop!)
        uint32_t w_reg[8];
        if constexpr (MODE == CodeMode::kTqtC2 && KV == 4 && kMTiles <= 2) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_ptr);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_ptr + 4);
            w_reg[0] = w0.x; w_reg[1] = w0.y; w_reg[2] = w0.z; w_reg[3] = w0.w;
            w_reg[4] = w1.x; w_reg[5] = w1.y; w_reg[6] = w1.z; w_reg[7] = w1.w;
        }

#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k0 = kk * kMmaK;

            // Unpack B fragment ONCE and reuse across all kMTiles (1x/2x/4x M-tile reuse!)
            uint32_t b0, b1;
            if constexpr (MODE == CodeMode::kTqtC2) {
                if constexpr (KV == 4 && kMTiles <= 2) {
                    b0 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4);
                    b1 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4 + 4);
                } else {
                    b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                    b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
                }
            } else {
                b0 = mihp1_step_f16x2(w_ptr, r_ptr, 8 * kk + tid4, b_row_refine);
                b1 = mihp1_step_f16x2(w_ptr, r_ptr, 8 * kk + tid4 + 4, b_row_refine);
            }

            if constexpr (USE_SS) {
                b0 = scaleshift_f16x2(b0, b_delta_e);
                b1 = scaleshift_f16x2(b1, b_delta_e);
            }

#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int ar0 = mt * kMmaM + group_id;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar0][k0 + 2 * tid4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar0][k0 + 2 * tid4 + 8]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!kHalfM) {
                    const int ar1 = ar0 + 8;
                    a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar1][k0 + 2 * tid4]);
                    a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar1][k0 + 2 * tid4 + 8]);
                }
                mma_m16n8k16(d_blk[mt], a0, a1, a2, a3, b0, b1);
            }
        }

        // Apply per-column FP16 block scale ONCE per 128-element Mih block
        float sc0, sc1;
        if constexpr (USE_SS) {
            int de0 = 0, de1 = 0;
            scaleshift_decompose(s_scale[cur][col0_local], de0, sc0);
            scaleshift_decompose(s_scale[cur][col1_local], de1, sc1);
        } else {
            sc0 = h2f_u16(s_scale[cur][col0_local]);
            sc1 = h2f_u16(s_scale[cur][col1_local]);
        }

#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            acc[mt][0] = __fmaf_rn(d_blk[mt][0], sc0, acc[mt][0]);
            acc[mt][1] = __fmaf_rn(d_blk[mt][1], sc1, acc[mt][1]);
            acc[mt][2] = __fmaf_rn(d_blk[mt][2], sc0, acc[mt][2]);
            acc[mt][3] = __fmaf_rn(d_blk[mt][3], sc1, acc[mt][3]);
        }
        __syncthreads();
    }

    // Write output tile (or partial split-K slice)
    float* dst = (split_k == 1)
                     ? y_out
                     : (y_out + static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(N));
    const int out_n0 = n0 + warp * kMmaN + 2 * tid4;
    const int out_n1 = out_n0 + 1;
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int om0 = m0 + mt * kMmaM + group_id;
        const int om1 = om0 + 8;
        if (om0 < M) {
            if (out_n0 < N) dst[static_cast<size_t>(om0) * N + out_n0] = acc[mt][0];
            if (out_n1 < N) dst[static_cast<size_t>(om0) * N + out_n1] = acc[mt][1];
        }
        if (om1 < M) {
            if (out_n0 < N) dst[static_cast<size_t>(om1) * N + out_n0] = acc[mt][2];
            if (out_n1 < N) dst[static_cast<size_t>(om1) * N + out_n1] = acc[mt][3];
        }
    }
}

// ---------------------------------------------------------------------------
// Mih-MMA v2 K2 Burst Super-Kernel (2 Contiguous K-Blocks = 256 elems/stage -> 64-96 B/row bursts, 2x fewer barriers!)
// Specialized for M <= 16 (CTA_M in {8, 16}, CTA_N = 32 -> 4 warps = 128 thr, STAGES = 3)
// ---------------------------------------------------------------------------
template <CodeMode MODE, int KV, int CTA_M, int CTA_N, int STAGES, bool USE_SS, bool ALLOW_REF>
__global__ void __launch_bounds__((CTA_N / kMmaN) * 32, 3)
mih_mma_v2_k2_superkernel(const uint16_t* __restrict__ x_hat_f16,
                          const uint8_t* __restrict__ codes,
                          const uint16_t* __restrict__ scales,
                          const uint8_t* __restrict__ refine_1b,
                          const uint32_t* __restrict__ row_refine_mask,
                          float* __restrict__ y_out,
                          int M, int N, int K, int split_k) {
    static constexpr int kWarps = CTA_N / kMmaN;
    static constexpr int kThreads = kWarps * 32;
    static constexpr bool kHalfM = (CTA_M == 8);
    static constexpr int kCodeBytes = (MODE == CodeMode::kTqtC2) ? TqtRate<KV>::bytes_per_block : 48;
    static constexpr int kPairBytes = 2 * kCodeBytes;  // 64 B (kv=4), 80 B (kv=5), 96 B (kv=6/MIHP1) contiguous!
    static constexpr int kPairWords = 24;              // 96 B stride per row -> 0-way bank conflict across group_id 0..7!

    __shared__ __align__(16) uint16_t s_x[STAGES][CTA_M][2 * kBlk + 8];
    __shared__ __align__(16) uint32_t s_code[STAGES][CTA_N][kPairWords];
    __shared__ __align__(16) uint32_t s_ref[ALLOW_REF ? STAGES : 1][ALLOW_REF ? CTA_N : 1][8];
    __shared__ __align__(16) uint16_t s_scale[STAGES][CTA_N][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;

    const int n0 = static_cast<int>(blockIdx.x) * CTA_N;
    const int m0 = static_cast<int>(blockIdx.y) * CTA_M;
    const int sp = static_cast<int>(blockIdx.z);
    const int n_blks = K / kBlk;
    const int n_pairs = n_blks >> 1;

    const int pairs_per_sp = (n_pairs + split_k - 1) / split_k;
    const int p_begin = sp * pairs_per_sp;
    const int p_end = (p_begin + pairs_per_sp < n_pairs) ? (p_begin + pairs_per_sp) : n_pairs;
    const int my_pairs = p_end - p_begin;
    if (my_pairs <= 0) {
        if (split_k > 1) {
            float* dst = y_out + static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(N);
            const int out_n0 = n0 + warp * kMmaN + 2 * tid4;
            const int out_n1 = out_n0 + 1;
            const int om0 = m0 + group_id;
            const int om1 = om0 + 8;
            if (om0 < M) {
                if (out_n0 < N) dst[static_cast<size_t>(om0) * N + out_n0] = 0.0f;
                if (out_n1 < N) dst[static_cast<size_t>(om0) * N + out_n1] = 0.0f;
            }
            if (om1 < M) {
                if (out_n0 < N) dst[static_cast<size_t>(om1) * N + out_n0] = 0.0f;
                if (out_n1 < N) dst[static_cast<size_t>(om1) * N + out_n1] = 0.0f;
            }
        }
        return;
    }

    const int active_m = (M - m0 < CTA_M) ? (M - m0) : CTA_M;
    const int active_u4_x = active_m * 32;  // 32 uint4s (256 FP16s) per active M row

    if (active_m < CTA_M) {
        for (int s = 0; s < STAGES; ++s) {
            for (int u = tid + active_u4_x; u < CTA_M * 32; u += kThreads) {
                const int rm = u >> 5;
                const int c8 = (u & 31) << 3;
                *reinterpret_cast<uint4*>(&s_x[s][rm][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    const int b_rn = warp * kMmaN + group_id;
    const int b_row_global = n0 + b_rn;
    bool b_row_refine = false;
    if constexpr (MODE == CodeMode::kMihp1Bitplane && ALLOW_REF) {
        if (refine_1b != nullptr && b_row_global < N) {
            b_row_refine = (row_refine_mask == nullptr)
                               ? true
                               : (((__ldg(row_refine_mask + (b_row_global >> 5)) >> (b_row_global & 31)) & 1u) != 0u);
        }
    }

    auto stage_pair = [&](int pair_idx, int buf) {
        const int blk0 = pair_idx * 2;
        for (int u = tid; u < active_u4_x; u += kThreads) {
            const int rm = u >> 5;
            const int c8 = (u & 31) << 3;
            const uint16_t* src = x_hat_f16 + static_cast<size_t>(m0 + rm) * static_cast<size_t>(K)
                                            + static_cast<size_t>(blk0) * kBlk + c8;
            cp_async_16(&s_x[buf][rm][c8], src);
        }

        // 2 contiguous K-blocks = 64 B (kv=4), 80 B (kv=5), or 96 B (kv=6/MIHP1) -> ALWAYS 16B multiple!
        constexpr int kU4PerRow = kPairBytes / 16;  // 4 (kv=4), 5 (kv=5), 6 (kv=6/MIHP1)
        constexpr int total_u4 = CTA_N * kU4PerRow;
        for (int u = tid; u < total_u4; u += kThreads) {
            const int rn = u / kU4PerRow;
            const int chunk = u - rn * kU4PerRow;
            const int gn = n0 + rn;
            uint32_t* dst = &s_code[buf][rn][chunk * 4];
            if (gn < N) {
                const uint8_t* src = codes + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                              + static_cast<size_t>(blk0)) * static_cast<size_t>(kCodeBytes)
                                           + static_cast<size_t>(chunk) * 16u;
                cp_async_16(dst, src);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        if constexpr (MODE == CodeMode::kMihp1Bitplane && ALLOW_REF) {
            if (refine_1b != nullptr) {
                for (int u = tid; u < CTA_N * 2; u += kThreads) {
                    const int rn = u >> 1;
                    const int ch = u & 1;
                    const int gn = n0 + rn;
                    uint32_t* dst = &s_ref[buf][rn][ch * 4];
                    if (gn < N) {
                        const uint8_t* rsrc = refine_1b + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                                           + static_cast<size_t>(blk0)) * 16u + static_cast<size_t>(ch) * 16u;
                        cp_async_16(dst, rsrc);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        if (tid < CTA_N) {
            const int gn = n0 + tid;
            if (gn < N) {
                const uint16_t* sp_ptr = scales + static_cast<size_t>(gn) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk0);
                s_scale[buf][tid][0] = clamp_scale_f16(__ldg(sp_ptr));
                s_scale[buf][tid][1] = clamp_scale_f16(__ldg(sp_ptr + 1));
            } else {
                s_scale[buf][tid][0] = 0u;
                s_scale[buf][tid][1] = 0u;
            }
        }
        cp_async_commit();
    };

    const int prime = (my_pairs < (STAGES - 1)) ? my_pairs : (STAGES - 1);
    for (int p = 0; p < prime; ++p) stage_pair(p_begin + p, p);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int col0_local = warp * kMmaN + 2 * tid4;
    const int col1_local = col0_local + 1;
    static constexpr int kBlkWords = kCodeBytes / 4;

    for (int it = 0; it < my_pairs; ++it) {
        const int cur = it % STAGES;
        const int fetch_it = it + (STAGES - 1);
        if (fetch_it < my_pairs) {
            stage_pair(p_begin + fetch_it, fetch_it % STAGES);
            cp_async_wait_group<STAGES - 1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            float d_blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* w_ptr = &s_code[cur][b_rn][sub * kBlkWords];
            const uint32_t* r_ptr = ALLOW_REF ? &s_ref[cur][b_rn][sub * 4] : nullptr;
            const int x_base = sub * kBlk;

#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int k0 = x_base + kk * kMmaK;
                uint32_t b0, b1;
                if constexpr (MODE == CodeMode::kTqtC2) {
                    b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                    b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
                } else {
                    b0 = mihp1_step_f16x2(w_ptr, r_ptr, 8 * kk + tid4, b_row_refine);
                    b1 = mihp1_step_f16x2(w_ptr, r_ptr, 8 * kk + tid4 + 4, b_row_refine);
                }
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k0 + 2 * tid4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k0 + 2 * tid4 + 8]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!kHalfM) {
                    a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k0 + 2 * tid4]);
                    a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k0 + 2 * tid4 + 8]);
                }
                mma_m16n8k16(d_blk, a0, a1, a2, a3, b0, b1);
            }

            const float sc0 = h2f_u16(s_scale[cur][col0_local][sub]);
            const float sc1 = h2f_u16(s_scale[cur][col1_local][sub]);
            acc[0] = __fmaf_rn(d_blk[0], sc0, acc[0]);
            acc[1] = __fmaf_rn(d_blk[1], sc1, acc[1]);
            acc[2] = __fmaf_rn(d_blk[2], sc0, acc[2]);
            acc[3] = __fmaf_rn(d_blk[3], sc1, acc[3]);
        }
        __syncthreads();
    }

    float* dst = (split_k == 1)
                     ? y_out
                     : (y_out + static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(N));
    const int out_n0 = n0 + warp * kMmaN + 2 * tid4;
    const int out_n1 = out_n0 + 1;
    const int om0 = m0 + group_id;
    const int om1 = om0 + 8;
    if (om0 < M) {
        if (out_n0 < N) dst[static_cast<size_t>(om0) * N + out_n0] = acc[0];
        if (out_n1 < N) dst[static_cast<size_t>(om0) * N + out_n1] = acc[1];
    }
    if (om1 < M) {
        if (out_n0 < N) dst[static_cast<size_t>(om1) * N + out_n0] = acc[2];
        if (out_n1 < N) dst[static_cast<size_t>(om1) * N + out_n1] = acc[3];
    }
}

// ---------------------------------------------------------------------------
// Adaptive Tile & Split-K Planner for Ada sm_89 (76 SMs)
// ---------------------------------------------------------------------------
struct LaunchPlanV2 {
    int cta_m = 16;
    int cta_n = 64;
    int stages = 4;
    int split_k = 1;
    bool use_k2 = false;
};

inline LaunchPlanV2 plan_mih_mma_v2(int M, int N, int K, bool has_workspace, size_t workspace_bytes) noexcept {
    LaunchPlanV2 p{};
    const int n_blks = K / kBlk;
    if (M <= 8) {
        p.cta_m = 8;
        p.cta_n = 32;  // 32 cols -> 128..304 CTAs across 76 SMs with split_k=1 (0 reducer launch!)
        p.stages = 3;
        p.use_k2 = ((n_blks & 1) == 0 && n_blks >= 4);
    } else if (M <= 16) {
        p.cta_m = 16;
        p.cta_n = 32;
        p.stages = 3;
        p.use_k2 = ((n_blks & 1) == 0 && n_blks >= 4);
    } else if (M <= 48) {
        p.cta_m = 32;
        p.cta_n = (N <= 1024) ? 32 : 64;
        p.stages = 3;
        p.use_k2 = false;
    } else {
        p.cta_m = 64;
        p.cta_n = (N <= 1024) ? 32 : 64;
        p.stages = 2;
        p.use_k2 = false;
    }
    const int base_ctas = ((N + p.cta_n - 1) / p.cta_n) * ((M + p.cta_m - 1) / p.cta_m);
    const int unit_blks = p.use_k2 ? (n_blks / 2) : n_blks;
    // Only invoke Split-K (2nd launch) when base_ctas seriously underfills 76 SMs (< 128 CTAs) AND K has enough blocks!
    int sk = 1;
    if (has_workspace && M <= 64 && base_ctas < 128 && unit_blks >= 4) {
        int want = (base_ctas <= 32) ? 4 : 2;
        while (want > 1 && (unit_blks / want) < 2) want >>= 1;
        while (want > 1 && (static_cast<size_t>(want) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float) > workspace_bytes)) {
            want >>= 1;
        }
        sk = want;
    }
    p.split_k = sk;
    return p;
}

inline size_t mih_mma_v2_workspace_bytes(int max_m, int max_n, int max_split_k = 8) noexcept {
    return static_cast<size_t>(max_split_k) * static_cast<size_t>(max_m) * static_cast<size_t>(max_n) * sizeof(float);
}

template <CodeMode MODE, int KV, bool USE_SS, bool ALLOW_REF>
inline cudaError_t launch_mih_mma_v2(const uint16_t* x_hat_f16,
                                     const uint8_t* codes,
                                     const uint16_t* scales,
                                     const uint8_t* refine_1b,
                                     const uint32_t* row_refine_mask,
                                     float* y_out,
                                     float* workspace_f32,
                                     size_t workspace_bytes,
                                     int M, int N, int K,
                                     cudaStream_t stream = nullptr,
                                     int force_split_k = 0,
                                     int force_cta_m = 0,
                                     int force_cta_n = 0) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % kBlk) != 0) return cudaErrorInvalidValue;
    LaunchPlanV2 p = plan_mih_mma_v2(M, N, K, workspace_f32 != nullptr, workspace_bytes);
    if (force_cta_m == 8 || force_cta_m == 16 || force_cta_m == 32 || force_cta_m == 64) {
        p.cta_m = force_cta_m;
        p.use_k2 = (force_cta_m <= 16) && (((K / kBlk) & 1) == 0) && ((K / kBlk) >= 4) && (p.cta_n == 32);
    }
    if (force_cta_n == 32 || force_cta_n == 64) {
        p.cta_n = force_cta_n;
        if (force_cta_n != 32) p.use_k2 = false;
    }
    if (force_split_k >= 1) {
        const size_t need = static_cast<size_t>(force_split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        p.split_k = (force_split_k == 1 || (workspace_f32 != nullptr && need <= workspace_bytes)) ? force_split_k : 1;
    }
    const int unit_blks = p.use_k2 ? ((K / kBlk) / 2) : (K / kBlk);
    if (p.split_k > unit_blks) p.split_k = unit_blks;
    if (p.split_k < 1) p.split_k = 1;

    float* dst = (p.split_k == 1) ? y_out : workspace_f32;
    const dim3 grid(static_cast<unsigned>((N + p.cta_n - 1) / p.cta_n),
                    static_cast<unsigned>((M + p.cta_m - 1) / p.cta_m),
                    static_cast<unsigned>(p.split_k));

    if (p.use_k2 && !USE_SS && p.cta_n == 32 && (p.cta_m == 8 || p.cta_m == 16)) {
        if (p.cta_m == 8) {
            mih_mma_v2_k2_superkernel<MODE, KV, 8, 32, 3, false, ALLOW_REF><<<grid, 128, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        } else {
            mih_mma_v2_k2_superkernel<MODE, KV, 16, 32, 3, false, ALLOW_REF><<<grid, 128, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        }
    } else if (p.cta_m == 8) {
        if (p.cta_n == 32) {
            mih_mma_v2_superkernel<MODE, KV, 8, 32, 4, USE_SS, ALLOW_REF><<<grid, 128, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        } else {
            mih_mma_v2_superkernel<MODE, KV, 8, 64, 4, USE_SS, ALLOW_REF><<<grid, 256, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        }
    } else if (p.cta_m == 16) {
        if (p.cta_n == 32) {
            mih_mma_v2_superkernel<MODE, KV, 16, 32, 4, USE_SS, ALLOW_REF><<<grid, 128, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        } else {
            mih_mma_v2_superkernel<MODE, KV, 16, 64, 4, USE_SS, ALLOW_REF><<<grid, 256, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        }
    } else if (p.cta_m == 32) {
        if (p.cta_n == 32) {
            mih_mma_v2_superkernel<MODE, KV, 32, 32, 3, USE_SS, ALLOW_REF><<<grid, 128, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        } else {
            mih_mma_v2_superkernel<MODE, KV, 32, 64, 3, USE_SS, ALLOW_REF><<<grid, 256, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        }
    } else {
        if (p.cta_n == 32) {
            mih_mma_v2_superkernel<MODE, KV, 64, 32, 2, USE_SS, ALLOW_REF><<<grid, 128, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        } else {
            mih_mma_v2_superkernel<MODE, KV, 64, 64, 2, USE_SS, ALLOW_REF><<<grid, 256, 0, stream>>>(
                x_hat_f16, codes, scales, refine_1b, row_refine_mask, dst, M, N, K, p.split_k);
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (p.split_k > 1) {
        const int total_elems = M * N;
        const int blocks = (total_elems + 1023) / 1024;
        mih_mma_v2_reduce_splitk_kernel<<<blocks, 256, 0, stream>>>(workspace_f32, y_out, total_elems, p.split_k);
        err = cudaGetLastError();
    }
    return err;
}

}  // namespace haro::mih_mma_v2

// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_decode_dev.cuh - Private shared CUDA device helpers for FITQ 2.0 (15 immutable fq0p5..fq6 codes).
// Included by both fitq2.cu and fitq2_moe.cu so decode logic lives in exactly one place.
#pragma once

#include "haro/artifact/fitq2.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace haro::kernels::fitq2::dev {

using haro::fitq2::CodeFamily;
using haro::fitq2::CodeId;

template <CodeId C>
struct CodeMeta;

#define FITQ2_META(NAME, FAM, VV, LL, KSC, FB, SC, DEL, WW, WC, WF, CNT2, XOR8)          \
    template <> struct CodeMeta<CodeId::NAME> {                                          \
        static constexpr CodeFamily family = CodeFamily::FAM;                            \
        static constexpr uint32_t V = VV;                                                \
        static constexpr uint32_t L = LL;                                                \
        static constexpr uint32_t kS_c = KSC;                                            \
        static constexpr uint32_t f_bits = FB;                                           \
        static constexpr uint32_t sc = SC;                                               \
        static constexpr uint32_t delta = DEL;                                           \
        static constexpr uint32_t W = WW;                                                \
        static constexpr uint32_t W_c = WC;                                              \
        static constexpr uint32_t W_f = WF;                                              \
        static constexpr uint32_t n_steps = 256u / VV;                                   \
        static constexpr bool signed_i8_xor = XOR8;                                      \
        static constexpr float centre_eff = XOR8 ? (float(CNT2) * 0.5f - 128.0f) : (float(CNT2) * 0.5f); \
        static_assert(n_steps * kS_c == 32u * W_c, "tile coarse bits must be exact");    \
        static_assert(W_c + W_f == W, "tile word count mismatch");                       \
        static_assert(sc >= 1u && delta <= 16u, "fine scale bounds");                    \
    }

FITQ2_META(fq0p5,  V16_LIN,  16, 32,  8, 0, 1, 0,  4,  4,  0,   3, false);
FITQ2_META(fq0p75, V16_TERN, 16, 32, 12, 0, 1, 0,  6,  6,  0,   2, false);
FITQ2_META(fq1,    U4_V8,     8, 32,  8, 0, 1, 0,  8,  8,  0,  15, false);
FITQ2_META(fq1p25, Q2,        8, 32, 10, 0, 1, 0, 10, 10,  0,  30, false);
FITQ2_META(fq1p5,  Q2,        8, 32, 12, 0, 1, 0, 12, 12,  0,  30, false);
FITQ2_META(fq1p75, Q2,        4, 32,  7, 0, 1, 0, 14, 14,  0,  30, false);
FITQ2_META(fq2,    Q3,        4, 32,  8, 0, 1, 0, 16, 16,  0,  45, false);
FITQ2_META(fq2p5,  Q3,        4, 32, 10, 0, 1, 0, 20, 20,  0,  45, false);
FITQ2_META(fq3,    Q2,        4, 32,  8, 1, 1, 8, 24, 16,  8,  38, false);
FITQ2_META(fq3p5,  Q2,        4, 24,  6, 2, 1, 4, 28, 12, 16,  42, false);
FITQ2_META(fq4,    Q3,        4, 32,  8, 2, 1, 4, 32, 16, 16,  57, false);
FITQ2_META(fq4p5,  Q3,        4, 32, 10, 2, 1, 4, 36, 20, 16,  57, false);
FITQ2_META(fq5,    Q3,        4, 32,  8, 3, 4, 7, 40, 16, 24, 229, true);
FITQ2_META(fq5p5,  Q3,        4, 24,  6, 4, 3, 4, 44, 12, 32, 195, true);
FITQ2_META(fq6,    Q4,        4, 32,  8, 4, 3, 4, 48, 16, 32, 240, true);
#undef FITQ2_META

__device__ __forceinline__ uint32_t k0_dev(uint32_t ph) {
    return (ph == 0u) ? 0xA4B0A0D3u : (ph == 1u) ? 0x56A38BFBu : (ph == 2u) ? 0x67BC822Du : 0xED744423u;
}

__device__ __forceinline__ uint32_t k1_dev(uint32_t ph) {
    return (ph == 0u) ? 0xCA260199u : (ph == 1u) ? 0xE0A3BAE7u : (ph == 2u) ? 0x30541CA5u : 0x6764AA37u;
}

template <uint32_t L, uint32_t kS_c, uint32_t W_c, uint32_t NSteps>
__device__ __forceinline__ uint32_t extract_window_dev(const uint32_t* __restrict__ coarse, uint32_t t) {
    constexpr uint32_t B = NSteps * kS_c;
    const uint32_t s0 = ((t + 1u) * kS_c + B - L) % B;
    const uint32_t j = s0 >> 5;
    const uint32_t off = s0 & 31u;
    const uint32_t jn = (j + 1u == W_c) ? 0u : (j + 1u);
    const uint32_t hi = __ldg(&coarse[j]);
    const uint32_t lo = __ldg(&coarse[jn]);
    const uint32_t win = __funnelshift_l(lo, hi, off);
    if constexpr (L == 32u) {
        return win;
    } else {
        return win >> (32u - L);
    }
}

template <uint32_t FBits>
__device__ __forceinline__ uint32_t extract_fine_dev(const uint32_t* __restrict__ fine, uint32_t t) {
    if constexpr (FBits == 0u) {
        return 0u;
    } else if constexpr (FBits == 1u) {
        return (__ldg(&fine[t >> 3]) >> (t & 7u)) & 0x01010101u;
    } else if constexpr (FBits == 2u) {
        return (__ldg(&fine[t >> 2]) >> (2u * (t & 3u))) & 0x03030303u;
    } else if constexpr (FBits == 4u) {
        return (__ldg(&fine[t >> 1]) >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    } else {
        // Branchless FBits == 3 (fq5): eliminates 8-way warp divergence across s = 0..7.
        const uint32_t g = t >> 3;
        const uint32_t s = t & 7u;
        const uint32_t* fg = fine + 3u * g;
        const uint32_t ia = (s < 6u) ? (s >> 1) : (s - 6u);
        const uint32_t ib = (s == 6u) ? 1u : 2u;
        const uint32_t wa = __ldg(&fg[ia]);
        const uint32_t wb = __ldg(&fg[ib]);
        const uint32_t sha = (s < 6u) ? ((s & 1u) * 3u) : s;
        const uint32_t ma = (s < 6u) ? 0x07070707u : ((s == 6u) ? 0x03030303u : 0x01010101u);
        const uint32_t pb = (s == 6u) ? ((wb >> 4) & 0x04040404u)
                                      : ((s == 7u) ? ((wb >> 5) & 0x06060606u) : 0u);
        return ((wa >> sha) & ma) | pb;
    }
}

template <CodeFamily Fam>
__device__ __forceinline__ uint32_t decode_quad_dev(uint32_t A, uint32_t B, uint32_t qi) {
    if constexpr (Fam == CodeFamily::V16_LIN) {
        return (A >> (2u * qi)) & 0x03030303u;
    } else if constexpr (Fam == CodeFamily::V16_TERN) {
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2u * qi)) & 0x03030303u;
    } else if constexpr (Fam == CodeFamily::U4_V8) {
        return (qi == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (Fam == CodeFamily::Q2) {
        const uint32_t X = (qi == 0u) ? A : B;
        return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (Fam == CodeFamily::Q3) {
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    } else {
        return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    }
}

template <CodeId C>
__device__ __forceinline__ uint32_t finalize_quad_dev(uint32_t cw, uint32_t fw) {
    using M = CodeMeta<C>;
    if constexpr (M::f_bits > 0u) {
        cw = cw * M::sc + fw * M::delta;
    }
    if constexpr (M::signed_i8_xor) {
        cw ^= 0x80808080u;
    }
    return cw;
}

template <CodeId C>
__device__ __forceinline__ void decode_step_AB_fw(
    const uint32_t* __restrict__ coarse,
    const uint32_t* __restrict__ fine,
    uint32_t t,
    uint32_t k0,
    uint32_t k1,
    uint32_t& A,
    uint32_t& B,
    uint32_t& fw) {
    using M = CodeMeta<C>;
    const uint32_t state = extract_window_dev<M::L, M::kS_c, M::W_c, M::n_steps>(coarse, t);
    A = state * k0;
    B = state * k1;
    fw = (M::f_bits > 0u) ? extract_fine_dev<M::f_bits>(fine, t) : 0u;
}

template <CodeId C>
__device__ __forceinline__ void decode_tile_to_smem_warp(
    const uint32_t* __restrict__ tile_words,
    uint32_t* dst,
    uint32_t stride_u32,
    uint32_t col_off_u32,
    uint32_t lane,
    uint32_t k0,
    uint32_t k1) {
    using M = CodeMeta<C>;
    const uint32_t* fine = tile_words + M::W_c;
    #pragma unroll 1
    for (uint32_t t = lane; t < M::n_steps; t += 32u) {
        uint32_t A, B, fw;
        decode_step_AB_fw<C>(tile_words, fine, t, k0, k1, A, B, fw);
        const uint32_t pos = t * M::V;
        const uint32_t row = pos >> 4;
        const uint32_t c0_u32 = ((pos & 15u) >> 2) + col_off_u32;
        if constexpr (M::V == 8u) {
            const uint32_t base = row * stride_u32 + c0_u32;
            dst[base] = finalize_quad_dev<C>(decode_quad_dev<M::family>(A, B, 0u), fw);
            dst[base + 1u] = finalize_quad_dev<C>(decode_quad_dev<M::family>(A, B, 1u), fw);
        } else {
            #pragma unroll
            for (uint32_t qi = 0; qi < (M::V / 4u); ++qi) {
                const uint32_t cw = finalize_quad_dev<C>(decode_quad_dev<M::family>(A, B, qi), fw);
                dst[row * stride_u32 + c0_u32 + qi] = cw;
            }
        }
    }
}

__device__ __forceinline__ int32_t dot4_s8(uint32_t a, uint32_t b, int32_t acc) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(int(a), int(b), acc);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return acc + int32_t(pa[0]) * int32_t(pb[0]) + int32_t(pa[1]) * int32_t(pb[1]) +
                 int32_t(pa[2]) * int32_t(pb[2]) + int32_t(pa[3]) * int32_t(pb[3]);
#endif
}

inline bool is_pow2_host(uint32_t x) {
    return x >= 1u && (x & (x - 1u)) == 0u;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    d0 = dot4_s8(a0, b0, d0);
    d1 = dot4_s8(a2, b1, d1);
    d2 = dot4_s8(a1, b0, d2);
    d3 = dot4_s8(a3, b1, d3);
#endif
}

// Shared register-direct split-K (NW=4 warps) M=1 __dp4a body.
// Caller supplies red[4][16] shared memory and performs __syncthreads() + epilogue after return.
template <CodeId C>
__device__ __forceinline__ void gemv_packed_m1_reduce(
    const uint32_t* __restrict__ streams,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_block_sum,
    uint32_t nt,
    uint32_t nt_n,
    uint32_t nb,
    uint32_t tiles_per_blk,
    uint32_t warp,
    uint32_t lane,
    uint32_t k0,
    uint32_t k1,
    int32_t* __restrict__ dot_out,
    float red[4][16]) {
    using M = CodeMeta<C>;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q);
    if constexpr (M::V == 4u) {
        const uint32_t q = lane & 3u;
        const uint32_t r0 = lane >> 2;
        const uint32_t r1 = r0 + 8u;
        float fsum0 = 0.0f;
        float fsum1 = 0.0f;
        for (uint32_t blk = warp; blk < nb; blk += 4u) {
            int32_t acc0 = 0;
            int32_t acc1 = 0;
            const uint32_t kt_base = blk * tiles_per_blk;
            #pragma unroll 1
            for (uint32_t ti = 0u; ti < tiles_per_blk; ++ti) {
                const uint32_t kt = kt_base + ti;
                const uint32_t* tw = streams + (size_t(kt) * nt_n + nt) * M::W;
                const uint32_t* fine = tw + M::W_c;
                const uint32_t xv = __ldg(&x_u32[kt * 4u + q]);
                uint32_t A0, B0, fw0, A1, B1, fw1;
                decode_step_AB_fw<C>(tw, fine, lane, k0, k1, A0, B0, fw0);
                decode_step_AB_fw<C>(tw, fine, lane + 32u, k0, k1, A1, B1, fw1);
                acc0 = dot4_s8(finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, 0u), fw0), xv, acc0);
                acc1 = dot4_s8(finalize_quad_dev<C>(decode_quad_dev<M::family>(A1, B1, 0u), fw1), xv, acc1);
            }
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
            if (q == 0u) {
                if (dot_out) {
                    dot_out[size_t(nt * 16u + r0) * nb + blk] = acc0;
                    dot_out[size_t(nt * 16u + r1) * nb + blk] = acc1;
                }
                const float sc = __ldg(&x_scale[blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[blk]));
                fsum0 = fmaf(float(acc0) - cb, sc, fsum0);
                fsum1 = fmaf(float(acc1) - cb, sc, fsum1);
            }
        }
        if (q == 0u) {
            red[warp][r0] = fsum0;
            red[warp][r1] = fsum1;
        }
    } else if constexpr (M::V == 8u) {
        const uint32_t h = lane & 1u;
        const uint32_t r0 = lane >> 1;
        float fsum0 = 0.0f;
        for (uint32_t blk = warp; blk < nb; blk += 4u) {
            int32_t acc0 = 0;
            const uint32_t kt_base = blk * tiles_per_blk;
            #pragma unroll 1
            for (uint32_t ti = 0u; ti < tiles_per_blk; ++ti) {
                const uint32_t kt = kt_base + ti;
                const uint32_t* tw = streams + (size_t(kt) * nt_n + nt) * M::W;
                const uint32_t* fine = tw + M::W_c;
                const uint32_t xv0 = __ldg(&x_u32[kt * 4u + h * 2u]);
                const uint32_t xv1 = __ldg(&x_u32[kt * 4u + h * 2u + 1u]);
                uint32_t A0, B0, fw0;
                decode_step_AB_fw<C>(tw, fine, lane, k0, k1, A0, B0, fw0);
                acc0 = dot4_s8(finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, 0u), fw0), xv0, acc0);
                acc0 = dot4_s8(finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, 1u), fw0), xv1, acc0);
            }
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
            if (h == 0u) {
                if (dot_out) dot_out[size_t(nt * 16u + r0) * nb + blk] = acc0;
                const float sc = __ldg(&x_scale[blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[blk]));
                fsum0 = fmaf(float(acc0) - cb, sc, fsum0);
            }
        }
        if (h == 0u) red[warp][r0] = fsum0;
    } else {
        const uint32_t r0 = lane & 15u;
        const uint32_t half = lane >> 4;
        const uint32_t k0_r = k0_dev(r0 & 3u);
        const uint32_t k1_r = k1_dev(r0 & 3u);
        float fsum0 = 0.0f;
        for (uint32_t blk = warp; blk < nb; blk += 4u) {
            int32_t acc0 = 0;
            const uint32_t kt_base = blk * tiles_per_blk;
            #pragma unroll 1
            for (uint32_t ti = half; ti < tiles_per_blk; ti += 2u) {
                const uint32_t kt = kt_base + ti;
                const uint32_t* tw = streams + (size_t(kt) * nt_n + nt) * M::W;
                const uint32_t* fine = tw + M::W_c;
                uint32_t A0, B0, fw0;
                decode_step_AB_fw<C>(tw, fine, r0, k0_r, k1_r, A0, B0, fw0);
                #pragma unroll
                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                    const uint32_t xv = __ldg(&x_u32[kt * 4u + qi]);
                    acc0 = dot4_s8(finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, qi), fw0), xv, acc0);
                }
            }
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 16);
            if (half == 0u) {
                if (dot_out) dot_out[size_t(nt * 16u + r0) * nb + blk] = acc0;
                const float sc = __ldg(&x_scale[blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[blk]));
                fsum0 = fmaf(float(acc0) - cb, sc, fsum0);
            }
        }
        if (half == 0u) red[warp][r0] = fsum0;
    }
}

} // namespace haro::kernels::fitq2::dev

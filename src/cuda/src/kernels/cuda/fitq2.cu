// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2.cu - Phase 1b zero-spill, high-throughput FITQ 2.0 CUDA kernels:
//   1. k_fitq2_rot_quant_a8        (fused sign_in + Sylvester FWHT + block-b_a8 ties-to-even INT8 quant)
//   2. k_fitq2_gemv_packed_m1/m4   (register-direct __dp4a + intra-CTA split-K NW=4, 0 B stack, 0 weight smem!)
//   3. k_fitq2_gemm_imma_packed_a8 (BM=64, BN=32, 4x MMA/tile, uint4 A loads, stride-9 conflict-free sw, 0 B stack!)
//   4. k_fitq2_unrot_out           (normalized Sylvester FWHT + out_signs in FP32)
//   + plain8 m1/m4 dp4a & BM=64/BN=32 IMMA variants.

#include "haro/kernels/fitq2.hpp"
#include "fitq2_decode_dev.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace haro::kernels::fitq2 {
namespace {

using haro::fitq2::CodeFamily;
using haro::fitq2::CodeId;
using dev::CodeMeta;
using dev::k0_dev;
using dev::k1_dev;
using dev::decode_quad_dev;
using dev::finalize_quad_dev;
using dev::decode_step_AB_fw;
using dev::decode_tile_to_smem_warp;
using dev::dot4_s8;
using dev::is_pow2_host;
using dev::mma_m16n8k32_s8;
using dev::gemv_packed_m1_reduce;

// ---- Kernel 1a: Warp-parallel register-only rot_quant_a8 (rot_in == 128 && b_a8 == 128, 0 smem, 0 sync!) ----
__global__ __launch_bounds__(128, 8)
void k_fitq2_rot_quant_a8_128(
    const float* __restrict__ x,
    const uint32_t* __restrict__ in_signs,
    uint32_t k,
    uint32_t nb,
    float* __restrict__ x_rot_out,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ x_scale_out,
    int32_t* __restrict__ x_block_sum_out) {
    constexpr float kInv = 0.08838834764831845f; // rsqrtf(128.0f)
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk = blockIdx.x * 4u + warp;
    if (blk >= nb) return;
    const uint32_t row = blockIdx.y;
    const uint32_t base = blk * 128u;
    const float4 xv = __ldg(reinterpret_cast<const float4*>(x + size_t(row) * k + base) + lane);
    float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;

    if (in_signs) {
        const uint32_t sw = __ldg(&in_signs[(base + lane * 4u) >> 5]);
        const uint32_t sb = (sw >> ((lane & 7u) * 4u)) & 0xFu;
        if (sb & 1u) v0 = -v0;
        if (sb & 2u) v1 = -v1;
        if (sb & 4u) v2 = -v2;
        if (sb & 8u) v3 = -v3;
    }

    // Sylvester FWHT-128: h=1 and h=2 purely inside lane registers
    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }

    // h=4, 8, 16, 32, 64 via warp shuffles (0 shared mem, 0 __syncthreads)
    #pragma unroll
    for (int bit = 0; bit < 5; ++bit) {
        const uint32_t mask = 1u << bit;
        const bool hi = (lane & mask) != 0u;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }

    v0 *= kInv; v1 *= kInv; v2 *= kInv; v3 *= kInv;
    if (x_rot_out) {
        reinterpret_cast<float4*>(x_rot_out + size_t(row) * k + base)[lane] = make_float4(v0, v1, v2, v3);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    amax = fmaxf(amax, 1e-8f);

    const float s_inv = 127.0f / amax;
    const float scale = amax / 127.0f;
    int32_t q0 = __float2int_rn(v0 * s_inv);
    int32_t q1 = __float2int_rn(v1 * s_inv);
    int32_t q2 = __float2int_rn(v2 * s_inv);
    int32_t q3 = __float2int_rn(v3 * s_inv);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);

    const uint32_t qp = (uint32_t(q0) & 0xFFu) |
                        ((uint32_t(q1) & 0xFFu) << 8) |
                        ((uint32_t(q2) & 0xFFu) << 16) |
                        ((uint32_t(q3) & 0xFFu) << 24);
    reinterpret_cast<uint32_t*>(x_q_out + size_t(row) * k + base)[lane] = qp;

    int32_t tot = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, o);
    if (lane == 0u) {
        x_scale_out[size_t(row) * nb + blk] = scale;
        x_block_sum_out[size_t(row) * nb + blk] = tot;
    }
}

// ---- Kernel 1b: General Fused sign_in + normalized Sylvester FWHT + block-b_a8 ties-to-even A8 quant ----
__global__ __launch_bounds__(256, 4)
void k_fitq2_rot_quant_a8(
    const float* __restrict__ x,
    const uint32_t* __restrict__ in_signs,
    uint32_t k,
    uint32_t rot_in,
    uint32_t b_a8,
    float* __restrict__ x_rot_out,
    int8_t* __restrict__ x_q_out,
    float* __restrict__ x_scale_out,
    int32_t* __restrict__ x_block_sum_out) {
    extern __shared__ float smem[];
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const float* xrow = x + size_t(row) * k;
    int8_t* qrow = x_q_out + size_t(row) * k;
    const uint32_t nb = k / b_a8;

    if (rot_in > 1u) {
        const float inv = rsqrtf(float(rot_in));
        for (uint32_t base = 0u; base < k; base += rot_in) {
            for (uint32_t i = t; i < rot_in; i += blockDim.x) {
                float v = xrow[base + i];
                if (in_signs && ((in_signs[(base + i) >> 5] >> ((base + i) & 31u)) & 1u)) v = -v;
                smem[i] = v;
            }
            __syncthreads();
            for (uint32_t h = 1u; h < rot_in; h <<= 1) {
                const uint32_t half = rot_in >> 1;
                for (uint32_t idx = t; idx < half; idx += blockDim.x) {
                    const uint32_t grp = idx / h;
                    const uint32_t j = idx - grp * h;
                    const uint32_t p0 = grp * (2u * h) + j;
                    const uint32_t p1 = p0 + h;
                    const float a = smem[p0];
                    const float b = smem[p1];
                    smem[p0] = a + b;
                    smem[p1] = a - b;
                }
                __syncthreads();
            }
            if (x_rot_out) {
                for (uint32_t i = t; i < rot_in; i += blockDim.x) {
                    x_rot_out[size_t(row) * k + base + i] = smem[i] * inv;
                }
            }
            if (rot_in >= b_a8) {
                for (uint32_t sub = 0u; sub < rot_in; sub += b_a8) {
                    const uint32_t blk = (base + sub) / b_a8;
                    float local_max = 0.0f;
                    for (uint32_t i = t; i < b_a8; i += blockDim.x) {
                        const float av = fabsf(smem[sub + i] * inv);
                        if (av > local_max) local_max = av;
                    }
                    float* rbuf = smem + rot_in;
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, o));
                    if ((t & 31u) == 0u) rbuf[t >> 5] = local_max;
                    __syncthreads();
                    if (t < 32u) {
                        float v = (t < (blockDim.x >> 5)) ? rbuf[t] : 0.0f;
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
                        if (t == 0u) rbuf[0] = fmaxf(v, 1e-8f);
                    }
                    __syncthreads();
                    const float amax = rbuf[0];
                    const float s_inv = 127.0f / amax;
                    const float scale = amax / 127.0f;
                    int32_t local_sum = 0;
                    for (uint32_t i = t; i < b_a8; i += blockDim.x) {
                        const float xr = smem[sub + i] * inv;
                        int32_t qi = __float2int_rn(xr * s_inv);
                        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
                        qrow[base + sub + i] = static_cast<int8_t>(qi);
                        local_sum += qi;
                    }
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, o);
                    int32_t* isum = reinterpret_cast<int32_t*>(rbuf + 8u);
                    if ((t & 31u) == 0u) isum[t >> 5] = local_sum;
                    __syncthreads();
                    if (t == 0u) {
                        int32_t tot = 0;
                        const uint32_t nw = blockDim.x >> 5;
                        for (uint32_t w = 0u; w < nw; ++w) tot += isum[w];
                        x_scale_out[size_t(row) * nb + blk] = scale;
                        x_block_sum_out[size_t(row) * nb + blk] = tot;
                    }
                    __syncthreads();
                }
            }
        }
        if (rot_in >= b_a8) return;
    }

    const float* src_row = (rot_in > 1u && x_rot_out) ? (x_rot_out + size_t(row) * k) : xrow;
    float* rbuf = smem + rot_in;
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const uint32_t base = blk * b_a8;
        float local_max = 0.0f;
        for (uint32_t i = t; i < b_a8; i += blockDim.x) {
            const float av = fabsf(src_row[base + i]);
            if (av > local_max) local_max = av;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, o));
        if ((t & 31u) == 0u) rbuf[t >> 5] = local_max;
        __syncthreads();
        if (t < 32u) {
            float v = (t < (blockDim.x >> 5)) ? rbuf[t] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
            if (t == 0u) rbuf[0] = fmaxf(v, 1e-8f);
        }
        __syncthreads();
        const float amax = rbuf[0];
        const float s_inv = 127.0f / amax;
        const float scale = amax / 127.0f;
        int32_t local_sum = 0;
        for (uint32_t i = t; i < b_a8; i += blockDim.x) {
            const float xr = src_row[base + i];
            if (x_rot_out && rot_in == 1u) x_rot_out[size_t(row) * k + base + i] = xr;
            int32_t qi = __float2int_rn(xr * s_inv);
            qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
            qrow[base + i] = static_cast<int8_t>(qi);
            local_sum += qi;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, o);
        int32_t* isum = reinterpret_cast<int32_t*>(rbuf + 8u);
        if ((t & 31u) == 0u) isum[t >> 5] = local_sum;
        __syncthreads();
        if (t == 0u) {
            int32_t tot = 0;
            const uint32_t nw = blockDim.x >> 5;
            for (uint32_t w = 0u; w < nw; ++w) tot += isum[w];
            x_scale_out[size_t(row) * nb + blk] = scale;
            x_block_sum_out[size_t(row) * nb + blk] = tot;
        }
        __syncthreads();
    }
}

// ---- Kernel 2a: Register-direct Packed FITQ 2.0 GEMV (M == 1, intra-CTA Split-K NW=4, 0 B stack!) ----
template <CodeId C>
__global__ __launch_bounds__(128)
void k_fitq2_gemv_packed_m1(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_block_sum,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float unit,
    int32_t* __restrict__ dot_out,
    float* __restrict__ y_rot) {
    using M = CodeMeta<C>;
    __shared__ float red[4][16];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nt = blockIdx.x;
    const uint32_t nt_n = n >> 4;
    const uint32_t nb = k / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t k0 = k0_dev(lane & 3u);
    const uint32_t k1 = k1_dev(lane & 3u);

    gemv_packed_m1_reduce<C>(
        streams, x_q, x_scale, x_block_sum, nt, nt_n, nb, tiles_per_blk,
        warp, lane, k0, k1, dot_out, red);

    __syncthreads();
    if (y_rot && threadIdx.x < 16u) {
        const uint32_t r = threadIdx.x;
        const float tot = (red[0][r] + red[1][r]) + (red[2][r] + red[3][r]);
        const uint32_t row_out = nt * 16u + r;
        y_rot[row_out] = tot * (__ldg(&s_row[row_out]) * unit);
    }
}

// ---- Kernel 2b: Register-direct Packed FITQ 2.0 GEMV (M = 2..4, compile-time unroll, 0 B stack!) ----
template <CodeId C>
__global__ __launch_bounds__(128, 4)
void k_fitq2_gemv_packed_m4(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float unit,
    int32_t* __restrict__ dot_out,
    float* __restrict__ y_rot) {
    using M = CodeMeta<C>;
    __shared__ float red[4][4][16];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nt = blockIdx.x;
    const uint32_t nt_n = n >> 4;
    const uint32_t nb = k / b_a8;
    const uint32_t k_u32 = k >> 2;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q);
    const uint32_t k0 = k0_dev(lane & 3u);
    const uint32_t k1 = k1_dev(lane & 3u);

    if constexpr (M::V == 4u) {
        const uint32_t q = lane & 3u;
        const uint32_t r0 = lane >> 2;
        const uint32_t r1 = r0 + 8u;
        float fsum0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float fsum1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = warp; blk < nb; blk += 4u) {
            int32_t acc0[4] = {0, 0, 0, 0};
            int32_t acc1[4] = {0, 0, 0, 0};
            const uint32_t kt_base = blk * tiles_per_blk;
            #pragma unroll 1
            for (uint32_t ti = 0u; ti < tiles_per_blk; ++ti) {
                const uint32_t kt = kt_base + ti;
                const uint32_t* tw = streams + (size_t(kt) * nt_n + nt) * M::W;
                const uint32_t* fine = tw + M::W_c;
                uint32_t w0;
                {
                    uint32_t A0, B0, fw0;
                    decode_step_AB_fw<C>(tw, fine, lane, k0, k1, A0, B0, fw0);
                    w0 = finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, 0u), fw0);
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    if (mi < m) {
                        const uint32_t xv = __ldg(&x_u32[size_t(mi) * k_u32 + kt * 4u + q]);
                        acc0[mi] = dot4_s8(w0, xv, acc0[mi]);
                    }
                }
                uint32_t w1;
                {
                    uint32_t A1, B1, fw1;
                    decode_step_AB_fw<C>(tw, fine, lane + 32u, k0, k1, A1, B1, fw1);
                    w1 = finalize_quad_dev<C>(decode_quad_dev<M::family>(A1, B1, 0u), fw1);
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    if (mi < m) {
                        const uint32_t xv = __ldg(&x_u32[size_t(mi) * k_u32 + kt * 4u + q]);
                        acc1[mi] = dot4_s8(w1, xv, acc1[mi]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                acc0[mi] += __shfl_xor_sync(0xFFFFFFFFu, acc0[mi], 1);
                acc0[mi] += __shfl_xor_sync(0xFFFFFFFFu, acc0[mi], 2);
                acc1[mi] += __shfl_xor_sync(0xFFFFFFFFu, acc1[mi], 1);
                acc1[mi] += __shfl_xor_sync(0xFFFFFFFFu, acc1[mi], 2);
                if (q == 0u && mi < m) {
                    if (dot_out) {
                        dot_out[(size_t(mi) * n + nt * 16u + r0) * nb + blk] = acc0[mi];
                        dot_out[(size_t(mi) * n + nt * 16u + r1) * nb + blk] = acc1[mi];
                    }
                    const float sc = __ldg(&x_scale[size_t(mi) * nb + blk]);
                    const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mi) * nb + blk]));
                    fsum0[mi] = fmaf(float(acc0[mi]) - cb, sc, fsum0[mi]);
                    fsum1[mi] = fmaf(float(acc1[mi]) - cb, sc, fsum1[mi]);
                }
            }
        }
        if (q == 0u) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                red[mi][warp][r0] = fsum0[mi];
                red[mi][warp][r1] = fsum1[mi];
            }
        }
    } else if constexpr (M::V == 8u) {
        const uint32_t h = lane & 1u;
        const uint32_t r0 = lane >> 1;
        float fsum0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = warp; blk < nb; blk += 4u) {
            int32_t acc0[4] = {0, 0, 0, 0};
            const uint32_t kt_base = blk * tiles_per_blk;
            #pragma unroll 1
            for (uint32_t ti = 0u; ti < tiles_per_blk; ++ti) {
                const uint32_t kt = kt_base + ti;
                const uint32_t* tw = streams + (size_t(kt) * nt_n + nt) * M::W;
                const uint32_t* fine = tw + M::W_c;
                uint32_t A0, B0, fw0;
                decode_step_AB_fw<C>(tw, fine, lane, k0, k1, A0, B0, fw0);
                const uint32_t w0 = finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, 0u), fw0);
                const uint32_t w1 = finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, 1u), fw0);
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    if (mi < m) {
                        const uint32_t xv0 = __ldg(&x_u32[size_t(mi) * k_u32 + kt * 4u + h * 2u]);
                        const uint32_t xv1 = __ldg(&x_u32[size_t(mi) * k_u32 + kt * 4u + h * 2u + 1u]);
                        acc0[mi] = dot4_s8(w0, xv0, acc0[mi]);
                        acc0[mi] = dot4_s8(w1, xv1, acc0[mi]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                acc0[mi] += __shfl_xor_sync(0xFFFFFFFFu, acc0[mi], 1);
                if (h == 0u && mi < m) {
                    if (dot_out) dot_out[(size_t(mi) * n + nt * 16u + r0) * nb + blk] = acc0[mi];
                    const float sc = __ldg(&x_scale[size_t(mi) * nb + blk]);
                    const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mi) * nb + blk]));
                    fsum0[mi] = fmaf(float(acc0[mi]) - cb, sc, fsum0[mi]);
                }
            }
        }
        if (h == 0u) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) red[mi][warp][r0] = fsum0[mi];
        }
    } else {
        const uint32_t r0 = lane & 15u;
        const uint32_t half = lane >> 4;
        const uint32_t k0_r = k0_dev(r0 & 3u);
        const uint32_t k1_r = k1_dev(r0 & 3u);
        float fsum0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t blk = warp; blk < nb; blk += 4u) {
            int32_t acc0[4] = {0, 0, 0, 0};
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
                    const uint32_t wq = finalize_quad_dev<C>(decode_quad_dev<M::family>(A0, B0, qi), fw0);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (mi < m) {
                            const uint32_t xv = __ldg(&x_u32[size_t(mi) * k_u32 + kt * 4u + qi]);
                            acc0[mi] = dot4_s8(wq, xv, acc0[mi]);
                        }
                    }
                }
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                acc0[mi] += __shfl_xor_sync(0xFFFFFFFFu, acc0[mi], 16);
                if (half == 0u && mi < m) {
                    if (dot_out) dot_out[(size_t(mi) * n + nt * 16u + r0) * nb + blk] = acc0[mi];
                    const float sc = __ldg(&x_scale[size_t(mi) * nb + blk]);
                    const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mi) * nb + blk]));
                    fsum0[mi] = fmaf(float(acc0[mi]) - cb, sc, fsum0[mi]);
                }
            }
        }
        if (half == 0u) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) red[mi][warp][r0] = fsum0[mi];
        }
    }

    __syncthreads();
    if (y_rot && threadIdx.x < 64u) {
        const uint32_t r = threadIdx.x & 15u;
        const uint32_t mi = threadIdx.x >> 4;
        if (mi < m) {
            const float tot = (red[mi][0][r] + red[mi][1][r]) + (red[mi][2][r] + red[mi][3][r]);
            const uint32_t row_out = nt * 16u + r;
            y_rot[size_t(mi) * n + row_out] = tot * (__ldg(&s_row[row_out]) * unit);
        }
    }
}

// ---- Kernel 2c: Register-direct Packed FITQ 2.0 GEMV (M = 5..8, V == 4 only, 2-row-half x 2-way Split-K, 0 B stack!) ----
template <CodeId C>
__global__ __launch_bounds__(128, 4)
void k_fitq2_gemv_packed_m8(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float unit,
    int32_t* __restrict__ dot_out,
    float* __restrict__ y_rot) {
    using M = CodeMeta<C>;
    static_assert(M::V == 4u, "k_fitq2_gemv_packed_m8 requires V == 4");
    __shared__ float red[2][8][16];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_r = warp & 1u;  // 0: rows 0..7, 1: rows 8..15
    const uint32_t warp_k = warp >> 1;  // 0 or 1: 2-way Split-K across b_a8 blocks
    const uint32_t q = lane & 3u;
    const uint32_t r = (lane >> 2) + (warp_r * 8u);
    const uint32_t t_step = lane + (warp_r * 32u);
    const uint32_t nt = blockIdx.x;
    const uint32_t nt_n = n >> 4;
    const uint32_t nb = k / b_a8;
    const uint32_t k_u32 = k >> 2;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q);
    const uint32_t k0 = k0_dev(q);
    const uint32_t k1 = k1_dev(q);

    float fsum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t blk = warp_k; blk < nb; blk += 2u) {
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t kt_base = blk * tiles_per_blk;
        #pragma unroll 1
        for (uint32_t ti = 0u; ti < tiles_per_blk; ++ti) {
            const uint32_t kt = kt_base + ti;
            const uint32_t* tw = streams + (size_t(kt) * nt_n + nt) * M::W;
            const uint32_t* fine = tw + M::W_c;
            uint32_t w;
            {
                uint32_t A, B, fw;
                decode_step_AB_fw<C>(tw, fine, t_step, k0, k1, A, B, fw);
                w = finalize_quad_dev<C>(decode_quad_dev<M::family>(A, B, 0u), fw);
            }
            const uint32_t k_off = kt * 4u + q;
            #pragma unroll
            for (uint32_t mi = 0u; mi < 8u; ++mi) {
                if (mi < m) {
                    const uint32_t xv = __ldg(&x_u32[size_t(mi) * k_u32 + k_off]);
                    acc[mi] = dot4_s8(w, xv, acc[mi]);
                }
            }
        }
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            int32_t v = acc[mi];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            if (q == 0u && mi < m) {
                if (dot_out) {
                    dot_out[(size_t(mi) * n + nt * 16u + r) * nb + blk] = v;
                }
                const size_t sb_idx = size_t(mi) * nb + blk;
                const float sc = __ldg(&x_scale[sb_idx]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[sb_idx]));
                fsum[mi] = fmaf(float(v) - cb, sc, fsum[mi]);
            }
        }
    }
    if (q == 0u) {
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            red[warp_k][mi][r] = fsum[mi];
        }
    }

    __syncthreads();
    if (y_rot) {
        const uint32_t er = threadIdx.x & 15u;
        const uint32_t mi = threadIdx.x >> 4;
        if (mi < m) {
            const float tot = red[0][mi][er] + red[1][mi][er];
            const uint32_t row_out = nt * 16u + er;
            y_rot[size_t(mi) * n + row_out] = tot * (__ldg(&s_row[row_out]) * unit);
        }
    }
}

// ---- Kernel 3: Packed FITQ 2.0 IMMA GEMM (BM=64, BN=32, 4 warps 2x2, stride-9 sw, uint4 A loads!) ----
template <CodeId C>
__global__ __launch_bounds__(128, 4)
void k_fitq2_gemm_imma_packed_a8(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float unit,
    float* __restrict__ y_rot) {
    using M = CodeMeta<C>;
    __shared__ uint32_t sx[64][9];
    __shared__ uint32_t sw[2][16][9];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_n = warp >> 1; // 0 or 1
    const uint32_t warp_m = warp & 1u; // 0 or 1
    const uint32_t g = lane >> 2;      // 0..7
    const uint32_t t = lane & 3u;      // 0..3

    const uint32_t m_base = blockIdx.y * 64u;
    const uint32_t nt0 = blockIdx.x * 2u;
    const uint32_t nt_n = n >> 4;
    const uint32_t nb = k / b_a8;
    const uint32_t b_step = (b_a8 >= 32u) ? 32u : 16u;

    const uint32_t k0_inv = k0_dev(lane & 3u);
    const uint32_t k1_inv = k1_dev(lane & 3u);

    const uint32_t wm_row0 = warp_m * 32u;
    const uint32_t nt_my = nt0 + warp_n;
    const bool do_mma = (nt_my < nt_n) && ((m_base + wm_row0) < m);
    const uint32_t nt_dec = nt0 + warp_n;
    const uint32_t kt_off = warp_m;

    float fsum0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0u; blk < nb; ++blk) {
        int32_t d0[4] = {0, 0, 0, 0};
        int32_t d1[4] = {0, 0, 0, 0};
        int32_t d2[4] = {0, 0, 0, 0};
        int32_t d3[4] = {0, 0, 0, 0};
        const uint32_t k_blk_start = blk * b_a8;

        for (uint32_t ko = 0u; ko < b_a8; ko += b_step) {
            const uint32_t k0 = k_blk_start + ko;
            // 1 vectorized uint4 (16 B) load per thread into sx[64][9]
            const uint32_t sr = tid >> 1;          // 0..63
            const uint32_t sc4 = (tid & 1u) * 4u;  // 0 or 4
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if ((m_base + sr) < m && (sc4 == 0u || b_step == 32u)) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_q + size_t(m_base + sr) * k + k0 + sc4 * 4u));
            }
            sx[sr][sc4 + 0u] = xv.x;
            sx[sr][sc4 + 1u] = xv.y;
            sx[sr][sc4 + 2u] = xv.z;
            sx[sr][sc4 + 3u] = xv.w;

            // Each of the 4 warps decodes EXACTLY ONE 16x16 FITQ tile!
            if (nt_dec < nt_n) {
                if (kt_off == 0u || b_step == 32u) {
                    const uint32_t kt = (k0 >> 4) + kt_off;
                    decode_tile_to_smem_warp<C>(
                        streams + (size_t(kt) * nt_n + nt_dec) * M::W,
                        &sw[warp_n][0][0], 9u, kt_off * 4u, lane, k0_inv, k1_inv);
                } else {
                    for (uint32_t i = lane; i < 64u; i += 32u) {
                        sw[warp_n][i >> 2][4u + (i & 3u)] = 0u;
                    }
                }
            }
            __syncthreads();

            if (do_mma) {
                const uint32_t b00 = sw[warp_n][g][t];
                const uint32_t b01 = sw[warp_n][g][t + 4u];
                const uint32_t b10 = sw[warp_n][g + 8u][t];
                const uint32_t b11 = sw[warp_n][g + 8u][t + 4u];
                {
                    const uint32_t a0 = sx[wm_row0 + g][t];
                    const uint32_t a1 = sx[wm_row0 + g + 8u][t];
                    const uint32_t a2 = sx[wm_row0 + g][t + 4u];
                    const uint32_t a3 = sx[wm_row0 + g + 8u][t + 4u];
                    mma_m16n8k32_s8(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k32_s8(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
                }
                {
                    const uint32_t a0 = sx[wm_row0 + 16u + g][t];
                    const uint32_t a1 = sx[wm_row0 + 24u + g][t];
                    const uint32_t a2 = sx[wm_row0 + 16u + g][t + 4u];
                    const uint32_t a3 = sx[wm_row0 + 24u + g][t + 4u];
                    mma_m16n8k32_s8(d2[0], d2[1], d2[2], d2[3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k32_s8(d3[0], d3[1], d3[2], d3[3], a0, a1, a2, a3, b10, b11);
                }
            }
            __syncthreads();
        }

        if (do_mma) {
            const uint32_t mr0 = m_base + wm_row0 + g;
            const uint32_t mr1 = mr0 + 8u;
            const uint32_t mr2 = mr0 + 16u;
            const uint32_t mr3 = mr0 + 24u;
            if (mr0 < m) {
                const float sc = __ldg(&x_scale[size_t(mr0) * nb + blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mr0) * nb + blk]));
                fsum0[0] = fmaf(float(d0[0]) - cb, sc, fsum0[0]);
                fsum0[1] = fmaf(float(d0[1]) - cb, sc, fsum0[1]);
                fsum1[0] = fmaf(float(d1[0]) - cb, sc, fsum1[0]);
                fsum1[1] = fmaf(float(d1[1]) - cb, sc, fsum1[1]);
            }
            if (mr1 < m) {
                const float sc = __ldg(&x_scale[size_t(mr1) * nb + blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mr1) * nb + blk]));
                fsum0[2] = fmaf(float(d0[2]) - cb, sc, fsum0[2]);
                fsum0[3] = fmaf(float(d0[3]) - cb, sc, fsum0[3]);
                fsum1[2] = fmaf(float(d1[2]) - cb, sc, fsum1[2]);
                fsum1[3] = fmaf(float(d1[3]) - cb, sc, fsum1[3]);
            }
            if (mr2 < m) {
                const float sc = __ldg(&x_scale[size_t(mr2) * nb + blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mr2) * nb + blk]));
                fsum2[0] = fmaf(float(d2[0]) - cb, sc, fsum2[0]);
                fsum2[1] = fmaf(float(d2[1]) - cb, sc, fsum2[1]);
                fsum3[0] = fmaf(float(d3[0]) - cb, sc, fsum3[0]);
                fsum3[1] = fmaf(float(d3[1]) - cb, sc, fsum3[1]);
            }
            if (mr3 < m) {
                const float sc = __ldg(&x_scale[size_t(mr3) * nb + blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mr3) * nb + blk]));
                fsum2[2] = fmaf(float(d2[2]) - cb, sc, fsum2[2]);
                fsum2[3] = fmaf(float(d2[3]) - cb, sc, fsum2[3]);
                fsum3[2] = fmaf(float(d3[2]) - cb, sc, fsum3[2]);
                fsum3[3] = fmaf(float(d3[3]) - cb, sc, fsum3[3]);
            }
        }
    }

    if (!do_mma) return;
    const uint32_t n_base = nt_my * 16u;
    const uint32_t nc0 = n_base + 2u * t;
    const uint32_t nc1 = nc0 + 1u;
    const uint32_t nc2 = nc0 + 8u;
    const uint32_t nc3 = nc1 + 8u;
    const float s0 = __ldg(&s_row[nc0]) * unit;
    const float s1 = __ldg(&s_row[nc1]) * unit;
    const float s2 = __ldg(&s_row[nc2]) * unit;
    const float s3 = __ldg(&s_row[nc3]) * unit;
    const uint32_t mr0 = m_base + wm_row0 + g;
    const uint32_t mr1 = mr0 + 8u;
    const uint32_t mr2 = mr0 + 16u;
    const uint32_t mr3 = mr0 + 24u;
    if (mr0 < m) {
        y_rot[size_t(mr0) * n + nc0] = fsum0[0] * s0;
        y_rot[size_t(mr0) * n + nc1] = fsum0[1] * s1;
        y_rot[size_t(mr0) * n + nc2] = fsum1[0] * s2;
        y_rot[size_t(mr0) * n + nc3] = fsum1[1] * s3;
    }
    if (mr1 < m) {
        y_rot[size_t(mr1) * n + nc0] = fsum0[2] * s0;
        y_rot[size_t(mr1) * n + nc1] = fsum0[3] * s1;
        y_rot[size_t(mr1) * n + nc2] = fsum1[2] * s2;
        y_rot[size_t(mr1) * n + nc3] = fsum1[3] * s3;
    }
    if (mr2 < m) {
        y_rot[size_t(mr2) * n + nc0] = fsum2[0] * s0;
        y_rot[size_t(mr2) * n + nc1] = fsum2[1] * s1;
        y_rot[size_t(mr2) * n + nc2] = fsum3[0] * s2;
        y_rot[size_t(mr2) * n + nc3] = fsum3[1] * s3;
    }
    if (mr3 < m) {
        y_rot[size_t(mr3) * n + nc0] = fsum2[2] * s0;
        y_rot[size_t(mr3) * n + nc1] = fsum2[3] * s1;
        y_rot[size_t(mr3) * n + nc2] = fsum3[2] * s2;
        y_rot[size_t(mr3) * n + nc3] = fsum3[3] * s3;
    }
}

// ---- Kernel 3b: Narrow M<=16 Packed FITQ 2.0 IMMA GEMM (BM=16, BN=32, 2xN x 2xK Split-K, 0 B stack!) ----
// Zero __syncthreads() inside the K loop -> deadlock-free even for odd nb; only 1 final CTA barrier!
template <CodeId C>
__global__ __launch_bounds__(128, 4)
void k_fitq2_gemm_imma_packed_m16(
    const uint32_t* __restrict__ streams,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float unit,
    float* __restrict__ y_rot) {
    using M = CodeMeta<C>;
    __shared__ uint32_t sw[4][16][9];
    __shared__ float red[2][16][16];

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_n = warp >> 1; // 0 or 1 (2 x 16 = 32 output cols)
    const uint32_t warp_k = warp & 1u; // 0 or 1 (2-way Split-K across b_a8 blocks)
    const uint32_t g = lane >> 2;      // 0..7
    const uint32_t t = lane & 3u;      // 0..3

    const uint32_t nt_my = blockIdx.x * 2u + warp_n;
    const uint32_t nt_n = n >> 4;
    const uint32_t nb = k / b_a8;
    const uint32_t k_u32 = k >> 2;
    const uint32_t b_step = (b_a8 >= 32u) ? 32u : 16u;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q);
    const uint32_t k0_inv = k0_dev(t);
    const uint32_t k1_inv = k1_dev(t);

    float fsum0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (nt_my < nt_n) {
        const uint32_t mr0 = g;
        const uint32_t mr1 = g + 8u;
        for (uint32_t blk = warp_k; blk < nb; blk += 2u) {
            int32_t d0[4] = {0, 0, 0, 0};
            int32_t d1[4] = {0, 0, 0, 0};
            const uint32_t k_blk_start = blk * b_a8;
            for (uint32_t ko = 0u; ko < b_a8; ko += b_step) {
                const uint32_t k0 = k_blk_start + ko;
                const uint32_t kt0 = k0 >> 4;
                decode_tile_to_smem_warp<C>(
                    streams + (size_t(kt0) * nt_n + nt_my) * M::W,
                    &sw[warp][0][0], 9u, 0u, lane, k0_inv, k1_inv);
                if (b_step == 32u) {
                    decode_tile_to_smem_warp<C>(
                        streams + (size_t(kt0 + 1u) * nt_n + nt_my) * M::W,
                        &sw[warp][0][0], 9u, 4u, lane, k0_inv, k1_inv);
                } else {
                    for (uint32_t i = lane; i < 64u; i += 32u) {
                        sw[warp][i >> 2][4u + (i & 3u)] = 0u;
                    }
                }
                __syncwarp();
                const uint32_t k0_u32 = k0 >> 2;
                const uint32_t a0 = (mr0 < m) ? __ldg(&x_u32[size_t(mr0) * k_u32 + k0_u32 + t]) : 0u;
                const uint32_t a1 = (mr1 < m) ? __ldg(&x_u32[size_t(mr1) * k_u32 + k0_u32 + t]) : 0u;
                const uint32_t a2 = (mr0 < m && b_step == 32u) ? __ldg(&x_u32[size_t(mr0) * k_u32 + k0_u32 + t + 4u]) : 0u;
                const uint32_t a3 = (mr1 < m && b_step == 32u) ? __ldg(&x_u32[size_t(mr1) * k_u32 + k0_u32 + t + 4u]) : 0u;
                const uint32_t b00 = sw[warp][g][t];
                const uint32_t b01 = sw[warp][g][t + 4u];
                const uint32_t b10 = sw[warp][g + 8u][t];
                const uint32_t b11 = sw[warp][g + 8u][t + 4u];
                mma_m16n8k32_s8(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k32_s8(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
                __syncwarp();
            }
            if (mr0 < m) {
                const float sc = __ldg(&x_scale[size_t(mr0) * nb + blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mr0) * nb + blk]));
                fsum0[0] = fmaf(float(d0[0]) - cb, sc, fsum0[0]);
                fsum0[1] = fmaf(float(d0[1]) - cb, sc, fsum0[1]);
                fsum1[0] = fmaf(float(d1[0]) - cb, sc, fsum1[0]);
                fsum1[1] = fmaf(float(d1[1]) - cb, sc, fsum1[1]);
            }
            if (mr1 < m) {
                const float sc = __ldg(&x_scale[size_t(mr1) * nb + blk]);
                const float cb = M::centre_eff * float(__ldg(&x_block_sum[size_t(mr1) * nb + blk]));
                fsum0[2] = fmaf(float(d0[2]) - cb, sc, fsum0[2]);
                fsum0[3] = fmaf(float(d0[3]) - cb, sc, fsum0[3]);
                fsum1[2] = fmaf(float(d1[2]) - cb, sc, fsum1[2]);
                fsum1[3] = fmaf(float(d1[3]) - cb, sc, fsum1[3]);
            }
        }
        if (warp_k == 1u) {
            const uint32_t c0 = 2u * t;
            const uint32_t c1 = c0 + 1u;
            const uint32_t c2 = c0 + 8u;
            const uint32_t c3 = c1 + 8u;
            red[warp_n][mr0][c0] = fsum0[0]; red[warp_n][mr0][c1] = fsum0[1];
            red[warp_n][mr0][c2] = fsum1[0]; red[warp_n][mr0][c3] = fsum1[1];
            red[warp_n][mr1][c0] = fsum0[2]; red[warp_n][mr1][c1] = fsum0[3];
            red[warp_n][mr1][c2] = fsum1[2]; red[warp_n][mr1][c3] = fsum1[3];
        }
    }

    __syncthreads();
    if (warp_k == 0u && nt_my < nt_n) {
        const uint32_t mr0 = g;
        const uint32_t mr1 = g + 8u;
        const uint32_t c0 = 2u * t;
        const uint32_t c1 = c0 + 1u;
        const uint32_t c2 = c0 + 8u;
        const uint32_t c3 = c1 + 8u;
        const uint32_t n_base = nt_my * 16u;
        const float s0 = __ldg(&s_row[n_base + c0]) * unit;
        const float s1 = __ldg(&s_row[n_base + c1]) * unit;
        const float s2 = __ldg(&s_row[n_base + c2]) * unit;
        const float s3 = __ldg(&s_row[n_base + c3]) * unit;
        if (mr0 < m) {
            y_rot[size_t(mr0) * n + n_base + c0] = (fsum0[0] + red[warp_n][mr0][c0]) * s0;
            y_rot[size_t(mr0) * n + n_base + c1] = (fsum0[1] + red[warp_n][mr0][c1]) * s1;
            y_rot[size_t(mr0) * n + n_base + c2] = (fsum1[0] + red[warp_n][mr0][c2]) * s2;
            y_rot[size_t(mr0) * n + n_base + c3] = (fsum1[1] + red[warp_n][mr0][c3]) * s3;
        }
        if (mr1 < m) {
            y_rot[size_t(mr1) * n + n_base + c0] = (fsum0[2] + red[warp_n][mr1][c0]) * s0;
            y_rot[size_t(mr1) * n + n_base + c1] = (fsum0[3] + red[warp_n][mr1][c1]) * s1;
            y_rot[size_t(mr1) * n + n_base + c2] = (fsum1[2] + red[warp_n][mr1][c2]) * s2;
            y_rot[size_t(mr1) * n + n_base + c3] = (fsum1[3] + red[warp_n][mr1][c3]) * s3;
        }
    }
}

// ---- plain8 kernels (q_s8 = u8 ^ 0x80, centre_eff = 0.0, 0 B stack!) ----
// M==1 intra-CTA 4-warp Split-K with uint4 (16 B) vectorized loads (hits 80x hc_down [256,8192]!).
__global__ __launch_bounds__(128, 8)
void k_fitq2_gemv_plain8_m1_splitk(
    const uint8_t* __restrict__ u8_w,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    uint32_t n,
    uint32_t k,
    int32_t* __restrict__ dot_s8_out,
    float* __restrict__ y_rot) {
    __shared__ float red[4];
    const uint32_t row = blockIdx.x;
    if (row >= n) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = k >> 7;        // b_a8 == 128
    const uint32_t sub = lane >> 3;    // 0..3 (4 blocks per warp step)
    const uint32_t c4 = lane & 7u;     // 0..7 (8 uint4s = 128 bytes per block)
    const uint4* wr = reinterpret_cast<const uint4*>(u8_w + size_t(row) * k);
    const uint4* xu = reinterpret_cast<const uint4*>(x_q);
    float fsum = 0.0f;

    for (uint32_t blk_base = warp * 4u; blk_base < nb; blk_base += 16u) {
        const uint32_t blk = blk_base + sub;
        int32_t acc = 0;
        if (blk < nb) {
            const uint32_t idx = blk * 8u + c4;
            const uint4 wv = __ldg(&wr[idx]);
            const uint4 xv = __ldg(&xu[idx]);
            acc = dot4_s8(wv.x ^ 0x80808080u, xv.x, acc);
            acc = dot4_s8(wv.y ^ 0x80808080u, xv.y, acc);
            acc = dot4_s8(wv.z ^ 0x80808080u, xv.z, acc);
            acc = dot4_s8(wv.w ^ 0x80808080u, xv.w, acc);
        }
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        if (c4 == 0u && blk < nb) {
            if (dot_s8_out) dot_s8_out[size_t(row) * nb + blk] = acc;
            fsum = fmaf(float(acc), __ldg(&x_scale[blk]), fsum);
        }
    }
    fsum += __shfl_xor_sync(0xFFFFFFFFu, fsum, 16);
    fsum += __shfl_xor_sync(0xFFFFFFFFu, fsum, 8);
    if (lane == 0u) red[warp] = fsum;
    __syncthreads();
    if (y_rot && threadIdx.x == 0u) {
        y_rot[row] = ((red[0] + red[1]) + (red[2] + red[3])) * __ldg(&s_row[row]);
    }
}

// M=2..8 intra-CTA 4-warp Split-K with uint4 loads (for small N like hc_down [256,8192]).
template <uint32_t M_MAX>
__global__ __launch_bounds__(128, 4)
void k_fitq2_gemv_plain8_splitk_m(
    const uint8_t* __restrict__ u8_w,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    int32_t* __restrict__ dot_s8_out,
    float* __restrict__ y_rot) {
    __shared__ float red[4][M_MAX];
    const uint32_t row = blockIdx.x;
    if (row >= n) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = k >> 7;
    const uint32_t k_u4 = k >> 4;
    const uint32_t sub = lane >> 3;
    const uint32_t c4 = lane & 7u;
    const uint4* wr = reinterpret_cast<const uint4*>(u8_w + size_t(row) * k);
    const uint4* xu = reinterpret_cast<const uint4*>(x_q);
    float fsum[M_MAX];
    #pragma unroll
    for (uint32_t mi = 0u; mi < M_MAX; ++mi) fsum[mi] = 0.0f;

    for (uint32_t blk_base = warp * 4u; blk_base < nb; blk_base += 16u) {
        const uint32_t blk = blk_base + sub;
        int32_t acc[M_MAX];
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) acc[mi] = 0;
        if (blk < nb) {
            const uint32_t idx = blk * 8u + c4;
            const uint4 wv = __ldg(&wr[idx]);
            const uint32_t w0 = wv.x ^ 0x80808080u;
            const uint32_t w1 = wv.y ^ 0x80808080u;
            const uint32_t w2 = wv.z ^ 0x80808080u;
            const uint32_t w3 = wv.w ^ 0x80808080u;
            #pragma unroll
            for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
                if (mi < m) {
                    const uint4 xv = __ldg(&xu[size_t(mi) * k_u4 + idx]);
                    int32_t a = acc[mi];
                    a = dot4_s8(w0, xv.x, a);
                    a = dot4_s8(w1, xv.y, a);
                    a = dot4_s8(w2, xv.z, a);
                    a = dot4_s8(w3, xv.w, a);
                    acc[mi] = a;
                }
            }
        }
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
            int32_t v = acc[mi];
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (c4 == 0u && blk < nb && mi < m) {
                if (dot_s8_out) dot_s8_out[(size_t(mi) * n + row) * nb + blk] = v;
                fsum[mi] = fmaf(float(v), __ldg(&x_scale[size_t(mi) * nb + blk]), fsum[mi]);
            }
        }
    }
    #pragma unroll
    for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
        float fs = fsum[mi];
        fs += __shfl_xor_sync(0xFFFFFFFFu, fs, 16);
        fs += __shfl_xor_sync(0xFFFFFFFFu, fs, 8);
        if (lane == 0u) red[warp][mi] = fs;
    }
    __syncthreads();
    if (y_rot && threadIdx.x < M_MAX && threadIdx.x < m) {
        const uint32_t mi = threadIdx.x;
        const float tot = (red[0][mi] + red[1][mi]) + (red[2][mi] + red[3][mi]);
        y_rot[size_t(mi) * n + row] = tot * __ldg(&s_row[row]);
    }
}

// Vectorized uint4 (16 B) plain8 GEMV for b_a8 == 128 (hits 80x hc_up [8192,256]!).
// 8 threads/row x 16 B = 128 B coalesced cache line, 4 rows/warp = 16 rows/CTA.
// Caller guarantees (n & 15u) == 0 and b_a8 == 128u.
template <uint32_t M_MAX>
__global__ __launch_bounds__(128, 4)
void k_fitq2_gemv_plain8_u4_m(
    const uint8_t* __restrict__ u8_w,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    int32_t* __restrict__ dot_s8_out,
    float* __restrict__ y_rot) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane >> 3;    // 0..3 (4 rows per warp)
    const uint32_t c4 = lane & 7u;     // 0..7 (8 x uint4 = 128 B per block)
    const uint32_t row = blockIdx.x * 16u + warp * 4u + sub;
    const uint32_t nb = k >> 7;
    const uint32_t k_u4 = k >> 4;
    const uint4* wr = reinterpret_cast<const uint4*>(u8_w + size_t(row) * k);
    const uint4* xu = reinterpret_cast<const uint4*>(x_q);
    float fsum[M_MAX];
    #pragma unroll
    for (uint32_t mi = 0u; mi < M_MAX; ++mi) fsum[mi] = 0.0f;

    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const uint32_t idx = blk * 8u + c4;
        const uint4 wv = __ldg(&wr[idx]);
        const uint32_t w0 = wv.x ^ 0x80808080u;
        const uint32_t w1 = wv.y ^ 0x80808080u;
        const uint32_t w2 = wv.z ^ 0x80808080u;
        const uint32_t w3 = wv.w ^ 0x80808080u;
        int32_t acc[M_MAX];
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) acc[mi] = 0;
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
            if (mi < m) {
                const uint4 xv = __ldg(&xu[size_t(mi) * k_u4 + idx]);
                int32_t a = 0;
                a = dot4_s8(w0, xv.x, a);
                a = dot4_s8(w1, xv.y, a);
                a = dot4_s8(w2, xv.z, a);
                a = dot4_s8(w3, xv.w, a);
                acc[mi] = a;
            }
        }
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
            int32_t v = acc[mi];
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (c4 == 0u && mi < m) {
                if (dot_s8_out) dot_s8_out[(size_t(mi) * n + row) * nb + blk] = v;
                fsum[mi] = fmaf(float(v), __ldg(&x_scale[size_t(mi) * nb + blk]), fsum[mi]);
            }
        }
    }
    if (y_rot && c4 == 0u) {
        const float sr = __ldg(&s_row[row]);
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
            if (mi < m) y_rot[size_t(mi) * n + row] = fsum[mi] * sr;
        }
    }
}

template <uint32_t M_MAX>
__global__ __launch_bounds__(128, 4)
void k_fitq2_gemv_plain8_m(
    const uint8_t* __restrict__ u8_w,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    int32_t* __restrict__ dot_s8_out,
    float* __restrict__ y_rot) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= n) return;
    const uint32_t nb = k / b_a8;
    const uint32_t k_u32 = k >> 2;
    const uint32_t b_u32 = b_a8 >> 2;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(u8_w + size_t(row) * k);
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(x_q);
    float fsum[M_MAX];
    #pragma unroll
    for (uint32_t mi = 0u; mi < M_MAX; ++mi) fsum[mi] = 0.0f;
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        int32_t acc[M_MAX];
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) acc[mi] = 0;
        const uint32_t off = blk * b_u32;
        for (uint32_t i = lane; i < b_u32; i += 32u) {
            const uint32_t wv = __ldg(&wr[off + i]) ^ 0x80808080u;
            #pragma unroll
            for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
                if (mi < m) acc[mi] = dot4_s8(wv, __ldg(&xu[size_t(mi) * k_u32 + off + i]), acc[mi]);
            }
        }
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
            int32_t v = acc[mi];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0u && mi < m) {
                if (dot_s8_out) dot_s8_out[(size_t(mi) * n + row) * nb + blk] = v;
                fsum[mi] = fmaf(float(v), __ldg(&x_scale[size_t(mi) * nb + blk]), fsum[mi]);
            }
        }
    }
    if (y_rot && lane == 0u) {
        const float sr = __ldg(&s_row[row]);
        #pragma unroll
        for (uint32_t mi = 0u; mi < M_MAX; ++mi) {
            if (mi < m) y_rot[size_t(mi) * n + row] = fsum[mi] * sr;
        }
    }
}

__global__ __launch_bounds__(128)
void k_fitq2_gemv_plain8_m1(
    const uint8_t* __restrict__ u8_w,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    int32_t* __restrict__ dot_s8_out,
    float* __restrict__ y_rot) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= n) return;
    const uint32_t nb = k / b_a8;
    const uint32_t b_u32 = b_a8 >> 2;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(u8_w + size_t(row) * k);
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(x_q);
    float fsum = 0.0f;
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        int32_t acc = 0;
        const uint32_t off = blk * b_u32;
        uint32_t i = lane;
        for (; i + 32u < b_u32; i += 64u) {
            const uint32_t w0 = __ldg(&wr[off + i]) ^ 0x80808080u;
            const uint32_t w1 = __ldg(&wr[off + i + 32u]) ^ 0x80808080u;
            acc = dot4_s8(w0, __ldg(&xu[off + i]), acc);
            acc = dot4_s8(w1, __ldg(&xu[off + i + 32u]), acc);
        }
        for (; i < b_u32; i += 32u) {
            acc = dot4_s8(__ldg(&wr[off + i]) ^ 0x80808080u, __ldg(&xu[off + i]), acc);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        if (lane == 0u) {
            if (dot_s8_out) dot_s8_out[size_t(row) * nb + blk] = acc;
            fsum = fmaf(float(acc), __ldg(&x_scale[blk]), fsum);
        }
    }
    if (y_rot && lane == 0u) y_rot[row] = fsum * __ldg(&s_row[row]);
}

__global__ __launch_bounds__(128, 4)
void k_fitq2_gemm_imma_plain8_a8(
    const uint8_t* __restrict__ u8_w,
    const float* __restrict__ s_row,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float* __restrict__ y_rot) {
    __shared__ uint32_t sx[64][9];
    __shared__ uint32_t sw[2][16][9];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_n = warp >> 1;
    const uint32_t warp_m = warp & 1u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t m_base = blockIdx.y * 64u;
    const uint32_t nt0 = blockIdx.x * 2u;
    const uint32_t nt_n = n >> 4;
    const uint32_t nb = k / b_a8;
    const uint32_t b_step = (b_a8 >= 32u) ? 32u : 16u;
    const uint32_t wm_row0 = warp_m * 32u;
    const uint32_t nt_my = nt0 + warp_n;
    const bool do_mma = (nt_my < nt_n) && ((m_base + wm_row0) < m);
    const uint32_t nt_dec = nt0 + warp_n;
    const uint32_t kt_off = warp_m;

    float fsum0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = 0u; blk < nb; ++blk) {
        int32_t d0[4] = {0, 0, 0, 0};
        int32_t d1[4] = {0, 0, 0, 0};
        int32_t d2[4] = {0, 0, 0, 0};
        int32_t d3[4] = {0, 0, 0, 0};
        for (uint32_t ko = 0u; ko < b_a8; ko += b_step) {
            const uint32_t k0 = blk * b_a8 + ko;
            const uint32_t sr = tid >> 1;
            const uint32_t sc4 = (tid & 1u) * 4u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if ((m_base + sr) < m && (sc4 == 0u || b_step == 32u)) {
                xv = __ldg(reinterpret_cast<const uint4*>(x_q + size_t(m_base + sr) * k + k0 + sc4 * 4u));
            }
            sx[sr][sc4 + 0u] = xv.x; sx[sr][sc4 + 1u] = xv.y;
            sx[sr][sc4 + 2u] = xv.z; sx[sr][sc4 + 3u] = xv.w;
            if (nt_dec < nt_n) {
                const uint32_t wr = lane >> 1;
                const uint32_t wc2 = (lane & 1u) * 2u;
                if (kt_off == 0u || b_step == 32u) {
                    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(
                        u8_w + size_t(nt_dec * 16u + wr) * k + k0 + kt_off * 16u + wc2 * 4u));
                    sw[warp_n][wr][kt_off * 4u + wc2 + 0u] = wv.x ^ 0x80808080u;
                    sw[warp_n][wr][kt_off * 4u + wc2 + 1u] = wv.y ^ 0x80808080u;
                } else {
                    sw[warp_n][wr][4u + wc2 + 0u] = 0u;
                    sw[warp_n][wr][4u + wc2 + 1u] = 0u;
                }
            }
            __syncthreads();
            if (do_mma) {
                const uint32_t b00 = sw[warp_n][g][t], b01 = sw[warp_n][g][t + 4u];
                const uint32_t b10 = sw[warp_n][g + 8u][t], b11 = sw[warp_n][g + 8u][t + 4u];
                {
                    const uint32_t a0 = sx[wm_row0 + g][t], a1 = sx[wm_row0 + g + 8u][t];
                    const uint32_t a2 = sx[wm_row0 + g][t + 4u], a3 = sx[wm_row0 + g + 8u][t + 4u];
                    mma_m16n8k32_s8(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k32_s8(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
                }
                {
                    const uint32_t a0 = sx[wm_row0 + 16u + g][t], a1 = sx[wm_row0 + 24u + g][t];
                    const uint32_t a2 = sx[wm_row0 + 16u + g][t + 4u], a3 = sx[wm_row0 + 24u + g][t + 4u];
                    mma_m16n8k32_s8(d2[0], d2[1], d2[2], d2[3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k32_s8(d3[0], d3[1], d3[2], d3[3], a0, a1, a2, a3, b10, b11);
                }
            }
            __syncthreads();
        }
        if (do_mma) {
            const uint32_t mr0 = m_base + wm_row0 + g, mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
            if (mr0 < m) {
                const float sc = __ldg(&x_scale[size_t(mr0) * nb + blk]);
                fsum0[0] = fmaf(float(d0[0]), sc, fsum0[0]); fsum0[1] = fmaf(float(d0[1]), sc, fsum0[1]);
                fsum1[0] = fmaf(float(d1[0]), sc, fsum1[0]); fsum1[1] = fmaf(float(d1[1]), sc, fsum1[1]);
            }
            if (mr1 < m) {
                const float sc = __ldg(&x_scale[size_t(mr1) * nb + blk]);
                fsum0[2] = fmaf(float(d0[2]), sc, fsum0[2]); fsum0[3] = fmaf(float(d0[3]), sc, fsum0[3]);
                fsum1[2] = fmaf(float(d1[2]), sc, fsum1[2]); fsum1[3] = fmaf(float(d1[3]), sc, fsum1[3]);
            }
            if (mr2 < m) {
                const float sc = __ldg(&x_scale[size_t(mr2) * nb + blk]);
                fsum2[0] = fmaf(float(d2[0]), sc, fsum2[0]); fsum2[1] = fmaf(float(d2[1]), sc, fsum2[1]);
                fsum3[0] = fmaf(float(d3[0]), sc, fsum3[0]); fsum3[1] = fmaf(float(d3[1]), sc, fsum3[1]);
            }
            if (mr3 < m) {
                const float sc = __ldg(&x_scale[size_t(mr3) * nb + blk]);
                fsum2[2] = fmaf(float(d2[2]), sc, fsum2[2]); fsum2[3] = fmaf(float(d2[3]), sc, fsum2[3]);
                fsum3[2] = fmaf(float(d3[2]), sc, fsum3[2]); fsum3[3] = fmaf(float(d3[3]), sc, fsum3[3]);
            }
        }
    }
    if (!do_mma) return;
    const uint32_t n_base = nt_my * 16u;
    const uint32_t nc0 = n_base + 2u * t, nc1 = nc0 + 1u, nc2 = nc0 + 8u, nc3 = nc1 + 8u;
    const float s0 = __ldg(&s_row[nc0]), s1 = __ldg(&s_row[nc1]), s2 = __ldg(&s_row[nc2]), s3 = __ldg(&s_row[nc3]);
    const uint32_t mr0 = m_base + wm_row0 + g, mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
    if (mr0 < m) {
        y_rot[size_t(mr0) * n + nc0] = fsum0[0] * s0; y_rot[size_t(mr0) * n + nc1] = fsum0[1] * s1;
        y_rot[size_t(mr0) * n + nc2] = fsum1[0] * s2; y_rot[size_t(mr0) * n + nc3] = fsum1[1] * s3;
    }
    if (mr1 < m) {
        y_rot[size_t(mr1) * n + nc0] = fsum0[2] * s0; y_rot[size_t(mr1) * n + nc1] = fsum0[3] * s1;
        y_rot[size_t(mr1) * n + nc2] = fsum1[2] * s2; y_rot[size_t(mr1) * n + nc3] = fsum1[3] * s3;
    }
    if (mr2 < m) {
        y_rot[size_t(mr2) * n + nc0] = fsum2[0] * s0; y_rot[size_t(mr2) * n + nc1] = fsum2[1] * s1;
        y_rot[size_t(mr2) * n + nc2] = fsum3[0] * s2; y_rot[size_t(mr2) * n + nc3] = fsum3[1] * s3;
    }
    if (mr3 < m) {
        y_rot[size_t(mr3) * n + nc0] = fsum2[2] * s0; y_rot[size_t(mr3) * n + nc1] = fsum2[3] * s1;
        y_rot[size_t(mr3) * n + nc2] = fsum3[2] * s2; y_rot[size_t(mr3) * n + nc3] = fsum3[3] * s3;
    }
}

// ---- Kernel 4a: Warp-parallel register-only unrot_out (rot_out == 128, 0 smem, 0 sync!) ----
__global__ __launch_bounds__(128, 8)
void k_fitq2_unrot_out_128(
    const float* __restrict__ y_rot,
    const uint32_t* __restrict__ out_signs,
    uint32_t n,
    uint32_t nb,
    float* __restrict__ y_out) {
    constexpr float kInv = 0.08838834764831845f; // rsqrtf(128.0f)
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk = blockIdx.x * 4u + warp;
    if (blk >= nb) return;
    const uint32_t row = blockIdx.y;
    const uint32_t base = blk * 128u;
    const float4 yv = __ldg(reinterpret_cast<const float4*>(y_rot + size_t(row) * n + base) + lane);
    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;

    { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
    { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
    { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
    { float a = v1, b = v3; v1 = a + b; v3 = a - b; }

    #pragma unroll
    for (int bit = 0; bit < 5; ++bit) {
        const uint32_t mask = 1u << bit;
        const bool hi = (lane & mask) != 0u;
        const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }

    v0 *= kInv; v1 *= kInv; v2 *= kInv; v3 *= kInv;
    if (out_signs) {
        const uint32_t sw = __ldg(&out_signs[(base + lane * 4u) >> 5]);
        const uint32_t sb = (sw >> ((lane & 7u) * 4u)) & 0xFu;
        if (sb & 1u) v0 = -v0;
        if (sb & 2u) v1 = -v1;
        if (sb & 4u) v2 = -v2;
        if (sb & 8u) v3 = -v3;
    }
    reinterpret_cast<float4*>(y_out + size_t(row) * n + base)[lane] = make_float4(v0, v1, v2, v3);
}

// ---- Kernel 4b: General Output unrotation (normalized Sylvester FWHT + out_signs in FP32) ----
__global__ __launch_bounds__(256, 4)
void k_fitq2_unrot_out(
    const float* __restrict__ y_rot,
    const uint32_t* __restrict__ out_signs,
    uint32_t n,
    uint32_t rot_out,
    float* __restrict__ y_out) {
    extern __shared__ float smem[];
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const float* src = y_rot + size_t(row) * n;
    float* dst = y_out + size_t(row) * n;
    if (rot_out <= 1u) {
        for (uint32_t i = t; i < n; i += blockDim.x) dst[i] = src[i];
        return;
    }
    const float inv = rsqrtf(float(rot_out));
    for (uint32_t base = 0u; base < n; base += rot_out) {
        for (uint32_t i = t; i < rot_out; i += blockDim.x) smem[i] = src[base + i];
        __syncthreads();
        for (uint32_t h = 1u; h < rot_out; h <<= 1) {
            const uint32_t half = rot_out >> 1;
            for (uint32_t idx = t; idx < half; idx += blockDim.x) {
                const uint32_t grp = idx / h;
                const uint32_t j = idx - grp * h;
                const uint32_t p0 = grp * (2u * h) + j;
                const uint32_t p1 = p0 + h;
                const float a = smem[p0];
                const float b = smem[p1];
                smem[p0] = a + b;
                smem[p1] = a - b;
            }
            __syncthreads();
        }
        for (uint32_t i = t; i < rot_out; i += blockDim.x) {
            float v = smem[i] * inv;
            const uint32_t col = base + i;
            if (out_signs && ((out_signs[col >> 5] >> (col & 31u)) & 1u)) v = -v;
            dst[col] = v;
        }
        __syncthreads();
    }
}

#define FITQ2_DISPATCH_CODE(CODE_EXPR, FN, ...) \
    switch (CODE_EXPR) { \
        case CodeId::fq0p5:  FN<CodeId::fq0p5>(__VA_ARGS__);  break; \
        case CodeId::fq0p75: FN<CodeId::fq0p75>(__VA_ARGS__); break; \
        case CodeId::fq1:    FN<CodeId::fq1>(__VA_ARGS__);    break; \
        case CodeId::fq1p25: FN<CodeId::fq1p25>(__VA_ARGS__); break; \
        case CodeId::fq1p5:  FN<CodeId::fq1p5>(__VA_ARGS__);  break; \
        case CodeId::fq1p75: FN<CodeId::fq1p75>(__VA_ARGS__); break; \
        case CodeId::fq2:    FN<CodeId::fq2>(__VA_ARGS__);    break; \
        case CodeId::fq2p5:  FN<CodeId::fq2p5>(__VA_ARGS__);  break; \
        case CodeId::fq3:    FN<CodeId::fq3>(__VA_ARGS__);    break; \
        case CodeId::fq3p5:  FN<CodeId::fq3p5>(__VA_ARGS__);  break; \
        case CodeId::fq4:    FN<CodeId::fq4>(__VA_ARGS__);    break; \
        case CodeId::fq4p5:  FN<CodeId::fq4p5>(__VA_ARGS__);  break; \
        case CodeId::fq5:    FN<CodeId::fq5>(__VA_ARGS__);    break; \
        case CodeId::fq5p5:  FN<CodeId::fq5p5>(__VA_ARGS__);  break; \
        case CodeId::fq6:    FN<CodeId::fq6>(__VA_ARGS__);    break; \
        default: return -1; \
    }

template <CodeId C>
void launch_gemv(
    uint32_t nt_n, CUstream_st* s,
    const uint32_t* streams, const float* s_row, const int8_t* x_q,
    const float* x_scale, const int32_t* x_block_sum,
    uint32_t m, uint32_t n, uint32_t k, uint32_t b_a8, float unit,
    int32_t* dot_out, float* y_rot) {
    if (m == 1u) {
        k_fitq2_gemv_packed_m1<C><<<nt_n, 128, 0, s>>>(
            streams, s_row, x_q, x_scale, x_block_sum, n, k, b_a8, unit, dot_out, y_rot);
    } else if (m <= 4u) {
        k_fitq2_gemv_packed_m4<C><<<nt_n, 128, 0, s>>>(
            streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, dot_out, y_rot);
    } else if constexpr (CodeMeta<C>::V == 4u) {
        k_fitq2_gemv_packed_m8<C><<<nt_n, 128, 0, s>>>(
            streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, dot_out, y_rot);
    } else if (dot_out) {
        const uint32_t nb = k / b_a8;
        k_fitq2_gemv_packed_m4<C><<<nt_n, 128, 0, s>>>(
            streams, s_row, x_q, x_scale, x_block_sum, 4u, n, k, b_a8, unit, dot_out, y_rot);
        k_fitq2_gemv_packed_m4<C><<<nt_n, 128, 0, s>>>(
            streams, s_row,
            x_q + size_t(4u) * k,
            x_scale + size_t(4u) * nb,
            x_block_sum + size_t(4u) * nb,
            m - 4u, n, k, b_a8, unit,
            dot_out + size_t(4u) * n * nb,
            y_rot ? (y_rot + size_t(4u) * n) : nullptr);
    } else if (y_rot) {
        const uint32_t nb = k / b_a8;
        dim3 g16((n + 31u) >> 5, 1u);
        if (nb >= 2u) {
            k_fitq2_gemm_imma_packed_m16<C><<<g16, 128, 0, s>>>(
                streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, y_rot);
        } else {
            k_fitq2_gemm_imma_packed_a8<C><<<g16, 128, 0, s>>>(
                streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, y_rot);
        }
    }
}

template <CodeId C>
void launch_imma(
    dim3 grid_dim, CUstream_st* s,
    const uint32_t* streams, const float* s_row, const int8_t* x_q,
    const float* x_scale, const int32_t* x_block_sum,
    uint32_t m, uint32_t n, uint32_t k, uint32_t b_a8, float unit, float* y_rot) {
    const uint32_t nb = k / b_a8;
    if (m <= 16u && nb >= 2u) {
        dim3 g16((n + 31u) >> 5, 1u);
        k_fitq2_gemm_imma_packed_m16<C><<<g16, 128, 0, s>>>(
            streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, y_rot);
    } else {
        k_fitq2_gemm_imma_packed_a8<C><<<grid_dim, 128, 0, s>>>(
            streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, y_rot);
    }
}

} // namespace

int rot_quant_a8(
    const float* x, const uint32_t* in_signs, uint32_t m, uint32_t k,
    uint32_t rot_in, uint32_t b_a8, float* x_rot, int8_t* x_q,
    float* x_scale, int32_t* x_block_sum, CUstream_st* stream) {
    if (!m || !k || !x || !x_q || !x_scale || !x_block_sum) return -1;
    if (rot_in > 2048u || !is_pow2_host(rot_in) || (k % rot_in) != 0u) return -1;
    if (rot_in > 1u && !in_signs) return -1;
    if (b_a8 < 16u || !is_pow2_host(b_a8) || (k % b_a8) != 0u) return -1;
    if (rot_in == 128u && b_a8 == 128u) {
        const uint32_t nb = k >> 7;
        dim3 g((nb + 3u) >> 2, m);
        k_fitq2_rot_quant_a8_128<<<g, 128, 0, stream>>>(
            x, in_signs, k, nb, x_rot, x_q, x_scale, x_block_sum);
        return int(cudaPeekAtLastError());
    }
    const size_t smem_bytes = (size_t(rot_in) + 16u) * sizeof(float);
    k_fitq2_rot_quant_a8<<<m, 256, smem_bytes, stream>>>(
        x, in_signs, k, rot_in, b_a8, x_rot, x_q, x_scale, x_block_sum);
    return int(cudaPeekAtLastError());
}

int gemv_packed_a8(
    CodeId code, float unit, const uint32_t* streams, const float* s_row,
    const int8_t* x_q, const float* x_scale, const int32_t* x_block_sum,
    uint32_t m, uint32_t n, uint32_t k, uint32_t b_a8,
    int32_t* dot_out, float* y_rot, CUstream_st* stream) {
    if (!m || m > 8u || !n || !k || (n & 15u) || (k & 15u)) return -1;
    if (!streams || !s_row || !x_q || !x_scale || !x_block_sum) return -1;
    if (b_a8 < 16u || !is_pow2_host(b_a8) || (k % b_a8) != 0u) return -1;
    const uint32_t nt_n = n >> 4;
    FITQ2_DISPATCH_CODE(code, launch_gemv, nt_n, stream,
                        streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, dot_out, y_rot);
    return int(cudaPeekAtLastError());
}

int gemm_imma_packed_a8(
    CodeId code, float unit, const uint32_t* streams, const float* s_row,
    const int8_t* x_q, const float* x_scale, const int32_t* x_block_sum,
    uint32_t m, uint32_t n, uint32_t k, uint32_t b_a8,
    float* y_rot, CUstream_st* stream) {
    if (!m || !n || !k || (n & 15u) || (k & 15u) || !y_rot) return -1;
    if (!streams || !s_row || !x_q || !x_scale || !x_block_sum) return -1;
    if (b_a8 < 16u || !is_pow2_host(b_a8) || (k % b_a8) != 0u) return -1;
    dim3 g((n + 31u) >> 5, (m + 63u) >> 6);
    FITQ2_DISPATCH_CODE(code, launch_imma, g, stream,
                        streams, s_row, x_q, x_scale, x_block_sum, m, n, k, b_a8, unit, y_rot);
    return int(cudaPeekAtLastError());
}

int gemv_plain8_a8(
    const uint8_t* u8_weights, const float* s_row, const int8_t* x_q,
    const float* x_scale, const int32_t* x_block_sum,
    uint32_t m, uint32_t n, uint32_t k, uint32_t b_a8,
    int32_t* dot_s8_out, float* y_rot, CUstream_st* stream) {
    (void)x_block_sum;
    if (!m || m > 8u || !n || !k || (n & 15u) || (k & 15u)) return -1;
    if (!u8_weights || !s_row || !x_q || !x_scale) return -1;
    if (b_a8 < 16u || !is_pow2_host(b_a8) || (k % b_a8) != 0u) return -1;
    const uint32_t nb = k / b_a8;
    const uint32_t blocks = (n + 3u) >> 2;
    const uint32_t blocks_u4 = (n + 15u) >> 4;
    if (m == 1u) {
        if (n <= 1024u && nb >= 8u && b_a8 == 128u) {
            k_fitq2_gemv_plain8_m1_splitk<<<n, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, n, k, dot_s8_out, y_rot);
        } else if (b_a8 == 128u) {
            k_fitq2_gemv_plain8_u4_m<1u><<<blocks_u4, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, m, n, k, dot_s8_out, y_rot);
        } else {
            k_fitq2_gemv_plain8_m1<<<blocks, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, n, k, b_a8, dot_s8_out, y_rot);
        }
    } else if (m <= 4u) {
        if (n <= 512u && nb >= 8u && b_a8 == 128u) {
            k_fitq2_gemv_plain8_splitk_m<4u><<<n, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, m, n, k, dot_s8_out, y_rot);
        } else if (b_a8 == 128u) {
            k_fitq2_gemv_plain8_u4_m<4u><<<blocks_u4, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, m, n, k, dot_s8_out, y_rot);
        } else {
            k_fitq2_gemv_plain8_m<4u><<<blocks, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, m, n, k, b_a8, dot_s8_out, y_rot);
        }
    } else {
        if (n <= 512u && nb >= 8u && b_a8 == 128u) {
            k_fitq2_gemv_plain8_splitk_m<8u><<<n, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, m, n, k, dot_s8_out, y_rot);
        } else if (b_a8 == 128u) {
            k_fitq2_gemv_plain8_u4_m<8u><<<blocks_u4, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, m, n, k, dot_s8_out, y_rot);
        } else {
            k_fitq2_gemv_plain8_m<8u><<<blocks, 128, 0, stream>>>(
                u8_weights, s_row, x_q, x_scale, m, n, k, b_a8, dot_s8_out, y_rot);
        }
    }
    return int(cudaPeekAtLastError());
}

int gemm_imma_plain8_a8(
    const uint8_t* u8_weights, const float* s_row, const int8_t* x_q,
    const float* x_scale, const int32_t* x_block_sum,
    uint32_t m, uint32_t n, uint32_t k, uint32_t b_a8,
    float* y_rot, CUstream_st* stream) {
    (void)x_block_sum;
    if (!m || !n || !k || (n & 15u) || (k & 15u) || !y_rot) return -1;
    if (!u8_weights || !s_row || !x_q || !x_scale) return -1;
    if (b_a8 < 16u || !is_pow2_host(b_a8) || (k % b_a8) != 0u) return -1;
    dim3 g((n + 31u) >> 5, (m + 63u) >> 6);
    k_fitq2_gemm_imma_plain8_a8<<<g, 128, 0, stream>>>(
        u8_weights, s_row, x_q, x_scale, m, n, k, b_a8, y_rot);
    return int(cudaPeekAtLastError());
}

int unrot_out(
    const float* y_rot, const uint32_t* out_signs, uint32_t m, uint32_t n,
    uint32_t rot_out, float* y_out, CUstream_st* stream) {
    if (!m || !n || !y_rot || !y_out) return -1;
    if (rot_out > 2048u || !is_pow2_host(rot_out) || (n % rot_out) != 0u) return -1;
    if (rot_out > 1u && !out_signs) return -1;
    if (rot_out == 128u) {
        const uint32_t nb = n >> 7;
        dim3 g((nb + 3u) >> 2, m);
        k_fitq2_unrot_out_128<<<g, 128, 0, stream>>>(y_rot, out_signs, n, nb, y_out);
        return int(cudaPeekAtLastError());
    }
    const size_t smem_bytes = (rot_out > 1u ? size_t(rot_out) : 16u) * sizeof(float);
    k_fitq2_unrot_out<<<m, 256, smem_bytes, stream>>>(y_rot, out_signs, n, rot_out, y_out);
    return int(cudaPeekAtLastError());
}

} // namespace haro::kernels::fitq2

// SPDX-License-Identifier: Apache-2.0
// include/haro/kernels/mih_mma_v2_engine.cuh
// Zero-materialization Ada sm_89+ Mih-MMA v2 engine kernels (Prefill + CUDA-graph-safe Verify).
//
// Invariants:
//   - ScaleShift=OFF on sm_89 (verified 119/120 win in R78, default_scaleshift_for_arch(89) == false).
//   - Zero FP16 weight materialization (0 B FP16 weight buffer written/read in HBM).
//   - Post-K-block FP32 block-scale multiplication (zero FP16 scale underflow on small weights).
//   - Zero register spills on sm_89 (audited via cuobjdump --dump-resource-usage + --dump-sass).
#pragma once

#include "haro/kernels/mih_mma_superkernel_v2.cuh"
#include "haro/kernels/mih_mma_superkernel_v3.cuh"
#include "haro/kernels/mih_tqt_fgemv2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace haro::kernels::mih::mma_v2 {

static_assert(!haro::mih_mma_v2::default_scaleshift_for_arch(89),
              "Mih-MMA v2 MUST keep ScaleShift=OFF on sm_89 (R78 empirical fix)");

__device__ __forceinline__ float silu_mul_f32(float gv, float uv) {
    return (gv / (1.0f + expf(-gv))) * uv;
}

__device__ __forceinline__ void warp_wht128_sign_f32_inplace(int lane, float (&v)[4]) {
    using namespace haro::mih_mma_v2;
    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (4u * static_cast<uint32_t>(lane)) & 31u;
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
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __fmul_rn(v[j], kInvSqrt128);
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Gather (optional) + WHT-128 Prerotation FP16 -> FP16
//   If row_map == nullptr and src_f16 == dst_f16, rotates in-place.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 8)
mih_mma_v2_gather_wht128_f16_kernel(const uint16_t* __restrict__ src_f16,
                                    const int32_t* __restrict__ row_map,
                                    uint16_t* __restrict__ dst_f16,
                                    int total_rows,
                                    int K) {
    using namespace haro::mih_mma_v2;
    const int nbc = K >> 7;
    const int warp_g = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (warp_g >= total_rows * nbc) return;

    const int row = warp_g / nbc;
    const int cb = warp_g - row * nbc;
    const int src_row = row_map ? __ldg(row_map + row) : row;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
        src_f16 + static_cast<size_t>(src_row) * static_cast<size_t>(K) + static_cast<size_t>(cb) * 128u + 4u * lane));
    float v[4] = {
        h2f_u16(static_cast<uint16_t>(raw.x & 0xFFFFu)),
        h2f_u16(static_cast<uint16_t>(raw.x >> 16)),
        h2f_u16(static_cast<uint16_t>(raw.y & 0xFFFFu)),
        h2f_u16(static_cast<uint16_t>(raw.y >> 16)),
    };
    warp_wht128_sign_f32_inplace(lane, v);

    const uint32_t p0 = static_cast<uint32_t>(f2h_u16(v[0])) | (static_cast<uint32_t>(f2h_u16(v[1])) << 16);
    const uint32_t p1 = static_cast<uint32_t>(f2h_u16(v[2])) | (static_cast<uint32_t>(f2h_u16(v[3])) << 16);
    *reinterpret_cast<uint2*>(
        dst_f16 + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(cb) * 128u + 4u * lane) =
        make_uint2(p0, p1);
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused SwiGLU(split [gate(d_ff), up(d_ff)]) + WHT-128 -> FP16 Hh
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 8)
mih_mma_v2_swiglu_wht128_f16_kernel(const float* __restrict__ gu_f32,
                                    uint16_t* __restrict__ hh_f16,
                                    int total_rows,
                                    int d_ff) {
    using namespace haro::mih_mma_v2;
    const int nbc = d_ff >> 7;
    const int warp_g = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (warp_g >= total_rows * nbc) return;

    const int row = warp_g / nbc;
    const int cb = warp_g - row * nbc;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float* row_gu = gu_f32 + static_cast<size_t>(row) * static_cast<size_t>(2 * d_ff);
    const float4 g = __ldg(reinterpret_cast<const float4*>(row_gu + static_cast<size_t>(cb) * 128u) + lane);
    const float4 u = __ldg(reinterpret_cast<const float4*>(row_gu + static_cast<size_t>(d_ff) + static_cast<size_t>(cb) * 128u) + lane);

    float v[4] = {
        silu_mul_f32(g.x, u.x),
        silu_mul_f32(g.y, u.y),
        silu_mul_f32(g.z, u.z),
        silu_mul_f32(g.w, u.w),
    };
    warp_wht128_sign_f32_inplace(lane, v);

    const uint32_t p0 = static_cast<uint32_t>(f2h_u16(v[0])) | (static_cast<uint32_t>(f2h_u16(v[1])) << 16);
    const uint32_t p1 = static_cast<uint32_t>(f2h_u16(v[2])) | (static_cast<uint32_t>(f2h_u16(v[3])) << 16);
    *reinterpret_cast<uint2*>(
        hh_f16 + static_cast<size_t>(row) * static_cast<size_t>(d_ff) + static_cast<size_t>(cb) * 128u + 4u * lane) =
        make_uint2(p0, p1);
}

// ---------------------------------------------------------------------------

// Limit each shape to the original flat-tile register budget. A coarser
// launch bound alone can let the new 64-bit operand cross an occupancy step.
// Other toolkits and targets keep their existing launch bounds.
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13 || \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)) && \
    (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
constexpr int prefill_register_limit(int engine,int kv,int m,int n) {
    const bool sm12=__CUDA_ARCH__==1200;
    // Per M tile, columns correspond to kv=4,5,6. Minima across the
    // original indexed GU, contiguous GU and down specializations.
    if (engine==2) {
        if (m==16) return sm12 ? (kv==4 ? 74 : kv==5 ? 94 : 96) : (kv==4 ? 91 : kv==5 ? 124 : 93);
        if (m==32) return sm12 ? (kv==4 ? 90 : kv==5 ? 106 : 111) : (kv==4 ? 87 : 120);
        return sm12 ? (kv==4 ? 112 : kv==5 ? 126 : 133) : (kv==4 ? 118 : kv==5 ? 140 : 149);
    }
    if (n==64) return sm12 ? (kv==4 ? 206 : kv==5 ? 229 : 167) : (kv==4 ? 149 : kv==5 ? 168 : 163);
    if (m==32) return sm12 ? (kv==4 ? 103 : kv==5 ? 117 : 123) : 115;
    if (m==64) return sm12 ? (kv==4 ? (__CUDACC_VER_MAJOR__==12 ? 121 : 119) :
                               kv==5 ? 140 : 147) : 134;
    return sm12 ? (kv==4 ? 120 : kv==5 ? 144 : 148) : (kv==4 ? 108 : kv==5 ? 116 : 111);
}
#define HARO_MMA_PREFILL_BOUNDS(E,T,C) __maxnreg__(prefill_register_limit(E,KV,CTA_M,CTA_N))
#else
#define HARO_MMA_PREFILL_BOUNDS(E,T,C) __launch_bounds__(T,C)
#endif

// Kernel 3: Layer-Wide Grouped Zero-Materialization Mih-MMA v2 Prefill Kernel
//   - 1 launch covers ALL active experts in the layer (IS_GU=true covers Gate+Up;
//     IS_GU=false covers Down).
//   - ScaleShift=OFF on sm_89; post-K-block FP32 scaling; 0-spill sm_89 SASS.
// ---------------------------------------------------------------------------
template <int KV, int CTA_M, int CTA_N, int STAGES, bool IS_GU>
__global__ void HARO_MMA_PREFILL_BOUNDS(2,128, 2)
mih_mma_v2_grouped_prefill_kernel(const MihLayerDispatch disp,
                                  const MihMmaMTile* __restrict__ tiles,
                                  int n_m_tiles,
                                  const uint16_t* __restrict__ x_hat_f16,
                                  float* __restrict__ y_out) {
    using namespace haro::mih_mma_v2;
    static_assert(CTA_N == 32, "4-warp all-N tiling uses CTA_N=32 (8 rows/warp)");
    static_assert(CTA_M == 16 || CTA_M == 32 || CTA_M == 64, "CTA_M in {16, 32, 64}");
    static_assert(STAGES >= 2 && STAGES <= 4);

    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= n_m_tiles) return;

    const uint4 t4 = __ldg(reinterpret_cast<const uint4*>(tiles) + tile_id);
    const uint64_t addr = uint64_t(t4.x) | (uint64_t(t4.y) << 32);
    const int row_off = int(t4.z);
    const int row_cnt = int(t4.w);
    if (row_cnt <= 0) return;

    const int n_tile = static_cast<int>(blockIdx.x);
    int role = 2;
    int n0 = 0;
    int out_col0 = 0;
    int out_ld = disp.d_model;
    int K = disp.d_ff;
    if constexpr (IS_GU) {
        const int n_tiles_half = disp.d_ff / CTA_N;
        role = (n_tile < n_tiles_half) ? 0 : 1;
        const int local_nt = (role == 0) ? n_tile : (n_tile - n_tiles_half);
        n0 = local_nt * CTA_N;
        out_col0 = role * disp.d_ff + n0;
        out_ld = 2 * disp.d_ff;
        K = disp.d_model;
    } else {
        role = 2;
        n0 = n_tile * CTA_N;
        out_col0 = n0;
        out_ld = disp.d_model;
        K = disp.d_ff;
    }

    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(addr);
    const uint8_t* codes = exp_base + disp.base_codes_off[role];
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[role]);
    const int n_blks = K >> 7;

    constexpr int kThreads = 128;
    constexpr int kMTiles = CTA_M / kMmaM;
    constexpr int kCodeBytes = TqtRate<KV>::bytes_per_block;
    constexpr int kCodeStride = (KV==8?16:12);
    constexpr int kXStride = kBlk + 8;  // 136 halfs = 272 B = 68 words -> 0-way SMEM bank conflicts across all 8 group_ids!

    __shared__ __align__(16) uint16_t s_x[STAGES][CTA_M][kXStride];
    __shared__ __align__(16) uint32_t s_code[STAGES][CTA_N][kCodeStride];
    __shared__ __align__(16) uint16_t s_scale[STAGES][CTA_N];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int b_rn = warp * kMmaN + group_id;

    // Prologue: zero tail rows (m >= row_cnt) ONCE across all stages.
    if (row_cnt < CTA_M) {
        const int tail_rows = CTA_M - row_cnt;
        const int tail_u4 = tail_rows * 16;
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            for (int idx = tid; idx < tail_u4; idx += kThreads) {
                const int rm = row_cnt + (idx >> 4);
                const int c8 = idx & 15;
                *reinterpret_cast<uint4*>(&s_x[st][rm][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    auto stage_block = [&](int blk_idx, int buf) {
        const int live_u4 = row_cnt * 16;
        for (int idx = tid; idx < live_u4; idx += kThreads) {
            const int rm = idx >> 4;
            const int c8 = idx & 15;
            const uint16_t* xsrc = x_hat_f16
                                 + static_cast<size_t>(row_off + rm) * static_cast<size_t>(K)
                                 + static_cast<size_t>(blk_idx) * static_cast<size_t>(kBlk)
                                 + static_cast<size_t>(c8) * 8u;
            cp_async_16(&s_x[buf][rm][c8 * 8], xsrc);
        }

        if constexpr (kCodeBytes % 16 == 0) {
            constexpr int kU4PerRow = kCodeBytes / 16;
            constexpr int total_u4 = CTA_N * kU4PerRow;
#pragma unroll
            for (int u = tid; u < total_u4; u += kThreads) {
                const int rn = u / kU4PerRow;
                const int chunk = u - rn * kU4PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 16u;
                cp_async_16(&s_code[buf][rn][chunk * 4], csrc);
            }
        } else {
            constexpr int kU2PerRow = kCodeBytes / 8;
            constexpr int total_u2 = CTA_N * kU2PerRow;
            for (int u = tid; u < total_u2; u += kThreads) {
                const int rn = u / kU2PerRow;
                const int chunk = u - rn * kU2PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 8u;
                cp_async_8(&s_code[buf][rn][chunk * 2], csrc);
            }
        }

        if (tid < CTA_N) {
            const int gn = n0 + tid;
            s_scale[buf][tid] = clamp_scale_f16(__ldg(
                scales + static_cast<size_t>(gn) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk_idx)));
        }
        cp_async_commit();
    };

    const int prime = (n_blks < (STAGES - 1)) ? n_blks : (STAGES - 1);
    for (int p = 0; p < prime; ++p) {
        stage_block(p, p);
    }

    float acc[kMTiles][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    const int col0_local = warp * kMmaN + 2 * tid4;
    const int col1_local = col0_local + 1;

    for (int it = 0; it < n_blks; ++it) {
        const int cur = it % STAGES;
        const int fetch_it = it + (STAGES - 1);
        if (fetch_it < n_blks) {
            stage_block(fetch_it, fetch_it % STAGES);
            cp_async_wait_group<STAGES - 1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        float d_blk[kMTiles][4];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            d_blk[mt][0] = 0.0f; d_blk[mt][1] = 0.0f; d_blk[mt][2] = 0.0f; d_blk[mt][3] = 0.0f;
        }

        const uint32_t* w_ptr = &s_code[cur][b_rn][0];
        uint32_t w_reg[8];
        if constexpr (KV == 4 && kMTiles <= 2) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_ptr);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_ptr + 4);
            w_reg[0] = w0.x; w_reg[1] = w0.y; w_reg[2] = w0.z; w_reg[3] = w0.w;
            w_reg[4] = w1.x; w_reg[5] = w1.y; w_reg[6] = w1.z; w_reg[7] = w1.w;
        }

#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k0 = kk * kMmaK;
            uint32_t b0, b1;
            if constexpr (KV == 4 && kMTiles <= 2) {
                b0 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4);
                b1 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4 + 4);
            } else {
                b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
            }
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int ar0 = mt * kMmaM + group_id;
                const int ar1 = ar0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar0][k0 + 2 * tid4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar0][k0 + 2 * tid4 + 8]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar1][k0 + 2 * tid4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar1][k0 + 2 * tid4 + 8]);
                mma_m16n8k16(d_blk[mt], a0, a1, a2, a3, b0, b1);
            }
        }

        const float sc0 = h2f_u16(s_scale[cur][col0_local]);
        const float sc1 = h2f_u16(s_scale[cur][col1_local]);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            acc[mt][0] = __fmaf_rn(d_blk[mt][0], sc0, acc[mt][0]);
            acc[mt][1] = __fmaf_rn(d_blk[mt][1], sc1, acc[mt][1]);
            acc[mt][2] = __fmaf_rn(d_blk[mt][2], sc0, acc[mt][2]);
            acc[mt][3] = __fmaf_rn(d_blk[mt][3], sc1, acc[mt][3]);
        }
        __syncthreads();
    }

    const int out_n0 = out_col0 + col0_local;
    const int out_n1 = out_col0 + col1_local;
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = mt * kMmaM + group_id;
        const int r1 = r0 + 8;
        if (r0 < row_cnt) {
            float* dst0 = y_out + static_cast<size_t>(row_off + r0) * static_cast<size_t>(out_ld);
            dst0[out_n0] = acc[mt][0];
            dst0[out_n1] = acc[mt][1];
        }
        if (r1 < row_cnt) {
            float* dst1 = y_out + static_cast<size_t>(row_off + r1) * static_cast<size_t>(out_ld);
            dst1[out_n0] = acc[mt][2];
            dst1[out_n1] = acc[mt][3];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3b (Leap #3 HARO_BASIS_PERSIST=1): Indexed Gate+Up Prefill Kernel
//   Reads directly from L2-resident unique-token WHT-128 buffer x_unique_hat[T, d_model]
//   via src_dev[row_off + rm], eliminating 87.5% (8x) of Gate+Up WHT-128 transforms
//   and 128 MiB/layer of m.Xs HBM gather traffic (0-ULP bit-exact vs gather+rotate).
// ---------------------------------------------------------------------------
template <int KV, int CTA_M, int CTA_N, int STAGES>
__global__ void HARO_MMA_PREFILL_BOUNDS(2,128, 2)
mih_mma_v2_grouped_prefill_indexed_gu_kernel(const MihLayerDispatch disp,
                                             const MihMmaMTile* __restrict__ tiles,
                                             int n_m_tiles,
                                             const uint16_t* __restrict__ x_unique_hat_f16,
                                             const int32_t* __restrict__ src_dev,
                                             float* __restrict__ y_out) {
    using namespace haro::mih_mma_v2;
    static_assert(CTA_N == 32, "4-warp all-N tiling uses CTA_N=32 (8 rows/warp)");
    static_assert(CTA_M == 16 || CTA_M == 32 || CTA_M == 64, "CTA_M in {16, 32, 64}");
    static_assert(STAGES >= 2 && STAGES <= 4);

    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= n_m_tiles) return;

    const uint4 t4 = __ldg(reinterpret_cast<const uint4*>(tiles) + tile_id);
    const uint64_t addr = uint64_t(t4.x) | (uint64_t(t4.y) << 32);
    const int row_off = int(t4.z);
    const int row_cnt = int(t4.w);
    if (row_cnt <= 0) return;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int n_tiles_half = disp.d_ff / CTA_N;
    const int role = (n_tile < n_tiles_half) ? 0 : 1;
    const int local_nt = (role == 0) ? n_tile : (n_tile - n_tiles_half);
    const int n0 = local_nt * CTA_N;
    const int out_col0 = role * disp.d_ff + n0;
    const int out_ld = 2 * disp.d_ff;
    const int K = disp.d_model;

    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(addr);
    const uint8_t* codes = exp_base + disp.base_codes_off[role];
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[role]);
    const int n_blks = K >> 7;

    constexpr int kThreads = 128;
    constexpr int kMTiles = CTA_M / kMmaM;
    constexpr int kCodeBytes = TqtRate<KV>::bytes_per_block;
    constexpr int kCodeStride = (KV==8?16:12);
    constexpr int kXStride = kBlk + 8;

    __shared__ __align__(16) uint16_t s_x[STAGES][CTA_M][kXStride];
    __shared__ __align__(16) uint32_t s_code[STAGES][CTA_N][kCodeStride];
    __shared__ __align__(16) uint16_t s_scale[STAGES][CTA_N];
    __shared__ int32_t s_src[CTA_M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int b_rn = warp * kMmaN + group_id;

    if (tid < CTA_M) {
        s_src[tid] = (tid < row_cnt) ? __ldg(src_dev + row_off + tid) : 0;
    }
    if (row_cnt < CTA_M) {
        const int tail_u4 = (CTA_M - row_cnt) * 16;
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            for (int idx = tid; idx < tail_u4; idx += kThreads) {
                const int rm = row_cnt + (idx >> 4);
                const int c8 = idx & 15;
                *reinterpret_cast<uint4*>(&s_x[st][rm][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    auto stage_block = [&](int blk_idx, int buf) {
        const int live_u4 = row_cnt * 16;
        for (int idx = tid; idx < live_u4; idx += kThreads) {
            const int rm = idx >> 4;
            const int c8 = idx & 15;
            const int tok = s_src[rm];
            const uint16_t* xsrc = x_unique_hat_f16
                                 + static_cast<size_t>(tok) * static_cast<size_t>(K)
                                 + static_cast<size_t>(blk_idx) * static_cast<size_t>(kBlk)
                                 + static_cast<size_t>(c8) * 8u;
            cp_async_16(&s_x[buf][rm][c8 * 8], xsrc);
        }

        if constexpr (kCodeBytes % 16 == 0) {
            constexpr int kU4PerRow = kCodeBytes / 16;
            constexpr int total_u4 = CTA_N * kU4PerRow;
#pragma unroll
            for (int u = tid; u < total_u4; u += kThreads) {
                const int rn = u / kU4PerRow;
                const int chunk = u - rn * kU4PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 16u;
                cp_async_16(&s_code[buf][rn][chunk * 4], csrc);
            }
        } else {
            constexpr int kU2PerRow = kCodeBytes / 8;
            constexpr int total_u2 = CTA_N * kU2PerRow;
            for (int u = tid; u < total_u2; u += kThreads) {
                const int rn = u / kU2PerRow;
                const int chunk = u - rn * kU2PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 8u;
                cp_async_8(&s_code[buf][rn][chunk * 2], csrc);
            }
        }

        if (tid < CTA_N) {
            const int gn = n0 + tid;
            s_scale[buf][tid] = clamp_scale_f16(__ldg(
                scales + static_cast<size_t>(gn) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk_idx)));
        }
        cp_async_commit();
    };

    const int prime = (n_blks < (STAGES - 1)) ? n_blks : (STAGES - 1);
    for (int p = 0; p < prime; ++p) stage_block(p, p);

    float acc[kMTiles][4];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        acc[mt][0] = 0.0f; acc[mt][1] = 0.0f; acc[mt][2] = 0.0f; acc[mt][3] = 0.0f;
    }

    const int col0_local = warp * kMmaN + 2 * tid4;
    const int col1_local = col0_local + 1;

    for (int it = 0; it < n_blks; ++it) {
        const int cur = it % STAGES;
        const int fetch_it = it + (STAGES - 1);
        if (fetch_it < n_blks) {
            stage_block(fetch_it, fetch_it % STAGES);
            cp_async_wait_group<STAGES - 1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        float d_blk[kMTiles][4];
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            d_blk[mt][0] = 0.0f; d_blk[mt][1] = 0.0f; d_blk[mt][2] = 0.0f; d_blk[mt][3] = 0.0f;
        }

        const uint32_t* w_ptr = &s_code[cur][b_rn][0];
        uint32_t w_reg[8];
        if constexpr (KV == 4 && kMTiles <= 2) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_ptr);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_ptr + 4);
            w_reg[0] = w0.x; w_reg[1] = w0.y; w_reg[2] = w0.z; w_reg[3] = w0.w;
            w_reg[4] = w1.x; w_reg[5] = w1.y; w_reg[6] = w1.z; w_reg[7] = w1.w;
        }

#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k0 = kk * kMmaK;
            uint32_t b0, b1;
            if constexpr (KV == 4 && kMTiles <= 2) {
                b0 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4);
                b1 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4 + 4);
            } else {
                b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
            }
#pragma unroll
            for (int mt = 0; mt < kMTiles; ++mt) {
                const int ar0 = mt * kMmaM + group_id;
                const int ar1 = ar0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar0][k0 + 2 * tid4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar0][k0 + 2 * tid4 + 8]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar1][k0 + 2 * tid4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][ar1][k0 + 2 * tid4 + 8]);
                mma_m16n8k16(d_blk[mt], a0, a1, a2, a3, b0, b1);
            }
        }

        const float sc0 = h2f_u16(s_scale[cur][col0_local]);
        const float sc1 = h2f_u16(s_scale[cur][col1_local]);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            acc[mt][0] = __fmaf_rn(d_blk[mt][0], sc0, acc[mt][0]);
            acc[mt][1] = __fmaf_rn(d_blk[mt][1], sc1, acc[mt][1]);
            acc[mt][2] = __fmaf_rn(d_blk[mt][2], sc0, acc[mt][2]);
            acc[mt][3] = __fmaf_rn(d_blk[mt][3], sc1, acc[mt][3]);
        }
        __syncthreads();
    }

    const int out_n0 = out_col0 + col0_local;
    const int out_n1 = out_col0 + col1_local;
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = mt * kMmaM + group_id;
        const int r1 = r0 + 8;
        if (r0 < row_cnt) {
            float* dst0 = y_out + static_cast<size_t>(row_off + r0) * static_cast<size_t>(out_ld);
            dst0[out_n0] = acc[mt][0];
            dst0[out_n1] = acc[mt][1];
        }
        if (r1 < row_cnt) {
            float* dst1 = y_out + static_cast<size_t>(row_off + r1) * static_cast<size_t>(out_ld);
            dst1[out_n0] = acc[mt][2];
            dst1[out_n1] = acc[mt][3];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3c (Leap #3): Rotation-Invariant Persistent-Basis Unit RMSNorm
//   RMSNorm_unit(H x) == H * RMSNorm_unit(x) since ||H x||_2 == ||x||_2.
//   0 WHTs executed; 0 spills on sm_89.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 8)
mih_unit_rmsnorm_persistent_kernel(const float* __restrict__ h_hat_f32,
                                   uint16_t* __restrict__ y_hat_f16,
                                   int n_rows,
                                   int D,
                                   float eps) {
    using namespace haro::mih_mma_v2;
    const int row = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= n_rows) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float4* src4 = reinterpret_cast<const float4*>(h_hat_f32 + static_cast<size_t>(row) * static_cast<size_t>(D));
    const int n4 = D >> 2;
    float ss = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        const float4 v = __ldg(src4 + i);
        ss = __fmaf_rn(v.x, v.x, ss);
        ss = __fmaf_rn(v.y, v.y, ss);
        ss = __fmaf_rn(v.z, v.z, ss);
        ss = __fmaf_rn(v.w, v.w, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    const float inv_rms = rsqrtf(ss / static_cast<float>(D) + eps);
    uint2* dst2 = reinterpret_cast<uint2*>(y_hat_f16 + static_cast<size_t>(row) * static_cast<size_t>(D));
    for (int i = lane; i < n4; i += 32) {
        const float4 v = __ldg(src4 + i);
        const uint32_t p0 = static_cast<uint32_t>(f2h_u16(v.x * inv_rms))
                          | (static_cast<uint32_t>(f2h_u16(v.y * inv_rms)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(f2h_u16(v.z * inv_rms))
                          | (static_cast<uint32_t>(f2h_u16(v.w * inv_rms)) << 16);
        dst2[i] = make_uint2(p0, p1);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4 (Mih-MMA v2.1 Verify, HARO_MIH_MMA_VERIFY=1, default OFF):
//   CUDA-Graph-Safe Intra-CTA Split-K CTAM in {8, 16} Verify Kernels (M <= 16)
//   - Split Gate & Up across grid.x = (2*d_ff)/16 = 64 CTAs/group (CTA_N = 16)
//   - 2 warps along N x 2 warps along K (Intra-CTA Split-K: 2x K-parallelism,
//     64 B contiguous 2-block cp.async.cg burst, w_reg[8] reg cache, ZERO extra
//     reducer kernel launch, 0-spill sm_89 SASS, +0 B extra VRAM, ScaleShift=OFF)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 8)
mih_mma_v2_rot_f32_to_f16_kernel(const float* __restrict__ x_f32,
                                 uint16_t* __restrict__ x_hat_f16,
                                 int n_tok,
                                 int d_model) {
    using namespace haro::mih_mma_v2;
    const int nbc = d_model >> 7;
    const int warp_g = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (warp_g >= n_tok * nbc) return;

    const int tok = warp_g / nbc;
    const int cb = warp_g - tok * nbc;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    const float4 r = __ldg(reinterpret_cast<const float4*>(
        x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(d_model) + static_cast<size_t>(cb) * 128u) + lane);
    float v[4] = {r.x, r.y, r.z, r.w};
    warp_wht128_sign_f32_inplace(lane, v);

    const uint32_t p0 = static_cast<uint32_t>(f2h_u16(v[0])) | (static_cast<uint32_t>(f2h_u16(v[1])) << 16);
    const uint32_t p1 = static_cast<uint32_t>(f2h_u16(v[2])) | (static_cast<uint32_t>(f2h_u16(v[3])) << 16);
    *reinterpret_cast<uint2*>(
        x_hat_f16 + static_cast<size_t>(tok) * static_cast<size_t>(d_model) + static_cast<size_t>(cb) * 128u + 4u * lane) =
        make_uint2(p0, p1);
}

template <int KV, int CTA_M>
__global__ void __launch_bounds__(128, 4)
mih_mma_v21_verify_gu_kernel(const MihLayerDispatch disp,
                             const unsigned long long* __restrict__ grp_ptr,
                             const int32_t* __restrict__ grp_start,
                             const int32_t* __restrict__ n_groups,
                             const int32_t* __restrict__ ent_tok,
                             const uint16_t* __restrict__ x_hat_f16,
                             float* __restrict__ h_gate,
                             float* __restrict__ h_up) {
    using namespace haro::mih_mma_v2;
    static_assert(CTA_M == 8 || CTA_M == 16, "Mih-MMA v2.1 verify CTA_M in {8, 16}");

    const int g_idx = static_cast<int>(blockIdx.y);
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int raw_cnt = grp_start[g_idx + 1] - s0;
    if (raw_cnt <= 0) return;
    const int cnt = (raw_cnt < CTA_M) ? raw_cnt : CTA_M;

    constexpr int CTA_N = 16;
    constexpr int STAGES = 2;
    constexpr int kCodeBytes = TqtRate<KV>::bytes_per_block;
    constexpr int kCodeStride = 12;

    const int n_tiles_half = disp.d_ff / CTA_N;
    const int bx = static_cast<int>(blockIdx.x);
    const int role = (bx < n_tiles_half) ? 0 : 1;
    const int n0 = ((role == 0) ? bx : (bx - n_tiles_half)) * CTA_N;
    const int K = disp.d_model;
    const int n_blks = K >> 7;
    const int n_pairs = n_blks >> 1;

    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const uint8_t* codes = exp_base + disp.base_codes_off[role];
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[role]);

    __shared__ __align__(16) uint16_t s_x[STAGES][2][CTA_M][kBlk + 8];
    __shared__ __align__(16) uint32_t s_c[STAGES][2][CTA_N][kCodeStride];
    __shared__ __align__(16) uint16_t s_s[STAGES][2][CTA_N];
    __shared__ __align__(16) float s_red[CTA_M][CTA_N];
    __shared__ int32_t s_tok[CTA_M];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nw = warp & 1;
    const int kw = warp >> 1;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int b_rn = nw * kMmaN + group_id;

    if (tid < CTA_M) {
        s_tok[tid] = (tid < cnt) ? ent_tok[s0 + tid] : 0;
    }
    if (cnt < CTA_M) {
        const int tail_u4 = (CTA_M - cnt) * 32;
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            for (int idx = tid; idx < tail_u4; idx += 128) {
                const int rm = cnt + (idx >> 5);
                const int c8 = idx & 31;
                *reinterpret_cast<uint4*>(&s_x[st][c8 >> 4][rm][(c8 & 15) * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    auto stage_pair = [&](int pair_idx, int buf) {
        const int blk0 = pair_idx << 1;
        const int live_u4 = cnt * 32;
        for (int idx = tid; idx < live_u4; idx += 128) {
            const int rm = idx >> 5;
            const int c8 = idx & 31;
            const int tok = s_tok[rm];
            cp_async_16(&s_x[buf][c8 >> 4][rm][(c8 & 15) * 8],
                        x_hat_f16 + static_cast<size_t>(tok) * static_cast<size_t>(K)
                                  + static_cast<size_t>(blk0) * 128u + static_cast<size_t>(c8) * 8u);
        }
        if constexpr (kCodeBytes % 16 == 0) {
            constexpr int kU4PerBlk = kCodeBytes / 16;
            constexpr int kU4PerPair = 2 * kU4PerBlk;
            constexpr int total_u4 = CTA_N * kU4PerPair;
#pragma unroll
            for (int u = tid; u < total_u4; u += 128) {
                const int rn = u / kU4PerPair;
                const int chunk = u - rn * kU4PerPair;
                const int kb = chunk / kU4PerBlk;
                const int lc = chunk - kb * kU4PerBlk;
                const size_t off = (static_cast<size_t>(n0 + rn) * static_cast<size_t>(n_blks)
                                    + static_cast<size_t>(blk0 + kb)) * static_cast<size_t>(kCodeBytes)
                                 + static_cast<size_t>(lc) * 16u;
                cp_async_16(&s_c[buf][kb][rn][lc * 4], codes + off);
            }
        } else {
            constexpr int kU2PerBlk = kCodeBytes / 8;
            constexpr int kU2PerPair = 2 * kU2PerBlk;
            constexpr int total_u2 = CTA_N * kU2PerPair;
            for (int u = tid; u < total_u2; u += 128) {
                const int rn = u / kU2PerPair;
                const int chunk = u - rn * kU2PerPair;
                const int kb = chunk / kU2PerBlk;
                const int lc = chunk - kb * kU2PerBlk;
                const size_t off = (static_cast<size_t>(n0 + rn) * static_cast<size_t>(n_blks)
                                    + static_cast<size_t>(blk0 + kb)) * static_cast<size_t>(kCodeBytes)
                                 + static_cast<size_t>(lc) * 8u;
                cp_async_8(&s_c[buf][kb][rn][lc * 2], codes + off);
            }
        }
        if (tid < 2 * CTA_N) {
            const int kb = tid >> 4;
            const int rn = tid & 15;
            const size_t soff = static_cast<size_t>(n0 + rn) * static_cast<size_t>(n_blks)
                              + static_cast<size_t>(blk0 + kb);
            s_s[buf][kb][rn] = clamp_scale_f16(__ldg(scales + soff));
        }
        cp_async_commit();
    };

    stage_pair(0, 0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int col0_local = nw * kMmaN + 2 * tid4;
    const int col1_local = col0_local + 1;

    for (int it = 0; it < n_pairs; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (it + 1 < n_pairs) {
            stage_pair(it + 1, nxt);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t* w_ptr = &s_c[cur][kw][b_rn][0];
        uint32_t w_reg[8];
        if constexpr (KV == 4) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_ptr);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_ptr + 4);
            w_reg[0] = w0.x; w_reg[1] = w0.y; w_reg[2] = w0.z; w_reg[3] = w0.w;
            w_reg[4] = w1.x; w_reg[5] = w1.y; w_reg[6] = w1.z; w_reg[7] = w1.w;
        }

#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k0 = kk * kMmaK;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id][k0 + 2 * tid4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id][k0 + 2 * tid4 + 8]);
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (CTA_M == 16) {
                a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id + 8][k0 + 2 * tid4]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id + 8][k0 + 2 * tid4 + 8]);
            }
            uint32_t b0, b1;
            if constexpr (KV == 4) {
                b0 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4);
                b1 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4 + 4);
            } else {
                b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
            }
            mma_m16n8k16(d, a0, a1, a2, a3, b0, b1);
        }

        const float sc0 = h2f_u16(s_s[cur][kw][col0_local]);
        const float sc1 = h2f_u16(s_s[cur][kw][col1_local]);
        acc[0] = __fmaf_rn(d[0], sc0, acc[0]);
        acc[1] = __fmaf_rn(d[1], sc1, acc[1]);
        if constexpr (CTA_M == 16) {
            acc[2] = __fmaf_rn(d[2], sc0, acc[2]);
            acc[3] = __fmaf_rn(d[3], sc1, acc[3]);
        }
        __syncthreads();
    }

    if (kw == 1) {
        s_red[group_id][col0_local] = acc[0];
        s_red[group_id][col1_local] = acc[1];
        if constexpr (CTA_M == 16) {
            s_red[group_id + 8][col0_local] = acc[2];
            s_red[group_id + 8][col1_local] = acc[3];
        }
    }
    __syncthreads();

    if (kw == 0) {
        float* dst_mat = (role == 0) ? h_gate : h_up;
        if (group_id < cnt) {
            const size_t row = static_cast<size_t>(s0 + group_id) * static_cast<size_t>(disp.d_ff);
            dst_mat[row + n0 + col0_local] = acc[0] + s_red[group_id][col0_local];
            dst_mat[row + n0 + col1_local] = acc[1] + s_red[group_id][col1_local];
        }
        if constexpr (CTA_M == 16) {
            if (group_id + 8 < cnt) {
                const size_t row = static_cast<size_t>(s0 + group_id + 8) * static_cast<size_t>(disp.d_ff);
                dst_mat[row + n0 + col0_local] = acc[2] + s_red[group_id + 8][col0_local];
                dst_mat[row + n0 + col1_local] = acc[3] + s_red[group_id + 8][col1_local];
            }
        }
    }
}

__global__ void __launch_bounds__(128, 8)
mih_mma_v2_verify_silu_rot_kernel(const float* __restrict__ h_gate,
                                  const float* __restrict__ h_up,
                                  const int32_t* __restrict__ grp_start,
                                  const int32_t* __restrict__ n_groups,
                                  uint16_t* __restrict__ h_hat_f16,
                                  int d_ff) {
    using namespace haro::mih_mma_v2;
    const int g_idx = static_cast<int>(blockIdx.y);
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    const int cb = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    if (cb >= (d_ff >> 7)) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    for (int m = 0; m < cnt; ++m) {
        const size_t base = static_cast<size_t>(s0 + m) * static_cast<size_t>(d_ff) + static_cast<size_t>(cb) * 128u;
        const float4 g = __ldg(reinterpret_cast<const float4*>(h_gate + base) + lane);
        const float4 u = __ldg(reinterpret_cast<const float4*>(h_up + base) + lane);
        float v[4] = {
            silu_mul_f32(g.x, u.x),
            silu_mul_f32(g.y, u.y),
            silu_mul_f32(g.z, u.z),
            silu_mul_f32(g.w, u.w),
        };
        warp_wht128_sign_f32_inplace(lane, v);
        const uint32_t p0 = static_cast<uint32_t>(f2h_u16(v[0])) | (static_cast<uint32_t>(f2h_u16(v[1])) << 16);
        const uint32_t p1 = static_cast<uint32_t>(f2h_u16(v[2])) | (static_cast<uint32_t>(f2h_u16(v[3])) << 16);
        *reinterpret_cast<uint2*>(h_hat_f16 + base + 4u * lane) = make_uint2(p0, p1);
    }
}

template <int KV, int CTA_M>
__global__ void __launch_bounds__(128, 4)
mih_mma_v21_verify_down_kernel(const MihLayerDispatch disp,
                               const unsigned long long* __restrict__ grp_ptr,
                               const int32_t* __restrict__ grp_start,
                               const int32_t* __restrict__ n_groups,
                               const int32_t* __restrict__ ent_dst,
                               const uint16_t* __restrict__ h_hat_f16,
                               float* __restrict__ out_f32) {
    using namespace haro::mih_mma_v2;
    static_assert(CTA_M == 8 || CTA_M == 16, "Mih-MMA v2.1 verify CTA_M in {8, 16}");

    const int g_idx = static_cast<int>(blockIdx.y);
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int raw_cnt = grp_start[g_idx + 1] - s0;
    if (raw_cnt <= 0) return;
    const int cnt = (raw_cnt < CTA_M) ? raw_cnt : CTA_M;

    constexpr int CTA_N = 16;
    constexpr int STAGES = 2;
    constexpr int kCodeBytes = TqtRate<KV>::bytes_per_block;
    constexpr int kCodeStride = 12;

    const int n0 = static_cast<int>(blockIdx.x) * CTA_N;
    const int K = disp.d_ff;
    const int n_blks = K >> 7;
    const int n_pairs = n_blks >> 1;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const uint8_t* cd = exp_base + disp.base_codes_off[2];
    const uint16_t* sd = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[2]);

    __shared__ __align__(16) uint16_t s_x[STAGES][2][CTA_M][kBlk + 8];
    __shared__ __align__(16) uint32_t s_c[STAGES][2][CTA_N][kCodeStride];
    __shared__ __align__(16) uint16_t s_s[STAGES][2][CTA_N];
    __shared__ __align__(16) float s_red[CTA_M][CTA_N];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int nw = warp & 1;
    const int kw = warp >> 1;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int b_rn = nw * kMmaN + group_id;

    if (cnt < CTA_M) {
        const int tail_u4 = (CTA_M - cnt) * 32;
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            for (int idx = tid; idx < tail_u4; idx += 128) {
                const int rm = cnt + (idx >> 5);
                const int c8 = idx & 31;
                *reinterpret_cast<uint4*>(&s_x[st][c8 >> 4][rm][(c8 & 15) * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    auto stage_pair = [&](int pair_idx, int buf) {
        const int blk0 = pair_idx << 1;
        const int live_u4 = cnt * 32;
        for (int idx = tid; idx < live_u4; idx += 128) {
            const int rm = idx >> 5;
            const int c8 = idx & 31;
            cp_async_16(&s_x[buf][c8 >> 4][rm][(c8 & 15) * 8],
                        h_hat_f16 + static_cast<size_t>(s0 + rm) * static_cast<size_t>(K)
                                  + static_cast<size_t>(blk0) * 128u + static_cast<size_t>(c8) * 8u);
        }
        if constexpr (kCodeBytes % 16 == 0) {
            constexpr int kU4PerBlk = kCodeBytes / 16;
            constexpr int kU4PerPair = 2 * kU4PerBlk;
            constexpr int total_u4 = CTA_N * kU4PerPair;
#pragma unroll
            for (int u = tid; u < total_u4; u += 128) {
                const int rn = u / kU4PerPair;
                const int chunk = u - rn * kU4PerPair;
                const int kb = chunk / kU4PerBlk;
                const int lc = chunk - kb * kU4PerBlk;
                const size_t off = (static_cast<size_t>(n0 + rn) * static_cast<size_t>(n_blks)
                                    + static_cast<size_t>(blk0 + kb)) * static_cast<size_t>(kCodeBytes)
                                 + static_cast<size_t>(lc) * 16u;
                cp_async_16(&s_c[buf][kb][rn][lc * 4], cd + off);
            }
        } else {
            constexpr int kU2PerBlk = kCodeBytes / 8;
            constexpr int kU2PerPair = 2 * kU2PerBlk;
            constexpr int total_u2 = CTA_N * kU2PerPair;
            for (int u = tid; u < total_u2; u += 128) {
                const int rn = u / kU2PerPair;
                const int chunk = u - rn * kU2PerPair;
                const int kb = chunk / kU2PerBlk;
                const int lc = chunk - kb * kU2PerBlk;
                const size_t off = (static_cast<size_t>(n0 + rn) * static_cast<size_t>(n_blks)
                                    + static_cast<size_t>(blk0 + kb)) * static_cast<size_t>(kCodeBytes)
                                 + static_cast<size_t>(lc) * 8u;
                cp_async_8(&s_c[buf][kb][rn][lc * 2], cd + off);
            }
        }
        if (tid < 2 * CTA_N) {
            const int kb = tid >> 4;
            const int rn = tid & 15;
            const size_t soff = static_cast<size_t>(n0 + rn) * static_cast<size_t>(n_blks)
                              + static_cast<size_t>(blk0 + kb);
            s_s[buf][kb][rn] = clamp_scale_f16(__ldg(sd + soff));
        }
        cp_async_commit();
    };

    stage_pair(0, 0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int col0_local = nw * kMmaN + 2 * tid4;
    const int col1_local = col0_local + 1;

    for (int it = 0; it < n_pairs; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (it + 1 < n_pairs) {
            stage_pair(it + 1, nxt);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        float dd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t* w_ptr = &s_c[cur][kw][b_rn][0];
        uint32_t w_reg[8];
        if constexpr (KV == 4) {
            const uint4 w0 = *reinterpret_cast<const uint4*>(w_ptr);
            const uint4 w1 = *reinterpret_cast<const uint4*>(w_ptr + 4);
            w_reg[0] = w0.x; w_reg[1] = w0.y; w_reg[2] = w0.z; w_reg[3] = w0.w;
            w_reg[4] = w1.x; w_reg[5] = w1.y; w_reg[6] = w1.z; w_reg[7] = w1.w;
        }
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int k0 = kk * kMmaK;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id][k0 + 2 * tid4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id][k0 + 2 * tid4 + 8]);
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (CTA_M == 16) {
                a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id + 8][k0 + 2 * tid4]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][kw][group_id + 8][k0 + 2 * tid4 + 8]);
            }
            uint32_t b0, b1;
            if constexpr (KV == 4) {
                b0 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4);
                b1 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4 + 4);
            } else {
                b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
            }
            mma_m16n8k16(dd, a0, a1, a2, a3, b0, b1);
        }

        const float sc0 = h2f_u16(s_s[cur][kw][col0_local]);
        const float sc1 = h2f_u16(s_s[cur][kw][col1_local]);
        acc[0] = __fmaf_rn(dd[0], sc0, acc[0]);
        acc[1] = __fmaf_rn(dd[1], sc1, acc[1]);
        if constexpr (CTA_M == 16) {
            acc[2] = __fmaf_rn(dd[2], sc0, acc[2]);
            acc[3] = __fmaf_rn(dd[3], sc1, acc[3]);
        }
        __syncthreads();
    }

    if (kw == 1) {
        s_red[group_id][col0_local] = acc[0];
        s_red[group_id][col1_local] = acc[1];
        if constexpr (CTA_M == 16) {
            s_red[group_id + 8][col0_local] = acc[2];
            s_red[group_id + 8][col1_local] = acc[3];
        }
    }
    __syncthreads();

    if (kw == 0) {
        if (group_id < cnt) {
            const int dst_row = ent_dst[s0 + group_id];
            float* dst = out_f32 + static_cast<size_t>(dst_row) * static_cast<size_t>(disp.d_model);
            dst[n0 + col0_local] = acc[0] + s_red[group_id][col0_local];
            dst[n0 + col1_local] = acc[1] + s_red[group_id][col1_local];
        }
        if constexpr (CTA_M == 16) {
            if (group_id + 8 < cnt) {
                const int dst_row = ent_dst[s0 + group_id + 8];
                float* dst = out_f32 + static_cast<size_t>(dst_row) * static_cast<size_t>(disp.d_model);
                dst[n0 + col0_local] = acc[2] + s_red[group_id + 8][col0_local];
                dst[n0 + col1_local] = acc[3] + s_red[group_id + 8][col1_local];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5 (Laptop R82 — Mih-MMA v3 Wide-M Grouped Prefill, HARO_MIH_MMA_PREFILL=1):
//   - Supports CTA_M in {32, 64, 128}, CTA_N in {32, 64}, ScaleShift=OFF strictly.
//   - XOR-swizzled 128-half s_x (0 B padding, 0-way bank conflicts) + ldmatrix.x4.
//   - Register-cached TQT kv=4 words (w_reg[8]) enabled on ALL CTA_M including 64 & 128.
//   - Bit-exact K-block reduction order vs Mih-MMA v2 (0.00e+00 ULP diff).
// ---------------------------------------------------------------------------
template <int CTA_M, int CTA_N, int STAGES, bool HAS_SRC, int KV=6>
constexpr size_t v3_grouped_smem_bytes() noexcept {
    constexpr size_t sx_b = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_M) * 128u * sizeof(uint16_t);
    constexpr size_t sc_b = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * (KV==8?16u:12u) * sizeof(uint32_t);
    constexpr size_t ss_b = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * sizeof(uint16_t);
    constexpr size_t base = ((sx_b + sc_b + ss_b + 15u) & ~size_t(15u));
    return HAS_SRC ? ((base + static_cast<size_t>(CTA_M) * sizeof(int32_t) + 15u) & ~size_t(15u)) : base;
}

template <int KV, int CTA_M, int CTA_N, int WARPS_M, int WARPS_N, int STAGES, bool IS_GU, int MIN_BLOCKS>
__global__ void HARO_MMA_PREFILL_BOUNDS(3,(WARPS_M * WARPS_N) * 32, MIN_BLOCKS)
mih_mma_v3_grouped_prefill_kernel(const MihLayerDispatch disp,
                                  const MihMmaMTile* __restrict__ tiles,
                                  int n_m_tiles,
                                  const uint16_t* __restrict__ x_hat_f16,
                                  float* __restrict__ y_out) {
    using namespace haro::mih_mma_v2;
    using haro::mih_mma_v3::ldmatrix_x4;
    static constexpr int kWarps = WARPS_M * WARPS_N;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kWM = CTA_M / WARPS_M;
    static constexpr int kWN = CTA_N / WARPS_N;
    static constexpr int kWarpMTiles = kWM / kMmaM;
    static constexpr int kWarpNTiles = kWN / kMmaN;
    static constexpr int kCodeBytes = TqtRate<KV>::bytes_per_block;
    static constexpr int kCodeStride = (KV==8?16:12);
    static constexpr size_t kSxBytes = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_M) * 128u * sizeof(uint16_t);
    static constexpr size_t kScBytes = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * kCodeStride * sizeof(uint32_t);

    static_assert(CTA_M == 32 || CTA_M == 64 || CTA_M == 128, "v3 grouped CTA_M in {32, 64, 128}");
    static_assert(CTA_N == 32 || CTA_N == 64, "v3 grouped CTA_N in {32, 64}");
    static_assert(kWM == 32 || kWM == 64, "v3 grouped kWM in {32, 64}");
    static_assert(kWN == 8 || kWN == 16, "v3 grouped kWN in {8, 16}");

    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= n_m_tiles) return;

    const uint4 t4 = __ldg(reinterpret_cast<const uint4*>(tiles) + tile_id);
    const uint64_t addr = uint64_t(t4.x) | (uint64_t(t4.y) << 32);
    const int row_off = int(t4.z);
    const int row_cnt = int(t4.w);
    if (row_cnt <= 0) return;

    const int n_tile = static_cast<int>(blockIdx.x);
    int role = 2;
    int n0 = 0;
    int out_col0 = 0;
    int out_ld = disp.d_model;
    int K = disp.d_ff;
    if constexpr (IS_GU) {
        const int n_tiles_half = disp.d_ff / CTA_N;
        role = (n_tile < n_tiles_half) ? 0 : 1;
        const int local_nt = (role == 0) ? n_tile : (n_tile - n_tiles_half);
        n0 = local_nt * CTA_N;
        out_col0 = role * disp.d_ff + n0;
        out_ld = 2 * disp.d_ff;
        K = disp.d_model;
    } else {
        role = 2;
        n0 = n_tile * CTA_N;
        out_col0 = n0;
        out_ld = disp.d_model;
        K = disp.d_ff;
    }

    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(addr);
    const uint8_t* codes = exp_base + disp.base_codes_off[role];
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[role]);
    const int n_blks = K >> 7;

    extern __shared__ uint4 smem_raw_u4[];
    uint8_t* smem_raw = reinterpret_cast<uint8_t*>(smem_raw_u4);
    uint16_t* s_x_base = reinterpret_cast<uint16_t*>(smem_raw);
    uint32_t* s_code_base = reinterpret_cast<uint32_t*>(smem_raw + kSxBytes);
    uint16_t* s_scale_base = reinterpret_cast<uint16_t*>(smem_raw + kSxBytes + kScBytes);

    auto sx_ptr = [&](int stage, int rm, int swiz_c8) -> uint16_t* {
        return s_x_base + (static_cast<size_t>(stage) * static_cast<size_t>(CTA_M) + static_cast<size_t>(rm)) * 128u
                        + static_cast<size_t>(swiz_c8) * 8u;
    };
    auto sc_ptr = [&](int stage, int rn) -> uint32_t* {
        return s_code_base + (static_cast<size_t>(stage) * static_cast<size_t>(CTA_N) + static_cast<size_t>(rn)) * static_cast<size_t>(kCodeStride);
    };
    auto ss_ptr = [&](int stage, int rn) -> uint16_t* {
        return s_scale_base + static_cast<size_t>(stage) * static_cast<size_t>(CTA_N) + static_cast<size_t>(rn);
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int warp_n = warp % WARPS_N;
    const int warp_m = warp / WARPS_N;
    const int warp_m0 = warp_m * kWM;
    const int warp_n0 = warp_n * kWN;

    if (row_cnt < CTA_M) {
        const int tail_u4 = (CTA_M - row_cnt) * 16;
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            for (int idx = tid; idx < tail_u4; idx += kThreads) {
                const int rm = row_cnt + (idx >> 4);
                const int c8 = idx & 15;
                *reinterpret_cast<uint4*>(sx_ptr(st, rm, c8 ^ (rm & 7))) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    auto stage_block = [&](int blk_idx, int buf) {
        const int live_u4 = row_cnt * 16;
        for (int idx = tid; idx < live_u4; idx += kThreads) {
            const int rm = idx >> 4;
            const int c8 = idx & 15;
            const uint16_t* xsrc = x_hat_f16
                                 + static_cast<size_t>(row_off + rm) * static_cast<size_t>(K)
                                 + static_cast<size_t>(blk_idx) * 128u
                                 + static_cast<size_t>(c8) * 8u;
            cp_async_16(sx_ptr(buf, rm, c8 ^ (rm & 7)), xsrc);
        }

        if constexpr (kCodeBytes % 16 == 0) {
            constexpr int kU4PerRow = kCodeBytes / 16;
            constexpr int total_u4 = CTA_N * kU4PerRow;
#pragma unroll
            for (int u = tid; u < total_u4; u += kThreads) {
                const int rn = u / kU4PerRow;
                const int chunk = u - rn * kU4PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 16u;
                cp_async_16(sc_ptr(buf, rn) + chunk * 4, csrc);
            }
        } else {
            constexpr int kU2PerRow = kCodeBytes / 8;
            constexpr int total_u2 = CTA_N * kU2PerRow;
            for (int u = tid; u < total_u2; u += kThreads) {
                const int rn = u / kU2PerRow;
                const int chunk = u - rn * kU2PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 8u;
                cp_async_8(sc_ptr(buf, rn) + chunk * 2, csrc);
            }
        }

        if (tid < CTA_N) {
            const int gn = n0 + tid;
            *ss_ptr(buf, tid) = clamp_scale_f16(__ldg(
                scales + static_cast<size_t>(gn) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk_idx)));
        }
        cp_async_commit();
    };

    const int prime = (n_blks < (STAGES - 1)) ? n_blks : (STAGES - 1);
    for (int p = 0; p < prime; ++p) stage_block(p, p);

    float acc[kWarpNTiles][kWarpMTiles][4];
#pragma unroll
    for (int nt = 0; nt < kWarpNTiles; ++nt) {
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            acc[nt][mt][0] = 0.0f; acc[nt][mt][1] = 0.0f; acc[nt][mt][2] = 0.0f; acc[nt][mt][3] = 0.0f;
        }
    }

    const int lm_r_off = lane & 15;
    const int lm_c_hi = lane >> 4;

    for (int it = 0; it < n_blks; ++it) {
        const int cur = it % STAGES;
        const int fetch_it = it + (STAGES - 1);
        if (fetch_it < n_blks) {
            stage_block(fetch_it, fetch_it % STAGES);
            cp_async_wait_group<STAGES - 1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < kWarpNTiles; ++nt) {
            const int b_rn = warp_n0 + nt * kMmaN + group_id;
            const uint32_t* w_ptr = sc_ptr(cur, b_rn);

            uint32_t w_reg[8];
            if constexpr (KV == 4) {
                const uint4 w0 = *reinterpret_cast<const uint4*>(w_ptr);
                const uint4 w1 = *reinterpret_cast<const uint4*>(w_ptr + 4);
                w_reg[0] = w0.x; w_reg[1] = w0.y; w_reg[2] = w0.z; w_reg[3] = w0.w;
                w_reg[4] = w1.x; w_reg[5] = w1.y; w_reg[6] = w1.z; w_reg[7] = w1.w;
            }

            float d_blk[kWarpMTiles][4];
#pragma unroll
            for (int mt = 0; mt < kWarpMTiles; ++mt) {
                d_blk[mt][0] = 0.0f; d_blk[mt][1] = 0.0f; d_blk[mt][2] = 0.0f; d_blk[mt][3] = 0.0f;
            }

// Keep the ordered eight MMAs. Two groups of four avoid spilling
            // address temporaries at the original 128x32 register ceiling.
#if __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890
#pragma unroll (CTA_M == 128 && CTA_N == 32 && KV >= 5 ? 4 : 8)
#else
#pragma unroll
#endif
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t b0, b1;
                if constexpr (KV == 4) {
                    b0 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4);
                    b1 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4 + 4);
                } else {
                    b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                    b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
                }

                const int lm_c8 = (kk << 1) + lm_c_hi;
#pragma unroll
                for (int mt = 0; mt < kWarpMTiles; ++mt) {
                    const int lm_r = warp_m0 + mt * kMmaM + lm_r_off;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, sx_ptr(cur, lm_r, lm_c8 ^ (lm_r & 7)));
                    mma_m16n8k16(d_blk[mt], a0, a1, a2, a3, b0, b1);
                }
            }

            const int col0_local = warp_n0 + nt * kMmaN + 2 * tid4;
            const float sc0 = h2f_u16(*ss_ptr(cur, col0_local));
            const float sc1 = h2f_u16(*ss_ptr(cur, col0_local + 1));
#pragma unroll
            for (int mt = 0; mt < kWarpMTiles; ++mt) {
                acc[nt][mt][0] = __fmaf_rn(d_blk[mt][0], sc0, acc[nt][mt][0]);
                acc[nt][mt][1] = __fmaf_rn(d_blk[mt][1], sc1, acc[nt][mt][1]);
                acc[nt][mt][2] = __fmaf_rn(d_blk[mt][2], sc0, acc[nt][mt][2]);
                acc[nt][mt][3] = __fmaf_rn(d_blk[mt][3], sc1, acc[nt][mt][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < kWarpNTiles; ++nt) {
        const int out_n0 = out_col0 + warp_n0 + nt * kMmaN + 2 * tid4;
        const int out_n1 = out_n0 + 1;
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            const int r0 = warp_m0 + mt * kMmaM + group_id;
            const int r1 = r0 + 8;
            if (r0 < row_cnt) {
                float* dst0 = y_out + static_cast<size_t>(row_off + r0) * static_cast<size_t>(out_ld);
                dst0[out_n0] = acc[nt][mt][0];
                dst0[out_n1] = acc[nt][mt][1];
            }
            if (r1 < row_cnt) {
                float* dst1 = y_out + static_cast<size_t>(row_off + r1) * static_cast<size_t>(out_ld);
                dst1[out_n0] = acc[nt][mt][2];
                dst1[out_n1] = acc[nt][mt][3];
            }
        }
    }
}

template <int KV, int CTA_M, int CTA_N, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLOCKS>
__global__ void HARO_MMA_PREFILL_BOUNDS(3,(WARPS_M * WARPS_N) * 32, MIN_BLOCKS)
mih_mma_v3_grouped_prefill_indexed_gu_kernel(const MihLayerDispatch disp,
                                             const MihMmaMTile* __restrict__ tiles,
                                             int n_m_tiles,
                                             const uint16_t* __restrict__ x_unique_hat_f16,
                                             const int32_t* __restrict__ src_dev,
                                             float* __restrict__ y_out) {
    using namespace haro::mih_mma_v2;
    using haro::mih_mma_v3::ldmatrix_x4;
    static constexpr int kWarps = WARPS_M * WARPS_N;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kWM = CTA_M / WARPS_M;
    static constexpr int kWN = CTA_N / WARPS_N;
    static constexpr int kWarpMTiles = kWM / kMmaM;
    static constexpr int kWarpNTiles = kWN / kMmaN;
    static constexpr int kCodeBytes = TqtRate<KV>::bytes_per_block;
    static constexpr int kCodeStride = (KV==8?16:12);
    static constexpr size_t kSxBytes = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_M) * 128u * sizeof(uint16_t);
    static constexpr size_t kScBytes = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * kCodeStride * sizeof(uint32_t);
    static constexpr size_t kSsBytes = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * sizeof(uint16_t);
    static constexpr size_t kSrcOff = ((kSxBytes + kScBytes + kSsBytes + 15u) & ~size_t(15u));

    static_assert(CTA_M == 32 || CTA_M == 64 || CTA_M == 128, "v3 indexed CTA_M in {32, 64, 128}");
    static_assert(CTA_N == 32 || CTA_N == 64, "v3 indexed CTA_N in {32, 64}");

    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= n_m_tiles) return;

    const uint4 t4 = __ldg(reinterpret_cast<const uint4*>(tiles) + tile_id);
    const uint64_t addr = uint64_t(t4.x) | (uint64_t(t4.y) << 32);
    const int row_off = int(t4.z);
    const int row_cnt = int(t4.w);
    if (row_cnt <= 0) return;

    const int n_tile = static_cast<int>(blockIdx.x);
    const int n_tiles_half = disp.d_ff / CTA_N;
    const int role = (n_tile < n_tiles_half) ? 0 : 1;
    const int local_nt = (role == 0) ? n_tile : (n_tile - n_tiles_half);
    const int n0 = local_nt * CTA_N;
    const int out_col0 = role * disp.d_ff + n0;
    const int out_ld = 2 * disp.d_ff;
    const int K = disp.d_model;

    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(addr);
    const uint8_t* codes = exp_base + disp.base_codes_off[role];
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[role]);
    const int n_blks = K >> 7;

    extern __shared__ uint4 smem_raw_u4[];
    uint8_t* smem_raw = reinterpret_cast<uint8_t*>(smem_raw_u4);
    uint16_t* s_x_base = reinterpret_cast<uint16_t*>(smem_raw);
    uint32_t* s_code_base = reinterpret_cast<uint32_t*>(smem_raw + kSxBytes);
    uint16_t* s_scale_base = reinterpret_cast<uint16_t*>(smem_raw + kSxBytes + kScBytes);
    int32_t* s_src = reinterpret_cast<int32_t*>(smem_raw + kSrcOff);

    auto sx_ptr = [&](int stage, int rm, int swiz_c8) -> uint16_t* {
        return s_x_base + (static_cast<size_t>(stage) * static_cast<size_t>(CTA_M) + static_cast<size_t>(rm)) * 128u
                        + static_cast<size_t>(swiz_c8) * 8u;
    };
    auto sc_ptr = [&](int stage, int rn) -> uint32_t* {
        return s_code_base + (static_cast<size_t>(stage) * static_cast<size_t>(CTA_N) + static_cast<size_t>(rn)) * static_cast<size_t>(kCodeStride);
    };
    auto ss_ptr = [&](int stage, int rn) -> uint16_t* {
        return s_scale_base + static_cast<size_t>(stage) * static_cast<size_t>(CTA_N) + static_cast<size_t>(rn);
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid4 = lane & 3;
    const int warp_n = warp % WARPS_N;
    const int warp_m = warp / WARPS_N;
    const int warp_m0 = warp_m * kWM;
    const int warp_n0 = warp_n * kWN;

    if (tid < CTA_M) {
        s_src[tid] = (tid < row_cnt) ? __ldg(src_dev + row_off + tid) : 0;
    }
    if (row_cnt < CTA_M) {
        const int tail_u4 = (CTA_M - row_cnt) * 16;
#pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            for (int idx = tid; idx < tail_u4; idx += kThreads) {
                const int rm = row_cnt + (idx >> 4);
                const int c8 = idx & 15;
                *reinterpret_cast<uint4*>(sx_ptr(st, rm, c8 ^ (rm & 7))) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    auto stage_block = [&](int blk_idx, int buf) {
        const int live_u4 = row_cnt * 16;
        for (int idx = tid; idx < live_u4; idx += kThreads) {
            const int rm = idx >> 4;
            const int c8 = idx & 15;
            const int tok = s_src[rm];
            const uint16_t* xsrc = x_unique_hat_f16
                                 + static_cast<size_t>(tok) * static_cast<size_t>(K)
                                 + static_cast<size_t>(blk_idx) * 128u
                                 + static_cast<size_t>(c8) * 8u;
            cp_async_16(sx_ptr(buf, rm, c8 ^ (rm & 7)), xsrc);
        }

        if constexpr (kCodeBytes % 16 == 0) {
            constexpr int kU4PerRow = kCodeBytes / 16;
            constexpr int total_u4 = CTA_N * kU4PerRow;
#pragma unroll
            for (int u = tid; u < total_u4; u += kThreads) {
                const int rn = u / kU4PerRow;
                const int chunk = u - rn * kU4PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 16u;
                cp_async_16(sc_ptr(buf, rn) + chunk * 4, csrc);
            }
        } else {
            constexpr int kU2PerRow = kCodeBytes / 8;
            constexpr int total_u2 = CTA_N * kU2PerRow;
            for (int u = tid; u < total_u2; u += kThreads) {
                const int rn = u / kU2PerRow;
                const int chunk = u - rn * kU2PerRow;
                const int gn = n0 + rn;
                const uint8_t* csrc = codes
                                    + (static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                       + static_cast<size_t>(blk_idx)) * static_cast<size_t>(kCodeBytes)
                                    + static_cast<size_t>(chunk) * 8u;
                cp_async_8(sc_ptr(buf, rn) + chunk * 2, csrc);
            }
        }

        if (tid < CTA_N) {
            const int gn = n0 + tid;
            *ss_ptr(buf, tid) = clamp_scale_f16(__ldg(
                scales + static_cast<size_t>(gn) * static_cast<size_t>(n_blks) + static_cast<size_t>(blk_idx)));
        }
        cp_async_commit();
    };

    const int prime = (n_blks < (STAGES - 1)) ? n_blks : (STAGES - 1);
    for (int p = 0; p < prime; ++p) stage_block(p, p);

    float acc[kWarpNTiles][kWarpMTiles][4];
#pragma unroll
    for (int nt = 0; nt < kWarpNTiles; ++nt) {
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            acc[nt][mt][0] = 0.0f; acc[nt][mt][1] = 0.0f; acc[nt][mt][2] = 0.0f; acc[nt][mt][3] = 0.0f;
        }
    }

    const int lm_r_off = lane & 15;
    const int lm_c_hi = lane >> 4;

    for (int it = 0; it < n_blks; ++it) {
        const int cur = it % STAGES;
        const int fetch_it = it + (STAGES - 1);
        if (fetch_it < n_blks) {
            stage_block(fetch_it, fetch_it % STAGES);
            cp_async_wait_group<STAGES - 1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < kWarpNTiles; ++nt) {
            const int b_rn = warp_n0 + nt * kMmaN + group_id;
            const uint32_t* w_ptr = sc_ptr(cur, b_rn);

            uint32_t w_reg[8];
            if constexpr (KV == 4) {
                const uint4 w0 = *reinterpret_cast<const uint4*>(w_ptr);
                const uint4 w1 = *reinterpret_cast<const uint4*>(w_ptr + 4);
                w_reg[0] = w0.x; w_reg[1] = w0.y; w_reg[2] = w0.z; w_reg[3] = w0.w;
                w_reg[4] = w1.x; w_reg[5] = w1.y; w_reg[6] = w1.z; w_reg[7] = w1.w;
            }

            float d_blk[kWarpMTiles][4];
#pragma unroll
            for (int mt = 0; mt < kWarpMTiles; ++mt) {
                d_blk[mt][0] = 0.0f; d_blk[mt][1] = 0.0f; d_blk[mt][2] = 0.0f; d_blk[mt][3] = 0.0f;
            }

#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t b0, b1;
                if constexpr (KV == 4) {
                    b0 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4);
                    b1 = tqt_step_f16x2<4>(w_reg, 8 * kk + tid4 + 4);
                } else {
                    b0 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4);
                    b1 = tqt_step_f16x2<KV>(w_ptr, 8 * kk + tid4 + 4);
                }

                const int lm_c8 = (kk << 1) + lm_c_hi;
#pragma unroll
                for (int mt = 0; mt < kWarpMTiles; ++mt) {
                    const int lm_r = warp_m0 + mt * kMmaM + lm_r_off;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, sx_ptr(cur, lm_r, lm_c8 ^ (lm_r & 7)));
                    mma_m16n8k16(d_blk[mt], a0, a1, a2, a3, b0, b1);
                }
            }

            const int col0_local = warp_n0 + nt * kMmaN + 2 * tid4;
            const float sc0 = h2f_u16(*ss_ptr(cur, col0_local));
            const float sc1 = h2f_u16(*ss_ptr(cur, col0_local + 1));
#pragma unroll
            for (int mt = 0; mt < kWarpMTiles; ++mt) {
                acc[nt][mt][0] = __fmaf_rn(d_blk[mt][0], sc0, acc[nt][mt][0]);
                acc[nt][mt][1] = __fmaf_rn(d_blk[mt][1], sc1, acc[nt][mt][1]);
                acc[nt][mt][2] = __fmaf_rn(d_blk[mt][2], sc0, acc[nt][mt][2]);
                acc[nt][mt][3] = __fmaf_rn(d_blk[mt][3], sc1, acc[nt][mt][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < kWarpNTiles; ++nt) {
        const int out_n0 = out_col0 + warp_n0 + nt * kMmaN + 2 * tid4;
        const int out_n1 = out_n0 + 1;
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            const int r0 = warp_m0 + mt * kMmaM + group_id;
            const int r1 = r0 + 8;
            if (r0 < row_cnt) {
                float* dst0 = y_out + static_cast<size_t>(row_off + r0) * static_cast<size_t>(out_ld);
                dst0[out_n0] = acc[nt][mt][0];
                dst0[out_n1] = acc[nt][mt][1];
            }
            if (r1 < row_cnt) {
                float* dst1 = y_out + static_cast<size_t>(row_off + r1) * static_cast<size_t>(out_ld);
                dst1[out_n0] = acc[nt][mt][2];
                dst1[out_n1] = acc[nt][mt][3];
            }
        }
    }
}

}  // namespace haro::kernels::mih::mma_v2

#undef HARO_MMA_PREFILL_BOUNDS

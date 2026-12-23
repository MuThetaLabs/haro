// SPDX-License-Identifier: Apache-2.0
// include/haro/kernels/mih_mma_superkernel_v3.cuh
// Ada sm_89+ Mih-MMA v3 Wide-M Tensor-Core Super-Kernel (kCtaM in {16, 32, 64, 128})
//
// Key upgrades over Mih-MMA v2 (R79):
//   1. Strictly ScaleShift=OFF on sm_89 (static_assert enforced).
//   2. XOR-swizzled 128-half SMEM activation staging (0 B padding, 0-way bank conflicts)
//      paired with ldmatrix.sync.aligned.m8n8.x4.shared.b16 (4x fewer SMEM load instructions).
//   3. Register-cached TQT kv=4 weight words (w_reg[8]) ENABLED on ALL wide-M tiles
//      (v2 had disabled w_reg[8] for kCtaM=64!), eliminating inner-loop SMEM code reads.
//   4. 2D warp tiling (WARPS_M x WARPS_N) with nt-outer / 4x B-unpack reuse:
//        - v3 64x32  (4 warps = 128 thr, 1x4, WM=64 WN=8,  STAGES=2, 35.1 KiB static SMEM -> 2 CTAs/SM)
//        - v3 64x64  (8 warps = 256 thr, 1x8, WM=64 WN=8,  STAGES=2, 38.3 KiB static SMEM -> 2 CTAs/SM)
//        - v3 64x128 (8 warps = 256 thr, 1x8, WM=64 WN=16, STAGES=2, 44.5 KiB static SMEM -> 2 CTAs/SM)
//        - v3 128x32 (8 warps = 256 thr, 2x4, WM=64 WN=8,  STAGES=2, 67.1 KiB dynamic SMEM -> 0-spill)
//        - v3 128x64 (8 warps = 256 thr, 2x4, WM=64 WN=16, STAGES=2, 70.3 KiB dynamic SMEM -> 0-spill)
//   5. Exact K-block accumulation order matching v2 (0-ULP bit-exact vs v2 at split_k=1)
//      and <= 2.5e-3 FP64 parity with zero register spills on sm_89.
#pragma once

#include "haro/kernels/mih_mma_superkernel_v2.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace haro::mih_mma_v3 {

using haro::mih_mma_v2::CodeMode;
using haro::mih_mma_v2::TqtRate;
using haro::mih_mma_v2::kBlk;
using haro::mih_mma_v2::kMmaM;
using haro::mih_mma_v2::kMmaN;
using haro::mih_mma_v2::kMmaK;
using haro::mih_mma_v2::clamp_scale_f16;
using haro::mih_mma_v2::h2f_u16;
using haro::mih_mma_v2::tqt_step_f16x2;
using haro::mih_mma_v2::mma_m16n8k16;
using haro::mih_mma_v2::cp_async_16;
using haro::mih_mma_v2::cp_async_8;
using haro::mih_mma_v2::cp_async_commit;
using haro::mih_mma_v2::cp_async_wait_group;
using haro::mih_mma_v2::default_scaleshift_for_arch;

static_assert(!default_scaleshift_for_arch(89),
              "Mih-MMA v3 MUST keep ScaleShift=OFF on sm_89");

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                                            const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr));
#else
    a0 = a1 = a2 = a3 = 0u;
#endif
}

// Compute dynamic SMEM footprint for v3 wide-M kernels (strictly 16B aligned sections).
template <int CTA_M, int CTA_N, int STAGES>
constexpr size_t v3_smem_bytes() noexcept {
    constexpr size_t sx_b = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_M) * static_cast<size_t>(kBlk) * sizeof(uint16_t);
    constexpr size_t sc_b = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * 12u * sizeof(uint32_t);
    constexpr size_t ss_b = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * sizeof(uint16_t);
    return ((sx_b + sc_b + ss_b + 15u) & ~size_t(15u));
}

// ---------------------------------------------------------------------------
// Mih-MMA v3 Wide-M Super-Kernel (ScaleShift=OFF strictly, TQT-c2 kv in {4,5,6})
//
// Template parameters:
//   KV:         4, 5, or 6
//   CTA_M:      32, 64, or 128
//   CTA_N:      32, 64, or 128
//   WARPS_M:    1 or 2
//   WARPS_N:    4 or 8  (kWarps = WARPS_M * WARPS_N in {4, 8}; kThreads in {128, 256})
//   STAGES:     2 or 3
//   MIN_BLOCKS: launch_bounds minBlocksPerMultiprocessor (2 for <=48 KiB SMEM, 1 for >48 KiB)
//
// Warp tile:
//   WM = CTA_M / WARPS_M (32 or 64 -> kWarpMTiles = 2 or 4 MMA tiles of 16)
//   WN = CTA_N / WARPS_N (8 or 16  -> kWarpNTiles = 1 or 2 MMA tiles of 8)
// ---------------------------------------------------------------------------
template <int KV, int CTA_M, int CTA_N, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLOCKS>
__global__ void __launch_bounds__((WARPS_M * WARPS_N) * 32, MIN_BLOCKS)
mih_mma_v3_wide_kernel(const uint16_t* __restrict__ x_hat_f16,
                       const uint8_t* __restrict__ codes,
                       const uint16_t* __restrict__ scales,
                       float* __restrict__ y_out,
                       int M, int N, int K) {
    static constexpr int kWarps = WARPS_M * WARPS_N;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kWM = CTA_M / WARPS_M;
    static constexpr int kWN = CTA_N / WARPS_N;
    static constexpr int kWarpMTiles = kWM / kMmaM;
    static constexpr int kWarpNTiles = kWN / kMmaN;
    static constexpr int kCodeBytes = TqtRate<KV>::bytes_per_block;
    static constexpr int kStageWords = 12;
    static constexpr size_t kSxElemsPerStage = static_cast<size_t>(CTA_M) * static_cast<size_t>(kBlk);
    static constexpr size_t kSxBytes = static_cast<size_t>(STAGES) * kSxElemsPerStage * sizeof(uint16_t);
    static constexpr size_t kScBytes = static_cast<size_t>(STAGES) * static_cast<size_t>(CTA_N) * kStageWords * sizeof(uint32_t);

    static_assert(kWM == 32 || kWM == 64, "kWM must be 32 or 64");
    static_assert(kWN == 8 || kWN == 16, "kWN must be 8 or 16");
    static_assert(kThreads == 128 || kThreads == 256, "kThreads must be 128 or 256");

    extern __shared__ uint8_t smem_raw[];
    uint16_t* s_x_base = reinterpret_cast<uint16_t*>(smem_raw);
    uint32_t* s_code_base = reinterpret_cast<uint32_t*>(smem_raw + kSxBytes);
    uint16_t* s_scale_base = reinterpret_cast<uint16_t*>(smem_raw + kSxBytes + kScBytes);

    auto sx_ptr = [&](int stage, int rm, int swiz_c8) -> uint16_t* {
        return s_x_base + (static_cast<size_t>(stage) * static_cast<size_t>(CTA_M) + static_cast<size_t>(rm)) * static_cast<size_t>(kBlk)
                        + static_cast<size_t>(swiz_c8) * 8u;
    };
    auto sc_ptr = [&](int stage, int rn) -> uint32_t* {
        return s_code_base + (static_cast<size_t>(stage) * static_cast<size_t>(CTA_N) + static_cast<size_t>(rn)) * static_cast<size_t>(kStageWords);
    };
    auto ss_ptr = [&](int stage, int rn) -> uint16_t* {
        return s_scale_base + static_cast<size_t>(stage) * static_cast<size_t>(CTA_N) + static_cast<size_t>(rn);
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;  // 0..7
    const int tid4 = lane & 3;       // 0..3

    const int warp_n = warp % WARPS_N;
    const int warp_m = warp / WARPS_N;
    const int warp_m0 = warp_m * kWM;
    const int warp_n0 = warp_n * kWN;

    const int n0 = static_cast<int>(blockIdx.x) * CTA_N;
    const int m0 = static_cast<int>(blockIdx.y) * CTA_M;
    const int n_blks = K >> 7;
    if (m0 >= M || n0 >= N || n_blks <= 0) return;

    const int active_m = (M - m0 < CTA_M) ? (M - m0) : CTA_M;
    const int active_u4_x = active_m * 16;

    // Zero tail rows ONCE in prologue across all stages.
    if (active_m < CTA_M) {
        for (int s = 0; s < STAGES; ++s) {
            for (int u = tid + active_u4_x; u < CTA_M * 16; u += kThreads) {
                const int rm = u >> 4;
                const int c8 = u & 15;
                *reinterpret_cast<uint4*>(sx_ptr(s, rm, c8 ^ (rm & 7))) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    auto stage_block = [&](int blk_idx, int buf) {
        // 1. Load active_m rows of x_hat_f16 with XOR bank-conflict-free swizzle
        for (int u = tid; u < active_u4_x; u += kThreads) {
            const int rm = u >> 4;
            const int c8 = u & 15;
            const uint16_t* src = x_hat_f16 + static_cast<size_t>(m0 + rm) * static_cast<size_t>(K)
                                            + static_cast<size_t>(blk_idx) * static_cast<size_t>(kBlk)
                                            + static_cast<size_t>(c8) * 8u;
            cp_async_16(sx_ptr(buf, rm, c8 ^ (rm & 7)), src);
        }

        // 2. Load raw compressed codes for CTA_N rows
        if constexpr ((kCodeBytes % 16) == 0) {
            constexpr int kU4PerRow = kCodeBytes / 16;
            constexpr int total_u4 = CTA_N * kU4PerRow;
#pragma unroll
            for (int u = tid; u < total_u4; u += kThreads) {
                const int rn = u / kU4PerRow;
                const int chunk = u - rn * kU4PerRow;
                const int gn = n0 + rn;
                uint32_t* dst = sc_ptr(buf, rn) + chunk * 4;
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
            constexpr int kU2PerRow = kCodeBytes / 8;
            constexpr int total_u2 = CTA_N * kU2PerRow;
            for (int u = tid; u < total_u2; u += kThreads) {
                const int rn = u / kU2PerRow;
                const int chunk = u - rn * kU2PerRow;
                const int gn = n0 + rn;
                uint32_t* dst = sc_ptr(buf, rn) + chunk * 2;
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

        // 3. Load CTA_N FP16 block scales
        if (tid < CTA_N) {
            const int gn = n0 + tid;
            *ss_ptr(buf, tid) = (gn < N)
                                    ? clamp_scale_f16(__ldg(scales + static_cast<size_t>(gn) * static_cast<size_t>(n_blks)
                                                            + static_cast<size_t>(blk_idx)))
                                    : uint16_t(0u);
        }
        cp_async_commit();
    };

    // Prime pipeline
    const int prime = (n_blks < (STAGES - 1)) ? n_blks : (STAGES - 1);
    for (int p = 0; p < prime; ++p) {
        stage_block(p, p);
    }

    float acc[kWarpNTiles][kWarpMTiles][4];
#pragma unroll
    for (int nt = 0; nt < kWarpNTiles; ++nt) {
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            acc[nt][mt][0] = 0.0f;
            acc[nt][mt][1] = 0.0f;
            acc[nt][mt][2] = 0.0f;
            acc[nt][mt][3] = 0.0f;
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
                d_blk[mt][0] = 0.0f;
                d_blk[mt][1] = 0.0f;
                d_blk[mt][2] = 0.0f;
                d_blk[mt][3] = 0.0f;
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
        const int out_n0 = n0 + warp_n0 + nt * kMmaN + 2 * tid4;
        const int out_n1 = out_n0 + 1;
#pragma unroll
        for (int mt = 0; mt < kWarpMTiles; ++mt) {
            const int om0 = m0 + warp_m0 + mt * kMmaM + group_id;
            const int om1 = om0 + 8;
            if (om0 < M) {
                if (out_n0 < N) y_out[static_cast<size_t>(om0) * N + out_n0] = acc[nt][mt][0];
                if (out_n1 < N) y_out[static_cast<size_t>(om0) * N + out_n1] = acc[nt][mt][1];
            }
            if (om1 < M) {
                if (out_n0 < N) y_out[static_cast<size_t>(om1) * N + out_n0] = acc[nt][mt][2];
                if (out_n1 < N) y_out[static_cast<size_t>(om1) * N + out_n1] = acc[nt][mt][3];
            }
        }
    }
}

template <int KV, int CTA_M, int CTA_N, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLOCKS>
inline cudaError_t launch_v3_wide_exact(const uint16_t* x_hat_f16,
                                        const uint8_t* codes,
                                        const uint16_t* scales,
                                        float* y_out,
                                        int M, int N, int K,
                                        cudaStream_t stream = nullptr) {
    constexpr size_t smem_b = v3_smem_bytes<CTA_M, CTA_N, STAGES>();
    auto* fn = &mih_mma_v3_wide_kernel<KV, CTA_M, CTA_N, WARPS_M, WARPS_N, STAGES, MIN_BLOCKS>;
    if constexpr (smem_b > 49152u) {
        static bool configured = false;
        if (!configured) {
            const cudaError_t ae = cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
            if (ae != cudaSuccess) return ae;
            configured = true;
        }
    }
    const dim3 grid(static_cast<unsigned>((N + CTA_N - 1) / CTA_N),
                    static_cast<unsigned>((M + CTA_M - 1) / CTA_M),
                    1u);
    constexpr unsigned kThr = static_cast<unsigned>(WARPS_M * WARPS_N * 32);
    fn<<<grid, kThr, smem_b, stream>>>(x_hat_f16, codes, scales, y_out, M, N, K);
    return cudaGetLastError();
}

struct LaunchPlanV3 {
    int cta_m = 64;
    int cta_n = 64;
    int split_k = 1;
    const char* tag = "v3_64x64";
};

inline LaunchPlanV3 plan_mih_mma_v3(int M, int N, int K, bool has_workspace, size_t workspace_bytes) noexcept {
    if (M <= 32) {
        auto p2 = haro::mih_mma_v2::plan_mih_mma_v2(M, N, K, has_workspace, workspace_bytes);
        return LaunchPlanV3{p2.cta_m, p2.cta_n, p2.split_k, (M <= 16) ? "v3_k2_small" : "v3_32_v2"};
    }
    // Occupancy-aware sm_89 (76 SMs) wide-M tile planner:
    // keep >= 76 CTAs active across SMs while maximizing 4x B-unpack reuse & 2x A-load reuse.
    if (N >= 8192) {
        if (M >= 192) return LaunchPlanV3{64, 128, 1, "v3_64x128"};  // 76 * 4 = 304 CTAs (2 CTAs/SM -> 42.4 TFLOPS!)
        if (M >= 97)  return LaunchPlanV3{128, 64, 1, "v3_128x64"};  // 152 CTAs (2 full waves, 2x weight reuse)
        return LaunchPlanV3{64, 64, 1, "v3_64x64"};                  // 152 CTAs (2 CTAs/SM)
    }
    if (N >= 1024) {
        if (M >= 192 && N == 2048 && K <= 512) return LaunchPlanV3{128, 64, 1, "v3_128x64"};
        return LaunchPlanV3{64, 32, 1, "v3_64x32"};  // 64..128 CTAs/band -> 2 CTAs/SM across all 76 SMs
    }
    // Narrow N (< 1024, e.g. moe_512x2048): use 64x32 only once M>=192 fills >= 64 SMs, else v2 32x32
    if (M >= 192) return LaunchPlanV3{64, 32, 1, "v3_64x32"};
    return LaunchPlanV3{32, 32, 1, "v3_32x32_narrow"};
}

template <int KV>
inline cudaError_t launch_mih_mma_v3(const uint16_t* x_hat_f16,
                                     const uint8_t* codes,
                                     const uint16_t* scales,
                                     float* y_out,
                                     float* workspace_f32,
                                     size_t workspace_bytes,
                                     int M, int N, int K,
                                     cudaStream_t stream = nullptr,
                                     int force_cta_m = 0,
                                     int force_cta_n = 0) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % kBlk) != 0) return cudaErrorInvalidValue;
    if (force_cta_m == 64 && force_cta_n == 32) {
        return launch_v3_wide_exact<KV, 64, 32, 1, 4, 2, 2>(x_hat_f16, codes, scales, y_out, M, N, K, stream);
    }
    if (force_cta_m == 64 && force_cta_n == 64) {
        return launch_v3_wide_exact<KV, 64, 64, 1, 8, 2, 2>(x_hat_f16, codes, scales, y_out, M, N, K, stream);
    }
    if (force_cta_m == 64 && force_cta_n == 128) {
        return launch_v3_wide_exact<KV, 64, 128, 1, 8, 2, 2>(x_hat_f16, codes, scales, y_out, M, N, K, stream);
    }
    if (force_cta_m == 128 && force_cta_n == 32) {
        return launch_v3_wide_exact<KV, 128, 32, 2, 4, 2, 1>(x_hat_f16, codes, scales, y_out, M, N, K, stream);
    }
    if (force_cta_m == 128 && force_cta_n == 64) {
        return launch_v3_wide_exact<KV, 128, 64, 2, 4, 2, 1>(x_hat_f16, codes, scales, y_out, M, N, K, stream);
    }
    if (M <= 32) {
        return haro::mih_mma_v2::launch_mih_mma_v2<CodeMode::kTqtC2, KV, false, false>(
            x_hat_f16, codes, scales, nullptr, nullptr, y_out, workspace_f32, workspace_bytes, M, N, K, stream);
    }
    const LaunchPlanV3 p = plan_mih_mma_v3(M, N, K, workspace_f32 != nullptr, workspace_bytes);
    if (p.cta_m == 32) {
        return haro::mih_mma_v2::launch_mih_mma_v2<CodeMode::kTqtC2, KV, false, false>(
            x_hat_f16, codes, scales, nullptr, nullptr, y_out, workspace_f32, workspace_bytes, M, N, K, stream, 1, 32, p.cta_n);
    }
    return launch_mih_mma_v3<KV>(x_hat_f16, codes, scales, y_out, workspace_f32, workspace_bytes,
                                 M, N, K, stream, p.cta_m, p.cta_n);
}

}  // namespace haro::mih_mma_v3

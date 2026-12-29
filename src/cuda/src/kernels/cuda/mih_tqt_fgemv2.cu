// src/kernels/cuda/mih_tqt_fgemv2.cu - Portable CUDA kernels for MIH1:
//   1. Warp-32 TQT-c2 (+ optional fused RES1 / RES2-LM / RES3-LM) decode -> FP32 / FP16 / interleaved GU FP16
//   2. fgemv2 staged Tensor-Core GEMV (sm_80 / sm_86 / sm_89 / sm_90 / sm_120 clean, <= 64 regs, 4-tok slices)
//   3. Vectorized warp-per-row FP32 Lloyd-Max Residual GEMV add (exact FP32 centroids, < 1e-7 rel_L2)
//   4. CUDA-graph-safe grouped MoE entry point (`mih_expert_grouped_cuda`) for Verifier (ntok=1..16+)
//   5. Exact C2 Viterbi GPU encoder (`mih_encode_tqt_c2_cuda`) + exact C57 Lloyd-Max GPU encoder (`mih_encode_res_lm_cuda`)
#include "haro/core/ri812_policy.hpp"
#include "haro/core/continuation_contract.hpp"
#include "haro/kernels/compact_groups.hpp"
#include <type_traits>
#include "haro/kernels/haro_splat_kv.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"
#include "haro/kernels/mih_tqt_core.hpp"
#include "haro/kernels/mih_mma_v2_engine.cuh"
#include "haro/core/haro_l2_pin_window.hpp"
#include "haro/kernels/haro_lop3_prmt_shf_unpack.cuh"
#include "haro/artifact/mih_reader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <mutex>
#include <vector>

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
#include "haro/kernels/v095_mih.cuh"
#endif
namespace haro::kernels::mih {
namespace {

constexpr unsigned kFull = 0xFFFFFFFFu;
constexpr int kDecWarps = 4;
constexpr int kDecThreads = kDecWarps * 32;
constexpr uint32_t kDecChunk = 8u;

struct Centroids8 {
    float c[8];
};

inline Centroids8 load_centroids(int res_tier, const float* custom) {
    Centroids8 out{};
    if (custom != nullptr) {
        const int n = res_tier == 1 ? 2 : (res_tier == 2 ? 4 : (res_tier == 3 ? 8 : 0));
        for (int i = 0; i < n; ++i) out.c[i] = custom[i];
        return out;
    }
    if (res_tier == 1) {
        out.c[0] = artifact::kMihRes1CentroidsF32[0];
        out.c[1] = artifact::kMihRes1CentroidsF32[1];
    } else if (res_tier == 2) {
        for (int i = 0; i < 4; ++i) out.c[i] = artifact::kMihLm2CentroidsF32[i];
    } else if (res_tier == 3) {
        for (int i = 0; i < 8; ++i) out.c[i] = artifact::kMihLm3CentroidsF32[i];
    }
    return out;
}

__device__ __forceinline__ void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// ------------------------------------------------------------------------------------------
// 1. Warp-32 TQT-c2 (+ optional fused RES1 / RES2-LM / RES3-LM) Decode Kernel
// ------------------------------------------------------------------------------------------
template <int RES_TIER>
__device__ __forceinline__ void add_res_4weights(float (&v)[4], const uint8_t* __restrict__ res_codes,
                                                 const uint16_t* __restrict__ res_scales,
                                                 uint32_t elem0, const Centroids8& C) {
    if constexpr (RES_TIER == 0) {
        return;
    } else {
        const uint32_t grp = elem0 >> 6;  // elem0 / 64
        const float d = h2f(__ldg(res_scales + grp));
        if constexpr (RES_TIER == 1) {
            // 8 weights per byte; elem0 is multiple of 4 => low or high nibble
            const uint8_t byte = __ldg(res_codes + (elem0 >> 3));
            const uint32_t nib = (elem0 & 4u) ? (byte >> 4) : (byte & 0xFu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float cv = ((nib >> j) & 1u) ? C.c[1] : C.c[0];
                v[j] = ffma(d, cv, v[j]);
            }
        } else if constexpr (RES_TIER == 2) {
            // 4 weights per byte, LSB first
            const uint8_t byte = __ldg(res_codes + (elem0 >> 2));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = (byte >> (2 * j)) & 3u;
                v[j] = ffma(d, C.c[q], v[j]);
            }
        } else if constexpr (RES_TIER == 3) {
            // pack3: 8 weights in 3 bytes; elem0 is multiple of 4 => half 0 (bits 0..11) or half 1 (bits 12..23)
            const uint32_t oct = elem0 >> 3;
            const uint8_t* p = res_codes + static_cast<size_t>(oct) * 3u;
            const uint32_t w24 = static_cast<uint32_t>(__ldg(p)) |
                                 (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
                                 (static_cast<uint32_t>(__ldg(p + 2)) << 16);
            const uint32_t sh0 = (elem0 & 4u) ? 12u : 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = (w24 >> (sh0 + 3u * j)) & 7u;
                v[j] = ffma(d, C.c[q], v[j]);
            }
        }
    }
}

enum DecodeOutKind : int { kDecOutF32 = 0, kDecOutF16 = 1, kDecOutInterleavedF16 = 2 };

template <int KV, int RES_TIER, int OUT_KIND>
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(kDecThreads)
#endif
mih_decode_kernel(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                  const uint8_t* __restrict__ res_codes, const uint16_t* __restrict__ res_scales,
                  Centroids8 C, uint32_t n_blocks, uint32_t cols, uint32_t row_stride_out,
                  uint32_t row_offset_out, uint8_t* __restrict__ out) {
    __shared__ __align__(16) uint32_t stage[kDecWarps][kDecChunk * 16];
    __shared__ __align__(16) uint32_t rcode_st[kDecWarps][64];   // 256 B/chunk for RES_TIER==2 (1024 weights)
    __shared__ __align__(16) uint16_t rsc_st[kDecWarps][16];     // 32 B/chunk for RES_TIER==2 (16 groups)
    constexpr uint32_t WPB = Rate<KV>::words_per_block;
    constexpr uint32_t U4 = kDecChunk * WPB / 4u;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const uint32_t warp = threadIdx.x >> 5;
    uint32_t* st = stage[warp];
    float sg[5], cs[4];
#pragma unroll
    for (int m = 0; m < 5; ++m) sg[m] = stage_sign(lane, m);
    finish_consts(lane, cs);

    const uint4* c4 = reinterpret_cast<const uint4*>(codes);
    const uint4* s4 = reinterpret_cast<const uint4*>(scales);
    const uint4* rc4 = reinterpret_cast<const uint4*>(res_codes);
    const uint4* rs4 = reinterpret_cast<const uint4*>(res_scales);
    const uint32_t nchunks = n_blocks / kDecChunk;

    for (uint32_t ch = blockIdx.x * kDecWarps + warp; ch < nchunks; ch += gridDim.x * kDecWarps) {
        if (static_cast<uint32_t>(lane) < U4) {
            reinterpret_cast<uint4*>(st)[lane] = __ldg(c4 + static_cast<size_t>(ch) * U4 + static_cast<uint32_t>(lane));
        }
        const uint4 sc = __ldg(s4 + ch);
        const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
        if constexpr (RES_TIER == 2) {
            // Coalesced 16-byte uint4 staging of 256 B res_codes + 32 B res_scales (2 full 128 B PCIe/VRAM cache lines)
            if (lane < 16) {
                reinterpret_cast<uint4*>(rcode_st[warp])[lane] = __ldg(rc4 + static_cast<size_t>(ch) * 16u + static_cast<uint32_t>(lane));
            }
            if (lane < 2) {
                reinterpret_cast<uint4*>(rsc_st[warp])[lane] = __ldg(rs4 + static_cast<size_t>(ch) * 2u + static_cast<uint32_t>(lane));
            }
        }
        __syncwarp();
        const uint8_t* rc_bytes = reinterpret_cast<const uint8_t*>(rcode_st[warp]);
#pragma unroll
        for (uint32_t bi = 0; bi < kDecChunk; ++bi) {
            float v[4];
            lane_values_c2<KV>(lane_bits<KV>(st + bi * WPB, lane),
                               h2f((scw[bi >> 1] >> (16u * (bi & 1u))) & 0xFFFFu), v);
            inlane(v);
#pragma unroll
            for (int m = 0; m < 5; ++m) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = xstage(v[j], __shfl_xor_sync(kFull, v[j], 1 << m), sg[m]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = fmul(v[j], cs[j]);

            const uint32_t e = (ch * kDecChunk + bi) * 128u + 4u * static_cast<uint32_t>(lane);
            if constexpr (RES_TIER == 2) {
                const float d = h2f(rsc_st[warp][bi * 2u + (static_cast<uint32_t>(lane) >> 4)]);
                const uint8_t byte = rc_bytes[bi * 32u + static_cast<uint32_t>(lane)];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q = (byte >> (2 * j)) & 3u;
                    v[j] = ffma(d, C.c[q], v[j]);
                }
            } else {
                add_res_4weights<RES_TIER>(v, res_codes, res_scales, e, C);
            }

            if constexpr (OUT_KIND == kDecOutF32) {
                reinterpret_cast<float4*>(out)[e >> 2] = make_float4(v[0], v[1], v[2], v[3]);
            } else if constexpr (OUT_KIND == kDecOutF16) {
                const uint32_t p0 = static_cast<uint32_t>(f2h_rne(v[0])) | (static_cast<uint32_t>(f2h_rne(v[1])) << 16);
                const uint32_t p1 = static_cast<uint32_t>(f2h_rne(v[2])) | (static_cast<uint32_t>(f2h_rne(v[3])) << 16);
                reinterpret_cast<uint2*>(out)[e >> 2] = make_uint2(p0, p1);
            } else {
                // Interleaved [gate; up] FP16: row r -> out[(2*r + row_offset_out) * cols + col]
                const uint32_t r = e / cols;
                const uint32_t c = e - r * cols;
                const uint32_t out_e = (r * row_stride_out + row_offset_out) * cols + c;
                const uint32_t p0 = static_cast<uint32_t>(f2h_rne(v[0])) | (static_cast<uint32_t>(f2h_rne(v[1])) << 16);
                const uint32_t p1 = static_cast<uint32_t>(f2h_rne(v[2])) | (static_cast<uint32_t>(f2h_rne(v[3])) << 16);
                reinterpret_cast<uint2*>(out)[out_e >> 2] = make_uint2(p0, p1);
            }
        }
        __syncwarp();
    }
}

// Fused 1-launch Gate+Up interleaved FP16 decode (`blockIdx.y == 0` -> gate even rows, `blockIdx.y == 1` -> up odd rows)
template <int KV, int RES_TIER>
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(kDecThreads)
#endif
mih_decode_gu_fused_kernel(const uint8_t* __restrict__ codes0, const uint16_t* __restrict__ scales0,
                           const uint8_t* __restrict__ res_codes0, const uint16_t* __restrict__ res_scales0,
                           const uint8_t* __restrict__ codes1, const uint16_t* __restrict__ scales1,
                           const uint8_t* __restrict__ res_codes1, const uint16_t* __restrict__ res_scales1,
                           Centroids8 C, uint32_t n_blocks, uint32_t cols, uint8_t* __restrict__ out) {
    __shared__ __align__(16) uint32_t stage[kDecWarps][kDecChunk * 16];
    __shared__ __align__(16) uint32_t rcode_st[kDecWarps][64];
    __shared__ __align__(16) uint16_t rsc_st[kDecWarps][16];
    constexpr uint32_t WPB = Rate<KV>::words_per_block;
    constexpr uint32_t U4 = kDecChunk * WPB / 4u;
    const uint32_t role = blockIdx.y;
    const uint8_t* codes = (role == 0u) ? codes0 : codes1;
    const uint16_t* scales = (role == 0u) ? scales0 : scales1;
    const uint8_t* res_codes = (role == 0u) ? res_codes0 : res_codes1;
    const uint16_t* res_scales = (role == 0u) ? res_scales0 : res_scales1;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const uint32_t warp = threadIdx.x >> 5;
    uint32_t* st = stage[warp];
    float sg[5], cs[4];
#pragma unroll
    for (int m = 0; m < 5; ++m) sg[m] = stage_sign(lane, m);
    finish_consts(lane, cs);

    const uint4* c4 = reinterpret_cast<const uint4*>(codes);
    const uint4* s4 = reinterpret_cast<const uint4*>(scales);
    const uint4* rc4 = reinterpret_cast<const uint4*>(res_codes);
    const uint4* rs4 = reinterpret_cast<const uint4*>(res_scales);
    const uint32_t nchunks = n_blocks / kDecChunk;

    for (uint32_t ch = blockIdx.x * kDecWarps + warp; ch < nchunks; ch += gridDim.x * kDecWarps) {
        if (static_cast<uint32_t>(lane) < U4) {
            reinterpret_cast<uint4*>(st)[lane] = __ldg(c4 + static_cast<size_t>(ch) * U4 + static_cast<uint32_t>(lane));
        }
        const uint4 sc = __ldg(s4 + ch);
        const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
        if constexpr (RES_TIER == 2) {
            if (lane < 16) {
                reinterpret_cast<uint4*>(rcode_st[warp])[lane] = __ldg(rc4 + static_cast<size_t>(ch) * 16u + static_cast<uint32_t>(lane));
            }
            if (lane < 2) {
                reinterpret_cast<uint4*>(rsc_st[warp])[lane] = __ldg(rs4 + static_cast<size_t>(ch) * 2u + static_cast<uint32_t>(lane));
            }
        }
        __syncwarp();
        const uint8_t* rc_bytes = reinterpret_cast<const uint8_t*>(rcode_st[warp]);
#pragma unroll
        for (uint32_t bi = 0; bi < kDecChunk; ++bi) {
            float v[4];
            lane_values_c2<KV>(lane_bits<KV>(st + bi * WPB, lane),
                               h2f((scw[bi >> 1] >> (16u * (bi & 1u))) & 0xFFFFu), v);
            inlane(v);
#pragma unroll
            for (int m = 0; m < 5; ++m) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = xstage(v[j], __shfl_xor_sync(kFull, v[j], 1 << m), sg[m]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = fmul(v[j], cs[j]);

            const uint32_t e = (ch * kDecChunk + bi) * 128u + 4u * static_cast<uint32_t>(lane);
            if constexpr (RES_TIER == 2) {
                const float d = h2f(rsc_st[warp][bi * 2u + (static_cast<uint32_t>(lane) >> 4)]);
                const uint8_t byte = rc_bytes[bi * 32u + static_cast<uint32_t>(lane)];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q = (byte >> (2 * j)) & 3u;
                    v[j] = ffma(d, C.c[q], v[j]);
                }
            } else {
                add_res_4weights<RES_TIER>(v, res_codes, res_scales, e, C);
            }
            const uint32_t r = e / cols;
            const uint32_t c = e - r * cols;
            const uint32_t out_e = (r * 2u + role) * cols + c;
            const uint32_t p0 = static_cast<uint32_t>(f2h_rne(v[0])) | (static_cast<uint32_t>(f2h_rne(v[1])) << 16);
            const uint32_t p1 = static_cast<uint32_t>(f2h_rne(v[2])) | (static_cast<uint32_t>(f2h_rne(v[3])) << 16);
            reinterpret_cast<uint2*>(out)[out_e >> 2] = make_uint2(p0, p1);
        }
        __syncwarp();
    }
}

template <int KV>
void dispatch_decode_gu_fused(int res_tier,
                              const uint8_t* c0, const uint16_t* s0, const uint8_t* rc0, const uint16_t* rs0,
                              const uint8_t* c1, const uint16_t* s1, const uint8_t* rc1, const uint16_t* rs1,
                              const Centroids8& C, uint32_t n_blocks, uint32_t cols, void* out, cudaStream_t st) {
    const uint32_t nchunks = n_blocks / kDecChunk;
    const unsigned gx = static_cast<unsigned>(std::max<uint32_t>(1u, std::min<uint32_t>(4096u, (nchunks + kDecWarps - 1u) / kDecWarps)));
    const dim3 grid(gx, 2u);
    auto* dst = reinterpret_cast<uint8_t*>(out);
    switch (res_tier) {
        case 0: mih_decode_gu_fused_kernel<KV, 0><<<grid, kDecThreads, 0, st>>>(c0, s0, nullptr, nullptr, c1, s1, nullptr, nullptr, C, n_blocks, cols, dst); break;
        case 1: mih_decode_gu_fused_kernel<KV, 1><<<grid, kDecThreads, 0, st>>>(c0, s0, rc0, rs0, c1, s1, rc1, rs1, C, n_blocks, cols, dst); break;
        case 2: mih_decode_gu_fused_kernel<KV, 2><<<grid, kDecThreads, 0, st>>>(c0, s0, rc0, rs0, c1, s1, rc1, rs1, C, n_blocks, cols, dst); break;
        case 3: mih_decode_gu_fused_kernel<KV, 3><<<grid, kDecThreads, 0, st>>>(c0, s0, rc0, rs0, c1, s1, rc1, rs1, C, n_blocks, cols, dst); break;
        default: break;
    }
}

template <int KV, int OUT_KIND>
void dispatch_decode_res(int res_tier, const uint8_t* codes, const uint16_t* scales,
                         const uint8_t* res_codes, const uint16_t* res_scales,
                         const Centroids8& C, uint32_t n_blocks, uint32_t cols,
                         uint32_t row_stride_out, uint32_t row_offset_out,
                         void* out, cudaStream_t st) {
    const uint32_t nchunks = n_blocks / kDecChunk;
    const unsigned grid = static_cast<unsigned>(std::max<uint32_t>(1u, std::min<uint32_t>(4096u, (nchunks + kDecWarps - 1u) / kDecWarps)));
    auto* dst = reinterpret_cast<uint8_t*>(out);
    switch (res_tier) {
        case 0: mih_decode_kernel<KV, 0, OUT_KIND><<<grid, kDecThreads, 0, st>>>(codes, scales, nullptr, nullptr, C, n_blocks, cols, row_stride_out, row_offset_out, dst); break;
        case 1: mih_decode_kernel<KV, 1, OUT_KIND><<<grid, kDecThreads, 0, st>>>(codes, scales, res_codes, res_scales, C, n_blocks, cols, row_stride_out, row_offset_out, dst); break;
        case 2: mih_decode_kernel<KV, 2, OUT_KIND><<<grid, kDecThreads, 0, st>>>(codes, scales, res_codes, res_scales, C, n_blocks, cols, row_stride_out, row_offset_out, dst); break;
        case 3: mih_decode_kernel<KV, 3, OUT_KIND><<<grid, kDecThreads, 0, st>>>(codes, scales, res_codes, res_scales, C, n_blocks, cols, row_stride_out, row_offset_out, dst); break;
        default: break;
    }
}

template <int OUT_KIND>
int launch_decode(int kv, int res_tier, const uint8_t* codes, const uint16_t* scales,
                  const uint8_t* res_codes, const uint16_t* res_scales, const float* centroids_host,
                  int rows, int cols, uint32_t row_stride_out, uint32_t row_offset_out,
                  void* out, void* stream) {
    if (!codes || !scales || !out || rows <= 0 || cols <= 0 || (cols % kBlk) != 0) return 1;
    const uint64_t nblk64 = (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols)) / kBlk;
    if (nblk64 == 0u || (nblk64 % kDecChunk) != 0u) return 1;
    if (res_tier != 0 && (!res_codes || !res_scales)) return 1;
    const Centroids8 C = load_centroids(res_tier, centroids_host);
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    const uint32_t nb = static_cast<uint32_t>(nblk64);
    switch (kv) {
        case 4: dispatch_decode_res<4, OUT_KIND>(res_tier, codes, scales, res_codes, res_scales, C, nb, (uint32_t)cols, row_stride_out, row_offset_out, out, st); break;
        case 5: dispatch_decode_res<5, OUT_KIND>(res_tier, codes, scales, res_codes, res_scales, C, nb, (uint32_t)cols, row_stride_out, row_offset_out, out, st); break;
        case 6: dispatch_decode_res<6, OUT_KIND>(res_tier, codes, scales, res_codes, res_scales, C, nb, (uint32_t)cols, row_stride_out, row_offset_out, out, st); break;
        case 8: dispatch_decode_res<8, OUT_KIND>(res_tier, codes, scales, res_codes, res_scales, C, nb, (uint32_t)cols, row_stride_out, row_offset_out, out, st); break;
        default: return 1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

// ------------------------------------------------------------------------------------------
// 2. Standalone multi-slice Rotation + fgemv2 TC GEMV + FP32 Residual GEMV (ntok = 1..512+)
// ------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
mih_rotate_slices_kernel(const float* __restrict__ x, uint16_t* __restrict__ xb, float* __restrict__ isig,
                         int cols, int ntok) {
    __shared__ double v[kBlk];
    __shared__ double wmax[4];
    const int cb = blockIdx.x;
    const int lt = blockIdx.y;       // 0..3 within slice
    const int slice = blockIdx.z;    // 0..nslices-1
    const int tok = slice * 4 + lt;
    const int i = threadIdx.x;
    const int nbc = cols / kBlk;
    const bool live = tok < ntok;

    const float xv = live ? x[static_cast<size_t>(tok) * cols + static_cast<size_t>(cb) * kBlk + i] : 0.0f;
    v[i] = sign_neg(i) ? -static_cast<double>(xv) : static_cast<double>(xv);
    __syncthreads();
#pragma unroll 1
    for (int len = 1; len < kBlk; len <<= 1) {
        if (i < kBlk / 2) {
            const int k = (i / len) * 2 * len + (i % len);
            const double a = v[k], b = v[k + len];
            v[k] = d_add(a, b);
            v[k + len] = d_sub(a, b);
        }
        __syncthreads();
    }
    const double xr = d_mul(v[i], static_cast<double>(kInvSqrt128));
    double m = fabs(xr);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmax(m, __shfl_xor_sync(kFull, m, off));
    if ((i & 31) == 0) wmax[i >> 5] = m;
    __syncthreads();
    const int e = block_exp(fmax(fmax(wmax[0], wmax[1]), fmax(wmax[2], wmax[3])));
    uint16_t hi, lo;
    split_hilo(xr, pow2d(14 - e), hi, lo);

    const size_t slice_xb_stride = static_cast<size_t>(nbc) * 8u * kBlk;
    uint16_t* xb_s = xb + static_cast<size_t>(slice) * slice_xb_stride;
    xb_s[xbf_index(cb, 2 * lt, i)] = hi;
    xb_s[xbf_index(cb, 2 * lt + 1, i)] = lo;
    if (i == 0) {
        isig[(static_cast<size_t>(slice) * 4u + lt) * nbc + cb] = live ? pow2f(e - 14) : 0.0f;
    }
}

template <int KV>
__global__ void __launch_bounds__(32 * kGroup, 8)
mih_fgemv2_tc_slices_kernel(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                            const uint16_t* __restrict__ xb_all, const float* __restrict__ isig_all,
                            float* __restrict__ y, int rows, int cols, int ntok, uint32_t hm, uint32_t hx) {
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];

    const int slice = blockIdx.z;
    const int tok0 = slice * 4;
    const int ntok_s = min(4, ntok - tok0);
    if (ntok_s <= 0) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int nbc = cols / kBlk, ngroups = nbc / kGroup;
    const uint8_t* tbase = codes + static_cast<size_t>(blockIdx.x) * kTileRows * nbc * (8 * KV);
    const uint16_t* sbase = scales + static_cast<size_t>(blockIdx.x) * kTileRows * nbc;
    const uint16_t* xb = xb_all + static_cast<size_t>(slice) * static_cast<size_t>(nbc) * 8u * kBlk;
    const float* isig = isig_all + static_cast<size_t>(slice) * 4u * nbc;

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(S::P)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);

    const uint4* gsrc[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        gsrc[s] = reinterpret_cast<const uint4*>(tbase + static_cast<size_t>(r) * nbc * (8 * KV)) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const uint2* ssrc = reinterpret_cast<const uint2*>(sbase + static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc);
    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc + j);
    };

    fetch(0);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int j = 0; j < ngroups; ++j) {
        if (j) __syncthreads();
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (S::VEC_STS) {
                    *reinterpret_cast<uint4*>(d) = pf[s];
                } else {
                    d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w;
                }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
        __syncthreads();
        if (j + 1 < ngroups) fetch(j + 1);
        const int cb = kGroup * j + warp;
        uint32_t bf[16];
        const uint4* xb4 = reinterpret_cast<const uint4*>(xb) + static_cast<size_t>(cb) * 4 * 32 + lane;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 q = __ldg(xb4 + k * 32);
            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
        }
        uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
        for (int i = 0; i < TL::NRAW; ++i) {
            raw0[i] = sp[i][0];
            raw1[i] = sp[i][8 * S::P];
        }
        tc_align<KV>(raw0, off0, w0);
        tc_align<KV>(raw1, off0, w1);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
            const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
            const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
            const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
            mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
        }
        const float is = __ldg(isig + static_cast<size_t>(t) * nbc + cb);
        const float s0 = h2f(ssc[g][warp]), s1 = h2f(ssc[g + 8][warp]);
        acc0 = ffma(fmul(s0, is), fadd(d[0], d[1]), acc0);
        acc1 = ffma(fmul(s1, is), fadd(d[2], d[3]), acc1);
    }
    red[warp][lane][0] = acc0;
    red[warp][lane][1] = acc1;
    __syncthreads();
    if (warp == 0 && t < ntok_s) {
        float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
        for (int w = 1; w < kGroup; ++w) {
            y0 = fadd(y0, red[w][lane][0]);
            y1 = fadd(y1, red[w][lane][1]);
        }
        const int r0 = blockIdx.x * kTileRows + g;
        y[static_cast<size_t>(tok0 + t) * rows + r0] = y0;
        y[static_cast<size_t>(tok0 + t) * rows + r0 + 8] = y1;
    }
}

// ------------------------------------------------------------------------------------------
// 3. Vectorized Warp-Per-Row FP32 Residual GEMV Add (RES1 / RES2-LM / RES3-LM)
//    One warp (32 lanes) handles 1 output row x up to 4 tokens per slice;
//    Each lane decodes 8 consecutive weights (exact 1 B / 2 B / 3 B pack3 alignment!) per step.
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ float res_lut2(uint32_t q, float c0, float c1, float c2, float c3) {
    const float lo = (q & 1u) ? c1 : c0;
    const float hi = (q & 1u) ? c3 : c2;
    return (q & 2u) ? hi : lo;
}

__device__ __forceinline__ float res_lut3(uint32_t q, float c0, float c1, float c2, float c3,
                                          float c4, float c5, float c6, float c7) {
    const float a0 = (q & 1u) ? c1 : c0;
    const float a1 = (q & 1u) ? c3 : c2;
    const float a2 = (q & 1u) ? c5 : c4;
    const float a3 = (q & 1u) ? c7 : c6;
    const float b0 = (q & 2u) ? a1 : a0;
    const float b1 = (q & 2u) ? a3 : a2;
    return (q & 4u) ? b1 : b0;
}

template <int RES_TIER>
__device__ __forceinline__ void decode_res_8weights(const uint8_t* __restrict__ row_codes, uint32_t oct,
                                                    const Centroids8& C, float (&w8)[8]) {
    if constexpr (RES_TIER == 1) {
        const uint8_t b = __ldg(row_codes + oct);
        const float c0 = C.c[0], c1 = C.c[1];
#pragma unroll
        for (int j = 0; j < 8; ++j) w8[j] = ((b >> j) & 1u) ? c1 : c0;
    } else if constexpr (RES_TIER == 2) {
        const uint16_t hw = __ldg(reinterpret_cast<const uint16_t*>(row_codes) + oct);
        const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];
#pragma unroll
        for (int j = 0; j < 8; ++j) w8[j] = res_lut2((hw >> (2 * j)) & 3u, c0, c1, c2, c3);
    } else if constexpr (RES_TIER == 3) {
        const uint8_t* p = row_codes + static_cast<size_t>(oct) * 3u;
        const uint32_t w24 = static_cast<uint32_t>(__ldg(p)) |
                             (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
                             (static_cast<uint32_t>(__ldg(p + 2)) << 16);
        const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];
        const float c4 = C.c[4], c5 = C.c[5], c6 = C.c[6], c7 = C.c[7];
#pragma unroll
        for (int j = 0; j < 8; ++j) w8[j] = res_lut3((w24 >> (3 * j)) & 7u, c0, c1, c2, c3, c4, c5, c6, c7);
    }
}

// Fast zero-LDL register-resident single-pass RES_TIER==2 helper (Ampere sm_86 optimization):
//   - For cols % 2048 == 0: each lane loads 1 coalesced uint4 (16 B = 64 consecutive weights = 1 exact scale group)
//     + 1 FP16 scale into registers (ZERO smem roundtrip, ZERO __syncwarp, ZERO local-memory LDL spills).
//   - For cols % 512 == 0: each lane loads 1 coalesced uint32_t (4 B = 16 consecutive weights) + 1 scale.
template <typename GetXPtr, typename AddOut>
__device__ __forceinline__ void res2_row_dot_all_tokens(
    const uint8_t* __restrict__ row_codes, const uint16_t* __restrict__ row_scales,
    const Centroids8& C, int cols, int cnt, int lane,
    uint32_t* /*sm_codes*/, float* /*sm_scales*/, GetXPtr get_x_ptr, AddOut add_out) {
    const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];
    if ((cols & 2047) == 0) {
        for (uint32_t col_base = 0u; col_base < static_cast<uint32_t>(cols); col_base += 2048u) {
            const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(row_codes + (col_base >> 2)) + static_cast<uint32_t>(lane));
            const float d = h2f(__ldg(row_scales + (col_base >> 6) + static_cast<uint32_t>(lane)));
            const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            const uint32_t lane_col0 = col_base + static_cast<uint32_t>(lane) * 64u;
            for (int base_e = 0; base_e < cnt; base_e += 4) {
                const int ntok_s = min(4, cnt - base_e);
                const float* xp[4] = {nullptr, nullptr, nullptr, nullptr};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < ntok_s) xp[t] = get_x_ptr(base_e + t) + lane_col0;
                }
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w32 = words[wi];
                    float w16[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j) w16[j] = res_lut2((w32 >> (2 * j)) & 3u, c0, c1, c2, c3);
                    const uint32_t off = static_cast<uint32_t>(wi) * 16u;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < ntok_s) {
                            const float4* x4 = reinterpret_cast<const float4*>(xp[t] + off);
                            const float4 a = __ldg(x4);
                            const float4 b = __ldg(x4 + 1);
                            const float4 e = __ldg(x4 + 2);
                            const float4 f = __ldg(x4 + 3);
                            float p = fmul(w16[0], a.x);
                            p = ffma(w16[1], a.y, p);
                            p = ffma(w16[2], a.z, p);
                            p = ffma(w16[3], a.w, p);
                            p = ffma(w16[4], b.x, p);
                            p = ffma(w16[5], b.y, p);
                            p = ffma(w16[6], b.z, p);
                            p = ffma(w16[7], b.w, p);
                            p = ffma(w16[8], e.x, p);
                            p = ffma(w16[9], e.y, p);
                            p = ffma(w16[10], e.z, p);
                            p = ffma(w16[11], e.w, p);
                            p = ffma(w16[12], f.x, p);
                            p = ffma(w16[13], f.y, p);
                            p = ffma(w16[14], f.z, p);
                            p = ffma(w16[15], f.w, p);
                            acc[t] = fadd(acc[t], p);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float v = fmul(d, acc[t]);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
                    if (lane == 0 && t < ntok_s) add_out(base_e + t, v);
                }
            }
        }
    } else {
        // cols % 512 == 0 (e.g., d_ff = 512): 1 uint32_t/lane = 16 consecutive weights sharing 1 scale (lane >> 2)
        for (uint32_t col_base = 0u; col_base < static_cast<uint32_t>(cols); col_base += 512u) {
            const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(row_codes + (col_base >> 2)) + static_cast<uint32_t>(lane));
            const float d = h2f(__ldg(row_scales + (col_base >> 6) + static_cast<uint32_t>(lane >> 2)));
            float w16[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) w16[j] = res_lut2((w32 >> (2 * j)) & 3u, c0, c1, c2, c3);
            const uint32_t lane_col0 = col_base + static_cast<uint32_t>(lane) * 16u;
            for (int base_e = 0; base_e < cnt; base_e += 4) {
                const int ntok_s = min(4, cnt - base_e);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < ntok_s) {
                        const float4* x4 = reinterpret_cast<const float4*>(get_x_ptr(base_e + t) + lane_col0);
                        const float4 a = __ldg(x4);
                        const float4 b = __ldg(x4 + 1);
                        const float4 e = __ldg(x4 + 2);
                        const float4 f = __ldg(x4 + 3);
                        float p = fmul(w16[0], a.x);
                        p = ffma(w16[1], a.y, p);
                        p = ffma(w16[2], a.z, p);
                        p = ffma(w16[3], a.w, p);
                        p = ffma(w16[4], b.x, p);
                        p = ffma(w16[5], b.y, p);
                        p = ffma(w16[6], b.z, p);
                        p = ffma(w16[7], b.w, p);
                        p = ffma(w16[8], e.x, p);
                        p = ffma(w16[9], e.y, p);
                        p = ffma(w16[10], e.z, p);
                        p = ffma(w16[11], e.w, p);
                        p = ffma(w16[12], f.x, p);
                        p = ffma(w16[13], f.y, p);
                        p = ffma(w16[14], f.z, p);
                        p = ffma(w16[15], f.w, p);
                        acc[t] = fmul(d, p);
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float v = acc[t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
                    if (lane == 0 && t < ntok_s) add_out(base_e + t, v);
                }
            }
        }
    }
}

template <int RES_TIER>
__global__ void __launch_bounds__(128)
mih_res_gemv_add_slices_kernel(const uint8_t* __restrict__ res_codes, const uint16_t* __restrict__ res_scales,
                               Centroids8 C, const float* __restrict__ x, float* __restrict__ y,
                               int rows, int cols, int ntok) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint32_t n_groups = static_cast<uint32_t>(cols / kResGroup);
    const uint32_t octs_per_row = static_cast<uint32_t>(cols / 8);
    constexpr size_t kBytesPerOct = (RES_TIER == 1) ? 1u : ((RES_TIER == 2) ? 2u : 3u);
    const uint8_t* row_codes = res_codes + static_cast<size_t>(row) * octs_per_row * kBytesPerOct;
    const uint16_t* row_scales = res_scales + static_cast<size_t>(row) * n_groups;

    if constexpr (RES_TIER == 2 && false) {
        res2_row_dot_all_tokens(
            row_codes, row_scales, C, cols, ntok, lane, nullptr, nullptr,
            [&](int idx) -> const float* { return x + static_cast<size_t>(idx) * cols; },
            [&](int idx, float v) {
                float& dst = y[static_cast<size_t>(idx) * rows + row];
                dst = fadd(dst, v);
            });
        return;
    }

    for (int tok0 = 0; tok0 < ntok; tok0 += 4) {
        const int ntok_s = min(4, ntok - tok0);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t oct = static_cast<uint32_t>(lane); oct < octs_per_row; oct += 32u) {
            const uint32_t g = oct >> 3;  // oct / 8 = 64-weight group
            const float d = h2f(__ldg(row_scales + g));
            float w8[8];
            decode_res_8weights<RES_TIER>(row_codes, oct, C, w8);
            const uint32_t col0 = oct * 8u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < ntok_s) {
                    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok0 + t) * cols + col0);
                    const float4 a = __ldg(x4);
                    const float4 b = __ldg(x4 + 1);
                    float p = fmul(w8[0], a.x);
                    p = ffma(w8[1], a.y, p);
                    p = ffma(w8[2], a.z, p);
                    p = ffma(w8[3], a.w, p);
                    p = ffma(w8[4], b.x, p);
                    p = ffma(w8[5], b.y, p);
                    p = ffma(w8[6], b.z, p);
                    p = ffma(w8[7], b.w, p);
                    acc[t] = ffma(d, p, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v = acc[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
            if (lane == 0 && t < ntok_s) {
                y[static_cast<size_t>(tok0 + t) * rows + row] = fadd(y[static_cast<size_t>(tok0 + t) * rows + row], v);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// 4. CUDA-Graph-Safe Grouped MoE Kernels for Verifier (`mih_expert_grouped_cuda`)
// ------------------------------------------------------------------------------------------
struct GroupedScratchView {
    uint16_t* tok_xb;      // [n_tok, nbc_in, 4(k), 8(is_lo*4+t_sub), 8(j*2+h)] — ONLY 64 KB @ T=8! (replaces 5.12 MB xb_grp for GU!)
    float* tok_isig;       // [n_tok, nbc_in]
    uint16_t* xb_grp;      // [cap_groups, max_slices, nbc_ff, 8, 128] (only d_ff=512 for Down!)
    float* isig_grp;       // [cap_groups, max_slices, 4, nbc_ff]
    float* h_gate;         // [cap_entries, d_ff]
    float* h_up;           // [cap_entries, d_ff]
    float* h_act;          // [cap_entries, d_ff] (plain SiLU(g)*u for residual down pass)
    float* h_gate_r;       // v2b: [cap_entries, d_ff] residual gate partial (aux stream), added in SiLU
    float* h_up_r;         // v2b: [cap_entries, d_ff] residual up partial
    float* out_r;          // v2f: [cap_entries, d_model] residual down partial (aux stream), added after base down
};

inline uint64_t align256(uint64_t v) noexcept { return (v + 255ull) & ~255ull; }

// the v2 buffers (h_gate_r, h_up_r, out_r) are carved only for the v2 path (with_v2), after every reference
// buffer, so the reference layout and size are exactly the pre-v2 ones.
inline GroupedScratchView carve_grouped_scratch(void* base, int64_t max_t, int64_t cap_groups,
                                                int64_t cap_entries, int64_t d_model, int64_t d_ff,
                                                size_t* total_out = nullptr, bool with_v2 = false) noexcept {
    const int64_t max_slices = (max_t + 3) / 4;
    const int64_t nbc_in = d_model / kBlk;
    const int64_t nbc_ff = d_ff / kBlk;

    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> uint8_t* {
        off = align256(off);
        uint8_t* p = base ? (reinterpret_cast<uint8_t*>(base) + off) : nullptr;
        off += bytes;
        return p;
    };

    GroupedScratchView v{};
    v.tok_xb   = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(max_t * nbc_in * 2 * kBlk) * sizeof(uint16_t)));
    v.tok_isig = reinterpret_cast<float*>(take(static_cast<uint64_t>(max_t * nbc_in) * sizeof(float)));
    v.xb_grp   = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(cap_groups * max_slices * nbc_ff * 8 * kBlk) * sizeof(uint16_t)));
    v.isig_grp = reinterpret_cast<float*>(take(static_cast<uint64_t>(cap_groups * max_slices * 4 * nbc_ff) * sizeof(float)));
    v.h_gate   = reinterpret_cast<float*>(take(static_cast<uint64_t>(cap_entries * d_ff) * sizeof(float)));
    v.h_up     = reinterpret_cast<float*>(take(static_cast<uint64_t>(cap_entries * d_ff) * sizeof(float)));
    v.h_act    = reinterpret_cast<float*>(take(static_cast<uint64_t>(cap_entries * d_ff) * sizeof(float)));
    if (with_v2) {
        v.h_gate_r = reinterpret_cast<float*>(take(static_cast<uint64_t>(cap_entries * d_ff) * sizeof(float)));
        v.h_up_r   = reinterpret_cast<float*>(take(static_cast<uint64_t>(cap_entries * d_ff) * sizeof(float)));
        v.out_r    = reinterpret_cast<float*>(take(static_cast<uint64_t>(cap_entries * d_model) * sizeof(float)));
    }
    if (total_out) *total_out = static_cast<size_t>(align256(off));
    return v;
}

// Per-token fragment-order index: [tok, cb, k=0..3, sub8=(is_lo*4+t_sub), 8 u16] -> 100% L1/L2 resident (64 KB @ T=8)!
__device__ __forceinline__ size_t tok_xbf_index(int tok, int nbc, int cb, int is_lo, int i) {
    const int t = i >> 5, k = (i >> 3) & 3, j = (i >> 1) & 3, h = i & 1;
    const int sub8 = is_lo * 4 + t;
    return (((((static_cast<size_t>(tok) * nbc + cb) * 4 + k) * 8 + sub8) * 4 + j) * 2 + h);
}

// fast FP32 warp-shuffle Hadamard-128 + split_hilo (ZERO FP64 double, ZERO smem, ZERO __syncthreads!)
__device__ __forceinline__ int block_exp_f32(float maxabs) {
    if (!(maxabs > 0.0f)) return 0;
    int e = static_cast<int>((__float_as_uint(maxabs) >> 23) & 0xFFu) - 127;
    return e < -100 ? -100 : (e > 100 ? 100 : e);
}

__device__ __forceinline__ void split_hilo_f32(float xr, float sigma, uint16_t& hi, uint16_t& lo) {
    const float y = fmul(xr, sigma);
    hi = f2h_rne(y);
    lo = f2h_rne(fsub(y, h2f(hi)));
}

__device__ __forceinline__ void warp_wht128_sign_f32(int lane, float (&v)[4], uint16_t (&hi)[4], uint16_t (&lo)[4],
                                                     float& isig_out) {
    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (4u * static_cast<uint32_t>(lane)) & 31u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if ((sw >> (sb + static_cast<uint32_t>(j))) & 1u) v[j] = -v[j];
    }
    inlane(v);
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float sg = stage_sign(lane, m);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = xstage(v[j], __shfl_xor_sync(kFull, v[j], 1 << m), sg);
    }
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = fmul(v[j], kInvSqrt128);
        m = fmaxf(m, fabsf(v[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(kFull, m, off));
    const int e = block_exp_f32(m);
    const float sigma = pow2f(14 - e);
#pragma unroll
    for (int j = 0; j < 4; ++j) split_hilo_f32(v[j], sigma, hi[j], lo[j]);
    isig_out = pow2f(e - 14);
}

// Kernel 1: Rotate each unique token ONCE directly into 64 KB L1/L2 fragment-order tok_xb (ZERO pack_xb launch!)
__global__ void __launch_bounds__(128, 8)
mih_grp_rotate_tokens_kernel(const float* __restrict__ x, uint16_t* __restrict__ tok_xb,
                             float* __restrict__ tok_isig, int d_model, int n_tok) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nbc = d_model / kBlk;
    const int cb = blockIdx.x * 4 + warp;
    const int tok = blockIdx.y;
    if (cb >= nbc || tok >= n_tok) return;

    const float4 xv = __ldg(reinterpret_cast<const float4*>(
        x + static_cast<size_t>(tok) * d_model + static_cast<size_t>(cb) * kBlk) + lane);
    float v[4] = {xv.x, xv.y, xv.z, xv.w};
    uint16_t hi[4], lo[4];
    float isig = 0.0f;
    warp_wht128_sign_f32(lane, v, hi, lo, isig);

    const uint2 h2 = make_uint2(static_cast<uint32_t>(hi[0]) | (static_cast<uint32_t>(hi[1]) << 16),
                                static_cast<uint32_t>(hi[2]) | (static_cast<uint32_t>(hi[3]) << 16));
    const uint2 l2 = make_uint2(static_cast<uint32_t>(lo[0]) | (static_cast<uint32_t>(lo[1]) << 16),
                                static_cast<uint32_t>(lo[2]) | (static_cast<uint32_t>(lo[3]) << 16));
    *reinterpret_cast<uint2*>(tok_xb + tok_xbf_index(tok, nbc, cb, 0, 4 * lane)) = h2;
    *reinterpret_cast<uint2*>(tok_xb + tok_xbf_index(tok, nbc, cb, 1, 4 * lane)) = l2;
    if (lane == 0) tok_isig[static_cast<size_t>(tok) * nbc + cb] = isig;
}

// Kernel 2: Grouped fused Gate + Up TQT-c2 fgemv2 TC (: direct 64 KB L1/L2 tok_xb gather, ZERO pack_xb, ZERO reg spills!)
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
template <int KV, int CAP_S = 2>
#else
template <int KV, int MAX_S = 2>
#endif
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(32 * kGroup, 8)
#endif
mih_grp_fgemv2_gu_kernel(const MihLayerDispatch disp,
                         const unsigned long long* __restrict__ grp_ptr,
                         const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                         const int32_t* __restrict__ ent_tok,
                         const uint16_t* __restrict__ tok_xb, const float* __restrict__ tok_isig,
                         float* __restrict__ h_gate, float* __restrict__ h_up,
                         uint32_t hm, uint32_t hx) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
    constexpr int MAX_S = 1;
    using S = Stage<KV>;
#else
    using S = Stage<KV>;
#endif
    using TL = TcLane<KV>;
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    const int n_tiles_ff = disp.d_ff / kTileRows;
    const int role = (static_cast<int>(blockIdx.x) < n_tiles_ff) ? 0 : 1;
    const int tile_r = (role == 0) ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) - n_tiles_ff);

    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int lt_b = lane >> 3;    // 0..3: token within 4-tok slice for B-fragment load
    const int sub8 = lane & 7;     // is_lo * 4 + t_sub
    const int nbc = disp.d_model / kBlk, ngroups = nbc / kGroup;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const uint8_t* tbase = exp_base + disp.base_codes_off[role] + static_cast<size_t>(tile_r) * kTileRows * nbc * (8 * KV);
    const uint16_t* sbase = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[role]) +
                            static_cast<size_t>(tile_r) * kTileRows * nbc;

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(S::P)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);

    const uint4* gsrc[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        gsrc[s] = reinterpret_cast<const uint4*>(tbase + static_cast<size_t>(r) * nbc * (8 * KV)) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const uint2* ssrc = reinterpret_cast<const uint2*>(sbase + static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc);
    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc + j);
    };

    const uint4* tok_xb4 = reinterpret_cast<const uint4*>(tok_xb);
    const int ns = (cnt + 3) >> 2;
    const int r0 = tile_r * kTileRows + g;
    float* dst = (role == 0) ? h_gate : h_up;

    // Pair/quad slices (MAX_S=2 for n_tok<=8, MAX_S=4 for n_tok>8) with ONE unified inner MMA body ->
    // 100% of cnt <= 4*MAX_S (8 or 16) reads every MIH1 base gate+up weight byte ONCE from GDDR6X!
    for (int spair = 0; spair < ns; spair += MAX_S) {
        const int n_sp = min(MAX_S, ns - spair);
        int tok_b[MAX_S], tok_c[MAX_S];
#pragma unroll
        for (int si = 0; si < MAX_S; ++si) {
            const int be = (spair + si) * 4;
            tok_b[si] = (si < n_sp && be + lt_b < cnt) ? ent_tok[s0 + be + lt_b] : -1;
            tok_c[si] = (si < n_sp && be + t < cnt) ? ent_tok[s0 + be + t] : -1;
        }

        fetch(0);
        float acc0[MAX_S];
        float acc1[MAX_S];
#pragma unroll
        for (int si = 0; si < MAX_S; ++si) { acc0[si] = 0.0f; acc1[si] = 0.0f; }
#pragma unroll 1
        for (int j = 0; j < ngroups; ++j) {
            if (j) __syncthreads();
#pragma unroll
            for (int s = 0; s < S::PF; ++s) {
                if (tid + 128 * s < S::U4) {
                    uint32_t* d = sdst[s];
                    if constexpr (S::VEC_STS) *reinterpret_cast<uint4*>(d) = pf[s];
                    else { d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w; }
                }
            }
            if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
            __syncthreads();
            if (j + 1 < ngroups) fetch(j + 1);
            const int cb = kGroup * j + warp;
            uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
            for (int i = 0; i < TL::NRAW; ++i) {
                raw0[i] = sp[i][0];
                raw1[i] = sp[i][8 * S::P];
            }
            tc_align<KV>(raw0, off0, w0);
            tc_align<KV>(raw1, off0, w1);
            const float s0_w = h2f(ssc[g][warp]), s1_w = h2f(ssc[g + 8][warp]);

#pragma unroll 1
            for (int si = 0; si < n_sp; ++si) {
                uint32_t bf[16];
                const int tb = tok_b[si];
                if (tb >= 0) {
                    const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 q = __ldg(xb4 + k * 8);
                        bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) bf[k] = 0u;
                }
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                    const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                    const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                    const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                    mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                }
                const int tc = tok_c[si];
                const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;
                acc0[si] = ffma(fmul(s0_w, is), fadd(d[0], d[1]), acc0[si]);
                acc1[si] = ffma(fmul(s1_w, is), fadd(d[2], d[3]), acc1[si]);
            }
        }
#pragma unroll 1
        for (int si = 0; si < n_sp; ++si) {
            if (si) __syncthreads();
            red[warp][lane][0] = acc0[si];
            red[warp][lane][1] = acc1[si];
            __syncthreads();
            const int base_e = (spair + si) * 4;
            const int ntok_s = min(4, cnt - base_e);
            if (warp == 0 && t < ntok_s) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                dst[e_idx * disp.d_ff + r0] = y0;
                dst[e_idx * disp.d_ff + r0 + 8] = y1;
            }
        }
        if (spair + MAX_S < ns) __syncthreads();
    }
}

// Gate/up. Rate 4 retains the original pipeline. For 5/6/8, keep one slice
// and alternate gate and up at fixed j with one writer per accumulator.
template <int KV, int CAP_S = 2>
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(32 * kGroup, (KV == 4 ? 2 : 8))
#else
__global__ void __launch_bounds__(32 * kGroup, 8)
#endif
mih_grp_fgemv2_gu_fused_kernel(const MihLayerDispatch disp,
                               const unsigned long long* __restrict__ grp_ptr,
                               const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                               const int32_t* __restrict__ ent_tok,
                               const uint16_t* __restrict__ tok_xb, const float* __restrict__ tok_isig,
                               float* __restrict__ h_gate, float* __restrict__ h_up,
                               uint32_t hm, uint32_t hx) {
    // Bound per-lane accumulators. All slices still run in ascending order.
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
    constexpr int MAX_S = 1;
#else
    constexpr int MAX_S = KV == 4 ? CAP_S : 1;
#endif
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    const int tile_r = static_cast<int>(blockIdx.x);

    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];
    __shared__ volatile float acc_aux[4][128];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int lt_b = lane >> 3;
    const int sub8 = lane & 7;
    const int nbc = disp.d_model / kBlk, ngroups = nbc / kGroup;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const size_t tile_c_off = static_cast<size_t>(tile_r) * kTileRows * nbc * (8 * KV);
    const size_t tile_s_off = static_cast<size_t>(tile_r) * kTileRows * nbc;
    const uint8_t* tbase_g = exp_base + disp.base_codes_off[0] + tile_c_off;
    const uint8_t* tbase_u = exp_base + disp.base_codes_off[1] + tile_c_off;
    const uint16_t* sbase_g = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[0]) + tile_s_off;
    const uint16_t* sbase_u = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[1]) + tile_s_off;

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(S::P)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);

    const uint4* gsrc_g[S::PF];
    const uint4* gsrc_u[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        const size_t row_off = static_cast<size_t>(r) * nbc * (8 * KV);
        gsrc_g[s] = reinterpret_cast<const uint4*>(tbase_g + row_off) + u;
        gsrc_u[s] = reinterpret_cast<const uint4*>(tbase_u + row_off) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const size_t sc_r_off = static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc;
    const uint2* ssrc_g = reinterpret_cast<const uint2*>(sbase_g + sc_r_off);
    const uint2* ssrc_u = reinterpret_cast<const uint2*>(sbase_u + sc_r_off);

    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch_g = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc_g[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc_g + j);
    };
    auto fetch_u = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc_u[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc_u + j);
    };
    auto commit_stage = [&]() {
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (S::VEC_STS) *reinterpret_cast<uint4*>(d) = pf[s];
                else { d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w; }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
    };

    const uint4* tok_xb4 = reinterpret_cast<const uint4*>(tok_xb);
    const int ns = (cnt + 3) >> 2;
    const int r0 = tile_r * kTileRows + g;

    for (int spair = 0; spair < ns; spair += MAX_S) {
        const int n_sp = min(MAX_S, ns - spair);
        int tok_b[MAX_S], tok_c[MAX_S];
#pragma unroll
        for (int si = 0; si < MAX_S; ++si) {
            const int be = (spair + si) * 4;
            tok_b[si] = (si < n_sp && be + lt_b < cnt) ? ent_tok[s0 + be + lt_b] : -1;
            tok_c[si] = (si < n_sp && be + t < cnt) ? ent_tok[s0 + be + t] : -1;
        }

        if constexpr (KV == 4) fetch_g(0);
        float acc_g0[MAX_S], acc_g1[MAX_S], acc_u0[MAX_S], acc_u1[MAX_S];
#pragma unroll
        for (int si = 0; si < MAX_S; ++si) {
            acc_g0[si] = 0.0f; acc_g1[si] = 0.0f;
            acc_u0[si] = 0.0f; acc_u1[si] = 0.0f;
        }

        if constexpr (KV != 4) {
#pragma unroll
            for (int r = 0; r < 4; ++r) acc_aux[r][tid] = 0.0f;
        }
        if (n_sp == 1) {
            // At rate 4 one fragment serves both roles. Otherwise reload on the next step.
            const int tb = tok_b[0];
            const int tc = tok_c[0];
#pragma unroll 1
            for (int step = 0; step < (KV == 4 ? ngroups : 2 * ngroups); ++step) {
                const int j = KV == 4 ? step : step / 2;
                const bool gate = KV == 4 || (step & 1) == 0;
                if (step) __syncthreads();
                if constexpr (KV != 4) {
                    if (gate) fetch_g(j); else fetch_u(j);
                }
                commit_stage();
                __syncthreads();
                if constexpr (KV == 4) fetch_u(j);
                const int cb = kGroup * j + warp;

                uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * S::P];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_g = h2f(ssc[g][warp]), s1_g = h2f(ssc[g + 8][warp]);

                uint32_t bf[16];
                if (tb >= 0) {
                    const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 q = __ldg(xb4 + k * 8);
                        bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) bf[k] = 0u;
                }
                const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;

                float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                    const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                    const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                    const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                    mma_16816(dg, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                }
                if constexpr (KV != 4) {
                    const int q = gate ? 0 : 2;
                    acc_aux[q][tid] = ffma(fmul(s0_g, is), fadd(dg[0], dg[1]), acc_aux[q][tid]);
                    acc_aux[q + 1][tid] = ffma(fmul(s1_g, is), fadd(dg[2], dg[3]), acc_aux[q + 1][tid]);
                    continue;
                }
                acc_g0[0] = ffma(fmul(s0_g, is), fadd(dg[0], dg[1]), acc_g0[0]);
                acc_g1[0] = ffma(fmul(s1_g, is), fadd(dg[2], dg[3]), acc_g1[0]);

                __syncthreads();
                commit_stage();
                __syncthreads();
                if (j + 1 < ngroups) fetch_g(j + 1);

#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * S::P];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_u = h2f(ssc[g][warp]), s1_u = h2f(ssc[g + 8][warp]);

                float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                    const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                    const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                    const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                    mma_16816(du, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                }
                acc_u0[0] = ffma(fmul(s0_u, is), fadd(du[0], du[1]), acc_u0[0]);
                acc_u1[0] = ffma(fmul(s1_u, is), fadd(du[2], du[3]), acc_u1[0]);
            }
        } else {
#pragma unroll 1
            for (int j = 0; j < ngroups; ++j) {
                if (j) __syncthreads();
                commit_stage();
                __syncthreads();
                fetch_u(j);
                const int cb = kGroup * j + warp;

                uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * S::P];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_g = h2f(ssc[g][warp]), s1_g = h2f(ssc[g + 8][warp]);

#pragma unroll 1
                for (int si = 0; si < n_sp; ++si) {
                    uint32_t bf[16];
                    const int tb = tok_b[si];
                    if (tb >= 0) {
                        const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint4 q = __ldg(xb4 + k * 8);
                            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 16; ++k) bf[k] = 0u;
                    }
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                        const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                        const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                        const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                        mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                    }
                    const int tc = tok_c[si];
                    const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;
                    acc_g0[si] = ffma(fmul(s0_g, is), fadd(d[0], d[1]), acc_g0[si]);
                    acc_g1[si] = ffma(fmul(s1_g, is), fadd(d[2], d[3]), acc_g1[si]);
                }

                __syncthreads();
                commit_stage();
                __syncthreads();
                if (j + 1 < ngroups) fetch_g(j + 1);

#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * S::P];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_u = h2f(ssc[g][warp]), s1_u = h2f(ssc[g + 8][warp]);

#pragma unroll 1
                for (int si = 0; si < n_sp; ++si) {
                    uint32_t bf[16];
                    const int tb = tok_b[si];
                    if (tb >= 0) {
                        const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint4 q = __ldg(xb4 + k * 8);
                            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 16; ++k) bf[k] = 0u;
                    }
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                        const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                        const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                        const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                        mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                    }
                    const int tc = tok_c[si];
                    const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;
                    acc_u0[si] = ffma(fmul(s0_u, is), fadd(d[0], d[1]), acc_u0[si]);
                    acc_u1[si] = ffma(fmul(s1_u, is), fadd(d[2], d[3]), acc_u1[si]);
                }
            }
        }

        if constexpr (KV != 4) {
            acc_g0[0] = acc_aux[0][tid]; acc_g1[0] = acc_aux[1][tid];
            acc_u0[0] = acc_aux[2][tid]; acc_u1[0] = acc_aux[3][tid];
        }
        // Reduce Gate then Up in exact w = 0..3 order (0-ulp bitwise equal!)
#pragma unroll 1
        for (int si = 0; si < n_sp; ++si) {
            if (si) __syncthreads();
            red[warp][lane][0] = acc_g0[si];
            red[warp][lane][1] = acc_g1[si];
            __syncthreads();
            const int base_e = (spair + si) * 4;
            const int ntok_s = min(4, cnt - base_e);
            if (warp == 0 && t < ntok_s) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                h_gate[e_idx * disp.d_ff + r0] = y0;
                h_gate[e_idx * disp.d_ff + r0 + 8] = y1;
            }
            __syncthreads();
            red[warp][lane][0] = acc_u0[si];
            red[warp][lane][1] = acc_u1[si];
            __syncthreads();
            if (warp == 0 && t < ntok_s) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                h_up[e_idx * disp.d_ff + r0] = y0;
                h_up[e_idx * disp.d_ff + r0 + 8] = y1;
            }
        }
        if (spair + MAX_S < ns) __syncthreads();
    }
}

// r88 4-Pillar Vortex-D (--vortex-moe-union 1): True single-load multi-slice fused Gate+Up kernel for KV=5/6/8.
// Loads each Gate & Up weight tile ONCE from VRAM/PCIe into SMEM and computes up to 4 slices (cnt <= 16 tokens)
// against the already-decoded weights using SMEM accumulators acc_s[4][4][128] (0-ULP bit-exact, 0 spills/LDL/STL!).
template <int KV>
__global__ void __launch_bounds__(128, 2)
haro_vortex_mih_gu_union_singleload_kernel(const MihLayerDispatch disp,
                                           const unsigned long long* __restrict__ grp_ptr,
                                           const int32_t* __restrict__ grp_start,
                                           const int32_t* __restrict__ n_groups,
                                           const int32_t* __restrict__ ent_tok,
                                           const uint16_t* __restrict__ tok_xb,
                                           const float* __restrict__ tok_isig,
                                           float* __restrict__ h_gate,
                                           float* __restrict__ h_up,
                                           uint32_t hm, uint32_t hx) {
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    const int tile_r = static_cast<int>(blockIdx.x);

    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];
    __shared__ float acc_s[4][4][128];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int lt_b = lane >> 3;
    const int sub8 = lane & 7;
    const int nbc = disp.d_model / kBlk, ngroups = nbc / kGroup;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const size_t tile_c_off = static_cast<size_t>(tile_r) * kTileRows * nbc * (8 * KV);
    const size_t tile_s_off = static_cast<size_t>(tile_r) * kTileRows * nbc;
    const uint8_t* tbase_g = exp_base + disp.base_codes_off[0] + tile_c_off;
    const uint8_t* tbase_u = exp_base + disp.base_codes_off[1] + tile_c_off;
    const uint16_t* sbase_g = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[0]) + tile_s_off;
    const uint16_t* sbase_u = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[1]) + tile_s_off;

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(S::P)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);

    const uint4* gsrc_g[S::PF];
    const uint4* gsrc_u[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        const size_t row_off = static_cast<size_t>(r) * nbc * (8 * KV);
        gsrc_g[s] = reinterpret_cast<const uint4*>(tbase_g + row_off) + u;
        gsrc_u[s] = reinterpret_cast<const uint4*>(tbase_u + row_off) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const size_t sc_r_off = static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc;
    const uint2* ssrc_g = reinterpret_cast<const uint2*>(sbase_g + sc_r_off);
    const uint2* ssrc_u = reinterpret_cast<const uint2*>(sbase_u + sc_r_off);

    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch_g = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc_g[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc_g + j);
    };
    auto fetch_u = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc_u[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc_u + j);
    };
    auto commit_stage = [&]() {
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (S::VEC_STS) *reinterpret_cast<uint4*>(d) = pf[s];
                else { d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w; }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
    };

    const uint4* tok_xb4 = reinterpret_cast<const uint4*>(tok_xb);
    const int ns = (cnt + 3) >> 2;
    const int r0 = tile_r * kTileRows + g;

    for (int spair = 0; spair < ns; spair += 4) {
        const int n_sp = min(4, ns - spair);
        for (int si = 0; si < n_sp; ++si) {
            acc_s[si][0][tid] = 0.0f;
            acc_s[si][1][tid] = 0.0f;
            acc_s[si][2][tid] = 0.0f;
            acc_s[si][3][tid] = 0.0f;
        }
#pragma unroll 1
        for (int step = 0; step < 2 * ngroups; ++step) {
            const int j = step >> 1;
            const bool gate = (step & 1) == 0;
            if (step) __syncthreads();
            if (gate) fetch_g(j); else fetch_u(j);
            commit_stage();
            __syncthreads();
            const int cb = kGroup * j + warp;

            uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
            for (int i = 0; i < TL::NRAW; ++i) {
                raw0[i] = sp[i][0];
                raw1[i] = sp[i][8 * S::P];
            }
            tc_align<KV>(raw0, off0, w0);
            tc_align<KV>(raw1, off0, w1);
            const float s0_w = h2f(ssc[g][warp]), s1_w = h2f(ssc[g + 8][warp]);
            const int q_base = gate ? 0 : 2;

#pragma unroll 1
            for (int si = 0; si < n_sp; ++si) {
                const int be = (spair + si) * 4;
                const int tb = (be + lt_b < cnt) ? ent_tok[s0 + be + lt_b] : -1;
                const int tc = (be + t < cnt) ? ent_tok[s0 + be + t] : -1;
                uint32_t bf[16];
                if (tb >= 0) {
                    const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 q = __ldg(xb4 + k * 8);
                        bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) bf[k] = 0u;
                }
                const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;
                float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                    const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                    const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                    const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                    mma_16816(dg, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                }
                acc_s[si][q_base][tid]     = ffma(fmul(s0_w, is), fadd(dg[0], dg[1]), acc_s[si][q_base][tid]);
                acc_s[si][q_base + 1][tid] = ffma(fmul(s1_w, is), fadd(dg[2], dg[3]), acc_s[si][q_base + 1][tid]);
            }
        }

#pragma unroll 1
        for (int si = 0; si < n_sp; ++si) {
            if (si) __syncthreads();
            red[warp][lane][0] = acc_s[si][0][tid];
            red[warp][lane][1] = acc_s[si][1][tid];
            __syncthreads();
            const int base_e = (spair + si) * 4;
            const int ntok_s = min(4, cnt - base_e);
            if (warp == 0 && t < ntok_s) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                h_gate[e_idx * disp.d_ff + r0] = y0;
                h_gate[e_idx * disp.d_ff + r0 + 8] = y1;
            }
            __syncthreads();
            red[warp][lane][0] = acc_s[si][2][tid];
            red[warp][lane][1] = acc_s[si][3][tid];
            __syncthreads();
            if (warp == 0 && t < ntok_s) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                h_up[e_idx * disp.d_ff + r0] = y0;
                h_up[e_idx * disp.d_ff + r0 + 8] = y1;
            }
        }
        if (spair + 4 < ns) __syncthreads();
    }
}

// Tiny 1-warp zero-spill device tally kernel for real Qwen4 router coalescing stats (0 host syncs!).
// When record_saves == 0 (VRAM-resident register path), records raw/coalesced ratio in 2 ops with 0 loop overhead.
__global__ void __launch_bounds__(32)
haro_vortex_moe_plan_tally_kernel(const int32_t* __restrict__ grp_start,
                                  const int32_t* __restrict__ n_groups,
                                  unsigned long long* __restrict__ tally_dev,
                                  int record_saves) {
    const int lane = static_cast<int>(threadIdx.x);
    const int ng = *n_groups;
    if (ng <= 0) return;
    if (record_saves == 0) {
        if (lane == 0) {
            atomicAdd(tally_dev + 0, static_cast<unsigned long long>(grp_start[ng]));
            atomicAdd(tally_dev + 1, static_cast<unsigned long long>(ng));
        }
        return;
    }
    unsigned int my_ms = 0u;
    unsigned int my_saved = 0u;
    for (int g = lane; g < ng; g += 32) {
        const int cnt = grp_start[g + 1] - grp_start[g];
        if (cnt > 4) {
            ++my_ms;
            my_saved += static_cast<unsigned int>(((cnt + 3) >> 2) - 1);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_ms += __shfl_xor_sync(0xffffffffu, my_ms, o);
        my_saved += __shfl_xor_sync(0xffffffffu, my_saved, o);
    }
    if (lane == 0) {
        const unsigned long long raw = static_cast<unsigned long long>(grp_start[ng]);
        atomicAdd(tally_dev + 0, raw);
        atomicAdd(tally_dev + 1, static_cast<unsigned long long>(ng));
        atomicAdd(tally_dev + 2, static_cast<unsigned long long>(my_ms));
        atomicAdd(tally_dev + 3, static_cast<unsigned long long>(my_saved));
    }
}

std::atomic<int> g_vortex_moe_union_flag{-1};
unsigned long long* g_vortex_moe_tally_dev = nullptr;
std::atomic<int> g_haro_l2_evict_first_flag{-1};
std::atomic<int> g_haro_widem_dense_flag{-1};

// Laptop r98 Sealed Pack (RI-421 .L2::evict_first + RI-377/RI-380/RI-354 LOP3/PRMT/SHF/REDUX + __match_any_sync).
// Strictly opt-in (0 cost when default-OFF). Zero spills on sm_89 (ScaleShift=OFF).
template <int KV>
__global__ void __launch_bounds__(128, 2)
haro_r98_widem_evict_first_probe_kernel(const uint32_t* __restrict__ cold_words,
                                        const int32_t* __restrict__ expert_ids,
                                        int n_items,
                                        float* __restrict__ amax_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (tid >= n_items) return;
    const int32_t eid = expert_ids[tid];
    const auto coal = haro::kernels::lop3_widem::match_any_sync_expert_coalesce(eid, lane, __activemask());
    const int warp = static_cast<int>(threadIdx.x >> 5);
    __shared__ uint32_t s_evict_w[4][12];
    const uint32_t* p = cold_words + (eid >= 0 ? static_cast<size_t>(eid) * haro::kernels::lop3_widem::TqtUnpackRate<KV>::words_per_block : 0u);
    if (coal.is_leader && eid >= 0) {
        uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
        haro::core::l2_pin::__ld_evict_first_v4_u32(p, v0, v1, v2, v3);
        s_evict_w[warp][0] = v0;
        s_evict_w[warp][1] = v1;
        s_evict_w[warp][2] = v2;
        s_evict_w[warp][3] = v3;
    }
    __syncwarp(__activemask());
    const uint32_t bits = haro::kernels::lop3_widem::extract_tqt_lane_bits_ptx<KV>(s_evict_w[warp], lane & 1);
    uint32_t h1 = 0u, h2 = 0u;
    haro::kernels::lop3_widem::tqt_c2_hash_halves_lop3<KV>(bits, h1, h2);
    const float mag = static_cast<float>(h1 ^ h2);
    const float amax = haro::kernels::lop3_widem::redux_sync_amax_f32(mag, __activemask());
    if (lane == 0 && amax_out != nullptr) {
        amax_out[blockIdx.x * 4u + (threadIdx.x >> 5)] = amax;
    }
#else
    (void) cold_words; (void) expert_ids; (void) n_items; (void) amax_out;
#endif
}

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
// Each four-lane group reads exactly one 48-byte circular C2 block.
// The fourth word wraps inside that block, even at the end of an expert.
// Keep native FP16 fragments, inverse rotation scales and FP32 reductions.
__device__ __forceinline__ void v095_kv6_words(const uint32_t* p, int t, uint32_t (&w)[4]) {
    w[0]=__ldg(p+3*t);
    w[1]=__ldg(p+3*t+1);
    w[2]=__ldg(p+3*t+2);
    w[3]=__shfl_sync(0xffffffffu,w[0],(t+1)&3,4);
}
template<bool GU>
__global__ void __launch_bounds__(128, 3) v095_kv6_exact(
        MihLayerDispatch disp, const unsigned long long* __restrict__ ptr,
        const int32_t* __restrict__ starts, const int32_t* __restrict__ groups,
        const int32_t* __restrict__ index, const uint16_t* __restrict__ xb,
        const float* __restrict__ inv, float* __restrict__ dst, float* __restrict__ up,
        int stride, int max_slices) {
    static_assert(TcLane<6>::NW==4 && kGroup==4 && kTileRows==16);
    const int e=blockIdx.y;
    if (e>=*groups) return;
    const int first=starts[e], count=starts[e+1]-first;
    const auto* slab=reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr[e]));
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31, t=lane&3, g=lane>>2;
    constexpr int nb=GU ? 16 : 4;
    constexpr int tiles=GU ? 2 : 4;
    __shared__ float2 red[4][tiles][32];
    for (int base=0;base<count;base+=4) {
        const int bslot=lane>>3;
        const int xid=GU && base+bslot<count ? index[first+base+bslot] : 0;
        const int sid=GU && base+t<count ? index[first+base+t] : 0;
        const size_t slice=size_t(e)*max_slices+base/4;
        float2 acc[tiles]={};
        #pragma unroll 1
        for (int cb=warp;cb<nb;cb+=4) {
            const uint4* src=reinterpret_cast<const uint4*>(xb);
            if constexpr (GU) src+=(size_t(xid)*nb+cb)*32+(lane&7);
            else src+=slice*stride*128+cb*128+lane;
            const float is=GU ? __ldg(inv+size_t(sid)*nb+cb) : __ldg(inv+slice*4*stride+t*nb+cb);
            // Reuse one activation fragment across both roles or all four down tiles.
            uint32_t bf[16];
            #pragma unroll
            for (int i=0;i<4;++i) {
                const uint4 x=__ldg(src+i*(GU?8:32));
                bf[4*i]=x.x; bf[4*i+1]=x.y; bf[4*i+2]=x.z; bf[4*i+3]=x.w;
            }
            #pragma unroll
            for (int tile=0;tile<tiles;++tile) {
                const int role=GU ? tile : 2;
                const int row=(GU ? int(blockIdx.x) : int(blockIdx.x)*4+tile)*16+g;
                const int ix=row*nb+cb;
                const auto* w=reinterpret_cast<const uint32_t*>(slab+disp.base_codes_off[role])+ix*12;
                const auto* sc=reinterpret_cast<const uint16_t*>(slab+disp.base_scales_off[role])+ix;
                uint32_t a[4], b[4];
                v095_kv6_words(w,t,a);
                v095_kv6_words(w+8*nb*12,t,b);
                const float da=fmul(h2f(__ldg(sc)),is), db=fmul(h2f(__ldg(sc+8*nb)),is);
                float dot[4]={};
                #pragma unroll
                for (int z=0;z<8;++z) {
                    mma_16816(dot,c2_pair_r<6>(tc_window<6>(a,2*z),kHMask,kHXor),
                                  c2_pair_r<6>(tc_window<6>(b,2*z),kHMask,kHXor),
                                  c2_pair_r<6>(tc_window<6>(a,2*z+1),kHMask,kHXor),
                                  c2_pair_r<6>(tc_window<6>(b,2*z+1),kHMask,kHXor),bf[2*z],bf[2*z+1]);
                }
                const float u=fadd(dot[0],dot[1]), v=fadd(dot[2],dot[3]);
                acc[tile].x=GU ? ffma(da,u,acc[tile].x) : fmul(da,u);
                acc[tile].y=GU ? ffma(db,v,acc[tile].y) : fmul(db,v);
            }
        }
        if (base) __syncthreads();
        #pragma unroll
        for (int j=0;j<tiles;++j) red[warp][j][lane]=acc[j];
        __syncthreads();
        if (warp<tiles && base+t<count) {
            float2 val=red[0][warp][lane];
            #pragma unroll
            for (int w=1;w<4;++w) {
                val.x=fadd(val.x,red[w][warp][lane].x);
                val.y=fadd(val.y,red[w][warp][lane].y);
            }
            const int token=GU ? first+base+t : index[first+base+t];
            const int row=(GU ? int(blockIdx.x) : int(blockIdx.x)*4+warp)*16+g;
            float* y=(GU && warp ? up : dst)+size_t(token)*(GU?512:2048)+row;
            y[0]=val.x; y[8]=val.y;
        }
    }
}
#endif

template <int KV, int MAX_S>
__device__ __forceinline__ void mih_item_gu(int g_idx, const MihLayerDispatch disp,
                            const unsigned long long* __restrict__ grp_ptr,
                            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                            const int32_t* __restrict__ ent_tok,
                            const uint16_t* __restrict__ tok_xb, const float* __restrict__ tok_isig,
                            float* __restrict__ h_gate, float* __restrict__ h_up,
                            uint32_t hm, uint32_t hx) {
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    const int tile_r = static_cast<int>(blockIdx.x);
    constexpr int pitch = KV == 4 ? 32 : S::P;
    static_assert(KV != 4 || (kTileRows == 16 && kGroup == 4 && S::PF == 1 && S::U4 == 128));
    __shared__ __align__(16) uint32_t stage[kTileRows * pitch];
    auto row_mask = [](unsigned r) { return (r & 3u) | ((r & 6u) << 2); };
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[4][2][2][4][8];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int lt_b = lane >> 3;
    const int sub8 = lane & 7;
    constexpr int nbc = 2048 / kBlk;
    constexpr int ngroups = nbc / kGroup;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const size_t tile_c_off = static_cast<size_t>(tile_r) * kTileRows * nbc * (8 * KV);
    const size_t tile_s_off = static_cast<size_t>(tile_r) * kTileRows * nbc;
    const uint8_t* tbase_g = exp_base + disp.base_codes_off[0] + tile_c_off;
    const uint8_t* tbase_u = exp_base + disp.base_codes_off[1] + tile_c_off;
    const uint16_t* sbase_g = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[0]) + tile_s_off;
    const uint16_t* sbase_u = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[1]) + tile_s_off;

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(pitch)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) {
        const unsigned col = warp * (2 * KV) + TL::raw_index(t, i);
        sp[i] = stage + gP + (KV == 4 ? (col ^ row_mask(g)) : col);
    }

    const uint4* gsrc_g[S::PF];
    const uint4* gsrc_u[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        const size_t row_off = static_cast<size_t>(r) * nbc * (8 * KV);
        gsrc_g[s] = reinterpret_cast<const uint4*>(tbase_g + row_off) + u;
        gsrc_u[s] = reinterpret_cast<const uint4*>(tbase_u + row_off) + u;
        if constexpr (KV == 4) sdst[s] = stage + r * pitch;
        else sdst[s] = stage + r * pitch + 4 * u;
    }
    const size_t sc_r_off = static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc;
    const uint2* ssrc_g = reinterpret_cast<const uint2*>(sbase_g + sc_r_off);
    const uint2* ssrc_u = reinterpret_cast<const uint2*>(sbase_u + sc_r_off);

    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch_g = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc_g[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc_g + j);
    };
    auto fetch_u = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc_u[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc_u + j);
    };
    auto commit_stage = [&]() {
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (KV == 4) {
                    const unsigned col = (4u * (tid & 7)) ^ row_mask(tid >> 3);
                    d[col] = pf[s].x; d[col ^ 1u] = pf[s].y;
                    d[col ^ 2u] = pf[s].z; d[col ^ 3u] = pf[s].w;
                } else if constexpr (S::VEC_STS) *reinterpret_cast<uint4*>(d) = pf[s];
                else { d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w; }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
    };

    const uint4* tok_xb4 = reinterpret_cast<const uint4*>(tok_xb);
    const int ns = (cnt + 3) >> 2;

    for (int spair = 0; spair < ns; spair += MAX_S) {
        const int n_sp = min(MAX_S, ns - spair);
        int tok_b[MAX_S], tok_c[MAX_S];
#pragma unroll
        for (int si = 0; si < MAX_S; ++si) {
            const int be = (spair + si) * 4;
            tok_b[si] = (si < n_sp && be + lt_b < cnt) ? ent_tok[s0 + be + lt_b] : -1;
            tok_c[si] = (si < n_sp && be + t < cnt) ? ent_tok[s0 + be + t] : -1;
        }

        fetch_g(0);
        float acc_g0[MAX_S], acc_g1[MAX_S], acc_u0[MAX_S], acc_u1[MAX_S];
#pragma unroll
        for (int si = 0; si < MAX_S; ++si) {
            acc_g0[si] = 0.0f; acc_g1[si] = 0.0f;
            acc_u0[si] = 0.0f; acc_u1[si] = 0.0f;
        }

        if (n_sp == 1) {
            const int tb = tok_b[0];
            const int tc = tok_c[0];
#pragma unroll 1
            for (int j = 0; j < ngroups; ++j) {
                if (j) __syncthreads();
                commit_stage();
                __syncthreads();
                fetch_u(j);
                const int cb = kGroup * j + warp;

                uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * pitch];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_g = h2f(ssc[g][warp]), s1_g = h2f(ssc[g + 8][warp]);

                uint32_t bf[16];
                if (tb >= 0) {
                    const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 q = __ldg(xb4 + k * 8);
                        bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) bf[k] = 0u;
                }
                const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;

                float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                    const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                    const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                    const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                    mma_16816(dg, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                }
                acc_g0[0] = ffma(fmul(s0_g, is), fadd(dg[0], dg[1]), acc_g0[0]);
                acc_g1[0] = ffma(fmul(s1_g, is), fadd(dg[2], dg[3]), acc_g1[0]);

                __syncthreads();
                commit_stage();
                __syncthreads();
                if (j + 1 < ngroups) fetch_g(j + 1);

#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * pitch];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_u = h2f(ssc[g][warp]), s1_u = h2f(ssc[g + 8][warp]);

                float du[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                    const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                    const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                    const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                    mma_16816(du, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                }
                acc_u0[0] = ffma(fmul(s0_u, is), fadd(du[0], du[1]), acc_u0[0]);
                acc_u1[0] = ffma(fmul(s1_u, is), fadd(du[2], du[3]), acc_u1[0]);
            }
        } else {
#pragma unroll 1
            for (int j = 0; j < ngroups; ++j) {
                if (j) __syncthreads();
                commit_stage();
                __syncthreads();
                fetch_u(j);
                const int cb = kGroup * j + warp;

                uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * pitch];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_g = h2f(ssc[g][warp]), s1_g = h2f(ssc[g + 8][warp]);

#pragma unroll 1
                for (int si = 0; si < n_sp; ++si) {
                    uint32_t bf[16];
                    const int tb = tok_b[si];
                    if (tb >= 0) {
                        const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint4 q = __ldg(xb4 + k * 8);
                            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 16; ++k) bf[k] = 0u;
                    }
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                        const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                        const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                        const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                        mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                    }
                    const int tc = tok_c[si];
                    const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;
                    acc_g0[si] = ffma(fmul(s0_g, is), fadd(d[0], d[1]), acc_g0[si]);
                    acc_g1[si] = ffma(fmul(s1_g, is), fadd(d[2], d[3]), acc_g1[si]);
                }

                __syncthreads();
                commit_stage();
                __syncthreads();
                if (j + 1 < ngroups) fetch_g(j + 1);

#pragma unroll
                for (int i = 0; i < TL::NRAW; ++i) {
                    raw0[i] = sp[i][0];
                    raw1[i] = sp[i][8 * pitch];
                }
                tc_align<KV>(raw0, off0, w0);
                tc_align<KV>(raw1, off0, w1);
                const float s0_u = h2f(ssc[g][warp]), s1_u = h2f(ssc[g + 8][warp]);

#pragma unroll 1
                for (int si = 0; si < n_sp; ++si) {
                    uint32_t bf[16];
                    const int tb = tok_b[si];
                    if (tb >= 0) {
                        const uint4* xb4 = tok_xb4 + (static_cast<size_t>(tb) * nbc + cb) * 32u + sub8;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint4 q = __ldg(xb4 + k * 8);
                            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 16; ++k) bf[k] = 0u;
                    }
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kk = 0; kk < 8; ++kk) {
                        const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                        const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                        const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                        const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                        mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
                    }
                    const int tc = tok_c[si];
                    const float is = (tc >= 0) ? __ldg(tok_isig + static_cast<size_t>(tc) * nbc + cb) : 0.0f;
                    acc_u0[si] = ffma(fmul(s0_u, is), fadd(d[0], d[1]), acc_u0[si]);
                    acc_u1[si] = ffma(fmul(s1_u, is), fadd(d[2], d[3]), acc_u1[si]);
                }
            }
        }

#pragma unroll
        for (int si = 0; si < MAX_S; ++si) {
            if (si >= n_sp) break;
            if (si) __syncthreads();
            red[warp][0][0][t][g] = acc_g0[si];
            red[warp][0][1][t][g] = acc_g1[si];
            red[warp][1][0][t][g] = acc_u0[si];
            red[warp][1][1][t][g] = acc_u1[si];
            __syncthreads();
            const int tok = (spair + si) * 4 + 2 * (warp & 1) + (lane >> 4);
            if (tok < cnt) {
                const int role = warp >> 1;
                const int half = (lane >> 3) & 1;
                float val = red[0][role][half][tok & 3][lane & 7];
#pragma unroll
                for (int w = 1; w < 4; ++w) val = fadd(val, red[w][role][half][tok & 3][lane & 7]);
                (role ? h_up : h_gate)[static_cast<size_t>(s0 + tok) * 512u + tile_r * 16 + (lane & 15)] = val;
            }
        }
        if (spair + MAX_S < ns) __syncthreads();
    }
}

#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
template <int KV, int CAP_S = 2>
#else
template <int KV, int MAX_S = 2>
#endif
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(32 * kGroup, 6)
#endif
haro_mih_gu_2048x512_kernel(const MihLayerDispatch disp,
                            const unsigned long long* __restrict__ grp_ptr,
                            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                            const int32_t* __restrict__ ent_tok,
                            const uint16_t* __restrict__ tok_xb, const float* __restrict__ tok_isig,
                            float* __restrict__ h_gate, float* __restrict__ h_up,
                            uint32_t hm, uint32_t hx) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
    constexpr int MAX_S = 1;
#endif
    mih_item_gu<KV, MAX_S>(int(blockIdx.y), disp, grp_ptr, grp_start, n_groups, ent_tok,
            tok_xb, tok_isig, h_gate, h_up, hm, hx);
}

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
template <int KV>
__global__ void __launch_bounds__(128, 2)
mih1_compact_gu(int capacity, int tokens, const MihLayerDispatch disp,
                            const unsigned long long* __restrict__ grp_ptr,
                            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                            const int32_t* __restrict__ ent_tok,
                            const uint16_t* __restrict__ tok_xb, const float* __restrict__ tok_isig,
                            float* __restrict__ h_gate, float* __restrict__ h_up,
                            uint32_t hm, uint32_t hx) {
    const int count = compact::active(*n_groups, capacity);
    const int stride = int(gridDim.y);
    for (int group = int(blockIdx.y); group < count; group += stride) {
        if (compact::span(grp_start[group], grp_start[group+1], capacity, tokens)) {
            mih_item_gu<KV, 2>(group, disp, grp_ptr, grp_start, n_groups, ent_tok,
            tok_xb, tok_isig, h_gate, h_up, hm, hx);
        }
        // Shared tile storage may still have readers in another warp.
        if (group + stride < count) __syncthreads();
    }
}
#endif

__device__ __forceinline__ uint64_t mih_resolve_exp_id(const MihLayerDispatch& disp, uintptr_t exp_addr) {
    if (disp.shadow_slab_dev != nullptr && disp.shadow_exp_id != nullptr) {
        const uintptr_t sbase = reinterpret_cast<uintptr_t>(disp.shadow_slab_dev);
        if (exp_addr >= sbase && exp_addr < sbase + static_cast<uintptr_t>(disp.shadow_slab_bytes)) {
            const uint64_t sslot = (exp_addr - sbase) / disp.base_expert_bytes;
            return static_cast<uint64_t>(disp.shadow_exp_id[sslot]);
        }
    }
    if (disp.platonic_slab_dev != nullptr && disp.platonic_exp_id != nullptr) {
        const uintptr_t pbase = reinterpret_cast<uintptr_t>(disp.platonic_slab_dev);
        if (exp_addr >= pbase && exp_addr < pbase + static_cast<uintptr_t>(disp.platonic_slab_bytes)) {
            const uint64_t pslot = (exp_addr - pbase) / disp.base_expert_bytes;
            return static_cast<uint64_t>(disp.platonic_exp_id[pslot]);
        }
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(disp.base_layer_dev);
    return (exp_addr - base_addr) / disp.base_expert_bytes;
}

// Kernel 2b: Optional grouped Residual Gate + Up FP32 add (smem-staged coalesced uint4 weights + coalesced float4 x_f32!)
template <int RES_TIER>
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(128, 8)
#endif
mih_grp_res_gu_add_kernel(const MihLayerDispatch disp, Centroids8 C,
                          const unsigned long long* __restrict__ grp_ptr,
                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_tok,
                          const float* __restrict__ x_f32, float* __restrict__ h_gate, float* __restrict__ h_up) {
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_ff = disp.d_ff;
    const int row_all = blockIdx.x * 4 + warp;
    const int role = (row_all < rows_ff) ? 0 : 1;
    const int row = (role == 0) ? row_all : (row_all - rows_ff);
    if (row >= rows_ff) return;

    const uintptr_t exp_addr = static_cast<uintptr_t>(grp_ptr[g_idx]);
    const uint64_t exp_id = mih_resolve_exp_id(disp, exp_addr);
    const uint8_t* res_exp = (disp.res_expert_ptrs != nullptr)
        ? disp.res_expert_ptrs[exp_id]
        : (disp.res_layer_dev + exp_id * disp.res_expert_bytes);

    const int cols = disp.d_model;
    const uint32_t n_groups_row = static_cast<uint32_t>(cols / kResGroup);
    const uint32_t octs_per_row = static_cast<uint32_t>(cols / 8);
    constexpr size_t kBytesPerOct = (RES_TIER == 1) ? 1u : ((RES_TIER == 2) ? 2u : 3u);
    const uint8_t* row_codes = res_exp + disp.res_codes_off[role] + static_cast<size_t>(row) * octs_per_row * kBytesPerOct;
    const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(res_exp + disp.res_scales_off[role]) +
                                 static_cast<size_t>(row) * n_groups_row;
    float* dst = (role == 0) ? h_gate : h_up;

    if constexpr (RES_TIER == 2) {
        if ((cols & 2047) == 0) {
            // Stage 512 B row_codes + 32 scales ONCE per warp into 2.5 KB smem -> 100% coalesced uint4 weight read + 100% coalesced float4 x_f32 read!
            __shared__ __align__(16) uint32_t s_codes[4][128];
            __shared__ float s_sc[4][32];
            const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];
            const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(s_codes[warp]);
            for (uint32_t col_base = 0u; col_base < static_cast<uint32_t>(cols); col_base += 2048u) {
                reinterpret_cast<uint4*>(s_codes[warp])[lane] =
                    __ldg(reinterpret_cast<const uint4*>(row_codes + (col_base >> 2)) + static_cast<uint32_t>(lane));
                s_sc[warp][lane] = h2f(__ldg(row_scales + (col_base >> 6) + static_cast<uint32_t>(lane)));
                __syncwarp();
                for (int base_e = 0; base_e < cnt; ) {
                    const int rem = cnt - base_e;
                    if (rem > 4) {
                        const int ntok_s = min(8, rem);
                        const float* xp[8] = {};
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < ntok_s) xp[t] = x_f32 + static_cast<size_t>(ent_tok[s0 + base_e + t]) * cols + col_base;
                        }
                        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
                        for (uint32_t step = 0u; step < 16u; ++step) {
                            const uint8_t byte = sc_bytes[step * 32u + static_cast<uint32_t>(lane)];
                            const float d = s_sc[warp][step * 2u + (static_cast<uint32_t>(lane) >> 4)];
                            const float wf0 = res_lut2(byte & 3u, c0, c1, c2, c3);
                            const float wf1 = res_lut2((byte >> 2) & 3u, c0, c1, c2, c3);
                            const float wf2 = res_lut2((byte >> 4) & 3u, c0, c1, c2, c3);
                            const float wf3 = res_lut2((byte >> 6) & 3u, c0, c1, c2, c3);
                            const uint32_t off4 = step * 32u + static_cast<uint32_t>(lane);
#pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                if (t < ntok_s) {
                                    const float4 xv = __ldg(reinterpret_cast<const float4*>(xp[t]) + off4);
                                    float p = fmul(wf0, xv.x);
                                    p = ffma(wf1, xv.y, p);
                                    p = ffma(wf2, xv.z, p);
                                    p = ffma(wf3, xv.w, p);
                                    acc[t] = ffma(d, p, acc[t]);
                                }
                            }
                        }
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            float v = acc[t];
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
                            if (lane == 0 && t < ntok_s) {
                                const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                                dst[e_idx * rows_ff + row] = fadd(dst[e_idx * rows_ff + row], v);
                            }
                        }
                        base_e += 8;
                        continue;
                    }
                    const int ntok_s = min(4, rem);
                    const float* xp[4] = {nullptr, nullptr, nullptr, nullptr};
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < ntok_s) xp[t] = x_f32 + static_cast<size_t>(ent_tok[s0 + base_e + t]) * cols + col_base;
                    }
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
                    for (uint32_t step = 0u; step < 16u; ++step) {
                        const uint8_t byte = sc_bytes[step * 32u + static_cast<uint32_t>(lane)];
                        const float d = s_sc[warp][step * 2u + (static_cast<uint32_t>(lane) >> 4)];
                        const float wf0 = res_lut2(byte & 3u, c0, c1, c2, c3);
                        const float wf1 = res_lut2((byte >> 2) & 3u, c0, c1, c2, c3);
                        const float wf2 = res_lut2((byte >> 4) & 3u, c0, c1, c2, c3);
                        const float wf3 = res_lut2((byte >> 6) & 3u, c0, c1, c2, c3);
                        const uint32_t off4 = step * 32u + static_cast<uint32_t>(lane);
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < ntok_s) {
                                const float4 xv = __ldg(reinterpret_cast<const float4*>(xp[t]) + off4);
                                float p = fmul(wf0, xv.x);
                                p = ffma(wf1, xv.y, p);
                                p = ffma(wf2, xv.z, p);
                                p = ffma(wf3, xv.w, p);
                                acc[t] = ffma(d, p, acc[t]);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        float v = acc[t];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
                        if (lane == 0 && t < ntok_s) {
                            const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                            dst[e_idx * rows_ff + row] = fadd(dst[e_idx * rows_ff + row], v);
                        }
                    }
                    base_e += 4;
                }
                __syncwarp();
            }
            return;
        }
    }

    for (int base_e = 0; base_e < cnt; base_e += 4) {
        const int ntok_s = min(4, cnt - base_e);
        int toks[4] = {0, 0, 0, 0};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < ntok_s) toks[t] = ent_tok[s0 + base_e + t];
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t oct = static_cast<uint32_t>(lane); oct < octs_per_row; oct += 32u) {
            const float d = h2f(__ldg(row_scales + (oct >> 3)));
            float w8[8];
            decode_res_8weights<RES_TIER>(row_codes, oct, C, w8);
            const uint32_t col0 = oct * 8u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < ntok_s) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(toks[t]) * cols + col0);
                    const float4 a = __ldg(x4);
                    const float4 b = __ldg(x4 + 1);
                    float p = fmul(w8[0], a.x);
                    p = ffma(w8[1], a.y, p);
                    p = ffma(w8[2], a.z, p);
                    p = ffma(w8[3], a.w, p);
                    p = ffma(w8[4], b.x, p);
                    p = ffma(w8[5], b.y, p);
                    p = ffma(w8[6], b.z, p);
                    p = ffma(w8[7], b.w, p);
                    acc[t] = ffma(d, p, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v = acc[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
            if (lane == 0 && t < ntok_s) {
                const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                dst[e_idx * rows_ff + row] = fadd(dst[e_idx * rows_ff + row], v);
            }
        }
    }
}

// Kernel 3: Fused SiLU(H_gate) * H_up -> optional plain H_act + pure-FP32 warp-shuffle Hadamard-128 -> xb_grp
// 4 warps/CTA = 4 cb/CTA, loops over all cnt entries (32x fewer CTAs at d_ff=512, ZERO FP64 double, ZERO smem!)
__device__ __forceinline__ void mih_item_silu(int g, const float* __restrict__ h_gate, const float* __restrict__ h_up,
                          float* __restrict__ h_act, bool save_plain,
                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          uint16_t* __restrict__ xb_grp, float* __restrict__ isig_grp,
                          int d_ff, int nbc_stride, int max_slices) {
    if (g >= *n_groups) return;
    const int s0 = grp_start[g];
    const int cnt = grp_start[g + 1] - s0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nbc = d_ff / kBlk;
    const int cb = blockIdx.x * 4 + warp;
    if (cb >= nbc) return;

    const int ns = (cnt + 3) >> 2;
    for (int slice = 0; slice < ns; ++slice) {
        const int base_e = slice * 4;
        const size_t slice_idx = static_cast<size_t>(g) * max_slices + slice;
        uint16_t* xb_s = xb_grp + slice_idx * static_cast<size_t>(nbc_stride) * 8u * kBlk;
        float* isig_s = isig_grp + slice_idx * 4u * static_cast<size_t>(nbc_stride);

        for (int lt = 0; lt < 4; ++lt) {
            const bool live = (base_e + lt) < cnt;
            uint2 h2 = make_uint2(0u, 0u), l2 = make_uint2(0u, 0u);
            float isig = 0.0f;
            if (live) {
                const size_t e_idx = static_cast<size_t>(s0 + base_e + lt);
                const size_t off = e_idx * d_ff + static_cast<size_t>(cb) * kBlk;
                const float4 gv = __ldg(reinterpret_cast<const float4*>(h_gate + off) + lane);
                const float4 uv = __ldg(reinterpret_cast<const float4*>(h_up + off) + lane);
                float v[4] = {silu_mul(gv.x, uv.x), silu_mul(gv.y, uv.y), silu_mul(gv.z, uv.z), silu_mul(gv.w, uv.w)};
                if (save_plain) {
                    reinterpret_cast<float4*>(h_act + off)[lane] = make_float4(v[0], v[1], v[2], v[3]);
                }
                uint16_t hi[4], lo[4];
                warp_wht128_sign_f32(lane, v, hi, lo, isig);
                h2 = make_uint2(static_cast<uint32_t>(hi[0]) | (static_cast<uint32_t>(hi[1]) << 16),
                                static_cast<uint32_t>(hi[2]) | (static_cast<uint32_t>(hi[3]) << 16));
                l2 = make_uint2(static_cast<uint32_t>(lo[0]) | (static_cast<uint32_t>(lo[1]) << 16),
                                static_cast<uint32_t>(lo[2]) | (static_cast<uint32_t>(lo[3]) << 16));
            }
            *reinterpret_cast<uint2*>(xb_s + xbf_index(cb, 2 * lt, 4 * lane)) = h2;
            *reinterpret_cast<uint2*>(xb_s + xbf_index(cb, 2 * lt + 1, 4 * lane)) = l2;
            if (lane == 0) isig_s[static_cast<size_t>(lt) * nbc + cb] = isig;
        }
    }
}

__global__ void __launch_bounds__(128, 8)
mih_grp_silu_rot_h_kernel(const float* __restrict__ h_gate, const float* __restrict__ h_up,
                          float* __restrict__ h_act, bool save_plain,
                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          uint16_t* __restrict__ xb_grp, float* __restrict__ isig_grp,
                          int d_ff, int nbc_stride, int max_slices) {
    mih_item_silu(int(blockIdx.y), h_gate, h_up, h_act, save_plain, grp_start, n_groups,
            xb_grp, isig_grp, d_ff, nbc_stride, max_slices);
}

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
__global__ void __launch_bounds__(128, 8)
mih1_compact_silu(int capacity, int tokens, const float* __restrict__ h_gate, const float* __restrict__ h_up,
                          float* __restrict__ h_act, bool save_plain,
                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          uint16_t* __restrict__ xb_grp, float* __restrict__ isig_grp,
                          int d_ff, int nbc_stride, int max_slices) {
    const int count = compact::active(*n_groups, capacity);
    const int stride = int(gridDim.y);
    for (int group = int(blockIdx.y); group < count; group += stride) {
        if (compact::span(grp_start[group], grp_start[group+1], capacity, tokens)) {
            mih_item_silu(group, h_gate, h_up, h_act, save_plain, grp_start, n_groups,
            xb_grp, isig_grp, d_ff, nbc_stride, max_slices);
        }
    }
}
#endif

// Kernel 4a: Fast 2-tile pipelined Down TQT-c2 fgemv2 TC for d_ff == 512 (ngroups == 1, 32 rows/CTA, grid.z=1 -> 4x fewer CTAs!)
template <int KV>
__global__ void __launch_bounds__(32 * kGroup, 8)
mih_grp_fgemv2_down_2tile_kernel(const MihLayerDispatch disp,
                                 const unsigned long long* __restrict__ grp_ptr,
                                 const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                 const int32_t* __restrict__ ent_dst,
                                 const uint16_t* __restrict__ xb_grp, const float* __restrict__ isig_grp,
                                 float* __restrict__ out_f32,
                                 int nbc_stride, int max_slices, uint32_t hm, uint32_t hx) {
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    constexpr int nbc = kGroup;  // d_ff == 512 => nbc == 4 == kGroup
    const int tile0 = static_cast<int>(blockIdx.x) * 2;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const size_t tile_bytes = static_cast<size_t>(kTileRows) * nbc * (8 * KV);
    const size_t tile_scales = static_cast<size_t>(kTileRows) * nbc;
    const uint8_t* tbase0 = exp_base + disp.base_codes_off[2] + static_cast<size_t>(tile0) * tile_bytes;
    const uint16_t* sbase0 = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[2]) +
                             static_cast<size_t>(tile0) * tile_scales;

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(S::P)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);

    const uint4* gsrc[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        gsrc[s] = reinterpret_cast<const uint4*>(tbase0 + static_cast<size_t>(r) * nbc * (8 * KV)) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const uint2* ssrc = reinterpret_cast<const uint2*>(sbase0 + static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc);
    constexpr size_t tile_u4_stride = static_cast<size_t>(kTileRows) * nbc * (8 * KV) / 16u;
    constexpr size_t tile_u2_stride = static_cast<size_t>(kTileRows) * nbc / 4u;

    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch_tile = [&](int ti) {
        const size_t u4_off = static_cast<size_t>(ti) * tile_u4_stride;
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc[s] + u4_off);
        if (tid < kTileRows) pfs = __ldg(ssrc + static_cast<size_t>(ti) * tile_u2_stride);
    };

    const size_t slice_xb_stride = static_cast<size_t>(nbc_stride) * 8u * kBlk;
    const size_t slice_is_stride = 4u * static_cast<size_t>(nbc_stride);
    const int ns = (cnt + 3) >> 2;
    const int cb = warp;

    // Unified 2-tile pipelined loop (ZERO code duplication, ZERO register spills, overlaps tile 1 HBM load with tile 0 TC MMA!)
    fetch_tile(0);
#pragma unroll 1
    for (int ti = 0; ti < 2; ++ti) {
        if (ti) __syncthreads();
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (S::VEC_STS) *reinterpret_cast<uint4*>(d) = pf[s];
                else { d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w; }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
        __syncthreads();
        if (ti == 0) fetch_tile(1);

        uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
        for (int i = 0; i < TL::NRAW; ++i) {
            raw0[i] = sp[i][0];
            raw1[i] = sp[i][8 * S::P];
        }
        tc_align<KV>(raw0, off0, w0);
        tc_align<KV>(raw1, off0, w1);
        const float s0_w = h2f(ssc[g][warp]), s1_w = h2f(ssc[g + 8][warp]);

#pragma unroll 1
        for (int slice = 0; slice < ns; ++slice) {
            const size_t sidx = static_cast<size_t>(g_idx) * max_slices + slice;
            const uint16_t* xb = xb_grp + sidx * slice_xb_stride;
            const float* isig = isig_grp + sidx * slice_is_stride;
            uint32_t bf[16];
            const uint4* xb4 = reinterpret_cast<const uint4*>(xb) + static_cast<size_t>(cb) * 4 * 32 + lane;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 q = __ldg(xb4 + k * 32);
                bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
            }
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
            }
            const float is = __ldg(isig + static_cast<size_t>(t) * nbc + cb);
            if (slice) __syncthreads();
            red[warp][lane][0] = fmul(fmul(s0_w, is), fadd(d[0], d[1]));
            red[warp][lane][1] = fmul(fmul(s1_w, is), fadd(d[2], d[3]));
            __syncthreads();
            const int base_e = slice * 4;
            const int ntok_s = min(4, cnt - base_e);
            if (warp == 0 && t < ntok_s) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const int r0 = (tile0 + ti) * kTileRows + g;
                const int dst_row = ent_dst[s0 + base_e + t];
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0] = y0;
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0 + 8] = y1;
            }
        }
    }
}

// Kernel 4a-4tile: 4-Tile Pipelined Down TQT-c2 fgemv2 TC for d_ff == 512 (64 rows/CTA -> 2x fewer CTAs than 2-tile,
// 4x fewer xb_grp/isig_grp reads when cnt <= 4, 4-stage pipelined weight prefetch; 0-ulp bit-exact!)
template <int KV, bool Reuse778=false, bool Mask6=false>
__device__ __forceinline__ void mih_item_down(int g_idx, const MihLayerDispatch disp,
                                 const unsigned long long* __restrict__ grp_ptr,
                                 const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                 const int32_t* __restrict__ ent_dst,
                                 const uint16_t* __restrict__ xb_grp, const float* __restrict__ isig_grp,
                                 float* __restrict__ out_f32,
                                 int nbc_stride, int max_slices, uint32_t hm, uint32_t hx) {
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    constexpr bool use_stripe = KV == 5 || KV == 6;
#else
    constexpr bool use_stripe = false;
#endif
    __shared__ volatile uint32_t stripe[use_stripe ? 16 : 1][128];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    constexpr int nbc = kGroup;
    const int tile0 = static_cast<int>(blockIdx.x) * 4;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const size_t tile_bytes = static_cast<size_t>(kTileRows) * nbc * (8 * KV);
    const size_t tile_scales = static_cast<size_t>(kTileRows) * nbc;
    const uint8_t* tbase0 = exp_base + disp.base_codes_off[2] + static_cast<size_t>(tile0) * tile_bytes;
    const uint16_t* sbase0 = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[2]) +
                             static_cast<size_t>(tile0) * tile_scales;

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(S::P)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);

    const uint4* gsrc[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        gsrc[s] = reinterpret_cast<const uint4*>(tbase0 + static_cast<size_t>(r) * nbc * (8 * KV)) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const uint2* ssrc = reinterpret_cast<const uint2*>(sbase0 + static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc);
    constexpr size_t tile_u4_stride = static_cast<size_t>(kTileRows) * nbc * (8 * KV) / 16u;
    constexpr size_t tile_u2_stride = static_cast<size_t>(kTileRows) * nbc / 4u;

    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch_tile = [&](int ti) {
        const size_t u4_off = static_cast<size_t>(ti) * tile_u4_stride;
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc[s] + u4_off);
        if (tid < kTileRows) pfs = __ldg(ssrc + static_cast<size_t>(ti) * tile_u2_stride);
    };

    const size_t slice_xb_stride = static_cast<size_t>(nbc_stride) * 8u * kBlk;
    const size_t slice_is_stride = 4u * static_cast<size_t>(nbc_stride);
    const int ns = (cnt + 3) >> 2;
    const int cb = warp;

    constexpr bool defer = KV == 5 || KV == 6;
    if constexpr (!defer) fetch_tile(0);
    if ((!defer || Reuse778) && ns == 1) {
        // Fast path (~90% of B=1 experts): load bf[16] & is ONCE and reuse across all 4 tiles!
        const size_t sidx = static_cast<size_t>(g_idx) * max_slices;
        const uint16_t* xb = xb_grp + sidx * slice_xb_stride;
        const float* isig = isig_grp + sidx * slice_is_stride;
        uint32_t bf[16];
        const uint4* xb4 = reinterpret_cast<const uint4*>(xb) + static_cast<size_t>(cb) * 4 * 32 + lane;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
        static_assert(!Mask6 || (KV==6 && Reuse778),"HW_INVARIANT: four KV6 fragments");
        constexpr bool skip = Reuse778 && (KV == 4 || (KV == 6 && Mask6));
        const uint4 q = (!skip || (lane >> 3) < cnt)
            ? __ldg(xb4 + k * 32) : make_uint4(0u,0u,0u,0u);
            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
        }
        const float is = __ldg(isig + static_cast<size_t>(t) * nbc + cb);
        const int dst_row = (t < cnt) ? ent_dst[s0 + t] : 0;

#pragma unroll 1
        for (int ti = 0; ti < 4; ++ti) {
            if (ti) __syncthreads();
            if constexpr (defer) fetch_tile(ti); // keep late weight fetch for the wider codecs
#pragma unroll
            for (int s = 0; s < S::PF; ++s) {
                if (tid + 128 * s < S::U4) {
                    uint32_t* d = sdst[s];
                    if constexpr (S::VEC_STS) *reinterpret_cast<uint4*>(d) = pf[s];
                    else { d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w; }
                }
            }
            if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
            __syncthreads();
            if (!defer && ti + 1 < 4) fetch_tile(ti + 1);

            uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
            for (int i = 0; i < TL::NRAW; ++i) {
                raw0[i] = sp[i][0];
                raw1[i] = sp[i][8 * S::P];
            }
            tc_align<KV>(raw0, off0, w0);
            tc_align<KV>(raw1, off0, w1);
            const float s0_w = h2f(ssc[g][warp]), s1_w = h2f(ssc[g + 8][warp]);

            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
            }
            red[warp][lane][0] = fmul(fmul(s0_w, is), fadd(d[0], d[1]));
            red[warp][lane][1] = fmul(fmul(s1_w, is), fadd(d[2], d[3]));
            __syncthreads();
            if (warp == 0 && t < cnt) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const int r0 = (tile0 + ti) * kTileRows + g;
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0] = y0;
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0 + 8] = y1;
            }
        }
        return;
    }

#pragma unroll 1
    for (int ti = 0; ti < 4; ++ti) {
        if (ti) __syncthreads();
        if constexpr (defer) fetch_tile(ti);
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (S::VEC_STS) *reinterpret_cast<uint4*>(d) = pf[s];
                else { d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w; }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
        __syncthreads();
        if (!defer && ti + 1 < 4) fetch_tile(ti + 1);

        uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
        for (int i = 0; i < TL::NRAW; ++i) {
            raw0[i] = sp[i][0];
            raw1[i] = sp[i][8 * S::P];
        }
        tc_align<KV>(raw0, off0, w0);
        tc_align<KV>(raw1, off0, w1);
        const float s0_w = h2f(ssc[g][warp]), s1_w = h2f(ssc[g + 8][warp]);

#pragma unroll 1
        for (int slice = 0; slice < ns; ++slice) {
            const size_t sidx = static_cast<size_t>(g_idx) * max_slices + slice;
            const uint16_t* xb = xb_grp + sidx * slice_xb_stride;
            const float* isig = isig_grp + sidx * slice_is_stride;
            uint32_t regs[16];
                auto store_b = [&](int i, uint32_t v) {
                    if constexpr (use_stripe) stripe[i][tid] = v;
                    else regs[i] = v;
                };
                auto read_b = [&](int i) -> uint32_t {
                    if constexpr (use_stripe) return stripe[i][tid];
                    else return regs[i];
                };
            const uint4* xb4 = reinterpret_cast<const uint4*>(xb) + static_cast<size_t>(cb) * 4 * 32 + lane;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint4 q = __ldg(xb4 + k * 32);
                store_b(4 * k, q.x); store_b(4 * k + 1, q.y); store_b(4 * k + 2, q.z); store_b(4 * k + 3, q.w);
            }
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
                const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
                const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
                const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
                mma_16816(d, a0, a1, a2, a3, read_b(2 * kk), read_b(2 * kk + 1));
            }
            const float is = __ldg(isig + static_cast<size_t>(t) * nbc + cb);
            if (slice) __syncthreads();
            red[warp][lane][0] = fmul(fmul(s0_w, is), fadd(d[0], d[1]));
            red[warp][lane][1] = fmul(fmul(s1_w, is), fadd(d[2], d[3]));
            __syncthreads();
            const int base_e = slice * 4;
            const int ntok_s = min(4, cnt - base_e);
            if (warp == 0 && t < ntok_s) {
                float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
                for (int w = 1; w < kGroup; ++w) { y0 = fadd(y0, red[w][lane][0]); y1 = fadd(y1, red[w][lane][1]); }
                const int r0 = (tile0 + ti) * kTileRows + g;
                const int dst_row = ent_dst[s0 + base_e + t];
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0] = y0;
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0 + 8] = y1;
            }
        }
    }
}

template <int KV>
__global__ void __launch_bounds__(32 * kGroup, 8)
mih_grp_fgemv2_down_4tile_kernel(const MihLayerDispatch disp,
                                 const unsigned long long* __restrict__ grp_ptr,
                                 const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                 const int32_t* __restrict__ ent_dst,
                                 const uint16_t* __restrict__ xb_grp, const float* __restrict__ isig_grp,
                                 float* __restrict__ out_f32,
                                 int nbc_stride, int max_slices, uint32_t hm, uint32_t hx) {
    mih_item_down<KV>(int(blockIdx.y), disp, grp_ptr, grp_start, n_groups, ent_dst,
            xb_grp, isig_grp, out_f32, nbc_stride, max_slices, hm, hx);
}
template <int KV>
__global__ void __launch_bounds__(32 * kGroup, 4)
downReuse778(const MihLayerDispatch disp,
                                 const unsigned long long* __restrict__ grp_ptr,
                                 const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                 const int32_t* __restrict__ ent_dst,
                                 const uint16_t* __restrict__ xb_grp, const float* __restrict__ isig_grp,
                                 float* __restrict__ out_f32,
                                 int nbc_stride, int max_slices, uint32_t hm, uint32_t hx) {
    mih_item_down<KV,true>(int(blockIdx.y), disp, grp_ptr, grp_start, n_groups, ent_dst,
            xb_grp, isig_grp, out_f32, nbc_stride, max_slices, hm, hx);
}

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
__global__ void __launch_bounds__(128,4)
down6Mask812(const MihLayerDispatch disp,
                                 const unsigned long long* __restrict__ grp_ptr,
                                 const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                 const int32_t* __restrict__ ent_dst,
                                 const uint16_t* __restrict__ xb_grp, const float* __restrict__ isig_grp,
                                 float* __restrict__ out_f32,
                                 int nbc_stride, int max_slices, uint32_t hm, uint32_t hx) {
    mih_item_down<6,true,true>(int(blockIdx.y), disp, grp_ptr, grp_start, n_groups, ent_dst,
            xb_grp, isig_grp, out_f32, nbc_stride, max_slices, hm, hx);
}
#endif
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
template <int KV>
__global__ void __launch_bounds__(128, 8)
mih1_compact_down(int capacity, int tokens, const MihLayerDispatch disp,
                                 const unsigned long long* __restrict__ grp_ptr,
                                 const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                 const int32_t* __restrict__ ent_dst,
                                 const uint16_t* __restrict__ xb_grp, const float* __restrict__ isig_grp,
                                 float* __restrict__ out_f32,
                                 int nbc_stride, int max_slices, uint32_t hm, uint32_t hx) {
    const int count = compact::active(*n_groups, capacity);
    const int stride = int(gridDim.y);
    for (int group = int(blockIdx.y); group < count; group += stride) {
        if (compact::span(grp_start[group], grp_start[group+1], capacity, tokens)) {
            mih_item_down<KV>(group, disp, grp_ptr, grp_start, n_groups, ent_dst,
            xb_grp, isig_grp, out_f32, nbc_stride, max_slices, hm, hx);
        }
        // Shared tile storage may still have readers in another warp.
        if (group + stride < count) __syncthreads();
    }
}
#endif

// Kernel 4: General Grouped Down TQT-c2 fgemv2 TC (for d_ff > 512) -> writes out[ent_dst[e], 0..d_model)
template <int KV>
__global__ void __launch_bounds__(32 * kGroup, 8)
mih_grp_fgemv2_down_kernel(const MihLayerDispatch disp,
                           const unsigned long long* __restrict__ grp_ptr,
                           const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                           const int32_t* __restrict__ ent_dst,
                           const uint16_t* __restrict__ xb_grp, const float* __restrict__ isig_grp,
                           float* __restrict__ out_f32,
                           int nbc_stride, int max_slices, uint32_t hm, uint32_t hx) {
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    const int slice = blockIdx.z;
    const int base_e = slice * 4;
    if (base_e >= cnt) return;
    const int ntok_s = min(4, cnt - base_e);

    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int nbc = disp.d_ff / kBlk, ngroups = nbc / kGroup;
    const uint8_t* exp_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g_idx]));
    const uint8_t* tbase = exp_base + disp.base_codes_off[2] + static_cast<size_t>(blockIdx.x) * kTileRows * nbc * (8 * KV);
    const uint16_t* sbase = reinterpret_cast<const uint16_t*>(exp_base + disp.base_scales_off[2]) +
                            static_cast<size_t>(blockIdx.x) * kTileRows * nbc;

    const size_t slice_idx = static_cast<size_t>(g_idx) * max_slices + slice;
    const uint16_t* xb = xb_grp + slice_idx * static_cast<size_t>(nbc_stride) * 8u * kBlk;
    const float* isig = isig_grp + slice_idx * 4u * static_cast<size_t>(nbc_stride);

    const uint32_t off0 = TL::off0(t);
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"(static_cast<uint32_t>(g)), "r"(static_cast<uint32_t>(S::P)));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);

    const uint4* gsrc[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        gsrc[s] = reinterpret_cast<const uint4*>(tbase + static_cast<size_t>(r) * nbc * (8 * KV)) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const uint2* ssrc = reinterpret_cast<const uint2*>(sbase + static_cast<size_t>(tid < kTileRows ? tid : 0) * nbc);
    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch = [&](int j) {
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc[s] + static_cast<size_t>(j) * (2 * KV));
        if (tid < kTileRows) pfs = __ldg(ssrc + j);
    };

    fetch(0);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int j = 0; j < ngroups; ++j) {
        if (j) __syncthreads();
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (S::VEC_STS) {
                    *reinterpret_cast<uint4*>(d) = pf[s];
                } else {
                    d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w;
                }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
        __syncthreads();
        if (j + 1 < ngroups) fetch(j + 1);
        const int cb = kGroup * j + warp;
        uint32_t bf[16];
        const uint4* xb4 = reinterpret_cast<const uint4*>(xb) + static_cast<size_t>(cb) * 4 * 32 + lane;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 q = __ldg(xb4 + k * 32);
            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
        }
        uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
        for (int i = 0; i < TL::NRAW; ++i) {
            raw0[i] = sp[i][0];
            raw1[i] = sp[i][8 * S::P];
        }
        tc_align<KV>(raw0, off0, w0);
        tc_align<KV>(raw1, off0, w1);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
            const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
            const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
            const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
            mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
        }
        const float is = __ldg(isig + static_cast<size_t>(t) * nbc + cb);
        const float s0_w = h2f(ssc[g][warp]), s1_w = h2f(ssc[g + 8][warp]);
        acc0 = ffma(fmul(s0_w, is), fadd(d[0], d[1]), acc0);
        acc1 = ffma(fmul(s1_w, is), fadd(d[2], d[3]), acc1);
    }
    red[warp][lane][0] = acc0;
    red[warp][lane][1] = acc1;
    __syncthreads();
    if (warp == 0 && t < ntok_s) {
        float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
        for (int w = 1; w < kGroup; ++w) {
            y0 = fadd(y0, red[w][lane][0]);
            y1 = fadd(y1, red[w][lane][1]);
        }
        const int r0 = blockIdx.x * kTileRows + g;
        const int dst_row = ent_dst[s0 + base_e + t];
        out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0] = y0;
        out_f32[static_cast<size_t>(dst_row) * disp.d_model + r0 + 8] = y1;
    }
}

// Kernel 4b-fast: Half-warp (16 lanes/row, 8 rows/CTA -> 2x fewer CTAs!) smem-staged coalesced uint2 weights + coalesced float4 h_act!
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(128, 8)
#endif
mih_grp_res2_down512_add_kernel(const MihLayerDispatch disp, Centroids8 C,
                                const unsigned long long* __restrict__ grp_ptr,
                                const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                const int32_t* __restrict__ ent_dst,
                                const float* __restrict__ h_act, float* __restrict__ out_f32) {
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    __shared__ __align__(16) uint32_t s_codes[8][32];  // 1 KB: 128 B per row
    __shared__ float s_sc[8][8];                       // 256 B: 8 scales per row

    const int hw = threadIdx.x >> 4;     // 0..7 half-warps per CTA = 8 rows/CTA!
    const int sl = threadIdx.x & 15;     // 0..15 lanes per row
    const int row = blockIdx.x * 8 + hw;
    if (row >= disp.d_model) return;

    const uintptr_t exp_addr = static_cast<uintptr_t>(grp_ptr[g_idx]);
    const uint64_t exp_id = mih_resolve_exp_id(disp, exp_addr);
    const uint8_t* res_exp = (disp.res_expert_ptrs != nullptr)
        ? disp.res_expert_ptrs[exp_id]
        : (disp.res_layer_dev + exp_id * disp.res_expert_bytes);

    // 100% coalesced 128 B cache-line load per row into smem (read ONCE for all cnt tokens!)
    const uint8_t* row_codes = res_exp + disp.res_codes_off[2] + static_cast<size_t>(row) * 128u;
    const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(res_exp + disp.res_scales_off[2]) +
                                 static_cast<size_t>(row) * 8u;
    reinterpret_cast<uint2*>(s_codes[hw])[sl] = __ldg(reinterpret_cast<const uint2*>(row_codes) + sl);
    if (sl < 8) s_sc[hw][sl] = h2f(__ldg(row_scales + sl));
    __syncwarp();

    const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(s_codes[hw]);
    const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];

    for (int base_e = 0; base_e < cnt; ) {
        const int rem = cnt - base_e;
        if (rem > 4) {
            const int ntok_s = min(8, rem);
            const float* xp[8] = {};
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < ntok_s) xp[t] = h_act + static_cast<size_t>(s0 + base_e + t) * 512u;
            }
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint8_t byte = sc_bytes[step * 16u + static_cast<uint32_t>(sl)];
                const float d = s_sc[hw][step];
                const float wf0 = res_lut2(byte & 3u, c0, c1, c2, c3);
                const float wf1 = res_lut2((byte >> 2) & 3u, c0, c1, c2, c3);
                const float wf2 = res_lut2((byte >> 4) & 3u, c0, c1, c2, c3);
                const float wf3 = res_lut2((byte >> 6) & 3u, c0, c1, c2, c3);
                const uint32_t off4 = step * 16u + static_cast<uint32_t>(sl);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < ntok_s) {
                        const float4 xv = __ldg(reinterpret_cast<const float4*>(xp[t]) + off4);
                        float p = fmul(wf0, xv.x);
                        p = ffma(wf1, xv.y, p);
                        p = ffma(wf2, xv.z, p);
                        p = ffma(wf3, xv.w, p);
                        acc[t] = ffma(d, p, acc[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float v = acc[t];
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off, 16));
                if (sl == 0 && t < ntok_s) {
                    const int dst_row = ent_dst[s0 + base_e + t];
                    out_f32[static_cast<size_t>(dst_row) * disp.d_model + row] =
                        fadd(out_f32[static_cast<size_t>(dst_row) * disp.d_model + row], v);
                }
            }
            base_e += 8;
            continue;
        }
        const int ntok_s = min(4, rem);
        const float* xp[4] = {nullptr, nullptr, nullptr, nullptr};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < ntok_s) xp[t] = h_act + static_cast<size_t>(s0 + base_e + t) * 512u;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint8_t byte = sc_bytes[step * 16u + static_cast<uint32_t>(sl)];
            const float d = s_sc[hw][step];
            const float wf0 = res_lut2(byte & 3u, c0, c1, c2, c3);
            const float wf1 = res_lut2((byte >> 2) & 3u, c0, c1, c2, c3);
            const float wf2 = res_lut2((byte >> 4) & 3u, c0, c1, c2, c3);
            const float wf3 = res_lut2((byte >> 6) & 3u, c0, c1, c2, c3);
            const uint32_t off4 = step * 16u + static_cast<uint32_t>(sl);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < ntok_s) {
                    // 100% coalesced 256 B/half-warp float4 load of h_act!
                    const float4 xv = __ldg(reinterpret_cast<const float4*>(xp[t]) + off4);
                    float p = fmul(wf0, xv.x);
                    p = ffma(wf1, xv.y, p);
                    p = ffma(wf2, xv.z, p);
                    p = ffma(wf3, xv.w, p);
                    acc[t] = ffma(d, p, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v = acc[t];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off, 16));
            if (sl == 0 && t < ntok_s) {
                const int dst_row = ent_dst[s0 + base_e + t];
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + row] =
                    fadd(out_f32[static_cast<size_t>(dst_row) * disp.d_model + row], v);
            }
        }
        base_e += 4;
    }
}

// Kernel 4b: Optional grouped Residual Down FP32 add (single-pass grid.z=1: reads each expert ONCE for all cnt tokens)
template <int RES_TIER>
__global__ void __launch_bounds__(128)
mih_grp_res_down_add_kernel(const MihLayerDispatch disp, Centroids8 C,
                            const unsigned long long* __restrict__ grp_ptr,
                            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                            const int32_t* __restrict__ ent_dst,
                            const float* __restrict__ h_act, float* __restrict__ out_f32) {
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= disp.d_model) return;

    const uintptr_t exp_addr = static_cast<uintptr_t>(grp_ptr[g_idx]);
    const uint64_t exp_id = mih_resolve_exp_id(disp, exp_addr);
    const uint8_t* res_exp = (disp.res_expert_ptrs != nullptr)
        ? disp.res_expert_ptrs[exp_id]
        : (disp.res_layer_dev + exp_id * disp.res_expert_bytes);

    const int cols = disp.d_ff;
    const uint32_t n_groups_row = static_cast<uint32_t>(cols / kResGroup);
    const uint32_t octs_per_row = static_cast<uint32_t>(cols / 8);
    constexpr size_t kBytesPerOct = (RES_TIER == 1) ? 1u : ((RES_TIER == 2) ? 2u : 3u);
    const uint8_t* row_codes = res_exp + disp.res_codes_off[2] + static_cast<size_t>(row) * octs_per_row * kBytesPerOct;
    const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(res_exp + disp.res_scales_off[2]) +
                                 static_cast<size_t>(row) * n_groups_row;

    if constexpr (RES_TIER == 2) {
        if (cols == 512) {
            // Stage 128 B row_codes + 8 scales ONCE per warp via coalesced uint4 -> exact oct-loop order (0 ULP diff!)
            __shared__ __align__(16) uint32_t s_codes[4][32];
            __shared__ float s_sc[4][8];
            const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];
            if (lane < 8) {
                reinterpret_cast<uint4*>(s_codes[warp])[lane] =
                    __ldg(reinterpret_cast<const uint4*>(row_codes) + static_cast<uint32_t>(lane));
                s_sc[warp][lane] = h2f(__ldg(row_scales + static_cast<uint32_t>(lane)));
            }
            __syncwarp();
            const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(s_codes[warp]);
            for (int base_e = 0; base_e < cnt; base_e += 4) {
                const int ntok_s = min(4, cnt - base_e);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (uint32_t oct = static_cast<uint32_t>(lane); oct < 64u; oct += 32u) {
                    const float d = s_sc[warp][oct >> 3];
                    const uint16_t hw = sc_u16[oct];
                    float w8[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) w8[j] = res_lut2((hw >> (2 * j)) & 3u, c0, c1, c2, c3);
                    const uint32_t col0 = oct * 8u;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < ntok_s) {
                            const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                            const float4* x4 = reinterpret_cast<const float4*>(h_act + e_idx * 512u + col0);
                            const float4 a = __ldg(x4);
                            const float4 b = __ldg(x4 + 1);
                            float p = fmul(w8[0], a.x);
                            p = ffma(w8[1], a.y, p);
                            p = ffma(w8[2], a.z, p);
                            p = ffma(w8[3], a.w, p);
                            p = ffma(w8[4], b.x, p);
                            p = ffma(w8[5], b.y, p);
                            p = ffma(w8[6], b.z, p);
                            p = ffma(w8[7], b.w, p);
                            acc[t] = ffma(d, p, acc[t]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float v = acc[t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
                    if (lane == 0 && t < ntok_s) {
                        const int dst_row = ent_dst[s0 + base_e + t];
                        out_f32[static_cast<size_t>(dst_row) * disp.d_model + row] =
                            fadd(out_f32[static_cast<size_t>(dst_row) * disp.d_model + row], v);
                    }
                }
            }
            return;
        }
    }

    for (int base_e = 0; base_e < cnt; base_e += 4) {
        const int ntok_s = min(4, cnt - base_e);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t oct = static_cast<uint32_t>(lane); oct < octs_per_row; oct += 32u) {
            const float d = h2f(__ldg(row_scales + (oct >> 3)));
            float w8[8];
            decode_res_8weights<RES_TIER>(row_codes, oct, C, w8);
            const uint32_t col0 = oct * 8u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < ntok_s) {
                    const size_t e_idx = static_cast<size_t>(s0 + base_e + t);
                    const float4* x4 = reinterpret_cast<const float4*>(h_act + e_idx * cols + col0);
                    const float4 a = __ldg(x4);
                    const float4 b = __ldg(x4 + 1);
                    float p = fmul(w8[0], a.x);
                    p = ffma(w8[1], a.y, p);
                    p = ffma(w8[2], a.z, p);
                    p = ffma(w8[3], a.w, p);
                    p = ffma(w8[4], b.x, p);
                    p = ffma(w8[5], b.y, p);
                    p = ffma(w8[6], b.z, p);
                    p = ffma(w8[7], b.w, p);
                    acc[t] = ffma(d, p, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float v = acc[t];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
            if (lane == 0 && t < ntok_s) {
                const int dst_row = ent_dst[s0 + base_e + t];
                out_f32[static_cast<size_t>(dst_row) * disp.d_model + row] =
                    fadd(out_f32[static_cast<size_t>(dst_row) * disp.d_model + row], v);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// 5. Exact C2 Viterbi GPU Encoder (`mih_encode_tqt_c2_cuda`) + C57 Lloyd-Max GPU Encoder
// ------------------------------------------------------------------------------------------
template <int KV, int NF, int NH, bool BP>
__device__ __forceinline__ void run_viterbi_pass(int lane, int warp, int ns, int pb, float (*cost)[kPadN],
                                                 const float* tgt, uint32_t* bp, const uint32_t* zero, float& best) {
    WinCache<KV, NF, NH> wc;
    wc.init(ns);
    int arg = 0;
#pragma unroll 1
    for (int p = 0; p < kSteps; ++p) {
        const float2 t = reinterpret_cast<const float2*>(tgt)[p];
        wc.fence(*reinterpret_cast<const volatile uint32_t*>(zero));
        acs<KV, NF, NH, BP>(cost[p & 1] + pad(pb), wc, t.x, t.y, best, arg);
        cost[(p & 1) ^ 1][pad(ns)] = best;
        if constexpr (BP) {
            uint32_t mine = 0u;
#pragma unroll
            for (int j = 0; j < KV; ++j) {
                const uint32_t b = __ballot_sync(kFull, (arg >> j) & 1);
                if (lane == j) mine = b;
            }
            if (lane < KV) bp[(p * KV + lane) * 32 + warp] = mine;
        }
        __syncthreads();
    }
}

template <int KV>
__global__ void __launch_bounds__(kEncThreads, 1)
mih_tqt_c2_encode_kernel(const float* __restrict__ W, int64_t blk0, double code_rms, int n_cand,
                         uint8_t* __restrict__ codes, uint16_t* __restrict__ scales, double* __restrict__ sse_out) {
#if defined(__CUDA_ARCH__)
    constexpr int AC = arch_class(__CUDA_ARCH__);
#else
    constexpr int AC = 0;
#endif
    constexpr int NF = cfg_nf(KV, 0, AC), NH = cfg_nh(KV, 0, AC);
    extern __shared__ uint32_t bp[];
    __shared__ float cost[2][kPadN];
    __shared__ __align__(16) float s_w[kBlk];
    __shared__ __align__(16) float s_t[kBlk];
    __shared__ double s_r[kBlk];
    __shared__ double s_q[kBlk];
    __shared__ float s_plain[kBlk];
    __shared__ float red_v[32];
    __shared__ int red_i[32];
    __shared__ uint32_t s_B[2 * KV], s_Bbest[2 * KV];
    __shared__ double s_base, s_best_sse;
    __shared__ uint16_t s_sh, s_best_sh;
    __shared__ int s_start;
    __shared__ uint32_t s_zero;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = EncMap<KV>::state_of(tid), pb = EncMap<KV>::prev_base(tid);
    const int nc = n_cand < 1 ? 1 : (n_cand > 5 ? 5 : n_cand);
    const float inf = finf();
    const int64_t blk = blk0 + static_cast<int64_t>(blockIdx.x);

    if (tid == 0) s_zero = 0u;
    if (tid < kBlk) {
        const float x = W[blk * kBlk + tid];
        s_w[tid] = x;
        s_r[tid] = sign_neg(tid) ? -static_cast<double>(x) : static_cast<double>(x);
    }
    __syncthreads();
#pragma unroll 1
    for (int len = 1; len < kBlk; len <<= 1) {
        if (tid < kBlk / 2) {
            const int k = (tid / len) * 2 * len + (tid % len);
            const double a = s_r[k], b = s_r[k + len];
            s_r[k] = d_add(a, b);
            s_r[k + len] = d_sub(a, b);
        }
        __syncthreads();
    }
    if (tid < kBlk) s_r[tid] = d_div(s_r[tid], d_sqrt(128.0));
    __syncthreads();
    if (tid < kBlk) s_q[tid] = d_mul(s_r[tid], s_r[tid]);
    if (tid < 2 * KV) s_Bbest[tid] = 0u;
    __syncthreads();
    if (tid == 0) {
        double ss = 0.0;
        for (int i = 0; i < kBlk; ++i) ss = d_add(ss, s_q[i]);
        s_base = d_div(d_sqrt(d_div(ss, static_cast<double>(kBlk))), code_rms);
        s_best_sse = static_cast<double>(inf);
        s_best_sh = 0u;
    }
    __syncthreads();

#pragma unroll 1
    for (int ci = 0; ci < nc; ++ci) {
        if (tid == 0) s_sh = scale_candidate(s_base, ci);
        if (tid < 2 * KV) s_B[tid] = 0u;
        __syncthreads();
        if (tid < kBlk) s_t[tid] = d2f(d_div(s_r[tid], h2d(s_sh)));
        cost[0][pad(ns)] = 0.0f;
        __syncthreads();
        float best;
        run_viterbi_pass<KV, NF, NH, false>(lane, warp, ns, pb, cost, s_t, bp, &s_zero, best);

        float v = best;
        int i = ns;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float v2 = __shfl_xor_sync(kFull, v, off);
            const int i2 = __shfl_xor_sync(kFull, i, off);
            if (amin_better(v2, i2, v, i)) { v = v2; i = i2; }
        }
        if (lane == 0) { red_v[warp] = v; red_i[warp] = i; }
        __syncthreads();
        if (warp == 0) {
            v = red_v[lane];
            i = red_i[lane];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float v2 = __shfl_xor_sync(kFull, v, off);
                const int i2 = __shfl_xor_sync(kFull, i, off);
                if (amin_better(v2, i2, v, i)) { v = v2; i = i2; }
            }
            if (lane == 0) s_start = i;
        }
        __syncthreads();
        const int start = s_start;
        cost[0][pad(ns)] = (ns == start) ? 0.0f : inf;
        __syncthreads();
        run_viterbi_pass<KV, NF, NH, true>(lane, warp, ns, pb, cost, s_t, bp, &s_zero, best);
        if (tid == 0) traceback<KV>(bp, start, s_B);
        __syncthreads();

        if (warp == 0) {
            float vv[4];
            lane_values_c2<KV>(lane_bits<KV>(s_B, lane), h2f(s_sh), vv);
            inlane(vv);
#pragma unroll
            for (int m = 0; m < 5; ++m) {
                const float sg = stage_sign(lane, m);
#pragma unroll
                for (int j = 0; j < 4; ++j) vv[j] = xstage(vv[j], __shfl_xor_sync(kFull, vv[j], 1 << m), sg);
            }
            float cs[4];
            finish_consts(lane, cs);
#pragma unroll
            for (int j = 0; j < 4; ++j) vv[j] = fmul(vv[j], cs[j]);
#pragma unroll
            for (int j = 0; j < 4; ++j) s_plain[4 * lane + j] = vv[j];
        }
        __syncthreads();
        if (tid < kBlk) {
            const double d = d_sub(static_cast<double>(s_plain[tid]), static_cast<double>(s_w[tid]));
            s_q[tid] = d_mul(d, d);
        }
        __syncthreads();
        if (tid == 0) {
            double se = 0.0;
            for (int k = 0; k < kBlk; ++k) se = d_add(se, s_q[k]);
            if (se < s_best_sse) {
                s_best_sse = se;
                s_best_sh = s_sh;
                for (int k = 0; k < 2 * KV; ++k) s_Bbest[k] = s_B[k];
            }
        }
        __syncthreads();
    }
    if (tid < 8 * KV) codes[blk * (8 * KV) + tid] = static_cast<uint8_t>(s_Bbest[tid >> 2] >> (8 * (tid & 3)));
    if (tid == 0) {
        scales[blk] = clamp_scale_f16(s_best_sh);
        if (sse_out) sse_out[blk] = s_best_sse;
    }
}

template <int KV>
double code_rms_cached() {
    static const double r = code_rms_c2<KV>();
    return r;
}

template <int KV>
int launch_tqt_encode(int n_cand, const float* d_w, int64_t n_blocks, uint8_t* d_codes, uint16_t* d_scales,
                      double* d_sse, cudaStream_t st) {
    auto* k = mih_tqt_c2_encode_kernel<KV>;
    const size_t smem = static_cast<size_t>(kSteps) * KV * 32u * sizeof(uint32_t);
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess)
        return 2;
    const int64_t chunk = 65536;
    for (int64_t b0 = 0; b0 < n_blocks; b0 += chunk) {
        const int64_t g = (n_blocks - b0) < chunk ? (n_blocks - b0) : chunk;
        k<<<static_cast<unsigned>(g), kEncThreads, smem, st>>>(d_w, b0, code_rms_cached<KV>(), n_cand, d_codes, d_scales, d_sse);
        if (cudaGetLastError() != cudaSuccess) return 2;
    }
    return 0;
}

// Exact C57 GPU Lloyd-Max / RES1 residual encoder: 1 thread per 64-weight group (128 groups/CTA)
template <int RES_TIER>
__global__ void __launch_bounds__(128)
mih_encode_res_lm_kernel(const float* __restrict__ R, int64_t n_groups, Centroids8 C,
                         uint8_t* __restrict__ out_codes, uint16_t* __restrict__ out_scales,
                         double* __restrict__ sse_out) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;

    const float* gp = R + g * kResGroup;
    float vals[kResGroup];
#pragma unroll 4
    for (int i = 0; i < kResGroup; ++i) vals[i] = gp[i];

    if constexpr (RES_TIER == 1) {
        float abs_sum = 0.0f;
        for (int i = 0; i < kResGroup; ++i) abs_sum += fabsf(vals[i]);
        float d = abs_sum * (1.0f / 64.0f);
        if (!(d > 0.0f) || !isfinite(d)) d = 0.0f;
        if (d > 65504.0f) d = 65504.0f;
        const uint16_t d16 = clamp_scale_f16(f2h_rne(d));
        out_scales[g] = d16;
        const float dq = h2f(d16);
        double sse = 0.0;
        uint8_t* dst = out_codes + g * 8;
        for (int oct = 0; oct < 8; ++oct) {
            uint8_t byte = 0u;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float rv = vals[oct * 8 + b];
                const uint8_t bit = (rv >= 0.0f) ? 1u : 0u;
                byte |= (bit << b);
                const double diff = static_cast<double>(rv) - static_cast<double>((bit ? 1.0f : -1.0f) * dq);
                sse += diff * diff;
            }
            dst[oct] = byte;
        }
        if (sse_out) sse_out[g] = sse;
    } else {
        constexpr int kLevels = (RES_TIER == 2) ? 4 : 8;
        constexpr int kDefaultQ = kLevels / 2;
        float th[kLevels - 1];
#pragma unroll
        for (int k = 0; k < kLevels - 1; ++k) th[k] = 0.5f * (C.c[k] + C.c[k + 1]);

        float ms = 0.0f;
        for (int i = 0; i < kResGroup; ++i) ms += vals[i] * vals[i];
        ms *= (1.0f / 64.0f);
        const bool nz = (ms > 0.0f) && isfinite(ms);
        float d = nz ? sqrtf(ms) : 1.0f;

        auto bucketize = [&](float x) -> int {
            int q = 0;
#pragma unroll
            for (int k = 0; k < kLevels - 1; ++k) q += (x > th[k]) ? 1 : 0;
            return q;
        };

        // 2 exact C57 LS refits
        for (int it = 0; it < 2; ++it) {
            float gv = 0.0f, vv = 0.0f;
            const float inv_d = 1.0f / d;
            for (int i = 0; i < kResGroup; ++i) {
                const float cv = C.c[bucketize(vals[i] * inv_d)];
                gv += vals[i] * cv;
                vv += cv * cv;
            }
            const float d_new = (vv > 0.0f) ? (gv / vv) : 0.0f;
            if (nz && d_new > 0.0f && isfinite(d_new)) d = d_new;
        }

        float d_clamped = nz ? d : 0.0f;
        if (d_clamped > 65504.0f) d_clamped = 65504.0f;
        const uint16_t d16 = clamp_scale_f16(f2h_rne(d_clamped));
        out_scales[g] = d16;
        const float dq = h2f(d16);
        const bool pos = (dq > 0.0f);
        const float inv_dq = pos ? (1.0f / dq) : 1.0f;

        uint8_t qbuf[kResGroup];
        double sse = 0.0;
        for (int i = 0; i < kResGroup; ++i) {
            const int q = pos ? bucketize(vals[i] * inv_dq) : kDefaultQ;
            qbuf[i] = static_cast<uint8_t>(q);
            const double diff = static_cast<double>(vals[i]) - static_cast<double>(C.c[q] * dq);
            sse += diff * diff;
        }
        if (sse_out) sse_out[g] = sse;

        if constexpr (RES_TIER == 2) {
            uint8_t* dst = out_codes + g * 16;
            for (int k = 0; k < 16; ++k) {
                dst[k] = static_cast<uint8_t>(qbuf[4 * k] | (qbuf[4 * k + 1] << 2) |
                                              (qbuf[4 * k + 2] << 4) | (qbuf[4 * k + 3] << 6));
            }
        } else {
            uint8_t* dst = out_codes + g * 24;
            for (int oct = 0; oct < 8; ++oct) {
                uint32_t w24 = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j) w24 |= (static_cast<uint32_t>(qbuf[oct * 8 + j]) << (3 * j));
                dst[oct * 3 + 0] = static_cast<uint8_t>(w24 & 0xFFu);
                dst[oct * 3 + 1] = static_cast<uint8_t>((w24 >> 8) & 0xFFu);
                dst[oct * 3 + 2] = static_cast<uint8_t>((w24 >> 16) & 0xFFu);
            }
        }
    }
}

__global__ void mih_sub_f32_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] - b[i];
}

// ==========================================================================================
// MIH2 (1.729 bpw 5-Trit/Byte): Zero-LUT (u*171u)>>9 ALU Kernels + Online Repack
//   - Direct Hadamard-128 rotated Gaussian Lloyd-Max ternary (thr=0.6120*rms, LS scale <= 0x7BFF)
//   - Exact 679,936 B/exp for Qwen4-35B-A3B (d_model=2048, d_ff=512) -> -1.484 GiB VRAM saved!
// ==========================================================================================

template <int K, int B>
__device__ __forceinline__ void mih5_row_dot_b(
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ x_base,
    const int32_t* __restrict__ tok_idx,  // nullptr => contiguous [0..B-1], else x_base[tok_idx[b] * K]
    int bt, int row, int lane, float (&acc)[B]) {
    constexpr int n_blk      = K / 128;
    constexpr int n_full160  = K / 160;
    constexpr int tail_col0  = n_full160 * 160;
    constexpr int tail_wts   = K - tail_col0;
    constexpr int tail_bytes = (tail_wts + 4) / 5;
    constexpr int row_bytes  = n_full160 * 32 + tail_bytes;

    const uint8_t*  c_row = codes  + static_cast<size_t>(row) * row_bytes;
    const uint16_t* s_row = scales + static_cast<size_t>(row) * n_blk;
    const uint32_t s_lane = (lane < n_blk) ? static_cast<uint32_t>(__ldg(s_row + lane)) : 0u;

    const float* xb[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        const int ti = (b < bt) ? (tok_idx ? tok_idx[b] : b) : (tok_idx ? tok_idx[0] : 0);
        xb[b] = x_base + static_cast<size_t>(ti) * K;
    }

    #pragma unroll
    for (int tile = 0; tile < n_full160; ++tile) {
        const uint32_t u  = static_cast<uint32_t>(__ldg(c_row + tile * 32 + lane));
        const uint32_t q1 = (u  * 171u) >> 9; const float t0 = static_cast<float>(static_cast<int>(u  - 3u * q1) - 1);
        const uint32_t q2 = (q1 * 171u) >> 9; const float t1 = static_cast<float>(static_cast<int>(q1 - 3u * q2) - 1);
        const uint32_t q3 = (q2 * 171u) >> 9; const float t2 = static_cast<float>(static_cast<int>(q2 - 3u * q3) - 1);
        const uint32_t q4 = (q3 * 171u) >> 9; const float t3 = static_cast<float>(static_cast<int>(q3 - 3u * q4) - 1);
        const float t4 = static_cast<float>(static_cast<int>(q4) - 1);
        const float tv[5] = {t0, t1, t2, t3, t4};
        const int base = tile * 160;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int col = base + k * 32 + lane;
            const uint32_t sc_u = __shfl_sync(kFull, s_lane, col >> 7);
            const float w = tv[k] * h2f(sc_u);
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                if (b < bt) acc[b] = fmaf(w, __ldg(xb[b] + col), acc[b]);
            }
        }
    }
    const float sc_tail = h2f(__shfl_sync(kFull, s_lane, n_blk - 1));
    if (lane < tail_bytes) {
        const uint32_t u  = static_cast<uint32_t>(__ldg(c_row + n_full160 * 32 + lane));
        const uint32_t q1 = (u  * 171u) >> 9; const float t0 = static_cast<float>(static_cast<int>(u  - 3u * q1) - 1);
        const uint32_t q2 = (q1 * 171u) >> 9; const float t1 = static_cast<float>(static_cast<int>(q1 - 3u * q2) - 1);
        const uint32_t q3 = (q2 * 171u) >> 9; const float t2 = static_cast<float>(static_cast<int>(q2 - 3u * q3) - 1);
        const uint32_t q4 = (q3 * 171u) >> 9; const float t3 = static_cast<float>(static_cast<int>(q3 - 3u * q4) - 1);
        const float t4 = static_cast<float>(static_cast<int>(q4) - 1);
        const float tv[5] = {t0, t1, t2, t3, t4};
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c_in = lane * 5 + k;
            if (c_in < tail_wts) {
                const int col = tail_col0 + c_in;
                const float w = tv[k] * sc_tail;
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    if (b < bt) acc[b] = fmaf(w, __ldg(xb[b] + col), acc[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (b < bt) acc[b] += __shfl_xor_sync(kFull, acc[b], off);
        }
    }
}

/// Forward Hadamard-128 activation rotation: x_rot = (H_128 / sqrt(128)) * (S1 * x_plain)
/// Grid: (cols / 128, n_rows), Block: 32 (1 warp per 128-elem block!)
__global__ void mih5_rotate_rows_h128_kernel(const float* __restrict__ x_in, float* __restrict__ x_out, int cols) {
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(cols) + static_cast<size_t>(blk) * 128u + static_cast<size_t>(lane) * 4u;
    const float4 in4 = *reinterpret_cast<const float4*>(x_in + base);
    float cs[4];
    finish_consts(lane, cs);
    float v[4] = {fmul(in4.x, cs[0]), fmul(in4.y, cs[1]), fmul(in4.z, cs[2]), fmul(in4.w, cs[3])};
    inlane(v);
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float sg = stage_sign(lane, m);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = xstage(v[j], __shfl_xor_sync(kFull, v[j], 1 << m), sg);
    }
    *reinterpret_cast<float4*>(x_out + base) = make_float4(v[0], v[1], v[2], v[3]);
}

/// Forward Hadamard-128 rotation for grouped intermediate h_act[0..total_ent-1, d_ff] -> h_rot
/// Grid: (d_ff / 128, cap_groups), Block: 32
__global__ void mih5_rotate_h_grp_h128_kernel(const int32_t* __restrict__ grp_start,
                                              const int32_t* __restrict__ n_groups,
                                              const float* __restrict__ h_in,
                                              float* __restrict__ h_out,
                                              int d_ff) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;
    const int blk = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    float cs[4];
    finish_consts(lane, cs);
    for (int e = e0; e < e1; ++e) {
        const size_t base = static_cast<size_t>(e) * static_cast<size_t>(d_ff) + static_cast<size_t>(blk) * 128u + static_cast<size_t>(lane) * 4u;
        const float4 in4 = *reinterpret_cast<const float4*>(h_in + base);
        float v[4] = {fmul(in4.x, cs[0]), fmul(in4.y, cs[1]), fmul(in4.z, cs[2]), fmul(in4.w, cs[3])};
        inlane(v);
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            const float sg = stage_sign(lane, m);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = xstage(v[j], __shfl_xor_sync(kFull, v[j], 1 << m), sg);
        }
        *reinterpret_cast<float4*>(h_out + base) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

/// Grouped Fused 5-Trit/Byte Gate + Up + SwiGLU (reads each 5-trit weight byte ONCE per <=8 tokens routed to expert g!)
/// Grid: (d_ff / 4, cap_groups), Block: 128 (4 warps = 4 rows)
template <int K>
__global__ void __launch_bounds__(128)
mih5_grp_gu_swiglu_kernel(MihLayerDispatch disp,
                          const unsigned long long* __restrict__ grp_ptr,
                          const int32_t* __restrict__ grp_start,
                          const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_tok,
                          const float* __restrict__ x_rot,
                          float* __restrict__ h_act) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= disp.d_ff) return;

    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const uint8_t* eb = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g]));
    const uint8_t* gc  = eb + disp.base_codes_off[0];
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[0]);
    const uint8_t* uc  = eb + disp.base_codes_off[1];
    const uint16_t* us = reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[1]);

#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
    for (int base_e = e0; base_e < e1; base_e += 4) {
        const int bt = min(4, e1 - base_e);
#else
    for (int base_e = e0; base_e < e1; base_e += 8) {
        const int bt = (e1 - base_e < 8) ? (e1 - base_e) : 8;
#endif
        if (bt == 1) {
            float ag[1] = {0.0f}, au[1] = {0.0f};
            mih5_row_dot_b<K, 1>(gc, gs, x_rot, ent_tok + base_e, 1, row, lane, ag);
            mih5_row_dot_b<K, 1>(uc, us, x_rot, ent_tok + base_e, 1, row, lane, au);
            if (lane == 0) h_act[static_cast<size_t>(base_e) * disp.d_ff + row] = silu_mul(ag[0], au[0]);
        } else if (bt <= 4) {
            float ag[4] = {}, au[4] = {};
            mih5_row_dot_b<K, 4>(gc, gs, x_rot, ent_tok + base_e, bt, row, lane, ag);
            mih5_row_dot_b<K, 4>(uc, us, x_rot, ent_tok + base_e, bt, row, lane, au);
            if (lane == 0) {
                for (int b = 0; b < bt; ++b)
                    h_act[static_cast<size_t>(base_e + b) * disp.d_ff + row] = silu_mul(ag[b], au[b]);
            }
#if !(defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES)
        } else {
            float ag[8] = {}, au[8] = {};
            mih5_row_dot_b<K, 8>(gc, gs, x_rot, ent_tok + base_e, bt, row, lane, ag);
            mih5_row_dot_b<K, 8>(uc, us, x_rot, ent_tok + base_e, bt, row, lane, au);
            if (lane == 0) {
                for (int b = 0; b < bt; ++b)
                    h_act[static_cast<size_t>(base_e + b) * disp.d_ff + row] = silu_mul(ag[b], au[b]);
            }
#endif
        }
    }
}

/// Grouped 5-Trit/Byte Down projection -> out_f32[ent_dst[e] * d_model + row]
/// Grid: (d_model / 4, cap_groups), Block: 128 (4 warps = 4 rows)
template <int K>
__global__ void __launch_bounds__(128)
mih5_grp_down_kernel(MihLayerDispatch disp,
                     const unsigned long long* __restrict__ grp_ptr,
                     const int32_t* __restrict__ grp_start,
                     const int32_t* __restrict__ n_groups,
                     const int32_t* __restrict__ ent_dst,
                     const float* __restrict__ h_rot,
                     float* __restrict__ out_f32) {
    const int g = static_cast<int>(blockIdx.y);
    if (g >= *n_groups) return;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= disp.d_model) return;

    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const uint8_t* eb = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[g]));
    const uint8_t* dc  = eb + disp.base_codes_off[2];
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[2]);

    for (int base_e = e0; base_e < e1; base_e += 8) {
        const int bt = (e1 - base_e < 8) ? (e1 - base_e) : 8;
        const float* h_ptr = h_rot + static_cast<size_t>(base_e) * K;
        if (bt == 1) {
            float ad[1] = {0.0f};
            mih5_row_dot_b<K, 1>(dc, ds, h_ptr, nullptr, 1, row, lane, ad);
            if (lane == 0) out_f32[static_cast<size_t>(ent_dst[base_e]) * disp.d_model + row] = ad[0];
        } else if (bt <= 4) {
            float ad[4] = {};
            mih5_row_dot_b<K, 4>(dc, ds, h_ptr, nullptr, bt, row, lane, ad);
            if (lane == 0) {
                for (int b = 0; b < bt; ++b)
                    out_f32[static_cast<size_t>(ent_dst[base_e + b]) * disp.d_model + row] = ad[b];
            }
        } else {
            float ad[8] = {};
            mih5_row_dot_b<K, 8>(dc, ds, h_ptr, nullptr, bt, row, lane, ad);
            if (lane == 0) {
                for (int b = 0; b < bt; ++b)
                    out_f32[static_cast<size_t>(ent_dst[base_e + b]) * disp.d_model + row] = ad[b];
            }
        }
    }
}

/// Online GPU Load-Time Repacker: MIH1 Base TQT-c2 (Hadamard-128 rotated) -> MIH2 5-Trit/Byte (optimal Gaussian Lloyd-Max ternary)
/// Grid: (rows, n_experts), Block: 128 (4 warps cooperatively process 1 row of `cols` weights in Hadamard-128 space!)
template <int KV>
__global__ void mih5_repack_role_kernel(const uint8_t* __restrict__ src_layer,
                                        uint8_t* __restrict__ dst_layer,
                                        uint64_t src_exp_bytes, uint64_t src_c_off, uint64_t src_s_off,
                                        uint64_t dst_exp_bytes, uint64_t dst_c_off, uint64_t dst_s_off,
                                        int rows, int cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int exp = static_cast<int>(blockIdx.y);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr uint32_t WPB = Rate<KV>::words_per_block;
    const int n_blk = cols / 128;
    const int n_full160 = cols / 160;
    const int tail_col0 = n_full160 * 160;
    const int tail_wts = cols - tail_col0;
    const int tail_bytes = (tail_wts + 4) / 5;
    const int row_bytes = n_full160 * 32 + tail_bytes;

    const uint8_t* s_eb = src_layer + static_cast<uint64_t>(exp) * src_exp_bytes;
    const uint32_t* src_c = reinterpret_cast<const uint32_t*>(s_eb + src_c_off);
    const uint16_t* src_s = reinterpret_cast<const uint16_t*>(s_eb + src_s_off);

    uint8_t* d_eb = dst_layer + static_cast<uint64_t>(exp) * dst_exp_bytes;
    uint8_t* dst_c = d_eb + dst_c_off + static_cast<size_t>(row) * row_bytes;
    uint16_t* dst_s = reinterpret_cast<uint16_t*>(d_eb + dst_s_off) + static_cast<size_t>(row) * n_blk;

    __shared__ int8_t s_trits[2048];
    __shared__ uint32_t s_words[4][16];

    for (int blk = warp; blk < n_blk; blk += 4) {
        const uint32_t gblk = static_cast<uint32_t>(row * n_blk + blk);
        const uint32_t* bw = src_c + static_cast<size_t>(gblk) * WPB;
        if (static_cast<uint32_t>(lane) < WPB) s_words[warp][lane] = __ldg(bw + lane);
        __syncwarp();
        const float sc_in = h2f(__ldg(src_s + gblk));
        float v[4];
        lane_values_c2<KV>(lane_bits<KV>(s_words[warp], lane), sc_in, v);

        float sum2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum2 += __shfl_xor_sync(kFull, sum2, off);
        const float rms = sqrtf(sum2 * (1.0f / 128.0f) + 1e-24f);
        const float thr = 0.6120f * rms;

        float abs_sum = 0.0f;
        int cnt = 0;
        int8_t tr[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float av = fabsf(v[j]);
            if (av > thr) {
                tr[j] = (v[j] >= 0.0f) ? int8_t(1) : int8_t(-1);
                abs_sum += av;
                ++cnt;
            } else {
                tr[j] = 0;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            abs_sum += __shfl_xor_sync(kFull, abs_sum, off);
            cnt += __shfl_xor_sync(kFull, cnt, off);
        }
        if (lane == 0) {
            const float sc = (cnt > 0) ? (abs_sum / static_cast<float>(cnt)) : 0.0f;
            dst_s[blk] = clamp_scale_f16(f2h_rne(sc));
        }
        const int col0 = blk * 128 + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_trits[col0 + j] = tr[j];
    }
    __syncthreads();

    for (int tile = warp; tile < n_full160; tile += 4) {
        const int base = tile * 160;
        uint32_t code = 0u;
        uint32_t pow3 = 1u;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const uint32_t d = static_cast<uint32_t>(static_cast<int>(s_trits[base + k * 32 + lane]) + 1);
            code += d * pow3;
            pow3 *= 3u;
        }
        dst_c[tile * 32 + lane] = static_cast<uint8_t>(code);
    }
    if (warp == 0 && lane < tail_bytes) {
        uint32_t code = 0u;
        uint32_t pow3 = 1u;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c_in = lane * 5 + k;
            const int t = (c_in < tail_wts) ? static_cast<int>(s_trits[tail_col0 + c_in]) : 0;
            code += static_cast<uint32_t>(t + 1) * pow3;
            pow3 *= 3u;
        }
        dst_c[n_full160 * 32 + lane] = static_cast<uint8_t>(code);
    }
}

/// Prefill cuBLAS FP16 Decode Kernel for MIH2 5-Trit/Byte (unpacks 5-trit/byte + inverse Hadamard-128 -> FP16)
/// Grid: (rows, n_roles), Block: 128 (4 warps)
__global__ void mih5_decode_f16_kernel(const uint8_t* __restrict__ c0, const uint16_t* __restrict__ s0,
                                       const uint8_t* __restrict__ c1, const uint16_t* __restrict__ s1,
                                       int rows, int cols, int row_stride_out,
                                       uint16_t* __restrict__ out_f16) {
    const int row = static_cast<int>(blockIdx.x);
    const int role = static_cast<int>(blockIdx.y);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_blk = cols / 128;
    const int n_full160 = cols / 160;
    const int tail_col0 = n_full160 * 160;
    const int tail_wts = cols - tail_col0;
    const int tail_bytes = (tail_wts + 4) / 5;
    const int row_bytes = n_full160 * 32 + tail_bytes;

    const uint8_t* rc = (role == 0 ? c0 : c1) + static_cast<size_t>(row) * row_bytes;
    const uint16_t* rs = (role == 0 ? s0 : s1) + static_cast<size_t>(row) * n_blk;

    __shared__ float s_row[2048];

    for (int tile = warp; tile < n_full160; tile += 4) {
        const uint32_t u  = static_cast<uint32_t>(__ldg(rc + tile * 32 + lane));
        const uint32_t q1 = (u  * 171u) >> 9; const float t0 = static_cast<float>(static_cast<int>(u  - 3u * q1) - 1);
        const uint32_t q2 = (q1 * 171u) >> 9; const float t1 = static_cast<float>(static_cast<int>(q1 - 3u * q2) - 1);
        const uint32_t q3 = (q2 * 171u) >> 9; const float t2 = static_cast<float>(static_cast<int>(q2 - 3u * q3) - 1);
        const uint32_t q4 = (q3 * 171u) >> 9; const float t3 = static_cast<float>(static_cast<int>(q3 - 3u * q4) - 1);
        const float t4 = static_cast<float>(static_cast<int>(q4) - 1);
        const float tv[5] = {t0, t1, t2, t3, t4};
        const int base = tile * 160;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int col = base + k * 32 + lane;
            s_row[col] = tv[k] * h2f(__ldg(rs + (col >> 7)));
        }
    }
    if (warp == 0 && lane < tail_bytes) {
        const uint32_t u  = static_cast<uint32_t>(__ldg(rc + n_full160 * 32 + lane));
        const uint32_t q1 = (u  * 171u) >> 9; const float t0 = static_cast<float>(static_cast<int>(u  - 3u * q1) - 1);
        const uint32_t q2 = (q1 * 171u) >> 9; const float t1 = static_cast<float>(static_cast<int>(q1 - 3u * q2) - 1);
        const uint32_t q3 = (q2 * 171u) >> 9; const float t2 = static_cast<float>(static_cast<int>(q2 - 3u * q3) - 1);
        const uint32_t q4 = (q3 * 171u) >> 9; const float t3 = static_cast<float>(static_cast<int>(q3 - 3u * q4) - 1);
        const float t4 = static_cast<float>(static_cast<int>(q4) - 1);
        const float tv[5] = {t0, t1, t2, t3, t4};
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int c_in = lane * 5 + k;
            if (c_in < tail_wts) {
                const int col = tail_col0 + c_in;
                s_row[col] = tv[k] * h2f(__ldg(rs + (col >> 7)));
            }
        }
    }
    __syncthreads();

    float cs[4];
    finish_consts(lane, cs);
    const size_t out_row = static_cast<size_t>(row * row_stride_out + role);
    uint16_t* dst = out_f16 + out_row * static_cast<size_t>(cols);
    for (int blk = warp; blk < n_blk; blk += 4) {
        const int col0 = blk * 128 + lane * 4;
        float v[4] = {s_row[col0 + 0], s_row[col0 + 1], s_row[col0 + 2], s_row[col0 + 3]};
        inlane(v);
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            const float sg = stage_sign(lane, m);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = xstage(v[j], __shfl_xor_sync(kFull, v[j], 1 << m), sg);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = fmul(v[j], cs[j]);
        const uint32_t p0 = static_cast<uint32_t>(f2h_rne(v[0])) | (static_cast<uint32_t>(f2h_rne(v[1])) << 16);
        const uint32_t p1 = static_cast<uint32_t>(f2h_rne(v[2])) | (static_cast<uint32_t>(f2h_rne(v[3])) << 16);
        reinterpret_cast<uint2*>(dst)[col0 >> 2] = make_uint2(p0, p1);
    }
}

static int launch_mih5_expert_grouped(const MihLayerDispatch& disp,
                                      const unsigned long long* grp_ptr,
                                      const int32_t* grp_start,
                                      const int32_t* n_groups,
                                      const int32_t* ent_dst,
                                      const int32_t* ent_tok,
                                      int64_t grid_groups,
                                      int64_t n_tok,
                                      const float* x_f32,
                                      const GroupedScratchView& sv,
                                      float* out_f32,
                                      cudaStream_t st) {
    if (disp.d_model != 2048 || disp.d_ff != 512) return 1;
    float* x_rot = reinterpret_cast<float*>(sv.tok_xb);
    mih5_rotate_rows_h128_kernel<<<dim3(static_cast<unsigned>(disp.d_model / 128), static_cast<unsigned>(n_tok), 1u), 32, 0, st>>>(
        x_f32, x_rot, disp.d_model);
    mih5_grp_gu_swiglu_kernel<2048><<<dim3(static_cast<unsigned>(disp.d_ff / 4), static_cast<unsigned>(grid_groups), 1u), 128, 0, st>>>(
        disp, grp_ptr, grp_start, n_groups, ent_tok, x_rot, sv.h_act);
    mih5_rotate_h_grp_h128_kernel<<<dim3(static_cast<unsigned>(disp.d_ff / 128), static_cast<unsigned>(grid_groups), 1u), 32, 0, st>>>(
        grp_start, n_groups, sv.h_act, sv.h_gate, disp.d_ff);
    mih5_grp_down_kernel<512><<<dim3(static_cast<unsigned>(disp.d_model / 4), static_cast<unsigned>(grid_groups), 1u), 128, 0, st>>>(
        disp, grp_ptr, grp_start, n_groups, ent_dst, sv.h_gate, out_f32);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}  // namespace
bool downResources778() {
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    if (!resource778("DOWN4",reinterpret_cast<const void*>(downReuse778<4>),
        112,3904,4,128,0,false,false,nullptr)) return false;
    if (!resource778("DOWN5",reinterpret_cast<const void*>(downReuse778<5>),
        112,4480,4,128,0,false,false,nullptr)) return false;
    if (!resource778("DOWN6",reinterpret_cast<const void*>(downReuse778<6>),
        112,4992,4,128,0,false,false,nullptr)) return false;
    if (haro::w9::policy().down && !resource778("down6Mask812",reinterpret_cast<const void*>(down6Mask812),
        96,4992,4,128,0,false,false,nullptr)) return false;
    return true;
#else
    return false;
#endif
}

// ------------------------------------------------------------------------------------------
// Public API implementations
// ------------------------------------------------------------------------------------------

// =====================================================================================================================
// Part B (D2): v2 residual (RES2-LM) kernels for the grouped verify pass.
//
// The CUPTI trace put 65-76% of the grouped MoE pass in the two residual kernels (res_gu_add<2>,
// res2_down512_add), at 92-167 GB/s. They give each warp (GU) or half-warp (down) ONE row: one 16 B / 8 B code load,
// then a 16 / 8 step dot product per token that re-reads the token's FP32 activations for every row, so a warp keeps
// ~576 B in flight and the activation traffic outgrows the weight traffic 14x (GU) at cnt = 1.
// v2 keeps every output's arithmetic: the same lane owns the same 4 columns in each step, the same steps in the same
// order, the same fmul/ffma chain, the same xor butterfly and the same final fadd into the base result, so outputs
// are bit-identical. It changes the schedule:
//   * R rows per warp (GU) / per half-warp (down) share every activation load (R x less L1/L2 traffic);
//   * the codes and scales of all R rows are requested before any arithmetic (R x the bytes in flight per warp);
//   * a persistent grid walks only the real (expert, row-chunk) items: n_groups is read on the device, so the
//     cap_groups - n_groups empty experts of a wide verify cost nothing (62% of the grid at T=16).
// =====================================================================================================================
constexpr int kV2GuRows = 4;                               // rows per warp (GU)
constexpr int kV2GuWarps = 4;                              // warps per block
constexpr int kV2GuItemRows = kV2GuRows * kV2GuWarps;      // 16 rows per (expert, item)
constexpr int kV2DnRows = 4;                               // rows per half-warp (down)
constexpr int kV2DnItemRows = kV2DnRows * 8;               // 32 rows per (expert, item)

// v2c/v2d: 2-bit decode of one code byte (4 weights, LSB first) to the exact centroid floats.
//   DEC 0: the reference res_lut2 select chain.
//   DEC 1 (v2c): symmetric decode, taken only when the host has checked bit for bit that c0 == -c3 and c1 == -c2
//          with c2, c3 positive: q in {0, 3} -> |c3|, q in {1, 2} -> |c2| (bit0 xor bit1), sign set when bit1 == 0.
//   DEC 2 (v2d): a 16-entry pair table in shared memory, lut[n] = (c[n & 3], c[n >> 2]); 128 B, one entry per
//          bank pair, so a warp's lookups never conflict. Two LDS.64 per byte.
// Every mode yields the same 32-bit patterns as res_lut2, so the products and sums are unchanged.
template <int DEC>
__device__ __forceinline__ void v2_decode4(uint32_t byte, float c0, float c1, float c2, float c3,
                                           const float2* __restrict__ lut, float (&w)[4]) {
    if constexpr (DEC == 2) {
        const float2 lo = lut[byte & 15u];
        const float2 hi = lut[byte >> 4];
        w[0] = lo.x; w[1] = lo.y; w[2] = hi.x; w[3] = hi.y;
    } else if constexpr (DEC == 1) {
        const uint32_t y = byte ^ (byte >> 1);              // bit 2j: bit0 ^ bit1 of weight j (1 -> small magnitude)
        const uint32_t nb = ~byte;                          // bit 2j+1 set: weight j negative
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float mag = ((y >> (2 * j)) & 1u) ? c2 : c3;
            const uint32_t sgn = (nb << (30 - 2 * j)) & 0x80000000u;
            w[j] = __uint_as_float(__float_as_uint(mag) | sgn);
        }
    } else {
        w[0] = res_lut2(byte & 3u, c0, c1, c2, c3);
        w[1] = res_lut2((byte >> 2) & 3u, c0, c1, c2, c3);
        w[2] = res_lut2((byte >> 4) & 3u, c0, c1, c2, c3);
        w[3] = res_lut2((byte >> 6) & 3u, c0, c1, c2, c3);
    }
}

// Fill the pair table (DEC 2) once per block, before the persistent loop.
__device__ __forceinline__ void v2_fill_lut(float2* lut, float c0, float c1, float c2, float c3) {
    if (threadIdx.x < 16) {
        const uint32_t n = threadIdx.x;
        const uint32_t a = n & 3u, b = n >> 2;
        const float fa = a == 0u ? c0 : (a == 1u ? c1 : (a == 2u ? c2 : c3));
        const float fb = b == 0u ? c0 : (b == 1u ? c1 : (b == 2u ? c2 : c3));
        lut[n] = make_float2(fa, fb);
    }
    __syncthreads();
}

// D2 v3a: this item's share of the first n_pf routed experts' Down slabs (base codes + scales, residual codes +
// scales: 4,480 lines of 128 B an expert at d_model 2048 / d_ff 512 / KV 4) into L2 with evict_last priority. Issued
// right after the item's own Gate/Up codes are requested, so the lines arrive while Gate/Up computes and the Down
// kernels read them from L2. A hint only: no arithmetic changes (HARO_MIH_V3_DOWN_PF, see mih_v3_down_pf_groups).
__device__ __forceinline__ void v3_prefetch_down_slice(const MihLayerDispatch& disp,
                                                       const unsigned long long* __restrict__ grp_ptr,
                                                       int n_pf, int item, int n_items) {
    const uint32_t nbf = static_cast<uint32_t>(disp.d_ff / kBlk);
    const uint32_t l_bc = (static_cast<uint32_t>(disp.d_model) * nbf * static_cast<uint32_t>(8 * disp.kv)) >> 7;
    const uint32_t l_bs = (static_cast<uint32_t>(disp.d_model) * nbf * 2u) >> 7;
    const uint32_t l_rc = (static_cast<uint32_t>(disp.d_model) * static_cast<uint32_t>(disp.d_ff / 4)) >> 7;
    const uint32_t l_rs = (static_cast<uint32_t>(disp.d_model) * static_cast<uint32_t>(disp.d_ff / 64) * 2u) >> 7;
    const uint32_t per_exp = l_bc + l_bs + l_rc + l_rs;
    const uint32_t total = per_exp * static_cast<uint32_t>(n_pf);
    const uint32_t per_item = (total + static_cast<uint32_t>(n_items) - 1u) / static_cast<uint32_t>(n_items);
    const uint32_t l0 = static_cast<uint32_t>(item) * per_item;
    for (uint32_t k = threadIdx.x; k < per_item; k += blockDim.x) {
        const uint32_t li = l0 + k;
        if (li >= total) break;
        const uint32_t ge = li / per_exp;
        uint32_t w = li - ge * per_exp;
        const uintptr_t ea = static_cast<uintptr_t>(grp_ptr[ge]);
        const uint8_t* eb = reinterpret_cast<const uint8_t*>(ea);
        const uint8_t* p;
        if (w < l_bc) {
            p = eb + disp.base_codes_off[2] + (static_cast<size_t>(w) << 7);
        } else if ((w -= l_bc) < l_bs) {
            p = eb + disp.base_scales_off[2] + (static_cast<size_t>(w) << 7);
        } else {
            w -= l_bs;
            const uint64_t eid = mih_resolve_exp_id(disp, ea);
            const uint8_t* re = (disp.res_expert_ptrs != nullptr) ? disp.res_expert_ptrs[eid]
                                                                  : (disp.res_layer_dev + eid * disp.res_expert_bytes);
            p = (w < l_rc) ? re + disp.res_codes_off[2] + (static_cast<size_t>(w) << 7)
                           : re + disp.res_scales_off[2] + (static_cast<size_t>(w - l_rc) << 7);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p));   // sm_80+: keep the slab in L2 for Down
#else
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));               // older targets: no eviction hint
#endif
    }
}

// GU: d_model == 2048 (the reference's (cols & 2047) == 0 path with exactly one 2048-column chunk per row)
// D2 diagnostics (HARO_MIH_V3_ABL, bench only): ABL 1 skips the decode + FMA loop (loads, then a reduction of
// the code words), 2 replaces the code / scale loads by values made from the expert pointer (full compute), 4 does
// both (the pointer chain, the butterfly and the stores only); 1 / 2 / 4 write wrong values and serve timing only.
// ABL 3 (bit-exact) prefetches the group's first token's x into L1 right after the code loads.
template <bool ADD, int DEC, int PF = 0, int ABL = 0>
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(128, 8)
#endif
mih_grp_res2_gu_v2_kernel(const MihLayerDispatch disp, Centroids8 C,
                          const unsigned long long* __restrict__ grp_ptr,
                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_tok,
                          const float* __restrict__ x_f32, float* __restrict__ h_gate, float* __restrict__ h_up,
                          int pf_groups = 0) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_ff = disp.d_ff;
    const int items_per_exp = (2 * rows_ff) / kV2GuItemRows;
    const int n_items = *n_groups * items_per_exp;
    __shared__ __align__(16) uint32_t s_codes[kV2GuWarps][kV2GuRows][128];   // 8 KB: 512 B per row
    __shared__ float s_sc[kV2GuWarps][kV2GuRows][32];                         // 2 KB: 32 scales per row
    __shared__ __align__(16) float2 s_lut[16];                                // DEC 2 pair table (128 B)
    const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];
    if constexpr (DEC == 2) v2_fill_lut(s_lut, c0, c1, c2, c3);

    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int g_idx = item / items_per_exp;
        const int it = item - g_idx * items_per_exp;
        const int s0 = grp_start[g_idx];
        const int cnt = grp_start[g_idx + 1] - s0;
        if (cnt <= 0) continue;
        const int row_all0 = it * kV2GuItemRows + warp * kV2GuRows;          // 4 rows, never across the gate/up seam
        const int role = (row_all0 < rows_ff) ? 0 : 1;
        const int row0 = (role == 0) ? row_all0 : (row_all0 - rows_ff);
        const uintptr_t exp_addr = static_cast<uintptr_t>(grp_ptr[g_idx]);
        const uint64_t exp_id = mih_resolve_exp_id(disp, exp_addr);
        const uint8_t* res_exp = (disp.res_expert_ptrs != nullptr)
            ? disp.res_expert_ptrs[exp_id]
            : (disp.res_layer_dev + exp_id * disp.res_expert_bytes);
        const uint8_t* codes0 = res_exp + disp.res_codes_off[role] + static_cast<size_t>(row0) * 512u;
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(res_exp + disp.res_scales_off[role]) +
                              static_cast<size_t>(row0) * 32u;
        uint4 cw[kV2GuRows];
        uint16_t sw[kV2GuRows];
#pragma unroll
        for (int r = 0; r < kV2GuRows; ++r) {
            if constexpr (ABL == 2 || ABL == 4) {   // diagnostics: no code / scale traffic, the pointer chain kept
                const uint32_t a = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(codes0)) + static_cast<uint32_t>(r * 512 + lane);
                cw[r] = make_uint4(a, a * 3u, a * 5u, a * 7u);
                sw[r] = static_cast<uint16_t>(0x3c00u ^ (a & 1u));
            } else {
                cw[r] = __ldg(reinterpret_cast<const uint4*>(codes0 + static_cast<size_t>(r) * 512u) + lane);
                sw[r] = __ldg(sc0 + static_cast<size_t>(r) * 32u + lane);
            }
        }
        if constexpr (ABL == 3) {   // D2: the first token's x (8 KB, 64 lines) into L1 beside the code loads
            const char* xb = reinterpret_cast<const char*>(x_f32 + static_cast<size_t>(ent_tok[s0]) * 2048u);
            if (lane < 16) asm volatile("prefetch.global.L1 [%0];" :: "l"(xb + static_cast<size_t>(warp * 16 + lane) * 128u));
        }
        if constexpr (ABL == 1 || ABL == 4) {   // diagnostics: no decode / FMA loop
            float* dst = (role == 0) ? h_gate : h_up;
#pragma unroll
            for (int r = 0; r < kV2GuRows; ++r) {
                float v = __uint_as_float(((cw[r].x ^ cw[r].y ^ cw[r].z ^ cw[r].w ^ sw[r]) & 0x3fffffffu) | 0x3f800000u);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
                if (lane == 0) dst[static_cast<size_t>(s0) * rows_ff + static_cast<size_t>(row0 + r)] = v;
            }
            continue;
        }
        if constexpr (PF != 0) {   // D2 v3a: after this item's own loads are in flight
            const int n_pf = min(*n_groups, pf_groups);
            if (n_pf > 0) v3_prefetch_down_slice(disp, grp_ptr, n_pf, item, n_items);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < kV2GuRows; ++r) {
            reinterpret_cast<uint4*>(s_codes[warp][r])[lane] = cw[r];
            s_sc[warp][r][lane] = h2f(sw[r]);
        }
        __syncwarp();
        float* dst = (role == 0) ? h_gate : h_up;
        for (int base_e = 0; base_e < cnt; base_e += 4) {
            const int ntok = min(4, cnt - base_e);
            const float* xp[4];
#pragma unroll
            for (int t = 0; t < 4; ++t)
                xp[t] = x_f32 + static_cast<size_t>(ent_tok[s0 + base_e + min(t, ntok - 1)]) * 2048u;
            float acc[kV2GuRows][4];
#pragma unroll
            for (int r = 0; r < kV2GuRows; ++r)
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
            for (uint32_t step = 0u; step < 16u; ++step) {
                const uint32_t off4 = step * 32u + static_cast<uint32_t>(lane);
                float wf[kV2GuRows][4];
                float d[kV2GuRows];
#pragma unroll
                for (int r = 0; r < kV2GuRows; ++r) {
                    const uint8_t byte = reinterpret_cast<const uint8_t*>(s_codes[warp][r])[step * 32u + static_cast<uint32_t>(lane)];
                    d[r] = s_sc[warp][r][step * 2u + (static_cast<uint32_t>(lane) >> 4)];
                    v2_decode4<DEC>(byte, c0, c1, c2, c3, s_lut, wf[r]);
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < ntok) {
                        const float4 xv = __ldg(reinterpret_cast<const float4*>(xp[t]) + off4);
#pragma unroll
                        for (int r = 0; r < kV2GuRows; ++r) {
                            float p = fmul(wf[r][0], xv.x);
                            p = ffma(wf[r][1], xv.y, p);
                            p = ffma(wf[r][2], xv.z, p);
                            p = ffma(wf[r][3], xv.w, p);
                            acc[r][t] = ffma(d[r], p, acc[r][t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < kV2GuRows; ++r) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t >= ntok) break;   // ntok is warp-uniform (one item = one expert group); skip dead slots
                    float v = acc[r][t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off));
                    if (lane == 0) {
                        const size_t o = static_cast<size_t>(s0 + base_e + t) * rows_ff + static_cast<size_t>(row0 + r);
                        if constexpr (ADD) dst[o] = fadd(dst[o], v);
                        else dst[o] = v;   // v2b: SiLU adds it to the base result: fadd(base, v), the same single add
                    }
                }
            }
        }
    }
}

// D2 v3 (HARO_MIH_V3_TC=1, opt-in, NOT bit-exact): the residual Gate+Up on tensor cores. The ablations put the
// v2 kernel's time in its decode + FP32 FMA loop (0.47 of 2.35 ms a T=1 pass; skipping every code load saved 0.21), not
// in DRAM. Here each block owns one 16-row tile of the expert's 2 * d_ff Gate+Up rows; its 4 warps split the 2,048
// columns (8 scale blocks of 64 each) and add their partials in a fixed order (run-to-run deterministic). A warp reads
// its rows' codes and scales once, decodes each code nibble to an FP16 pair through a 16-entry table (the 4 centroids
// rounded to FP16), converts the activations to FP16 on the fly and runs m16n8k16 MMAs with FP32 accumulation, 4 per
// scale block; the scale is applied in FP32 (acc += d * block_sum). Inside a scale block the K order is permuted to the
// code layout, the same permutation on both operands: in slice s, lane quad t takes code byte 16m + 4t + s, so a lane's
// codes are one 32-bit word a row a block and its activations 16 consecutive floats. Tokens ride N = 8 (more: passes).
constexpr int kTcGuRows = 16;    // rows per block (one m16 tile)
// b9: one scale block's activations for a lane (16 floats), zeros for an absent token. The kernels below prefetch one
// scale block ahead and put a compiler barrier between blocks, so the 8 blocks' loads are never all hoisted at once:
// b8's kernel held all 32 float4 in registers, hit its 128-register cap (88-byte stack, spills) and fit 4 blocks an SM.
__device__ __forceinline__ void tc_load_x16(float4 (&xv)[4], const float* xr, uint32_t col0) {
#pragma unroll
    for (int q = 0; q < 4; ++q)
        xv[q] = (xr != nullptr) ? __ldg(reinterpret_cast<const float4*>(xr + col0) + q) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
constexpr int kTcGuWarps = 4;    // the K split: 8 scale blocks of 64 columns a warp at d_model 2048
__device__ __forceinline__ uint32_t tc_h2_bits(__half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof u);
    return u;
}
template <bool ADD, int MINB>   // MINB: minimum resident blocks an SM (HARO_MIH_V3_TC_MINB)
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(128, MINB)
#endif
mih_grp_res2_gu_tc_kernel(const MihLayerDispatch disp, Centroids8 C,
                          const unsigned long long* __restrict__ grp_ptr,
                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_tok,
                          const float* __restrict__ x_f32, float* __restrict__ h_gate, float* __restrict__ h_up) {
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;
    const int rows_ff = disp.d_ff;
    const int row_all0 = static_cast<int>(blockIdx.x) * kTcGuRows;    // never across the gate/up seam (d_ff % 16 == 0)
    const int role = (row_all0 < rows_ff) ? 0 : 1;
    const int row0 = (role == 0) ? row_all0 : (row_all0 - rows_ff);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;

    __shared__ uint32_t s_lut[16];                         // nibble -> (c[n & 3], c[n >> 2]) as an FP16 pair
    __shared__ float s_red[kTcGuWarps][kTcGuRows][8];      // the 4 warps' partials, added in warp order
    if (threadIdx.x < 16) {
        const uint32_t n = threadIdx.x, a = n & 3u, b = n >> 2;
        const float fa = a == 0u ? C.c[0] : (a == 1u ? C.c[1] : (a == 2u ? C.c[2] : C.c[3]));
        const float fb = b == 0u ? C.c[0] : (b == 1u ? C.c[1] : (b == 2u ? C.c[2] : C.c[3]));
        s_lut[n] = tc_h2_bits(__floats2half2_rn(fa, fb));
    }

    const uintptr_t exp_addr = static_cast<uintptr_t>(grp_ptr[g_idx]);
    const uint64_t exp_id = mih_resolve_exp_id(disp, exp_addr);
    const uint8_t* res_exp = (disp.res_expert_ptrs != nullptr)
        ? disp.res_expert_ptrs[exp_id]
        : (disp.res_layer_dev + exp_id * disp.res_expert_bytes);
    const uint8_t* codes_a = res_exp + disp.res_codes_off[role] + static_cast<size_t>(row0 + g) * 512u;   // row g
    const uint8_t* codes_b = codes_a + 8u * 512u;                                                          // row g + 8
    const uint16_t* sc_a = reinterpret_cast<const uint16_t*>(res_exp + disp.res_scales_off[role]) +
                           static_cast<size_t>(row0 + g) * 32u;
    const uint16_t* sc_b = sc_a + 8u * 32u;
    constexpr int kMB = 8;
    const int m0 = warp * kMB;
#if !(defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES)
    uint32_t cwa[kMB], cwb[kMB], sd[kMB];   // sd: row g's scale (low half) and row g + 8's (high half), FP16 bits
#pragma unroll
    for (int i = 0; i < kMB; ++i) {   // every code and scale of the warp's share in flight before any arithmetic
        const int m = m0 + i;
        cwa[i] = __ldg(reinterpret_cast<const uint32_t*>(codes_a + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
        cwb[i] = __ldg(reinterpret_cast<const uint32_t*>(codes_b + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
        sd[i] = static_cast<uint32_t>(__ldg(sc_a + m)) | (static_cast<uint32_t>(__ldg(sc_b + m)) << 16);
    }
#endif
    __syncthreads();   // s_lut
    float* dst = (role == 0) ? h_gate : h_up;
#pragma unroll 1
    for (int tg = 0; tg < cnt; tg += 8) {
        const int n_here = min(8, cnt - tg);
        const int tok = (g < n_here) ? ent_tok[s0 + tg + g] : -1;
        const float* xr = (tok >= 0) ? (x_f32 + static_cast<size_t>(tok) * 2048u + 16u * static_cast<uint32_t>(t)) : nullptr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
        // Keep the MMA sequence, materialize only the current 64-column fragment.
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + i;
            float4 xc[4];
            tc_load_x16(xc, xr, 64u * static_cast<uint32_t>(m));
            const uint32_t cwa = __ldg(reinterpret_cast<const uint32_t*>(codes_a + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
            const uint32_t cwb = __ldg(reinterpret_cast<const uint32_t*>(codes_b + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
            const uint32_t sd = static_cast<uint32_t>(__ldg(sc_a + m)) | (static_cast<uint32_t>(__ldg(sc_b + m)) << 16);
#else
        float4 xc[4], xn[4];
        tc_load_x16(xc, xr, 64u * static_cast<uint32_t>(m0));
#pragma unroll
        for (int i = 0; i < kMB; ++i) {
            if (i + 1 < kMB) tc_load_x16(xn, xr, 64u * static_cast<uint32_t>(m0 + i + 1));   // one block ahead
#endif
            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
                const uint32_t ba = (cwa >> (8 * s)) & 0xFFu;   // row g,     columns 4 * (16m + 4t + s) + 0..3
#else
                const uint32_t ba = (cwa[i] >> (8 * s)) & 0xFFu;   // row g,     columns 4 * (16m + 4t + s) + 0..3
#endif
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
                const uint32_t bb = (cwb >> (8 * s)) & 0xFFu;   // row g + 8, the same columns
#else
                const uint32_t bb = (cwb[i] >> (8 * s)) & 0xFFu;   // row g + 8, the same columns
#endif
                mma_16816(tmp, s_lut[ba & 15u], s_lut[bb & 15u], s_lut[ba >> 4], s_lut[bb >> 4],
                          tc_h2_bits(__floats2half2_rn(xc[s].x, xc[s].y)), tc_h2_bits(__floats2half2_rn(xc[s].z, xc[s].w)));
            }
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
            const float da = h2f(sd & 0xFFFFu), db = h2f(sd >> 16);
#else
            const float da = h2f(sd[i] & 0xFFFFu), db = h2f(sd[i] >> 16);
#endif
            acc[0] = ffma(da, tmp[0], acc[0]);   // C fragment: rows g / g + 8, tokens 2t / 2t + 1
            acc[1] = ffma(da, tmp[1], acc[1]);
            acc[2] = ffma(db, tmp[2], acc[2]);
            acc[3] = ffma(db, tmp[3], acc[3]);
#if !(defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES)
            if (i + 1 < kMB) {
#pragma unroll
                for (int q = 0; q < 4; ++q) xc[q] = xn[q];
            }
#endif
            asm volatile("" ::: "memory");   // no later block's loads above this point
        }
        s_red[warp][g][2 * t] = acc[0];
        s_red[warp][g][2 * t + 1] = acc[1];
        s_red[warp][g + 8][2 * t] = acc[2];
        s_red[warp][g + 8][2 * t + 1] = acc[3];
        __syncthreads();
        {
            const int r = threadIdx.x >> 3, n = threadIdx.x & 7;   // 128 threads = 16 rows x 8 tokens
            if (n < n_here) {
                const float v = fadd(fadd(fadd(s_red[0][r][n], s_red[1][r][n]), s_red[2][r][n]), s_red[3][r][n]);
                const size_t o = static_cast<size_t>(s0 + tg + n) * rows_ff + static_cast<size_t>(row0 + r);
                if constexpr (ADD) dst[o] = fadd(dst[o], v);
                else dst[o] = v;   // the overlap path: SiLU adds it to the base result
            }
        }
        __syncthreads();
    }
}

// D2 v3 (HARO_MIH_V3_TC=2, opt-in, NOT bit-exact): the residual Down on tensor cores, the Gate+Up kernel's layout
// with K = d_ff = 512: a warp owns a 16-row tile of the d_model output rows and all 8 scale blocks of its K (no cross-warp
// sum), 4 warps = 64 rows a block. The activations (SiLU(gate) * up) are saturated to the FP16 range before the
// conversion (+-65504), so an outlier above it is clipped, never inf. WRITE: out = v (the overlap path's out_r, added by
// the add kernel); else out = fadd(out, v), the in-place residual add.
constexpr int kTcDnWarps = 4;
__device__ __forceinline__ uint32_t tc_h2_sat(float a, float b) {
    return tc_h2_bits(__floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f)));
}
template <bool WRITE, int MINB>   // MINB: minimum resident blocks an SM (HARO_MIH_V3_TC_MINB)
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(128, MINB)
#endif
mih_grp_res2_down512_tc_kernel(const MihLayerDispatch disp, Centroids8 C,
                               const unsigned long long* __restrict__ grp_ptr,
                               const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                               const int32_t* __restrict__ ent_dst,
                               const float* __restrict__ h_act, float* __restrict__ out_f32) {
    const int g_idx = blockIdx.y;
    if (g_idx >= *n_groups) return;
    const int s0 = grp_start[g_idx];
    const int cnt = grp_start[g_idx + 1] - s0;
    if (cnt <= 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = (static_cast<int>(blockIdx.x) * kTcDnWarps + warp) * kTcGuRows;   // this warp's 16 output rows

    __shared__ uint32_t s_lut[16];   // nibble -> (c[n & 3], c[n >> 2]) as an FP16 pair
    if (threadIdx.x < 16) {
        const uint32_t n = threadIdx.x, a = n & 3u, b = n >> 2;
        const float fa = a == 0u ? C.c[0] : (a == 1u ? C.c[1] : (a == 2u ? C.c[2] : C.c[3]));
        const float fb = b == 0u ? C.c[0] : (b == 1u ? C.c[1] : (b == 2u ? C.c[2] : C.c[3]));
        s_lut[n] = tc_h2_bits(__floats2half2_rn(fa, fb));
    }

    const uintptr_t exp_addr = static_cast<uintptr_t>(grp_ptr[g_idx]);
    const uint64_t exp_id = mih_resolve_exp_id(disp, exp_addr);
    const uint8_t* res_exp = (disp.res_expert_ptrs != nullptr)
        ? disp.res_expert_ptrs[exp_id]
        : (disp.res_layer_dev + exp_id * disp.res_expert_bytes);
    const uint8_t* codes_a = res_exp + disp.res_codes_off[2] + static_cast<size_t>(row0 + g) * 128u;   // row g
    const uint8_t* codes_b = codes_a + 8u * 128u;                                                       // row g + 8
    const uint16_t* sc_a = reinterpret_cast<const uint16_t*>(res_exp + disp.res_scales_off[2]) +
                           static_cast<size_t>(row0 + g) * 8u;
    const uint16_t* sc_b = sc_a + 8u * 8u;
#if !(defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES)
    uint32_t cwa[8], cwb[8], sd[8];   // sd: row g's scale (low half) and row g + 8's (high half), FP16 bits
#pragma unroll
    for (int m = 0; m < 8; ++m) {   // every code and scale of the tile in flight before any arithmetic
        cwa[m] = __ldg(reinterpret_cast<const uint32_t*>(codes_a + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
        cwb[m] = __ldg(reinterpret_cast<const uint32_t*>(codes_b + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
        sd[m] = static_cast<uint32_t>(__ldg(sc_a + m)) | (static_cast<uint32_t>(__ldg(sc_b + m)) << 16);
    }
#endif
    __syncthreads();   // s_lut
#pragma unroll 1
    for (int tg = 0; tg < cnt; tg += 8) {
        const int n_here = min(8, cnt - tg);
        const float* xr = (g < n_here) ? (h_act + static_cast<size_t>(s0 + tg + g) * 512u + 16u * static_cast<uint32_t>(t))
                                       : nullptr;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
        // Keep the MMA sequence, materialize only the current 64-column fragment.
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int m = i;
            float4 xc[4];
            tc_load_x16(xc, xr, 64u * static_cast<uint32_t>(m));
            const uint32_t cwa = __ldg(reinterpret_cast<const uint32_t*>(codes_a + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
            const uint32_t cwb = __ldg(reinterpret_cast<const uint32_t*>(codes_b + 16u * static_cast<uint32_t>(m) + 4u * static_cast<uint32_t>(t)));
            const uint32_t sd = static_cast<uint32_t>(__ldg(sc_a + m)) | (static_cast<uint32_t>(__ldg(sc_b + m)) << 16);
#else
        float4 xc[4], xn[4];
        tc_load_x16(xc, xr, 0u);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m + 1 < 8) tc_load_x16(xn, xr, 64u * static_cast<uint32_t>(m + 1));   // one block ahead
#endif
            float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
                const uint32_t ba = (cwa >> (8 * s)) & 0xFFu;   // row g,     columns 4 * (16m + 4t + s) + 0..3
#else
                const uint32_t ba = (cwa[m] >> (8 * s)) & 0xFFu;   // row g,     columns 4 * (16m + 4t + s) + 0..3
#endif
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
                const uint32_t bb = (cwb >> (8 * s)) & 0xFFu;   // row g + 8, the same columns
#else
                const uint32_t bb = (cwb[m] >> (8 * s)) & 0xFFu;   // row g + 8, the same columns
#endif
                mma_16816(tmp, s_lut[ba & 15u], s_lut[bb & 15u], s_lut[ba >> 4], s_lut[bb >> 4],
                          tc_h2_sat(xc[s].x, xc[s].y), tc_h2_sat(xc[s].z, xc[s].w));
            }
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
            const float da = h2f(sd & 0xFFFFu), db = h2f(sd >> 16);
#else
            const float da = h2f(sd[m] & 0xFFFFu), db = h2f(sd[m] >> 16);
#endif
            acc[0] = ffma(da, tmp[0], acc[0]);   // C fragment: rows g / g + 8, tokens 2t / 2t + 1
            acc[1] = ffma(da, tmp[1], acc[1]);
            acc[2] = ffma(db, tmp[2], acc[2]);
            acc[3] = ffma(db, tmp[3], acc[3]);
#if !(defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES)
            if (m + 1 < 8) {
#pragma unroll
                for (int q = 0; q < 4; ++q) xc[q] = xn[q];
            }
#endif
            asm volatile("" ::: "memory");   // no later block's loads above this point
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = 2 * t + j;
            if (n < n_here) {
                float* o = out_f32 + static_cast<size_t>(ent_dst[s0 + tg + n]) * disp.d_model + static_cast<size_t>(row0 + g);
                if constexpr (WRITE) {
                    o[0] = acc[j];
                    o[8] = acc[2 + j];
                } else {
                    o[0] = fadd(o[0], acc[j]);
                    o[8] = fadd(o[8], acc[2 + j]);
                }
            }
        }
    }
}

// Down: d_ff == 512 (the reference res2_down512 arithmetic: half-warp rows, 8 steps, width-16 butterfly)
template <int DEC, bool WRITE>
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
__global__ void __launch_bounds__(128, 2)
#else
__global__ void __launch_bounds__(128, 8)
#endif
mih_grp_res2_down512_v2_kernel(const MihLayerDispatch disp, Centroids8 C,
                               const unsigned long long* __restrict__ grp_ptr,
                               const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                               const int32_t* __restrict__ ent_dst,
                               const float* __restrict__ h_act, float* __restrict__ out_f32) {
    const int hw = threadIdx.x >> 4;
    const int sl = threadIdx.x & 15;
    const int items_per_exp = disp.d_model / kV2DnItemRows;
    const int n_items = *n_groups * items_per_exp;
    __shared__ __align__(16) uint32_t s_codes[8][kV2DnRows][32];   // 4 KB: 128 B per row
    __shared__ float s_sc[8][kV2DnRows][8];                          // 1 KB: 8 scales per row
    __shared__ __align__(16) float2 s_lut[16];                       // DEC 2 pair table (128 B)
    const float c0 = C.c[0], c1 = C.c[1], c2 = C.c[2], c3 = C.c[3];
    if constexpr (DEC == 2) v2_fill_lut(s_lut, c0, c1, c2, c3);

    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int g_idx = item / items_per_exp;
        const int it = item - g_idx * items_per_exp;
        const int s0 = grp_start[g_idx];
        const int cnt = grp_start[g_idx + 1] - s0;
        if (cnt <= 0) continue;
        const int row0 = it * kV2DnItemRows + hw * kV2DnRows;
        const uintptr_t exp_addr = static_cast<uintptr_t>(grp_ptr[g_idx]);
        const uint64_t exp_id = mih_resolve_exp_id(disp, exp_addr);
        const uint8_t* res_exp = (disp.res_expert_ptrs != nullptr)
            ? disp.res_expert_ptrs[exp_id]
            : (disp.res_layer_dev + exp_id * disp.res_expert_bytes);
        const uint8_t* codes0 = res_exp + disp.res_codes_off[2] + static_cast<size_t>(row0) * 128u;
        const uint16_t* sc0 = reinterpret_cast<const uint16_t*>(res_exp + disp.res_scales_off[2]) +
                              static_cast<size_t>(row0) * 8u;
        uint2 cw[kV2DnRows];
        uint16_t sw[kV2DnRows];
#pragma unroll
        for (int r = 0; r < kV2DnRows; ++r) {
            cw[r] = __ldg(reinterpret_cast<const uint2*>(codes0 + static_cast<size_t>(r) * 128u) + sl);
            sw[r] = (sl < 8) ? __ldg(sc0 + static_cast<size_t>(r) * 8u + sl) : static_cast<uint16_t>(0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < kV2DnRows; ++r) {
            reinterpret_cast<uint2*>(s_codes[hw][r])[sl] = cw[r];
            if (sl < 8) s_sc[hw][r][sl] = h2f(sw[r]);
        }
        __syncwarp();
        for (int base_e = 0; base_e < cnt; base_e += 4) {
            const int ntok = min(4, cnt - base_e);
            const float* xp[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) xp[t] = h_act + static_cast<size_t>(s0 + base_e + min(t, ntok - 1)) * 512u;
            float acc[kV2DnRows][4];
#pragma unroll
            for (int r = 0; r < kV2DnRows; ++r)
#pragma unroll
                for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
            for (uint32_t step = 0u; step < 8u; ++step) {
                const uint32_t off4 = step * 16u + static_cast<uint32_t>(sl);
                float wf[kV2DnRows][4];
                float d[kV2DnRows];
#pragma unroll
                for (int r = 0; r < kV2DnRows; ++r) {
                    const uint8_t byte = reinterpret_cast<const uint8_t*>(s_codes[hw][r])[step * 16u + static_cast<uint32_t>(sl)];
                    d[r] = s_sc[hw][r][step];
                    v2_decode4<DEC>(byte, c0, c1, c2, c3, s_lut, wf[r]);
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < ntok) {
                        const float4 xv = __ldg(reinterpret_cast<const float4*>(xp[t]) + off4);
#pragma unroll
                        for (int r = 0; r < kV2DnRows; ++r) {
                            float p = fmul(wf[r][0], xv.x);
                            p = ffma(wf[r][1], xv.y, p);
                            p = ffma(wf[r][2], xv.z, p);
                            p = ffma(wf[r][3], xv.w, p);
                            acc[r][t] = ffma(d[r], p, acc[r][t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < kV2DnRows; ++r) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t >= ntok) break;   // ntok is block-uniform (one item = one expert group); skip dead slots
                    float v = acc[r][t];
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) v = fadd(v, __shfl_xor_sync(kFull, v, off, 16));
                    if (sl == 0) {
                        const int dst_row = ent_dst[s0 + base_e + t];
                        const size_t o = static_cast<size_t>(dst_row) * disp.d_model + static_cast<size_t>(row0 + r);
                        if constexpr (WRITE) out_f32[o] = v;   // v2f: out_r; the add kernel does fadd(base, v) after base down
                        else out_f32[o] = fadd(out_f32[o], v);
                    }
                }
            }
        }
    }
}

// v2b SiLU: the reference mih_grp_silu_rot_h_kernel with the residual gate/up partials added first:
// g = fadd(base_g, res_g), u = fadd(base_u, res_u), exactly the value the in-place residual add leaves in h_gate/h_up.
__global__ void __launch_bounds__(128, 8)
mih_grp_silu_rot_h_v2_kernel(const float* __restrict__ h_gate, const float* __restrict__ h_up,
                             const float* __restrict__ h_gate_r, const float* __restrict__ h_up_r,
                             float* __restrict__ h_act, bool save_plain,
                             const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                             uint16_t* __restrict__ xb_grp, float* __restrict__ isig_grp,
                             int d_ff, int nbc_stride, int max_slices) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int s0 = grp_start[g];
    const int cnt = grp_start[g + 1] - s0;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nbc = d_ff / kBlk;
    const int cb = blockIdx.x * 4 + warp;
    if (cb >= nbc) return;

    const int ns = (cnt + 3) >> 2;
    for (int slice = 0; slice < ns; ++slice) {
        const int base_e = slice * 4;
        const size_t slice_idx = static_cast<size_t>(g) * max_slices + slice;
        uint16_t* xb_s = xb_grp + slice_idx * static_cast<size_t>(nbc_stride) * 8u * kBlk;
        float* isig_s = isig_grp + slice_idx * 4u * static_cast<size_t>(nbc_stride);

        for (int lt = 0; lt < 4; ++lt) {
            const bool live = (base_e + lt) < cnt;
            uint2 h2 = make_uint2(0u, 0u), l2 = make_uint2(0u, 0u);
            float isig = 0.0f;
            if (live) {
                const size_t e_idx = static_cast<size_t>(s0 + base_e + lt);
                const size_t off = e_idx * d_ff + static_cast<size_t>(cb) * kBlk;
                float4 gv = __ldg(reinterpret_cast<const float4*>(h_gate + off) + lane);
                float4 uv = __ldg(reinterpret_cast<const float4*>(h_up + off) + lane);
                const float4 gr = __ldg(reinterpret_cast<const float4*>(h_gate_r + off) + lane);
                const float4 ur = __ldg(reinterpret_cast<const float4*>(h_up_r + off) + lane);
                gv.x = fadd(gv.x, gr.x); gv.y = fadd(gv.y, gr.y); gv.z = fadd(gv.z, gr.z); gv.w = fadd(gv.w, gr.w);
                uv.x = fadd(uv.x, ur.x); uv.y = fadd(uv.y, ur.y); uv.z = fadd(uv.z, ur.z); uv.w = fadd(uv.w, ur.w);
                float v[4] = {silu_mul(gv.x, uv.x), silu_mul(gv.y, uv.y), silu_mul(gv.z, uv.z), silu_mul(gv.w, uv.w)};
                if (save_plain) {
                    reinterpret_cast<float4*>(h_act + off)[lane] = make_float4(v[0], v[1], v[2], v[3]);
                }
                uint16_t hi[4], lo[4];
                warp_wht128_sign_f32(lane, v, hi, lo, isig);
                h2 = make_uint2(static_cast<uint32_t>(hi[0]) | (static_cast<uint32_t>(hi[1]) << 16),
                                static_cast<uint32_t>(hi[2]) | (static_cast<uint32_t>(hi[3]) << 16));
                l2 = make_uint2(static_cast<uint32_t>(lo[0]) | (static_cast<uint32_t>(lo[1]) << 16),
                                static_cast<uint32_t>(lo[2]) | (static_cast<uint32_t>(lo[3]) << 16));
            }
            *reinterpret_cast<uint2*>(xb_s + xbf_index(cb, 2 * lt, 4 * lane)) = h2;
            *reinterpret_cast<uint2*>(xb_s + xbf_index(cb, 2 * lt + 1, 4 * lane)) = l2;
            if (lane == 0) isig_s[static_cast<size_t>(lt) * nbc + cb] = isig;
        }
    }
}

// v2b: one auxiliary stream + fork/join events per device, created outside any stream capture (prepare(), or the
// first eager call); a call that finds none while its stream is capturing runs the sequential v2a order instead.
// v2f: out[ent_dst[e]][:] = fadd(out[ent_dst[e]][:], out_r[ent_dst[e]][:]) for every live entry: the same single
// add the reference residual down does, after base down has written out with '='.
__global__ void __launch_bounds__(256)
mih_grp_v2_out_add_kernel(const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_dst, const float* __restrict__ out_r,
                          float* __restrict__ out_f32, int d_model) {
    const int n_ent = grp_start[*n_groups];
    const int q4 = d_model >> 2;
    const int64_t total = static_cast<int64_t>(n_ent) * q4;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int e = static_cast<int>(i / q4);
        const int c4 = static_cast<int>(i - static_cast<int64_t>(e) * q4);
        const size_t o = static_cast<size_t>(ent_dst[e]) * d_model + static_cast<size_t>(c4) * 4u;
        float4 a = *reinterpret_cast<const float4*>(out_f32 + o);
        const float4 b = __ldg(reinterpret_cast<const float4*>(out_r + o));
        a.x = fadd(a.x, b.x); a.y = fadd(a.y, b.y); a.z = fadd(a.z, b.z); a.w = fadd(a.w, b.w);
        *reinterpret_cast<float4*>(out_f32 + o) = a;
    }
}

struct V2Aux {
    cudaStream_t s = nullptr;
    cudaEvent_t fork = nullptr;
    cudaEvent_t join = nullptr;
    bool ok = false;
};
inline V2Aux& v2_aux_slot(int dev) {
    static V2Aux slots[16];
    return slots[dev & 15];
}
inline V2Aux* v2_aux_get(cudaStream_t st, bool create) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    V2Aux& a = v2_aux_slot(dev);
    if (a.ok) return &a;
    if (!create) return nullptr;
    if (st != nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return nullptr;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (a.ok) return &a;
    if (cudaStreamCreateWithFlags(&a.s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&a.fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&a.join, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    a.ok = true;
    return &a;
}
// v2f: residual down on the aux stream beside base down (HARO_MIH_V2_DOWN_OVERLAP, default on with the overlap).
inline bool v2_down_overlap_on() {
    static const bool on = [] {
        const char* e = std::getenv("HARO_MIH_V2_DOWN_OVERLAP");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}
inline bool v2_overlap_on() {
    static const bool on = [] {
        const char* e = std::getenv("HARO_MIH_V2_OVERLAP");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}
// D2 v3a: HARO_MIH_V3_DOWN_PF=1 prefetches the Down slabs of up to HARO_MIH_V3_DOWN_PF_GROUPS (default 8: about
// 4.6 MB, inside the 6 MB L2 at T=1) routed experts into L2 during the residual Gate/Up kernel (off by default).
// D2 diagnostics: HARO_MIH_V3_ABL = 1 / 2 / 4 (timing only, wrong outputs) or 3 (x into L1, bit-exact); 0 = off.
inline int mih_v3_abl() {
    static const int n = [] {
        const char* e = std::getenv("HARO_MIH_V3_ABL");
        const int v = (e != nullptr && e[0] >= '1' && e[0] <= '4') ? (e[0] - '0') : 0;
        if (v != 0)
            std::fprintf(stderr, "haro mih: v3 residual Gate+Up variant ABL=%d (HARO_MIH_V3_ABL; 1, 2 and 4 are timing-only "
                                 "diagnostics with wrong outputs, 3 prefetches x into L1)\n", v);
        return v;
    }();
    return n;
}

// D2 v3: HARO_MIH_V3_TC=1 runs the residual Gate+Up on tensor cores (mih_grp_res2_gu_tc_kernel), =2 the residual
// Down as well (mih_grp_res2_down512_tc_kernel); neither is bit-exact.
// b9: HARO_MIH_V3_TC_MINB = 4, 6 (the default) or 8, the tensor-core kernels' minimum resident blocks an SM
// (__launch_bounds__), i.e. at most 128, 80 or 64 registers a thread. b8 had 4 and used all 128 (an 88-byte stack).
inline int mih_v3_tc_minb() {
    static const int mb = [] {
        const char* e = std::getenv("HARO_MIH_V3_TC_MINB");
        return (e != nullptr && (e[0] == '4' || e[0] == '8') && e[1] == '\0') ? (e[0] - '0') : 6;
    }();
    return mb;
}
inline int mih_v3_tc_level() {
    static const int lv = [] {
        const char* e = std::getenv("HARO_MIH_V3_TC");
        const int v = (e != nullptr && (e[0] == '1' || e[0] == '2')) ? (e[0] - '0') : 0;
        if (v != 0)
            std::fprintf(stderr, "haro mih: v3 residual %s on tensor cores (HARO_MIH_V3_TC=%d, HARO_MIH_V3_TC_MINB=%d; "
                                 "not bit-exact: FP16 centroids and activations, FP32 accumulation)\n",
                         v == 2 ? "Gate+Up and Down" : "Gate+Up", v, mih_v3_tc_minb());
        return v;
    }();
    return lv;
}
inline bool mih_v3_tc() { return mih_v3_tc_level() >= 1; }
inline bool mih_v3_tc_down() { return mih_v3_tc_level() >= 2; }
// b9: the banner is printed when the program loads, so a server's start-up log carries it before its first MoE pass.
// b8 printed it on first use, after the runner's effective-config check had read the log (the check refused that arm).
[[maybe_unused]] static const int g_mih_v3_tc_level_at_load = mih_v3_tc_level();

inline int mih_v3_down_pf_groups() {
    static const int n = [] {
        const char* e = std::getenv("HARO_MIH_V3_DOWN_PF");
        if (!(e != nullptr && e[0] == '1')) return 0;
        const char* g = std::getenv("HARO_MIH_V3_DOWN_PF_GROUPS");
        const int v = (g != nullptr && g[0] != '\0') ? std::atoi(g) : 8;
        std::fprintf(stderr, "haro mih: v3a Down-slab L2 prefetch on (HARO_MIH_V3_DOWN_PF=1, up to %d experts a layer)\n", v);
        return v > 0 ? v : 0;
    }();
    return n;
}

// v2c/v2d: decode mode of the v2 residual kernels, HARO_MIH_V2_DECODE = sel | sym | lut (default lut).
// sym needs mirrored centroids (checked bit for bit per call) and falls back to sel otherwise.
inline int v2_decode_mode() {
    static const int mode = [] {
        const char* e = std::getenv("HARO_MIH_V2_DECODE");
        if (e == nullptr || e[0] == '\0') return 2;
        const std::string v(e);
        if (v == "sel") return 0;
        if (v == "sym") return 1;
        if (v == "lut") return 2;
        std::fprintf(stderr, "haro mih: HARO_MIH_V2_DECODE=%s is not sel, sym or lut; using lut\n", e);
        return 2;
    }();
    return mode;
}
inline bool v2_centroids_mirror(const Centroids8& C) {
    uint32_t b[4];
    std::memcpy(b, C.c, sizeof b);
    return b[0] == (b[3] ^ 0x80000000u) && b[1] == (b[2] ^ 0x80000000u) && (b[2] >> 31) == 0u && (b[3] >> 31) == 0u;
}

// Persistent grid for the v2 kernels: enough blocks to fill every SM at the kernels' occupancy, never more than items.
inline unsigned v2_persistent_grid(int64_t max_items) {
    static const int fill = [] {
        int dev = 0, nsm = 82;
        if (cudaGetDevice(&dev) == cudaSuccess) (void) cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        int per_sm = 8;
        if (const char* e = std::getenv("HARO_MIH_V2_BLOCKS_PER_SM"); e != nullptr && std::atoi(e) > 0) per_sm = std::atoi(e);
        return nsm * per_sm;
    }();
    return static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>(max_items, fill)));
}

size_t mih_expert_grouped_scratch_bytes(int64_t max_t, int64_t k, int64_t d_model, int64_t d_ff) noexcept {
    size_t total = 0;
    const int64_t cap = max_t * k;
    (void) carve_grouped_scratch(nullptr, max_t, cap, cap, d_model, d_ff, &total);
    return total;
}

// v2: scratch for mih_expert_grouped_v2_cuda (the reference buffers plus the v2 partial buffers).
size_t mih_expert_grouped_v2_scratch_bytes(int64_t max_t, int64_t k, int64_t d_model, int64_t d_ff) noexcept {
    size_t total = 0;
    const int64_t cap = max_t * k;
    (void) carve_grouped_scratch(nullptr, max_t, cap, cap, d_model, d_ff, &total, true);
    return total;
}

// HW_INVARIANT: compiled M16 x 8 entries. A failed certificate suppresses all consumers
// through their existing group-count guard and trips the resident-plan error latch.
__global__ void __launch_bounds__(128,8) validateGroups800(
    const int32_t* ids,const unsigned long long* pointers,const int32_t* start,int32_t* groups,
    const int32_t* dst,const int32_t* tok,int n,uintptr_t base,uint64_t pitch,uint32_t* fault) {
    const int i=int(threadIdx.x), cap=8*n, ng=*groups;
    bool bad=ng<=0 || ng>cap;
    if(!bad) {
        bad=start[0]!=0 || start[ng]!=cap;
        if(i<ng) {
            const int lo=start[i], hi=start[i+1];
            const uintptr_t addr=uintptr_t(pointers[i]);
            bad=bad || lo<0 || hi<=lo || hi>cap || hi-lo>n || addr<base ||
                (addr-base)%pitch || (addr-base)/pitch>=256;
            if(!bad) for(int j=lo;j<hi;++j) {
                const int d=dst[j];
                if(d<0 || d>=cap || tok[j]!=d/8 || int((addr-base)/pitch)!=ids[d]) bad=true;
            }
        }
        if(i<cap) {
            const int d=dst[i], expert=ids[i];
            bad=bad || d<0 || d>=cap || expert<0 || expert>=256;
            for(int j=i&~7;j<i;++j) bad=bad || ids[j]==expert;
            for(int j=0;j<i;++j) bad=bad || d==dst[j];
        }
    }
    if(__syncthreads_or(int(bad)) && i==0) { *groups=0; *fault=80081u; }
}

bool resources800(int maxRows) {
#if defined(__HIPCC__) || defined(HARO_USE_HIP)
    (void)maxRows; return false;
#else
    auto check=[](const void* fn,int blocks,int limit,size_t shared) {
        cudaFuncAttributes a{}; int resident=0;
        const bool ok=cudaFuncGetAttributes(&a,fn)==cudaSuccess && a.localSizeBytes==0 &&
            a.maxThreadsPerBlock>=128 && a.numRegs>0 && a.numRegs<=limit &&
            a.sharedSizeBytes<=shared && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,fn,128,0)==cudaSuccess &&
            resident>=blocks;
        std::fprintf(stderr,"W7_MMA_RESOURCE regs=%d local=%zu shared=%zu resident=%d ok=%d\n",
            a.numRegs,a.localSizeBytes,a.sharedSizeBytes,resident,int(ok));
        return ok;
    };
    return check((const void*)validateGroups800,8,64,0) &&
        check((const void*)mma_v2::mih_mma_v2_rot_f32_to_f16_kernel,8,64,0) &&
        check((const void*)mma_v2::mih_mma_v2_verify_silu_rot_kernel,8,64,0) &&
        check((const void*)mma_v2::mih_mma_v21_verify_gu_kernel<6,8>,4,128,12448) &&
        check((const void*)mma_v2::mih_mma_v21_verify_down_kernel<6,8>,4,128,12416) &&
        (maxRows<=8 || (check((const void*)mma_v2::mih_mma_v21_verify_gu_kernel<6,16>,4,128,21696) &&
         check((const void*)mma_v2::mih_mma_v21_verify_down_kernel<6,16>,4,128,21632)));
#endif
}
static int mih_expert_grouped_impl(const MihLayerDispatch& disp,
                                   const unsigned long long* grp_ptr,
                                   const int32_t* grp_start,
                                   const int32_t* n_groups,
                                   const int32_t* ent_dst,
                                   const int32_t* ent_tok,
                                   int64_t cap_groups,
                                   int64_t n_tok,
                                   const float* x_f32,
                                   void* scratch,
                                   float* out_f32,
                                   void* stream,
                                   bool res_v2, bool* compact_used = nullptr,
                                  Choice800 choice=Choice800::Legacy,const int32_t* ids800=nullptr,uint32_t* fault800=nullptr) {
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !ent_tok || !x_f32 || !scratch || !out_f32) return 1;
    if (n_tok <= 0 || cap_groups <= 0 || (disp.d_model % 512) != 0 || (disp.d_ff % 512) != 0) return 1;

    const auto st = reinterpret_cast<cudaStream_t>(stream);
    const int max_slices = static_cast<int>((n_tok + 3) / 4);
    const int nbc_in = disp.d_model / kBlk;
    const int nbc_ff = disp.d_ff / kBlk;
    const GroupedScratchView sv = carve_grouped_scratch(scratch, n_tok, cap_groups, cap_groups, disp.d_model, disp.d_ff,
                                                        nullptr, res_v2);
    if(choice==Choice800::TrialMma) {
        if(!ids800 || !fault800 || !res_v2 || cap_groups!=8*n_tok || n_tok>16 || disp.res_tier ||
           disp.kv!=6 || disp.d_model!=2048 || disp.d_ff!=512 || !disp.base_resident || disp.is_5trit ||
           !disp.base_layer_dev || disp.n_experts!=256 || !disp.base_expert_bytes) return 1;
        validateGroups800<<<1,128,0,st>>>(ids800,grp_ptr,grp_start,const_cast<int32_t*>(n_groups),
            ent_dst,ent_tok,int(n_tok),uintptr_t(disp.base_layer_dev),disp.base_expert_bytes,fault800);
        if(cudaPeekAtLastError()!=cudaSuccess) return 2;
    }

    // Count the actual router plan even when the width or kernel selection
    // excludes the specialized resident path. Empty staging lists count zero.
    if (disp.base_resident && !disp.is_5trit && n_tok >= 2 &&
        haro_vortex_moe_union_on() && g_vortex_moe_tally_dev != nullptr) {
        haro_vortex_moe_plan_tally_kernel<<<1, 32, 0, st>>>(grp_start, n_groups, g_vortex_moe_tally_dev, 0);
    }
    if (disp.is_5trit && disp.res_tier == 0) {
        return launch_mih5_expert_grouped(disp, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, n_tok, x_f32, sv, out_f32, st);
    }

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    if (choice==Choice800::Legacy && v095k::eligible(disp) && n_tok <= 64 && cap_groups <= 65535) {
        auto* xh = sv.tok_xb;
        auto* hh = reinterpret_cast<uint16_t*>(sv.h_act);
        const v095k::Plan table{grp_ptr,grp_start,n_groups,ent_tok,ent_dst,nullptr,0};
        mma_v2::mih_mma_v2_rot_f32_to_f16_kernel<<<(n_tok*nbc_in+3)/4,128,0,st>>>(
            x_f32,xh,int(n_tok),disp.d_model);
        v095k::launch<true,true>(disp,table,int(cap_groups),int(n_tok),xh,sv.h_gate,sv.h_up,st);
        mma_v2::mih_mma_v2_verify_silu_rot_kernel<<<dim3((nbc_ff+3)/4,cap_groups),128,0,st>>>(
            sv.h_gate,sv.h_up,grp_start,n_groups,hh,disp.d_ff);
        v095k::launch<false,true>(disp,table,int(cap_groups),int(n_tok),hh,out_f32,nullptr,st);
        return cudaGetLastError()==cudaSuccess ? 0 : 2;
    }
#endif
    if (((choice==Choice800::Legacy && haro_mih_mma_verify_on()) || choice==Choice800::TrialMma) && disp.res_tier == 0 && !disp.is_5trit &&
        (disp.kv == 4 || disp.kv == 5 || disp.kv == 6) && n_tok <= 16 &&
        (disp.d_model % 256) == 0 && (disp.d_ff % 256) == 0 &&
        (disp.d_model % 16) == 0 && (disp.d_ff % 16) == 0) {
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
        if (haro::v095::mih_requested())
            haro::v095::trace("mih_native_mma_override",n_tok,disp.kv);
#endif
        static bool logged_v = false;
        if (choice==Choice800::Legacy && !logged_v) {
            logged_v = true;
            std::fprintf(stderr, "haro mih-mma: HARO_MIH_MMA_VERIFY=1 active (v2.1 Intra-CTA Split-K CTAM=8/16 sm_89 ScaleShift=OFF, CUDA-graph safe M<=16)\n");
        }
        uint16_t* x_hat = sv.tok_xb;
        uint16_t* h_hat = reinterpret_cast<uint16_t*>(sv.h_act);
        const unsigned rot_grid = static_cast<unsigned>((static_cast<int64_t>(n_tok) * nbc_in + 3) / 4);
        mma_v2::mih_mma_v2_rot_f32_to_f16_kernel<<<rot_grid, 128, 0, st>>>(
            x_f32, x_hat, static_cast<int>(n_tok), disp.d_model);
        const dim3 gu_grid(static_cast<unsigned>((2 * disp.d_ff) / 16), static_cast<unsigned>(cap_groups), 1u);
        const dim3 dn_grid(static_cast<unsigned>(disp.d_model / 16), static_cast<unsigned>(cap_groups), 1u);
        const dim3 silu_grid(static_cast<unsigned>((nbc_ff + 3) / 4), static_cast<unsigned>(cap_groups), 1u);
        if (n_tok <= 8) {
            switch (disp.kv) {
                case 4: mma_v2::mih_mma_v21_verify_gu_kernel<4, 8><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, x_hat, sv.h_gate, sv.h_up); break;
                case 5: mma_v2::mih_mma_v21_verify_gu_kernel<5, 8><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, x_hat, sv.h_gate, sv.h_up); break;
                case 6: mma_v2::mih_mma_v21_verify_gu_kernel<6, 8><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, x_hat, sv.h_gate, sv.h_up); break;
                default: return 1;
            }
            mma_v2::mih_mma_v2_verify_silu_rot_kernel<<<silu_grid, 128, 0, st>>>(
                sv.h_gate, sv.h_up, grp_start, n_groups, h_hat, disp.d_ff);
            switch (disp.kv) {
                case 4: mma_v2::mih_mma_v21_verify_down_kernel<4, 8><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, h_hat, out_f32); break;
                case 5: mma_v2::mih_mma_v21_verify_down_kernel<5, 8><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, h_hat, out_f32); break;
                case 6: mma_v2::mih_mma_v21_verify_down_kernel<6, 8><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, h_hat, out_f32); break;
                default: return 1;
            }
        } else {
            switch (disp.kv) {
                case 4: mma_v2::mih_mma_v21_verify_gu_kernel<4, 16><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, x_hat, sv.h_gate, sv.h_up); break;
                case 5: mma_v2::mih_mma_v21_verify_gu_kernel<5, 16><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, x_hat, sv.h_gate, sv.h_up); break;
                case 6: mma_v2::mih_mma_v21_verify_gu_kernel<6, 16><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, x_hat, sv.h_gate, sv.h_up); break;
                default: return 1;
            }
            mma_v2::mih_mma_v2_verify_silu_rot_kernel<<<silu_grid, 128, 0, st>>>(
                sv.h_gate, sv.h_up, grp_start, n_groups, h_hat, disp.d_ff);
            switch (disp.kv) {
                case 4: mma_v2::mih_mma_v21_verify_down_kernel<4, 16><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, h_hat, out_f32); break;
                case 5: mma_v2::mih_mma_v21_verify_down_kernel<5, 16><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, h_hat, out_f32); break;
                case 6: mma_v2::mih_mma_v21_verify_down_kernel<6, 16><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, h_hat, out_f32); break;
                default: return 1;
            }
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 2;
    }

    const bool has_res = (disp.res_tier >= 1 && disp.res_tier <= 3 &&
                          (disp.res_expert_ptrs != nullptr || disp.res_layer_dev != nullptr));
    const Centroids8 C = load_centroids(disp.res_tier, disp.centroids);

    // v2b: the residual Gate+Up partial runs on an auxiliary stream beside the rotate + base Gate/Up kernels.
    const bool v2_gu = has_res && res_v2 && disp.res_tier == 2 && disp.d_model == 2048 && (2 * disp.d_ff) % kV2GuItemRows == 0;
    int v2_dec = v2_decode_mode();
    if (v2_dec == 1 && !v2_centroids_mirror(C)) v2_dec = 0;
    V2Aux* aux = (v2_gu && v2_overlap_on()) ? v2_aux_get(st, true) : nullptr;
    if (aux != nullptr) {
        if (cudaEventRecord(aux->fork, st) != cudaSuccess || cudaStreamWaitEvent(aux->s, aux->fork, 0) != cudaSuccess) return 2;
        const unsigned g = v2_persistent_grid(cap_groups * ((2 * disp.d_ff) / kV2GuItemRows));
        const int pfg = (disp.d_ff == 512 && (disp.d_model % 128) == 0) ? mih_v3_down_pf_groups() : 0;   // D2 v3a
        const int abl = (v2_dec == 2) ? mih_v3_abl() : 0;   // D2 diagnostics / candidates (bench)
        if (mih_v3_tc()) {   // D2 v3 (opt-in, not bit-exact)
            const dim3 tcgrid(static_cast<unsigned>((2 * disp.d_ff) / kTcGuRows), static_cast<unsigned>(cap_groups), 1u);
            switch (mih_v3_tc_minb()) {
            case 4: mih_grp_res2_gu_tc_kernel<false, 4><<<tcgrid, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate_r, sv.h_up_r); break;
            case 8: mih_grp_res2_gu_tc_kernel<false, 8><<<tcgrid, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate_r, sv.h_up_r); break;
            default: mih_grp_res2_gu_tc_kernel<false, 6><<<tcgrid, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate_r, sv.h_up_r); break;
            }
        } else if (pfg > 0 && v2_dec == 2) {
            mih_grp_res2_gu_v2_kernel<false, 2, 1><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok,
                                                                         x_f32, sv.h_gate_r, sv.h_up_r, pfg);
        } else if (abl != 0) {
            switch (abl) {
                case 1: mih_grp_res2_gu_v2_kernel<false, 2, 0, 1><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate_r, sv.h_up_r); break;
                case 2: mih_grp_res2_gu_v2_kernel<false, 2, 0, 2><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate_r, sv.h_up_r); break;
                case 3: mih_grp_res2_gu_v2_kernel<false, 2, 0, 3><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate_r, sv.h_up_r); break;
                default: mih_grp_res2_gu_v2_kernel<false, 2, 0, 4><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate_r, sv.h_up_r); break;
            }
        } else
        switch (v2_dec) {
            case 2: mih_grp_res2_gu_v2_kernel<false, 2><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok,
                                                                                x_f32, sv.h_gate_r, sv.h_up_r); break;
            case 1: mih_grp_res2_gu_v2_kernel<false, 1><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok,
                                                                                x_f32, sv.h_gate_r, sv.h_up_r); break;
            default: mih_grp_res2_gu_v2_kernel<false, 0><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok,
                                                                                 x_f32, sv.h_gate_r, sv.h_up_r); break;
        }
        if (cudaEventRecord(aux->join, aux->s) != cudaSuccess) return 2;
    }

    // 1. Rotate unique tokens ONCE directly into 64 KB L1/L2 fragment-order tok_xb (ZERO pack_xb launch!)
    mih_grp_rotate_tokens_kernel<<<dim3(static_cast<unsigned>((nbc_in + 3) / 4), static_cast<unsigned>(n_tok)), 128, 0, st>>>(
        x_f32, sv.tok_xb, sv.tok_isig, disp.d_model, static_cast<int>(n_tok));

    // 2. Grouped fused Gate + Up TQT-c2 fgemv2 TC:
    //    HARO_MIH_FUSED_GU_DOWN4=1 (default ON): Dual-role Gate+Up CTA halves CTA count & reuses tok_xb/isig!
    static const bool mih_sp_n16 = [] {
        const char* e = std::getenv("HARO_MIH_SINGLE_PASS_N16");
        return !(e != nullptr && e[0] == '0');
    }();
    static const bool mih_fused_gu_down4 = [] {
        const char* e = std::getenv("HARO_MIH_FUSED_GU_DOWN4");
        return !(e != nullptr && e[0] == '0');
    }();
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    bool exact_pair = false;
    bool reuse778=false;
#endif
    if (mih_fused_gu_down4) {
        const dim3 guf_grid(static_cast<unsigned>(disp.d_ff / kTileRows),
                            static_cast<unsigned>(cap_groups), 1u);
        static const bool mih_ref = [] {
            const char* e = std::getenv("HARO_MIH_REFERENCE");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        const auto aligned = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
        const auto fits = [&](int i) {
            const auto bytes = disp.base_expert_bytes;
            const uint64_t blocks = 2048u * 512u / kBlk;
            return disp.base_codes_off[i] % 16 == 0 && disp.base_scales_off[i] % 8 == 0 &&
                   disp.base_codes_off[i] <= bytes && blocks * 8u * disp.kv <= bytes - disp.base_codes_off[i] &&
                   disp.base_scales_off[i] <= bytes && blocks * sizeof(uint16_t) <= bytes - disp.base_scales_off[i];
        };

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
        // Verifier only. Preserve explicit reference / alternative MMA paths.
        reuse778=Scope770::active() && plan770().down() && where778().role==Role778::Down &&
            !compact_used && !mih_ref && !haro::v095::mih_requested() && disp.base_resident &&
            disp.res_tier==0 && !disp.is_5trit && disp.d_model==2048 && disp.d_ff==512 &&
            disp.n_experts==256 && (disp.kv==4 || disp.kv==5 || disp.kv==6) &&
            disp.base_expert_bytes%16==0 && aligned(disp.base_layer_dev) && aligned(scratch) &&
            aligned(sv.xb_grp) && aligned(sv.isig_grp) && aligned(out_f32) && fits(2);
        if (compact_used && !mih_ref && !haro::v095::mih_requested() &&
            disp.base_resident && disp.res_tier == 0 && !disp.is_5trit &&
            disp.d_model == 2048 && disp.d_ff == 512 && disp.n_experts == 256 &&
            (disp.kv == 4 || disp.kv == 5 || disp.kv == 6 || disp.kv == 8) &&
            compact::resident_window(n_tok, cap_groups) && disp.base_expert_bytes % 16 == 0 &&
            aligned(disp.base_layer_dev) && aligned(scratch) && aligned(sv.tok_xb) && aligned(sv.tok_isig) &&
            aligned(sv.h_gate) && aligned(sv.h_up) && aligned(sv.xb_grp) && aligned(sv.isig_grp) &&
            aligned(out_f32) && fits(0) && fits(1) && fits(2)) {
            const int cap = int(cap_groups), tokens = int(n_tok);
            const int gx = disp.d_ff/kTileRows, dx = disp.d_model/(4*kTileRows), sx = (nbc_ff+3)/4;
            const dim3 gu(gx, compact::workers(gx, cap)), dn(dx, compact::workers(dx, cap));
            const dim3 silu(sx, compact::workers(sx, cap));
            const auto launch = [&](auto tag) {
                constexpr int bits = decltype(tag)::value;
                mih1_compact_gu<bits><<<gu,128,0,st>>>(cap, tokens, disp, grp_ptr, grp_start, n_groups,
                    ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor);
                if (cudaGetLastError() != cudaSuccess) return 2;
                mih1_compact_silu<<<silu,128,0,st>>>(cap, tokens, sv.h_gate, sv.h_up, sv.h_act, false,
                    grp_start, n_groups, sv.xb_grp, sv.isig_grp, disp.d_ff, nbc_ff, max_slices);
                if (cudaGetLastError() != cudaSuccess) return 2;
                mih1_compact_down<bits><<<dn,128,0,st>>>(cap, tokens, disp, grp_ptr, grp_start, n_groups,
                    ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor);
                if (cudaGetLastError() != cudaSuccess) return 2;
                *compact_used = true;
                return 0;
            };
            switch (disp.kv) {
                case 4: return launch(std::integral_constant<int,4>{});
                case 5: return launch(std::integral_constant<int,5>{});
                case 6: return launch(std::integral_constant<int,6>{});
                case 8: return launch(std::integral_constant<int,8>{});
                default: return 1;
            }
        }
#endif
        // r90 Discovery A: Gate SMEM acc_s single-load strictly to PCIe/host-RAM offloaded layers (!disp.base_resident),
        // keeping the faster XOR-swizzled register kernel haro_mih_gu_2048x512_kernel<4/6,2> on 40/40 VRAM-resident layers
        // (0% SMEM regression on 40/40 ATH) while preserving +7.33% single-load speedup on offloaded layers!
        if (!disp.base_resident && haro_vortex_moe_union_on() && n_tok >= 5 &&
            (disp.kv == 4 || disp.kv == 5 || disp.kv == 6 || disp.kv == 8)) {
            if (g_vortex_moe_tally_dev != nullptr) {
                haro_vortex_moe_plan_tally_kernel<<<1, 32, 0, st>>>(grp_start, n_groups, g_vortex_moe_tally_dev, 1);
            }
            switch (disp.kv) {
                case 4: haro_vortex_mih_gu_union_singleload_kernel<4><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 5: haro_vortex_mih_gu_union_singleload_kernel<5><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 6: haro_vortex_mih_gu_union_singleload_kernel<6><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 8: haro_vortex_mih_gu_union_singleload_kernel<8><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                default: return 1;
            }
        } else if (haro::continuation::resident_shape(mih_ref, disp.base_resident, disp.kv == 4 || disp.kv == 5 || disp.kv == 6 || disp.kv == 8,
                                               disp.d_model, disp.d_ff, disp.res_tier, n_tok) &&
            disp.base_layer_dev && disp.base_expert_bytes % 16 == 0 &&
            aligned(disp.base_layer_dev) && aligned(scratch) && aligned(sv.tok_xb) && aligned(sv.tok_isig) &&
            aligned(sv.h_gate) && aligned(sv.h_up) && fits(0) && fits(1)) {
            switch (disp.kv) {
                case 4: haro_mih_gu_2048x512_kernel<4, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 5: haro_mih_gu_2048x512_kernel<5, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 6:
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
                    // Use the two halves together only after the native resident
                    // dispatch accepted the shape, window and reference setting.
                    exact_pair = v095k::exact(disp) && fits(2) && aligned(sv.xb_grp) &&
                                 aligned(sv.isig_grp) && aligned(out_f32);
                    if (exact_pair) {
                        v095_kv6_exact<true><<<guf_grid,128,0,st>>>(disp,grp_ptr,grp_start,n_groups,
                            ent_tok,sv.tok_xb,sv.tok_isig,sv.h_gate,sv.h_up,0,0);
                        haro::v095::trace("mih_kv6_gu_exact",n_tok,cap_groups);
                        break;
                    }
#endif
                    haro_mih_gu_2048x512_kernel<6, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 8: haro_mih_gu_2048x512_kernel<8, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                default: return 1;
            }
        } else if (!disp.base_resident && haro_vortex_moe_union_on() && n_tok >= 2 && (disp.kv == 5 || disp.kv == 6 || disp.kv == 8)) {
            if (g_vortex_moe_tally_dev != nullptr) {
                haro_vortex_moe_plan_tally_kernel<<<1, 32, 0, st>>>(grp_start, n_groups, g_vortex_moe_tally_dev, 1);
            }
            switch (disp.kv) {
                case 5: haro_vortex_mih_gu_union_singleload_kernel<5><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 6: haro_vortex_mih_gu_union_singleload_kernel<6><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 8: haro_vortex_mih_gu_union_singleload_kernel<8><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                default: return 1;
            }
        } else if (mih_sp_n16 && n_tok > 8) {
            switch (disp.kv) {
                case 4: mih_grp_fgemv2_gu_fused_kernel<4, 4><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 5: mih_grp_fgemv2_gu_fused_kernel<5, 4><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 6: mih_grp_fgemv2_gu_fused_kernel<6, 4><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 8: mih_grp_fgemv2_gu_fused_kernel<8, 4><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                default: return 1;
            }
        } else {
            switch (disp.kv) {
                case 4: mih_grp_fgemv2_gu_fused_kernel<4, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 5: mih_grp_fgemv2_gu_fused_kernel<5, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 6: mih_grp_fgemv2_gu_fused_kernel<6, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 8: mih_grp_fgemv2_gu_fused_kernel<8, 2><<<guf_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                default: return 1;
            }
        }
    } else {
        const dim3 gu_grid(static_cast<unsigned>((2 * disp.d_ff) / kTileRows),
                           static_cast<unsigned>(cap_groups), 1u);
        if (mih_sp_n16 && n_tok > 8) {
            switch (disp.kv) {
                case 4: mih_grp_fgemv2_gu_kernel<4, 4><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 5: mih_grp_fgemv2_gu_kernel<5, 4><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 6: mih_grp_fgemv2_gu_kernel<6, 4><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 8: mih_grp_fgemv2_gu_kernel<8, 4><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                default: return 1;
            }
        } else {
            switch (disp.kv) {
                case 4: mih_grp_fgemv2_gu_kernel<4, 2><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 5: mih_grp_fgemv2_gu_kernel<5, 2><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 6: mih_grp_fgemv2_gu_kernel<6, 2><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                case 8: mih_grp_fgemv2_gu_kernel<8, 2><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
                default: return 1;
            }
        }
    }

    // 2b. Optional fused residual Gate + Up FP32 add (single-pass grid.z=1 across all cnt tokens!)
    if (aux != nullptr) {
        if (cudaStreamWaitEvent(st, aux->join, 0) != cudaSuccess) return 2;
    } else if (v2_gu) {
        const unsigned g = v2_persistent_grid(cap_groups * ((2 * disp.d_ff) / kV2GuItemRows));
        const int abl = (v2_dec == 2) ? mih_v3_abl() : 0;   // D2 diagnostics / candidates (bench, sequential)
        if (mih_v3_tc()) {   // D2 v3 (opt-in, not bit-exact)
            const dim3 tcgrid(static_cast<unsigned>((2 * disp.d_ff) / kTcGuRows), static_cast<unsigned>(cap_groups), 1u);
            switch (mih_v3_tc_minb()) {
            case 4: mih_grp_res2_gu_tc_kernel<true, 4><<<tcgrid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            case 8: mih_grp_res2_gu_tc_kernel<true, 8><<<tcgrid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            default: mih_grp_res2_gu_tc_kernel<true, 6><<<tcgrid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            }
        } else if (abl != 0) {
            switch (abl) {
                case 1: mih_grp_res2_gu_v2_kernel<true, 2, 0, 1><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
                case 2: mih_grp_res2_gu_v2_kernel<true, 2, 0, 2><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
                case 3: mih_grp_res2_gu_v2_kernel<true, 2, 0, 3><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
                default: mih_grp_res2_gu_v2_kernel<true, 2, 0, 4><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            }
        } else
        switch (v2_dec) {
            case 2: mih_grp_res2_gu_v2_kernel<true, 2><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32,
                                                                           sv.h_gate, sv.h_up); break;
            case 1: mih_grp_res2_gu_v2_kernel<true, 1><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32,
                                                                           sv.h_gate, sv.h_up); break;
            default: mih_grp_res2_gu_v2_kernel<true, 0><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32,
                                                                            sv.h_gate, sv.h_up); break;
        }
    } else if (has_res) {
        const dim3 rgu_grid(static_cast<unsigned>((2 * disp.d_ff + 3) / 4),
                            static_cast<unsigned>(cap_groups), 1u);
        switch (disp.res_tier) {
            case 1: mih_grp_res_gu_add_kernel<1><<<rgu_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            case 2: mih_grp_res_gu_add_kernel<2><<<rgu_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            case 3: mih_grp_res_gu_add_kernel<3><<<rgu_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            default: break;
        }
    }

    // 3. Fused SiLU(H_gate) * H_up + pure-FP32 warp-shuffle Hadamard-128 -> xb_grp (4 cb/CTA, 32x fewer CTAs!)
    if (aux != nullptr) {
        mih_grp_silu_rot_h_v2_kernel<<<dim3(static_cast<unsigned>((nbc_ff + 3) / 4), static_cast<unsigned>(cap_groups)), 128, 0, st>>>(
            sv.h_gate, sv.h_up, sv.h_gate_r, sv.h_up_r, sv.h_act, has_res, grp_start, n_groups, sv.xb_grp, sv.isig_grp,
            disp.d_ff, nbc_ff, max_slices);
    } else {
        mih_grp_silu_rot_h_kernel<<<dim3(static_cast<unsigned>((nbc_ff + 3) / 4), static_cast<unsigned>(cap_groups)), 128, 0, st>>>(
            sv.h_gate, sv.h_up, sv.h_act, has_res, grp_start, n_groups, sv.xb_grp, sv.isig_grp,
            disp.d_ff, nbc_ff, max_slices);
    }

    // v2f: with the overlap on and the 4-tile base down (which writes out with '='), the residual down runs on the
    // aux stream into out_r beside base down; one add kernel then applies the reference's single fadd per value.
    const bool v2_dn = has_res && res_v2 && disp.res_tier == 2 && disp.d_ff == 512 && (disp.d_model % kV2DnItemRows) == 0;
    const bool v2_dn_ovl = v2_dn && aux != nullptr && v2_down_overlap_on() && mih_fused_gu_down4 &&
                           (disp.d_model % (4 * kTileRows)) == 0 && (disp.d_model % 4) == 0 && sv.out_r != nullptr;
    if (v2_dn_ovl) {
        if (cudaEventRecord(aux->fork, st) != cudaSuccess || cudaStreamWaitEvent(aux->s, aux->fork, 0) != cudaSuccess) return 2;
        const unsigned g = v2_persistent_grid(cap_groups * (disp.d_model / kV2DnItemRows));
        if (mih_v3_tc_down() && (disp.d_model % (kTcDnWarps * kTcGuRows)) == 0) {   // D2 v3 (opt-in, not bit-exact)
            const dim3 tcgrid(static_cast<unsigned>(disp.d_model / (kTcDnWarps * kTcGuRows)), static_cast<unsigned>(cap_groups), 1u);
            switch (mih_v3_tc_minb()) {
            case 4: mih_grp_res2_down512_tc_kernel<true, 4><<<tcgrid, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, sv.out_r); break;
            case 8: mih_grp_res2_down512_tc_kernel<true, 8><<<tcgrid, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, sv.out_r); break;
            default: mih_grp_res2_down512_tc_kernel<true, 6><<<tcgrid, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, sv.out_r); break;
            }
        } else
        switch (v2_dec) {
            case 2: mih_grp_res2_down512_v2_kernel<2, true><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, sv.out_r); break;
            case 1: mih_grp_res2_down512_v2_kernel<1, true><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, sv.out_r); break;
            default: mih_grp_res2_down512_v2_kernel<0, true><<<g, 128, 0, aux->s>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, sv.out_r); break;
        }
        if (cudaEventRecord(aux->join, aux->s) != cudaSuccess) return 2;
    }

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    if (!exact_pair && haro::v095::mih_requested() && !haro::v095::mih_on())
        haro::v095::trace("mih_native_fallback",n_tok,disp.kv);
#endif
    // 4. Grouped Down TQT-c2 fgemv2 TC -> out_f32[ent_dst[e]] (4-tile pipelined w/ xb reuse when cnt<=4!)
    if (mih_fused_gu_down4 && disp.d_ff == 512 && (disp.d_model % (4 * kTileRows)) == 0) {
        const dim3 dn4_grid(static_cast<unsigned>(disp.d_model / (4 * kTileRows)),
                            static_cast<unsigned>(cap_groups), 1u);
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
        if (reuse778 && !exact_pair && nbc_ff==4) {
            call778(256,int(n_tok),int(disp.kv),{uintptr_t(st),uintptr_t(grp_ptr),uintptr_t(grp_start),
                uintptr_t(n_groups),uintptr_t(ent_dst),uintptr_t(sv.xb_grp),uintptr_t(sv.isig_grp),
                uintptr_t(out_f32),uintptr_t(nbc_ff),uintptr_t(max_slices),uintptr_t(cap_groups),
                uintptr_t(disp.base_layer_dev),uintptr_t(disp.base_expert_bytes)});
            switch (disp.kv) {
            case 4: downReuse778<4><<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 5: downReuse778<5><<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 6:
                        if (haro::w9::policy().down) {
                            if (max_slices<1 || !disp.base_resident || disp.d_model!=2048 ||
                                disp.base_expert_bytes!=3ull*(6*65536+16384)) return 1;
                down6Mask812<<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor);
                            haro::w9::witness(haro::w9::Down,int(n_tok),st);
                            break;
                        }
                downReuse778<6><<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            default: return 1;
            }
        } else
#endif
        switch (disp.kv) {
            case 4: mih_grp_fgemv2_down_4tile_kernel<4><<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 5: mih_grp_fgemv2_down_4tile_kernel<5><<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 6:
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
                if (exact_pair) {
                    v095_kv6_exact<false><<<dn4_grid,128,0,st>>>(disp,grp_ptr,grp_start,n_groups,
                        ent_dst,sv.xb_grp,sv.isig_grp,out_f32,nullptr,nbc_ff,max_slices);
                    haro::v095::trace("mih_kv6_down_exact",n_tok,cap_groups);
                    break;
                }
#endif
                mih_grp_fgemv2_down_4tile_kernel<6><<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 8: mih_grp_fgemv2_down_4tile_kernel<8><<<dn4_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            default: return 1;
        }
    } else if (disp.d_ff == 512 && (disp.d_model % (2 * kTileRows)) == 0) {
        const dim3 dn2_grid(static_cast<unsigned>(disp.d_model / (2 * kTileRows)),
                            static_cast<unsigned>(cap_groups), 1u);
        switch (disp.kv) {
            case 4: mih_grp_fgemv2_down_2tile_kernel<4><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 5: mih_grp_fgemv2_down_2tile_kernel<5><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 6: mih_grp_fgemv2_down_2tile_kernel<6><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 8: mih_grp_fgemv2_down_2tile_kernel<8><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            default: return 1;
        }
    } else {
        const dim3 dn_grid(static_cast<unsigned>(disp.d_model / kTileRows),
                           static_cast<unsigned>(cap_groups), static_cast<unsigned>(max_slices));
        switch (disp.kv) {
            case 4: mih_grp_fgemv2_down_kernel<4><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 5: mih_grp_fgemv2_down_kernel<5><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 6: mih_grp_fgemv2_down_kernel<6><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 8: mih_grp_fgemv2_down_kernel<8><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            default: return 1;
        }
    }

    // 4b. Optional grouped Residual Down FP32 add (half-warp 8 rows/CTA coalesced uint2 for RES2-LM d_ff==512!)
    if (has_res) {
        if (v2_dn_ovl) {
            if (cudaStreamWaitEvent(st, aux->join, 0) != cudaSuccess) return 2;
            const int64_t q = cap_groups * (disp.d_model / 4);   // cap_groups == cap entries (n_tok * K)
            const unsigned g = static_cast<unsigned>(std::max<int64_t>(1, std::min<int64_t>((q + 255) / 256, 82 * 8)));
            mih_grp_v2_out_add_kernel<<<g, 256, 0, st>>>(grp_start, n_groups, ent_dst, sv.out_r, out_f32, disp.d_model);
        } else if (v2_dn) {
            const unsigned g = v2_persistent_grid(cap_groups * (disp.d_model / kV2DnItemRows));
            if (mih_v3_tc_down() && (disp.d_model % (kTcDnWarps * kTcGuRows)) == 0) {   // D2 v3 (opt-in, not bit-exact)
                const dim3 tcgrid(static_cast<unsigned>(disp.d_model / (kTcDnWarps * kTcGuRows)), static_cast<unsigned>(cap_groups), 1u);
                switch (mih_v3_tc_minb()) {
                case 4: mih_grp_res2_down512_tc_kernel<false, 4><<<tcgrid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                case 8: mih_grp_res2_down512_tc_kernel<false, 8><<<tcgrid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                default: mih_grp_res2_down512_tc_kernel<false, 6><<<tcgrid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                }
            } else
            switch (v2_dec) {
                case 2: mih_grp_res2_down512_v2_kernel<2, false><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                case 1: mih_grp_res2_down512_v2_kernel<1, false><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                default: mih_grp_res2_down512_v2_kernel<0, false><<<g, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
            }
        } else if (disp.res_tier == 2 && disp.d_ff == 512) {
            const dim3 rdn2_grid(static_cast<unsigned>((disp.d_model + 7) / 8),
                                 static_cast<unsigned>(cap_groups), 1u);
            mih_grp_res2_down512_add_kernel<<<rdn2_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32);
        } else {
            const dim3 rdn_grid(static_cast<unsigned>((disp.d_model + 3) / 4),
                                static_cast<unsigned>(cap_groups), 1u);
            switch (disp.res_tier) {
                case 1: mih_grp_res_down_add_kernel<1><<<rdn_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                case 2: mih_grp_res_down_add_kernel<2><<<rdn_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                case 3: mih_grp_res_down_add_kernel<3><<<rdn_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                default: break;
            }
        }
    }

    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int mih_expert_grouped_cuda(const MihLayerDispatch& disp,
                            const unsigned long long* grp_ptr,
                            const int32_t* grp_start,
                            const int32_t* n_groups,
                            const int32_t* ent_dst,
                            const int32_t* ent_tok,
                            int64_t cap_groups,
                            int64_t n_tok,
                            const float* x_f32,
                            void* scratch,
                            float* out_f32,
                            void* stream) {
    return mih_expert_grouped_impl(disp, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, n_tok, x_f32, scratch,
                                   out_f32, stream, false);
}

int mih_expert_compact_cuda(const MihLayerDispatch& disp,
                            const unsigned long long* grp_ptr,
                            const int32_t* grp_start,
                            const int32_t* n_groups,
                            const int32_t* ent_dst,
                            const int32_t* ent_tok,
                            int64_t cap_groups,
                            int64_t n_tok,
                            const float* x_f32,
                            void* scratch,
                            float* out_f32,
                            void* stream, bool v2, bool& used) {
    used = false;
    return mih_expert_grouped_impl(disp, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, n_tok, x_f32, scratch,
                                   out_f32, stream, v2, &used);
}

bool haro_mih_grouped_v2_on() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("HARO_MIH_GROUPED_V2");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

void haro_vortex_moe_union_set(bool on) noexcept {
    g_vortex_moe_union_flag.store(on ? 1 : 0, std::memory_order_relaxed);
    if (on && g_vortex_moe_tally_dev == nullptr) {
        if (cudaMalloc(&g_vortex_moe_tally_dev, 4u * sizeof(unsigned long long)) == cudaSuccess) {
            cudaMemset(g_vortex_moe_tally_dev, 0, 4u * sizeof(unsigned long long));
        } else {
            (void) cudaGetLastError();
            g_vortex_moe_tally_dev = nullptr;
        }
    }
}

bool haro_vortex_moe_union_on() noexcept {
    int v = g_vortex_moe_union_flag.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("HARO_VORTEX_MOE_UNION");
        v = (e != nullptr && e[0] != '\0' && std::atoi(e) != 0) ? 1 : 0;
        g_vortex_moe_union_flag.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void haro_vortex_moe_tally_reset() noexcept {
    if (g_vortex_moe_tally_dev != nullptr) {
        cudaMemset(g_vortex_moe_tally_dev, 0, 4u * sizeof(unsigned long long));
    }
}

void haro_l2_evict_first_set(bool on) noexcept {
    g_haro_l2_evict_first_flag.store(on ? 1 : 0, std::memory_order_relaxed);
}

bool haro_l2_evict_first_on() noexcept {
    int v = g_haro_l2_evict_first_flag.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("HARO_L2_PIN_MIB");
        v = (e != nullptr && e[0] != '\0' && std::atoll(e) > 0) ? 1 : 0;
        g_haro_l2_evict_first_flag.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void haro_widem_dense_set(bool on) noexcept {
    g_haro_widem_dense_flag.store(on ? 1 : 0, std::memory_order_relaxed);
}

bool haro_widem_dense_on() noexcept {
    int v = g_haro_widem_dense_flag.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("HARO_WIDEM_DENSE");
        v = (e != nullptr && e[0] != '\0' && std::atoi(e) != 0) ? 1 : 0;
        g_haro_widem_dense_flag.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

VortexMoeTally haro_vortex_moe_tally_read() noexcept {
    VortexMoeTally out{};
    if (g_vortex_moe_tally_dev == nullptr) return out;
    unsigned long long host[4] = {0ull, 0ull, 0ull, 0ull};
    if (cudaMemcpy(host, g_vortex_moe_tally_dev, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess) {
        out.raw_entries = static_cast<uint64_t>(host[0]);
        out.unique_groups = static_cast<uint64_t>(host[1]);
        out.multi_slice_groups = static_cast<uint64_t>(host[2]);
        out.weight_reloads_saved = static_cast<uint64_t>(host[3]);
    } else {
        (void) cudaGetLastError();
    }
    return out;
}

int mih_expert_grouped_v2_prepare() {
    return v2_aux_get(nullptr, true) != nullptr ? 0 : 1;
}

// Part B (D2): v2 = the same pass with the v2 residual kernels (bit-identical outputs, see above).
int mih_expert_grouped_v2_cuda(const MihLayerDispatch& disp,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int64_t cap_groups,
                               int64_t n_tok,
                               const float* x_f32,
                               void* scratch,
                               float* out_f32,
                               void* stream,Choice800 choice,const int32_t* ids,uint32_t* fault) {
    return mih_expert_grouped_impl(disp, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, n_tok, x_f32, scratch,
                                   out_f32, stream, true,nullptr,choice,ids,fault);
}

__global__ void mih_accumulate_expert_hits_kernel(const int32_t* __restrict__ ids, int n_entries,
                                                  int n_experts, unsigned long long* __restrict__ layer_hits_dev) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_entries) return;
    const int e = ids[idx];
    if (e >= 0 && e < n_experts) {
        atomicAdd(layer_hits_dev + e, 1ULL);
    }
}

size_t mih_expert_grouped_exact_scratch_bytes(int64_t n_tok, int64_t n_groups_host,
                                              int64_t max_cnt_host, int64_t n_entries,
                                              int64_t d_model, int64_t d_ff) noexcept {
    const int64_t max_slices = (max_cnt_host + 3) / 4;
    const int64_t nbc_in = d_model / kBlk;
    const int64_t nbc_ff = d_ff / kBlk;
    uint64_t off = 0;
    auto add = [&](uint64_t bytes) { off = align256(off) + bytes; };
    add(static_cast<uint64_t>(n_tok * nbc_in * 2 * kBlk) * sizeof(uint16_t));
    add(static_cast<uint64_t>(n_tok * nbc_in) * sizeof(float));
    add(static_cast<uint64_t>(n_groups_host * max_slices * nbc_ff * 8 * kBlk) * sizeof(uint16_t));
    add(static_cast<uint64_t>(n_groups_host * max_slices * 4 * nbc_ff) * sizeof(float));
    add(static_cast<uint64_t>(n_entries * d_ff) * sizeof(float));
    add(static_cast<uint64_t>(n_entries * d_ff) * sizeof(float));
    add(static_cast<uint64_t>(n_entries * d_ff) * sizeof(float));
    return static_cast<size_t>(align256(off));
}

int mih_expert_grouped_exact_cuda(const MihLayerDispatch& disp,
                                  const unsigned long long* grp_ptr,
                                  const int32_t* grp_start,
                                  const int32_t* n_groups,
                                  const int32_t* ent_dst,
                                  const int32_t* ent_tok,
                                  int64_t n_groups_host,
                                  int64_t max_cnt_host,
                                  int64_t n_entries,
                                  int64_t n_tok,
                                  const float* x_f32,
                                  void* scratch,
                                  float* out_f32,
                                  void* stream) {
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !ent_tok || !x_f32 || !scratch || !out_f32) return 1;
    if (n_tok <= 0 || n_groups_host <= 0 || max_cnt_host <= 0 || n_entries <= 0 ||
        (disp.d_model % 512) != 0 || (disp.d_ff % 512) != 0) return 1;

    const auto st = reinterpret_cast<cudaStream_t>(stream);
    const int max_slices = static_cast<int>((max_cnt_host + 3) / 4);
    const int nbc_in = disp.d_model / kBlk;
    const int nbc_ff = disp.d_ff / kBlk;

    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> uint8_t* {
        off = align256(off);
        uint8_t* p = reinterpret_cast<uint8_t*>(scratch) + off;
        off += bytes;
        return p;
    };
    GroupedScratchView sv{};
    sv.tok_xb   = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(n_tok * nbc_in * 2 * kBlk) * sizeof(uint16_t)));
    sv.tok_isig = reinterpret_cast<float*>(take(static_cast<uint64_t>(n_tok * nbc_in) * sizeof(float)));
    sv.xb_grp   = reinterpret_cast<uint16_t*>(take(static_cast<uint64_t>(n_groups_host * max_slices * nbc_ff * 8 * kBlk) * sizeof(uint16_t)));
    sv.isig_grp = reinterpret_cast<float*>(take(static_cast<uint64_t>(n_groups_host * max_slices * 4 * nbc_ff) * sizeof(float)));
    sv.h_gate   = reinterpret_cast<float*>(take(static_cast<uint64_t>(n_entries * disp.d_ff) * sizeof(float)));
    sv.h_up     = reinterpret_cast<float*>(take(static_cast<uint64_t>(n_entries * disp.d_ff) * sizeof(float)));
    sv.h_act    = reinterpret_cast<float*>(take(static_cast<uint64_t>(n_entries * disp.d_ff) * sizeof(float)));

    if (disp.is_5trit && disp.res_tier == 0) {
        return launch_mih5_expert_grouped(disp, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, n_groups_host, n_tok, x_f32, sv, out_f32, st);
    }

    const bool has_res = (disp.res_tier >= 1 && disp.res_tier <= 3 &&
                          (disp.res_expert_ptrs != nullptr || disp.res_layer_dev != nullptr));
    const Centroids8 C = load_centroids(disp.res_tier, disp.centroids);

    // Identical gv-tqt-r2 grouped kernels (direct tok_xb gather, zero pack_xb, 2-tile Down, coalesced RES2-LM)
    mih_grp_rotate_tokens_kernel<<<dim3(static_cast<unsigned>((nbc_in + 3) / 4), static_cast<unsigned>(n_tok)), 128, 0, st>>>(
        x_f32, sv.tok_xb, sv.tok_isig, disp.d_model, static_cast<int>(n_tok));

    const dim3 gu_grid(static_cast<unsigned>((2 * disp.d_ff) / kTileRows),
                       static_cast<unsigned>(n_groups_host), 1u);
    switch (disp.kv) {
        case 4: mih_grp_fgemv2_gu_kernel<4><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
        case 5: mih_grp_fgemv2_gu_kernel<5><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
        case 6: mih_grp_fgemv2_gu_kernel<6><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
        case 8: mih_grp_fgemv2_gu_kernel<8><<<gu_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_tok, sv.tok_xb, sv.tok_isig, sv.h_gate, sv.h_up, kHMask, kHXor); break;
        default: return 1;
    }

    if (has_res) {
        const dim3 rgu_grid(static_cast<unsigned>((2 * disp.d_ff + 3) / 4),
                            static_cast<unsigned>(n_groups_host), 1u);
        switch (disp.res_tier) {
            case 1: mih_grp_res_gu_add_kernel<1><<<rgu_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            case 2: mih_grp_res_gu_add_kernel<2><<<rgu_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            case 3: mih_grp_res_gu_add_kernel<3><<<rgu_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_tok, x_f32, sv.h_gate, sv.h_up); break;
            default: break;
        }
    }

    mih_grp_silu_rot_h_kernel<<<dim3(static_cast<unsigned>((nbc_ff + 3) / 4), static_cast<unsigned>(n_groups_host)), 128, 0, st>>>(
        sv.h_gate, sv.h_up, sv.h_act, has_res, grp_start, n_groups, sv.xb_grp, sv.isig_grp,
        disp.d_ff, nbc_ff, max_slices);

    if (disp.d_ff == 512 && (disp.d_model % (2 * kTileRows)) == 0) {
        const dim3 dn2_grid(static_cast<unsigned>(disp.d_model / (2 * kTileRows)),
                            static_cast<unsigned>(n_groups_host), 1u);
        switch (disp.kv) {
            case 4: mih_grp_fgemv2_down_2tile_kernel<4><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 5: mih_grp_fgemv2_down_2tile_kernel<5><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 6: mih_grp_fgemv2_down_2tile_kernel<6><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 8: mih_grp_fgemv2_down_2tile_kernel<8><<<dn2_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            default: return 1;
        }
    } else {
        const dim3 dn_grid(static_cast<unsigned>(disp.d_model / kTileRows),
                           static_cast<unsigned>(n_groups_host), static_cast<unsigned>(max_slices));
        switch (disp.kv) {
            case 4: mih_grp_fgemv2_down_kernel<4><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 5: mih_grp_fgemv2_down_kernel<5><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 6: mih_grp_fgemv2_down_kernel<6><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            case 8: mih_grp_fgemv2_down_kernel<8><<<dn_grid, 128, 0, st>>>(disp, grp_ptr, grp_start, n_groups, ent_dst, sv.xb_grp, sv.isig_grp, out_f32, nbc_ff, max_slices, kHMask, kHXor); break;
            default: return 1;
        }
    }

    if (has_res) {
        if (disp.res_tier == 2 && disp.d_ff == 512) {
            const dim3 rdn2_grid(static_cast<unsigned>((disp.d_model + 7) / 8),
                                 static_cast<unsigned>(n_groups_host), 1u);
            mih_grp_res2_down512_add_kernel<<<rdn2_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32);
        } else {
            const dim3 rdn_grid(static_cast<unsigned>((disp.d_model + 3) / 4),
                                static_cast<unsigned>(n_groups_host), 1u);
            switch (disp.res_tier) {
                case 1: mih_grp_res_down_add_kernel<1><<<rdn_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                case 2: mih_grp_res_down_add_kernel<2><<<rdn_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                case 3: mih_grp_res_down_add_kernel<3><<<rdn_grid, 128, 0, st>>>(disp, C, grp_ptr, grp_start, n_groups, ent_dst, sv.h_act, out_f32); break;
                default: break;
            }
        }
    }

    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int mih_accumulate_expert_hits_cuda(const int32_t* ids, int n_entries, int n_experts,
                                    unsigned long long* layer_hits_dev, void* stream) {
    if (!ids || !layer_hits_dev || n_entries <= 0 || n_experts <= 0) return 0;
    const unsigned grid = static_cast<unsigned>((n_entries + 127) / 128);
    mih_accumulate_expert_hits_kernel<<<grid, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        ids, n_entries, n_experts, layer_hits_dev);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

size_t mih_matvec_scratch_bytes(int ntok, int cols) noexcept {
    const int nslices = (ntok + 3) / 4;
    const int nbc = cols / kBlk;
    const uint64_t xb_b = align256(static_cast<uint64_t>(nslices) * static_cast<uint64_t>(nbc) * 8u * kBlk * sizeof(uint16_t));
    const uint64_t is_b = align256(static_cast<uint64_t>(nslices) * 4u * static_cast<uint64_t>(nbc) * sizeof(float));
    return static_cast<size_t>(xb_b + is_b);
}

int mih_matvec_cuda(int kv, int res_tier,
                    const uint8_t* tqt_codes, const uint16_t* tqt_scales,
                    const uint8_t* res_codes, const uint16_t* res_scales,
                    const float* centroids_host,
                    const float* x_f32, float* y_f32,
                    int rows, int cols, int ntok,
                    void* scratch, void* stream) {
    if (!tqt_codes || !tqt_scales || !x_f32 || !y_f32 || !scratch) return 1;
    if (rows <= 0 || (rows % kTileRows) != 0 || cols < 512 || (cols % 512) != 0 || ntok < 1) return 1;
    if (res_tier != 0 && (!res_codes || !res_scales)) return 1;

    const auto st = reinterpret_cast<cudaStream_t>(stream);
    const int nslices = (ntok + 3) / 4;
    const int nbc = cols / kBlk;
    const uint64_t xb_b = align256(static_cast<uint64_t>(nslices) * static_cast<uint64_t>(nbc) * 8u * kBlk * sizeof(uint16_t));
    uint16_t* xb = reinterpret_cast<uint16_t*>(scratch);
    float* isig = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + xb_b);

    mih_rotate_slices_kernel<<<dim3(static_cast<unsigned>(nbc), 4u, static_cast<unsigned>(nslices)), 128, 0, st>>>(
        x_f32, xb, isig, cols, ntok);

    const dim3 tc_grid(static_cast<unsigned>(rows / kTileRows), 1u, static_cast<unsigned>(nslices));
    switch (kv) {
        case 4: mih_fgemv2_tc_slices_kernel<4><<<tc_grid, 128, 0, st>>>(tqt_codes, tqt_scales, xb, isig, y_f32, rows, cols, ntok, kHMask, kHXor); break;
        case 5: mih_fgemv2_tc_slices_kernel<5><<<tc_grid, 128, 0, st>>>(tqt_codes, tqt_scales, xb, isig, y_f32, rows, cols, ntok, kHMask, kHXor); break;
        case 6: mih_fgemv2_tc_slices_kernel<6><<<tc_grid, 128, 0, st>>>(tqt_codes, tqt_scales, xb, isig, y_f32, rows, cols, ntok, kHMask, kHXor); break;
        case 8: mih_fgemv2_tc_slices_kernel<8><<<tc_grid, 128, 0, st>>>(tqt_codes, tqt_scales, xb, isig, y_f32, rows, cols, ntok, kHMask, kHXor); break;
        default: return 1;
    }

    if (res_tier >= 1 && res_tier <= 3) {
        const Centroids8 C = load_centroids(res_tier, centroids_host);
        const dim3 r_grid(static_cast<unsigned>((rows + 3) / 4), 1u, 1u);
        switch (res_tier) {
            case 1: mih_res_gemv_add_slices_kernel<1><<<r_grid, 128, 0, st>>>(res_codes, res_scales, C, x_f32, y_f32, rows, cols, ntok); break;
            case 2: mih_res_gemv_add_slices_kernel<2><<<r_grid, 128, 0, st>>>(res_codes, res_scales, C, x_f32, y_f32, rows, cols, ntok); break;
            case 3: mih_res_gemv_add_slices_kernel<3><<<r_grid, 128, 0, st>>>(res_codes, res_scales, C, x_f32, y_f32, rows, cols, ntok); break;
            default: break;
        }
    }

    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int mih_decode_role_f32_cuda(int kv, int res_tier,
                             const uint8_t* tqt_codes, const uint16_t* tqt_scales,
                             const uint8_t* res_codes, const uint16_t* res_scales,
                             const float* centroids_host,
                             int rows, int cols, float* out_f32, void* stream) {
    return launch_decode<kDecOutF32>(kv, res_tier, tqt_codes, tqt_scales, res_codes, res_scales,
                                     centroids_host, rows, cols, 1u, 0u, out_f32, stream);
}

int mih_decode_role_f16_cuda(int kv, int res_tier,
                             const uint8_t* tqt_codes, const uint16_t* tqt_scales,
                             const uint8_t* res_codes, const uint16_t* res_scales,
                             const float* centroids_host,
                             int rows, int cols, uint16_t* out_f16, void* stream) {
    return launch_decode<kDecOutF16>(kv, res_tier, tqt_codes, tqt_scales, res_codes, res_scales,
                                     centroids_host, rows, cols, 1u, 0u, out_f16, stream);
}

int mih_decode_gu_interleaved_f16_cuda(const MihLayerDispatch& disp, int expert_idx,
                                       uint16_t* out_gu_f16, void* stream, uint64_t resolved) {
    if (!disp.base_layer_dev || !out_gu_f16 || expert_idx < 0 || expert_idx >= disp.n_experts) return 1;
    if (resolved && (disp.res_tier || (disp.kv!=5 && disp.kv!=6) || disp.is_5trit || (resolved&255u) ||
                     !disp.base_expert_bytes || resolved>UINT64_MAX-disp.base_expert_bytes)) return 1;
    const uint8_t* eb = resolved ? reinterpret_cast<const uint8_t*>(resolved)
                                 : disp.base_layer_dev + static_cast<uint64_t>(expert_idx) * disp.base_expert_bytes;
    const uint8_t* er = nullptr;
    if (disp.res_tier >= 1 && disp.res_tier <= 3) {
        if (disp.res_expert_ptrs_host != nullptr) {
            er = disp.res_expert_ptrs_host[expert_idx];
        } else if (disp.res_layer_dev != nullptr) {
            er = disp.res_layer_dev + static_cast<uint64_t>(expert_idx) * disp.res_expert_bytes;
        }
    }
    const int rt = (er != nullptr) ? disp.res_tier : 0;
    const uint64_t nblk64 = (static_cast<uint64_t>(disp.d_ff) * static_cast<uint64_t>(disp.d_model)) / kBlk;
    if (nblk64 == 0u || (nblk64 % kDecChunk) != 0u || (disp.d_model % kBlk) != 0) return 1;
    const Centroids8 C = load_centroids(rt, disp.centroids);
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    const uint32_t nb = static_cast<uint32_t>(nblk64);
    const uint8_t* c0 = eb + disp.base_codes_off[0];
    const uint16_t* s0 = reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[0]);
    const uint8_t* rc0 = er ? (er + disp.res_codes_off[0]) : nullptr;
    const uint16_t* rs0 = er ? reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[0]) : nullptr;
    const uint8_t* c1 = eb + disp.base_codes_off[1];
    const uint16_t* s1 = reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[1]);
    if (disp.is_5trit && rt == 0) {
        mih5_decode_f16_kernel<<<dim3(static_cast<unsigned>(disp.d_ff), 2u, 1u), 128, 0, st>>>(
            c0, s0, c1, s1, disp.d_ff, disp.d_model, 2, out_gu_f16);
        return cudaGetLastError() == cudaSuccess ? 0 : 2;
    }
    const uint8_t* rc1 = er ? (er + disp.res_codes_off[1]) : nullptr;
    const uint16_t* rs1 = er ? reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[1]) : nullptr;

    // Fused 1-launch Gate+Up interleaved FP16 decode (`grid.y = 2`)
    switch (disp.kv) {
        case 4: dispatch_decode_gu_fused<4>(rt, c0, s0, rc0, rs0, c1, s1, rc1, rs1, C, nb, (uint32_t)disp.d_model, out_gu_f16, st); break;
        case 5: dispatch_decode_gu_fused<5>(rt, c0, s0, rc0, rs0, c1, s1, rc1, rs1, C, nb, (uint32_t)disp.d_model, out_gu_f16, st); break;
        case 6: dispatch_decode_gu_fused<6>(rt, c0, s0, rc0, rs0, c1, s1, rc1, rs1, C, nb, (uint32_t)disp.d_model, out_gu_f16, st); break;
        case 8: dispatch_decode_gu_fused<8>(rt, c0, s0, rc0, rs0, c1, s1, rc1, rs1, C, nb, (uint32_t)disp.d_model, out_gu_f16, st); break;
        default: return 1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int mih_decode_down_f16_cuda(const MihLayerDispatch& disp, int expert_idx,
                             uint16_t* out_d_f16, void* stream, uint64_t resolved) {
    if (!disp.base_layer_dev || !out_d_f16 || expert_idx < 0 || expert_idx >= disp.n_experts) return 1;
    if (resolved && (disp.res_tier || (disp.kv!=5 && disp.kv!=6) || disp.is_5trit || (resolved&255u) ||
                     !disp.base_expert_bytes || resolved>UINT64_MAX-disp.base_expert_bytes)) return 1;
    const uint8_t* eb = resolved ? reinterpret_cast<const uint8_t*>(resolved)
                                 : disp.base_layer_dev + static_cast<uint64_t>(expert_idx) * disp.base_expert_bytes;
    const uint8_t* er = nullptr;
    if (disp.res_tier >= 1 && disp.res_tier <= 3) {
        if (disp.res_expert_ptrs_host != nullptr) {
            er = disp.res_expert_ptrs_host[expert_idx];
        } else if (disp.res_layer_dev != nullptr) {
            er = disp.res_layer_dev + static_cast<uint64_t>(expert_idx) * disp.res_expert_bytes;
        }
    }
    const int rt = (er != nullptr) ? disp.res_tier : 0;
    if (disp.is_5trit && rt == 0) {
        const auto st = reinterpret_cast<cudaStream_t>(stream);
        mih5_decode_f16_kernel<<<dim3(static_cast<unsigned>(disp.d_model), 1u, 1u), 128, 0, st>>>(
            eb + disp.base_codes_off[2], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[2]),
            nullptr, nullptr, disp.d_model, disp.d_ff, 1, out_d_f16);
        return cudaGetLastError() == cudaSuccess ? 0 : 2;
    }
    return launch_decode<kDecOutF16>(
        disp.kv, rt,
        eb + disp.base_codes_off[2], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[2]),
        er ? (er + disp.res_codes_off[2]) : nullptr, er ? reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[2]) : nullptr,
        disp.centroids, disp.d_model, disp.d_ff, 1u, 0u, out_d_f16, stream);
}

int mih_encode_tqt_c2_cuda(int kv, int n_cand, const float* d_w_f32, int64_t n_blocks,
                           uint8_t* d_codes, uint16_t* d_scales, double* d_sse_out, void* stream) {
    if (n_blocks < 0 || (n_blocks > 0 && (!d_w_f32 || !d_codes || !d_scales)) || n_cand < 1 || n_cand > 5) return 1;
    if (n_blocks == 0) return 0;
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    switch (kv) {
        case 4: return launch_tqt_encode<4>(n_cand, d_w_f32, n_blocks, d_codes, d_scales, d_sse_out, st);
        case 5: return launch_tqt_encode<5>(n_cand, d_w_f32, n_blocks, d_codes, d_scales, d_sse_out, st);
        case 6: return launch_tqt_encode<6>(n_cand, d_w_f32, n_blocks, d_codes, d_scales, d_sse_out, st);
        default: return 1;
    }
}

int mih_encode_res_lm_cuda(int res_tier, const float* d_r_f32, int64_t n_elems,
                           uint8_t* d_res_codes, uint16_t* d_res_scales,
                           double* d_sse_out, void* stream) {
    if (res_tier < 1 || res_tier > 3 || !d_r_f32 || !d_res_codes || !d_res_scales || n_elems <= 0 || (n_elems % kResGroup) != 0)
        return 1;
    const int64_t n_groups = n_elems / kResGroup;
    const unsigned grid = static_cast<unsigned>((n_groups + 127) / 128);
    const Centroids8 C = load_centroids(res_tier, nullptr);
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    switch (res_tier) {
        case 1: mih_encode_res_lm_kernel<1><<<grid, 128, 0, st>>>(d_r_f32, n_groups, C, d_res_codes, d_res_scales, d_sse_out); break;
        case 2: mih_encode_res_lm_kernel<2><<<grid, 128, 0, st>>>(d_r_f32, n_groups, C, d_res_codes, d_res_scales, d_sse_out); break;
        case 3: mih_encode_res_lm_kernel<3><<<grid, 128, 0, st>>>(d_r_f32, n_groups, C, d_res_codes, d_res_scales, d_sse_out); break;
        default: return 1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int mih_sub_f32_cuda(const float* d_w, const float* d_wtqt, float* d_r, int64_t n_elems, void* stream) {
    if (!d_w || !d_wtqt || !d_r || n_elems <= 0) return 1;
    const unsigned grid = static_cast<unsigned>((n_elems + 255) / 256);
    mih_sub_f32_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(d_w, d_wtqt, d_r, n_elems);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

uint64_t mih_5trit_expert_bytes(int d_model, int d_ff) noexcept {
    uint64_t co[3], so[3];
    mih_5trit_fill_offsets(d_model, d_ff, co, so);
    return so[2] + static_cast<uint64_t>(d_model) * static_cast<uint64_t>(d_ff / 128) * sizeof(uint16_t);
}

void mih_5trit_fill_offsets(int d_model, int d_ff, uint64_t codes_off[3], uint64_t scales_off[3]) noexcept {
    const uint64_t gu_c = static_cast<uint64_t>(d_ff) * mih_5trit_row_code_bytes(d_model);
    const uint64_t gu_s = static_cast<uint64_t>(d_ff) * static_cast<uint64_t>(d_model / 128) * sizeof(uint16_t);
    const uint64_t dn_c = static_cast<uint64_t>(d_model) * mih_5trit_row_code_bytes(d_ff);
    uint64_t off = 0;
    codes_off[0] = off; off += gu_c;
    scales_off[0] = off; off += gu_s;
    codes_off[1] = off; off += gu_c;
    scales_off[1] = off; off += gu_s;
    codes_off[2] = off; off += dn_c;
    scales_off[2] = off;
}

int mih_repack_tqt_layer_to_5trit_cuda(int kv, int n_experts, int d_model, int d_ff,
                                       uint64_t src_expert_bytes,
                                       const uint64_t src_codes_off[3],
                                       const uint64_t src_scales_off[3],
                                       const uint8_t* src_layer_dev,
                                       uint8_t* dst_layer_dev,
                                       void* stream) {
    if (!src_layer_dev || !dst_layer_dev || n_experts <= 0 || d_model > 2048 || (d_model % 128) != 0 || (d_ff % 128) != 0) return 1;
    uint64_t dst_c[3], dst_s[3];
    mih_5trit_fill_offsets(d_model, d_ff, dst_c, dst_s);
    const uint64_t dst_exp_b = mih_5trit_expert_bytes(d_model, d_ff);
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    auto run_role = [&](int r, int rows, int cols) -> bool {
        const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(n_experts), 1u);
        switch (kv) {
            case 4: mih5_repack_role_kernel<4><<<grid, 128, 0, st>>>(src_layer_dev, dst_layer_dev, src_expert_bytes, src_codes_off[r], src_scales_off[r], dst_exp_b, dst_c[r], dst_s[r], rows, cols); break;
            case 5: mih5_repack_role_kernel<5><<<grid, 128, 0, st>>>(src_layer_dev, dst_layer_dev, src_expert_bytes, src_codes_off[r], src_scales_off[r], dst_exp_b, dst_c[r], dst_s[r], rows, cols); break;
            case 6: mih5_repack_role_kernel<6><<<grid, 128, 0, st>>>(src_layer_dev, dst_layer_dev, src_expert_bytes, src_codes_off[r], src_scales_off[r], dst_exp_b, dst_c[r], dst_s[r], rows, cols); break;
            case 8: mih5_repack_role_kernel<8><<<grid, 128, 0, st>>>(src_layer_dev, dst_layer_dev, src_expert_bytes, src_codes_off[r], src_scales_off[r], dst_exp_b, dst_c[r], dst_s[r], rows, cols); break;
            default: return false;
        }
        return true;
    };
    if (!run_role(0, d_ff, d_model)) return 1;
    if (!run_role(1, d_ff, d_model)) return 1;
    if (!run_role(2, d_model, d_ff)) return 1;
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

static int haro_mih_runtime_sm_arch() noexcept {
    static const int arch = [] {
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj > 0) {
            return maj * 10 + min;
        }
        return 89;
    }();
    return arch;
}

bool haro_mih_mma_prefill_v3_on() noexcept {
    if (ri690_options().active() || ri690_options().v3()) return true; // CLI overrides cached tier/legacy selection
    static const bool on = [] {
        const char* v = std::getenv("HARO_MIH_MMA_PREFILL");
        const char* w = std::getenv("HARO_MIH_WIDEM_64");
        const char* mc = std::getenv("HARO_MIH_MMA_V3_MAX_CTAM");
        const char* vf = std::getenv("HARO_MIH_MMA_VERIFY");
        const bool prefill_flag = (v != nullptr && v[0] == '1' && v[1] == '\0');
        const bool widem64 = (w != nullptr && w[0] == '1' && w[1] == '\0');
        const bool verify_on = (vf != nullptr && vf[0] == '1' && vf[1] == '\0');
        int max_ctam = 128;
        if (mc != nullptr && mc[0] != '\0') {
            const int parsed = std::atoi(mc);
            if (parsed == 32 || parsed == 64 || parsed == 128) max_ctam = parsed;
        }
        const int sm_arch = haro_mih_runtime_sm_arch();
        const bool enabled = prefill_flag || widem64;
        if (enabled) {
            const char* path = prefill_flag ? "prefill" : "widem64";
            std::fprintf(stderr,
                         "haro mih-mma-v3: path=%s prefill=%d widem_64=%d "
                         "(v3 wide-M kCtaM=16/32/64/128 max_ctam=%d sm_%d ScaleShift=OFF, "
                         "ldmatrix.x4 + XOR-swizzle + w_reg[8], verify=%d)\n",
                         path, prefill_flag ? 1 : 0, widem64 ? 1 : 0, max_ctam, sm_arch, verify_on ? 1 : 0);
        }
        return enabled;
    }();
    return on;
}

bool haro_mih_mma_on() noexcept {
    if (ri690_options().active() || ri690_options().v3()) return true; // CLI overrides cached tier/legacy selection
    static const bool on = [] {
        if (haro_mih_mma_prefill_v3_on()) return true;
        const char* v = std::getenv("HARO_MIH_MMA");
        const bool enabled = (v != nullptr && (v[0] == '1' || v[0] == '2') && v[1] == '\0');
        if (enabled) {
            std::fprintf(stderr, "haro mih-mma: HARO_MIH_MMA=%s active (v2 sm_89 ScaleShift=OFF, 0 B FP16 weight materialization)\n", v);
        }
        return enabled;
    }();
    return on;
}

bool haro_mih_mma_verify_on() noexcept {
    static const bool on = [] {
        const char* vm = std::getenv("HARO_MIH_MMA");
        const char* vv = std::getenv("HARO_MIH_MMA_VERIFY");
        if (vv != nullptr && vv[0] != '\0') return vv[0] == '1' && vv[1] == '\0';
        return vm != nullptr && vm[0] == '2' && vm[1] == '\0';
    }();
    return on;
}

bool haro_basis_persist_on() noexcept {
    if (ri690_options().active() || ri690_options().v3()) return true; // CLI overrides cached tier/legacy selection
    static const bool on = [] {
        const char* vp = std::getenv("HARO_BASIS_PERSIST");
        return (vp != nullptr && vp[0] == '1' && vp[1] == '\0');
    }();
    return on;
}

int mih_basis_persist_self_test_cuda(float* max_abs_diff_out, void* stream) {
    constexpr int kRows = 8;
    constexpr int kD = 2048;
    constexpr float kEps = 1e-6f;
    std::vector<float> h_x(static_cast<size_t>(kRows) * kD);
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kD; ++c) {
            const uint32_t z = static_cast<uint32_t>(r * 1315423911u ^ c * 2654435761u);
            h_x[static_cast<size_t>(r) * kD + c] = (static_cast<float>(z & 0xFFFFu) / 32768.0f - 1.0f) * 1.5f;
        }
    }
    // Reference: RMSNorm_unit(x) -> WHT-128 -> FP16 vs WHT-128(x) -> mih_unit_rmsnorm_persistent_kernel -> FP16
    std::vector<float> h_rms(static_cast<size_t>(kRows) * kD);
    for (int r = 0; r < kRows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < kD; ++c) {
            const double v = h_x[static_cast<size_t>(r) * kD + c];
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kD) + kEps);
        for (int c = 0; c < kD; ++c) h_rms[static_cast<size_t>(r) * kD + c] = h_x[static_cast<size_t>(r) * kD + c] * inv;
    }

    float *d_x = nullptr, *d_rms = nullptr, *d_xhat_f32 = nullptr;
    uint16_t *d_xhat_f16 = nullptr, *d_y_persist = nullptr, *d_y_ref = nullptr;
    const size_t f32_b = static_cast<size_t>(kRows) * kD * sizeof(float);
    const size_t f16_b = static_cast<size_t>(kRows) * kD * sizeof(uint16_t);
    auto cleanup = [&]() {
        if (d_x) cudaFree(d_x);
        if (d_rms) cudaFree(d_rms);
        if (d_xhat_f32) cudaFree(d_xhat_f32);
        if (d_xhat_f16) cudaFree(d_xhat_f16);
        if (d_y_persist) cudaFree(d_y_persist);
        if (d_y_ref) cudaFree(d_y_ref);
    };
    if (cudaMalloc(&d_x, f32_b) != cudaSuccess ||
        cudaMalloc(&d_rms, f32_b) != cudaSuccess ||
        cudaMalloc(&d_xhat_f32, f32_b) != cudaSuccess ||
        cudaMalloc(&d_xhat_f16, f16_b) != cudaSuccess ||
        cudaMalloc(&d_y_persist, f16_b) != cudaSuccess ||
        cudaMalloc(&d_y_ref, f16_b) != cudaSuccess) {
        cleanup();
        return 1;
    }
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(d_x, h_x.data(), f32_b, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(d_rms, h_rms.data(), f32_b, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cleanup();
        return 2;
    }
    const unsigned rot_grid = static_cast<unsigned>((static_cast<int64_t>(kRows) * (kD / 128) + 3) / 4);
    mma_v2::mih_mma_v2_rot_f32_to_f16_kernel<<<rot_grid, 128, 0, st>>>(d_x, d_xhat_f16, kRows, kD);
    mma_v2::mih_mma_v2_rot_f32_to_f16_kernel<<<rot_grid, 128, 0, st>>>(d_rms, d_y_ref, kRows, kD);
    // Copy rotated x_hat back to FP32 on host to avoid adding another conversion kernel, then run persistent RMSNorm on GPU.
    std::vector<uint16_t> h_xhat16(static_cast<size_t>(kRows) * kD);
    if (cudaMemcpyAsync(h_xhat16.data(), d_xhat_f16, f16_b, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cleanup();
        return 2;
    }
    std::vector<float> h_xhat32(static_cast<size_t>(kRows) * kD);
    for (size_t i = 0; i < h_xhat16.size(); ++i) {
        __half hh;
        std::memcpy(&hh, &h_xhat16[i], sizeof(hh));
        h_xhat32[i] = __half2float(hh);
    }
    if (cudaMemcpyAsync(d_xhat_f32, h_xhat32.data(), f32_b, cudaMemcpyHostToDevice, st) != cudaSuccess) {
        cleanup();
        return 2;
    }
    const unsigned rms_grid = static_cast<unsigned>((kRows + 3) / 4);
    mma_v2::mih_unit_rmsnorm_persistent_kernel<<<rms_grid, 128, 0, st>>>(d_xhat_f32, d_y_persist, kRows, kD, kEps);

    std::vector<uint16_t> h_yp(static_cast<size_t>(kRows) * kD), h_yr(static_cast<size_t>(kRows) * kD);
    if (cudaMemcpyAsync(h_yp.data(), d_y_persist, f16_b, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(h_yr.data(), d_y_ref, f16_b, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cleanup();
        return 2;
    }
    cleanup();
    float max_diff = 0.0f;
    for (size_t i = 0; i < h_yp.size(); ++i) {
        __half a, b;
        std::memcpy(&a, &h_yp[i], sizeof(a));
        std::memcpy(&b, &h_yr[i], sizeof(b));
        const float d = std::fabs(__half2float(a) - __half2float(b));
        if (d > max_diff) max_diff = d;
    }
    if (max_abs_diff_out) *max_abs_diff_out = max_diff;
    return (max_diff <= 1e-2f) ? 0 : 3;  // FP16 round-trip tolerance (exact FP32 invariance <= 1e-5; FP16 ULP @ ~1.0 is 9.77e-4)
}

namespace {
struct MihMmaTileRing {
    static constexpr int kSlots = 16;
    static constexpr int kMaxTiles = 4096;
    static constexpr size_t kSlotBytes = static_cast<size_t>(kMaxTiles) * sizeof(mma_v2::MihMmaMTile);
    static_assert(kSlotBytes*kSlots==(1u<<20));
    std::mutex mu;
    mma_v2::MihMmaMTile* host[kSlots] = {};
    cudaEvent_t ev[kSlots] = {};
    bool armed[kSlots] = {};
    int cursor = 0;
    bool ready = false;

    bool ensure() {
        if (ready) return true;
        for (int i = 0; i < kSlots; ++i) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&host[i]), kSlotBytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                for (int j=0;j<=i;++j) {
                    if (host[j]) cudaFreeHost(host[j]);
                    if (ev[j]) cudaEventDestroy(ev[j]);
                    host[j]=nullptr;
                    ev[j]=nullptr;
                }
                (void) cudaGetLastError();
                return false;
            }
        }
        ready = true;
        return true;
    }
};

MihMmaTileRing& mih_mma_tile_ring() {
    static MihMmaTileRing ring;
    return ring;
}

template <int KV, int CTA_M, int STAGES>
void launch_prefill_pair(const MihLayerDispatch& disp,
                         const mma_v2::MihMmaMTile* d_tiles,
                         int n_m_tiles,
                         const uint16_t* xs_f16,
                         const int32_t* indexed_src_dev,
                         float* gu_f32,
                         uint16_t* hh_f16,
                         float* dm_f32,
                         int64_t total_rows,
                         cudaStream_t st, const MihPrefillMap* timing) {
    const dim3 gu_grid(static_cast<unsigned>((2 * disp.d_ff) / 32), static_cast<unsigned>(n_m_tiles), 1u);
    if (indexed_src_dev != nullptr) {
        mma_v2::mih_mma_v2_grouped_prefill_indexed_gu_kernel<KV, CTA_M, 32, STAGES><<<gu_grid, 128, 0, st>>>(
            disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32);
    } else {
        mma_v2::mih_mma_v2_grouped_prefill_kernel<KV, CTA_M, 32, STAGES, true><<<gu_grid, 128, 0, st>>>(
            disp, d_tiles, n_m_tiles, xs_f16, gu_f32);
    }
    if (timing) timing->phase(MihPrefillMap::activation);
    const unsigned sw_grid = static_cast<unsigned>((total_rows * (disp.d_ff / 128) + 3) / 4);
    mma_v2::mih_mma_v2_swiglu_wht128_f16_kernel<<<sw_grid, 128, 0, st>>>(
        gu_f32, hh_f16, static_cast<int>(total_rows), disp.d_ff);
    if (timing) timing->phase(MihPrefillMap::down);
    const dim3 dn_grid(static_cast<unsigned>(disp.d_model / 32), static_cast<unsigned>(n_m_tiles), 1u);
    mma_v2::mih_mma_v2_grouped_prefill_kernel<KV, CTA_M, 32, STAGES, false><<<dn_grid, 128, 0, st>>>(
        disp, d_tiles, n_m_tiles, hh_f16, dm_f32);
}

int dispatch_prefill_tiles(const MihLayerDispatch& disp,
                           int cta_m,
                           const mma_v2::MihMmaMTile* d_tiles,
                           int n_m_tiles,
                           const uint16_t* xs_f16,
                           const int32_t* indexed_src_dev,
                           float* gu_f32,
                           uint16_t* hh_f16,
                           float* dm_f32,
                           int64_t total_rows,
                           cudaStream_t st, const MihPrefillMap* timing) {
    if (cta_m == 16) {
        switch (disp.kv) {
            case 4: launch_prefill_pair<4, 16, 4>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            case 5: launch_prefill_pair<5, 16, 4>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            case 6: launch_prefill_pair<6, 16, 4>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            default: return 1;
        }
    } else if (cta_m == 32) {
        switch (disp.kv) {
            case 4: launch_prefill_pair<4, 32, 3>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            case 5: launch_prefill_pair<5, 32, 3>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            case 6: launch_prefill_pair<6, 32, 3>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            default: return 1;
        }
    } else {
        switch (disp.kv) {
            case 4: launch_prefill_pair<4, 64, 2>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            case 5: launch_prefill_pair<5, 64, 2>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            case 6: launch_prefill_pair<6, 64, 2>(disp, d_tiles, n_m_tiles, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing); break;
            default: return 1;
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

template <int KV, int CTA_M, int CTA_N, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLOCKS>
cudaError_t launch_v3_gu_bucket(const MihLayerDispatch& disp,
                                const mma_v2::MihMmaMTile* d_tiles,
                                int n_tiles,
                                const uint16_t* xs_f16,
                                const int32_t* indexed_src_dev,
                                float* gu_f32,
                                cudaStream_t st) {
    if (n_tiles <= 0) return cudaSuccess;
    const dim3 grid(static_cast<unsigned>((2 * disp.d_ff) / CTA_N), static_cast<unsigned>(n_tiles), 1u);
    constexpr unsigned kThr = static_cast<unsigned>(WARPS_M * WARPS_N * 32);
    if (indexed_src_dev != nullptr) {
        constexpr size_t smem_b = mma_v2::v3_grouped_smem_bytes<CTA_M, CTA_N, STAGES, true, KV>();
        auto* fn = &mma_v2::mih_mma_v3_grouped_prefill_indexed_gu_kernel<KV, CTA_M, CTA_N, WARPS_M, WARPS_N, STAGES, MIN_BLOCKS>;
        if constexpr (smem_b > 49152u) {
            static bool cfg = false;
            if (!cfg) {
                const cudaError_t ae = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
                if (ae != cudaSuccess) return ae;
                cfg = true;
            }
        }
        fn<<<grid, kThr, smem_b, st>>>(disp, d_tiles, n_tiles, xs_f16, indexed_src_dev, gu_f32);
    } else {
        constexpr size_t smem_b = mma_v2::v3_grouped_smem_bytes<CTA_M, CTA_N, STAGES, false, KV>();
        auto* fn = &mma_v2::mih_mma_v3_grouped_prefill_kernel<KV, CTA_M, CTA_N, WARPS_M, WARPS_N, STAGES, true, MIN_BLOCKS>;
        if constexpr (smem_b > 49152u) {
            static bool cfg = false;
            if (!cfg) {
                const cudaError_t ae = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
                if (ae != cudaSuccess) return ae;
                cfg = true;
            }
        }
        fn<<<grid, kThr, smem_b, st>>>(disp, d_tiles, n_tiles, xs_f16, gu_f32);
    }
    return cudaGetLastError();
}

template <int KV, int CTA_M, int CTA_N, int WARPS_M, int WARPS_N, int STAGES, int MIN_BLOCKS>
cudaError_t launch_v3_down_bucket(const MihLayerDispatch& disp,
                                  const mma_v2::MihMmaMTile* d_tiles,
                                  int n_tiles,
                                  const uint16_t* hh_f16,
                                  float* dm_f32,
                                  cudaStream_t st) {
    if (n_tiles <= 0) return cudaSuccess;
    const dim3 grid(static_cast<unsigned>(disp.d_model / CTA_N), static_cast<unsigned>(n_tiles), 1u);
    constexpr unsigned kThr = static_cast<unsigned>(WARPS_M * WARPS_N * 32);
    constexpr size_t smem_b = mma_v2::v3_grouped_smem_bytes<CTA_M, CTA_N, STAGES, false, KV>();
    auto* fn = &mma_v2::mih_mma_v3_grouped_prefill_kernel<KV, CTA_M, CTA_N, WARPS_M, WARPS_N, STAGES, false, MIN_BLOCKS>;
    if constexpr (smem_b > 49152u) {
        static bool cfg = false;
        if (!cfg) {
            const cudaError_t ae = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
            if (ae != cudaSuccess) return ae;
            cfg = true;
        }
    }
    fn<<<grid, kThr, smem_b, st>>>(disp, d_tiles, n_tiles, hh_f16, dm_f32);
    return cudaGetLastError();
}

template <int KV>
int dispatch_v3_buckets_kv(const MihLayerDispatch& disp,
                           const mma_v2::MihMmaMTile* d_tiles,
                           int off128, int n128,
                           int off64, int n64,
                           int off32, int n32,
                           int off16, int n16,
                           const uint16_t* xs_f16,
                           const int32_t* indexed_src_dev,
                           float* gu_f32,
                           uint16_t* hh_f16,
                           float* dm_f32,
                           int64_t total_rows,
                           cudaStream_t st, const MihPrefillMap* timing) {
    // 1. Gate + Up across all non-empty M-buckets
    if (n128 > 0 && launch_v3_gu_bucket<KV, 128, 32, 2, 4, 2, 1>(disp, d_tiles + off128, n128, xs_f16, indexed_src_dev, gu_f32, st) != cudaSuccess) return 2;
    if (n64  > 0 && launch_v3_gu_bucket<KV,  64, 32, 1, 4, 2, 2>(disp, d_tiles + off64,  n64,  xs_f16, indexed_src_dev, gu_f32, st) != cudaSuccess) return 2;
    if (n32  > 0 && launch_v3_gu_bucket<KV,  32, 32, 1, 4, 3, 2>(disp, d_tiles + off32,  n32,  xs_f16, indexed_src_dev, gu_f32, st) != cudaSuccess) return 2;
    if (n16  > 0) {
        const dim3 gu_grid(static_cast<unsigned>((2 * disp.d_ff) / 32), static_cast<unsigned>(n16), 1u);
        if (indexed_src_dev != nullptr) {
            mma_v2::mih_mma_v2_grouped_prefill_indexed_gu_kernel<KV, 16, 32, 4><<<gu_grid, 128, 0, st>>>(
                disp, d_tiles + off16, n16, xs_f16, indexed_src_dev, gu_f32);
        } else {
            mma_v2::mih_mma_v2_grouped_prefill_kernel<KV, 16, 32, 4, true><<<gu_grid, 128, 0, st>>>(
                disp, d_tiles + off16, n16, xs_f16, gu_f32);
        }
        if (cudaGetLastError() != cudaSuccess) return 2;
    }

    // 2. Single fused SwiGLU + WHT-128 across all rows
    if (timing) timing->phase(MihPrefillMap::activation);
    const unsigned sw_grid = static_cast<unsigned>((total_rows * (disp.d_ff / 128) + 3) / 4);
    mma_v2::mih_mma_v2_swiglu_wht128_f16_kernel<<<sw_grid, 128, 0, st>>>(
        gu_f32, hh_f16, static_cast<int>(total_rows), disp.d_ff);

    if (timing) timing->phase(MihPrefillMap::down);
    // 3. Down projection across all non-empty M-buckets (128x64 when d_model % 64 == 0)
    if (n128 > 0) {
        const cudaError_t e = ((disp.d_model % 64) == 0)
            ? launch_v3_down_bucket<KV, 128, 64, 2, 4, 2, 1>(disp, d_tiles + off128, n128, hh_f16, dm_f32, st)
            : launch_v3_down_bucket<KV, 128, 32, 2, 4, 2, 1>(disp, d_tiles + off128, n128, hh_f16, dm_f32, st);
        if (e != cudaSuccess) return 2;
    }
    if (n64 > 0 && launch_v3_down_bucket<KV, 64, 32, 1, 4, 2, 2>(disp, d_tiles + off64, n64, hh_f16, dm_f32, st) != cudaSuccess) return 2;
    if (n32 > 0 && launch_v3_down_bucket<KV, 32, 32, 1, 4, 3, 2>(disp, d_tiles + off32, n32, hh_f16, dm_f32, st) != cudaSuccess) return 2;
    if (n16 > 0) {
        const dim3 dn_grid(static_cast<unsigned>(disp.d_model / 32), static_cast<unsigned>(n16), 1u);
        mma_v2::mih_mma_v2_grouped_prefill_kernel<KV, 16, 32, 4, false><<<dn_grid, 128, 0, st>>>(
            disp, d_tiles + off16, n16, hh_f16, dm_f32);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int dispatch_v3_buckets(const MihLayerDispatch& disp,
                        const mma_v2::MihMmaMTile* d_tiles,
                        int off128, int n128,
                        int off64, int n64,
                        int off32, int n32,
                        int off16, int n16,
                        const uint16_t* xs_f16,
                        const int32_t* indexed_src_dev,
                        float* gu_f32,
                        uint16_t* hh_f16,
                        float* dm_f32,
                        int64_t total_rows,
                        cudaStream_t st, const MihPrefillMap* timing) {
    switch (disp.kv) {
        case 4: return dispatch_v3_buckets_kv<4>(disp, d_tiles, off128, n128, off64, n64, off32, n32, off16, n16, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing);
        case 5: return dispatch_v3_buckets_kv<5>(disp, d_tiles, off128, n128, off64, n64, off32, n32, off16, n16, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing);
        case 6: return dispatch_v3_buckets_kv<6>(disp, d_tiles, off128, n128, off64, n64, off32, n32, off16, n16, xs_f16, indexed_src_dev, gu_f32, hh_f16, dm_f32, total_rows, st, timing);
        default: return 1;
    }
}

// RI-690. This path is entered only by the chunk-major base MIH1 prefill.
// The chip must support integer m16n8k32. The normal verifier never calls it.
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
using Ri690Tile = mma_v2::MihMmaMTile;
struct Ri690Completion {
    unsigned fault;
    unsigned bad_row_plus_one[2], recovered[2], max_shift[2]; // GU token / routed DOWN row
    unsigned gu[3], down[3]; // Actual output CTAs, indexed by height.
    unsigned gu_rows, down_rows, checks;
};

__device__ __forceinline__ unsigned ri690_pack4(unsigned c0, unsigned c1) {
    unsigned a,b,out;
    // +/-4 around 48. Half ULP = 1/32. Low byte = signed RNE(32*c).
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(a) : "r"(c0), "r"(0x52005200u));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(b) : "r"(c1), "r"(0x52005200u));
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

template<int KV>
__device__ __forceinline__ unsigned ri690_word(const uint32_t* w, int s) {
    // tqt_step_f16x2 wraps at TqtRate<KV>::words_per_block = 2*KV.
    using namespace haro::mih_mma_v2;
    return ri690_pack4(tqt_step_f16x2<KV>(w,s), tqt_step_f16x2<KV>(w,s+1));
}

__device__ __forceinline__ void ri690_mma(int4& c, unsigned a0,unsigned a1,unsigned a2,
                                          unsigned a3,unsigned b0,unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#else
    asm volatile("trap;");
#endif
}

// RI-690-R2. One x-CTA owns one entire row. Warp b owns signed Walsh
// block b. HW_INVARIANT: 512 threads for 2048 features, 128 for 512.
// Grid.x uses the full int32 row ABI. No product T*8 goes through grid.y,
// a 16-bit slot, or a byte offset in signed int. No row crosses a CTA.
//
// R1 fault bit 1 was an all-ones HALF exponent, not a row-count flag.
// Reject nonfinite data. For finite Walsh values beyond binary16 range,
// use a common power-of-two exponent for the whole row. Both half and A8
// views see the same RNE value. Restore exactly once AFTER its projection,
// including the cold HMMA strips, before SiLU or the weighted combine.
// Only exceptional rows change rounding. Do not saturate or discard them.
template<bool IsDown, int Sub>
__global__ void __launch_bounds__((IsDown?128:512)) ri690_pack(
        const uint16_t* __restrict__ mixed, const float* __restrict__ gu,
        uint16_t* __restrict__ half_view, uint32_t* __restrict__ byte_view,
        float* __restrict__ d, unsigned* __restrict__ shifts,
        const int32_t* __restrict__ raw_routes, int32_t* __restrict__ routes,
        Ri690Completion* done) {
    using namespace haro::mih_mma_v2;
    static_assert(Sub==0 || Sub==1);
    constexpr unsigned side=IsDown?1u:0u;
    constexpr size_t K=IsDown?512:2048;
    const unsigned lane=threadIdx.x&31, row=blockIdx.x;
    if constexpr (!IsDown) {
        // Validate the grouped gather before any __ldg or cp.async uses it.
        // The host contract proves rows == 8 * unique, one CTA per unique.
        if (threadIdx.x<8) {
            const size_t i=size_t(row)*8+threadIdx.x;
            const int32_t tok=raw_routes[i];
            const bool valid=unsigned(tok)<gridDim.x;
            if (!valid) { atomicOr(&done->fault,64u); atomicCAS(&done->bad_row_plus_one[0],0u,unsigned(i)+1); }
            routes[i]=valid?tok:0;
        }
    }
    const size_t block=size_t(row)*(K/128)+(threadIdx.x>>5);
    const size_t pos=block*128+lane*4;
    float v[4];
    unsigned bad=0;
    if constexpr (IsDown) {
        const size_t ix=pos+size_t(row)*K;
        const float4 g=__ldg(reinterpret_cast<const float4*>(gu+ix));
        const float4 u=__ldg(reinterpret_cast<const float4*>(gu+ix+K));
        // Check source bits as well as the post-SiLU values, even with fast math.
        if ((__float_as_uint(g.x)&0x7fffffffu)>=0x7f800000u ||
            (__float_as_uint(g.y)&0x7fffffffu)>=0x7f800000u ||
            (__float_as_uint(g.z)&0x7fffffffu)>=0x7f800000u ||
            (__float_as_uint(g.w)&0x7fffffffu)>=0x7f800000u ||
            (__float_as_uint(u.x)&0x7fffffffu)>=0x7f800000u ||
            (__float_as_uint(u.y)&0x7fffffffu)>=0x7f800000u ||
            (__float_as_uint(u.z)&0x7fffffffu)>=0x7f800000u ||
            (__float_as_uint(u.w)&0x7fffffffu)>=0x7f800000u) bad=1;
        v[0]=mma_v2::silu_mul_f32(g.x,u.x); v[1]=mma_v2::silu_mul_f32(g.y,u.y);
        v[2]=mma_v2::silu_mul_f32(g.z,u.z); v[3]=mma_v2::silu_mul_f32(g.w,u.w);
    } else {
        const uint2 raw=__ldg(reinterpret_cast<const uint2*>(mixed+pos));
        v[0]=h2f_u16(uint16_t(raw.x)); v[1]=h2f_u16(uint16_t(raw.x>>16));
        v[2]=h2f_u16(uint16_t(raw.y)); v[3]=h2f_u16(uint16_t(raw.y>>16));
#pragma unroll
        for (int j=0;j<4;++j)
            if ((__float_as_uint(v[j])&0x7fffffffu)>=0x7f800000u) bad=1;
    }
    mma_v2::warp_wht128_sign_f32_inplace(lane,v);
    unsigned shift=0;
#pragma unroll
    for (int j=0;j<4;++j) {
        const unsigned a=__float_as_uint(v[j])&0x7fffffffu;
        if (a>=0x7f800000u) bad|=16u;
        // HW_INVARIANT: 65520 is the first RNE half infinity, float 0x477ff000.
        // Bring its binade to exponent 14, so rounding never reaches 65520.
        else if (a>=0x477ff000u) {
            const unsigned need=(a>>23)-(127u+14u);
            if (need>shift) shift=need;
        }
    }
    __shared__ unsigned row_shift;
    if (__syncthreads_or((shift|bad)!=0)) {
        if (threadIdx.x==0) row_shift=0;
        __syncthreads();
        if (bad) {
            atomicOr(&done->fault,bad);
            atomicCAS(&done->bad_row_plus_one[side],0u,row+1u);
        }
        if (shift) atomicMax(&row_shift,shift);
        __syncthreads();
        shift=row_shift;
        const float scale=__uint_as_float((127u-shift)<<23);
#pragma unroll
        for (int j=0;j<4;++j) v[j]=__fmul_rn(v[j],scale);
        if (!threadIdx.x && shift) {
            atomicAdd(&done->recovered[side],1u);
            atomicMax(&done->max_shift[side],shift);
        }
    }
    if (!threadIdx.x) shifts[row]=shift;
    uint32_t lo=0,hi=0;
    float peak=0;
#pragma unroll
    for (int j=0;j<4;++j) {
        const unsigned h=f2h_u16(v[j]);
        if ((h&0x7c00u)==0x7c00u) bad|=32u;
        if (j<2) lo|=h<<(16*j);
        else hi|=h<<(16*(j-2));
        v[j]=h2f_u16(uint16_t(h));
        peak=fmaxf(peak,fabsf(v[j]));
    }
    if (bad) {
        atomicOr(&done->fault,bad);
        atomicCAS(&done->bad_row_plus_one[side],0u,row+1u);
    }
    // The fault latch rejects the entire layer before publication.
    if (__any_sync(0xffffffffu,bad!=0)) { lo=hi=0; peak=0; }
    *reinterpret_cast<uint2*>(half_view+pos)=make_uint2(lo,hi);
    if constexpr (Sub==1) {
#pragma unroll
        for (int k=16;k;k>>=1)
            peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,k,32));
        unsigned pack=0;
        if (peak>0) {
#pragma unroll
            for (int j=0;j<4;++j) {
                const int q=__float2int_rn(__fdiv_rn(__fmul_rn(127.f,v[j]),peak));
                pack|=(unsigned(q)&255u)<<(8*j);
            }
        }
        byte_view[pos/4]=pack;
        if (lane==0) d[block]=__fdiv_rn(peak,4064.f);
    }
}

// One thread per output row. No scan of normal activations. GU indexes
// shifts by original token (including repeated routes), DOWN by output row.
__global__ void ri690_restore(float* out,const unsigned* shifts,const int32_t* src,
                              unsigned unique,unsigned rows,Ri690Completion* done) {
    const unsigned r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r>=rows) return;
    const unsigned ix=src?unsigned(src[r]):r;
    if (ix>=(src?unique:rows)) { atomicOr(&done->fault,64u); return; }
    const unsigned shift=shifts[ix];
    if (!shift) return;
    if (shift>113) { atomicOr(&done->fault,128u); return; } // HW_INVARIANT: 127 - 14
    const float scale=__uint_as_float((127u+shift)<<23);
    const unsigned ld=src?1024:2048;
    float* y=out+size_t(r)*ld;
#pragma unroll 1
    for (unsigned i=0;i<ld;++i) {
        const float a=__fmul_rn(y[i],scale);
        if ((__float_as_uint(a)&0x7fffffffu)>=0x7f800000u) {
            atomicOr(&done->fault,256u);
            atomicCAS(&done->bad_row_plus_one[src?0:1],0u,r+1u);
        }
        y[i]=a;
    }
}

// One H128 stage. Use aligned async copies for activation and code words.
// HW_INVARIANT: four-byte SM banks, 32 banks/warp. Shared A words xor
// 4*(r mod 8) on both sides, so (g,j) addresses 32 banks at each read.
template<int KV,int M,int N,int Sub>
struct alignas(16) Ri690Stage {
    static constexpr int pitch=(KV==8?16:12);
    static_assert(pitch>=2*KV);
    uint32_t x[M][32];
    uint32_t w[N][pitch];
    float d[Sub][M];
    uint16_t s[N];
};
static_assert(sizeof(Ri690Stage<6,64,32,1>)*2==20096);
static_assert(sizeof(Ri690Stage<6,128,32,1>)*2==36992);
static_assert(sizeof(Ri690Stage<8,128,64,1>)*2<=49152); // HW_INVARIANT: static CTA SMEM

template<int KV,int M,int N,int Sub,bool GU,bool Copy738>
__device__ __forceinline__ void ri690_stage(
        Ri690Stage<KV,M,N,Sub>& buf, const uint32_t* x, const float* d, const int* src,
        int off,int live,const uint8_t* codes,const uint16_t* scales,
        int block,Ri690Completion* done) {
    using namespace haro::mih_mma_v2;
    constexpr int NB=GU?16:4;
    constexpr int threads=M==128?256:128;
    const int tid=threadIdx.x;
    for (int i=tid;i<M*8;i+=threads) {
        const int r=i>>3, chunk=i&7;
        uint32_t* dst=&buf.x[r][4*(chunk^(r&7))];
        if (r<live) {
            const int tok=GU?src[r]:off+r;
            cp_async_16(dst,x+((size_t(tok)*NB+block)*32+chunk*4));
        } else *reinterpret_cast<uint4*>(dst)=make_uint4(0,0,0,0);
    }
    if (tid<M) {
        const int tok=GU?src[tid]:off+tid;
#pragma unroll
        for (int q=0;q<Sub;++q)
            buf.d[q][tid]=tid<live ? __ldg(d+(size_t(tok)*NB+block)*Sub+q) : 0.f;
    }
    if constexpr (Copy738) {
        static_assert(KV==5 && M==64 && N==32 && Sub==1 && NB%2==0);
        static_assert(sizeof(buf.w[0])==48 && sizeof(buf)==10048);
        // HW_INVARIANT: each 40-byte payload alternates between two alignments.
        // The odd row's eight-byte prefix is padding, outside the circular payload.
        const int bias=8*(block&1);
        if (tid<64) {
            const int r=tid>>1, a=bias+16*(tid&1);
            uint8_t* dst=reinterpret_cast<uint8_t*>(buf.w[r])+bias;
            cp_async_16(dst+a,codes+40*(r*NB+block)+a);
        }
        if (tid<32) {
            const int r=tid, a=bias ? 0 : 32;
            uint8_t* dst=reinterpret_cast<uint8_t*>(buf.w[r])+bias;
            cp_async_8(dst+a,codes+40*(r*NB+block)+a);
        }
    } else {
        constexpr int unit=(KV%2)?8:16;
        constexpr int chunks=KV*8/unit;
        for (int i=tid;i<N*chunks;i+=threads) {
            const int r=i/chunks, chunk=i%chunks;
            const uint8_t* p=codes+(r*NB+block)*KV*8+chunk*unit;
            if constexpr (unit==16) cp_async_16(&buf.w[r][chunk*4],p);
            else cp_async_8(&buf.w[r][chunk*2],p);
        }
    }
    if (tid<N) {
        uint16_t h=__ldg(scales+tid*NB+block);
        if ((h&0x7c00u)==0x7c00u) { atomicOr(&done->fault,2u); h=0; }
        buf.s[tid]=h;
    }
    cp_async_commit();
}

__device__ __forceinline__ void ri690_epilogue(float4& a,int4 z,
                                                 float x0,float x1,float s0,float s1) {
    a.x=__fmaf_rn(float(z.x),__fmul_rn(s0,x0),a.x);
    a.y=__fmaf_rn(float(z.y),__fmul_rn(s1,x0),a.y);
    a.z=__fmaf_rn(float(z.z),__fmul_rn(s0,x1),a.z);
    a.w=__fmaf_rn(float(z.w),__fmul_rn(s1,x1),a.w);
}


// HW_INVARIANT: check the actual CUDA image before the first launch. Never
// opt in to a different shared-memory size while a graph is being captured.
template<int ID>
static bool limitGu815(const void* fn,int nt,int regs,size_t total,size_t dynamic,int residency,cudaStream_t stream) {
    static thread_local int checked=-1;
    const int device=haro::v095::pf10().dev;
    if (device<0) return false;
    if (checked==device) return true;
    cudaStreamCaptureStatus cap=cudaStreamCaptureStatusNone;
    cudaFuncAttributes a{};
    int current=-1,blocks=0,space=0;
    if (cudaStreamIsCapturing(stream,&cap)!=cudaSuccess || cap!=cudaStreamCaptureStatusNone ||
        cudaGetDevice(&current)!=cudaSuccess || current!=device ||
        cudaDeviceGetAttribute(&space,cudaDevAttrMaxSharedMemoryPerBlockOptin,current)!=cudaSuccess ||
        space<=0 || total>size_t(space) || dynamic>total ||
        (dynamic && cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,int(dynamic))!=cudaSuccess) ||
        cudaFuncGetAttributes(&a,fn)!=cudaSuccess || a.numRegs<=0 || a.numRegs>regs ||
        a.maxThreadsPerBlock<nt || a.localSizeBytes || a.sharedSizeBytes>total-dynamic ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,nt,dynamic)!=cudaSuccess ||
        blocks<residency) return false;
    checked=device;
    return true;
}
template<int KV>
__global__ void __launch_bounds__(256,2)
ri810_gu815(const MihLayerDispatch disp,const Ri690Tile* __restrict__ tiles,
           const uint32_t* __restrict__ x,const float* __restrict__ d,
           const int32_t* __restrict__ src,float* __restrict__ out,Ri690Completion* done) {
    constexpr int M=128,Sub=1;
    constexpr bool GU=true,Copy738=false;
    using namespace haro::mih_mma_v2;
    constexpr int N=(!GU && M==128)?64:32;
    constexpr int NB=GU?16:4, LD=GU?1024:2048;
    constexpr int U=(M==128?64:M)/16, V=N/32;
    constexpr int bucket=M==128?2:M==64?1:0;
    static_assert(Sub==1, "R2 emits A8/128 only");
    __shared__ Ri690Stage<KV,M,N,Sub> sm[2];
    __shared__ int sources[GU?M:1];
    const int tid=threadIdx.x, warp=tid>>5, g=(tid&31)>>2, j=tid&3;
    const int r0=(warp>>2)*64+g, c0=(warp&3)*(N/4);
    const uint4 meta=__ldg(reinterpret_cast<const uint4*>(tiles)+blockIdx.y);
    const int off=int(meta.z), live=int(meta.w);
    const int nout=blockIdx.x*N, role=GU?nout/512:2, n=GU?nout%512:nout;
    const uint8_t* base=reinterpret_cast<const uint8_t*>(uint64_t(meta.x)|(uint64_t(meta.y)<<32));
    const uint8_t* codes=base+disp.base_codes_off[role]+n*NB*8*KV;
    const uint16_t* scales=reinterpret_cast<const uint16_t*>(base+disp.base_scales_off[role])+n*NB;
    if constexpr (GU) {
        if (tid<M) sources[tid]=tid<live ? __ldg(src+off+tid) : 0;
        __syncthreads();
    }
    ri690_stage<KV,M,N,Sub,GU,Copy738>(sm[0],x,d,sources,off,live,codes,scales,0,done);
    float4 acc[V][U]={};
#pragma unroll 1
    for (int b=0;b<NB;++b) {
        if (b+1<NB) {
            ri690_stage<KV,M,N,Sub,GU,Copy738>(sm[(b+1)&1],x,d,sources,off,live,codes,scales,b+1,done);
            cp_async_wait_group<1>();
        } else cp_async_wait_group<0>();
        __syncthreads();
        auto& cur=sm[b&1];
        constexpr int words815=KV==8 ? 24 : 32;
        // HW_INVARIANT: 32x32 logical uint32 words, one writer and two
        // consumers. KV8 has a 16-word pitch. Recycle 8 words per row in
        // this bank only after all four reads by every writer complete.
        __shared__ __align__(16) uint32_t decoded815[32][words815];
        static_assert(sizeof(sm)+sizeof(sources)+sizeof(decoded815)==41600);
        unsigned local815[4];
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int ix=tid+256*i, a=ix&31;
            local815[i]=ri690_word<KV>(cur.w[ix>>5],2*a);
        }
        if constexpr (KV==8) __syncthreads();
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int ix=tid+256*i, a=ix&31, c=ix>>5;
            if constexpr (KV==8) {
                if (a>=24) cur.w[c][a-24]=local815[i];
                else decoded815[c][a]=local815[i];
            } else decoded815[c][a]=local815[i];
        }
        __syncthreads();
#pragma unroll
        for (int v=0;v<V;++v) {
            const int col=c0+v*8;
            const float s0=h2f_u16(cur.s[col+2*j]),s1=h2f_u16(cur.s[col+2*j+1]);
            // Reset here, never across two blocks with different scales.
            int4 dot[U]={};
#pragma unroll
            for (int u=0;u<4;++u) {
                const int a=8*u+j;
                unsigned b0,b1;
                if constexpr (KV==8) {
                    if (u==3) { b0=cur.w[col+g][j]; b1=cur.w[col+g][4+j]; }
                    else { b0=decoded815[col+g][a]; b1=decoded815[col+g][a+4]; }
                } else { b0=decoded815[col+g][a]; b1=decoded815[col+g][a+4]; }
                const int word=(8*u+j)^(4*(g&7));
#pragma unroll
                for (int i=0;i<U;++i) {
                    const int r=r0+16*i;
                    ri690_mma(dot[i],cur.x[r][word],cur.x[r+8][word],
                              cur.x[r][word^4],cur.x[r+8][word^4],b0,b1);
                }
            }
            if constexpr (Sub==1) {
#pragma unroll
                for (int i=0;i<U;++i) {
                    const int r=r0+16*i;
                    ri690_epilogue(acc[v][i],dot[i],cur.d[0][r],cur.d[0][r+8],s0,s1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int v=0;v<V;++v) {
        const int col=nout+c0+8*v+2*j;
#pragma unroll
        for (int i=0;i<U;++i) {
            const int r=r0+16*i;
            const float4 a=acc[v][i];
            if (r<live) *reinterpret_cast<float2*>(out+size_t(off+r)*LD+col)=make_float2(a.x,a.y);
            if (r+8<live) *reinterpret_cast<float2*>(out+size_t(off+r+8)*LD+col)=make_float2(a.z,a.w);
        }
    }
    // Retire after all warps write the output. Counts alone never certify SASS.
    __syncthreads();
    if (!tid) {
        atomicAdd(GU?&done->gu[bucket]:&done->down[bucket],1u);
        if (!blockIdx.x) atomicAdd(GU?&done->gu_rows:&done->down_rows,unsigned(live));
    }
}

template<int KV,int M,bool GU,int Sub,bool Copy738=false>
__global__ void __launch_bounds__((M==128?256:128),(M==128?2:4))
ri690_imma(const MihLayerDispatch disp,const Ri690Tile* __restrict__ tiles,
           const uint32_t* __restrict__ x,const float* __restrict__ d,
           const int32_t* __restrict__ src,float* __restrict__ out,Ri690Completion* done) {
    using namespace haro::mih_mma_v2;
    constexpr int N=(!GU && M==128)?64:32;
    constexpr int NB=GU?16:4, LD=GU?1024:2048;
    constexpr int U=(M==128?64:M)/16, V=N/32;
    constexpr int bucket=M==128?2:M==64?1:0;
    static_assert(Sub==1, "R2 emits A8/128 only");
    __shared__ Ri690Stage<KV,M,N,Sub> sm[2];
    __shared__ int sources[GU?M:1];
    const int tid=threadIdx.x, warp=tid>>5, g=(tid&31)>>2, j=tid&3;
    const int r0=(warp>>2)*64+g, c0=(warp&3)*(N/4);
    const uint4 meta=__ldg(reinterpret_cast<const uint4*>(tiles)+blockIdx.y);
    const int off=int(meta.z), live=int(meta.w);
    const int nout=blockIdx.x*N, role=GU?nout/512:2, n=GU?nout%512:nout;
    const uint8_t* base=reinterpret_cast<const uint8_t*>(uint64_t(meta.x)|(uint64_t(meta.y)<<32));
    const uint8_t* codes=base+disp.base_codes_off[role]+n*NB*8*KV;
    const uint16_t* scales=reinterpret_cast<const uint16_t*>(base+disp.base_scales_off[role])+n*NB;
    if constexpr (GU) {
        if (tid<M) sources[tid]=tid<live ? __ldg(src+off+tid) : 0;
        __syncthreads();
    }
    ri690_stage<KV,M,N,Sub,GU,Copy738>(sm[0],x,d,sources,off,live,codes,scales,0,done);
    float4 acc[V][U]={};
#pragma unroll 1
    for (int b=0;b<NB;++b) {
        if (b+1<NB) {
            ri690_stage<KV,M,N,Sub,GU,Copy738>(sm[(b+1)&1],x,d,sources,off,live,codes,scales,b+1,done);
            cp_async_wait_group<1>();
        } else cp_async_wait_group<0>();
        __syncthreads();
        const auto& cur=sm[b&1];
#pragma unroll
        for (int v=0;v<V;++v) {
            const int col=c0+v*8;
            const uint32_t* w=cur.w[col+g]+(Copy738 ? 2*(b&1) : 0);
            const float s0=h2f_u16(cur.s[col+2*j]),s1=h2f_u16(cur.s[col+2*j+1]);
            // Reset here, never across two blocks with different scales.
            int4 dot[U]={};
#pragma unroll
            for (int u=0;u<4;++u) {
                const int step=16*u+2*j;
                const unsigned b0=ri690_word<KV>(w,step), b1=ri690_word<KV>(w,step+8);
                const int word=(8*u+j)^(4*(g&7));
#pragma unroll
                for (int i=0;i<U;++i) {
                    const int r=r0+16*i;
                    ri690_mma(dot[i],cur.x[r][word],cur.x[r+8][word],
                              cur.x[r][word^4],cur.x[r+8][word^4],b0,b1);
                }
            }
            if constexpr (Sub==1) {
#pragma unroll
                for (int i=0;i<U;++i) {
                    const int r=r0+16*i;
                    ri690_epilogue(acc[v][i],dot[i],cur.d[0][r],cur.d[0][r+8],s0,s1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int v=0;v<V;++v) {
        const int col=nout+c0+8*v+2*j;
#pragma unroll
        for (int i=0;i<U;++i) {
            const int r=r0+16*i;
            const float4 a=acc[v][i];
            if (r<live) *reinterpret_cast<float2*>(out+size_t(off+r)*LD+col)=make_float2(a.x,a.y);
            if (r+8<live) *reinterpret_cast<float2*>(out+size_t(off+r+8)*LD+col)=make_float2(a.z,a.w);
        }
    }
    // Retire after all warps write the output. Counts alone never certify SASS.
    __syncthreads();
    if (!tid) {
        atomicAdd(GU?&done->gu[bucket]:&done->down[bucket],1u);
        if (!blockIdx.x) atomicAdd(GU?&done->gu_rows:&done->down_rows,unsigned(live));
    }
}

// The stock half kernels clamp nonfinite scales. Fail the experiment
// instead. Check only roles that do not already check inside IMMA.
__global__ void ri690_scales(const MihLayerDispatch disp,const Ri690Tile* tiles,
                            int cold,bool ig,bool id,Ri690Completion* status) {
    const int t=blockIdx.x, role=blockIdx.y;
    if (t>=cold && (role<2?ig:id)) return;
    const auto* raw=reinterpret_cast<const uint8_t*>(tiles[t].addr)+disp.base_scales_off[role];
    const auto* s=reinterpret_cast<const uint16_t*>(raw);
    unsigned bad=0;
    // 2048*512/128 FP16 scales per projection.
    for (int i=threadIdx.x;i<8192;i+=blockDim.x)
        bad|=((__ldg(s+i)&0x7c00u)==0x7c00u);
    if (bad) atomicOr(&status->fault,8u);
}

// Independent scalar products at strip corners. Re-derive q with cvt.rni,
// start from the FP16 view and reduce across warp lanes, bypassing both the
// byte staging and the MMA fragments. Run on the first packet per shape.
__global__ void ri690_check(const MihLayerDispatch disp,const Ri690Tile* tiles,
        const uint16_t* half_view,const int32_t* src,const float* out,
        int sub,Ri690Completion* status) {
    using namespace haro::mih_mma_v2;
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    const auto tile=tiles[blockIdx.x];
    const bool gu=src!=nullptr;
    const int K=gu?2048:512, ld=gu?1024:2048;
    const int row=tile.row_off+((warp&1)?tile.row_cnt-1:0);
    const int tok=gu?src[row]:row;
    const int out_c=(warp>>1)*(ld-1);
    const int role=gu?out_c/512:2;
    const uint8_t* p=reinterpret_cast<const uint8_t*>(tile.addr);
    float result=0;
    for (int b=0;b<K/128;++b) {
        const int ix=(gu?out_c%512:out_c)*(K/128)+b;
        const auto* w=reinterpret_cast<const uint32_t*>(p+disp.base_codes_off[role])+ix*(2*disp.kv);
        const float s=h2f_u16(reinterpret_cast<const uint16_t*>(p+disp.base_scales_off[role])[ix]);
        for (int part=0;part<sub;++part) {
            float peak=0;
            int sum=0;
            for (int r=0;r<4/sub;++r) {
                const int h=(part*(4/sub)+r)*32+lane;
                const float val=h2f_u16(half_view[size_t(tok)*K+128*b+h]);
                peak=fmaxf(peak,fabsf(val));
            }
#pragma unroll
            for (int i=16;i;i>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,i));
            for (int r=0;r<4/sub;++r) {
                const int h=(part*(4/sub)+r)*32+lane;
                const float val=h2f_u16(half_view[size_t(tok)*K+128*b+h]);
                const int qi=peak>0 ? __float2int_rn(__fdiv_rn(127.f*val,peak)) : 0;
                const int bit=(h/2)*disp.kv, lo=bit/32, hi=(lo+1)%(2*disp.kv);
                const unsigned v=__funnelshift_r(w[lo],w[hi],bit&31);
                const unsigned pair=disp.kv==4?c2_pair_f16x2<4>(v):disp.kv==5?c2_pair_f16x2<5>(v):
                    disp.kv==6?c2_pair_f16x2<6>(v):c2_pair_f16x2<8>(v);
                const int qw=__float2int_rn(32.f*h2f_u16(uint16_t(pair>>(16*(lane&1)))));
                sum+=qw*qi;
            }
#pragma unroll
            for (int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,i);
            result=__fmaf_rn(float(sum),__fmul_rn(s,__fdiv_rn(peak,4064.f)),result);
        }
    }
    if (!lane) {
        if (!isfinite(result) || result!=out[size_t(row)*ld+out_c]) atomicOr(&status->fault,4u);
        atomicAdd(&status->checks,1u);
    }
}

struct Ri690Span { int pos=0,n=0; };
struct Ri690Queue {
    Ri690Span cold[4], hot[3];
    int live=0;
    unsigned probe_gu=0,probe_down=0;
};
struct Ri690Totals {
    unsigned long long entries=0;
    long long layers=0,rows=0,eligible=0,gu[3]{},dn[3]{},gu_rows=0,dn_rows=0;
    long long guarded_layers=0, guarded_rows=0, partial_layers=0;
    long long gu_cta=0,dn_cta=0,checks=0,views=0;
    unsigned max_rows=0,max_tokens=0,peak_shift[2]{};
    long long rescued[2]{}, scratch_peak=0;
    int kv=0;
    unsigned probed_gu[9]{},probed_down[9]{}; // MIH1 wire ids 4/5/6/8
    unsigned long long copy738[2]{};
    double ms[6]{};
};
thread_local Ri690Totals ri690_totals;

template<bool GU>
static bool ri738_admit() {
    static thread_local int checked=-1;
    int device=-1,blocks=0;
    if (cudaGetDevice(&device)!=cudaSuccess) return false;
    if (device==checked) return true;
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a,ri690_imma<5,64,GU,1,true>)!=cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,ri690_imma<5,64,GU,1,true>,128,0)!=cudaSuccess)
        return false;
    const bool ok=a.binaryVersion>=80 && a.maxThreadsPerBlock>=128 && a.numRegs>0 && a.numRegs<=128 &&
                  a.localSizeBytes==0 && a.sharedSizeBytes==(GU?20352u:20096u) && blocks>=4;
    std::fprintf(stderr,"RI738_RESOURCE role=%s regs=%d smem=%zu local=%zu blocks_per_sm=%d usable=%d\n",
        GU?"gu":"down",a.numRegs,size_t(a.sharedSizeBytes),size_t(a.localSizeBytes),blocks,int(ok));
    if (ok) checked=device;
    return ok;
}

// HW_INVARIANT: split the grid at CUDA's y-dimension limit, not the
// input or expert count. No tile queue is truncated.
template<int KV, int M, bool GU, int Sub>
cudaError_t ri690_launch(const MihLayerDispatch& d,const Ri690Tile* tile,int count,
        const uint16_t* half_view,const uint32_t* a,const float* scales,
        const int32_t* index,float* y,Ri690Completion* status,
        bool integer,bool probe,cudaStream_t st) {
    constexpr int N=(!GU && M==128)?64:32;
    while (count) {
        const int n=std::min(count,65535);
        const dim3 grid((GU?1024:2048)/N,n);
        if constexpr (M==16) {
            if (integer) return cudaErrorInvalidValue;
            if constexpr (GU)
                mma_v2::mih_mma_v2_grouped_prefill_indexed_gu_kernel<KV,16,32,4>
                    <<<grid,128,0,st>>>(d,tile,n,half_view,index,y);
            else
                mma_v2::mih_mma_v2_grouped_prefill_kernel<KV,16,32,4,false>
                    <<<grid,128,0,st>>>(d,tile,n,half_view,y);
        } else if (integer) {
            if constexpr (GU && M==128 && Sub==1) {
                if (haro::v095::pf10().gu() && haro::v095::stats815().in_request) {
                    if (!limitGu815<KV>(reinterpret_cast<const void*>(ri810_gu815<KV>),256,128,41600,0,2,st)) {
                        haro::v095::stats815().note(haro::v095::Gu815,true,false,0,true);
                        return cudaErrorInvalidConfiguration;
                    }
                    ri810_gu815<KV><<<grid,256,0,st>>>(d,tile,a,scales,index,y,status);
                    if (cudaPeekAtLastError()!=cudaSuccess) return cudaErrorLaunchFailure;
                    haro::v095::stats815().note(haro::v095::Gu815,true,true,uint64_t(grid.x)*n*16);
                } else {
                    ri690_imma<KV,M,GU,Sub><<<grid,256,0,st>>>(d,tile,a,scales,index,y,status);
                }
            } else if constexpr (KV==5 && M==64 && Sub==1) {
                if (ri690_options().kv5_copy_m64) {
                    ri690_imma<5,64,GU,1,true><<<grid,128,0,st>>>(d,tile,a,scales,index,y,status);
                    ri690_totals.copy738[GU?0:1]+=n;
                } else {
                    ri690_imma<KV,M,GU,Sub><<<grid,128,0,st>>>(d,tile,a,scales,index,y,status);
                }
            } else {
                ri690_imma<KV,M,GU,Sub><<<grid,(M==128?256:128),0,st>>>
                    (d,tile,a,scales,index,y,status);
            }
            if (probe) {
                if (cudaGetLastError()!=cudaSuccess) return cudaErrorLaunchFailure;
                ri690_check<<<n,128,0,st>>>(d,tile,half_view,index,y,Sub,status);
            }
        } else {
            constexpr int WM=M==128?2:1, stages=M==32?3:2, min_blocks=M==128?1:2;
            cudaError_t rc;
            if constexpr (GU)
                rc=launch_v3_gu_bucket<KV,M,N,WM,4,stages,min_blocks>(d,tile,n,half_view,index,y,st);
            else
                rc=launch_v3_down_bucket<KV,M,N,WM,4,stages,min_blocks>(d,tile,n,half_view,y,st);
            if (rc!=cudaSuccess) return rc;
        }
        if (cudaGetLastError()!=cudaSuccess) return cudaErrorLaunchFailure;
        count-=n; tile+=n;
    }
    return cudaSuccess;
}

template<int KV,bool GU,int Sub>
bool ri690_project(const MihLayerDispatch& d,const Ri690Queue& q,const Ri690Tile* tiles,
        const uint16_t* half_view,const uint32_t* a,const float* scales,
        const int32_t* index,float* y,Ri690Completion* status,
        bool integer,cudaEvent_t after_hot,cudaStream_t st) {
    const unsigned probes=GU?q.probe_gu:q.probe_down;
    auto run=[&](auto height,Ri690Span s,bool use_i,bool probe) {
        constexpr int H=decltype(height)::value;
        return ri690_launch<KV,H,GU,Sub>(d,tiles+s.pos,s.n,half_view,a,scales,index,y,
                                         status,use_i,probe,st)==cudaSuccess;
    };
    using H128=std::integral_constant<int,128>;
    using H64=std::integral_constant<int,64>;
    using H32=std::integral_constant<int,32>;
    using H16=std::integral_constant<int,16>;
    return run(H128{},q.hot[2],integer,probes&4) &&
           run(H64{}, q.hot[1],integer,probes&2) &&
           run(H32{}, q.hot[0],integer,probes&1) &&
           cudaEventRecord(after_hot,st)==cudaSuccess &&
           run(H128{},q.cold[3],false,false) &&
           run(H64{}, q.cold[2],false,false) &&
           run(H32{}, q.cold[1],false,false) &&
           run(H16{}, q.cold[0],false,false);
}

struct Ri690Events {
    cudaStream_t stream;
    cudaEvent_t ev[7]{};
    bool pending=false;
    explicit Ri690Events(cudaStream_t s):stream(s){}
    bool init() {
        for (auto& e:ev) if (cudaEventCreate(&e)!=cudaSuccess) return false;
        return true;
    }
    ~Ri690Events() {
        if (pending) (void)cudaStreamSynchronize(stream);
        for (auto e:ev) if (e) (void)cudaEventDestroy(e);
    }
};

// prefill.cpp builds src from ordered token indices in [0,T).
// Qwen4 dimensions are the wire geometry. The old output buffers are
// disjoint and re-used only over dead lifetimes (prefill.cpp 3369-74).
template<int KV>
int ri690_layer(const MihLayerDispatch& disp, const int32_t* order, int groups,
        const int32_t* off,const int32_t* cnt,const uint16_t* mixed,const int32_t* src,
        int rows,int unique,uint16_t* xs,float* gu,uint16_t* hh,float* dm,
        cudaStream_t st,MihPrefillMap* resolved,
        void (*edge)(void*,int),void* cookie) {
    const auto opt=ri690_options();
    // HW_INVARIANT: an entire layer must have a device allocation, or an explicit
    // slot certificate for every expert. Unknown resolution fails closed to HMMA.
    const bool resident=resolved ? resolved->ri708_full : (disp.base_resident && disp.base_layer_dev);
    const bool blocked=opt.resident_only && !resident && (opt.gu || opt.down);
    if (disp.d_model!=2048 || disp.d_ff!=512 || unique<=0 || unique>rows ||
        int64_t(unique)*8!=rows || (reinterpret_cast<uintptr_t>(xs)&15u) ||
        !disp.base_expert_bytes || !haro::kernels::v095::tensor_device()) return 1;
    for (int role=0;role<3;++role) {
        const auto bo=disp.base_codes_off[role], so=disp.base_scales_off[role];
        if (bo%16 || so%2 || bo>disp.base_expert_bytes || so>disp.base_expert_bytes ||
            8192u*8u*KV>disp.base_expert_bytes-bo || 8192u*2u>disp.base_expert_bytes-so) return 1;
    }
    if constexpr (KV==5) {
        if (opt.kv5_copy_m64 && !blocked) {
            // All offsets and bounds were checked above. Sorted order is not a wire assumption.
            if (disp.base_expert_bytes!=1032192ull) return 1;
            for (int i=0;i<6;++i) for (int j=i+1;j<6;++j) {
                const uint64_t a=i<3 ? disp.base_codes_off[i] : disp.base_scales_off[i-3];
                const uint64_t b=j<3 ? disp.base_codes_off[j] : disp.base_scales_off[j-3];
                if (a<b+(j<3?327680u:16384u) && b<a+(i<3?327680u:16384u)) return 1;
            }
            if ((opt.gu && !ri738_admit<true>()) || (opt.down && !ri738_admit<false>())) return 1;
        }
    }
    if (edge) edge(cookie,0); // build route queues
    Ri690Queue q;
    std::vector<Ri690Tile> bins[7], flat;
    int cursor=0;
    for (int i=0;i<groups;++i) {
        const int e=order[i];
        if (e<0 || e>=disp.n_experts || off[e]!=cursor || cnt[e]<=0 || cnt[e]>rows-cursor) return 1;
        const auto addr=prefill_address(disp,e,resolved);
        if (!addr || (addr&15u)) return 1;
        int rem=cnt[e];
        while (rem) {
            // The v3 breakpoints choose a hardware tile, never a maximum m.
            // For thresholds beyond 128, admit complete strips of qualifying
            // experts only. Explicit sub-20 experiments use a masked 32 tile.
            const int h=rem>=96?128:rem>=48?64:rem>=20 || rem>=opt.min_m?32:16;
            const int rc=std::min(h,rem);
            const bool hot=!blocked && cnt[e]>=opt.min_m && (rc>=opt.min_m || rc==128);
            const int b=h==128?3:h==64?2:h==32?1:0;
            if (hot && !b) return 1;
            bins[hot?b+3:b].push_back({addr,cursor,rc});
            if (hot) q.live+=rc;
            if (haro::v095::pf10().gu() && !(hot && h==128))
                haro::v095::stats815().note(haro::v095::Gu815,false,false,0);
            cursor+=rc; rem-=rc;
        }
    }
    if (cursor!=rows) return 1;
    auto& totals=ri690_totals;
    for (int b=0;b<7;++b) {
        auto& s=b<4?q.cold[b]:q.hot[b-4];
        s={int(flat.size()),int(bins[b].size())};
        flat.insert(flat.end(),bins[b].begin(),bins[b].end());
        if (b>=4 && s.n) {
            const unsigned bit=1u<<(b-4);
            if (opt.gu && !(totals.probed_gu[KV]&bit)) q.probe_gu|=bit;
            if (opt.down && !(totals.probed_down[KV]&bit)) q.probe_down|=bit;
        }
    }
    // Scratch is a checked slice of Xs. No new cudaMalloc or cache. The
    // high water mark below keeps the tile/status/route tables disjoint
    // from BOTH the indexed GU half view and the later DOWN A8 view.
    // HW_INVARIANT: prefill.cpp allocates [T*8,2048] FP16, including tails.
    static_assert(sizeof(size_t)>=8 && sizeof(unsigned)==4 && sizeof(Ri690Tile)==16);
    const size_t full=size_t(rows)*2048*sizeof(uint16_t);
    const size_t gu_view=size_t(unique)*2048*sizeof(uint16_t);
    const size_t dn_view=size_t(rows)*(512+4*sizeof(float));
    const size_t start=std::max(gu_view,dn_view);
    const size_t meta=flat.size()*sizeof(Ri690Tile);
    const size_t workspace=meta+sizeof(Ri690Completion)+size_t(rows)*(sizeof(int32_t)+sizeof(unsigned));
    if (flat.empty() || (start&15u) || start>full || workspace>full-start ||
        size_t(unique)*(2048+16*sizeof(float))>size_t(rows)*2048*sizeof(float)) {
        std::fprintf(stderr,"RI690 invalid workspace rows=%d tokens=%d begin=%zu bytes=%zu capacity=%zu\n",
                     rows,unique,start,workspace,full);
        return 1;
    }
    auto* tiles=reinterpret_cast<Ri690Tile*>(reinterpret_cast<uint8_t*>(xs)+start);
    auto* status=reinterpret_cast<Ri690Completion*>(tiles+flat.size());
    auto* shifts=reinterpret_cast<unsigned*>(status+1);
    auto* routes=reinterpret_cast<int32_t*>(shifts+rows);
    Ri690Completion result{};
    Ri690Events watch(st);
    if (!watch.init()) return 2;
    watch.pending=true;
    if (cudaMemcpyAsync(tiles,flat.data(),meta,cudaMemcpyHostToDevice,st)!=cudaSuccess ||
        cudaMemsetAsync(status,0,sizeof(*status),st)!=cudaSuccess) return 2;
    if (resolved) for (const auto& t:flat) resolved->count(t.addr,disp.base_expert_bytes);
    auto mark=[&](int n){ return cudaEventRecord(watch.ev[n],st)==cudaSuccess; };
    // pack_ms includes the fallback-scale guard and both activation views.
    // Dm provides 8192 bytes per routed row, enough for 2112 per unique
    // token. Xs becomes dead after GU and provides 4096 per routed row,
    // enough for 528 per down row. Metadata remains in its disjoint tail.
    auto* gx=reinterpret_cast<uint32_t*>(dm);
    auto* gd=reinterpret_cast<float*>(gx+size_t(unique)*512);
    auto* dx=reinterpret_cast<uint32_t*>(xs);
    auto* dd=reinterpret_cast<float*>(dx+size_t(rows)*128);
    const bool ig=opt.gu && q.live, id=opt.down && q.live;
    if (edge) edge(cookie,1); // device work starts after table uploads
    if (!mark(0)) return 2;
    if (!ig || !id || q.hot[0].pos) {
        ri690_scales<<<dim3(unsigned(flat.size()),3),256,0,st>>>
            (disp,tiles,q.hot[0].pos,ig,id,status);
        if (cudaGetLastError()!=cudaSuccess) return 2;
    }
    // HW_INVARIANT: CUDA x-grid limit 2^31-1, int32 tile ABI. All
    // offsets for views, FP32 row strides and block indices use size_t.
    const unsigned restore_grid=(unsigned(rows)+255u)/256u;
    if (ig) ri690_pack<false,1><<<unique,512,0,st>>>(mixed,nullptr,xs,gx,gd,shifts,src,routes,status);
    else ri690_pack<false,0><<<unique,512,0,st>>>(mixed,nullptr,xs,nullptr,nullptr,shifts,src,routes,status);
    if (cudaGetLastError()!=cudaSuccess || !mark(1)) return 2;
    if (resolved) resolved->phase(MihPrefillMap::gu);
    if (!ri690_project<KV,true,1>(disp,q,tiles,xs,gx,gd,routes,gu,status,ig,watch.ev[2],st)) return 2;
    ri690_restore<<<restore_grid,256,0,st>>>(gu,shifts,routes,unique,rows,status);
    if (cudaGetLastError()!=cudaSuccess || !mark(3)) return 2;
    if (resolved) resolved->phase(MihPrefillMap::activation);
    if (!id) ri690_pack<true,0><<<rows,128,0,st>>>(nullptr,gu,hh,nullptr,nullptr,shifts,nullptr,nullptr,status);
    else ri690_pack<true,1><<<rows,128,0,st>>>(nullptr,gu,hh,dx,dd,shifts,nullptr,nullptr,status);
    if (cudaGetLastError()!=cudaSuccess || !mark(4)) return 2;
    if (resolved) resolved->phase(MihPrefillMap::down);
    if (!ri690_project<KV,false,1>(disp,q,tiles,hh,dx,dd,nullptr,dm,status,id,watch.ev[5],st)) return 2;
    ri690_restore<<<restore_grid,256,0,st>>>(dm,shifts,nullptr,unique,rows,status);
    if (cudaGetLastError()!=cudaSuccess || !mark(6)) return 2;
    if (resolved) resolved->phase(MihPrefillMap::end);
    if (edge) edge(cookie,2); // before status download and mandatory fence
    // Fail before moe_combine. Charge event, status copy, wait and any
    // launch overhead to observed wall time, never to the GPU-only phases.
    if (cudaMemcpyAsync(&result,status,sizeof(result),cudaMemcpyDeviceToHost,st)!=cudaSuccess ||
        cudaStreamSynchronize(st)!=cudaSuccess) return 2;
    watch.pending=false;
    unsigned expected=0;
    if (result.fault || result.gu_rows!=unsigned(ig?q.live:0) ||
        result.down_rows!=unsigned(id?q.live:0)) {
        std::fprintf(stderr,"RI690 invalid layer fault=%u kv=%d tokens=%d routed=%d gu=%u/%d down=%u/%d "
                     "gu_bad_plus1=%u down_bad_plus1=%u gu_rescaled=%u down_rescaled=%u "
                     "bits=1:source,2:scale,4:dot,8:half_scale,16:walsh,32:half,64:route,128:shift,256:restore\n",
                     result.fault,KV,unique,rows,result.gu_rows,ig?q.live:0,result.down_rows,id?q.live:0,
                     result.bad_row_plus_one[0],result.bad_row_plus_one[1],result.recovered[0],result.recovered[1]);
        return 2;
    }
    for (int b=0;b<3;++b) {
        const unsigned n=q.hot[b].n;
        if (result.gu[b]!=(ig?32u*n:0u) || result.down[b]!=(id?(b==2?32u:64u)*n:0u)) return 2;
        expected+=4u*n*(((q.probe_gu>>b)&1)+((q.probe_down>>b)&1));
        totals.gu[b]+=ig?n:0;
        totals.dn[b]+=id?n:0;
        totals.gu_cta+=result.gu[b]; totals.dn_cta+=result.down[b];
    }
    if (expected!=result.checks) return 2;
    totals.checks+=expected;
    totals.probed_gu[KV]|=q.probe_gu;
    totals.probed_down[KV]|=q.probe_down;
    totals.gu_rows+=result.gu_rows; totals.dn_rows+=result.down_rows;
    totals.max_rows=std::max(totals.max_rows,unsigned(rows));
    totals.max_tokens=std::max(totals.max_tokens,unsigned(unique));
    if (workspace>size_t(totals.scratch_peak)) totals.scratch_peak=static_cast<long long>(workspace);
    for (int side=0;side<2;++side) {
        totals.rescued[side]+=result.recovered[side];
        totals.peak_shift[side]=std::max(totals.peak_shift[side],result.max_shift[side]);
    }
    totals.eligible+=q.live;
    totals.kv|=(1<<KV);
    ++totals.layers; totals.rows+=rows;
    totals.partial_layers+=!resident;
    if (blocked) { ++totals.guarded_layers; totals.guarded_rows+=rows; }
    totals.views+=ig?unique:0;
    for (int i=0;i<6;++i) {
        float ms=0;
        if (cudaEventElapsedTime(&ms,watch.ev[i],watch.ev[i+1])!=cudaSuccess) return 2;
        totals.ms[i]+=ms;
    }
    return 0;
}
#endif
}  // namespace

Ri690Options& ri690_options() noexcept {
    static Ri690Options options;
    return options;
}

void ri690_report(bool reset_only) noexcept {
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    const auto& c=ri690_options();
    auto& t=ri690_totals;
    if (!reset_only)
        std::fprintf(stderr,"RI727_ROUTE permanent=%llu total=%llu eligible=%d active=%d entries=%llu fallback_rows=%lld\n",
            (unsigned long long)c.permanent,(unsigned long long)c.total,int(c.eligible()),int(c.active()),
            t.entries,t.rows-t.gu_rows);
    if (!c.active() && !t.entries) { t=Ri690Totals{}; return; }
    if (!reset_only) {
        if (c.kv5_copy_m64)
            std::fprintf(stderr,"RI738_COPY gu_m64=%llu down_m64=%llu\n",t.copy738[0],t.copy738[1]);
        std::fprintf(stderr,
            "RI690_STATS gu=%d down=%d min_m=%d profile=%d kv_mask=%d layers=%lld rows=%lld "
            "eligible=%lld imma_gu_strips_32=%lld imma_gu_strips_64=%lld imma_gu_strips_128=%lld "
            "imma_gu_rows=%lld imma_fp16_fallback_rows=%lld imma_down_strips=%lld "
            "imma_down_subblocks=%d imma_down_rows=%lld dn32=%lld dn64=%lld dn128=%lld "
            "gu_ctas=%lld down_ctas=%lld checked_dots=%lld unique_packed=%lld "
            "pack_ms=%.6f gu_ms=%.6f gu_hot_ms=%.6f activation_pack_ms=%.6f "
            "down_ms=%.6f down_hot_ms=%.6f max_tokens_chunk=%u max_routed_rows=%u scratch_peak=%lld "
            "gu_rescaled=%lld down_rescaled=%lld gu_max_shift=%u down_max_shift=%u resident_only=%d partial_layers=%lld guarded_layers=%lld guarded_rows=%lld\n",
            c.gu,c.down,c.min_m,c.profile,t.kv,t.layers,t.rows,t.eligible,t.gu[0],t.gu[1],t.gu[2],
            t.gu_rows,t.rows-t.gu_rows,t.dn[0]+t.dn[1]+t.dn[2],c.sub,t.dn_rows,t.dn[0],t.dn[1],t.dn[2],
            t.gu_cta,t.dn_cta,t.checks,t.views,t.ms[0],t.ms[1]+t.ms[2],t.ms[1],t.ms[3],
            t.ms[4]+t.ms[5],t.ms[4],t.max_tokens,t.max_rows,t.scratch_peak,
            t.rescued[0],t.rescued[1],t.peak_shift[0],t.peak_shift[1],
            c.resident_only,t.partial_layers,t.guarded_layers,t.guarded_rows);
    }
    t=Ri690Totals{};
#else
    (void)reset_only;
#endif
}

int mih_mma_v2_prefill_layer_cuda(const MihLayerDispatch& disp,
                                  const int32_t* order_host, int64_t n_groups,
                                  const int32_t* off_host, const int32_t* cnt_host,
                                  const uint16_t* mixed_h_f16, const int32_t* src_dev,
                                  int64_t total_rows,
                                  uint16_t* xs_f16, float* gu_f32, uint16_t* hh_f16, float* dm_f32,
                                  void* tile_scratch_dev, size_t tile_scratch_bytes,
                                  void* stream,
                                  int64_t n_unique_tok, MihPrefillMap* resolved,
        void (*edge)(void*,int),void* cookie) {
    if (!disp.base_layer_dev || disp.res_tier != 0 || disp.is_5trit ||
        !(disp.kv == 4 || disp.kv == 5 || disp.kv == 6 || (disp.kv==8 && ri690_options().active())) ||
        (disp.d_model % 128) != 0 || (disp.d_ff % 128) != 0 ||
        !order_host || !off_host || !cnt_host || !mixed_h_f16 || !src_dev ||
        !xs_f16 || !gu_f32 || !hh_f16 || !dm_f32 || !tile_scratch_dev) {
        return 1;
    }
    if (n_groups <= 0 || total_rows <= 0) return 0;
    if (n_groups>disp.n_experts || total_rows>INT32_MAX || (uintptr_t(tile_scratch_dev)&15u) ||
        (resolved && disp.kv!=5 && disp.kv!=6)) return 1;

#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    if (ri690_options().active()) {
        ++ri690_totals.entries; // independent of timing, before forming any queues
        if (haro::v095::mih_on() || n_unique_tok<=0 || n_unique_tok>total_rows ||
            n_unique_tok*8!=total_rows) return 1; // HW_INVARIANT: MIH1 full top-8 ABI
        auto call=[&](auto k) {
            return ri690_layer<decltype(k)::value>(disp,order_host,int(n_groups),off_host,cnt_host,
                mixed_h_f16,src_dev,int(total_rows),int(n_unique_tok),xs_f16,gu_f32,hh_f16,dm_f32,
                reinterpret_cast<cudaStream_t>(stream),resolved,edge,cookie);
        };
        switch (disp.kv) {
            case 4: return call(std::integral_constant<int,4>{});
            case 5: return call(std::integral_constant<int,5>{});
            case 6: return call(std::integral_constant<int,6>{});
            case 8: return call(std::integral_constant<int,8>{});
            default: return 1;
        }
    }
    if (v095k::eligible(disp)) {
        for (int64_t gi=0; gi<n_groups; ++gi) {
            const int e=order_host[gi];
            if (e<0 || e>=disp.n_experts) return 1;
            const int o=off_host[e], nr=cnt_host[e];
            if (o<0 || nr<=0 || int64_t(o)+nr>total_rows) return 1;
            const uint64_t addr_e = prefill_address(disp, e, resolved);
            if (!addr_e) return 1;
            const auto st=static_cast<cudaStream_t>(stream);
            auto* xs=xs_f16+size_t(o)*2048;
            mma_v2::mih_mma_v2_gather_wht128_f16_kernel<<<nr*4,128,0,st>>>(
                mixed_h_f16,src_dev+o,xs,nr,2048);
            const v095k::Plan one{nullptr,nullptr,nullptr,nullptr,nullptr,
                               reinterpret_cast<const uint8_t*>(addr_e),nr};
            auto* gu=gu_f32+size_t(o)*1024;
            auto* hh=hh_f16+size_t(o)*512;
            v095k::launch<true,false>(disp,one,1,nr,xs,gu,nullptr,st);
            mma_v2::mih_mma_v2_swiglu_wht128_f16_kernel<<<nr,128,0,st>>>(gu,hh,nr,512);
            v095k::launch<false,false>(disp,one,1,nr,hh,dm_f32+size_t(o)*2048,nullptr,st);
        }
        return cudaGetLastError()==cudaSuccess ? 0 : 2;
    }
#endif
    int32_t max_cnt = 1;
    for (int64_t gi = 0; gi < n_groups; ++gi) {
        const int e=order_host[gi];
        if (e<0 || e>=disp.n_experts) return 1;
        const int32_t c = cnt_host[e];
        if (c<1 || off_host[e]<0 || int64_t(off_host[e])+c>total_rows) return 1;
        if (c > max_cnt) max_cnt = c;
    }
    static const int ctam_override = [] {
        const char* v = std::getenv("HARO_MIH_MMA_CTAM");
        if (v && (v[0] == '1' || v[0] == '3' || v[0] == '6')) {
            const int x = std::atoi(v);
            if (x == 16 || x == 32 || x == 64) return x;
        }
        return 32;  // 32: 3-stage cp.async + w_reg[8] reg-cache + 0-way SMEM bank conflicts + 3 CTAs/SM!
    }();
    const int cta_m = (max_cnt <= 16) ? 16 : ((ctam_override == 64 && max_cnt > 32) ? 64 : ((ctam_override == 16) ? 16 : 32));

    auto& ring = mih_mma_tile_ring();
    std::lock_guard<std::mutex> lk(ring.mu);
    if (!ring.ensure()) return 2;
    if (tile_scratch_bytes < static_cast<size_t>(MihMmaTileRing::kSlots) * MihMmaTileRing::kSlotBytes) return 1;

    const int slot = ring.cursor;
    ring.cursor = (ring.cursor + 1) % MihMmaTileRing::kSlots;
    if (ring.armed[slot]) {
        if (cudaEventSynchronize(ring.ev[slot]) != cudaSuccess) return 2;
    }

    const bool use_v3 = haro_mih_mma_prefill_v3_on() || haro_widem_dense_on();
    static const int v3_max_ctam_env = [] {
        const char* v = std::getenv("HARO_MIH_MMA_V3_MAX_CTAM");
        if (v && v[0]) {
            const int x = std::atoi(v);
            if (x == 32 || x == 64 || x == 128) return x;
        }
        return 128;
    }();
    int v3_max_ctam = v3_max_ctam_env;
    if (haro_widem_dense_on()) {
        const auto wp = haro::kernels::lop3_widem::plan_wide_m_dense_tile(
            static_cast<int>(max_cnt), disp.d_model, disp.kv, haro_mih_runtime_sm_arch(), /*allow_wide_m_dense=*/true, !disp.base_resident);
        if (wp.use_dense_coalesce && wp.cta_m > v3_max_ctam) {
            v3_max_ctam = wp.cta_m;
        }
        // Keep kernel instantiated in binary for sm_89 SASS verification (unreachable unless explicitly probed).
        if (total_rows < 0) {
            haro_r98_widem_evict_first_probe_kernel<4><<<1, 128, 0, nullptr>>>(nullptr, nullptr, 0, nullptr);
            haro_r98_widem_evict_first_probe_kernel<5><<<1, 128, 0, nullptr>>>(nullptr, nullptr, 0, nullptr);
            haro_r98_widem_evict_first_probe_kernel<6><<<1, 128, 0, nullptr>>>(nullptr, nullptr, 0, nullptr);
        }
    }

    mma_v2::MihMmaMTile* h_tiles = ring.host[slot];
    int n_m_tiles = 0;
    int off128 = 0, n128 = 0, off64 = 0, n64 = 0, off32 = 0, n32 = 0, off16 = 0, n16 = 0;
    if (use_v3) {
        std::vector<mma_v2::MihMmaMTile> b128, b64, b32, b16;
        b64.reserve(static_cast<size_t>(n_groups));
        b32.reserve(static_cast<size_t>(n_groups));
        b16.reserve(static_cast<size_t>(n_groups));
        for (int64_t gi = 0; gi < n_groups; ++gi) {
            const int32_t e = order_host[gi];
            const uint64_t addr=prefill_address(disp,e,resolved);
            if (!addr) return 1;
            const int32_t o0 = off_host[e];
            int32_t r = 0;
            int32_t rem = cnt_host[e];
            while (v3_max_ctam >= 128 && rem >= 96) {
                const int32_t rc = (rem < 128) ? rem : 128;
                b128.push_back(mma_v2::MihMmaMTile{addr, o0 + r, rc});
                r += rc; rem -= rc;
            }
            while (v3_max_ctam >= 64 && rem >= 48) {
                const int32_t rc = (rem < 64) ? rem : 64;
                b64.push_back(mma_v2::MihMmaMTile{addr, o0 + r, rc});
                r += rc; rem -= rc;
            }
            while (rem >= 20) {
                const int32_t rc = (rem < 32) ? rem : 32;
                b32.push_back(mma_v2::MihMmaMTile{addr, o0 + r, rc});
                r += rc; rem -= rc;
            }
            while (rem > 0) {
                const int32_t rc = (rem < 16) ? rem : 16;
                b16.push_back(mma_v2::MihMmaMTile{addr, o0 + r, rc});
                r += rc; rem -= rc;
            }
        }
        const size_t tot = b128.size() + b64.size() + b32.size() + b16.size();
        if (tot > static_cast<size_t>(MihMmaTileRing::kMaxTiles)) return 3;
        off128 = 0; n128 = static_cast<int>(b128.size());
        if (n128 > 0) std::memcpy(h_tiles + off128, b128.data(), static_cast<size_t>(n128) * sizeof(mma_v2::MihMmaMTile));
        off64 = off128 + n128; n64 = static_cast<int>(b64.size());
        if (n64 > 0) std::memcpy(h_tiles + off64, b64.data(), static_cast<size_t>(n64) * sizeof(mma_v2::MihMmaMTile));
        off32 = off64 + n64; n32 = static_cast<int>(b32.size());
        if (n32 > 0) std::memcpy(h_tiles + off32, b32.data(), static_cast<size_t>(n32) * sizeof(mma_v2::MihMmaMTile));
        off16 = off32 + n32; n16 = static_cast<int>(b16.size());
        if (n16 > 0) std::memcpy(h_tiles + off16, b16.data(), static_cast<size_t>(n16) * sizeof(mma_v2::MihMmaMTile));
        n_m_tiles = static_cast<int>(tot);
    } else {
        for (int64_t gi = 0; gi < n_groups; ++gi) {
            const int32_t e = order_host[gi];
            const uint64_t addr=prefill_address(disp,e,resolved);
            if (!addr) return 1;
            const int32_t o0 = off_host[e];
            const int32_t ne = cnt_host[e];
            for (int32_t r = 0; r < ne; r += cta_m) {
                if (n_m_tiles >= MihMmaTileRing::kMaxTiles) return 3;
                const int32_t rc = (ne - r < cta_m) ? (ne - r) : cta_m;
                h_tiles[n_m_tiles++] = mma_v2::MihMmaMTile{addr, o0 + r, rc};
            }
        }
    }
    if (n_m_tiles == 0) return 0;

    const auto st = reinterpret_cast<cudaStream_t>(stream);
    auto* d_tiles = reinterpret_cast<mma_v2::MihMmaMTile*>(
        reinterpret_cast<uint8_t*>(tile_scratch_dev) + static_cast<size_t>(slot) * MihMmaTileRing::kSlotBytes);

    if (cudaMemcpyAsync(d_tiles, h_tiles, static_cast<size_t>(n_m_tiles) * sizeof(mma_v2::MihMmaMTile),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return 2;
    }

    const bool use_basis_persist = haro_basis_persist_on() && n_unique_tok > 0 && n_unique_tok <= total_rows;
    if (use_basis_persist) {
        // Leap #3: Rotate ONLY n_unique_tok rows once (8x fewer WHTs, 8 MiB L2-resident) -> indexed Gate+Up reads via src_dev.
        const unsigned rot_grid = static_cast<unsigned>((n_unique_tok * (disp.d_model / 128) + 3) / 4);
        mma_v2::mih_mma_v2_gather_wht128_f16_kernel<<<rot_grid, 128, 0, st>>>(
            mixed_h_f16, nullptr, xs_f16, static_cast<int>(n_unique_tok), disp.d_model);
    } else {
        const unsigned rot_grid = static_cast<unsigned>((total_rows * (disp.d_model / 128) + 3) / 4);
        mma_v2::mih_mma_v2_gather_wht128_f16_kernel<<<rot_grid, 128, 0, st>>>(
            mixed_h_f16, src_dev, xs_f16, static_cast<int>(total_rows), disp.d_model);
    }

    if (resolved) {
        for (int j=0;j<n_m_tiles;++j) resolved->count(h_tiles[j].addr,disp.base_expert_bytes);
        resolved->phase(MihPrefillMap::gu);
    }
    const int rc = use_v3
        ? dispatch_v3_buckets(disp, d_tiles, off128, n128, off64, n64, off32, n32, off16, n16,
                              xs_f16, use_basis_persist ? src_dev : nullptr,
                              gu_f32, hh_f16, dm_f32, total_rows, st, resolved)
        : dispatch_prefill_tiles(disp, cta_m, d_tiles, n_m_tiles, xs_f16,
                                 use_basis_persist ? src_dev : nullptr,
                                 gu_f32, hh_f16, dm_f32, total_rows, st, resolved);
    if (resolved) resolved->phase(MihPrefillMap::end);
    // Fence even a partial dispatch before recycling the pinned page.
    if (cudaEventRecord(ring.ev[slot], st) != cudaSuccess) {
        (void)cudaStreamSynchronize(st);
        return 2;
    }
    ring.armed[slot] = true;
    return rc;
}

int mih_mma_v2_prefill_single_cuda(const MihLayerDispatch& disp, int expert_idx, int nr,
                                   uint16_t* xs_f16, float* gu_f32, uint16_t* hh_f16, float* dm_f32,
                                   void* tile_scratch_dev, size_t tile_scratch_bytes,
                                   void* stream, MihPrefillMap* resolved) {
    if (!disp.base_layer_dev || disp.res_tier != 0 || disp.is_5trit ||
        !(disp.kv == 4 || disp.kv == 5 || disp.kv == 6) ||
        expert_idx < 0 || expert_idx >= disp.n_experts ||
        (disp.d_model % 128) != 0 || (disp.d_ff % 128) != 0 ||
        !xs_f16 || !gu_f32 || !hh_f16 || !dm_f32 || !tile_scratch_dev) {
        return 1;
    }
    if (nr <= 0) return 0;
    const uint64_t addr=prefill_address(disp,expert_idx,resolved);
    if (!addr || (uintptr_t(tile_scratch_dev)&15u)) return 1;
#if !defined(__HIPCC__) && !defined(HARO_USE_HIP)
    if (v095k::eligible(disp)) {
        const auto st=static_cast<cudaStream_t>(stream);
        const v095k::Plan one{nullptr,nullptr,nullptr,nullptr,nullptr,
                            reinterpret_cast<const uint8_t*>(addr),nr};
        mma_v2::mih_mma_v2_gather_wht128_f16_kernel<<<nr*4,128,0,st>>>(xs_f16,nullptr,xs_f16,nr,2048);
        v095k::launch<true,false>(disp,one,1,nr,xs_f16,gu_f32,nullptr,st);
        mma_v2::mih_mma_v2_swiglu_wht128_f16_kernel<<<nr,128,0,st>>>(gu_f32,hh_f16,nr,512);
        v095k::launch<false,false>(disp,one,1,nr,hh_f16,dm_f32,nullptr,st);
        return cudaGetLastError()==cudaSuccess ? 0 : 2;
    }
#endif
    const int cta_m = (nr <= 16) ? 16 : ((nr <= 32) ? 32 : 64);

    auto& ring = mih_mma_tile_ring();
    std::lock_guard<std::mutex> lk(ring.mu);
    if (!ring.ensure()) return 2;
    if (tile_scratch_bytes < static_cast<size_t>(MihMmaTileRing::kSlots) * MihMmaTileRing::kSlotBytes) return 1;

    const int slot = ring.cursor;
    ring.cursor = (ring.cursor + 1) % MihMmaTileRing::kSlots;
    if (ring.armed[slot]) {
        if (cudaEventSynchronize(ring.ev[slot]) != cudaSuccess) return 2;
    }

    const bool use_v3 = haro_mih_mma_prefill_v3_on();
    mma_v2::MihMmaMTile* h_tiles = ring.host[slot];
    int n_m_tiles = 0;
    int off128 = 0, n128 = 0, off64 = 0, n64 = 0, off32 = 0, n32 = 0, off16 = 0, n16 = 0;
    if (use_v3) {
        int r = 0, rem = nr;
        off128 = 0;
        while (rem >= 96) {
            if (n_m_tiles >= MihMmaTileRing::kMaxTiles) return 3;
            const int rc = (rem < 128) ? rem : 128;
            h_tiles[n_m_tiles++] = mma_v2::MihMmaMTile{addr, r, rc};
            r += rc; rem -= rc; ++n128;
        }
        off64 = n_m_tiles;
        while (rem >= 48) {
            if (n_m_tiles >= MihMmaTileRing::kMaxTiles) return 3;
            const int rc = (rem < 64) ? rem : 64;
            h_tiles[n_m_tiles++] = mma_v2::MihMmaMTile{addr, r, rc};
            r += rc; rem -= rc; ++n64;
        }
        off32 = n_m_tiles;
        while (rem >= 20) {
            if (n_m_tiles >= MihMmaTileRing::kMaxTiles) return 3;
            const int rc = (rem < 32) ? rem : 32;
            h_tiles[n_m_tiles++] = mma_v2::MihMmaMTile{addr, r, rc};
            r += rc; rem -= rc; ++n32;
        }
        off16 = n_m_tiles;
        while (rem > 0) {
            if (n_m_tiles >= MihMmaTileRing::kMaxTiles) return 3;
            const int rc = (rem < 16) ? rem : 16;
            h_tiles[n_m_tiles++] = mma_v2::MihMmaMTile{addr, r, rc};
            r += rc; rem -= rc; ++n16;
        }
    } else {
        for (int r = 0; r < nr; r += cta_m) {
            if (n_m_tiles >= MihMmaTileRing::kMaxTiles) return 3;
            const int rc = (nr - r < cta_m) ? (nr - r) : cta_m;
            h_tiles[n_m_tiles++] = mma_v2::MihMmaMTile{addr, r, rc};
        }
    }

    const auto st = reinterpret_cast<cudaStream_t>(stream);
    auto* d_tiles = reinterpret_cast<mma_v2::MihMmaMTile*>(
        reinterpret_cast<uint8_t*>(tile_scratch_dev) + static_cast<size_t>(slot) * MihMmaTileRing::kSlotBytes);

    if (cudaMemcpyAsync(d_tiles, h_tiles, static_cast<size_t>(n_m_tiles) * sizeof(mma_v2::MihMmaMTile),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return 2;
    }

    const unsigned rot_grid = static_cast<unsigned>((static_cast<int64_t>(nr) * (disp.d_model / 128) + 3) / 4);
    mma_v2::mih_mma_v2_gather_wht128_f16_kernel<<<rot_grid, 128, 0, st>>>(
        xs_f16, nullptr, xs_f16, nr, disp.d_model);

    if (resolved) {
        for (int j=0;j<n_m_tiles;++j) resolved->count(h_tiles[j].addr,disp.base_expert_bytes);
        resolved->phase(MihPrefillMap::gu);
    }
    const int rc = use_v3
        ? dispatch_v3_buckets(disp, d_tiles, off128, n128, off64, n64, off32, n32, off16, n16,
                              xs_f16, nullptr, gu_f32, hh_f16, dm_f32, nr, st, resolved)
        : dispatch_prefill_tiles(disp, cta_m, d_tiles, n_m_tiles, xs_f16, nullptr, gu_f32, hh_f16, dm_f32, nr, st, resolved);
    if (resolved) resolved->phase(MihPrefillMap::end);
    // Fence even a partial dispatch before recycling the pinned page.
    if (cudaEventRecord(ring.ev[slot], st) != cudaSuccess) {
        (void)cudaStreamSynchronize(st);
        return 2;
    }
    ring.armed[slot] = true;
    return rc;
}

__global__ void mih_shadow_remap_ptrs_kernel(
    const unsigned long long* __restrict__ p_ptr_in,
    const int32_t* __restrict__ p_counts,
    unsigned long long base_layer_dev_addr,
    uint64_t base_expert_bytes,
    unsigned long long shadow_bank_dev_addr,
    const int32_t* __restrict__ d_sh_ids,
    const int32_t* __restrict__ d_sh_cnt,
    int cap_groups,
    unsigned long long* __restrict__ p_ptr_out,
    unsigned long long* __restrict__ d_stats)
{
    __shared__ int32_t s_ids[64];
    __shared__ int s_cnt;
    __shared__ int s_hits;
    __shared__ int s_misses;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        int c = (d_sh_cnt != nullptr) ? d_sh_cnt[0] : 0;
        if (c < 0) c = 0;
        if (c > 64) c = 64;
        s_cnt = c;
        s_hits = 0;
        s_misses = 0;
    }
    __syncthreads();
    if (tid < s_cnt) {
        s_ids[tid] = d_sh_ids[tid];
    }
    __syncthreads();

    int n_grp = p_counts[0];
    if (n_grp > cap_groups) n_grp = cap_groups;
    for (int g = tid; g < n_grp; g += (int) blockDim.x) {
        const unsigned long long ptr = p_ptr_in[g];
        int found = -1;
        if (s_cnt > 0 && base_expert_bytes > 0 && ptr >= base_layer_dev_addr) {
            const int32_t exp_id = static_cast<int32_t>((ptr - base_layer_dev_addr) / base_expert_bytes);
            for (int j = 0; j < s_cnt; ++j) {
                if (s_ids[j] == exp_id) { found = j; break; }
            }
        }
        if (found >= 0) {
            p_ptr_out[g] = shadow_bank_dev_addr + static_cast<unsigned long long>(found) * base_expert_bytes;
            atomicAdd(&s_hits, 1);
        } else {
            p_ptr_out[g] = ptr;
            atomicAdd(&s_misses, 1);
        }
    }
    __syncthreads();
    if (tid == 0 && d_stats != nullptr && n_grp > 0) {
        const int hits = s_hits;
        const int misses = s_misses;
        const int unused = (s_cnt > hits) ? (s_cnt - hits) : 0;
        const int fetched = s_cnt + misses;
        atomicAdd(&d_stats[0], static_cast<unsigned long long>(hits));
        atomicAdd(&d_stats[1], static_cast<unsigned long long>(misses));
        atomicAdd(&d_stats[2], static_cast<unsigned long long>(unused));
        atomicAdd(&d_stats[3], static_cast<unsigned long long>(fetched));
        atomicAdd(&d_stats[4], static_cast<unsigned long long>(misses) * base_expert_bytes);
    }
}

int mih_shadow_remap_ptrs_cuda(const unsigned long long* p_ptr_in,
                               const int32_t* p_counts,
                               const uint8_t* base_layer_dev,
                               uint64_t base_expert_bytes,
                               const uint8_t* shadow_bank_dev,
                               const int32_t* d_sh_ids,
                               const int32_t* d_sh_cnt,
                               int cap_groups,
                               unsigned long long* p_ptr_out,
                               unsigned long long* d_stats,
                               void* stream) {
    if (!p_ptr_in || !p_counts || !p_ptr_out || cap_groups <= 0) return 1;
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    mih_shadow_remap_ptrs_kernel<<<1u, 64u, 0, st>>>(
        p_ptr_in, p_counts,
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base_layer_dev)),
        base_expert_bytes,
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(shadow_bank_dev)),
        d_sh_ids, d_sh_cnt, cap_groups, p_ptr_out, d_stats);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

// RI-569b: In-graph coalesced uint4 cold-miss bulk staging kernel for 8/12/16 GiB MIH1 partial-VRAM.
// Hot CTAs exit in ~3 instructions; cold CTAs claim a ring slot atomically (overflow keeps original ptr safely).
__global__ void mih1_stage_cold_groups_uint4_kernel(
    const unsigned long long* __restrict__ p_ptr_in,
    const int32_t* __restrict__ p_counts,
    unsigned long long vram_slab_lo,
    unsigned long long vram_slab_hi,
    unsigned long long ring_base,
    uint32_t ring_slots,
    uint64_t expert_bytes,
    uint32_t* __restrict__ d_ring_ctr,
    unsigned long long* __restrict__ p_ptr_out)
{
    const int g = static_cast<int>(blockIdx.x);
    if (g >= p_counts[0]) return;

    const unsigned long long ptr = p_ptr_in[g];
    if (ptr == 0ull || (ptr >= vram_slab_lo && ptr < vram_slab_hi) || (expert_bytes & 15ull) != 0ull) {
        if (threadIdx.x == 0u) p_ptr_out[g] = ptr;
        return;
    }

    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0u) {
        s_slot = atomicAdd(d_ring_ctr, 1u);
    }
    __syncthreads();

    const uint32_t slot = s_slot;
    if (slot >= ring_slots) {
        if (threadIdx.x == 0u) p_ptr_out[g] = ptr;
        return;
    }

    const unsigned long long dst_addr = ring_base + static_cast<unsigned long long>(slot) * expert_bytes;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(ptr));
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(static_cast<uintptr_t>(dst_addr));
    const size_t n_vec = static_cast<size_t>(expert_bytes >> 4);
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n_vec; i += static_cast<size_t>(blockDim.x)) {
        uint4 v;
#if defined(__CUDA_ARCH__)
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src4 + i));
#else
        v = src4[i];
#endif
        dst4[i] = v;
    }
    if (threadIdx.x == 0u) {
        p_ptr_out[g] = dst_addr;
    }
}

int mih1_stage_cold_groups_cuda(const unsigned long long* p_ptr_in,
                                const int32_t* p_counts,
                                const uint8_t* vram_slab_base,
                                uint64_t vram_slab_bytes,
                                uint8_t* ring_base,
                                uint32_t ring_slots,
                                uint64_t expert_bytes,
                                int cap_groups,
                                uint32_t* d_ring_ctr_layer,
                                unsigned long long* p_ptr_out,
                                void* stream) {
    if (!p_ptr_in || !p_counts || !vram_slab_base || !ring_base || !d_ring_ctr_layer || !p_ptr_out ||
        cap_groups <= 0 || ring_slots == 0u || expert_bytes == 0u) {
        return 1;
    }
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(d_ring_ctr_layer, 0, sizeof(uint32_t), st) != cudaSuccess) {
        return 2;
    }
    const unsigned long long lo = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(vram_slab_base));
    const unsigned long long hi = lo + static_cast<unsigned long long>(vram_slab_bytes);
    const unsigned long long rb = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ring_base));
    mih1_stage_cold_groups_uint4_kernel<<<static_cast<unsigned>(cap_groups), 256u, 0, st>>>(
        p_ptr_in, p_counts, lo, hi, rb, ring_slots, expert_bytes, d_ring_ctr_layer, p_ptr_out);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

// =================================================================================================
// RI-586/RI-590 Compute-Near-Data Split-MoE (CPU/GPU Overlap, CUDA-Graph-safe mapped doorbell)
// Zero edits to existing hot kernels above.
// =================================================================================================

static __device__ __forceinline__ uint32_t cnd_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
    uint32_t v = 0u;
#if defined(__CUDA_ARCH__)
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
#else
    v = *ptr;
#endif
    return v;
}

static __device__ __forceinline__ void cnd_st_release_sys_u32(volatile uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *ptr = v;
#endif
}

__global__ void cnd_ring_doorbell_kernel(
    const unsigned long long* __restrict__ p_ptr_in,
    const int32_t* __restrict__ p_start_in,
    const int32_t* __restrict__ p_counts_in,
    const int32_t* __restrict__ p_dst_in,
    const int32_t* __restrict__ p_tok_in,
    const float* __restrict__ d_x_f32,
    int n_tok,
    int cap_groups,
    int layer,
    int d_model,
    int d_ff,
    int kv,
    int max_ta,
    unsigned long long vram_lo,
    unsigned long long vram_hi,
    unsigned long long host_lo,
    unsigned long long host_hi,
    unsigned long long expert_bytes,
    int n_experts,
    const int32_t* __restrict__ d_q4_slot,
    uint32_t* __restrict__ d_seq_ctr,
    uint32_t* __restrict__ d_active_seq,
    unsigned long long* __restrict__ d_gpu_gp,
    int32_t* __restrict__ d_gpu_gs,
    int32_t* __restrict__ d_gpu_gn,
    int32_t* __restrict__ d_gpu_p_dst,
    int32_t* __restrict__ d_gpu_p_tok,
    CndMailboxPod* __restrict__ mb,
    unsigned long long* __restrict__ d_cold_gp,
    int32_t* __restrict__ d_cold_gs,
    int32_t* __restrict__ d_cold_gn,
    int32_t* __restrict__ d_cold_p_dst,
    int32_t* __restrict__ d_cold_p_tok)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    int ng = p_counts_in[0];
    if (ng < 0) ng = 0;
    if (ng > cap_groups) ng = cap_groups;
    if (ng > static_cast<int>(kCndMaxGpuCap)) ng = static_cast<int>(kCndMaxGpuCap);

    const bool can_claim = (mb != nullptr) && (mb->shutdown == 0u) && (max_ta > 0) &&
                           (d_model > 0 && d_model <= static_cast<int>(kCndMaxDim)) &&
                           (d_ff > 0 && d_ff <= static_cast<int>(kCndMaxFf)) &&
                           (n_tok > 0 && n_tok <= static_cast<int>(kCndMaxToks)) &&
                           (host_hi > host_lo);

    int tok_map[kCndMaxToks];
    for (int t = 0; t < static_cast<int>(kCndMaxToks); ++t) tok_map[t] = -1;

    uint32_t cpu_g = 0u;
    uint32_t cpu_e = 0u;
    uint32_t cpu_t = 0u;
    uint64_t dma_g = 0ull;
    int gpu_g = 0;
    int gpu_e = 0;
    int cold_g = 0;
    int cold_e = 0;
    const bool split_mode_a = (d_cold_gp != nullptr && d_cold_gs != nullptr &&
                               d_cold_gn != nullptr && d_cold_p_dst != nullptr &&
                               d_cold_p_tok != nullptr);

    for (int g = 0; g < ng; ++g) {
        const unsigned long long ptr = p_ptr_in[g];
        const int s0 = p_start_in[g];
        const int cnt = p_start_in[g + 1] - s0;
        if (cnt <= 0) continue;

        const bool is_vram_hot = (ptr >= vram_lo && ptr < vram_hi);
        const bool is_cold_host = (!is_vram_hot) && (ptr >= host_lo && ptr < host_hi);
        bool has_q4 = true;
        if (d_q4_slot != nullptr && is_cold_host && expert_bytes > 0ull && n_experts > 0) {
            const uint64_t e = static_cast<uint64_t>(ptr - host_lo) / expert_bytes;
            has_q4 = (e < static_cast<uint64_t>(n_experts)) &&
                     (d_q4_slot[static_cast<size_t>(layer) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)] >= 0);
        }
        const bool claim = can_claim && is_cold_host && has_q4 && (cnt <= max_ta) &&
                           (cpu_g < kCndMaxGroups) &&
                           (cpu_e + static_cast<uint32_t>(cnt) <= kCndMaxEnts) &&
                           (gpu_e <= static_cast<int>(kCndMaxGpuCap));

        bool tok_ok = claim;
        if (claim) {
            for (int i = 0; i < cnt; ++i) {
                const int tok = p_tok_in[s0 + i];
                if (tok < 0 || tok >= n_tok || tok >= static_cast<int>(kCndMaxToks)) {
                    tok_ok = false;
                    break;
                }
            }
        }

        if (tok_ok) {
            mb->exp_off[cpu_g] = static_cast<uint64_t>(ptr - host_lo);
            mb->grp_s0[cpu_g] = static_cast<uint16_t>(cpu_e);
            mb->grp_cnt[cpu_g] = static_cast<uint16_t>(cnt);
            for (int i = 0; i < cnt; ++i) {
                const int tok = p_tok_in[s0 + i];
                int tslot = tok_map[tok];
                if (tslot < 0) {
                    tslot = static_cast<int>(cpu_t++);
                    tok_map[tok] = tslot;
                    const float4* src4 = reinterpret_cast<const float4*>(d_x_f32 + static_cast<size_t>(tok) * d_model);
                    float4* dst4 = reinterpret_cast<float4*>(mb->x_buf + static_cast<size_t>(tslot) * d_model);
                    const int n4 = d_model >> 2;
                    for (int k = 0; k < n4; ++k) dst4[k] = src4[k];
                }
                mb->ent_dst[cpu_e + i] = p_dst_in[s0 + i];
                mb->ent_tok_slot[cpu_e + i] = static_cast<uint16_t>(tslot);
            }
            cpu_e += static_cast<uint32_t>(cnt);
            ++cpu_g;
        } else {
            if (is_cold_host) ++dma_g;
            if (split_mode_a && !is_vram_hot) {
                if (cold_g < static_cast<int>(kCndMaxGpuCap) &&
                    cold_e + cnt <= static_cast<int>(kCndMaxGpuCap)) {
                    d_cold_gp[cold_g] = ptr;
                    d_cold_gs[cold_g] = cold_e;
                    for (int i = 0; i < cnt; ++i) {
                        d_cold_p_dst[cold_e + i] = p_dst_in[s0 + i];
                        d_cold_p_tok[cold_e + i] = p_tok_in[s0 + i];
                    }
                    cold_e += cnt;
                    ++cold_g;
                }
            } else if (gpu_g < static_cast<int>(kCndMaxGpuCap) &&
                       gpu_e + cnt <= static_cast<int>(kCndMaxGpuCap)) {
                d_gpu_gp[gpu_g] = ptr;
                d_gpu_gs[gpu_g] = gpu_e;
                for (int i = 0; i < cnt; ++i) {
                    d_gpu_p_dst[gpu_e + i] = p_dst_in[s0 + i];
                    d_gpu_p_tok[gpu_e + i] = p_tok_in[s0 + i];
                }
                gpu_e += cnt;
                ++gpu_g;
            }
        }
    }

    d_gpu_gs[gpu_g] = gpu_e;
    d_gpu_gn[0] = gpu_g;
    d_gpu_gn[1] = p_counts_in[1];
    d_gpu_gn[2] = p_counts_in[2];
    d_gpu_gn[3] = p_counts_in[3];
    if (split_mode_a) {
        d_cold_gs[cold_g] = cold_e;
        d_cold_gn[0] = cold_g;
        d_cold_gn[1] = p_counts_in[1];
        d_cold_gn[2] = p_counts_in[2];
        d_cold_gn[3] = p_counts_in[3];
    }

    if (mb != nullptr) {
        if (dma_g > 0ull) mb->gpu_dma_groups += dma_g;
        if (cpu_g > 0u) mb->gpu_claimed_groups += static_cast<uint64_t>(cpu_g);
    }

    if (cpu_g > 0u) {
        mb->layer = static_cast<uint32_t>(layer);
        mb->n_groups = cpu_g;
        mb->n_ents = cpu_e;
        mb->n_toks = cpu_t;
        mb->d_model = static_cast<uint32_t>(d_model);
        mb->d_ff = static_cast<uint32_t>(d_ff);
        mb->kv = static_cast<uint32_t>(kv);

        uint32_t seq = *d_seq_ctr;
        if (seq == 0u) seq = 1u;
        *d_seq_ctr = seq + 1u;
        *d_active_seq = seq;

        __threadfence_system();
        cnd_st_release_sys_u32(&mb->req_seq, seq);
    } else {
        *d_active_seq = 0u;
    }
}

__global__ void cnd_wait_and_add_kernel(
    const uint32_t* __restrict__ d_active_seq,
    CndMailboxPod* __restrict__ mb,
    int d_model,
    float* __restrict__ dst_buf)
{
    __shared__ uint32_t s_ready;
    __shared__ uint32_t s_n_ents;

    if (threadIdx.x == 0u) {
        s_ready = 0u;
        s_n_ents = 0u;
        const uint32_t my_seq = *d_active_seq;
        if (my_seq != 0u && mb != nullptr) {
            const long long t0 = clock64();
            constexpr long long kTimeoutCycles = 5000000000LL;  // ~2 s safety cap against TDR hangs
            for (;;) {
                const uint32_t ds = cnd_ld_acquire_sys_u32(&mb->done_seq);
                if (ds == my_seq) {
                    s_ready = 1u;
                    s_n_ents = mb->n_ents;
                    break;
                }
                if (mb->shutdown != 0u) {
                    break;
                }
                if ((clock64() - t0) > kTimeoutCycles) {
                    mb->gpu_timeouts += 1ull;
                    break;
                }
#if defined(__CUDA_ARCH__)
                __nanosleep(200);
#endif
            }
        }
    }
    __syncthreads();

    if (s_ready == 0u) return;
    const uint32_t n_ents = (s_n_ents <= kCndMaxEnts) ? s_n_ents : kCndMaxEnts;
    const int n4 = d_model >> 2;
    for (uint32_t e = 0u; e < n_ents; ++e) {
        const int dst_row = mb->ent_dst[e];
        const float4* src4 = reinterpret_cast<const float4*>(mb->y_ent_buf + static_cast<size_t>(e) * d_model);
        float4* dst4 = reinterpret_cast<float4*>(dst_buf + static_cast<size_t>(dst_row) * d_model);
        for (int k = static_cast<int>(threadIdx.x); k < n4; k += static_cast<int>(blockDim.x)) {
            dst4[k] = src4[k];
        }
    }
}

int cnd_ring_doorbell_cuda(const unsigned long long* p_ptr_in,
                           const int32_t* p_start_in,
                           const int32_t* p_counts_in,
                           const int32_t* p_dst_in,
                           const int32_t* p_tok_in,
                           const float* d_x_f32,
                           int n_tok,
                           int cap_groups,
                           int layer,
                           int d_model,
                           int d_ff,
                           int kv,
                           int max_ta,
                           const uint8_t* vram_slab_base,
                           uint64_t vram_slab_bytes,
                           const uint8_t* host_layer_dev,
                           uint64_t host_layer_bytes,
                           uint64_t expert_bytes,
                           int n_experts,
                           const int32_t* d_q4_slot,
                           uint32_t* d_seq_ctr,
                           uint32_t* d_active_seq,
                           unsigned long long* d_gpu_gp,
                           int32_t* d_gpu_gs,
                           int32_t* d_gpu_gn,
                           int32_t* d_gpu_p_dst,
                           int32_t* d_gpu_p_tok,
                           CndMailboxPod* mailbox_dev,
                           void* stream,
                           unsigned long long* d_cold_gp,
                           int32_t* d_cold_gs,
                           int32_t* d_cold_gn,
                           int32_t* d_cold_p_dst,
                           int32_t* d_cold_p_tok) {
    if (!p_ptr_in || !p_start_in || !p_counts_in || !p_dst_in || !p_tok_in || !d_x_f32 ||
        !d_seq_ctr || !d_active_seq || !d_gpu_gp || !d_gpu_gs || !d_gpu_gn || !d_gpu_p_dst || !d_gpu_p_tok ||
        !mailbox_dev || cap_groups <= 0) {
        return 1;
    }
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    const unsigned long long vlo = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(vram_slab_base));
    const unsigned long long vhi = vlo + static_cast<unsigned long long>(vram_slab_bytes);
    const unsigned long long hlo = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(host_layer_dev));
    const unsigned long long hhi = hlo + static_cast<unsigned long long>(host_layer_bytes);
    cnd_ring_doorbell_kernel<<<1u, 1u, 0, st>>>(
        p_ptr_in, p_start_in, p_counts_in, p_dst_in, p_tok_in, d_x_f32,
        n_tok, cap_groups, layer, d_model, d_ff, kv, max_ta,
        vlo, vhi, hlo, hhi, static_cast<unsigned long long>(expert_bytes), n_experts, d_q4_slot,
        d_seq_ctr, d_active_seq, d_gpu_gp, d_gpu_gs, d_gpu_gn, d_gpu_p_dst, d_gpu_p_tok,
        mailbox_dev, d_cold_gp, d_cold_gs, d_cold_gn, d_cold_p_dst, d_cold_p_tok);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

int cnd_wait_and_add_cuda(const uint32_t* d_active_seq,
                          CndMailboxPod* mailbox_dev,
                          int d_model,
                          float* dst_buf,
                          void* stream) {
    if (!d_active_seq || !mailbox_dev || !dst_buf || d_model <= 0 || (d_model & 3) != 0) {
        return 1;
    }
    const auto st = reinterpret_cast<cudaStream_t>(stream);
    cnd_wait_and_add_kernel<<<1u, 256u, 0, st>>>(d_active_seq, mailbox_dev, d_model, dst_buf);
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}  // namespace haro::kernels::mih

// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_moe.cu - Zero-spill, 100% CUDA-Graph-capturable device-driven FITQ 2.0 MoE kernels,
// linear convenience launcher, and F16/BF16/int8row utility kernels.
#include "haro/kernels/fitq2_moe.hpp"
#include "haro/kernels/fitq2.hpp"
#include "fitq2_decode_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace haro::kernels::fitq2 {
namespace {

using haro::fitq2::CodeId;
using dev::k0_dev;
using dev::k1_dev;
using dev::dot4_s8;
using dev::is_pow2_host;
using dev::gemv_packed_m1_reduce;
using dev::mma_m16n8k32_s8;

inline size_t align_up_256(size_t x) noexcept {
    return (x + 255u) & ~size_t(255u);
}

// Unified Grouped-Expert IMMA MoE plan (n_tok = 1..512, slots <= 4096, n_experts <= 256).
struct MultiTile {
    uint16_t eid;
    uint16_t start;
    uint8_t cnt; // strictly 5 <= cnt <= 16 (imma_min_cnt = 5)
    uint8_t pad[3];
};

struct GroupedMoePlan {
    int32_t n_single;
    int32_t n_multi;
    uint16_t single_slot[4096];
    uint16_t sorted_slot[4096];
    MultiTile multi_tiles[2048];
};

struct MoeCodeParams {
    uint8_t fam;
    uint8_t V;
    uint8_t L;
    uint8_t kS_c;
    uint8_t f_bits;
    uint8_t sc;
    uint8_t delta;
    uint8_t W;
    uint8_t W_c;
    uint8_t n_steps;
    uint8_t xor8;
    uint8_t pad;
    float centre_eff;
};

__device__ __constant__ MoeCodeParams kMoeCodeTbl[15] = {
    {0, 16, 32,  8, 0, 1, 0,  4,  4, 16, 0, 0,   1.5f}, // 0  fq0p5
    {1, 16, 32, 12, 0, 1, 0,  6,  6, 16, 0, 0,   1.0f}, // 1  fq0p75
    {2,  8, 32,  8, 0, 1, 0,  8,  8, 32, 0, 0,   7.5f}, // 2  fq1
    {3,  8, 32, 10, 0, 1, 0, 10, 10, 32, 0, 0,  15.0f}, // 3  fq1p25
    {3,  8, 32, 12, 0, 1, 0, 12, 12, 32, 0, 0,  15.0f}, // 4  fq1p5
    {3,  4, 32,  7, 0, 1, 0, 14, 14, 64, 0, 0,  15.0f}, // 5  fq1p75
    {4,  4, 32,  8, 0, 1, 0, 16, 16, 64, 0, 0,  22.5f}, // 6  fq2
    {4,  4, 32, 10, 0, 1, 0, 20, 20, 64, 0, 0,  22.5f}, // 7  fq2p5
    {3,  4, 32,  8, 1, 1, 8, 24, 16, 64, 0, 0,  19.0f}, // 8  fq3
    {3,  4, 24,  6, 2, 1, 4, 28, 12, 64, 0, 0,  21.0f}, // 9  fq3p5
    {4,  4, 32,  8, 2, 1, 4, 32, 16, 64, 0, 0,  28.5f}, // 10 fq4
    {4,  4, 32, 10, 2, 1, 4, 36, 20, 64, 0, 0,  28.5f}, // 11 fq4p5
    {4,  4, 32,  8, 3, 4, 7, 40, 16, 64, 1, 0, -13.5f}, // 12 fq5
    {4,  4, 24,  6, 4, 3, 4, 44, 12, 64, 1, 0, -30.5f}, // 13 fq5p5
    {5,  4, 32,  8, 4, 3, 4, 48, 16, 64, 1, 0,  -8.0f}, // 14 fq6
};

struct MoeWsLayout {
    size_t x_q_off = 0;
    size_t x_sc_off = 0;
    size_t x_bs_off = 0;
    size_t gu_rot_off = 0;
    size_t h_q_off = 0;
    size_t h_sc_off = 0;
    size_t h_bs_off = 0;
    size_t dn_rot_off = 0;
    size_t plan_off = 0;
    size_t total = 0;
};

inline MoeWsLayout compute_moe_ws(uint32_t max_tok, uint32_t top_k, uint32_t d_model, uint32_t d_ff, uint32_t b_a8) noexcept {
    MoeWsLayout L;
    const size_t slots = size_t(max_tok) * top_k;
    const size_t nb_m = d_model / b_a8;
    const size_t nb_f = d_ff / b_a8;
    size_t p = 0;
    L.x_q_off = p;    p = align_up_256(p + size_t(max_tok) * d_model * sizeof(int8_t));
    L.x_sc_off = p;   p = align_up_256(p + size_t(max_tok) * nb_m * sizeof(float));
    L.x_bs_off = p;   p = align_up_256(p + size_t(max_tok) * nb_m * sizeof(int32_t));
    L.gu_rot_off = p; p = align_up_256(p + slots * (2u * d_ff) * sizeof(float));
    L.h_q_off = p;    p = align_up_256(p + slots * d_ff * sizeof(int8_t));
    L.h_sc_off = p;   p = align_up_256(p + slots * nb_f * sizeof(float));
    L.h_bs_off = p;   p = align_up_256(p + slots * nb_f * sizeof(int32_t));
    L.dn_rot_off = p; p = align_up_256(p + slots * d_model * sizeof(float));
    L.plan_off = p;   p = align_up_256(p + sizeof(GroupedMoePlan));
    L.total = p;
    return L;
}

__device__ __forceinline__ void gemv_plain8_m1_reduce(
    const uint8_t* __restrict__ u8_w,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    uint32_t nt,
    uint32_t k,
    uint32_t nb,
    uint32_t b_a8,
    uint32_t warp,
    uint32_t lane,
    float red[4][16]) {
    const uint32_t b_u32 = b_a8 >> 2;
    const uint32_t* xu = reinterpret_cast<const uint32_t*>(x_q);
    for (uint32_t r = warp; r < 16u; r += 4u) {
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(u8_w + size_t(nt * 16u + r) * k);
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
            if (lane == 0u) fsum = fmaf(float(acc), __ldg(&x_scale[blk]), fsum);
        }
        if (lane == 0u) {
            red[0][r] = fsum;
            red[1][r] = 0.0f;
            red[2][r] = 0.0f;
            red[3][r] = 0.0f;
        }
    }
}

__device__ __forceinline__ void moe_gemv_dispatch(
    const Fitq2MatDesc& desc,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_bsum,
    uint32_t nt,
    uint32_t b_a8,
    uint32_t warp,
    uint32_t lane,
    float* __restrict__ out_row) {
    __shared__ float red[4][16];
    const uint32_t n = desc.n;
    const uint32_t k = desc.k;
    const uint32_t nt_n = n >> 4;
    const uint32_t nb = k / b_a8;
    const uint32_t tiles_per_blk = b_a8 >> 4;
    const uint32_t k0 = k0_dev(lane & 3u);
    const uint32_t k1 = k1_dev(lane & 3u);

    switch (static_cast<uint32_t>(desc.code_id)) {
        case uint32_t(CodeId::fq0p5):  gemv_packed_m1_reduce<CodeId::fq0p5>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq0p75): gemv_packed_m1_reduce<CodeId::fq0p75>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq1):    gemv_packed_m1_reduce<CodeId::fq1>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq1p25): gemv_packed_m1_reduce<CodeId::fq1p25>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq1p5):  gemv_packed_m1_reduce<CodeId::fq1p5>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq1p75): gemv_packed_m1_reduce<CodeId::fq1p75>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq2):    gemv_packed_m1_reduce<CodeId::fq2>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq2p5):  gemv_packed_m1_reduce<CodeId::fq2p5>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq3):    gemv_packed_m1_reduce<CodeId::fq3>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq3p5):  gemv_packed_m1_reduce<CodeId::fq3p5>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq4):    gemv_packed_m1_reduce<CodeId::fq4>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq4p5):  gemv_packed_m1_reduce<CodeId::fq4p5>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq5):    gemv_packed_m1_reduce<CodeId::fq5>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq5p5):  gemv_packed_m1_reduce<CodeId::fq5p5>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case uint32_t(CodeId::fq6):    gemv_packed_m1_reduce<CodeId::fq6>(desc.streams, x_q, x_scale, x_bsum, nt, nt_n, nb, tiles_per_blk, warp, lane, k0, k1, nullptr, red); break;
        case kFitq2Plain8Code:
            gemv_plain8_m1_reduce(reinterpret_cast<const uint8_t*>(desc.streams), x_q, x_scale, nt, k, nb, b_a8, warp, lane, red);
            break;
        default:
            if (threadIdx.x < 16u) {
                red[0][threadIdx.x] = 0.0f;
                red[1][threadIdx.x] = 0.0f;
                red[2][threadIdx.x] = 0.0f;
                red[3][threadIdx.x] = 0.0f;
            }
            break;
    }

    __syncthreads();
    if (threadIdx.x < 16u) {
        const uint32_t r = threadIdx.x;
        const float tot = (red[0][r] + red[1][r]) + (red[2][r] + red[3][r]);
        const uint32_t row_out = nt * 16u + r;
        const float sc = (desc.code_id == kFitq2Plain8Code) ? __ldg(&desc.s_row[row_out]) : (__ldg(&desc.s_row[row_out]) * desc.unit);
        out_row[row_out] = tot * sc;
    }
}

// ---- Unified Register-Only Warp-Shuffle FWHT-128 (0 smem butterfly barriers!) ----
__device__ __forceinline__ void fwht128_warp(float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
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
}

// ---- Compact Runtime 16x16 Weight Tile Decoder (0 local-array spills, uniform per warp!) ----
__device__ __forceinline__ uint32_t extract_fine_rt(const uint32_t* __restrict__ fine, uint32_t t, uint32_t f_bits) {
    if (f_bits == 0u) return 0u;
    if (f_bits == 1u) return (__ldg(&fine[t >> 3]) >> (t & 7u)) & 0x01010101u;
    if (f_bits == 2u) return (__ldg(&fine[t >> 2]) >> (2u * (t & 3u))) & 0x03030303u;
    if (f_bits == 4u) return (__ldg(&fine[t >> 1]) >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    // Branchless FBits == 3 (fq5)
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

__device__ __forceinline__ uint32_t decode_quad_rt(uint32_t fam, uint32_t A, uint32_t B, uint32_t qi) {
    if (fam == 0u) return (A >> (2u * qi)) & 0x03030303u;
    if (fam == 1u) {
        const uint32_t S = A - ((A >> 1) & 0x55555555u);
        return (S >> (2u * qi)) & 0x03030303u;
    }
    if (fam == 2u) return (qi == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
    if (fam == 3u) {
        const uint32_t X = (qi == 0u) ? A : B;
        return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
    }
    if (fam == 4u) return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
}

__device__ __forceinline__ void decode_tile_to_smem_warp_rt(
    uint32_t code_id,
    const uint32_t* __restrict__ streams,
    uint32_t kt,
    uint32_t nt_n,
    uint32_t nt_my,
    uint32_t* dst,
    uint32_t k_col_off,
    uint32_t k,
    uint32_t lane) {
    if (code_id == kFitq2Plain8Code) {
        const uint8_t* u8 = reinterpret_cast<const uint8_t*>(streams);
        const uint32_t wr = lane >> 1;
        const uint32_t wc2 = (lane & 1u) * 2u;
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(
            u8 + size_t(nt_my * 16u + wr) * k + kt * 16u + wc2 * 4u));
        dst[wr * 9u + k_col_off + wc2 + 0u] = wv.x ^ 0x80808080u;
        dst[wr * 9u + k_col_off + wc2 + 1u] = wv.y ^ 0x80808080u;
        return;
    }
    const MoeCodeParams& cp = kMoeCodeTbl[code_id];
    const uint32_t n_steps = uint32_t(cp.n_steps);
    const uint32_t kS_c = uint32_t(cp.kS_c);
    const uint32_t L = uint32_t(cp.L);
    const uint32_t W_c = uint32_t(cp.W_c);
    const uint32_t B = n_steps * kS_c;
    const uint32_t* tw = streams + (size_t(kt) * nt_n + nt_my) * uint32_t(cp.W);
    const uint32_t* fine = tw + W_c;
    const uint32_t k0_inv = k0_dev(lane & 3u);
    const uint32_t k1_inv = k1_dev(lane & 3u);

    #pragma unroll 1
    for (uint32_t t = lane; t < n_steps; t += 32u) {
        const uint32_t s0 = ((t + 1u) * kS_c + B - L) % B;
        const uint32_t j = s0 >> 5;
        const uint32_t off = s0 & 31u;
        const uint32_t jn = (j + 1u == W_c) ? 0u : (j + 1u);
        const uint32_t win = __funnelshift_l(__ldg(&tw[jn]), __ldg(&tw[j]), off);
        const uint32_t state = (L == 32u) ? win : (win >> (32u - L));
        const uint32_t A = state * k0_inv;
        const uint32_t Bw = state * k1_inv;
        const uint32_t f_bits = uint32_t(cp.f_bits);
        const uint32_t sc = uint32_t(cp.sc);
        const uint32_t delta = uint32_t(cp.delta);
        const uint32_t fam = uint32_t(cp.fam);
        const uint32_t V = uint32_t(cp.V);
        const uint32_t xor_m = cp.xor8 ? 0x80808080u : 0u;
        const uint32_t fw = extract_fine_rt(fine, t, f_bits);
        const uint32_t pos = t * V;
        const uint32_t row = pos >> 4;
        const uint32_t c0 = ((pos & 15u) >> 2) + k_col_off;
        if (V == 4u) {
            uint32_t cw = decode_quad_rt(fam, A, Bw, 0u);
            if (f_bits > 0u) cw = cw * sc + fw * delta;
            dst[row * 9u + c0] = cw ^ xor_m;
        } else if (V == 8u) {
            uint32_t w0 = decode_quad_rt(fam, A, Bw, 0u);
            uint32_t w1 = decode_quad_rt(fam, A, Bw, 1u);
            if (f_bits > 0u) { w0 = w0 * sc + fw * delta; w1 = w1 * sc + fw * delta; }
            dst[row * 9u + c0 + 0u] = w0 ^ xor_m;
            dst[row * 9u + c0 + 1u] = w1 ^ xor_m;
        } else {
            #pragma unroll
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                uint32_t cw = decode_quad_rt(fam, A, Bw, qi);
                if (f_bits > 0u) cw = cw * sc + fw * delta;
                dst[row * 9u + c0 + qi] = cw ^ xor_m;
            }
        }
    }
}

// ---- Kernel 1 (grouped mode): Parallel count + prefix sum + scatter + single/multi tile plan ----
// gridDim = 1, blockDim = 256. 100% CUDA-Graph-capturable, zero host sync.
__global__ __launch_bounds__(256)
void k_fitq2_moe_plan_grouped(
    const int32_t* __restrict__ ids,
    uint32_t slots,
    uint32_t n_experts,
    GroupedMoePlan* __restrict__ plan) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];

    const uint32_t t = threadIdx.x;
    s_cnt[t] = 0u;
    __syncthreads();

    for (uint32_t s = t; s < slots; s += 256u) {
        const int32_t e = __ldg(&ids[s]);
        if (e >= 0 && uint32_t(e) < n_experts) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    if (t == 0u) {
        uint32_t acc = 0u;
        for (uint32_t e = 0u; e < n_experts; ++e) {
            s_off[e] = acc;
            acc += s_cnt[e];
        }
    }
    __syncthreads();
    s_cur[t] = s_off[t];
    __syncthreads();

    for (uint32_t s = t; s < slots; s += 256u) {
        const int32_t e = __ldg(&ids[s]);
        if (e >= 0 && uint32_t(e) < n_experts) {
            const uint32_t pos = atomicAdd(&s_cur[e], 1u);
            plan->sorted_slot[pos] = static_cast<uint16_t>(s);
        }
    }
    __syncthreads();

    if (t == 0u) {
        // Empirical optimum from VM sm_86 (p2e): route cnt <= 4 through L2-grouped 72-reg dp4a,
        // and cnt >= 5 through IMMA m16n8k32 tiles (2.06x SHARED35, 2.13-2.14x prefill).
        constexpr uint32_t kImmaMinCnt = 5u;
        int32_t ns = 0;
        int32_t nm = 0;
        for (uint32_t e = 0u; e < n_experts; ++e) {
            uint32_t c = s_cnt[e];
            uint32_t pos = s_off[e];
            if (c == 0u) continue;
            while (c >= 16u) {
                if (c > 16u && c < 16u + kImmaMinCnt) {
                    const uint32_t take = 8u;
                    plan->multi_tiles[nm++] = {uint16_t(e), uint16_t(pos), uint8_t(take), {0, 0, 0}};
                    pos += take;
                    c -= take;
                } else {
                    plan->multi_tiles[nm++] = {uint16_t(e), uint16_t(pos), 16u, {0, 0, 0}};
                    pos += 16u;
                    c -= 16u;
                }
            }
            if (c < kImmaMinCnt) {
                for (uint32_t i = 0u; i < c; ++i) {
                    plan->single_slot[ns++] = plan->sorted_slot[pos + i];
                }
            } else {
                plan->multi_tiles[nm++] = {uint16_t(e), uint16_t(pos), uint8_t(c), {0, 0, 0}};
            }
        }
        plan->n_single = ns;
        plan->n_multi = nm;
    }
}

// ---- Split Single-Token MoE GEMV (72 regs, ZERO bloat!) ----
__global__ __launch_bounds__(128, 4)
void k_fitq2_moe_gate_up_single(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const GroupedMoePlan* __restrict__ plan,
    const int32_t* __restrict__ ids,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_bsum,
    uint32_t top_k,
    uint32_t d_model,
    uint32_t d_gu,
    uint32_t b_a8,
    float* __restrict__ gu_rot) {
    if (int32_t(blockIdx.y) >= __ldg(&plan->n_single)) return;
    const uint32_t slot = uint32_t(__ldg(&plan->single_slot[blockIdx.y]));
    const uint32_t tok = slot / top_k;
    const uint32_t nb = d_model / b_a8;
    const int32_t e = __ldg(&ids[slot]);
    moe_gemv_dispatch(
        experts[e].gate_up,
        x_q + size_t(tok) * d_model,
        x_scale + size_t(tok) * nb,
        x_bsum + size_t(tok) * nb,
        blockIdx.x, b_a8, threadIdx.x >> 5, threadIdx.x & 31u,
        gu_rot + size_t(slot) * d_gu);
}

__global__ __launch_bounds__(128, 4)
void k_fitq2_moe_down_single(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const GroupedMoePlan* __restrict__ plan,
    const int32_t* __restrict__ ids,
    const int8_t* __restrict__ h_q,
    const float* __restrict__ h_scale,
    const int32_t* __restrict__ h_bsum,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t b_a8,
    float* __restrict__ dn_rot) {
    if (int32_t(blockIdx.y) >= __ldg(&plan->n_single)) return;
    const uint32_t slot = uint32_t(__ldg(&plan->single_slot[blockIdx.y]));
    const uint32_t nb = d_ff / b_a8;
    const int32_t e = __ldg(&ids[slot]);
    moe_gemv_dispatch(
        experts[e].down,
        h_q + size_t(slot) * d_ff,
        h_scale + size_t(slot) * nb,
        h_bsum + size_t(slot) * nb,
        blockIdx.x, b_a8, threadIdx.x >> 5, threadIdx.x & 31u,
        dn_rot + size_t(slot) * d_model);
}

// Shared tile descriptor header keeps pointers/scalars out of per-thread GPRs (0 spills, <=80 regs).
struct MoeImmaTileHdr {
    const uint32_t* streams;
    const float*    s_row;
    float           unit;
    float           centre_eff;
    uint32_t        n;
    uint32_t        k;
    uint32_t        nt_n;
    uint32_t        nb;
    uint32_t        k_u32;
    uint32_t        code_id;
    uint32_t        cnt;
    uint32_t        valid_code;
};

// ---- Unified Multi-Token Expert IMMA m16n8k32 Kernel (5 <= cnt <= 16, ONE unified MMA loop!) ----
template <bool IS_GATE_UP>
__device__ __forceinline__ void moe_imma_tile_exec(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const GroupedMoePlan* __restrict__ plan,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_bsum,
    uint32_t top_k,
    uint32_t b_a8,
    float* __restrict__ out_base) {
    __shared__ uint32_t sw[4][16][9];
    __shared__ float red[2][16][16];
    __shared__ uint16_t s_slot[16];
    __shared__ uint16_t s_in[16];
    __shared__ MoeImmaTileHdr s_hdr;

    const uint32_t tile_idx = blockIdx.y;
    if (int32_t(tile_idx) >= __ldg(&plan->n_multi)) return;

    const MultiTile mt = plan->multi_tiles[tile_idx];
    const uint32_t cnt_init = uint32_t(mt.cnt);
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const Fitq2MatDesc& desc = IS_GATE_UP ? experts[mt.eid].gate_up : experts[mt.eid].down;
        const uint32_t cid = uint32_t(desc.code_id);
        s_hdr.streams    = desc.streams;
        s_hdr.s_row      = desc.s_row;
        s_hdr.unit       = (cid == kFitq2Plain8Code) ? 1.0f : desc.unit;
        s_hdr.centre_eff = (cid < 15u) ? kMoeCodeTbl[cid].centre_eff : 0.0f;
        s_hdr.n          = desc.n;
        s_hdr.k          = desc.k;
        s_hdr.nt_n       = desc.n >> 4;
        s_hdr.nb         = desc.k / b_a8;
        s_hdr.k_u32      = desc.k >> 2;
        s_hdr.code_id    = cid;
        s_hdr.cnt        = cnt_init;
        s_hdr.valid_code = (cid < 15u || cid == kFitq2Plain8Code) ? 1u : 0u;
    }
    if (tid < cnt_init) {
        const uint16_t sl = __ldg(&plan->sorted_slot[uint32_t(mt.start) + tid]);
        s_slot[tid] = sl;
        s_in[tid] = IS_GATE_UP ? uint16_t(uint32_t(sl) / top_k) : sl;
    }
    __syncthreads();

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t warp_n = warp >> 1; // 0 or 1 (2 x 16 = 32 output cols)
    const uint32_t warp_k = warp & 1u; // 0 or 1 (2-way Split-K)
    const uint32_t g      = lane >> 2; // 0..7
    const uint32_t t      = lane & 3u; // 0..3
    const uint32_t nt_my  = blockIdx.x * 2u + warp_n;

    float fsum0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fsum1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (nt_my < s_hdr.nt_n && s_hdr.valid_code != 0u) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_q);
        #pragma unroll 1
        for (uint32_t blk = warp_k; blk < s_hdr.nb; blk += 2u) {
            int32_t d0[4] = {0, 0, 0, 0};
            int32_t d1[4] = {0, 0, 0, 0};
            #pragma unroll 1
            for (uint32_t ko = 0u; ko < b_a8; ko += 32u) {
                const uint32_t k0 = blk * b_a8 + ko;
                const uint32_t kt0 = k0 >> 4;
                // Loop unroll=1 prevents nvcc from interleaving two decoder copies (+20 regs).
                #pragma unroll 1
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    decode_tile_to_smem_warp_rt(
                        s_hdr.code_id, s_hdr.streams, kt0 + kh, s_hdr.nt_n, nt_my,
                        &sw[warp][0][0], kh * 4u, s_hdr.k, lane);
                }
                __syncwarp();
                const uint32_t k0_u32 = k0 >> 2;
                const uint32_t k_u32 = s_hdr.k_u32;
                const uint32_t cnt = s_hdr.cnt;
                const uint32_t a0 = (g < cnt)      ? __ldg(&x_u32[size_t(s_in[g]) * k_u32 + k0_u32 + t])      : 0u;
                const uint32_t a1 = (g + 8u < cnt) ? __ldg(&x_u32[size_t(s_in[g + 8u]) * k_u32 + k0_u32 + t]) : 0u;
                const uint32_t a2 = (g < cnt)      ? __ldg(&x_u32[size_t(s_in[g]) * k_u32 + k0_u32 + t + 4u]) : 0u;
                const uint32_t a3 = (g + 8u < cnt) ? __ldg(&x_u32[size_t(s_in[g + 8u]) * k_u32 + k0_u32 + t + 4u]) : 0u;
                {
                    const uint32_t b00 = sw[warp][g][t];
                    const uint32_t b01 = sw[warp][g][t + 4u];
                    mma_m16n8k32_s8(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01);
                }
                {
                    const uint32_t b10 = sw[warp][g + 8u][t];
                    const uint32_t b11 = sw[warp][g + 8u][t + 4u];
                    mma_m16n8k32_s8(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11);
                }
                __syncwarp();
            }
            const uint32_t cnt = s_hdr.cnt;
            const uint32_t nb = s_hdr.nb;
            const float ce = s_hdr.centre_eff;
            if (g < cnt) {
                const size_t sidx = size_t(s_in[g]) * nb + blk;
                const float sc = __ldg(&x_scale[sidx]);
                const float cb = ce * float(__ldg(&x_bsum[sidx]));
                fsum0[0] = fmaf(float(d0[0]) - cb, sc, fsum0[0]);
                fsum0[1] = fmaf(float(d0[1]) - cb, sc, fsum0[1]);
                fsum1[0] = fmaf(float(d1[0]) - cb, sc, fsum1[0]);
                fsum1[1] = fmaf(float(d1[1]) - cb, sc, fsum1[1]);
            }
            if (g + 8u < cnt) {
                const size_t sidx = size_t(s_in[g + 8u]) * nb + blk;
                const float sc = __ldg(&x_scale[sidx]);
                const float cb = ce * float(__ldg(&x_bsum[sidx]));
                fsum0[2] = fmaf(float(d0[2]) - cb, sc, fsum0[2]);
                fsum0[3] = fmaf(float(d0[3]) - cb, sc, fsum0[3]);
                fsum1[2] = fmaf(float(d1[2]) - cb, sc, fsum1[2]);
                fsum1[3] = fmaf(float(d1[3]) - cb, sc, fsum1[3]);
            }
        }
        if (warp_k == 1u) {
            const uint32_t c0 = 2u * t, c1 = c0 + 1u, c2 = c0 + 8u, c3 = c1 + 8u;
            red[warp_n][g][c0]      = fsum0[0]; red[warp_n][g][c1]      = fsum0[1];
            red[warp_n][g][c2]      = fsum1[0]; red[warp_n][g][c3]      = fsum1[1];
            red[warp_n][g + 8u][c0] = fsum0[2]; red[warp_n][g + 8u][c1] = fsum0[3];
            red[warp_n][g + 8u][c2] = fsum1[2]; red[warp_n][g + 8u][c3] = fsum1[3];
        }
    }

    __syncthreads();
    if (warp_k == 0u && nt_my < s_hdr.nt_n) {
        const uint32_t c0 = 2u * t, c1 = c0 + 1u, c2 = c0 + 8u, c3 = c1 + 8u;
        const uint32_t n_base = nt_my * 16u;
        const uint32_t n = s_hdr.n;
        const uint32_t cnt = s_hdr.cnt;
        const bool ok = (s_hdr.valid_code != 0u);
        const float* sr = s_hdr.s_row;
        const float unit = s_hdr.unit;
        const float s0 = __ldg(&sr[n_base + c0]) * unit;
        const float s1 = __ldg(&sr[n_base + c1]) * unit;
        const float s2 = __ldg(&sr[n_base + c2]) * unit;
        const float s3 = __ldg(&sr[n_base + c3]) * unit;
        if (g < cnt) {
            float* row = out_base + size_t(s_slot[g]) * n + n_base;
            row[c0] = ok ? ((fsum0[0] + red[warp_n][g][c0]) * s0) : 0.0f;
            row[c1] = ok ? ((fsum0[1] + red[warp_n][g][c1]) * s1) : 0.0f;
            row[c2] = ok ? ((fsum1[0] + red[warp_n][g][c2]) * s2) : 0.0f;
            row[c3] = ok ? ((fsum1[1] + red[warp_n][g][c3]) * s3) : 0.0f;
        }
        if (g + 8u < cnt) {
            float* row = out_base + size_t(s_slot[g + 8u]) * n + n_base;
            row[c0] = ok ? ((fsum0[2] + red[warp_n][g + 8u][c0]) * s0) : 0.0f;
            row[c1] = ok ? ((fsum0[3] + red[warp_n][g + 8u][c1]) * s1) : 0.0f;
            row[c2] = ok ? ((fsum1[2] + red[warp_n][g + 8u][c2]) * s2) : 0.0f;
            row[c3] = ok ? ((fsum1[3] + red[warp_n][g + 8u][c3]) * s3) : 0.0f;
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_fitq2_moe_gate_up_imma(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const GroupedMoePlan* __restrict__ plan,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_bsum,
    uint32_t top_k,
    uint32_t b_a8,
    float* __restrict__ gu_rot) {
    moe_imma_tile_exec<true>(experts, plan, x_q, x_scale, x_bsum, top_k, b_a8, gu_rot);
}

__global__ __launch_bounds__(128, 4)
void k_fitq2_moe_down_imma(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const GroupedMoePlan* __restrict__ plan,
    const int8_t* __restrict__ h_q,
    const float* __restrict__ h_scale,
    const int32_t* __restrict__ h_bsum,
    uint32_t b_a8,
    float* __restrict__ dn_rot) {
    moe_imma_tile_exec<false>(experts, plan, h_q, h_scale, h_bsum, 1u, b_a8, dn_rot);
}

// Kernel 2: Device-driven MoE gate_up GEMV (gridDim = (2*d_ff/16, n_tok*top_k), blockDim = 128)
__global__ __launch_bounds__(128, 4)
void k_fitq2_moe_gate_up(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const int32_t* __restrict__ ids,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_bsum,
    uint32_t top_k,
    uint32_t d_model,
    uint32_t d_gu,
    uint32_t b_a8,
    float* __restrict__ gu_rot) {
    const uint32_t nt = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const uint32_t tok = slot / top_k;
    const uint32_t nb = d_model / b_a8;
    const int32_t e = __ldg(&ids[slot]);
    const Fitq2MatDesc desc = experts[e].gate_up;
    moe_gemv_dispatch(
        desc,
        x_q + size_t(tok) * d_model,
        x_scale + size_t(tok) * nb,
        x_bsum + size_t(tok) * nb,
        nt, b_a8,
        threadIdx.x >> 5,
        threadIdx.x & 31u,
        gu_rot + size_t(slot) * d_gu);
}

// Kernel 3: Fused register-only warp-shuffle FWHT-128 unrot(gu_rot) + silu(gate)*up + dn_in_signs + FWHT-128 + A8 quant.
// gridDim = slots, blockDim = 128 (4 warps), dynamic smem = d_gu * sizeof(float) (4 KiB for d_ff=512).
// ONLY 1 __syncthreads() in the entire kernel!
__global__ __launch_bounds__(128, 6)
void k_fitq2_moe_unrot_swiglu_rot_quant(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const int32_t* __restrict__ ids,
    const float* __restrict__ gu_rot,
    uint32_t d_ff,
    uint32_t b_a8,
    int8_t* __restrict__ h_q,
    float* __restrict__ h_scale,
    int32_t* __restrict__ h_bsum) {
    extern __shared__ float smem[];
    constexpr float kInv = 0.08838834764831845f; // 1 / sqrt(128)
    const uint32_t slot = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d_gu = 2u * d_ff;
    const int32_t e = __ldg(&ids[slot]);
    const Fitq2MatDesc gu_d = experts[e].gate_up;
    const Fitq2MatDesc dn_d = experts[e].down;
    const uint32_t* gu_out_signs = gu_d.out_signs;
    const uint32_t* dn_in_signs = dn_d.in_signs;

    const float* src = gu_rot + size_t(slot) * d_gu;
    const uint32_t n_gu_blk = d_gu >> 7;
    for (uint32_t blk = warp; blk < n_gu_blk; blk += 4u) {
        const uint32_t base = blk << 7;
        const float4 yv = __ldg(reinterpret_cast<const float4*>(src + base) + lane);
        float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
        if (gu_d.rot_out == 128u) {
            fwht128_warp(v0, v1, v2, v3, lane);
            v0 *= kInv; v1 *= kInv; v2 *= kInv; v3 *= kInv;
            if (gu_out_signs) {
                const uint32_t sw = __ldg(&gu_out_signs[(base + lane * 4u) >> 5]);
                const uint32_t sb = (sw >> ((lane & 7u) * 4u)) & 0xFu;
                if (sb & 1u) v0 = -v0;
                if (sb & 2u) v1 = -v1;
                if (sb & 4u) v2 = -v2;
                if (sb & 8u) v3 = -v3;
            }
        }
        reinterpret_cast<float4*>(smem + base)[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const uint32_t n_h_blk = d_ff >> 7;
    const uint32_t nb = d_ff / b_a8;
    int8_t* qrow = h_q + size_t(slot) * d_ff;
    for (uint32_t blk = warp; blk < n_h_blk; blk += 4u) {
        const uint32_t base = blk << 7;
        const float4 gv = reinterpret_cast<const float4*>(smem + base)[lane];
        const float4 uv = reinterpret_cast<const float4*>(smem + d_ff + base)[lane];
        float v0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
        float v1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
        float v2 = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
        float v3 = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
        if (dn_d.rot_in == 128u) {
            if (dn_in_signs) {
                const uint32_t sw = __ldg(&dn_in_signs[(base + lane * 4u) >> 5]);
                const uint32_t sb = (sw >> ((lane & 7u) * 4u)) & 0xFu;
                if (sb & 1u) v0 = -v0;
                if (sb & 2u) v1 = -v1;
                if (sb & 4u) v2 = -v2;
                if (sb & 8u) v3 = -v3;
            }
            fwht128_warp(v0, v1, v2, v3, lane);
            v0 *= kInv; v1 *= kInv; v2 *= kInv; v3 *= kInv;
        }
        float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, o));
        const float amax = fmaxf(lmax, 1e-8f);
        const float s_inv = 127.0f / amax;
        const float scale = amax / 127.0f;
        int32_t q0 = __float2int_rn(v0 * s_inv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
        int32_t q1 = __float2int_rn(v1 * s_inv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
        int32_t q2 = __float2int_rn(v2 * s_inv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
        int32_t q3 = __float2int_rn(v3 * s_inv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
        const uint32_t pq = uint32_t(uint8_t(int8_t(q0))) |
                            (uint32_t(uint8_t(int8_t(q1))) << 8) |
                            (uint32_t(uint8_t(int8_t(q2))) << 16) |
                            (uint32_t(uint8_t(int8_t(q3))) << 24);
        reinterpret_cast<uint32_t*>(qrow + base)[lane] = pq;
        int32_t lsum = (q0 + q1) + (q2 + q3);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, o);
        if (lane == 0u) {
            h_scale[size_t(slot) * nb + blk] = scale;
            h_bsum[size_t(slot) * nb + blk] = lsum;
        }
    }
}

// Kernel 4: Device-driven MoE down GEMV (gridDim = (d_model/16, n_tok*top_k), blockDim = 128)
__global__ __launch_bounds__(128, 4)
void k_fitq2_moe_down(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const int32_t* __restrict__ ids,
    const int8_t* __restrict__ h_q,
    const float* __restrict__ h_scale,
    const int32_t* __restrict__ h_bsum,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t b_a8,
    float* __restrict__ dn_rot) {
    const uint32_t nt = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const uint32_t nb = d_ff / b_a8;
    const int32_t e = __ldg(&ids[slot]);
    const Fitq2MatDesc desc = experts[e].down;
    moe_gemv_dispatch(
        desc,
        h_q + size_t(slot) * d_ff,
        h_scale + size_t(slot) * nb,
        h_bsum + size_t(slot) * nb,
        nt, b_a8,
        threadIdx.x >> 5,
        threadIdx.x & 31u,
        dn_rot + size_t(slot) * d_model);
}

// Kernel 5: Register-only warp-shuffle FWHT-128 unrotate + weighted combine + optional shared expert.
// gridDim = (d_model/128, n_tok), blockDim = 32 (1 warp/chunk, 0 smem, 0 __syncthreads()!).
__global__ __launch_bounds__(32, 8)
void k_fitq2_moe_unrot_combine(
    const Fitq2ExpertPairDesc* __restrict__ experts,
    const int32_t* __restrict__ ids,
    const float* __restrict__ gates,
    const float* __restrict__ dn_rot,
    const float* __restrict__ shared,
    const float* __restrict__ sh_gate,
    uint32_t top_k,
    uint32_t d_model,
    float* __restrict__ out) {
    constexpr float kInv = 0.08838834764831845f; // 1 / sqrt(128)
    const uint32_t base = blockIdx.x << 7;
    const uint32_t tok = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t slot = tok * top_k + k;
        const int32_t e = __ldg(&ids[slot]);
        const float w = __ldg(&gates[slot]);
        const Fitq2MatDesc dn_d = experts[e].down;
        const float4 yv = __ldg(reinterpret_cast<const float4*>(dn_rot + size_t(slot) * d_model + base) + lane);
        float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
        if (dn_d.rot_out == 128u) {
            fwht128_warp(v0, v1, v2, v3, lane);
            v0 *= kInv; v1 *= kInv; v2 *= kInv; v3 *= kInv;
            if (dn_d.out_signs) {
                const uint32_t sw = __ldg(&dn_d.out_signs[(base + lane * 4u) >> 5]);
                const uint32_t sb = (sw >> ((lane & 7u) * 4u)) & 0xFu;
                if (sb & 1u) v0 = -v0;
                if (sb & 2u) v1 = -v1;
                if (sb & 4u) v2 = -v2;
                if (sb & 8u) v3 = -v3;
            }
        }
        a0 = fmaf(w, v0, a0);
        a1 = fmaf(w, v1, a1);
        a2 = fmaf(w, v2, a2);
        a3 = fmaf(w, v3, a3);
    }

    if (shared) {
        const float sg = sh_gate ? (1.0f / (1.0f + expf(-__ldg(&sh_gate[tok])))) : 1.0f;
        const float4 sv = __ldg(reinterpret_cast<const float4*>(shared + size_t(tok) * d_model + base) + lane);
        a0 = fmaf(sg, sv.x, a0);
        a1 = fmaf(sg, sv.y, a1);
        a2 = fmaf(sg, sv.z, a2);
        a3 = fmaf(sg, sv.w, a3);
    }
    reinterpret_cast<float4*>(out + size_t(tok) * d_model + base)[lane] = make_float4(a0, a1, a2, a3);
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_cast_f16_to_f32(const __half* __restrict__ src, uint32_t rows, uint32_t cols, uint32_t ldx, float* __restrict__ dst) {
    const size_t total = size_t(rows) * cols;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t r = uint32_t(idx / cols);
    const uint32_t c = uint32_t(idx - size_t(r) * cols);
    dst[idx] = __half2float(__ldg(&src[size_t(r) * ldx + c]));
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_cast_bf16_to_f32(const __nv_bfloat16* __restrict__ src, const __nv_bfloat16* __restrict__ x_lo,
                              uint32_t rows, uint32_t cols, uint32_t ldx, float* __restrict__ dst) {
    const size_t total = size_t(rows) * cols;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t r = uint32_t(idx / cols);
    const uint32_t c = uint32_t(idx - size_t(r) * cols);
    const size_t off = size_t(r) * ldx + c;
    float v = __bfloat162float(__ldg(&src[off]));
    if (x_lo) v += __bfloat162float(__ldg(&x_lo[off]));
    dst[idx] = v;
}

__global__ __launch_bounds__(256, 4)
void k_fitq2_int8row_embed(
    const uint8_t* __restrict__ u8_table,
    const __half* __restrict__ fp16_row_scale,
    const float* __restrict__ fp32_row_scale,
    const int32_t* __restrict__ token_ids,
    int32_t single_token,
    uint32_t vocab_size,
    uint32_t d_model,
    float* __restrict__ out) {
    const uint32_t tok = blockIdx.x;
    const int32_t tid = token_ids ? __ldg(&token_ids[tok]) : single_token;
    float* dst = out + size_t(tok) * d_model;
    if (tid < 0 || uint32_t(tid) >= vocab_size) {
        for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    const float sc = fp32_row_scale ? __ldg(&fp32_row_scale[tid]) : __half2float(__ldg(&fp16_row_scale[tid]));
    const uint8_t* row = u8_table + size_t(tid) * d_model;
    for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
        const int8_t q = static_cast<int8_t>(__ldg(&row[i]) ^ 0x80u);
        dst[i] = float(q) * sc;
    }
}

} // namespace

size_t moe_workspace_bytes(uint32_t max_tokens, uint32_t top_k, uint32_t d_model, uint32_t d_ff) {
    if (!max_tokens || !top_k || !d_model || !d_ff) return 0u;
    return compute_moe_ws(max_tokens, top_k, d_model, d_ff, 128u).total;
}

int fitq2_moe_forward(
    const Fitq2ExpertPairDesc* layer_experts,
    const uint32_t* layer_gate_up_in_signs,
    const float* x,
    const int32_t* ids,
    const float* gates,
    const float* shared,
    const float* sh_gate,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t b_a8,
    void* workspace,
    size_t workspace_bytes,
    float* out,
    CUstream_st* stream) {
    if (!layer_experts || !x || !ids || !gates || !workspace || !out) return -1;
    if (!n_tok || !top_k || !d_model || !d_ff) return -1;
    if (b_a8 != 128u || (d_model % 128u) != 0u || (d_ff % 128u) != 0u) return -1;
    if (d_model > 2048u || !is_pow2_host(d_model)) return -1;

    const MoeWsLayout ws = compute_moe_ws(n_tok, top_k, d_model, d_ff, b_a8);
    if (workspace_bytes < ws.total) return -1;

    uint8_t* base = static_cast<uint8_t*>(workspace);
    auto* x_q = reinterpret_cast<int8_t*>(base + ws.x_q_off);
    auto* x_sc = reinterpret_cast<float*>(base + ws.x_sc_off);
    auto* x_bs = reinterpret_cast<int32_t*>(base + ws.x_bs_off);
    auto* gu_rot = reinterpret_cast<float*>(base + ws.gu_rot_off);
    auto* h_q = reinterpret_cast<int8_t*>(base + ws.h_q_off);
    auto* h_sc = reinterpret_cast<float*>(base + ws.h_sc_off);
    auto* h_bs = reinterpret_cast<int32_t*>(base + ws.h_bs_off);
    auto* dn_rot = reinterpret_cast<float*>(base + ws.dn_rot_off);

    const uint32_t rot_in_gu = layer_gate_up_in_signs ? 128u : 1u;
    int rc = rot_quant_a8(x, layer_gate_up_in_signs, n_tok, d_model, rot_in_gu, b_a8, nullptr, x_q, x_sc, x_bs, stream);
    if (rc != 0) return rc;

    const uint32_t slots = n_tok * top_k;
    const uint32_t d_gu = 2u * d_ff;
    const size_t smem_swi = size_t(d_gu) * sizeof(float);
    if (n_tok >= 2u && slots <= 4096u) {
        auto* plan = reinterpret_cast<GroupedMoePlan*>(base + ws.plan_off);
        k_fitq2_moe_plan_grouped<<<1, 256, 0, stream>>>(ids, slots, 256u, plan);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;

        dim3 g_gus(d_gu >> 4, slots);
        k_fitq2_moe_gate_up_single<<<g_gus, 128, 0, stream>>>(
            layer_experts, plan, ids, x_q, x_sc, x_bs, top_k, d_model, d_gu, b_a8, gu_rot);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;

        dim3 g_gum(d_gu >> 5, slots >> 1);
        k_fitq2_moe_gate_up_imma<<<g_gum, 128, 0, stream>>>(
            layer_experts, plan, x_q, x_sc, x_bs, top_k, b_a8, gu_rot);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;

        k_fitq2_moe_unrot_swiglu_rot_quant<<<slots, 128, smem_swi, stream>>>(
            layer_experts, ids, gu_rot, d_ff, b_a8, h_q, h_sc, h_bs);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;

        dim3 g_dns(d_model >> 4, slots);
        k_fitq2_moe_down_single<<<g_dns, 128, 0, stream>>>(
            layer_experts, plan, ids, h_q, h_sc, h_bs, d_model, d_ff, b_a8, dn_rot);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;

        dim3 g_dnm(d_model >> 5, slots >> 1);
        k_fitq2_moe_down_imma<<<g_dnm, 128, 0, stream>>>(
            layer_experts, plan, h_q, h_sc, h_bs, b_a8, dn_rot);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;
    } else {
        dim3 g_gu(d_gu >> 4, slots);
        k_fitq2_moe_gate_up<<<g_gu, 128, 0, stream>>>(
            layer_experts, ids, x_q, x_sc, x_bs, top_k, d_model, d_gu, b_a8, gu_rot);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;

        k_fitq2_moe_unrot_swiglu_rot_quant<<<slots, 128, smem_swi, stream>>>(
            layer_experts, ids, gu_rot, d_ff, b_a8, h_q, h_sc, h_bs);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;

        dim3 g_dn(d_model >> 4, slots);
        k_fitq2_moe_down<<<g_dn, 128, 0, stream>>>(
            layer_experts, ids, h_q, h_sc, h_bs, d_model, d_ff, b_a8, dn_rot);
        if ((rc = int(cudaPeekAtLastError())) != 0) return rc;
    }

    dim3 g_cb(d_model >> 7, n_tok);
    k_fitq2_moe_unrot_combine<<<g_cb, 32, 0, stream>>>(
        layer_experts, ids, gates, dn_rot, shared, sh_gate, top_k, d_model, out);
    return int(cudaPeekAtLastError());
}

size_t linear_workspace_bytes(uint32_t max_m, uint32_t max_n, uint32_t max_k, uint32_t b_a8) {
    if (!max_m || !max_n || !max_k || !b_a8) return 0u;
    const size_t nb = (max_k + b_a8 - 1u) / b_a8;
    size_t p = 0;
    p = align_up_256(p + size_t(max_m) * max_k * sizeof(int8_t));
    p = align_up_256(p + size_t(max_m) * nb * sizeof(float));
    p = align_up_256(p + size_t(max_m) * nb * sizeof(int32_t));
    p = align_up_256(p + size_t(max_m) * max_n * sizeof(float));
    return p;
}

int fitq2_linear_forward(
    const Fitq2MatDesc& desc,
    const float* x,
    uint32_t m,
    uint32_t b_a8,
    void* workspace,
    size_t workspace_bytes,
    float* y_out,
    CUstream_st* stream) {
    if (!desc.streams || !desc.s_row || !x || !workspace || !y_out) return -1;
    if (!m || !desc.n || !desc.k || !b_a8 || (desc.k % b_a8) != 0u) return -1;
    const size_t nb = desc.k / b_a8;
    const size_t x_q_off = 0;
    const size_t x_sc_off = align_up_256(x_q_off + size_t(m) * desc.k * sizeof(int8_t));
    const size_t x_bs_off = align_up_256(x_sc_off + size_t(m) * nb * sizeof(float));
    const size_t y_rot_off = align_up_256(x_bs_off + size_t(m) * nb * sizeof(int32_t));
    const size_t need = align_up_256(y_rot_off + size_t(m) * desc.n * sizeof(float));
    if (workspace_bytes < need) return -1;

    uint8_t* base = static_cast<uint8_t*>(workspace);
    auto* x_q = reinterpret_cast<int8_t*>(base + x_q_off);
    auto* x_sc = reinterpret_cast<float*>(base + x_sc_off);
    auto* x_bs = reinterpret_cast<int32_t*>(base + x_bs_off);
    float* y_rot = (desc.rot_out > 1u) ? reinterpret_cast<float*>(base + y_rot_off) : y_out;

    int rc = rot_quant_a8(x, desc.in_signs, m, desc.k, desc.rot_in, b_a8, nullptr, x_q, x_sc, x_bs, stream);
    if (rc != 0) return rc;

    if (desc.code_id == kFitq2Plain8Code) {
        const auto* u8_w = reinterpret_cast<const uint8_t*>(desc.streams);
        rc = (m <= 8u)
            ? gemv_plain8_a8(u8_w, desc.s_row, x_q, x_sc, x_bs, m, desc.n, desc.k, b_a8, nullptr, y_rot, stream)
            : gemm_imma_plain8_a8(u8_w, desc.s_row, x_q, x_sc, x_bs, m, desc.n, desc.k, b_a8, y_rot, stream);
    } else if (desc.code_id < haro::fitq2::kNumCodes) {
        const auto cid = static_cast<CodeId>(desc.code_id);
        rc = (m <= 4u)
            ? gemv_packed_a8(cid, desc.unit, desc.streams, desc.s_row, x_q, x_sc, x_bs, m, desc.n, desc.k, b_a8, nullptr, y_rot, stream)
            : gemm_imma_packed_a8(cid, desc.unit, desc.streams, desc.s_row, x_q, x_sc, x_bs, m, desc.n, desc.k, b_a8, y_rot, stream);
    } else {
        return -1;
    }
    if (rc != 0) return rc;

    if (desc.rot_out > 1u) {
        rc = unrot_out(y_rot, desc.out_signs, m, desc.n, desc.rot_out, y_out, stream);
    }
    return rc;
}

int fitq2_cast_to_f32(
    const void* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t ldx,
    int dtype,
    float* dst,
    CUstream_st* stream,
    const uint16_t* x_lo) {
    if (!src || !dst || !rows || !cols) return -1;
    const uint32_t stride = (ldx == 0u) ? cols : ldx;
    if (stride < cols) return -1;
    const size_t total = size_t(rows) * cols;
    const uint32_t blocks = uint32_t((total + 255u) / 256u);
    if (dtype == 0) {
        k_fitq2_cast_f16_to_f32<<<blocks, 256, 0, stream>>>(
            static_cast<const __half*>(src), rows, cols, stride, dst);
    } else if (dtype == 1) {
        k_fitq2_cast_bf16_to_f32<<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src),
            reinterpret_cast<const __nv_bfloat16*>(x_lo),
            rows, cols, stride, dst);
    } else {
        return -1;
    }
    return int(cudaPeekAtLastError());
}

int fitq2_int8row_embed(
    const uint8_t* u8_table,
    const void* row_scale,
    const int32_t* token_ids,
    uint32_t n_tok,
    uint32_t vocab_size,
    uint32_t d_model,
    float* out,
    CUstream_st* stream,
    int32_t single_token,
    int scales_is_f32) {
    if (!u8_table || !row_scale || !out || !n_tok || !vocab_size || !d_model) return -1;
    if (!token_ids && (n_tok != 1u || single_token < 0)) return -1;
    const auto* f16_sc = scales_is_f32 ? nullptr : static_cast<const __half*>(row_scale);
    const auto* f32_sc = scales_is_f32 ? static_cast<const float*>(row_scale) : nullptr;
    k_fitq2_int8row_embed<<<n_tok, 256, 0, stream>>>(
        u8_table, f16_sc, f32_sc, token_ids, single_token, vocab_size, d_model, out);
    return int(cudaPeekAtLastError());
}

} // namespace haro::kernels::fitq2

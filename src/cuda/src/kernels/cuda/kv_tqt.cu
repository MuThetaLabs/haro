// src/kernels/cuda/kv_tqt.cu - Zero-LUT TQT-KV (KV=4/KV=5) R128 rotation, 64-token FP16 open-page staging
// (64x amortized GPU tail-biting Viterbi encoder), paged append/gather, and exact TQT-CLAMP-1 (<= 0x7BFF) decode.
#include "haro/kernels/kv_tqt.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace haro::kernels {
namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
__device__ constexpr uint32_t kS1Dev[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_tqt: %s: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}

__device__ __forceinline__ uint32_t s1_word_dev(int q) {
    return q == 0 ? kS1Dev[0] : (q == 1 ? kS1Dev[1] : (q == 2 ? kS1Dev[2] : kS1Dev[3]));
}

__device__ __forceinline__ void warp_fwht128_in_place_dev(float (&v)[4], int lane) {
    const float a0 = __fadd_rn(v[0], v[1]);
    const float a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]);
    const float a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[2] = __fsub_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[3] = __fsub_rn(a1, a3);
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float sgn = ((lane >> m) & 1) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float partner = __shfl_xor_sync(kFullMask, v[j], 1 << m);
            v[j] = __fmaf_rn(v[j], sgn, partner);
        }
    }
}

// Forward R128: H_128 D_S1 x / sqrt(128) on each 128-dim block (2 blocks per 256-dim row).
// Inverse R128: D_S1 H_128 y / sqrt(128) on each 128-dim block.
template <bool INVERSE>
__global__ void tqt_rot128_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_blocks_128) {
    const int64_t blk = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_blocks_128) return;
    const int lane = threadIdx.x;
    const uint32_t sw = s1_word_dev(lane >> 3);
    const uint32_t sb = (uint32_t) (4 * lane) & 31u;

    const float4 in = *reinterpret_cast<const float4*>(src + blk * 128 + 4 * lane);
    float v[4] = {in.x, in.y, in.z, in.w};
    if constexpr (!INVERSE) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sgn = ((sw >> (sb + (uint32_t) j)) & 1u) ? -1.0f : 1.0f;
            v[j] = __fmul_rn(v[j], sgn);
        }
    }
    warp_fwht128_in_place_dev(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __fmul_rn(v[j], kTqtInvSqrt128);
        if constexpr (INVERSE) {
            const float sgn = ((sw >> (sb + (uint32_t) j)) & 1u) ? -1.0f : 1.0f;
            v[j] = __fmul_rn(v[j], sgn);
        }
    }
    *reinterpret_cast<float4*>(dst + blk * 128 + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
}

// Fused forward R128 on K and V buffers in-place (grid.y = 2: 0=K, 1=V).
__global__ void tqt_rot128_fwd_pair_kernel(float* __restrict__ k_buf, float* __restrict__ v_buf, int64_t n_blocks_each) {
    const int64_t blk = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_blocks_each) return;
    float* buf = (blockIdx.y == 0) ? k_buf : v_buf;
    const int lane = threadIdx.x;
    const uint32_t sw = s1_word_dev(lane >> 3);
    const uint32_t sb = (uint32_t) (4 * lane) & 31u;

    const float4 in = *reinterpret_cast<const float4*>(buf + blk * 128 + 4 * lane);
    float v[4] = {in.x, in.y, in.z, in.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sgn = ((sw >> (sb + (uint32_t) j)) & 1u) ? -1.0f : 1.0f;
        v[j] = __fmul_rn(v[j], sgn);
    }
    warp_fwht128_in_place_dev(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kTqtInvSqrt128);
    *reinterpret_cast<float4*>(buf + blk * 128 + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
}

// Fused inverse R128 + sigmoid(gate) * O -> FP16 o16[t * ld16 + h * 256 + d].
// One warp per 128-dim half (blk = (t * n_head + h) * 2 + half128); bit-identical to tqt_rot128_inv + gate_attn.
__global__ void tqt_rot128_inv_gate_f16_kernel(const float* __restrict__ attn, const float* __restrict__ qf,
                                               uint16_t* __restrict__ o16, int64_t T, int64_t n_head, int64_t ld16) {
    const int64_t blk = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    const int64_t n_blk = T * n_head * 2;
    if (blk >= n_blk) return;
    const int lane = threadIdx.x;
    const uint32_t sw = s1_word_dev(lane >> 3);
    const uint32_t sb = (uint32_t) (4 * lane) & 31u;

    const float4 in = *reinterpret_cast<const float4*>(attn + blk * 128 + 4 * lane);
    float v[4] = {in.x, in.y, in.z, in.w};
    warp_fwht128_in_place_dev(v, lane);

    const int64_t row256 = blk >> 1;
    const int64_t t      = row256 / n_head;
    const int64_t h      = row256 - t * n_head;
    const int     d_off  = (int) ((blk & 1) * 128) + 4 * lane;

    const float4 g = *reinterpret_cast<const float4*>(qf + (t * n_head + h) * 512 + 256 + d_off);
    const float gv[4] = {g.x, g.y, g.z, g.w};
    float out_f[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sgn = ((sw >> (sb + (uint32_t) j)) & 1u) ? -1.0f : 1.0f;
        const float unrot = __fmul_rn(__fmul_rn(v[j], kTqtInvSqrt128), sgn);
        out_f[j] = unrot * (1.0f / (1.0f + expf(-gv[j])));
    }
    __half2 h01 = __floats2half2_rn(out_f[0], out_f[1]);
    __half2 h23 = __floats2half2_rn(out_f[2], out_f[3]);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(o16 + t * ld16 + h * 256 + d_off) = u;
}

// Encoder-only GPU half2 codebook table (64 KiB for KV=4, 128 KiB for KV=5), built on GPU using the exact
// zero-LUT hash formula. The decode attention kernel NEVER touches these tables (100% Zero-LUT decode).
template <int KV>
__global__ void build_enc_table_kernel(__half2* __restrict__ tbl) {
    constexpr int L = 10 + KV;
    constexpr uint32_t N = 1u << L;
    constexpr uint32_t HMUL = 0x9E3779B1u << (32 - L);
    constexpr uint32_t HADD = 0x7F4A7C15u << (32 - L);
    const uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= N) return;
    const uint32_t x = w * HMUL + HADD;
    const uint32_t y = tqt_rotl16(x);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t u = z * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t h = tqt_hadd2_rn((z & 0x8FFF8FFFu) ^ 0x3B603B60u, (u & 0x8FFF8FFFu) ^ 0x3B603B60u);
    tbl[w] = *reinterpret_cast<const __half2*>(&h);
}

__half2* g_enc_tbl_kv4 = nullptr;
__half2* g_enc_tbl_kv5 = nullptr;
std::once_flag g_enc_init_once;

__device__ __forceinline__ uint16_t clamp_f16_bits_tqt_dev(float x) {
    if (!isfinite(x) || x <= 0.0f) return 0x3C00u;  // 1.0f fallback matching tqt_kv_core.py
    if (x >= 65504.0f) return kTqtClampMaxF16;
    const uint16_t h = __half_as_ushort(__float2half_rn(x));
    if ((h & 0x7FFFu) > kTqtClampMaxF16) return kTqtClampMaxF16;
    if ((h & 0x7FFFu) == 0u) return 0x0001u;
    return h;
}

template <int KV>
__device__ __forceinline__ int cost_idx(int s) {
    if constexpr (KV == 5) return s + (s >> 5);   // 1024 + 32 = 1056 floats
    else return s + (s >> 4);                     // 1024 + 64 = 1088 floats
}

__device__ __forceinline__ float2 unpack_h2(uint32_t w) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

// Core CTA-cooperative 2-pass tail-biting Viterbi encoder for ONE 128-dim rotated block.
// SRC_F16=false reads FP32 `x128_f32`; SRC_F16=true reads FP16 `x128_f16` (from open-page stage).
// Ends with __syncthreads() so callers can safely loop over multiple blocks reusing `smem_raw`.
template <int KV, bool SRC_F16>
__device__ void encode_block_128_cta(const float* __restrict__ x128_f32,
                                     const uint16_t* __restrict__ x128_f16,
                                     const uint16_t* __restrict__ mu128_f16,
                                     const __half2* __restrict__ enc_tbl,
                                     uint32_t* __restrict__ out_codes,
                                     uint16_t* __restrict__ out_scale,
                                     uint8_t* smem_raw,
                                     uint8_t* dst1_head = nullptr,
                                     uint8_t* dst2_head = nullptr,
                                     int blk128 = 0) {
    static_assert(KV == 4 || KV == 5);
    constexpr int NU = 1 << KV;
    constexpr int WPB = 2 * KV;
    constexpr int COST_LEN = (KV == 5) ? 1056 : 1088;
    constexpr int PASS1_STEPS = 16;

    float* s_cost_a = reinterpret_cast<float*>(smem_raw);
    float* s_cost_b = s_cost_a + COST_LEN;
    float* s_t      = s_cost_b + COST_LEN;     // 128 normalized targets
    uint8_t* s_bp   = reinterpret_cast<uint8_t*>(s_t + 128);  // KV=4: [64][512] nibble-packed (32 KiB -> 41 KiB total < 48 KiB!); KV=5: [64][1024] (64 KiB)

    const int tid = threadIdx.x;  // 0..255

    __shared__ float s_sum_sq[8];
    __shared__ uint16_t s_scale_bits;
    __shared__ float s_inv_scale;

    float v_sq = 0.0f;
    float x_val = 0.0f;
    if (tid < 128) {
        if constexpr (SRC_F16) {
            x_val = __half2float(__ushort_as_half(__ldg(x128_f16 + tid)));
        } else {
            x_val = x128_f32[tid];
        }
        if (mu128_f16 != nullptr) {
            x_val -= __half2float(__ushort_as_half(__ldg(mu128_f16 + tid)));
        }
        if (!isfinite(x_val)) x_val = 0.0f;
        v_sq = x_val * x_val;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v_sq += __shfl_xor_sync(kFullMask, v_sq, o);
    if ((tid & 31) == 0) s_sum_sq[tid >> 5] = v_sq;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_sum_sq[0] + s_sum_sq[1] + s_sum_sq[2] + s_sum_sq[3];
        const float code_rms = (KV == 5) ? kTqtCodeRms5 : kTqtCodeRms4;
        const float raw_scale = sqrtf(tot * (1.0f / 128.0f)) / code_rms;
        const uint16_t sh = clamp_f16_bits_tqt_dev(raw_scale);
        s_scale_bits = sh;
        const float sf = __half2float(__ushort_as_half(sh));
        s_inv_scale = (sf > 0.0f) ? (1.0f / sf) : 1.0f;
    }
    __syncthreads();
    if (tid < 128) {
        s_t[tid] = x_val * s_inv_scale;
    }

    constexpr int STRIDE = (KV == 5) ? 32 : 64;
    const int g  = tid & (STRIDE - 1);
    const int k0 = (tid / STRIDE) * 4;
    const int ns0 = g + STRIDE * (k0 + 0);
    const int ns1 = g + STRIDE * (k0 + 1);
    const int ns2 = g + STRIDE * (k0 + 2);
    const int ns3 = g + STRIDE * (k0 + 3);
    const int cidx0 = cost_idx<KV>(ns0);
    const int cidx1 = cost_idx<KV>(ns1);
    const int cidx2 = cost_idx<KV>(ns2);
    const int cidx3 = cost_idx<KV>(ns3);
    const int prev_base = g << KV;

    const __half2* tbl0 = enc_tbl + (ns0 << KV);
    const __half2* tbl1 = enc_tbl + (ns1 << KV);
    const __half2* tbl2 = enc_tbl + (ns2 << KV);
    const __half2* tbl3 = enc_tbl + (ns3 << KV);

    // Exp A: For KV=4, register-cache all 4x16 half2 codebook entries in 16 uint4 registers ONCE
    // before Pass 1 (zero global/L1 loads across all 80 Viterbi steps; __launch_bounds__(256, 1) -> STACK=0!).
    uint4 r0_0, r0_1, r0_2, r0_3;
    uint4 r1_0, r1_1, r1_2, r1_3;
    uint4 r2_0, r2_1, r2_2, r2_3;
    uint4 r3_0, r3_1, r3_2, r3_3;
    if constexpr (KV == 4) {
        const uint4* q0 = reinterpret_cast<const uint4*>(tbl0);
        const uint4* q1 = reinterpret_cast<const uint4*>(tbl1);
        const uint4* q2 = reinterpret_cast<const uint4*>(tbl2);
        const uint4* q3 = reinterpret_cast<const uint4*>(tbl3);
        r0_0 = __ldg(q0 + 0); r0_1 = __ldg(q0 + 1); r0_2 = __ldg(q0 + 2); r0_3 = __ldg(q0 + 3);
        r1_0 = __ldg(q1 + 0); r1_1 = __ldg(q1 + 1); r1_2 = __ldg(q1 + 2); r1_3 = __ldg(q1 + 3);
        r2_0 = __ldg(q2 + 0); r2_1 = __ldg(q2 + 1); r2_2 = __ldg(q2 + 2); r2_3 = __ldg(q2 + 3);
        r3_0 = __ldg(q3 + 0); r3_1 = __ldg(q3 + 1); r3_2 = __ldg(q3 + 2); r3_3 = __ldg(q3 + 3);
    }

    __syncthreads();

    float* cur_in  = s_cost_a;
    float* cur_out = s_cost_b;

    auto pass1_4 = [&](const uint4& v0, const uint4& v1, const uint4& v2, const uint4& v3,
                       const float* pbase, int base_u, bool first_step, float t0, float t1,
                       float& b0, float& b1, float& b2, float& b3) {
        const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t w2[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t w3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float pc = first_step ? 0.0f : pbase[base_u + s];
            const float2 f0 = unpack_h2(w0[s]);
            const float2 f1 = unpack_h2(w1[s]);
            const float2 f2 = unpack_h2(w2[s]);
            const float2 f3 = unpack_h2(w3[s]);
            const float d0x = f0.x - t0, d0y = f0.y - t1;
            const float d1x = f1.x - t0, d1y = f1.y - t1;
            const float d2x = f2.x - t0, d2y = f2.y - t1;
            const float d3x = f3.x - t0, d3y = f3.y - t1;
            b0 = fminf(b0, pc + d0x * d0x + d0y * d0y);
            b1 = fminf(b1, pc + d1x * d1x + d1y * d1y);
            b2 = fminf(b2, pc + d2x * d2x + d2y * d2y);
            b3 = fminf(b3, pc + d3x * d3x + d3y * d3y);
        }
    };

    for (int step_i = 0; step_i < PASS1_STEPS; ++step_i) {
        const int p = (kTqtNumSteps - PASS1_STEPS) + step_i;
        const float t0 = s_t[2 * p];
        const float t1 = s_t[2 * p + 1];

        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
        const float* pbase = cur_in + cost_idx<KV>(prev_base);
        if constexpr (KV == 4) {
            const bool first_step = (step_i == 0);
            pass1_4(r0_0, r1_0, r2_0, r3_0, pbase, 0, first_step, t0, t1, b0, b1, b2, b3);
            pass1_4(r0_1, r1_1, r2_1, r3_1, pbase, 4, first_step, t0, t1, b0, b1, b2, b3);
            pass1_4(r0_2, r1_2, r2_2, r3_2, pbase, 8, first_step, t0, t1, b0, b1, b2, b3);
            pass1_4(r0_3, r1_3, r2_3, r3_3, pbase, 12, first_step, t0, t1, b0, b1, b2, b3);
        } else {
#pragma unroll
            for (int u = 0; u < NU; ++u) {
                const float pc = (step_i == 0) ? 0.0f : pbase[u];
                const float2 f0 = __half22float2(__ldg(tbl0 + u));
                const float2 f1 = __half22float2(__ldg(tbl1 + u));
                const float2 f2 = __half22float2(__ldg(tbl2 + u));
                const float2 f3 = __half22float2(__ldg(tbl3 + u));

                const float d0x = f0.x - t0, d0y = f0.y - t1;
                const float d1x = f1.x - t0, d1y = f1.y - t1;
                const float d2x = f2.x - t0, d2y = f2.y - t1;
                const float d3x = f3.x - t0, d3y = f3.y - t1;

                b0 = fminf(b0, pc + d0x * d0x + d0y * d0y);
                b1 = fminf(b1, pc + d1x * d1x + d1y * d1y);
                b2 = fminf(b2, pc + d2x * d2x + d2y * d2y);
                b3 = fminf(b3, pc + d3x * d3x + d3y * d3y);
            }
        }
        cur_out[cidx0] = b0;
        cur_out[cidx1] = b1;
        cur_out[cidx2] = b2;
        cur_out[cidx3] = b3;
        __syncthreads();
        float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
    }

    __shared__ float s_min_val[8];
    __shared__ int   s_min_idx[8];
    __shared__ int   s_start_state;

    float best_v = cur_in[cidx0]; int best_s = ns0;
    float v1 = cur_in[cidx1]; if (v1 < best_v) { best_v = v1; best_s = ns1; }
    float v2 = cur_in[cidx2]; if (v2 < best_v) { best_v = v2; best_s = ns2; }
    float v3 = cur_in[cidx3]; if (v3 < best_v) { best_v = v3; best_s = ns3; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, best_v, o);
        const int   os = __shfl_xor_sync(kFullMask, best_s, o);
        if (ov < best_v || (ov == best_v && os < best_s)) { best_v = ov; best_s = os; }
    }
    if ((tid & 31) == 0) {
        s_min_val[tid >> 5] = best_v;
        s_min_idx[tid >> 5] = best_s;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = s_min_val[0]; int gs = s_min_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_min_val[w] < gv || (s_min_val[w] == gv && s_min_idx[w] < gs)) {
                gv = s_min_val[w]; gs = s_min_idx[w];
            }
        }
        s_start_state = gs;
    }
    __syncthreads();

    const int ss = s_start_state;
    cur_in  = s_cost_a;
    cur_out = s_cost_b;
    cur_in[cidx0] = (ns0 == ss) ? 0.0f : 1e30f;
    cur_in[cidx1] = (ns1 == ss) ? 0.0f : 1e30f;
    cur_in[cidx2] = (ns2 == ss) ? 0.0f : 1e30f;
    cur_in[cidx3] = (ns3 == ss) ? 0.0f : 1e30f;
    __syncthreads();

    for (int p = 0; p < kTqtNumSteps; ++p) {
        const float t0 = s_t[2 * p];
        const float t1 = s_t[2 * p + 1];

        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
        uint8_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const float* pbase = cur_in + cost_idx<KV>(prev_base);
        if constexpr (KV == 4) {
            auto pass2_4 = [&](const uint4& v0, const uint4& v1, const uint4& v2, const uint4& v3, int base_u) {
                const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t w2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t w3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int u = base_u + s;
                    const float pc = pbase[u];
                    const float2 f0 = unpack_h2(w0[s]);
                    const float2 f1 = unpack_h2(w1[s]);
                    const float2 f2 = unpack_h2(w2[s]);
                    const float2 f3 = unpack_h2(w3[s]);
                    const float d0x = f0.x - t0, d0y = f0.y - t1;
                    const float d1x = f1.x - t0, d1y = f1.y - t1;
                    const float d2x = f2.x - t0, d2y = f2.y - t1;
                    const float d3x = f3.x - t0, d3y = f3.y - t1;
                    const float c0 = pc + d0x * d0x + d0y * d0y;
                    const float c1 = pc + d1x * d1x + d1y * d1y;
                    const float c2 = pc + d2x * d2x + d2y * d2y;
                    const float c3 = pc + d3x * d3x + d3y * d3y;
                    if (c0 < b0) { b0 = c0; a0 = (uint8_t) u; }
                    if (c1 < b1) { b1 = c1; a1 = (uint8_t) u; }
                    if (c2 < b2) { b2 = c2; a2 = (uint8_t) u; }
                    if (c3 < b3) { b3 = c3; a3 = (uint8_t) u; }
                }
            };
            pass2_4(r0_0, r1_0, r2_0, r3_0, 0);
            pass2_4(r0_1, r1_1, r2_1, r3_1, 4);
            pass2_4(r0_2, r1_2, r2_2, r3_2, 8);
            pass2_4(r0_3, r1_3, r2_3, r3_3, 12);
        } else {
#pragma unroll
            for (int u = 0; u < NU; ++u) {
                const float pc = pbase[u];
                const float2 f0 = __half22float2(__ldg(tbl0 + u));
                const float2 f1 = __half22float2(__ldg(tbl1 + u));
                const float2 f2 = __half22float2(__ldg(tbl2 + u));
                const float2 f3 = __half22float2(__ldg(tbl3 + u));

                const float d0x = f0.x - t0, d0y = f0.y - t1;
                const float d1x = f1.x - t0, d1y = f1.y - t1;
                const float d2x = f2.x - t0, d2y = f2.y - t1;
                const float d3x = f3.x - t0, d3y = f3.y - t1;

                const float c0 = pc + d0x * d0x + d0y * d0y;
                const float c1 = pc + d1x * d1x + d1y * d1y;
                const float c2 = pc + d2x * d2x + d2y * d2y;
                const float c3 = pc + d3x * d3x + d3y * d3y;

                if (c0 < b0) { b0 = c0; a0 = (uint8_t) u; }
                if (c1 < b1) { b1 = c1; a1 = (uint8_t) u; }
                if (c2 < b2) { b2 = c2; a2 = (uint8_t) u; }
                if (c3 < b3) { b3 = c3; a3 = (uint8_t) u; }
            }
        }
        cur_out[cidx0] = b0;
        cur_out[cidx1] = b1;
        cur_out[cidx2] = b2;
        cur_out[cidx3] = b3;
        if constexpr (KV == 4) {
            // Nibble-pack (ns0, ns1) and (ns2, ns3) into 2 exclusive bytes per thread -> 32 KiB s_bp (41 KiB total < 48 KiB!)
            uint8_t* bp_row = s_bp + p * 512;
            const int pair0 = (k0 >> 1) * 64 + g;
            bp_row[pair0]      = (uint8_t) ((a0 & 0x0Fu) | (uint8_t) (a1 << 4));
            bp_row[pair0 + 64] = (uint8_t) ((a2 & 0x0Fu) | (uint8_t) (a3 << 4));
        } else {
            uint8_t* bp_row = s_bp + p * kTqtNumStates;
            bp_row[ns0] = a0;
            bp_row[ns1] = a1;
            bp_row[ns2] = a2;
            bp_row[ns3] = a3;
        }
        __syncthreads();
        float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
    }

    if (tid == 0) {
        uint32_t packed[WPB];
#pragma unroll
        for (int w = 0; w < WPB; ++w) packed[w] = 0u;

        int s_cur = ss;
        for (int p = kTqtNumSteps - 1; p >= 0; --p) {
            uint32_t u_p;
            if constexpr (KV == 4) {
                const int gg = s_cur & 63;
                const int kk = s_cur >> 6;
                const uint8_t b = s_bp[p * 512 + (kk >> 1) * 64 + gg];
                u_p = (kk & 1) ? (uint32_t) (b >> 4) : (uint32_t) (b & 0x0Fu);
            } else {
                u_p = (uint32_t) s_bp[p * kTqtNumStates + s_cur];
            }
            const int bit0 = p * KV;
            const int w = bit0 >> 5;
            const int sh = bit0 & 31;
            packed[w] |= (u_p << sh);
            if (sh + KV > 32) packed[w + 1] |= (u_p >> (32 - sh));
            s_cur = ((s_cur << KV) | (int) u_p) & (kTqtNumStates - 1);
        }
        if (out_codes != nullptr) {
#pragma unroll
            for (int w = 0; w < WPB; ++w) out_codes[w] = packed[w];
            *out_scale = s_scale_bits;
        }
        auto mirror_head = [&](uint8_t* dh) {
            if (dh == nullptr) return;
            uint32_t* oc = reinterpret_cast<uint32_t*>(dh) + blk128 * WPB;
            uint16_t* os = reinterpret_cast<uint16_t*>(dh + 16 * KV) + blk128;
#pragma unroll
            for (int w = 0; w < WPB; ++w) oc[w] = packed[w];
            *os = s_scale_bits;
        };
        mirror_head(dst1_head);
        mirror_head(dst2_head);
    }
    __syncthreads();
}

// 256-thread (4 states/thread -> 4x pbase SMEM reuse!) KV=4 Viterbi encoder with all 4x16 codebook
// entries pre-converted to FP32 registers ONCE before Pass 1: ZERO global/L1 loads AND ZERO H2F conversions
// across all 80 Viterbi steps, STACK=0, 41.0 KiB SMEM, 0-ULP bit-exact vs frozen !
template <bool SRC_F16>
__device__ void encode_block_128_cta_kv4_256f(const float* __restrict__ x128_f32,
                                              const uint16_t* __restrict__ x128_f16,
                                              const uint16_t* __restrict__ mu128_f16,
                                              const __half2* __restrict__ enc_tbl,
                                              uint32_t* __restrict__ out_codes,
                                              uint16_t* __restrict__ out_scale,
                                              uint8_t* smem_raw,
                                              uint8_t* dst1_head = nullptr,
                                              uint8_t* dst2_head = nullptr,
                                              int blk128 = 0) {
    constexpr int KV = 4;
    constexpr int NU = 16;
    constexpr int WPB = 8;
    constexpr int COST_LEN = 1088;
    constexpr int PASS1_STEPS = 16;

    float* s_cost_a = reinterpret_cast<float*>(smem_raw);
    float* s_cost_b = s_cost_a + COST_LEN;
    float* s_t      = s_cost_b + COST_LEN;
    uint8_t* s_bp   = reinterpret_cast<uint8_t*>(s_t + 128);

    const int tid = threadIdx.x;  // 0..255

    __shared__ float s_sum_sq[4];
    __shared__ uint16_t s_scale_bits;
    __shared__ float s_inv_scale;

    float v_sq = 0.0f;
    float x_val = 0.0f;
    if (tid < 128) {
        if constexpr (SRC_F16) {
            x_val = __half2float(__ushort_as_half(__ldg(x128_f16 + tid)));
        } else {
            x_val = x128_f32[tid];
        }
        if (mu128_f16 != nullptr) {
            x_val -= __half2float(__ushort_as_half(__ldg(mu128_f16 + tid)));
        }
        if (!isfinite(x_val)) x_val = 0.0f;
        v_sq = x_val * x_val;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v_sq += __shfl_xor_sync(kFullMask, v_sq, o);
        if ((tid & 31) == 0) s_sum_sq[tid >> 5] = v_sq;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = s_sum_sq[0] + s_sum_sq[1] + s_sum_sq[2] + s_sum_sq[3];
        const float raw_scale = sqrtf(tot * (1.0f / 128.0f)) / kTqtCodeRms4;
        const uint16_t sh = clamp_f16_bits_tqt_dev(raw_scale);
        s_scale_bits = sh;
        const float sf = __half2float(__ushort_as_half(sh));
        s_inv_scale = (sf > 0.0f) ? (1.0f / sf) : 1.0f;
    }
    __syncthreads();
    if (tid < 128) {
        s_t[tid] = x_val * s_inv_scale;
    }

    const int g  = tid & 63;
    const int k0 = (tid >> 6) * 4;
    const int ns0 = g + 64 * (k0 + 0);
    const int ns1 = g + 64 * (k0 + 1);
    const int ns2 = g + 64 * (k0 + 2);
    const int ns3 = g + 64 * (k0 + 3);
    const int cidx0 = cost_idx<KV>(ns0);
    const int cidx1 = cost_idx<KV>(ns1);
    const int cidx2 = cost_idx<KV>(ns2);
    const int cidx3 = cost_idx<KV>(ns3);
    const int prev_base = g << KV;

    // Pre-load & pre-convert 4x16 codebook float2 pairs into 128 FP32 registers ONCE!
    float2 f0[16], f1[16], f2[16], f3[16];
    {
        const uint4* q0 = reinterpret_cast<const uint4*>(enc_tbl + (ns0 << KV));
        const uint4* q1 = reinterpret_cast<const uint4*>(enc_tbl + (ns1 << KV));
        const uint4* q2 = reinterpret_cast<const uint4*>(enc_tbl + (ns2 << KV));
        const uint4* q3 = reinterpret_cast<const uint4*>(enc_tbl + (ns3 << KV));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v0 = __ldg(q0 + i);
            const uint4 v1 = __ldg(q1 + i);
            const uint4 v2 = __ldg(q2 + i);
            const uint4 v3 = __ldg(q3 + i);
            f0[i * 4 + 0] = unpack_h2(v0.x); f0[i * 4 + 1] = unpack_h2(v0.y);
            f0[i * 4 + 2] = unpack_h2(v0.z); f0[i * 4 + 3] = unpack_h2(v0.w);
            f1[i * 4 + 0] = unpack_h2(v1.x); f1[i * 4 + 1] = unpack_h2(v1.y);
            f1[i * 4 + 2] = unpack_h2(v1.z); f1[i * 4 + 3] = unpack_h2(v1.w);
            f2[i * 4 + 0] = unpack_h2(v2.x); f2[i * 4 + 1] = unpack_h2(v2.y);
            f2[i * 4 + 2] = unpack_h2(v2.z); f2[i * 4 + 3] = unpack_h2(v2.w);
            f3[i * 4 + 0] = unpack_h2(v3.x); f3[i * 4 + 1] = unpack_h2(v3.y);
            f3[i * 4 + 2] = unpack_h2(v3.z); f3[i * 4 + 3] = unpack_h2(v3.w);
        }
    }
    __syncthreads();

    float* cur_in  = s_cost_a;
    float* cur_out = s_cost_b;

    for (int step_i = 0; step_i < PASS1_STEPS; ++step_i) {
        const int p = (kTqtNumSteps - PASS1_STEPS) + step_i;
        const float t0 = s_t[2 * p];
        const float t1 = s_t[2 * p + 1];

        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
        const float* pbase = cur_in + cost_idx<KV>(prev_base);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const float pc = (step_i == 0) ? 0.0f : pbase[u];
            const float d0x = f0[u].x - t0, d0y = f0[u].y - t1;
            const float d1x = f1[u].x - t0, d1y = f1[u].y - t1;
            const float d2x = f2[u].x - t0, d2y = f2[u].y - t1;
            const float d3x = f3[u].x - t0, d3y = f3[u].y - t1;
            b0 = fminf(b0, pc + d0x * d0x + d0y * d0y);
            b1 = fminf(b1, pc + d1x * d1x + d1y * d1y);
            b2 = fminf(b2, pc + d2x * d2x + d2y * d2y);
            b3 = fminf(b3, pc + d3x * d3x + d3y * d3y);
        }
        cur_out[cidx0] = b0;
        cur_out[cidx1] = b1;
        cur_out[cidx2] = b2;
        cur_out[cidx3] = b3;
        __syncthreads();
        float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
    }

    __shared__ float s_min_val[8];
    __shared__ int   s_min_idx[8];
    __shared__ int   s_start_state;

    float best_v = cur_in[cidx0]; int best_s = ns0;
    float v1 = cur_in[cidx1]; if (v1 < best_v) { best_v = v1; best_s = ns1; }
    float v2 = cur_in[cidx2]; if (v2 < best_v) { best_v = v2; best_s = ns2; }
    float v3 = cur_in[cidx3]; if (v3 < best_v) { best_v = v3; best_s = ns3; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, best_v, o);
        const int   os = __shfl_xor_sync(kFullMask, best_s, o);
        if (ov < best_v || (ov == best_v && os < best_s)) { best_v = ov; best_s = os; }
    }
    if ((tid & 31) == 0) {
        s_min_val[tid >> 5] = best_v;
        s_min_idx[tid >> 5] = best_s;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = s_min_val[0]; int gs = s_min_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_min_val[w] < gv || (s_min_val[w] == gv && s_min_idx[w] < gs)) {
                gv = s_min_val[w]; gs = s_min_idx[w];
            }
        }
        s_start_state = gs;
    }
    __syncthreads();

    const int ss = s_start_state;
    cur_in  = s_cost_a;
    cur_out = s_cost_b;
    cur_in[cidx0] = (ns0 == ss) ? 0.0f : 1e30f;
    cur_in[cidx1] = (ns1 == ss) ? 0.0f : 1e30f;
    cur_in[cidx2] = (ns2 == ss) ? 0.0f : 1e30f;
    cur_in[cidx3] = (ns3 == ss) ? 0.0f : 1e30f;
    __syncthreads();

    const int pair0 = (k0 >> 1) * 64 + g;
    for (int p = 0; p < kTqtNumSteps; ++p) {
        const float t0 = s_t[2 * p];
        const float t1 = s_t[2 * p + 1];

        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
        uint8_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const float* pbase = cur_in + cost_idx<KV>(prev_base);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const float pc = pbase[u];
            const float d0x = f0[u].x - t0, d0y = f0[u].y - t1;
            const float d1x = f1[u].x - t0, d1y = f1[u].y - t1;
            const float d2x = f2[u].x - t0, d2y = f2[u].y - t1;
            const float d3x = f3[u].x - t0, d3y = f3[u].y - t1;
            const float c0 = pc + d0x * d0x + d0y * d0y;
            const float c1 = pc + d1x * d1x + d1y * d1y;
            const float c2 = pc + d2x * d2x + d2y * d2y;
            const float c3 = pc + d3x * d3x + d3y * d3y;
            if (c0 < b0) { b0 = c0; a0 = (uint8_t) u; }
            if (c1 < b1) { b1 = c1; a1 = (uint8_t) u; }
            if (c2 < b2) { b2 = c2; a2 = (uint8_t) u; }
            if (c3 < b3) { b3 = c3; a3 = (uint8_t) u; }
        }
        cur_out[cidx0] = b0;
        cur_out[cidx1] = b1;
        cur_out[cidx2] = b2;
        cur_out[cidx3] = b3;
        uint8_t* bp_row = s_bp + p * 512;
        bp_row[pair0]      = (uint8_t) ((a0 & 0x0Fu) | (uint8_t) (a1 << 4));
        bp_row[pair0 + 64] = (uint8_t) ((a2 & 0x0Fu) | (uint8_t) (a3 << 4));
        __syncthreads();
        float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
    }

    if (tid == 0) {
        uint32_t packed[WPB];
#pragma unroll
        for (int w = 0; w < WPB; ++w) packed[w] = 0u;

        int s_cur = ss;
        for (int p = kTqtNumSteps - 1; p >= 0; --p) {
            const int gg = s_cur & 63;
            const int kk = s_cur >> 6;
            const uint8_t b = s_bp[p * 512 + (kk >> 1) * 64 + gg];
            const uint32_t u_p = (kk & 1) ? (uint32_t) (b >> 4) : (uint32_t) (b & 0x0Fu);
            const int bit0 = p * KV;
            const int w = bit0 >> 5;
            const int sh = bit0 & 31;
            packed[w] |= (u_p << sh);
            s_cur = ((s_cur << KV) | (int) u_p) & (kTqtNumStates - 1);
        }
        if (out_codes != nullptr) {
#pragma unroll
            for (int w = 0; w < WPB; ++w) out_codes[w] = packed[w];
            *out_scale = s_scale_bits;
        }
        auto mirror_head = [&](uint8_t* dh) {
            if (dh == nullptr) return;
            uint32_t* oc = reinterpret_cast<uint32_t*>(dh) + blk128 * WPB;
            uint16_t* os = reinterpret_cast<uint16_t*>(dh + 16 * KV) + blk128;
#pragma unroll
            for (int w = 0; w < WPB; ++w) oc[w] = packed[w];
            *os = s_scale_bits;
        };
        mirror_head(dst1_head);
        mirror_head(dst2_head);
    }
    __syncthreads();
}

// ---- Direct batch encode kernel (FP32 -> TQT packed) for interior full 64-token blocks ----
template <int KV>
__global__ void __launch_bounds__(256, 1) kv_append_tqt_batch_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                           const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                           const int32_t* __restrict__ page_table, int64_t pos0,
                                           const float* __restrict__ K, const float* __restrict__ V,
                                           int n_head_kv, int page_size,
                                           const __half2* __restrict__ enc_tbl,
                                           uint8_t* __restrict__ host_k, uint8_t* __restrict__ host_v,
                                           uint8_t* __restrict__ stg_k, uint8_t* __restrict__ stg_v) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int64_t t   = (int64_t) blockIdx.y;

    const int64_t pos  = pos0 + t;
    const int64_t blk_p = pos / page_size;
    const int64_t off  = pos % page_size;
    const int64_t page = page_table[blk_p];
    const int64_t ident_row = (blk_p * n_head_kv + hkv) * page_size + off;
    uint8_t* hp = is_v ? host_v : host_k;
    uint8_t* sp = is_v ? stg_v : stg_k;
    uint8_t* dst1 = hp ? (hp + ident_row * BPH) : nullptr;
    uint8_t* dst2 = sp ? (sp + ident_row * BPH) : nullptr;
    if (page < 0 && dst1 == nullptr && dst2 == nullptr) return;

    const float* src = (is_v ? V : K) + ((t * n_head_kv + hkv) * 256 + blk128 * 128);
    const uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const uint16_t* mu128 = mu_tbl ? (mu_tbl + ((((pos >> 6) * n_head_kv + hkv) * 256) + blk128 * 128)) : nullptr;
    uint32_t* out_codes = nullptr;
    uint16_t* out_scale = nullptr;
    if (page >= 0) {
        const int64_t row = (page * n_head_kv + hkv) * page_size + off;
        uint8_t* dst_head = (is_v ? v_tqt : k_tqt) + row * BPH;
        out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
        out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;
    }

    if constexpr (KV == 4) {
        encode_block_128_cta_kv4_256f<false>(src, nullptr, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, dst2, blk128);
    } else {
        encode_block_128_cta<KV, false>(src, nullptr, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, dst2, blk128);
    }
}

// ---- Direct steps encode kernel (fallback when stage_k/stage_v are null) ----
template <int KV>
__global__ void kv_append_tqt_steps_direct_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                                  const int32_t* __restrict__ page_table,
                                                  const int32_t* __restrict__ step, int step_stride,
                                                  const float* __restrict__ kcur, const float* __restrict__ vcur,
                                                  int n_head_kv, int page_size,
                                                  const __half2* __restrict__ enc_tbl,
                                                  uint8_t* __restrict__ host_k, uint8_t* __restrict__ host_v) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int64_t t   = (int64_t) blockIdx.y;

    const int64_t pos = (int64_t) step[t * step_stride + kStepPos];
    if (pos < 0) return;
    const int64_t blk_p = pos / page_size;
    const int64_t off  = pos % page_size;
    const int64_t page = page_table[blk_p];
    const int64_t ident_row = (blk_p * n_head_kv + hkv) * page_size + off;
    uint8_t* hp = is_v ? host_v : host_k;
    uint8_t* dst1 = hp ? (hp + ident_row * BPH) : nullptr;
    if (page < 0 && dst1 == nullptr) return;

    const float* src = (is_v ? vcur : kcur) + ((t * n_head_kv + hkv) * 256 + blk128 * 128);
    uint32_t* out_codes = nullptr;
    uint16_t* out_scale = nullptr;
    if (page >= 0) {
        const int64_t row = (page * n_head_kv + hkv) * page_size + off;
        uint8_t* dst_head = (is_v ? v_tqt : k_tqt) + row * BPH;
        out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
        out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;
    }

    encode_block_128_cta<KV, false>(src, nullptr, nullptr, enc_tbl, out_codes, out_scale, smem_raw, dst1, nullptr, blk128);
}

// ---- Per-64-token rotated-domain FP16 mean (k_mu / v_mu) kernels (Seal-TQT centering!) ----
// Decode/verify conditional mean kernel: grid = (n_head_kv, 2), block = 256, 0 SMEM (< 1 us fast exit on 63/64 tokens).
__global__ void kv_tqt_mu_steps_kernel(uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                       const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                       const int32_t* __restrict__ step, int step_stride, int n_steps, int n_head_kv) {
    const int hkv   = (int) blockIdx.x;
    const bool is_v = blockIdx.y != 0u;
    const int d     = (int) threadIdx.x;
    uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const uint16_t* stg = is_v ? stage_v : stage_k;
    if (!mu_tbl || !stg) return;

    for (int i = 0; i < n_steps; ++i) {
        const int32_t pos = __ldg(step + (long long) i * step_stride + kStepPos);
        if (pos < 0 || (pos & (kTqtStageBlock - 1)) != (kTqtStageBlock - 1)) continue;
        const int64_t blk  = (int64_t) pos >> 6;
        const int64_t buf0 = (blk & 1ll) << 6;
        float acc = 0.0f;
        for (int m = 0; m < kTqtStageBlock; ++m) {
            acc += __half2float(__ushort_as_half(__ldg(stg + (((buf0 + m) * n_head_kv + hkv) * 256 + d))));
        }
        mu_tbl[(blk * n_head_kv + hkv) * 256 + d] = __half_as_ushort(__float2half_rn(acc * (1.0f / (float) kTqtStageBlock)));
    }
}

// Prefill single-block mean from FP16 stage: grid = (n_head_kv, 2), block = 256.
__global__ void kv_tqt_mu_one_block_kernel(uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                           const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                           int64_t blk, int n_head_kv) {
    const int hkv   = (int) blockIdx.x;
    const bool is_v = blockIdx.y != 0u;
    const int d     = (int) threadIdx.x;
    uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const uint16_t* stg = is_v ? stage_v : stage_k;
    if (!mu_tbl || !stg) return;
    const int64_t buf0 = (blk & 1ll) << 6;
    float acc = 0.0f;
    for (int m = 0; m < kTqtStageBlock; ++m) {
        acc += __half2float(__ushort_as_half(__ldg(stg + (((buf0 + m) * n_head_kv + hkv) * 256 + d))));
    }
    mu_tbl[(blk * n_head_kv + hkv) * 256 + d] = __half_as_ushort(__float2half_rn(acc * (1.0f / (float) kTqtStageBlock)));
}

// Prefill interior full blocks mean from FP32 K/V: grid = (n_head_kv, n_full_blocks, 2), block = 256.
__global__ void kv_tqt_mu_batch_kernel(uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                       const float* __restrict__ K, const float* __restrict__ V,
                                       int64_t blk0, int n_head_kv) {
    const int hkv     = (int) blockIdx.x;
    const int64_t bi  = (int64_t) blockIdx.y;
    const bool is_v   = blockIdx.z != 0u;
    const int d       = (int) threadIdx.x;
    uint16_t* mu_tbl  = is_v ? v_mu : k_mu;
    if (!mu_tbl) return;
    const float* src  = is_v ? V : K;
    const int64_t t0  = bi << 6;
    float acc = 0.0f;
    for (int m = 0; m < kTqtStageBlock; ++m) {
        acc += src[((t0 + m) * n_head_kv + hkv) * 256 + d];
    }
    mu_tbl[((blk0 + bi) * n_head_kv + hkv) * 256 + d] =
        __half_as_ushort(__float2half_rn(acc * (1.0f / (float) kTqtStageBlock)));
}

// ---- r2 64-Token FP16 Open-Page Staging Kernels (64x Viterbi amortization!) ----

// Fast FP16 stage write for decode/verify steps (CUDA-graph-capturable, < 2 us).
// Grid: (n_head_kv, n_steps, 2), Block: 256 threads. Also updates `*sealed_end = (max_valid_pos + 1) & ~63`.
__global__ void kv_stage_tqt_steps_kernel(uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                          int32_t* __restrict__ sealed_end,
                                          const int32_t* __restrict__ step, int step_stride, int n_steps,
                                          const float* __restrict__ kcur, const float* __restrict__ vcur,
                                          int n_head_kv) {
    const int hkv      = (int) blockIdx.x;
    const int step_idx = (int) blockIdx.y;
    const bool is_v    = blockIdx.z != 0u;
    const int d        = (int) threadIdx.x;  // 0..255

    if (hkv == 0 && step_idx == 0 && !is_v && d == 0 && sealed_end != nullptr) {
        int32_t max_pos = -1;
        for (int i = 0; i < n_steps; ++i) {
            const int32_t p = __ldg(step + (long long) i * step_stride + kStepPos);
            if (p > max_pos) max_pos = p;
        }
        if (max_pos >= 0) {
            *sealed_end = (max_pos + 1) & ~(kTqtStageBlock - 1);
        }
    }

    const int64_t pos = (int64_t) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;

    const float x = (is_v ? vcur : kcur)[((int64_t) step_idx * n_head_kv + hkv) * 256 + d];
    const uint16_t h16 = __half_as_ushort(__float2half_rn(x));
    uint16_t* stg = is_v ? stage_v : stage_k;
    const int64_t srow = (pos & (kTqtStageRows - 1)) * n_head_kv + hkv;
    stg[srow * 256 + d] = h16;
    if (pos < kTqtSinkRows) {
        const int64_t sink_row = (kTqtStageRows + pos) * n_head_kv + hkv;
        stg[sink_row * 256 + d] = h16;
    }
}

// Batched Multi-Slot TQT + LSA FP16 Staging (1 launch per layer across all T<=32 rows, 100% bit-exact).
__global__ void kv_stage_tqt_lsa_slots_kernel(KvStageTqtSlotBatch batch,
                                              const int32_t* __restrict__ step, int step_stride,
                                              const float* __restrict__ kcur, const float* __restrict__ vcur,
                                              int n_head_kv) {
    const int hkv = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int d = (int) threadIdx.x;
    if (row >= batch.n) return;
    const int64_t pos = (int64_t) __ldg(step + (long long) row * step_stride + kStepPos);
    if (pos < 0) return;
    if (batch.update_sealed_end && hkv == 0 && !is_v && d == 0 && batch.sealed_end[row] != nullptr) {
        *batch.sealed_end[row] = (int32_t) ((pos + 1) & ~(int64_t) (kTqtStageBlock - 1));
    }
    const float x = (is_v ? vcur : kcur)[((int64_t) row * n_head_kv + hkv) * 256 + d];
    const uint16_t h16 = __half_as_ushort(__float2half_rn(x));
    uint16_t* stg = is_v ? batch.stage_v[row] : batch.stage_k[row];
    const int64_t srow = (pos & (kTqtStageRows - 1)) * n_head_kv + hkv;
    if (stg != nullptr) {
        stg[srow * 256 + d] = h16;
        if (pos < kTqtSinkRows) {
            const int64_t sink_row = (kTqtStageRows + pos) * n_head_kv + hkv;
            stg[sink_row * 256 + d] = h16;
        }
    }
    if (!is_v && batch.lsa_open_k[row] != nullptr) {
        batch.lsa_open_k[row][srow * 256 + d] = h16;
    }
}

// Batched Multi-Slot Conditional Mean Centering (1-wave grid = (n_head_kv, 1, 2), block = 256).
// Scans batch.n slots in registers; exits in < 1.5 us on 63/64 windows when no slot crosses a 64-tok boundary.
__global__ void kv_tqt_mu_slots_kernel(KvSealTqtSlotBatch batch,
                                       const int32_t* __restrict__ step, int step_stride,
                                       int n_head_kv) {
    const int hkv = (int) blockIdx.x;
    const bool is_v = blockIdx.z != 0u;
    const int d = (int) threadIdx.x;
    for (int row = 0; row < batch.n; ++row) {
        const int32_t pos = __ldg(step + (long long) row * step_stride + kStepPos);
        if (pos < 0 || (pos & (kTqtStageBlock - 1)) != (kTqtStageBlock - 1)) continue;
        uint16_t* mu_tbl = is_v ? batch.v_mu[row] : batch.k_mu[row];
        const uint16_t* stg = is_v ? batch.stage_v[row] : batch.stage_k[row];
        if (!mu_tbl || !stg) continue;
        const int64_t blk = (int64_t) pos >> 6;
        const int64_t buf0 = (blk & 1ll) << 6;
        float acc = 0.0f;
        for (int m = 0; m < kTqtStageBlock; ++m) {
            acc += __half2float(__ushort_as_half(__ldg(stg + (((buf0 + m) * n_head_kv + hkv) * 256 + d))));
        }
        mu_tbl[(blk * n_head_kv + hkv) * 256 + d] = __half_as_ushort(__float2half_rn(acc * (1.0f / (float) kTqtStageBlock)));
    }
}

// Batched Multi-Slot Conditional TQT Viterbi Seal (1-wave grid = (4 * n_head_kv, 8, 1) = 64 CTAs on 82 SMs!).
// On non-boundary windows, all 64 CTAs exit after scanning 32 ints (< 2 us total vs 25 waves of empty 41-KB CTAs!).
template <int KV>
__global__ void __launch_bounds__(256, 1) kv_seal_tqt_slots_kernel(KvSealTqtSlotBatch batch,
                                                                   const int32_t* __restrict__ step, int step_stride,
                                                                   int n_head_kv, int page_size,
                                                                   const __half2* __restrict__ enc_tbl) {
    bool any_seal = false;
    for (int row = 0; row < batch.n; ++row) {
        const int32_t pos = __ldg(step + (long long) row * step_stride + kStepPos);
        if (pos >= 0 && (pos & (kTqtStageBlock - 1)) == (kTqtStageBlock - 1)) {
            any_seal = true;
            break;
        }
    }
    if (!any_seal) return;

    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = (int) blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int m0      = (int) blockIdx.y;
    const int m_step  = (int) gridDim.y;

    for (int row = 0; row < batch.n; ++row) {
        const int32_t pos = __ldg(step + (long long) row * step_stride + kStepPos);
        if (pos < 0 || (pos & (kTqtStageBlock - 1)) != (kTqtStageBlock - 1)) continue;

        const uint16_t* stg    = is_v ? batch.stage_v[row] : batch.stage_k[row];
        const uint16_t* mu_tbl = is_v ? batch.v_mu[row] : batch.k_mu[row];
        uint8_t* dst_pool      = is_v ? batch.v_tqt[row] : batch.k_tqt[row];
        uint8_t* host_pool     = is_v ? batch.host_v[row] : batch.host_k[row];
        const int32_t* pt      = batch.page_table[row];
        if (!stg || !dst_pool || !pt) continue;

        const int64_t blk  = (int64_t) pos >> 6;
        const int64_t p0   = blk << 6;
        const int64_t buf0 = (blk & 1ll) << 6;
        const uint16_t* mu128 = mu_tbl ? (mu_tbl + ((blk * n_head_kv + hkv) * 256 + blk128 * 128)) : nullptr;
        for (int m = m0; m < kTqtStageBlock; m += m_step) {
            const int64_t cp    = p0 + m;
            const int64_t blk_p = cp / page_size;
            const int64_t off   = cp % page_size;
            const int64_t page  = (int64_t) pt[blk_p];
            const int64_t ident_row = (blk_p * n_head_kv + hkv) * page_size + off;
            uint8_t* dst1 = host_pool ? (host_pool + ident_row * BPH) : nullptr;
            if (page < 0 && dst1 == nullptr) continue;
            const uint16_t* src_f16 = stg + (((buf0 + m) * n_head_kv + hkv) * 256 + blk128 * 128);
            uint32_t* out_codes = nullptr;
            uint16_t* out_scale = nullptr;
            if (page >= 0) {
                const int64_t prow = (page * n_head_kv + hkv) * page_size + off;
                uint8_t* dst_head = dst_pool + prow * BPH;
                out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
                out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;
            }
            if constexpr (KV == 4) {
                encode_block_128_cta_kv4_256f<true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, nullptr, blk128);
            } else {
                encode_block_128_cta<KV, true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, nullptr, blk128);
            }
        }
    }
}

// Conditional 1-wave 64-CTA seal kernel for decode/verify steps (CUDA-graph-capturable!).
// Grid: (4 * n_head_kv, 8, 1) = 64 CTAs on Qwen4 (<= 82 SMs = 1 wave).
// On 63/64 tokens, exits on instruction 3 (< 1.5 us). On the 64th token ((pos & 63) == 63), all 64 CTAs
// seal the completed 64-token block from FP16 stage into TQT packed pool in parallel (8 tokens/CTA).
template <int KV>
__global__ void __launch_bounds__(256, 1) kv_seal_tqt_steps_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                         const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                         const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                         const int32_t* __restrict__ page_table,
                                         const int32_t* __restrict__ step, int step_stride, int n_steps,
                                         int n_head_kv, int page_size,
                                         const __half2* __restrict__ enc_tbl,
                                         uint8_t* __restrict__ host_k, uint8_t* __restrict__ host_v) {
    bool any_seal = false;
    for (int i = 0; i < n_steps; ++i) {
        const int32_t pos = __ldg(step + (long long) i * step_stride + kStepPos);
        if (pos >= 0 && (pos & (kTqtStageBlock - 1)) == (kTqtStageBlock - 1)) {
            any_seal = true;
            break;
        }
    }
    if (!any_seal) return;

    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = (int) blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int m0      = (int) blockIdx.y;
    const int m_step  = (int) gridDim.y;

    const uint16_t* stg    = is_v ? stage_v : stage_k;
    const uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    uint8_t* dst_pool      = is_v ? v_tqt : k_tqt;
    uint8_t* host_pool     = is_v ? host_v : host_k;

    for (int i = 0; i < n_steps; ++i) {
        const int32_t pos = __ldg(step + (long long) i * step_stride + kStepPos);
        if (pos < 0 || (pos & (kTqtStageBlock - 1)) != (kTqtStageBlock - 1)) continue;
        const int64_t blk  = (int64_t) pos >> 6;
        const int64_t p0   = blk << 6;
        const int64_t buf0 = (blk & 1ll) << 6;
        const uint16_t* mu128 = mu_tbl ? (mu_tbl + ((blk * n_head_kv + hkv) * 256 + blk128 * 128)) : nullptr;
        for (int m = m0; m < kTqtStageBlock; m += m_step) {
            const int64_t cp    = p0 + m;
            const int64_t blk_p = cp / page_size;
            const int64_t off   = cp % page_size;
            const int64_t page  = (int64_t) page_table[blk_p];
            const int64_t ident_row = (blk_p * n_head_kv + hkv) * page_size + off;
            uint8_t* dst1 = host_pool ? (host_pool + ident_row * BPH) : nullptr;
            if (page < 0 && dst1 == nullptr) continue;
            const uint16_t* src_f16 = stg + (((buf0 + m) * n_head_kv + hkv) * 256 + blk128 * 128);
            uint32_t* out_codes = nullptr;
            uint16_t* out_scale = nullptr;
            if (page >= 0) {
                const int64_t row = (page * n_head_kv + hkv) * page_size + off;
                uint8_t* dst_head = dst_pool + row * BPH;
                out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
                out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;
            }
            if constexpr (KV == 4) {
                encode_block_128_cta_kv4_256f<true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, nullptr, blk128);
            } else {
                encode_block_128_cta<KV, true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, nullptr, blk128);
            }
        }
    }
}

// Hydrate [b0*64 .. pos0-1] from sealed TQT pool (+ mu) back into FP16 stage if block b0 was ALREADY sealed
// (`(b0 << 6) < *sealed_end`). Guarantees live prefix rewinds across sealed blocks never see stale stage rows!
// Grid: (n_head_kv, pos0 & 63), Block: 32 threads (1 warp = 32 lanes x 8 dims = 256 dims).
template <int KV>
__global__ void kv_tqt_hydrate_prefix_kernel(const uint8_t* __restrict__ k_tqt, const uint8_t* __restrict__ v_tqt,
                                             const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                             uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                             const int32_t* __restrict__ sealed_end,
                                             const int32_t* __restrict__ page_table,
                                             int64_t b0, int n_head_kv, int page_size,
                                             const uint8_t* __restrict__ host_k, const uint8_t* __restrict__ host_v,
                                             const uint8_t* __restrict__ stg_k, const uint8_t* __restrict__ stg_v) {
    if (sealed_end == nullptr) return;
    const int64_t b0_start = b0 << 6;
    if (b0_start >= (int64_t) __ldg(sealed_end)) return;  // block b0 is still open in stage: nothing to hydrate

    constexpr int BPH = 16 * KV + 4;
    const int hkv     = (int) blockIdx.x;
    const int64_t m   = (int64_t) blockIdx.y;  // 0 .. (pos0 & 63) - 1
    const int lane    = (int) threadIdx.x;     // 0..31 -> d0 = 8 * lane
    const int d0      = lane * 8;

    const int64_t cp   = b0_start + m;
    const int64_t srow = (((b0 & 1ll) << 6) + m) * n_head_kv + hkv;
    uint16_t* dk = stage_k + srow * 256 + d0;
    uint16_t* dv = stage_v + srow * 256 + d0;
    // If rewinding inside lossless FP16 attention-sink pages [0..kTqtSinkRows), hydrate losslessly from sink!
    if (cp < kTqtSinkRows) {
        const int64_t sink_row = (kTqtStageRows + cp) * n_head_kv + hkv;
        const uint16_t* sk = stage_k + sink_row * 256 + d0;
        const uint16_t* sv = stage_v + sink_row * 256 + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dk[j] = sk[j];
            dv[j] = sv[j];
        }
        return;
    }
    const int64_t blk_p = cp / page_size;
    const int64_t off   = cp % page_size;
    const int64_t ident_row = (blk_p * n_head_kv + hkv) * page_size + off;
    const uint8_t* src_k = nullptr;
    const uint8_t* src_v = nullptr;
    if (stg_k != nullptr && stg_v != nullptr) {
        src_k = stg_k + ident_row * BPH;
        src_v = stg_v + ident_row * BPH;
    } else {
        const int64_t page = (int64_t) page_table[blk_p];
        if (page >= 0) {
            const int64_t row = (page * n_head_kv + hkv) * page_size + off;
            src_k = k_tqt + row * BPH;
            src_v = v_tqt + row * BPH;
        } else if (host_k != nullptr && host_v != nullptr) {
            src_k = host_k + ident_row * BPH;
            src_v = host_v + ident_row * BPH;
        } else {
            return;
        }
    }

    float fk[8], fv[8];
    load8_tqt_core<KV>(src_k, d0, fk);
    load8_tqt_core<KV>(src_v, d0, fv);
    const int64_t mu_off = (b0 * n_head_kv + hkv) * 256 + d0;
    if (k_mu != nullptr) {
        for (int j = 0; j < 8; ++j) fk[j] += __half2float(__ushort_as_half(__ldg(k_mu + mu_off + j)));
    }
    if (v_mu != nullptr) {
        for (int j = 0; j < 8; ++j) fv[j] += __half2float(__ushort_as_half(__ldg(v_mu + mu_off + j)));
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dk[j] = __half_as_ushort(__float2half_rn(fk[j]));
        dv[j] = __half_as_ushort(__float2half_rn(fv[j]));
    }
}

// Dedicated race-free FP16 sink stash: writes ONLY stage[kTqtStageRows + pos] for pos < kTqtSinkRows
// without touching the 128-row open-block ring buffer stage[0..127].
__global__ void kv_stage_tqt_sink_only_kernel(uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                              int64_t pos_start, const float* __restrict__ K, const float* __restrict__ V,
                                              int n_head_kv) {
    const int hkv     = (int) blockIdx.x;
    const int64_t t   = (int64_t) blockIdx.y;
    const bool is_v   = blockIdx.z != 0u;
    const int d       = (int) threadIdx.x;
    const int64_t pos = pos_start + t;
    if (pos >= kTqtSinkRows) return;
    const float x      = (is_v ? V : K)[(t * n_head_kv + hkv) * 256 + d];
    const uint16_t h16 = __half_as_ushort(__float2half_rn(x));
    uint16_t* stg      = is_v ? stage_v : stage_k;
    const int64_t sink_row = (kTqtStageRows + pos) * n_head_kv + hkv;
    stg[sink_row * 256 + d] = h16;
}

// Prefill range stage write: writes `count` tokens starting at `pos_start` from K/V into FP16 stage.
// If `sealed_end != nullptr`, also writes `*sealed_end = sealed_val`.
__global__ void kv_stage_tqt_range_kernel(uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                          int32_t* __restrict__ sealed_end, int32_t sealed_val,
                                          int64_t pos_start, const float* __restrict__ K, const float* __restrict__ V,
                                          int n_head_kv) {
    const int hkv     = (int) blockIdx.x;
    const int64_t t   = (int64_t) blockIdx.y;
    const bool is_v   = blockIdx.z != 0u;
    const int d       = (int) threadIdx.x;

    if (hkv == 0 && t == 0 && !is_v && d == 0 && sealed_end != nullptr) {
        *sealed_end = sealed_val;
    }

    const int64_t pos  = pos_start + t;
    const float x      = (is_v ? V : K)[(t * n_head_kv + hkv) * 256 + d];
    const uint16_t h16 = __half_as_ushort(__float2half_rn(x));
    uint16_t* stg      = is_v ? stage_v : stage_k;
    const int64_t srow = (pos & (kTqtStageRows - 1)) * n_head_kv + hkv;
    stg[srow * 256 + d] = h16;
    if (pos < kTqtSinkRows) {
        const int64_t sink_row = (kTqtStageRows + pos) * n_head_kv + hkv;
        stg[sink_row * 256 + d] = h16;
    }
}

// Prefill single-block seal from FP16 stage: grid = (4 * n_head_kv, 64), block = 256 threads.
template <int KV>
__global__ void __launch_bounds__(256, 1) kv_seal_tqt_one_block_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                             const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                             const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                             const int32_t* __restrict__ page_table, int64_t blk,
                                             int n_head_kv, int page_size,
                                             const __half2* __restrict__ enc_tbl,
                                             uint8_t* __restrict__ host_k, uint8_t* __restrict__ host_v,
                                             uint8_t* __restrict__ stg_k, uint8_t* __restrict__ stg_v) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = (int) blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int64_t m   = (int64_t) blockIdx.y;  // 0..63

    const int64_t cp    = (blk << 6) + m;
    const int64_t blk_p = cp / page_size;
    const int64_t off   = cp % page_size;
    const int64_t page  = (int64_t) page_table[blk_p];
    const int64_t ident_row = (blk_p * n_head_kv + hkv) * page_size + off;
    uint8_t* hp = is_v ? host_v : host_k;
    uint8_t* sp = is_v ? stg_v : stg_k;
    uint8_t* dst1 = hp ? (hp + ident_row * BPH) : nullptr;
    uint8_t* dst2 = sp ? (sp + ident_row * BPH) : nullptr;
    if (page < 0 && dst1 == nullptr && dst2 == nullptr) return;
    const int64_t buf0 = (blk & 1ll) << 6;

    const uint16_t* stg     = is_v ? stage_v : stage_k;
    const uint16_t* mu_tbl  = is_v ? v_mu : k_mu;
    const uint16_t* mu128   = mu_tbl ? (mu_tbl + ((blk * n_head_kv + hkv) * 256 + blk128 * 128)) : nullptr;
    const uint16_t* src_f16 = stg + (((buf0 + m) * n_head_kv + hkv) * 256 + blk128 * 128);
    uint32_t* out_codes = nullptr;
    uint16_t* out_scale = nullptr;
    if (page >= 0) {
        const int64_t row = (page * n_head_kv + hkv) * page_size + off;
        uint8_t* dst_head = (is_v ? v_tqt : k_tqt) + row * BPH;
        out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
        out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;
    }

    if constexpr (KV == 4) {
        encode_block_128_cta_kv4_256f<true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, dst2, blk128);
    } else {
        encode_block_128_cta<KV, true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw, dst1, dst2, blk128);
    }
}

__global__ void tqt_set_sealed_end_kernel(int32_t* __restrict__ sealed_end, int32_t val) {
    *sealed_end = val;
}

// Deferred-Commit SealKV B=64: advance `*sealed_end` ONLY when a committed position completes a 64-token block.
// Leaves `*sealed_end` completely untouched (0-byte write) when rejected drafts crossed a boundary without committing.
__global__ void kv_tqt_advance_sealed_end_kernel(int32_t* __restrict__ sealed_end,
                                                 const int32_t* __restrict__ step, int step_stride, int n_steps) {
    if (sealed_end == nullptr) return;
    int32_t max_sealed = -1;
    for (int i = 0; i < n_steps; ++i) {
        const int32_t pos = __ldg(step + (long long) i * step_stride + kStepPos);
        if (pos >= 0 && (pos & (kTqtStageBlock - 1)) == (kTqtStageBlock - 1)) {
            if (pos + 1 > max_sealed) max_sealed = pos + 1;
        }
    }
    if (max_sealed > 0) {
        *sealed_end = max_sealed;
    }
}

// Fallback gather kernel (Zero-LUT + mu + FP16 open-page tail/sink): reads selected cells into FP16 scratch [id][kv_head][256].
template <int KV>
__global__ void kv_gather_tqt_kernel(const uint8_t* __restrict__ k_tqt, const uint8_t* __restrict__ v_tqt,
                                     const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                     const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                     const int32_t* __restrict__ sealed_end,
                                     const int32_t* __restrict__ page_table, const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ step, int max_ids, int n_head_kv, int page_size,
                                     uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    constexpr int BPH = 16 * KV + 4;
    const int width = step[kStepWidth];
    const int idx   = (int) blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= max_ids || idx >= width) return;
    const int lane  = threadIdx.x;  // 0..31 -> d0 = 8 * lane
    const int d0    = lane * 8;
    const int64_t cell = (int64_t) ids[idx];
    const int64_t se   = (stage_k != nullptr && sealed_end != nullptr) ? (int64_t) __ldg(sealed_end) : (int64_t) INT_MAX;
    const bool from_sink  = (stage_k != nullptr && stage_v != nullptr && cell < kTqtSinkRows);
    const bool from_stage = from_sink || (stage_k != nullptr && stage_v != nullptr && cell >= se);

    if (from_stage) {
        const int64_t sslot = from_sink ? (kTqtStageRows + cell) : (cell & (kTqtStageRows - 1));
        for (int hkv = 0; hkv < n_head_kv; ++hkv) {
            const int64_t srow = sslot * n_head_kv + hkv;
            const uint16_t* sk = stage_k + srow * 256 + d0;
            const uint16_t* sv = stage_v + srow * 256 + d0;
            uint16_t* dk = k_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
            uint16_t* dv = v_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
            *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(sk);
            *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(sv);
        }
        return;
    }

    const int64_t page = page_table[cell / page_size];
    const int64_t off  = cell % page_size;
    const int64_t blk  = cell >> 6;
    for (int hkv = 0; hkv < n_head_kv; ++hkv) {
        const int64_t row = (page * n_head_kv + hkv) * page_size + off;
        float fk[8], fv[8];
        load8_tqt_core<KV>(k_tqt + row * BPH, d0, fk);
        load8_tqt_core<KV>(v_tqt + row * BPH, d0, fv);
        const int64_t mu_off = (blk * n_head_kv + hkv) * 256 + d0;
        if (k_mu != nullptr) {
            for (int j = 0; j < 8; ++j) fk[j] += __half2float(__ushort_as_half(__ldg(k_mu + mu_off + j)));
        }
        if (v_mu != nullptr) {
            for (int j = 0; j < 8; ++j) fv[j] += __half2float(__ushort_as_half(__ldg(v_mu + mu_off + j)));
        }
        uint16_t* dk = k_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
        uint16_t* dv = v_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dk[j] = __half_as_ushort(__float2half_rn(fk[j]));
            dv[j] = __half_as_ushort(__float2half_rn(fv[j]));
        }
    }
}

template <int KV>
__global__ void tqt_decode_rows_kernel(const uint8_t* __restrict__ src_packed, float* __restrict__ dst_f32,
                                       int64_t n_rows_256) {
    constexpr int BPH = 16 * KV + 4;
    const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows_256) return;
    const int d0 = threadIdx.x * 8;
    float out[8];
    load8_tqt_core<KV>(src_packed + row * BPH, d0, out);
    float* d = dst_f32 + row * 256 + d0;
#pragma unroll
    for (int j = 0; j < 8; ++j) d[j] = out[j];
}

constexpr size_t kEncSmemBytes4 = (1088 * 2 + 128) * sizeof(float) + 32 * 1024;  // 41,984 B (< 48 KiB default: 0 carveout flush & 2 CTAs/SM!)
constexpr size_t kEncSmemBytes5 = (1056 * 2 + 128) * sizeof(float) + 64 * 1024;  // 74,496 B (< 99 KiB sm_86 max)

}  // namespace

void tqt_init_encoder_tables() {
    std::call_once(g_enc_init_once, [] {
        cudaMalloc(&g_enc_tbl_kv4, (1u << 14) * sizeof(__half2));
        check_cuda("cudaMalloc enc_tbl_kv4");
        cudaMalloc(&g_enc_tbl_kv5, (1u << 15) * sizeof(__half2));
        check_cuda("cudaMalloc enc_tbl_kv5");

        build_enc_table_kernel<4><<<(1u << 14) / 256, 256>>>(g_enc_tbl_kv4);
        build_enc_table_kernel<5><<<(1u << 15) / 256, 256>>>(g_enc_tbl_kv5);
        check_cuda("build_enc_table");

        // Only KV=5 exceeds default 48 KiB SMEM; KV=4 fits in 41.0 KiB with ZERO sm_86 L1/SMEM carveout flush!
        cudaFuncSetAttribute(kv_append_tqt_batch_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        cudaFuncSetAttribute(kv_append_tqt_steps_direct_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        cudaFuncSetAttribute(kv_seal_tqt_steps_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        cudaFuncSetAttribute(kv_seal_tqt_slots_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        cudaFuncSetAttribute(kv_seal_tqt_one_block_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        check_cuda("cudaFuncSetAttribute enc smem");
        cudaDeviceSynchronize();
        check_cuda("init sync");
    });
}

void tqt_rot128_fwd_cuda(const float* src, float* dst, int64_t n_rows_256, void* stream) {
    if (n_rows_256 <= 0) return;
    const int64_t n_blk = n_rows_256 * 2;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_blk + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    tqt_rot128_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(src, dst, n_blk);
    check_cuda("tqt_rot128_fwd");
}

void tqt_rot128_fwd_pair_cuda(float* k_buf, float* v_buf, int64_t n_rows_each_256, void* stream) {
    if (n_rows_each_256 <= 0) return;
    const int64_t n_blk = n_rows_each_256 * 2;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_blk + rows_per_blk - 1) / rows_per_blk), 2u);
    const dim3 block(32, rows_per_blk);
    tqt_rot128_fwd_pair_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(k_buf, v_buf, n_blk);
    check_cuda("tqt_rot128_fwd_pair");
}

void tqt_rot128_inv_cuda(const float* src, float* dst, int64_t n_rows_256, void* stream) {
    if (n_rows_256 <= 0) return;
    const int64_t n_blk = n_rows_256 * 2;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_blk + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    tqt_rot128_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(src, dst, n_blk);
    check_cuda("tqt_rot128_inv");
}

void tqt_rot128_inv_gate_f16_cuda(const float* attn, const float* q_full, uint16_t* out16,
                                  int64_t T, int64_t n_head, int64_t ld16, void* stream) {
    if (T <= 0 || n_head <= 0) return;
    const int64_t n_blk = T * n_head * 2;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_blk + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    tqt_rot128_inv_gate_f16_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(
        attn, q_full, out16, T, n_head, ld16 > 0 ? ld16 : n_head * 256);
    check_cuda("tqt_rot128_inv_gate_f16");
}

void kv_append_tqt_steps(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                         uint16_t* k_mu, uint16_t* v_mu,
                         uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                         const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                         const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                         const KvHostPools* host) {
    if (n_steps <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    uint8_t* hk = host ? host->k_q4 : nullptr;
    uint8_t* hv = host ? host->v_q4 : nullptr;
    if (stage_k != nullptr && stage_v != nullptr && sealed_end != nullptr) {
        const dim3 sgrid((unsigned) s.n_head_kv, (unsigned) n_steps, 2u);
        kv_stage_tqt_steps_kernel<<<sgrid, 256, 0, cs>>>(
            stage_k, stage_v, sealed_end, step, step_stride, n_steps, kcur, vcur, (int) s.n_head_kv);
        if (k_mu != nullptr || v_mu != nullptr) {
            const dim3 mgrid((unsigned) s.n_head_kv, 2u);
            kv_tqt_mu_steps_kernel<<<mgrid, 256, 0, cs>>>(
                k_mu, v_mu, stage_k, stage_v, step, step_stride, n_steps, (int) s.n_head_kv);
        }
        const dim3 seal_grid((unsigned) (4 * s.n_head_kv), 8u, 1u);
        if (kv_rate == 5) {
            kv_seal_tqt_steps_kernel<5><<<seal_grid, 256, kEncSmemBytes5, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride, n_steps,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5, hk, hv);
        } else {
            kv_seal_tqt_steps_kernel<4><<<seal_grid, 256, kEncSmemBytes4, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride, n_steps,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4, hk, hv);
        }
        check_cuda("kv_append_tqt_steps(staged)");
        return;
    }
    const dim3 grid((unsigned) (4 * s.n_head_kv), (unsigned) n_steps);
    if (kv_rate == 5) {
        kv_append_tqt_steps_direct_kernel<5><<<grid, 256, kEncSmemBytes5, cs>>>(
            k_tqt, v_tqt, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5, hk, hv);
    } else {
        kv_append_tqt_steps_direct_kernel<4><<<grid, 256, kEncSmemBytes4, cs>>>(
            k_tqt, v_tqt, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4, hk, hv);
    }
    check_cuda("kv_append_tqt_steps(direct)");
}

void kv_append_tqt_step(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                        uint16_t* k_mu, uint16_t* v_mu,
                        uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                        const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                        const QsaShapes& s, void* stream, const KvHostPools* host) {
    kv_append_tqt_steps(kv_rate, k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_stage_tqt_steps(uint16_t* stage_k, uint16_t* stage_v,
                        const int32_t* step, int step_stride, int n_steps,
                        const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (n_steps <= 0 || stage_k == nullptr || stage_v == nullptr) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const dim3 sgrid((unsigned) s.n_head_kv, (unsigned) n_steps, 2u);
    kv_stage_tqt_steps_kernel<<<sgrid, 256, 0, cs>>>(
        stage_k, stage_v, nullptr, step, step_stride, n_steps, kcur, vcur, (int) s.n_head_kv);
    check_cuda("kv_stage_tqt_steps");
}

void kv_stage_tqt_lsa_slots_cuda(const KvStageTqtSlotBatch& batch,
                                 const int32_t* step, int step_stride,
                                 const float* kcur, const float* vcur,
                                 const QsaShapes& s, void* stream) {
    if (batch.n <= 0 || batch.n > kKvStageMaxSlots) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const dim3 sgrid((unsigned) s.n_head_kv, (unsigned) batch.n, 2u);
    kv_stage_tqt_lsa_slots_kernel<<<sgrid, 256, 0, cs>>>(
        batch, step, step_stride, kcur, vcur, (int) s.n_head_kv);
    check_cuda("kv_stage_tqt_lsa_slots");
}

void kv_seal_tqt_slots_cuda(int kv_rate, const KvSealTqtSlotBatch& batch,
                            const int32_t* step, int step_stride,
                            const QsaShapes& s, void* stream) {
    if (batch.n <= 0 || batch.n > kKvStageMaxSlots) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if (batch.any_mu) {
        const dim3 mgrid((unsigned) s.n_head_kv, 1u, 2u);
        kv_tqt_mu_slots_kernel<<<mgrid, 256, 0, cs>>>(
            batch, step, step_stride, (int) s.n_head_kv);
    }
    const dim3 seal_grid((unsigned) (4 * s.n_head_kv), 8u, 1u);
    if (kv_rate == 5) {
        kv_seal_tqt_slots_kernel<5><<<seal_grid, 256, kEncSmemBytes5, cs>>>(
            batch, step, step_stride, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5);
    } else {
        kv_seal_tqt_slots_kernel<4><<<seal_grid, 256, kEncSmemBytes4, cs>>>(
            batch, step, step_stride, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4);
    }
    check_cuda("kv_seal_tqt_slots");
}

void kv_commit_tqt_steps(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                         uint16_t* k_mu, uint16_t* v_mu,
                         const uint16_t* stage_k, const uint16_t* stage_v, int32_t* sealed_end,
                         const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                         const QsaShapes& s, void* stream, const KvHostPools* host) {
    if (n_steps <= 0 || stage_k == nullptr || stage_v == nullptr || sealed_end == nullptr) return;
    cudaStream_t cs = (cudaStream_t) stream;
    uint8_t* hk = host ? host->k_q4 : nullptr;
    uint8_t* hv = host ? host->v_q4 : nullptr;
    if (k_mu != nullptr || v_mu != nullptr) {
        const dim3 mgrid((unsigned) s.n_head_kv, 2u);
        kv_tqt_mu_steps_kernel<<<mgrid, 256, 0, cs>>>(
            k_mu, v_mu, stage_k, stage_v, step, step_stride, n_steps, (int) s.n_head_kv);
    }
    const dim3 seal_grid((unsigned) (4 * s.n_head_kv), 8u, 1u);
    if (kv_rate == 5) {
        kv_seal_tqt_steps_kernel<5><<<seal_grid, 256, kEncSmemBytes5, cs>>>(
            k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride, n_steps,
            (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5, hk, hv);
    } else {
        kv_seal_tqt_steps_kernel<4><<<seal_grid, 256, kEncSmemBytes4, cs>>>(
            k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride, n_steps,
            (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4, hk, hv);
    }
    kv_tqt_advance_sealed_end_kernel<<<1, 1, 0, cs>>>(sealed_end, step, step_stride, n_steps);
    check_cuda("kv_commit_tqt_steps");
}

void kv_append_tqt_batch(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                         uint16_t* k_mu, uint16_t* v_mu,
                         uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                         const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                         const QsaShapes& s, void* stream,
                         const KvHostPools* host, const KvHostPools* stage_pool) {
    if (T <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    uint8_t* hk = host ? host->k_q4 : nullptr;
    uint8_t* hv = host ? host->v_q4 : nullptr;
    uint8_t* sk = stage_pool ? stage_pool->k_q4 : nullptr;
    uint8_t* sv = stage_pool ? stage_pool->v_q4 : nullptr;
    if (stage_k == nullptr || stage_v == nullptr || sealed_end == nullptr) {
        const dim3 grid((unsigned) (4 * s.n_head_kv), (unsigned) T);
        if (kv_rate == 5) {
            kv_append_tqt_batch_kernel<5><<<grid, 256, kEncSmemBytes5, cs>>>(
                k_tqt, v_tqt, nullptr, nullptr, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5, hk, hv, sk, sv);
        } else {
            kv_append_tqt_batch_kernel<4><<<grid, 256, kEncSmemBytes4, cs>>>(
                k_tqt, v_tqt, nullptr, nullptr, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4, hk, hv, sk, sv);
        }
        check_cuda("kv_append_tqt_batch(direct)");
        return;
    }

    const int64_t pos_end    = pos0 + T;
    const int64_t se         = pos_end & ~((int64_t) kTqtStageBlock - 1);
    const int64_t first_full = (pos0 + kTqtStageBlock - 1) & ~((int64_t) kTqtStageBlock - 1);
    const int64_t stride_f   = (int64_t) s.n_head_kv * 256;
    bool updated_se          = false;

    // 0. Always stash lossless FP16 attention-sink pages 0..3 ([0..kTqtSinkRows)) into stage[128..128+kTqtSinkRows)
    //    using the dedicated sink-only kernel (zero data race on stage[0..127] when n_sink > 128!).
    if (pos0 < kTqtSinkRows) {
        const int64_t sink_end = (pos_end < kTqtSinkRows) ? pos_end : (int64_t) kTqtSinkRows;
        const int64_t n_sink   = sink_end - pos0;
        const dim3 skgrid((unsigned) s.n_head_kv, (unsigned) n_sink, 2u);
        kv_stage_tqt_sink_only_kernel<<<skgrid, 256, 0, cs>>>(
            stage_k, stage_v, pos0, K, V, (int) s.n_head_kv);
    }

    // 1. Prefix partial block (if pos0 is not 64-aligned): hydrate from TQT (+ mu) if b0 was already sealed (live rewind!),
    //    then stage into open half and seal (with mean centering) if block completes.
    if ((pos0 & (kTqtStageBlock - 1)) != 0) {
        const int64_t b0         = pos0 >> 6;
        const int64_t n_exist    = pos0 & (kTqtStageBlock - 1);
        const dim3 hgrid((unsigned) s.n_head_kv, (unsigned) n_exist);
        if (kv_rate == 5) {
            kv_tqt_hydrate_prefix_kernel<5><<<hgrid, 32, 0, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, b0, (int) s.n_head_kv, (int) s.page_size, hk, hv, sk, sv);
        } else {
            kv_tqt_hydrate_prefix_kernel<4><<<hgrid, 32, 0, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, b0, (int) s.n_head_kv, (int) s.page_size, hk, hv, sk, sv);
        }
        const int64_t block_end  = (b0 + 1) << 6;
        const int64_t prefix_end = (pos_end < block_end) ? pos_end : block_end;
        const int64_t n_pref     = prefix_end - pos0;
        const bool is_entire     = (prefix_end == pos_end);
        const dim3 pgrid((unsigned) s.n_head_kv, (unsigned) n_pref, 2u);
        kv_stage_tqt_range_kernel<<<pgrid, 256, 0, cs>>>(
            stage_k, stage_v, is_entire ? sealed_end : nullptr, (int32_t) se, pos0, K, V, (int) s.n_head_kv);
        if (is_entire) updated_se = true;
        if (prefix_end == block_end) {
            if (k_mu != nullptr || v_mu != nullptr) {
                const dim3 mgrid((unsigned) s.n_head_kv, 2u);
                kv_tqt_mu_one_block_kernel<<<mgrid, 256, 0, cs>>>(k_mu, v_mu, stage_k, stage_v, b0, (int) s.n_head_kv);
            }
            const dim3 bgrid((unsigned) (4 * s.n_head_kv), (unsigned) kTqtStageBlock);
            if (kv_rate == 5) {
                kv_seal_tqt_one_block_kernel<5><<<bgrid, 256, kEncSmemBytes5, cs>>>(
                    k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, b0, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5, hk, hv, sk, sv);
            } else {
                kv_seal_tqt_one_block_kernel<4><<<bgrid, 256, kEncSmemBytes4, cs>>>(
                    k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, b0, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4, hk, hv, sk, sv);
            }
        }
    }

    // 2. Interior full 64-token blocks: compute per-block mean k_mu/v_mu, then encode centered residuals directly from FP32 K/V.
    if (se > first_full) {
        const int64_t n_full = se - first_full;
        const int64_t n_blks = n_full >> 6;
        const int64_t off_t  = first_full - pos0;
        if (k_mu != nullptr || v_mu != nullptr) {
            const dim3 mgrid((unsigned) s.n_head_kv, (unsigned) n_blks, 2u);
            kv_tqt_mu_batch_kernel<<<mgrid, 256, 0, cs>>>(
                k_mu, v_mu, K + off_t * stride_f, V + off_t * stride_f, first_full >> 6, (int) s.n_head_kv);
        }
        const dim3 grid((unsigned) (4 * s.n_head_kv), (unsigned) n_full);
        if (kv_rate == 5) {
            kv_append_tqt_batch_kernel<5><<<grid, 256, kEncSmemBytes5, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, page_table, first_full, K + off_t * stride_f, V + off_t * stride_f,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5, hk, hv, sk, sv);
        } else {
            kv_append_tqt_batch_kernel<4><<<grid, 256, kEncSmemBytes4, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, page_table, first_full, K + off_t * stride_f, V + off_t * stride_f,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4, hk, hv, sk, sv);
        }
    }

    // 3. Trailing open partial block (< 64 tokens): stage into FP16 open-page buffer and publish `*sealed_end`.
    const int64_t tail_start = (pos0 > se) ? pos0 : se;
    if (tail_start >= first_full && tail_start < pos_end) {
        const int64_t n_tail = pos_end - tail_start;
        const int64_t off_t  = tail_start - pos0;
        const dim3 tgrid((unsigned) s.n_head_kv, (unsigned) n_tail, 2u);
        kv_stage_tqt_range_kernel<<<tgrid, 256, 0, cs>>>(
            stage_k, stage_v, sealed_end, (int32_t) se, tail_start,
            K + off_t * stride_f, V + off_t * stride_f, (int) s.n_head_kv);
        updated_se = true;
    }

    if (!updated_se) {
        tqt_set_sealed_end_kernel<<<1, 1, 0, cs>>>(sealed_end, (int32_t) se);
    }
    check_cuda("kv_append_tqt_batch(staged)");
}

void kv_gather_tqt_step(int kv_rate, const uint8_t* k_tqt, const uint8_t* v_tqt,
                        const uint16_t* k_mu, const uint16_t* v_mu,
                        const uint16_t* stage_k, const uint16_t* stage_v, const int32_t* sealed_end,
                        const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                        const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((max_ids + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    if (kv_rate == 5) {
        kv_gather_tqt_kernel<5><<<grid, block, 0, (cudaStream_t) stream>>>(
            k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, ids, step, (int) max_ids,
            (int) s.n_head_kv, (int) s.page_size, k_scratch, v_scratch);
    } else {
        kv_gather_tqt_kernel<4><<<grid, block, 0, (cudaStream_t) stream>>>(
            k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, ids, step, (int) max_ids,
            (int) s.n_head_kv, (int) s.page_size, k_scratch, v_scratch);
    }
    check_cuda("kv_gather_tqt_step");
}

void tqt_decode_rows_cuda(int kv_rate, const uint8_t* src_packed, float* dst_f32, int64_t n_rows_256, void* stream) {
    if (n_rows_256 <= 0) return;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_rows_256 + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    if (kv_rate == 5) {
        tqt_decode_rows_kernel<5><<<grid, block, 0, (cudaStream_t) stream>>>(src_packed, dst_f32, n_rows_256);
    } else {
        tqt_decode_rows_kernel<4><<<grid, block, 0, (cudaStream_t) stream>>>(src_packed, dst_f32, n_rows_256);
    }
    check_cuda("tqt_decode_rows");
}

}  // namespace haro::kernels

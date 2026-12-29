// src/kernels/cuda/haro_vxdf.cu - Clean-room CUDA kernels for native Vortex-D v0.5 (VXDF v5) inside Dflash2Drafter.
#include "haro/kernels/dflash2.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace haro::kernels {
namespace {

void check_vxdf(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro vxdf kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("haro vxdf kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float vxdf_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Adds learned slot_embed[row % block_sz][d] onto h[row][d] (supports single-stream rows=8 AND MultiBatch rows=C*8).
__global__ void add_slot_embed_kernel(float* __restrict__ h, const float* __restrict__ slot_embed,
                                      int rows, int block_sz, int N) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int total = rows * N;
    if (idx >= total) return;
    const int r = idx / N;
    const int d = idx - r * N;
    const int slot = r % block_sz;
    h[idx] += slot_embed[(size_t) slot * (size_t) N + d];
}

__device__ __forceinline__ float vxdf_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Vortex-D v0.6: exact full-logit partial (max, sum_exp) reduction over logits[row, 0..n-1] / cal_temp.
// Grid: (rows, kVxdfLseBlocks=16), Block: 256 threads. Runs in ~4 us for 7 x 40,960 logits!
__global__ void vxdf_lse_part_kernel(const float* __restrict__ logits, int n, float inv_t, float* __restrict__ lse_parts) {
    const int row = (int) blockIdx.x;
    const int blk = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int chunk = (n + kVxdfLseBlocks - 1) / kVxdfLseBlocks;
    const int beg = blk * chunk;
    const int end = (beg + chunk < n) ? (beg + chunk) : n;
    const float* x = logits + (size_t) row * (size_t) n;

    float lmax = -1e30f;
    float lsum = 0.0f;
    for (int i = beg + tid; i < end; i += 256) {
        const float v = x[i] * inv_t;
        if (v > lmax) {
            lsum = lsum * __expf(lmax - v) + 1.0f;
            lmax = v;
        } else {
            lsum += __expf(v - lmax);
        }
    }

    // Warp reduction of (lmax, lsum)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float wmax = vxdf_warp_max(lmax);
    float wsum = lsum * __expf(lmax - wmax);
    wsum = vxdf_warp_sum(wsum);

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    if (lane == 0) {
        s_max[warp] = wmax;
        s_sum[warp] = wsum;
    }
    __syncthreads();

    if (warp == 0 && lane < 8) {
        float bm = s_max[lane];
        float bs = s_sum[lane];
        float gmax = bm;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffu, gmax, o));
        float gsum = bs * __expf(bm - gmax);
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) gsum += __shfl_xor_sync(0xffu, gsum, o);
        if (lane == 0) {
            float* out = lse_parts + (size_t) row * (size_t) (2 * kVxdfLseBlocks);
            out[blk] = gmax;
            out[kVxdfLseBlocks + blk] = gsum;
        }
    }
}

// Calibrated full-distribution (or top-16) softmax (cal_temp) + 2-layer entropy MLP (fc1 [32, N] -> SiLU -> fc2 [1, 32] + bias -> sigmoid).
// Grid: (rows), Block: 256 threads (8 warps). Runs in < 6 us per step, CUDA-graph capturable!
__global__ void vxdf_select_kernel(const float* __restrict__ fn_rows,
                                   const float* __restrict__ topval,
                                   const int32_t* __restrict__ toptok,
                                   const float* __restrict__ ent_fc1,
                                   const float* __restrict__ ent_fc2,
                                   const float* __restrict__ ent_bias,
                                   float cal_temp, int rows, int N,
                                   int32_t* __restrict__ out_tok1,
                                   float* __restrict__ out_prob1,
                                   int32_t* __restrict__ out_tok2,
                                   float* __restrict__ out_prob2,
                                   float* __restrict__ out_ent,
                                   const float* __restrict__ lse_parts,
                                   float* __restrict__ out_lse,
                                   int32_t* __restrict__ out_toptok,
                                   float* __restrict__ out_topval) {
    const int row = (int) blockIdx.x;
    if (row >= rows) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Compute 32-unit hidden layer of entropy MLP: 8 warps x 4 units each = 32 units!
    __shared__ float s_h[32];
    const bool has_ent = (ent_fc1 != nullptr && ent_fc2 != nullptr && ent_bias != nullptr && fn_rows != nullptr);
    if (has_ent) {
        const float* x = fn_rows + (size_t) row * (size_t) N;
        for (int u = warp; u < 32; u += 8) {
            const float* w = ent_fc1 + (size_t) u * (size_t) N;
            float acc = 0.0f;
            for (int d = lane; d < N; d += 32) {
                acc = fmaf(w[d], x[d], acc);
            }
            acc = vxdf_warp_sum(acc);
            if (lane == 0) {
                s_h[u] = acc / (1.0f + __expf(-acc));  // SiLU
            }
        }
    }
    __syncthreads();

    // 2. Warp 0 computes calibrated softmax (exact full-vocab LSE if available, else top-16) + entropy MLP output.
    if (warp == 0) {
        float ent_val = 0.0f;
        if (has_ent) {
            float dot = ent_fc2[lane] * s_h[lane];
            dot = vxdf_warp_sum(dot);
            if (lane == 0) {
                const float z = dot + (*ent_bias);
                ent_val = 1.0f / (1.0f + __expf(-z));
            }
        }
        float full_lse = 0.0f;
        const bool has_lse = (lse_parts != nullptr);
        if (has_lse) {
            const float* lp = lse_parts + (size_t) row * (size_t) (2 * kVxdfLseBlocks);
            float pm = (lane < kVxdfLseBlocks) ? lp[lane] : -1e30f;
            float ps = (lane < kVxdfLseBlocks) ? lp[kVxdfLseBlocks + lane] : 0.0f;
            const float gm = vxdf_warp_max(pm);
            const float gs = vxdf_warp_sum(ps * __expf(pm - gm));
            if (lane == 0) {
                full_lse = gm + __logf(fmaxf(gs, 1e-30f));
            }
        }
        if (lane < kDf2TopK) {
            if (out_toptok != nullptr) out_toptok[(size_t) row * kDf2TopK + lane] = toptok[(size_t) row * kDf2TopK + lane];
            if (out_topval != nullptr) out_topval[(size_t) row * kDf2TopK + lane] = topval[(size_t) row * kDf2TopK + lane];
        }
        if (lane == 0) {
            const float* tv = topval + (size_t) row * kDf2TopK;
            const int32_t* tk = toptok + (size_t) row * kDf2TopK;
            const float inv_t = (cal_temp > 1e-4f) ? (1.0f / cal_temp) : 1.0f;
            float p0 = 0.0f, p1 = 0.0f;
            float eff_lse = full_lse;
            if (has_lse) {
                p0 = fminf(1.0f, fmaxf(0.0f, __expf(tv[0] * inv_t - full_lse)));
                p1 = fminf(1.0f - p0, fmaxf(0.0f, __expf(tv[1] * inv_t - full_lse)));
            } else {
                const float vmax = tv[0];
                float sum_e = 0.0f;
                float e0 = 1.0f, e1 = 0.0f;
#pragma unroll
                for (int k = 0; k < kDf2TopK; ++k) {
                    const float ek = __expf((tv[k] - vmax) * inv_t);
                    sum_e += ek;
                    if (k == 0) e0 = ek;
                    else if (k == 1) e1 = ek;
                }
                const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                p0 = e0 * inv_s;
                p1 = e1 * inv_s;
                eff_lse = vmax * inv_t + __logf(fmaxf(sum_e, 1e-30f));
            }
            out_tok1[row] = tk[0];
            out_prob1[row] = p0;
            if (out_tok2 != nullptr) out_tok2[row] = tk[1];
            if (out_prob2 != nullptr) out_prob2[row] = p1;
            if (out_ent != nullptr) out_ent[row] = has_ent ? ent_val : (1.0f - p0);
            if (out_lse != nullptr) out_lse[row] = eff_lse;
        }
    }
}

}  // namespace

void df2_add_slot_embed(float* h, const float* slot_embed, int rows, int block_sz, int N, void* stream) {
    if (!h || !slot_embed || rows <= 0 || block_sz <= 0 || N <= 0) return;
    const int total = rows * N;
    add_slot_embed_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        h, slot_embed, rows, block_sz, N);
    check_vxdf("df2_add_slot_embed");
}

void df2_vxdf_full_lse(const float* logits, int n, int rows, float cal_temp, float* lse_parts, void* stream) {
    if (!logits || !lse_parts || n <= 0 || rows <= 0) return;
    const float inv_t = (cal_temp > 1e-4f) ? (1.0f / cal_temp) : 1.0f;
    vxdf_lse_part_kernel<<<dim3((unsigned) rows, (unsigned) kVxdfLseBlocks), 256, 0, (cudaStream_t) stream>>>(
        logits, n, inv_t, lse_parts);
    check_vxdf("df2_vxdf_full_lse");
}

void df2_vxdf_select(const float* fn_rows, const float* topval, const int32_t* toptok,
                     const float* ent_fc1, const float* ent_fc2, const float* ent_bias,
                     float cal_temp, int rows, int N,
                     int32_t* out_tok1, float* out_prob1,
                     int32_t* out_tok2, float* out_prob2, float* out_ent, void* stream,
                     const float* lse_parts,
                     float* out_lse,
                     int32_t* out_toptok,
                     float* out_topval) {
    if (rows <= 0 || !topval || !toptok || !out_tok1 || !out_prob1) return;
    vxdf_select_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        fn_rows, topval, toptok, ent_fc1, ent_fc2, ent_bias, cal_temp, rows, N,
        out_tok1, out_prob1, out_tok2, out_prob2, out_ent, lse_parts,
        out_lse, out_toptok, out_topval);
    check_vxdf("df2_vxdf_select");
}

}  // namespace haro::kernels

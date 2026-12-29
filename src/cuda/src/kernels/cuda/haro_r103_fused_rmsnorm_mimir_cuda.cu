// haro_r103_fused_rmsnorm_mimir_cuda.cu - Laptop r103:
//   1. RI-442 1-warp/row vectorized float4 fused Residual + (optional Mimir delta) + RMSNorm (0 spills, 0 smem, 0 barriers)
//   2. Live 10M Mimir v2 HMPJ v1 projection (d=64 -> 2048, FP16/FP32 proj_up @ e_t * gate) right before lm_head (0 spills)

#include "haro/kernels/haro_r103_fused_rmsnorm_mimir.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace haro::kernels {
namespace {

std::atomic<bool> g_fused_res_rmsnorm_on{false};
std::atomic<uint64_t> g_fused_res_rmsnorm_calls{0};

__device__ __forceinline__ float r103_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ bool r103_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// RI-442: 1 warp per row (4 warps/block = 128 threads), 0 shared memory, 0 __syncthreads(),
// vectorized float4 loads/stores, exact FP32 accumulation, optional fused residual + optional Mimir delta.
// Supports exact in-place alias (`out == x`).
template<bool kGroupedGamma, bool kHasRes, bool kHasDelta>
__global__ __launch_bounds__(128) void haro_r103_fused_res_mimir_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ delta,
    float gate,
    const float* __restrict__ w,
    float* __restrict__ res_out,
    float* __restrict__ out,
    int64_t n_rows,
    int64_t n_rows_per_tok,
    int64_t n_cols,
    float eps) {
    const int lane = threadIdx.x & 31;
    const int64_t row = (static_cast<int64_t>(blockIdx.x) << 2) + (threadIdx.x >> 5);
    if (row >= n_rows) return;

    const float* rx = x + row * n_cols;
    const float* rr = kHasRes ? (res + row * n_cols) : nullptr;
    const float* rd = kHasDelta ? (delta + row * n_cols) : nullptr;
    float* rro = (kHasRes && res_out != nullptr) ? (res_out + row * n_cols) : nullptr;
    float* ro = out + row * n_cols;
    const float* rw = nullptr;
    if (w != nullptr) {
        rw = kGroupedGamma ? (w + (row % n_rows_per_tok) * n_cols) : w;
    }

    const bool vec4_ok = ((n_cols & 3) == 0) &&
                         r103_aligned16(rx) && r103_aligned16(ro) &&
                         (!w || r103_aligned16(rw)) &&
                         (!kHasRes || r103_aligned16(rr)) &&
                         (!kHasDelta || r103_aligned16(rd)) &&
                         (!rro || r103_aligned16(rro));

    float acc = 0.0f;
    if (vec4_ok) {
        const int64_t n4 = n_cols >> 2;
        const float4* rx4 = reinterpret_cast<const float4*>(rx);
        const float4* rr4 = reinterpret_cast<const float4*>(rr);
        const float4* rd4 = reinterpret_cast<const float4*>(rd);
        float4* rro4 = reinterpret_cast<float4*>(rro);
        for (int64_t c4 = lane; c4 < n4; c4 += 32) {
            float4 v = rx4[c4];
            if constexpr (kHasRes) {
                const float4 rv = rr4[c4];
                v.x += rv.x;
                v.y += rv.y;
                v.z += rv.z;
                v.w += rv.w;
            }
            if constexpr (kHasDelta) {
                const float4 dv = rd4[c4];
                v.x = fmaf(gate, dv.x, v.x);
                v.y = fmaf(gate, dv.y, v.y);
                v.z = fmaf(gate, dv.z, v.z);
                v.w = fmaf(gate, dv.w, v.w);
            }
            if (rro4 != nullptr) {
                rro4[c4] = v;
            }
            acc = fmaf(v.x, v.x, acc);
            acc = fmaf(v.y, v.y, acc);
            acc = fmaf(v.z, v.z, acc);
            acc = fmaf(v.w, v.w, acc);
        }
    } else {
        for (int64_t c = lane; c < n_cols; c += 32) {
            float v = rx[c];
            if constexpr (kHasRes) v += rr[c];
            if constexpr (kHasDelta) v = fmaf(gate, rd[c], v);
            if (rro != nullptr) rro[c] = v;
            acc = fmaf(v, v, acc);
        }
    }

    const float sum_sq = r103_warp_sum(acc);
    const float inv = rsqrtf(sum_sq * (1.0f / static_cast<float>(n_cols)) + eps);

    if (vec4_ok) {
        const int64_t n4 = n_cols >> 2;
        const float4* rx4 = reinterpret_cast<const float4*>(rx);
        const float4* rr4 = reinterpret_cast<const float4*>(rr);
        const float4* rd4 = reinterpret_cast<const float4*>(rd);
        const float4* rw4 = reinterpret_cast<const float4*>(rw);
        float4* ro4 = reinterpret_cast<float4*>(ro);
        const bool reuse_rro = (rro != nullptr);
        const float4* rro4 = reinterpret_cast<const float4*>(rro);
        for (int64_t c4 = lane; c4 < n4; c4 += 32) {
            float4 v;
            if (reuse_rro) {
                v = rro4[c4];
            } else {
                v = rx4[c4];
                if constexpr (kHasRes) {
                    const float4 rv = rr4[c4];
                    v.x += rv.x;
                    v.y += rv.y;
                    v.z += rv.z;
                    v.w += rv.w;
                }
                if constexpr (kHasDelta) {
                    const float4 dv = rd4[c4];
                    v.x = fmaf(gate, dv.x, v.x);
                    v.y = fmaf(gate, dv.y, v.y);
                    v.z = fmaf(gate, dv.z, v.z);
                    v.w = fmaf(gate, dv.w, v.w);
                }
            }
            if (rw4 != nullptr) {
                const float4 wv = rw4[c4];
                v.x = (v.x * inv) * wv.x;
                v.y = (v.y * inv) * wv.y;
                v.z = (v.z * inv) * wv.z;
                v.w = (v.w * inv) * wv.w;
            } else {
                v.x *= inv;
                v.y *= inv;
                v.z *= inv;
                v.w *= inv;
            }
            ro4[c4] = v;
        }
    } else {
        for (int64_t c = lane; c < n_cols; c += 32) {
            float v;
            if (rro != nullptr) {
                v = rro[c];
            } else {
                v = rx[c];
                if constexpr (kHasRes) v += rr[c];
                if constexpr (kHasDelta) v = fmaf(gate, rd[c], v);
            }
            ro[c] = (rw != nullptr) ? ((v * inv) * rw[c]) : (v * inv);
        }
    }
}

// Coalesced warp-per-output-row Mimir v2 projection:
//   head_mixed[t, d] += gate * dot(proj_up[d, 0..dim_e), eng_stage[row_offset + t, 0..dim_e))
// 4 warps/block (128 threads), each warp handles 8 rows -> 32 output dims/block (64 blocks for d=2048).
// For dim_e == 64 FP16: lane l reads ONE coalesced half2 (128 B contiguous cache line per row!).
__global__ __launch_bounds__(128) void haro_r103_mimir_proj_add_f16_kernel(
    float* __restrict__ head_mixed,
    const half* __restrict__ proj_up,
    const float* __restrict__ eng_stage,
    const uint8_t* __restrict__ hit_mask,
    float gate,
    uint32_t hidden,
    uint32_t dim_e,
    int row_offset,
    float* __restrict__ d_delta_sq_sum,
    uint32_t* __restrict__ d_applied_cnt) {
    const int t = static_cast<int>(blockIdx.y);
    const int src_t = row_offset + t;
    if (hit_mask[src_t] == 0u) return;

    __shared__ float se[64];
    __shared__ float w_sq[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < static_cast<int>(dim_e)) {
        se[tid] = eng_stage[static_cast<size_t>(src_t) * dim_e + tid];
    }
    __syncthreads();

    if (blockIdx.x == 0 && tid == 0 && d_applied_cnt != nullptr) {
        atomicAdd(d_applied_cnt, 1u);
    }

    float my_sq = 0.0f;
    float* row_out = head_mixed + static_cast<size_t>(t) * hidden;
    const uint32_t d_base = blockIdx.x * 32u + static_cast<uint32_t>(warp);
    const uint32_t half_dim = dim_e >> 1;

    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t d = d_base + (r << 2);
        if (d >= hidden) continue;
        const half2* prow = reinterpret_cast<const half2*>(proj_up + static_cast<size_t>(d) * dim_e);
        float acc = 0.0f;
        for (uint32_t j = static_cast<uint32_t>(lane); j < half_dim; j += 32u) {
            const float2 pf = __half22float2(prow[j]);
            const uint32_t j2 = j << 1;
            acc = fmaf(pf.x, se[j2], acc);
            acc = fmaf(pf.y, se[j2 + 1u], acc);
        }
        acc = r103_warp_sum(acc);
        if (lane == 0) {
            const float delta = gate * acc;
            row_out[d] += delta;
            my_sq = fmaf(delta, delta, my_sq);
        }
    }

    if (d_delta_sq_sum != nullptr) {
        if (lane == 0) w_sq[warp] = my_sq;
        __syncthreads();
        if (tid == 0) {
            const float blk_sq = w_sq[0] + w_sq[1] + w_sq[2] + w_sq[3];
            if (blk_sq > 0.0f) atomicAdd(d_delta_sq_sum, blk_sq);
        }
    }
}

__global__ __launch_bounds__(128) void haro_r103_mimir_proj_add_f32_kernel(
    float* __restrict__ head_mixed,
    const float* __restrict__ proj_up,
    const float* __restrict__ eng_stage,
    const uint8_t* __restrict__ hit_mask,
    float gate,
    uint32_t hidden,
    uint32_t dim_e,
    int row_offset,
    float* __restrict__ d_delta_sq_sum,
    uint32_t* __restrict__ d_applied_cnt) {
    const int t = static_cast<int>(blockIdx.y);
    const int src_t = row_offset + t;
    if (hit_mask[src_t] == 0u) return;

    __shared__ float se[64];
    __shared__ float w_sq[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < static_cast<int>(dim_e)) {
        se[tid] = eng_stage[static_cast<size_t>(src_t) * dim_e + tid];
    }
    __syncthreads();

    if (blockIdx.x == 0 && tid == 0 && d_applied_cnt != nullptr) {
        atomicAdd(d_applied_cnt, 1u);
    }

    float my_sq = 0.0f;
    float* row_out = head_mixed + static_cast<size_t>(t) * hidden;
    const uint32_t d_base = blockIdx.x * 32u + static_cast<uint32_t>(warp);

    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        const uint32_t d = d_base + (r << 2);
        if (d >= hidden) continue;
        const float* prow = proj_up + static_cast<size_t>(d) * dim_e;
        float acc = 0.0f;
        for (uint32_t j = static_cast<uint32_t>(lane); j < dim_e; j += 32u) {
            acc = fmaf(prow[j], se[j], acc);
        }
        acc = r103_warp_sum(acc);
        if (lane == 0) {
            const float delta = gate * acc;
            row_out[d] += delta;
            my_sq = fmaf(delta, delta, my_sq);
        }
    }

    if (d_delta_sq_sum != nullptr) {
        if (lane == 0) w_sq[warp] = my_sq;
        __syncthreads();
        if (tid == 0) {
            const float blk_sq = w_sq[0] + w_sq[1] + w_sq[2] + w_sq[3];
            if (blk_sq > 0.0f) atomicAdd(d_delta_sq_sum, blk_sq);
        }
    }
}

}  // namespace

void haro_r103_fused_res_rmsnorm_set(bool enabled) noexcept {
    g_fused_res_rmsnorm_on.store(enabled, std::memory_order_relaxed);
}

bool haro_r103_fused_res_rmsnorm_enabled() noexcept {
    return g_fused_res_rmsnorm_on.load(std::memory_order_relaxed);
}

uint64_t haro_r103_fused_res_rmsnorm_calls() noexcept {
    return g_fused_res_rmsnorm_calls.load(std::memory_order_relaxed);
}

void haro_r103_fused_res_rmsnorm_reset_calls() noexcept {
    g_fused_res_rmsnorm_calls.store(0u, std::memory_order_relaxed);
}

void haro_r103_fused_res_mimir_rmsnorm_f32(const float* x,
                                           const float* res_opt,
                                           const float* delta_opt,
                                           float gate,
                                           const float* w_opt,
                                           float* res_out_opt,
                                           float* out,
                                           int64_t n_rows,
                                           int64_t n_cols,
                                           float eps,
                                           void* stream) {
    if (n_rows <= 0 || n_cols <= 0 || x == nullptr || out == nullptr) return;
    g_fused_res_rmsnorm_calls.fetch_add(1u, std::memory_order_relaxed);
    const unsigned grid = static_cast<unsigned>((n_rows + 3) >> 2);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool has_res = (res_opt != nullptr);
    const bool has_delta = (delta_opt != nullptr && gate != 0.0f);
    if (!has_res && !has_delta) {
        haro_r103_fused_res_mimir_rmsnorm_f32_kernel<false, false, false><<<grid, 128, 0, cs>>>(
            x, nullptr, nullptr, 0.0f, w_opt, nullptr, out, n_rows, n_rows, n_cols, eps);
    } else if (has_res && !has_delta) {
        haro_r103_fused_res_mimir_rmsnorm_f32_kernel<false, true, false><<<grid, 128, 0, cs>>>(
            x, res_opt, nullptr, 0.0f, w_opt, res_out_opt, out, n_rows, n_rows, n_cols, eps);
    } else if (!has_res && has_delta) {
        haro_r103_fused_res_mimir_rmsnorm_f32_kernel<false, false, true><<<grid, 128, 0, cs>>>(
            x, nullptr, delta_opt, gate, w_opt, nullptr, out, n_rows, n_rows, n_cols, eps);
    } else {
        haro_r103_fused_res_mimir_rmsnorm_f32_kernel<false, true, true><<<grid, 128, 0, cs>>>(
            x, res_opt, delta_opt, gate, w_opt, res_out_opt, out, n_rows, n_rows, n_cols, eps);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro_r103_fused_res_mimir_rmsnorm_f32 launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void haro_r103_rmsnorm_weighted_f32(const float* x,
                                    const float* w,
                                    float* out,
                                    int64_t n_rows,
                                    int64_t n_cols,
                                    float eps,
                                    void* stream) {
    haro_r103_fused_res_mimir_rmsnorm_f32(x, nullptr, nullptr, 0.0f, w, nullptr, out, n_rows, n_cols, eps, stream);
}

void haro_r103_rmsnorm_weighted_grouped_f32(const float* x,
                                            const float* gamma,
                                            float* out,
                                            int64_t n_rows_per_tok,
                                            int64_t n_tok,
                                            int64_t n_cols,
                                            float eps,
                                            void* stream) {
    const int64_t total_rows = n_rows_per_tok * n_tok;
    if (total_rows <= 0 || n_rows_per_tok <= 0 || n_cols <= 0 || x == nullptr || out == nullptr) return;
    g_fused_res_rmsnorm_calls.fetch_add(1u, std::memory_order_relaxed);
    const unsigned grid = static_cast<unsigned>((total_rows + 3) >> 2);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    haro_r103_fused_res_mimir_rmsnorm_f32_kernel<true, false, false><<<grid, 128, 0, cs>>>(
        x, nullptr, nullptr, 0.0f, gamma, nullptr, out, total_rows, n_rows_per_tok, n_cols, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro_r103_rmsnorm_weighted_grouped_f32 launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool haro_r103_mimir_proj_add_launch(float* d_head_mixed,
                                     const void* d_proj_up,
                                     uint32_t proj_dtype,
                                     const float* d_eng_stage,
                                     const uint8_t* d_hit_mask,
                                     float gate,
                                     uint32_t hidden,
                                     uint32_t dim_e,
                                     int n_tok,
                                     int row_offset,
                                     float* d_delta_sq_sum_opt,
                                     uint32_t* d_applied_cnt_opt,
                                     void* stream) noexcept {
    if (gate == 0.0f || d_head_mixed == nullptr || d_proj_up == nullptr ||
        d_eng_stage == nullptr || d_hit_mask == nullptr ||
        hidden == 0u || dim_e == 0u || dim_e > 64u || n_tok <= 0) {
        return false;
    }
    const dim3 grid((hidden + 31u) / 32u, static_cast<unsigned>(n_tok), 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (proj_dtype == 1u && (dim_e & 1u) == 0u) {
        haro_r103_mimir_proj_add_f16_kernel<<<grid, 128u, 0u, cs>>>(
            d_head_mixed,
            static_cast<const half*>(d_proj_up),
            d_eng_stage,
            d_hit_mask,
            gate,
            hidden,
            dim_e,
            row_offset,
            d_delta_sq_sum_opt,
            d_applied_cnt_opt);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    if (proj_dtype == 2u) {
        haro_r103_mimir_proj_add_f32_kernel<<<grid, 128u, 0u, cs>>>(
            d_head_mixed,
            static_cast<const float*>(d_proj_up),
            d_eng_stage,
            d_hit_mask,
            gate,
            hidden,
            dim_e,
            row_offset,
            d_delta_sq_sum_opt,
            d_applied_cnt_opt);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    return false;
}

}  // namespace haro::kernels

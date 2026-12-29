// haro_r99_fp8_lmhead_cuda.cu - RI-425 sm_89 Rowwise FP8 e4m3 lm_head + RI-428 Bloom Probe Anchor.
// Strictly 0-spill sm_89 kernels (0 stack, 0 local, 0 LDL, 0 STL).

#include "haro/kernels/haro_r99_fp8_lmhead.hpp"

#ifndef HARO_ENABLE_CUDA_RUNTIME
#define HARO_ENABLE_CUDA_RUNTIME 1
#endif
#include "haro/core/haro_engram_bloom.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace haro::kernels {

namespace {

std::atomic<bool> g_fp8_lmhead_cli{false};

__device__ __forceinline__ float warp_max_abs(float v) {
    v = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        v = fmaxf(v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_byte(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s);
#else
    // Software fallback only compiled for non-sm_89 paths; sm_89 uses native hardware cvt.
    const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t raw2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    const __half2 h2 = __half2(hraw);
    return __half22float2(h2);
#else
    const __half2_raw hraw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    const __half2 h2 = __half2(hraw);
    return __half22float2(h2);
#endif
}

// 1 warp per vocabulary row: converts BF16 (src_type=30) or F16 (src_type=1) -> FP8 e4m3 + float scale
template <bool IS_BF16>
__global__ void haro_r99_fp8_lmhead_convert_16b_kernel(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int n_in,
    int n_out) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= n_out) return;

    const uint16_t* row_src = src + static_cast<size_t>(warp_id) * static_cast<size_t>(n_in);
    uint8_t* row_dst = dst_fp8 + static_cast<size_t>(warp_id) * static_cast<size_t>(n_in);

    float amax = 0.0f;
    for (int k = lane; k < n_in; k += 32) {
        const uint16_t bits = row_src[k];
        float v;
        if constexpr (IS_BF16) {
            v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
        } else {
            v = __half2float(*reinterpret_cast<const __half*>(&bits));
        }
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_max_abs(amax);

    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) {
        dst_scale[warp_id] = (amax > 0.0f) ? scale : 0.0f;
    }

    for (int k = lane; k < n_in; k += 32) {
        const uint16_t bits = row_src[k];
        float v;
        if constexpr (IS_BF16) {
            v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
        } else {
            v = __half2float(*reinterpret_cast<const __half*>(&bits));
        }
        row_dst[k] = f32_to_e4m3_byte(v * inv_scale);
    }
}

// 1 warp per vocabulary row: converts GGML Q8_0 (34 B per 32 vals) -> FP8 e4m3 + float scale
__global__ void haro_r99_fp8_lmhead_convert_q8_0_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int n_in,
    int n_out) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= n_out) return;

    const int n_blocks = n_in >> 5;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
    const uint8_t* row_src = src + static_cast<size_t>(warp_id) * row_bytes;
    uint8_t* row_dst = dst_fp8 + static_cast<size_t>(warp_id) * static_cast<size_t>(n_in);

    float amax = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_src + static_cast<size_t>(b) * 34u;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const int8_t q = static_cast<int8_t>(blk[2 + lane]);
        amax = fmaxf(amax, fabsf(d * static_cast<float>(q)));
    }
    amax = warp_max_abs(amax);

    const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) {
        dst_scale[warp_id] = (amax > 0.0f) ? scale : 0.0f;
    }

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_src + static_cast<size_t>(b) * 34u;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        const int8_t q = static_cast<int8_t>(blk[2 + lane]);
        row_dst[(b << 5) + lane] = f32_to_e4m3_byte(d * static_cast<float>(q) * inv_scale);
    }
}

// 0-spill sm_89 rowwise FP8 e4m3 GEMV/GEMM kernel.
// 1 warp per vocabulary row, vectorized 16-byte (uint4 = 16 fp8 weights) loads.
template <int COLS>
__global__ void haro_r99_fp8_lmhead_gemv_kernel(
    const uint8_t* __restrict__ fp8_w,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int n_in,
    int n_out) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n_out) return;

    const int n_vec = n_in >> 4;  // 16 FP8 weights per uint4
    const uint4* w_row = reinterpret_cast<const uint4*>(
        fp8_w + static_cast<size_t>(row) * static_cast<size_t>(n_in));

    float acc[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) acc[c] = 0.0f;

    for (int v = lane; v < n_vec; v += 32) {
        const uint4 w4 = w_row[v];
        const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
        const int k_base = v << 4;

        float2 wf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wf[i * 2 + 0] = e4m3x2_to_f32x2(static_cast<uint16_t>(words[i] & 0xFFFFu));
            wf[i * 2 + 1] = e4m3x2_to_f32x2(static_cast<uint16_t>(words[i] >> 16));
        }

        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float4* x4 = reinterpret_cast<const float4*>(
                x + static_cast<size_t>(c) * static_cast<size_t>(n_in) + k_base);
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xv = x4[i];
                const float2 a = wf[i * 2 + 0];
                const float2 b = wf[i * 2 + 1];
                sum = fmaf(a.x, xv.x, sum);
                sum = fmaf(a.y, xv.y, sum);
                sum = fmaf(b.x, xv.z, sum);
                sum = fmaf(b.y, xv.w, sum);
            }
            acc[c] += sum;
        }
    }

    const float sc = row_scales[row];
    #pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float dot = warp_sum_f32(acc[c]) * sc;
        if (lane == 0) {
            logits[static_cast<size_t>(c) * static_cast<size_t>(n_out) + static_cast<size_t>(row)] = dot;
        }
    }
}

}  // namespace

std::string Fp8LmHeadStats::format_stats_kv() const {
    char buf[320];
    std::snprintf(
        buf, sizeof(buf),
        "fp8_lmhead_enabled=%d fp8_lmhead_active=%d fp8_lmhead_skipped_smaller=%d "
        "fp8_lmhead_src_type=%s fp8_lmhead_orig_mib=%.2f fp8_lmhead_mib=%.2f "
        "fp8_lmhead_vram_saved_mib=%.2f",
        enabled ? 1 : 0,
        active ? 1 : 0,
        skipped_smaller ? 1 : 0,
        src_type ? src_type : "none",
        static_cast<double>(orig_bytes) / 1048576.0,
        static_cast<double>(fp8_bytes) / 1048576.0,
        static_cast<double>(vram_saved_bytes) / 1048576.0);
    return std::string(buf);
}

bool fp8_lmhead_env_enabled() noexcept {
    const char* v = std::getenv("HARO_FP8_LMHEAD");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

void fp8_lmhead_set_cli_enabled(bool on) noexcept {
    g_fp8_lmhead_cli.store(on, std::memory_order_relaxed);
}

bool fp8_lmhead_enabled() noexcept {
    return g_fp8_lmhead_cli.load(std::memory_order_relaxed) || fp8_lmhead_env_enabled();
}

bool fp8_lmhead_convert_device(int ggml_type,
                               const void* src_weights,
                               uint8_t* dst_fp8,
                               float* dst_scale,
                               int n_in,
                               int n_out,
                               void* stream) noexcept {
    if (src_weights == nullptr || dst_fp8 == nullptr || dst_scale == nullptr || n_in <= 0 || n_out <= 0) {
        return false;
    }
    const int threads = 256;
    const int warps_per_block = threads >> 5;
    const int blocks = (n_out + warps_per_block - 1) / warps_per_block;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (ggml_type == 30) {
        haro_r99_fp8_lmhead_convert_16b_kernel<true><<<blocks, threads, 0, cs>>>(
            static_cast<const uint16_t*>(src_weights), dst_fp8, dst_scale, n_in, n_out);
    } else if (ggml_type == 1) {
        haro_r99_fp8_lmhead_convert_16b_kernel<false><<<blocks, threads, 0, cs>>>(
            static_cast<const uint16_t*>(src_weights), dst_fp8, dst_scale, n_in, n_out);
    } else if (ggml_type == 8 && (n_in & 31) == 0) {
        haro_r99_fp8_lmhead_convert_q8_0_kernel<<<blocks, threads, 0, cs>>>(
            static_cast<const uint8_t*>(src_weights), dst_fp8, dst_scale, n_in, n_out);
    } else {
        return false;
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool fp8_lmhead_gemv_f32(const uint8_t* fp8_weights,
                         const float* row_scales,
                         const float* x,
                         float* logits,
                         int n_in,
                         int n_out,
                         int ncols,
                         void* stream) noexcept {
    if (fp8_weights == nullptr || row_scales == nullptr || x == nullptr || logits == nullptr ||
        n_in <= 0 || (n_in & 15) != 0 || n_out <= 0 || ncols <= 0) {
        return false;
    }
    const int threads = 256;
    const int warps_per_block = threads >> 5;
    const int blocks = (n_out + warps_per_block - 1) / warps_per_block;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    int c = 0;
    while (c < ncols) {
        const int rem = ncols - c;
        const float* xc = x + static_cast<size_t>(c) * static_cast<size_t>(n_in);
        float* yc = logits + static_cast<size_t>(c) * static_cast<size_t>(n_out);
        if (rem >= 8) {
            haro_r99_fp8_lmhead_gemv_kernel<8><<<blocks, threads, 0, cs>>>(
                fp8_weights, row_scales, xc, yc, n_in, n_out);
            c += 8;
        } else if (rem >= 4) {
            haro_r99_fp8_lmhead_gemv_kernel<4><<<blocks, threads, 0, cs>>>(
                fp8_weights, row_scales, xc, yc, n_in, n_out);
            c += 4;
        } else if (rem >= 2) {
            haro_r99_fp8_lmhead_gemv_kernel<2><<<blocks, threads, 0, cs>>>(
                fp8_weights, row_scales, xc, yc, n_in, n_out);
            c += 2;
        } else {
            haro_r99_fp8_lmhead_gemv_kernel<1><<<blocks, threads, 0, cs>>>(
                fp8_weights, row_scales, xc, yc, n_in, n_out);
            c += 1;
        }
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool haro_engram_bloom_probe_launch(const uint64_t* d_keys,
                                    const uint32_t* d_bloom_bits,
                                    uint8_t* d_out_pass,
                                    uint32_t mask_bits,
                                    uint32_t n_keys,
                                    void* stream) noexcept {
    if (d_keys == nullptr || d_bloom_bits == nullptr || d_out_pass == nullptr || n_keys == 0u) {
        return false;
    }
    const uint32_t threads = 256u;
    const uint32_t blocks = std::min<uint32_t>(1024u, (n_keys + threads - 1u) / threads);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    haro::core::engram_bloom::haro_engram_bloom_query_lop3_kernel<<<blocks, threads, 0, cs>>>(
        d_keys, d_bloom_bits, d_out_pass, mask_bits, n_keys);
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace haro::kernels

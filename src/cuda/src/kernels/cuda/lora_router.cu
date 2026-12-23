// src/kernels/cuda/lora_router.cu - CUDA-graph-safe hot-swappable multi-LoRA + <50us dynamic [L][E] router-bias kernels.
#include "haro/kernels/lora_router.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace haro::kernels {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// Step 1 (decode FP32 x): tmp[t, r] = dot(x[t, :], A[r, :])
// Early-returns in 1 instruction when d_scales[adapter_idx] == 0.0f (zero global weight reads, zero graph recapture!).
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int ld_x,
                                       const __half* __restrict__ A, int in_dim,
                                       float* __restrict__ tmp, int rank,
                                       const float* __restrict__ d_scales, int adapter_idx) {
    if (d_scales != nullptr && d_scales[adapter_idx] == 0.0f) return;
    const int r = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const float* xr = x + (size_t) t * ld_x;
    const __half* ar = A + (size_t) r * in_dim;

    float sum = 0.0f;
    if ((in_dim & 3) == 0 && ((uintptr_t) xr & 15u) == 0 && ((uintptr_t) ar & 7u) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const __half2* a2 = reinterpret_cast<const __half2*>(ar);
        const int n4 = in_dim >> 2;
        for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) {
            const float4 xv = x4[i];
            const float2 a01 = __half22float2(a2[2 * i]);
            const float2 a23 = __half22float2(a2[2 * i + 1]);
            sum = fmaf(xv.x, a01.x, sum);
            sum = fmaf(xv.y, a01.y, sum);
            sum = fmaf(xv.z, a23.x, sum);
            sum = fmaf(xv.w, a23.y, sum);
        }
    } else {
        for (int i = (int) threadIdx.x; i < in_dim; i += (int) blockDim.x) {
            sum = fmaf(xr[i], __half2float(ar[i]), sum);
        }
    }

    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) tmp[(size_t) t * rank + r] = v;
    }
}

// Step 1 (prefill FP16 x): tmp[t, r] = dot(x_f16[t, :], A[r, :])
__global__ void lora_proj_a_f16_kernel(const __half* __restrict__ x, int ld_x,
                                       const __half* __restrict__ A, int in_dim,
                                       float* __restrict__ tmp, int rank,
                                       const float* __restrict__ d_scales, int adapter_idx) {
    if (d_scales != nullptr && d_scales[adapter_idx] == 0.0f) return;
    const int r = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const __half* xr = x + (size_t) t * ld_x;
    const __half* ar = A + (size_t) r * in_dim;

    float sum = 0.0f;
    if ((in_dim & 1) == 0 && ((uintptr_t) xr & 3u) == 0 && ((uintptr_t) ar & 3u) == 0) {
        const __half2* x2 = reinterpret_cast<const __half2*>(xr);
        const __half2* a2 = reinterpret_cast<const __half2*>(ar);
        const int n2 = in_dim >> 1;
        for (int i = (int) threadIdx.x; i < n2; i += (int) blockDim.x) {
            const float2 xv = __half22float2(x2[i]);
            const float2 av = __half22float2(a2[i]);
            sum = fmaf(xv.x, av.x, sum);
            sum = fmaf(xv.y, av.y, sum);
        }
    } else {
        for (int i = (int) threadIdx.x; i < in_dim; i += (int) blockDim.x) {
            sum = fmaf(__half2float(xr[i]), __half2float(ar[i]), sum);
        }
    }

    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) tmp[(size_t) t * rank + r] = v;
    }
}

// Step 2: y[t, o] += eff_scale * sum_{r=0..rank-1} tmp[t, r] * B_T[r, o]
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, int rank,
                                       const __half* __restrict__ B_T, int out_dim,
                                       float* __restrict__ y, int ld_y,
                                       float static_scale, float base_scale,
                                       const float* __restrict__ d_scales, int adapter_idx) {
    const float eff = (d_scales != nullptr) ? (d_scales[adapter_idx] * base_scale) : static_scale;
    if (eff == 0.0f) return;

    extern __shared__ float s_tmp[];
    const int t = (int) blockIdx.y;
    const int o = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;

    const float* tr = tmp + (size_t) t * rank;
    for (int r = (int) threadIdx.x; r < rank; r += (int) blockDim.x) {
        s_tmp[r] = tr[r] * eff;
    }
    __syncthreads();
    if (o >= out_dim) return;

    float acc = 0.0f;
    const __half* bp = B_T + o;
    int r = 0;
    for (; r + 3 < rank; r += 4) {
        acc = fmaf(s_tmp[r + 0], __half2float(bp[(size_t) (r + 0) * out_dim]), acc);
        acc = fmaf(s_tmp[r + 1], __half2float(bp[(size_t) (r + 1) * out_dim]), acc);
        acc = fmaf(s_tmp[r + 2], __half2float(bp[(size_t) (r + 2) * out_dim]), acc);
        acc = fmaf(s_tmp[r + 3], __half2float(bp[(size_t) (r + 3) * out_dim]), acc);
    }
    for (; r < rank; ++r) {
        acc = fmaf(s_tmp[r], __half2float(bp[(size_t) r * out_dim]), acc);
    }
    y[(size_t) t * ld_y + o] += acc;
}

__global__ void router_add_bias_kernel(float* __restrict__ logits, const float* __restrict__ bias,
                                       int n_tok, int n_expert,
                                       const uint8_t* __restrict__ active_flag) {
    if (active_flag != nullptr && *active_flag == 0) return;
    const int t = (int) blockIdx.x;
    const int e = (int) threadIdx.x;
    if (t >= n_tok) return;
    float* row = logits + (size_t) t * n_expert;
    for (int i = e; i < n_expert; i += (int) blockDim.x) {
        row[i] += bias[i];
    }
}

}  // namespace

void lora_add_f32(const float* x, int ld_x, float* y, int ld_y,
                  const LoraDeviceSlice& s, int n_tok, float* tmp_buf, void* stream) {
    if (n_tok <= 0 || s.rank <= 0 || !s.A_f16 || !s.B_T_f16 || !tmp_buf) return;
    if (s.d_scales == nullptr && s.eff_scale == 0.0f) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    lora_proj_a_f32_kernel<<<dim3((unsigned) s.rank, (unsigned) n_tok), 256, 0, cs>>>(
        x, ld_x, static_cast<const __half*>(s.A_f16), s.in_dim, tmp_buf, s.rank, s.d_scales, s.adapter_idx);
    const unsigned gx = (unsigned) ((s.out_dim + 127) / 128);
    const size_t smem = (size_t) s.rank * sizeof(float);
    lora_proj_b_add_kernel<<<dim3(gx, (unsigned) n_tok), 128, smem, cs>>>(
        tmp_buf, s.rank, static_cast<const __half*>(s.B_T_f16), s.out_dim, y, ld_y,
        s.eff_scale, s.base_scale, s.d_scales, s.adapter_idx);
}

void lora_add_f16(const uint16_t* x_f16, int ld_x, float* y, int ld_y,
                  const LoraDeviceSlice& s, int n_tok, float* tmp_buf, void* stream) {
    if (n_tok <= 0 || s.rank <= 0 || !s.A_f16 || !s.B_T_f16 || !tmp_buf) return;
    if (s.d_scales == nullptr && s.eff_scale == 0.0f) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    lora_proj_a_f16_kernel<<<dim3((unsigned) s.rank, (unsigned) n_tok), 256, 0, cs>>>(
        reinterpret_cast<const __half*>(x_f16), ld_x, static_cast<const __half*>(s.A_f16), s.in_dim, tmp_buf, s.rank,
        s.d_scales, s.adapter_idx);
    const unsigned gx = (unsigned) ((s.out_dim + 127) / 128);
    const size_t smem = (size_t) s.rank * sizeof(float);
    lora_proj_b_add_kernel<<<dim3(gx, (unsigned) n_tok), 128, smem, cs>>>(
        tmp_buf, s.rank, static_cast<const __half*>(s.B_T_f16), s.out_dim, y, ld_y,
        s.eff_scale, s.base_scale, s.d_scales, s.adapter_idx);
}

void router_add_bias_f32(float* logits, const float* layer_bias,
                         int n_tok, int n_expert, void* stream,
                         const uint8_t* layer_active_dev) {
    if (n_tok <= 0 || n_expert <= 0 || !logits || !layer_bias) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned threads = (n_expert >= 256) ? 256u : (unsigned) ((n_expert + 31) & ~31);
    router_add_bias_kernel<<<(unsigned) n_tok, threads, 0, cs>>>(logits, layer_bias, n_tok, n_expert, layer_active_dev);
}

}  // namespace haro::kernels

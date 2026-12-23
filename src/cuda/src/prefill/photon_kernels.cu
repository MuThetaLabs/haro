// src/prefill/photon_kernels.cu - PHOTON CUDA pool & scatter kernels for cold-prefill late-layer MoE FFN.
#include "haro/prefill/photon_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace haro::prefill {
namespace {

__device__ __forceinline__ uint16_t ph_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ uint16_t ph_bf16_lo(float f, uint16_t hi) {
    return ph_bf16(f - __uint_as_float((uint32_t) hi << 16));
}

__device__ __forceinline__ uint16_t ph_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__global__ void photon_pool_mixed_kernel(const float* __restrict__ mixed_in,
                                         const int32_t* __restrict__ win_start,
                                         const int32_t* __restrict__ win_len,
                                         float* __restrict__ mixed_out,
                                         uint16_t* __restrict__ bf16_out,
                                         uint16_t* __restrict__ f16_out,
                                         uint16_t* __restrict__ bf16_lo_out,
                                         int64_t n_comp, int64_t N, int mean_mode) {
    const int64_t c = (int64_t) blockIdx.x;
    if (c >= n_comp) return;
    const int32_t s0 = win_start[c];
    const int32_t len = win_len[c];
    const int64_t out_base = c * N;
    const int64_t in_base = (int64_t) s0 * N;
    const float inv_len = (len > 1 && mean_mode) ? (1.0f / (float) len) : 1.0f;

    for (int64_t col = threadIdx.x; col < N; col += blockDim.x) {
        float val;
        if (len <= 1 || !mean_mode) {
            val = mixed_in[in_base + col];
        } else {
            float sum = 0.0f;
            for (int32_t k = 0; k < len; ++k) sum += mixed_in[in_base + (int64_t) k * N + col];
            val = sum * inv_len;
        }
        mixed_out[out_base + col] = val;
        const uint16_t h_bf = ph_bf16(val);
        bf16_out[out_base + col] = h_bf;
        f16_out[out_base + col] = ph_f16(val);
        if (bf16_lo_out != nullptr) bf16_lo_out[out_base + col] = ph_bf16_lo(val, h_bf);
    }
}

__global__ void photon_scatter_acc_vec4_kernel(const float4* __restrict__ acc_in,
                                               const int32_t* __restrict__ tok_to_comp,
                                               float4* __restrict__ acc_out,
                                               int64_t sn, int64_t N4) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= sn) return;
    const int64_t c = (int64_t) tok_to_comp[r];
    const float4* src = acc_in + c * N4;
    float4* dst = acc_out + r * N4;
    for (int64_t j = threadIdx.x; j < N4; j += blockDim.x) dst[j] = src[j];
}

__global__ void photon_scatter_acc_scalar_kernel(const float* __restrict__ acc_in,
                                                 const int32_t* __restrict__ tok_to_comp,
                                                 float* __restrict__ acc_out,
                                                 int64_t sn, int64_t N) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= sn) return;
    const int64_t c = (int64_t) tok_to_comp[r];
    const float* src = acc_in + c * N;
    float* dst = acc_out + r * N;
    for (int64_t j = threadIdx.x; j < N; j += blockDim.x) dst[j] = src[j];
}

void ph_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill photon: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void photon_pool_mixed_cuda(const float* mixed_in, const int32_t* win_start, const int32_t* win_len,
                            float* mixed_out, uint16_t* bf16_out, uint16_t* f16_out, uint16_t* bf16_lo_out,
                            int64_t n_comp, int64_t N, bool mean_mode, void* stream) {
    if (n_comp <= 0 || N <= 0) return;
    photon_pool_mixed_kernel<<<(unsigned) n_comp, 256, 0, (cudaStream_t) stream>>>(
        mixed_in, win_start, win_len, mixed_out, bf16_out, f16_out, bf16_lo_out, n_comp, N, mean_mode ? 1 : 0);
    ph_check("photon_pool_mixed");
}

void photon_scatter_acc_cuda(const float* acc_in, const int32_t* tok_to_comp, float* acc_out,
                             int64_t sn, int64_t N, void* stream) {
    if (sn <= 0 || N <= 0) return;
    if ((N & 3) == 0 && (reinterpret_cast<uintptr_t>(acc_in) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(acc_out) & 15) == 0) {
        photon_scatter_acc_vec4_kernel<<<(unsigned) sn, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(acc_in), tok_to_comp, reinterpret_cast<float4*>(acc_out), sn, N / 4);
    } else {
        photon_scatter_acc_scalar_kernel<<<(unsigned) sn, 256, 0, (cudaStream_t) stream>>>(
            acc_in, tok_to_comp, acc_out, sn, N);
    }
    ph_check("photon_scatter_acc");
}

}  // namespace haro::prefill

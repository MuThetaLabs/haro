// SPDX-License-Identifier: Apache-2.0
// One half warp per token. Contiguous BF16 hidden rows, no host reads.
// Layout [256 first weights][16 hidden bias][32 output weights][2 output bias].
#include <cuda_runtime.h>
#include <stdint.h>
static __device__ __forceinline__ float from_bits(uint16_t v) {
    return __uint_as_float(static_cast<unsigned>(v) << 16);
}
extern "C" __global__ void __launch_bounds__(128, 8)
haro_score105(const uint16_t* __restrict__ features,
              const uint16_t* __restrict__ params,
              float* __restrict__ scores, unsigned n) {
    const unsigned t = threadIdx.x, h = t & 15u;
    const unsigned i = blockIdx.x * 8u + t / 16u;
    // Padded lanes run the same shuffles with zero features.
    const float x = (i < n) ? from_bits(features[16*i+h]) : 0.f;
    float z = from_bits(params[256+h]);
#pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        float v = __shfl_sync(0xffffffffu,x,j,16);
        z = __fmaf_rn(v,from_bits(params[h*16+j]),z);
    }
    // Reject non-finite input features and parameters before launch.
    float y = fmaxf(z,0.f);
    float a = __fmul_rn(y, from_bits(params[272+h]));
    float b = __fmul_rn(y, from_bits(params[288+h]));
#pragma unroll
    for (unsigned k=8; k; k>>=1) {
        a = __fadd_rn(a,__shfl_xor_sync(0xffffffffu,a,k,16));
        b = __fadd_rn(b,__shfl_xor_sync(0xffffffffu,b,k,16));
    }
    if (i < n && h == 0) {
        a = __fadd_rn(a, from_bits(params[304]));
        b = __fadd_rn(b, from_bits(params[305]));
        scores[i] = __fadd_rn(a,fminf(8.f,fmaxf(-8.f,b)));
    }
}

#include "haro/draft/salience_head_cuda.cuh"
#include <stdexcept>
namespace haro::v12::salience {
void enqueue(const Binding& b, cudaStream_t stream) {
    preflight(b);
    if (!stream) throw std::invalid_argument("missing salience stream");
    const auto n = static_cast<unsigned>(b.positions);
    haro_score105<<<(n+7)/8,128,0,stream>>>(
        reinterpret_cast<const Word*>(b.features.address),
        reinterpret_cast<const Word*>(b.weights.address),
        reinterpret_cast<float*>(b.scores.address), n);
    auto result = cudaGetLastError();
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
}

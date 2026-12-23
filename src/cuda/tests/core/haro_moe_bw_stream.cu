// Part B calibration (bench only): read exactly the expert bytes of one grouped pass with plain 16-byte
// streaming loads and no decode, to measure the practical read bandwidth of the same slabs under the power cap.
// Segments: one per (layer, distinct expert, base|residual) slab; one launch per layer, like the real pass.
#include <cuda_runtime.h>

#include <cstdint>

namespace {

__global__ void __launch_bounds__(256)
moe_bw_stream_read_kernel(const unsigned long long* __restrict__ seg_ptr, const uint32_t* __restrict__ seg_n16,
                          int n_seg, unsigned long long* __restrict__ sink) {
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (int s = blockIdx.y; s < n_seg; s += gridDim.y) {
        const uint4* p = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(seg_ptr[s]));
        const uint32_t n = seg_n16[s];
        uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        for (; i + 3u * stride < n; i += 4u * stride) {   // four loads in flight per thread
            const uint4 v0 = __ldcs(p + i);
            const uint4 v1 = __ldcs(p + i + stride);
            const uint4 v2 = __ldcs(p + i + 2u * stride);
            const uint4 v3 = __ldcs(p + i + 3u * stride);
            a0 ^= v0.x ^ v1.y ^ v2.z ^ v3.w;
            a1 ^= v0.y ^ v1.z ^ v2.w ^ v3.x;
            a2 ^= v0.z ^ v1.w ^ v2.x ^ v3.y;
            a3 ^= v0.w ^ v1.x ^ v2.y ^ v3.z;
        }
        for (; i < n; i += stride) {
            const uint4 v = __ldcs(p + i);
            a0 ^= v.x; a1 ^= v.y; a2 ^= v.z; a3 ^= v.w;
        }
    }
    if ((a0 ^ a1 ^ a2 ^ a3) == 0x9e3779b9u) atomicAdd(sink, 1ull);   // keeps the loads live; almost never taken
}

}  // namespace

int haro_moe_bw_stream_read(const unsigned long long* d_seg_ptr, const uint32_t* d_seg_n16, int n_seg,
                            unsigned long long* d_sink, int blocks_per_seg, cudaStream_t s) {
    if (n_seg <= 0) return 0;
    const dim3 grid(static_cast<unsigned>(blocks_per_seg), static_cast<unsigned>(n_seg), 1u);
    moe_bw_stream_read_kernel<<<grid, 256, 0, s>>>(d_seg_ptr, d_seg_n16, n_seg, d_sink);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

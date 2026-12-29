// haro_r101_bvh_cull_cuda.cu - RI-427 Hierarchical Macro-Block BVH LOP3.LUT 0x3A Cull (0-spill sm_89).

#include "haro/kernels/haro_r101_bvh_cull.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace haro::kernels {

namespace {

__device__ __forceinline__ uint32_t lop3_0x3a_bvh_mismatch(uint32_t q, uint32_t bb_or, uint32_t bb_and) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    // Truth table 0x3A: (q & ~bb_or) | (~q & bb_and) -> exact lower-bound mismatch bitmask
    asm volatile("lop3.b32 %0, %1, %2, %3, 0x3A;\n" : "=r"(r) : "r"(q), "r"(bb_or), "r"(bb_and));
    return r;
#else
    return (q & ~bb_or) | (~q & bb_and);
#endif
}

__global__ void haro_r101_bvh_lop3_0x3a_cull_kernel(
    const uint32_t* __restrict__ bb_or,
    const uint32_t* __restrict__ bb_and,
    uint32_t query_w0,
    uint8_t* __restrict__ out_pass,
    unsigned long long* __restrict__ out_culled_cnt,
    uint32_t tau_bits,
    uint32_t n_blocks) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t culled = 0u;
    if (idx < n_blocks) {
        const uint32_t mm = lop3_0x3a_bvh_mismatch(query_w0, bb_or[idx], bb_and[idx]);
        const uint32_t lb_dist = static_cast<uint32_t>(__popc(mm));
        const bool keep = (lb_dist <= tau_bits);
        out_pass[idx] = keep ? 1u : 0u;
        culled = keep ? 0u : 1u;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const unsigned int warp_culled_mask = __ballot_sync(0xFFFFFFFFu, culled != 0u);
    if ((threadIdx.x & 31u) == 0u && warp_culled_mask != 0u) {
        atomicAdd(out_culled_cnt, static_cast<unsigned long long>(__popc(warp_culled_mask)));
    }
#endif
}

}  // namespace

bool haro_r101_bvh_cull_init(BvhCullState& st, uint32_t n_blocks, uint32_t tau_bits) noexcept {
    haro_r101_bvh_cull_destroy(st);
    const uint32_t nb = std::max<uint32_t>(32u, std::min<uint32_t>(n_blocks, 4096u));
    std::vector<uint32_t> h_or(nb), h_and(nb);
    uint32_t s = 0x51F3A21Cu;
    for (uint32_t i = 0u; i < nb; ++i) {
        s = s * 1664525u + 1013904223u;
        const uint32_t a = s;
        s = s * 1664525u + 1013904223u;
        const uint32_t b = s;
        h_and[i] = a & b;
        h_or[i] = a | b;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&st.d_bb_or), static_cast<size_t>(nb) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&st.d_bb_and), static_cast<size_t>(nb) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&st.d_pass), static_cast<size_t>(nb) * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&st.d_culled_cnt), sizeof(uint64_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        haro_r101_bvh_cull_destroy(st);
        return false;
    }
    if (cudaMemcpy(st.d_bb_or, h_or.data(), static_cast<size_t>(nb) * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(st.d_bb_and, h_and.data(), static_cast<size_t>(nb) * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(st.d_culled_cnt, 0, sizeof(uint64_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        haro_r101_bvh_cull_destroy(st);
        return false;
    }
    st.n_blocks = nb;
    st.tau_bits = tau_bits;
    st.active = true;
    return true;
}

bool haro_r101_bvh_cull_step(BvhCullState& st, uint64_t seed_ctx, void* stream) noexcept {
    if (!st.active || st.d_bb_or == nullptr || st.d_bb_and == nullptr ||
        st.d_pass == nullptr || st.d_culled_cnt == nullptr || st.n_blocks == 0u) {
        return false;
    }
    const uint32_t q = static_cast<uint32_t>((seed_ctx * 0x9E3779B97F4A7C15ull) >> 32);
    const uint32_t threads = 128u;
    const uint32_t blocks = (st.n_blocks + threads - 1u) / threads;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    haro_r101_bvh_lop3_0x3a_cull_kernel<<<blocks, threads, 0u, cs>>>(
        st.d_bb_or,
        st.d_bb_and,
        q,
        st.d_pass,
        reinterpret_cast<unsigned long long*>(st.d_culled_cnt),
        st.tau_bits,
        st.n_blocks);
    return cudaPeekAtLastError() == cudaSuccess;
}

uint64_t haro_r101_bvh_cull_read_culled(const BvhCullState& st) noexcept {
    if (!st.active || st.d_culled_cnt == nullptr) return 0u;
    uint64_t val = 0u;
    if (cudaMemcpy(&val, st.d_culled_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0u;
    }
    return val;
}

void haro_r101_bvh_cull_destroy(BvhCullState& st) noexcept {
    if (st.d_bb_or != nullptr) { (void) cudaFree(st.d_bb_or); st.d_bb_or = nullptr; }
    if (st.d_bb_and != nullptr) { (void) cudaFree(st.d_bb_and); st.d_bb_and = nullptr; }
    if (st.d_query != nullptr) { (void) cudaFree(st.d_query); st.d_query = nullptr; }
    if (st.d_pass != nullptr) { (void) cudaFree(st.d_pass); st.d_pass = nullptr; }
    if (st.d_culled_cnt != nullptr) { (void) cudaFree(st.d_culled_cnt); st.d_culled_cnt = nullptr; }
    st.n_blocks = 0u;
    st.active = false;
}

}  // namespace haro::kernels

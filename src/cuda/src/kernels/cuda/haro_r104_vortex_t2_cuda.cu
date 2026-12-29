// haro_r104_vortex_t2_cuda.cu - Laptop r104: RI-457 Vortex-D T=2 Confidence-Gated Parallel Remasking
// Single-warp inline PTX lop3.b32 (0xCA select, 0xF8 mask combine) + __ballot_sync + __popc.
// 0 shared memory, 0 __syncthreads(), 0 spills, 0 CPU sync inside kernel.

#include "haro/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace haro::kernels {
namespace {

__device__ __forceinline__ uint32_t haro_lop3_0xca_u32(uint32_t sel_mask, uint32_t a, uint32_t b) {
    uint32_t out;
    // Truth table 0xCA: (sel_mask & a) | (~sel_mask & b)
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(out) : "r"(sel_mask), "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t haro_lop3_0xf8_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    // Truth table 0xF8: a | (b & c) (matches (a & b) | c only when c == 0u; RI-633)
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__global__ __launch_bounds__(32, 1) void haro_vortex_t2_remask_lop3_kernel(
    const int32_t* __restrict__ pass1_tok,
    const float* __restrict__ pass1_prob,
    int32_t mask_token,
    int ndraft,
    float p_lock,
    int32_t* __restrict__ d_meta_blk_tok,
    int32_t* __restrict__ t2_meta,
    int32_t* __restrict__ save_tok,
    float* __restrict__ save_prob) {
    const int lane = static_cast<int>(threadIdx.x);
    const bool valid = (lane < ndraft) && (lane < kDf2MaxRows - 1);

    int32_t t1 = mask_token;
    float p1 = 0.0f;
    if (valid) {
        t1 = pass1_tok[lane];
        p1 = pass1_prob[lane];
        save_tok[lane] = t1;
        save_prob[lane] = p1;
    }

    const bool keep = valid && (t1 >= 0) && (p1 >= p_lock);
    const uint32_t lock_mask = __ballot_sync(0xFFFFFFFFu, keep);
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, valid);

    // Combine lock predicate & active-slot mask via lop3.b32 (0xF8: a | (b & c); c=0u yields a & b, RI-633).
    const uint32_t eff_lock_mask = haro_lop3_0xf8_u32(lock_mask, valid_mask, 0u);

    if (valid) {
        const uint32_t sel_m = keep ? 0xFFFFFFFFu : 0x00000000u;
        const uint32_t chosen = haro_lop3_0xca_u32(sel_m, static_cast<uint32_t>(t1), static_cast<uint32_t>(mask_token));
        // Slot 0 of d_meta_blk_tok holds the anchor token; draft slots start at index 1.
        d_meta_blk_tok[1 + lane] = static_cast<int32_t>(chosen);
    }

    if (lane == 0) {
        const int n_locked = __popc(eff_lock_mask);
        const int n_remasked = (ndraft > n_locked) ? (ndraft - n_locked) : 0;
        t2_meta[0] = static_cast<int32_t>(eff_lock_mask);
        t2_meta[1] = n_locked;
        t2_meta[2] = n_remasked;
        t2_meta[3] = static_cast<int32_t>(valid_mask);
    }
}

__global__ __launch_bounds__(32, 1) void haro_vortex_t2_merge_lop3_kernel(
    const int32_t* __restrict__ t2_meta,
    const int32_t* __restrict__ save_tok,
    const float* __restrict__ save_prob,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_prob,
    int ndraft) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= ndraft || lane >= kDf2MaxRows - 1) return;

    const uint32_t lock_mask = static_cast<uint32_t>(t2_meta[0]);
    const uint32_t lane_bit = 1u << static_cast<uint32_t>(lane);
    const uint32_t is_locked = haro_lop3_0xf8_u32(lock_mask, lane_bit, 0u);
    const uint32_t sel_m = (is_locked != 0u) ? 0xFFFFFFFFu : 0x00000000u;

    const uint32_t p1_t = static_cast<uint32_t>(save_tok[lane]);
    const uint32_t p2_t = static_cast<uint32_t>(out_tok[lane]);
    out_tok[lane] = static_cast<int32_t>(haro_lop3_0xca_u32(sel_m, p1_t, p2_t));

    const uint32_t p1_p = __float_as_uint(save_prob[lane]);
    const uint32_t p2_p = __float_as_uint(out_prob[lane]);
    out_prob[lane] = __uint_as_float(haro_lop3_0xca_u32(sel_m, p1_p, p2_p));
}

}  // namespace

void df2_vortex_t2_remask_lop3(const int32_t* pass1_tok,
                               const float* pass1_prob,
                               int32_t mask_token,
                               int ndraft,
                               float p_lock,
                               int32_t* d_meta_blk_tok,
                               int32_t* t2_meta,
                               int32_t* save_tok,
                               float* save_prob,
                               void* stream) {
    if (ndraft <= 0) return;
    haro_vortex_t2_remask_lop3_kernel<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        pass1_tok, pass1_prob, mask_token, ndraft, p_lock, d_meta_blk_tok, t2_meta, save_tok, save_prob);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro df2_vortex_t2_remask_lop3 launch: %s\n", cudaGetErrorString(e));
    }
}

void df2_vortex_t2_merge_lop3(const int32_t* t2_meta,
                              const int32_t* save_tok,
                              const float* save_prob,
                              int32_t* out_tok,
                              float* out_prob,
                              int ndraft,
                              void* stream) {
    if (ndraft <= 0) return;
    haro_vortex_t2_merge_lop3_kernel<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        t2_meta, save_tok, save_prob, out_tok, out_prob, ndraft);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro df2_vortex_t2_merge_lop3 launch: %s\n", cudaGetErrorString(e));
    }
}

}  // namespace haro::kernels

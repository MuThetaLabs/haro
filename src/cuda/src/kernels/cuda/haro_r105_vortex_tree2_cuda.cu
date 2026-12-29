// haro_r105_vortex_tree2_cuda.cu - Laptop r105/r106: RI-457 Option B Parallel Top-2 Branch Tree
// with r106 Budgeted <=8-Node Tail-Trim Rule (strictly total_nodes <= max_nodes, min_spine >= 4).
// Single-warp inline PTX lop3.b32 (0xCA select, 0xF8 mask combine) + __ballot_sync + __popc.
// 0 shared memory, 0 __syncthreads(), 0 spills, 0 CPU sync inside kernel.

#include "haro/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace haro::kernels {
namespace {

__device__ __forceinline__ uint32_t r105_lop3_0xca_u32(uint32_t sel_mask, uint32_t a, uint32_t b) {
    uint32_t out;
    // Truth table 0xCA: (sel_mask & a) | (~sel_mask & b)
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(out) : "r"(sel_mask), "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t r105_lop3_0xf8_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    // Truth table 0xF8: a | (b & c) (matches (a & b) | c only when c == 0u; RI-633)
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__global__ __launch_bounds__(32, 1) void haro_vortex_tree2_select_lop3_kernel(
    const int32_t* __restrict__ tok1,
    const float* __restrict__ prob1,
    const int32_t* __restrict__ tok2,
    const float* __restrict__ prob2,
    int ndraft,
    int max_nodes,
    float p_fork,
    int32_t* __restrict__ tree2_meta) {
    // tree2_meta layout (32 int32_t = 128 B):
    //   [0] = fork_mask (bit i set iff draft slot i contributes a Top-2 leaf)
    //   [1] = n_leaves (0..8)
    //   [2] = n_nodes (cur_spine + n_leaves <= eff_max_n <= 16)
    //   [3] = spine_len (trimmed cur_spine >= min_spine)
    //   [4] = budget_trims (orig_spine - cur_spine)
    //   [8..15]  = leaf_slot[0..7] (parent index in spine [0..cur_spine-2])
    //   [16..23] = leaf_tok[0..7]
    //   [24..31] = leaf_prob[0..7] (float bits)
    const int lane = static_cast<int>(threadIdx.x);
    const int eff_ndraft = (ndraft < 0) ? 0 : ((ndraft > 7) ? 7 : ndraft);
    const int orig_spine = eff_ndraft + 1;
    const int min_spine = (orig_spine < 4) ? orig_spine : 4;
    const int eff_max_n = (max_nodes < min_spine) ? min_spine : ((max_nodes > 16) ? 16 : max_nodes);

    const bool valid = (lane < eff_ndraft);
    int32_t t1 = -1, t2 = -1;
    float p1 = 1.0f, p2 = 0.0f;
    if (valid) {
        t1 = tok1[lane];
        p1 = prob1[lane];
        t2 = tok2[lane];
        p2 = prob2[lane];
    }

    const bool is_cand = valid && (t1 >= 0) && (t2 >= 0) && (t2 != t1) && (p2 > 0.0f) && (p1 < p_fork);
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, valid);
    const uint32_t cand_mask = __ballot_sync(0xFFFFFFFFu, is_cand);
    const uint32_t eff_cand = r105_lop3_0xf8_u32(cand_mask, valid_mask, 0u);

    // Budgeted selection: scan earliest uncertain slots (s = 0, 1, 2, ...) first.
    // When cur_spine + n_leaves + 1 > eff_max_n (e.g. max_nodes == 8), trade one trailing
    // spine slot for the Top-2 leaf while strictly preserving cur_spine >= min_spine (4)
    // and parent s < cur_spine - 1.
    int cur_spine = (orig_spine > eff_max_n) ? eff_max_n : orig_spine;
    int n_leaves = 0;
    uint32_t chosen_mask = 0u;

    for (int s = 0; s < eff_ndraft; ++s) {
        const uint32_t bit = 1u << static_cast<uint32_t>(s);
        if ((eff_cand & bit) == 0u) continue;
        if (s >= cur_spine - 1) break;
        if (n_leaves >= 8) break;
        const bool need_trim = (cur_spine + n_leaves + 1 > eff_max_n);
        if (need_trim) {
            if (cur_spine - 1 < min_spine || s >= cur_spine - 1) continue;
            cur_spine -= 1;
        }
        chosen_mask = r105_lop3_0xf8_u32(chosen_mask, 0xFFFFFFFFu, bit);
        n_leaves += 1;
    }

    const bool picked = ((chosen_mask >> lane) & 1u) != 0u;
    if (picked) {
        const uint32_t prior_mask = chosen_mask & ((1u << static_cast<uint32_t>(lane)) - 1u);
        const int out_idx = __popc(prior_mask);
        if (out_idx < 8) {
            tree2_meta[8 + out_idx] = lane;
            tree2_meta[16 + out_idx] = t2;
            tree2_meta[24 + out_idx] = static_cast<int32_t>(__float_as_uint(p2));
        }
    }

    if (lane == 0) {
        const int budget_trims = (orig_spine > cur_spine) ? (orig_spine - cur_spine) : 0;
        const int total_nodes = cur_spine + n_leaves;
        tree2_meta[0] = static_cast<int32_t>(chosen_mask);
        tree2_meta[1] = n_leaves;
        tree2_meta[2] = total_nodes;
        tree2_meta[3] = cur_spine;
        tree2_meta[4] = budget_trims;
    }
}

}  // namespace

void df2_vortex_tree2_select_lop3(const int32_t* tok1,
                                  const float* prob1,
                                  const int32_t* tok2,
                                  const float* prob2,
                                  int ndraft,
                                  int max_nodes,
                                  float p_fork,
                                  int32_t* tree2_meta,
                                  void* stream) {
    if (!tree2_meta) return;
    haro_vortex_tree2_select_lop3_kernel<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        tok1, prob1, tok2, prob2, ndraft, max_nodes, p_fork, tree2_meta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro df2_vortex_tree2_select_lop3 launch: %s\n", cudaGetErrorString(e));
    }
}

}  // namespace haro::kernels

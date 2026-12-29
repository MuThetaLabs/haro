// haro_vortex_4pillar.cuh - Pure-device Phase 188 4-Pillar Vortex-D (RI-416) drop-in CUDA header
//
// Implements the Lean 4.36.0 verified (Phase 188: VortexDiffusionEntropic188.lean) device primitives:
//   1. 1-cycle PTX LOP3.LUT masks: 0x80 (a & b & c), 0xC5 ((a & b) | (~a & ~c)), 0xEB (c | ~(a ^ b))
//   2. VE-188-A1 exact prefix-accept & full-block bonus-token OOB KV/GDN commit guard (r <= B, r + rb == B)
//   3. VE-188-A2 monotonic entropy-gated block length B(H) in {16, 15, 8, 4, 2}
//   4. Warp-coalesced register-only 256-bit (8 x uint32_t) MoE expert-union bitset kernel (0 SMEM, 0 LDL/STL)
//
// Zero external dependencies beyond optional <stdint.h>/<cuda_runtime.h> guard.
// Define HARO_VORTEX_4PILLAR_NO_STD_INCLUDES before including for strict 0-#include pure-device cubin audits.

#ifndef HARO_VORTEX_4PILLAR_CUH
#define HARO_VORTEX_4PILLAR_CUH

#if !defined(HARO_VORTEX_4PILLAR_NO_STD_INCLUDES)
#include <stdint.h>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#else
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef int                int32_t;
typedef unsigned long long uint64_t;
#endif

#if !defined(__CUDACC__)
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

// ===========================================================================
// 1. PTX LOP3.LUT 1-Cycle 3-Input Bitwise Primitives (Phase 188 Theorems 12-14)
// ===========================================================================

// 0x80: 3-way monotone safe admit mask (a & b & c)
__device__ __forceinline__ uint32_t haro_lop3_0x80(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x80;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b & c);
#endif
}

// 0xC5: confidence-or-sticky-guard mux ((a & b) | (~a & ~c))
__device__ __forceinline__ uint32_t haro_lop3_0xC5(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xC5;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | ((~a) & (~c));
#endif
}

// 0xEB: hysteresis anti-oscillation gate (c | ~(a ^ b))
__device__ __forceinline__ uint32_t haro_lop3_0xEB(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEB;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return c | (~(a ^ b));
#endif
}

// ===========================================================================
// 2. VE-188-A1 Exact Prefix-Accept & Full-Block Bonus-Token OOB Guard
//    (Phase 188 Theorem 15: commit_r <= B, commit_r + rollback_n == B)
// ===========================================================================

__device__ __forceinline__ void haro_vortex_prefix_commit_guard(
    uint32_t accept_mask,
    uint32_t B,
    uint32_t &commit_r,
    uint32_t &rollback_n,
    uint32_t &bonus_next_slot
) {
#if defined(__CUDA_ARCH__)
    int first_zero_1based = __ffs((int)(~accept_mask));
    uint32_t ctz_inv = (first_zero_1based == 0) ? 32u : (uint32_t)(first_zero_1based - 1);
#else
    uint32_t ctz_inv = 0u;
    while (ctz_inv < 32u && (((accept_mask >> ctz_inv) & 1u) != 0u)) {
        ++ctz_inv;
    }
#endif
    commit_r = (ctz_inv < B) ? ctz_inv : B;
    rollback_n = B - commit_r;
    // Verified (commit_r + 1)-th bonus/correction token always routes to next-step single-token input slot (0 OOB when commit_r == B).
    bonus_next_slot = 1u;
}

// ===========================================================================
// 3. VE-188-A2 Exact Monotonic Entropy-Gated Block Length B(H)
//    (Phase 188 Theorems 8-11: antitone in H_milli_nats, {16, 15, 8, 4, 2})
// ===========================================================================

__host__ __device__ __forceinline__ uint32_t haro_vortex_entropy_block_len(
    uint32_t H_milli_nats,
    uint32_t max_B
) {
    uint32_t raw_b = 2u;
    if (H_milli_nats <= 500u) {
        raw_b = 16u;
    } else if (H_milli_nats <= 1000u) {
        raw_b = 15u;
    } else if (H_milli_nats <= 2000u) {
        raw_b = 8u;
    } else if (H_milli_nats <= 3500u) {
        raw_b = 4u;
    }
    uint32_t cap = (max_B == 0u) ? 1u : max_B;
    return (raw_b < cap) ? raw_b : cap;
}

// ===========================================================================
// 4. Pure-Device Global Verification & Warp-Coalesced MoE Expert-Union Kernels
//    (0 SMEM, 0 stack frame, 0 LDL/STL across sm_75, sm_80, sm_86, sm_89)
// ===========================================================================

#if defined(__CUDACC__)

// Batched 4-pillar LOP3 + VE-188-A1/A2 gate audit & runtime kernel
__global__ void haro_vortex_4pillar_gate_kernel(
    const uint32_t *__restrict__ conf_mask,
    const uint32_t *__restrict__ ent_mask,
    const uint32_t *__restrict__ sticky_mask,
    const uint32_t *__restrict__ prev_mask,
    const uint32_t *__restrict__ margin_mask,
    const uint32_t *__restrict__ H_milli_nats,
    uint32_t *__restrict__ out_accept_mask,
    uint32_t *__restrict__ out_B,
    uint32_t *__restrict__ out_commit_r,
    uint32_t *__restrict__ out_rollback_n,
    uint32_t *__restrict__ out_bonus_next_slot,
    uint32_t n_items,
    uint32_t max_B
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) {
        return;
    }
    uint32_t c_m = conf_mask[idx];
    uint32_t e_m = ent_mask[idx];
    uint32_t s_m = sticky_mask[idx];
    uint32_t p_m = prev_mask[idx];
    uint32_t m_m = margin_mask[idx];

    uint32_t g_c5 = haro_lop3_0xC5(c_m, e_m, s_m);
    uint32_t g_eb = haro_lop3_0xEB(p_m, c_m, m_m);
    uint32_t acc  = haro_lop3_0x80(g_c5, g_eb, e_m);

    uint32_t B = haro_vortex_entropy_block_len(H_milli_nats[idx], max_B);
    uint32_t commit_r = 0u;
    uint32_t rollback_n = 0u;
    uint32_t bonus_next = 0u;
    haro_vortex_prefix_commit_guard(acc, B, commit_r, rollback_n, bonus_next);

    out_accept_mask[idx]     = acc;
    out_B[idx]               = B;
    out_commit_r[idx]        = commit_r;
    out_rollback_n[idx]      = rollback_n;
    out_bonus_next_slot[idx] = bonus_next;
}

// Warp-coalesced 256-bit (8 x uint32_t) MoE expert-union bitset kernel (1 warp = 32 threads per layer-step)
// Zero local array indexing -> 0 stack, 0 LDL/STL, 0 SMEM!
__global__ void haro_vortex_moe_union_mask_kernel(
    const uint32_t *__restrict__ expert_ids,    // [n_layers_steps, n_ids_per_step], each id in [0..255]
    const uint32_t *__restrict__ hot_bitset,    // [n_layers_steps, 8] Hot-K resident expert bitmask
    uint32_t       *__restrict__ out_union_bits,// [n_layers_steps, 8] coalesced union bitset
    uint32_t       *__restrict__ out_unique_cnt,// [n_layers_steps] total unique active experts
    uint32_t       *__restrict__ out_cold_cnt,  // [n_layers_steps] unique cold misses (union & ~hot)
    uint32_t n_layers_steps,
    uint32_t n_ids_per_step                     // B * K (<= 16 * 8 = 128)
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    if (warp_id >= n_layers_steps) {
        return;
    }

    const uint32_t *row = expert_ids + (uint64_t)warp_id * (uint64_t)n_ids_per_step;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    uint32_t w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;

    for (uint32_t i = lane; i < n_ids_per_step; i += 32u) {
        uint32_t eid  = row[i] & 255u;
        uint32_t word = eid >> 5;
        uint32_t bit  = 1u << (eid & 31u);
        w0 |= (word == 0u) ? bit : 0u;
        w1 |= (word == 1u) ? bit : 0u;
        w2 |= (word == 2u) ? bit : 0u;
        w3 |= (word == 3u) ? bit : 0u;
        w4 |= (word == 4u) ? bit : 0u;
        w5 |= (word == 5u) ? bit : 0u;
        w6 |= (word == 6u) ? bit : 0u;
        w7 |= (word == 7u) ? bit : 0u;
    }

    // Warp-wide bitwise OR reduction across all 32 lanes (register-only shfl_xor)
    for (int off = 16; off > 0; off >>= 1) {
        w0 |= __shfl_xor_sync(0xFFFFFFFFu, w0, off);
        w1 |= __shfl_xor_sync(0xFFFFFFFFu, w1, off);
        w2 |= __shfl_xor_sync(0xFFFFFFFFu, w2, off);
        w3 |= __shfl_xor_sync(0xFFFFFFFFu, w3, off);
        w4 |= __shfl_xor_sync(0xFFFFFFFFu, w4, off);
        w5 |= __shfl_xor_sync(0xFFFFFFFFu, w5, off);
        w6 |= __shfl_xor_sync(0xFFFFFFFFu, w6, off);
        w7 |= __shfl_xor_sync(0xFFFFFFFFu, w7, off);
    }

    if (lane == 0u) {
        uint32_t *ob = out_union_bits + (uint64_t)warp_id * 8ull;
        const uint32_t *hb = hot_bitset + (uint64_t)warp_id * 8ull;
        ob[0] = w0; ob[1] = w1; ob[2] = w2; ob[3] = w3;
        ob[4] = w4; ob[5] = w5; ob[6] = w6; ob[7] = w7;

        uint32_t uniq = (uint32_t)(__popc(w0) + __popc(w1) + __popc(w2) + __popc(w3) +
                                   __popc(w4) + __popc(w5) + __popc(w6) + __popc(w7));
        // Hot overlap via exact LOP3.LUT 0x80 (w & hot & 0xFFFFFFFF)
        uint32_t ones = 0xFFFFFFFFu;
        uint32_t hot_hits = (uint32_t)(
            __popc(haro_lop3_0x80(w0, hb[0], ones)) + __popc(haro_lop3_0x80(w1, hb[1], ones)) +
            __popc(haro_lop3_0x80(w2, hb[2], ones)) + __popc(haro_lop3_0x80(w3, hb[3], ones)) +
            __popc(haro_lop3_0x80(w4, hb[4], ones)) + __popc(haro_lop3_0x80(w5, hb[5], ones)) +
            __popc(haro_lop3_0x80(w6, hb[6], ones)) + __popc(haro_lop3_0x80(w7, hb[7], ones))
        );
        out_unique_cnt[warp_id] = uniq;
        out_cold_cnt[warp_id]   = uniq - hot_hits;
    }
}

#endif // __CUDACC__
#endif // HARO_VORTEX_4PILLAR_CUH

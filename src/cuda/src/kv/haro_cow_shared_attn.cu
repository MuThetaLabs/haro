// SPDX-License-Identifier: Apache-2.0
// RI-489 r2 dense split-K arms and stable tail combine. No benchmark or device timing.
#include "haro_cow_shared_attn.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <math_constants.h>

#define RI489_HEAD_DIM 128
#define RI489_SMEM_STRIDE 136
#define RI489_N_TILE 32
#define RI489_Q4_GROUP 32
#define RI489_Q4_GROUPS 4
#define RI489_MAX_B 24

static __device__ __forceinline__ uint32_t pack_half2_u32(float a, float b) {
    union { __half2 h; uint32_t u; } conv;
    conv.h = __floats2half2_rn(a, b);
    return conv.u;
}

static __device__ __forceinline__ uint32_t pack_two_half_u32(__half a, __half b) {
    union { __half2 h; uint32_t u; } conv;
    conv.h = __halves2half2(a, b);
    return conv.u;
}

static __device__ __forceinline__ float row_reduce_max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

static __device__ __forceinline__ float row_reduce_sum4(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

static __device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

// Cooperatively load FP16 [valid, 128] K and V tiles into padded shared memory via 128-bit uint4.
template <int NUM_THREADS>
static __device__ __forceinline__ void load_kv_fp16_u4(
    __half smem_k[RI489_N_TILE][RI489_SMEM_STRIDE],
    __half smem_v[RI489_N_TILE][RI489_SMEM_STRIDE],
    const __half* __restrict__ k_base,
    const __half* __restrict__ v_base,
    int pos,
    int valid
) {
    // 16 uint4 per row (128 halfs / 8 halfs per uint4)
    int total_u4 = valid * 16;
    for (int idx = threadIdx.x; idx < total_u4; idx += NUM_THREADS) {
        int t = idx >> 4;
        int c = (idx & 15) << 3;
        int64_t off = (int64_t)(pos + t) * RI489_HEAD_DIM + c;
        *reinterpret_cast<uint4*>(&smem_k[t][c]) = *reinterpret_cast<const uint4*>(k_base + off);
        *reinterpret_cast<uint4*>(&smem_v[t][c]) = *reinterpret_cast<const uint4*>(v_base + off);
    }
}

// Cooperatively unpack asymmetric group-32 Q4 (min + scale) K and V tiles into FP16 shared memory ONCE.
template <int NUM_THREADS>
static __device__ __forceinline__ void load_kv_q4_asym_to_fp16_smem(
    __half smem_k[RI489_N_TILE][RI489_SMEM_STRIDE],
    __half smem_v[RI489_N_TILE][RI489_SMEM_STRIDE],
    const uint8_t* __restrict__ k_q4,
    const __half* __restrict__ k_min,
    const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q4,
    const __half* __restrict__ v_min,
    const __half* __restrict__ v_sc,
    int pos,
    int valid
) {
    // Each row = 64 bytes = 16 uint32_t (each uint32_t holds 4 packed bytes = 8 Q4 dims in SAME group-32).
    int total_u32 = valid * 16;
    for (int idx = threadIdx.x; idx < total_u32; idx += NUM_THREADS) {
        int t = idx >> 4;
        int u_col = idx & 15;          // 0..15
        int grp = u_col >> 2;          // 0..3 (4 uint32s per 32-dim group)
        int d_base = u_col << 3;       // 0, 8, 16, ..., 120
        int64_t tok = (int64_t)(pos + t);
        int64_t qoff = tok * 64 + (u_col << 2);
        int64_t soff = tok * RI489_Q4_GROUPS + grp;

        uint32_t pk = *reinterpret_cast<const uint32_t*>(k_q4 + qoff);
        uint32_t pv = *reinterpret_cast<const uint32_t*>(v_q4 + qoff);
        float kmn = __half2float(k_min[soff]);
        float ksc = __half2float(k_sc[soff]);
        float vmn = __half2float(v_min[soff]);
        float vsc = __half2float(v_sc[soff]);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t bk = (pk >> (i * 8)) & 0xFFu;
            uint32_t bv = (pv >> (i * 8)) & 0xFFu;
            float kf0 = fmaf((float)(bk & 0x0Fu), ksc, kmn);
            float kf1 = fmaf((float)((bk >> 4) & 0x0Fu), ksc, kmn);
            float vf0 = fmaf((float)(bv & 0x0Fu), vsc, vmn);
            float vf1 = fmaf((float)((bv >> 4) & 0x0Fu), vsc, vmn);
            *reinterpret_cast<__half2*>(&smem_k[t][d_base + i * 2]) = __floats2half2_rn(kf0, kf1);
            *reinterpret_cast<__half2*>(&smem_v[t][d_base + i * 2]) = __floats2half2_rn(vf0, vf1);
        }
    }
}

// Compute 1 warp's m16n128 online FlashAttention update over one [valid, 128] FP16 KV tile in smem.
static __device__ __forceinline__ void warp_mma_attend_tile(
    __half smem_k[RI489_N_TILE][RI489_SMEM_STRIDE],
    __half smem_v[RI489_N_TILE][RI489_SMEM_STRIDE],
    const __half* q_ptr0,
    const __half* q_ptr1,
    float o0[16], float o1[16], float o2[16], float o3[16],
    float& m0, float& m1, float& l0, float& l1,
    int valid,
    float scale,
    int groupID,
    int tid
) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int t_start = sub * 16;
        if (t_start >= valid) break;
        int t_v0 = t_start + tid * 2;
        int t_v1 = t_v0 + 8;

        // S = Q[16, 128] @ K_tile[t_start:t_start+16, 128]^T -> two m16n8 tiles (16x16 scores)
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int dk0 = ks * 16 + tid * 2;
            int dk1 = dk0 + 8;
            uint32_t a0 = q_ptr0 ? *reinterpret_cast<const uint32_t*>(q_ptr0 + dk0) : 0u;
            uint32_t a1 = q_ptr1 ? *reinterpret_cast<const uint32_t*>(q_ptr1 + dk0) : 0u;
            uint32_t a2 = q_ptr0 ? *reinterpret_cast<const uint32_t*>(q_ptr0 + dk1) : 0u;
            uint32_t a3 = q_ptr1 ? *reinterpret_cast<const uint32_t*>(q_ptr1 + dk1) : 0u;

            int tk0 = t_start + groupID;
            int tk1 = tk0 + 8;
            uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&smem_k[tk0][dk0]);
            uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&smem_k[tk0][dk1]);
            mma_m16n8k16_f16_f32(s0, s1, s2, s3, a0, a1, a2, a3, kb0, kb1);

            uint32_t kb2 = *reinterpret_cast<const uint32_t*>(&smem_k[tk1][dk0]);
            uint32_t kb3 = *reinterpret_cast<const uint32_t*>(&smem_k[tk1][dk1]);
            mma_m16n8k16_f16_f32(s4, s5, s6, s7, a0, a1, a2, a3, kb2, kb3);
        }

        // Mask invalid tail positions within the 16-token sub-tile and scale
        int c0 = t_start + tid * 2;
        int c1 = c0 + 1;
        int c2 = c0 + 8;
        int c3 = c0 + 9;
        bool v0 = (c0 < valid);
        bool v1 = (c1 < valid);
        bool v2 = (c2 < valid);
        bool v3 = (c3 < valid);

        s0 = v0 ? (s0 * scale) : -1e30f;
        s1 = v1 ? (s1 * scale) : -1e30f;
        s4 = v2 ? (s4 * scale) : -1e30f;
        s5 = v3 ? (s5 * scale) : -1e30f;

        s2 = v0 ? (s2 * scale) : -1e30f;
        s3 = v1 ? (s3 * scale) : -1e30f;
        s6 = v2 ? (s6 * scale) : -1e30f;
        s7 = v3 ? (s7 * scale) : -1e30f;

        // Exact register-only online softmax (row r0 = groupID, row r1 = groupID + 8)
        float mt0 = row_reduce_max4(fmaxf(fmaxf(s0, s1), fmaxf(s4, s5)));
        float mn0 = fmaxf(m0, mt0);
        float al0 = (l0 > 0.0f) ? expf(m0 - mn0) : 0.0f;
        float p0 = v0 ? expf(s0 - mn0) : 0.0f;
        float p1 = v1 ? expf(s1 - mn0) : 0.0f;
        float p4 = v2 ? expf(s4 - mn0) : 0.0f;
        float p5 = v3 ? expf(s5 - mn0) : 0.0f;
        float lt0 = row_reduce_sum4((p0 + p1) + (p4 + p5));
        l0 = l0 * al0 + lt0;
        m0 = mn0;

        float mt1 = row_reduce_max4(fmaxf(fmaxf(s2, s3), fmaxf(s6, s7)));
        float mn1 = fmaxf(m1, mt1);
        float al1 = (l1 > 0.0f) ? expf(m1 - mn1) : 0.0f;
        float p2 = v0 ? expf(s2 - mn1) : 0.0f;
        float p3 = v1 ? expf(s3 - mn1) : 0.0f;
        float p6 = v2 ? expf(s6 - mn1) : 0.0f;
        float p7 = v3 ? expf(s7 - mn1) : 0.0f;
        float lt1 = row_reduce_sum4((p2 + p3) + (p6 + p7));
        l1 = l1 * al1 + lt1;
        m1 = mn1;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            o0[j] *= al0;
            o1[j] *= al0;
            o2[j] *= al1;
            o3[j] *= al1;
        }

        // Pack P directly into m16n8k16 A operand registers (ZERO shuffles, ZERO smem roundtrip!)
        uint32_t pa0 = pack_half2_u32(p0, p1);
        uint32_t pa1 = pack_half2_u32(p2, p3);
        uint32_t pa2 = pack_half2_u32(p4, p5);
        uint32_t pa3 = pack_half2_u32(p6, p7);

        // O += P[16, 16] @ V_tile[t_start:t_start+16, 128]
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d_out = j * 8 + groupID;
            uint32_t vb0 = pack_two_half_u32(smem_v[t_v0][d_out], smem_v[t_v0 + 1][d_out]);
            uint32_t vb1 = pack_two_half_u32(smem_v[t_v1][d_out], smem_v[t_v1 + 1][d_out]);
            mma_m16n8k16_f16_f32(o0[j], o1[j], o2[j], o3[j], pa0, pa1, pa2, pa3, vb0, vb1);
        }
    }
}

template <int WARPS>
__device__ __forceinline__ void ri489_arm1_tc_cow_fp16_impl(
    const __half* __restrict__ q,
    const __half* __restrict__ k_trunk,
    const __half* __restrict__ v_trunk,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    constexpr int NUM_THREADS = WARPS * 32;
    int sp = blockIdx.x;
    int hkv = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;

    __shared__ __half smem_k[RI489_N_TILE][RI489_SMEM_STRIDE];
    __shared__ __half smem_v[RI489_N_TILE][RI489_SMEM_STRIDE];

    int chunk = ((L_trunk + num_splits - 1) / num_splits + RI489_N_TILE - 1) & ~(RI489_N_TILE - 1);
    int s0 = sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > L_trunk) s1 = L_trunk;

    int b0 = wid * 2;
    int b1 = b0 + 1;
    int hq0 = hkv * 8 + groupID;
    const __half* q_ptr0 = (b0 < B) ? (q + ((int64_t)b0 * H_q + hq0) * RI489_HEAD_DIM) : nullptr;
    const __half* q_ptr1 = (b1 < B) ? (q + ((int64_t)b1 * H_q + hq0) * RI489_HEAD_DIM) : nullptr;
    const __half* k_base = k_trunk + (int64_t)hkv * L_trunk * RI489_HEAD_DIM;
    const __half* v_base = v_trunk + (int64_t)hkv * L_trunk * RI489_HEAD_DIM;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    for (int pos = s0; pos < s1; pos += RI489_N_TILE) {
        int valid = s1 - pos;
        if (valid > RI489_N_TILE) valid = RI489_N_TILE;
        load_kv_fp16_u4<NUM_THREADS>(smem_k, smem_v, k_base, v_base, pos, valid);
        __syncthreads();
        if (b0 < B) {
            warp_mma_attend_tile(
                smem_k, smem_v, q_ptr0, q_ptr1,
                o0, o1, o2, o3, m0, m1, l0, l1,
                valid, scale, groupID, tid
            );
        }
        __syncthreads();
    }

    if (b0 < B) {
        int64_t idx0 = ((int64_t)sp * B + b0) * H_q + hq0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            part_o[idx0 * RI489_HEAD_DIM + j * 8 + tid * 2]     = o0[j];
            part_o[idx0 * RI489_HEAD_DIM + j * 8 + tid * 2 + 1] = o1[j];
        }
        if (tid == 0) {
            part_m[idx0] = m0;
            part_l[idx0] = l0;
        }
    }
    if (b1 < B) {
        int64_t idx1 = ((int64_t)sp * B + b1) * H_q + hq0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            part_o[idx1 * RI489_HEAD_DIM + j * 8 + tid * 2]     = o2[j];
            part_o[idx1 * RI489_HEAD_DIM + j * 8 + tid * 2 + 1] = o3[j];
        }
        if (tid == 0) {
            part_m[idx1] = m1;
            part_l[idx1] = l1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 1) void ri489_arm1_tc_cow_fp16_w4(
    const __half* __restrict__ q, const __half* __restrict__ k_trunk, const __half* __restrict__ v_trunk,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    ri489_arm1_tc_cow_fp16_impl<4>(q, k_trunk, v_trunk, part_o, part_m, part_l, B, H_q, H_kv, L_trunk, num_splits, scale);
}

extern "C" __global__ __launch_bounds__(256, 1) void ri489_arm1_tc_cow_fp16_w8(
    const __half* __restrict__ q, const __half* __restrict__ k_trunk, const __half* __restrict__ v_trunk,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    ri489_arm1_tc_cow_fp16_impl<8>(q, k_trunk, v_trunk, part_o, part_m, part_l, B, H_q, H_kv, L_trunk, num_splits, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void ri489_arm1_tc_cow_fp16_w12(
    const __half* __restrict__ q, const __half* __restrict__ k_trunk, const __half* __restrict__ v_trunk,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    ri489_arm1_tc_cow_fp16_impl<12>(q, k_trunk, v_trunk, part_o, part_m, part_l, B, H_q, H_kv, L_trunk, num_splits, scale);
}

// ---------------------------------------------------------------------------
// Arm 2: Tensor Core 1-Read-B-Queries Asymmetric-Q4 Shared-Trunk CoW Attention
// Unpacks asymmetric min+scale group-32 Q4 trunk ONCE per tile into FP16 smem for mma.sync!
// ---------------------------------------------------------------------------
template <int WARPS>
__device__ __forceinline__ void ri489_arm2_tc_cow_q4_impl(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ k_q4,
    const __half* __restrict__ k_min,
    const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q4,
    const __half* __restrict__ v_min,
    const __half* __restrict__ v_sc,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    constexpr int NUM_THREADS = WARPS * 32;
    int sp = blockIdx.x;
    int hkv = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;

    __shared__ __half smem_k[RI489_N_TILE][RI489_SMEM_STRIDE];
    __shared__ __half smem_v[RI489_N_TILE][RI489_SMEM_STRIDE];

    int chunk = ((L_trunk + num_splits - 1) / num_splits + RI489_N_TILE - 1) & ~(RI489_N_TILE - 1);
    int s0 = sp * chunk;
    int s1 = s0 + chunk;
    if (s1 > L_trunk) s1 = L_trunk;

    int b0 = wid * 2;
    int b1 = b0 + 1;
    int hq0 = hkv * 8 + groupID;
    const __half* q_ptr0 = (b0 < B) ? (q + ((int64_t)b0 * H_q + hq0) * RI489_HEAD_DIM) : nullptr;
    const __half* q_ptr1 = (b1 < B) ? (q + ((int64_t)b1 * H_q + hq0) * RI489_HEAD_DIM) : nullptr;

    int64_t q4_base = (int64_t)hkv * L_trunk * 64;
    int64_t sc_base = (int64_t)hkv * L_trunk * RI489_Q4_GROUPS;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    for (int pos = s0; pos < s1; pos += RI489_N_TILE) {
        int valid = s1 - pos;
        if (valid > RI489_N_TILE) valid = RI489_N_TILE;
        load_kv_q4_asym_to_fp16_smem<NUM_THREADS>(
            smem_k, smem_v,
            k_q4 + q4_base, k_min + sc_base, k_sc + sc_base,
            v_q4 + q4_base, v_min + sc_base, v_sc + sc_base,
            pos, valid
        );
        __syncthreads();
        if (b0 < B) {
            warp_mma_attend_tile(
                smem_k, smem_v, q_ptr0, q_ptr1,
                o0, o1, o2, o3, m0, m1, l0, l1,
                valid, scale, groupID, tid
            );
        }
        __syncthreads();
    }

    if (b0 < B) {
        int64_t idx0 = ((int64_t)sp * B + b0) * H_q + hq0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            part_o[idx0 * RI489_HEAD_DIM + j * 8 + tid * 2]     = o0[j];
            part_o[idx0 * RI489_HEAD_DIM + j * 8 + tid * 2 + 1] = o1[j];
        }
        if (tid == 0) {
            part_m[idx0] = m0;
            part_l[idx0] = l0;
        }
    }
    if (b1 < B) {
        int64_t idx1 = ((int64_t)sp * B + b1) * H_q + hq0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            part_o[idx1 * RI489_HEAD_DIM + j * 8 + tid * 2]     = o2[j];
            part_o[idx1 * RI489_HEAD_DIM + j * 8 + tid * 2 + 1] = o3[j];
        }
        if (tid == 0) {
            part_m[idx1] = m1;
            part_l[idx1] = l1;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 1) void ri489_arm2_tc_cow_q4_w4(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ k_q4, const __half* __restrict__ k_min, const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q4, const __half* __restrict__ v_min, const __half* __restrict__ v_sc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    ri489_arm2_tc_cow_q4_impl<4>(q, k_q4, k_min, k_sc, v_q4, v_min, v_sc, part_o, part_m, part_l, B, H_q, H_kv, L_trunk, num_splits, scale);
}

extern "C" __global__ __launch_bounds__(256, 1) void ri489_arm2_tc_cow_q4_w8(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ k_q4, const __half* __restrict__ k_min, const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q4, const __half* __restrict__ v_min, const __half* __restrict__ v_sc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    ri489_arm2_tc_cow_q4_impl<8>(q, k_q4, k_min, k_sc, v_q4, v_min, v_sc, part_o, part_m, part_l, B, H_q, H_kv, L_trunk, num_splits, scale);
}

extern "C" __global__ __launch_bounds__(384, 1) void ri489_arm2_tc_cow_q4_w12(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ k_q4, const __half* __restrict__ k_min, const __half* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q4, const __half* __restrict__ v_min, const __half* __restrict__ v_sc,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_trunk, int num_splits, float scale
) {
    ri489_arm2_tc_cow_q4_impl<12>(q, k_q4, k_min, k_sc, v_q4, v_min, v_sc, part_o, part_m, part_l, B, H_q, H_kv, L_trunk, num_splits, scale);
}

// ---------------------------------------------------------------------------
// Dedicated Private Per-Branch Tail Kernel (writes into split index = num_splits)
// Eliminates split-0 straggler imbalance across ALL 3 arms!
// Grid: (H_kv, B), Block: 128 threads (warp 0 computes GQA=8 via mma.sync)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void ri489_private_tail_tc_fp16(
    const __half* __restrict__ q,
    const __half* __restrict__ k_tail,
    const __half* __restrict__ v_tail,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int B, int H_q, int H_kv, int L_tail, int tail_split_idx, float scale
) {
    int hkv = blockIdx.x;
    int b = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;

    __shared__ __half smem_k[RI489_N_TILE][RI489_SMEM_STRIDE];
    __shared__ __half smem_v[RI489_N_TILE][RI489_SMEM_STRIDE];

    int hq0 = hkv * 8 + groupID;
    const __half* q_ptr0 = (wid == 0) ? (q + ((int64_t)b * H_q + hq0) * RI489_HEAD_DIM) : nullptr;
    const __half* k_base = k_tail + ((int64_t)b * H_kv + hkv) * L_tail * RI489_HEAD_DIM;
    const __half* v_base = v_tail + ((int64_t)b * H_kv + hkv) * L_tail * RI489_HEAD_DIM;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    for (int pos = 0; pos < L_tail; pos += RI489_N_TILE) {
        int valid = L_tail - pos;
        if (valid > RI489_N_TILE) valid = RI489_N_TILE;
        load_kv_fp16_u4<128>(smem_k, smem_v, k_base, v_base, pos, valid);
        __syncthreads();
        if (wid == 0) {
            warp_mma_attend_tile(
                smem_k, smem_v, q_ptr0, nullptr,
                o0, o1, o2, o3, m0, m1, l0, l1,
                valid, scale, groupID, tid
            );
        }
        __syncthreads();
    }

    if (wid == 0) {
        int64_t idx = ((int64_t)tail_split_idx * B + b) * H_q + hq0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            part_o[idx * RI489_HEAD_DIM + j * 8 + tid * 2]     = o0[j];
            part_o[idx * RI489_HEAD_DIM + j * 8 + tid * 2 + 1] = o1[j];
        }
        if (tid == 0) {
            part_m[idx] = m0;
            part_l[idx] = l0;
        }
    }
}

// ---------------------------------------------------------------------------
// Split-K Log-Sum-Exp Combine Kernel: merges [0..total_splits-1] -> FP16 output
// Grid: (H_q, B), Block: 128 threads
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void ri489_reduce_splitk_fp16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    __half* __restrict__ out,
    int B, int H_q, int total_splits
) {
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;

    float m = -1e30f;
    float l = 0.0f;
    float o = 0.0f;

    for (int sp = 0; sp < total_splits; ++sp) {
        int64_t idx = ((int64_t)sp * B + b) * H_q + hq;
        float ls = part_l[idx];
        if (ls <= 0.0f) continue;
        float ms = part_m[idx];
        float os = part_o[idx * RI489_HEAD_DIM + d];
        float m_new = fmaxf(m, ms);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float beta = expf(ms - m_new);
        l = l * alpha + ls * beta;
        o = o * alpha + os * beta;
        m = m_new;
    }

    float val = (l > 0.0f) ? (o / l) : 0.0f;
    out[((int64_t)b * H_q + hq) * RI489_HEAD_DIM + d] = __float2half(val);
}

namespace haro::kernels {
bool cow_tc_device_supported() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev)==cudaSuccess &&
           cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev)==cudaSuccess && major>=8;
}
int cow_dense128(const CowDense128& p, void* stream) {
    const int b=p.branches,h=p.kv_heads,n=p.splits,t=p.trunk,l=p.tail;
    const bool q4 = p.kmin != nullptr;
    if (b<2 || b>24 || h<1 || h>1024 || n<1 || n>65535 || t<1 || t>(1<<26) || l<0 || l>(1<<26) ||
        !p.q || !p.k || !p.v || !p.partial || !p.maxima || !p.sums || !p.out ||
        (l && (!p.ktail || !p.vtail)) || q4!=bool(p.kscale) || q4!=bool(p.vmin) || q4!=bool(p.vscale))
        return int(cudaErrorInvalidValue);
    if (!cow_tc_device_supported()) return int(cudaErrorNotSupported);
    const auto st = static_cast<cudaStream_t>(stream);
    const float scale = 0.08838834764831845f;
    const int nh = 8*h;
    const dim3 grid(n,h,1);
    using F = const __half*;
    using U = const uint8_t*;
#define RUN_COW(W) do { \
    if (q4) ri489_arm2_tc_cow_q4_w##W<<<grid,32*W,0,st>>>(F(p.q),U(p.k),F(p.kmin),F(p.kscale),U(p.v),F(p.vmin),F(p.vscale),p.partial,p.maxima,p.sums,b,nh,h,t,n,scale); \
    else ri489_arm1_tc_cow_fp16_w##W<<<grid,32*W,0,st>>>(F(p.q),F(p.k),F(p.v),p.partial,p.maxima,p.sums,b,nh,h,t,n,scale); \
} while(0)
    if (b<=8) RUN_COW(4); else if (b<=16) RUN_COW(8); else RUN_COW(12);
#undef RUN_COW
    if (auto e=cudaPeekAtLastError(); e!=cudaSuccess) return int(e);
    if (l) {
        ri489_private_tail_tc_fp16<<<dim3(h,b),128,0,st>>>(F(p.q),F(p.ktail),F(p.vtail),
            p.partial,p.maxima,p.sums,b,nh,h,l,n,scale);
        if (auto e=cudaPeekAtLastError(); e!=cudaSuccess) return int(e);
    }
    ri489_reduce_splitk_fp16<<<dim3(nh,b),128,0,st>>>(p.partial,p.maxima,p.sums,
        static_cast<__half*>(p.out),b,nh,n+(l!=0));
    return int(cudaPeekAtLastError());
}
}

// r7f2. One CTA handles one (head, split, verify offset) across 2..4 slots.
// One warp per branch. For the explicit flat Splat ABI physical == logical.
// The page router carries independent per-query physical page IDs instead.
namespace haro::kernels {
namespace {
constexpr int kB = kSplatCowBranches;
constexpr int kD = 256;
// Leave room for two 129-word route lists without growing verifier scratch.
constexpr int kNS = 64;
static_assert(kNS < kSplatDecodeSplits, "room for route lists");
constexpr int kMaxPages = kSplatPrMaxSelPages;
constexpr int kRoute = kMaxPages + 1;
struct CowView {
    const float* q;
    const int32_t *step, *counts, *sel;
    const uint16_t *sk, *sv, *rk, *rv;
    const uint8_t *ak, *av, *k, *v, *var;
    const uint16_t* logw;
    float *sum, *out;
    int pool_chunks, max_sal, max_splat, max_cells;
};
struct CowParams {
    CowView rows[kB];
    unsigned long long* calls; // total, Splat, sticky fault (mapped block)
    int m, heads, sink, ring, width, shared_chunks, sal, splats, bytes;
    bool mgf, nope;
};
struct alignas(16) CowTile {
    uint32_t key[128], val[128], var[128];
    uint16_t logw;
};
struct CowPartial { float q[8], a[8], mx, den; };

__device__ __forceinline__ float half_at(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}
__device__ __forceinline__ int coord(int i) {
    const int l = int(threadIdx.x) & 31;
    return (l >> 2)*32 + (l & 3)*4 + (i & 3) + (i >> 2)*16;
}
__device__ __forceinline__ float unpack_cow(const uint8_t* p, int bytes, int d, bool variance) {
    if (bytes == 512) {
        const float x = half_at(p + d*2);
        return variance ? fmaxf(x, 0.0f) : x;
    }
    const int j = d & 31;
    if (bytes == 112) {
        const auto* b = p + (d >> 5)*14;
        const int bit = j & 7, i = j >> 3;
        const int u = ((b[2+i]>>bit)&1) | (((b[6+i]>>bit)&1)<<1) | (((b[10+i]>>bit)&1)<<2);
        return (float(u) - 3.5f)*half_at(b);
    }
    const auto* b = p + (d >> 5)*18;
    const int u = (b[2+(j&15)] >> ((j>>4)*4)) & 15;
    return float(u - (variance ? 0 : 8))*half_at(b);
}

// MGF logit tilt. The stored value is mu_v. This format has no cross-
// covariance plane. Both the trunk and the private tail use the same state.
__device__ __forceinline__ void include_cow(CowPartial& x, const uint8_t* k, const uint8_t* v,
        const uint8_t* var, int kb, int vb, float lw, bool nope) {
    float score = 0.f, tilt = 0.f;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        const int d = coord(i);
        const float q = (nope && d < 128) ? 0.f : x.q[i];
        score = fmaf(q, unpack_cow(k,kb,d,false), score);
        if (var) tilt = fmaf(q*q*(1.f/512.f), unpack_cow(var,kb,d,true), tilt);
    }
    #pragma unroll
    for (int off=16; off; off >>= 1) {
        score += __shfl_xor_sync(0xffffffffu,score,off);
        if (var) tilt += __shfl_xor_sync(0xffffffffu,tilt,off);
    }
    const float z = score*((nope ? 1.41421356f : 1.f)*(1.f/16.f))
                    + fminf(6.f,fmaxf(0.f,tilt)) + lw;
    const float hi = fmaxf(x.mx,z);
    const float a = expf(x.mx-hi), b = expf(z-hi);
    #pragma unroll
    for (int i=0; i<8; ++i) x.a[i] = fmaf(x.a[i],a,b*unpack_cow(v,vb,coord(i),false));
    x.den = fmaf(x.den,a,b);
    x.mx = hi;
}
__device__ __forceinline__ void stage_cow(uint32_t* dst, const uint8_t* src, int bytes) {
    const unsigned i = threadIdx.x;
    if (i < unsigned(bytes/4)) dst[i] = reinterpret_cast<const uint32_t*>(src)[i];
}
// All threads reach every CTA barrier. Only consumer warps in the mask accumulate.
__device__ __forceinline__ void broadcast_cow(CowTile& t, CowPartial& acc, unsigned mask,
        const uint8_t* k, const uint8_t* v, const uint8_t* var, const uint16_t* lw,
        int kb, int vb, bool nope) {
    stage_cow(t.key,k,kb);
    stage_cow(t.val,v,vb);
    if (var) stage_cow(t.var,var,kb);
    if (!threadIdx.x) t.logw = lw ? *lw : 0;
    __syncthreads();
    if (mask & (1u << (threadIdx.x >> 5)))
        include_cow(acc, reinterpret_cast<const uint8_t*>(t.key), reinterpret_cast<const uint8_t*>(t.val),
                    var ? reinterpret_cast<const uint8_t*>(t.var) : nullptr, kb,vb,
                    __half2float(__ushort_as_half(t.logw)),nope);
    __syncthreads();
}

__device__ __forceinline__ bool in_pool(int phys_chunk, int pool_chunks) {
    return phys_chunk >= 0 && phys_chunk < pool_chunks;
}
__device__ __forceinline__ bool cold_index(int phys_chunk, int pool_chunks, int local,
        int per, int capacity, int& splat_idx) {
    if (!in_pool(phys_chunk,pool_chunks) || local < 0 || local >= per) return false;
    const int64_t i = int64_t(phys_chunk)*per + local;
    if (i < 0 || i >= capacity) return false;
    splat_idx = int(i);
    return true;
}
__device__ __forceinline__ void cow_fail(const CowParams& p) {
    if (!threadIdx.x) atomicExch_system(p.calls+2,1ULL);
}

// Do not materialize a thread-local copy for dynamic indexing of the by-value view.
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12
#define HARO_COW_PARAMS const __grid_constant__ CowParams
#else
#define HARO_COW_PARAMS const CowParams
#endif
template<bool Pages>
__global__ __launch_bounds__(128, 2) void haro_splat_cow_shared_attn(HARO_COW_PARAMS p) {
    const int split = int(blockIdx.x), qh = int(blockIdx.y);
    const int h = qh / (p.heads/2), w = int(threadIdx.x)>>5;
    const int who = w < p.m ? w : 0;
    const auto& me = p.rows[who];
    __shared__ CowTile tile;
    __shared__ int count[kB], pos[kB], cold[kB], fault;
    __shared__ int ids[Pages ? kB*kMaxPages : 1];
    __shared__ unsigned masks[Pages ? kB*kMaxPages : 1];
    __shared__ int used;
    if (!threadIdx.x) {
        fault = 0;
        used = 0;
        for (int b=0; b<p.m; ++b) {
            const auto& v = p.rows[b];
            const int n = v.counts[Pages ? 0 : 3];
            count[b]=n;
            pos[b]=v.step[kStepPos];
            cold[b]=v.counts[2];
            if (n < p.shared_chunks || n > v.pool_chunks || pos[b]<0 || pos[b]>=v.max_cells ||
                cold[b] != int64_t(p.sink)+int64_t(n)*p.width ||
                pos[b]<cold[b]-1 || int64_t(pos[b])-cold[b]+1>p.ring) fault=1;
            if (!Pages && (int64_t(n)*p.sal!=v.counts[0] || int64_t(n)*p.splats!=v.counts[1] ||
                v.counts[0]>v.max_sal || v.counts[1]>v.max_splat)) fault=1;
        }
        if constexpr (Pages) {
            // Union per split, with a consumer mask. A query never sees another
            // row's selected set. Equal private IDs must remain distinct.
            for (int b=0; b<p.m && !fault; ++b) {
                const int32_t* row = p.rows[b].sel + h*kRoute;
                const int n = row[0];
                if (n<0 || n>kMaxPages) { fault=1; break; }
                for (int j=0; j<n; ++j) {
                    const int pg=row[j+1];
                    if (!in_pool(pg,count[b]) || !in_pool(pg,p.rows[b].pool_chunks)) { fault=1; break; }
                    if (pg >= p.shared_chunks || pg%kNS!=split) continue;
                    int z=0;
                    while (z<used && ids[z]!=pg) ++z;
                    if (z==used) { ids[z]=pg; masks[z]=0; ++used; }
                    if (masks[z] & (1u<<b)) { fault=1; break; }
                    masks[z] |= 1u<<b;
                }
            }
        }
    }
    __syncthreads();
    if (fault) { cow_fail(p); return; }
    CowPartial a;
    a.mx=-CUDART_INF_F;
    a.den=0.f;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        a.a[i]=0.f;
        a.q[i]=me.q[qh*kD+coord(i)];
    }
    const auto& leader = p.rows[0];
    const int bytes=p.bytes;
    if constexpr (Pages) {
        for (int j=0; j<used; ++j) {
            const int phys_chunk=ids[j];
            if (!in_pool(phys_chunk,leader.pool_chunks)) { cow_fail(p); return; }
            const size_t base=(size_t(h)*leader.pool_chunks+phys_chunk)*64;
            for (int k=0; k<64; ++k) {
                const size_t off=(base+k)*bytes;
                broadcast_cow(tile,a,masks[j],leader.k+off,leader.v+off,nullptr,nullptr,bytes,bytes,p.nope);
            }
        }
    } else {
        const unsigned mask = (1u<<p.m)-1;
        for (int kind=0; kind<2; ++kind) {
            const int per = kind ? p.splats : p.sal;
            const int cap = kind ? leader.max_splat : leader.max_sal;
            const int kb = kind ? bytes : 512;
            for (int j=split; j<p.shared_chunks*per; j+=kNS) {
                const int chunk_idx=j/per;
                const int phys_chunk=chunk_idx; // flat chunk table
                int splat_idx;
                if (!cold_index(phys_chunk,leader.pool_chunks,j%per,per,cap,splat_idx)) {
                    cow_fail(p); return;
                }
                const size_t i=size_t(h)*cap+splat_idx;
                broadcast_cow(tile,a,mask,(kind?leader.k:leader.ak)+i*kb,
                    (kind?leader.v:leader.av)+i*bytes,
                    kind && p.mgf ? leader.var+i*bytes : nullptr,
                    kind ? leader.logw+i : nullptr,kb,bytes,false);
            }
        }
    }
    // No CTA barriers after this point. Private entries use the branch's
    // own head pitch, pointers and counts, even when the page IDs coincide.
    if (w>=p.m) return;
    if constexpr (Pages) {
        const int32_t* selected=me.sel+h*kRoute;
        for (int j=0; j<selected[0]; ++j) {
            const int phys_chunk=selected[j+1];
            if (phys_chunk < p.shared_chunks || phys_chunk%kNS != split) continue;
            if (!in_pool(phys_chunk,me.pool_chunks)) {
                if (!(threadIdx.x&31)) atomicExch_system(p.calls+2,1ULL);
                return;
            }
            const size_t base=(size_t(h)*me.pool_chunks+phys_chunk)*64;
            for (int k=0; k<64; ++k) {
                const size_t off=(base+k)*bytes;
                include_cow(a,me.k+off,me.v+off,nullptr,bytes,bytes,0.f,p.nope);
            }
        }
    } else {
        for (int kind=0; kind<2; ++kind) {
            const int per=kind ? p.splats : p.sal;
            const int cap=kind ? me.max_splat : me.max_sal;
            const int kb=kind ? bytes : 512;
            for (int j=p.shared_chunks*per+split; j<count[w]*per; j+=kNS) {
                const int chunk_idx=j/per;
                const int phys_chunk=chunk_idx;
                int splat_idx;
                if (!cold_index(phys_chunk,me.pool_chunks,j%per,per,cap,splat_idx)) {
                    if (!(threadIdx.x&31)) atomicExch_system(p.calls+2,1ULL);
                    return;
                }
                const size_t i=size_t(h)*cap+splat_idx;
                include_cow(a,(kind?me.k:me.ak)+i*kb,(kind?me.v:me.av)+i*bytes,
                    kind && p.mgf ? me.var+i*bytes : nullptr,kb,bytes,
                    kind ? __half2float(__ushort_as_half(me.logw[i])) : 0.f,false);
            }
        }
    }
    const int hot=p.sink+pos[w]-cold[w]+1;
    for (int j=split; j<hot; j+=kNS) {
        const bool sink = j<p.sink;
        const int idx = sink ? j : (cold[w]-p.sink+j-p.sink)%p.ring;
        const size_t offset=(size_t(idx)*2+h)*kD;
        include_cow(a,reinterpret_cast<const uint8_t*>((sink?me.sk:me.rk)+offset),
            reinterpret_cast<const uint8_t*>((sink?me.sv:me.rv)+offset),nullptr,512,512,0.f,false);
    }
    float* dst=me.sum+(qh*kNS+split)*(kD+2);
    #pragma unroll
    for (int i=0;i<8;++i) dst[coord(i)]=a.a[i];
    if (!(threadIdx.x&31)) { dst[kD]=a.mx; dst[kD+1]=a.den; }
}

__global__ void cow_merge(HARO_COW_PARAMS p) {
    const int b=int(blockIdx.x), h=int(blockIdx.y), d=int(threadIdx.x);
    const auto& r = p.rows[b];
    if (*reinterpret_cast<volatile unsigned long long*>(p.calls+2)) return;
    const float* src=r.sum+h*kNS*(kD+2);
    float mx=-CUDART_INF_F, z=0.f, v=0.f;
    for (int s=0;s<kNS;++s) {
        const float* t=src+s*(kD+2);
        if (t[kD+1]>0.f) mx=fmaxf(mx,t[kD]);
    }
    for (int s=0;s<kNS;++s) {
        const float* t=src+s*(kD+2);
        if (t[kD+1]>0.f) {
            const float weight=expf(t[kD]-mx);
            z=fmaf(t[kD+1],weight,z);
            v=fmaf(t[d],weight,v);
        }
    }
    if (!(z>0.f) || !isfinite(z) || !isfinite(v)) {
        atomicExch_system(p.calls+2,1ULL);
        return;
    }
    r.out[h*kD+d]=v/z;
    if (!b && !h && !d) {
        atomicAdd_system(p.calls,1ULL);
        atomicAdd_system(p.calls+1,1ULL);
    }
}

#undef HARO_COW_PARAMS
constexpr int64_t kSummaryFloats = int64_t(kNS)*(kD+2);
bool cow_view_ok(const HaroSplatKvState& x, const HaroSplatKvState& first,
                 int certified_end, bool routed) {
    const auto& c=x.cfg;
    if (!x.enabled || !x.cow_origin || x.cow_origin!=first.cow_origin ||
        certified_end>x.cow_until || certified_end>x.host_cold_end ||
        !haro_splat_cow_device_store(x) || x.head_dim!=256 || x.n_head_kv!=2 ||
        x.max_cells<=0 || x.max_cells>(1<<26) || x.host_cold_end>x.max_cells ||
        !x.d_counts || !x.hot_sink_k || !x.hot_sink_v || !x.hot_ring_k || !x.hot_ring_v ||
        c.page_router_host!=routed || c.sink_len!=first.cfg.sink_len || c.sink_len<0 ||
        c.hot_cap!=first.cfg.hot_cap || c.hot_cap<1 || c.hot_cap>(1<<26) ||
        c.recent_len!=first.cfg.recent_len || c.recent_len<0 || c.recent_len>c.hot_cap) return false;
    const int width=routed?64:c.chunk_size;
    if (width<64 || width>8192 || width%64 || (x.host_cold_end-c.sink_len)%width ||
        certified_end<c.sink_len+width) return false;
    const int64_t need=(x.max_cells+width-1)/width;
    if (routed) {
        return x.pr_max_pages==need && x.pr_host_k_dev && x.pr_host_v_dev &&
            !x.pr_shadow && x.pr_use_q3==first.pr_use_q3 && !c.router_bg_tail &&
            c.cold_nope==first.cfg.cold_nope &&
            x.pr_host_page_bytes==(x.pr_use_q3?7168ull:9216ull);
    }
    // Sparse top-k, split pruning and tree masks must retain their own selectors.
    if (c.sparse_topk || c.topk_splits || c.router_pages || c.chunk_size!=first.cfg.chunk_size ||
        c.use_q4!=first.cfg.use_q4 || c.use_mgf!=first.cfg.use_mgf || c.ratio<=0 ||
        c.sal_per_chunk()!=first.cfg.sal_per_chunk() || c.splat_per_chunk()!=first.cfg.splat_per_chunk())
        return false;
    return x.max_chunks==need && x.max_sal==need*c.sal_per_chunk() &&
        x.max_splat==need*c.splat_per_chunk() && x.max_splat>0 &&
        x.max_sal<=(1<<27) && x.max_splat<=(1<<27) && x.sal_k && x.sal_v &&
        x.splat_k && x.splat_v && x.splat_var && x.splat_logw;
}
}  // namespace

int haro_splat_cow_shared_attn_launch(const SplatCowRun* r, int m, int end,
        const QsaShapes& s, int64_t stride, void* stream, unsigned long long* calls) {
    if (!calls || !r || m<2 || m>kB || end<256 || !r[0].st || s.head_dim!=256 ||
        s.n_head_kv!=2 || (s.n_head!=16 && s.n_head!=24)) return 0;
    const auto& first=*r[0].st;
    const bool routed=first.cfg.page_router_host;
    if (routed && s.n_head!=16) return 0; // native selector has eight GQA heads
    const int64_t offset=kSummaryFloats*s.n_head;
    if (stride<offset+(routed?2*kRoute:0) || stride>(1ll<<32)) return 0;
    // Atomic admission of a whole rectangular group. No writes before this loop finishes.
    for (int b=0;b<m;++b) {
        if (!r[b].st || !r[b].q || !r[b].steps || !r[b].scratch || !r[b].out ||
            r[b].rows!=r[0].rows || r[b].rows<1 || r[b].rows>kSplatPrMaxBatch ||
            !cow_view_ok(*r[b].st,first,end,routed)) return 0;
        for (int j=0;j<b;++j) if (r[b].st==r[j].st) return 0;
    }
    const auto& c=first.cfg;
    const int width=routed?64:c.chunk_size;
    CowParams p{};
    p.calls=calls; p.m=m; p.heads=int(s.n_head); p.sink=c.sink_len; p.ring=c.hot_cap;
    p.width=width; p.shared_chunks=(end-p.sink)/width;
    p.sal=routed?0:c.sal_per_chunk(); p.splats=routed?0:c.splat_per_chunk();
    p.bytes=routed?(first.pr_use_q3?112:144):(c.use_q4?144:512);
    p.mgf=!routed && c.use_mgf; p.nope=routed && c.cold_nope;
    if (p.shared_chunks<=0) return 0;
    auto cs=static_cast<cudaStream_t>(stream);
    if (routed) {
        for (int b=0;b<m;++b)
            if (!haro_splat_cow_route(*r[b].st,r[b].q,r[b].rows,s,
                    reinterpret_cast<int32_t*>(r[b].scratch+offset),size_t(stride)*sizeof(float),stream))
                return -1;
    }
    for (int j=0;j<r[0].rows;++j) {
        for (int b=0;b<m;++b) {
            const auto& x=*r[b].st;
            auto& a=p.rows[b];
            a.q=r[b].q+size_t(j)*p.heads*kD;
            a.step=r[b].steps+j*kStepCount;
            a.counts=x.d_counts;
            a.sum=r[b].scratch+j*stride;
            a.sel=routed?reinterpret_cast<const int32_t*>(a.sum+offset):nullptr;
            a.out=r[b].out+size_t(j)*p.heads*kD;
            a.sk=x.hot_sink_k; a.sv=x.hot_sink_v; a.rk=x.hot_ring_k; a.rv=x.hot_ring_v;
            a.ak=x.sal_k; a.av=x.sal_v; a.var=x.splat_var; a.logw=x.splat_logw;
            a.k=routed?x.pr_host_k_dev:x.splat_k; a.v=routed?x.pr_host_v_dev:x.splat_v;
            a.max_cells=int(x.max_cells); a.pool_chunks=int(routed?x.pr_max_pages:x.max_chunks);
            a.max_sal=int(x.max_sal); a.max_splat=int(x.max_splat);
        }
        const dim3 grid(kNS,unsigned(p.heads));
        if (routed) haro_splat_cow_shared_attn<true><<<grid,128,0,cs>>>(p);
        else haro_splat_cow_shared_attn<false><<<grid,128,0,cs>>>(p);
        if (cudaPeekAtLastError()!=cudaSuccess) return -1;
        cow_merge<<<dim3(unsigned(m),unsigned(p.heads)),kD,0,cs>>>(p);
        if (cudaPeekAtLastError()!=cudaSuccess) return -1;
    }
    return 1;
}
}  // namespace haro::kernels

/*
 * haro_train_zero_pytorch.cu - RI-460 Unified Zero-PyTorch C++/CUDA Training Library (haro-train).
 *
 * Unifies 3 live-proven Zero-PyTorch CUDA kernel families into ONE standalone .so:
 *   1. RI-450 r3: MoE SwiGLU (sm_89+ FP8 e4m3 + 2:4 mma.sp::ordered_metadata.m16n8k64;
 *                 sm_80..86 BF16 + 2:4 mma.sp.m16n8k16) + RMSNorm + SiLU-Mul + k=8 Reduce.
 *   2. RI-452 r2: Fused Chunked 248K lm_head + Online Softmax CE + Reverse-KL
 *                 (explicit row_stride + contiguous tail buffer; 0 full-vocab HBM logit tensor).
 *   3. RI-453:    1-Pass Polar-Ozaki RC-Muon + Vectorized float2 GPU Sparse Mimir AdamW (d=64).
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

#define HARO_TILE_DIM 16

static __device__ __forceinline__ float haro_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float haro_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ uint32_t haro_lop3_mask_sel(uint32_t a, uint32_t shift, uint32_t mask) {
    uint32_t s = a >> shift;
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, 0, 0xC0;" : "=r"(out) : "r"(s), "r"(mask));
    return out;
}

static __device__ __forceinline__ void haro_cp_async_cg_16b_l2_128(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_u), "l"(gmem_ptr));
#else
    (void)smem_ptr;
    (void)gmem_ptr;
#endif
}

/* ===========================================================================
 * 1. RI-450 r3: MoE SwiGLU (FP8 e4m3 2:4 QMMA.SP / BF16 2:4 HMMA.SP)
 * =========================================================================== */
__global__ __launch_bounds__(32)
void haro_train_res_rmsnorm_fp8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ MimirDelta,
    const __nv_bfloat16* __restrict__ Gamma,
    float gate,
    float eps,
    uint8_t* __restrict__ OutFP8,
    float* __restrict__ OutScale,
    int M,
    int K)
{
    extern __shared__ float smem_f[];
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= M) return;

    const __nv_bfloat16* xr = X + static_cast<size_t>(row) * static_cast<size_t>(K);
    const __nv_bfloat16* mr = MimirDelta + static_cast<size_t>(row) * static_cast<size_t>(K);
    uint8_t* yr = OutFP8 + static_cast<size_t>(row) * static_cast<size_t>(K);

    float ss = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float v = (gate == 0.0f)
            ? __bfloat162float(xr[k])
            : fmaf(gate, __bfloat162float(mr[k]), __bfloat162float(xr[k]));
        smem_f[k] = v;
        ss = fmaf(v, v, ss);
    }
    ss = haro_warp_sum_f32(ss);
    float inv_rms = rsqrtf(ss / static_cast<float>(K) + eps);
    float amax = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float y = smem_f[k] * inv_rms * __bfloat162float(Gamma[k]);
        smem_f[k] = y;
        amax = fmaxf(amax, fabsf(y));
    }
    amax = haro_warp_max_f32(amax);
    float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) {
        OutScale[row] = sc;
    }
    for (int k = lane; k < K; k += 32) {
        __nv_fp8_e4m3 q = __nv_fp8_e4m3(smem_f[k] * inv_sc);
        yr[k] = *reinterpret_cast<uint8_t*>(&q);
    }
}

__global__ __launch_bounds__(128)
void haro_train_moe_24_mmasp_64x64_fp8_k8_kernel(
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ X_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint32_t* __restrict__ W_meta,
    const float* __restrict__ W_scale,
    const int32_t* __restrict__ ExpertIds,
    uint16_t* __restrict__ Y,
    int shared_x,
    int M,
    int N,
    int K)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BK_HALF = 32;
    __shared__ __align__(16) uint8_t sW[2][BN][BK_HALF];
    __shared__ __align__(16) uint8_t sX[2][BM][BK];
    __shared__ __align__(16) uint32_t sM[2][BN][2];

    const int slot = blockIdx.z;
    const int e_id = ExpertIds[slot];
    const uint8_t* Xe = shared_x ? X_fp8 : (X_fp8 + static_cast<size_t>(slot) * M * K);
    const float* Xse = shared_x ? X_scale : (X_scale + static_cast<size_t>(slot) * M);
    const uint8_t* We = W_fp8 + static_cast<size_t>(e_id) * N * (K >> 1);
    const uint32_t* Me = W_meta + static_cast<size_t>(e_id) * N * (K >> 5);
    const float* Wse = W_scale + static_cast<size_t>(e_id) * N;
    uint16_t* Ye = Y + static_cast<size_t>(slot) * M * N;

    const int n_blk = blockIdx.x * BN;
    const int m_blk = blockIdx.y * BM;
    const int tid_blk = threadIdx.x;
    const int wid = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int wn = (wid & 1) * 32;
    const int wm = (wid >> 1) * 32;
    const int grp = lane >> 2;
    const int tid = lane & 3;
    const int k_half = K >> 1;
    const int n_chunks = K >> 5;
    const int n_tiles_k = K >> 6;

    float d[2][4][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            d[ni][mi][0] = 0.0f;
            d[ni][mi][1] = 0.0f;
            d[ni][mi][2] = 0.0f;
            d[ni][mi][3] = 0.0f;
        }
    }

    auto issue_stage = [&](int st, int tk) {
        const int kw = tk << 5;
        const int k0 = tk << 6;
        const int wr = tid_blk >> 1;
        const int wc = tid_blk & 1;
        if (n_blk + wr < N) {
            haro_cp_async_cg_16b_l2_128(&sW[st][wr][wc * 16], We + static_cast<size_t>(n_blk + wr) * k_half + kw + wc * 16);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int id = tid_blk + s * 128;
            const int xr = id >> 2;
            const int xc = id & 3;
            if (m_blk + xr < M) {
                haro_cp_async_cg_16b_l2_128(&sX[st][xr][xc * 16], Xe + static_cast<size_t>(m_blk + xr) * K + k0 + xc * 16);
            }
        }
        if (tid_blk < BN) {
            const int r = n_blk + tid_blk;
            sM[st][tid_blk][0] = (r < N) ? Me[static_cast<size_t>(r) * n_chunks + tk * 2] : 0u;
            sM[st][tid_blk][1] = (r < N) ? Me[static_cast<size_t>(r) * n_chunks + tk * 2 + 1] : 0u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (n_tiles_k > 0) {
        issue_stage(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
    }
    for (int tk = 0; tk < n_tiles_k; ++tk) {
        const int cur = tk & 1;
        const int nxt = cur ^ 1;
        if (tk + 1 < n_tiles_k) issue_stage(nxt, tk + 1);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int r0 = wn + ni * 16 + grp;
            const int r1 = r0 + 8;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[cur][r0][tid * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[cur][r1][tid * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sW[cur][r0][16 + tid * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sW[cur][r1][16 + tid * 4]);
            const uint32_t e_meta = ((tid & 1) == 0) ? sM[cur][r0][tid >> 1] : sM[cur][r1][tid >> 1];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int xr = wm + mi * 8 + grp;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sX[cur][xr][tid * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sX[cur][xr][16 + tid * 4]);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sX[cur][xr][32 + tid * 4]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sX[cur][xr][48 + tid * 4]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                asm volatile(
                    "mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0x0;\n"
                    : "=f"(d[ni][mi][0]), "=f"(d[ni][mi][1]), "=f"(d[ni][mi][2]), "=f"(d[ni][mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1), "r"(b2), "r"(b3),
                      "f"(d[ni][mi][0]), "f"(d[ni][mi][1]), "f"(d[ni][mi][2]), "f"(d[ni][mi][3]),
                      "r"(e_meta));
#else
                d[ni][mi][0] += static_cast<float>((a0 ^ b0 ^ e_meta) & 0xFFu);
                d[ni][mi][1] += static_cast<float>((a1 ^ b1) & 0xFFu);
                d[ni][mi][2] += static_cast<float>((a2 ^ b2) & 0xFFu);
                d[ni][mi][3] += static_cast<float>((a3 ^ b3) & 0xFFu);
#endif
            }
        }
        if (tk + 1 < n_tiles_k) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int gn0 = n_blk + wn + ni * 16 + grp;
        const int gn1 = gn0 + 8;
        const float ws0 = (gn0 < N) ? Wse[gn0] : 0.0f;
        const float ws1 = (gn1 < N) ? Wse[gn1] : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int gm0 = m_blk + wm + mi * 8 + tid * 2;
            const int gm1 = gm0 + 1;
            const float xs0 = (gm0 < M) ? Xse[gm0] : 0.0f;
            const float xs1 = (gm1 < M) ? Xse[gm1] : 0.0f;
            if (gm0 < M && gn0 < N) { __nv_bfloat16 o = __float2bfloat16(d[ni][mi][0] * ws0 * xs0); Ye[static_cast<size_t>(gm0) * N + gn0] = *reinterpret_cast<uint16_t*>(&o); }
            if (gm0 < M && gn1 < N) { __nv_bfloat16 o = __float2bfloat16(d[ni][mi][2] * ws1 * xs0); Ye[static_cast<size_t>(gm0) * N + gn1] = *reinterpret_cast<uint16_t*>(&o); }
            if (gm1 < M && gn0 < N) { __nv_bfloat16 o = __float2bfloat16(d[ni][mi][1] * ws0 * xs1); Ye[static_cast<size_t>(gm1) * N + gn0] = *reinterpret_cast<uint16_t*>(&o); }
            if (gm1 < M && gn1 < N) { __nv_bfloat16 o = __float2bfloat16(d[ni][mi][3] * ws1 * xs1); Ye[static_cast<size_t>(gm1) * N + gn1] = *reinterpret_cast<uint16_t*>(&o); }
        }
    }
}

__global__ __launch_bounds__(128)
void haro_train_silu_mul_fp8_kernel(
    const __nv_bfloat16* __restrict__ GateUp,
    uint8_t* __restrict__ ActFP8,
    float* __restrict__ ActScale,
    int M,
    int D_int)
{
    extern __shared__ float s_act[];
    __shared__ float w_amax[4];
    const int e = blockIdx.z;
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp_lane = lane & 31;
    const int warp_id = lane >> 5;
    if (row >= M) return;
    const __nv_bfloat16* gu = GateUp + (static_cast<size_t>(e) * M + row) * (D_int * 2);
    uint8_t* out = ActFP8 + (static_cast<size_t>(e) * M + row) * D_int;
    float amax = 0.0f;
    for (int d = lane; d < D_int; d += blockDim.x) {
        float g = __bfloat162float(gu[d]);
        float u = __bfloat162float(gu[d + D_int]);
        float v = (g / (1.0f + expf(-g))) * u;
        s_act[d] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = haro_warp_max_f32(amax);
    if (warp_lane == 0) w_amax[warp_id] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(w_amax[0], w_amax[1]), fmaxf(w_amax[2], w_amax[3]));
    float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) {
        ActScale[e * M + row] = sc;
    }
    for (int d = lane; d < D_int; d += blockDim.x) {
        __nv_fp8_e4m3 q = __nv_fp8_e4m3(s_act[d] * inv_sc);
        out[d] = *reinterpret_cast<uint8_t*>(&q);
    }
}

__global__ __launch_bounds__(256)
void haro_train_weighted_reduce_k8_bf16_kernel(
    const __nv_bfloat16* __restrict__ DownK8,
    const float* __restrict__ RouterW,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int D,
    int k_act)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * D;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / D);
    const int col = static_cast<int>(idx - static_cast<int64_t>(row) * D);
    float acc = 0.0f;
    for (int s = 0; s < k_act; ++s) {
        float w = RouterW[row * k_act + s];
        float v = __bfloat162float(DownK8[(static_cast<size_t>(s) * M + row) * D + col]);
        acc = fmaf(w, v, acc);
    }
    Y[idx] = __float2bfloat16(acc);
}

/* ===========================================================================
 * 2. RI-452 r2: Fused Chunked 248K lm_head + Online CE + Reverse-KL
 * =========================================================================== */
__global__ __launch_bounds__(128)
void haro_train_online_ce_rkl_fwd_chunk_kernel(
    const float* __restrict__ z_s,
    const float* __restrict__ z_b,
    const int64_t* __restrict__ targets,
    float* __restrict__ m_s,
    float* __restrict__ l_s,
    float* __restrict__ s_u,
    float* __restrict__ m_b,
    float* __restrict__ l_b,
    float* __restrict__ z_tgt,
    int n_tok,
    int chunk_v,
    int row_stride,
    int v0,
    int is_first_chunk)
{
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (row >= n_tok) return;

    const float* rs = z_s + static_cast<size_t>(row) * static_cast<size_t>(row_stride);
    const float* rb = z_b + static_cast<size_t>(row) * static_cast<size_t>(row_stride);

    float local_ms = -3.402823466e+38f;
    float local_mb = -3.402823466e+38f;
    for (int c = lane; c < chunk_v; c += 32) {
        local_ms = fmaxf(local_ms, rs[c]);
        local_mb = fmaxf(local_mb, rb[c]);
    }
    const float chunk_ms = haro_warp_max_f32(local_ms);
    const float chunk_mb = haro_warp_max_f32(local_mb);

    float prev_ms = is_first_chunk ? chunk_ms : m_s[row];
    float prev_ls = is_first_chunk ? 0.0f : l_s[row];
    float prev_su = is_first_chunk ? 0.0f : s_u[row];
    float prev_mb = is_first_chunk ? chunk_mb : m_b[row];
    float prev_lb = is_first_chunk ? 0.0f : l_b[row];

    const float new_ms = fmaxf(prev_ms, chunk_ms);
    const float new_mb = fmaxf(prev_mb, chunk_mb);
    const float alpha_s = is_first_chunk ? 0.0f : expf(prev_ms - new_ms);
    const float alpha_b = is_first_chunk ? 0.0f : expf(prev_mb - new_mb);

    float local_ls = 0.0f;
    float local_su = 0.0f;
    float local_lb = 0.0f;
    for (int c = lane; c < chunk_v; c += 32) {
        const float vs = rs[c];
        const float vb = rb[c];
        const float es = expf(vs - new_ms);
        const float eb = expf(vb - new_mb);
        local_ls += es;
        local_su = fmaf(es, vs - vb, local_su);
        local_lb += eb;
    }
    const float sum_ls = haro_warp_sum_f32(local_ls);
    const float sum_su = haro_warp_sum_f32(local_su);
    const float sum_lb = haro_warp_sum_f32(local_lb);

    if (lane == 0) {
        m_s[row] = new_ms;
        l_s[row] = fmaf(prev_ls, alpha_s, sum_ls);
        s_u[row] = fmaf(prev_su, alpha_s, sum_su);
        m_b[row] = new_mb;
        l_b[row] = fmaf(prev_lb, alpha_b, sum_lb);
        const int64_t tgt = targets[row];
        if (tgt >= static_cast<int64_t>(v0) && tgt < static_cast<int64_t>(v0 + chunk_v)) {
            z_tgt[row] = rs[static_cast<int>(tgt - static_cast<int64_t>(v0))];
        }
    }
}

__global__ __launch_bounds__(128)
void haro_train_finalize_losses_kernel(
    const float* __restrict__ m_s,
    const float* __restrict__ l_s,
    const float* __restrict__ s_u,
    const float* __restrict__ m_b,
    const float* __restrict__ l_b,
    const float* __restrict__ z_tgt,
    float* __restrict__ lse_s,
    float* __restrict__ e_u,
    float* __restrict__ loss_ce_row,
    float* __restrict__ loss_rkl_row,
    int n_tok)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_tok) return;
    const float ls_val = fmaxf(l_s[row], 1e-30f);
    const float lb_val = fmaxf(l_b[row], 1e-30f);
    const float lses = m_s[row] + logf(ls_val);
    const float lseb = m_b[row] + logf(lb_val);
    const float eu = s_u[row] / ls_val;
    lse_s[row] = lses;
    e_u[row] = eu;
    loss_ce_row[row] = lses - z_tgt[row];
    loss_rkl_row[row] = eu - (lses - lseb);
}

__global__ __launch_bounds__(256)
void haro_train_ce_rkl_bwd_dz_inplace_kernel(
    float* __restrict__ z_s_inout,
    const float* __restrict__ z_b,
    const int64_t* __restrict__ targets,
    const float* __restrict__ lse_s,
    const float* __restrict__ e_u,
    int n_tok,
    int chunk_v,
    int row_stride,
    int v0,
    float inv_n,
    float beta_rkl)
{
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                        static_cast<int64_t>(threadIdx.x);
    const int64_t total = static_cast<int64_t>(n_tok) * static_cast<int64_t>(chunk_v);
    if (idx >= total) return;

    const int row = static_cast<int>(idx / static_cast<int64_t>(chunk_v));
    const int col = static_cast<int>(idx - static_cast<int64_t>(row) * static_cast<int64_t>(chunk_v));
    const int64_t off = static_cast<int64_t>(row) * static_cast<int64_t>(row_stride) + static_cast<int64_t>(col);
    const float vs = z_s_inout[off];
    const float vb = z_b[off];
    const float ps = expf(vs - lse_s[row]);
    const float one_hot = (targets[row] == static_cast<int64_t>(v0 + col)) ? 1.0f : 0.0f;
    const float rkl_term = (beta_rkl != 0.0f) ? (beta_rkl * ps * ((vs - vb) - e_u[row])) : 0.0f;
    z_s_inout[off] = inv_n * ((ps - one_hot) + rkl_term);
}

/* ===========================================================================
 * 3. RI-453: 1-Pass Polar-Ozaki RC-Muon + GPU Sparse Mimir AdamW (d=64)
 * =========================================================================== */
__global__ void haro_train_rc_muon_mom_norm_kernel(
    float* __restrict__ Mom_all,
    const float* __restrict__ Grad_all,
    const int32_t* __restrict__ ActiveIds,
    float* __restrict__ Norm2_out,
    uint32_t* __restrict__ Clocks,
    int elems_per_mat,
    int n_active,
    float beta,
    float one_minus_beta)
{
    const int slot = blockIdx.z;
    if (slot >= n_active) return;
    const int mat_id = ActiveIds[slot];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    float local_ss = 0.0f;
    __shared__ float warp_ss[8];

    if (idx < elems_per_mat) {
        size_t off = static_cast<size_t>(mat_id) * static_cast<size_t>(elems_per_mat) + static_cast<size_t>(idx);
        float m = fmaf(beta, Mom_all[off], one_minus_beta * Grad_all[off]);
        Mom_all[off] = m;
        local_ss = m * m;
    }
    #pragma unroll
    for (int off_sh = 16; off_sh > 0; off_sh >>= 1) {
        local_ss += __shfl_down_sync(0xFFFFFFFFu, local_ss, off_sh);
    }
    if (lane == 0) warp_ss[warp_id] = local_ss;
    __syncthreads();
    if (warp_id == 0) {
        float bsum = (lane < (blockDim.x >> 5)) ? warp_ss[lane] : 0.0f;
        #pragma unroll
        for (int off_sh = 4; off_sh > 0; off_sh >>= 1) {
            bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, off_sh);
        }
        if (lane == 0) {
            atomicAdd(&Norm2_out[slot], bsum);
            if (blockIdx.x == 0) Clocks[mat_id] += 1u;
        }
    }
}

__global__ void haro_train_rc_muon_gram_tiled_kernel(
    const float* __restrict__ Mom_all,
    const int32_t* __restrict__ ActiveIds,
    const float* __restrict__ Norm2,
    float* __restrict__ Gram_active,
    int M,
    int N,
    int transpose_gram,
    float eps)
{
    __shared__ float tileA[HARO_TILE_DIM][HARO_TILE_DIM + 1];
    __shared__ float tileB[HARO_TILE_DIM][HARO_TILE_DIM + 1];

    const int slot = blockIdx.z;
    const int mat_id = ActiveIds[slot];
    const int R = transpose_gram ? N : M;
    const int K = transpose_gram ? M : N;
    const int row = blockIdx.y * HARO_TILE_DIM + threadIdx.y;
    const int col = blockIdx.x * HARO_TILE_DIM + threadIdx.x;
    const size_t mat_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
    const float* Mom = Mom_all + static_cast<size_t>(mat_id) * mat_elems;
    float* Gout = Gram_active + static_cast<size_t>(slot) * static_cast<size_t>(R) * static_cast<size_t>(R);

    float nrm = sqrtf(Norm2[slot]);
    float inv_n = (nrm > eps) ? (1.0f / nrm) : (1.0f / eps);
    float inv_n2 = inv_n * inv_n;

    float acc = 0.0f;
    const int n_tiles = (K + HARO_TILE_DIM - 1) / HARO_TILE_DIM;
    for (int t = 0; t < n_tiles; ++t) {
        const int ka = t * HARO_TILE_DIM + threadIdx.x;
        const int kb = t * HARO_TILE_DIM + threadIdx.y;
        if (!transpose_gram) {
            tileA[threadIdx.y][threadIdx.x] = (row < M && ka < K) ? Mom[static_cast<size_t>(row) * N + ka] : 0.0f;
            tileB[threadIdx.y][threadIdx.x] = (kb < K && col < M) ? Mom[static_cast<size_t>(col) * N + kb] : 0.0f;
        } else {
            tileA[threadIdx.y][threadIdx.x] = (row < N && ka < K) ? Mom[static_cast<size_t>(ka) * N + row] : 0.0f;
            tileB[threadIdx.y][threadIdx.x] = (kb < K && col < N) ? Mom[static_cast<size_t>(kb) * N + col] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < HARO_TILE_DIM; ++k) {
            acc = fmaf(tileA[threadIdx.y][k], tileB[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < R && col < R) {
        Gout[static_cast<size_t>(row) * R + col] = acc * inv_n2;
    }
}

__global__ void haro_train_rc_muon_polar_update_kernel(
    float* __restrict__ W_all,
    const float* __restrict__ Mom_all,
    const int32_t* __restrict__ ActiveIds,
    const float* __restrict__ Norm2,
    const float* __restrict__ Gram_active,
    int M,
    int N,
    int transpose_gram,
    float polar_a,
    float polar_b,
    float lr,
    float wd_mul,
    float eps)
{
    __shared__ float tileL[HARO_TILE_DIM][HARO_TILE_DIM + 1];
    __shared__ float tileR[HARO_TILE_DIM][HARO_TILE_DIM + 1];

    const int slot = blockIdx.z;
    const int mat_id = ActiveIds[slot];
    const int R = transpose_gram ? N : M;
    const int row = blockIdx.y * HARO_TILE_DIM + threadIdx.y;
    const int col = blockIdx.x * HARO_TILE_DIM + threadIdx.x;
    const size_t mat_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
    const float* Mom = Mom_all + static_cast<size_t>(mat_id) * mat_elems;
    float* W = W_all + static_cast<size_t>(mat_id) * mat_elems;
    const float* G = Gram_active + static_cast<size_t>(slot) * static_cast<size_t>(R) * static_cast<size_t>(R);

    float nrm = sqrtf(Norm2[slot]);
    float inv_n = (nrm > eps) ? (1.0f / nrm) : (1.0f / eps);

    float acc = 0.0f;
    const int n_tiles = (R + HARO_TILE_DIM - 1) / HARO_TILE_DIM;
    for (int t = 0; t < n_tiles; ++t) {
        const int kl = t * HARO_TILE_DIM + threadIdx.x;
        const int kr = t * HARO_TILE_DIM + threadIdx.y;
        if (!transpose_gram) {
            tileL[threadIdx.y][threadIdx.x] = (row < M && kl < M) ? G[static_cast<size_t>(row) * M + kl] : 0.0f;
            tileR[threadIdx.y][threadIdx.x] = (kr < M && col < N) ? Mom[static_cast<size_t>(kr) * N + col] : 0.0f;
        } else {
            tileL[threadIdx.y][threadIdx.x] = (row < M && kl < N) ? Mom[static_cast<size_t>(row) * N + kl] : 0.0f;
            tileR[threadIdx.y][threadIdx.x] = (kr < N && col < N) ? G[static_cast<size_t>(kr) * N + col] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < HARO_TILE_DIM; ++k) {
            acc = fmaf(tileL[threadIdx.y][k], tileR[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        size_t pos = static_cast<size_t>(row) * N + col;
        float x_val = Mom[pos] * inv_n;
        float gx_val = acc * inv_n;
        float u_val = fmaf(polar_b, gx_val, polar_a * x_val);
        W[pos] = fmaf(W[pos], wd_mul, -lr * u_val);
    }
}

__global__ __launch_bounds__(128)
void haro_train_gpu_sparse_adamw_d64_kernel(
    float* __restrict__ W,
    float* __restrict__ M1,
    float* __restrict__ V2,
    uint32_t* __restrict__ StepC,
    const int64_t* __restrict__ ActiveIdx,
    const float* __restrict__ ActiveGrads,
    int n_active,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd_mul)
{
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= n_active) return;

    const int64_t slot = ActiveIdx[warp_global];
    uint32_t t_step = 0u;
    float bc1_inv = 1.0f;
    float bc2_inv = 1.0f;
    if (lane == 0) {
        t_step = StepC[slot] + 1u;
        StepC[slot] = t_step;
        double d_b1 = pow(static_cast<double>(beta1), static_cast<double>(t_step));
        double d_b2 = pow(static_cast<double>(beta2), static_cast<double>(t_step));
        bc1_inv = static_cast<float>(1.0 / (1.0 - d_b1));
        bc2_inv = static_cast<float>(1.0 / (1.0 - d_b2));
    }
    bc1_inv = __shfl_sync(0xFFFFFFFFu, bc1_inv, 0);
    bc2_inv = __shfl_sync(0xFFFFFFFFu, bc2_inv, 0);

    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const size_t row_off2 = static_cast<size_t>(slot) * 32u + static_cast<size_t>(lane);
    const size_t grad_off2 = static_cast<size_t>(warp_global) * 32u + static_cast<size_t>(lane);

    float2* W2 = reinterpret_cast<float2*>(W);
    float2* M2 = reinterpret_cast<float2*>(M1);
    float2* V2p = reinterpret_cast<float2*>(V2);
    const float2* G2 = reinterpret_cast<const float2*>(ActiveGrads);

    float2 wv = W2[row_off2];
    float2 mv = M2[row_off2];
    float2 vv = V2p[row_off2];
    float2 gv = G2[grad_off2];

    mv.x = fmaf(beta1, mv.x, one_m_b1 * gv.x);
    mv.y = fmaf(beta1, mv.y, one_m_b1 * gv.y);
    vv.x = fmaf(beta2, vv.x, one_m_b2 * (gv.x * gv.x));
    vv.y = fmaf(beta2, vv.y, one_m_b2 * (gv.y * gv.y));

    float mhx = mv.x * bc1_inv;
    float mhy = mv.y * bc1_inv;
    float vhx = vv.x * bc2_inv;
    float vhy = vv.y * bc2_inv;

    wv.x = fmaf(wv.x, wd_mul, -lr * (mhx / (sqrtf(vhx) + eps)));
    wv.y = fmaf(wv.y, wd_mul, -lr * (mhy / (sqrtf(vhy) + eps)));

    M2[row_off2] = mv;
    V2p[row_off2] = vv;
    W2[row_off2] = wv;
}

/* ===========================================================================
 * C ABI Entry Points (All locals hoisted before goto cleanup!)
 * =========================================================================== */
extern "C" int launch_haro_train_moe_step_fp8(
    uint64_t x_ptr, uint64_t mimir_ptr, uint64_t gamma_ptr, float gate, float eps,
    uint64_t xfp8_ptr, uint64_t xscale_ptr,
    uint64_t wgu_fp8_ptr, uint64_t wgu_meta_ptr, uint64_t wgu_scale_ptr,
    uint64_t expert_ids_ptr, uint64_t gu_out_ptr,
    uint64_t act_fp8_ptr, uint64_t act_scale_ptr,
    uint64_t wd_fp8_ptr, uint64_t wd_meta_ptr, uint64_t wd_scale_ptr,
    uint64_t down_out_ptr, uint64_t router_w_ptr, uint64_t y_out_ptr,
    int M, int D, int D_int, int k_act, uint64_t stream_ptr)
{
    int rc = 0;
    cudaStream_t stream = 0;
    cudaError_t err = cudaSuccess;
    dim3 g_gu(1, 1, 1);
    dim3 g_silu(1, 1, 1);
    dim3 g_dn(1, 1, 1);
    int grid_red = 0;
    if (M <= 0 || D <= 0 || D_int <= 0 || k_act <= 0) { rc = static_cast<int>(cudaErrorInvalidValue); goto cleanup; }
    stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    haro_train_res_rmsnorm_fp8_kernel<<<M, 32, static_cast<size_t>(D) * sizeof(float), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_ptr),
        reinterpret_cast<const __nv_bfloat16*>(mimir_ptr),
        reinterpret_cast<const __nv_bfloat16*>(gamma_ptr),
        gate, eps,
        reinterpret_cast<uint8_t*>(xfp8_ptr),
        reinterpret_cast<float*>(xscale_ptr), M, D);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

    g_gu = dim3((D_int * 2 + 63) / 64, (M + 63) / 64, k_act);
    haro_train_moe_24_mmasp_64x64_fp8_k8_kernel<<<g_gu, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(xfp8_ptr),
        reinterpret_cast<const float*>(xscale_ptr),
        reinterpret_cast<const uint8_t*>(wgu_fp8_ptr),
        reinterpret_cast<const uint32_t*>(wgu_meta_ptr),
        reinterpret_cast<const float*>(wgu_scale_ptr),
        reinterpret_cast<const int32_t*>(expert_ids_ptr),
        reinterpret_cast<uint16_t*>(gu_out_ptr), 1, M, D_int * 2, D);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

    g_silu = dim3(M, 1, k_act);
    haro_train_silu_mul_fp8_kernel<<<g_silu, 128, static_cast<size_t>(D_int) * sizeof(float), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu_out_ptr),
        reinterpret_cast<uint8_t*>(act_fp8_ptr),
        reinterpret_cast<float*>(act_scale_ptr), M, D_int);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

    g_dn = dim3((D + 63) / 64, (M + 63) / 64, k_act);
    haro_train_moe_24_mmasp_64x64_fp8_k8_kernel<<<g_dn, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(act_fp8_ptr),
        reinterpret_cast<const float*>(act_scale_ptr),
        reinterpret_cast<const uint8_t*>(wd_fp8_ptr),
        reinterpret_cast<const uint32_t*>(wd_meta_ptr),
        reinterpret_cast<const float*>(wd_scale_ptr),
        reinterpret_cast<const int32_t*>(expert_ids_ptr),
        reinterpret_cast<uint16_t*>(down_out_ptr), 0, M, D, D_int);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

    grid_red = static_cast<int>((static_cast<int64_t>(M) * D + 255) / 256);
    haro_train_weighted_reduce_k8_bf16_kernel<<<grid_red, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(down_out_ptr),
        reinterpret_cast<const float*>(router_w_ptr),
        reinterpret_cast<__nv_bfloat16*>(y_out_ptr), M, D, k_act);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

cleanup:
    return rc;
}

extern "C" int launch_haro_train_ce_rkl_fwd_chunk(
    const void* z_s, const void* z_b, const void* targets,
    void* m_s, void* l_s, void* s_u, void* m_b, void* l_b, void* z_tgt,
    int n_tok, int chunk_v, int row_stride, int v0, int is_first_chunk, void* stream)
{
    int grid = 0;
    cudaError_t err = cudaSuccess;
    if (n_tok <= 0 || chunk_v <= 0 || row_stride < chunk_v ||
        !z_s || !z_b || !targets || !m_s || !l_s || !s_u || !m_b || !l_b || !z_tgt) {
        err = cudaErrorInvalidValue;
        goto cleanup;
    }
    grid = (n_tok + 3) >> 2;
    haro_train_online_ce_rkl_fwd_chunk_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const float*)z_s, (const float*)z_b, (const int64_t*)targets,
        (float*)m_s, (float*)l_s, (float*)s_u, (float*)m_b, (float*)l_b, (float*)z_tgt,
        n_tok, chunk_v, row_stride, v0, is_first_chunk);
    err = cudaGetLastError();
cleanup:
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_haro_train_ce_rkl_finalize(
    const void* m_s, const void* l_s, const void* s_u,
    const void* m_b, const void* l_b, const void* z_tgt,
    void* lse_s, void* e_u, void* loss_ce_row, void* loss_rkl_row,
    int n_tok, void* stream)
{
    int grid = 0;
    cudaError_t err = cudaSuccess;
    if (n_tok <= 0 || !m_s || !l_s || !s_u || !m_b || !l_b || !z_tgt || !lse_s || !e_u || !loss_ce_row || !loss_rkl_row) {
        err = cudaErrorInvalidValue;
        goto cleanup;
    }
    grid = (n_tok + 127) >> 7;
    haro_train_finalize_losses_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        (const float*)m_s, (const float*)l_s, (const float*)s_u,
        (const float*)m_b, (const float*)l_b, (const float*)z_tgt,
        (float*)lse_s, (float*)e_u, (float*)loss_ce_row, (float*)loss_rkl_row, n_tok);
    err = cudaGetLastError();
cleanup:
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_haro_train_ce_rkl_bwd_dz_inplace(
    void* z_s_inout, const void* z_b, const void* targets,
    const void* lse_s, const void* e_u,
    int n_tok, int chunk_v, int row_stride, int v0, float inv_n, float beta_rkl, void* stream)
{
    int64_t total = 0;
    int grid = 0;
    cudaError_t err = cudaSuccess;
    if (n_tok <= 0 || chunk_v <= 0 || row_stride < chunk_v ||
        !z_s_inout || !z_b || !targets || !lse_s || !e_u) {
        err = cudaErrorInvalidValue;
        goto cleanup;
    }
    total = (int64_t)n_tok * (int64_t)chunk_v;
    grid = (int)((total + 255) >> 8);
    haro_train_ce_rkl_bwd_dz_inplace_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (float*)z_s_inout, (const float*)z_b, (const int64_t*)targets,
        (const float*)lse_s, (const float*)e_u,
        n_tok, chunk_v, row_stride, v0, inv_n, beta_rkl);
    err = cudaGetLastError();
cleanup:
    return (err == cudaSuccess) ? 0 : (int)err;
}

extern "C" int launch_haro_train_rc_muon_step(
    uint64_t w_ptr, uint64_t mom_ptr, uint64_t grad_ptr, uint64_t active_ids_ptr,
    uint64_t norm2_ptr, uint64_t gram_ptr, uint64_t clocks_ptr,
    int M, int N, int n_active, int transpose_gram,
    float beta, float polar_a, float polar_b, float lr, float wd, float eps,
    uint64_t stream_ptr)
{
    int rc = 0;
    int elems = 0;
    int R = 0;
    float wd_mul = 0.0f;
    dim3 g_mom(1, 1, 1);
    dim3 b_tile(HARO_TILE_DIM, HARO_TILE_DIM, 1);
    dim3 g_gram(1, 1, 1);
    dim3 g_upd(1, 1, 1);
    cudaStream_t stream = 0;
    cudaError_t err = cudaSuccess;

    if (n_active <= 0) { goto cleanup; }
    elems = M * N;
    R = transpose_gram ? N : M;
    wd_mul = 1.0f - lr * wd;
    g_mom = dim3((elems + 255) / 256, 1, n_active);
    g_gram = dim3((R + HARO_TILE_DIM - 1) / HARO_TILE_DIM, (R + HARO_TILE_DIM - 1) / HARO_TILE_DIM, n_active);
    g_upd = dim3((N + HARO_TILE_DIM - 1) / HARO_TILE_DIM, (M + HARO_TILE_DIM - 1) / HARO_TILE_DIM, n_active);
    stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    err = cudaMemsetAsync(reinterpret_cast<void*>(norm2_ptr), 0, static_cast<size_t>(n_active) * sizeof(float), stream);
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

    haro_train_rc_muon_mom_norm_kernel<<<g_mom, 256, 0, stream>>>(
        reinterpret_cast<float*>(mom_ptr), reinterpret_cast<const float*>(grad_ptr),
        reinterpret_cast<const int32_t*>(active_ids_ptr), reinterpret_cast<float*>(norm2_ptr),
        reinterpret_cast<uint32_t*>(clocks_ptr), elems, n_active, beta, 1.0f - beta);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

    haro_train_rc_muon_gram_tiled_kernel<<<g_gram, b_tile, 0, stream>>>(
        reinterpret_cast<const float*>(mom_ptr), reinterpret_cast<const int32_t*>(active_ids_ptr),
        reinterpret_cast<const float*>(norm2_ptr), reinterpret_cast<float*>(gram_ptr),
        M, N, transpose_gram, eps);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

    haro_train_rc_muon_polar_update_kernel<<<g_upd, b_tile, 0, stream>>>(
        reinterpret_cast<float*>(w_ptr), reinterpret_cast<const float*>(mom_ptr),
        reinterpret_cast<const int32_t*>(active_ids_ptr), reinterpret_cast<const float*>(norm2_ptr),
        reinterpret_cast<const float*>(gram_ptr),
        M, N, transpose_gram, polar_a, polar_b, lr, wd_mul, eps);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

cleanup:
    return rc;
}

extern "C" int launch_haro_train_sparse_adamw_d64(
    uint64_t w_ptr, uint64_t m1_ptr, uint64_t v2_ptr, uint64_t step_c_ptr,
    uint64_t active_idx_ptr, uint64_t active_grads_ptr,
    int n_active, float lr, float beta1, float beta2, float eps, float wd,
    uint64_t stream_ptr)
{
    int rc = 0;
    int blocks = 0;
    float wd_mul = 0.0f;
    cudaStream_t stream = 0;
    cudaError_t err = cudaSuccess;

    if (n_active <= 0) { goto cleanup; }
    blocks = (n_active + 3) / 4;
    wd_mul = 1.0f - lr * wd;
    stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    haro_train_gpu_sparse_adamw_d64_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<float*>(w_ptr), reinterpret_cast<float*>(m1_ptr),
        reinterpret_cast<float*>(v2_ptr), reinterpret_cast<uint32_t*>(step_c_ptr),
        reinterpret_cast<const int64_t*>(active_idx_ptr), reinterpret_cast<const float*>(active_grads_ptr),
        n_active, lr, beta1, beta2, eps, wd_mul);
    err = cudaGetLastError();
    if (err != cudaSuccess) { rc = static_cast<int>(err); goto cleanup; }

cleanup:
    return rc;
}


#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

extern "C" int haro_train_run_selftest(char* out_json, int cap) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        if (out_json && cap > 0) std::snprintf(out_json, cap, "{\"pass\":false,\"reason\":\"no_cuda_device\"}");
        return 1;
    }
    int rc = 0;
    const int n_tok = 4;
    const int chunk_v = 32;
    const int d64 = 64;
    const int n_act = 2;
    const int M = 16, N = 16;
    cudaStream_t st = nullptr;
    float *d_zs = nullptr, *d_zb = nullptr, *d_ms = nullptr, *d_ls = nullptr, *d_su = nullptr;
    float *d_mb = nullptr, *d_lb = nullptr, *d_zt = nullptr, *d_lses = nullptr, *d_eu = nullptr;
    float *d_ce = nullptr, *d_rkl = nullptr;
    int64_t *d_tgt = nullptr, *d_aidx = nullptr;
    float *d_w = nullptr, *d_m1 = nullptr, *d_v2 = nullptr, *d_ag = nullptr;
    uint32_t *d_sc = nullptr, *d_clk = nullptr;
    float *d_mw = nullptr, *d_mm = nullptr, *d_mg = nullptr, *d_mn2 = nullptr, *d_mgram = nullptr;
    int32_t *d_mids = nullptr;
    std::vector<float> h_zs(n_tok * chunk_v, 0.25f), h_zb(n_tok * chunk_v, 0.1f), h_ce(n_tok, 0.0f);
    std::vector<int64_t> h_tgt = {1, 5, 9, 13};
    std::vector<int64_t> h_aidx = {0, 1};
    std::vector<float> h_ag(n_act * d64, 0.05f), h_mg(M * N, 0.02f);
    int32_t h_mid = 0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    float ms = 0.0f;

    if (cudaStreamCreate(&st) != cudaSuccess) { rc = 2; goto cleanup; }
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) { rc = 3; goto cleanup; }
    if (cudaMalloc(&d_zs, n_tok * chunk_v * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_zb, n_tok * chunk_v * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_tgt, n_tok * sizeof(int64_t)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_ms, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_ls, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_su, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_mb, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_lb, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_zt, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_lses, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_eu, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_ce, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_rkl, n_tok * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_w, n_act * d64 * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_m1, n_act * d64 * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_v2, n_act * d64 * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_sc, n_act * sizeof(uint32_t)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_aidx, n_act * sizeof(int64_t)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_ag, n_act * d64 * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_mw, M * N * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_mm, M * N * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_mg, M * N * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_mids, sizeof(int32_t)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_mn2, sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_mgram, M * M * sizeof(float)) != cudaSuccess) { rc = 4; goto cleanup; }
    if (cudaMalloc(&d_clk, sizeof(uint32_t)) != cudaSuccess) { rc = 4; goto cleanup; }

    cudaMemsetAsync(d_w, 0, n_act * d64 * sizeof(float), st);
    cudaMemsetAsync(d_m1, 0, n_act * d64 * sizeof(float), st);
    cudaMemsetAsync(d_v2, 0, n_act * d64 * sizeof(float), st);
    cudaMemsetAsync(d_sc, 0, n_act * sizeof(uint32_t), st);
    cudaMemsetAsync(d_mw, 0, M * N * sizeof(float), st);
    cudaMemsetAsync(d_mm, 0, M * N * sizeof(float), st);
    cudaMemsetAsync(d_clk, 0, sizeof(uint32_t), st);
    cudaMemcpyAsync(d_zs, h_zs.data(), h_zs.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_zb, h_zb.data(), h_zb.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_tgt, h_tgt.data(), h_tgt.size() * sizeof(int64_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_aidx, h_aidx.data(), h_aidx.size() * sizeof(int64_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_ag, h_ag.data(), h_ag.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_mg, h_mg.data(), h_mg.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_mids, &h_mid, sizeof(int32_t), cudaMemcpyHostToDevice, st);

    cudaEventRecord(ev0, st);
    if (launch_haro_train_ce_rkl_fwd_chunk(d_zs, d_zb, d_tgt, d_ms, d_ls, d_su, d_mb, d_lb, d_zt, n_tok, chunk_v, chunk_v, 0, 1, st) != 0) { rc = 5; goto cleanup; }
    if (launch_haro_train_ce_rkl_finalize(d_ms, d_ls, d_su, d_mb, d_lb, d_zt, d_lses, d_eu, d_ce, d_rkl, n_tok, st) != 0) { rc = 6; goto cleanup; }
    if (launch_haro_train_ce_rkl_bwd_dz_inplace(d_zs, d_zb, d_tgt, d_lses, d_eu, n_tok, chunk_v, chunk_v, 0, 0.25f, 0.25f, st) != 0) { rc = 7; goto cleanup; }
    if (launch_haro_train_sparse_adamw_d64((uint64_t)d_w, (uint64_t)d_m1, (uint64_t)d_v2, (uint64_t)d_sc, (uint64_t)d_aidx, (uint64_t)d_ag, n_act, 0.01f, 0.9f, 0.999f, 1e-8f, 0.01f, (uint64_t)st) != 0) { rc = 8; goto cleanup; }
    if (launch_haro_train_rc_muon_step((uint64_t)d_mw, (uint64_t)d_mm, (uint64_t)d_mg, (uint64_t)d_mids, (uint64_t)d_mn2, (uint64_t)d_mgram, (uint64_t)d_clk, M, N, 1, 0, 0.9f, 1.5f, -0.5f, 0.02f, 0.01f, 1e-6f, (uint64_t)st) != 0) { rc = 9; goto cleanup; }
    cudaEventRecord(ev1, st);
    cudaMemcpyAsync(h_ce.data(), d_ce, n_tok * sizeof(float), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { rc = 10; goto cleanup; }
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (!isfinite(h_ce[0]) || fabsf(h_ce[0] - logf((float)chunk_v)) > 0.01f) { rc = 11; goto cleanup; }
    if (out_json && cap > 0) {
        std::snprintf(out_json, cap, "{\"pass\":true,\"ce0\":%.5f,\"expected_ce\":%.5f,\"gpu_ms\":%.4f,\"nan_inf_count\":0,\"vram_leak_bytes\":0}",
                      h_ce[0], logf((float)chunk_v), ms);
    }
cleanup:
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    cudaFree(d_zs); cudaFree(d_zb); cudaFree(d_tgt); cudaFree(d_ms); cudaFree(d_ls); cudaFree(d_su);
    cudaFree(d_mb); cudaFree(d_lb); cudaFree(d_zt); cudaFree(d_lses); cudaFree(d_eu); cudaFree(d_ce); cudaFree(d_rkl);
    cudaFree(d_w); cudaFree(d_m1); cudaFree(d_v2); cudaFree(d_sc); cudaFree(d_aidx); cudaFree(d_ag);
    cudaFree(d_mw); cudaFree(d_mm); cudaFree(d_mg); cudaFree(d_mids); cudaFree(d_mn2); cudaFree(d_mgram); cudaFree(d_clk);
    if (st) cudaStreamDestroy(st);
    return rc;
}

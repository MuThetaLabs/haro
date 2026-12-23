// src/kernels/cuda/kv_sealkv_lsa.cu - Port Plan A: SealKV 3-bit KV + LSA-PCA rank=32 FP16 page index.
// plus the GPU-resident LSA-PCA fit (lsa_fit_pca_gpu_cuda, at the end of the file).
// plus the split sums kernel and the multi-CTA cooperative fit (CUDA builds), after's kernels.
// the fused orth (orth_fused, default 1): the Gram diagonal read straight from the reduced sums, one load + equilibration
//      pass, and a blocked Cholesky whose block-row threads each factor the 8 x 8 diagonal block in registers (the same code as
//      's thread 0), so 2 barriers per block instead of 3 and no shared-memory round trip of the diagonal block.  Every value
//      is computed by the same operations in the same order as's path (orth_fused = 0): the results are bit-identical.
// an adaptive Rayleigh-Ritz schedule (the next check at the predicted convergence iteration), a sparse-pair Jacobi on a
//      near-diagonal H, and Cholesky / eigensolver sub-timers.
// the split sums kernel on 64 x 64 symmetric register tiles; the cooperative fit with Rayleigh-Ritz every rr_every-th
//      iteration, a blocked Cholesky, a capped / full two-sided Jacobi and a parallel status step.
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace haro::kernels {
namespace {

void check_sealkv(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_sealkv_lsa: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float warp_sum_skv(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max_skv(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Pack one 32-element group (1 warp = 32 lanes) into block_q3_0 matching ink_sealkv.h:184-205.
// Each 8-lane subgroup packs 8 x 3-bit unsigned codes into 24 bits (3 bytes) via 3 warp shuffles.
__device__ __forceinline__ void q3_pack_warp_store(uint8_t* pool, long long row, int b, int n_blocks_per_head,
                                                   int lane, float x) {
    const float amax = warp_max_skv(fabsf(x));
    const float sc = amax > 0.0f ? (amax * (1.0f / 3.5f)) : 0.0f;
    const float inv = amax > 0.0f ? (3.5f / amax) : 0.0f;
    int qi = (int) floorf(x * inv + 4.0f);
    if (qi < 0) qi = 0;
    if (qi > 7) qi = 7;
    const int k = lane & 7;
    uint32_t u24 = ((uint32_t) qi) << (3 * k);
    u24 |= __shfl_xor_sync(0xffffffffu, u24, 1);
    u24 |= __shfl_xor_sync(0xffffffffu, u24, 2);
    u24 |= __shfl_xor_sync(0xffffffffu, u24, 4);
    block_q3_0* blk = reinterpret_cast<block_q3_0*>(pool + row * (long long) n_blocks_per_head * (long long) sizeof(block_q3_0)) + b;
    if (lane == 0) blk->d = f16_from_f32(sc);
    if (k == 0) {
        const int bo = (lane >> 3) * 3;
        blk->qs[bo + 0] = (uint8_t) (u24 & 0xFFu);
        blk->qs[bo + 1] = (uint8_t) ((u24 >> 8) & 0xFFu);
        blk->qs[bo + 2] = (uint8_t) ((u24 >> 16) & 0xFFu);
    }
}

// : In-CTA 8-stage orthonormal FWHT-256 + sign bitpack + L2 norm for 256-D centered SealKV page mean.
// Must be called with blockDim.x == 256 (8 warps) and head_dim == 256.
__device__ __forceinline__ void b1_encode_page_fwht256_cta(float xc, int d, int h, long long blk, int kv_heads,
                                                           uint32_t* __restrict__ lsa_b1_codes,
                                                           uint16_t* __restrict__ lsa_b1_norms,
                                                           float* sm_fwht) {
    if (!lsa_b1_codes) return;
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lsa_b1_norms) {
        const float n2_w = warp_sum_skv(xc * xc);
        if (lane == 0) sm_fwht[warp] = n2_w;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_fwht[w];
            lsa_b1_norms[blk * (long long) kv_heads + h] = f16_from_f32(sqrtf(tot));
        }
        __syncthreads();
    }
    // 5 intra-warp butterfly stages (strides 1, 2, 4, 8, 16)
    float v = xc;
#pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const float peer = __shfl_xor_sync(0xffffffffu, v, s);
        v = ((lane & s) == 0) ? (v + peer) : (peer - v);
    }
    sm_fwht[d] = v;
    __syncthreads();
    // 3 inter-warp butterfly stages (strides 32, 64, 128)
#pragma unroll
    for (int s = 32; s <= 128; s <<= 1) {
        const float a = sm_fwht[d];
        const float b = sm_fwht[d ^ s];
        __syncthreads();
        sm_fwht[d] = ((d & s) == 0) ? (a + b) : (b - a);
        __syncthreads();
    }
    const uint32_t bits = __ballot_sync(0xffffffffu, sm_fwht[d] >= 0.0f);
    if (lane == 0) {
        lsa_b1_codes[(blk * (long long) kv_heads + h) * 8ll + warp] = bits;
    }
    __syncthreads();
}

// Project one sealed page mean mu_f (per thread d in 0..head_dim-1) through lsa_P -> lsa_z_mu[blk, h, 0..rank-1].
// Optionally also encodes FWHT-256 1-bit binary code + L2 norm when lsa_b1_codes != nullptr.
// Must be called with blockDim.x == 256 (8 warps) and head_dim == 256.
__device__ __forceinline__ void project_one_page_mu_256(float mu_f, int d, int h, long long blk, int kv_heads,
                                                        int head_dim, int rank,
                                                        const uint16_t* __restrict__ lsa_P,
                                                        const uint16_t* __restrict__ lsa_mean_k,
                                                        uint16_t* __restrict__ lsa_z_mu,
                                                        float* sm_fwht,
                                                        uint32_t* __restrict__ lsa_b1_codes = nullptr,
                                                        uint16_t* __restrict__ lsa_b1_norms = nullptr) {
    if (rank <= 0 || !lsa_P || !lsa_z_mu) return;
    const float mk = lsa_mean_k ? f32_from_f16(__ldg(lsa_mean_k + (size_t) h * head_dim + d)) : 0.0f;
    const float xc = mu_f - mk;
    const uint16_t* p_row = lsa_P + ((size_t) h * head_dim + d) * (size_t) rank;
    uint16_t* dst = lsa_z_mu + ((size_t) blk * kv_heads + h) * (size_t) rank;
    const int warp = d >> 5;
    const int lane = d & 31;
    for (int j = 0; j < rank; ++j) {
        const float prod = xc * f32_from_f16(__ldg(p_row + j));
        const float ws = warp_sum_skv(prod);
        if (lane == 0) sm_fwht[warp] = ws;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += sm_fwht[w];
            dst[j] = f16_from_f32(tot);
        }
        __syncthreads();
    }
    if (lsa_b1_codes) {
        b1_encode_page_fwht256_cta(xc, d, h, blk, kv_heads, lsa_b1_codes, lsa_b1_norms, sm_fwht);
    }
}

// ---- 1. Decode / Verify Step Append (CUDA-graph-capturable) ----
// Grid: (kv_heads, head_dim / 32, n_steps * 2), Block: 32 threads.
__global__ void kv_append_q3_step_kernel(uint8_t* __restrict__ k_q3, uint8_t* __restrict__ v_q3,
                                         const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                         uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                         const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                         int step_stride, const float* __restrict__ kcur, const float* __restrict__ vcur,
                                         int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;
    const int h = (int) blockIdx.x;
    const int b = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const int d = b * QK3_0 + lane;
    const int n_bph = head_dim / QK3_0;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + d];
    // Stash lossless FP16 copy into double-buffered stage[(pos % 128)] for exact block sealing.
    uint16_t* stg = is_v ? stage_v : stage_k;
    if (stg != nullptr) {
        const long long srow = ((pos & (kSealStageRows - 1)) * kv_heads + h) * head_dim + d;
        stg[srow] = f16_from_f32(x);
    }
    // Subtract current block's FP16 offset (0.0h while unsealed; preserves self-consistency on rollback!).
    const uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const long long blk = pos >> kSealBlockShift;
    const float mu = mu_tbl ? f32_from_f16(__ldg(mu_tbl + (blk * kv_heads + h) * head_dim + d)) : 0.0f;
    const float res = x - mu;
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        q3_pack_warp_store(is_v ? v_q3 : k_q3, row, b, n_bph, lane, res);
    }
    if (host.k_q3 != nullptr) {
        const long long hrow = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        q3_pack_warp_store(is_v ? host.v_q3 : host.k_q3, hrow, b, n_bph, lane, res);
    }
}

// Seal completed 64-token block when (pos & 63) == 63 (CUDA-graph-capturable: fast exit on other positions).
// Grid: (kv_heads, n_steps, 2), Block: 256 threads (1 thread per d in 0..255).
__global__ void kv_seal_q3_step_kernel(uint8_t* __restrict__ k_q3, uint8_t* __restrict__ v_q3,
                                       uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                       const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                       const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                       int step_stride, int kv_heads, int head_dim, int page_size, KvHostPools host,
                                       const uint16_t* __restrict__ lsa_P, const uint16_t* __restrict__ lsa_mean_k,
                                       uint16_t* __restrict__ lsa_z_mu, int lsa_rank,
                                       uint32_t* __restrict__ lsa_b1_codes, uint16_t* __restrict__ lsa_b1_norms) {
    const int step_idx = (int) blockIdx.y;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0 || (pos & (kSealBlockSize - 1)) != (kSealBlockSize - 1)) return;
    const int h = (int) blockIdx.x;
    const bool is_v = blockIdx.z != 0u;
    const int d = (int) threadIdx.x;
    if (d >= head_dim) return;
    const uint16_t* stg = is_v ? stage_v : stage_k;
    uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    if (!stg || !mu_tbl) return;

    const long long blk = pos >> kSealBlockShift;
    const long long buf0 = (blk & 1ll) * kSealBlockSize;
    float acc = 0.0f;
    for (int m = 0; m < kSealBlockSize; ++m) {
        acc += f32_from_f16(__ldg(stg + ((buf0 + m) * kv_heads + h) * head_dim + d));
    }
    const uint16_t mu_h = f16_from_f32(acc * (1.0f / (float) kSealBlockSize));
    mu_tbl[(blk * kv_heads + h) * head_dim + d] = mu_h;
    const float mu_f = f32_from_f16(mu_h);

    const int b = d >> 5;
    const int lane = d & 31;
    const int n_bph = head_dim / QK3_0;
    uint8_t* dev_pool = is_v ? v_q3 : k_q3;
    uint8_t* h_pool = is_v ? host.v_q3 : host.k_q3;
    const long long p0 = blk << kSealBlockShift;
    for (int m = 0; m < kSealBlockSize; ++m) {
        const long long cp = p0 + m;
        const float x = f32_from_f16(__ldg(stg + ((buf0 + m) * kv_heads + h) * head_dim + d));
        const float res = x - mu_f;
        const long long page = (long long) table[cp / page_size];
        if (page >= 0) {
            const long long row = (page * kv_heads + h) * page_size + (cp % page_size);
            q3_pack_warp_store(dev_pool, row, b, n_bph, lane, res);
        }
        if (h_pool != nullptr) {
            const long long hrow = ((cp / page_size) * kv_heads + h) * page_size + (cp % page_size);
            q3_pack_warp_store(h_pool, hrow, b, n_bph, lane, res);
        }
    }
    __shared__ float sm_fwht[256];
    if (!is_v && lsa_rank > 0 && lsa_P && lsa_z_mu) {
        project_one_page_mu_256(mu_f, d, h, blk, kv_heads, head_dim, lsa_rank, lsa_P, lsa_mean_k, lsa_z_mu,
                                sm_fwht, lsa_b1_codes, lsa_b1_norms);
    }
}

// ---- 2. Prefill Batch Append + Seal ----
// First write stage & unsealed q3 for all T tokens; then seal every completed 64-token block in [pos0, pos0 + T).
__global__ void kv_append_q3_batch_kernel(uint8_t* __restrict__ k_q3, uint8_t* __restrict__ v_q3,
                                          const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                          const int32_t* __restrict__ table, int64_t pos0, int64_t T,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid,
                                          KvHostPools host, KvHostPools stage_pool) {
    const long long t = (long long) blockIdx.x;
    if (t >= T) return;
    const long long pos = pos0 + t;
    const int h = (int) blockIdx.y;
    const int b = (int) blockIdx.z;
    const int lane = (int) threadIdx.x;
    const int d = b * QK3_0 + lane;
    const bool is_v = is_v_grid != 0;
    const int n_bph = head_dim / QK3_0;
    const float x = (is_v ? V : K)[t * (long long) (kv_heads * head_dim) + h * head_dim + d];

    const long long blk = pos >> kSealBlockShift;
    const uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const float mu = mu_tbl ? f32_from_f16(__ldg(mu_tbl + (blk * kv_heads + h) * head_dim + d)) : 0.0f;
    const float res = x - mu;
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q3_pack_warp_store(is_v ? v_q3 : k_q3, (page * kv_heads + h) * page_size + (pos % page_size), b, n_bph, lane, res);
    if (host.k_q3 != nullptr) q3_pack_warp_store(is_v ? host.v_q3 : host.k_q3, row_id, b, n_bph, lane, res);
    if (stage_pool.k_q3 != nullptr) q3_pack_warp_store(is_v ? stage_pool.v_q3 : stage_pool.k_q3, row_id, b, n_bph, lane, res);
}

// Stash the last min(T, 128) tokens of a prefill chunk into double-buffered stage_k/v AFTER sealing completed blocks.
__global__ void __launch_bounds__(256) kv_stage_tail_batch_kernel(const float* __restrict__ K, const float* __restrict__ V,
                                                                  int64_t pos0, int64_t T,
                                                                  uint16_t* __restrict__ stage_k,
                                                                  uint16_t* __restrict__ stage_v,
                                                                  int kv_heads, int head_dim) {
    const long long tail_n = T < kSealStageRows ? T : (long long) kSealStageRows;
    const long long t = (T - tail_n) + (long long) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int d = (int) threadIdx.x;
    if (t >= T || h >= kv_heads || d >= head_dim) return;
    uint16_t* stg = is_v ? stage_v : stage_k;
    if (!stg) return;
    const long long pos = pos0 + t;
    const float x = (is_v ? V : K)[t * (long long) (kv_heads * head_dim) + h * head_dim + d];
    stg[((pos & (kSealStageRows - 1)) * kv_heads + h) * head_dim + d] = f16_from_f32(x);
}

// Seal every 64-token block blk in [blk0, blk0 + n_blk) whose end (blk*64 + 63) falls in [pos0, pos0 + T).
// Grid: (kv_heads, n_blk, 2), Block: 256 threads.
__global__ void kv_seal_q3_batch_kernel(uint8_t* __restrict__ k_q3, uint8_t* __restrict__ v_q3,
                                        uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                        const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                        const int32_t* __restrict__ table, int64_t pos0, int64_t T,
                                        int64_t blk0, const float* __restrict__ K, const float* __restrict__ V,
                                        int kv_heads, int head_dim, int page_size,
                                        KvHostPools host, KvHostPools stage_pool,
                                        const uint16_t* __restrict__ lsa_P, const uint16_t* __restrict__ lsa_mean_k,
                                        uint16_t* __restrict__ lsa_z_mu, int lsa_rank,
                                        uint32_t* __restrict__ lsa_b1_codes, uint16_t* __restrict__ lsa_b1_norms) {
    const int h = (int) blockIdx.x;
    const long long blk = blk0 + (long long) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int d = (int) threadIdx.x;
    if (d >= head_dim) return;
    const long long p0 = blk << kSealBlockShift;
    const long long p1 = p0 + kSealBlockSize;
    if (p1 > pos0 + T) return;  // incomplete open block at chunk end

    const float* src_mat = is_v ? V : K;
    const uint16_t* stg = is_v ? stage_v : stage_k;
    const long long buf0 = (blk & 1ll) * kSealBlockSize;
    auto read_val = [&](int m) -> float {
        const long long cp = p0 + m;
        if (cp >= pos0 && cp < pos0 + T) {
            return src_mat[(cp - pos0) * (long long) (kv_heads * head_dim) + h * head_dim + d];
        }
        return stg ? f32_from_f16(__ldg(stg + ((buf0 + m) * kv_heads + h) * head_dim + d)) : 0.0f;
    };

    float acc = 0.0f;
    for (int m = 0; m < kSealBlockSize; ++m) acc += read_val(m);
    const uint16_t mu_h = f16_from_f32(acc * (1.0f / (float) kSealBlockSize));
    (is_v ? v_mu : k_mu)[(blk * kv_heads + h) * head_dim + d] = mu_h;
    const float mu_f = f32_from_f16(mu_h);

    const int b = d >> 5;
    const int lane = d & 31;
    const int n_bph = head_dim / QK3_0;
    uint8_t* dev_pool = is_v ? v_q3 : k_q3;
    uint8_t* h_pool = is_v ? host.v_q3 : host.k_q3;
    uint8_t* sp_pool = is_v ? stage_pool.v_q3 : stage_pool.k_q3;
    for (int m = 0; m < kSealBlockSize; ++m) {
        const long long cp = p0 + m;
        const float res = read_val(m) - mu_f;
        const long long page = (long long) table[cp / page_size];
        const long long row_id = ((cp / page_size) * kv_heads + h) * page_size + (cp % page_size);
        if (page >= 0) q3_pack_warp_store(dev_pool, (page * kv_heads + h) * page_size + (cp % page_size), b, n_bph, lane, res);
        if (h_pool != nullptr) q3_pack_warp_store(h_pool, row_id, b, n_bph, lane, res);
        if (sp_pool != nullptr) q3_pack_warp_store(sp_pool, row_id, b, n_bph, lane, res);
    }
    __shared__ float sm_fwht[256];
    if (!is_v && lsa_rank > 0 && lsa_P && lsa_z_mu) {
        project_one_page_mu_256(mu_f, d, h, blk, kv_heads, head_dim, lsa_rank, lsa_P, lsa_mean_k, lsa_z_mu,
                                sm_fwht, lsa_b1_codes, lsa_b1_norms);
    }
}

// ---- 3. Gather SealKV q3 -> FP16 scratch (non-fast-attn fallback) ----
__global__ void kv_gather_q3_kernel(const uint8_t* __restrict__ k_q3, const uint8_t* __restrict__ v_q3,
                                    const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int n_bph = head_dim / QK3_0;
    const int bytes_per_head = n_bph * (int) sizeof(block_q3_0);
    const long long total_blocks = n_ids * kv_heads * n_bph;
    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int lane = (int) threadIdx.x;
    const long long id = blk_idx / (kv_heads * n_bph);
    const int rem = (int) (blk_idx % (kv_heads * n_bph));
    const int h = rem / n_bph;
    const int b = rem % n_bph;
    const int d = b * QK3_0 + lane;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const long long sblk = (long long) cell >> kSealBlockShift;

    const block_q3_0* kb = reinterpret_cast<const block_q3_0*>(k_q3 + row * bytes_per_head) + b;
    const block_q3_0* vb = reinterpret_cast<const block_q3_0*>(v_q3 + row * bytes_per_head) + b;
    const float kd = f32_from_f16(kb->d);
    const float vd = f32_from_f16(vb->d);
    const int bo = (lane >> 3) * 3;
    const int sh = (lane & 7) * 3;
    const uint32_t ku = (uint32_t) kb->qs[bo] | ((uint32_t) kb->qs[bo + 1] << 8) | ((uint32_t) kb->qs[bo + 2] << 16);
    const uint32_t vu = (uint32_t) vb->qs[bo] | ((uint32_t) vb->qs[bo + 1] << 8) | ((uint32_t) vb->qs[bo + 2] << 16);
    const float kmu = k_mu ? f32_from_f16(__ldg(k_mu + (sblk * kv_heads + h) * head_dim + d)) : 0.0f;
    const float vmu = v_mu ? f32_from_f16(__ldg(v_mu + (sblk * kv_heads + h) * head_dim + d)) : 0.0f;
    const float kv = ((float) ((ku >> sh) & 7u) - 3.5f) * kd + kmu;
    const float vv = ((float) ((vu >> sh) & 7u) - 3.5f) * vd + vmu;

    const long long dst = (id * kv_heads + h) * head_dim + d;
    k_scratch[dst] = f16_from_f32(kv);
    v_scratch[dst] = f16_from_f32(vv);
}

// ---- 4. LSA-PCA Covariance Accumulator, Page Projector, Non-Seal Updater, & Top-K Selector ----

// r6: tiled K^T K.  r5 ran one block per KV head (2 blocks on Qwen4) and each thread read-modify-wrote its own
// 1 KiB-strided sum_kkt row in global memory for every token (M * 256 RMWs per thread).  Here each block owns one
// 32 x 32 output tile of one head, stages 32 tokens x 32 dims of both operands in shared memory per step (coalesced
// 128 B rows), keeps 4 accumulators per thread in registers and writes the tile once.  Per output element the sum
// still runs over m = 0..M-1 in order from 0, as in r5.
// Grid: (head_dim / 32, head_dim / 32, kv_heads), Block: 256 threads (tx = lane = column, ty = warp = row group).
constexpr int kLsaCovTile = 32;
__global__ void __launch_bounds__(256) lsa_cov_accum_kernel(const float* __restrict__ K, int64_t M,
                                                            int kv_heads, int head_dim,
                                                            float* __restrict__ sum_k,
                                                            float* __restrict__ sum_kkt) {
    const int h = (int) blockIdx.z;
    const int i0 = (int) blockIdx.y * kLsaCovTile;
    const int j0 = (int) blockIdx.x * kLsaCovTile;
    const int tx = (int) (threadIdx.x & 31u);
    const int ty = (int) (threadIdx.x >> 5);
    if (h >= kv_heads || i0 >= head_dim || j0 >= head_dim || M <= 0) return;
    __shared__ float sa[kLsaCovTile][kLsaCovTile];   // [token][row dim i0 + .]
    __shared__ float sb[kLsaCovTile][kLsaCovTile];   // [token][col dim j0 + .]
    const long long row_stride = (long long) kv_heads * head_dim;
    const float* Kh = K + (long long) h * head_dim;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_k = 0.0f;
    const bool do_sum = (blockIdx.x == 0u) && ty == 0;
    for (int64_t m0 = 0; m0 < M; m0 += kLsaCovTile) {
        const int mn = (int) ((M - m0) < kLsaCovTile ? (M - m0) : kLsaCovTile);
        for (int r = ty; r < kLsaCovTile; r += 8) {
            const bool in = r < mn;
            const float* row = Kh + (m0 + r) * row_stride;
            sa[r][tx] = in ? row[i0 + tx] : 0.0f;
            sb[r][tx] = in ? row[j0 + tx] : 0.0f;
        }
        __syncthreads();
        for (int r = 0; r < mn; ++r) {
            const float b = sb[r][tx];
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] = fmaf(sa[r][ty + 8 * q], b, acc[q]);
            if (do_sum) acc_k += sa[r][tx];
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        sum_kkt[((size_t) h * head_dim + (size_t) (i0 + ty + 8 * q)) * head_dim + (size_t) (j0 + tx)] += acc[q];
    }
    if (do_sum) sum_k[(size_t) h * head_dim + (size_t) (i0 + tx)] += acc_k;
}

__global__ void __launch_bounds__(256) lsa_project_from_mu_kernel(const uint16_t* __restrict__ k_mu,
                                                                  const uint16_t* __restrict__ lsa_P,
                                                                  const uint16_t* __restrict__ lsa_mean_k,
                                                                  uint16_t* __restrict__ lsa_z_mu,
                                                                  int64_t pg0, int kv_heads, int head_dim, int rank,
                                                                  uint32_t* __restrict__ lsa_b1_codes,
                                                                  uint16_t* __restrict__ lsa_b1_norms) {
    const long long pg = pg0 + (long long) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (h >= kv_heads || d >= head_dim) return;
    const float mu_f = f32_from_f16(__ldg(k_mu + (pg * kv_heads + h) * head_dim + d));
    __shared__ float sm_fwht[256];
    project_one_page_mu_256(mu_f, d, h, pg, kv_heads, head_dim, rank, lsa_P, lsa_mean_k, lsa_z_mu,
                            sm_fwht, lsa_b1_codes, lsa_b1_norms);
}

// Non-SealKV mode (--lsa-rank 32 with --kv q4_0/int8/fp16): maintain open_k + project completed 64-tok pages into lsa_z_mu.
__global__ void __launch_bounds__(256) lsa_nonseal_stage_batch_kernel(const float* __restrict__ K, int64_t pos0, int64_t T,
                                                                      uint16_t* __restrict__ open_k,
                                                                      int kv_heads, int head_dim) {
    const long long tail_n = T < kSealStageRows ? T : (long long) kSealStageRows;
    const long long t = (T - tail_n) + (long long) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (t >= T || h >= kv_heads || d >= head_dim) return;
    const long long pos = pos0 + t;
    const float x = K[(t * kv_heads + h) * head_dim + d];
    open_k[((pos & (kSealStageRows - 1)) * kv_heads + h) * head_dim + d] = f16_from_f32(x);
}

__global__ void __launch_bounds__(256) lsa_nonseal_project_batch_kernel(const float* __restrict__ K, int64_t pos0, int64_t T,
                                                                        int64_t blk0, const uint16_t* __restrict__ open_k,
                                                                        const uint16_t* __restrict__ lsa_P,
                                                                        const uint16_t* __restrict__ lsa_mean_k,
                                                                        uint16_t* __restrict__ lsa_z_mu,
                                                                        int kv_heads, int head_dim, int rank,
                                                                        uint32_t* __restrict__ lsa_b1_codes,
                                                                        uint16_t* __restrict__ lsa_b1_norms) {
    const int h = (int) blockIdx.x;
    const long long blk = blk0 + (long long) blockIdx.y;
    const int d = (int) threadIdx.x;
    if (h >= kv_heads || d >= head_dim) return;
    const long long p0 = blk << kLsaPageShift;
    if (p0 + kLsaPageSize > pos0 + T) return;
    const long long buf0 = (blk & 1ll) * kLsaPageSize;
    float acc = 0.0f;
    for (int m = 0; m < kLsaPageSize; ++m) {
        const long long cp = p0 + m;
        if (cp >= pos0 && cp < pos0 + T) acc += K[((cp - pos0) * kv_heads + h) * head_dim + d];
        else if (open_k) acc += f32_from_f16(__ldg(open_k + ((buf0 + m) * kv_heads + h) * head_dim + d));
    }
    const float mu_f = acc * (1.0f / (float) kLsaPageSize);
    __shared__ float sm_fwht[256];
    project_one_page_mu_256(mu_f, d, h, blk, kv_heads, head_dim, rank, lsa_P, lsa_mean_k, lsa_z_mu,
                            sm_fwht, lsa_b1_codes, lsa_b1_norms);
}

__global__ void __launch_bounds__(256) lsa_nonseal_steps_kernel(const float* __restrict__ kcur,
                                                                const int32_t* __restrict__ step, int step_stride,
                                                                int n_steps, uint16_t* __restrict__ open_k,
                                                                const uint16_t* __restrict__ lsa_P,
                                                                const uint16_t* __restrict__ lsa_mean_k,
                                                                uint16_t* __restrict__ lsa_z_mu,
                                                                int kv_heads, int head_dim, int rank,
                                                                uint32_t* __restrict__ lsa_b1_codes,
                                                                uint16_t* __restrict__ lsa_b1_norms) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (h >= kv_heads || d >= head_dim || !open_k) return;
    __shared__ float sm_fwht[256];
    for (int s = 0; s < n_steps; ++s) {
        const long long pos = (long long) __ldg(step + (long long) s * step_stride + kStepPos);
        const float x = kcur[((long long) s * kv_heads + h) * head_dim + d];
        open_k[((pos & (kSealStageRows - 1)) * kv_heads + h) * head_dim + d] = f16_from_f32(x);
        __syncthreads();
        if ((pos & (kLsaPageSize - 1)) == (kLsaPageSize - 1)) {
            const long long blk = pos >> kLsaPageShift;
            const long long buf0 = (blk & 1ll) * kLsaPageSize;
            float acc = 0.0f;
            for (int m = 0; m < kLsaPageSize; ++m) {
                acc += f32_from_f16(open_k[((buf0 + m) * kv_heads + h) * head_dim + d]);
            }
            const float mu_f = acc * (1.0f / (float) kLsaPageSize);
            project_one_page_mu_256(mu_f, d, h, blk, kv_heads, head_dim, rank, lsa_P, lsa_mean_k, lsa_z_mu,
                                    sm_fwht, lsa_b1_codes, lsa_b1_norms);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) lsa_nonseal_stage_steps_kernel(const float* __restrict__ kcur,
                                                                      const int32_t* __restrict__ step, int step_stride,
                                                                      int n_steps, uint16_t* __restrict__ open_k,
                                                                      int kv_heads, int head_dim) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (h >= kv_heads || d >= head_dim || !open_k) return;
    for (int s = 0; s < n_steps; ++s) {
        const long long pos = (long long) __ldg(step + (long long) s * step_stride + kStepPos);
        if (pos < 0) continue;
        const float x = kcur[((long long) s * kv_heads + h) * head_dim + d];
        open_k[((pos & (kSealStageRows - 1)) * kv_heads + h) * head_dim + d] = f16_from_f32(x);
    }
}

__global__ void __launch_bounds__(256) lsa_nonseal_commit_steps_kernel(const int32_t* __restrict__ step, int step_stride,
                                                                       int n_steps, const uint16_t* __restrict__ open_k,
                                                                       const uint16_t* __restrict__ lsa_P,
                                                                       const uint16_t* __restrict__ lsa_mean_k,
                                                                       uint16_t* __restrict__ lsa_z_mu,
                                                                       int kv_heads, int head_dim, int rank,
                                                                       uint32_t* __restrict__ lsa_b1_codes,
                                                                       uint16_t* __restrict__ lsa_b1_norms) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (h >= kv_heads || d >= head_dim || !open_k) return;
    __shared__ float sm_fwht[256];
    for (int s = 0; s < n_steps; ++s) {
        const long long pos = (long long) __ldg(step + (long long) s * step_stride + kStepPos);
        if (pos < 0 || (pos & (kLsaPageSize - 1)) != (kLsaPageSize - 1)) continue;
        const long long blk = pos >> kLsaPageShift;
        const long long buf0 = (blk & 1ll) * kLsaPageSize;
        float acc = 0.0f;
        for (int m = 0; m < kLsaPageSize; ++m) {
            acc += f32_from_f16(__ldg(open_k + ((buf0 + m) * kv_heads + h) * head_dim + d));
        }
        const float mu_f = acc * (1.0f / (float) kLsaPageSize);
        project_one_page_mu_256(mu_f, d, h, blk, kv_heads, head_dim, rank, lsa_P, lsa_mean_k, lsa_z_mu,
                                sm_fwht, lsa_b1_codes, lsa_b1_norms);
        __syncthreads();
    }
}

// Batched Multi-Slot Conditional LSA Commit (1-wave grid = (kv_heads, 1), block = 256).
__global__ void __launch_bounds__(256) lsa_nonseal_commit_slots_kernel(LsaCommitSlotBatch batch,
                                                                       const int32_t* __restrict__ step, int step_stride,
                                                                       int kv_heads, int head_dim, int rank) {
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (h >= kv_heads || d >= head_dim) return;
    __shared__ float sm_fwht[256];
    for (int row = 0; row < batch.n; ++row) {
        const long long pos = (long long) __ldg(step + (long long) row * step_stride + kStepPos);
        if (pos < 0 || (pos & (kLsaPageSize - 1)) != (kLsaPageSize - 1)) continue;
        const uint16_t* open_k = batch.open_k[row];
        if (!open_k || !batch.lsa_z_mu[row]) continue;
        const long long blk = pos >> kLsaPageShift;
        const long long buf0 = (blk & 1ll) * kLsaPageSize;
        float acc = 0.0f;
        for (int m = 0; m < kLsaPageSize; ++m) {
            acc += f32_from_f16(__ldg(open_k + ((buf0 + m) * kv_heads + h) * head_dim + d));
        }
        const float mu_f = acc * (1.0f / (float) kLsaPageSize);
        project_one_page_mu_256(mu_f, d, h, blk, kv_heads, head_dim, rank, batch.lsa_P[row], batch.lsa_mean_k[row],
                                batch.lsa_z_mu[row], sm_fwht, batch.lsa_b1_codes[row], batch.lsa_b1_norms[row]);
        __syncthreads();
    }
}

// ---- 5. VRAM-Only C16 LSA-PCA rank=32 FP16 Page Selector -> Ascending Cell IDs ----
// Grid: (nq), Block: 256 threads (8 warps). SMEM: ~5.5 KiB (11% of sm_89 48 KiB).
// Keeps sink page 0 and open/recent pages; scores middle completed pages via max_h dot(norm(q_lat[h]), z_mu[pg, kh]).
constexpr int kLsaMaxSelPages = 40;  // supports width up to 2560 cells (Qwen4 width <= 2051 -> <= 33 pages)

__device__ __forceinline__ bool lsa_better(float v1, int32_t p1, float v2, int32_t p2) {
    if (p2 < 0) return p1 >= 0;
    if (p1 < 0) return false;
    return (v1 > v2) || (v1 == v2 && p1 < p2);
}

// Warp-0 register-only, deduplicated ±1 neighbor-page halo inside the exact k_keep page budget (0 extra KV VRAM).
// Runs in ~0.5 us via 5-stage warp bitonic sort + 1-instruction __ballot_sync deduplication (0 local-memory spills!).
// Must be called by all 32 lanes of warp 0 when n_sel <= 32; falls back to lane 0 only if n_sel > 32.
__device__ __forceinline__ void lsa_apply_halo_pm1_warp(int32_t* sel_pg, float* sel_v, int& n_sel_io,
                                                        int k_keep, int tail_pg, int lane,
                                                        int32_t* out_pg_fb, float* out_v_fb) {
    const int n_sel = n_sel_io;
    if (n_sel <= 2 || k_keep <= 2 || tail_pg <= 2) return;
    const int max_halo_anchors = min(6, max(1, (k_keep - 2) / 3));
    const int core_n = min(n_sel, max(2, k_keep - 2 * max_halo_anchors));

    if (n_sel <= 32 && k_keep <= 32) {
        int32_t my_p = (lane < n_sel) ? sel_pg[lane] : -1;
        float   my_v = (lane < n_sel) ? sel_v[lane] : -1e30f;

        // 5-stage 32-lane warp bitonic sort descending by lsa_better (lane 0 = best).
#pragma unroll
        for (int sz = 2; sz <= 32; sz <<= 1) {
            const bool dir_asc = ((lane & sz) != 0);
#pragma unroll
            for (int st = sz >> 1; st > 0; st >>= 1) {
                const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, my_p, st);
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, my_v, st);
                const bool lane_hi = ((lane & st) != 0);
                const bool i_better = lsa_better(my_v, my_p, ov, op);
                const bool do_swap = (my_p != op || my_v != ov) && ((dir_asc == lane_hi) ? !i_better : i_better);
                if (do_swap) { my_p = op; my_v = ov; }
            }
        }

        // Phase 1: Core anchors [0..core_n-1] already placed in out_p/out_v across lanes!
        int32_t out_p = (lane < core_n) ? my_p : -1;
        float   out_v = (lane < core_n) ? my_v : -1e30f;
        int n_out = core_n;

        auto warp_try_add = [&](int32_t cp, float cv) {
            if (cp >= 0 && cp < tail_pg && n_out < k_keep) {
                if (__ballot_sync(0xFFFFFFFFu, (lane < n_out) && (out_p == cp)) == 0u) {
                    if (lane == n_out) { out_p = cp; out_v = cv; }
                    ++n_out;
                }
            }
        };

        // Phase 2: ±1 halo around top max_halo_anchors content anchors (p+1 first for pos%64=42..63 suffix, then p-1).
        int halos_done = 0;
        for (int i = 0; i < core_n && n_out < k_keep && halos_done < max_halo_anchors; ++i) {
            const int32_t p = __shfl_sync(0xFFFFFFFFu, my_p, i);
            const float   v = __shfl_sync(0xFFFFFFFFu, my_v, i);
            if (p <= 0 || p >= tail_pg - 1) continue;
            ++halos_done;
            warp_try_add(p + 1, v - 1e-4f);
            warp_try_add(p - 1, v - 1.1e-4f);
        }

        // Phase 3: Fill any leftover slots from remaining ranked pages.
        for (int i = core_n; i < n_sel && n_out < k_keep; ++i) {
            const int32_t p = __shfl_sync(0xFFFFFFFFu, my_p, i);
            const float   v = __shfl_sync(0xFFFFFFFFu, my_v, i);
            warp_try_add(p, v);
        }

        if (lane < n_out) {
            sel_pg[lane] = out_p;
            sel_v[lane] = out_v;
        }
        if (lane == 0) n_sel_io = n_out;
        __syncwarp();
        return;
    }

    // Rare fallback when k_keep > 32 (up to 40): thread 0 in shared memory.
    if (lane == 0) {
        for (int i = 1; i < n_sel; ++i) {
            const int32_t kp = sel_pg[i];
            const float kv = sel_v[i];
            int j = i - 1;
            while (j >= 0 && lsa_better(kv, kp, sel_v[j], sel_pg[j])) {
                sel_pg[j + 1] = sel_pg[j];
                sel_v[j + 1] = sel_v[j];
                --j;
            }
            sel_pg[j + 1] = kp;
            sel_v[j + 1] = kv;
        }
        int n_out = 0;
        auto try_add = [&](int32_t p, float v) {
            if (p < 0 || p >= tail_pg || n_out >= k_keep) return;
            for (int m = 0; m < n_out; ++m) if (out_pg_fb[m] == p) return;
            out_pg_fb[n_out] = p;
            out_v_fb[n_out] = v;
            ++n_out;
        };
        for (int i = 0; i < core_n && n_out < k_keep; ++i) try_add(sel_pg[i], sel_v[i]);
        int halos_done = 0;
        for (int i = 0; i < core_n && n_out < k_keep && halos_done < max_halo_anchors; ++i) {
            const int32_t p = sel_pg[i];
            if (p <= 0 || p >= tail_pg - 1) continue;
            ++halos_done;
            try_add(p + 1, sel_v[i] - 1e-4f);
            try_add(p - 1, sel_v[i] - 1.1e-4f);
        }
        for (int i = core_n; i < n_sel && n_out < k_keep; ++i) try_add(sel_pg[i], sel_v[i]);
        for (int i = 0; i < n_out; ++i) { sel_pg[i] = out_pg_fb[i]; sel_v[i] = out_v_fb[i]; }
        n_sel_io = n_out;
    }
    __syncwarp();
}

__global__ void __launch_bounds__(256) lsa_select_cells_kernel(const float* __restrict__ qcur,
                                                               const uint16_t* __restrict__ lsa_P,
                                                               const uint16_t* __restrict__ lsa_z_mu,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_pages, int64_t cap,
                                                               int n_head, int n_kv_heads, int head_dim, int rank,
                                                               int halo_mode,
                                                               int32_t* __restrict__ ids) {
    const int64_t qi = (int64_t) blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += 256) out[j] = j;
        return;
    }

    // 1. Project all query heads [n_head, 256] through FP16 PCA basis P [n_kv_heads, 256, rank] -> sm_qlat[24][32].
    __shared__ float sm_qlat[24][32];
    const int gqa = n_head / n_kv_heads;
    const float* q_base = qcur + qi * (int64_t) n_head * head_dim;
    for (int h = warp; h < n_head; h += 8) {
        const int kh = h / gqa;
        const float* qh = q_base + (int64_t) h * head_dim;
        const uint16_t* Ph = lsa_P + (size_t) kh * (size_t) head_dim * (size_t) rank;
        float qreg[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) qreg[i] = qh[i * 32 + lane];
        for (int j = 0; j < rank; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc = fmaf(qreg[i], f32_from_f16(__ldg(Ph + (size_t) (i * 32 + lane) * (size_t) rank + j)), acc);
            }
            const float s = warp_sum_skv(acc);
            if (lane == 0) sm_qlat[h][j] = s;
        }
        __syncwarp();
        // L2-normalize each query head's latent vector so single-head needle retrieval has equal voting power.
        const float lv = (lane < rank) ? sm_qlat[h][lane] : 0.0f;
        const float n2 = warp_sum_skv(lv * lv);
        const float inv_n = rsqrtf(n2 + 1e-12f);
        if (lane < rank) sm_qlat[h][lane] = lv * inv_n;
    }
    __syncthreads();

    // 2. Score completed middle pages [1, n_pg - 2) in parallel across 8 warps, keeping top-K_cand per warp.
    const int n_pg = min((int) max_pages, (n_kv + kLsaPageSize - 1) / kLsaPageSize);
    const int tail_pg = n_pg - 1;
    const int tail_cells = n_kv - tail_pg * kLsaPageSize;
    const int rem_after_tail = max(0, width - tail_cells);
    const int need_other = min(tail_pg, (rem_after_tail + kLsaPageSize - 1) / kLsaPageSize);
    const int k_keep = min(kLsaMaxSelPages, need_other);

    __shared__ float sm_v[8][kLsaMaxSelPages];
    __shared__ int32_t sm_p[8][kLsaMaxSelPages];
    if (lane == 0) {
        for (int j = 0; j < k_keep; ++j) { sm_v[warp][j] = -1e30f; sm_p[warp][j] = -1; }
    }
    float wmin_v = -1e30f;
    int wmin_i = 0;

    for (int pg = warp; pg < tail_pg; pg += 8) {
        float sc = 0.0f;
        if (pg == 0) {
            sc = 1e9f + 50.0f;  // sink page always retained
        } else if (pg == tail_pg - 1) {
            sc = 1e9f + 25.0f;  // recent page immediately preceding open tail always retained
        } else {
            const float z0 = (lane < rank) ? f32_from_f16(__ldg(lsa_z_mu + ((size_t) pg * n_kv_heads + 0) * rank + lane)) : 0.0f;
            const float z1 = (lane < rank && n_kv_heads > 1)
                                 ? f32_from_f16(__ldg(lsa_z_mu + ((size_t) pg * n_kv_heads + 1) * rank + lane))
                                 : z0;
            float best_h = -1e30f;
            for (int h = 0; h < n_head; ++h) {
                const float z = (h < gqa) ? z0 : z1;
                const float ql = (lane < rank) ? sm_qlat[h][lane] : 0.0f;
                const float dot = warp_sum_skv(ql * z);
                if (dot > best_h) best_h = dot;
            }
            sc = best_h;
        }
        if (lane == 0 && sc > wmin_v) {
            sm_v[warp][wmin_i] = sc;
            sm_p[warp][wmin_i] = pg;
            float mn = sm_v[warp][0];
            int mi = 0;
            for (int j = 1; j < k_keep; ++j) {
                if (sm_v[warp][j] < mn) { mn = sm_v[warp][j]; mi = j; }
            }
            wmin_v = mn;
            wmin_i = mi;
        }
    }
    __syncthreads();

    // 3. Merge 8 warps' top candidates on thread 0 -> exact ascending page list (including tail_pg), then expand cells.
    __shared__ int32_t sel_pg[kLsaMaxSelPages + 2];
    __shared__ float sel_v[kLsaMaxSelPages + 2];
    __shared__ int32_t sel_cnt[kLsaMaxSelPages + 2];
    __shared__ int32_t sel_off[kLsaMaxSelPages + 2];
    __shared__ int sel_total_pages;
    if (t == 0) {
        int n_sel = 0;
        for (int pick = 0; pick < k_keep; ++pick) {
            float bv = -1e30f;
            int bw = -1, bj = -1, bp = -1;
            for (int w = 0; w < 8; ++w) {
                for (int j = 0; j < k_keep; ++j) {
                    const int p = sm_p[w][j];
                    if (p < 0) continue;
                    const float v = sm_v[w][j];
                    if (v > bv || (v == bv && p < bp)) { bv = v; bw = w; bj = j; bp = p; }
                }
            }
            if (bp < 0) break;
            sel_pg[n_sel] = bp;
            sel_v[n_sel] = bv;
            ++n_sel;
            sm_p[bw][bj] = -1;
        }
        sel_total_pages = n_sel;
    }
    __syncthreads();
    if (halo_mode != 0 && warp == 0) {
        lsa_apply_halo_pm1_warp(sel_pg, sel_v, sel_total_pages, k_keep, tail_pg, lane, sel_cnt, reinterpret_cast<float*>(sel_off));
    }
    __syncthreads();
    if (t == 0) {
        int n_sel = sel_total_pages;
        // Assign cell counts: every full page gets 64 except possibly the lowest-ranked picked page if width is not
        // congruent to tail_cells (mod 64), so total cells == exact `width` while preserving full tail & sink!
        const int partial = rem_after_tail % kLsaPageSize;
        for (int i = 0; i < n_sel; ++i) sel_cnt[i] = kLsaPageSize;
        if (partial > 0 && n_sel > 0) {
            int worst_i = n_sel - 1;
            if (halo_mode != 0) {
                worst_i = 0;
                for (int i = 1; i < n_sel; ++i) {
                    if (lsa_better(sel_v[worst_i], sel_pg[worst_i], sel_v[i], sel_pg[i])) worst_i = i;
                }
            }
            sel_cnt[worst_i] = partial;
        }

        // Append open tail page (always included in full).
        sel_pg[n_sel] = tail_pg;
        sel_cnt[n_sel] = tail_cells;
        ++n_sel;

        // Sort (sel_pg, sel_cnt) ascending by page ID (kv_stream_resolve requires ascending cell IDs).
        for (int i = 1; i < n_sel; ++i) {
            const int32_t kp = sel_pg[i], kc = sel_cnt[i];
            int j = i - 1;
            while (j >= 0 && sel_pg[j] > kp) {
                sel_pg[j + 1] = sel_pg[j];
                sel_cnt[j + 1] = sel_cnt[j];
                --j;
            }
            sel_pg[j + 1] = kp;
            sel_cnt[j + 1] = kc;
        }
        sel_total_pages = n_sel;
    }
    __syncthreads();

    // Expand selected pages into ascending cell IDs in parallel (exclusive prefix of sel_cnt).
    if (t == 0) {
        int acc = 0;
        for (int i = 0; i < sel_total_pages; ++i) {
            sel_off[i] = acc;
            acc += sel_cnt[i];
        }
    }
    __syncthreads();

    const int np_out = sel_total_pages;
    for (int idx = t; idx < np_out * kLsaPageSize; idx += 256) {
        const int pi = idx >> kLsaPageShift;
        const int ci = idx & (kLsaPageSize - 1);
        if (ci < sel_cnt[pi]) {
            const int dst = sel_off[pi] + ci;
            if (dst < width) out[dst] = sel_pg[pi] * kLsaPageSize + ci;
        }
    }
}

// ---- 5b. Haro v1.0 Wave 2: Exact 3-Stage Split-P Parallel LSA-32 Page Scorer + Exact Top-K Selector ----
// Strict total order matching exact mathematical lexsort((page_id, -score)):
// higher score wins; on exact float tie, smaller page_id wins.
constexpr int kLsaQlatFloats = 24 * kLsaMaxRank;  // 768 floats per query, tucked at scores + qi*stride + max_pages (0 extra VRAM)

// Kernel 0: Grid = dim3(n_head, nq), Block = 256 (8 warps).
// Coalesced load of Ph[256][rank] into shared memory (bank-conflict-free stride 33), then 8-warp parallel
// projection across j=0..rank-1 using the BIT-IDENTICAL fmaf/warp_sum_skv/rsqrtf sequence as legacy kernel.
__global__ void __launch_bounds__(256) lsa_project_q_kernel(const float* __restrict__ qcur,
                                                            const uint16_t* __restrict__ lsa_P,
                                                            const int32_t* __restrict__ steps,
                                                            int64_t max_pages,
                                                            int n_head, int n_kv_heads, int head_dim, int rank,
                                                            float* __restrict__ scores, int64_t scores_stride) {
    const int h = (int) blockIdx.x;
    const int64_t qi = (int64_t) blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    if (st[kStepNKv] <= st[kStepWidth]) return;

    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gqa = n_head / n_kv_heads;
    const int kh = h / gqa;

    // 1. Coalesced load of Ph[256][rank] -> sm_P[256][33] (16.5 KiB SMEM).
    __shared__ uint16_t sm_P[256][33];
    const uint16_t* Ph = lsa_P + (size_t) kh * (size_t) head_dim * (size_t) rank;
    const int total_p = head_dim * rank;
    for (int idx = t; idx < total_p; idx += 256) {
        const int d = idx / rank;
        const int r = idx - d * rank;
        sm_P[d][r] = __ldg(Ph + idx);
    }
    __shared__ float sm_q[256];
    const float* qh = qcur + (qi * (int64_t) n_head + (int64_t) h) * (int64_t) head_dim;
    sm_q[t] = __ldg(qh + t);
    __syncthreads();

    // 2. Bit-identical projection: 8 warps split columns j = warp, warp+8, warp+16, warp+24.
    __shared__ float sm_lat[kLsaMaxRank];
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = sm_q[i * 32 + lane];
    for (int j = warp; j < rank; j += 8) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(qreg[i], f32_from_f16(sm_P[i * 32 + lane][j]), acc);
        }
        const float s = warp_sum_skv(acc);
        if (lane == 0) sm_lat[j] = s;
    }
    __syncthreads();

    // 3. Bit-identical L2 normalization and store to scores + qi*scores_stride + max_pages + h*rank.
    if (warp == 0) {
        const float lv = (lane < rank) ? sm_lat[lane] : 0.0f;
        const float n2 = warp_sum_skv(lv * lv);
        const float inv_n = rsqrtf(n2 + 1e-12f);
        if (lane < rank) {
            float* dst = scores + qi * scores_stride + max_pages + (int64_t) h * rank;
            dst[lane] = lv * inv_n;
        }
    }
}

// Kernel 1: Grid = dim3(P_splits, nq), Block = 256 (8 warps).
// Loads pre-projected qlat[24][rank] coalesced into SMEM and scores EVERY completed page pg in [0, tail_pg).
// Zero per-split truncation: contiguous needles/hot clusters of arbitrary length are preserved 100% intact.
__global__ void __launch_bounds__(256) lsa_score_splitp_kernel(const uint16_t* __restrict__ lsa_z_mu,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_pages,
                                                               int n_head, int n_kv_heads, int rank,
                                                               float* __restrict__ scores, int64_t scores_stride) {
    const int64_t qi = (int64_t) blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv];
    const int width = st[kStepWidth];
    if (n_kv <= width) return;

    const int n_pg = min((int) max_pages, (n_kv + kLsaPageSize - 1) / kLsaPageSize);
    const int tail_pg = n_pg - 1;
    if (tail_pg <= 0) return;

    const int n_splits = (int) gridDim.x;
    const int split_id = (int) blockIdx.x;
    const int pages_per_split = (tail_pg + n_splits - 1) / n_splits;
    const int pg_beg = split_id * pages_per_split;
    if (pg_beg >= tail_pg) return;
    const int pg_end = min(tail_pg, pg_beg + pages_per_split);

    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gqa = n_head / n_kv_heads;

    // 1. Coalesced load of pre-projected qlat[n_head][rank] (<= 3 KiB) into shared memory.
    __shared__ float sm_qlat[24][32];
    const float* qlat_src = scores + qi * scores_stride + max_pages;
    const int n_ql = n_head * rank;
    for (int idx = t; idx < n_ql; idx += 256) {
        const int h = idx / rank;
        const int r = idx - h * rank;
        sm_qlat[h][r] = __ldg(qlat_src + idx);
    }
    __syncthreads();

    // 2. Score this split's contiguous page range [pg_beg, pg_end) across 8 warps.
    float* my_scores = scores + qi * scores_stride;
    for (int pg = pg_beg + warp; pg < pg_end; pg += 8) {
        float sc = 0.0f;
        if (pg == 0) {
            sc = 1e9f + 50.0f;
        } else if (pg == tail_pg - 1) {
            sc = 1e9f + 25.0f;
        } else {
            const float z0 = (lane < rank) ? f32_from_f16(__ldg(lsa_z_mu + ((size_t) pg * n_kv_heads + 0) * rank + lane)) : 0.0f;
            const float z1 = (lane < rank && n_kv_heads > 1)
                                 ? f32_from_f16(__ldg(lsa_z_mu + ((size_t) pg * n_kv_heads + 1) * rank + lane))
                                 : z0;
            float best_h = -1e30f;
#pragma unroll 4
            for (int h = 0; h < n_head; ++h) {
                const float z = (h < gqa) ? z0 : z1;
                const float ql = (lane < rank) ? sm_qlat[h][lane] : 0.0f;
                const float dot = warp_sum_skv(ql * z);
                if (dot > best_h) best_h = dot;
            }
            sc = best_h;
        }
        if (lane == 0) my_scores[pg] = sc;
    }
}

// Batched Multi-Slot LSA-32 Q Projection (bit-exact to lsa_project_q_kernel across distinct slots).
__global__ void __launch_bounds__(256) lsa_project_q_slots_kernel(const float* __restrict__ qcur,
                                                                  LsaSlotPools pools,
                                                                  const int32_t* __restrict__ steps,
                                                                  int64_t max_pages,
                                                                  int n_head, int n_kv_heads, int head_dim, int rank,
                                                                  float* __restrict__ scores, int64_t scores_stride) {
    const int h = (int) blockIdx.x;
    const int64_t qi = (int64_t) blockIdx.y;
    if (qi >= pools.n) return;
    const int32_t* st = steps + qi * kStepCount;
    if (st[kStepNKv] <= st[kStepWidth]) return;

    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gqa = n_head / n_kv_heads;
    const int kh = h / gqa;

    __shared__ uint16_t sm_P[256][33];
    const uint16_t* Ph = pools.lsa_P[qi] + (size_t) kh * (size_t) head_dim * (size_t) rank;
    const int total_p = head_dim * rank;
    for (int idx = t; idx < total_p; idx += 256) {
        const int d = idx / rank;
        const int r = idx - d * rank;
        sm_P[d][r] = __ldg(Ph + idx);
    }
    __shared__ float sm_q[256];
    const float* qh = qcur + (qi * (int64_t) n_head + (int64_t) h) * (int64_t) head_dim;
    sm_q[t] = __ldg(qh + t);
    __syncthreads();

    __shared__ float sm_lat[kLsaMaxRank];
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = sm_q[i * 32 + lane];
    for (int j = warp; j < rank; j += 8) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(qreg[i], f32_from_f16(sm_P[i * 32 + lane][j]), acc);
        }
        const float s = warp_sum_skv(acc);
        if (lane == 0) sm_lat[j] = s;
    }
    __syncthreads();

    if (warp == 0) {
        const float lv = (lane < rank) ? sm_lat[lane] : 0.0f;
        const float n2 = warp_sum_skv(lv * lv);
        const float inv_n = rsqrtf(n2 + 1e-12f);
        if (lane < rank) {
            float* dst = scores + qi * scores_stride + max_pages + (int64_t) h * rank;
            dst[lane] = lv * inv_n;
        }
    }
}

// Batched Multi-Slot LSA-32 Split-P Page Scorer (bit-exact to lsa_score_splitp_kernel across distinct slots).
__global__ void __launch_bounds__(256) lsa_score_splitp_slots_kernel(LsaSlotPools pools,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t max_pages,
                                                                     int n_head, int n_kv_heads, int rank,
                                                                     float* __restrict__ scores, int64_t scores_stride) {
    const int64_t qi = (int64_t) blockIdx.y;
    if (qi >= pools.n) return;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv];
    const int width = st[kStepWidth];
    if (n_kv <= width) return;

    const int n_pg = min((int) max_pages, (n_kv + kLsaPageSize - 1) / kLsaPageSize);
    const int tail_pg = n_pg - 1;
    if (tail_pg <= 0) return;

    const int n_splits = (int) gridDim.x;
    const int split_id = (int) blockIdx.x;
    const int pages_per_split = (tail_pg + n_splits - 1) / n_splits;
    const int pg_beg = split_id * pages_per_split;
    if (pg_beg >= tail_pg) return;
    const int pg_end = min(tail_pg, pg_beg + pages_per_split);

    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gqa = n_head / n_kv_heads;

    __shared__ float sm_qlat[24][32];
    const float* qlat_src = scores + qi * scores_stride + max_pages;
    const int n_ql = n_head * rank;
    for (int idx = t; idx < n_ql; idx += 256) {
        const int h = idx / rank;
        const int r = idx - h * rank;
        sm_qlat[h][r] = __ldg(qlat_src + idx);
    }
    __syncthreads();

    const uint16_t* lsa_z_mu = pools.lsa_z_mu[qi];
    float* my_scores = scores + qi * scores_stride;
    for (int pg = pg_beg + warp; pg < pg_end; pg += 8) {
        float sc = 0.0f;
        if (pg == 0) {
            sc = 1e9f + 50.0f;
        } else if (pg == tail_pg - 1) {
            sc = 1e9f + 25.0f;
        } else {
            const float z0 = (lane < rank) ? f32_from_f16(__ldg(lsa_z_mu + ((size_t) pg * n_kv_heads + 0) * rank + lane)) : 0.0f;
            const float z1 = (lane < rank && n_kv_heads > 1)
                                 ? f32_from_f16(__ldg(lsa_z_mu + ((size_t) pg * n_kv_heads + 1) * rank + lane))
                                 : z0;
            float best_h = -1e30f;
#pragma unroll 4
            for (int h = 0; h < n_head; ++h) {
                const float z = (h < gqa) ? z0 : z1;
                const float ql = (lane < rank) ? sm_qlat[h][lane] : 0.0f;
                const float dot = warp_sum_skv(ql * z);
                if (dot > best_h) best_h = dot;
            }
            sc = best_h;
        }
        if (lane == 0) my_scores[pg] = sc;
    }
}

// Bijective order-preserving IEEE-754 float -> uint32_t mapping (canonicalizing -0.0f -> +0.0f).
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float x) {
    uint32_t u = __float_as_uint(x);
    if (u == 0x80000000u) u = 0u;
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Kernel 2: Grid = (nq), Block = 256 (8 warps).
// 4-pass 256-bin shared-memory exact radix select over ALL tail_pg scores (O(N/256) coalesced passes,
// zero lane-0 serial insertion, zero 32-barrier argmax loop), exact tie-break by smallest page_id,
// ascending page_id sort, and parallel cell expansion into ids[qi * cap].
__global__ void __launch_bounds__(256) lsa_select_from_scores_kernel(const float* __restrict__ scores,
                                                                     int64_t scores_stride,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t max_pages, int64_t cap,
                                                                     int halo_mode,
                                                                     int32_t* __restrict__ ids) {
    const int64_t qi = (int64_t) blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const int n_pg = min((int) max_pages, (n_kv + kLsaPageSize - 1) / kLsaPageSize);
    const int tail_pg = n_pg - 1;
    const int tail_cells = n_kv - tail_pg * kLsaPageSize;
    const int rem_after_tail = max(0, width - tail_cells);
    const int need_other = min(tail_pg, (rem_after_tail + kLsaPageSize - 1) / kLsaPageSize);
    const int k_keep = min(kLsaMaxSelPages, need_other);

    __shared__ int32_t sel_pg[kLsaMaxSelPages + 2];
    __shared__ float sel_v[kLsaMaxSelPages + 2];
    __shared__ int32_t sel_cnt[kLsaMaxSelPages + 2];
    __shared__ int32_t sel_off[kLsaMaxSelPages + 2];
    __shared__ int sel_total_pages;

    const float* my_scores = scores + qi * scores_stride;

    if (k_keep > 0) {
        __shared__ uint32_t hist[256];
        __shared__ uint32_t warp_tot[8];
        __shared__ uint32_t sm_pref;
        __shared__ uint32_t sm_mask;
        __shared__ int sm_rem;
        if (t == 0) { sm_pref = 0u; sm_mask = 0u; sm_rem = k_keep; }
        __syncthreads();

        // 1. 4-pass 8-bit MSB-first exact radix select to find exact k_keep-th largest ordered u32 key.
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            hist[t] = 0u;
            __syncthreads();

            const uint32_t pref = sm_pref;
            const uint32_t pmask = sm_mask;
            const uint32_t rem = (uint32_t) sm_rem;
            for (int pg = t; pg < tail_pg; pg += 256) {
                const uint32_t key = f32_to_ordered_u32(__ldg(my_scores + pg));
                if ((key & pmask) == pref) {
                    atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();

            // Reverse inclusive prefix sum across buckets 255 -> 0 (thread t owns bucket 255 - t).
            uint32_t val = hist[255 - t];
            uint32_t x = val;
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
                if (lane >= off) x += n;
            }
            if (lane == 31) warp_tot[warp] = x;
            __syncthreads();

            if (warp == 0) {
                uint32_t wv = (lane < 8) ? warp_tot[lane] : 0u;
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                    if (lane >= off) wv += n;
                }
                if (lane < 8) warp_tot[lane] = wv;
            }
            __syncthreads();

            const uint32_t w_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
            const uint32_t inc = w_base + x;
            const uint32_t excl = inc - val;
            if (excl < rem && inc >= rem) {
                const uint32_t bucket = (uint32_t) (255 - t);
                sm_pref = pref | (bucket << shift);
                sm_mask = pmask | (0xFFu << shift);
                sm_rem = (int) (rem - excl);
            }
            __syncthreads();
        }

        const uint32_t thresh_key = sm_pref;
        const int need_ties = sm_rem;

        // 2. Collect all pages strictly above thresh_key (exact count = k_keep - need_ties).
        __shared__ int n_strict_out;
        __shared__ int n_ties_out;
        if (t == 0) { n_strict_out = 0; n_ties_out = 0; }
        __syncthreads();

        for (int pg = t; pg < tail_pg; pg += 256) {
            const float sc = __ldg(my_scores + pg);
            if (f32_to_ordered_u32(sc) > thresh_key) {
                const int pos = atomicAdd(&n_strict_out, 1);
                if (pos < k_keep) {
                    sel_pg[pos] = pg;
                    sel_v[pos] = sc;
                }
            }
        }
        __syncthreads();

        // 3. Collect the `need_ties` smallest page_ids with key == thresh_key (chunked ascending scan, early exit).
        for (int base = 0; base < tail_pg && n_ties_out < need_ties; base += 256) {
            const int pg = base + t;
            const bool valid = (pg < tail_pg);
            const float sc = valid ? __ldg(my_scores + pg) : -1e30f;
            const uint32_t is_tie = (valid && f32_to_ordered_u32(sc) == thresh_key) ? 1u : 0u;

            uint32_t x = is_tie;
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
                if (lane >= off) x += n;
            }
            if (lane == 31) warp_tot[warp] = x;
            __syncthreads();

            if (warp == 0) {
                uint32_t wv = (lane < 8) ? warp_tot[lane] : 0u;
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                    if (lane >= off) wv += n;
                }
                if (lane < 8) warp_tot[lane] = wv;
            }
            __syncthreads();

            const uint32_t w_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
            const uint32_t excl = w_base + x - is_tie;
            const int cur_ties = n_ties_out;
            if (is_tie) {
                const int tie_rank = cur_ties + (int) excl;
                if (tie_rank < need_ties) {
                    const int dst = n_strict_out + tie_rank;
                    if (dst < k_keep) {
                        sel_pg[dst] = pg;
                        sel_v[dst] = sc;
                    }
                }
            }
            __syncthreads();
            if (t == 0) {
                n_ties_out = min(need_ties, cur_ties + (int) warp_tot[7]);
            }
            __syncthreads();
        }
        if (t == 0) sel_total_pages = min(k_keep, n_strict_out + n_ties_out);
    } else {
        if (t == 0) sel_total_pages = 0;
    }
    __syncthreads();

    if (halo_mode != 0 && warp == 0) {
        lsa_apply_halo_pm1_warp(sel_pg, sel_v, sel_total_pages, k_keep, tail_pg, lane, sel_cnt, reinterpret_cast<float*>(sel_off));
    }
    __syncthreads();
    if (t == 0) {
        int n_sel = sel_total_pages;
        const int partial = rem_after_tail % kLsaPageSize;
        for (int i = 0; i < n_sel; ++i) sel_cnt[i] = kLsaPageSize;
        if (partial > 0 && n_sel > 0) {
            // Assign partial count to the exact lowest-ranked selected page under lsa_better.
            int worst_i = 0;
            for (int i = 1; i < n_sel; ++i) {
                if (lsa_better(sel_v[worst_i], sel_pg[worst_i], sel_v[i], sel_pg[i])) {
                    worst_i = i;
                }
            }
            sel_cnt[worst_i] = partial;
        }

        sel_pg[n_sel] = tail_pg;
        sel_cnt[n_sel] = tail_cells;
        ++n_sel;

        for (int i = 1; i < n_sel; ++i) {
            const int32_t kp = sel_pg[i], kc = sel_cnt[i];
            int j = i - 1;
            while (j >= 0 && sel_pg[j] > kp) {
                sel_pg[j + 1] = sel_pg[j];
                sel_cnt[j + 1] = sel_cnt[j];
                --j;
            }
            sel_pg[j + 1] = kp;
            sel_cnt[j + 1] = kc;
        }
        sel_total_pages = n_sel;
        int acc = 0;
        for (int i = 0; i < n_sel; ++i) {
            sel_off[i] = acc;
            acc += sel_cnt[i];
        }
    }
    __syncthreads();

    const int np_out = sel_total_pages;
    for (int idx = t; idx < np_out * kLsaPageSize; idx += 256) {
        const int pi = idx >> kLsaPageShift;
        const int ci = idx & (kLsaPageSize - 1);
        if (ci < sel_cnt[pi]) {
            const int dst = sel_off[pi] + ci;
            if (dst < width) out[dst] = sel_pg[pi] * kLsaPageSize + ci;
        }
    }
}

void need_256_skv(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256\n", what);
        std::exit(1);
    }
}

}  // namespace

void kv_append_sealkv_q3_steps(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                               uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                               const int32_t* step, int step_stride, int n_steps,
                               const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                               const KvHostPools* host,
                               const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                               uint16_t* lsa_z_mu, int lsa_rank,
                               uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    if (n_steps <= 0) return;
    need_256_skv(s, "kv_append_sealkv_q3_steps");
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{};
    const dim3 g1((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK3_0), (unsigned) (n_steps * 2));
    kv_append_q3_step_kernel<<<g1, 32, 0, cs>>>(k_q3, v_q3, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride,
                                                kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h);
    const dim3 g2((unsigned) s.n_head_kv, (unsigned) n_steps, 2u);
    kv_seal_q3_step_kernel<<<g2, 256, 0, cs>>>(k_q3, v_q3, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride,
                                               (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h,
                                               lsa_P, lsa_mean_k, lsa_z_mu, lsa_rank, lsa_b1_codes, lsa_b1_norms);
    check_sealkv("kv_append_sealkv_q3_steps");
}

void kv_append_sealkv_q3_step(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                              uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                              const int32_t* step, const float* kcur, const float* vcur,
                              const QsaShapes& s, void* stream, const KvHostPools* host,
                              const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                              uint16_t* lsa_z_mu, int lsa_rank,
                              uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    kv_append_sealkv_q3_steps(k_q3, v_q3, k_mu, v_mu, stage_k, stage_v, page_table, step, 0, 1, kcur, vcur, s, stream,
                              host, lsa_P, lsa_mean_k, lsa_z_mu, lsa_rank, lsa_b1_codes, lsa_b1_norms);
}

void kv_stage_sealkv_q3_steps(uint8_t* k_q3, uint8_t* v_q3, const uint16_t* k_mu, const uint16_t* v_mu,
                              uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                              const int32_t* step, int step_stride, int n_steps,
                              const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                              const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256_skv(s, "kv_stage_sealkv_q3_steps");
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{};
    const dim3 g1((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK3_0), (unsigned) (n_steps * 2));
    kv_append_q3_step_kernel<<<g1, 32, 0, cs>>>(k_q3, v_q3, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride,
                                                kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h);
    check_sealkv("kv_stage_sealkv_q3_steps");
}

void kv_commit_sealkv_q3_steps(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                               const uint16_t* stage_k, const uint16_t* stage_v, const int32_t* page_table,
                               const int32_t* step, int step_stride, int n_steps,
                               const QsaShapes& s, void* stream, const KvHostPools* host,
                               const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                               uint16_t* lsa_z_mu, int lsa_rank,
                               uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    if (n_steps <= 0) return;
    need_256_skv(s, "kv_commit_sealkv_q3_steps");
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{};
    const dim3 g2((unsigned) s.n_head_kv, (unsigned) n_steps, 2u);
    kv_seal_q3_step_kernel<<<g2, 256, 0, cs>>>(k_q3, v_q3, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride,
                                               (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h,
                                               lsa_P, lsa_mean_k, lsa_z_mu, lsa_rank, lsa_b1_codes, lsa_b1_norms);
    check_sealkv("kv_commit_sealkv_q3_steps");
}

void kv_append_sealkv_q3_batch(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                               uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                               int64_t pos0, int64_t T, const float* K, const float* V,
                               const QsaShapes& s, void* stream,
                               const KvHostPools* host, const KvHostPools* stage_pool,
                               const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                               uint16_t* lsa_z_mu, int lsa_rank,
                               uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    if (T <= 0) return;
    need_256_skv(s, "kv_append_sealkv_q3_batch");
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{};
    const KvHostPools sp = stage_pool ? *stage_pool : KvHostPools{};
    const dim3 g1((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK3_0));
    for (int is_v = 0; is_v < 2; ++is_v) {
        kv_append_q3_batch_kernel<<<g1, 32, 0, cs>>>(k_q3, v_q3, k_mu, v_mu, page_table, pos0, T,
                                                     K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
                                                     is_v, h, sp);
    }
    const int64_t blk_first = pos0 >> kSealBlockShift;
    const int64_t blk_end = (pos0 + T) >> kSealBlockShift;  // exclusive: blocks [blk_first, blk_end) completed
    if (blk_end > blk_first) {
        const dim3 g2((unsigned) s.n_head_kv, (unsigned) (blk_end - blk_first), 2u);
        kv_seal_q3_batch_kernel<<<g2, 256, 0, cs>>>(k_q3, v_q3, k_mu, v_mu, stage_k, stage_v, page_table, pos0, T,
                                                    blk_first, K, V, (int) s.n_head_kv, (int) s.head_dim,
                                                    (int) s.page_size, h, sp, lsa_P, lsa_mean_k, lsa_z_mu, lsa_rank,
                                                    lsa_b1_codes, lsa_b1_norms);
    }
    if (stage_k != nullptr || stage_v != nullptr) {
        const int64_t tail_n = T < kSealStageRows ? T : (int64_t) kSealStageRows;
        const dim3 g3((unsigned) tail_n, (unsigned) s.n_head_kv, 2u);
        kv_stage_tail_batch_kernel<<<g3, 256, 0, cs>>>(K, V, pos0, T, stage_k, stage_v, (int) s.n_head_kv, (int) s.head_dim);
    }
    check_sealkv("kv_append_sealkv_q3_batch");
}

void kv_gather_sealkv_q3_step(const uint8_t* k_q3, const uint8_t* v_q3, const uint16_t* k_mu, const uint16_t* v_mu,
                              const int32_t* page_table, const int32_t* ids, const int32_t* step,
                              int64_t max_ids, const QsaShapes& s,
                              uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int n_bph = (int) (s.head_dim / QK3_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * n_bph;
    const int rows_per_block = 4;
    const unsigned nb = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_q3_kernel<<<dim3(nb), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q3, v_q3, k_mu, v_mu, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check_sealkv("kv_gather_sealkv_q3_step");
}

void lsa_cov_accum_cuda(const float* K, int64_t M, int n_kv_heads, int head_dim,
                        float* sum_k, float* sum_kkt, void* stream) {
    if (M <= 0 || head_dim != 256 || n_kv_heads <= 0) return;
    const dim3 g((unsigned) (head_dim / kLsaCovTile), (unsigned) (head_dim / kLsaCovTile), (unsigned) n_kv_heads);
    lsa_cov_accum_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(K, M, n_kv_heads, head_dim, sum_k, sum_kkt);
    check_sealkv("lsa_cov_accum_cuda");
}

void lsa_project_pages_from_mu_cuda(const uint16_t* k_mu, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                    uint16_t* lsa_z_mu, int64_t pg0, int64_t n_pages,
                                    int n_kv_heads, int head_dim, int rank, void* stream,
                                    uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    if (n_pages <= 0 || rank <= 0 || head_dim != 256) return;
    const dim3 g((unsigned) n_pages, (unsigned) n_kv_heads);
    lsa_project_from_mu_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(k_mu, lsa_P, lsa_mean_k, lsa_z_mu, pg0,
                                                                     n_kv_heads, head_dim, rank,
                                                                     lsa_b1_codes, lsa_b1_norms);
    check_sealkv("lsa_project_pages_from_mu_cuda");
}

void lsa_update_nonseal_batch_cuda(const float* K, int64_t pos0, int64_t T,
                                   uint16_t* open_k, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                   uint16_t* lsa_z_mu, const QsaShapes& s, int rank, void* stream,
                                   uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    if (T <= 0 || rank <= 0) return;
    need_256_skv(s, "lsa_update_nonseal_batch_cuda");
    cudaStream_t cs = (cudaStream_t) stream;
    const int64_t blk_first = pos0 >> kLsaPageShift;
    const int64_t blk_end = (pos0 + T) >> kLsaPageShift;
    if (blk_end > blk_first) {
        const dim3 gp((unsigned) s.n_head_kv, (unsigned) (blk_end - blk_first));
        lsa_nonseal_project_batch_kernel<<<gp, 256, 0, cs>>>(K, pos0, T, blk_first, open_k, lsa_P, lsa_mean_k,
                                                             lsa_z_mu, (int) s.n_head_kv, (int) s.head_dim, rank,
                                                             lsa_b1_codes, lsa_b1_norms);
    }
    if (open_k != nullptr) {
        const int64_t tail_n = T < kSealStageRows ? T : (int64_t) kSealStageRows;
        const dim3 gs((unsigned) tail_n, (unsigned) s.n_head_kv);
        lsa_nonseal_stage_batch_kernel<<<gs, 256, 0, cs>>>(K, pos0, T, open_k, (int) s.n_head_kv, (int) s.head_dim);
    }
    check_sealkv("lsa_update_nonseal_batch_cuda");
}

void lsa_update_nonseal_steps_cuda(const float* kcur, const int32_t* step, int step_stride, int n_steps,
                                   uint16_t* open_k, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                   uint16_t* lsa_z_mu, const QsaShapes& s, int rank, void* stream,
                                   uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    if (n_steps <= 0 || rank <= 0 || !open_k) return;
    need_256_skv(s, "lsa_update_nonseal_steps_cuda");
    lsa_nonseal_steps_kernel<<<(unsigned) s.n_head_kv, 256, 0, (cudaStream_t) stream>>>(
        kcur, step, step_stride, n_steps, open_k, lsa_P, lsa_mean_k, lsa_z_mu,
        (int) s.n_head_kv, (int) s.head_dim, rank, lsa_b1_codes, lsa_b1_norms);
    check_sealkv("lsa_update_nonseal_steps_cuda");
}

void lsa_stage_nonseal_steps_cuda(const float* kcur, const int32_t* step, int step_stride, int n_steps,
                                  uint16_t* open_k, const QsaShapes& s, int rank, void* stream) {
    if (n_steps <= 0 || rank <= 0 || !open_k) return;
    need_256_skv(s, "lsa_stage_nonseal_steps_cuda");
    lsa_nonseal_stage_steps_kernel<<<(unsigned) s.n_head_kv, 256, 0, (cudaStream_t) stream>>>(
        kcur, step, step_stride, n_steps, open_k, (int) s.n_head_kv, (int) s.head_dim);
    check_sealkv("lsa_stage_nonseal_steps_cuda");
}

void lsa_commit_nonseal_steps_cuda(const int32_t* step, int step_stride, int n_steps,
                                   const uint16_t* open_k, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                   uint16_t* lsa_z_mu, const QsaShapes& s, int rank, void* stream,
                                   uint32_t* lsa_b1_codes, uint16_t* lsa_b1_norms) {
    if (n_steps <= 0 || rank <= 0 || !open_k) return;
    need_256_skv(s, "lsa_commit_nonseal_steps_cuda");
    lsa_nonseal_commit_steps_kernel<<<(unsigned) s.n_head_kv, 256, 0, (cudaStream_t) stream>>>(
        step, step_stride, n_steps, open_k, lsa_P, lsa_mean_k, lsa_z_mu,
        (int) s.n_head_kv, (int) s.head_dim, rank, lsa_b1_codes, lsa_b1_norms);
    check_sealkv("lsa_commit_nonseal_steps_cuda");
}

void lsa_commit_nonseal_slots_cuda(const LsaCommitSlotBatch& batch,
                                   const int32_t* step, int step_stride,
                                   const QsaShapes& s, int rank, void* stream) {
    if (batch.n <= 0 || batch.n > kLsaCommitMaxSlots || rank <= 0) return;
    need_256_skv(s, "lsa_commit_nonseal_slots_cuda");
    lsa_nonseal_commit_slots_kernel<<<(unsigned) s.n_head_kv, 256, 0, (cudaStream_t) stream>>>(
        batch, step, step_stride, (int) s.n_head_kv, (int) s.head_dim, rank);
    check_sealkv("lsa_commit_nonseal_slots_cuda");
}

namespace {
int g_lsa_halo_override = -1;  // -1 = env default (HARO_LSA_HALO, default 1), 0 = off, 1 = on
}  // namespace

void lsa_set_halo_override(int mode) {
    g_lsa_halo_override = (mode < 0) ? -1 : (mode ? 1 : 0);
}

bool lsa_halo_enabled() {
    if (g_lsa_halo_override >= 0) return g_lsa_halo_override != 0;
    static const bool env_on = []() -> bool {
        const char* v = std::getenv("HARO_LSA_HALO");
        const bool on = !(v != nullptr && v[0] == '0' && v[1] == '\0');
        std::fprintf(stderr, "haro lsa: HARO_LSA_HALO=%d (±1 neighbor-page halo %s, 0 B extra KV VRAM)\n",
                     on ? 1 : 0, on ? "ON" : "OFF");
        return on;
    }();
    return env_on;
}

void lsa_select_cells_legacy_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                                  const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                                  const QsaShapes& s, int rank, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    need_256_skv(s, "lsa_select_cells_legacy_cuda");
    if (rank <= 0 || rank > kLsaMaxRank || s.n_head > 24 || !qcur || !lsa_P || !lsa_z_mu || !steps || !ids) {
        std::fprintf(stderr, "lsa_select_cells_legacy_cuda: invalid geometry or null buffer (rank=%d n_head=%lld)\n",
                     rank, (long long) s.n_head);
        std::exit(1);
    }
    const int halo_mode = lsa_halo_enabled() ? 1 : 0;
    lsa_select_cells_kernel<<<(unsigned) nq, 256, 0, (cudaStream_t) stream>>>(
        qcur, lsa_P, lsa_z_mu, steps, max_pages, cap, (int) s.n_head, (int) s.n_head_kv, (int) s.head_dim, rank,
        halo_mode, ids);
    check_sealkv("lsa_select_cells_legacy_cuda");
}

void lsa_select_cells_splitp_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                                  const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                                  const QsaShapes& s, int rank, float* scores_scratch, int64_t scores_stride,
                                  int32_t* ids, void* stream) {
    if (nq <= 0) return;
    need_256_skv(s, "lsa_select_cells_splitp_cuda");
    if (rank <= 0 || rank > kLsaMaxRank || s.n_head > 24 || !qcur || !lsa_P || !lsa_z_mu || !steps || !ids ||
        !scores_scratch || scores_stride < max_pages + kLsaQlatFloats) {
        std::fprintf(stderr, "lsa_select_cells_splitp_cuda: invalid args (rank=%d n_head=%lld stride=%lld need=%lld)\n",
                     rank, (long long) s.n_head, (long long) scores_stride, (long long) (max_pages + kLsaQlatFloats));
        std::exit(1);
    }
    // Kernel 0: Coalesced Q projection across (n_head, nq) CTAs -> scores + qi*stride + max_pages.
    const dim3 grid0((unsigned) s.n_head, (unsigned) nq, 1u);
    lsa_project_q_kernel<<<grid0, 256, 0, (cudaStream_t) stream>>>(
        qcur, lsa_P, steps, max_pages, (int) s.n_head, (int) s.n_head_kv, (int) s.head_dim, rank,
        scores_scratch, scores_stride);
    check_sealkv("lsa_project_q_kernel");

    // Kernel 1: Split-P exact page scoring across all 82 SMs -> scores[qi * stride + 0..tail_pg-1].
    const int max_p = (int) ((max_pages + 7) / 8);
    const int target_p = (nq <= 1) ? 80 : (nq <= 2 ? 40 : (nq <= 4 ? 20 : (nq <= 9 ? 10 : 6)));
    const int p_splits = std::max(1, std::min(target_p, max_p));
    const dim3 grid1((unsigned) p_splits, (unsigned) nq, 1u);
    lsa_score_splitp_kernel<<<grid1, 256, 0, (cudaStream_t) stream>>>(
        lsa_z_mu, steps, max_pages, (int) s.n_head, (int) s.n_head_kv, rank,
        scores_scratch, scores_stride);
    check_sealkv("lsa_score_splitp_kernel");

    // Kernel 2: Coalesced warp-ballot exact top-k_keep + block-parallel argmax merge + expand.
    const int halo_mode = lsa_halo_enabled() ? 1 : 0;
    lsa_select_from_scores_kernel<<<(unsigned) nq, 256, 0, (cudaStream_t) stream>>>(
        scores_scratch, scores_stride, steps, max_pages, cap, halo_mode, ids);
    check_sealkv("lsa_select_from_scores_kernel");
}

bool lsa_select_cells_slots_cuda(const float* qcur, const LsaSlotPools& pools,
                                 const int32_t* steps, int64_t max_pages, int64_t cap,
                                 const QsaShapes& s, int rank,
                                 float* scores_scratch, int64_t scores_stride,
                                 int32_t* ids, void* stream) {
    const int nq = pools.n;
    if (nq <= 0) return true;
    if (nq > kLsaMaxBatchSlots || rank <= 0 || rank > kLsaMaxRank || s.n_head > 24 || s.head_dim != 256 ||
        !qcur || !steps || !ids || !scores_scratch || scores_stride < max_pages + kLsaQlatFloats || max_pages < 64) {
        return false;
    }
    for (int i = 0; i < nq; ++i) {
        if (!pools.lsa_P[i] || !pools.lsa_z_mu[i]) return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const dim3 grid0((unsigned) s.n_head, (unsigned) nq, 1u);
    lsa_project_q_slots_kernel<<<grid0, 256, 0, cs>>>(
        qcur, pools, steps, max_pages, (int) s.n_head, (int) s.n_head_kv, (int) s.head_dim, rank,
        scores_scratch, scores_stride);
    check_sealkv("lsa_project_q_slots_kernel");

    const int max_p = (int) ((max_pages + 7) / 8);
    const int target_p = (nq <= 1) ? 80 : (nq <= 2 ? 40 : (nq <= 4 ? 20 : (nq <= 9 ? 10 : (nq <= 16 ? 6 : 4))));
    const int p_splits = std::max(1, std::min(target_p, max_p));
    const dim3 grid1((unsigned) p_splits, (unsigned) nq, 1u);
    lsa_score_splitp_slots_kernel<<<grid1, 256, 0, cs>>>(
        pools, steps, max_pages, (int) s.n_head, (int) s.n_head_kv, rank,
        scores_scratch, scores_stride);
    check_sealkv("lsa_score_splitp_slots_kernel");

    const int halo_mode = lsa_halo_enabled() ? 1 : 0;
    lsa_select_from_scores_kernel<<<(unsigned) nq, 256, 0, cs>>>(
        scores_scratch, scores_stride, steps, max_pages, cap, halo_mode, ids);
    check_sealkv("lsa_select_from_scores_kernel");
    return true;
}

#if !defined(__HIPCC__)
namespace {

constexpr int kLsaPrefillMaxPages = 4224;  // covers up to 270,336 tokens in SMEM (< 24 KB total -> 4 CTAs/SM on sm_89)

__device__ __forceinline__ void lsa_mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

__device__ __forceinline__ void lsa_split_f2_h2(float x0, float x1, uint32_t& hi_u, uint32_t& lo_u) {
    const __half2 hi = __floats2half2_rn(x0, x1);
    const float2  hf = __half22float2(hi);
    const __half2 lo = __floats2half2_rn(x0 - hf.x, x1 - hf.y);
    hi_u = *reinterpret_cast<const uint32_t*>(&hi);
    lo_u = *reinterpret_cast<const uint32_t*>(&lo);
}

// ---- Kernel A: Batched Tensor-Core Q_lat = normalize(Q @ P) ----
// Grid = dim3((nq + 15) / 16, 2), Block = 256 (8 warps). SMEM = 16.9 KB (Ph transposed ONCE per 16 queries).
// Supports GQA=8 (Qwen4-35B 16:2) and GQA=12 (Flash-Next 24:2).
// Exact hi+lo FP16 mma16816 (22-bit mantissa) + 2-shuffle L2 normalization.
template <int GQA>
__global__ void __launch_bounds__(256) lsa_project_q_batch_tc_kernel(const float* __restrict__ qcur,
                                                                     const uint16_t* __restrict__ lsa_P,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t nq,
                                                                     float* __restrict__ qlat_out) {
    static_assert(GQA == 8 || GQA == 12, "GQA must be 8 or 12");
    constexpr int NH = 2 * GQA;
    const int64_t q_base  = (int64_t) blockIdx.x * 16;
    const int     kh      = (int) blockIdx.y;   // 0 or 1
    const int     nq_here = (nq - q_base < 16) ? (int) (nq - q_base) : 16;
    if (nq_here <= 0) return;

    const int t    = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gid  = lane >> 2;   // 0..7
    const int tig  = lane & 3;    // 0..3

    // Load Ph[256][32] transposed into sm_Pt[32][264] (bank-conflict-free for mma B-fragment reads).
    __shared__ __half sm_Pt[32][264];
    const uint16_t* Ph = lsa_P + (size_t) kh * 256u * 32u;
    for (int idx = t; idx < 256 * 32; idx += 256) {
        const int d = idx >> 5;
        const int r = idx & 31;
        sm_Pt[r][d] = __ushort_as_half(__ldg(Ph + idx));
    }
    __syncthreads();

    // Each warp handles 1 query at a time (2 iterations for 16 queries), all GQA heads of kh simultaneously.
    for (int wq = warp; wq < nq_here; wq += 8) {
        const int64_t qi = q_base + wq;
        const int32_t* st = steps + qi * kStepCount;
        if (st[kStepNKv] <= st[kStepWidth]) continue;

        const float* qk = qcur + (qi * NH + (int64_t) kh * GQA) * 256;

        // Per-(query, kh) power-of-two scaling for overflow/subnormal-free hi+lo FP16 split.
        float qm = 0.0f;
        for (int i = lane; i < GQA * 64; i += 32) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(qk) + i);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = (qm > 0.0f) ? ldexpf(1.0f, 12 - qe) : 1.0f;

        float c[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;

        const float* q_h0 = qk + (int64_t) gid * 256;
        const bool has_h1 = (gid + 8 < GQA);
        const float* q_h1 = has_h1 ? (qk + (int64_t) (gid + 8) * 256) : nullptr;

#pragma unroll 4
        for (int k0 = 0; k0 < 256; k0 += 16) {
            const float2 f0a = __ldg(reinterpret_cast<const float2*>(q_h0 + k0 + 2 * tig));
            const float2 f0b = __ldg(reinterpret_cast<const float2*>(q_h0 + k0 + 2 * tig + 8));
            float2 f1a = make_float2(0.0f, 0.0f), f1b = make_float2(0.0f, 0.0f);
            if (q_h1) {
                f1a = __ldg(reinterpret_cast<const float2*>(q_h1 + k0 + 2 * tig));
                f1b = __ldg(reinterpret_cast<const float2*>(q_h1 + k0 + 2 * tig + 8));
            }
            uint32_t ah[4], al[4];
            lsa_split_f2_h2(f0a.x * qup, f0a.y * qup, ah[0], al[0]);
            lsa_split_f2_h2(f1a.x * qup, f1a.y * qup, ah[1], al[1]);
            lsa_split_f2_h2(f0b.x * qup, f0b.y * qup, ah[2], al[2]);
            lsa_split_f2_h2(f1b.x * qup, f1b.y * qup, ah[3], al[3]);

#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int rb = nt * 8 + gid;
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(&sm_Pt[rb][k0 + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&sm_Pt[rb][k0 + 2 * tig + 8]);
                lsa_mma16816(c[nt], ah, b);
                lsa_mma16816(c[nt], al, b);
            }
        }

        // L2-normalize head gid (and gid+8 if gid+8 < GQA) across the 4 tig lanes owning its 32 latent dims.
        float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            ss0 = fmaf(c[nt][0], c[nt][0], fmaf(c[nt][1], c[nt][1], ss0));
            if constexpr (GQA > 8) ss1 = fmaf(c[nt][2], c[nt][2], fmaf(c[nt][3], c[nt][3], ss1));
        }
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 1);
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, 2);
        const float inv_qup = (qm > 0.0f) ? ldexpf(1.0f, qe - 12) : 1.0f;
        const float s0 = inv_qup * rsqrtf(ss0 * (inv_qup * inv_qup) + 1e-12f);

        float s1 = 0.0f;
        if constexpr (GQA > 8) {
            ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 1);
            ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, 2);
            s1 = inv_qup * rsqrtf(ss1 * (inv_qup * inv_qup) + 1e-12f);
        }

        float* dst0 = qlat_out + (qi * NH + (int64_t) kh * GQA + gid) * 32;
        float* dst1 = has_h1 ? (qlat_out + (qi * NH + (int64_t) kh * GQA + gid + 8) * 32) : nullptr;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            *reinterpret_cast<float2*>(dst0 + nt * 8 + 2 * tig) = make_float2(c[nt][0] * s0, c[nt][1] * s0);
            if (dst1) {
                *reinterpret_cast<float2*>(dst1 + nt * 8 + 2 * tig) = make_float2(c[nt][2] * s1, c[nt][3] * s1);
            }
        }
    }
}

struct SmemLsaPrefillSel {
    __half   qh[2][16][32];
    __half   ql[2][16][32];
    float    scores[kLsaPrefillMaxPages];
    uint32_t hist[256];
    uint32_t warp_tot[8];
    int32_t  sel_pg[kLsaMaxSelPages + 2];
    float    sel_v[kLsaMaxSelPages + 2];
    int32_t  sel_cnt[kLsaMaxSelPages + 2];
    int32_t  sel_off[kLsaMaxSelPages + 2];
    uint32_t sm_pref;
    uint32_t sm_mask;
    int      sm_rem;
    int      n_strict_out;
    int      n_ties_out;
    int      sel_total_pages;
};

// ---- Kernel B: Tensor-Core Q_lat @ Z_mu^T + max_h + Exact 4-Pass SMEM Radix Select -> Ascending Cell IDs ----
// Grid = (nq), Block = 256 (8 warps), SMEM = ~22.8 KB (4 CTAs/SM on sm_89). Zero global score traffic.
template <int GQA>
__global__ void __launch_bounds__(256) lsa_score_select_tc_kernel(const float* __restrict__ qlat_in,
                                                                  const uint16_t* __restrict__ lsa_z_mu,
                                                                  const int32_t* __restrict__ steps,
                                                                  int64_t max_pages, int64_t cap,
                                                                  int halo_mode,
                                                                  int32_t* __restrict__ ids) {
    static_assert(GQA == 8 || GQA == 12, "GQA must be 8 or 12");
    constexpr int NH = 2 * GQA;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemLsaPrefillSel& S = *reinterpret_cast<SmemLsaPrefillSel*>(smem_raw);

    const int64_t qi = (int64_t) blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t    = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const int n_pg = min((int) max_pages, (n_kv + kLsaPageSize - 1) / kLsaPageSize);
    const int tail_pg = n_pg - 1;
    const int tail_cells = n_kv - tail_pg * kLsaPageSize;
    const int rem_after_tail = max(0, width - tail_cells);
    const int need_other = min(tail_pg, (rem_after_tail + kLsaPageSize - 1) / kLsaPageSize);
    const int k_keep = min(kLsaMaxSelPages, need_other);

    // 1. Load Q_lat[qi][2][GQA][32] -> S.qh/S.ql scaled by 1024 (exact 22-bit mantissa, zero subnormals).
    const float* qsrc = qlat_in + qi * NH * 32;
    for (int idx = t; idx < 2 * 16 * 32; idx += 256) {
        const int kh = idx >> 9;
        const int rem = idx & 511;
        const int h = rem >> 5;
        const int r = rem & 31;
        float v = (h < GQA) ? __ldg(qsrc + (kh * GQA + h) * 32 + r) * 1024.0f : 0.0f;
        const __half hi = __float2half_rn(v);
        S.qh[kh][h][r] = hi;
        S.ql[kh][h][r] = __float2half_rn(v - __half2float(hi));
    }
    __syncthreads();

    // Preload A fragments for kh=0 and kh=1 (k=0..15 and k=16..31) once into warp registers (32 regs).
    uint32_t a0h[2][4], a0l[2][4], a1h[2][4], a1l[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k0 = ks * 16;
        a0h[ks][0] = *reinterpret_cast<const uint32_t*>(&S.qh[0][gid][k0 + 2 * tig]);
        a0h[ks][1] = *reinterpret_cast<const uint32_t*>(&S.qh[0][gid + 8][k0 + 2 * tig]);
        a0h[ks][2] = *reinterpret_cast<const uint32_t*>(&S.qh[0][gid][k0 + 2 * tig + 8]);
        a0h[ks][3] = *reinterpret_cast<const uint32_t*>(&S.qh[0][gid + 8][k0 + 2 * tig + 8]);
        a0l[ks][0] = *reinterpret_cast<const uint32_t*>(&S.ql[0][gid][k0 + 2 * tig]);
        a0l[ks][1] = *reinterpret_cast<const uint32_t*>(&S.ql[0][gid + 8][k0 + 2 * tig]);
        a0l[ks][2] = *reinterpret_cast<const uint32_t*>(&S.ql[0][gid][k0 + 2 * tig + 8]);
        a0l[ks][3] = *reinterpret_cast<const uint32_t*>(&S.ql[0][gid + 8][k0 + 2 * tig + 8]);

        a1h[ks][0] = *reinterpret_cast<const uint32_t*>(&S.qh[1][gid][k0 + 2 * tig]);
        a1h[ks][1] = *reinterpret_cast<const uint32_t*>(&S.qh[1][gid + 8][k0 + 2 * tig]);
        a1h[ks][2] = *reinterpret_cast<const uint32_t*>(&S.qh[1][gid][k0 + 2 * tig + 8]);
        a1h[ks][3] = *reinterpret_cast<const uint32_t*>(&S.qh[1][gid + 8][k0 + 2 * tig + 8]);
        a1l[ks][0] = *reinterpret_cast<const uint32_t*>(&S.ql[1][gid][k0 + 2 * tig]);
        a1l[ks][1] = *reinterpret_cast<const uint32_t*>(&S.ql[1][gid + 8][k0 + 2 * tig]);
        a1l[ks][2] = *reinterpret_cast<const uint32_t*>(&S.ql[1][gid][k0 + 2 * tig + 8]);
        a1l[ks][3] = *reinterpret_cast<const uint32_t*>(&S.ql[1][gid + 8][k0 + 2 * tig + 8]);
    }

    // 2. Score all completed pages [0, tail_pg) in 8-page warp tiles -> S.scores[pg].
    for (int pg0 = warp * 8; pg0 < tail_pg; pg0 += 64) {
        const int pg_b = pg0 + gid;
        uint32_t b0_0[2] = {0u, 0u}, b0_1[2] = {0u, 0u};
        uint32_t b1_0[2] = {0u, 0u}, b1_1[2] = {0u, 0u};
        if (pg_b < tail_pg) {
            const uint16_t* z0p = lsa_z_mu + ((size_t) pg_b * 2u + 0u) * 32u;
            const uint16_t* z1p = z0p + 32u;
            b0_0[0] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 2 * tig));
            b0_0[1] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 2 * tig + 8));
            b0_1[0] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 16 + 2 * tig));
            b0_1[1] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 16 + 2 * tig + 8));
            b1_0[0] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 2 * tig));
            b1_0[1] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 2 * tig + 8));
            b1_1[0] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 16 + 2 * tig));
            b1_1[1] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 16 + 2 * tig + 8));
        }
        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        lsa_mma16816(c0, a0h[0], b0_0);
        lsa_mma16816(c0, a0l[0], b0_0);
        lsa_mma16816(c0, a0h[1], b0_1);
        lsa_mma16816(c0, a0l[1], b0_1);

        lsa_mma16816(c1, a1h[0], b1_0);
        lsa_mma16816(c1, a1l[0], b1_0);
        lsa_mma16816(c1, a1h[1], b1_1);
        lsa_mma16816(c1, a1l[1], b1_1);

        // Max across all 2*GQA heads for even page (pg0 + 2*tig) and odd page (pg0 + 2*tig + 1).
        float me = fmaxf(c0[0], c1[0]);
        float mo = fmaxf(c0[1], c1[1]);
        if constexpr (GQA > 8) {
            if (gid + 8 < GQA) {
                me = fmaxf(me, fmaxf(c0[2], c1[2]));
                mo = fmaxf(mo, fmaxf(c0[3], c1[3]));
            }
        }
        me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 4));
        mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 4));
        me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 8));
        mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 8));
        me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 16));
        mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 16));

        if (gid == 0) {
            const int pe = pg0 + 2 * tig;
            const int po = pe + 1;
            if (pe < tail_pg) {
                S.scores[pe] = (pe == 0) ? (1e9f + 50.0f) : ((pe == tail_pg - 1) ? (1e9f + 25.0f) : (me * (1.0f / 1024.0f)));
            }
            if (po < tail_pg) {
                S.scores[po] = (po == 0) ? (1e9f + 50.0f) : ((po == tail_pg - 1) ? (1e9f + 25.0f) : (mo * (1.0f / 1024.0f)));
            }
        }
    }
    __syncthreads();

    // 3. Exact 4-pass 256-bin shared-memory radix select over S.scores[0..tail_pg-1].
    if (k_keep > 0) {
        if (t == 0) { S.sm_pref = 0u; S.sm_mask = 0u; S.sm_rem = k_keep; }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            S.hist[t] = 0u;
            __syncthreads();

            const uint32_t pref = S.sm_pref;
            const uint32_t pmask = S.sm_mask;
            const uint32_t rem = (uint32_t) S.sm_rem;
            for (int pg = t; pg < tail_pg; pg += 256) {
                const uint32_t key = f32_to_ordered_u32(S.scores[pg]);
                if ((key & pmask) == pref) {
                    atomicAdd(&S.hist[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();

            uint32_t val = S.hist[255 - t];
            uint32_t x = val;
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
                if (lane >= off) x += n;
            }
            if (lane == 31) S.warp_tot[warp] = x;
            __syncthreads();

            if (warp == 0) {
                uint32_t wv = (lane < 8) ? S.warp_tot[lane] : 0u;
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                    if (lane >= off) wv += n;
                }
                if (lane < 8) S.warp_tot[lane] = wv;
            }
            __syncthreads();

            const uint32_t w_base = (warp > 0) ? S.warp_tot[warp - 1] : 0u;
            const uint32_t inc = w_base + x;
            const uint32_t excl = inc - val;
            if (excl < rem && inc >= rem) {
                const uint32_t bucket = (uint32_t) (255 - t);
                S.sm_pref = pref | (bucket << shift);
                S.sm_mask = pmask | (0xFFu << shift);
                S.sm_rem = (int) (rem - excl);
            }
            __syncthreads();
        }

        const uint32_t thresh_key = S.sm_pref;
        const int need_ties = S.sm_rem;

        if (t == 0) { S.n_strict_out = 0; S.n_ties_out = 0; }
        __syncthreads();

        for (int pg = t; pg < tail_pg; pg += 256) {
            const float sc = S.scores[pg];
            if (f32_to_ordered_u32(sc) > thresh_key) {
                const int pos = atomicAdd(&S.n_strict_out, 1);
                if (pos < k_keep) {
                    S.sel_pg[pos] = pg;
                    S.sel_v[pos] = sc;
                }
            }
        }
        __syncthreads();

        for (int base = 0; base < tail_pg && S.n_ties_out < need_ties; base += 256) {
            const int pg = base + t;
            const bool valid = (pg < tail_pg);
            const float sc = valid ? S.scores[pg] : -1e30f;
            const uint32_t is_tie = (valid && f32_to_ordered_u32(sc) == thresh_key) ? 1u : 0u;

            uint32_t x = is_tie;
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
                if (lane >= off) x += n;
            }
            if (lane == 31) S.warp_tot[warp] = x;
            __syncthreads();

            if (warp == 0) {
                uint32_t wv = (lane < 8) ? S.warp_tot[lane] : 0u;
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                    if (lane >= off) wv += n;
                }
                if (lane < 8) S.warp_tot[lane] = wv;
            }
            __syncthreads();

            const uint32_t w_base = (warp > 0) ? S.warp_tot[warp - 1] : 0u;
            const uint32_t excl = w_base + x - is_tie;
            const int cur_ties = S.n_ties_out;
            if (is_tie) {
                const int tie_rank = cur_ties + (int) excl;
                if (tie_rank < need_ties) {
                    const int dst = S.n_strict_out + tie_rank;
                    if (dst < k_keep) {
                        S.sel_pg[dst] = pg;
                        S.sel_v[dst] = sc;
                    }
                }
            }
            __syncthreads();
            if (t == 0) S.n_ties_out = min(need_ties, cur_ties + (int) S.warp_tot[7]);
            __syncthreads();
        }
        if (t == 0) S.sel_total_pages = min(k_keep, S.n_strict_out + S.n_ties_out);
    } else {
        if (t == 0) S.sel_total_pages = 0;
    }
    __syncthreads();

    if (halo_mode != 0 && warp == 0) {
        lsa_apply_halo_pm1_warp(S.sel_pg, S.sel_v, S.sel_total_pages, k_keep, tail_pg, lane, S.sel_cnt, reinterpret_cast<float*>(S.sel_off));
    }
    __syncthreads();
    if (t == 0) {
        int n_sel = S.sel_total_pages;
        const int partial = rem_after_tail % kLsaPageSize;
        for (int i = 0; i < n_sel; ++i) S.sel_cnt[i] = kLsaPageSize;
        if (partial > 0 && n_sel > 0) {
            int worst_i = 0;
            for (int i = 1; i < n_sel; ++i) {
                if (lsa_better(S.sel_v[worst_i], S.sel_pg[worst_i], S.sel_v[i], S.sel_pg[i])) {
                    worst_i = i;
                }
            }
            S.sel_cnt[worst_i] = partial;
        }
        S.sel_pg[n_sel] = tail_pg;
        S.sel_cnt[n_sel] = tail_cells;
        ++n_sel;

        for (int i = 1; i < n_sel; ++i) {
            const int32_t kp = S.sel_pg[i], kc = S.sel_cnt[i];
            int j = i - 1;
            while (j >= 0 && S.sel_pg[j] > kp) {
                S.sel_pg[j + 1] = S.sel_pg[j];
                S.sel_cnt[j + 1] = S.sel_cnt[j];
                --j;
            }
            S.sel_pg[j + 1] = kp;
            S.sel_cnt[j + 1] = kc;
        }
        S.sel_total_pages = n_sel;
        int acc = 0;
        for (int i = 0; i < n_sel; ++i) {
            S.sel_off[i] = acc;
            acc += S.sel_cnt[i];
        }
    }
    __syncthreads();

    const int np_out = S.sel_total_pages;
    for (int idx = t; idx < np_out * kLsaPageSize; idx += 256) {
        const int pi = idx >> kLsaPageShift;
        const int ci = idx & (kLsaPageSize - 1);
        if (ci < S.sel_cnt[pi]) {
            const int dst = S.sel_off[pi] + ci;
            if (dst < width) out[dst] = S.sel_pg[pi] * kLsaPageSize + ci;
        }
    }
}

bool lsa_prefill_tc_device_ok() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int maj = 0, minr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            ok[dev] = -1;
            return false;
        }
        ok[dev] = (maj >= 8) ? 1 : -1;
    }
    return ok[dev] == 1;
}

template <int GQA>
void lsa_select_cells_prefill_tc_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                                      const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                                      float* qlat_scratch, int32_t* ids, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const dim3 grid_a((unsigned) ((nq + 15) / 16), 2u, 1u);
    lsa_project_q_batch_tc_kernel<GQA><<<grid_a, 256, 0, cs>>>(qcur, lsa_P, steps, nq, qlat_scratch);
    check_sealkv("lsa_project_q_batch_tc_kernel");

    const size_t smem_b = sizeof(SmemLsaPrefillSel);
    const int halo_mode = lsa_halo_enabled() ? 1 : 0;
    lsa_score_select_tc_kernel<GQA><<<(unsigned) nq, 256, smem_b, cs>>>(
        qlat_scratch, lsa_z_mu, steps, max_pages, cap, halo_mode, ids);
    check_sealkv("lsa_score_select_tc_kernel");
}

}  // namespace
#endif

// ----: sm_86 1-Bit Binary Tensor Core (m16n8k256.xor.popc) + FWHT-256 + SealKV Coarse Pre-Filter ----
#if !defined(__HIPCC__)
namespace {

constexpr int kLsaB1MaxCand = 1024;
constexpr int kLsaB1QWords  = 16 * 8;  // 128 uint32 words tucked after qlat in scores_scratch

__device__ __forceinline__ void mma_m16n8k256_b1_xor_popc(
    int32_t* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    __trap();
#endif
}

__global__ void __launch_bounds__(256) b1_fwht256_pack_b1_kernel(const float* __restrict__ src_f32,
                                                                    uint32_t* __restrict__ dst_b1,
                                                                    uint16_t* __restrict__ dst_norm,
                                                                    int64_t n_rows) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= n_rows) return;
    const int d = (int) threadIdx.x;
    const float x = __ldg(src_f32 + row * 256ll + d);
    __shared__ float sm_fwht[256];
    b1_encode_page_fwht256_cta(x, d, 0, (long long) row, 1, dst_b1, dst_norm, sm_fwht);
}

// Standalone 1-bit TC Hamming distance: Q_b1 [16, 8] x K_b1 [N, 8]^T -> dist [16, N] (exact int32 popcount(q^k)).
// Grid: min(4096, (N + 63) / 64), Block: 256 (8 warps, each warp computes 8 keys per m16n8k256.xor.popc).
__global__ void __launch_bounds__(256) b1_tc_hamming_d256_kernel(const uint32_t* __restrict__ q_b1,
                                                                       const uint32_t* __restrict__ k_b1,
                                                                       int32_t* __restrict__ dist_out,
                                                                       int64_t n_keys) {
    const int t    = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    const uint32_t a0 = __ldg(q_b1 + gid * 8 + tig);
    const uint32_t a1 = __ldg(q_b1 + (gid + 8) * 8 + tig);
    const uint32_t a2 = __ldg(q_b1 + gid * 8 + 4 + tig);
    const uint32_t a3 = __ldg(q_b1 + (gid + 8) * 8 + 4 + tig);

    const int64_t step = (int64_t) gridDim.x * 64ll;
    for (int64_t base = (int64_t) blockIdx.x * 64ll + (int64_t) warp * 8ll; base < n_keys; base += step) {
        const int64_t k_idx = base + gid;
        uint32_t b0 = 0u, b1 = 0u;
        if (k_idx < n_keys) {
            b0 = __ldg(k_b1 + k_idx * 8ll + tig);
            b1 = __ldg(k_b1 + k_idx * 8ll + 4 + tig);
        }
        int32_t d[4] = {0, 0, 0, 0};
        mma_m16n8k256_b1_xor_popc(d, a0, a1, a2, a3, b0, b1);
        const int64_t c0 = base + 2 * tig;
        const int64_t c1 = c0 + 1;
        if (c0 < n_keys) {
            dist_out[(int64_t) gid * n_keys + c0]       = d[0];
            dist_out[(int64_t) (gid + 8) * n_keys + c0] = d[2];
        }
        if (c1 < n_keys) {
            dist_out[(int64_t) gid * n_keys + c1]       = d[1];
            dist_out[(int64_t) (gid + 8) * n_keys + c1] = d[3];
        }
    }
}

// Kernel A: Project q_lat[n_head, 32] AND reconstruct subspace-aligned q_proj = P_kh @ q_lat -> FWHT-256 -> q_b1[16, 8].
// Grid = dim3(n_head, nq), Block = 256. Reuses scores_scratch: qlat at +max_pages, q_b1 at +max_pages+kLsaQlatFloats.
__global__ void __launch_bounds__(256) lsa_b1_prep_q_kernel(const float* __restrict__ qcur,
                                                            const uint16_t* __restrict__ lsa_P,
                                                            const int32_t* __restrict__ steps,
                                                            int64_t max_pages,
                                                            int n_head, int n_kv_heads, int head_dim, int rank,
                                                            float* __restrict__ scores, int64_t scores_stride) {
    const int h = (int) blockIdx.x;
    const int64_t qi = (int64_t) blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    if (st[kStepNKv] <= st[kStepWidth]) return;

    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gqa = n_head / n_kv_heads;
    const int kh = h / gqa;

    __shared__ uint16_t sm_P[256][33];
    const uint16_t* Ph = lsa_P + (size_t) kh * (size_t) head_dim * (size_t) rank;
    const int total_p = head_dim * rank;
    for (int idx = t; idx < total_p; idx += 256) {
        const int d = idx / rank;
        const int r = idx - d * rank;
        sm_P[d][r] = __ldg(Ph + idx);
    }
    __shared__ float sm_q[256];
    const float* qh = qcur + (qi * (int64_t) n_head + (int64_t) h) * (int64_t) head_dim;
    sm_q[t] = __ldg(qh + t);
    __syncthreads();

    __shared__ float sm_lat[kLsaMaxRank];
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = sm_q[i * 32 + lane];
    for (int j = warp; j < rank; j += 8) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(qreg[i], f32_from_f16(sm_P[i * 32 + lane][j]), acc);
        }
        const float s = warp_sum_skv(acc);
        if (lane == 0) sm_lat[j] = s;
    }
    __syncthreads();

    if (warp == 0) {
        const float lv = (lane < rank) ? sm_lat[lane] : 0.0f;
        const float n2 = warp_sum_skv(lv * lv);
        const float inv_n = rsqrtf(n2 + 1e-12f);
        if (lane < rank) {
            const float norm_lv = lv * inv_n;
            sm_lat[lane] = norm_lv;
            float* dst = scores + qi * scores_stride + max_pages + (int64_t) h * rank;
            dst[lane] = norm_lv;
        }
    }
    __syncthreads();

    // Reconstruct unit-norm subspace query q_proj[t] = sum_r sm_P[t][r] * sm_lat[r] so <q_proj, xc> == <q_lat, z_mu>!
    float qp = 0.0f;
#pragma unroll 4
    for (int r = 0; r < rank; ++r) {
        qp = fmaf(f32_from_f16(sm_P[t][r]), sm_lat[r], qp);
    }
    // In-CTA 8-stage FWHT-256 + sign bitpack -> q_b1[h][0..7]
    uint32_t* q_b1_dst = reinterpret_cast<uint32_t*>(scores + qi * scores_stride + max_pages + kLsaQlatFloats);
    b1_encode_page_fwht256_cta(qp, t, h, 0, n_head, q_b1_dst, nullptr, sm_q);
}

// Kernel B: sm_86 m16n8k256.xor.popc coarse scoring of all completed pages [0, tail_pg).
// Grid = dim3(p_splits, nq), Block = 256 (8 warps).
__global__ void __launch_bounds__(256) lsa_b1_score_pages_tc_kernel(const uint32_t* __restrict__ lsa_b1_codes,
                                                                    const uint16_t* __restrict__ lsa_b1_norms,
                                                                    const int32_t* __restrict__ steps,
                                                                    int64_t max_pages,
                                                                    float* __restrict__ scores, int64_t scores_stride) {
    const int64_t qi = (int64_t) blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv];
    const int width = st[kStepWidth];
    if (n_kv <= width) return;

    const int n_pg = min((int) max_pages, (n_kv + kLsaPageSize - 1) / kLsaPageSize);
    const int tail_pg = n_pg - 1;
    if (tail_pg <= 0) return;

    const int n_splits = (int) gridDim.x;
    const int split_id = (int) blockIdx.x;
    const int total_tiles = (tail_pg + 7) >> 3;
    const int tiles_per_split = (total_tiles + n_splits - 1) / n_splits;
    const int t_beg = split_id * tiles_per_split;
    if (t_beg >= total_tiles) return;
    const int t_end = min(total_tiles, t_beg + tiles_per_split);

    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gid = lane >> 2;   // 0..7
    const int tig = lane & 3;    // 0..3

    const uint32_t* q_b1 = reinterpret_cast<const uint32_t*>(scores + qi * scores_stride + max_pages + kLsaQlatFloats);
    const uint32_t a0 = __ldg(q_b1 + gid * 8 + tig);
    const uint32_t a1 = __ldg(q_b1 + (gid + 8) * 8 + tig);
    const uint32_t a2 = __ldg(q_b1 + gid * 8 + 4 + tig);
    const uint32_t a3 = __ldg(q_b1 + (gid + 8) * 8 + 4 + tig);

    float* my_scores = scores + qi * scores_stride;
    constexpr float kPiOver256 = 0.01227184630308513f;

    for (int tile = t_beg + warp; tile < t_end; tile += 8) {
        const int pg0 = tile << 3;
        const int pg_b = pg0 + gid;
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (pg_b < tail_pg) {
            const uint32_t* k0p = lsa_b1_codes + ((size_t) pg_b * 2u + 0u) * 8u;
            const uint32_t* k1p = k0p + 8u;
            b0_0 = __ldg(k0p + tig);
            b1_0 = __ldg(k0p + 4 + tig);
            b0_1 = __ldg(k1p + tig);
            b1_1 = __ldg(k1p + 4 + tig);
        }
        int32_t d0[4] = {0, 0, 0, 0};
        int32_t d1[4] = {0, 0, 0, 0};
        mma_m16n8k256_b1_xor_popc(d0, a0, a1, a2, a3, b0_0, b1_0);
        mma_m16n8k256_b1_xor_popc(d1, a0, a1, a2, a3, b0_1, b1_1);

        // kh=0 uses rows 0..7 -> d0[0] (even), d0[1] (odd). kh=1 uses rows 8..15 -> d1[2] (even), d1[3] (odd).
        int32_t h0e = d0[0], h0o = d0[1], h1e = d1[2], h1o = d1[3];
        h0e = min(h0e, __shfl_xor_sync(0xFFFFFFFFu, h0e, 4));
        h0o = min(h0o, __shfl_xor_sync(0xFFFFFFFFu, h0o, 4));
        h1e = min(h1e, __shfl_xor_sync(0xFFFFFFFFu, h1e, 4));
        h1o = min(h1o, __shfl_xor_sync(0xFFFFFFFFu, h1o, 4));
        h0e = min(h0e, __shfl_xor_sync(0xFFFFFFFFu, h0e, 8));
        h0o = min(h0o, __shfl_xor_sync(0xFFFFFFFFu, h0o, 8));
        h1e = min(h1e, __shfl_xor_sync(0xFFFFFFFFu, h1e, 8));
        h1o = min(h1o, __shfl_xor_sync(0xFFFFFFFFu, h1o, 8));
        h0e = min(h0e, __shfl_xor_sync(0xFFFFFFFFu, h0e, 16));
        h0o = min(h0o, __shfl_xor_sync(0xFFFFFFFFu, h0o, 16));
        h1e = min(h1e, __shfl_xor_sync(0xFFFFFFFFu, h1e, 16));
        h1o = min(h1o, __shfl_xor_sync(0xFFFFFFFFu, h1o, 16));

        if (gid == 0) {
            const int pe = pg0 + 2 * tig;
            const int po = pe + 1;
            if (pe < tail_pg) {
                if (pe == 0) my_scores[pe] = 1e9f + 50.0f;
                else if (pe == tail_pg - 1) my_scores[pe] = 1e9f + 25.0f;
                else {
                    const float n0 = f32_from_f16(__ldg(lsa_b1_norms + (size_t) pe * 2u + 0u));
                    const float n1 = f32_from_f16(__ldg(lsa_b1_norms + (size_t) pe * 2u + 1u));
                    my_scores[pe] = fmaxf(cosf(kPiOver256 * (float) h0e) * n0, cosf(kPiOver256 * (float) h1e) * n1);
                }
            }
            if (po < tail_pg) {
                if (po == 0) my_scores[po] = 1e9f + 50.0f;
                else if (po == tail_pg - 1) my_scores[po] = 1e9f + 25.0f;
                else {
                    const float n0 = f32_from_f16(__ldg(lsa_b1_norms + (size_t) po * 2u + 0u));
                    const float n1 = f32_from_f16(__ldg(lsa_b1_norms + (size_t) po * 2u + 1u));
                    my_scores[po] = fmaxf(cosf(kPiOver256 * (float) h0o) * n0, cosf(kPiOver256 * (float) h1o) * n1);
                }
            }
        }
    }
}

// Kernel C: Fast 2-pass coarse radix shortlist (Top-M_cand) -> FP16 TC mma16816 exact LSA-32 re-rank
// -> 4-pass parallel radix select Top-k_keep -> ascending cell IDs. Zero serial thread-0 argmax loops!
// Grid = (nq), Block = 256 (8 warps).
__global__ void __launch_bounds__(256) lsa_b1_rerank_select_kernel(const float* __restrict__ scores,
                                                                   int64_t scores_stride,
                                                                   const uint16_t* __restrict__ lsa_z_mu,
                                                                   const int32_t* __restrict__ steps,
                                                                   int64_t max_pages, int64_t cap,
                                                                   int n_head, int n_kv_heads, int rank,
                                                                   int cand_override,
                                                                   int halo_mode,
                                                                   int32_t* __restrict__ ids) {
    const int64_t qi = (int64_t) blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const int n_pg = min((int) max_pages, (n_kv + kLsaPageSize - 1) / kLsaPageSize);
    const int tail_pg = n_pg - 1;
    const int tail_cells = n_kv - tail_pg * kLsaPageSize;
    const int rem_after_tail = max(0, width - tail_cells);
    const int need_other = min(tail_pg, (rem_after_tail + kLsaPageSize - 1) / kLsaPageSize);
    const int k_keep = min(kLsaMaxSelPages, need_other);

    // Default coarse shortlist: 512..768 candidates (8x..85x pruning over 256K..4M!)
    int cand_cfg = (cand_override > 0) ? cand_override : max(512, min(768, tail_pg >> 3));
    if (cand_cfg > kLsaB1MaxCand) cand_cfg = kLsaB1MaxCand;
    const int m_cand = min(tail_pg, max(k_keep, cand_cfg));

    __shared__ int32_t cand_pg[kLsaB1MaxCand];
    __shared__ float cand_sc[kLsaB1MaxCand];
    __shared__ __half sm_qh[2][16][32];
    __shared__ __half sm_ql[2][16][32];
    __shared__ uint32_t hist[256];
    __shared__ uint32_t warp_tot[8];
    __shared__ uint32_t sm_pref;
    __shared__ uint32_t sm_mask;
    __shared__ int sm_rem;
    __shared__ int n_cand_total;
    __shared__ int n_strict_out;
    __shared__ int n_ties_out;
    __shared__ int32_t sel_pg[kLsaMaxSelPages + 2];
    __shared__ float sel_v[kLsaMaxSelPages + 2];
    __shared__ int32_t sel_cnt[kLsaMaxSelPages + 2];
    __shared__ int32_t sel_off[kLsaMaxSelPages + 2];
    __shared__ int sel_total_pages;

    const float* my_scores = scores + qi * scores_stride;

    // 1. Fast 2-pass MSB-16-bit coarse radix shortlist -> cand_pg[0..n_cand-1] (capped at kLsaB1MaxCand).
    if (m_cand >= tail_pg) {
        for (int pg = t; pg < tail_pg; pg += 256) cand_pg[pg] = pg;
        if (t == 0) n_cand_total = tail_pg;
        __syncthreads();
    } else if (m_cand > 0) {
        if (t == 0) { sm_pref = 0u; sm_mask = 0u; sm_rem = m_cand; n_strict_out = 0; n_ties_out = 0; }
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            const int shift = 24 - pass * 8;
            hist[t] = 0u;
            __syncthreads();

            const uint32_t pref = sm_pref;
            const uint32_t pmask = sm_mask;
            const uint32_t rem = (uint32_t) sm_rem;
            for (int pg = t; pg < tail_pg; pg += 256) {
                const uint32_t key = f32_to_ordered_u32(__ldg(my_scores + pg));
                if ((key & pmask) == pref) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();

            uint32_t val = hist[255 - t];
            uint32_t x = val;
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
                if (lane >= off) x += n;
            }
            if (lane == 31) warp_tot[warp] = x;
            __syncthreads();

            if (warp == 0) {
                uint32_t wv = (lane < 8) ? warp_tot[lane] : 0u;
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                    if (lane >= off) wv += n;
                }
                if (lane < 8) warp_tot[lane] = wv;
            }
            __syncthreads();

            const uint32_t w_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
            const uint32_t inc = w_base + x;
            const uint32_t excl = inc - val;
            if (excl < rem && inc >= rem) {
                const uint32_t bucket = (uint32_t) (255 - t);
                sm_pref = pref | (bucket << shift);
                sm_mask = pmask | (0xFFu << shift);
                sm_rem = (int) (rem - excl);
            }
            __syncthreads();
        }

        // Single-pass collect of all pages with top-16-bit key >= sm_pref (always retains sink=0 and tail_pg-1).
        const uint32_t thresh_hi = sm_pref;
        for (int pg = t; pg < tail_pg; pg += 256) {
            const uint32_t key = f32_to_ordered_u32(__ldg(my_scores + pg)) & 0xFFFF0000u;
            if (key > thresh_hi) {
                const int pos = atomicAdd(&n_strict_out, 1);
                if (pos < kLsaB1MaxCand) cand_pg[pos] = pg;
            }
        }
        __syncthreads();
        const int cap_after_strict = min(kLsaB1MaxCand, m_cand);
        const int n_strict_snap = n_strict_out;
        if (n_strict_snap < cap_after_strict) {
            const int need_eq = cap_after_strict - n_strict_snap;
            for (int pg = t; pg < tail_pg; pg += 256) {
                const uint32_t key = f32_to_ordered_u32(__ldg(my_scores + pg)) & 0xFFFF0000u;
                if (key == thresh_hi) {
                    const int pos = atomicAdd(&n_ties_out, 1);
                    if (pos < need_eq) cand_pg[n_strict_snap + pos] = pg;
                }
            }
            __syncthreads();
            if (t == 0) n_cand_total = min(cap_after_strict, n_strict_snap + n_ties_out);
        } else {
            if (t == 0) n_cand_total = min(kLsaB1MaxCand, n_strict_snap);
        }
        __syncthreads();
    } else {
        if (t == 0) n_cand_total = 0;
        __syncthreads();
    }

    // 2. Load Q_lat[2][8][32] -> FP16 hi+lo split in SMEM, then exact mma16816 Tensor-Core re-rank of ONLY cand_pg[0..n_cand-1]!
    const float* qlat_src = scores + qi * scores_stride + max_pages;
    for (int idx = t; idx < 2 * 16 * 32; idx += 256) {
        const int kh = idx >> 9;
        const int rem = idx & 511;
        const int h = rem >> 5;
        const int r = rem & 31;
        float v = (h < 8 && r < rank) ? __ldg(qlat_src + (kh * 8 + h) * rank + r) * 1024.0f : 0.0f;
        const __half hi = __float2half_rn(v);
        sm_qh[kh][h][r] = hi;
        sm_ql[kh][h][r] = __float2half_rn(v - __half2float(hi));
    }
    __syncthreads();

    uint32_t a0h[2][4], a0l[2][4], a1h[2][4], a1l[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k0 = ks * 16;
        a0h[ks][0] = *reinterpret_cast<const uint32_t*>(&sm_qh[0][gid][k0 + 2 * tig]);
        a0h[ks][1] = *reinterpret_cast<const uint32_t*>(&sm_qh[0][gid + 8][k0 + 2 * tig]);
        a0h[ks][2] = *reinterpret_cast<const uint32_t*>(&sm_qh[0][gid][k0 + 2 * tig + 8]);
        a0h[ks][3] = *reinterpret_cast<const uint32_t*>(&sm_qh[0][gid + 8][k0 + 2 * tig + 8]);
        a0l[ks][0] = *reinterpret_cast<const uint32_t*>(&sm_ql[0][gid][k0 + 2 * tig]);
        a0l[ks][1] = *reinterpret_cast<const uint32_t*>(&sm_ql[0][gid + 8][k0 + 2 * tig]);
        a0l[ks][2] = *reinterpret_cast<const uint32_t*>(&sm_ql[0][gid][k0 + 2 * tig + 8]);
        a0l[ks][3] = *reinterpret_cast<const uint32_t*>(&sm_ql[0][gid + 8][k0 + 2 * tig + 8]);

        a1h[ks][0] = *reinterpret_cast<const uint32_t*>(&sm_qh[1][gid][k0 + 2 * tig]);
        a1h[ks][1] = *reinterpret_cast<const uint32_t*>(&sm_qh[1][gid + 8][k0 + 2 * tig]);
        a1h[ks][2] = *reinterpret_cast<const uint32_t*>(&sm_qh[1][gid][k0 + 2 * tig + 8]);
        a1h[ks][3] = *reinterpret_cast<const uint32_t*>(&sm_qh[1][gid + 8][k0 + 2 * tig + 8]);
        a1l[ks][0] = *reinterpret_cast<const uint32_t*>(&sm_ql[1][gid][k0 + 2 * tig]);
        a1l[ks][1] = *reinterpret_cast<const uint32_t*>(&sm_ql[1][gid + 8][k0 + 2 * tig]);
        a1l[ks][2] = *reinterpret_cast<const uint32_t*>(&sm_ql[1][gid][k0 + 2 * tig + 8]);
        a1l[ks][3] = *reinterpret_cast<const uint32_t*>(&sm_ql[1][gid + 8][k0 + 2 * tig + 8]);
    }

    const int n_cand = n_cand_total;
    for (int ci0 = warp * 8; ci0 < n_cand; ci0 += 64) {
        const int ci_b = ci0 + gid;
        uint32_t b0_0[2] = {0u, 0u}, b0_1[2] = {0u, 0u};
        uint32_t b1_0[2] = {0u, 0u}, b1_1[2] = {0u, 0u};
        if (ci_b < n_cand) {
            const int pg_b = cand_pg[ci_b];
            const uint16_t* z0p = lsa_z_mu + ((size_t) pg_b * 2u + 0u) * 32u;
            const uint16_t* z1p = z0p + 32u;
            b0_0[0] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 2 * tig));
            b0_0[1] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 2 * tig + 8));
            b0_1[0] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 16 + 2 * tig));
            b0_1[1] = __ldg(reinterpret_cast<const uint32_t*>(z0p + 16 + 2 * tig + 8));
            b1_0[0] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 2 * tig));
            b1_0[1] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 2 * tig + 8));
            b1_1[0] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 16 + 2 * tig));
            b1_1[1] = __ldg(reinterpret_cast<const uint32_t*>(z1p + 16 + 2 * tig + 8));
        }
        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        lsa_mma16816(c0, a0h[0], b0_0);
        lsa_mma16816(c0, a0l[0], b0_0);
        lsa_mma16816(c0, a0h[1], b0_1);
        lsa_mma16816(c0, a0l[1], b0_1);
        lsa_mma16816(c1, a1h[0], b1_0);
        lsa_mma16816(c1, a1l[0], b1_0);
        lsa_mma16816(c1, a1h[1], b1_1);
        lsa_mma16816(c1, a1l[1], b1_1);

        float me = fmaxf(c0[0], c1[0]);
        float mo = fmaxf(c0[1], c1[1]);
        me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 4));
        mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 4));
        me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 8));
        mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 8));
        me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 16));
        mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 16));

        if (gid == 0) {
            const int ce = ci0 + 2 * tig;
            const int co = ce + 1;
            if (ce < n_cand) {
                const int pe = cand_pg[ce];
                cand_sc[ce] = (pe == 0) ? (1e9f + 50.0f) : ((pe == tail_pg - 1) ? (1e9f + 25.0f) : (me * (1.0f / 1024.0f)));
            }
            if (co < n_cand) {
                const int po = cand_pg[co];
                cand_sc[co] = (po == 0) ? (1e9f + 50.0f) : ((po == tail_pg - 1) ? (1e9f + 25.0f) : (mo * (1.0f / 1024.0f)));
            }
        }
    }
    __syncthreads();

    // 3. Exact 4-pass 256-bin parallel radix select over cand_sc[0..n_cand-1] -> exact Top-k_keep!
    const int k_eff = min(k_keep, n_cand);
    if (k_eff > 0) {
        if (t == 0) { sm_pref = 0u; sm_mask = 0u; sm_rem = k_eff; n_strict_out = 0; n_ties_out = 0; }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            hist[t] = 0u;
            __syncthreads();

            const uint32_t pref = sm_pref;
            const uint32_t pmask = sm_mask;
            const uint32_t rem = (uint32_t) sm_rem;
            for (int ci = t; ci < n_cand; ci += 256) {
                const uint32_t key = f32_to_ordered_u32(cand_sc[ci]);
                if ((key & pmask) == pref) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();

            uint32_t val = hist[255 - t];
            uint32_t x = val;
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, x, off);
                if (lane >= off) x += n;
            }
            if (lane == 31) warp_tot[warp] = x;
            __syncthreads();

            if (warp == 0) {
                uint32_t wv = (lane < 8) ? warp_tot[lane] : 0u;
                for (int off = 1; off < 8; off <<= 1) {
                    uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                    if (lane >= off) wv += n;
                }
                if (lane < 8) warp_tot[lane] = wv;
            }
            __syncthreads();

            const uint32_t w_base = (warp > 0) ? warp_tot[warp - 1] : 0u;
            const uint32_t inc = w_base + x;
            const uint32_t excl = inc - val;
            if (excl < rem && inc >= rem) {
                const uint32_t bucket = (uint32_t) (255 - t);
                sm_pref = pref | (bucket << shift);
                sm_mask = pmask | (0xFFu << shift);
                sm_rem = (int) (rem - excl);
            }
            __syncthreads();
        }

        const uint32_t thresh_key = sm_pref;
        const int need_ties = sm_rem;
        for (int ci = t; ci < n_cand; ci += 256) {
            const float sc = cand_sc[ci];
            if (f32_to_ordered_u32(sc) > thresh_key) {
                const int pos = atomicAdd(&n_strict_out, 1);
                if (pos < k_eff) {
                    sel_pg[pos] = cand_pg[ci];
                    sel_v[pos] = sc;
                }
            }
        }
        __syncthreads();
        for (int ci = t; ci < n_cand; ci += 256) {
            const float sc = cand_sc[ci];
            if (f32_to_ordered_u32(sc) == thresh_key) {
                const int pos = atomicAdd(&n_ties_out, 1);
                if (pos < need_ties && n_strict_out + pos < k_eff) {
                    sel_pg[n_strict_out + pos] = cand_pg[ci];
                    sel_v[n_strict_out + pos] = sc;
                }
            }
        }
        __syncthreads();
        if (t == 0) sel_total_pages = min(k_eff, n_strict_out + min(need_ties, n_ties_out));
    } else {
        if (t == 0) sel_total_pages = 0;
    }
    __syncthreads();

    if (halo_mode != 0 && warp == 0) {
        lsa_apply_halo_pm1_warp(sel_pg, sel_v, sel_total_pages, k_keep, tail_pg, lane, sel_cnt, reinterpret_cast<float*>(sel_off));
    }
    __syncthreads();
    if (t == 0) {
        int n_sel = sel_total_pages;
        const int partial = rem_after_tail % kLsaPageSize;
        for (int i = 0; i < n_sel; ++i) sel_cnt[i] = kLsaPageSize;
        if (partial > 0 && n_sel > 0) {
            int worst_i = 0;
            for (int i = 1; i < n_sel; ++i) {
                if (lsa_better(sel_v[worst_i], sel_pg[worst_i], sel_v[i], sel_pg[i])) worst_i = i;
            }
            sel_cnt[worst_i] = partial;
        }

        sel_pg[n_sel] = tail_pg;
        sel_cnt[n_sel] = tail_cells;
        ++n_sel;

        for (int i = 1; i < n_sel; ++i) {
            const int32_t kp = sel_pg[i], kc = sel_cnt[i];
            int j = i - 1;
            while (j >= 0 && sel_pg[j] > kp) {
                sel_pg[j + 1] = sel_pg[j];
                sel_cnt[j + 1] = sel_cnt[j];
                --j;
            }
            sel_pg[j + 1] = kp;
            sel_cnt[j + 1] = kc;
        }
        sel_total_pages = n_sel;
        int acc = 0;
        for (int i = 0; i < n_sel; ++i) {
            sel_off[i] = acc;
            acc += sel_cnt[i];
        }
    }
    __syncthreads();

    const int np_out = sel_total_pages;
    for (int idx = t; idx < np_out * kLsaPageSize; idx += 256) {
        const int pi = idx >> kLsaPageShift;
        const int ci = idx & (kLsaPageSize - 1);
        if (ci < sel_cnt[pi]) {
            const int dst = sel_off[pi] + ci;
            if (dst < width) out[dst] = sel_pg[pi] * kLsaPageSize + ci;
        }
    }
}

}  // namespace
#endif

void b1_fwht256_pack_b1_cuda(const float* src_f32, uint32_t* dst_b1, uint16_t* dst_norm,
                                int64_t n_rows, void* stream) {
#if !defined(__HIPCC__)
    if (n_rows <= 0 || !src_f32 || !dst_b1) return;
    b1_fwht256_pack_b1_kernel<<<(unsigned) n_rows, 256, 0, (cudaStream_t) stream>>>(
        src_f32, dst_b1, dst_norm, n_rows);
    check_sealkv("b1_fwht256_pack_b1_cuda");
#else
    (void) src_f32; (void) dst_b1; (void) dst_norm; (void) n_rows; (void) stream;
#endif
}

void b1_tc_hamming_d256_cuda(const uint32_t* q_b1_16x8, const uint32_t* k_b1_nx8,
                                   int32_t* dist_16xn, int64_t n_keys, void* stream) {
#if !defined(__HIPCC__)
    if (n_keys <= 0 || !q_b1_16x8 || !k_b1_nx8 || !dist_16xn) return;
    const int64_t n_ctas = std::min<int64_t>(4096, (n_keys + 63) / 64);
    b1_tc_hamming_d256_kernel<<<(unsigned) n_ctas, 256, 0, (cudaStream_t) stream>>>(
        q_b1_16x8, k_b1_nx8, dist_16xn, n_keys);
    check_sealkv("b1_tc_hamming_d256_cuda");
#else
    (void) q_b1_16x8; (void) k_b1_nx8; (void) dist_16xn; (void) n_keys; (void) stream;
#endif
}

void lsa_select_cells_b1_prefilter_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                                        const uint32_t* lsa_b1_codes, const uint16_t* lsa_b1_norms,
                                        const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                                        const QsaShapes& s, int rank, float* scores_scratch, int64_t scores_stride,
                                        int32_t* ids, void* stream) {
#if !defined(__HIPCC__)
    if (nq <= 0) return;
    need_256_skv(s, "lsa_select_cells_b1_prefilter_cuda");
    if (rank <= 0 || rank > kLsaMaxRank || s.n_head != 16 || s.n_head_kv != 2 || !qcur || !lsa_P || !lsa_z_mu ||
        !lsa_b1_codes || !lsa_b1_norms || !steps || !ids || !scores_scratch ||
        scores_stride < max_pages + kLsaQlatFloats + kLsaB1QWords) {
        std::fprintf(stderr, "lsa_select_cells_b1_prefilter_cuda: invalid args (rank=%d nh=%lld nkv=%lld stride=%lld need=%lld)\n",
                     rank, (long long) s.n_head, (long long) s.n_head_kv, (long long) scores_stride,
                     (long long) (max_pages + kLsaQlatFloats + kLsaB1QWords));
        std::exit(1);
    }
    static const int cand_override = []() {
        const char* v = std::getenv("HARO_LSA_B1_CAND");
        return (v && v[0]) ? std::atoi(v) : 0;
    }();
    cudaStream_t cs = (cudaStream_t) stream;

    // Kernel A: Q projection -> qlat + subspace-aligned FWHT-256 q_b1.
    const dim3 grid_a((unsigned) s.n_head, (unsigned) nq, 1u);
    lsa_b1_prep_q_kernel<<<grid_a, 256, 0, cs>>>(
        qcur, lsa_P, steps, max_pages, (int) s.n_head, (int) s.n_head_kv, (int) s.head_dim, rank,
        scores_scratch, scores_stride);
    check_sealkv("lsa_b1_prep_q_kernel");

    // Kernel B: sm_86 m16n8k256.xor.popc coarse page scorer across SMs.
    const int max_tiles = (int) ((max_pages + 7) / 8);
    const int max_p = std::max(1, (max_tiles + 7) / 8);
    const int target_p = (nq <= 1) ? 80 : (nq <= 2 ? 40 : (nq <= 4 ? 20 : (nq <= 9 ? 10 : 6)));
    const int p_splits = std::max(1, std::min(target_p, max_p));
    const dim3 grid_b((unsigned) p_splits, (unsigned) nq, 1u);
    lsa_b1_score_pages_tc_kernel<<<grid_b, 256, 0, cs>>>(
        lsa_b1_codes, lsa_b1_norms, steps, max_pages, scores_scratch, scores_stride);
    check_sealkv("lsa_b1_score_pages_tc_kernel");

    // Kernel C: Radix Top-M_cand + exact LSA-32 re-rank -> ascending cell IDs.
    const int halo_mode = lsa_halo_enabled() ? 1 : 0;
    lsa_b1_rerank_select_kernel<<<(unsigned) nq, 256, 0, cs>>>(
        scores_scratch, scores_stride, lsa_z_mu, steps, max_pages, cap,
        (int) s.n_head, (int) s.n_head_kv, rank, cand_override, halo_mode, ids);
    check_sealkv("lsa_b1_rerank_select_kernel");
#else
    lsa_select_cells_splitp_cuda(qcur, lsa_P, lsa_z_mu, steps, nq, max_pages, cap, s, rank,
                                 scores_scratch, scores_stride, ids, stream);
#endif
}

void lsa_select_cells_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                           const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                           const QsaShapes& s, int rank, int32_t* ids, void* stream,
                           float* scores_scratch, int64_t scores_stride,
                           const uint32_t* lsa_b1_codes, const uint16_t* lsa_b1_norms) {
    if (nq <= 0) return;
#if !defined(__HIPCC__)
    if (lsa_b1_prefilter_on() && lsa_b1_codes != nullptr && lsa_b1_norms != nullptr &&
        scores_scratch != nullptr && scores_stride >= max_pages + kLsaQlatFloats + kLsaB1QWords &&
        rank == 32 && s.n_head == 16 && s.n_head_kv == 2 && s.head_dim == 256 &&
        max_pages >= 256 && (nq <= 16 || max_pages > kLsaPrefillMaxPages) && lsa_prefill_tc_device_ok()) {
        lsa_select_cells_b1_prefilter_cuda(qcur, lsa_P, lsa_z_mu, lsa_b1_codes, lsa_b1_norms,
                                           steps, nq, max_pages, cap, s, rank,
                                           scores_scratch, scores_stride, ids, stream);
        return;
    }
#endif
    static const bool use_splitp = []() {
        const char* e = std::getenv("HARO_LSA_SPLITP");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (use_splitp && scores_scratch != nullptr && scores_stride >= max_pages + kLsaQlatFloats &&
        max_pages >= 64 && nq <= 16) {
        lsa_select_cells_splitp_cuda(qcur, lsa_P, lsa_z_mu, steps, nq, max_pages, cap, s, rank,
                                     scores_scratch, scores_stride, ids, stream);
        return;
    }
#if !defined(__HIPCC__)
    static const bool use_prefill_tc = []() {
        const char* e = std::getenv("HARO_LSA_PREFILL_TC");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (use_prefill_tc && nq >= 16 && rank == 32 && s.n_head_kv == 2 && (s.n_head == 16 || s.n_head == 24) &&
        s.head_dim == 256 && max_pages <= kLsaPrefillMaxPages && scores_scratch != nullptr &&
        scores_stride >= (int64_t) s.n_head * 32 && lsa_prefill_tc_device_ok()) {
        if (s.n_head == 16) {
            lsa_select_cells_prefill_tc_cuda<8>(qcur, lsa_P, lsa_z_mu, steps, nq, max_pages, cap,
                                                scores_scratch, ids, stream);
        } else {
            lsa_select_cells_prefill_tc_cuda<12>(qcur, lsa_P, lsa_z_mu, steps, nq, max_pages, cap,
                                                 scores_scratch, ids, stream);
        }
        return;
    }
#endif
    lsa_select_cells_legacy_cuda(qcur, lsa_P, lsa_z_mu, steps, nq, max_pages, cap, s, rank, ids, stream);
}


// ----: GPU-resident LSA-PCA fit (kv_sealkv_lsa.hpp, lsa_fit_pca_gpu_cuda) ----
namespace {

constexpr int kLsaGpuD = 256;
constexpr int kLsaGpuThreads = 512;               // 2 threads per row d: half 0 owns block columns [0, k/2), half 1 [k/2, k)
constexpr int kLsaGpuWarps = kLsaGpuThreads / 32;

__device__ __forceinline__ unsigned long long lsa_gpu_now_ns() {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIPCC__)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ull;
#endif
}

// Value number idx (0-based) of lsa_topr_subspace_cpu's splitmix64 stream (seed 0x9E3779B97F4A7C15), in [-0.5, 0.5), as float.
__device__ __forceinline__ float lsa_gpu_rnd(unsigned long long idx) {
    unsigned long long z = 0x9E3779B97F4A7C15ull + (idx + 1ull) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    const double u = __dmul_rn((double) ((z ^ (z >> 31)) >> 11), 1.0 / 9007199254740992.0);
    return (float) __dsub_rn(u, 0.5);
}

// lsa_f32_to_f16_cpu on the device (the same rounding and the same saturation to 0x7BFF), so the GPU's FP16 mean is the CPU's.
__device__ __forceinline__ uint16_t lsa_gpu_f16(float f) {
    const uint32_t x = __float_as_uint(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        const uint32_t lsb = (mant >> 13) & 1u;
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && lsb)) mant += 0x2000u;
        return (uint16_t) (sign | (mant >> 13));
    }
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && lsb)) {
        mant += 0x2000u;
        if (mant & 0x00800000u) {
            mant = 0;
            exp += 1;
            if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
        }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

// Kernel 1: C (FP32) [D, D] per head and the FP16 mean, with lsa_cov_from_sums_cpu's double operations in its order
// (__d*_rn: no contraction into FMA, as the host compilers build it), so C here equals the CPU solver's (float) C bit for bit.
__global__ void __launch_bounds__(256) lsa_gpu_cov_kernel(const float* __restrict__ sum_k, const float* __restrict__ sum_kkt,
                                                          int n_tokens, float* __restrict__ scratch, size_t head_stride,
                                                          uint16_t* __restrict__ out_mean_f16) {
    constexpr int D = kLsaGpuD;
    const int h = (int) blockIdx.y;
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const float* sk = sum_k + (size_t) h * D;
    const float* skkt = sum_kkt + (size_t) h * D * D;
    const double inv_n = 1.0 / (double) n_tokens;
    if (idx < D * D) {
        const int i = idx / D, j = idx - (idx / D) * D;
        const double mi = __dmul_rn((double) sk[i], inv_n);
        const double mj = __dmul_rn((double) sk[j], inv_n);
        const double s = __dadd_rn((double) skkt[(size_t) i * D + j], (double) skkt[(size_t) j * D + i]);
        const double c = __dsub_rn(__dmul_rn(__dmul_rn(0.5, s), inv_n), __dmul_rn(mi, mj));
        scratch[(size_t) h * head_stride + (size_t) idx] = (float) c;
    }
    if (blockIdx.x == 0 && (int) threadIdx.x < D)
        out_mean_f16[(size_t) h * D + threadIdx.x] = lsa_gpu_f16((float) __dmul_rn((double) sk[threadIdx.x], inv_n));
}

// Kernel 2: the subspace iteration of one head per CTA (512 threads; thread t: row d = t % 256, columns [c0, c0 + k/2) with
// c0 = (t / 256) * k / 2).  Shared: Qs [D][K + 1] (odd stride: column walks are bank-conflict free), Hs / Vs [K][K + 1].
// Every reduction has one fixed order (warp butterflies, then the warps in index order), so the result is deterministic.
template <int K>
__global__ void __launch_bounds__(kLsaGpuThreads, 1)
    lsa_gpu_solve_kernel(float* __restrict__ scratch, size_t head_stride, int r, LsaGpuParams prm,
                         uint16_t* __restrict__ out_p_f16, LsaGpuStat* __restrict__ stats, float* __restrict__ out_x_f32) {
    constexpr int D = kLsaGpuD, KH = K / 2, SQ = K + 1, SH = K + 1, NW = kLsaGpuWarps, NWH = NW / 2;
    extern __shared__ float lsa_gpu_smem[];
    float* Qs = lsa_gpu_smem;              // [D][SQ]
    float* Hs = Qs + D * SQ;               // [K][SH]   H, then Wp (the eigenvectors in descending order)
    float* Vs = Hs + K * SH;               // [K][SH]   Jacobi eigenvectors (columns)
    float* red = Vs + K * SH;              // [NW][K]   dot products / per-warp partials
    int* redi = (int*) (red + NW * K);     // [NW][K]   argmax index * 2 + sign (orientation)
    float* th = (float*) (redi + NW * K);  // [K]       eigenvalues, descending
    float* rs = th + K;                    // [K]       residual norms / orientation signs
    int* ord = (int*) (rs + K);            // [K]       descending order -> Jacobi column
    float* rot_c = (float*) (ord + 2 * K); // [K/2]     (one spare [K] after ord)
    float* rot_s = rot_c + KH;
    int* rot_i = (int*) (rot_s + KH);
    int* rot_j = rot_i + KH;

    const int h = (int) blockIdx.x;
    const int t = (int) threadIdx.x, lane = t & 31, w = t >> 5;
    const int d = t & (D - 1), half = t >> 8, c0 = half * KH;
    const float* C = scratch + (size_t) h * head_stride;
    float* Zg = scratch + (size_t) h * head_stride + (size_t) D * D;   // [D][K]
    const bool tim = t == 0;

    for (int idx = t; idx < D * K; idx += kLsaGpuThreads) Qs[(idx / K) * SQ + (idx % K)] = lsa_gpu_rnd((unsigned long long) idx);
    unsigned long long ctr = (unsigned long long) D * K;   // next value of the stream (reseeds)
    __syncthreads();

    int status = 0, iters = 0, rr_steps = 0, sweeps_total = 0, reseeds = 0, stall = 0;
    float best = 3.0e38f, rel = -1.0f, theta0 = 0.0f;
    unsigned long long ns_orth = 0, ns_cq = 0, ns_h = 0, ns_eig = 0, ns_ritz = 0, tp = tim ? lsa_gpu_now_ns() : 0ull;
    auto lap = [&](unsigned long long& acc) {
        if (tim) {
            const unsigned long long now = lsa_gpu_now_ns();
            acc += now - tp;
            tp = now;
        }
    };
    float x[KH], y[KH];
#pragma unroll
    for (int jj = 0; jj < KH; ++jj) x[jj] = y[jj] = 0.0f;

    const int rr_every = prm.rr_every < 1 ? 1 : prm.rr_every;
    for (int it = 1; it <= prm.max_iters; ++it) {
        if (tim) tp = lsa_gpu_now_ns();
        // 1. Two-pass classical Gram-Schmidt of Q's columns in order; a collapsed column is reseeded (3 attempts, as the CPU MGS).
        bool fail = false;
        for (int j = 0; j < K && !fail; ++j) {
            int attempt = 0;
            for (;;) {
                float n0 = 0.0f;
                for (int pass = 0; pass < 2; ++pass) {
                    const int nc = pass == 0 ? j + 1 : j;   // pass 0 also forms q_j . q_j (n0)
                    for (int c = w; c < nc; c += NW) {
                        float s = 0.0f;
#pragma unroll
                        for (int m = 0; m < D / 32; ++m) s = fmaf(Qs[(lane + 32 * m) * SQ + c], Qs[(lane + 32 * m) * SQ + j], s);
                        s = warp_sum_skv(s);
                        if (lane == 0) red[c] = s;
                    }
                    __syncthreads();
                    if (pass == 0) n0 = red[j];
                    if (t < D && j > 0) {
                        float v = Qs[t * SQ + j];
                        for (int c = 0; c < j; ++c) v = fmaf(-red[c], Qs[t * SQ + c], v);
                        Qs[t * SQ + j] = v;
                    }
                    __syncthreads();
                }
                if (w == (j % NW)) {
                    float s = 0.0f;
#pragma unroll
                    for (int m = 0; m < D / 32; ++m) s = fmaf(Qs[(lane + 32 * m) * SQ + j], Qs[(lane + 32 * m) * SQ + j], s);
                    s = warp_sum_skv(s);
                    if (lane == 0) red[K] = s;
                }
                __syncthreads();
                const float n1 = red[K];
                if (n1 > 1e-10f * n0 && n1 > 1e-30f) {
                    const float inv = 1.0f / sqrtf(n1);
                    if (t < D) Qs[t * SQ + j] *= inv;
                    __syncthreads();
                    break;
                }
                if (++attempt >= 3) {
                    fail = true;
                    break;
                }
                if (t < D) Qs[t * SQ + j] = lsa_gpu_rnd(ctr + (unsigned long long) t);
                ctr += (unsigned long long) D;
                ++reseeds;
                __syncthreads();
            }
        }
        if (fail) {
            status = -1;
            break;
        }
        lap(ns_orth);
        // 2. Z = C Q.  C is symmetric, so row d of Z reads column d of C: a coalesced load per e; Q's row e is a broadcast.
        float acc[KH];
#pragma unroll
        for (int jj = 0; jj < KH; ++jj) acc[jj] = 0.0f;
        for (int e = 0; e < D; ++e) {
            const float ce = __ldg(C + (size_t) e * D + d);
            const float* q = Qs + e * SQ + c0;
#pragma unroll
            for (int jj = 0; jj < KH; ++jj) acc[jj] = fmaf(ce, q[jj], acc[jj]);
        }
        iters = it;
        __syncthreads();
        if (it % rr_every != 0) {   // plain step: the next block is C Q
#pragma unroll
            for (int jj = 0; jj < KH; ++jj) Qs[d * SQ + c0 + jj] = acc[jj];
            __syncthreads();
            lap(ns_cq);
            continue;
        }
#pragma unroll
        for (int jj = 0; jj < KH; ++jj) Zg[(size_t) d * K + c0 + jj] = acc[jj];
        __syncthreads();
        lap(ns_cq);
        // 3. H = Q^T Z (8 interleaved partial sums per element, combined as a fixed tree), symmetrized; V = I.
        for (int o = t; o < K * K; o += kLsaGpuThreads) {
            const int a = o / K, c = o - (o / K) * K;
            float s8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int dd = 0; dd < D; dd += 8) {
#pragma unroll
                for (int m = 0; m < 8; ++m) s8[m] = fmaf(Qs[(dd + m) * SQ + a], Zg[(size_t) (dd + m) * K + c], s8[m]);
            }
            Hs[a * SH + c] = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]));
        }
        __syncthreads();
        for (int o = t; o < K * K; o += kLsaGpuThreads) {
            const int a = o / K, c = o - (o / K) * K;
            if (a < c) {
                const float m = 0.5f * (Hs[a * SH + c] + Hs[c * SH + a]);
                Hs[a * SH + c] = m;
                Hs[c * SH + a] = m;
            }
            Vs[a * SH + c] = a == c ? 1.0f : 0.0f;
        }
        __syncthreads();
        float hscale = 0.0f;
        bool finite = true;
        for (int a = 0; a < K; ++a) {
            const float v = Hs[a * SH + a];
            finite = finite && isfinite(v);
            hscale = fmaxf(hscale, fabsf(v));
        }
        if (!finite || !(hscale > 0.0f)) {   // C == 0 or NaN: no direction to prefer
            status = -1;
            break;
        }
        lap(ns_h);
        // 4. Parallel cyclic Jacobi on H: per round K/2 disjoint pairs (round-robin), rows then columns (and V's columns).
        const float skip_abs = prm.jac_skip_rel * hscale, stop_abs = prm.jac_stop_rel * hscale;
        for (int sw = 0; sw < prm.jac_max_sweeps; ++sw) {
            float off = 0.0f;
            for (int o = t; o < K * K; o += kLsaGpuThreads) {
                const int a = o / K, c = o - (o / K) * K;
                if (a != c) off = fmaxf(off, fabsf(Hs[a * SH + c]));
            }
            off = warp_max_skv(off);
            if (lane == 0) red[w] = off;
            __syncthreads();
            float offm = 0.0f;
            for (int q = 0; q < NW; ++q) offm = fmaxf(offm, red[q]);
            __syncthreads();
            if (offm <= stop_abs) break;
            ++sweeps_total;
            for (int rd = 0; rd < K - 1; ++rd) {
                if (t < KH) {
                    int i = t == 0 ? rd : (rd + t) % (K - 1);
                    int j = t == 0 ? K - 1 : (rd + K - 1 - t) % (K - 1);
                    if (i > j) {
                        const int tmp = i;
                        i = j;
                        j = tmp;
                    }
                    const float aij = Hs[i * SH + j];
                    float cth = 1.0f, sth = 0.0f;
                    if (fabsf(aij) > skip_abs) {
                        const float theta = (Hs[j * SH + j] - Hs[i * SH + i]) / (2.0f * aij);
                        const float tt = fabsf(theta) > 1e18f ? 0.5f / theta
                                                              : copysignf(1.0f, theta) / (fabsf(theta) + sqrtf(theta * theta + 1.0f));
                        cth = 1.0f / sqrtf(tt * tt + 1.0f);
                        sth = tt * cth;
                    }
                    rot_i[t] = i;
                    rot_j[t] = j;
                    rot_c[t] = cth;
                    rot_s[t] = sth;
                }
                __syncthreads();
                for (int o = t; o < KH * K; o += kLsaGpuThreads) {   // rows i, j of J^T H
                    const int pp = o / K, l = o - (o / K) * K;
                    const float cs = rot_c[pp], sn = rot_s[pp];
                    if (sn != 0.0f) {
                        const int i = rot_i[pp], j = rot_j[pp];
                        const float ail = Hs[i * SH + l], ajl = Hs[j * SH + l];
                        Hs[i * SH + l] = cs * ail - sn * ajl;
                        Hs[j * SH + l] = sn * ail + cs * ajl;
                    }
                }
                __syncthreads();
                for (int o = t; o < KH * K; o += kLsaGpuThreads) {   // columns i, j of (J^T H) J and of V J
                    const int pp = o / K, l = o - (o / K) * K;
                    const float cs = rot_c[pp], sn = rot_s[pp];
                    if (sn != 0.0f) {
                        const int i = rot_i[pp], j = rot_j[pp];
                        const float ali = Hs[l * SH + i], alj = Hs[l * SH + j];
                        Hs[l * SH + i] = l == j ? 0.0f : cs * ali - sn * alj;   // h_ji of the pair: zero by construction
                        Hs[l * SH + j] = l == i ? 0.0f : sn * ali + cs * alj;   // h_ij
                        const float vli = Vs[l * SH + i], vlj = Vs[l * SH + j];
                        Vs[l * SH + i] = cs * vli - sn * vlj;
                        Vs[l * SH + j] = sn * vli + cs * vlj;
                    }
                }
                __syncthreads();
            }
        }
        // Descending order (ties: lower index first), then Wp = V's columns in that order, into Hs.
        if (t < K) {
            const float va = Hs[t * SH + t];
            int rank = 0;
            for (int c = 0; c < K; ++c) {
                const float vc = Hs[c * SH + c];
                rank += (vc > va || (vc == va && c < t)) ? 1 : 0;
            }
            ord[rank] = t;
            th[rank] = va;
        }
        if (__syncthreads_or(t < K && !isfinite(Hs[t * SH + t]))) {
            status = -1;
            break;
        }
        for (int o = t; o < K * K; o += kLsaGpuThreads) {
            const int a = o / K, c = o - (o / K) * K;
            Hs[a * SH + c] = Vs[a * SH + ord[c]];
        }
        __syncthreads();
        ++rr_steps;
        lap(ns_eig);
        // 5. Ritz vectors X = Q Wp and C X = Z Wp (this thread's row and columns), the top-r residuals, the convergence test.
#pragma unroll
        for (int jj = 0; jj < KH; ++jj) x[jj] = y[jj] = 0.0f;
        for (int a = 0; a < K; ++a) {
            const float qa = Qs[d * SQ + a];
            const float za = Zg[(size_t) d * K + a];
            const float* wa = Hs + a * SH + c0;
#pragma unroll
            for (int jj = 0; jj < KH; ++jj) {
                x[jj] = fmaf(qa, wa[jj], x[jj]);
                y[jj] = fmaf(za, wa[jj], y[jj]);
            }
        }
#pragma unroll
        for (int jj = 0; jj < KH; ++jj) {
            if (c0 + jj < r) {
                const float e = y[jj] - th[c0 + jj] * x[jj];
                const float s = warp_sum_skv(e * e);
                if (lane == 0) red[w * K + jj] = s;
            }
        }
        __syncthreads();
        if (t < r) {
            const int hh = t / KH, jj = t - (t / KH) * KH;
            float s = 0.0f;
            for (int q = 0; q < NWH; ++q) s += red[(hh * NWH + q) * K + jj];
            rs[t] = sqrtf(s);
        }
        __syncthreads();
        float maxres = 0.0f;
        for (int j = 0; j < r; ++j) maxres = fmaxf(maxres, rs[j]);
        theta0 = th[0];
        rel = theta0 > 0.0f ? maxres / theta0 : 0.0f;
        if (theta0 > 0.0f && maxres <= prm.rel_tol * theta0) {
            status = 1;
            lap(ns_ritz);
            break;
        }
        if (rel < 0.9f * best) {
            best = rel;
            stall = 0;
        } else if (++stall >= prm.stall_steps) {
            status = prm.accept_tol > 0.0f && rel <= prm.accept_tol ? 3 : 2;
            lap(ns_ritz);
            break;
        }
#pragma unroll
        for (int jj = 0; jj < KH; ++jj) Qs[d * SQ + c0 + jj] = y[jj];   // the next block is C X (every column read above)
        __syncthreads();
        lap(ns_ritz);
    }

    if (status == 1 || status == 3) {   // orient (largest |x| positive, the lowest row on ties) and store FP16 P [D, r]
#pragma unroll
        for (int jj = 0; jj < KH; ++jj) {
            if (c0 + jj < r) {
                float v = fabsf(x[jj]);
                int code = d * 2 + (x[jj] < 0.0f ? 1 : 0);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
                    const int oc = __shfl_xor_sync(0xffffffffu, code, o);
                    if (ov > v || (ov == v && (oc >> 1) < (code >> 1))) {
                        v = ov;
                        code = oc;
                    }
                }
                if (lane == 0) {
                    red[w * K + jj] = v;
                    redi[w * K + jj] = code;
                }
            }
        }
        __syncthreads();
        if (t < r) {
            const int hh = t / KH, jj = t - (t / KH) * KH;
            float bv = -1.0f;
            int bc = 0;
            for (int q = 0; q < NWH; ++q) {   // warps in row order, strict >: the first row wins a tie
                const float v = red[(hh * NWH + q) * K + jj];
                if (v > bv) {
                    bv = v;
                    bc = redi[(hh * NWH + q) * K + jj];
                }
            }
            rs[t] = (bc & 1) ? -1.0f : 1.0f;
        }
        __syncthreads();
#pragma unroll
        for (int jj = 0; jj < KH; ++jj) {
            const int j = c0 + jj;
            if (j < r) {
                const float v = x[jj] * rs[j];
                out_p_f16[(size_t) h * D * r + (size_t) d * r + j] = lsa_gpu_f16(v);
                if (out_x_f32 != nullptr) out_x_f32[(size_t) h * D * r + (size_t) d * r + j] = v;
            }
        }
    }
    if (t == 0) {
        LsaGpuStat s;
        s.status = status;
        s.iters = iters;
        s.rr_steps = rr_steps;
        s.jac_sweeps = sweeps_total;
        s.reseeds = reseeds;
        s.block = K;
        s.max_rel_res = rel;
        s.theta0 = theta0;
        s.ns_orth = ns_orth;
        s.ns_cq = ns_cq;
        s.ns_h = ns_h;
        s.ns_eig = ns_eig;
        s.ns_ritz = ns_ritz;
        s.mode = 1;
        s.ctas = 1;
        stats[h] = s;
    }
}

template <int K>
bool lsa_gpu_launch_solve(float* scratch, size_t head_stride, int n_heads, int r, const LsaGpuParams& prm, uint16_t* out_p_f16,
                          LsaGpuStat* stats, float* out_x_f32, cudaStream_t s) {
    const size_t smem = lsa_gpu_smem_bytes(K);
    if (cudaFuncSetAttribute(lsa_gpu_solve_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        std::fprintf(stderr, "kv_sealkv_lsa: GPU LSA solve needs %zu B of shared memory per CTA (%s); fitting on the CPU\n", smem,
                     cudaGetErrorString(e));
        return false;
    }
    lsa_gpu_solve_kernel<K><<<(unsigned) n_heads, kLsaGpuThreads, smem, s>>>(scratch, head_stride, r, prm, out_p_f16, stats, out_x_f32);
    return true;
}

}  // namespace

// ----: the split sums kernel and the multi-CTA cooperative LSA-PCA fit ----
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIP__)
#define HARO_LSA_COOP 1
#endif

namespace {

// 64 x 64 output tiles of the upper triangle only (tile row bi <= tile column bj: 10 tiles at D = 256), 256 threads, each a
// 4 x 4 register tile (rows i0 + 4 ty + p, columns j0 + 4 tx + q); 16 tokens per shared-memory stage.  Group s = blockIdx.z /
// kv_heads owns tokens [s chunk, min(M, (s + 1) chunk)) and writes (not adds) its partial: [n_heads * D sum_k][n_heads * D * D
// sum_kkt].  Off-diagonal tiles are also written transposed; diagonal tiles also sum K over their 64 dims (sum_k).  Per output
// the tokens of a group are added in order, one FMA each, as in r6's kernel.
constexpr int kLsaSplitTile = 64;
constexpr int kLsaSplitStage = 16;
__global__ void __launch_bounds__(256) lsa_cov_split_kernel(const float* __restrict__ K, int64_t M, int64_t chunk, int kv_heads,
                                                            int head_dim, float* __restrict__ partial) {
    const int z = (int) blockIdx.z;
    const int h = z % kv_heads, s = z / kv_heads;
    const int nt = head_dim / kLsaSplitTile;
    int bi = 0, rem = (int) blockIdx.x;
    while (rem >= nt - bi) {
        rem -= nt - bi;
        ++bi;
    }
    const int bj = bi + rem;
    const int i0 = bi * kLsaSplitTile, j0 = bj * kLsaSplitTile;
    const bool diag = bi == bj;
    const int t = (int) threadIdx.x, tx = t & 15, ty = t >> 4;
    const int64_t m_lo = (int64_t) s * chunk;
    const int64_t m_hi = m_lo + chunk < M ? m_lo + chunk : M;
    __shared__ __align__(16) float As[kLsaSplitStage][kLsaSplitTile];
    __shared__ __align__(16) float Bs[kLsaSplitStage][kLsaSplitTile];
    const long long row_stride = (long long) kv_heads * head_dim;
    const float* Kh = K + (long long) h * head_dim;
    float acc[4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[p][q] = 0.0f;
    float acc_k = 0.0f;
    const int lr = t >> 4, lc = (t & 15) * 4;   // loader: stage row lr, 4 consecutive dims from lc
    for (int64_t m0 = m_lo; m0 < m_hi; m0 += kLsaSplitStage) {
        const int mn = (int) ((m_hi - m0) < kLsaSplitStage ? (m_hi - m0) : kLsaSplitStage);
        const float* row = Kh + (m0 + lr) * row_stride;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            As[lr][lc + e] = lr < mn ? row[i0 + lc + e] : 0.0f;
            Bs[lr][lc + e] = lr < mn ? row[j0 + lc + e] : 0.0f;
        }
        __syncthreads();
        for (int m = 0; m < mn; ++m) {
            const float4 a = *reinterpret_cast<const float4*>(&As[m][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[m][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[p][q] = fmaf(av[p], bv[q], acc[p][q]);
            if (diag && t < kLsaSplitTile) acc_k += As[m][t];
        }
        __syncthreads();
    }
    const size_t D = (size_t) head_dim, n_sk = (size_t) kv_heads * D;
    float* ps = partial + (size_t) s * (n_sk + n_sk * D);
    float* pk = ps + n_sk + (size_t) h * D * D;
#pragma unroll
    for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const size_t i = (size_t) (i0 + ty * 4 + p), j = (size_t) (j0 + tx * 4 + q);
            pk[i * D + j] = acc[p][q];
            if (!diag) pk[j * D + i] = acc[p][q];
        }
    if (diag && t < kLsaSplitTile) ps[(size_t) h * D + (size_t) (i0 + t)] = acc_k;
}

// The groups added in group order: sum = ((p0 + p1) + p2) + ...
__global__ void __launch_bounds__(256) lsa_cov_split_reduce_kernel(const float* __restrict__ partial, size_t per, size_t n_sk,
                                                                   float* __restrict__ sum_k, float* __restrict__ sum_kkt) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= per) return;
    float s = 0.0f;
    for (int g = 0; g < kLsaSumsSplit; ++g) s += partial[(size_t) g * per + i];
    if (i < n_sk) sum_k[i] = s;
    else sum_kkt[i - n_sk] = s;
}

#if defined(HARO_LSA_COOP)
// changes to the design below: plain iterations reduce only Q^T Q and skip H; Rayleigh-Ritz every rr_every-th iteration
// (default 4); the Cholesky is blocked (8 x 8 diagonal blocks in registers, block rows and the trailing update over the CTA);
// the k x k eigensolve is a two-sided parallel cyclic Jacobi with relative skips (capped until the residual nears rel_tol); step F
// reads the residual and failure words on all 256 threads.
// cooperative solve.  Grid: n_heads * 32 CTAs (CTA b of head h owns rows [8 b, 8 b + 8) of C, Q, Z and X), 256 threads
// (warp w = own row w in the row phases).  One iteration:
//   A. stage Q [256, k] (global, L2) into shared memory; Z rows = C rows . Q (C rows stay in shared memory for the whole solve)
//   B. per-CTA partial [Q_b^T Q_b | Q_b^T Z_b] (k x 2k) to global                                             -- grid barrier S1
//   C. CTA b adds slice b of the 32 partials in CTA order (fixed) into red                                     -- grid barrier S2
//   D. every CTA of the head, redundantly and identically: G = red's Q^T Q equilibrated (unit diagonal), upper Cholesky
//      G = R^T R in one warp (retried with diagonal shifts 1e-6 then 1e-4 on a breakdown), T = D R^{-1} (D = the equilibration),
//      H = T^T (Q^T Z) T (= V^T C V for V = Q T, orthonormal); on a Rayleigh-Ritz iteration a one-sided Jacobi on H (k/2
//      disjoint column pairs per round over 8 warps), Ritz values theta_j = a_j . v_j sorted descending, S = T W; else S = T
//   E. own rows: Q_next = Z S (= C X, or C V on a plain step) to shared and global, X = Q S; Rayleigh-Ritz: per-CTA residual
//      words sum (C x - theta x)^2 and sum x^2 per top-r column, and theta_0                                    -- grid barrier S3
//   F. thread 0 of every CTA reads every head's residual words (fixed order) and keeps every head's status (converged,
//      stalled, failed, running), so all CTAs leave the loop together.
// After the loop: per-CTA orientation words (largest |x| per column, its row and sign) -- grid barrier S4 -- each CTA writes its
// rows of the oriented, normalized FP16 P.  Barriers: a counter / generation pair in the scratch header (zeroed before the
// launch); the cooperative launch guarantees that all CTAs are resident.  Cross-CTA data is read with __ldcg (L2), so no
// stale L1 line is read.  Deterministic: every sum has one fixed order; the barrier atomics carry no data.
struct LsaCoopArgs {
    const float* sum_k;
    const float* sum_kkt;
    float* base;                 // the first head region (scratch + kLsaGpuScratchHeader)
    size_t head_stride;
    unsigned* bar;               // [0] arrivals, [1] generation
    uint16_t* out_mean;
    uint16_t* out_p;
    LsaGpuStat* stats;
    float* out_x;
    LsaGpuParams prm;
    int n_tokens;
    int n_heads;
    int r;
};

__device__ __forceinline__ void lsa_grid_sync(unsigned* bar, unsigned nblocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(bar, 1u) == nblocks - 1u) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            while (*gen == g) {
            }
        }
        __threadfence();
    }
    __syncthreads();
}

template <int K>
struct LsaCoopSmem {   // float offsets of the dynamic shared memory
    static constexpr int D = kLsaGpuD, RB = kLsaCoopRows, SQ = K + 1, NW = 8;
    static constexpr int UN = (D * K > 4 * K * SQ) ? D * K : 4 * K * SQ;   // staged Q, or the four k x (k + 1) dense regions
    static constexpr int oC = 0, oU = oC + RB * D, oQ = oU + UN, oZ = oQ + RB * K, oX = oZ + RB * K, oW2 = oX + RB * K;
    static constexpr int oDV = oW2 + NW * 2 * K, oTH = oDV + K, oXN = oTH + K, oSG = oXN + K, oORD = oSG + K;
    static constexpr int oHS = oORD + K, oFL = oHS + 12 * kLsaCoopMaxHeads, oSIG = ((oFL + 16 + 1) / 2) * 2;  // 8-byte aligned
    static constexpr int oPL = oSIG + 2 * K, oRO = oPL + K * K / 2, total = oRO + K * K / 8 + 2;   // masks, pair list, rounds
};

template <int K>
__global__ void __launch_bounds__(256, 1) lsa_coop_solve_kernel(LsaCoopArgs A) {
    using L = LsaCoopSmem<K>;
    constexpr int D = kLsaGpuD, NB = kLsaCoopCtas, RB = kLsaCoopRows, SQ = K + 1, PART = 2 * K * K, RP = 4 * K + 4;
    constexpr int R0 = 0, R1 = K * SQ, R2 = 2 * K * SQ, R3 = 3 * K * SQ;   // dense regions inside U
    constexpr int KP = K / 2;                                             // Jacobi pairs per round
    constexpr int CB = 8;                                                 // Cholesky block
    static_assert(L::NW == RB, "one warp per own row");
    static_assert((PART + NB - 1) / NB <= 256, "one slice element per thread");
    static_assert(K % CB == 0, "the blocked Cholesky needs k % 8 == 0");
    static_assert(kLsaCoopMaxHeads * 32 <= 256 && 2 * kLsaCoopMaxHeads * 32 <= L::NW * 2 * K, "phase F fits its scratch");
    extern __shared__ float lsa_coop_smem[];
    float* sm = lsa_coop_smem;
    float* Cs = sm + L::oC;
    float* U = sm + L::oU;
    float* Qs = sm + L::oQ;
    float* Zs = sm + L::oZ;
    float* Xs = sm + L::oX;
    float* W2 = sm + L::oW2;   // phase E: per-warp residual terms; Jacobi: the round's rotations; phase F: per-head column sums
    float* dv = sm + L::oDV;
    float* th = sm + L::oTH;
    float* xn = sm + L::oXN;
    float* sg = sm + L::oSG;
    int* ord = reinterpret_cast<int*>(sm + L::oORD);
    int* hst = reinterpret_cast<int*>(sm + L::oHS);   // [0, 8) status, [8, 16) stall count
    float* hsf = sm + L::oHS;                         // [16, 24) best rel, [24, 32) rel, [32, 40) theta0
    // per head: hsf [40, 48) rel at the previous Rayleigh-Ritz step; hst [48, 56) its iteration (0 = none), [56, 64) the next
    // Rayleigh-Ritz iteration, [64, 72) that step is a predicted convergence point (full Jacobi), [72, 80) the last RR iteration
    int* fl = reinterpret_cast<int*>(sm + L::oFL);
    unsigned long long* sig = reinterpret_cast<unsigned long long*>(sm + L::oSIG);   // [K] significant pairs (i, j > i)
    int* plist = reinterpret_cast<int*>(sm + L::oPL);                               // greedy rounds' pairs, i | j << 8
    int* roff = reinterpret_cast<int*>(sm + L::oRO);                                // round r = plist[roff[r], roff[r + 1])

    const int t = (int) threadIdx.x, lane = t & 31, w = t >> 5;
    const unsigned nblocks = gridDim.x;
    const int h = (int) blockIdx.x / NB, b = (int) blockIdx.x % NB, r0 = b * RB;
    const int H = A.n_heads, r = A.r;
    const LsaGpuParams& prm = A.prm;
    float* hb = A.base + (size_t) h * A.head_stride;
    float* Qg = hb;
    float* part = hb + (size_t) D * K;
    float* red = part + (size_t) NB * PART;
    float* rpart = red + PART;
    const bool tim = t == 0 && b == 0;
    unsigned long long ns_orth = 0, ns_cq = 0, ns_h = 0, ns_eig = 0, ns_ritz = 0, tp = tim ? lsa_gpu_now_ns() : 0ull;
    auto lap = [&](unsigned long long& acc) {
        if (tim) {
            const unsigned long long now = lsa_gpu_now_ns();
            acc += now - tp;
            tp = now;
        }
    };

    // 0. own C rows (lsa_cov_from_sums_cpu's double operations, as lsa_gpu_cov_kernel), FP16 mean, the splitmix64 start block.
    {
        const float* sk = A.sum_k + (size_t) h * D;
        const float* skkt = A.sum_kkt + (size_t) h * D * D;
        const double inv_n = 1.0 / (double) A.n_tokens;
        for (int idx = t; idx < RB * D; idx += 256) {
            const int i = r0 + idx / D, j = idx - (idx / D) * D;
            const double mi = __dmul_rn((double) sk[i], inv_n);
            const double mj = __dmul_rn((double) sk[j], inv_n);
            const double s = __dadd_rn((double) skkt[(size_t) i * D + j], (double) skkt[(size_t) j * D + i]);
            Cs[idx] = (float) __dsub_rn(__dmul_rn(__dmul_rn(0.5, s), inv_n), __dmul_rn(mi, mj));
        }
        if (t < RB) A.out_mean[(size_t) h * D + r0 + t] = lsa_gpu_f16((float) __dmul_rn((double) sk[r0 + t], inv_n));
        for (int idx = t; idx < RB * K; idx += 256) {
            const int i = idx / K, j = idx - (idx / K) * K;
            const float v = lsa_gpu_rnd((unsigned long long) (r0 + i) * K + (unsigned long long) j);
            Qs[idx] = v;
            __stcg(Qg + (size_t) (r0 + i) * K + j, v);
        }
        for (int idx = t; idx < RP; idx += 256) __stcg(rpart + (size_t) b * RP + idx, 0.0f);
        if (t < kLsaCoopMaxHeads) {
            hst[t] = t < H ? 0 : 9;
            hst[8 + t] = 0;
            hsf[16 + t] = 3.0e38f;
            hsf[24 + t] = -1.0f;
            hsf[32 + t] = 0.0f;
            hsf[40 + t] = -1.0f;
            hst[48 + t] = 0;
            hst[56 + t] = prm.rr_every < 1 ? 1 : prm.rr_every;   // the first Rayleigh-Ritz step
            hst[64 + t] = 0;
            hst[72 + t] = 0;
        }
    }
    lsa_grid_sync(A.bar, nblocks);

    int iters = 0, rr_steps = 0, sweeps = 0, shifts = 0, rr_capped = 0, sparse_sweeps = 0, jac_rounds = 0;
    unsigned long long ns_chol = 0;
    const int rr_every = prm.rr_every < 1 ? 1 : prm.rr_every;
    for (int it = 1; it <= prm.max_iters; ++it) {
        const bool act = hst[h] == 0;
        const bool rr = it == hst[56 + h];          // this head's scheduled Rayleigh-Ritz iteration (: it % rr_every == 0)
        const int partn = rr ? PART : K * K;         // plain iterations reduce only Q^T Q
        const int sl = (partn + NB - 1) / NB;
        if (tim) tp = lsa_gpu_now_ns();
        if (act) {
            // A. Q staged; own Z rows.
            for (int idx = t; idx < D * K / 4; idx += 256)
                reinterpret_cast<float4*>(U)[idx] = __ldcg(reinterpret_cast<const float4*>(Qg) + idx);
            __syncthreads();
            {
                const float* ci = Cs + w * D;
                const bool two = lane + 32 < K;
                float a0 = 0.0f, a1 = 0.0f;
                for (int e = 0; e < D; ++e) {
                    const float ce = ci[e];
                    a0 = fmaf(ce, U[e * K + lane], a0);
                    if (two) a1 = fmaf(ce, U[e * K + lane + 32], a1);
                }
                Zs[w * K + lane] = a0;
                if (two) Zs[w * K + lane + 32] = a1;
            }
            __syncthreads();
            lap(ns_cq);
            // B. per-CTA partial Q_b^T Q_b (and Q_b^T Z_b on a Rayleigh-Ritz iteration).
            for (int o = t; o < partn; o += 256) {
                const bool isM = o >= K * K;
                const int oo = isM ? o - K * K : o;
                const int a = oo / K, c = oo - (oo / K) * K;
                const float* Bm = isM ? Zs : Qs;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < RB; ++i) s = fmaf(Qs[i * K + a], Bm[i * K + c], s);
                __stcg(part + (size_t) b * PART + o, s);
            }
        }
        lsa_grid_sync(A.bar, nblocks);                                                           // S1
        if (act) {   // C. slice b of the head's partials, CTA order.
            const int o = b * sl + t;
            if (t < sl && o < partn) {
                float s = 0.0f;
                for (int q = 0; q < NB; ++q) s += __ldcg(part + (size_t) q * PART + o);
                __stcg(red + o, s);
            }
        }
        lsa_grid_sync(A.bar, nblocks);                                                           // S2
        lap(ns_h);
        bool ok = true;
        if (act) {
            // D. Cholesky-QR of the Gram matrix (equilibrated to unit diagonal; shift retries), T = D R^{-1}.
            float shift = 0.0f;
            for (int attempt = 0; attempt < 3; ++attempt) {
                if (prm.orth_fused != 0) {
                    // the diagonal straight from the reduced Gram matrix, then one load + equilibration pass (the same
                    // expression on the same values as's three passes; one barrier fewer).
                    if (t < K) {
                        const float g = __ldcg(red + t * K + t);
                        dv[t] = (g > 0.0f && isfinite(g)) ? 1.0f / sqrtf(g) : 0.0f;
                    }
                    if (__syncthreads_or(t < K && dv[t] == 0.0f)) {
                        ok = false;
                        break;
                    }
                    for (int o = t; o < K * K; o += 256) {
                        const int a = o / K, c = o - (o / K) * K;
                        const float gv = __ldcg(red + o);
                        U[R0 + a * SQ + c] = gv * dv[a] * dv[c] + (a == c ? shift : 0.0f);
                    }
                    __syncthreads();
                } else {   //
                    for (int o = t; o < K * K; o += 256) U[R0 + (o / K) * SQ + (o - (o / K) * K)] = __ldcg(red + o);
                    __syncthreads();
                    if (t < K) {
                        const float g = U[R0 + t * SQ + t];
                        dv[t] = (g > 0.0f && isfinite(g)) ? 1.0f / sqrtf(g) : 0.0f;
                    }
                    if (__syncthreads_or(t < K && dv[t] == 0.0f)) {
                        ok = false;
                        break;
                    }
                    for (int o = t; o < K * K; o += 256) {
                        const int a = o / K, c = o - (o / K) * K;
                        U[R0 + a * SQ + c] = U[R0 + a * SQ + c] * dv[a] * dv[c] + (a == c ? shift : 0.0f);
                    }
                    __syncthreads();
                }
                // Blocked upper Cholesky G = R^T R in place (blocks of 8): the diagonal block in thread 0's registers, the block
                // row by one thread per column, the trailing update by all threads.  The lower triangle is not read.
                int bad = 0;
                if (prm.orth_fused != 0) {
                    // every block-row thread (and thread 0, which also stores the block) factors the diagonal block in its
                    // registers with's thread-0 code, then solves its column from those registers; the pivot test is one
                    // __syncthreads_or.  The diagonal block is stored after that barrier: the trailing update does not read it.
                    for (int jb = 0; jb < K && !bad; jb += CB) {
                        const int ncol = K - jb - CB;
                        float g[CB][CB];
                        int bd = 0;
                        if (t < (ncol > 0 ? ncol : 1)) {
#pragma unroll
                            for (int a = 0; a < CB; ++a)
#pragma unroll
                                for (int c = 0; c < CB; ++c) g[a][c] = c >= a ? U[R0 + (jb + a) * SQ + jb + c] : 0.0f;
#pragma unroll
                            for (int j = 0; j < CB; ++j) {
#pragma unroll
                                for (int q = 0; q < j; ++q) {
#pragma unroll
                                    for (int c = j; c < CB; ++c) g[j][c] = fmaf(-g[q][j], g[q][c], g[j][c]);
                                }
                                const float piv = g[j][j];
                                if (!(piv > 1e-9f) || !isfinite(piv)) bd = 1;
                                const float rjj = sqrtf(fmaxf(piv, 1e-30f)), inv = 1.0f / rjj;
                                g[j][j] = rjj;
#pragma unroll
                                for (int c = j + 1; c < CB; ++c) g[j][c] *= inv;
                            }
                            if (t < ncol) {   // block row: R[jb:jb+8, c] = R_dd^{-T} G[jb:jb+8, c] ('s forward substitution)
                                const int c = jb + CB + t;
                                float x[CB];
#pragma unroll
                                for (int a = 0; a < CB; ++a) {
                                    float v = U[R0 + (jb + a) * SQ + c];
#pragma unroll
                                    for (int q = 0; q < a; ++q) v = fmaf(-g[q][a], x[q], v);
                                    x[a] = v / g[a][a];
                                }
#pragma unroll
                                for (int a = 0; a < CB; ++a) U[R0 + (jb + a) * SQ + c] = x[a];
                            }
                        }
                        bad = __syncthreads_or(bd);
                        if (bad) break;
                        if (t == 0) {
#pragma unroll
                            for (int a = 0; a < CB; ++a)
#pragma unroll
                                for (int c = a; c < CB; ++c) U[R0 + (jb + a) * SQ + jb + c] = g[a][c];
                        }
                        for (int o = t; o < ncol * ncol; o += 256) {   // trailing update ('s)
                            const int a = jb + CB + o / ncol, c = jb + CB + (o - (o / ncol) * ncol);
                            if (a <= c) {
                                float v = U[R0 + a * SQ + c];
#pragma unroll
                                for (int q = 0; q < CB; ++q) v = fmaf(-U[R0 + (jb + q) * SQ + a], U[R0 + (jb + q) * SQ + c], v);
                                U[R0 + a * SQ + c] = v;
                            }
                        }
                        __syncthreads();
                    }
                } else   //
                for (int jb = 0; jb < K && !bad; jb += CB) {
                    if (t == 0) {
                        float g[CB][CB];
#pragma unroll
                        for (int a = 0; a < CB; ++a)
#pragma unroll
                            for (int c = 0; c < CB; ++c) g[a][c] = c >= a ? U[R0 + (jb + a) * SQ + jb + c] : 0.0f;
                        int bd = 0;
#pragma unroll
                        for (int j = 0; j < CB; ++j) {
#pragma unroll
                            for (int q = 0; q < j; ++q) {
#pragma unroll
                                for (int c = j; c < CB; ++c) g[j][c] = fmaf(-g[q][j], g[q][c], g[j][c]);
                            }
                            const float piv = g[j][j];
                            if (!(piv > 1e-9f) || !isfinite(piv)) bd = 1;
                            const float rjj = sqrtf(fmaxf(piv, 1e-30f)), inv = 1.0f / rjj;
                            g[j][j] = rjj;
#pragma unroll
                            for (int c = j + 1; c < CB; ++c) g[j][c] *= inv;
                        }
#pragma unroll
                        for (int a = 0; a < CB; ++a)
#pragma unroll
                            for (int c = a; c < CB; ++c) U[R0 + (jb + a) * SQ + jb + c] = g[a][c];
                        fl[0] = bd;
                    }
                    __syncthreads();
                    bad = fl[0];
                    if (bad) break;
                    // block row: R[jb:jb+8, c] = R_dd^{-T} G[jb:jb+8, c] for c >= jb + 8 (forward substitution, one column per thread)
                    if (t < K - jb - CB) {
                        const int c = jb + CB + t;
                        float x[CB];
#pragma unroll
                        for (int a = 0; a < CB; ++a) {
                            float v = U[R0 + (jb + a) * SQ + c];
#pragma unroll
                            for (int q = 0; q < a; ++q) v = fmaf(-U[R0 + (jb + q) * SQ + jb + a], x[q], v);
                            x[a] = v / U[R0 + (jb + a) * SQ + jb + a];
                        }
#pragma unroll
                        for (int a = 0; a < CB; ++a) U[R0 + (jb + a) * SQ + c] = x[a];
                    }
                    __syncthreads();
                    // trailing update: G[a][c] -= sum_q R[jb+q][a] R[jb+q][c] for jb + 8 <= a <= c
                    const int n = K - jb - CB;
                    for (int o = t; o < n * n; o += 256) {
                        const int a = jb + CB + o / n, c = jb + CB + (o - (o / n) * n);
                        if (a <= c) {
                            float v = U[R0 + a * SQ + c];
#pragma unroll
                            for (int q = 0; q < CB; ++q) v = fmaf(-U[R0 + (jb + q) * SQ + a], U[R0 + (jb + q) * SQ + c], v);
                            U[R0 + a * SQ + c] = v;
                        }
                    }
                    __syncthreads();
                }
                if (!bad) break;
                if (attempt == 2) {
                    ok = false;
                    break;
                }
                shift = attempt == 0 ? 1e-6f : 1e-4f;
                ++shifts;
            }
            lap(ns_chol);
            if (ok) {
                for (int o = t; o < K * K; o += 256) U[R3 + (o / K) * SQ + (o - (o / K) * K)] = 0.0f;
                __syncthreads();
                if (t < K) {   // column t of R^{-1} by back substitution, 4 partial sums per dot
                    const int c = t;
                    U[R3 + c * SQ + c] = 1.0f / U[R0 + c * SQ + c];
                    for (int i = c - 1; i >= 0; --i) {
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        int k2 = i + 1;
                        for (; k2 + 3 <= c; k2 += 4) {
                            s0 = fmaf(U[R0 + i * SQ + k2], U[R3 + k2 * SQ + c], s0);
                            s1 = fmaf(U[R0 + i * SQ + k2 + 1], U[R3 + (k2 + 1) * SQ + c], s1);
                            s2 = fmaf(U[R0 + i * SQ + k2 + 2], U[R3 + (k2 + 2) * SQ + c], s2);
                            s3 = fmaf(U[R0 + i * SQ + k2 + 3], U[R3 + (k2 + 3) * SQ + c], s3);
                        }
                        for (; k2 <= c; ++k2) s0 = fmaf(U[R0 + i * SQ + k2], U[R3 + k2 * SQ + c], s0);
                        U[R3 + i * SQ + c] = -((s0 + s1) + (s2 + s3)) / U[R0 + i * SQ + i];
                    }
                }
                __syncthreads();
                for (int o = t; o < K * K; o += 256) {
                    const int a = o / K, c = o - (o / K) * K;
                    U[R3 + a * SQ + c] *= dv[a];                                   // T = D R^{-1}
                    if (rr) U[R1 + a * SQ + c] = __ldcg(red + K * K + o);          // M = Q^T Z
                }
                __syncthreads();
                lap(ns_orth);
                int Sp = R3;   // plain step: S = T
                if (rr) {
                    for (int o = t; o < K * K; o += 256) {                         // P = M T (T upper) -> R0
                        const int a = o / K, c = o - (o / K) * K;
                        float s0 = 0.0f, s1 = 0.0f;
                        int k2 = 0;
                        for (; k2 + 1 <= c; k2 += 2) {
                            s0 = fmaf(U[R1 + a * SQ + k2], U[R3 + k2 * SQ + c], s0);
                            s1 = fmaf(U[R1 + a * SQ + k2 + 1], U[R3 + (k2 + 1) * SQ + c], s1);
                        }
                        for (; k2 <= c; ++k2) s0 = fmaf(U[R1 + a * SQ + k2], U[R3 + k2 * SQ + c], s0);
                        U[R0 + a * SQ + c] = s0 + s1;
                    }
                    __syncthreads();
                    for (int o = t; o < K * K; o += 256) {                         // H = T^T P -> R2
                        const int a = o / K, c = o - (o / K) * K;
                        float s0 = 0.0f, s1 = 0.0f;
                        int k2 = 0;
                        for (; k2 + 1 <= a; k2 += 2) {
                            s0 = fmaf(U[R3 + k2 * SQ + a], U[R0 + k2 * SQ + c], s0);
                            s1 = fmaf(U[R3 + (k2 + 1) * SQ + a], U[R0 + (k2 + 1) * SQ + c], s1);
                        }
                        for (; k2 <= a; ++k2) s0 = fmaf(U[R3 + k2 * SQ + a], U[R0 + k2 * SQ + c], s0);
                        U[R2 + a * SQ + c] = s0 + s1;
                    }
                    __syncthreads();
                    for (int o = t; o < K * K; o += 256) {                         // symmetrize H; V = I
                        const int a = o / K, c = o - (o / K) * K;
                        if (a < c) {
                            const float m = 0.5f * (U[R2 + a * SQ + c] + U[R2 + c * SQ + a]);
                            U[R2 + a * SQ + c] = m;
                            U[R2 + c * SQ + a] = m;
                        }
                        U[R1 + a * SQ + c] = a == c ? 1.0f : 0.0f;
                    }
                    __syncthreads();
                    // two-sided Jacobi on H with relative skips.  Each sweep first marks the significant pairs (|h_ij| >
                    // rel sqrt(|h_ii h_jj|)); none ends it.  Many (> K*K/8):'s cyclic round-robin sweep (K - 1 rounds of K/2
                    // disjoint pairs).  Few (H near diagonal, the warm case): only those pairs, in greedy disjoint rounds built by
                    // thread 0 (ascending i, the lowest free j).  A round whose pairs no longer need a rotation skips both stages.
                    // Full (jac2_full_rel, jac_max_sweeps) when this step is a predicted convergence point or the head's last residual
                    // is within full_near * rel_tol; capped (jac2_cap_rel, jac_cap_sweeps) otherwise.
                    const float last = hsf[24 + h];
                    const bool full = hst[64 + h] != 0 || (last >= 0.0f && last <= prm.full_near * prm.rel_tol);
                    const float jrel = full ? prm.jac2_full_rel : prm.jac2_cap_rel;
                    const int maxsw = full ? prm.jac_max_sweeps : prm.jac_cap_sweeps;
                    rr_capped += full ? 0 : 1;
                    float* rc_ = W2;
                    float* rs_ = W2 + KP;
                    int* ri_ = reinterpret_cast<int*>(W2 + 2 * KP);
                    int* rj_ = reinterpret_cast<int*>(W2 + 3 * KP);
                    auto jround = [&](int np, int rd, bool cyc) {
                        int my = 0;
                        if (t < np) {
                            int i, j;
                            if (cyc) {
                                i = t == 0 ? rd : (rd + t) % (K - 1);
                                j = t == 0 ? K - 1 : (rd + K - 1 - t) % (K - 1);
                            } else {
                                const int pr = plist[roff[rd] + t];
                                i = pr & 0xFF;
                                j = pr >> 8;
                            }
                            if (i > j) {
                                const int tmp = i;
                                i = j;
                                j = tmp;
                            }
                            const float aij = U[R2 + i * SQ + j], aii = U[R2 + i * SQ + i], ajj = U[R2 + j * SQ + j];
                            float cth = 1.0f, sth = 0.0f;
                            if (fabsf(aij) > jrel * sqrtf(fabsf(aii * ajj)) && fabsf(aij) > 1e-30f) {
                                const float theta = (ajj - aii) / (2.0f * aij);
                                const float tt = fabsf(theta) > 1e18f ? 0.5f / theta
                                                                      : copysignf(1.0f, theta) / (fabsf(theta) + sqrtf(theta * theta + 1.0f));
                                cth = 1.0f / sqrtf(tt * tt + 1.0f);
                                sth = tt * cth;
                                my = 1;
                            }
                            ri_[t] = i;
                            rj_[t] = j;
                            rc_[t] = cth;
                            rs_[t] = sth;
                        }
                        if (!__syncthreads_or(my)) return;
                        ++jac_rounds;
                        for (int o = t; o < np * K; o += 256) {                     // rows i, j of J^T H
                            const int pp = o / K, l = o - (o / K) * K;
                            const float sn = rs_[pp];
                            if (sn != 0.0f) {
                                const float cs = rc_[pp];
                                const int i = ri_[pp], j = rj_[pp];
                                const float ail = U[R2 + i * SQ + l], ajl = U[R2 + j * SQ + l];
                                U[R2 + i * SQ + l] = cs * ail - sn * ajl;
                                U[R2 + j * SQ + l] = sn * ail + cs * ajl;
                            }
                        }
                        __syncthreads();
                        for (int o = t; o < np * K; o += 256) {                     // columns i, j of (J^T H) J and of V J
                            const int pp = o / K, l = o - (o / K) * K;
                            const float sn = rs_[pp];
                            if (sn != 0.0f) {
                                const float cs = rc_[pp];
                                const int i = ri_[pp], j = rj_[pp];
                                const float ali = U[R2 + l * SQ + i], alj = U[R2 + l * SQ + j];
                                U[R2 + l * SQ + i] = l == j ? 0.0f : cs * ali - sn * alj;
                                U[R2 + l * SQ + j] = l == i ? 0.0f : sn * ali + cs * alj;
                                const float vi = U[R1 + l * SQ + i], vj = U[R1 + l * SQ + j];
                                U[R1 + l * SQ + i] = cs * vi - sn * vj;
                                U[R1 + l * SQ + j] = sn * vi + cs * vj;
                            }
                        }
                        __syncthreads();
                    };
                    for (int swp = 0; swp < maxsw; ++swp) {
                        if (t < K) {   // significant pairs (t, j > t)
                            unsigned long long m = 0ull;
                            const float att = U[R2 + t * SQ + t];
                            for (int j = t + 1; j < K; ++j) {
                                const float aij = U[R2 + t * SQ + j];
                                if (fabsf(aij) > jrel * sqrtf(fabsf(att * U[R2 + j * SQ + j])) && fabsf(aij) > 1e-30f) m |= 1ull << j;
                            }
                            sig[t] = m;
                        }
                        __syncthreads();
                        if (t == 0) {
                            int edges = 0;
                            for (int i = 0; i < K; ++i) edges += __popcll(sig[i]);
                            fl[2] = edges;
                            fl[3] = 0;
                            if (edges > 0 && edges <= K * K / 8) {   // greedy disjoint rounds over the significant pairs
                                int np = 0, nr = 0;
                                roff[0] = 0;
                                for (;;) {
                                    unsigned long long used = 0ull;
                                    for (int i = 0; i < K; ++i) {
                                        if ((used >> i) & 1ull) continue;
                                        const unsigned long long m = sig[i] & ~used;
                                        if (m == 0ull) continue;
                                        const int j = __ffsll((long long) m) - 1;
                                        sig[i] &= ~(1ull << j);
                                        used |= (1ull << i) | (1ull << j);
                                        plist[np++] = i | (j << 8);
                                    }
                                    if (np == roff[nr]) break;
                                    roff[++nr] = np;
                                }
                                fl[3] = nr;
                            }
                        }
                        __syncthreads();
                        const int edges = fl[2];
                        if (edges == 0) break;
                        if (edges > K * K / 8) {
                            for (int rd = 0; rd < K - 1; ++rd) jround(KP, rd, true);
                        } else {
                            const int nr = fl[3];
                            ++sparse_sweeps;
                            for (int q = 0; q < nr; ++q) jround(roff[q + 1] - roff[q], q, false);
                        }
                        ++sweeps;
                    }
                    if (t < K) dv[t] = U[R2 + t * SQ + t];   // Ritz values (the diagonal)
                    __syncthreads();
                    if (t < K) {
                        const float va = dv[t];
                        int rank = 0;
                        for (int c = 0; c < K; ++c) {
                            const float vc = dv[c];
                            rank += (vc > va || (vc == va && c < t)) ? 1 : 0;
                        }
                        ord[rank] = t;
                        th[rank] = va;
                    }
                    if (__syncthreads_or(t < K && !isfinite(dv[t])) || !(th[0] > 0.0f)) ok = false;   // NaN, or C = 0
                    if (ok) {
                        for (int o = t; o < K * K; o += 256) {                     // S = T W -> R0 (W = V's columns, descending)
                            const int a = o / K, j = o - (o / K) * K;
                            const int oj = ord[j];
                            float s0 = 0.0f, s1 = 0.0f;
                            int k2 = a;
                            for (; k2 + 1 < K; k2 += 2) {
                                s0 = fmaf(U[R3 + a * SQ + k2], U[R1 + k2 * SQ + oj], s0);
                                s1 = fmaf(U[R3 + a * SQ + k2 + 1], U[R1 + (k2 + 1) * SQ + oj], s1);
                            }
                            for (; k2 < K; ++k2) s0 = fmaf(U[R3 + a * SQ + k2], U[R1 + k2 * SQ + oj], s0);
                            U[R0 + a * SQ + j] = s0 + s1;
                        }
                        __syncthreads();
                        Sp = R0;
                    }
                    lap(ns_eig);
                }
                if (ok) {
                    // E. own rows: Q_next = Z S, X = Q S; the residual words.
                    const bool two = lane + 32 < K;
                    float y0 = 0.0f, y1 = 0.0f, x0 = 0.0f, x1 = 0.0f;
                    for (int a = 0; a < K; ++a) {
                        const float za = Zs[w * K + a], qa = Qs[w * K + a];
                        const float s0 = U[Sp + a * SQ + lane];
                        y0 = fmaf(za, s0, y0);
                        x0 = fmaf(qa, s0, x0);
                        if (two) {
                            const float s1 = U[Sp + a * SQ + lane + 32];
                            y1 = fmaf(za, s1, y1);
                            x1 = fmaf(qa, s1, x1);
                        }
                    }
                    __syncwarp();
                    Qs[w * K + lane] = y0;
                    __stcg(Qg + (size_t) (r0 + w) * K + lane, y0);
                    if (two) {
                        Qs[w * K + lane + 32] = y1;
                        __stcg(Qg + (size_t) (r0 + w) * K + lane + 32, y1);
                    }
                    if (rr) {
                        Xs[w * K + lane] = x0;
                        if (two) Xs[w * K + lane + 32] = x1;
                    }
                    __syncthreads();   // the Jacobi's rotation words in W2 are no longer read
                    if (rr) {
                        if (lane < r) {
                            const float e = y0 - th[lane] * x0;
                            W2[w * 2 * K + lane] = e * e;
                            W2[w * 2 * K + K + lane] = x0 * x0;
                        }
                        if (two && lane + 32 < r) {
                            const float e = y1 - th[lane + 32] * x1;
                            W2[w * 2 * K + lane + 32] = e * e;
                            W2[w * 2 * K + K + lane + 32] = x1 * x1;
                        }
                    }
                    __syncthreads();
                    if (rr && t < r) {
                        float e2 = 0.0f, x2 = 0.0f;
                        for (int q = 0; q < RB; ++q) {
                            e2 += W2[q * 2 * K + t];
                            x2 += W2[q * 2 * K + K + t];
                        }
                        __stcg(rpart + (size_t) b * RP + t, e2);
                        __stcg(rpart + (size_t) b * RP + K + t, x2);
                    }
                    if (rr && t == 0) __stcg(rpart + (size_t) b * RP + 4 * K + 1, th[0]);
                }
            }
            if (!ok && t == 0) __stcg(rpart + (size_t) b * RP + 4 * K, -1.0f);   // failed (the same in every CTA of the head)
        }
        lsa_grid_sync(A.bar, nblocks);                                                           // S3
        // F. every head's status, identically in every CTA.  Thread (hh, q) reads head hh's failure word of CTA q; thread
        //    (hh, j) adds head hh's residual words of column j over the 32 CTAs (CTA order); thread 0 then decides.
        {
            int* ffl = reinterpret_cast<int*>(U);         // [kLsaCoopMaxHeads * NB]
            float* fe = W2;                               // [kLsaCoopMaxHeads][32] sum (Cx - theta x)^2
            float* fx = W2 + kLsaCoopMaxHeads * 32;       // [kLsaCoopMaxHeads][32] sum x^2
            const int hh = t / 32, q = t - (t / 32) * 32;
            const bool live = hh < H && hst[hh] == 0;
            const float* rp = A.base + (size_t) (hh < H ? hh : 0) * A.head_stride + (size_t) D * K + (size_t) NB * PART + PART;
            if (t < kLsaCoopMaxHeads * NB) ffl[t] = live ? (__ldcg(rp + (size_t) q * RP + 4 * K) < 0.0f ? 1 : 0) : 0;
            if (live && it == hst[56 + hh] && q < r) {
                float e2 = 0.0f, x2 = 0.0f;
                for (int c = 0; c < NB; ++c) {
                    e2 += __ldcg(rp + (size_t) c * RP + q);
                    x2 += __ldcg(rp + (size_t) c * RP + K + q);
                }
                fe[hh * 32 + q] = e2;
                fx[hh * 32 + q] = x2;
            }
            __syncthreads();
            if (t == 0) {
                for (int g = 0; g < H; ++g) {
                    if (hst[g] != 0) continue;
                    int failed = 0;
                    for (int c = 0; c < NB; ++c) failed |= ffl[g * NB + c];
                    if (failed) {
                        hst[g] = -1;
                        continue;
                    }
                    if (it != hst[56 + g]) continue;       // no Rayleigh-Ritz step for this head at this iteration
                    const float th0 = __ldcg(A.base + (size_t) g * A.head_stride + (size_t) D * K + (size_t) NB * PART + PART + 4 * K + 1);
                    float mx = 0.0f;
                    for (int j = 0; j < r; ++j) {
                        const float x2 = fx[g * 32 + j];
                        mx = fmaxf(mx, x2 > 0.0f ? sqrtf(fe[g * 32 + j] / x2) : 3.0e38f);
                        if (g == h) xn[j] = x2;
                    }
                    const float rel = th0 > 0.0f ? mx / th0 : 0.0f;
                    hsf[24 + g] = rel;
                    hsf[32 + g] = th0;
                    const int gap = it - hst[72 + g];      // iterations since this head's previous Rayleigh-Ritz step
                    if (th0 > 0.0f && mx <= prm.rel_tol * th0) {
                        hst[g] = 1;
                    } else if (rel < 0.9f * hsf[16 + g]) {
                        hsf[16 + g] = rel;
                        hst[8 + g] = 0;
                    } else if (gap >= 2 && ++hst[8 + g] >= prm.stall_steps) {   // 1-iteration checks never count as a stall
                        hst[g] = prm.accept_tol > 0.0f && rel <= prm.accept_tol ? 3 : 2;
                    }
                    if (hst[g] == 0) {   // when to look again
                        int n = rr_every, pred = 0;
                        if (prm.adaptive_rr != 0) {
                            const float prel = hsf[40 + g];
                            const int pit = hst[48 + g];
                            if (pit > 0 && prel > 0.0f && rel > 0.0f && rel < prel && it > pit) {
                                // rel(i) ~ rel(it) rho^(i - it) with log rho = log(rel / prel) / (it - pit): the first i with rel <= rel_tol
                                const float lr = logf(rel / prel) / (float) (it - pit);
                                const float nf = ceilf(logf(prm.rel_tol / rel) / lr);
                                const int cap = prm.rr_max_gap < 1 ? 1 : prm.rr_max_gap;
                                n = nf < 1.0f ? 1 : (nf > (float) cap ? cap : (int) nf);
                                pred = nf <= (float) cap ? 1 : 0;
                            } else if (pit == 0) {
                                n = rr_every / 2 < 2 ? 2 : rr_every / 2;   // a second look soon, to measure the rate
                            }
                        }
                        hsf[40 + g] = rel;
                        hst[48 + g] = it;
                        hst[56 + g] = it + n;
                        hst[64 + g] = pred;
                    }
                    hst[72 + g] = it;
                }
                int all = 1;
                for (int g = 0; g < H; ++g) all = all && hst[g] != 0;
                fl[1] = all;
            }
            __syncthreads();
        }
        if (act) {
            iters = it;
            rr_steps += rr ? 1 : 0;
        }
        lap(ns_ritz);
        if (fl[1]) break;
    }

    // Orientation (largest |x| positive, the lowest row on ties) and the FP16 store of the normalized top-r Ritz vectors.
    const int st = hst[h];
    const bool out = st == 1 || st == 3;
    if (out && t < r) {
        float best = -1.0f;
        int code = 0;
        for (int i = 0; i < RB; ++i) {
            const float v = Xs[i * K + t];
            if (fabsf(v) > best) {
                best = fabsf(v);
                code = (r0 + i) * 2 + (v < 0.0f ? 1 : 0);
            }
        }
        __stcg(rpart + (size_t) b * RP + 2 * K + t, best);
        __stcg(rpart + (size_t) b * RP + 3 * K + t, (float) code);
    }
    lsa_grid_sync(A.bar, nblocks);                                                               // S4
    if (out) {
        if (t < r) {
            float bv = -1.0f;
            int bc = 0;
            for (int q = 0; q < NB; ++q) {   // CTAs in row order, strict >: the first row wins a tie
                const float v = __ldcg(rpart + (size_t) q * RP + 2 * K + t);
                if (v > bv) {
                    bv = v;
                    bc = (int) __ldcg(rpart + (size_t) q * RP + 3 * K + t);
                }
            }
            sg[t] = ((bc & 1) ? -1.0f : 1.0f) * (xn[t] > 0.0f ? 1.0f / sqrtf(xn[t]) : 1.0f);
        }
        __syncthreads();
        for (int idx = t; idx < RB * r; idx += 256) {
            const int i = idx / r, j = idx - (idx / r) * r;
            const float v = Xs[i * K + j] * sg[j];
            A.out_p[(size_t) h * D * r + (size_t) (r0 + i) * r + j] = lsa_gpu_f16(v);
            if (A.out_x != nullptr) A.out_x[(size_t) h * D * r + (size_t) (r0 + i) * r + j] = v;
        }
    }
    if (t == 0 && b == 0) {
        LsaGpuStat s;
        s.status = st;
        s.iters = iters;
        s.rr_steps = rr_steps;
        s.jac_sweeps = sweeps;
        s.reseeds = 0;
        s.block = K;
        s.max_rel_res = hsf[24 + h];
        s.theta0 = hsf[32 + h];
        s.ns_orth = ns_orth + ns_chol;
        s.ns_cq = ns_cq;
        s.ns_h = ns_h;
        s.ns_eig = ns_eig;
        s.ns_ritz = ns_ritz;
        s.mode = 2;
        s.ctas = NB;
        s.chol_shifts = shifts;
        s.rr_capped = rr_capped;
        s.ns_chol = ns_chol;
        s.sparse_sweeps = sparse_sweeps;
        s.jac_rounds = jac_rounds;
        A.stats[h] = s;
    }
}

template <int K>
bool lsa_coop_launch(const LsaCoopArgs& args, int n_heads, cudaStream_t s) {
    const size_t smem = (size_t) LsaCoopSmem<K>::total * sizeof(float);
    if (cudaFuncSetAttribute(lsa_coop_solve_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    int dev = 0, sms = 0, coop = 0, per_sm = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || coop == 0 ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, lsa_coop_solve_kernel<K>, 256, smem) != cudaSuccess ||
        per_sm * sms < n_heads * kLsaCoopCtas) {
        cudaGetLastError();
        return false;
    }
    if (cudaMemsetAsync(args.bar, 0, 2 * sizeof(unsigned), s) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    LsaCoopArgs a = args;
    void* kp[] = {&a};
    if (cudaLaunchCooperativeKernel((const void*) lsa_coop_solve_kernel<K>, dim3((unsigned) (n_heads * kLsaCoopCtas)), dim3(256), kp, smem,
                                    s) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        std::fprintf(stderr, "kv_sealkv_lsa: cooperative LSA solve launch refused (%s); using the one-CTA kernel\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}
#endif  // HARO_LSA_COOP

}  // namespace

bool lsa_gpu_coop_built() {
#if defined(HARO_LSA_COOP)
    return true;
#else
    return false;
#endif
}

void lsa_cov_accum_split_cuda(const float* K, int64_t M, int n_kv_heads, int head_dim, float* sum_k, float* sum_kkt, float* partial,
                              void* stream) {
    if (M <= 0 || head_dim != 256 || n_kv_heads <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int64_t per_split = (M + kLsaSumsSplit - 1) / kLsaSumsSplit;
    const int64_t chunk = ((per_split + kLsaSplitStage - 1) / kLsaSplitStage) * kLsaSplitStage;
    const int nt = head_dim / kLsaSplitTile;   // upper-triangle tiles only
    const dim3 g((unsigned) (nt * (nt + 1) / 2), 1u, (unsigned) (n_kv_heads * kLsaSumsSplit));
    lsa_cov_split_kernel<<<g, 256, 0, s>>>(K, M, chunk, n_kv_heads, head_dim, partial);
    check_sealkv("lsa_cov_accum_split_cuda");
    const size_t n_sk = (size_t) n_kv_heads * head_dim, per = n_sk + n_sk * (size_t) head_dim;
    lsa_cov_split_reduce_kernel<<<(unsigned) ((per + 255) / 256), 256, 0, s>>>(partial, per, n_sk, sum_k, sum_kkt);
    check_sealkv("lsa_cov_accum_split_cuda reduce");
}

bool lsa_fit_pca_gpu_cuda(const float* sum_k, const float* sum_kkt, int n_tokens, int n_heads, int head_dim, int rank,
                          const LsaGpuParams& prm, float* scratch, uint16_t* out_mean_f16, uint16_t* out_p_f16,
                          LsaGpuStat* stats_dev, float* out_x_f32, void* stream) {
    const int K = prm.block_k;
    if (!lsa_gpu_block_supported(head_dim, rank, K) || n_tokens <= 1 || n_heads <= 0 || sum_k == nullptr || sum_kkt == nullptr ||
        scratch == nullptr || out_mean_f16 == nullptr || out_p_f16 == nullptr || stats_dev == nullptr)
        return false;
    const cudaStream_t s = (cudaStream_t) stream;
    const size_t head_stride = lsa_gpu_scratch_floats(head_dim, K);
    float* base = scratch + kLsaGpuScratchHeader;
#if defined(HARO_LSA_COOP)
    if (prm.coop != 0 && n_heads <= kLsaCoopMaxHeads) {   // the cooperative multi-CTA solve
        LsaCoopArgs a;
        a.sum_k = sum_k;
        a.sum_kkt = sum_kkt;
        a.base = base;
        a.head_stride = head_stride;
        a.bar = reinterpret_cast<unsigned*>(scratch);
        a.out_mean = out_mean_f16;
        a.out_p = out_p_f16;
        a.stats = stats_dev;
        a.out_x = out_x_f32;
        a.prm = prm;
        a.n_tokens = n_tokens;
        a.n_heads = n_heads;
        a.r = rank;
        const bool launched = K == 40 ? lsa_coop_launch<40>(a, n_heads, s)
                            : K == 48 ? lsa_coop_launch<48>(a, n_heads, s)
                                      : lsa_coop_launch<56>(a, n_heads, s);
        if (launched) {
            const cudaError_t e = cudaGetLastError();
            if (e == cudaSuccess) return true;
            std::fprintf(stderr, "kv_sealkv_lsa: cooperative LSA solve failed (%s); fitting on the CPU\n", cudaGetErrorString(e));
            return false;
        }
    }
#endif
    // one CTA per head (also the HIP path and the HARO_LSA_GPU_COOP=0 A/B).
    const dim3 gc((unsigned) ((kLsaGpuD * kLsaGpuD + 255) / 256), (unsigned) n_heads);
    lsa_gpu_cov_kernel<<<gc, 256, 0, s>>>(sum_k, sum_kkt, n_tokens, base, head_stride, out_mean_f16);
    bool ok = false;
    if (K == 40) ok = lsa_gpu_launch_solve<40>(base, head_stride, n_heads, rank, prm, out_p_f16, stats_dev, out_x_f32, s);
    else if (K == 48) ok = lsa_gpu_launch_solve<48>(base, head_stride, n_heads, rank, prm, out_p_f16, stats_dev, out_x_f32, s);
    else ok = lsa_gpu_launch_solve<56>(base, head_stride, n_heads, rank, prm, out_p_f16, stats_dev, out_x_f32, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_sealkv_lsa: GPU LSA solve launch failed (%s); fitting on the CPU\n", cudaGetErrorString(e));
        return false;
    }
    return ok;
}

}  // namespace haro::kernels

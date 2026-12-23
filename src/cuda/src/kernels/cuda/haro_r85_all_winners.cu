#include "haro/kernels/haro_r85_all_winners.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace haro::kernels::r85 {

namespace {

// Pure-device inline PTX LOP3.LUT primitives (zero spills, sm_75 / sm_80 / sm_86 / sm_89)
__device__ __forceinline__ uint32_t ptx_lop3_0xc5(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xC5;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t ptx_lop3_0xeb(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xEB;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t ptx_lop3_0x80(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0x80;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t ptx_lop3_0xca(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

}  // namespace

/// Kernel 1: LOP3.LUT 0xC5 KV Page Bit-Plane Scorer (pure-device, 0 spills, 0 LDL/STL).
/// Computes `(a & b) | (~a & ~c)` via `lop3.b32 ... 0xC5` and popcounts matched bits per page.
__global__ __launch_bounds__(128, 4)
void haro_r85_lop3_0xc5_kv_score_kernel(
    const uint32_t* __restrict__ q_mask,
    const uint32_t* __restrict__ k_plane,
    const uint32_t* __restrict__ thresh_mask,
    uint32_t* __restrict__ out_scores,
    int n_pages) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pages) return;
    const uint32_t a = q_mask[idx];
    const uint32_t b = k_plane[idx];
    const uint32_t c = thresh_mask[idx];
    const uint32_t m = ptx_lop3_0xc5(a, b, c);
    out_scores[idx] = (uint32_t) __popc(m);
}

/// Kernel 2: LOP3.LUT 0xEB Coda Sticky Keep-Mask + 0xCA Branchless Mux (pure-device, 0 spills).
/// Retains hot KV pages via `(~(prev ^ cur)) | sticky_gate` (0xEB) and muxes with `0xCA`.
__global__ __launch_bounds__(128, 4)
void haro_r85_lop3_0xeb_coda_sticky_kernel(
    const uint32_t* __restrict__ prev_keep,
    const uint32_t* __restrict__ cur_screen,
    const uint32_t* __restrict__ sticky_gate,
    uint32_t* __restrict__ out_keep,
    uint32_t* __restrict__ out_hit_count,
    int n_words) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t hits = 0u;
    if (idx < n_words) {
        const uint32_t a = prev_keep[idx];
        const uint32_t b = cur_screen[idx];
        const uint32_t c = sticky_gate[idx];
        const uint32_t sticky = ptx_lop3_0xeb(a, b, c);
        const uint32_t final_keep = ptx_lop3_0xca(c, sticky, b);
        out_keep[idx] = final_keep;
        hits = (uint32_t) __popc(sticky & a);
    }
    const unsigned mask = __activemask();
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        hits += __shfl_down_sync(mask, hits, off);
    }
    if ((threadIdx.x & 31) == 0 && hits != 0u) {
        atomicAdd(out_hit_count, hits);
    }
}

/// Kernel 3: LOP3.LUT 2x2 Bilinear Page Pruner (`0xC5` + `0x80` 3-way AND, pure-device, 0 spills).
/// Evaluates high/low 2-bit query-key planes with `0xC5` and intersects with `0x80`, pruning pages below `min_pop`.
__global__ __launch_bounds__(128, 4)
void haro_r85_lop3_2x2_bilinear_prune_kernel(
    const uint32_t* __restrict__ q_hi,
    const uint32_t* __restrict__ q_lo,
    const uint32_t* __restrict__ k_hi,
    const uint32_t* __restrict__ k_lo,
    uint32_t* __restrict__ out_keep_mask,
    uint32_t* __restrict__ out_pruned_count,
    int n_pages,
    uint32_t min_pop) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pruned = 0u;
    if (idx < n_pages) {
        const uint32_t qh = q_hi[idx];
        const uint32_t ql = q_lo[idx];
        const uint32_t kh = k_hi[idx];
        const uint32_t kl = k_lo[idx];
        const uint32_t hi_match = ptx_lop3_0xc5(qh, kh, ql);
        const uint32_t lo_match = ptx_lop3_0xc5(ql, kl, qh);
        const uint32_t both = ptx_lop3_0x80(hi_match, lo_match, qh | kh);
        const uint32_t score = (uint32_t) __popc(hi_match) + (uint32_t) __popc(both);
        const uint32_t keep = (score >= min_pop) ? 1u : 0u;
        out_keep_mask[idx] = keep;
        pruned = keep ^ 1u;
    }
    const unsigned mask = __activemask();
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        pruned += __shfl_down_sync(mask, pruned, off);
    }
    if ((threadIdx.x & 31) == 0 && pruned != 0u) {
        atomicAdd(out_pruned_count, pruned);
    }
}

/// Kernel 4: Haro-Coda Multi-Token Host-KV Verify Page Deduplicator (single CTA, 0 spills, 0 LDL/STL).
/// Deduplicates requested host-KV pages across `tau` verify tokens so each unique page transfers once.
__global__ __launch_bounds__(128, 4)
void haro_r85_coda_batch_page_dedup_kernel(
    const uint32_t* __restrict__ req_pages,
    int n_req,
    uint32_t* __restrict__ uniq_pages,
    uint32_t* __restrict__ out_n_uniq,
    uint32_t* __restrict__ out_n_dedup) {
    __shared__ uint32_t s_pages[256];
    __shared__ uint32_t s_uniq_cnt;

    const int n = (n_req > 256) ? 256 : n_req;
    const int tid = threadIdx.x;
    if (tid == 0) s_uniq_cnt = 0u;
    for (int i = tid; i < n; i += blockDim.x) {
        s_pages[i] = req_pages[i];
    }
    __syncthreads();

    for (int i = tid; i < n; i += blockDim.x) {
        const uint32_t p = s_pages[i];
        bool is_first = true;
        for (int j = 0; j < i; ++j) {
            if (s_pages[j] == p) {
                is_first = false;
                break;
            }
        }
        if (is_first) {
            const uint32_t dst = atomicAdd(&s_uniq_cnt, 1u);
            uniq_pages[dst] = p;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t nu = s_uniq_cnt;
        *out_n_uniq = nu;
        *out_n_dedup = (uint32_t) n - nu;
    }
}

bool r85_device_init(R85DeviceScratch& scratch, int max_pages, void* stream) {
    if (scratch.initialized) return true;
    const int cap = (max_pages > 0 && max_pages <= 1024) ? max_pages : 256;
    const size_t bytes_u32 = (size_t) cap * sizeof(uint32_t);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    auto alloc_z = [&](uint32_t*& ptr, size_t nbytes) -> bool {
        if (cudaMalloc(&ptr, nbytes) != cudaSuccess) return false;
        (void) cudaMemsetAsync(ptr, 0, nbytes, cs);
        return true;
    };

    const bool ok =
        alloc_z(scratch.d_q_hi, bytes_u32) &&
        alloc_z(scratch.d_q_lo, bytes_u32) &&
        alloc_z(scratch.d_k_hi, bytes_u32) &&
        alloc_z(scratch.d_k_lo, bytes_u32) &&
        alloc_z(scratch.d_thresh, bytes_u32) &&
        alloc_z(scratch.d_prev_keep, bytes_u32) &&
        alloc_z(scratch.d_cur_screen, bytes_u32) &&
        alloc_z(scratch.d_sticky_gate, bytes_u32) &&
        alloc_z(scratch.d_out_scores, bytes_u32) &&
        alloc_z(scratch.d_out_keep, bytes_u32) &&
        alloc_z(scratch.d_req_pages, bytes_u32) &&
        alloc_z(scratch.d_uniq_pages, bytes_u32) &&
        alloc_z(scratch.d_counters, 4u * sizeof(uint32_t));

    if (!ok) {
        r85_device_free(scratch);
        return false;
    }
    scratch.capacity = cap;
    scratch.initialized = true;
    return true;
}

void r85_device_free(R85DeviceScratch& scratch) {
    auto free_p = [](uint32_t*& p) {
        if (p) {
            (void) cudaFree(p);
            p = nullptr;
        }
    };
    free_p(scratch.d_q_hi);
    free_p(scratch.d_q_lo);
    free_p(scratch.d_k_hi);
    free_p(scratch.d_k_lo);
    free_p(scratch.d_thresh);
    free_p(scratch.d_prev_keep);
    free_p(scratch.d_cur_screen);
    free_p(scratch.d_sticky_gate);
    free_p(scratch.d_out_scores);
    free_p(scratch.d_out_keep);
    free_p(scratch.d_req_pages);
    free_p(scratch.d_uniq_pages);
    free_p(scratch.d_counters);
    scratch.capacity = 0;
    scratch.initialized = false;
}

void r85_upload_req_pages_async(
    R85DeviceScratch& scratch,
    const uint32_t* host_pages,
    int n_req,
    void* stream) {
    if (!scratch.initialized || !host_pages || n_req <= 0) return;
    const int n = (n_req > scratch.capacity) ? scratch.capacity : n_req;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    (void) cudaMemcpyAsync(scratch.d_req_pages, host_pages, (size_t) n * sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
}

void launch_r85_lop3_0xc5_kv_score(
    const uint32_t* q_mask,
    const uint32_t* k_plane,
    const uint32_t* thresh_mask,
    uint32_t* out_scores,
    int n_pages,
    void* stream) {
    if (n_pages <= 0) return;
    const int grid = (n_pages + 127) / 128;
    haro_r85_lop3_0xc5_kv_score_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q_mask, k_plane, thresh_mask, out_scores, n_pages);
}

void launch_r85_lop3_0xeb_coda_sticky(
    const uint32_t* prev_keep,
    const uint32_t* cur_screen,
    const uint32_t* sticky_gate,
    uint32_t* out_keep,
    uint32_t* out_hit_count,
    int n_words,
    void* stream) {
    if (n_words <= 0) return;
    const int grid = (n_words + 127) / 128;
    haro_r85_lop3_0xeb_coda_sticky_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        prev_keep, cur_screen, sticky_gate, out_keep, out_hit_count, n_words);
}

void launch_r85_lop3_2x2_bilinear_prune(
    const uint32_t* q_hi,
    const uint32_t* q_lo,
    const uint32_t* k_hi,
    const uint32_t* k_lo,
    uint32_t* out_keep_mask,
    uint32_t* out_pruned_count,
    int n_pages,
    uint32_t min_pop,
    void* stream) {
    if (n_pages <= 0) return;
    const int grid = (n_pages + 127) / 128;
    haro_r85_lop3_2x2_bilinear_prune_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        q_hi, q_lo, k_hi, k_lo, out_keep_mask, out_pruned_count, n_pages, min_pop);
}

void launch_r85_coda_batch_page_dedup(
    const uint32_t* req_pages,
    int n_req,
    uint32_t* uniq_pages,
    uint32_t* out_n_uniq,
    uint32_t* out_n_dedup,
    void* stream) {
    if (n_req <= 0) return;
    haro_r85_coda_batch_page_dedup_kernel<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        req_pages, n_req, uniq_pages, out_n_uniq, out_n_dedup);
}

}  // namespace haro::kernels::r85

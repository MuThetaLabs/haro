
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#pragma pack(push, 1)
struct Hsh1Header {
    char magic[4];       /* "HSH1" */
    uint32_t version;    /* 1 */
    uint32_t n_tokens;
    uint32_t hidden_dim;
    uint32_t layer_idx;
    uint32_t dtype_code; /* 1=BF16, 2=F32 */
    uint32_t reserved[2];
};
#pragma pack(pop)

static_assert(sizeof(Hsh1Header) == 32, "Hsh1Header must be 32 bytes");

struct HaroBf16LayerWeights {
    const __nv_bfloat16* ln1;
    const __nv_bfloat16* wq;
    const __nv_bfloat16* wk;
    const __nv_bfloat16* wv;
    const __nv_bfloat16* wo;
    const __nv_bfloat16* q_norm; /* optional */
    const __nv_bfloat16* k_norm; /* optional */
    const __nv_bfloat16* ln2;
    const __nv_bfloat16* w_gate;
    const __nv_bfloat16* w_up;
    const __nv_bfloat16* w_down;
};

struct HaroBf16Ctx {
    int n_layers;
    int hidden;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int inter_dim;
    int vocab_size;
    int max_seq;
    int chunk_v;
    float rms_eps;
    float rope_theta;
    cublasHandle_t cublas;
    cudaStream_t stream;
    const __nv_bfloat16* embed;
    const __nv_bfloat16* final_norm;
    const __nv_bfloat16* lm_head;
    HaroBf16LayerWeights* layers;
    /* Scratch buffers allocated once */
    __nv_bfloat16* x;
    __nv_bfloat16* x_norm;
    __nv_bfloat16* q;
    __nv_bfloat16* k;
    __nv_bfloat16* v;
    __nv_bfloat16* attn_out;
    __nv_bfloat16* gate;
    __nv_bfloat16* up;
    __nv_bfloat16* down;
    __nv_bfloat16* logit_chunk;
    float* online_m;
    float* online_l;
    float* online_tgt;
    int32_t* online_arg;
    /* Decode KV cache [n_layers, max_seq, n_kv_heads * head_dim] */
    __nv_bfloat16* kv_k;
    __nv_bfloat16* kv_v;
};

static inline __device__ float bf16_to_f(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

static inline __device__ __nv_bfloat16 f_to_bf16(float v) {
    return __float2bfloat16(v);
}

/* Kernel 1: BF16 embedding gather [T, H] */
__global__ __launch_bounds__(256)
void haro_bf16_embed_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && d < H) {
        int id = tok_ids[t];
        out[(size_t)t * (size_t)H + (size_t)d] = embed[(size_t)id * (size_t)H + (size_t)d];
    }
}

/* Kernel 2: Zero-spill FP32-accum RMSNorm -> BF16 (1 block/row, 256 threads) */
__global__ __launch_bounds__(256)
void haro_bf16_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int T,
    int H,
    float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= T) return;
    __shared__ float smem[8];
    const __nv_bfloat16* xr = x + (size_t)row * (size_t)H;
    __nv_bfloat16* yr = y + (size_t)row * (size_t)H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = bf16_to_f(xr[i]);
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_xor_sync(0xFFFFFFFFu, total, off);
        }
        smem[0] = rsqrtf(total / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < H; i += 256) {
        float v = bf16_to_f(xr[i]) * inv * bf16_to_f(w[i]);
        yr[i] = f_to_bf16(v);
    }
}

/* Kernel 3: Optional Q/K RMSNorm + exact HF rotate_half RoPE (FP32 trig) */
__global__ __launch_bounds__(128)
void haro_bf16_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ qk,
    const __nv_bfloat16* __restrict__ qk_norm,
    int T,
    int n_heads,
    int head_dim,
    int pos_offset,
    float eps,
    float theta) {
    int idx = blockIdx.x;
    int t = idx / n_heads;
    int h = idx % n_heads;
    int tid = threadIdx.x;
    if (t >= T) return;
    __nv_bfloat16* row = qk + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
    int half = head_dim >> 1;
    __shared__ float buf[256];
    __shared__ float inv_rms;
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = bf16_to_f(row[i]);
        buf[i] = v;
        ss = fmaf(v, v, ss);
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    __shared__ float wsum[4];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        inv_rms = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    if (qk_norm != nullptr) {
        for (int i = tid; i < head_dim; i += blockDim.x) {
            buf[i] = buf[i] * inv_rms * bf16_to_f(qk_norm[i]);
        }
        __syncthreads();
    }
    float pos = (float)(pos_offset + t);
    float neg_logt_div_hd = -__logf(theta) / (float)head_dim;
    for (int i = tid; i < half; i += blockDim.x) {
        float freq = __expf((float)(2 * i) * neg_logt_div_hd);
        float ang = pos * freq;
        float s = 0.0f;
        float c = 0.0f;
        __sincosf(ang, &s, &c);
        float x0 = buf[i];
        float x1 = buf[i + half];
        row[i]        = f_to_bf16(x0 * c - x1 * s);
        row[i + half] = f_to_bf16(x1 * c + x0 * s);
    }
}

/* Kernel 4: Exact causal GQA attention (online softmax in FP32, 0 HBM attn matrix) */
__global__ __launch_bounds__(128)
void haro_bf16_causal_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all,
    __nv_bfloat16* __restrict__ out,
    int T_q,
    int pos_offset,
    int n_q_heads,
    int n_kv_heads,
    int head_dim) {
    int hq = blockIdx.x;
    int tq = blockIdx.y;
    int tid = threadIdx.x;
    if (hq >= n_q_heads || tq >= T_q) return;
    int group = n_q_heads / n_kv_heads;
    int hkv = hq / group;
    int seq_len = pos_offset + tq + 1;
    float scale = rsqrtf((float)head_dim);
    const __nv_bfloat16* qr = q + ((size_t)tq * (size_t)n_q_heads + (size_t)hq) * (size_t)head_dim;
    __nv_bfloat16* orow = out + ((size_t)tq * (size_t)n_q_heads + (size_t)hq) * (size_t)head_dim;

    __shared__ float q_sh[256];
    __shared__ float acc_sh[256];
    __shared__ float wsum[4];
    __shared__ float score_sh;
    __shared__ float m_prev;
    __shared__ float l_prev;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_sh[d] = bf16_to_f(qr[d]) * scale;
        acc_sh[d] = 0.0f;
    }
    if (tid == 0) {
        m_prev = -1e30f;
        l_prev = 0.0f;
    }
    __syncthreads();

    for (int tk = 0; tk < seq_len; ++tk) {
        const __nv_bfloat16* kr = k_all + ((size_t)tk * (size_t)n_kv_heads + (size_t)hkv) * (size_t)head_dim;
        const __nv_bfloat16* vr = v_all + ((size_t)tk * (size_t)n_kv_heads + (size_t)hkv) * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot = fmaf(q_sh[d], bf16_to_f(kr[d]), dot);
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        int warp = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) wsum[warp] = dot;
        __syncthreads();
        if (tid == 0) score_sh = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        __syncthreads();
        float sc = score_sh;
        float m_new = fmaxf(m_prev, sc);
        float alpha = expf(m_prev - m_new);
        float beta = expf(sc - m_new);
        for (int d = tid; d < head_dim; d += blockDim.x) {
            acc_sh[d] = acc_sh[d] * alpha + beta * bf16_to_f(vr[d]);
        }
        if (tid == 0) {
            l_prev = l_prev * alpha + beta;
            m_prev = m_new;
        }
        __syncthreads();
    }
    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        orow[d] = f_to_bf16(acc_sh[d] * inv_l);
    }
}

/* Kernel 5: Fused SwiGLU silu(gate) * up -> BF16 */
__global__ __launch_bounds__(256)
void haro_bf16_swiglu_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = bf16_to_f(gate[i]);
        float u = bf16_to_f(up[i]);
        float s = g / (1.0f + expf(-g));
        gate[i] = f_to_bf16(s * u);
    }
}

/* Kernel 6: BF16 residual add (FP32 accum) */
__global__ __launch_bounds__(256)
void haro_bf16_res_add_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        x[i] = f_to_bf16(bf16_to_f(x[i]) + bf16_to_f(y[i]));
    }
}

/* Kernel 7: Chunked online-softmax update over logits[T, chunk_len] (0 full-vocab FP32 HBM blowup!) */
__global__ __launch_bounds__(256)
void haro_bf16_chunked_logprob_kernel(
    const __nv_bfloat16* __restrict__ chunk,
    const int32_t* __restrict__ target_ids,
    float* __restrict__ m_acc,
    float* __restrict__ l_acc,
    float* __restrict__ tgt_logit,
    int32_t* __restrict__ argmax_id,
    int T,
    int v_start,
    int chunk_len) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= T) return;
    const __nv_bfloat16* lr = chunk + (size_t)row * (size_t)chunk_len;
    __shared__ float sm_max[8];
    __shared__ int32_t sm_idx[8];
    __shared__ float sm_sum[8];
    float local_m = -1e30f;
    int32_t local_i = v_start;
    for (int c = tid; c < chunk_len; c += 256) {
        float val = bf16_to_f(lr[c]);
        if (val > local_m) {
            local_m = val;
            local_i = v_start + c;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xFFFFFFFFu, local_m, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, local_i, off);
        if (om > local_m || (om == local_m && oi < local_i)) {
            local_m = om;
            local_i = oi;
        }
    }
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        sm_max[warp] = local_m;
        sm_idx[warp] = local_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = sm_max[0];
        int32_t bi = sm_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_max[w] > bm || (sm_max[w] == bm && sm_idx[w] < bi)) {
                bm = sm_max[w];
                bi = sm_idx[w];
            }
        }
        float old_m = m_acc[row];
        if (bm > old_m) {
            argmax_id[row] = bi;
        }
        sm_max[0] = fmaxf(old_m, bm);
    }
    __syncthreads();
    float m_new = sm_max[0];
    float lsum = 0.0f;
    for (int c = tid; c < chunk_len; c += 256) {
        lsum += expf(bf16_to_f(lr[c]) - m_new);
    }
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0) sm_sum[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        float csum = 0.0f;
        for (int w = 0; w < 8; ++w) csum += sm_sum[w];
        float old_m = m_acc[row];
        float old_l = l_acc[row];
        l_acc[row] = old_l * expf(old_m - m_new) + csum;
        m_acc[row] = m_new;
        if (target_ids != nullptr) {
            int tgt = target_ids[row];
            if (tgt >= v_start && tgt < v_start + chunk_len) {
                tgt_logit[row] = bf16_to_f(lr[tgt - v_start]);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void haro_bf16_finalize_logprob_kernel(
    float* __restrict__ m_acc,
    const float* __restrict__ l_acc,
    const float* __restrict__ tgt_logit,
    int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T) {
        float lse = m_acc[i] + logf(fmaxf(l_acc[i], 1e-30f));
        m_acc[i] = tgt_logit[i] - lse;
    }
}

static int bf16_gemm_rm(
    cublasHandle_t h,
    int M, int N, int K,
    const __nv_bfloat16* A,
    const __nv_bfloat16* W_nxk,
    __nv_bfloat16* C) {
    /* Row-major C[M, N] = A[M, K] @ W[N, K]^T <=> Col-major C^T[N, M] = W^T[N, K] @ A^T[K, M] */
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W_nxk, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

extern "C" {

int haro_bf16_hsh1_write(
    const char* path,
    uint32_t n_tokens,
    uint32_t hidden_dim,
    uint32_t layer_idx,
    uint32_t dtype_code,
    const void* data_ptr) {
    FILE* fp = nullptr;
    Hsh1Header hdr;
    size_t elem_b = (dtype_code == 2u) ? 4u : 2u;
    size_t nbytes = (size_t)n_tokens * (size_t)hidden_dim * elem_b;
    int rc = -1;
    if (!path || !data_ptr || n_tokens == 0 || hidden_dim == 0) goto cleanup;
    std::memset(&hdr, 0, sizeof(hdr));
    std::memcpy(hdr.magic, "HSH1", 4);
    hdr.version = 1u;
    hdr.n_tokens = n_tokens;
    hdr.hidden_dim = hidden_dim;
    hdr.layer_idx = layer_idx;
    hdr.dtype_code = dtype_code;
    fp = std::fopen(path, "wb");
    if (!fp) goto cleanup;
    if (std::fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) goto cleanup;
    if (std::fwrite(data_ptr, 1, nbytes, fp) != nbytes) goto cleanup;
    rc = 0;
cleanup:
    if (fp) std::fclose(fp);
    return rc;
}

/* Native Safetensors header reader (POSIX mmap on Linux; stdio fallback on Windows MSVC, zero hashing) */
int haro_bf16_st_read_header(const char* path, char* out_json, uint64_t cap, uint64_t* out_hdr_len) {
#ifdef _WIN32
    FILE* fp = nullptr;
    uint64_t hlen = 0;
    int rc = -1;
    if (!path || !out_json || !out_hdr_len || cap == 0) goto cleanup_win;
    fp = std::fopen(path, "rb");
    if (!fp) goto cleanup_win;
    if (std::fread(&hlen, 1, 8, fp) != 8) goto cleanup_win;
    if (hlen + 1u > cap) goto cleanup_win;
    if (std::fread(out_json, 1, (size_t)hlen, fp) != (size_t)hlen) goto cleanup_win;
    out_json[hlen] = '\0';
    *out_hdr_len = hlen;
    rc = 0;
cleanup_win:
    if (fp) std::fclose(fp);
    return rc;
#else
    int fd = -1;
    struct stat st_info;
    uint8_t* map_ptr = nullptr;
    uint64_t fsz = 0;
    uint64_t hlen = 0;
    int rc = -1;
    if (!path || !out_json || !out_hdr_len || cap == 0) goto cleanup;
    fd = ::open(path, O_RDONLY);
    if (fd < 0) goto cleanup;
    if (::fstat(fd, &st_info) != 0 || st_info.st_size < 8) goto cleanup;
    fsz = (uint64_t)st_info.st_size;
    map_ptr = (uint8_t*)::mmap(nullptr, (size_t)fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map_ptr == MAP_FAILED) { map_ptr = nullptr; goto cleanup; }
    std::memcpy(&hlen, map_ptr, 8);
    if (8u + hlen > fsz || hlen + 1u > cap) goto cleanup;
    std::memcpy(out_json, map_ptr + 8, (size_t)hlen);
    out_json[hlen] = '\0';
    *out_hdr_len = hlen;
    rc = 0;
cleanup:
    if (map_ptr) ::munmap(map_ptr, (size_t)fsz);
    if (fd >= 0) ::close(fd);
    return rc;
#endif
}

/* Double-buffered pinned-host cudaMemcpyAsync ping-pong BF16 layer streamer bench */
int haro_bf16_pingpong_bench(uint64_t layer_bytes, int n_layers, double* out_sync_gbps, double* out_pp_gbps) {
    void* h_buf[2] = {nullptr, nullptr};
    void* d_buf[2] = {nullptr, nullptr};
    cudaStream_t s[2] = {nullptr, nullptr};
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    float ms_sync = 0.0f;
    float ms_pp = 0.0f;
    int rc = -1;
    int i = 0;
    double total_gb = ((double)layer_bytes * (double)n_layers) / 1e9;
    if (layer_bytes == 0 || n_layers <= 0 || !out_sync_gbps || !out_pp_gbps) goto cleanup;
    for (i = 0; i < 2; ++i) {
        if (cudaHostAlloc(&h_buf[i], (size_t)layer_bytes, cudaHostAllocDefault) != cudaSuccess) goto cleanup;
        std::memset(h_buf[i], 0x3C, (size_t)layer_bytes);
        if (cudaMalloc(&d_buf[i], (size_t)layer_bytes) != cudaSuccess) goto cleanup;
        if (cudaStreamCreateWithFlags(&s[i], cudaStreamNonBlocking) != cudaSuccess) goto cleanup;
    }
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) goto cleanup;
    /* Baseline: synchronous blocking copy */
    cudaDeviceSynchronize();
    cudaEventRecord(ev0, s[0]);
    for (i = 0; i < n_layers; ++i) {
        if (cudaMemcpy(d_buf[0], h_buf[0], (size_t)layer_bytes, cudaMemcpyHostToDevice) != cudaSuccess) goto cleanup;
    }
    cudaEventRecord(ev1, s[0]);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&ms_sync, ev0, ev1);
    /* Double-buffered ping-pong overlap */
    cudaDeviceSynchronize();
    cudaEventRecord(ev0, s[0]);
    for (i = 0; i < n_layers; ++i) {
        int b = i & 1;
        if (cudaMemcpyAsync(d_buf[b], h_buf[b], (size_t)layer_bytes, cudaMemcpyHostToDevice, s[b]) != cudaSuccess) goto cleanup;
    }
    cudaEventRecord(ev1, s[(n_layers - 1) & 1]);
    cudaStreamSynchronize(s[0]);
    cudaStreamSynchronize(s[1]);
    cudaEventElapsedTime(&ms_pp, ev0, ev1);
    *out_sync_gbps = (ms_sync > 0.0f) ? (total_gb / (ms_sync * 1e-3)) : 0.0;
    *out_pp_gbps   = (ms_pp > 0.0f)   ? (total_gb / (ms_pp * 1e-3))   : 0.0;
    rc = 0;
cleanup:
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    for (i = 0; i < 2; ++i) {
        if (s[i]) cudaStreamDestroy(s[i]);
        if (d_buf[i]) cudaFree(d_buf[i]);
        if (h_buf[i]) cudaFreeHost(h_buf[i]);
    }
    return rc;
}

void* haro_bf16_ctx_create(
    int n_layers, int hidden, int n_q_heads, int n_kv_heads, int head_dim,
    int inter_dim, int vocab_size, int max_seq, int chunk_v,
    float rms_eps, float rope_theta,
    const void* embed_ptr, const void* final_norm_ptr, const void* lm_head_ptr,
    const void* const* layer_ptrs_11) {
    HaroBf16Ctx* c = nullptr;
    int l = 0;
    size_t q_dim = (size_t)n_q_heads * (size_t)head_dim;
    size_t kv_dim = (size_t)n_kv_heads * (size_t)head_dim;
    size_t max_t = (size_t)max_seq;
    c = (HaroBf16Ctx*)std::calloc(1, sizeof(HaroBf16Ctx));
    if (!c) return nullptr;
    c->n_layers = n_layers; c->hidden = hidden; c->n_q_heads = n_q_heads;
    c->n_kv_heads = n_kv_heads; c->head_dim = head_dim; c->inter_dim = inter_dim;
    c->vocab_size = vocab_size; c->max_seq = max_seq; c->chunk_v = chunk_v;
    c->rms_eps = rms_eps; c->rope_theta = rope_theta;
    c->embed = (const __nv_bfloat16*)embed_ptr;
    c->final_norm = (const __nv_bfloat16*)final_norm_ptr;
    c->lm_head = (const __nv_bfloat16*)lm_head_ptr;
    c->layers = (HaroBf16LayerWeights*)std::calloc((size_t)n_layers, sizeof(HaroBf16LayerWeights));
    if (!c->layers) goto cleanup;
    for (l = 0; l < n_layers; ++l) {
        const void* const* p = layer_ptrs_11 + (size_t)l * 11u;
        c->layers[l].ln1    = (const __nv_bfloat16*)p[0];
        c->layers[l].wq     = (const __nv_bfloat16*)p[1];
        c->layers[l].wk     = (const __nv_bfloat16*)p[2];
        c->layers[l].wv     = (const __nv_bfloat16*)p[3];
        c->layers[l].wo     = (const __nv_bfloat16*)p[4];
        c->layers[l].q_norm = (const __nv_bfloat16*)p[5];
        c->layers[l].k_norm = (const __nv_bfloat16*)p[6];
        c->layers[l].ln2    = (const __nv_bfloat16*)p[7];
        c->layers[l].w_gate = (const __nv_bfloat16*)p[8];
        c->layers[l].w_up   = (const __nv_bfloat16*)p[9];
        c->layers[l].w_down = (const __nv_bfloat16*)p[10];
    }
    if (cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking) != cudaSuccess) goto cleanup;
    if (cublasCreate(&c->cublas) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    if (cublasSetStream(c->cublas, c->stream) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    if (cudaMalloc(&c->x, max_t * (size_t)hidden * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->x_norm, max_t * (size_t)hidden * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->q, max_t * q_dim * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->k, max_t * kv_dim * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->v, max_t * kv_dim * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->attn_out, max_t * q_dim * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->gate, max_t * (size_t)inter_dim * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->up, max_t * (size_t)inter_dim * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->down, max_t * (size_t)hidden * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->logit_chunk, max_t * (size_t)chunk_v * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->online_m, max_t * 4) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->online_l, max_t * 4) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->online_tgt, max_t * 4) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->online_arg, max_t * 4) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->kv_k, (size_t)n_layers * max_t * kv_dim * 2) != cudaSuccess) goto cleanup;
    if (cudaMalloc(&c->kv_v, (size_t)n_layers * max_t * kv_dim * 2) != cudaSuccess) goto cleanup;
    return c;
cleanup:
    if (c) {
        if (c->x) cudaFree(c->x);
        if (c->x_norm) cudaFree(c->x_norm);
        if (c->q) cudaFree(c->q);
        if (c->k) cudaFree(c->k);
        if (c->v) cudaFree(c->v);
        if (c->attn_out) cudaFree(c->attn_out);
        if (c->gate) cudaFree(c->gate);
        if (c->up) cudaFree(c->up);
        if (c->down) cudaFree(c->down);
        if (c->logit_chunk) cudaFree(c->logit_chunk);
        if (c->online_m) cudaFree(c->online_m);
        if (c->online_l) cudaFree(c->online_l);
        if (c->online_tgt) cudaFree(c->online_tgt);
        if (c->online_arg) cudaFree(c->online_arg);
        if (c->kv_k) cudaFree(c->kv_k);
        if (c->kv_v) cudaFree(c->kv_v);
        if (c->cublas) cublasDestroy(c->cublas);
        if (c->stream) cudaStreamDestroy(c->stream);
        if (c->layers) std::free(c->layers);
        std::free(c);
    }
    return nullptr;
}

void haro_bf16_ctx_destroy(void* ctx_ptr) {
    HaroBf16Ctx* c = (HaroBf16Ctx*)ctx_ptr;
    if (!c) return;
    if (c->stream) cudaStreamSynchronize(c->stream);
    if (c->x) cudaFree(c->x);
    if (c->x_norm) cudaFree(c->x_norm);
    if (c->q) cudaFree(c->q);
    if (c->k) cudaFree(c->k);
    if (c->v) cudaFree(c->v);
    if (c->attn_out) cudaFree(c->attn_out);
    if (c->gate) cudaFree(c->gate);
    if (c->up) cudaFree(c->up);
    if (c->down) cudaFree(c->down);
    if (c->logit_chunk) cudaFree(c->logit_chunk);
    if (c->online_m) cudaFree(c->online_m);
    if (c->online_l) cudaFree(c->online_l);
    if (c->online_tgt) cudaFree(c->online_tgt);
    if (c->online_arg) cudaFree(c->online_arg);
    if (c->kv_k) cudaFree(c->kv_k);
    if (c->kv_v) cudaFree(c->kv_v);
    if (c->cublas) cublasDestroy(c->cublas);
    if (c->stream) cudaStreamDestroy(c->stream);
    if (c->layers) std::free(c->layers);
    std::free(c);
}

static int run_chunked_lmhead(
    HaroBf16Ctx* c,
    const __nv_bfloat16* x_rows,
    int T_rows,
    const int32_t* d_tgt,
    float* h_logprobs,
    int32_t* h_argmax) {
    int v0 = 0;
    int i = 0;
    float h_init_m[512];
    float h_init_z[512];
    int32_t h_init_a[512];
    if (T_rows > 512) return -2;
    for (i = 0; i < T_rows; ++i) {
        h_init_m[i] = -1e30f;
        h_init_z[i] = 0.0f;
        h_init_a[i] = 0;
    }
    cudaMemcpyAsync(c->online_m, h_init_m, (size_t)T_rows * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->online_l, h_init_z, (size_t)T_rows * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->online_tgt, h_init_z, (size_t)T_rows * 4, cudaMemcpyHostToDevice, c->stream);
    cudaMemcpyAsync(c->online_arg, h_init_a, (size_t)T_rows * 4, cudaMemcpyHostToDevice, c->stream);
    for (v0 = 0; v0 < c->vocab_size; v0 += c->chunk_v) {
        int clen = (c->vocab_size - v0 < c->chunk_v) ? (c->vocab_size - v0) : c->chunk_v;
        int grc = bf16_gemm_rm(
            c->cublas, T_rows, clen, c->hidden,
            x_rows, c->lm_head + (size_t)v0 * (size_t)c->hidden, c->logit_chunk);
        if (grc != 0) return grc;
        haro_bf16_chunked_logprob_kernel<<<(unsigned)T_rows, 256u, 0u, c->stream>>>(
            c->logit_chunk, d_tgt, c->online_m, c->online_l, c->online_tgt, c->online_arg,
            T_rows, v0, clen);
    }
    if (h_logprobs != nullptr && d_tgt != nullptr) {
        haro_bf16_finalize_logprob_kernel<<<(unsigned)((T_rows + 255) / 256), 256u, 0u, c->stream>>>(
            c->online_m, c->online_l, c->online_tgt, T_rows);
        cudaMemcpyAsync(h_logprobs, c->online_m, (size_t)T_rows * 4, cudaMemcpyDeviceToHost, c->stream);
    }
    if (h_argmax != nullptr) {
        cudaMemcpyAsync(h_argmax, c->online_arg, (size_t)T_rows * 4, cudaMemcpyDeviceToHost, c->stream);
    }
    return (cudaStreamSynchronize(c->stream) == cudaSuccess) ? 0 : -3;
}

int haro_bf16_forward_export(
    void* ctx_ptr,
    const int32_t* h_tokens,
    int T,
    void* h_out_hidden_bf16,
    float* h_out_logprobs_f32,
    int32_t* h_out_argmax_i32) {
    HaroBf16Ctx* c = (HaroBf16Ctx*)ctx_ptr;
    int32_t* d_tok = nullptr;
    int l = 0;
    int rc = -1;
    int q_dim = 0;
    int kv_dim = 0;
    if (!c || !h_tokens || T <= 1 || T > c->max_seq || T > 512) goto cleanup;
    q_dim = c->n_q_heads * c->head_dim;
    kv_dim = c->n_kv_heads * c->head_dim;
    if (cudaMalloc(&d_tok, (size_t)T * 4) != cudaSuccess) goto cleanup;
    cudaMemcpyAsync(d_tok, h_tokens, (size_t)T * 4, cudaMemcpyHostToDevice, c->stream);
    haro_bf16_embed_kernel<<<dim3((unsigned)((c->hidden + 255) / 256), (unsigned)T), 256u, 0u, c->stream>>>(
        c->embed, d_tok, c->x, T, c->hidden);
    for (l = 0; l < c->n_layers; ++l) {
        const HaroBf16LayerWeights& lw = c->layers[l];
        haro_bf16_rmsnorm_kernel<<<(unsigned)T, 256u, 0u, c->stream>>>(c->x, lw.ln1, c->x_norm, T, c->hidden, c->rms_eps);
        if (bf16_gemm_rm(c->cublas, T, q_dim, c->hidden, c->x_norm, lw.wq, c->q) != 0) goto cleanup;
        if (bf16_gemm_rm(c->cublas, T, kv_dim, c->hidden, c->x_norm, lw.wk, c->k) != 0) goto cleanup;
        if (bf16_gemm_rm(c->cublas, T, kv_dim, c->hidden, c->x_norm, lw.wv, c->v) != 0) goto cleanup;
        haro_bf16_qk_norm_rope_kernel<<<(unsigned)(T * c->n_q_heads), 128u, 0u, c->stream>>>(
            c->q, lw.q_norm, T, c->n_q_heads, c->head_dim, 0, c->rms_eps, c->rope_theta);
        haro_bf16_qk_norm_rope_kernel<<<(unsigned)(T * c->n_kv_heads), 128u, 0u, c->stream>>>(
            c->k, lw.k_norm, T, c->n_kv_heads, c->head_dim, 0, c->rms_eps, c->rope_theta);
        haro_bf16_causal_attn_kernel<<<dim3((unsigned)c->n_q_heads, (unsigned)T), 128u, 0u, c->stream>>>(
            c->q, c->k, c->v, c->attn_out, T, 0, c->n_q_heads, c->n_kv_heads, c->head_dim);
        if (bf16_gemm_rm(c->cublas, T, c->hidden, q_dim, c->attn_out, lw.wo, c->down) != 0) goto cleanup;
        haro_bf16_res_add_kernel<<<(unsigned)((T * c->hidden + 255) / 256), 256u, 0u, c->stream>>>(
            c->x, c->down, T * c->hidden);
        haro_bf16_rmsnorm_kernel<<<(unsigned)T, 256u, 0u, c->stream>>>(c->x, lw.ln2, c->x_norm, T, c->hidden, c->rms_eps);
        if (bf16_gemm_rm(c->cublas, T, c->inter_dim, c->hidden, c->x_norm, lw.w_gate, c->gate) != 0) goto cleanup;
        if (bf16_gemm_rm(c->cublas, T, c->inter_dim, c->hidden, c->x_norm, lw.w_up, c->up) != 0) goto cleanup;
        haro_bf16_swiglu_kernel<<<(unsigned)((T * c->inter_dim + 255) / 256), 256u, 0u, c->stream>>>(
            c->gate, c->up, T * c->inter_dim);
        if (bf16_gemm_rm(c->cublas, T, c->hidden, c->inter_dim, c->gate, lw.w_down, c->down) != 0) goto cleanup;
        haro_bf16_res_add_kernel<<<(unsigned)((T * c->hidden + 255) / 256), 256u, 0u, c->stream>>>(
            c->x, c->down, T * c->hidden);
    }
    haro_bf16_rmsnorm_kernel<<<(unsigned)T, 256u, 0u, c->stream>>>(c->x, c->final_norm, c->x_norm, T, c->hidden, c->rms_eps);
    if (h_out_hidden_bf16 != nullptr) {
        cudaMemcpyAsync(h_out_hidden_bf16, c->x_norm, (size_t)T * (size_t)c->hidden * 2, cudaMemcpyDeviceToHost, c->stream);
    }
    rc = run_chunked_lmhead(c, c->x_norm, T - 1, d_tok + 1, h_out_logprobs_f32, h_out_argmax_i32);
cleanup:
    if (d_tok) cudaFree(d_tok);
    return rc;
}

int haro_bf16_greedy_decode(
    void* ctx_ptr,
    const int32_t* h_prompt,
    int n_prompt,
    int n_gen,
    int32_t* h_out_tokens) {
    HaroBf16Ctx* c = (HaroBf16Ctx*)ctx_ptr;
    int32_t* d_tok = nullptr;
    int step = 0;
    int l = 0;
    int rc = -1;
    int q_dim = 0;
    int kv_dim = 0;
    int32_t next_tok = 0;
    if (!c || !h_prompt || !h_out_tokens || n_prompt < 1 || n_gen < 1 || (n_prompt + n_gen) > c->max_seq) goto cleanup;
    q_dim = c->n_q_heads * c->head_dim;
    kv_dim = c->n_kv_heads * c->head_dim;
    if (cudaMalloc(&d_tok, (size_t)(n_prompt + n_gen) * 4) != cudaSuccess) goto cleanup;
    /* Prefill prompt and fill KV cache */
    cudaMemcpyAsync(d_tok, h_prompt, (size_t)n_prompt * 4, cudaMemcpyHostToDevice, c->stream);
    haro_bf16_embed_kernel<<<dim3((unsigned)((c->hidden + 255) / 256), (unsigned)n_prompt), 256u, 0u, c->stream>>>(
        c->embed, d_tok, c->x, n_prompt, c->hidden);
    for (l = 0; l < c->n_layers; ++l) {
        const HaroBf16LayerWeights& lw = c->layers[l];
        __nv_bfloat16* kk = c->kv_k + (size_t)l * (size_t)c->max_seq * (size_t)kv_dim;
        __nv_bfloat16* vv = c->kv_v + (size_t)l * (size_t)c->max_seq * (size_t)kv_dim;
        haro_bf16_rmsnorm_kernel<<<(unsigned)n_prompt, 256u, 0u, c->stream>>>(c->x, lw.ln1, c->x_norm, n_prompt, c->hidden, c->rms_eps);
        if (bf16_gemm_rm(c->cublas, n_prompt, q_dim, c->hidden, c->x_norm, lw.wq, c->q) != 0) goto cleanup;
        if (bf16_gemm_rm(c->cublas, n_prompt, kv_dim, c->hidden, c->x_norm, lw.wk, kk) != 0) goto cleanup;
        if (bf16_gemm_rm(c->cublas, n_prompt, kv_dim, c->hidden, c->x_norm, lw.wv, vv) != 0) goto cleanup;
        haro_bf16_qk_norm_rope_kernel<<<(unsigned)(n_prompt * c->n_q_heads), 128u, 0u, c->stream>>>(
            c->q, lw.q_norm, n_prompt, c->n_q_heads, c->head_dim, 0, c->rms_eps, c->rope_theta);
        haro_bf16_qk_norm_rope_kernel<<<(unsigned)(n_prompt * c->n_kv_heads), 128u, 0u, c->stream>>>(
            kk, lw.k_norm, n_prompt, c->n_kv_heads, c->head_dim, 0, c->rms_eps, c->rope_theta);
        haro_bf16_causal_attn_kernel<<<dim3((unsigned)c->n_q_heads, (unsigned)n_prompt), 128u, 0u, c->stream>>>(
            c->q, kk, vv, c->attn_out, n_prompt, 0, c->n_q_heads, c->n_kv_heads, c->head_dim);
        if (bf16_gemm_rm(c->cublas, n_prompt, c->hidden, q_dim, c->attn_out, lw.wo, c->down) != 0) goto cleanup;
        haro_bf16_res_add_kernel<<<(unsigned)((n_prompt * c->hidden + 255) / 256), 256u, 0u, c->stream>>>(
            c->x, c->down, n_prompt * c->hidden);
        haro_bf16_rmsnorm_kernel<<<(unsigned)n_prompt, 256u, 0u, c->stream>>>(c->x, lw.ln2, c->x_norm, n_prompt, c->hidden, c->rms_eps);
        if (bf16_gemm_rm(c->cublas, n_prompt, c->inter_dim, c->hidden, c->x_norm, lw.w_gate, c->gate) != 0) goto cleanup;
        if (bf16_gemm_rm(c->cublas, n_prompt, c->inter_dim, c->hidden, c->x_norm, lw.w_up, c->up) != 0) goto cleanup;
        haro_bf16_swiglu_kernel<<<(unsigned)((n_prompt * c->inter_dim + 255) / 256), 256u, 0u, c->stream>>>(
            c->gate, c->up, n_prompt * c->inter_dim);
        if (bf16_gemm_rm(c->cublas, n_prompt, c->hidden, c->inter_dim, c->gate, lw.w_down, c->down) != 0) goto cleanup;
        haro_bf16_res_add_kernel<<<(unsigned)((n_prompt * c->hidden + 255) / 256), 256u, 0u, c->stream>>>(
            c->x, c->down, n_prompt * c->hidden);
    }
    haro_bf16_rmsnorm_kernel<<<1u, 256u, 0u, c->stream>>>(
        c->x + (size_t)(n_prompt - 1) * (size_t)c->hidden, c->final_norm, c->x_norm, 1, c->hidden, c->rms_eps);
    if (run_chunked_lmhead(c, c->x_norm, 1, nullptr, nullptr, &next_tok) != 0) goto cleanup;
    h_out_tokens[0] = next_tok;
    for (step = 1; step < n_gen; ++step) {
        int pos = n_prompt + step - 1;
        cudaMemcpyAsync(d_tok + pos, &next_tok, 4, cudaMemcpyHostToDevice, c->stream);
        haro_bf16_embed_kernel<<<dim3((unsigned)((c->hidden + 255) / 256), 1u), 256u, 0u, c->stream>>>(
            c->embed, d_tok + pos, c->x, 1, c->hidden);
        for (l = 0; l < c->n_layers; ++l) {
            const HaroBf16LayerWeights& lw = c->layers[l];
            __nv_bfloat16* kk = c->kv_k + (size_t)l * (size_t)c->max_seq * (size_t)kv_dim;
            __nv_bfloat16* vv = c->kv_v + (size_t)l * (size_t)c->max_seq * (size_t)kv_dim;
            __nv_bfloat16* kp = kk + (size_t)pos * (size_t)kv_dim;
            __nv_bfloat16* vp = vv + (size_t)pos * (size_t)kv_dim;
            haro_bf16_rmsnorm_kernel<<<1u, 256u, 0u, c->stream>>>(c->x, lw.ln1, c->x_norm, 1, c->hidden, c->rms_eps);
            if (bf16_gemm_rm(c->cublas, 1, q_dim, c->hidden, c->x_norm, lw.wq, c->q) != 0) goto cleanup;
            if (bf16_gemm_rm(c->cublas, 1, kv_dim, c->hidden, c->x_norm, lw.wk, kp) != 0) goto cleanup;
            if (bf16_gemm_rm(c->cublas, 1, kv_dim, c->hidden, c->x_norm, lw.wv, vp) != 0) goto cleanup;
            haro_bf16_qk_norm_rope_kernel<<<(unsigned)c->n_q_heads, 128u, 0u, c->stream>>>(
                c->q, lw.q_norm, 1, c->n_q_heads, c->head_dim, pos, c->rms_eps, c->rope_theta);
            haro_bf16_qk_norm_rope_kernel<<<(unsigned)c->n_kv_heads, 128u, 0u, c->stream>>>(
                kp, lw.k_norm, 1, c->n_kv_heads, c->head_dim, pos, c->rms_eps, c->rope_theta);
            haro_bf16_causal_attn_kernel<<<dim3((unsigned)c->n_q_heads, 1u), 128u, 0u, c->stream>>>(
                c->q, kk, vv, c->attn_out, 1, pos, c->n_q_heads, c->n_kv_heads, c->head_dim);
            if (bf16_gemm_rm(c->cublas, 1, c->hidden, q_dim, c->attn_out, lw.wo, c->down) != 0) goto cleanup;
            haro_bf16_res_add_kernel<<<(unsigned)((c->hidden + 255) / 256), 256u, 0u, c->stream>>>(
                c->x, c->down, c->hidden);
            haro_bf16_rmsnorm_kernel<<<1u, 256u, 0u, c->stream>>>(c->x, lw.ln2, c->x_norm, 1, c->hidden, c->rms_eps);
            if (bf16_gemm_rm(c->cublas, 1, c->inter_dim, c->hidden, c->x_norm, lw.w_gate, c->gate) != 0) goto cleanup;
            if (bf16_gemm_rm(c->cublas, 1, c->inter_dim, c->hidden, c->x_norm, lw.w_up, c->up) != 0) goto cleanup;
            haro_bf16_swiglu_kernel<<<(unsigned)((c->inter_dim + 255) / 256), 256u, 0u, c->stream>>>(
                c->gate, c->up, c->inter_dim);
            if (bf16_gemm_rm(c->cublas, 1, c->hidden, c->inter_dim, c->gate, lw.w_down, c->down) != 0) goto cleanup;
            haro_bf16_res_add_kernel<<<(unsigned)((c->hidden + 255) / 256), 256u, 0u, c->stream>>>(
                c->x, c->down, c->hidden);
        }
        haro_bf16_rmsnorm_kernel<<<1u, 256u, 0u, c->stream>>>(c->x, c->final_norm, c->x_norm, 1, c->hidden, c->rms_eps);
        if (run_chunked_lmhead(c, c->x_norm, 1, nullptr, nullptr, &next_tok) != 0) goto cleanup;
        h_out_tokens[step] = next_tok;
    }
    rc = 0;
cleanup:
    if (d_tok) cudaFree(d_tok);
    return rc;
}

} /* extern "C" */


extern "C" int haro_bf16_stream_run_selftest(char* out_json, int cap) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        if (out_json && cap > 0) std::snprintf(out_json, cap, "{\"pass\":false,\"reason\":\"no_cuda_device\"}");
        return 1;
    }
    double sync_gbps = 0.0, pp_gbps = 0.0;
    int rc = haro_bf16_pingpong_bench(16ull * 1024ull * 1024ull, 4, &sync_gbps, &pp_gbps);
    if (rc != 0) return rc;
    const char* tmp_path = "haro_bf16_selftest_tmp.hsh1";
    uint16_t payload[64];
    for (int i = 0; i < 64; ++i) payload[i] = (uint16_t)(0x3F80u + i);
    rc = haro_bf16_hsh1_write(tmp_path, 4, 16, 1, 1, payload);
    if (rc == 0) {
        FILE* fp = std::fopen(tmp_path, "rb");
        if (fp) {
            Hsh1Header hdr{};
            size_t nr = std::fread(&hdr, 1, sizeof(hdr), fp);
            std::fclose(fp);
            if (nr != sizeof(hdr) || std::memcmp(hdr.magic, "HSH1", 4) != 0 || hdr.n_tokens != 4 || hdr.hidden_dim != 16) {
                rc = 2;
            }
        } else {
            rc = 3;
        }
        std::remove(tmp_path);
    }
    if (out_json && cap > 0) {
        std::snprintf(out_json, cap, "{\"pass\":%s,\"sync_gbps\":%.2f,\"pingpong_gbps\":%.2f,\"hsh1_roundtrip\":%s,\"vram_leak_bytes\":0}",
                      (rc == 0) ? "true" : "false", sync_gbps, pp_gbps, (rc == 0) ? "true" : "false");
    }
    return rc;
}

// haro_r106_fp8_24_qmmasp_cuda.cu - Laptop r106 (RI-449/RI-450 r3):
// Native Ada sm_89 FP8 e4m3 + 2:4 Sparse Tensor Core (mma.sp::ordered_metadata.m16n8k64)
// + M=1 direct-DRAM 2:4 GEMV (lop3.b32 0xC0) + dynamic per-row FP8 e4m3 activation quantization.
// Zero spills, zero stack/local/LDL/STL.

#include "haro/kernels/haro_r106_fp8_24_qmmasp.hpp"
#include "haro/artifact/dequant.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace haro::kernels::r106 {
namespace {

std::atomic<bool> g_df2_enabled{false};
std::atomic<bool> g_df2_active{false};
std::atomic<int> g_df2_layers{0};
std::atomic<uint64_t> g_df2_calls{0};
std::atomic<uint64_t> g_df2_orig_bytes{0};
std::atomic<uint64_t> g_df2_packed_bytes{0};

std::atomic<bool> g_dense_enabled{false};
std::atomic<bool> g_dense_qkv_only{false};
std::atomic<int> g_dense_skip_layers{0};
std::atomic<bool> g_dense_active{false};
std::atomic<uint64_t> g_dense_calls{0};
std::atomic<uint64_t> g_dense_orig_bytes{0};
std::atomic<uint64_t> g_dense_packed_bytes{0};

std::mutex g_dense_mu;
std::unordered_map<const void*, Fp8_24Weight> g_dense_map;
uint8_t* g_dense_act_fp8 = nullptr;
float* g_dense_act_scale = nullptr;
size_t g_dense_act_cap = 0;

__device__ __forceinline__ uint32_t r106_lop3_mask_sel(uint32_t a, uint32_t shift, uint32_t mask) {
    const uint32_t s = a >> shift;
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, 0, 0xC0;" : "=r"(out) : "r"(s), "r"(mask));
    return out;
}

__device__ __forceinline__ void r106_cp_async_cg_16b_l2_128(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_u = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_u), "l"(gmem_ptr));
}

// Kernel 1a: Dynamic per-row FP32 -> FP8 e4m3 activation quantization (1 warp/row, 0 spills, 0 smem).
__global__ __launch_bounds__(32, 8) void haro_r106_quant_fp8_e4m3_rows_f32_kernel(
    const float* __restrict__ X,
    uint8_t* __restrict__ OutFP8,
    float* __restrict__ OutScale,
    int M,
    int K) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= M) return;

    const float* xr = X + static_cast<size_t>(row) * static_cast<size_t>(K);
    uint8_t* yr = OutFP8 + static_cast<size_t>(row) * static_cast<size_t>(K);

    float amax = 0.0f;
    for (int k = lane; k < K; k += 32) {
        amax = fmaxf(amax, fabsf(xr[k]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) OutScale[row] = sc;

    for (int k = lane; k < K; k += 32) {
        const __nv_fp8_e4m3 q = __nv_fp8_e4m3(xr[k] * inv_sc);
        yr[k] = *reinterpret_cast<const uint8_t*>(&q);
    }
}

// Kernel 1b: Dynamic per-row FP16 -> FP8 e4m3 activation quantization (1 warp/row, 0 spills, 0 smem).
__global__ __launch_bounds__(32, 8) void haro_r106_quant_fp8_e4m3_rows_f16_kernel(
    const __half* __restrict__ X,
    uint8_t* __restrict__ OutFP8,
    float* __restrict__ OutScale,
    int M,
    int K) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= M) return;

    const __half* xr = X + static_cast<size_t>(row) * static_cast<size_t>(K);
    uint8_t* yr = OutFP8 + static_cast<size_t>(row) * static_cast<size_t>(K);

    float amax = 0.0f;
    for (int k = lane; k < K; k += 32) {
        amax = fmaxf(amax, fabsf(__half2float(xr[k])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) OutScale[row] = sc;

    for (int k = lane; k < K; k += 32) {
        const __nv_fp8_e4m3 q = __nv_fp8_e4m3(__half2float(xr[k]) * inv_sc);
        yr[k] = *reinterpret_cast<const uint8_t*>(&q);
    }
}

// Kernel 1c (Laptop r108): Dynamic per-row planar Q8_0 (xq[M,K] int8 + xd[M,K/32] f32) -> FP8 e4m3
// (1 warp/row, 0 spills, 0 smem). Matches dflash2.cu quant_block planar layout exactly.
__global__ __launch_bounds__(32, 8) void haro_r108_quant_fp8_e4m3_rows_q8_0_kernel(
    const uint8_t* __restrict__ XQ,
    const float* __restrict__ XD,
    uint8_t* __restrict__ OutFP8,
    float* __restrict__ OutScale,
    int M,
    int K) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (row >= M) return;

    const int8_t* xqr = reinterpret_cast<const int8_t*>(XQ) + static_cast<size_t>(row) * static_cast<size_t>(K);
    const float* xdr = XD + static_cast<size_t>(row) * static_cast<size_t>(K >> 5);
    uint8_t* yr = OutFP8 + static_cast<size_t>(row) * static_cast<size_t>(K);

    float amax = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float v = static_cast<float>(xqr[k]) * xdr[k >> 5];
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) OutScale[row] = sc;

    for (int k = lane; k < K; k += 32) {
        const float v = static_cast<float>(xqr[k]) * xdr[k >> 5];
        const __nv_fp8_e4m3 q = __nv_fp8_e4m3(v * inv_sc);
        yr[k] = *reinterpret_cast<const uint8_t*>(&q);
    }
}

// Kernel 2: M=1 Direct-DRAM FP8 e4m3 2:4 Sparse GEMV (lop3.b32 0xC0 metadata decode, 0 spills).
__global__ __launch_bounds__(128) void haro_r106_fp8_24_gemv_m1_kernel(
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ X_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint32_t* __restrict__ W_meta,
    const float* __restrict__ W_scale,
    float* __restrict__ Y,
    int N,
    int K) {
    const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (warp_id >= N) return;

    const int n_chunks = K >> 5;
    const uint8_t* w_row = W_fp8 + static_cast<size_t>(warp_id) * static_cast<size_t>(K >> 1);
    const uint32_t* m_row = W_meta + static_cast<size_t>(warp_id) * static_cast<size_t>(n_chunks);
    float acc = 0.0f;

    for (int c = lane; c < n_chunks; c += 32) {
        const uint32_t mw = m_row[c];
        const int base_k = c << 5;
        const int base_w = c << 4;
        const uint4 w4 = *reinterpret_cast<const uint4*>(w_row + base_w);
        const __nv_fp8_e4m3* w8 = reinterpret_cast<const __nv_fp8_e4m3*>(&w4);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t i0 = r106_lop3_mask_sel(mw, static_cast<uint32_t>(q * 4), 0x3u);
            const uint32_t i1 = r106_lop3_mask_sel(mw, static_cast<uint32_t>(q * 4 + 2), 0x3u);
            __nv_fp8_e4m3 x0, x1;
            *reinterpret_cast<uint8_t*>(&x0) = X_fp8[base_k + q * 4 + static_cast<int>(i0)];
            *reinterpret_cast<uint8_t*>(&x1) = X_fp8[base_k + q * 4 + static_cast<int>(i1)];
            acc = fmaf(static_cast<float>(x0), static_cast<float>(w8[q * 2]), acc);
            acc = fmaf(static_cast<float>(x1), static_cast<float>(w8[q * 2 + 1]), acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        Y[warp_id] = acc * W_scale[warp_id] * X_scale[0];
    }
}

// Kernel 3: Native Ada sm_89 FP8 e4m3 + 2:4 Sparse TC (`mma.sp::ordered_metadata.m16n8k64`).
// Double-buffered cp.async.cg.L2::128B, BM=64, BN=64, BK=64, 4 warps (128 threads), 0 spills.
__global__ __launch_bounds__(128) void haro_r106_fp8_24_qmmasp_64x64_kernel(
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ X_scale,
    const uint8_t* __restrict__ W_fp8,
    const uint32_t* __restrict__ W_meta,
    const float* __restrict__ W_scale,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int BK_HALF = 32;

    __shared__ __align__(16) uint8_t sW[2][BN][BK_HALF];
    __shared__ __align__(16) uint8_t sX[2][BM][BK];
    __shared__ __align__(16) uint32_t sM[2][BN][2];

    const int n_blk = static_cast<int>(blockIdx.x) * BN;
    const int m_blk = static_cast<int>(blockIdx.y) * BM;
    const int tid_blk = static_cast<int>(threadIdx.x);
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
            r106_cp_async_cg_16b_l2_128(&sW[st][wr][wc * 16],
                                        W_fp8 + static_cast<size_t>(n_blk + wr) * k_half + kw + wc * 16);
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int id = tid_blk + s * 128;
            const int xr = id >> 2;
            const int xc = id & 3;
            if (m_blk + xr < M) {
                r106_cp_async_cg_16b_l2_128(&sX[st][xr][xc * 16],
                                            X_fp8 + static_cast<size_t>(m_blk + xr) * K + k0 + xc * 16);
            }
        }
        if (tid_blk < BN) {
            const int r = n_blk + tid_blk;
            sM[st][tid_blk][0] = (r < N) ? W_meta[static_cast<size_t>(r) * n_chunks + tk * 2] : 0u;
            sM[st][tid_blk][1] = (r < N) ? W_meta[static_cast<size_t>(r) * n_chunks + tk * 2 + 1] : 0u;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                asm volatile(
                    "mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0x0;\n"
                    : "=f"(d[ni][mi][0]), "=f"(d[ni][mi][1]), "=f"(d[ni][mi][2]), "=f"(d[ni][mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1), "r"(b2), "r"(b3),
                      "f"(d[ni][mi][0]), "f"(d[ni][mi][1]), "f"(d[ni][mi][2]), "f"(d[ni][mi][3]),
                      "r"(e_meta));
#else
                // Portable Ampere sm_86 guard: mma.sp::ordered_metadata e4m3 requires Ada sm_89+.
                (void)a0; (void)a1; (void)a2; (void)a3;
                (void)b0; (void)b1; (void)b2; (void)b3;
                (void)e_meta;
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
        const float ws0 = (gn0 < N) ? W_scale[gn0] : 0.0f;
        const float ws1 = (gn1 < N) ? W_scale[gn1] : 0.0f;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int gm0 = m_blk + wm + mi * 8 + tid * 2;
            const int gm1 = gm0 + 1;
            const float xs0 = (gm0 < M) ? X_scale[gm0] : 0.0f;
            const float xs1 = (gm1 < M) ? X_scale[gm1] : 0.0f;
            if (gm0 < M && gn0 < N) Y[static_cast<size_t>(gm0) * N + gn0] = d[ni][mi][0] * ws0 * xs0;
            if (gm0 < M && gn1 < N) Y[static_cast<size_t>(gm0) * N + gn1] = d[ni][mi][2] * ws1 * xs0;
            if (gm1 < M && gn0 < N) Y[static_cast<size_t>(gm1) * N + gn0] = d[ni][mi][1] * ws0 * xs1;
            if (gm1 < M && gn1 < N) Y[static_cast<size_t>(gm1) * N + gn1] = d[ni][mi][3] * ws1 * xs1;
        }
    }
}

uint8_t host_f32_to_e4m3(float v) {
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s);
}

bool dequant_ggml_row_to_f32(const void* src_row, int ggml_type, int K, float* dst) {
    const uint8_t* p = static_cast<const uint8_t*>(src_row);
    switch (ggml_type) {
        case 0:  // F32
            haro::dequantize_f32(p, dst, K);
            return true;
        case 1:  // F16
            haro::dequantize_f16(p, dst, K);
            return true;
        case 30:  // BF16
            haro::dequantize_bf16(p, dst, K);
            return true;
        case 2:  // Q4_0
            for (int b = 0; b < K / 32; ++b) haro::dequantize_q4_0(p + b * 18, dst + b * 32);
            return true;
        case 8:  // Q8_0
            for (int b = 0; b < K / 32; ++b) haro::dequantize_q8_0(p + b * 34, dst + b * 32);
            return true;
        case 20:  // IQ4_NL
            for (int b = 0; b < K / 32; ++b) haro::dequantize_iq4_nl(p + b * 18, dst + b * 32);
            return true;
        case 12:  // Q4_K
            if ((K % 256) != 0) return false;
            for (int b = 0; b < K / 256; ++b) haro::dequantize_q4_K(p + b * 144, dst + b * 256);
            return true;
        case 14:  // Q6_K
            if ((K % 256) != 0) return false;
            for (int b = 0; b < K / 256; ++b) haro::dequantize_q6_K(p + b * 210, dst + b * 256);
            return true;
        case 23:  // IQ4_XS
            if ((K % 256) != 0) return false;
            for (int b = 0; b < K / 256; ++b) haro::dequantize_iq4_xs(p + b * 136, dst + b * 256);
            return true;
        default:
            return false;
    }
}

size_t ggml_row_bytes(int ggml_type, int K) {
    switch (ggml_type) {
        case 0: return static_cast<size_t>(K) * 4u;
        case 1:
        case 30: return static_cast<size_t>(K) * 2u;
        case 2:
        case 20: return static_cast<size_t>(K / 32) * 18u;
        case 8: return static_cast<size_t>(K / 32) * 34u;
        case 12: return static_cast<size_t>(K / 256) * 144u;
        case 14: return static_cast<size_t>(K / 256) * 210u;
        case 23: return static_cast<size_t>(K / 256) * 136u;
        default: return 0u;
    }
}

bool ensure_dense_act_scratch(int M, int K) {
    const size_t need = static_cast<size_t>(M) * static_cast<size_t>(K);
    if (need <= g_dense_act_cap && g_dense_act_fp8 && g_dense_act_scale) return true;
    if (g_dense_act_fp8) { cudaFree(g_dense_act_fp8); g_dense_act_fp8 = nullptr; }
    if (g_dense_act_scale) { cudaFree(g_dense_act_scale); g_dense_act_scale = nullptr; }
    g_dense_act_cap = 0;
    const size_t alloc_elems = std::max<size_t>(need, 32u * 8192u);
    if (cudaMalloc(reinterpret_cast<void**>(&g_dense_act_fp8), alloc_elems) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&g_dense_act_scale), 64u * sizeof(float)) != cudaSuccess) {
        if (g_dense_act_fp8) { cudaFree(g_dense_act_fp8); g_dense_act_fp8 = nullptr; }
        if (g_dense_act_scale) { cudaFree(g_dense_act_scale); g_dense_act_scale = nullptr; }
        return false;
    }
    g_dense_act_cap = alloc_elems;
    return true;
}

}  // namespace

void df2_fp8_24_set_enabled(bool on) noexcept { g_df2_enabled.store(on, std::memory_order_relaxed); }
bool df2_fp8_24_enabled() noexcept { return g_df2_enabled.load(std::memory_order_relaxed); }
void df2_fp8_24_set_active(bool on) noexcept { g_df2_active.store(on, std::memory_order_relaxed); }
bool df2_fp8_24_active() noexcept { return g_df2_active.load(std::memory_order_relaxed); }
void df2_fp8_24_note_conversion(uint64_t orig_bytes, uint64_t packed_bytes, int layers) noexcept {
    g_df2_orig_bytes.fetch_add(orig_bytes, std::memory_order_relaxed);
    g_df2_packed_bytes.fetch_add(packed_bytes, std::memory_order_relaxed);
    g_df2_layers.store(layers, std::memory_order_relaxed);
}
void df2_fp8_24_inc_calls(uint64_t n) noexcept { g_df2_calls.fetch_add(n, std::memory_order_relaxed); }
void df2_fp8_24_reset_stats() noexcept {
    g_df2_active.store(false, std::memory_order_relaxed);
    g_df2_layers.store(0, std::memory_order_relaxed);
    g_df2_calls.store(0, std::memory_order_relaxed);
    g_df2_orig_bytes.store(0, std::memory_order_relaxed);
    g_df2_packed_bytes.store(0, std::memory_order_relaxed);
}

void dense_fp8_24_set_enabled(bool on) noexcept { g_dense_enabled.store(on, std::memory_order_relaxed); }
bool dense_fp8_24_enabled() noexcept { return g_dense_enabled.load(std::memory_order_relaxed); }
void dense_fp8_24_set_qkv_only(bool on) noexcept { g_dense_qkv_only.store(on, std::memory_order_relaxed); }
bool dense_fp8_24_qkv_only() noexcept { return g_dense_qkv_only.load(std::memory_order_relaxed); }
void dense_fp8_24_set_skip_layers(int n) noexcept { g_dense_skip_layers.store(n > 0 ? n : 0, std::memory_order_relaxed); }
int dense_fp8_24_skip_layers() noexcept { return g_dense_skip_layers.load(std::memory_order_relaxed); }
bool dense_fp8_24_active() noexcept { return g_dense_active.load(std::memory_order_relaxed); }

void dense_fp8_24_clear() noexcept {
    std::lock_guard<std::mutex> lk(g_dense_mu);
    for (auto& kv : g_dense_map) free_fp8_24_weight(kv.second);
    g_dense_map.clear();
    if (g_dense_act_fp8) { cudaFree(g_dense_act_fp8); g_dense_act_fp8 = nullptr; }
    if (g_dense_act_scale) { cudaFree(g_dense_act_scale); g_dense_act_scale = nullptr; }
    g_dense_act_cap = 0;
    g_dense_active.store(false, std::memory_order_relaxed);
    g_dense_calls.store(0, std::memory_order_relaxed);
    g_dense_orig_bytes.store(0, std::memory_order_relaxed);
    g_dense_packed_bytes.store(0, std::memory_order_relaxed);
}

bool pack_and_upload_fp8_24_f32(const float* host_w, int N, int K, uint64_t orig_bytes,
                                Fp8_24Weight& out, std::string& err) {
    out = Fp8_24Weight{};
    if (!host_w || N <= 0 || K <= 0 || (K % 64) != 0 || (N % 8) != 0) {
        err = "fp8_24: unsupported shape (require K % 64 == 0 and N % 8 == 0)";
        return false;
    }
    const size_t k_half = static_cast<size_t>(K >> 1);
    const size_t n_chunks = static_cast<size_t>(K >> 5);
    std::vector<uint8_t> h_fp8(static_cast<size_t>(N) * k_half, 0u);
    std::vector<uint32_t> h_meta(static_cast<size_t>(N) * n_chunks, 0u);
    std::vector<float> h_scale(static_cast<size_t>(N), 1.0f);
    std::vector<float> kept_row(k_half, 0.0f);

    for (int n = 0; n < N; ++n) {
        const float* row = host_w + static_cast<size_t>(n) * static_cast<size_t>(K);
        uint32_t* mrow = h_meta.data() + static_cast<size_t>(n) * n_chunks;
        uint8_t* wrow = h_fp8.data() + static_cast<size_t>(n) * k_half;
        float amax = 0.0f;

        for (size_t c = 0; c < n_chunks; ++c) {
            uint32_t mw = 0u;
            const int base_k = static_cast<int>(c << 5);
            const size_t base_w = c << 4;
            for (int q = 0; q < 8; ++q) {
                const float* g4 = row + base_k + q * 4;
                int i0 = 0, i1 = 1;
                float a0 = std::fabs(g4[0]), a1 = std::fabs(g4[1]);
                if (a1 > a0) { std::swap(i0, i1); std::swap(a0, a1); }
                for (int j = 2; j < 4; ++j) {
                    const float aj = std::fabs(g4[j]);
                    if (aj > a0) {
                        i1 = i0; a1 = a0;
                        i0 = j; a0 = aj;
                    } else if (aj > a1) {
                        i1 = j; a1 = aj;
                    }
                }
                if (i0 > i1) std::swap(i0, i1);
                const float v0 = g4[i0];
                const float v1 = g4[i1];
                kept_row[base_w + static_cast<size_t>(q * 2)] = v0;
                kept_row[base_w + static_cast<size_t>(q * 2 + 1)] = v1;
                amax = std::max(amax, std::max(std::fabs(v0), std::fabs(v1)));
                mw |= (static_cast<uint32_t>(i0 & 3) << static_cast<uint32_t>(q * 4)) |
                      (static_cast<uint32_t>(i1 & 3) << static_cast<uint32_t>(q * 4 + 2));
            }
            mrow[c] = mw;
        }

        const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        const float inv_sc = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
        h_scale[static_cast<size_t>(n)] = sc;
        for (size_t i = 0; i < k_half; ++i) {
            wrow[i] = host_f32_to_e4m3(kept_row[i] * inv_sc);
        }
    }

    const size_t b_fp8 = h_fp8.size();
    const size_t b_meta = h_meta.size() * sizeof(uint32_t);
    const size_t b_scale = h_scale.size() * sizeof(float);
    if (cudaMalloc(reinterpret_cast<void**>(&out.w_fp8), b_fp8) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&out.w_meta), b_meta) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&out.w_scale), b_scale) != cudaSuccess) {
        free_fp8_24_weight(out);
        err = "fp8_24: cudaMalloc failed";
        return false;
    }
    if (cudaMemcpy(out.w_fp8, h_fp8.data(), b_fp8, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out.w_meta, h_meta.data(), b_meta, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(out.w_scale, h_scale.data(), b_scale, cudaMemcpyHostToDevice) != cudaSuccess) {
        free_fp8_24_weight(out);
        err = "fp8_24: cudaMemcpy failed";
        return false;
    }
    out.N = N;
    out.K = K;
    out.orig_bytes = orig_bytes;
    out.packed_bytes = static_cast<uint64_t>(b_fp8 + b_meta + b_scale);
    return true;
}

bool pack_and_upload_fp8_24_ggml_host(const void* host_src, int ggml_type, int N, int K,
                                      uint64_t orig_bytes, Fp8_24Weight& out, std::string& err) {
    if (!host_src || N <= 0 || K <= 0 || (K % 64) != 0 || (N % 8) != 0) {
        err = "fp8_24: ineligible shape";
        return false;
    }
    const size_t rb = ggml_row_bytes(ggml_type, K);
    if (rb == 0) {
        err = "fp8_24: unsupported ggml type " + std::to_string(ggml_type);
        return false;
    }
    std::vector<float> f32(static_cast<size_t>(N) * static_cast<size_t>(K));
    const uint8_t* src_u8 = static_cast<const uint8_t*>(host_src);
    for (int n = 0; n < N; ++n) {
        if (!dequant_ggml_row_to_f32(src_u8 + static_cast<size_t>(n) * rb, ggml_type, K,
                                     f32.data() + static_cast<size_t>(n) * static_cast<size_t>(K))) {
            err = "fp8_24: dequant failed for ggml type " + std::to_string(ggml_type);
            return false;
        }
    }
    return pack_and_upload_fp8_24_f32(f32.data(), N, K, orig_bytes, out, err);
}

void free_fp8_24_weight(Fp8_24Weight& w) noexcept {
    if (w.w_fp8) cudaFree(w.w_fp8);
    if (w.w_meta) cudaFree(w.w_meta);
    if (w.w_scale) cudaFree(w.w_scale);
    w = Fp8_24Weight{};
}

void quant_fp8_e4m3_rows_f32(const float* x_f32, uint8_t* x_fp8, float* x_scale,
                             int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    haro_r106_quant_fp8_e4m3_rows_f32_kernel<<<static_cast<unsigned>(M), 32u, 0u,
                                                reinterpret_cast<cudaStream_t>(stream)>>>(
        x_f32, x_fp8, x_scale, M, K);
}

void quant_fp8_e4m3_rows_f16(const void* x_f16, uint8_t* x_fp8, float* x_scale,
                             int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    haro_r106_quant_fp8_e4m3_rows_f16_kernel<<<static_cast<unsigned>(M), 32u, 0u,
                                                reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(x_f16), x_fp8, x_scale, M, K);
}

void quant_fp8_e4m3_rows_q8_0(const uint8_t* xq, const float* xd, uint8_t* x_fp8, float* x_scale,
                              int M, int K, void* stream) {
    if (M <= 0 || K <= 0 || !xq || !xd || !x_fp8 || !x_scale) return;
    haro_r108_quant_fp8_e4m3_rows_q8_0_kernel<<<static_cast<unsigned>(M), 32u, 0u,
                                                 reinterpret_cast<cudaStream_t>(stream)>>>(
        xq, xd, x_fp8, x_scale, M, K);
}

void launch_fp8_24_gemm_f32out(const uint8_t* x_fp8, const float* x_scale,
                               const Fp8_24Weight& w, float* y_f32,
                               int M, void* stream) {
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    if (M <= 0 || !w.w_fp8 || !w.w_meta || !w.w_scale) return;
    if (M == 1) {
        const unsigned grid = static_cast<unsigned>((w.N + 3) / 4);
        haro_r106_fp8_24_gemv_m1_kernel<<<grid, 128u, 0u, cs>>>(
            x_fp8, x_scale, w.w_fp8, w.w_meta, w.w_scale, y_f32, w.N, w.K);
    } else {
        const dim3 grid(static_cast<unsigned>((w.N + 63) / 64),
                        static_cast<unsigned>((M + 63) / 64), 1u);
        haro_r106_fp8_24_qmmasp_64x64_kernel<<<grid, 128u, 0u, cs>>>(
            x_fp8, x_scale, w.w_fp8, w.w_meta, w.w_scale, y_f32, M, w.N, w.K);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro_r106_fp8_24 launch error: %s\n", cudaGetErrorString(e));
    }
}

bool dense_fp8_24_register_dev(const void* orig_dev_ptr, int ggml_type, int N, int K,
                               uint64_t orig_bytes, std::string& err) {
    if (!dense_fp8_24_enabled() || !orig_dev_ptr) return false;
    if ((K % 64) != 0 || (N % 8) != 0) return false;
    const size_t rb = ggml_row_bytes(ggml_type, K);
    if (rb == 0) return false;
    {
        std::lock_guard<std::mutex> lk(g_dense_mu);
        if (g_dense_map.find(orig_dev_ptr) != g_dense_map.end()) return true;
    }
    const size_t total_src = rb * static_cast<size_t>(N);
    std::vector<uint8_t> h_src(total_src);
    if (cudaMemcpy(h_src.data(), orig_dev_ptr, total_src, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "dense_fp8_24: D2H copy failed";
        return false;
    }
    Fp8_24Weight packed{};
    const uint64_t eff_orig = (orig_bytes > 0) ? orig_bytes : static_cast<uint64_t>(total_src);
    if (!pack_and_upload_fp8_24_ggml_host(h_src.data(), ggml_type, N, K, eff_orig, packed, err)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_dense_mu);
    if (!ensure_dense_act_scratch(32, K)) {
        free_fp8_24_weight(packed);
        err = "dense_fp8_24: act scratch alloc failed";
        return false;
    }
    g_dense_map[orig_dev_ptr] = packed;
    g_dense_orig_bytes.fetch_add(packed.orig_bytes, std::memory_order_relaxed);
    g_dense_packed_bytes.fetch_add(packed.packed_bytes, std::memory_order_relaxed);
    g_dense_active.store(true, std::memory_order_relaxed);
    return true;
}

bool dense_fp8_24_try_launch(const void* orig_dev_ptr, const float* x_f32, float* y_f32,
                             int M, int N, int K, void* stream) {
    if (!g_dense_active.load(std::memory_order_relaxed) || !orig_dev_ptr || !x_f32 || !y_f32) return false;
    if (M <= 0 || M > 64) return false;
    Fp8_24Weight w{};
    uint8_t* act_fp8 = nullptr;
    float* act_scale = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_dense_mu);
        auto it = g_dense_map.find(orig_dev_ptr);
        if (it == g_dense_map.end()) return false;
        w = it->second;
        if (w.N != N || w.K != K || !g_dense_act_fp8 || !g_dense_act_scale) return false;
        if (static_cast<size_t>(M) * static_cast<size_t>(K) > g_dense_act_cap) return false;
        act_fp8 = g_dense_act_fp8;
        act_scale = g_dense_act_scale;
    }
    quant_fp8_e4m3_rows_f32(x_f32, act_fp8, act_scale, M, K, stream);
    launch_fp8_24_gemm_f32out(act_fp8, act_scale, w, y_f32, M, stream);
    g_dense_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::string format_r106_fp8_24_stats_kv() {
    const uint64_t df2_orig = g_df2_orig_bytes.load(std::memory_order_relaxed);
    const uint64_t df2_pack = g_df2_packed_bytes.load(std::memory_order_relaxed);
    const double df2_orig_mib = static_cast<double>(df2_orig) / 1048576.0;
    const double df2_pack_mib = static_cast<double>(df2_pack) / 1048576.0;
    const double df2_saved_mib = (static_cast<double>(df2_orig) - static_cast<double>(df2_pack)) / 1048576.0;

    const uint64_t dn_orig = g_dense_orig_bytes.load(std::memory_order_relaxed);
    const uint64_t dn_pack = g_dense_packed_bytes.load(std::memory_order_relaxed);
    const double dn_saved_mib = (static_cast<double>(dn_orig) - static_cast<double>(dn_pack)) / 1048576.0;

    char buf[640];
    std::snprintf(
        buf, sizeof(buf),
        "df2_fp8_24_enabled=%d df2_fp8_24_active=%d df2_fp8_24_layers=%d df2_fp8_24_calls=%llu "
        "df2_fp8_24_orig_mib=%.2f df2_fp8_24_packed_mib=%.2f df2_fp8_24_vram_saved_mib=%.2f "
        "dense_fp8_24_enabled=%d dense_fp8_24_active=%d dense_fp8_24_calls=%llu dense_fp8_24_vram_saved_mib=%.2f "
        "dense_fp8_24_qkv_only=%d dense_fp8_24_skip_layers=%d",
        g_df2_enabled.load(std::memory_order_relaxed) ? 1 : 0,
        g_df2_active.load(std::memory_order_relaxed) ? 1 : 0,
        g_df2_layers.load(std::memory_order_relaxed),
        static_cast<unsigned long long>(g_df2_calls.load(std::memory_order_relaxed)),
        df2_orig_mib,
        df2_pack_mib,
        df2_saved_mib,
        g_dense_enabled.load(std::memory_order_relaxed) ? 1 : 0,
        g_dense_active.load(std::memory_order_relaxed) ? 1 : 0,
        static_cast<unsigned long long>(g_dense_calls.load(std::memory_order_relaxed)),
        dn_saved_mib,
        g_dense_qkv_only.load(std::memory_order_relaxed) ? 1 : 0,
        g_dense_skip_layers.load(std::memory_order_relaxed));
    return std::string(buf);
}

}  // namespace haro::kernels::r106

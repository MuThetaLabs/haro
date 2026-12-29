#include <type_traits>
// src/kernels/cuda/verify_kernels.cu - see include/haro/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "haro/core/tree_layout.hpp"
#include "haro/artifact/mih5.hpp"
#include "haro/core/v095_policy.hpp"
#include "haro/core/continuation_contract.hpp"
#include "haro/kernels/verify_kernels.hpp"
#include "haro/core/bw_dense_defaults.hpp"
#include "haro/core/geometry.hpp"
#include "haro/core/emulate.hpp"
#include "haro/core/sm120_series.hpp"
#define HARO_Q81_FASTMATH_DIV 1   // #3948: the q8_1 stores divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "haro/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "haro/kernels/window_start.hpp"  // KVA: the draft layer's window floor
#include "haro/kernels/dp4a.hpp"
#include "haro/kernels/gfx_arch.hpp"   // #3264: the gfx12 test of the multi-block head ops
#include "haro/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
#include <algorithm>
#include <type_traits>
#else
#include <algorithm>
#endif
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>
#include "haro/core/gdn_state_mode.hpp"

namespace haro::kernels {
namespace {

constexpr int S = 128;          // GDN state size
static_assert(S == haro::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;

static int gdn_state_fmt() {
    return haro::core::haro_gdn_state_fmt();   // 0=FP32, 1=BF16, 2=Q8-128 (RI-351a)
}

__device__ __forceinline__ float gdn_bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}
__device__ __forceinline__ uint16_t gdn_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float gdn_q8_load_scale(const float* __restrict__ state, int h_v, int head, int col) {
    const uint16_t* sc_tab = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(state) + (size_t) S * (size_t) h_v * (size_t) S);
    return __half2float(__ushort_as_half(sc_tab[(size_t) head * S + col]));
}

template <int STATE_FMT, bool LDG = false>
__device__ __forceinline__ float gdn_state_load(const float* __restrict__ state, size_t idx, float q8_sc = 0.0f) {
    if constexpr (STATE_FMT == 2) {
        const int8_t* p = reinterpret_cast<const int8_t*>(state) + idx;
        return (float) (LDG ? __ldg(p) : *p) * q8_sc;
    } else if constexpr (STATE_FMT == 1) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(state) + idx;
        return gdn_bf16_to_f32(LDG ? __ldg(p) : *p);
    } else {
        return LDG ? __ldg(state + idx) : state[idx];
    }
}

template <int STATE_FMT>
__device__ __forceinline__ void gdn_state_store(float* __restrict__ state, size_t idx, float v) {
    if constexpr (STATE_FMT == 1) {
        reinterpret_cast<uint16_t*>(state)[idx] = gdn_f32_to_bf16_rn(v);
    } else if constexpr (STATE_FMT == 0) {
        state[idx] = v;
    }
}

template <int RED_W>
__device__ __forceinline__ void gdn_state_store_q8_col(float* __restrict__ state, int h_v, int head, int col,
                                                       int rg, int red_c, size_t base_idx, size_t row_stride,
                                                       float (&red)[RG][RED_W], const float (&s)[RPG]) {
    float mx = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) mx = fmaxf(mx, fabsf(s[r]));
    __syncthreads();
    red[rg][red_c] = mx;
    __syncthreads();
    const float col_max = fmaxf(fmaxf(red[0][red_c], red[1][red_c]), fmaxf(red[2][red_c], red[3][red_c]));
    const uint16_t sc_h = __half_as_ushort(__float2half_rn(col_max * (1.0f / 127.0f)));
    const float sc_f = __half2float(__ushort_as_half(sc_h));
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (rg == 0) {
        uint16_t* sc_tab = reinterpret_cast<uint16_t*>(
            reinterpret_cast<uint8_t*>(state) + (size_t) S * (size_t) h_v * (size_t) S);
        sc_tab[(size_t) head * S + col] = sc_h;
    }
    int8_t* qp = reinterpret_cast<int8_t*>(state);
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const float qv = fmaxf(-127.0f, fminf(127.0f, s[r] * inv));
        qp[base_idx + r * row_stride] = (int8_t) __float2int_rn(qv);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them
__device__ __forceinline__ void gdn_conv_l2_body(const int bx, const int by, float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    __shared__ float part[S / 32];
    const int t = t_begin + by;
    const int c = bx * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) bx < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    gdn_conv_l2_body(blockIdx.x, blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
}

__global__ void __launch_bounds__(S) gdn_conv_l2_groups_kernel(GdnConvGroups groups, const float* qkv,
                                                               const float* w, float* h, int C, int qk_heads,
                                                               float eps, bool commit) {
    const int g = (int) blockIdx.y, t = (int) blockIdx.z;
    if (t >= groups.ntok[g]) return;
    const size_t off = (size_t) groups.first[g] * C;
    gdn_conv_l2_body(blockIdx.x, t, groups.conv[g], qkv + off, w, h + off, C, qk_heads, eps, 0, commit);
}

// Only one input per group. Keep zero leaves that slot entirely untouched.
__global__ void gdn_conv_commit_strip(GdnGroups g,const float* qkv,int channels,uint64_t offset) {
    const int i=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=channels || *g.keep[i]!=1) return;
    auto* taps=g.state[i]+offset+3*c;
    taps[0]=taps[1];
    taps[1]=taps[2];
    taps[2]=qkv[size_t(g.first[i])*channels+c];
}

// Keep the old one-row graph. Mixed strips can include singleton runs.
// All three sources must be read before overwriting any history entry.
__global__ void gdn_conv_prefix_strip(GdnGroups g,const float* qkv,int channels,uint64_t offset) {
    const int i=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=channels) return;
    const int n=*g.keep[i];
    if(n<1 || n>g.ntok[i]) return;
    auto* taps=g.state[i]+offset+3*c;
    float next[3];
#pragma unroll
    for(int j=0;j<3;++j) {
        const int src=gdn_prefix_source(n,j);
        next[j]=src<0 ? taps[src+3] : qkv[size_t(g.first[i]+src)*channels+c];
    }
#pragma unroll
    for(int j=0;j<3;++j) taps[j]=next[j];
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast = 0) {
    const int row = bx * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    if (fast != 0 && n == 2048) {
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else if (fast != 0 && n == 2560) {
        // BW-DENSE (HARO_SMALL_UNR bit 1): the same ten passes (j = lane + 32 jj, all < n / 8 = 320) with a constant trip count, so the
        // compiler can issue the weight and activation loads of several passes before the first FMA chain; the same FMAs in the same
        // order (pass ascending, token inside): bitwise the loop below.
#pragma unroll
        for (int jj = 0; jj < 10; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__global__ void __launch_bounds__(64) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast) {
    gdn_ab_body<MAX_T, EXACT_T>(blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
}

// Wider batches: split token rows across CTAs while retaining each row's exact dot order.
__global__ void __launch_bounds__(64) gdn_ab_tiled_kernel(const float* x, const uint16_t* wa, const uint16_t* wb,
                                                          const float* dt, const float* ssm_a, float* gate, float* beta,
                                                          int n, int h_v, int T, int fast) {
    const int first = (int) blockIdx.y * kVerifyNarrowT;
    const int count = min(kVerifyNarrowT, T - first);
    gdn_ab_body<kVerifyNarrowT, false>(blockIdx.x, x + (size_t) first * n, wa, wb, dt, ssm_a,
                                      gate + (size_t) first * h_v, beta + (size_t) first * h_v,
                                      n, h_v, count, fast);
}

// One CTA per row keeps the reference FMA and XOR reduction order.
__global__ void __launch_bounds__(64) gdn_ab_row_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                        const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                        const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                        float* __restrict__ beta, int h_v, int fast) {
    const int t = (int) blockIdx.y;
    gdn_ab_body<1, true>((int) blockIdx.x, x + (size_t) t * 2048u, wa, wb, dt, ssm_a,
                         gate + (size_t) t * h_v, beta + (size_t) t * h_v, 2048, h_v, 1, fast);
}

// 143-amdk (HARO_FUSE_CONVAB): the conv + L2 norm and the a/b projections in ONE launch.  They read different inputs (the qkv
// projection and the layer input) and write different outputs, so they only share a node: blocks [0, conv) run the conv body,
// the following blocks (token row 0 only) the a/b body, each exactly as its own kernel.
template <int MAX_T, bool EXACT_T>
__global__ void __launch_bounds__(S) gdn_conv_ab_kernel(int conv_blocks, float* hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                        float eps, int t_begin, bool commit, const float* __restrict__ x,
                                                        const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v, int T) {
    const int ab_blocks = (2 * h_v + 1) / 2;   // the a/b blocks first: their dot chain is the longer one, so it starts with the first wave
    if ((int) blockIdx.x >= ab_blocks) {
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, (int) blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
    } else if (blockIdx.y == 0 && threadIdx.x < 64) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES
        if constexpr (MAX_T == 32 && !EXACT_T) {
#pragma unroll 1
            for (int j = 0; j < T && j < MAX_T; j += 8) {
                gdn_ab_body<8, false>((int) blockIdx.x, x + (size_t)j*n, wa, wb, dt, ssm_a,
                    gate + (size_t)j*h_v, beta + (size_t)j*h_v, n, h_v, min(T-j, 8));
            }
        } else {
            gdn_ab_body<MAX_T, EXACT_T>((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T);
        }
#else
        gdn_ab_body<MAX_T, EXACT_T>((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T);
#endif
    }
}

// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
// DBG (HARO_DBG_GDN=1, #937): a window count the launch never allowed (n_keep is read from device memory; n_max is the
// rows the window holds) is reported and the commit skipped, where the fault would be a memory-aperture violation
template <int STATE_FMT = 0>
__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n);

template <bool DBG, int STATE_FMT = 0>
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_kernel(float* __restrict__ state,
                                                                  const float* __restrict__ hbuf, int C,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  int h_k, int h_v,
                                                                  const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0) return;
    if (DBG && n > n_max) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0)
            printf("haro DBG: gdn_step_commit: n_keep %d is past the window's %d rows: commit skipped (#937)\n", n, n_max);
        return;
    }
    gdn_step_commit_body<STATE_FMT>(state, hbuf, C, gate, beta, h_k, h_v, n);
}

// engine-latency: gdn_step_commit_kernel for every GDN layer of the commit in one launch (blockIdx.z = the layer); each
// layer's blocks run gdn_step_commit_body on that layer's state and rows, exactly as its own launch did
template <int STATE_FMT = 0>
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_layers_kernel(float* __restrict__ state, long long state_stride,
                                                                         const float* __restrict__ hbuf, long long h_stride,
                                                                         int C, const float* __restrict__ gate,
                                                                         const float* __restrict__ beta, long long gb_stride,
                                                                         int h_k, int h_v, const int32_t* __restrict__ n_keep) {
    const int n = *n_keep;
    if (n <= 0) return;
    const long long z = blockIdx.z;
    gdn_step_commit_body<STATE_FMT>(state + z * state_stride, hbuf + z * h_stride, C, gate + z * gb_stride, beta + z * gb_stride, h_k,
                         h_v, n);
}

// engine-latency: gdn_conv_commit_kernel for every GDN layer in one launch (blockIdx.y = the layer)
__global__ void gdn_conv_commit_layers_kernel(float* __restrict__ hist0, long long hist_stride, const float* __restrict__ qkv0,
                                              long long qkv_stride, int C, const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float* hist = hist0 + (long long) blockIdx.y * hist_stride;
    const float* qkv = qkv0 + (long long) blockIdx.y * qkv_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

template <int STATE_FMT>
__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n) {
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int head = blockIdx.x;
    const int col_local = threadIdx.x;
    const int col = blockIdx.y * 32 + col_local;
    const int rg = threadIdx.y;
    const int tid = rg * 32 + col_local;    // 0 .. 127
    const int qh = head % h_k;
    const int qk = S * h_k;
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    const float q8_sc = (STATE_FMT == 2) ? gdn_q8_load_scale(state, h_v, head, col) : 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<STATE_FMT, false>(state, base_idx + r * row_stride, q8_sc);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
    if constexpr (STATE_FMT == 2) {
        gdn_state_store_q8_col<32>(state, h_v, head, col, rg, col_local, base_idx, row_stride, red, s);
    } else {
#pragma unroll
        for (int r = 0; r < RPG; ++r) gdn_state_store<STATE_FMT>(state, base_idx + r * row_stride, s[r]);
    }
}

// A validated one-row strip has no output consumers. Use the state-only
// recurrence instead of evaluating the output norm into shared dummy rows.
// Stage the 32 values per lane across the reduction to bound register use.
template<int Fmt>
__global__ void __launch_bounds__(128,8) gdn_state_commit_strip(GdnGroups groups,const float* h,
    int channels,const float* gate,const float* beta,int hk,int hv) {
    const int i=blockIdx.z;
    if (*groups.keep[i]!=1) return;
    const int t=groups.first[i],head=blockIdx.x,lc=threadIdx.x,rg=threadIdx.y;
    const int col=blockIdx.y*32+lc,tid=rg*32+lc,row=rg*RPG;
    const int stride=hv*S,base=row*stride+head*S+col;
    const float* in=h+size_t(t)*channels;
    float* st=groups.state[i];
    __shared__ float key[S],red[RG][32],tile[RPG][128];
    key[tid]=in[hk*S+(head%hk)*S+tid];
    const float sc=Fmt==2 ? gdn_q8_load_scale(st,hv,head,col) : 0.f;
    const float decay=__expf(gate[t*hv+head]);
    __syncthreads();
    float dot=0.f;
#pragma unroll 4
    for(int r=0;r<RPG;++r) {
        const float a=gdn_state_load<Fmt,false>(st,base+r*stride,sc);
        tile[r][tid]=a;
        dot=fmaf(a,key[row+r],dot);
    }
    red[rg][lc]=dot;
    __syncthreads();
    const float sum=red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc];
    const float u=(in[2*hk*S+head*S+col]-decay*sum)*beta[t*hv+head];
#pragma unroll 4
    for(int r=0;r<RPG;++r) {
        const float val=fmaf(decay,tile[r][tid],key[row+r]*u);
        if constexpr(Fmt==2) tile[r][tid]=val;
        else gdn_state_store<Fmt>(st,base+r*stride,val);
    }
    if constexpr(Fmt==2) {
        float updated[RPG];
#pragma unroll
        for(int r=0;r<RPG;++r) updated[r]=tile[r][tid];
        gdn_state_store_q8_col<32>(st,hv,head,col,rg,lc,base,stride,red,updated);
    }
}

// The acceptance decision is a device scalar per slot. Recur in FP32 over
// that prefix only. Narrow the persistent state once, after the last step.
// The four row groups reduce in the same order as gdn_step_commit_body.
template<int Fmt>
__global__ void __launch_bounds__(128,8) gdn_state_prefix_strip(GdnGroups groups,const float* h,
    int channels,const float* gate,const float* beta,int hk,int hv) {
    const int i=blockIdx.z,n=*groups.keep[i];
    if(n<1 || n>groups.ntok[i]) return;
    const int head=blockIdx.x,lc=threadIdx.x,rg=threadIdx.y;
    const int col=blockIdx.y*32+lc,tid=rg*32+lc,row=rg*RPG;
    const int stride=hv*S,base=row*stride+head*S+col;
    float* st=groups.state[i];
    __shared__ float key[S],red[RG][32],tile[RPG][128];
    const float sc=Fmt==2 ? gdn_q8_load_scale(st,hv,head,col) : 0.f;
#pragma unroll 4
    for(int r=0;r<RPG;++r) tile[r][tid]=gdn_state_load<Fmt,false>(st,base+r*stride,sc);
#pragma unroll 1
    for(int j=0;j<n;++j) {
        const int t=groups.first[i]+j;
        const float* in=h+size_t(t)*channels;
        __syncthreads();
        key[tid]=in[hk*S+(head%hk)*S+tid];
        const float decay=__expf(gate[t*hv+head]);
        __syncthreads();
        float dot=0.f;
#pragma unroll 4
        for(int r=0;r<RPG;++r) dot=fmaf(tile[r][tid],key[row+r],dot);
        red[rg][lc]=dot;
        __syncthreads();
        const float sum=red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc];
        const float u=(in[2*hk*S+head*S+col]-decay*sum)*beta[t*hv+head];
#pragma unroll 4
        for(int r=0;r<RPG;++r) tile[r][tid]=fmaf(decay,tile[r][tid],key[row+r]*u);
    }
    if constexpr(Fmt==2) {
        float updated[RPG];
#pragma unroll
        for(int r=0;r<RPG;++r) updated[r]=tile[r][tid];
        gdn_state_store_q8_col<32>(st,hv,head,col,rg,lc,base,stride,red,updated);
    } else {
#pragma unroll 4
        for(int r=0;r<RPG;++r) gdn_state_store<Fmt>(st,base+r*stride,tile[r][tid]);
    }
}

// S26 (HARO_QFUSE=1): the q8_1 image of a 32-column block, written by the warp that holds those columns with
// native_quantize_q8_1_kernel's quantizer (the same XOR-tree max and sum, d = amax / 127, roundf(x / d), ds = (d, sum)).
struct GdnQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
    // no contraction: xi is a product here, and fma(a, b, shfl) would round the first sum unlike the separate
    // quantizer, which reads xi from memory (S26 harness: ds.sum differed by 1 ulp without this)
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit (#3948: and its division)
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);   // #606: clamped (the QFUSE path bypassed the finite helper)
}

template <bool ALL_OUT, bool Q, int STATE_FMT = 0>
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && !defined(__HIPCC__)
__global__ void __launch_bounds__(S * RG, 2)
#else
__global__ void __launch_bounds__(S * RG)
#endif
gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     GdnQ81* __restrict__ xq, GdnGroups grp = {}) {
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * S * h_v;
        y += (size_t) f * S * h_v;
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
    }
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using Beam = volatile float;
    __shared__ Beam sk[2][S], sq[2][S];
#else
    __shared__ float sk[2][S], sq[2][S];
#endif
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = head % h_k;
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    if (n > 0) {
        if (rg == 0) sk[0][col] = hbuf[qk + qh * S + col];
        else if (rg == 1 && (ALL_OUT || 0 >= t_out_begin)) sq[0][col] = hbuf[qh * S + col];
    }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
    // One private word per lane and row. No data cross a lane boundary.
    // Bound register pressure on Blackwell and during Q8 writeback.
    // The largest block uses 47,120 bytes, below the static 48 KiB limit.
    constexpr int Saved = __CUDA_ARCH__ >= 1200 || (!ALL_OUT && STATE_FMT==2) ? 20 : 12;
    __shared__ volatile float stash[Saved][RG * S];
    float s[RPG] = {};
    const int owner = rg * S + col;
    auto get_s = [&](int r) { return r < Saved ? stash[r][owner] : s[r]; };
    auto set_s = [&](int r, float value) {
        if (r < Saved) stash[r][owner] = value;
        else s[r] = value;
    };
#else
    float s[RPG];
#endif
    const size_t base_idx = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    const float q8_sc = (STATE_FMT == 2) ? gdn_q8_load_scale(state, h_v, head, col) : 0.0f;
#pragma unroll
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
    for (int r = 0; r < RPG; ++r) set_s(r, gdn_state_load<STATE_FMT, ALL_OUT>(state, base_idx + r * row_stride, q8_sc));
#else
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<STATE_FMT, ALL_OUT>(state, base_idx + r * row_stride, q8_sc);
#endif
    for (int t = 0; t < n; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        __syncthreads();
        if (t + 1 < n) {
            const float* ht_next = ht + C;
            const bool need_next = ALL_OUT || (t + 1 >= t_out_begin);
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg == 1 && need_next) sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
        for (int r = 0; r < RPG; ++r) kv = fmaf(get_s(r), sk[cur][rg * RPG + r], kv);
#else
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
#endif
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!need_out) {
#pragma unroll
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
            for (int r = 0; r < RPG; ++r) set_s(r, fmaf(g, get_s(r), sk[cur][rg * RPG + r] * delta));
#else
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
#endif
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
            set_s(r, fmaf(g, get_s(r), sk[cur][rg * RPG + r] * delta));
#else
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
#endif
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
            o = fmaf(get_s(r), sq[cur][rg * RPG + r], o);
#else
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
#endif
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // every thread takes the shuffles, as the single-token kernel does: inside the `rg == 0` branch hipcc on
        // gfx1151 gave another rounding for 3% of the outputs (gdn_parity section 5 on Aurora)
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
        if constexpr (STATE_FMT == 2) {
            float mx = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
                mx = fmaxf(mx, fabsf(get_s(r)));
#else
                mx = fmaxf(mx, fabsf(s[r]));
#endif
            }
            __syncthreads();
            red_kv[rg][col] = mx;
            __syncthreads();
            const float col_max = fmaxf(fmaxf(red_kv[0][col], red_kv[1][col]), fmaxf(red_kv[2][col], red_kv[3][col]));
            const uint16_t sc_h = __half_as_ushort(__float2half_rn(col_max * (1.0f / 127.0f)));
            const float sc_f = __half2float(__ushort_as_half(sc_h));
            const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            if (rg == 0) {
                uint16_t* sc_tab = reinterpret_cast<uint16_t*>(
                    reinterpret_cast<uint8_t*>(state) + (size_t) S * (size_t) h_v * (size_t) S);
                sc_tab[(size_t) head * S + col] = sc_h;
            }
            int8_t* qp = reinterpret_cast<int8_t*>(state);
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
                const float sv = get_s(r);
#else
                const float sv = s[r];
#endif
                qp[base_idx + r * row_stride] = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, sv * inv)));
            }
        } else {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 1200
            // Blackwell expands the BF16 conversion into integer temporaries.
            // Retire the register tail first, then stream the shared prefix.
#pragma unroll
            for (int r = Saved; r < RPG; ++r) gdn_state_store<STATE_FMT>(state, base_idx + r * row_stride, s[r]);
#pragma unroll 1
            for (int r = 0; r < Saved; ++r) gdn_state_store<STATE_FMT>(state, base_idx + r * row_stride, stash[r][owner]);
#else
#pragma unroll
            for (int r = 0; r < RPG; ++r) gdn_state_store<STATE_FMT>(state, base_idx + r * row_stride, get_s(r));
#endif
#else
#pragma unroll
            for (int r = 0; r < RPG; ++r) gdn_state_store<STATE_FMT>(state, base_idx + r * row_stride, s[r]);
#endif
        }
    }
}

// S25 (HARO_GDN_SPLIT=1): the same recurrence with each head's 128 state columns over 4 blocks of 32 columns
// (128 threads: the same (column, row group) threads, each with the same 32 state rows), so 4x the blocks of
// gdn_step_norm_multi_kernel - which ran one 512-thread block per head (32 blocks) and read the 2 MB state of a layer
// at ~60 GB/s. Every column's arithmetic is the original's; the output norm, which needs all 128 columns of a head,
// moves to gdn_out_norm_kernel: this kernel leaves the unnormalized output `oc` in y and the second kernel sums the
// squares by the same warps (columns 32w..32w+31, the same butterfly) in the same order.
// S26: OUT = false (the commit, whose outputs nobody reads) drops the output reduction and its two barriers; the
// norm kernel below has the old kernel's code shape (S x RG threads, rg 0 holding oc), which makes it bitwise equal -
// the 128-thread version differed from the old kernel by 1 ulp in ~7% of the outputs.
constexpr int GS_COLS = 32;
template<bool OUT, int STATE_FMT = 0>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_step_split_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ hbuf, int C,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ y, int h_k, int h_v, int T,
                                                                      const int32_t* __restrict__ n_keep,
                                                                      int t_out_begin) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;                 // local column
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    const float q8_sc = (STATE_FMT == 2) ? gdn_q8_load_scale(state, h_v, head, col) : 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<STATE_FMT, false>(state, base_idx + r * row_stride, q8_sc);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if (!OUT) continue;
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0 && t >= t_out_begin)
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
        if constexpr (STATE_FMT == 2) {
            gdn_state_store_q8_col<GS_COLS>(state, h_v, head, col, rg, lc, base_idx, row_stride, red, s);
        } else {
#pragma unroll
            for (int r = 0; r < RPG; ++r) gdn_state_store<STATE_FMT>(state, base_idx + r * row_stride, s[r]);
        }
    }
}


// S26: the state-only replay (the commit) with its per-token inputs prefetched - gate, beta and the v column of every
// row up front, the next row's k / q while the current one computes. The arithmetic and its order are
// gdn_step_split_kernel<false>'s (gfx1151 harness: state bitwise equal; 44.5 -> 39.1 us at 1 row, 47.4 -> 40.5 at 2,
// 53.8 -> 42.9 at 4, h_v 48). With outputs the prefetch lost (register pressure), so the window keeps the plain split.
template<int MAXT, int STATE_FMT = 0>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_state_replay_kernel(float* __restrict__ state,
                                                                        const float* __restrict__ hbuf, int C,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta, int h_k,
                                                                        int h_v, int T, const int32_t* __restrict__ n_keep) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int n = n_keep ? *n_keep : T;
    float gv[MAXT], bv[MAXT], vv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < n) {
            gv[t] = gate[(size_t) t * h_v + head];
            bv[t] = beta[(size_t) t * h_v + head];
            vv[t] = hbuf[(size_t) t * C + 2 * qk + head * S + col];
        }
    }
    float kn = 0.0f, qn = 0.0f;
    if (n > 0) { kn = hbuf[qk + qh * S + tid]; qn = hbuf[qh * S + tid]; }
    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    const float q8_sc = (STATE_FMT == 2) ? gdn_q8_load_scale(state, h_v, head, col) : 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<STATE_FMT, false>(state, base_idx + r * row_stride, q8_sc);
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        __syncthreads();
        sk[tid] = kn; sq[tid] = qn;
        __syncthreads();
        if (t + 1 < n) {
            const float* hn = hbuf + (size_t) (t + 1) * C;
            kn = hn[qk + qh * S + tid]; qn = hn[qh * S + tid];
        }
        const float g = __expf(gv[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (vv[t] - g * kv_col) * bv[t];
        float o = 0.0f;   // unused: kept because the measured code had it (without it: 51 us instead of 39 at 1 row)
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        (void) o;
    }
    if (n_keep != nullptr && n > 0) {
        if constexpr (STATE_FMT == 2) {
            gdn_state_store_q8_col<GS_COLS>(state, h_v, head, col, rg, lc, base_idx, row_stride, red, s);
        } else {
#pragma unroll
            for (int r = 0; r < RPG; ++r) gdn_state_store<STATE_FMT>(state, base_idx + r * row_stride, s[r]);
        }
    }
}
// y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) per head and token: gdn_step_norm_multi_kernel's tail with its
// code shape (S x RG threads; rg 0 holds oc, the other row groups contribute 0 to wsum), reading oc from y
template<bool Q>
__global__ void __launch_bounds__(S * RG) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                             float eps, float* __restrict__ y, int h_v, int T,
                                                             const int32_t* __restrict__ n_keep, int t_out_begin,
                                                             GdnQ81* __restrict__ xq) {
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
        sq_part = oc * oc;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void hc_mean_streams_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(size_t) c * n + i];
    out[i] = s / (float) hc;
}

__global__ void route_marginal_stats_kernel(const int32_t* __restrict__ ids, int n, int k, unsigned long long* acc) {
    const int r = threadIdx.x;
    if (r >= n) return;
    int fresh = 0;
    for (int j = 0; j < k; ++j) {
        const int32_t e = ids[r * k + j];
        bool seen = false;
        for (int j2 = 0; j2 < j && !seen; ++j2) seen = ids[r * k + j2] == e;
        for (int r2 = 0; r2 < r && !seen; ++r2)
            for (int j2 = 0; j2 < k && !seen; ++j2) seen = ids[r2 * k + j2] == e;
        if (!seen) ++fresh;
    }
    atomicAdd(acc + r, (unsigned long long) fresh);
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per, const unsigned long long* __restrict__ dst2) {
    const long long total = (long long) *n * per;
    long long kd = -1;
    uint4* d = nullptr;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        if (k != kd) {   // the blob's target, read once per blob a thread visits
            kd = k;
            d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) dst2[k] : dst + k * per;
        }
        d[off] = ((const uint4*) src[k])[off];
    }
}

__global__ void res_patch_kernel(int32_t* __restrict__ table, const volatile int32_t* pairs, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) table[pairs[2 * k]] = pairs[2 * k + 1];
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes,
                                   const unsigned long long* dst2) {
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = dst2 != nullptr && dst2[k] != 0 ? dst2[k] : base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p) {
    const int row = *row_dev;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride; i += (int64_t) gridDim.x * blockDim.x)
        R_dst[i] = R_src[(size_t) row * stride + i];
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
        __threadfence_system();
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

// --pipeline-windows: the drafter's chain, teacher forced (see force_token)
__global__ void force_token_kernel(int32_t* tok, const int32_t* force, int j) {
    const int32_t f = ((const volatile int32_t*) force)[j];
    if (f >= 0) *tok = f;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst2) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2);
    check("fetch_blobs");
}
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, nullptr);
}

void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0) return;
    res_patch_kernel<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, (cudaStream_t) stream>>>(table, pairs, n);
    check("res_patch");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes,
                                                             dst2);
    check("rebase_ptrs");
}
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs(ptr, n, base, blob_bytes, stream, nullptr);
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { std::fprintf(stderr, "ident_hits: n out of range\n"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

namespace {
__global__ void copy_row_to_first_kernel(const int32_t* __restrict__ row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, float* c, int64_t c_n) {
    const int64_t row = *row_dev;
    if (row == 0) return;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = i0; i < a_n; i += st) a[i] = a[row * a_n + i];
    for (int64_t i = i0; i < b_n; i += st) b[i] = b[row * b_n + i];
    for (int64_t i = i0; i < c_n; i += st) c[i] = c[row * c_n + i];
}
}  // namespace

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    copy_row_to_first_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(row_dev, a, a_n, b, b_n, c, c_n);
    check("copy_row_to_first");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                            probs, out_p);
    check("mtp_select");
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    force_token_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(tok, force, j);
    check("force_token");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

#if !defined(HARO_HIP_GFX906)   // wave32 kernels (CUDA and RDNA HIP; wave64 gfx906 keeps the one-block kernels)
namespace {

#if defined(__HIPCC__)
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 32;   // RDNA HIP (#3264): single-warp blocks, no block barrier
#else
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 8;
#endif

// the larger value, on equality the lower index: sampler_greedy_kernel's order
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// a block's (value, index) pick, in thread 0; `none` is the index of no candidate
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            arg_take(ov, oi, bv, bi);
        }
    }
}

// A row's scratch, whatever the launch's row count (one scratch serves windows of every size): its counter, then
// the blocks' values and indices.
struct ArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kArgMaxBlocks];
    int i[kArgMaxBlocks];
};

// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row
__global__ void argmax_rows_kernel(const float* __restrict__ logits, int n, int per_block, int idx_offset,
                                   ArgRow* __restrict__ rows, float* __restrict__ out_val, int32_t* out) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    unsigned* counter = &rows[row].counter;
    float* pv = rows[row].v;
    int* pi = rows[row].i;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float s = l[v];
        if (s > bv) { bv = s; bi = v; }
    }
    arg_block(bv, bi, n);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
        __threadfence();
        last = atomicAdd(counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
    }
    arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        if (out_val != nullptr) out_val[row] = bv;
        out[row] = bi < n ? (bi + idx_offset) : idx_offset;   // no value above -inf: first index in slice
        *counter = 0;
    }
}

__global__ void argmax_merge_halves_kernel(const float* __restrict__ v0, const int32_t* __restrict__ i0,
                                           const float* __restrict__ v1, const int32_t* __restrict__ i1,
                                           int n_rows, int32_t* __restrict__ out) {
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= n_rows) return;
    const float a = v0[r], b = v1[r];
    const float ninf = __int_as_float(0xff800000);
    if (!(a > ninf) && !(b > ninf)) { out[r] = 0; return; }
    out[r] = (b > a) ? i1[r] : i0[r];
}

__global__ void argmax_merge_inplace_kernel(float* __restrict__ best_val, int32_t* __restrict__ best_idx,
                                            const float* __restrict__ cand_val, const int32_t* __restrict__ cand_idx,
                                            int n_rows) {
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= n_rows) return;
    const float a = best_val[r], b = cand_val[r];
    const float ninf = __int_as_float(0xff800000);
    if (!(a > ninf) && !(b > ninf)) {
        best_val[r] = ninf;
        best_idx[r] = 0;
        return;
    }
    if ((b > ninf) && (!(a > ninf) || b > a)) {
        best_val[r] = b;
        best_idx[r] = cand_idx[r];
    }
}

// a row's top-probability scratch: its counter, then its 32 warps' sums
struct TopRow {
    unsigned counter;
    unsigned pad[3];
    float parts[32];
};

// grid (kTopBlocks, rows), 1024 / kTopBlocks threads: thread j of block b is row_top_prob's thread b * blockDim + j
__global__ void row_top_prob_split_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                          float* __restrict__ probs, TopRow* __restrict__ rows) {
    const int row = (int) blockIdx.y;
    float* parts = rows[row].parts;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[ids[row]];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = 0.0f;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (int i = vt; i < n_vocab; i += 1024) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) parts[vt >> 5] = s;
    __threadfence();
    if (blockDim.x > 32) __syncthreads();
    if (threadIdx.x != 0) return;
    if (atomicAdd(&rows[row].counter, 1u) != (unsigned) (gridDim.x - 1)) return;
    __threadfence();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += ((volatile const float*) parts)[w];
    probs[row] = 1.0f / tot;
    rows[row].counter = 0;
}

}  // namespace

uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(ArgRow); }

void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, 0, (ArgRow*) scratch, nullptr, out);
    check("argmax_rows");
}

void argmax_rows_val_idx(const float* logits, int n_rows, int n, int idx_offset, void* scratch, float* out_val,
                         int32_t* out_idx, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, idx_offset, (ArgRow*) scratch, out_val, out_idx);
    check("argmax_rows_val_idx");
}

void argmax_merge_halves(const float* v0, const int32_t* i0, const float* v1, const int32_t* i1, int n_rows,
                         int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int blocks = (n_rows + 255) / 256;
    argmax_merge_halves_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(
        v0, i0, v1, i1, n_rows, out);
    check("argmax_merge_halves");
}

void argmax_merge_inplace(float* best_val, int32_t* best_idx, const float* cand_val, const int32_t* cand_idx,
                          int n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int blocks = (n_rows + 255) / 256;
    argmax_merge_inplace_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(
        best_val, best_idx, cand_val, cand_idx, n_rows);
    check("argmax_merge_inplace");
}

uint64_t row_top_prob_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(TopRow); }

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream) {
    if (n_rows <= 0) return;
    row_top_prob_split_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, ids, probs, (TopRow*) scratch);
    check("row_top_prob_split");
}
#else
uint64_t argmax_rows_scratch_bytes(int) { return 0; }
void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows: not built for this backend\n");
    std::exit(1);
}
void argmax_rows_val_idx(const float*, int, int, int, void*, float*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows_val_idx: not built for this backend\n");
    std::exit(1);
}
void argmax_merge_halves(const float*, const int32_t*, const float*, const int32_t*, int, int32_t*, void*) {
    std::fprintf(stderr, "argmax_merge_halves: not built for this backend\n");
    std::exit(1);
}
void argmax_merge_inplace(float*, int32_t*, const float*, const int32_t*, int, void*) {
    std::fprintf(stderr, "argmax_merge_inplace: not built for this backend\n");
    std::exit(1);
}
uint64_t row_top_prob_scratch_bytes(int) { return 0; }
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}
#endif

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.
__global__ void logits_nonfinite_kernel(const float* __restrict__ logits, int n, int per_block, uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
        bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
}
}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    logits_nonfinite_kernel<<<dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

namespace {
__global__ void or_u32_rows_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] |= src[i];
}
}  // namespace

void or_u32_rows(uint32_t* dst, const uint32_t* src, int n, void* stream) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
    or_u32_rows_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("or_u32_rows");
}

bool multi_block_head_ops() {
#if defined(HARO_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("HARO_MULTI_BLOCK_ARGMAX");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
#if defined(__HIPCC__)
    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4: the only HIP target #3264 was run on), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        arch[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && haro::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 1 : 2;
    }
    return arch[dev] == 1;
#else
    return true;
#endif
#endif
}

bool argmax_rows_wanted() {
#if defined(HARO_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("HARO_ARGMAX_ROWS");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0 && multi_block_head_ops();
#if defined(__HIPCC__)
    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        arch[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && haro::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 1 : 2;
    }
    return arch[dev] == 1 && multi_block_head_ops();
#else
    // sm_80 to sm_89, and sm_7x with HARO_ARGMAX_ROWS_SM70=1: sample_tokens' greedy pick there is the one-block kernel (sm_90+ has the cluster kernel)
    static const bool want = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return false;
        if (major == 7) {   // HARO_ARGMAX_ROWS_SM70=1: opt-in on Volta (measured on sm_70 only)
            const char* e = std::getenv("HARO_ARGMAX_ROWS_SM70");
            return e != nullptr && std::atoi(e) != 0;
        }
        return major == 8;
    }();
    return want && multi_block_head_ops();
#endif
#endif
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

namespace {
// window_ids with a floor read from (mapped) memory when the kernel RUNS: the captured graph keeps the pointer, the
// value changes between sessions.  A floor of 0 gives window_ids' selection exactly (haro::kernels::window_start).
__global__ void window_ids_floor_kernel(int32_t* steps, int window, int32_t* ids, long long stride,
                                        const volatile int32_t* floor_cell) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = haro::kernels::window_start(n_kv, window, *floor_cell);
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream) {
    window_ids_floor_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride,
                                                                                    floor_cell);
    check("window_ids_floor");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_groups(const GdnConvGroups& groups, const float* qkv, const float* conv_w, float* h,
                        int channels, int qk_heads, float eps, bool commit, void* stream) {
    if (groups.n < 1 || groups.n > kGdnStrip || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0) {
        std::fprintf(stderr, "gdn_conv_l2_groups: invalid arguments\n");
        std::exit(1);
    }
    int max_tok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.conv[i] || groups.first[i] < 0 || groups.ntok[i] < 1 ||
            groups.ntok[i] > kVerifyMaxT - groups.first[i] || (commit && groups.ntok[i] != 1)) {
            std::fprintf(stderr, "gdn_conv_l2_groups: invalid group %d\n", i);
            std::exit(1);
        }
        if (groups.ntok[i] > max_tok) max_tok = groups.ntok[i];
    }
    gdn_conv_l2_groups_kernel<<<dim3((unsigned) (channels / S), (unsigned) groups.n, (unsigned) max_tok), S, 0,
                                (cudaStream_t) stream>>>(groups, qkv, conv_w, h, channels, qk_heads, eps, commit);
    check("gdn_conv_l2_groups");
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd % 8 != 0 ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 1) / 2;
    const dim3 grid((unsigned) (conv_blocks + ab_blocks), (unsigned) n_tok);
    cudaStream_t st = (cudaStream_t) stream;
    float* hist = const_cast<float*>(history);
    switch (n_tok) {
        case 1: gdn_conv_ab_kernel<1, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 2: gdn_conv_ab_kernel<2, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 3: gdn_conv_ab_kernel<3, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 4: gdn_conv_ab_kernel<4, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 5: gdn_conv_ab_kernel<5, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 6: gdn_conv_ab_kernel<6, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 7: case 8: gdn_conv_ab_kernel<kVerifyNarrowT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        default: gdn_conv_ab_kernel<kVerifyMaxT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
    }
    check("gdn_conv_ab_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream) {
    // the per-layer commit's kernel choice (gdn_step_norm_multi below): only its state-only kernel is batched here
    static const bool per_layer = [] {
        const char* sp = std::getenv("HARO_GDN_SPLIT");
        const char* cs = std::getenv("HARO_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("HARO_DBG_GDN");
        return (sp && sp[0] == '1') || (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
    }();
    // n_max: the window's rows (kVerifyLongT with --lookup-max-t; both kernels loop over the kept rows, no per-row arrays)
    if (per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyLongT || n_keep == nullptr ||
        h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep);
    const int fmt = gdn_state_fmt();
    if (fmt == 2)
        gdn_step_commit_layers_kernel<2><<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
            n_keep);
    else if (fmt == 1)
        gdn_step_commit_layers_kernel<1><<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
            n_keep);
    else
        gdn_step_commit_layers_kernel<0><<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
            n_keep);
    check("gdn_commit_layers");
    return true;
}

// BW-DENSE HARO_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
static int gdn_ab_fast() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("HARO_SMALL_UNR");
    if (e != nullptr) return (std::atoi(e) >> 1) & 1;
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? ((haro::small_unr_default(ma, mi) >> 1) & 1) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    cudaStream_t st = (cudaStream_t) stream;
    static const bool tiled = [] { const char* v = std::getenv("HARO_GDN_AB_TILED"); return v && v[0] == '1' && v[1] == '\0'; }();
    if ((tiled && n_tok > kVerifyNarrowT) || n_tok > 16) {
        const dim3 grid(blocks, (n_tok + kVerifyNarrowT - 1) / kVerifyNarrowT);
        gdn_ab_tiled_kernel<<<grid, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast());
        check("gdn_ab_tiled");
        return;
    }
    static const bool ab_ref = [] {
        const char* v = std::getenv("HARO_AB_REFERENCE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (haro::continuation::ab_rows(ab_ref, n_embd, n_tok)) {
        const dim3 grid(blocks, (unsigned) n_tok);
        gdn_ab_row_kernel<<<grid, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, h_v, gdn_ab_fast());
        check("gdn_ab_row");
        return;
    }
    switch (n_tok) {
        case 1: gdn_ab_multi_kernel<1, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 2: gdn_ab_multi_kernel<2, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 3: gdn_ab_multi_kernel<3, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 4: gdn_ab_multi_kernel<4, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 5: gdn_ab_multi_kernel<5, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 6: gdn_ab_multi_kernel<6, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 7: case 8: gdn_ab_multi_kernel<kVerifyNarrowT, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        default: gdn_ab_multi_kernel<kVerifyMaxT, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
    }
    check("gdn_ab_multi");
}

void gdn_commit_groups(const GdnGroups& g,const float* qkv,int channels,uint64_t offset,
                       const float* h,const float* gate,const float* beta,int hk,int hv,void* stream) {
    if(g.n<1 || g.n>kGdnStrip || !qkv || !offset || !h || !gate || !beta ||
       hk<1 || hv<1 || hv%hk || hv>4096 || channels<(2*hk+hv)*S) {
        std::fprintf(stderr,"gdn_commit_groups: invalid strip\n");
        std::exit(1);
    }
    bool multi=false;
    for(int j=0;j<g.n;++j) {
        if(!g.state[j] || !g.keep[j] || g.ntok[j]<1 || g.ntok[j]>kVerifyMaxT ||
           g.first[j]<0 || g.first[j]>kVerifyMaxT-g.ntok[j] ||
           (j && g.first[j]<g.first[j-1]+g.ntok[j-1])) {
            std::fprintf(stderr,"gdn_commit_groups: invalid group\n");
            std::exit(1);
        }
        multi |= g.ntok[j]>1;
    }
    if(multi) {
        const dim3 grid(hv,4,g.n),block(32,RG);
        const int fmt=gdn_state_fmt();
        gdn_conv_prefix_strip<<<dim3((channels+255)/256,g.n),256,0,(cudaStream_t)stream>>>(g,qkv,channels,offset);
        check("gdn_conv_prefix_strip");
        if(fmt==2) gdn_state_prefix_strip<2><<<grid,block,0,(cudaStream_t)stream>>>(g,h,channels,gate,beta,hk,hv);
        else if(fmt==1) gdn_state_prefix_strip<1><<<grid,block,0,(cudaStream_t)stream>>>(g,h,channels,gate,beta,hk,hv);
        else gdn_state_prefix_strip<0><<<grid,block,0,(cudaStream_t)stream>>>(g,h,channels,gate,beta,hk,hv);
        check("gdn_state_prefix_strip");
        return;
    }
    gdn_conv_commit_strip<<<dim3((channels+255)/256,g.n),256,0,(cudaStream_t)stream>>>(g,qkv,channels,offset);
    check("gdn_conv_commit_strip");
    const dim3 grid(hv,4,g.n),block(32,RG);
    const int fmt=gdn_state_fmt();
    if(fmt==2) gdn_state_commit_strip<2><<<grid,block,0,(cudaStream_t)stream>>>(g,h,channels,gate,beta,hk,hv);
    else if(fmt==1) gdn_state_commit_strip<1><<<grid,block,0,(cudaStream_t)stream>>>(g,h,channels,gate,beta,hk,hv);
    else gdn_state_commit_strip<0><<<grid,block,0,(cudaStream_t)stream>>>(g,h,channels,gate,beta,hk,hv);
    check("gdn_state_commit_strip");
}

void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream) {
    if (groups.n < 1 || groups.n > kGdnStrip || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.first[i] < 0 || groups.ntok[i] > kVerifyMaxT - groups.first[i] || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    const int fmt = gdn_state_fmt();
    if (commit) {
        if (fmt == 2) gdn_step_norm_multi_kernel<false, false, 2><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
        else if (fmt == 1) gdn_step_norm_multi_kernel<false, false, 1><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
        else gdn_step_norm_multi_kernel<false, false, 0><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    } else {
        if (fmt == 2) gdn_step_norm_multi_kernel<true, false, 2><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
        else if (fmt == 1) gdn_step_norm_multi_kernel<true, false, 1><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
        else gdn_step_norm_multi_kernel<true, false, 0><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    }
    check("gdn_step_norm_groups");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out) {
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (HARO_QFUSE)
    // n_tok: up to kVerifyLongT (a long window's second token group replays the state from its first token); the
    // default kernels loop over the tokens, the HARO_GDN_SPLIT ones hold kVerifyMaxT per thread
    // Flash-GDN2: enable split-column 128-block recurrence by default (4x higher sm_86 SM occupancy, 0-ulp bit-exact!)
    // Toggleable via HARO_FLASH_GDN2=0 (or legacy HARO_GDN_SPLIT=0) for exact A/B comparison.
    static const bool split = [] {
        if (const char* h = std::getenv("HARO_FLASH_GDN2"); h && h[0]) return h[0] != '0';
        if (const char* v = std::getenv("HARO_GDN_SPLIT"); v && v[0]) return v[0] != '0';
        return true;
    }();
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyLongT) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
    // S26 / Flash-GDN2: the split runs where it is faster (commit & windows of 2+ rows, n_tok <= kVerifyMaxT) - bitwise equal!
    const int fmt = gdn_state_fmt();
    if (split && n_tok <= kVerifyMaxT && (t_out_begin >= n_tok || n_tok - t_out_begin >= 2)) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        if (t_out_begin >= n_tok) {   // no outputs (the commit): the state only
            if (n_tok > kVerifyNarrowT) {
                if (fmt == 2) gdn_state_replay_kernel<kVerifyMaxT, 2><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
                else if (fmt == 1) gdn_state_replay_kernel<kVerifyMaxT, 1><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
                else gdn_state_replay_kernel<kVerifyMaxT, 0><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            } else {
                if (fmt == 2) gdn_state_replay_kernel<kVerifyNarrowT, 2><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
                else if (fmt == 1) gdn_state_replay_kernel<kVerifyNarrowT, 1><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
                else gdn_state_replay_kernel<kVerifyNarrowT, 0><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            }
        } else {
            if (fmt == 2) gdn_step_split_kernel<true, 2><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            else if (fmt == 1) gdn_step_split_kernel<true, 1><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            else gdn_step_split_kernel<true, 0><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) gdn_out_norm_kernel<true><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_out_norm_kernel<false><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    static const bool commit_split = [] {
        const char* e = std::getenv("HARO_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0';
    }();
    if (commit_split && n_keep != nullptr && t_out_begin >= n_tok) {
        static const bool dbg = [] { const char* e = std::getenv("HARO_DBG_GDN"); return e && e[0] == '1'; }();
        if (dbg) {
            if (fmt == 2) gdn_step_commit_kernel<true, 2><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            else if (fmt == 1) gdn_step_commit_kernel<true, 1><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            else gdn_step_commit_kernel<true, 0><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        } else {
            if (fmt == 2) gdn_step_commit_kernel<false, 2><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            else if (fmt == 1) gdn_step_commit_kernel<false, 1><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            else gdn_step_commit_kernel<false, 0><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        }
        check("gdn_step_commit");
        return;
    }
    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
    if (xq && t_out_begin < n_tok) {
        if (all_out) {
            if (fmt == 2) gdn_step_norm_multi_kernel<true, true, 2><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
            else if (fmt == 1) gdn_step_norm_multi_kernel<true, true, 1><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
            else gdn_step_norm_multi_kernel<true, true, 0><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
        } else {
            if (fmt == 2) gdn_step_norm_multi_kernel<false, true, 2><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
            else if (fmt == 1) gdn_step_norm_multi_kernel<false, true, 1><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_step_norm_multi_kernel<false, true, 0><<<g1, b1, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
        }
    } else if (all_out) {
        if (fmt == 2) gdn_step_norm_multi_kernel<true, false, 2><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
        else if (fmt == 1) gdn_step_norm_multi_kernel<true, false, 1><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
        else gdn_step_norm_multi_kernel<true, false, 0><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
    } else {
        if (fmt == 2) gdn_step_norm_multi_kernel<false, false, 2><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
        else if (fmt == 1) gdn_step_norm_multi_kernel<false, false, 1><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
        else gdn_step_norm_multi_kernel<false, false, 0><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
    }
    check("gdn_step_norm_multi");
}

// -1 (HARO_BOUNDED_SPIN=1, default off): an in-kernel cap on the CUDA host-flag spins below Windows' 2 s TDR
// (HARO_BOUNDED_SPIN_MS, default 1200, 1..1900), as the HIP-on-Windows build already has.  A capped wait sets the mapped
// word g_spin_err_h and returns; the verifier discards that window (bounded_spin_take).  Off: cap 0, today's unbounded loop.
namespace {
uint32_t* g_spin_err_h = nullptr;            // mapped, portable host word
uint32_t* g_spin_err_d = nullptr;            // its device alias
unsigned long long g_spin_cap_ns = 0ull;     // 0 = unbounded (today)
std::once_flag g_spin_once;
}  // namespace

void bounded_spin_init() {
    std::call_once(g_spin_once, [] {
        const char* e = std::getenv("HARO_BOUNDED_SPIN");
        if (e == nullptr || e[0] != '1') return;
        const char* m = std::getenv("HARO_BOUNDED_SPIN_MS");
        long long ms = m != nullptr ? std::atoll(m) : 1200;
        if (ms < 1 || ms > 1900) ms = 1200;
        if (cudaHostAlloc((void**) &g_spin_err_h, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            g_spin_err_h = nullptr;
            std::fprintf(stderr, "haro: HARO_BOUNDED_SPIN=1 ignored (mapped error word allocation failed)\n");
            return;
        }
        *(volatile uint32_t*) g_spin_err_h = 0u;
        if (cudaHostGetDevicePointer((void**) &g_spin_err_d, g_spin_err_h, 0) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(g_spin_err_h);
            g_spin_err_h = nullptr;
            return;
        }
        g_spin_cap_ns = (unsigned long long) ms * 1000000ull;
        std::fprintf(stderr, "haro: HARO_BOUNDED_SPIN=1: GPU flag waits capped at %lld ms\n", ms);
    });
}

uint32_t bounded_spin_take() {
    if (g_spin_err_h == nullptr) return 0u;
    const uint32_t v = *(volatile uint32_t*) g_spin_err_h;
    if (v != 0u) *(volatile uint32_t*) g_spin_err_h = 0u;
    return v;
}

namespace {
// the GPU's clock in ns (the same sources as gpu_stamp_kernel)
__device__ __forceinline__ unsigned long long haro_now_ns() {
    unsigned long long t;
#if defined(HARO_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value, unsigned long long cap_ns, uint32_t* err) {
#if defined(__HIPCC__) && defined(_WIN32)
    // Windows WDDM enforces a strict 2,000 ms TdrDelay; cap a single spin to 1,200 ms so an extreme
    // host/NVMe stall never resets the display driver.
    constexpr unsigned long long kWddmTdrEscapeNs = 1'200'000'000ull;
    const unsigned long long t0 = haro_now_ns();
    uint32_t iter = 0;
    while (*flag < value) {
        haro_spin_pause();
        if ((++iter & 255u) == 0u && haro_now_ns() - t0 > kWddmTdrEscapeNs) break;
    }
#else
    if (cap_ns == 0ull) {
        while (*flag < value) haro_spin_pause();
    } else {   // -1
        const unsigned long long t0 = haro_now_ns();
        uint32_t iter = 0;
        while (*flag < value) {
            haro_spin_pause();
            if ((++iter & 255u) == 0u && haro_now_ns() - t0 > cap_ns) {
                *(volatile uint32_t*) err = 1u;
                break;
            }
        }
    }
#endif
    __threadfence_system();
}

// the overlapped split's hand-off wait, bounded: spin until *flag >= value, or give up after timeout_ns (0: never),
// marking *err = 1 (mapped) so the host fails the window instead of using a stale hand-off.  The window's later
// kernels still run (on whatever the hand-off buffer holds) so the graph completes and no stream is left hanging.
__global__ void wait_handoff_kernel(const volatile uint32_t* flag, uint32_t value, uint32_t* err,
                                    unsigned long long timeout_ns) {
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kWddmCapNs = 1'200'000'000ull;
    if (timeout_ns == 0ull || timeout_ns > kWddmCapNs) timeout_ns = kWddmCapNs;
#endif
    const unsigned long long t0 = timeout_ns ? haro_now_ns() : 0ull;
    while (*flag < value) {
        haro_spin_pause();
        if (timeout_ns && haro_now_ns() - t0 > timeout_ns) {
            *(volatile uint32_t*) err = 1u;
            __threadfence_system();
            return;
        }
    }
    __threadfence_system();
}

__global__ void handoff_publish_kernel(float* dst, const float* __restrict__ a, int64_t na, const float* __restrict__ b,
                                       int64_t nb, const float* __restrict__ c, int64_t nc, uint32_t* counter,
                                       uint32_t* flag, const volatile uint32_t* drop) {
    const int64_t n = na + nb + nc;
    volatile float* const out = dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = i < na ? a[i] : i < na + nb ? b[i - na] : c[i - na - nb];
    __threadfence_system();   // this thread's stores reach host memory before the block counts itself done
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {   // every block's payload is out: raise the next stage's flag
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {   // test hook (HARO_TEST_HANDOFF_DROP): a lost publish
                *(volatile uint32_t*) flag = 1u;
                __threadfence_system();
            }
        }
    }
}

// wait_flag_ge, with the GPU's clock as it arrives (t_in) and as it leaves (t_out), either may be null
__global__ void wait_flag_ge_stamped_kernel(const volatile uint32_t* flag, uint32_t value, volatile unsigned long long* t_in,
                                            volatile unsigned long long* t_out, unsigned long long cap_ns, uint32_t* err) {
    if (t_in != nullptr) *t_in = haro_now_ns();
    if (cap_ns == 0ull) {
        while (*flag < value) haro_spin_pause();
    } else {   // -1
        const unsigned long long t0 = haro_now_ns();
        uint32_t iter = 0;
        while (*flag < value) {
            haro_spin_pause();
            if ((++iter & 255u) == 0u && haro_now_ns() - t0 > cap_ns) {
                *(volatile uint32_t*) err = 1u;
                break;
            }
        }
    }
    __threadfence_system();
    if (t_out != nullptr) *t_out = haro_now_ns();
}
}  // namespace

void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
    wait_handoff_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, err, timeout_ns);
    check("wait_handoff");
}

void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    const int64_t n = na + nb + nc;
    if (n <= 0 || dst == nullptr || counter == nullptr || flag == nullptr) {
        std::fprintf(stderr, "handoff_publish: invalid arguments\n");
        std::exit(1);
    }
    const int64_t nb256 = (n + 255) / 256;
    const int blocks = (int) (nb256 < 64 ? nb256 : 64);
    handoff_publish_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, a, na, b, nb, c, nc, counter, flag, drop);
    check("handoff_publish");
}

namespace {
// one thread per window entry: up to kVerifyNarrowT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries).  A window of 9..16 rows (up to 160 entries) runs the same kernel on 256 threads;
// one block size per window class, so a narrow window launches exactly the 128-thread kernel it always did.
constexpr int kResidentPlanNarrow = 128;
constexpr int kResidentPlanMax = kVerifyMaxT > 16 ? 512 : (kVerifyMaxT > kVerifyNarrowT ? 256 : kResidentPlanNarrow);
static_assert(kVerifyNarrowT * 10 <= kResidentPlanNarrow, "resident_plan: one thread per entry");
static_assert(kVerifyMaxT * 10 <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[NT / 32] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 512 && kResidentPlanMax % 32 == 0, "resident_plan: at most 16 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");
template <int NT, bool AllowPartial = false>
__global__ void __launch_bounds__(NT) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }
    }
    __syncthreads();
    if constexpr (!AllowPartial) {
        if (s_bad) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
                pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n && (!AllowPartial || slot >= 0)) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            groups += (s_wsum[w] & 0xffff);
            entries += (s_wsum[w] >> 16);
        }
        const int final_entries = AllowPartial ? entries : n;
        start[groups] = final_entries;
        start2[0] = final_entries;
        counts[0] = groups;
        counts[1] = final_entries;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}


__device__ __forceinline__ int32_t topk_256x8_warp(const float* __restrict__ logits,
                                                    int32_t* __restrict__ ids,
                                                    float* __restrict__ weights) {
    const int lane = threadIdx.x;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = w_raw / selected_sum;
    }
    return sel_eid;
}

__global__ void __launch_bounds__(32) route_and_plan_256x8_t1_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    const int32_t eid = topk_256x8_warp(logits, ids, weights);
    const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (lane < 8) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        counts[0] = 8;
        counts[1] = 8;
        counts[2] = 0;
    }
}

__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[32];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();
    if (tk != 0) return;

    const int n = n_tok * 8;
    const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane >> 3;
    }
    if (lane == 31) {
        const int n_grp = pref & 0xffff;
        start[n_grp] = n;
        start2[0] = n;
        counts[0] = n_grp;
        counts[1] = n;
        counts[2] = 0;
    }
}

__global__ void __launch_bounds__(256) route_and_plan_256x8_m8_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_grp_start[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 64;
    if (tid < 64) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else atomicMin(&s_first[eid], tid);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        f = s_first[eid];
        rank_in_grp = atomicAdd(&s_cnt[f], 1);
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 64) {
        const bool is_first = (tid < n) && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (tid == 31) s_w0_tot = pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (tk == 1) pref += s_w0_tot;
        const int excl = pref - my_pack;
        if (tid < n && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 63) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

// Fused top-8 MoE router + all-resident grouped planner for n_tok = 9..16 (n = 72..128 pairs, 1 CTA, 2.6 KB smem).
__global__ void __launch_bounds__(512) route_and_plan_256x8_m16_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[128];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_grp_start[128];
    __shared__ int32_t s_w_tot[4];
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 128;
    if (tid < 128) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else atomicMin(&s_first[eid], tid);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        f = s_first[eid];
        rank_in_grp = atomicAdd(&s_cnt[f], 1);
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 128) {
        const bool is_first = (tid < n) && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (lane == 31) s_w_tot[tk] = pref;
    }
    __syncthreads();

    if (tid < 128) {
        int warp_off = 0;
        for (int w = 0; w < tk; ++w) warp_off += s_w_tot[w];
        pref += warp_off;
        const int excl = pref - my_pack;
        if (tid < n && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 127) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx,
                                                                uint32_t* skip, uint32_t ring,
                                                                volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    const int32_t eid = (lane < n) ? ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Fast path for T == 1 (n == k): all k top experts of one token are strictly distinct!
    if (n == k) {
        if (lane < n) {
            ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[lane] = lane;
            dst[lane] = lane;
            tok[lane] = 0;
        }
        if (lane == 0) {
            start[n] = n;
            start2[0] = n;
            counts[0] = n;
            counts[1] = n;
            counts[2] = 0;
            if (skip != nullptr) { __threadfence(); *skip = ring; }
        }
        return;
    }

    // T == 2..4 (n <= 32): single-cycle Ampere __match_any_sync grouping, zero shared memory, zero barriers!
    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int groups = __shfl_sync(0xffffffffu, pref, 31) & 0xffff;
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) resident_hits_plan_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = threadIdx.x;

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        s_ids[tid] = slot >= 0 ? eid : -1;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    if (hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (hit && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        const int entries = tot >> 16;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) route_tail_renorm_kernel(const int32_t* __restrict__ ids, float* __restrict__ w,
                                                               const int32_t* __restrict__ res, int n_tok, int k,
                                                               int n_expert, int tail_rank) {
    __shared__ int32_t s_ids[NT];
    __shared__ uint8_t s_skip[NT];
    const int tid = threadIdx.x;
    const int n = n_tok * k;

    int32_t eid = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    uint8_t sk = 0;
    if (tid < n && eid >= 0 && eid < n_expert && res[eid] < 0) {
        int min_r = k;
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                const int rj = j % k;
                if (rj < min_r) min_r = rj;
            }
        }
        if (min_r >= tail_rank) sk = 1;
    }
    s_skip[tid] = sk;
    __syncthreads();

    if (tid < n_tok) {
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            const float wr = w[tid * k + r];
            orig_sum += wr;
            if (!s_skip[tid * k + r]) kept_sum += wr;
        }
        if (kept_sum > 0.0f && kept_sum < orig_sum) {
            const float scale = orig_sum / kept_sum;
            for (int r = 0; r < k; ++r) {
                w[tid * k + r] = s_skip[tid * k + r] ? 0.0f : (w[tid * k + r] * scale);
            }
        }
    }
}
// The same plan in one block of 128 threads (n <= 128): thread i owns entry i. Groups are the distinct experts in
// order of first occurrence; group g's entries are its occurrences in increasing i - exactly the loop above
// (S26: the one-thread loop took ~44 us per call on gfx1151, 48 per window).
__global__ void resident_plan_par_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                         int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                         long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                         uint32_t ring) {
    __shared__ int32_t s_id[128];
    __shared__ int s_first[128], s_size[128];
    __shared__ int s_bad;
    const int i = threadIdx.x;
    if (i == 0) s_bad = 0;
    __syncthreads();
    int32_t e = -1;
    if (i < n) {
        e = ids[i];
        s_id[i] = e;
        if (e < 0 || e >= n_expert || res[e] < 0) s_bad = 1;
    }
    __syncthreads();
    if (s_bad) { if (i == 0) *skip = 0; return; }
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            const bool same = s_id[j] == e;
            if (same && j < first) first = j;
            if (same && j < i) ++rank;
            size += same;
        }
    }
    if (i < n) { s_first[i] = first; s_size[i] = size; }
    __syncthreads();
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (i < n) {
        // group of entry i = the number of first occurrences before `first`; its start = their sizes' sum
        int group = 0, gstart = 0;
        for (int j = 0; j < first; ++j)
            if (s_first[j] == j) { ++group; gstart += s_size[j]; }
        if (i == first) {
            const int32_t slot = res[e];
            ptr[group] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[group] = gstart;
        }
        dst[gstart + rank] = i;
        tok[gstart + rank] = i / k;
        if (i == 0) {
            int groups = 0;
            for (int j = 0; j < n; ++j) groups += s_first[j] == j;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __threadfence();
    __syncthreads();
    if (i == 0) *skip = ring;
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip,
                                       unsigned long long cap_ns, uint32_t* err) {
    if (*skip == value) return;
    if (cap_ns == 0ull) {
        while (*flag < value) haro_spin_pause();
    } else {   // -1
        const unsigned long long t0 = haro_now_ns();
        uint32_t iter = 0;
        while (*flag < value) {
            haro_spin_pause();
            if ((++iter & 255u) == 0u && haro_now_ns() - t0 > cap_ns) {
                *(volatile uint32_t*) err = 1u;
                break;
            }
        }
    }
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

template <int NT>
__global__ void __launch_bounds__(NT) resident_plan_topp_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ weights,
    int n, int k, const int32_t* __restrict__ res, int n_expert,
    const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, uint32_t* skip, uint32_t ring,
    volatile uint32_t* plan_err, bool allow_partial, unsigned long long* stats_4)
{
    constexpr int NW = NT / 32;
    __shared__ int32_t s_raw_ids[NT];
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;

    int32_t raw_eid = -1;
    int32_t eid = -1;
    int32_t slot = -1;
    bool active = false;
    if (tid < n) {
        raw_eid = ids[tid];
        s_raw_ids[tid] = raw_eid;
        const float wt = weights[tid];
        if (wt != 0.0f) {
            if (raw_eid >= 0 && raw_eid < n_expert) {
                slot = res[raw_eid];
                if (slot >= 0) {
                    eid = raw_eid;
                    active = true;
                } else if (!allow_partial) {
                    s_bad = 1;
                }
            } else if (!allow_partial) {
                s_bad = 1;
            }
        }
        s_ids[tid] = active ? eid : -1;
    } else {
        s_raw_ids[tid] = -1;
        s_ids[tid] = -1;
    }
    __syncthreads();

    if (s_bad) {
        if (tid == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (active) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (active && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (active) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            groups += (s_wsum[w] & 0xffff);
            entries += (s_wsum[w] >> 16);
        }
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
        if (stats_4 != nullptr) {
            int raw_groups = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t r = s_raw_ids[i];
                if (r < 0 || r >= n_expert) continue;
                bool dup = false;
                for (int j = 0; j < i; ++j) {
                    if (s_raw_ids[j] == r) { dup = true; break; }
                }
                if (!dup) ++raw_groups;
            }
            const unsigned long long grp_skip = (raw_groups > groups) ? (unsigned long long)(raw_groups - groups) : 0ULL;
            const unsigned long long slab_skip = (n > entries) ? (unsigned long long)(n - entries) : 0ULL;
            atomicAdd(&stats_4[0], (unsigned long long)raw_groups);
            atomicAdd(&stats_4[1], (unsigned long long)groups);
            atomicAdd(&stats_4[2], grp_skip);
            atomicAdd(&stats_4[3], slab_skip);
        }
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err,
                   bool allow_partial) {
    if (allow_partial) {
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, true><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, true><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    } else {
        if (n_entries <= 32) {
            resident_plan_warp_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
        } else if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, false><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, false><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    }
    check("resident_plan");
}

void resident_plan_topp(const int32_t* ids, const float* weights, int n_entries, int k,
                        const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                        int32_t* plan, long long capx, uint32_t* skip, uint32_t ring,
                        void* stream, uint32_t* plan_err, bool allow_partial,
                        unsigned long long* stats_4) {
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax) {
            resident_plan_topp_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, weights, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                blob, plan, capx, skip, ring, plan_err, allow_partial, stats_4);
        } else {
            std::fprintf(stderr, "resident_plan_topp: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        resident_plan_topp_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, weights, n_entries, k, res_layer, n_expert, cache_base, slot_off,
            blob, plan, capx, skip, ring, plan_err, allow_partial, stats_4);
    }
    check("resident_plan_topp");
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    } else if (n_tok <= 4) {
        route_and_plan_256x8_m4_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    } else if (n_tok <= 8) {
        route_and_plan_256x8_m8_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    } else {
        route_and_plan_256x8_m16_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    }
    check("route_and_plan_256x8");
}

__device__ __forceinline__ int32_t topk_256x8_warp_topp(
    const float* __restrict__ logits,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    float p_thresh,
    int k_min,
    unsigned long long* __restrict__ stats_7,
    int32_t& out_raw_eid,
    int& out_k_eff) {
    const int lane = threadIdx.x;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    const float p = (lane < 8) ? (w_raw / selected_sum) : 0.0f;

    int kmin_c = k_min;
    if (kmin_c < 1) kmin_c = 1;
    if (kmin_c > 8) kmin_c = 8;

    float cum = p;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
        const float n = __shfl_up_sync(0xffffffffu, cum, off);
        if (lane >= off && lane < 8) cum += n;
    }
    const float total = __shfl_sync(0xffffffffu, cum, 7);
    int k_eff = 8;
    float scale = 1.0f;
    if (total > 0.0f) {
        const float prev_cum = __shfl_up_sync(0xffffffffu, cum, 1);
        const float cum_before = (lane == 0) ? 0.0f : prev_cum;
        const float target = p_thresh * total;
        const unsigned need_mask = __ballot_sync(0xffffffffu, (lane < 8) && (cum_before < target));
        k_eff = __popc(need_mask);
        if (k_eff < kmin_c) k_eff = kmin_c;
        if (k_eff > 8) k_eff = 8;
        const float kept_sum = __shfl_sync(0xffffffffu, cum, k_eff - 1);
        if (kept_sum > 0.0f) scale = total / kept_sum;
    }
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = (lane < k_eff) ? (p * scale) : 0.0f;
    }
    if (lane == 0 && stats_7 != nullptr) {
        atomicAdd(&stats_7[0], 1ULL);
        atomicAdd(&stats_7[1], static_cast<unsigned long long>(k_eff));
        atomicAdd(&stats_7[2], static_cast<unsigned long long>(8 - k_eff));
    }
    out_raw_eid = (lane < 8) ? sel_eid : -1;
    out_k_eff = k_eff;
    return (lane < k_eff) ? sel_eid : -1;
}

__global__ void __launch_bounds__(32) route_and_plan_256x8_topp_t1_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, float p_thresh, int k_min,
    unsigned long long* __restrict__ stats_7, volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    int32_t raw_eid = -1;
    int k_eff = 8;
    const int32_t active_eid = topk_256x8_warp_topp(logits, ids, weights, p_thresh, k_min, stats_7, raw_eid, k_eff);
    const bool active = (lane < k_eff);
    const int32_t slot = (active && active_eid >= 0 && active_eid < 256) ? res[active_eid] : -1;
    if (__any_sync(0xffffffffu, active && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (active) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[k_eff] = k_eff;
        start2[0] = k_eff;
        counts[0] = k_eff;
        counts[1] = k_eff;
        counts[2] = 0;
        if (stats_7 != nullptr) {
            const unsigned long long sk = static_cast<unsigned long long>(8 - k_eff);
            atomicAdd(&stats_7[3], 8ULL);
            atomicAdd(&stats_7[4], static_cast<unsigned long long>(k_eff));
            atomicAdd(&stats_7[5], sk);
            atomicAdd(&stats_7[6], sk);
        }
    }
}

__global__ void __launch_bounds__(128) route_and_plan_256x8_topp_m4_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, float p_thresh, int k_min,
    unsigned long long* __restrict__ stats_7, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[32];
    __shared__ int32_t s_raw[32];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    int32_t raw_eid = -1;
    int k_eff = 8;
    const int32_t active_eid = topk_256x8_warp_topp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8,
                                                     p_thresh, k_min, stats_7, raw_eid, k_eff);
    if (lane < 8) {
        s_ids[tk * 8 + lane] = active_eid;
        s_raw[tk * 8 + lane] = raw_eid;
    }
    __syncthreads();
    if (tk != 0) return;

    const int n = n_tok * 8;
    const int32_t raw_e = (lane < n) ? s_raw[lane] : (-2 - lane);
    const int32_t a_e = (lane < n) ? s_ids[lane] : -1;
    const bool active = (lane < n && a_e >= 0);
    const int32_t eid = active ? a_e : (-2 - lane);
    const int32_t slot = (active && a_e < 256) ? res[a_e] : -1;
    if (__any_sync(0xffffffffu, active && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned active_mask = __ballot_sync(0xffffffffu, active);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active_mask;
    const int first_j = active ? (__ffs(match) - 1) : lane;
    const bool is_first = active && (first_j == lane);
    const int rank_in_group = active ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (active) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane >> 3;
    }
    const unsigned raw_valid = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned raw_match = __match_any_sync(0xffffffffu, raw_e) & raw_valid;
    const bool raw_first = (lane < n) && ((__ffs(raw_match) - 1) == lane);
    const int raw_groups = __popc(__ballot_sync(0xffffffffu, raw_first));
    if (lane == 31) {
        const int n_grp = pref & 0xffff;
        const int n_ent = pref >> 16;
        start[n_grp] = n_ent;
        start2[0] = n_ent;
        counts[0] = n_grp;
        counts[1] = n_ent;
        counts[2] = 0;
        if (stats_7 != nullptr) {
            const unsigned long long gs = (raw_groups > n_grp) ? (unsigned long long)(raw_groups - n_grp) : 0ULL;
            const unsigned long long ss = (n > n_ent) ? (unsigned long long)(n - n_ent) : 0ULL;
            atomicAdd(&stats_7[3], (unsigned long long)raw_groups);
            atomicAdd(&stats_7[4], (unsigned long long)n_grp);
            atomicAdd(&stats_7[5], gs);
            atomicAdd(&stats_7[6], ss);
        }
    }
}

__global__ void __launch_bounds__(256) route_and_plan_256x8_topp_m8_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, float p_thresh, int k_min,
    unsigned long long* __restrict__ stats_7, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[64];
    __shared__ uint32_t s_raw_bm[8];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_grp_start[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 64;
    if (tid < 64) s_cnt[tid] = 0;
    if (tid < 8) s_raw_bm[tid] = 0u;
    if (tid == 0) s_err = 0;

    int32_t raw_eid = -1;
    int k_eff = 8;
    const int32_t active_eid = topk_256x8_warp_topp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8,
                                                     p_thresh, k_min, stats_7, raw_eid, k_eff);
    if (lane < 8) {
        s_ids[tk * 8 + lane] = active_eid;
        if (raw_eid >= 0 && raw_eid < 256) atomicOr(&s_raw_bm[raw_eid >> 5], 1u << (raw_eid & 31));
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    bool active = false;
    if (tid < n) {
        eid = s_ids[tid];
        if (eid >= 0) {
            slot = (eid < 256) ? res[eid] : -1;
            if (slot < 0) s_err = 1;
            else { active = true; atomicMin(&s_first[eid], tid); }
        }
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (active) {
        f = s_first[eid];
        rank_in_grp = atomicAdd(&s_cnt[f], 1);
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 64) {
        const bool is_first = active && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (tid == 31) s_w0_tot = pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (tk == 1) pref += s_w0_tot;
        const int excl = pref - my_pack;
        if (active && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 63) {
            const int n_grp = pref & 0xffff;
            const int n_ent = pref >> 16;
            start[n_grp] = n_ent;
            start2[0] = n_ent;
            counts[0] = n_grp;
            counts[1] = n_ent;
            counts[2] = 0;
            if (stats_7 != nullptr) {
                int raw_groups = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) raw_groups += __popc(s_raw_bm[i]);
                const unsigned long long gs = (raw_groups > n_grp) ? (unsigned long long)(raw_groups - n_grp) : 0ULL;
                const unsigned long long ss = (n > n_ent) ? (unsigned long long)(n - n_ent) : 0ULL;
                atomicAdd(&stats_7[3], (unsigned long long)raw_groups);
                atomicAdd(&stats_7[4], (unsigned long long)n_grp);
                atomicAdd(&stats_7[5], gs);
                atomicAdd(&stats_7[6], ss);
            }
        }
    }
    __syncthreads();

    if (active) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

__global__ void __launch_bounds__(512) route_and_plan_256x8_topp_m16_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, float p_thresh, int k_min,
    unsigned long long* __restrict__ stats_7, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[128];
    __shared__ uint32_t s_raw_bm[8];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_grp_start[128];
    __shared__ int32_t s_w_tot[4];
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 128;
    if (tid < 128) s_cnt[tid] = 0;
    if (tid < 8) s_raw_bm[tid] = 0u;
    if (tid == 0) s_err = 0;

    int32_t raw_eid = -1;
    int k_eff = 8;
    const int32_t active_eid = topk_256x8_warp_topp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8,
                                                     p_thresh, k_min, stats_7, raw_eid, k_eff);
    if (lane < 8) {
        s_ids[tk * 8 + lane] = active_eid;
        if (raw_eid >= 0 && raw_eid < 256) atomicOr(&s_raw_bm[raw_eid >> 5], 1u << (raw_eid & 31));
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    bool active = false;
    if (tid < n) {
        eid = s_ids[tid];
        if (eid >= 0) {
            slot = (eid < 256) ? res[eid] : -1;
            if (slot < 0) s_err = 1;
            else { active = true; atomicMin(&s_first[eid], tid); }
        }
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (active) {
        f = s_first[eid];
        rank_in_grp = atomicAdd(&s_cnt[f], 1);
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 128) {
        const bool is_first = active && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (lane == 31) s_w_tot[tk] = pref;
    }
    __syncthreads();

    if (tid < 128) {
        int warp_off = 0;
        for (int w = 0; w < tk; ++w) warp_off += s_w_tot[w];
        pref += warp_off;
        const int excl = pref - my_pack;
        if (active && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 127) {
            const int n_grp = pref & 0xffff;
            const int n_ent = pref >> 16;
            start[n_grp] = n_ent;
            start2[0] = n_ent;
            counts[0] = n_grp;
            counts[1] = n_ent;
            counts[2] = 0;
            if (stats_7 != nullptr) {
                int raw_groups = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) raw_groups += __popc(s_raw_bm[i]);
                const unsigned long long gs = (raw_groups > n_grp) ? (unsigned long long)(raw_groups - n_grp) : 0ULL;
                const unsigned long long ss = (n > n_ent) ? (unsigned long long)(n - n_ent) : 0ULL;
                atomicAdd(&stats_7[3], (unsigned long long)raw_groups);
                atomicAdd(&stats_7[4], (unsigned long long)n_grp);
                atomicAdd(&stats_7[5], gs);
                atomicAdd(&stats_7[6], ss);
            }
        }
    }
    __syncthreads();

    if (active) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

void route_and_plan_256x8_topp(const float* logits, int32_t* ids, float* weights, int n_tok,
                               const int32_t* res_layer, const uint8_t* cache_base,
                               const unsigned long long* slot_off, long long blob, int32_t* plan,
                               long long capx, float p_thresh, int k_min,
                               unsigned long long* stats_7, void* stream, uint32_t* plan_err) {
    if (n_tok == 1) {
        route_and_plan_256x8_topp_t1_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, p_thresh, k_min, stats_7, plan_err);
    } else if (n_tok <= 4) {
        route_and_plan_256x8_topp_m4_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, p_thresh, k_min, stats_7, plan_err);
    } else if (n_tok <= 8) {
        route_and_plan_256x8_topp_m8_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, p_thresh, k_min, stats_7, plan_err);
    } else {
        route_and_plan_256x8_topp_m16_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, p_thresh, k_min, stats_7, plan_err);
    }
    check("route_and_plan_256x8_topp");
}
void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                        long long capx, void* stream) {
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            resident_hits_plan_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
        else {
            std::fprintf(stderr, "resident_hits_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        resident_hits_plan_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
    }
    check("resident_hits_plan");
}
void route_tail_renorm(const int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                       int tail_rank, void* stream) {
    const int n_entries = n_tok * k;
    if (tail_rank <= 0 || n_entries <= 0) return;
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            route_tail_renorm_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
        else {
            std::fprintf(stderr, "route_tail_renorm: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        route_tail_renorm_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
    }
    check("route_tail_renorm");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip, g_spin_cap_ns, g_spin_err_d);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
__global__ void wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                     const volatile int32_t* src, int n, unsigned long long cap_ns, uint32_t* err) {
    if (threadIdx.x == 0) {
        if (cap_ns == 0ull) {
            while (*flag < value) haro_spin_pause();
        } else {   // -1
            const unsigned long long t0 = haro_now_ns();
            uint32_t iter = 0;
            while (*flag < value) {
                haro_spin_pause();
                if ((++iter & 255u) == 0u && haro_now_ns() - t0 > cap_ns) {
                    *(volatile uint32_t*) err = 1u;
                    break;
                }
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
    wait_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, src, (int) n, g_spin_cap_ns, g_spin_err_d);
    check("wait_copy_i32_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, g_spin_cap_ns, g_spin_err_d);
    check("wait_flag_ge");
}

namespace {
constexpr unsigned kL2PfChunk = 16384;   // bytes one bulk prefetch covers
// BW-5: one thread per 16 KiB chunk (strided); the hint is asynchronous, so the kernel itself ends in a few microseconds
// while the L2 fills.  Nothing is read into registers and nothing is written.
__global__ void l2_prefetch_kernel(const L2PrefetchSet s, unsigned total_chunks) {
#if !defined(__HIPCC__)
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < total_chunks; c += gridDim.x * blockDim.x) {
        int r = 0;
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const unsigned long long off = (unsigned long long) (c - s.first_chunk[r]) * kL2PfChunk;
        const unsigned long long len = (s.bytes[r] - off) < kL2PfChunk ? (s.bytes[r] - off) : kL2PfChunk;
        const unsigned long long a = s.ptr[r] + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"((unsigned) len) : "memory");
#else
        for (unsigned long long o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
#endif
    }
#else
    (void) s; (void) total_chunks;
#endif
}
}  // namespace

void l2_prefetch_ranges(const L2PrefetchSet& set, void* stream) {
    if (set.n <= 0) return;
    L2PrefetchSet s = set;
    unsigned total = 0;
    for (int i = 0; i < s.n; ++i) {
        s.first_chunk[i] = total;
        total += (unsigned) ((s.bytes[i] + kL2PfChunk - 1) / kL2PfChunk);
    }
    s.first_chunk[s.n] = total;
    if (total == 0) return;
    static const int blocks_env = [] { const char* e = std::getenv("HARO_L2_PF_BLOCKS"); return e != nullptr ? std::atoi(e) : 8; }();
    const unsigned blocks = (unsigned) std::max(1, std::min(blocks_env, 64));
    l2_prefetch_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(s, total);
    check("l2_prefetch_ranges");
}

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    wait_flag_ge_stamped_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, t_in, t_out, g_spin_cap_ns, g_spin_err_d);
    check("wait_flag_ge_stamped");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream) {
    hc_mean_streams_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(R, out, n_embd, hc);
    check("hc_mean_streams");
}

void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream) {
    route_marginal_stats_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, k, acc);
    check("route_marginal_stats");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler.  Pdl: launched inside a PDL
// stretch, the stamp lets the next kernel launch at once and takes its time when the one before it has finished.
namespace {
template <bool Pdl>
__global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
    unsigned long long t;
#if defined(HARO_HIP_GFX906)
    t = wall_clock64() * 40ull;   // gfx906: the wall clock runs at 25 MHz (hipDeviceAttributeWallClockRate) -> ns
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;   // gfx10.3 / gfx11 / gfx12: a constant 100 MHz counter, in ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    buf[i] = t;
}
}  // namespace
namespace {
__global__ void noop_kernel() {}
}  // namespace
void gpu_noop(void* stream) { noop_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(); }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (pdl_scope()) launch_pdl(gpu_stamp_kernel<true>, dim3(1), dim3(1), 0, (cudaStream_t) stream, buf, i);
    else gpu_stamp_kernel<false><<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

namespace {
__global__ void copy_rows_strided_kernel(float4* __restrict__ dst, const float4* __restrict__ src, long long rows,
                                         int w4, int src_w4) {
    const long long total = rows * w4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / w4, c = i - r * w4;
        dst[i] = src[r * src_w4 + c];
    }
}
}  // namespace
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    if ((w & 3) || (src_w & 3) || src_w < w || ((uintptr_t) dst & 15) || ((uintptr_t) src & 15)) {
        std::fprintf(stderr, "copy_rows_strided: widths must be multiples of 4 floats (src_w >= w), pointers 16-byte "
                             "aligned\n");
        std::exit(1);
    }
    const long long total = (long long) rows * (w / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 256 ? (total + 255) / 256 : 256);
    copy_rows_strided_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, rows,
                                                                         (int) (w / 4), (int) (src_w / 4));
    check("copy_rows_strided");
}

// ---- programmatic dependent launch (pdl.hpp)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;   // HIP; or a CUDA runtime without the capture-dependency query pdl_launch_ok needs
#else
    // per device (a layer split runs on several): 1 = runs, 2 = does not.  sm_90+ (the card's, or HARO_EMULATE_CC's),
    // and code built for it: on a build with only older code the driver JIT-compiles PTX without griddepcontrol.
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        // HARO_DF_PDL: 1 / 2 = on for every window graph, 0 = off; unset = on for a compute capability 12.0 card (HARO_SM120_PERF=0 turns
        // that off), where the verifier asks for it for the all-resident graph only (BW-MEASURE, E21: +0.3..+0.5% decode there, bit-identical;
        // -1.6% .. -4.5% in the doorbell graph of a partly resident cache)
        static const int env_mode = [] { const char* v = std::getenv("HARO_DF_PDL"); return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0); }();
        int major = 0, minor = 0;
        cudaFuncAttributes fa{};
        const bool on_attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const bool env_on = env_mode == 1 || (env_mode < 0 && on_attr && haro::sm12x_default(major, minor, haro::kGb10DfPdl));
        const bool on = env_on && on_attr &&
                        haro::cc_major_of(major) >= 9 &&
                        cudaFuncGetAttributes(&fa, gpu_stamp_kernel<true>) == cudaSuccess && fa.ptxVersion >= 90 &&
                        fa.binaryVersion >= 90;
        cudaGetLastError();
        s = on ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
#endif
}

#if !defined(__HIPCC__)
bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel; (void) stream;
    return false;
#else
    // the kernel's own code is sm_90+ (each kernel checked once per device: its PTX, or a JIT from older PTX, decides)
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen)
            if (e.first.first == kernel && e.first.second == dev) { found = true; ok = e.second; break; }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    // every node the next captured node will depend on is a kernel (CUDA allows a programmatic edge only between two
    // kernel nodes): never after a memcpy, memset, host or event node.  A join of branches gives several kernels, a
    // programmatic edge from each; HARO_DF_PDL=2 allows a single predecessor only.
    static const int mode = [] { const char* v = std::getenv("HARO_DF_PDL"); return v ? std::atoi(v) : 1; }();
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) { cudaGetLastError(); return false; }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) { cudaGetLastError(); return false; }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}
#endif

// ---- Vortex-D v0.5 Spine-Plus-Leaves T<=8 Tree Verification Kernels ----
namespace {

__global__ void __launch_bounds__(S) gdn_conv_l2_tree_kernel(const float* __restrict__ hist,
                                                             const float* __restrict__ qkv,
                                                             const float* __restrict__ w,
                                                             float* __restrict__ h,
                                                             int C, int qk_heads, float eps,
                                                             const int32_t* __restrict__ tree_meta) {
    __shared__ float part[S / 32];
    const int t = (int) blockIdx.y;
    const int c = (int) blockIdx.x * S + (int) threadIdx.x;
    int source=tree_meta[t];
    float win[3];
#pragma unroll
    for(int j=2;j>=0;--j) {
        win[j]=source<0 ? hist[c*3+source+3] : qkv[size_t(source)*C+c];
        source=source<0 ? source-1 : tree_meta[source];
    }
    const float x = qkv[(size_t) t * C + c];
    const float sum = win[0] * w[c * 4] + win[1] * w[c * 4 + 1] + win[2] * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

template <bool Q, int STATE_FMT = 0>
__global__ void __launch_bounds__(S * RG) gdn_step_norm_tree_kernel(const float* __restrict__ state,
                                                                    const float* __restrict__ hbuf, int C,
                                                                    const float* __restrict__ gate,
                                                                    const float* __restrict__ beta,
                                                                    const float* __restrict__ z,
                                                                    const float* __restrict__ gamma, float eps,
                                                                    float* __restrict__ y, int h_k, int h_v, int T,
                                                                    const int32_t* __restrict__ tree_meta,
                                                                    GdnQ81* __restrict__ xq) {
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = (int) blockIdx.x;
    const int col = (int) threadIdx.x;
    const int rg = (int) threadIdx.y;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int spine_len = tree_meta[haro::tree::spine];
    const float gam = (rg == 0) ? gamma[col] : 0.0f;

#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    // One private word per lane and row. No data cross a lane boundary.
    constexpr int Saved = 12;
    __shared__ volatile float stash[Saved][RG * S];
    float s[RPG] = {};
    const int owner = rg * S + col;
    auto get_s = [&](int r) { return r < Saved ? stash[r][owner] : s[r]; };
    auto set_s = [&](int r, float value) {
        if (r < Saved) stash[r][owner] = value;
        else s[r] = value;
    };
#else
    float s[RPG];
#endif
    const size_t base_idx = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    const float q8_sc = (STATE_FMT == 2) ? gdn_q8_load_scale(state, h_v, head, col) : 0.0f;
#pragma unroll
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    for (int r = 0; r < RPG; ++r) set_s(r, gdn_state_load<STATE_FMT, true>(state, base_idx + r * row_stride, q8_sc));
#else
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<STATE_FMT, true>(state, base_idx + r * row_stride, q8_sc);
#endif

    for (int t = 0; t < spine_len; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (rg == 0) sk[col] = ht[qk + qh * S + col];
        else if (rg == 1) sq[col] = ht[qh * S + col];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
        for (int r = 0; r < RPG; ++r) kv = fmaf(get_s(r), sk[rg * RPG + r], kv);
#else
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
#endif
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
            set_s(r, fmaf(g, get_s(r), sk[rg * RPG + r] * delta));
#else
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
#endif
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
            o = fmaf(get_s(r), sq[rg * RPG + r], o);
#else
            o = fmaf(s[r], sq[rg * RPG + r], o);
#endif
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) t * value_dim + head * S + col, yv);
        }

#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
        // Evaluate all 1-hop leaf branches attached to spine node `t` WITHOUT mutating `get_s(r)`.
#else
        // Evaluate all 1-hop leaf branches attached to spine node `t` WITHOUT mutating `s[r]`.
#endif
        for (int lf = spine_len; lf < T; ++lf) {
            if (tree_meta[lf] != t) continue;
            const float* hlf = hbuf + (size_t) lf * C;
            __syncthreads();
            if (rg == 0) sk[col] = hlf[qk + qh * S + col];
            else if (rg == 1) sq[col] = hlf[qh * S + col];
            __syncthreads();
            const float glf = __expf(gate[(size_t) lf * h_v + head]);
            float kvlf = 0.0f;
#pragma unroll
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
            for (int r = 0; r < RPG; ++r) kvlf = fmaf(get_s(r), sk[rg * RPG + r], kvlf);
#else
            for (int r = 0; r < RPG; ++r) kvlf = fmaf(s[r], sk[rg * RPG + r], kvlf);
#endif
            red_kv[rg][col] = kvlf;
            __syncthreads();
            const float kv_col_lf = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
            const float delta_lf = (hlf[2 * qk + head * S + col] - glf * kv_col_lf) * beta[(size_t) lf * h_v + head];
            float olf = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
#if defined(HARO_WAVE5_FIXED_LIVE_RANGES) && HARO_WAVE5_FIXED_LIVE_RANGES && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
                const float slf = fmaf(glf, get_s(r), sk[rg * RPG + r] * delta_lf);
#else
                const float slf = fmaf(glf, s[r], sk[rg * RPG + r] * delta_lf);
#endif
                olf = fmaf(slf, sq[rg * RPG + r], olf);
            }
            red_o[rg][col] = olf;
            __syncthreads();
            float oclf = 0.0f, sq_part_lf = 0.0f;
            if (rg == 0) {
                oclf = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
                sq_part_lf = oclf * oclf;
            }
            for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part_lf += __shfl_xor_sync(0xffffffffu, sq_part_lf, o2);
            if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part_lf;
            __syncthreads();
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = rsqrtf(ss / (float) S + eps);
                const float zz = z[(size_t) lf * value_dim + head * S + col];
                const float yv = oclf * scale * gam * (1.0f / (1.0f + __expf(-zz)));
                y[(size_t) lf * value_dim + head * S + col] = yv;
                if constexpr (Q) gdn_q8_1_store(xq, (size_t) lf * value_dim + head * S + col, yv);
            }
        }
    }
}

__global__ void qsa_tree_sel_fixup_kernel(int32_t* __restrict__ sel,
                                          const int32_t* __restrict__ step_in,
                                          int32_t* __restrict__ step_out,
                                          const int32_t* __restrict__ tree_meta,
                                          int cap, int step_stride, int width_idx) {
    const int t = (int) blockIdx.x;
    for (int k = 0; k < step_stride; ++k) {
        step_out[t * step_stride + k] = step_in[t * step_stride + k];
    }
    const int spine_len = tree_meta[haro::tree::spine];
    if (t < spine_len) return;
    const int pos0 = tree_meta[haro::tree::position];
    const int orig_w = step_in[t * step_stride + width_idx];
    int32_t* row = sel + (size_t) t * cap;
    int out_w = 0;
    for (int i = 0; i < orig_w && i < cap; ++i) {
        const int32_t c = row[i];
        if (c < pos0) row[out_w++] = c;
    }
    for (int k=0;k<=t && out_w<cap;++k)
        if (haro::tree::visible(tree_meta,t,k)) row[out_w++]=pos0+k;
    step_out[t * step_stride + width_idx] = out_w;
}

__global__ void tree_copy_layer_rows_f32_kernel(float* __restrict__ base,
                                                int64_t layer_stride, int64_t row_stride,
                                                int src_row, int dst_row) {
    const int64_t l = (int64_t) blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= row_stride) return;
    float* lb = base + l * layer_stride;
    lb[(int64_t) dst_row * row_stride + i] = lb[(int64_t) src_row * row_stride + i];
}

__global__ void tree_copy_kv_stage_u16_kernel(uint16_t* __restrict__ buf,
                                              int64_t src_pos, int64_t dst_pos,
                                              int n_head_kv, int head_dim,
                                              int stage_rows, int sink_rows) {
    const int hkv = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (d >= head_dim) return;
    const int64_t srow = (src_pos & (stage_rows - 1)) * n_head_kv + hkv;
    const int64_t drow = (dst_pos & (stage_rows - 1)) * n_head_kv + hkv;
    const uint16_t v = buf[srow * head_dim + d];
    buf[drow * head_dim + d] = v;
    if (sink_rows > 0 && dst_pos < sink_rows) {
        const int64_t sink_row = ((int64_t) stage_rows + dst_pos) * n_head_kv + hkv;
        buf[sink_row * head_dim + d] = v;
    }
}

__global__ void tree_copy_kv_q8_cell_kernel(int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                            uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                            const int32_t* __restrict__ page_table,
                                            int64_t src_pos, int64_t dst_pos,
                                            int n_head_kv, int head_dim, int page_size, int q8_group) {
    const int hkv = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (d >= head_dim) return;
    const int64_t sp = page_table ? (int64_t) page_table[src_pos / page_size] : (src_pos / page_size);
    const int64_t dp = page_table ? (int64_t) page_table[dst_pos / page_size] : (dst_pos / page_size);
    if (sp < 0 || dp < 0) return;
    const int64_t srow = (sp * n_head_kv + hkv) * page_size + (src_pos % page_size);
    const int64_t drow = (dp * n_head_kv + hkv) * page_size + (dst_pos % page_size);
    if (k_q) k_q[drow * head_dim + d] = k_q[srow * head_dim + d];
    if (v_q) v_q[drow * head_dim + d] = v_q[srow * head_dim + d];
    const int groups = head_dim / q8_group;
    if (d < groups) {
        if (k_scale) k_scale[drow * groups + d] = k_scale[srow * groups + d];
        if (v_scale) v_scale[drow * groups + d] = v_scale[srow * groups + d];
    }
}

__global__ void tree_copy_kv_bytes_cell_kernel(uint8_t* __restrict__ k_buf, uint8_t* __restrict__ v_buf,
                                               const int32_t* __restrict__ page_table,
                                               int64_t src_pos, int64_t dst_pos,
                                               int n_head_kv, int page_size, int64_t row_bytes) {
    const int hkv = (int) blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= row_bytes) return;
    const int64_t sp = page_table ? (int64_t) page_table[src_pos / page_size] : (src_pos / page_size);
    const int64_t dp = page_table ? (int64_t) page_table[dst_pos / page_size] : (dst_pos / page_size);
    if (sp < 0 || dp < 0) return;
    const int64_t srow = (sp * n_head_kv + hkv) * page_size + (src_pos % page_size);
    const int64_t drow = (dp * n_head_kv + hkv) * page_size + (dst_pos % page_size);
    if (k_buf) k_buf[drow * row_bytes + i] = k_buf[srow * row_bytes + i];
    if (v_buf) v_buf[drow * row_bytes + i] = v_buf[srow * row_bytes + i];
}

}  // namespace

void gdn_conv_l2_tree(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                      int qk_heads, float eps, int n_tok, const int32_t* tree_meta, void* stream) {
    const dim3 grid((unsigned) (channels / S), (unsigned) n_tok, 1u);
    gdn_conv_l2_tree_kernel<<<grid, S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, channels, qk_heads, eps,
                                                                   tree_meta);
    check("gdn_conv_l2_tree");
}

// Flash-GDN2 Split-Column Register-Resident Tree Recurrence (sm_86):
//   Splits each head's 128 state columns across 4 blocks of 32 columns -> 128 CTAs (vs 32 CTAs = 39% of RTX 3090's 82 SMs!)
//   with double-buffered spine k/q prefetch and 128-thread (4-warp) barriers.
//   Followed by bit-exact `gdn_out_norm_kernel<Q>` -> 0-ulp bitwise identical to `gdn_step_norm_tree_kernel`!
template <int STATE_FMT = 0>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_step_tree_split_kernel(
    const float* __restrict__ state,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v, int T,
    const int32_t* __restrict__ tree_meta) {
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float sk_lf[S], sq_lf[S];
    __shared__ float red[RG][GS_COLS];
    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * GS_COLS;
    const int lc = (int) threadIdx.x;
    const int col = c0 + lc;
    const int rg = (int) threadIdx.y;
    const int tid = rg * GS_COLS + lc;  // 0..127 == 0..S-1
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int spine_len = tree_meta[haro::tree::spine];

    float s[RPG];
    const size_t base_idx = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    const float q8_sc = (STATE_FMT == 2) ? gdn_q8_load_scale(state, h_v, head, col) : 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<STATE_FMT, true>(state, base_idx + r * row_stride, q8_sc);

    if (spine_len > 0) {
        sk[0][tid] = hbuf[qk + qh * S + tid];
        sq[0][tid] = hbuf[qh * S + tid];
    }

    for (int t = 0; t < spine_len; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (t + 1 < spine_len) {
            const float* ht_next = ht + C;
            sk[nxt][tid] = ht_next[qk + qh * S + tid];
            sq[nxt][tid] = ht_next[qh * S + tid];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0) {
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
        }

        // Evaluate all 1-hop leaf branches attached to spine node `t` WITHOUT mutating `s[r]`.
        for (int lf = spine_len; lf < T; ++lf) {
            if (tree_meta[lf] != t) continue;
            const float* hlf = hbuf + (size_t) lf * C;
            __syncthreads();
            sk_lf[tid] = hlf[qk + qh * S + tid];
            sq_lf[tid] = hlf[qh * S + tid];
            __syncthreads();
            const float glf = __expf(gate[(size_t) lf * h_v + head]);
            float kvlf = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kvlf = fmaf(s[r], sk_lf[rg * RPG + r], kvlf);
            red[rg][lc] = kvlf;
            __syncthreads();
            const float kv_col_lf = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
            const float delta_lf = (hlf[2 * qk + head * S + col] - glf * kv_col_lf) * beta[(size_t) lf * h_v + head];
            float olf = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float slf = fmaf(glf, s[r], sk_lf[rg * RPG + r] * delta_lf);
                olf = fmaf(slf, sq_lf[rg * RPG + r], olf);
            }
            __syncthreads();
            red[rg][lc] = olf;
            __syncthreads();
            if (rg == 0) {
                y[(size_t) lf * value_dim + head * S + col] =
                    (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
            }
        }
    }
}

// FP32 split only. Leave the BF16 / Q8 instantiations unchanged.
template <>
__global__ void __launch_bounds__(GS_COLS * RG, 8) gdn_step_tree_split_kernel<0>(
    const float* __restrict__ state,
    const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v, int T,
    const int32_t* __restrict__ tree_meta) {
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float sk_lf[S], sq_lf[S];
    __shared__ float red[RG][GS_COLS];
    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * GS_COLS;
    const int lc = (int) threadIdx.x;
    const int col = c0 + lc;
    const int rg = (int) threadIdx.y;
    const int tid = rg * GS_COLS + lc;  // 0..127 == 0..S-1
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int spine_len = tree_meta[haro::tree::spine];

    // Transposed state stripe. Only its owning thread accesses each word.
    constexpr int Keep = 16;
    float local[Keep];
    __shared__ volatile float tail[RPG - Keep][S];
    auto set_r = [&](int r, float v) {
        if (r < Keep) local[r] = v;
        else tail[r - Keep][tid] = v;
    };
    auto get_r = [&](int r) -> float {
        if (r < Keep) return local[r];
        return tail[r - Keep][tid];
    };
    const size_t base_idx = ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) set_r(r, gdn_state_load<0, true>(state, base_idx + r * row_stride));

    if (spine_len > 0) {
        sk[0][tid] = hbuf[qk + qh * S + tid];
        sq[0][tid] = hbuf[qh * S + tid];
    }

    for (int t = 0; t < spine_len; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (t + 1 < spine_len) {
            const float* ht_next = ht + C;
            sk[nxt][tid] = ht_next[qk + qh * S + tid];
            sq[nxt][tid] = ht_next[qh * S + tid];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(get_r(r), sk[cur][rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            set_r(r, fmaf(g, get_r(r), sk[cur][rg * RPG + r] * delta));
            o = fmaf(get_r(r), sq[cur][rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0) {
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
        }

        // Evaluate all 1-hop leaf branches attached to spine node `t` WITHOUT mutating `s[r]`.
        for (int lf = spine_len; lf < T; ++lf) {
            if (tree_meta[lf] != t) continue;
            const float* hlf = hbuf + (size_t) lf * C;
            __syncthreads();
            sk_lf[tid] = hlf[qk + qh * S + tid];
            sq_lf[tid] = hlf[qh * S + tid];
            __syncthreads();
            const float glf = __expf(gate[(size_t) lf * h_v + head]);
            float kvlf = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kvlf = fmaf(get_r(r), sk_lf[rg * RPG + r], kvlf);
            red[rg][lc] = kvlf;
            __syncthreads();
            const float kv_col_lf = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
            const float delta_lf = (hlf[2 * qk + head * S + col] - glf * kv_col_lf) * beta[(size_t) lf * h_v + head];
            float olf = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                const float slf = fmaf(glf, get_r(r), sk_lf[rg * RPG + r] * delta_lf);
                olf = fmaf(slf, sq_lf[rg * RPG + r], olf);
            }
            __syncthreads();
            red[rg][lc] = olf;
            __syncthreads();
            if (rg == 0) {
                y[(size_t) lf * value_dim + head * S + col] =
                    (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
            }
        }
    }
}

#if !defined(HARO_USE_HIP) && !defined(HARO_GPU_METAL)
// Each row of the scratch residual is disjoint from every KV, conv and GDN tape.
__global__ void self_input_kernel(float* x, const float* expert, float* y, int32_t* invalid) {
    if (!expert) {
        if (!blockIdx.x && !threadIdx.x) *invalid=0;
    } else if (*invalid) return; // a rejected plan never consumes stale partials
    const int offset=blockIdx.x*2048;
    x+=offset;
    if (expert) expert+=offset;
    y+=offset;
    __shared__ float ss[128];
    const int tx=threadIdx.x;
    float s=0;
    for (int j=tx;j<2048;j+=128) {
        const float a=x[j]+(expert ? expert[j] : 0.f);
        x[j]=a;
        s=fmaf(a,a,s);
    }
    ss[tx]=s;
    __syncthreads();
    for (int step=64;step;step/=2) {
        if (tx<step) ss[tx]+=ss[tx+step];
        __syncthreads();
    }
    const float inv=rsqrtf(ss[0]/2048.f+1.e-6f);
    for (int j=tx;j<2048;j+=128) y[j]=x[j]*inv;
}
// The legacy single-row MIH1 shortcut is the only fixed-size ranked plan.
__global__ void self_group_kernel(const int32_t* ids,const uint8_t* base,uint64_t stride,
                                  int32_t* pl,int32_t* invalid) {
    const unsigned id=unsigned(ids[0]);
    if (*invalid || id>=256) { pl[0]=0; *invalid=1; return; }
    pl[0]=1; pl[1]=0; pl[2]=1; pl[3]=0; pl[4]=0;
    *reinterpret_cast<unsigned long long*>(pl+6)=reinterpret_cast<unsigned long long>(base+stride*id);
}

// One block for the entire proposal. Each warp selects an expert for one
// independent input. A single invalid route suppresses every hit in the
// pass, including later layers. Never substitute expert zero.
__global__ void self_top1_plan_kernel(const float* logits,const uint8_t* base,uint64_t stride,
                                      unsigned clusters,uint64_t bytes,int32_t* dst,
                                      haro::tree::SelfPlanLayout plan,int32_t* invalid) {
    if (*invalid) return;
    const int t=threadIdx.x/32, lane=threadIdx.x%32;
    int id=lane;
    float best=-3.402823466e+38f;
    bool bad=false;
    #pragma unroll
    for (int j=lane;j<256;j+=32) {
        const float x=logits[t*256+j];
        bad|=(__float_as_uint(x)&0x7f800000u)==0x7f800000u;
        if (x>best) { best=x; id=j; }
    }
    #pragma unroll
    for (int off=16;off;off/=2) {
        const float score=__shfl_down_sync(0xffffffffu,best,off);
        const int other=__shfl_down_sync(0xffffffffu,id,off);
        if (score>best || (score==best && other<id)) { best=score; id=other; }
    }
    const void* selected=nullptr;
    if (!lane) {
        if (clusters) {
            selected=haro::mih5::directory_entry(base,unsigned(id),clusters,bytes);
        } else if (unsigned(id)<256 && stride) {
            selected=base+stride*unsigned(id);
        }
        bad|=selected==nullptr;
    }
    if (__syncthreads_or(bad)) {
        if (!threadIdx.x) { dst[0]=0; *invalid=1; }
        return;
    }
    if (!lane) {
        if (!t) { dst[0]=plan.rows; dst[plan.starts+plan.rows]=plan.rows; }
        dst[plan.starts+t]=dst[plan.dst+t]=dst[plan.tok+t]=t;
        reinterpret_cast<unsigned long long*>(dst+plan.ptr)[t]=reinterpret_cast<unsigned long long>(selected);
    }
}
template<bool Restore>
__global__ void self_cache_kernel(haro::tree::DraftCache view, uint32_t* journal,
                                  const int32_t* pos, int rows) {
    view.transfer<Restore>(journal,*pos,rows,int(blockIdx.x),int(threadIdx.x),int(blockDim.x));
}
void self_cache(haro::tree::DraftCache view, float* storage, const int32_t* pos,
                int rows,bool restore,cudaStream_t s) {
    auto* journal=reinterpret_cast<uint32_t*>(storage);
    const int blocks=rows+int(!view.ring);
    if (restore) self_cache_kernel<true><<<blocks,128,0,s>>>(view,journal,pos,rows);
    else self_cache_kernel<false><<<blocks,128,0,s>>>(view,journal,pos,rows);
    check("self_cache");
}
// Proposal scratch only. The committed anchor always uses its hard embedding.
__global__ void wave_mix_kernel(const float* table,const float* prob,float* out,
                                int m,int width,int32_t* bad) {
    const int t=blockIdx.x;
    for(int d=threadIdx.x;d<width;d+=blockDim.x) {
        float a=0;
        for(int j=0;j<m;++j) a=fmaf(prob[t*m+j],table[(t*m+j)*width+d],a);
        if (!isfinite(a)) { atomicExch(bad,1); a=0; }
        out[t*width+d]=a;
    }
}
void wave_mix(const float* table,const float* prob,float* out,int n,int m,int width,int32_t* bad,cudaStream_t cs) {
    wave_mix_kernel<<<n,256,0,cs>>>(table,prob,out,m,width,bad);
    check("wave_mix");
}

// C(x,z) = x + (F(z)-z). Reapply the frozen entering residual, never the
// previous iteration's FFN write. A rising infinity norm rejects the tape.
__global__ void wave_relax_kernel(const float* x,const float* z,float* next,float* prev,
                                  int stride,float lambda,int iter,bool local,int32_t* bad) {
    __shared__ float maxima[8];
    const int row=blockIdx.x;
    float norm=0;
    for(int d=threadIdx.x;d<stride;d+=blockDim.x) {
        const int i=row*stride+d;
        const float delta=haro::tree::wave_delta(x[i],z[i],next[i],local && iter);
        const float value=local ? fmaf(lambda,delta,z[i]) : next[i];
        if (!isfinite(value) || !isfinite(delta)) {
            atomicExch(bad,1);
            next[i]=x[i];
        } else {
            next[i]=value;
            norm=fmaxf(norm,fabsf(delta));
        }
    }
    for(int k=16;k;k>>=1) norm=fmaxf(norm,__shfl_xor_sync(0xffffffffu,norm,k));
    if (!(threadIdx.x&31)) maxima[threadIdx.x>>5]=norm;
    __syncthreads();
    if (!threadIdx.x) {
        for(int j=0;j<8;++j) norm=fmaxf(norm,maxima[j]);
        if(local && iter && haro::tree::wave_grew(norm,prev[row])) atomicExch(bad,1);
        prev[row]=norm;
    }
}
void wave_relax(const float* x,const float* z,float* next,float* prev,int rows,int stride,
                float lambda,int iter,bool local,int32_t* bad,cudaStream_t cs) {
    wave_relax_kernel<<<rows,256,0,cs>>>(x,z,next,prev,stride,lambda,iter,local,bad);
    check("wave_relax");
}
// The top-one softmax is one. shared_expert_multi already applied the
// independent sigmoid gate. Do not read partials from a rejected plan.
__global__ void self_combine_kernel(const float* expert,const float* shared,float* bo,
                                    const int32_t* invalid) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    bo[j]=shared[j]+(*invalid ? 0.f : expert[j]);
}
void self_combine(const float* expert,const float* shared,float* bo,const int32_t* invalid,
                  int rows,cudaStream_t s) {
    self_combine_kernel<<<rows*8,256,0,s>>>(expert,shared,bo,invalid);
    check("self_combine");
}
void self_top1_plan(const float* logits,const uint8_t* base,uint64_t stride,
                    unsigned clusters,uint64_t bytes,int32_t* dst,
                    haro::tree::SelfPlanLayout plan,cudaStream_t s) {
    self_top1_plan_kernel<<<1,32*plan.rows,0,s>>>(logits,base,stride,clusters,bytes,dst,plan,dst+plan.words_used());
    check("self_top1_plan");
}
void self_input(float* x,const float* expert,float* y,int rows,int32_t* invalid,cudaStream_t s) {
    self_input_kernel<<<rows,128,0,s>>>(x,expert,y,invalid);
    check("self_input");
}
void self_group(const int32_t* ids,const uint8_t* base,uint64_t stride,int32_t* plan,cudaStream_t s) {
    self_group_kernel<<<1,1,0,s>>>(ids,base,stride,plan,plan+haro::tree::SelfPlanLayout(1).words_used());
    check("self_group");
}
#endif

// Apply each rank-one innovation once. Direct leaves read their parent's
// live register stripe. No sibling writes it and no speculative row owns
// persistent state. The commit kernel still consumes the promoted tape.
template<int Fmt,bool Snapshot=false>
__global__ void __launch_bounds__(GS_COLS*RG, Snapshot ? 8 : 1) gdn_tree_log_kernel(
    const float* __restrict__ state, const float* __restrict__ h, int C,
    const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ y,
    int hk, int hv, int T, const int32_t* __restrict__ meta,float* __restrict__ saved) {
    static_assert(GS_COLS*RG==S && RG==4);
    __shared__ float key[S], query[S], red[RG][GS_COLS];
    const int head=blockIdx.x, lc=threadIdx.x, rg=threadIdx.y, tid=rg*GS_COLS+lc;
    const int col=blockIdx.y*GS_COLS+lc, q0=(head%hk)*S, row=rg*RPG;
    const size_t pitch=size_t(hv)*S, base=(size_t(row)*hv+head)*S+col;
    const float sc=Fmt==2 ? gdn_q8_load_scale(state,hv,head,col) : 0.f;
    // A snapshot CTA maps neighboring lanes to separate shared banks. Only
    // the owning lane touches its column. The ordinary path stays register-only.
    __shared__ volatile float stripe[Snapshot ? RPG*S : 1];
    float local[Snapshot ? 1 : RPG];
    auto cell=[&](int r) -> decltype(auto) {
        if constexpr (Snapshot) return (stripe[r*S+tid]);
        else return (local[r]);
    };
    #pragma unroll (Snapshot ? 4 : 32)
    for(int r=0;r<RPG;++r) cell(r)=gdn_state_load<Fmt,true>(state,base+r*pitch,sc);
    #pragma unroll 1
    for(int j=0;j<T;++j) {
        // A contiguous child reuses the live stripe. On a fork replay only
        // its marked ancestors from the immutable entry. No inverse decay.
        const bool deep=meta[haro::tree::general]!=0;
        const int dest=deep ? j : int((uint32_t(meta[haro::tree::order+j/4])>>(8*(j&3)))&255u);
        const int cached=Snapshot ? (meta[haro::tree::general]>>8)-1 : -1;
        const bool jump=deep && meta[dest]!=dest-1;
        const bool hit=Snapshot && jump && cached>=0 && meta[dest]==cached;
        if(hit) {
            #pragma unroll (Snapshot ? 4 : 32)
            for(int r=0;r<RPG;++r) cell(r)=saved[base+r*pitch];
        }
        const bool rewind=jump && !hit;
        if (rewind) {
#pragma unroll (Snapshot ? 4 : 32)
            for(int r=0;r<RPG;++r) cell(r)=gdn_state_load<Fmt,true>(state,base+r*pitch,sc);
        }
        uint64_t path=rewind ? haro::tree::ancestors(meta,dest) : uint64_t{1}<<dest;
#pragma unroll 1
        while (path) {
        const int t=__ffsll((long long)path)-1;
        path &= path-1;
        const float* in=h+size_t(t)*C;
        key[tid]=in[hk*S+q0+tid];
        query[tid]=in[q0+tid];
        const float decay=__expf(gate[t*hv+head]);
        __syncthreads();
        float z=0.f;
        #pragma unroll (Snapshot ? 4 : 32)
        for(int r=0;r<RPG;++r) z=fmaf(cell(r),key[row+r],z);
        red[rg][lc]=z;
        __syncthreads();
        const float kv=red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc];
        const float u=(in[2*hk*S+head*S+col]-decay*kv)*beta[t*hv+head];
        float out=0.f;
        #pragma unroll (Snapshot ? 4 : 32)
        for(int r=0;r<RPG;++r) {
            const float next=fmaf(decay,cell(r),key[row+r]*u);
            if(deep || t<meta[haro::tree::spine]) cell(r)=next;
            out=fmaf(next,query[row+r],out);
        }
        __syncthreads();
        red[rg][lc]=out;
        __syncthreads();
        if(!rg && t==dest) y[size_t(t)*pitch+head*S+col]=
            (red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc])*rsqrtf(float(S));
        }
        // Each thread reads only its own FP32 stripe. Layers are stream ordered.
        if(Snapshot && dest==cached) {
            #pragma unroll (Snapshot ? 4 : 32)
            for(int r=0;r<RPG;++r) saved[base+r*pitch]=cell(r);
        }
    }
}

void gdn_step_norm_tree(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                        const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                        const int32_t* tree_meta, void* stream, void* xq_out,float* fork_snapshot) {
    static const bool flash_gdn2 = [] {
        if (const char* e = std::getenv("HARO_FLASH_GDN2"); e && e[0]) return e[0] != '0';
        return true;
    }();
    const int fmt = gdn_state_fmt();
    static const bool rank_log=[] {
        const char* e=std::getenv("HARO_DF2_RANK1_LOG");
        return e && e[0]=='1' && !e[1];
    }();
    static const bool fused_tree=haro::v095::enabled("HARO_V096_FUSED_TREE_MK");
    const bool use_log=(rank_log || fused_tree || haro::v095::enabled("HARO_RI510_W11") || n_tok>16 || haro::v095::enabled("HARO_RI510_CONT_FORK")) && n_tok>0 && n_tok<=haro::tree::wave;
    if (flash_gdn2 || use_log) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        if (use_log) {
            haro::v095::trace("rank1",n_tok,fmt);
            auto launch=[&](auto format) {
                constexpr int f=decltype(format)::value;
                if(fork_snapshot && h_v==32)
                    gdn_tree_log_kernel<f,true><<<grid,block,0,(cudaStream_t)stream>>>(
                        state,h,conv_channels,gate,beta,y,h_k,h_v,n_tok,tree_meta,fork_snapshot);
                else
                    gdn_tree_log_kernel<f,false><<<grid,block,0,(cudaStream_t)stream>>>(
                        state,h,conv_channels,gate,beta,y,h_k,h_v,n_tok,tree_meta,nullptr);
            };
            if(fmt==2) launch(std::integral_constant<int,2>{});
            else if(fmt==1) launch(std::integral_constant<int,1>{});
            else launch(std::integral_constant<int,0>{});
        } else if (fmt == 2) gdn_step_tree_split_kernel<2><<<grid, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, tree_meta);
        else if (fmt == 1) gdn_step_tree_split_kernel<1><<<grid, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, tree_meta);
        else gdn_step_tree_split_kernel<0><<<grid, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, tree_meta);
        const dim3 ng((unsigned) h_v, (unsigned) n_tok);
        if (xq_out != nullptr) {
            gdn_out_norm_kernel<true><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(
                z, gamma, eps, y, h_v, n_tok, nullptr, 0, static_cast<GdnQ81*>(xq_out));
        } else {
            gdn_out_norm_kernel<false><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(
                z, gamma, eps, y, h_v, n_tok, nullptr, 0, nullptr);
        }
        check("gdn_step_norm_tree (flash_gdn2)");
        return;
    }
    const dim3 block(S, RG);
    if (xq_out != nullptr) {
        if (fmt == 2) gdn_step_norm_tree_kernel<true, 2><<<(unsigned) h_v, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, tree_meta,
            static_cast<GdnQ81*>(xq_out));
        else if (fmt == 1) gdn_step_norm_tree_kernel<true, 1><<<(unsigned) h_v, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, tree_meta,
            static_cast<GdnQ81*>(xq_out));
        else gdn_step_norm_tree_kernel<true, 0><<<(unsigned) h_v, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, tree_meta,
            static_cast<GdnQ81*>(xq_out));
    } else {
        if (fmt == 2) gdn_step_norm_tree_kernel<false, 2><<<(unsigned) h_v, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, tree_meta, nullptr);
        else if (fmt == 1) gdn_step_norm_tree_kernel<false, 1><<<(unsigned) h_v, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, tree_meta, nullptr);
        else gdn_step_norm_tree_kernel<false, 0><<<(unsigned) h_v, block, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, tree_meta, nullptr);
    }
    check("gdn_step_norm_tree");
}

void qsa_tree_sel_fixup(int32_t* sel, const int32_t* step_in, int32_t* step_out, const int32_t* tree_meta,
                        int n_tok, int cap, int step_stride, int width_idx, void* stream) {
    qsa_tree_sel_fixup_kernel<<<(unsigned) n_tok, 1, 0, (cudaStream_t) stream>>>(
        sel, step_in, step_out, tree_meta, cap, step_stride, width_idx);
    check("qsa_tree_sel_fixup");
}

void tree_copy_layer_rows_f32(float* base, int64_t layer_stride, int64_t row_stride,
                              int src_row, int dst_row, int n_layers, void* stream) {
    if (!base || n_layers <= 0 || row_stride <= 0 || src_row == dst_row) return;
    const dim3 grid((unsigned) ((row_stride + 255) / 256), (unsigned) n_layers, 1u);
    tree_copy_layer_rows_f32_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(base, layer_stride, row_stride, src_row, dst_row);
    check("tree_copy_layer_rows_f32");
}

void tree_copy_kv_stage_u16(uint16_t* buf, int64_t src_pos, int64_t dst_pos,
                            int n_head_kv, int head_dim, int stage_rows, int sink_rows, void* stream) {
    if (!buf || src_pos == dst_pos) return;
    tree_copy_kv_stage_u16_kernel<<<(unsigned) n_head_kv, (unsigned) head_dim, 0, (cudaStream_t) stream>>>(
        buf, src_pos, dst_pos, n_head_kv, head_dim, stage_rows, sink_rows);
    check("tree_copy_kv_stage_u16");
}

void tree_copy_kv_q8_cell(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                          const int32_t* page_table, int64_t src_pos, int64_t dst_pos,
                          int n_head_kv, int head_dim, int page_size, int q8_group, void* stream) {
    if ((!k_q && !v_q) || src_pos == dst_pos) return;
    tree_copy_kv_q8_cell_kernel<<<(unsigned) n_head_kv, (unsigned) head_dim, 0, (cudaStream_t) stream>>>(
        k_q, v_q, k_scale, v_scale, page_table, src_pos, dst_pos, n_head_kv, head_dim, page_size, q8_group);
    check("tree_copy_kv_q8_cell");
}

void tree_copy_kv_bytes_cell(uint8_t* k_buf, uint8_t* v_buf, const int32_t* page_table,
                             int64_t src_pos, int64_t dst_pos, int n_head_kv, int page_size,
                             int64_t row_bytes, void* stream) {
    if ((!k_buf && !v_buf) || src_pos == dst_pos || row_bytes <= 0) return;
    const dim3 grid((unsigned) ((row_bytes + 255) / 256), (unsigned) n_head_kv, 1u);
    tree_copy_kv_bytes_cell_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        k_buf, v_buf, page_table, src_pos, dst_pos, n_head_kv, page_size, row_bytes);
    check("tree_copy_kv_bytes_cell");
}

}  // namespace haro::kernels

#if !defined(HARO_USE_HIP) && !defined(HARO_GPU_METAL)
#include "wave2_state.cuh"
#endif

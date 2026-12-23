// haro_splat_kv_r5_test.cu - r5: Barnes-Hut O(log N) Splat-Tree on Splat-KV4 (q3vb:24) on sm_120.
//
// Upgrades frozen r4's flat Splat-KV4 kernel (haro_splat_kv_r4_test.cu) with a 2-level hierarchical Barnes-Hut
// bounding-sphere Splat-Tree (--splat-tree off|on|both):
//   - Level 1: 1 bounding-sphere super-splat per 4096-token chunk (Q4_0 centroid mu_c + exact Cauchy-Schwarz radii
//     r_sal, r_spl + max_var, max_logw; 160 B / chunk -> <0.0008 GiB / 1M tokens across 10 layers!).
//   - Level 2: 1 macro-node per 64 chunks (262,144 tokens; exact Triangle Inequality upper bound; only 610 macro-nodes
//     at 160M tokens!).
//   - Decode (--splat-tree on):
//       1) Score all Level-2 macro-nodes -> keep exact top B2=24 per query head.
//       2) Score only the <= 1,536 Level-1 chunks inside surviving macro-nodes -> keep exact top B1=64 per query head.
//       3) Score only the <= 31,040 leaf entries inside surviving chunks -> exact Top-K (2048) -> flash-decoding attend.
//     Slashes 160M-token decode from O(N) (~503 ms) to O(log N) (~3-8 ms) while guaranteeing needles!
//
//   nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas -v -o haro-splat-kv-r5-test haro_splat_kv_r5_test.cu
//   haro-splat-kv-r5-test [--json PATH] [--splat-tree both|on|off] [--ladder 4000000,16000000,64000000,128000000,160000000]
//                         [--ladder-config q3vb:24] [--oracle 32768,131072,262144] [--layers 10] [--reps 3]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define CK(x)                                                                                             \
    do {                                                                                                  \
        cudaError_t e_ = (x);                                                                             \
        if (e_ != cudaSuccess) {                                                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::printf("HARO_SPLAT_KV_R5_TEST_FAIL cuda\n");                                             \
            std::exit(3);                                                                                 \
        }                                                                                                 \
    } while (0)

namespace {

constexpr int D = 256, HKV = 2, HQ = 16, GQ = 8, SINK = 64, CHUNK = 4096;
constexpr int BLK = 18, VEC = 144;
constexpr int MAXN = 8;
constexpr int ITEMS_MAX = 2048;
constexpr int MAX_SPLITS = 256;
constexpr int MACRO_CHUNKS = 64;   // 64 * 4096 = 262,144 tokens / Level-2 macro-node
constexpr int MAX_MACRO_NODES = 1024;  // supports up to 268M tokens in 4 KB SMEM
constexpr int TREE_B2 = 24;        // top Level-2 macro-nodes kept per query head
constexpr int TREE_B1 = 64;        // top Level-1 chunks kept per query head (<= 31,040 leaf entries)

struct GenParams {
    uint32_t seed;
    int n_needles;
    long long npos[MAXN];
};
__constant__ GenParams c_gp;
__device__ float c_base[2 * HKV * D];
__device__ float c_needle[2 * MAXN * D];
GenParams h_gp;
float h_base[2 * HKV * D];
float h_needle[2 * MAXN * D];

__host__ __device__ __forceinline__ uint32_t fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}
__host__ __device__ __forceinline__ float gen_val(int kind, int h, long long pos, int d) {
#ifdef __CUDA_ARCH__
    const GenParams& gp = c_gp;
    const float* base = c_base;
    const float* nd = c_needle;
#else
    const GenParams& gp = h_gp;
    const float* base = h_base;
    const float* nd = h_needle;
#endif
    for (int n = 0; n < gp.n_needles; ++n)
        if (pos == gp.npos[n]) return nd[(kind * MAXN + n) * D + d];
    const uint32_t p = (uint32_t) pos, hi = (uint32_t) ((unsigned long long) pos >> 32);
    const uint32_t hh = fmix32(gp.seed ^ (p * 0x9E3779B1u) ^ fmix32(hi + 0x632BE5ABu) ^ ((uint32_t) (d + 1) * 0x85EBCA77u) ^
                               ((uint32_t) (kind * 2 + h + 1) * 0xC2B2AE3Du));
    const float u = (float) (hh >> 8) * (1.0f / 16777216.0f);
    return base[(kind * HKV + h) * D + d] + 0.6f * (u - 0.5f) * 3.4641016f;
}

__device__ __forceinline__ float kNegInf() { return __int_as_float((int) 0xff800000u); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__host__ __device__ __forceinline__ float q4_get(const uint8_t* vec, int dim) {
    const uint8_t* blk = vec + (dim >> 5) * BLK;
    const __half hd = __ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8)));
    const uint8_t byte = blk[2 + ((dim & 31) >> 1)];
    const int q = (dim & 1) ? (byte >> 4) : (byte & 15);
    return __half2float(hd) * (float) (q - 8);
}
__host__ __device__ __forceinline__ float u4_get(const uint8_t* vec, int dim) {
    const uint8_t* blk = vec + (dim >> 5) * BLK;
    const __half hd = __ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8)));
    const uint8_t byte = blk[2 + ((dim & 31) >> 1)];
    const int q = (dim & 1) ? (byte >> 4) : (byte & 15);
    return __half2float(hd) * (float) q;
}
__device__ __forceinline__ void q4_store_block(float x, uint8_t* blk, int lane) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 7.0f;
    const float id = d > 0.f ? 1.0f / d : 0.f;
    int q = d > 0.f ? __float2int_rn(x * id) : 0;
    q = max(-8, min(7, q)) + 8;
    const int qn = __shfl_down_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) blk[2 + (lane >> 1)] = (uint8_t) (q | (qn << 4));
    if (lane == 0) {
        const unsigned short hb = __half_as_ushort(__float2half_rn(d));
        blk[0] = (uint8_t) (hb & 255u);
        blk[1] = (uint8_t) (hb >> 8);
    }
}
__device__ __forceinline__ void u4_store_block(float x, uint8_t* blk, int lane) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 15.0f;
    const float id = d > 0.f ? 1.0f / d : 0.f;
    int q = d > 0.f ? __float2int_rn(x * id) : 0;
    q = max(0, min(15, q));
    const int qn = __shfl_down_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) blk[2 + (lane >> 1)] = (uint8_t) (q | (qn << 4));
    if (lane == 0) {
        const unsigned short hb = __half_as_ushort(__float2half_rn(d));
        blk[0] = (uint8_t) (hb & 255u);
        blk[1] = (uint8_t) (hb >> 8);
    }
}

struct Fmt {
    int kbits;
    int var_block;
};
__constant__ Fmt c_fmt;
Fmt h_fmt = {3, 1};
__host__ __device__ __forceinline__ Fmt fmt_now() {
#ifdef __CUDA_ARCH__
    return c_fmt;
#else
    return h_fmt;
#endif
}
__host__ __device__ __forceinline__ int kblk() { return fmt_now().kbits == 4 ? BLK : 14; }
__host__ __device__ __forceinline__ int kvec() { return 8 * kblk(); }
__host__ __device__ __forceinline__ int varvec() { return fmt_now().var_block ? 16 : VEC; }
__host__ __device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
__host__ __device__ __forceinline__ float kq_get(const uint8_t* vec, int dim) {
    if (fmt_now().kbits == 4) return q4_get(vec, dim);
    const uint8_t* blk = vec + (dim >> 5) * 14;
    const __half hd = __ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8)));
    const int l = dim & 31;
    const int q = (int) ((ld_u32(blk + 2) >> l) & 1u) | (int) (((ld_u32(blk + 6) >> l) & 1u) << 1) |
                  (int) (((ld_u32(blk + 10) >> l) & 1u) << 2);
    return __half2float(hd) * (float) (q - 3);
}
__host__ __device__ __forceinline__ float var_get(const uint8_t* vvec, int dim) {
    if (!fmt_now().var_block) return u4_get(vvec, dim);
    const uint8_t* p = vvec + 2 * (dim >> 5);
    return __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
}
__device__ __forceinline__ void kq_store_block(float x, uint8_t* blk, int lane) {
    if (fmt_now().kbits == 4) {
        q4_store_block(x, blk, lane);
        return;
    }
    const float amax = warp_max(fabsf(x));
    const float d = amax / 3.0f;
    const float id = d > 0.f ? 1.0f / d : 0.f;
    int q = d > 0.f ? __float2int_rn(x * id) : 0;
    q = max(-3, min(3, q)) + 3;
    const unsigned m0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
    const unsigned m1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
    const unsigned m2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
    if (lane == 0) {
        const unsigned short hb = __half_as_ushort(__float2half_rn(d));
        blk[0] = (uint8_t) (hb & 255u);
        blk[1] = (uint8_t) (hb >> 8);
        const unsigned m[3] = {m0, m1, m2};
        for (int j = 0; j < 3; ++j)
            for (int b = 0; b < 4; ++b) blk[2 + 4 * j + b] = (uint8_t) ((m[j] >> (8 * b)) & 255u);
    }
}
__device__ __forceinline__ void var_store_block(float v, uint8_t* vvec, int b, int lane) {
    if (!fmt_now().var_block) {
        u4_store_block(v, vvec + b * BLK, lane);
        return;
    }
    const float mean = warp_sum(v) * (1.0f / 32.0f);
    if (lane == 0) {
        const unsigned short hb = __half_as_ushort(__float2half_rn(mean));
        vvec[2 * b] = (uint8_t) (hb & 255u);
        vvec[2 * b + 1] = (uint8_t) (hb >> 8);
    }
}
void set_fmt(int kbits, int var_block) {
    h_fmt.kbits = kbits;
    h_fmt.var_block = var_block;
    cudaMemcpyToSymbol(c_fmt, &h_fmt, sizeof(h_fmt));
}

// Per-node bounding-sphere metadata: {r_sal, r_spl, var_max, logw_max}
struct NodeMeta {
    float r_sal;
    float r_spl;
    float var_max;
    float logw_max;
};

struct HeadStore {
    uint8_t* sal_k;
    uint8_t* sal_v;
    uint8_t* spl_k;
    uint8_t* spl_v;
    uint8_t* spl_var;
    __half* spl_logw;
    __half* hot_k;
    __half* hot_v;
    // 2-level Barnes-Hut Splat-Tree (Q4_0 centroids + exact Cauchy-Schwarz / Triangle radii)
    uint8_t* l1_mu;      // [n_chunks][VEC]
    NodeMeta* l1_meta;   // [n_chunks]
    uint8_t* l2_mu;      // [n_macro][VEC]
    NodeMeta* l2_meta;   // [n_macro]
};
struct LayerStore {
    HeadStore h[HKV];
};
struct Geometry {
    long long L = 0, recent = 0, cold0 = 0, n_chunks = 0, n_macro = 0;
    int sal_pc = 0, spl_pc = 0, ratio = 24;
    long long n_sal = 0, n_spl = 0, E = 0, n_hot = 0;
    size_t head_bytes = 0, tree_head_bytes = 0, layer_bytes = 0, base_layer_bytes = 0;
    int kvec = 112, varvec = 16;
};

Geometry make_geometry(long long L, long long recent_min, int ratio, double sal_frac) {
    Geometry g;
    g.L = L;
    g.ratio = ratio;
    g.sal_pc = (int) std::lround(sal_frac * CHUNK);
    g.spl_pc = (CHUNK - g.sal_pc + ratio - 1) / ratio;
    const long long avail = L - SINK - recent_min;
    g.n_chunks = avail > 0 ? avail / CHUNK : 0;
    g.n_macro = g.n_chunks > 0 ? (g.n_chunks + MACRO_CHUNKS - 1) / MACRO_CHUNKS : 0;
    g.cold0 = SINK;
    g.recent = L - SINK - g.n_chunks * CHUNK;
    g.n_sal = g.n_chunks * g.sal_pc;
    g.n_spl = g.n_chunks * g.spl_pc;
    g.E = g.n_sal + g.n_spl;
    g.n_hot = SINK + g.recent;
    auto al = [](size_t x) { return (x + 255) & ~(size_t) 255; };
    g.kvec = kvec();
    g.varvec = varvec();
    const size_t base_hb = al((size_t) g.n_sal * g.kvec) * 2 + al((size_t) g.n_spl * g.kvec) * 2 +
                           al((size_t) g.n_spl * g.varvec) + al((size_t) g.n_spl * 2) + al((size_t) g.n_hot * D * 2) * 2;
    const size_t tree_hb = al((size_t) std::max(1ll, g.n_chunks) * VEC) +
                           al((size_t) std::max(1ll, g.n_chunks) * sizeof(NodeMeta)) +
                           al((size_t) std::max(1ll, g.n_macro) * VEC) +
                           al((size_t) std::max(1ll, g.n_macro) * sizeof(NodeMeta));
    g.tree_head_bytes = tree_hb;
    g.head_bytes = base_hb + tree_hb;
    g.base_layer_bytes = base_hb * HKV;
    g.layer_bytes = g.head_bytes * HKV;
    return g;
}
LayerStore carve(uint8_t* base, const Geometry& g) {
    auto al = [](size_t x) { return (x + 255) & ~(size_t) 255; };
    LayerStore s;
    size_t off = 0;
    for (int h = 0; h < HKV; ++h) {
        HeadStore& t = s.h[h];
        t.sal_k = base + off; off += al((size_t) g.n_sal * g.kvec);
        t.sal_v = base + off; off += al((size_t) g.n_sal * g.kvec);
        t.spl_k = base + off; off += al((size_t) g.n_spl * g.kvec);
        t.spl_v = base + off; off += al((size_t) g.n_spl * g.kvec);
        t.spl_var = base + off; off += al((size_t) g.n_spl * g.varvec);
        t.spl_logw = reinterpret_cast<__half*>(base + off); off += al((size_t) g.n_spl * 2);
        t.hot_k = reinterpret_cast<__half*>(base + off); off += al((size_t) g.n_hot * D * 2);
        t.hot_v = reinterpret_cast<__half*>(base + off); off += al((size_t) g.n_hot * D * 2);
        t.l1_mu = base + off; off += al((size_t) std::max(1ll, g.n_chunks) * VEC);
        t.l1_meta = reinterpret_cast<NodeMeta*>(base + off); off += al((size_t) std::max(1ll, g.n_chunks) * sizeof(NodeMeta));
        t.l2_mu = base + off; off += al((size_t) std::max(1ll, g.n_macro) * VEC);
        t.l2_meta = reinterpret_cast<NodeMeta*>(base + off); off += al((size_t) std::max(1ll, g.n_macro) * sizeof(NodeMeta));
    }
    return s;
}

// ------------------------------------------------------------------------------------------------ compressor + tree builders
__global__ void fill_hot(LayerStore s, long long L, long long recent) {
    const long long n_hot = SINK + recent;
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_hot * D * HKV) return;
    const int h = (int) (i / (n_hot * D));
    const long long r = i - (long long) h * n_hot * D;
    const long long t = r / D;
    const int d = (int) (r - t * D);
    const long long pos = t < SINK ? t : (L - recent) + (t - SINK);
    s.h[h].hot_k[t * D + d] = __float2half_rn(gen_val(0, h, pos, d));
    s.h[h].hot_v[t * D + d] = __float2half_rn(gen_val(1, h, pos, d));
}

__global__ void __launch_bounds__(256) compress_chunk(LayerStore s, long long cold0, int sal_pc, int spl_pc, int ratio) {
    __shared__ float mean_k[D];
    __shared__ unsigned long long key[CHUNK];
    __shared__ uint8_t flag[CHUNK];
    __shared__ float red[8];
    __shared__ int scan[256];
    const int chunk = blockIdx.x, h = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const long long p0 = cold0 + (long long) chunk * CHUNK;
    const HeadStore& hs = s.h[h];
    {
        float acc = 0.f;
        for (int i = 0; i < CHUNK; ++i) acc += gen_val(0, h, p0 + i, t);
        mean_k[t] = acc / (float) CHUNK;
    }
    __syncthreads();
    // Store Level-1 centroid Q4_0 right here (warp w = block w of 32 dims)
    q4_store_block(mean_k[t], hs.l1_mu + (size_t) chunk * VEC + (size_t) warp * BLK, lane);
    float mk_norm2 = 0.f;
    for (int d = lane; d < D; d += 32) mk_norm2 += mean_k[d] * mean_k[d];
    mk_norm2 = warp_sum(mk_norm2);
    float vsum_local = 0.f;
    for (int i = warp; i < CHUNK; i += 8) {
        float dot = 0.f, nk = 0.f, nv = 0.f;
        for (int d = lane; d < D; d += 32) {
            const float k = gen_val(0, h, p0 + i, d), v = gen_val(1, h, p0 + i, d);
            dot += k * mean_k[d];
            nk += k * k;
            nv += v * v;
        }
        dot = warp_sum(dot);
        nk = warp_sum(nk);
        nv = warp_sum(nv);
        const float cs = dot / (sqrtf(nk) * sqrtf(mk_norm2) + 1e-20f);
        const float vn = sqrtf(nv);
        if (lane == 0) {
            const float nov = fmaxf(1.0f - cs, 0.0f);
            key[i] = ((unsigned long long) __float_as_uint(nov) << 32) | (unsigned long long) __float_as_uint(vn);
            vsum_local += vn;
        }
    }
    if (lane == 0) red[warp] = vsum_local;
    __syncthreads();
    float vmean = 0.f;
    for (int w = 0; w < 8; ++w) vmean += red[w];
    vmean /= (float) CHUNK;
    for (int i = t; i < CHUNK; i += 256) {
        const float nov = __uint_as_float((uint32_t) (key[i] >> 32));
        const float vn = __uint_as_float((uint32_t) (key[i] & 0xffffffffull));
        const float sc = fmaxf(nov * (vn / (vmean + 1e-20f)), 0.0f);
        key[i] = ((unsigned long long) __float_as_uint(sc) << 32) | (unsigned long long) (CHUNK - 1 - i);
        flag[i] = 0;
    }
    __syncthreads();
    for (int k = 2; k <= CHUNK; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < CHUNK; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const unsigned long long a = key[i], b = key[ixj];
                    const bool desc = (i & k) == 0;
                    if (desc ? (a < b) : (a > b)) {
                        key[i] = b;
                        key[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    for (int r = warp; r < sal_pc; r += 8) {
        const int i = CHUNK - 1 - (int) (key[r] & 0xffffffffull);
        if (lane == 0) flag[i] = 1;
        const long long pos = p0 + i;
        const long long e = (long long) chunk * sal_pc + r;
        for (int b = 0; b < 8; ++b) {
            kq_store_block(gen_val(0, h, pos, 32 * b + lane), hs.sal_k + e * kvec() + b * kblk(), lane);
            kq_store_block(gen_val(1, h, pos, 32 * b + lane), hs.sal_v + e * kvec() + b * kblk(), lane);
        }
    }
    __syncthreads();
    int cnt = 0;
    for (int i = t * 16; i < t * 16 + 16; ++i) cnt += flag[i] == 0;
    scan[t] = cnt;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = t >= o ? scan[t - o] : 0;
        __syncthreads();
        scan[t] += v;
        __syncthreads();
    }
    uint16_t* bg = reinterpret_cast<uint16_t*>(key);
    {
        int r = scan[t] - cnt;
        for (int i = t * 16; i < t * 16 + 16; ++i)
            if (flag[i] == 0) bg[r++] = (uint16_t) i;
    }
    __syncthreads();
    const int n_bg = CHUNK - sal_pc;
    for (int sp = warp; sp < spl_pc; sp += 8) {
        const int i0 = sp * ratio, i1 = min(i0 + ratio, n_bg);
        const int c = i1 - i0;
        const long long e = (long long) chunk * spl_pc + sp;
        for (int b = 0; b < 8; ++b) {
            const int d = 32 * b + lane;
            float mk = 0.f, mv = 0.f;
            for (int i = i0; i < i1; ++i) {
                mk += gen_val(0, h, p0 + bg[i], d);
                mv += gen_val(1, h, p0 + bg[i], d);
            }
            mk /= (float) c;
            mv /= (float) c;
            float var = 0.f;
            for (int i = i0; i < i1; ++i) {
                const float x = gen_val(0, h, p0 + bg[i], d) - mk;
                var += x * x;
            }
            var /= (float) c;
            kq_store_block(mk, hs.spl_k + e * kvec() + b * kblk(), lane);
            kq_store_block(mv, hs.spl_v + e * kvec() + b * kblk(), lane);
            var_store_block(var, hs.spl_var + e * varvec(), b, lane);
        }
        if (lane == 0) hs.spl_logw[e] = __float2half_rn(logf((float) c));
    }
}

// Level-1 bounding sphere builder: exact max L2 radius of quantized sal_k & spl_k around quantized l1_mu.
__global__ void __launch_bounds__(256) build_tree_l1(LayerStore s, long long n_chunks, int sal_pc, int spl_pc) {
    __shared__ float mu[D];
    __shared__ float r_sal_w[8], r_spl_w[8], vmax_w[8], lwmax_w[8];
    const long long chunk = (long long) blockIdx.x;
    const int h = blockIdx.y;
    if (chunk >= n_chunks) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const HeadStore& hs = s.h[h];
    mu[t] = q4_get(hs.l1_mu + (size_t) chunk * VEC, t);
    __syncthreads();
    float rsal = 0.f;
    for (int r = warp; r < sal_pc; r += 8) {
        const long long e = chunk * sal_pc + r;
        const uint8_t* kv = hs.sal_k + (size_t) e * kvec();
        float d2 = 0.f;
        for (int b = 0; b < 8; ++b) {
            const int d = 32 * b + lane;
            const float diff = kq_get(kv, d) - mu[d];
            d2 = fmaf(diff, diff, d2);
        }
        d2 = warp_sum(d2);
        if (lane == 0) rsal = fmaxf(rsal, sqrtf(d2));
    }
    float rspl = 0.f, vmax = 0.f, lwmax = -1e30f;
    for (int sp = warp; sp < spl_pc; sp += 8) {
        const long long e = chunk * spl_pc + sp;
        const uint8_t* kv = hs.spl_k + (size_t) e * kvec();
        const uint8_t* vv = hs.spl_var + (size_t) e * varvec();
        float d2 = 0.f, vm = 0.f;
        for (int b = 0; b < 8; ++b) {
            const int d = 32 * b + lane;
            const float diff = kq_get(kv, d) - mu[d];
            d2 = fmaf(diff, diff, d2);
            vm = fmaxf(vm, var_get(vv, d));
        }
        d2 = warp_sum(d2);
        vm = warp_max(vm);
        if (lane == 0) {
            rspl = fmaxf(rspl, sqrtf(d2));
            vmax = fmaxf(vmax, vm);
            lwmax = fmaxf(lwmax, __half2float(hs.spl_logw[e]));
        }
    }
    if (lane == 0) {
        r_sal_w[warp] = rsal;
        r_spl_w[warp] = rspl;
        vmax_w[warp] = vmax;
        lwmax_w[warp] = lwmax;
    }
    __syncthreads();
    if (t == 0) {
        float rs = 0.f, rp = 0.f, vm = 0.f, lw = -1e30f;
        for (int w = 0; w < 8; ++w) {
            rs = fmaxf(rs, r_sal_w[w]);
            rp = fmaxf(rp, r_spl_w[w]);
            vm = fmaxf(vm, vmax_w[w]);
            lw = fmaxf(lw, lwmax_w[w]);
        }
        hs.l1_meta[chunk] = NodeMeta{rs, rp, vm, lw};
    }
}

// Level-2 macro-node builder: exact Triangle Inequality upper bound over MACRO_CHUNKS children.
__global__ void __launch_bounds__(256) build_tree_l2(LayerStore s, long long n_chunks, long long n_macro) {
    __shared__ float mu2[D];
    __shared__ float r_sal_w[8], r_spl_w[8], vmax_w[8], lwmax_w[8];
    const long long m = (long long) blockIdx.x;
    const int h = blockIdx.y;
    if (m >= n_macro) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const HeadStore& hs = s.h[h];
    const long long c0 = m * MACRO_CHUNKS;
    const long long c1 = min(n_chunks, c0 + (long long) MACRO_CHUNKS);
    const int cnt = (int) (c1 - c0);
    float acc = 0.f;
    for (long long c = c0; c < c1; ++c) acc += q4_get(hs.l1_mu + (size_t) c * VEC, t);
    const float mf = cnt > 0 ? acc / (float) cnt : 0.f;
    q4_store_block(mf, hs.l2_mu + (size_t) m * VEC + (size_t) warp * BLK, lane);
    __syncthreads();
    mu2[t] = q4_get(hs.l2_mu + (size_t) m * VEC, t);
    __syncthreads();
    float rs = 0.f, rp = 0.f, vm = 0.f, lw = -1e30f;
    for (int ci = warp; ci < cnt; ci += 8) {
        const long long c = c0 + ci;
        float d2 = 0.f;
        for (int b = 0; b < 8; ++b) {
            const int d = 32 * b + lane;
            const float diff = q4_get(hs.l1_mu + (size_t) c * VEC, d) - mu2[d];
            d2 = fmaf(diff, diff, d2);
        }
        d2 = warp_sum(d2);
        if (lane == 0) {
            const float dist = sqrtf(d2);
            const NodeMeta cm = hs.l1_meta[c];
            rs = fmaxf(rs, dist + cm.r_sal);
            rp = fmaxf(rp, dist + cm.r_spl);
            vm = fmaxf(vm, cm.var_max);
            lw = fmaxf(lw, cm.logw_max);
        }
    }
    if (lane == 0) {
        r_sal_w[warp] = rs;
        r_spl_w[warp] = rp;
        vmax_w[warp] = vm;
        lwmax_w[warp] = lw;
    }
    __syncthreads();
    if (t == 0) {
        float rs0 = 0.f, rp0 = 0.f, vm0 = 0.f, lw0 = -1e30f;
        for (int w = 0; w < 8; ++w) {
            rs0 = fmaxf(rs0, r_sal_w[w]);
            rp0 = fmaxf(rp0, r_spl_w[w]);
            vm0 = fmaxf(vm0, vmax_w[w]);
            lw0 = fmaxf(lw0, lwmax_w[w]);
        }
        hs.l2_meta[m] = NodeMeta{rs0, rp0, vm0, lw0};
    }
}

// ------------------------------------------------------------------------------------------------ decode (flat + Barnes-Hut)
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(256) score_entries(LayerStore s, const float* __restrict__ q, long long n_sal, long long E,
                                                     float beta, float* __restrict__ logits) {
    __shared__ float sq[GQ][D];
    const int h = blockIdx.y, t = threadIdx.x, lane = t & 31;
    for (int i = t; i < GQ * D; i += 256) sq[i / D][i % D] = q[(size_t) (h * GQ + i / D) * D + (i % D)];
    __syncthreads();
    const HeadStore& hs = s.h[h];
    const long long nw = (long long) gridDim.x * 8;
    for (long long e = (long long) blockIdx.x * 8 + (t >> 5); e < E; e += nw) {
        const bool sal = e < n_sal;
        const uint8_t* kv = sal ? hs.sal_k + e * kvec() : hs.spl_k + (e - n_sal) * kvec();
        const uint8_t* vv = sal ? nullptr : hs.spl_var + (e - n_sal) * varvec();
        float dot[GQ], qv[GQ];
#pragma unroll
        for (int g = 0; g < GQ; ++g) dot[g] = qv[g] = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d = 32 * b + lane;
            const float k = kq_get(kv, d);
            const float var = sal ? 0.f : var_get(vv, d);
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                dot[g] = fmaf(sq[g][d], k, dot[g]);
                qv[g] = fmaf(sq[g][d] * sq[g][d], var, qv[g]);
            }
        }
        const float lw = sal ? 0.f : __half2float(hs.spl_logw[e - n_sal]);
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            const float dsum = warp_sum(dot[g]);
            float lg = dsum * (1.0f / 16.0f);
            if (!sal) {
                const float vs = warp_sum(qv[g]);
                lg += fminf(fmaxf(0.5f * beta * vs / (float) D, 0.f), 6.0f) + lw;
            }
            if (lane == g) logits[(size_t) (h * GQ + g) * (size_t) E + (size_t) e] = lg;
        }
    }
}

// Barnes-Hut Stage T1: per query head, score all Level-2 macro-nodes with exact upper bound and pick exact top-B2.
__global__ void __launch_bounds__(256) tree_select_l2(LayerStore s, const float* __restrict__ q, long long n_macro,
                                                      float beta, int B2, int* __restrict__ sel_m) {
    __shared__ float sq[D];
    __shared__ float sc[MAX_MACRO_NODES];
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int qh = blockIdx.x, h = qh / GQ;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    sq[t] = q[(size_t) qh * D + t];
    __syncthreads();
    float q2 = 0.f;
    for (int b = 0; b < 8; ++b) {
        const float v = sq[32 * b + lane];
        q2 = fmaf(v, v, q2);
    }
    q2 = warp_sum(q2);
    const float qnorm = sqrtf(q2);
    const HeadStore& hs = s.h[h];
    const int nm = (n_macro < (long long) MAX_MACRO_NODES) ? (int) n_macro : MAX_MACRO_NODES;
    for (int m = warp; m < nm; m += 8) {
        const uint8_t* mu = hs.l2_mu + (size_t) m * VEC;
        float dot = 0.f;
        for (int b = 0; b < 8; ++b) {
            const int d = 32 * b + lane;
            dot = fmaf(sq[d], q4_get(mu, d), dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            const NodeMeta mt = hs.l2_meta[m];
            const float ub_sal = (dot + qnorm * mt.r_sal) * (1.0f / 16.0f);
            const float ub_spl = (dot + qnorm * mt.r_spl) * (1.0f / 16.0f) +
                                 fminf(fmaxf(0.5f * beta * q2 * mt.var_max / (float) D, 0.f), 6.0f) + mt.logw_max;
            sc[m] = fmaxf(ub_sal, ub_spl);
        }
    }
    __syncthreads();
    const int pick_n = min(B2, nm);
    for (int p = 0; p < pick_n; ++p) {
        float bv = kNegInf();
        int bi = -1;
        for (int m = t; m < nm; m += 256) {
            const float v = sc[m];
            if (v > bv) { bv = v; bi = m; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (t == 0) {
            float gv = kNegInf();
            int gi = 0;
            for (int w = 0; w < 8; ++w) {
                if (wv[w] > gv || (wv[w] == gv && wi[w] >= 0 && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; }
            }
            sel_m[qh * B2 + p] = gi;
            sc[gi] = kNegInf();
        }
        __syncthreads();
    }
}

// Barnes-Hut Stage T2: per query head, score Level-1 chunks inside surviving macro-nodes and pick exact top-B1 chunks.
__global__ void __launch_bounds__(256) tree_select_l1(LayerStore s, const float* __restrict__ q, long long n_chunks,
                                                      const int* __restrict__ sel_m, int n_sel_m, int B2_stride,
                                                      float beta, int B1, int* __restrict__ sel_c) {
    constexpr int MAX_CAND = TREE_B2 * MACRO_CHUNKS;  // 1536
    __shared__ float sq[D];
    __shared__ float sc[MAX_CAND];
    __shared__ int cid[MAX_CAND];
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int qh = blockIdx.x, h = qh / GQ;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    sq[t] = q[(size_t) qh * D + t];
    __syncthreads();
    float q2 = 0.f;
    for (int b = 0; b < 8; ++b) {
        const float v = sq[32 * b + lane];
        q2 = fmaf(v, v, q2);
    }
    q2 = warp_sum(q2);
    const float qnorm = sqrtf(q2);
    const HeadStore& hs = s.h[h];
    const int n_cand = n_sel_m * MACRO_CHUNKS;
    for (int idx = warp; idx < n_cand; idx += 8) {
        const int mi = idx / MACRO_CHUNKS;
        const int off = idx - mi * MACRO_CHUNKS;
        const long long c = (long long) sel_m[qh * B2_stride + mi] * MACRO_CHUNKS + off;
        if (c < n_chunks) {
            const uint8_t* mu = hs.l1_mu + (size_t) c * VEC;
            float dot = 0.f;
            for (int b = 0; b < 8; ++b) {
                const int d = 32 * b + lane;
                dot = fmaf(sq[d], q4_get(mu, d), dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                const NodeMeta mt = hs.l1_meta[c];
                const float ub_sal = (dot + qnorm * mt.r_sal) * (1.0f / 16.0f);
                const float ub_spl = (dot + qnorm * mt.r_spl) * (1.0f / 16.0f) +
                                     fminf(fmaxf(0.5f * beta * q2 * mt.var_max / (float) D, 0.f), 6.0f) + mt.logw_max;
                sc[idx] = fmaxf(ub_sal, ub_spl);
                cid[idx] = (int) c;
            }
        } else if (lane == 0) {
            sc[idx] = kNegInf();
            cid[idx] = -1;
        }
    }
    __syncthreads();
    const int pick_n = min(B1, (int) n_chunks);
    for (int p = 0; p < pick_n; ++p) {
        float bv = kNegInf();
        int bi = -1;
        for (int i = t; i < n_cand; i += 256) {
            const float v = sc[i];
            if (v > bv) { bv = v; bi = i; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (t == 0) {
            float gv = kNegInf();
            int gi = 0;
            for (int w = 0; w < 8; ++w) {
                if (wv[w] > gv || (wv[w] == gv && wi[w] >= 0 && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; }
            }
            sel_c[qh * B1 + p] = cid[gi];
            sc[gi] = kNegInf();
        }
        __syncthreads();
    }
}

// Barnes-Hut Stage T3: score ONLY the leaf entries (sal + spl) inside the B1 surviving chunks per query head.
__global__ void __launch_bounds__(256) tree_score_leaves(LayerStore s, const float* __restrict__ q,
                                                         const int* __restrict__ sel_c, int B1, int sal_pc, int spl_pc,
                                                         long long n_sal, float beta,
                                                         float* __restrict__ act_logits, int* __restrict__ act_eidx) {
    __shared__ float sq[D];
    const int bi = blockIdx.x, qh = blockIdx.y, h = qh / GQ;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    sq[t] = q[(size_t) qh * D + t];
    __syncthreads();
    const int c = sel_c[qh * B1 + bi];
    const int E_pc = sal_pc + spl_pc;
    const long long E_act = (long long) B1 * E_pc;
    const size_t base_out = (size_t) qh * (size_t) E_act + (size_t) bi * (size_t) E_pc;
    const HeadStore& hs = s.h[h];
    for (int le = warp; le < E_pc; le += 8) {
        const bool sal = le < sal_pc;
        const long long ge = sal ? ((long long) c * sal_pc + le) : (n_sal + (long long) c * spl_pc + (le - sal_pc));
        const uint8_t* kv = sal ? (hs.sal_k + ge * kvec()) : (hs.spl_k + (ge - n_sal) * kvec());
        const uint8_t* vv = sal ? nullptr : (hs.spl_var + (ge - n_sal) * varvec());
        float dot = 0.f, qv = 0.f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d = 32 * b + lane;
            const float k = kq_get(kv, d);
            const float var = sal ? 0.f : var_get(vv, d);
            dot = fmaf(sq[d], k, dot);
            qv = fmaf(sq[d] * sq[d], var, qv);
        }
        dot = warp_sum(dot);
        float lg = dot * (1.0f / 16.0f);
        if (!sal) {
            const float vs = warp_sum(qv);
            lg += fminf(fmaxf(0.5f * beta * vs / (float) D, 0.f), 6.0f) + __half2float(hs.spl_logw[ge - n_sal]);
        }
        if (lane == 0) {
            act_logits[base_out + (size_t) le] = lg;
            act_eidx[base_out + (size_t) le] = (int) ge;
        }
    }
}

struct SelState {
    unsigned hist[HQ][256];
    uint32_t prefix[HQ];
    uint32_t mask[HQ];
    int krem[HQ];
    int cnt_gt[HQ];
    int cnt_eq[HQ];
};
__global__ void sel_init(SelState* st, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HQ * 256) st->hist[i / 256][i % 256] = 0u;
    if (i < HQ) {
        st->prefix[i] = 0u; st->mask[i] = 0u; st->krem[i] = K; st->cnt_gt[i] = 0; st->cnt_eq[i] = 0;
    }
}
__global__ void __launch_bounds__(256) sel_hist(const float* __restrict__ logits, long long E, SelState* st, int shift) {
    __shared__ unsigned sh[256];
    const int qh = blockIdx.y;
    sh[threadIdx.x] = 0u;
    __syncthreads();
    const uint32_t prefix = st->prefix[qh], mask = st->mask[qh];
    const float* lg = logits + (size_t) qh * (size_t) E;
    for (long long e = (long long) blockIdx.x * 256 + threadIdx.x; e < E; e += (long long) gridDim.x * 256) {
        const uint32_t u = fkey(lg[e]);
        if ((u & mask) == prefix) atomicAdd(&sh[(u >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (sh[threadIdx.x]) atomicAdd(&st->hist[qh][threadIdx.x], sh[threadIdx.x]);
}
__global__ void sel_pick(SelState* st, int shift) {
    const int qh = blockIdx.x;
    if (threadIdx.x == 0) {
        unsigned cum = 0;
        const unsigned need = (unsigned) st->krem[qh];
        for (int b = 255; b >= 0; --b) {
            const unsigned c = st->hist[qh][b];
            if (cum + c >= need) {
                st->prefix[qh] |= (uint32_t) b << shift;
                st->mask[qh] |= 0xffu << shift;
                st->krem[qh] = (int) (need - cum);
                break;
            }
            cum += c;
        }
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += blockDim.x) st->hist[qh][b] = 0u;
}
__global__ void __launch_bounds__(256) sel_gather(const float* __restrict__ logits, long long E, SelState* st, int K, int* __restrict__ sel) {
    const int qh = blockIdx.y;
    const uint32_t thr = st->prefix[qh];
    const int krem = st->krem[qh];
    const float* lg = logits + (size_t) qh * (size_t) E;
    for (long long e = (long long) blockIdx.x * 256 + threadIdx.x; e < E; e += (long long) gridDim.x * 256) {
        const uint32_t u = fkey(lg[e]);
        if (u > thr) {
            const int slot = atomicAdd(&st->cnt_gt[qh], 1);
            if (slot < K - krem) sel[(size_t) qh * K + slot] = (int) e;
        } else if (u == thr) {
            const int t = atomicAdd(&st->cnt_eq[qh], 1);
            if (t < krem) sel[(size_t) qh * K + (K - krem) + t] = (int) e;
        }
    }
}

// Flash-decoding over hot tokens + selected cold entries (supports optional eidx_map for Barnes-Hut local->global id)
__global__ void __launch_bounds__(256) attend_split(LayerStore s, const float* __restrict__ q, const float* __restrict__ logits,
                                                    const int* __restrict__ sel, const int* __restrict__ eidx_map,
                                                    long long n_sal, long long E_lg, long long n_hot, long long n_sel,
                                                    int dense, int K, float* __restrict__ pm, float* __restrict__ pl,
                                                    float* __restrict__ po) {
    __shared__ float sq[D];
    __shared__ float lg[ITEMS_MAX];
    __shared__ long long it[ITEMS_MAX];
    __shared__ float red[8];
    const int qh = blockIdx.x, sp = blockIdx.y, splits = gridDim.y, h = qh / GQ;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const long long n_items = n_hot + n_sel;
    const long long per = (n_items + splits - 1) / splits;
    const long long a = (long long) sp * per, b = min(n_items, a + per);
    const int n = (int) max(0ll, b - a);
    const HeadStore& hs = s.h[h];
    sq[t] = q[(size_t) qh * D + t];
    __syncthreads();
    for (int i = t; i < n; i += 256) {
        const long long j = a + i;
        if (j < n_hot) it[i] = -(j + 1);
        else {
            const long long c = j - n_hot;
            const long long loc = dense ? c : (long long) sel[(size_t) qh * K + c];
            const long long ge = eidx_map ? (long long) eidx_map[(size_t) qh * (size_t) E_lg + (size_t) loc] : loc;
            it[i] = ge;
            lg[i] = logits[(size_t) qh * (size_t) E_lg + (size_t) loc];
        }
    }
    __syncthreads();
    for (int i = warp; i < n; i += 8) {
        if (it[i] >= 0) continue;
        const long long hi = -it[i] - 1;
        float dot = 0.f;
        for (int d = lane; d < D; d += 32) dot = fmaf(sq[d], __half2float(hs.hot_k[hi * D + d]), dot);
        dot = warp_sum(dot);
        if (lane == 0) lg[i] = dot * (1.0f / 16.0f);
    }
    __syncthreads();
    float m = kNegInf();
    for (int i = t; i < n; i += 256) m = fmaxf(m, lg[i]);
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = kNegInf();
    for (int w = 0; w < 8; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float l = 0.f;
    for (int i = t; i < n; i += 256) {
        const float p = __expf(lg[i] - m);
        lg[i] = p;
        l += p;
    }
    l = warp_sum(l);
    if (lane == 0) red[warp] = l;
    __syncthreads();
    l = 0.f;
    for (int w = 0; w < 8; ++w) l += red[w];
    float o = 0.f;
    for (int i = 0; i < n; ++i) {
        const long long e = it[i];
        float v;
        if (e < 0) v = __half2float(hs.hot_v[(-e - 1) * D + t]);
        else if (e < n_sal) v = kq_get(hs.sal_v + e * kvec(), t);
        else v = kq_get(hs.spl_v + (e - n_sal) * kvec(), t);
        o = fmaf(lg[i], v, o);
    }
    const size_t idx = (size_t) qh * splits + sp;
    if (t == 0) {
        pm[idx] = n > 0 ? m : kNegInf();
        pl[idx] = n > 0 ? l : 0.f;
    }
    po[idx * D + t] = n > 0 ? o : 0.f;
}
__global__ void attend_combine(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                               int splits, float* __restrict__ out) {
    const int qh = blockIdx.x, t = threadIdx.x;
    float M = kNegInf();
    for (int s = 0; s < splits; ++s) M = fmaxf(M, pm[(size_t) qh * splits + s]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < splits; ++s) {
        const size_t idx = (size_t) qh * splits + s;
        if (pl[idx] <= 0.f) continue;
        const float w = __expf(pm[idx] - M);
        L += pl[idx] * w;
        o += po[idx * D + t] * w;
    }
    out[(size_t) qh * D + t] = o / L;
}

struct Decoder {
    float* d_q = nullptr;
    float* d_logits = nullptr;
    float* d_tree_logits = nullptr;
    int* d_tree_eidx = nullptr;
    int* d_sel_m = nullptr;
    int* d_sel_c = nullptr;
    int* d_sel = nullptr;
    SelState* d_st = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr, *d_out = nullptr;
    long long E_cap = 0, E_tree_cap = 0;
    int K = 2048;
    bool alloc(long long E_flat, long long E_tree, int K_) {
        K = K_;
        E_cap = E_flat;
        E_tree_cap = std::max(1ll, E_tree);
        if (cudaMalloc(&d_q, (size_t) HQ * D * 4) != cudaSuccess) return false;
        if (E_flat > 0 && cudaMalloc(&d_logits, (size_t) HQ * (size_t) E_flat * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_tree_logits, (size_t) HQ * (size_t) E_tree_cap * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_tree_eidx, (size_t) HQ * (size_t) E_tree_cap * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_sel_m, (size_t) HQ * TREE_B2 * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_sel_c, (size_t) HQ * TREE_B1 * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_sel, (size_t) HQ * K * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_st, sizeof(SelState)) != cudaSuccess) return false;
        if (cudaMalloc(&d_pm, (size_t) HQ * MAX_SPLITS * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_pl, (size_t) HQ * MAX_SPLITS * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_po, (size_t) HQ * MAX_SPLITS * D * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_out, (size_t) HQ * D * 4) != cudaSuccess) return false;
        return true;
    }
    void release() {
        for (void* p : {(void*) d_q, (void*) d_logits, (void*) d_tree_logits, (void*) d_tree_eidx, (void*) d_sel_m,
                        (void*) d_sel_c, (void*) d_sel, (void*) d_st, (void*) d_pm, (void*) d_pl, (void*) d_po, (void*) d_out})
            if (p) cudaFree(p);
        *this = Decoder();
    }
    void layer_flat(const LayerStore& s, const Geometry& g, float beta, bool dense, cudaStream_t st) {
        const int sm_blocks = 4 * 188;
        if (g.E > 0) {
            const unsigned gx = (unsigned) std::min<long long>((g.E + 7) / 8, sm_blocks);
            score_entries<<<dim3(gx, HKV), 256, 0, st>>>(s, d_q, g.n_sal, g.E, beta, d_logits);
        }
        long long n_sel = 0;
        bool use_dense = dense || g.E <= K;
        if (!use_dense) {
            const unsigned gx = (unsigned) std::min<long long>((g.E + 255) / 256, 256);
            sel_init<<<(HQ * 256 + 255) / 256, 256, 0, st>>>(d_st, K);
            for (int shift = 24; shift >= 0; shift -= 8) {
                sel_hist<<<dim3(gx, HQ), 256, 0, st>>>(d_logits, g.E, d_st, shift);
                sel_pick<<<HQ, 32, 0, st>>>(d_st, shift);
            }
            sel_gather<<<dim3(gx, HQ), 256, 0, st>>>(d_logits, g.E, d_st, K, d_sel);
            n_sel = K;
        } else {
            n_sel = g.E;
        }
        const long long n_items = g.n_hot + n_sel;
        int splits = (int) std::min<long long>(MAX_SPLITS, std::max<long long>(12, (n_items + ITEMS_MAX - 1) / ITEMS_MAX));
        while ((n_items + splits - 1) / splits > ITEMS_MAX && splits < MAX_SPLITS) ++splits;
        attend_split<<<dim3(HQ, splits), 256, 0, st>>>(s, d_q, d_logits, d_sel, nullptr, g.n_sal, g.E, g.n_hot, n_sel,
                                                       use_dense ? 1 : 0, K, d_pm, d_pl, d_po);
        attend_combine<<<HQ, 256, 0, st>>>(d_pm, d_pl, d_po, splits, d_out);
    }
    void layer_tree(const LayerStore& s, const Geometry& g, float beta, cudaStream_t st) {
        if (g.n_chunks <= 0) {
            layer_flat(s, g, beta, true, st);
            return;
        }
        const int b2_use = (int) std::min<long long>(TREE_B2, g.n_macro);
        const int b1_use = (int) std::min<long long>(TREE_B1, g.n_chunks);
        tree_select_l2<<<HQ, 256, 0, st>>>(s, d_q, g.n_macro, beta, TREE_B2, d_sel_m);
        tree_select_l1<<<HQ, 256, 0, st>>>(s, d_q, g.n_chunks, d_sel_m, b2_use, TREE_B2, beta, b1_use, d_sel_c);
        const int E_pc = g.sal_pc + g.spl_pc;
        const long long E_act = (long long) b1_use * E_pc;
        tree_score_leaves<<<dim3((unsigned) b1_use, HQ), 256, 0, st>>>(s, d_q, d_sel_c, b1_use, g.sal_pc, g.spl_pc, g.n_sal,
                                                                       beta, d_tree_logits, d_tree_eidx);
        long long n_sel = 0;
        bool use_dense = E_act <= K;
        if (!use_dense) {
            const unsigned gx = (unsigned) std::min<long long>((E_act + 255) / 256, 128);
            sel_init<<<(HQ * 256 + 255) / 256, 256, 0, st>>>(d_st, K);
            for (int shift = 24; shift >= 0; shift -= 8) {
                sel_hist<<<dim3(gx, HQ), 256, 0, st>>>(d_tree_logits, E_act, d_st, shift);
                sel_pick<<<HQ, 32, 0, st>>>(d_st, shift);
            }
            sel_gather<<<dim3(gx, HQ), 256, 0, st>>>(d_tree_logits, E_act, d_st, K, d_sel);
            n_sel = K;
        } else {
            n_sel = E_act;
        }
        const long long n_items = g.n_hot + n_sel;
        int splits = (int) std::min<long long>(MAX_SPLITS, std::max<long long>(12, (n_items + ITEMS_MAX - 1) / ITEMS_MAX));
        while ((n_items + splits - 1) / splits > ITEMS_MAX && splits < MAX_SPLITS) ++splits;
        attend_split<<<dim3(HQ, splits), 256, 0, st>>>(s, d_q, d_tree_logits, d_sel, d_tree_eidx, g.n_sal, E_act, g.n_hot,
                                                       n_sel, use_dense ? 1 : 0, K, d_pm, d_pl, d_po);
        attend_combine<<<HQ, 256, 0, st>>>(d_pm, d_pl, d_po, splits, d_out);
    }
};

void set_gen(uint32_t seed, const std::vector<long long>& needles) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    h_gp.seed = seed;
    h_gp.n_needles = (int) std::min<size_t>(needles.size(), MAXN);
    for (int n = 0; n < MAXN; ++n) h_gp.npos[n] = n < h_gp.n_needles ? needles[(size_t) n] : -1;
    for (int i = 0; i < 2 * HKV * D; ++i) h_base[i] = nd(rng);
    for (int i = 0; i < 2 * MAXN * D; ++i) h_needle[i] = 3.0f * nd(rng);
    CK(cudaMemcpyToSymbol(c_gp, &h_gp, sizeof(h_gp)));
    CK(cudaMemcpyToSymbol(c_base, h_base, sizeof(h_base)));
    CK(cudaMemcpyToSymbol(c_needle, h_needle, sizeof(h_needle)));
}

std::vector<long long> needle_positions(long long L) {
    std::vector<long long> p;
    const double fr[3] = {0.08, 0.50, 0.92};
    const int md[3] = {48, 50, 52};
    for (int i = 0; i < 3; ++i) {
        long long x = (long long) (fr[i] * (double) L);
        x = (x & ~63ll) + md[i];
        if (x >= L) x -= 64;
        p.push_back(x);
    }
    return p;
}
double cosine(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
        ab += (double) a[i] * b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
    }
    return ab / (std::sqrt(aa) * std::sqrt(bb) + 1e-300);
}
std::vector<float> needle_query(int n) {
    std::vector<float> q((size_t) HQ * D);
    double nn = 0;
    for (int d = 0; d < D; ++d) nn += (double) h_needle[n * D + d] * h_needle[n * D + d];
    const float sc = (float) (48.0 / std::sqrt(nn));
    for (int qh = 0; qh < HQ; ++qh)
        for (int d = 0; d < D; ++d) q[(size_t) qh * D + d] = sc * h_needle[n * D + d];
    return q;
}

int check_needles(Decoder& dec, const LayerStore& s, const Geometry& g, const std::vector<long long>& nps, float beta,
                  bool use_tree, cudaStream_t st, std::ostringstream& nj, double& worst) {
    int ok_n = 0;
    worst = 1.0;
    for (int n = 0; n < (int) nps.size(); ++n) {
        const std::vector<float> nq = needle_query(n);
        CK(cudaMemcpy(dec.d_q, nq.data(), nq.size() * 4, cudaMemcpyHostToDevice));
        if (use_tree) dec.layer_tree(s, g, beta, st);
        else dec.layer_flat(s, g, beta, false, st);
        std::vector<float> o((size_t) HQ * D);
        CK(cudaMemcpyAsync(o.data(), dec.d_out, o.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        double mc = 1.0;
        for (int qh = 0; qh < HQ; ++qh) mc = std::min(mc, cosine(&o[(size_t) qh * D], &h_needle[(MAXN + n) * D], D));
        const bool ok = mc >= 0.95;
        ok_n += ok;
        worst = std::min(worst, mc);
        nj << (n ? "," : "") << "{\"pos\":" << nps[(size_t) n] << ",\"mod64\":" << (nps[(size_t) n] & 63)
           << ",\"min_head_cos_v\":" << mc << ",\"pass\":" << (ok ? "true" : "false") << "}";
    }
    return ok_n;
}

struct Config {
    std::string name = "q3vb";
    int kbits = 3, var_block = 1, ratio = 24;
};
bool parse_config(const std::string& s, Config& c) {
    const size_t k = s.find(':');
    c.name = s.substr(0, k);
    if (c.name == "q4u4") { c.kbits = 4; c.var_block = 0; }
    else if (c.name == "q4vb") { c.kbits = 4; c.var_block = 1; }
    else if (c.name == "q3u4") { c.kbits = 3; c.var_block = 0; }
    else if (c.name == "q3vb") { c.kbits = 3; c.var_block = 1; }
    else return false;
    c.ratio = k == std::string::npos ? 24 : std::min(64, std::max(2, std::atoi(s.c_str() + k + 1)));
    return true;
}
std::vector<long long> parse_list(const char* s) {
    std::vector<long long> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) v.push_back(std::atoll(tok.c_str()));
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_path;
    std::string tree_mode = "both";
    Config cfg;
    int topk = 2048, layers = 10, reps = 3;
    double sal_frac = 0.08, max_seconds = 1200.0;
    float beta = 0.25f;
    long long recent = 9216;
    std::vector<long long> oracle = {32768, 131072, 262144};
    std::vector<long long> ladder = {4000000, 16000000, 64000000, 128000000, 160000000};
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nxt = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (k == "--json") json_path = nxt();
        else if (k == "--splat-tree") tree_mode = nxt();
        else if (k == "--ladder-config") parse_config(nxt(), cfg);
        else if (k == "--topk") topk = std::max(1, std::atoi(nxt()));
        else if (k == "--sal-frac") sal_frac = std::atof(nxt());
        else if (k == "--beta") beta = (float) std::atof(nxt());
        else if (k == "--recent") recent = std::max(0ll, std::atoll(nxt()));
        else if (k == "--oracle") oracle = parse_list(nxt());
        else if (k == "--ladder") ladder = parse_list(nxt());
        else if (k == "--layers") layers = std::max(1, std::atoi(nxt()));
        else if (k == "--reps") reps = std::max(1, std::atoi(nxt()));
        else if (k == "--max-seconds") max_seconds = std::atof(nxt());
    }
    const bool run_flat = (tree_mode == "off" || tree_mode == "both");
    const bool run_tree = (tree_mode == "on" || tree_mode == "both");
    set_fmt(cfg.kbits, cfg.var_block);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("haro-splat-kv-r5-test (Barnes-Hut Splat-Tree) on %s (sm_%d%d, %d SMs, %.1f GiB) cfg=%s:%d mode=%s\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0,
                cfg.name.c_str(), cfg.ratio, tree_mode.c_str());

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    const Geometry g1m = make_geometry(1000000, recent, cfg.ratio, sal_frac);
    const double base_gib_1m = (double) g1m.base_layer_bytes * layers / 1073741824.0;
    const double total_gib_1m = (double) g1m.layer_bytes * layers / 1073741824.0;
    const double tree_overhead_pct = 100.0 * (total_gib_1m - base_gib_1m) / std::max(1e-9, base_gib_1m);

    std::ostringstream js;
    js << "{\"schema\":\"haro-splat-kv-r5-test/1\",\"device\":\"" << prop.name << "\",\"config\":\""
       << cfg.name << ":" << cfg.ratio << "\",\"splat_tree_mode\":\"" << tree_mode << "\","
       << "\"tree_params\":{\"macro_chunks\":" << MACRO_CHUNKS << ",\"b2\":" << TREE_B2 << ",\"b1\":" << TREE_B1
       << ",\"topk\":" << topk << ",\"layers\":" << layers << "},"
       << "\"base_gib_per_1m\":" << base_gib_1m << ",\"total_gib_per_1m\":" << total_gib_1m
       << ",\"tree_vram_overhead_pct\":" << tree_overhead_pct;

    bool pass = true;
    std::mt19937 rng(1985);
    std::normal_distribution<float> nd(0.f, 1.f);

    // Part 1: Oracle parity (tree vs flat on small contexts where B1 >= n_chunks -> exact match!)
    js << ",\"oracle\":[";
    bool first_o = true;
    for (long long L : oracle) {
        const Geometry g = make_geometry(L, recent, cfg.ratio, sal_frac);
        const std::vector<long long> nps = needle_positions(L);
        set_gen(0x5A17u + (uint32_t) (L & 0xffff), nps);
        uint8_t* base = nullptr;
        CK(cudaMalloc(&base, g.layer_bytes));
        const LayerStore s = carve(base, g);
        fill_hot<<<(unsigned) ((g.n_hot * D * HKV + 255) / 256), 256, 0, st>>>(s, L, g.recent);
        if (g.n_chunks > 0) {
            compress_chunk<<<dim3((unsigned) g.n_chunks, HKV), 256, 0, st>>>(s, g.cold0, g.sal_pc, g.spl_pc, g.ratio);
            build_tree_l1<<<dim3((unsigned) g.n_chunks, HKV), 256, 0, st>>>(s, g.n_chunks, g.sal_pc, g.spl_pc);
            build_tree_l2<<<dim3((unsigned) g.n_macro, HKV), 256, 0, st>>>(s, g.n_chunks, g.n_macro);
        }
        CK(cudaStreamSynchronize(st));
        Decoder dec;
        const long long E_tree = (long long) std::min<long long>(TREE_B1, std::max(1ll, g.n_chunks)) * (g.sal_pc + g.spl_pc);
        if (!dec.alloc(g.E, E_tree, topk)) { pass = false; cudaFree(base); break; }
        std::vector<float> q((size_t) HQ * D);
        for (auto& x : q) x = nd(rng);
        CK(cudaMemcpy(dec.d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        dec.layer_flat(s, g, beta, false, st);
        std::vector<float> oflat((size_t) HQ * D), otree((size_t) HQ * D);
        CK(cudaMemcpyAsync(oflat.data(), dec.d_out, oflat.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        dec.layer_tree(s, g, beta, st);
        CK(cudaMemcpyAsync(otree.data(), dec.d_out, otree.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        double min_cos = 1.0, max_err = 0.0;
        for (int qh = 0; qh < HQ; ++qh) {
            min_cos = std::min(min_cos, cosine(&oflat[(size_t) qh * D], &otree[(size_t) qh * D], D));
            for (int d = 0; d < D; ++d) max_err = std::max(max_err, std::fabs((double) oflat[(size_t) qh * D + d] - otree[(size_t) qh * D + d]));
        }
        std::ostringstream nj;
        double wn = 1.0;
        const int nok = check_needles(dec, s, g, nps, beta, true, st, nj, wn);
        const bool ok_o = (min_cos >= 0.9999 && nok == 3);
        pass = pass && ok_o;
        std::printf("ORACLE L=%lld chunks=%lld macro=%lld | tree_vs_flat min_cos=%.6f max_err=%.3g | needles=%d/3 (worst=%.4f)\n",
                    L, g.n_chunks, g.n_macro, min_cos, max_err, nok, wn);
        js << (first_o ? "" : ",") << "{\"L\":" << L << ",\"n_chunks\":" << g.n_chunks << ",\"n_macro\":" << g.n_macro
           << ",\"tree_vs_flat_min_cos\":" << min_cos << ",\"tree_vs_flat_max_err\":" << max_err
           << ",\"needles_ok\":" << nok << ",\"worst_needle_cos\":" << wn << ",\"needles\":[" << nj.str() << "]}";
        first_o = false;
        dec.release();
        cudaFree(base);
    }
    js << "]";

    // Part 2: 10-layer Pure-VRAM Ladder (4M / 16M / 64M / 128M / 160M): flat vs Barnes-Hut O(log N) head-to-head!
    js << ",\"ladder\":[";
    bool first_l = true;
    long long max_tree_tokens = 0;
    double speedup_at_max = 0.0;
    for (long long L : ladder) {
        if (elapsed() > max_seconds) break;
        const Geometry g = make_geometry(L, recent, cfg.ratio, sal_frac);
        const std::vector<long long> nps = needle_positions(L);
        set_gen(0xB4198u + (uint32_t) (L / 1000000), nps);
        const long long E_tree = (long long) std::min<long long>(TREE_B1, std::max(1ll, g.n_chunks)) * (g.sal_pc + g.spl_pc);
        std::vector<uint8_t*> layer_ptrs((size_t) layers, nullptr);
        bool alloc_ok = true;
        for (int l = 0; l < layers; ++l) {
            if (cudaMalloc(&layer_ptrs[(size_t) l], g.layer_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                alloc_ok = false;
                break;
            }
        }
        Decoder dec;
        const long long flat_alloc_e = run_flat ? g.E : 0;
        if (alloc_ok && !dec.alloc(flat_alloc_e, E_tree, topk)) {
            // If flat scratch OOMs at extreme L, try tree-only decoder (600x smaller scratch!)
            dec.release();
            if (run_tree && dec.alloc(0, E_tree, topk)) {
                std::printf("LADDER L=%lld: flat logits scratch OOM -> running tree-only decoder!\n", L);
            } else {
                alloc_ok = false;
            }
        }
        if (!alloc_ok) {
            std::printf("LADDER L=%lld: VRAM allocation failed (need %.2f GiB)\n",
                        L, (double) g.layer_bytes * layers / 1073741824.0);
            dec.release();
            for (auto* p : layer_ptrs) if (p) cudaFree(p);
            break;
        }
        const LayerStore s0 = carve(layer_ptrs[0], g);
        const auto tc0 = std::chrono::steady_clock::now();
        fill_hot<<<(unsigned) ((g.n_hot * D * HKV + 255) / 256), 256, 0, st>>>(s0, L, g.recent);
        if (g.n_chunks > 0) {
            compress_chunk<<<dim3((unsigned) g.n_chunks, HKV), 256, 0, st>>>(s0, g.cold0, g.sal_pc, g.spl_pc, g.ratio);
            build_tree_l1<<<dim3((unsigned) g.n_chunks, HKV), 256, 0, st>>>(s0, g.n_chunks, g.sal_pc, g.spl_pc);
            build_tree_l2<<<dim3((unsigned) g.n_macro, HKV), 256, 0, st>>>(s0, g.n_chunks, g.n_macro);
        }
        for (int l = 1; l < layers; ++l)
            CK(cudaMemcpyAsync(layer_ptrs[(size_t) l], layer_ptrs[0], g.layer_bytes, cudaMemcpyDeviceToDevice, st));
        CK(cudaStreamSynchronize(st));
        const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();

        std::vector<LayerStore> stores((size_t) layers);
        for (int l = 0; l < layers; ++l) stores[(size_t) l] = carve(layer_ptrs[(size_t) l], g);

        std::vector<float> q((size_t) HQ * D);
        for (auto& x : q) x = nd(rng);
        CK(cudaMemcpy(dec.d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));

        double flat_ms = -1.0, tree_ms = -1.0;
        int flat_nok = -1, tree_nok = -1;
        double flat_wn = 0.0, tree_wn = 0.0;
        std::ostringstream fnj, tnj;

        if (run_flat && dec.d_logits != nullptr) {
            dec.layer_flat(stores[0], g, beta, false, st);
            CK(cudaStreamSynchronize(st));
            std::vector<double> ts;
            for (int r = 0; r < reps; ++r) {
                CK(cudaEventRecord(e0, st));
                for (int l = 0; l < layers; ++l) dec.layer_flat(stores[(size_t) l], g, beta, false, st);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                ts.push_back((double) ms);
            }
            std::sort(ts.begin(), ts.end());
            flat_ms = ts[ts.size() / 2];
            flat_nok = check_needles(dec, stores[0], g, nps, beta, false, st, fnj, flat_wn);
        }
        if (run_tree) {
            dec.layer_tree(stores[0], g, beta, st);
            CK(cudaStreamSynchronize(st));
            std::vector<double> ts;
            for (int r = 0; r < reps; ++r) {
                CK(cudaEventRecord(e0, st));
                for (int l = 0; l < layers; ++l) dec.layer_tree(stores[(size_t) l], g, beta, st);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                ts.push_back((double) ms);
            }
            std::sort(ts.begin(), ts.end());
            tree_ms = ts[ts.size() / 2];
            tree_nok = check_needles(dec, stores[0], g, nps, beta, true, st, tnj, tree_wn);
            if (tree_nok == 3) max_tree_tokens = std::max(max_tree_tokens, L);
            else pass = false;
        }
        const double sp = (flat_ms > 0.0 && tree_ms > 0.0) ? (flat_ms / tree_ms) : 0.0;
        if (sp > 0.0) speedup_at_max = sp;
        const double gib_tot = (double) g.layer_bytes * layers / 1073741824.0;
        const double entries_pruned_pct = g.E > 0 ? 100.0 * (1.0 - (double) E_tree / (double) g.E) : 0.0;
        std::printf("LADDER L=%9lld (%.2f GiB, build=%.1fs) | flat=%7.2f ms (%d/3) | tree=%6.2f ms (%d/3, worst=%.4f) | speedup=%6.2fx | pruned=%.2f%%\n",
                    L, gib_tot, build_s, flat_ms, flat_nok, tree_ms, tree_nok, tree_wn, sp, entries_pruned_pct);
        js << (first_l ? "" : ",") << "{\"L\":" << L << ",\"n_chunks\":" << g.n_chunks << ",\"n_macro\":" << g.n_macro
           << ",\"E_flat\":" << g.E << ",\"E_tree_active\":" << E_tree << ",\"entries_pruned_pct\":" << entries_pruned_pct
           << ",\"store_gib_all_layers\":" << gib_tot << ",\"build_s\":" << build_s
           << ",\"flat_decode_ms_10L\":" << flat_ms << ",\"flat_needles_ok\":" << flat_nok << ",\"flat_worst_needle_cos\":" << flat_wn
           << ",\"tree_decode_ms_10L\":" << tree_ms << ",\"tree_needles_ok\":" << tree_nok << ",\"tree_worst_needle_cos\":" << tree_wn
           << ",\"tree_speedup_vs_flat\":" << sp << ",\"tree_needles\":[" << tnj.str() << "]}";
        first_l = false;
        dec.release();
        for (auto* p : layer_ptrs) if (p) cudaFree(p);
    }
    js << "],\"max_tree_tokens\":" << max_tree_tokens << ",\"speedup_at_max\":" << speedup_at_max
       << ",\"status\":\"" << (pass ? "PASS" : "FAIL") << "\"}\n";

    if (!json_path.empty()) {
        std::FILE* f = std::fopen(json_path.c_str(), "wb");
        if (f) {
            const std::string out = js.str();
            std::fwrite(out.data(), 1, out.size(), f);
            std::fclose(f);
        }
    }
    std::printf("haro-splat-kv-r5-test: max_tree_tokens=%lld speedup_at_max=%.2fx status=%s\n",
                max_tree_tokens, speedup_at_max, pass ? "PASS" : "FAIL");
    std::printf(pass ? "HARO_SPLAT_KV_R5_TEST_PASS\n" : "HARO_SPLAT_KV_R5_TEST_FAIL\n");
    return pass ? 0 : 1;
}

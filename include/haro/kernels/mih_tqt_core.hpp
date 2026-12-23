// include/haro/kernels/mih_tqt_core.hpp - Portable __host__ __device__ arithmetic core for MIH1:
//   - TQT-c2 (kv=4/5/6/8, block_size=128, 0x7BFF finite scale clamp, Hadamard-128 rotation)
//   - fgemv2 staged Tensor-Core memory layout (sm_80 / sm_86 / sm_89 / sm_90 / sm_120 clean)
//   - Exact C2 Viterbi encoder primitives (bit-identical to reference gv/tqt_sub4_enc_core.hpp)
//   - Exact C57 Gaussian Lloyd-Max residual unpack helpers (RES1 / RES2-LM / RES3-LM)
//
// Zero Windows-only idioms, zero __constant__ tables, zero lookup tables in TQT decode.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define MIH_HD __host__ __device__ __forceinline__
#else
#define MIH_HD inline
#endif

namespace haro::kernels::mih {

inline constexpr int kBlk = 128;
inline constexpr int kResGroup = 64;
inline constexpr int kStates = 1024;
inline constexpr int kSteps = 64;
inline constexpr int kEncThreads = 1024;
inline constexpr int kPadN = kStates + kStates / 32;

inline constexpr float kInvSqrt128 = 0.08838834764831845f;
inline constexpr uint32_t kHMask = 0x8FFF8FFFu;
inline constexpr uint32_t kHXor = 0x3B603B60u;

inline constexpr int kTileRows = 16;  // mma.m16n8k16 M-tile = rows per CTA
inline constexpr int kGroup = 4;      // 128-blocks staged per group = warps per CTA

template <int KV>
struct Rate {
    static_assert(KV >= 4 && KV <= 8, "KV new bits per 2-weight step");
    static constexpr int L = 10 + KV;
    static constexpr uint32_t words_per_block = 2u * KV;
    static constexpr uint32_t bytes_per_block = 8u * KV;
    static constexpr uint32_t hmul = 0x9E3779B1u << (32 - L);
    static constexpr uint32_t hadd = 0x7F4A7C15u << (32 - L);
};

// ------------------------------------------------------------------------------------------ primitives
MIH_HD float fadd(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
MIH_HD float fsub(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
MIH_HD float fmul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
MIH_HD float ffma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
MIH_HD double d_add(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
MIH_HD double d_sub(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
MIH_HD double d_mul(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
MIH_HD double d_div(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
MIH_HD double d_sqrt(double a) {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}
MIH_HD float d2f(double a) {
#if defined(__CUDA_ARCH__)
    return __double2float_rn(a);
#else
    return static_cast<float>(a);
#endif
}
MIH_HD uint64_t d2u(double d) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(__double_as_longlong(d));
#else
    uint64_t u;
    std::memcpy(&u, &d, 8);
    return u;
#endif
}
MIH_HD double u2d(uint64_t u) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double(static_cast<long long>(u));
#else
    double d;
    std::memcpy(&d, &u, 8);
    return d;
#endif
}
MIH_HD float finf() {
#if defined(__CUDA_ARCH__)
    return __int_as_float(0x7F800000);
#else
    return INFINITY;
#endif
}
MIH_HD float fmin_scan(float best, float cost) {
#if defined(__CUDA_ARCH__)
    return fminf(best, cost);
#else
    return (cost < best) ? cost : best;
#endif
}
MIH_HD uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh);
#else
    return static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo)) >> (sh & 31u));
#endif
}
MIH_HD uint32_t rotl16(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(x, x, 16);
#else
    return (x << 16) | (x >> 16);
#endif
}

MIH_HD double h2d(uint16_t h) {
    const uint64_t sign = static_cast<uint64_t>(h >> 15) << 63;
    const int e = (h >> 10) & 0x1F;
    const int m = h & 0x3FF;
    if (e == 31) return u2d(sign | 0x7FF0000000000000ull | (m ? 0x0008000000000000ull : 0ull));
    if (e == 0) {
        const double v = static_cast<double>(m) * 5.9604644775390625e-08;
        return (h >> 15) ? -v : v;
    }
    return u2d(sign | (static_cast<uint64_t>(e - 15 + 1023) << 52) | (static_cast<uint64_t>(m) << 42));
}

MIH_HD uint16_t d2h_rne(double x) {
    const uint64_t u = d2u(x);
    const uint16_t sign = static_cast<uint16_t>((u >> 48) & 0x8000u);
    const int e = static_cast<int>((u >> 52) & 0x7FF);
    const uint64_t m = u & ((1ull << 52) - 1ull);
    if (e == 0x7FF) return static_cast<uint16_t>(sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e == 0) return sign;
    const int exp = e - 1023;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp >= -14) {
        uint64_t h = (static_cast<uint64_t>(exp + 15) << 10) | (m >> 42);
        const uint64_t rem = m & ((1ull << 42) - 1ull);
        const uint64_t half = 1ull << 41;
        if (rem > half || (rem == half && (h & 1ull))) ++h;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(h));
    }
    const int sh = 52 - (exp + 24);
    if (sh > 63) return sign;
    const uint64_t full = (1ull << 52) | m;
    uint64_t q = full >> sh;
    const uint64_t rem = full & ((1ull << sh) - 1ull);
    const uint64_t half = 1ull << (sh - 1);
    if (rem > half || (rem == half && (q & 1ull))) ++q;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(q));
}

MIH_HD uint16_t f2h_rne(float f) {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(f));
#else
    return d2h_rne(static_cast<double>(f));
#endif
}

MIH_HD uint16_t clamp_scale_f16(uint16_t h) {
    if ((h & 0x7FFFu) > 0x7BFFu) {
        const bool is_nan = ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u);
        return is_nan ? uint16_t(0u) : static_cast<uint16_t>((h & 0x8000u) | 0x7BFFu);
    }
    return h;
}

#if !defined(__CUDA_ARCH__)
inline float f16_to_f32_host(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(1024 + m), e - 25);
    return (h & 0x8000u) ? -v : v;
}
inline uint16_t f16_add_host(uint16_t a, uint16_t b) {
    const double s = static_cast<double>(f16_to_f32_host(a)) + static_cast<double>(f16_to_f32_host(b));
    if (s == 0.0) return static_cast<uint16_t>((a & b & 0x8000u) ? 0x8000u : 0u);
    return d2h_rne(s);
}
#endif

MIH_HD uint32_t hadd2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
#else
    return static_cast<uint32_t>(f16_add_host(static_cast<uint16_t>(a & 0xFFFFu), static_cast<uint16_t>(b & 0xFFFFu))) |
           (static_cast<uint32_t>(f16_add_host(static_cast<uint16_t>(a >> 16), static_cast<uint16_t>(b >> 16))) << 16);
#endif
}

MIH_HD float h2f(uint32_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h & 0xFFFFu)));
#else
    return f16_to_f32_host(static_cast<uint16_t>(h & 0xFFFFu));
#endif
}

MIH_HD uint32_t s1_word(int q) {
    return q == 0 ? 0xE46A0359u : (q == 1 ? 0x42F85949u : (q == 2 ? 0xA4C63BBBu : 0x49F250A9u));
}
MIH_HD bool sign_neg(int i) { return ((s1_word(i >> 5) >> (i & 31)) & 1u) != 0u; }

// ------------------------------------------------------------------------------------------ C2 code hash
MIH_HD uint32_t c2_pair_x(uint32_t x) {
    const uint32_t y = rotl16(x);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    return hadd2((z & kHMask) ^ kHXor, (z2 & kHMask) ^ kHXor);
}

template <int KV>
MIH_HD uint32_t c2_pair_r(uint32_t v, uint32_t hm, uint32_t hx) {
#if defined(__CUDA_ARCH__)
    const uint32_t x = v * Rate<KV>::hmul + Rate<KV>::hadd;
    const uint32_t y = __funnelshift_l(x, x, 16);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    uint32_t h1, h2, r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(h1) : "r"(z), "r"(hm), "r"(hx));
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(h2) : "r"(z2), "r"(hm), "r"(hx));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h1), "r"(h2));
    return r;
#else
    (void) hm;
    (void) hx;
    return c2_pair_x(v * Rate<KV>::hmul + Rate<KV>::hadd);
#endif
}

template <int KV>
MIH_HD void window_values_c2(uint32_t v, float& a, float& b) {
    const uint32_t p = c2_pair_x(v * Rate<KV>::hmul + Rate<KV>::hadd);
    a = h2f(p);
    b = h2f(p >> 16);
}

// ------------------------------------------------------------------------------------------ Decode lane schedule
template <int KV>
MIH_HD uint32_t lane_bits(const uint32_t* W, int lane) {
    const uint32_t b0 = 2u * static_cast<uint32_t>(lane) * KV;
    const uint32_t q = b0 >> 5;
    const uint32_t q1 = (q + 1u == Rate<KV>::words_per_block) ? 0u : q + 1u;
    return funnel_r(W[q], W[q1], b0 & 31u);
}

template <int KV>
MIH_HD void lane_values_c2(uint32_t E, float s, float (&v)[4]) {
    float a, b, c, d;
    window_values_c2<KV>(E, a, b);
    window_values_c2<KV>(E >> KV, c, d);
    v[0] = fmul(a, s);
    v[1] = fmul(b, s);
    v[2] = fmul(c, s);
    v[3] = fmul(d, s);
}

MIH_HD void inlane(float (&v)[4]) {
    const float a0 = fadd(v[0], v[1]), a1 = fsub(v[0], v[1]);
    const float a2 = fadd(v[2], v[3]), a3 = fsub(v[2], v[3]);
    v[0] = fadd(a0, a2);
    v[2] = fsub(a0, a2);
    v[1] = fadd(a1, a3);
    v[3] = fsub(a1, a3);
}
MIH_HD float stage_sign(int lane, int m) { return ((lane >> m) & 1) ? -1.0f : 1.0f; }
MIH_HD float xstage(float own, float partner, float sgn) { return ffma(own, sgn, partner); }
MIH_HD void finish_consts(int lane, float (&cs)[4]) {
    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (4u * static_cast<uint32_t>(lane)) & 31u;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) cs[j] = ((sw >> (sb + static_cast<uint32_t>(j))) & 1u) ? -kInvSqrt128 : kInvSqrt128;
}

// ------------------------------------------------------------------------------------------ fgemv2 TC layout
template <int KV>
struct Stage {
    static constexpr int SEG = kGroup * 2 * KV;
    static constexpr int PAD = KV == 4 ? 3 : (KV == 8 ? 1 : 4);
    static constexpr int P = SEG + PAD;
    static constexpr int WORDS = kTileRows * P;
    static constexpr int U4 = kTileRows * SEG / 4;
    static constexpr int PF = (U4 + 127) / 128;
    static constexpr bool VEC_STS = (P % 4) == 0;
};

template <int KV>
struct TcLane {
    static constexpr int NW = ((15 * KV) >> 5) + 2;
    static constexpr int NRAW = NW + ((KV & 1) ? 1 : 0);
    MIH_HD static int base(int t) { return (16 * KV * t) >> 5; }
    MIH_HD static uint32_t off0(int t) { return static_cast<uint32_t>(16 * KV * t) & 31u; }
    MIH_HD static int raw_index(int t, int i) { return (base(t) + i) % (2 * KV); }
};

template <int KV>
MIH_HD void tc_align(const uint32_t (&raw)[TcLane<KV>::NRAW], uint32_t off0, uint32_t (&w)[TcLane<KV>::NW]) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < TcLane<KV>::NW; ++i) {
        if constexpr (KV & 1) w[i] = funnel_r(raw[i], raw[i + 1], off0);
        else w[i] = raw[i];
    }
}

template <int KV>
MIH_HD uint32_t tc_window(const uint32_t (&w)[TcLane<KV>::NW], int m) {
    const int b = KV * m;
    return funnel_r(w[b >> 5], w[(b >> 5) + 1], static_cast<uint32_t>(b & 31));
}

MIH_HD size_t xbf_index(int cb, int n, int i) {
    const int t = i >> 5, k = (i >> 3) & 3, j = (i >> 1) & 3, h = i & 1, lane = n * 4 + t;
    return ((((static_cast<size_t>(cb) * 4 + k) * 32 + lane) * 4 + j) * 2 + h);
}

MIH_HD int block_exp(double maxabs) {
    if (!(maxabs > 0.0)) return 0;
    int e = static_cast<int>((d2u(maxabs) >> 52) & 0x7FF) - 1023;
    return e < -100 ? -100 : (e > 100 ? 100 : e);
}
MIH_HD double pow2d(int k) { return u2d(static_cast<uint64_t>(k + 1023) << 52); }
MIH_HD float pow2f(int k) {
#if defined(__CUDA_ARCH__)
    return __int_as_float((k + 127) << 23);
#else
    const uint32_t u = static_cast<uint32_t>(k + 127) << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}
MIH_HD void split_hilo(double xr, double sigma, uint16_t& hi, uint16_t& lo) {
    const double y = d_mul(xr, sigma);
    hi = d2h_rne(y);
    lo = d2h_rne(d_sub(y, h2d(hi)));
}
MIH_HD float silu_mul(float g, float u) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
#else
    return (g / (1.0f + std::exp(-g))) * u;
#endif
}

// ------------------------------------------------------------------------------------------ C2 Viterbi encoder core
MIH_HD int pad(int s) { return s + (s >> 5); }

template <int KV>
struct EncMap {
    static constexpr int NU = 1 << KV, HSH = 10 - KV, LOWM = (1 << (10 - KV)) - 1;
    MIH_HD static int g_of(int tid) { return tid >> KV; }
    MIH_HD static int h_of(int tid) { return tid & (NU - 1); }
    MIH_HD static int state_of(int tid) { return (h_of(tid) << HSH) | g_of(tid); }
    MIH_HD static int tid_of(int s) { return ((s & LOWM) << KV) | (s >> HSH); }
    MIH_HD static int prev_base(int tid) { return g_of(tid) << KV; }
};

MIH_HD uint16_t scale_candidate(double base, int ci) {
    const double mult = ci == 0 ? 1.0 : (ci == 1 ? 0.9 : (ci == 2 ? 1.1 : (ci == 3 ? 0.8 : 1.2)));
    const double v = d_mul(base, mult);
    const uint16_t h = d2h_rne(v > 0.0 ? v : 1.0);
    return (h & 0x7FFFu) > 0x7BFFu ? uint16_t(0x7BFFu) : h;
}

template <int KV>
MIH_HD uint32_t x0_of_state(int ns) {
    return (static_cast<uint32_t>(ns) << KV) * Rate<KV>::hmul + Rate<KV>::hadd;
}

template <int N>
struct Arr { static constexpr int n = N > 0 ? N : 1; };

template <int KV, int NF, int NH>
struct WinCache {
    float c0[Arr<NF>::n], c1[Arr<NF>::n];
    uint32_t ch[Arr<NH>::n];
    uint32_t x0;
    MIH_HD void init(int ns) {
        x0 = x0_of_state<KV>(ns);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int u = 0; u < NF; ++u) {
            const uint32_t p = c2_pair_x(x0 + static_cast<uint32_t>(u) * Rate<KV>::hmul);
            c0[u] = h2f(p);
            c1[u] = h2f(p >> 16);
        }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int k = 0; k < NH; ++k) ch[k] = c2_pair_x(x0 + static_cast<uint32_t>(NF + k) * Rate<KV>::hmul);
    }
    MIH_HD void fence(uint32_t z) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int k = 0; k < NH; ++k) ch[k] ^= z;
        x0 ^= z;
    }
};

MIH_HD constexpr int arch_class(int cuda_arch) {
    return (cuda_arch == 860 || cuda_arch == 870 || cuda_arch == 890) ? 0
           : ((cuda_arch == 750 || cuda_arch == 800) ? 1 : 2);
}
MIH_HD constexpr int cfg_nf(int kv, int variant, int) { return variant ? 0 : (kv == 4 ? 16 : (kv == 5 ? 4 : 0)); }
MIH_HD constexpr int cfg_nh(int kv, int variant, int ac) {
    return variant ? 0 : (kv == 4 ? 0 : (kv == 5 ? (ac == 2 ? 16 : 24) : (ac == 0 ? 48 : (ac == 1 ? 40 : 20))));
}

template <int KV, int NF, int NH, bool BP>
MIH_HD void acs(const float* old, const WinCache<KV, NF, NH>& wc, float t0, float t1, float& best_out, int& arg_out) {
    constexpr int NU = 1 << KV;
    float best = finf();
    int arg = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int u = 0; u < NU; ++u) {
        float v0, v1;
        if (u < NF) {
            v0 = wc.c0[u < NF ? u : 0];
            v1 = wc.c1[u < NF ? u : 0];
        } else if (u < NF + NH) {
            const uint32_t p = wc.ch[(u >= NF && u < NF + NH) ? u - NF : 0];
            v0 = h2f(p);
            v1 = h2f(p >> 16);
        } else {
            const uint32_t p = c2_pair_x(wc.x0 + static_cast<uint32_t>(u) * Rate<KV>::hmul);
            v0 = h2f(p);
            v1 = h2f(p >> 16);
        }
        const float d0 = fsub(v0, t0), d1 = fsub(v1, t1);
        const float cost = fadd(fadd(old[u + (u >> 5)], fmul(d0, d0)), fmul(d1, d1));
        if constexpr (BP) {
            if (cost < best) { best = cost; arg = u; }
        } else {
            best = fmin_scan(best, cost);
        }
    }
    best_out = best;
    arg_out = arg;
}

MIH_HD bool amin_better(float v2, int i2, float v, int i) { return v2 < v || (v2 == v && i2 < i); }

template <int KV>
MIH_HD void traceback(const uint32_t* bp, int start, uint32_t* Bw) {
    int s = start;
    for (int p = kSteps - 1; p >= 0; --p) {
        const int t = EncMap<KV>::tid_of(s), warp = t >> 5, lane = t & 31;
        int u = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int j = 0; j < KV; ++j) u |= static_cast<int>((bp[(p * KV + j) * 32 + warp] >> lane) & 1u) << j;
        const int o = KV * p, q = o >> 5, sh = o & 31;
        Bw[q] |= static_cast<uint32_t>(u) << sh;
        if (sh + KV > 32) Bw[q + 1] |= static_cast<uint32_t>(u) >> (32 - sh);
        s = u | ((s & EncMap<KV>::LOWM) << KV);
    }
}

template <int KV>
inline double code_rms_c2() {
    constexpr uint32_t n = 1u << Rate<KV>::L;
    double ss = 0.0;
    for (uint32_t w = 0; w < n; ++w) {
        float a, b;
        window_values_c2<KV>(w, a, b);
        ss += static_cast<double>(a) * a + static_cast<double>(b) * b;
    }
    return std::sqrt(ss / (2.0 * n));
}

}  // namespace haro::kernels::mih

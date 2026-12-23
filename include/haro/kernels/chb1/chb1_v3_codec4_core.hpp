// chb1_v3_codec4_core.hpp - CHB1 v3 Codec 4 decode arithmetic, ONE source for the CUDA kernel and the CPU
// emulation (CHB1_HD = __host__ __device__ under nvcc).  The kernel calls these per lane; the CPU emulator
// (chb1_v3_pack.hpp tqt4_unpack_role_cpu) runs the same calls in the kernel's lane schedule, and the CPU tests prove
// the emulator bit-identical to the independent reference (vendor/r2/tqt_ref.hpp decode_block + the real v2 CPU
// epilogues).  Device / host differences are confined to the primitives at the top of this file:
//   fadd/fsub/fmul   device __f*_rn            host IEEE binary32 (SSE2, compiled with -ffp-contract=off)
//   hadd2            device add.rn.f16x2       host exact binary64 sum + one RNE rounding to FP16 (= IEEE add)
//   h2f              device cvt.f32.f16        host real v2 f16_to_f32 (exact)
//   funnel / rotl    device shf (funnelshift)  host shifts
// TensorLean: no __constant__ (S1 words are immediates via a selp chain), no tables, no memcpy, no loops with
// data-dependent trip counts in this file.
#pragma once

#include "chb1_v3_codec4_abi.hpp"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#else
#include <cmath>
#endif

namespace haro::channel_b_v3 {

inline constexpr float kTqt4InvSqrt128 = 0.08838834764831845f;  // tqLLM trellis_common.cuh literal

// ------------------------------------------------------------------------------------------ primitives
CHB1_HD inline float tqt4_fadd(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
CHB1_HD inline float tqt4_fsub(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
CHB1_HD inline float tqt4_fmul(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

/// Low 32 bits of (hi:lo) >> sh, sh in [0, 31].
CHB1_HD inline uint32_t tqt4_funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) noexcept {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh);
#else
    return (uint32_t) (((((uint64_t) hi) << 32) | (uint64_t) lo) >> (sh & 31u));
#endif
}

CHB1_HD inline uint32_t tqt4_rotl16(uint32_t x) noexcept {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(x, x, 16);
#else
    return (x << 16) | (x >> 16);
#endif
}

#if !defined(__CUDA_ARCH__)
/// Host: IEEE binary16 a + b, round to nearest even (finite inputs; the c2 hash only produces normal values in
/// [2^-3, 2^1)).  The exact sum of two FP16 values fits binary64; one rounding to FP16 follows.
inline uint16_t tqt4_f16_add_host(uint16_t a, uint16_t b) noexcept {
    const double s = (double) v2::f16_to_f32(a) + (double) v2::f16_to_f32(b);  // exact
    if (s == 0.0) return (uint16_t) ((a & b & 0x8000u) ? 0x8000u : 0u);       // x + (-x) = +0; -0 + -0 = -0
    const uint16_t sign = std::signbit(s) ? 0x8000u : 0u;
    const double m = std::fabs(s);
    if (m >= 65520.0) return (uint16_t) (sign | 0x7C00u);
    int e2 = 0;
    (void) std::frexp(m, &e2);  // m = f * 2^e2, f in [0.5, 1)
    int e = e2 - 1;
    if (e < -14) return (uint16_t) (sign | (uint16_t) std::nearbyint(std::ldexp(m, 24)));  // subnormal quantum
    double q = std::nearbyint(std::ldexp(m, 10 - e));  // [1024, 2048], ties to even (default rounding mode)
    if (q == 2048.0) { q = 1024.0; ++e; }
    if (e > 15) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | (uint16_t) ((e + 15) << 10) | (uint16_t) (q - 1024.0));
}
#endif

/// Two FP16 lanes added with round-to-nearest-even (PTX add.rn.f16x2, no ftz).
CHB1_HD inline uint32_t tqt4_hadd2(uint32_t a, uint32_t b) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
#else
    return (uint32_t) tqt4_f16_add_host((uint16_t) (a & 0xFFFFu), (uint16_t) (b & 0xFFFFu)) |
           ((uint32_t) tqt4_f16_add_host((uint16_t) (a >> 16), (uint16_t) (b >> 16)) << 16);
#endif
}

/// FP16 bits -> FP32 (exact).
CHB1_HD inline float tqt4_h2f(uint32_t h) noexcept {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half((unsigned short) (h & 0xFFFFu)));
#else
    return v2::f16_to_f32((uint16_t) (h & 0xFFFFu));
#endif
}

// ------------------------------------------------------------------------------------------ the code
/// Pair decode of the 18-bit window in bits 0-17 of v (higher bits drop out of the multiply:
/// 0xDE6C4000 = 0x9E3779B1 << 14, 0x9F054000 = 0x7F4A7C15 << 14, mod 2^32).  Returns FP16x2 (low = even weight).
CHB1_HD inline uint32_t tqt4_pair(uint32_t v) noexcept {
    const uint32_t x = v * 0xDE6C4000u + 0x9F054000u;
    const uint32_t y = tqt4_rotl16(x);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t h1 = (z & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t h2 = (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return tqt4_hadd2(h1, h2);
}

/// TQ4 basis sign word q (elements 32 q .. 32 q + 31): immediates, never a constant-bank load.
CHB1_HD inline uint32_t tqt4_s1_word(int q) noexcept {
    return q == 0 ? 0xE46A0359u : (q == 1 ? 0x42F85949u : (q == 2 ? 0xA4C63BBBu : 0x49F250A9u));
}

/// Lane l of a block: E = stream bytes 2l .. 2l+3 (little-endian; byte index mod 64) from the block's 16 words.
CHB1_HD inline uint32_t tqt4_lane_bytes(uint32_t w_k, uint32_t w_k1, int lane) noexcept {
    return tqt4_funnel_r(w_k, w_k1, (uint32_t) (lane & 1) * 16u);
}

/// Pairs 2l and 2l+1 of the block, scaled (exact: FP16 x FP16 fits FP32): rotated-basis weights 4l .. 4l+3.
CHB1_HD inline void tqt4_lane_pairs(uint32_t E, uint32_t scale_h, float (&v)[4]) noexcept {
    const uint32_t p0 = tqt4_pair(E);
    const uint32_t p1 = tqt4_pair(E >> 8);
    const float s = tqt4_h2f(scale_h);
    v[0] = tqt4_fmul(tqt4_h2f(p0), s);
    v[1] = tqt4_fmul(tqt4_h2f(p0 >> 16), s);
    v[2] = tqt4_fmul(tqt4_h2f(p1), s);
    v[3] = tqt4_fmul(tqt4_h2f(p1 >> 16), s);
}

/// Inverse rotation, stage 1: Hadamard bits 0-1 inside the lane.
CHB1_HD inline void tqt4_inlane(float (&v)[4]) noexcept {
    const float a0 = tqt4_fadd(v[0], v[1]), a1 = tqt4_fsub(v[0], v[1]);
    const float a2 = tqt4_fadd(v[2], v[3]), a3 = tqt4_fsub(v[2], v[3]);
    v[0] = tqt4_fadd(a0, a2);
    v[2] = tqt4_fsub(a0, a2);
    v[1] = tqt4_fadd(a1, a3);
    v[3] = tqt4_fsub(a1, a3);
}

/// Per-lane sign of butterfly stage m (bit m of the lane): -1 for the upper half, +1 for the lower half.
CHB1_HD inline float tqt4_stage_sign(int lane, int m) noexcept { return ((lane >> m) & 1) ? -1.0f : 1.0f; }

/// Inverse rotation, stages 2-6: lower lane own + partner, upper lane partner - own, as ONE rounding of
/// own * sgn + partner (the product is exact), i.e. bit-identical to fadd(own, partner) / fsub(partner, own)
/// (IEEE: x - y == x + (-y); addition commutes).  Branch-free: one FFMA per element and stage.
CHB1_HD inline float tqt4_xstage(float own, float partner, float sgn) noexcept {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(own, sgn, partner);
#else
    return std::fma(own, sgn, partner);
#endif
}

/// Per-lane constants of the last stage: +-1/sqrt(128) carrying the TQ4 basis sign of element 4l + j
/// ((-c) * x == -(c * x) exactly under round-to-nearest-even).
CHB1_HD inline void tqt4_finish_consts(int lane, float (&cs)[4]) noexcept {
    const uint32_t sw = tqt4_s1_word(lane >> 3);
    const uint32_t sb = (uint32_t) (4 * lane) & 31u;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) cs[j] = ((sw >> (sb + (uint32_t) j)) & 1u) ? -kTqt4InvSqrt128 : kTqt4InvSqrt128;
}

/// Inverse rotation, last stage: * (+-1/sqrt(128)).
CHB1_HD inline void tqt4_finish(float (&v)[4], const float (&cs)[4]) noexcept {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) v[j] = tqt4_fmul(v[j], cs[j]);
}

// ------------------------------------------------------------------------------------------ FP16 epilogue
/// v2's semantics on top of an IEEE binary32 -> binary16 round-to-nearest-even result h_ieee of the same input:
/// NaN -> sign | 0x7E00, finite overflow (IEEE gives Inf) -> sign | 0x7BFF, everything else unchanged.
CHB1_HD inline uint16_t tqt4_f16_fixup(uint32_t u, uint32_t h_ieee) noexcept {
    const uint32_t a = u & 0x7FFFFFFFu, sign = (u >> 16) & 0x8000u;
    if (a > 0x7F800000u) return (uint16_t) (sign | 0x7E00u);
    if ((h_ieee & 0x7FFFu) == 0x7C00u && a != 0x7F800000u) return (uint16_t) (sign | 0x7BFFu);
    return (uint16_t) h_ieee;
}

/// CHB1 v2's f32_to_f16_rne.  Host: v2's own function.  Device: the hardware IEEE conversion (cvt.rn.f16.f32, ~1
/// instruction) + tqt4_f16_fixup instead of v2's ~50-instruction software rounding; test T2d proves the two equal on
/// all 2^32 inputs, with the host's IEEE conversion (F16C vcvtps2ph, round-to-nearest-even) standing in for cvt.
CHB1_HD inline uint16_t tqt4_f32_to_f16_v2(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return tqt4_f16_fixup(__float_as_uint(x), (uint32_t) __half_as_ushort(__float2half_rn(x)));
#else
    return v2::f32_to_f16_rne(x);
#endif
}

// ------------------------------------------------------------------------------------------ Q8_0 epilogue
/// (int) roundf(x) without roundf (CUDA lowers roundf to copysign.f32, which TensorLean's parser refuses).
/// Round half away from zero; equal to (int) roundf(x) for |x| < 2^31 (exhaustively tested for |x| < 256).
CHB1_HD inline int tqt4_round_half_away(float x) noexcept {
    const float ax = fabsf(x);
    const float t = truncf(ax);
    const int n = (int) t + (tqt4_fsub(ax, t) >= 0.5f ? 1 : 0);
    return x < 0.0f ? -n : n;
}

/// v2's Q8_0 scale: d = amax / 127 (FP32, RNE), 0 when amax == 0.
CHB1_HD inline float tqt4_q8_d(float amax) noexcept {
#if defined(__CUDA_ARCH__)
    return (amax > 0.0f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
#else
    return (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
#endif
}

/// v2's Q8_0 quant: clamp(round_half_away(x / d), -127, 127); 0 when d == 0.
CHB1_HD inline int8_t tqt4_q8_q(float x, float d) noexcept {
    if (d == 0.0f) return 0;
#if defined(__CUDA_ARCH__)
    int q = tqt4_round_half_away(__fdiv_rn(x, d));
#else
    int q = tqt4_round_half_away(x / d);
#endif
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return (int8_t) q;
}

}  // namespace haro::channel_b_v3

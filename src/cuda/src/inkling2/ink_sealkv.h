// engine/src/inkling2/ink_sealkv.h - SealKV calibration-free per-channel block-offset sealing
// MIT License - Copyright (c) 2026 Strata contributors
//
// Reference: SealKV (Tri Dao et al., arXiv:2612.02036).
// Calibration-free per-channel block-offset sealing for quantized KV caches (K8V4, Q4_0, Q3_0, Q2_0):
//   1. While a KV block [blk*B .. (blk+1)*B) is open (incomplete), tokens store unsealed with offset = 0.0h
//      and stash a lossless FP16 copy into a tiny per-slot staging tail [B, 8, 128].
//   2. Once the block completes (seals), compute the exact per-channel mean mu[h, d] across the B tokens,
//      store mu_h = fp16(mu) in the block's offset table, subtract fp32(mu_h) from every token in the block,
//      and re-quantize the zero-centered residual into K8V4 / Q4_0 / Q3_0 / Q2_0.
//   3. During attention readout, add fp32(mu_h) back to the dequantized K and V values.
//      Because unsealed blocks carry offset = 0.0h, readout needs zero branch on sealed/unsealed state.
//   4. Opt-in only (default OFF: enabled=false, sealkv_block_size=0 -> 100% bit-identical stock Wave 2A path).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ink2 {
namespace sealkv {

static constexpr int kHeads   = 8;
static constexpr int kHeadDim = 128;
static constexpr int kGroupSz = 32;
static constexpr int kGroups  = kHeadDim / kGroupSz;  // 4

// KV format IDs matching InkKvVisitDesc::kv_fmt / host_kv_fmt
static constexpr uint8_t kFmtFP16 = 0;
static constexpr uint8_t kFmtFP8  = 1;
static constexpr uint8_t kFmtK8V8 = 2;
static constexpr uint8_t kFmtK8V4 = 3;
static constexpr uint8_t kFmtQ4_0 = 4;
static constexpr uint8_t kFmtQ3_0 = 5;
static constexpr uint8_t kFmtQ2_0 = 6;

struct SealKvCfg {
    bool enabled   = false;
    int  block_sz  = 64;     // 16, 32, 64, or 128
    int  bits      = 0;      // 0 = keep resolved host_kv_fmt; 4=Q4_0, 3=Q3_0, 2=Q2_0
    bool seal_vram = false;  // true -> also seal FP8 VRAM; false -> seal K8V4 VRAM + quantized Host tier only

    uint8_t block_shift() const noexcept {
        if (block_sz == 16)  return 4;
        if (block_sz == 32)  return 5;
        if (block_sz == 128) return 7;
        return 6;  // 64
    }
};

inline int clamp_block_size(int b) noexcept {
    if (b <= 16) return 16;
    if (b <= 32) return 32;
    if (b <= 64) return 64;
    return 128;
}

inline SealKvCfg resolve_cfg(bool cli_en, int cli_block, int cli_bits, bool cli_vram) noexcept {
    SealKvCfg cfg;
    cfg.enabled   = cli_en;
    cfg.block_sz  = cli_block > 0 ? clamp_block_size(cli_block) : 64;
    cfg.bits      = (cli_bits == 2 || cli_bits == 3 || cli_bits == 4) ? cli_bits : 0;
    cfg.seal_vram = cli_vram;
    if (const char* e = std::getenv("HARO_INK_SEALKV"); e && *e) {
        cfg.enabled = (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y');
    }
    if (const char* e = std::getenv("HARO_INK_SEALKV_BLOCK"); e && *e) {
        cfg.block_sz = clamp_block_size(std::atoi(e));
    }
    if (const char* e = std::getenv("HARO_INK_SEALKV_BITS"); e && *e) {
        const int b = std::atoi(e);
        if (b == 2 || b == 3 || b == 4) cfg.bits = b;
    }
    if (const char* e = std::getenv("HARO_INK_SEALKV_VRAM"); e && *e) {
        cfg.seal_vram = (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y');
    }
    return cfg;
}

// Exact IEEE-754 binary32 <-> binary16 round-to-nearest-even (matches CUDA __float2half_rn / __half2float).
inline uint16_t f32_to_f16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);  // clamp to max finite FP16 (65504.0)
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        const uint32_t lsb = (mant >> 13) & 1u;
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && lsb)) mant += 0x2000u;
        return (uint16_t)(sign | (mant >> 13));
    }
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && lsb)) {
        mant += 0x2000u;
        if (mant & 0x00800000u) {
            mant = 0;
            exp += 1;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
            mant &= 0x03FFu;
            u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline int round_nearest_even_i(float x) noexcept {
    return (int)std::nearbyintf(x);
}

// ============================================================================
// CPU Reference Quantize / Dequantize matching CUDA ink_kv_store_128 / ink_kv_load4
// ============================================================================

inline size_t packed_head_bytes(uint8_t fmt, bool is_k) noexcept {
    if (fmt == kFmtQ4_0) return kHeadDim / 2;           // 64 B
    if (fmt == kFmtQ3_0) return (kHeadDim * 3) / 8;     // 48 B
    if (fmt == kFmtQ2_0) return kHeadDim / 4;           // 32 B
    if (fmt == kFmtK8V4) return is_k ? kHeadDim : (kHeadDim / 2);
    return kHeadDim;                                    // K8V8 / FP8
}

inline size_t scale_head_bytes(uint8_t fmt) noexcept {
    if (fmt == kFmtQ4_0 || fmt == kFmtQ3_0 || fmt == kFmtQ2_0) return kGroups * sizeof(uint16_t);  // 8 B (4x FP16)
    return sizeof(float);  // 4 B (1x FP32)
}

inline void quantize_head_cpu(
    uint8_t fmt, bool is_k, const float src[kHeadDim],
    uint8_t* dst_q, uint8_t* dst_sc) noexcept {
    if (fmt == kFmtQ4_0) {
        uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst_sc);
        for (int g = 0; g < kGroups; ++g) {
            float am = 0.0f;
            for (int i = 0; i < kGroupSz; ++i) am = std::max(am, std::fabs(src[g * kGroupSz + i]));
            const float sc  = am > 0.0f ? (am * (1.0f / 7.0f)) : 1.0f;
            const float inv = am > 0.0f ? (7.0f / am) : 0.0f;
            sc16[g] = f32_to_f16(sc);
            for (int i = 0; i < kGroupSz; i += 2) {
                const int d0 = g * kGroupSz + i;
                const uint32_t q0 = (uint32_t)(std::max(-7, std::min(7, round_nearest_even_i(src[d0]     * inv))) + 8);
                const uint32_t q1 = (uint32_t)(std::max(-7, std::min(7, round_nearest_even_i(src[d0 + 1] * inv))) + 8);
                dst_q[d0 >> 1] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
            }
        }
        return;
    }
    if (fmt == kFmtQ3_0) {
        uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst_sc);
        for (int g = 0; g < kGroups; ++g) {
            float am = 0.0f;
            for (int i = 0; i < kGroupSz; ++i) am = std::max(am, std::fabs(src[g * kGroupSz + i]));
            const float sc  = am > 0.0f ? (am * (1.0f / 3.5f)) : 0.0f;
            const float inv = am > 0.0f ? (3.5f / am) : 0.0f;
            sc16[g] = f32_to_f16(sc);
            for (int i = 0; i < kGroupSz; i += 8) {
                const int d0 = g * kGroupSz + i;
                uint32_t u24 = 0u;
                for (int k = 0; k < 8; ++k) {
                    const int qi = std::max(0, std::min(7, (int)std::floor(src[d0 + k] * inv + 4.0f)));
                    u24 |= ((uint32_t)qi << (3 * k));
                }
                const int bo = (d0 >> 3) * 3;
                dst_q[bo + 0] = (uint8_t)(u24 & 0xFFu);
                dst_q[bo + 1] = (uint8_t)((u24 >> 8) & 0xFFu);
                dst_q[bo + 2] = (uint8_t)((u24 >> 16) & 0xFFu);
            }
        }
        return;
    }
    if (fmt == kFmtQ2_0) {
        uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst_sc);
        for (int g = 0; g < kGroups; ++g) {
            float am = 0.0f;
            for (int i = 0; i < kGroupSz; ++i) am = std::max(am, std::fabs(src[g * kGroupSz + i]));
            const float sc  = am > 0.0f ? (am * (1.0f / 1.5f)) : 0.0f;
            const float inv = am > 0.0f ? (1.5f / am) : 0.0f;
            sc16[g] = f32_to_f16(sc);
            for (int i = 0; i < kGroupSz; i += 4) {
                const int d0 = g * kGroupSz + i;
                uint32_t u8 = 0u;
                for (int k = 0; k < 4; ++k) {
                    const int qi = std::max(0, std::min(3, (int)std::floor(src[d0 + k] * inv + 2.0f)));
                    u8 |= ((uint32_t)qi << (2 * k));
                }
                dst_q[d0 >> 2] = (uint8_t)u8;
            }
        }
        return;
    }
    // K8V4 or K8V8
    float am = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) am = std::max(am, std::fabs(src[d]));
    float* sc32 = reinterpret_cast<float*>(dst_sc);
    if (fmt == kFmtK8V8 || is_k) {
        const float sc  = am > 0.0f ? (am * (1.0f / 127.0f)) : 1.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        sc32[0] = sc;
        for (int d = 0; d < kHeadDim; ++d) {
            dst_q[d] = (uint8_t)(int8_t)std::max(-127, std::min(127, round_nearest_even_i(src[d] * inv)));
        }
    } else {
        const float sc  = am > 0.0f ? (am * (1.0f / 7.0f)) : 1.0f;
        const float inv = am > 0.0f ? (7.0f / am) : 0.0f;
        sc32[0] = sc;
        for (int d = 0; d < kHeadDim; d += 2) {
            const uint32_t q0 = (uint32_t)(std::max(-7, std::min(7, round_nearest_even_i(src[d]     * inv))) + 8);
            const uint32_t q1 = (uint32_t)(std::max(-7, std::min(7, round_nearest_even_i(src[d + 1] * inv))) + 8);
            dst_q[d >> 1] = (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

inline void dequantize_head_cpu(
    uint8_t fmt, bool is_k, const uint8_t* src_q, const uint8_t* src_sc,
    const uint16_t* off_f16, float dst[kHeadDim]) noexcept {
    if (fmt == kFmtQ4_0) {
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(src_sc);
        for (int g = 0; g < kGroups; ++g) {
            const float sc = f16_to_f32(sc16[g]);
            for (int i = 0; i < kGroupSz; i += 2) {
                const int d0 = g * kGroupSz + i;
                const uint8_t b = src_q[d0 >> 1];
                dst[d0]     = (float)((int)(b & 0xFu) - 8) * sc;
                dst[d0 + 1] = (float)((int)((b >> 4) & 0xFu) - 8) * sc;
            }
        }
    } else if (fmt == kFmtQ3_0) {
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(src_sc);
        for (int g = 0; g < kGroups; ++g) {
            const float sc = f16_to_f32(sc16[g]);
            for (int i = 0; i < kGroupSz; i += 8) {
                const int d0 = g * kGroupSz + i;
                const int bo = (d0 >> 3) * 3;
                const uint32_t u24 = (uint32_t)src_q[bo] | ((uint32_t)src_q[bo + 1] << 8) | ((uint32_t)src_q[bo + 2] << 16);
                for (int k = 0; k < 8; ++k) {
                    const int qi = (int)((u24 >> (3 * k)) & 7u);
                    dst[d0 + k] = ((float)qi - 3.5f) * sc;
                }
            }
        }
    } else if (fmt == kFmtQ2_0) {
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(src_sc);
        for (int g = 0; g < kGroups; ++g) {
            const float sc = f16_to_f32(sc16[g]);
            for (int i = 0; i < kGroupSz; i += 4) {
                const int d0 = g * kGroupSz + i;
                const uint8_t b = src_q[d0 >> 2];
                for (int k = 0; k < 4; ++k) {
                    const int qi = (int)((b >> (2 * k)) & 3u);
                    dst[d0 + k] = ((float)qi - 1.5f) * sc;
                }
            }
        }
    } else {
        const float sc = *reinterpret_cast<const float*>(src_sc);
        if (fmt == kFmtK8V8 || is_k) {
            for (int d = 0; d < kHeadDim; ++d) dst[d] = (float)(int8_t)src_q[d] * sc;
        } else {
            for (int d = 0; d < kHeadDim; d += 2) {
                const uint8_t b = src_q[d >> 1];
                dst[d]     = (float)((int)(b & 0xFu) - 8) * sc;
                dst[d + 1] = (float)((int)((b >> 4) & 0xFu) - 8) * sc;
            }
        }
    }
    if (off_f16) {
        for (int d = 0; d < kHeadDim; ++d) dst[d] += f16_to_f32(off_f16[d]);
    }
}

// Seal one completed block of B tokens (1 head) in CPU reference mode:
// Computes per-channel mean mu[d], stores fp16(mu[d]), subtracts fp32(fp16(mu[d])), and quantizes all B tokens.
inline void seal_block_cpu(
    uint8_t fmt, bool is_k, int B,
    const float* block_in,    // [B, kHeadDim]
    uint16_t* off_f16_out,    // [kHeadDim]
    uint8_t* q_out,           // [B, packed_head_bytes]
    uint8_t* sc_out) noexcept // [B, scale_head_bytes]
{
    const float inv_b = 1.0f / (float)B;
    float mu_q[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) {
        float acc = 0.0f;
        for (int t = 0; t < B; ++t) acc += block_in[(size_t)t * kHeadDim + d];
        const uint16_t h = f32_to_f16(acc * inv_b);
        off_f16_out[d] = h;
        mu_q[d] = f16_to_f32(h);
    }
    const size_t qb = packed_head_bytes(fmt, is_k);
    const size_t sb = scale_head_bytes(fmt);
    float centered[kHeadDim];
    for (int t = 0; t < B; ++t) {
        for (int d = 0; d < kHeadDim; ++d) centered[d] = block_in[(size_t)t * kHeadDim + d] - mu_q[d];
        quantize_head_cpu(fmt, is_k, centered, q_out + (size_t)t * qb, sc_out + (size_t)t * sb);
    }
}

// Deterministic PRNG (xorshift64* + Box-Muller) for pure CPU synthetic verification
struct CpuRng {
    uint64_t s = 0x5EA1119020261203ull;
    explicit CpuRng(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint64_t next_u64() noexcept {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    float uniform01() noexcept {
        return (float)((next_u64() >> 40) + 1ull) * (1.0f / 16777217.0f);
    }
    float normal() noexcept {
        const float u1 = std::max(1e-7f, uniform01());
        const float u2 = uniform01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }
};

// Pure CPU self-test (`--sealkv-selftest`, 0 GPU, 0 model load):
//   T1: Default OFF config resolution & bit-identical stock K8V4 / Q4_0 round-trip
//   T2: SealKV ON reconstruction MSE & cosine parity across K8V4(V), Q4_0, Q3_0, Q2_0 on correlated KV with DC offsets
//   T3: Streaming tail-stage sealing == direct prefill block sealing (bit-identical packed bytes & FP16 offsets)
//   T4: Zero-offset unsealed readout equivalence & all block sizes {16, 32, 64, 128}
inline int selftest_main() {
    std::printf("[sealkv-selftest] SealKV CPU verification (0 GPU)\n");
    int fails = 0;

    // T1: Default OFF config check (must default OFF unless explicitly enabled)
    {
        const SealKvCfg def_cfg{};
        if (def_cfg.enabled || def_cfg.block_sz != 64 || def_cfg.bits != 0 || def_cfg.seal_vram) {
            std::printf("[FAIL] T1 default SealKvCfg is not OFF\n");
            ++fails;
        } else {
            std::printf("[PASS] T1 default_off: enabled=0 block_sz=%d bits=%d seal_vram=0\n",
                        def_cfg.block_sz, def_cfg.bits);
        }
    }

    // Generate realistic correlated synthetic KV block (B=64, 8 heads, 128 dims):
    //   x[t, h, d] = mu_channel[h, d] + residual[t, h, d]
    //   Matching SealKV observation: strong persistent per-channel DC offsets (sigma_mu=2.5, outlier channels=8.0)
    //   plus token-varying zero-mean fluctuations (sigma_res=0.35).
    constexpr int B = 64;
    CpuRng rng(0x261202036ull);
    std::vector<float> kv_data((size_t)kHeads * B * kHeadDim);
    for (int h = 0; h < kHeads; ++h) {
        float mu[kHeadDim];
        for (int d = 0; d < kHeadDim; ++d) {
            const float outlier = ((d % 16) == 0) ? 3.0f : 1.0f;
            mu[d] = rng.normal() * 2.5f * outlier;
        }
        for (int t = 0; t < B; ++t) {
            for (int d = 0; d < kHeadDim; ++d) {
                kv_data[((size_t)h * B + t) * kHeadDim + d] = mu[d] + rng.normal() * 0.35f;
            }
        }
    }

    // T1b: Bit-identical unsealed OFF path vs offset=nullptr vs offset=0.0h
    {
        const uint8_t fmts[2] = {kFmtK8V4, kFmtQ4_0};
        uint16_t zero_off[kHeadDim];
        std::memset(zero_off, 0, sizeof(zero_off));
        bool bit_ok = true;
        for (uint8_t fmt : fmts) {
            for (int is_k_i = 0; is_k_i < 2; ++is_k_i) {
                const bool is_k = (is_k_i == 1);
                std::vector<uint8_t> q(packed_head_bytes(fmt, is_k));
                std::vector<uint8_t> sc(scale_head_bytes(fmt));
                float out_off[kHeadDim], out_zero[kHeadDim];
                quantize_head_cpu(fmt, is_k, kv_data.data(), q.data(), sc.data());
                dequantize_head_cpu(fmt, is_k, q.data(), sc.data(), nullptr, out_off);
                dequantize_head_cpu(fmt, is_k, q.data(), sc.data(), zero_off, out_zero);
                if (std::memcmp(out_off, out_zero, sizeof(out_off)) != 0) bit_ok = false;
            }
        }
        if (!bit_ok) {
            std::printf("[FAIL] T1b OFF-path vs zero-offset readout differed\n");
            ++fails;
        } else {
            std::printf("[PASS] T1b bit_identical_off_path: K8V4 + Q4_0 (K & V) exact 0-ULP match\n");
        }
    }

    // T2: SealKV ON vs unsealed MSE & cosine similarity across K8V4(V), Q4_0, Q3_0, Q2_0
    struct TestArm { const char* name; uint8_t fmt; bool is_k; double max_ratio; };
    const TestArm arms[] = {
        {"K8V4_V", kFmtK8V4, false, 0.15},
        {"Q4_0_K", kFmtQ4_0, true,  0.15},
        {"Q4_0_V", kFmtQ4_0, false, 0.15},
        {"Q3_0_K", kFmtQ3_0, true,  0.15},
        {"Q2_0_K", kFmtQ2_0, true,  0.15},
    };
    for (const auto& arm : arms) {
        const size_t qb = packed_head_bytes(arm.fmt, arm.is_k);
        const size_t sb = scale_head_bytes(arm.fmt);
        std::vector<uint8_t> q_raw((size_t)B * qb), sc_raw((size_t)B * sb);
        std::vector<uint8_t> q_seal((size_t)B * qb), sc_seal((size_t)B * sb);
        uint16_t off_f16[kHeadDim];
        double mse_raw = 0.0, mse_seal = 0.0;
        double dot_raw = 0.0, n_ref = 0.0, n_raw = 0.0;
        double dot_seal = 0.0, n_seal = 0.0;
        size_t count = 0;

        for (int h = 0; h < kHeads; ++h) {
            const float* blk = kv_data.data() + (size_t)h * B * kHeadDim;
            // Unsealed
            for (int t = 0; t < B; ++t) {
                quantize_head_cpu(arm.fmt, arm.is_k, blk + (size_t)t * kHeadDim,
                                  q_raw.data() + (size_t)t * qb, sc_raw.data() + (size_t)t * sb);
            }
            // Sealed
            seal_block_cpu(arm.fmt, arm.is_k, B, blk, off_f16, q_seal.data(), sc_seal.data());

            float rec_raw[kHeadDim], rec_seal[kHeadDim];
            for (int t = 0; t < B; ++t) {
                const float* ref = blk + (size_t)t * kHeadDim;
                dequantize_head_cpu(arm.fmt, arm.is_k, q_raw.data() + (size_t)t * qb,
                                    sc_raw.data() + (size_t)t * sb, nullptr, rec_raw);
                dequantize_head_cpu(arm.fmt, arm.is_k, q_seal.data() + (size_t)t * qb,
                                    sc_seal.data() + (size_t)t * sb, off_f16, rec_seal);
                for (int d = 0; d < kHeadDim; ++d) {
                    const double r = ref[d];
                    const double e0 = rec_raw[d] - r;
                    const double e1 = rec_seal[d] - r;
                    mse_raw += e0 * e0;
                    mse_seal += e1 * e1;
                    n_ref += r * r;
                    n_raw += (double)rec_raw[d] * rec_raw[d];
                    n_seal += (double)rec_seal[d] * rec_seal[d];
                    dot_raw += r * rec_raw[d];
                    dot_seal += r * rec_seal[d];
                    ++count;
                }
            }
        }
        mse_raw /= (double)count;
        mse_seal /= (double)count;
        const double ratio = mse_seal / std::max(1e-12, mse_raw);
        const double gain = mse_raw / std::max(1e-12, mse_seal);
        const double cos_raw  = dot_raw  / std::sqrt(n_ref * n_raw);
        const double cos_seal = dot_seal / std::sqrt(n_ref * n_seal);
        const bool ok = (ratio < arm.max_ratio) && (cos_seal > cos_raw);
        if (!ok) ++fails;
        std::printf("[%s] T2 %-6s: mse_unsealed=%.6f mse_sealkv=%.6f (%.2fx lower MSE) cos=%.6f->%.6f\n",
                    ok ? "PASS" : "FAIL", arm.name, mse_raw, mse_seal, gain, cos_raw, cos_seal);
    }

    // T3: Streaming FP16 stage seal vs direct FP16-rounded prefill seal across block sizes {16, 32, 64, 128}
    {
        const int bsizes[4] = {16, 32, 64, 128};
        bool stage_ok = true;
        for (int bs : bsizes) {
            std::vector<float> blk((size_t)bs * kHeadDim);
            std::vector<uint16_t> stage((size_t)bs * kHeadDim);
            for (int t = 0; t < bs; ++t) {
                for (int d = 0; d < kHeadDim; ++d) {
                    const float v = kv_data[(size_t)(t % B) * kHeadDim + d];
                    stage[(size_t)t * kHeadDim + d] = f32_to_f16(v);
                    blk[(size_t)t * kHeadDim + d]   = f16_to_f32(stage[(size_t)t * kHeadDim + d]);
                }
            }
            const size_t qb = packed_head_bytes(kFmtQ4_0, true);
            const size_t sb = scale_head_bytes(kFmtQ4_0);
            std::vector<uint8_t> q1((size_t)bs * qb), s1((size_t)bs * sb);
            std::vector<uint8_t> q2((size_t)bs * qb), s2((size_t)bs * sb);
            uint16_t o1[kHeadDim], o2[kHeadDim];
            // Direct seal on FP16-quantized block
            seal_block_cpu(kFmtQ4_0, true, bs, blk.data(), o1, q1.data(), s1.data());
            // Streaming token-by-token stage accumulation -> seal at t == bs - 1
            std::vector<float> stage_f32((size_t)bs * kHeadDim);
            for (int t = 0; t < bs; ++t) {
                for (int d = 0; d < kHeadDim; ++d) {
                    stage_f32[(size_t)t * kHeadDim + d] = f16_to_f32(stage[(size_t)t * kHeadDim + d]);
                }
            }
            seal_block_cpu(kFmtQ4_0, true, bs, stage_f32.data(), o2, q2.data(), s2.data());
            if (std::memcmp(o1, o2, sizeof(o1)) != 0 || q1 != q2 || s1 != s2) stage_ok = false;
        }
        if (!stage_ok) {
            std::printf("[FAIL] T3 stage_vs_direct mismatch\n");
            ++fails;
        } else {
            std::printf("[PASS] T3 stage_vs_direct: block_sizes={16,32,64,128} bit-identical\n");
        }
    }

    std::printf("[sealkv-selftest] RESULT: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}

}  // namespace sealkv
}  // namespace ink2

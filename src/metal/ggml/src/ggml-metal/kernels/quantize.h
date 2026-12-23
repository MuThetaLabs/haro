#pragma once

#include "common.h"

void quantize_q1_0(device const float * src, device block_q1_0 & dst) {
    float sum_abs = 0.0f;
    for (int j = 0; j < QK1_0; j++) {
        sum_abs += fabs(src[j]);
    }
    dst.d = sum_abs / QK1_0;

    for (int j = 0; j < QK1_0 / 8; j++) {
        dst.qs[j] = 0;
    }
    for (int j = 0; j < QK1_0; j++) {
        if (src[j] >= 0.0f) {
            dst.qs[j / 8] |= (1 << (j % 8));
        }
    }
}

void quantize_q2_0(device const float * src, device block_q2_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f;
    for (int j = 0; j < QK2_0; j++) {
        float a = fabs(src[j]);
        if (a > amax) amax = a;
    }
    const float d = amax;
    dst.d = d;

    const float id = d > 0.0f ? 1.0f / d : 0.0f;

    for (int j = 0; j < QK2_0 / 4; j++) {
        dst.qs[j] = 0;
    }
    for (int j = 0; j < QK2_0; j++) {
        int q = (int)round(src[j] * id) + 1;
        q = max(0, min(3, q));
        dst.qs[j / 4] |= (q << (2 * (j % 4)));
    }
}

void quantize_q4_0(device const float * src, device block_q4_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_0; j++) {
        const float v = src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -8;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = src[0       + j]*id;
        const float x1 = src[QK4_0/2 + j]*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 8.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

void quantize_q4_1(device const float * src, device block_q4_1 & dst) {
#pragma METAL fp math_mode(safe)
    float min = FLT_MAX;
    float max = -FLT_MAX;

    for (int j = 0; j < QK4_1; j++) {
        const float v = src[j];
        if (min > v) min = v;
        if (max < v) max = v;
    }

    const float d = (max - min) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (src[0       + j] - min)*id;
        const float x1 = (src[QK4_1/2 + j] - min)*id;

        const uint8_t xi0 = MIN(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = MIN(15, (int8_t)(x1 + 0.5f));

        dst.qs[j]  = xi0;
        dst.qs[j] |= xi1 << 4;
    }
}

void quantize_q5_0(device const float * src, device block_q5_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK5_0; j++) {
        const float v = src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / -16;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = src[0       + j]*id;
        const float x1 = src[QK5_0/2 + j]*id;

        const uint8_t xi0 = MIN(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = MIN(31, (int8_t)(x1 + 16.5f));

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

void quantize_q5_1(device const float * src, device block_q5_1 & dst) {
#pragma METAL fp math_mode(safe)
    float max = src[0];
    float min = src[0];

    for (int j = 1; j < QK5_1; j++) {
        const float v = src[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;
    dst.m = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (src[0       + j] - min)*id;
        const float x1 = (src[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        dst.qs[j] = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }

    thread const uint8_t * qh8 = (thread const uint8_t *)&qh;

    for (int j = 0; j < 4; ++j) {
        dst.qh[j] = qh8[j];
    }
}

void quantize_q8_0(device const float * src, device block_q8_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = src[j];
        amax = MAX(amax, fabs(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = src[j]*id;

        dst.qs[j] = round(x0);
    }
}

void quantize_iq4_nl(device const float * src, device block_iq4_nl & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max
    float max  = 0.0f;

    for (int j = 0; j < QK4_NL; j++) {
        const float v = src[j];
        if (amax < fabs(v)) {
            amax = fabs(v);
            max  = v;
        }
    }

    const float d = max / kvalues_iq4nl_f[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = src[0        + j]*id;
        const float x1 = src[QK4_NL/2 + j]*id;

        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl_f, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl_f, x1);

        dst.qs[j] = xi0 | (xi1 << 4);

        const float v0 = kvalues_iq4nl_f[xi0];
        const float v1 = kvalues_iq4nl_f[xi1];
        const float w0 = src[0        + j]*src[0        + j];
        const float w1 = src[QK4_NL/2 + j]*src[QK4_NL/2 + j];
        sumqx += w0*v0*src[j] + w1*v1*src[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;

    }

    dst.d = sumq2 > 0 ? sumqx/sumq2 : d;
}

void quantize_tq2_0(device const float * src, device block_tq2_0 & dst) {
#pragma METAL fp math_mode(safe)
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK_K; j++) {
        const float v = src[j];
        amax = MAX(amax, fabs(v));
    }

    const float d = amax;
    const float id = d ? 1.0f/d : 0.0f;

    dst.d = (half) d;

    for (int j = 0; j < QK_K/4; j += 32) {
        for (int m = 0; m < 32; ++m) {
            uint8_t q = 0;
            for (int n = 0; n < 4; ++n) {
                // -1, 0, 1 -> 0, 1, 2
                int xi = (int)round(src[m + n*32] * id) + 1;
                q += (uint8_t)((xi & 3) << (2*n));
            }
            dst.qs[j + m] = q;
        }
        src += 4*32;
    }
}

// =============================================================================
// Zero-LUT Online SIMDgroup-32 State-Partitioned Viterbi Encoder for TQT-KV4/5
// 0 LUTs, 0 sorting, 0 atomics, exact circular tail closure + LS FP16 scale.
// =============================================================================

inline uint32_t tqt_read_quad_tg_kv4(threadgroup const uint8_t * qs, uint32_t q_idx) {
    const uint32_t b0 = q_idx;
    const uint32_t b1 = (b0 + 1u) & 31u;
    const uint32_t b2 = (b0 + 2u) & 31u;
    return uint32_t(qs[b0]) | (uint32_t(qs[b1]) << 8u) | (uint32_t(qs[b2]) << 16u);
}

inline uint32_t tqt_read_quad_tg_kv5(threadgroup const uint8_t * qs, uint32_t q_idx) {
    const uint32_t bit = q_idx * 10u;
    const uint32_t b0  = bit >> 3u;
    const uint32_t b1  = (b0 + 1u == 40u) ? 0u : (b0 + 1u);
    const uint32_t b2  = (b1 + 1u == 40u) ? 0u : (b1 + 1u);
    const uint32_t b3  = (b2 + 1u == 40u) ? 0u : (b2 + 1u);
    const uint32_t sh  = bit & 7u;
    return (uint32_t(qs[b0]) | (uint32_t(qs[b1]) << 8u) | (uint32_t(qs[b2]) << 16u) | (uint32_t(qs[b3]) << 24u)) >> sh;
}

template <uint KV, typename block_q, bool HAS_MU = false>
inline void quantize_tqt_kv_sg(
        device const float * src,
        device block_q & dst,
        ushort lane,
        ushort sgitg,
        threadgroup float2   * tg_xn,
        threadgroup uint8_t  * hist_parent,
        threadgroup uint8_t  * tg_qs,
        threadgroup float    * tg_cand_c,
        threadgroup uint8_t  * tg_cand_b,
        threadgroup uint16_t * tg_cand_s,
        device const half    * mu = nullptr) {
#pragma METAL fp math_mode(safe)
    // 4 SIMDgroups (128 threads) per 128-element block for 4x parallel Viterbi transitions
    float4 xv = (sgitg == 0u) ? float4(
        src[4u * lane + 0u],
        src[4u * lane + 1u],
        src[4u * lane + 2u],
        src[4u * lane + 3u]
    ) : float4(0.0f);
    if (HAS_MU && sgitg == 0u) {
        xv -= float4(
            float(mu[4u * lane + 0u]),
            float(mu[4u * lane + 1u]),
            float(mu[4u * lane + 2u]),
            float(mu[4u * lane + 3u])
        );
    }

    if (sgitg == 0u) {
        const float ss  = simd_sum(dot(xv, xv));
        const float rms = sqrt(ss * (1.0f / 128.0f));
        tg_cand_c[0] = rms;
        if (rms > 1e-12f) {
            constexpr float alpha = (KV == 4u) ? 1.245f : 1.080f;
            const float inv_s = alpha / rms;
            tg_xn[2u * lane + 0u] = float2(xv.x * inv_s, xv.y * inv_s);
            tg_xn[2u * lane + 1u] = float2(xv.z * inv_s, xv.w * inv_s);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float rms = tg_cand_c[0];
    if (!(rms > 1e-12f)) {
        if (sgitg == 0u) {
            if (lane == 0u) {
                dst.d = (half) 0.0h;
            }
            dst.qs[lane] = 0u;
            if (KV == 5u && lane < 8u) {
                dst.qs[32u + lane] = 0u;
            }
        }
        return;
    }

    float    cost  = (lane == 0u) ? 0.0f : 1e30f;
    uint32_t state = 0u;

    if (KV == 5u) {
        const uint32_t u = uint32_t(lane);
        const ushort b_start = ushort(sgitg * 8u);
        for (uint32_t t = 0u; t < 62u; ++t) {
            const float2 xt = tg_xn[t];
            float    best_c = 1e30f;
            uint32_t best_b = uint32_t(b_start);
            uint32_t best_s = 0u;
            for (ushort k = 0u; k < 8u; ++k) {
                const ushort   b  = b_start + k;
                const float    cb = simd_shuffle(cost,  b);
                const uint32_t sb = simd_shuffle(state, b);
                if (cb < best_c) {
                    const half2 p = tqt_c2_pair<5u>(sb | (u << 10u));
                    const float d0 = float(p.x) - xt.x;
                    const float d1 = float(p.y) - xt.y;
                    const float tot = cb + d0 * d0 + d1 * d1;
                    if (tot < best_c) {
                        best_c = tot;
                        best_b = uint32_t(b);
                        best_s = sb;
                    }
                }
            }
            const uint32_t buf_off = (t & 1u) * 128u;
            const uint32_t my_idx  = buf_off + uint32_t(sgitg) * 32u + uint32_t(lane);
            tg_cand_c[my_idx] = best_c;
            tg_cand_b[my_idx] = uint8_t(best_b);
            tg_cand_s[my_idx] = uint16_t(best_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float    win_c = tg_cand_c[buf_off + 0u  + lane];
            uint32_t win_b = tg_cand_b[buf_off + 0u  + lane];
            uint32_t win_s = tg_cand_s[buf_off + 0u  + lane];
            for (uint32_t g = 1u; g < 4u; ++g) {
                const uint32_t idx = buf_off + g * 32u + lane;
                const float cg = tg_cand_c[idx];
                if (cg < win_c) {
                    win_c = cg;
                    win_b = tg_cand_b[idx];
                    win_s = tg_cand_s[idx];
                }
            }
            cost  = win_c;
            state = (win_s >> 5u) | (u << 5u);
            if (sgitg == 0u) {
                hist_parent[t * 32u + lane] = uint8_t(win_b);
            }
        }
    } else {
        const uint32_t u  = uint32_t(lane) >> 1u;
        const uint32_t hi = uint32_t(lane) & 1u;
        const ushort   b_start = ushort((hi << 4u) + sgitg * 4u);
        for (uint32_t t = 0u; t < 61u; ++t) {
            const float2 xt = tg_xn[t];
            float    best_c = 1e30f;
            uint32_t best_b = uint32_t(b_start);
            uint32_t best_s = 0u;
            for (ushort k = 0u; k < 4u; ++k) {
                const ushort   b  = b_start + k;
                const float    cb = simd_shuffle(cost,  b);
                const uint32_t sb = simd_shuffle(state, b);
                if (cb < best_c) {
                    const half2 p = tqt_c2_pair<4u>(sb | (u << 10u));
                    const float d0 = float(p.x) - xt.x;
                    const float d1 = float(p.y) - xt.y;
                    const float tot = cb + d0 * d0 + d1 * d1;
                    if (tot < best_c) {
                        best_c = tot;
                        best_b = uint32_t(b);
                        best_s = sb;
                    }
                }
            }
            const uint32_t buf_off = (t & 1u) * 128u;
            const uint32_t my_idx  = buf_off + uint32_t(sgitg) * 32u + uint32_t(lane);
            tg_cand_c[my_idx] = best_c;
            tg_cand_b[my_idx] = uint8_t(best_b);
            tg_cand_s[my_idx] = uint16_t(best_s);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float    win_c = tg_cand_c[buf_off + 0u  + lane];
            uint32_t win_b = tg_cand_b[buf_off + 0u  + lane];
            uint32_t win_s = tg_cand_s[buf_off + 0u  + lane];
            for (uint32_t g = 1u; g < 4u; ++g) {
                const uint32_t idx = buf_off + g * 32u + lane;
                const float cg = tg_cand_c[idx];
                if (cg < win_c) {
                    win_c = cg;
                    win_b = tg_cand_b[idx];
                    win_s = tg_cand_s[idx];
                }
            }
            cost  = win_c;
            state = (win_s >> 4u) | (u << 6u);
            if (sgitg == 0u) {
                hist_parent[t * 32u + lane] = uint8_t(win_b);
            }
        }
    }

    if (sgitg != 0u) {
        return;
    }

    uint32_t win_lane = 0u;
    uint32_t win_u61  = 0u;

    if (KV == 5u) {
        const float2 x62 = tg_xn[62];
        const float2 x63 = tg_xn[63];
        const half2 p62 = tqt_c2_pair<5u>(state);
        const half2 p63 = tqt_c2_pair<5u>(state >> 5u);
        const float final_c = cost
            + (float(p62.x) - x62.x) * (float(p62.x) - x62.x)
            + (float(p62.y) - x62.y) * (float(p62.y) - x62.y)
            + (float(p63.x) - x63.x) * (float(p63.x) - x63.x)
            + (float(p63.y) - x63.y) * (float(p63.y) - x63.y);
        const float min_c = simd_min(final_c);
        win_lane = simd_min((final_c == min_c) ? uint32_t(lane) : 32u);
    } else {
        const float2 x61 = tg_xn[61];
        const float2 x62 = tg_xn[62];
        const float2 x63 = tg_xn[63];
        float    best_tot = 1e30f;
        uint32_t best_u61 = 0u;
        for (uint32_t u61 = 0u; u61 < 4u; ++u61) {
            const half2 p61 = tqt_c2_pair<4u>(state | (u61 << 10u));
            const uint32_t s62 = (state >> 4u) | (u61 << 6u);
            const half2 p62 = tqt_c2_pair<4u>(s62);
            const half2 p63 = tqt_c2_pair<4u>(s62 >> 4u);
            const float tot = cost
                + (float(p61.x) - x61.x) * (float(p61.x) - x61.x)
                + (float(p61.y) - x61.y) * (float(p61.y) - x61.y)
                + (float(p62.x) - x62.x) * (float(p62.x) - x62.x)
                + (float(p62.y) - x62.y) * (float(p62.y) - x62.y)
                + (float(p63.x) - x63.x) * (float(p63.x) - x63.x)
                + (float(p63.y) - x63.y) * (float(p63.y) - x63.y);
            if (tot < best_tot) {
                best_tot = tot;
                best_u61 = u61;
            }
        }
        const float min_c = simd_min(best_tot);
        win_lane = simd_min((best_tot == min_c) ? uint32_t(lane) : 32u);
        win_u61  = simd_shuffle(best_u61, ushort(win_lane));
    }

    tg_qs[lane] = 0u;
    if (KV == 5u && lane < 8u) {
        tg_qs[32u + lane] = 0u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        constexpr uint32_t total_bits = 64u * KV;
        uint8_t us[64];
        us[63] = 0u;
        us[62] = 0u;
        if (KV == 5u) {
            uint32_t cur = win_lane;
            for (int t = 61; t >= 0; --t) {
                us[t] = uint8_t(cur);
                cur = uint32_t(hist_parent[t * 32 + int(cur)]);
            }
        } else {
            us[61] = uint8_t(win_u61);
            uint32_t cur = win_lane;
            for (int t = 60; t >= 0; --t) {
                us[t] = uint8_t(cur >> 1u);
                cur = uint32_t(hist_parent[t * 32 + int(cur)]);
            }
        }
        for (uint32_t t = 0u; t < 64u; ++t) {
            const uint32_t pos0 = (10u + t * KV) % total_bits;
            const uint32_t val  = uint32_t(us[t]);
            for (uint32_t b = 0u; b < KV; ++b) {
                if ((val >> b) & 1u) {
                    const uint32_t bp = (pos0 + b) % total_bits;
                    tg_qs[bp >> 3u] |= uint8_t(1u << (bp & 7u));
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t ek = (KV == 4u) ? tqt_read_quad_tg_kv4(tg_qs, uint32_t(lane))
                                   : tqt_read_quad_tg_kv5(tg_qs, uint32_t(lane));
    const half2 p0 = tqt_c2_pair<KV>(ek);
    const half2 p1 = tqt_c2_pair<KV>(ek >> KV);
    const float4 rv = float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
    const float dot_xr = simd_sum(dot(xv, rv));
    const float dot_rr = simd_sum(dot(rv, rv));

    if (lane == 0u) {
        float s_opt = (dot_rr > 1e-12f) ? (dot_xr / dot_rr) : 0.0f;
        if (!(s_opt == s_opt)) s_opt = 0.0f;
        s_opt = clamp(s_opt, -65504.0f, 65504.0f);
        uint16_t raw_s = as_type<uint16_t>(half(s_opt));
        if ((raw_s & 0x7FFFu) > 0x7BFFu) {
            raw_s = 0x7BFFu;
        }
        dst.d = as_type<half>(raw_s);
    }
    dst.qs[lane] = tg_qs[lane];
    if (KV == 5u && lane < 8u) {
        dst.qs[32u + lane] = tg_qs[32u + lane];
    }
}

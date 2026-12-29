#pragma once

// (Q-MTL-S / -METAL): Native C++/Apple Metal Splat-KV Compression & Analytic MGF Attention
// Opt-in via --splat-kv on (HARO_SPLAT_KV_ENABLE=1), OFF by default (100% bit-exact parity when OFF).
//
// Compresses the 10 QSA full-attention layers online during streaming prefill:
//   - Keeps sink_len (64) + recent_len (512) exact verbatim.
//   - Preserves top salient_frac (8%) global novelty-norm tokens verbatim (var_k = 0, log_w = 0, ZERO query peeking).
//   - Compresses remaining 92% cold background tokens at ratio (16x) into Gaussian splats:
//       (mu_k, diag_var_k [u4 block-32 non-negative], mu_v, log_w = ln(count_g))
//   - Metal FA kernel evaluates exact analytic Gaussian MGF attention per head:
//       score = q.mu_k / sqrt(D) + clamp(mgf_scale * (q^2).var_k / (2D), 0, 6.0) + log_w

#include "ggml.h"

#include <algorithm>
#include "ggml.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <stdexcept>
#include <limits>

struct haro_splat_kv_config {
    bool     enabled       = false;
    bool     kv4_mode      = false; // 4-bit Salient Splat-KV4 (-45% QSA KV VRAM)
    bool     var_u2        = false; // Compact 2-bit group-64 variance (18B/64 dims = -50% var_k)
    bool     bh_enabled    = false; // Admissible Fanout-16 Barnes-Hut O(log N) Splat-Tree
    bool     spill_enabled = false; // Chunk-Staged Bidirectional GDN<->QSA Prefill Spillover
    uint32_t ratio         = 16;
    float    salient_frac  = 0.08f;
    float    mgf_scale     = 0.25f;
    float    bh_tau        = 16.0f; // Admissible pruning threshold: exp(-16) = 1.1e-7 -> cos == 1.000000
    uint32_t chunk_size    = 4096;
    uint32_t sink_len      = 64;
    uint32_t recent_len    = 512;
};

// Shared 8-byte per-physical-cell metadata layout (CPU + Apple Metal identical)
struct haro_splat_meta_t {
    int32_t splat_id; // -1 for exact/sink/recent/salient cell; 0..N_splat-1 for compressed splat cell
    float   log_w;    // 0.0f for exact cell; ln(w_g) > 0.0f for compressed splat cell
};
static_assert(sizeof(haro_splat_meta_t) == 8, "haro_splat_meta_t must be 8 bytes");

// Compact 18-byte block-32 unsigned 4-bit non-negative variance quantization (same size as q4_0, exact [0..15]*d)
struct haro_splat_var_u4_t {
    ggml_fp16_t d;
    uint8_t     qs[16]; // low nibble = elem 2*i, high nibble = elem 2*i+1 (matching Metal u4 unpack)
};
static_assert(sizeof(haro_splat_var_u4_t) == 18, "haro_splat_var_u4_t must be 18 bytes");

// Ultra-compact 18-byte block-64 unsigned 2-bit non-negative variance quantization (-50% var_k VRAM)
// Each byte qs[s] packs 4 x 2-bit unsigned codes [0..3] matching one float4 in fa_vec_common.metal!
struct haro_splat_var_u2_t {
    ggml_fp16_t d;      // max_var / 3.0f
    uint8_t     qs[16]; // byte s = 4 x 2-bit codes for dims [4*s .. 4*s+3]
};
static_assert(sizeof(haro_splat_var_u2_t) == 18, "haro_splat_var_u2_t must be 18 bytes");

static inline uint32_t ri739_ratio(const char * s) {
    if (!s || !*s || *s == '0') throw std::invalid_argument("noncanonical Splat ratio");
    uint32_t n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9' || n > (UINT32_MAX-uint32_t(*s-'0'))/10)
            throw std::invalid_argument("invalid or overflowing Splat ratio");
        n = n*10 + uint32_t(*s-'0');
    }
    if (n < 2) throw std::invalid_argument("select --splat-kv off for dense attention");
    return n;
}
static inline uint32_t ri739_count(const char * s, uint32_t minimum) {
    // HW_INVARIANT: both CPU and shader index live positions with signed 32-bit IDs.
    if (!s || !*s) throw std::invalid_argument("empty Splat count");
    uint32_t n = 0;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9' || n > (INT32_MAX-uint32_t(*s-'0'))/10)
            throw std::invalid_argument("invalid Splat count");
        n = n*10 + uint32_t(*s-'0');
    }
    if (n < minimum) throw std::invalid_argument("Splat chunk needs one salient and one cold position");
    return n;
}
static inline uint64_t ri739_ceil(uint64_t x, uint64_t d) {
    if (!d) throw std::invalid_argument("zero divisor in Splat layout");
    return x/d + (x%d != 0);
}

static inline haro_splat_kv_config haro_splat_kv_get_config() {
    haro_splat_kv_config cfg{};
    if (const char * e = ggml_ri739_option("HARO_SPLAT_KV_ENABLE")) {
        cfg.enabled = (std::atoi(e) != 0);
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_KV_MODE")) {
        if (std::strcmp(e, "kv4") == 0 || std::strcmp(e, "4bit") == 0) {
            cfg.enabled       = true;
            cfg.kv4_mode      = true;
            cfg.var_u2        = true;
            cfg.bh_enabled    = true;
            cfg.spill_enabled = true;
            cfg.ratio         = 24;
            cfg.salient_frac  = 0.06f;
        }
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_BH_ENABLE")) {
        cfg.bh_enabled = (std::atoi(e) != 0);
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_BH_TAU")) {
        cfg.bh_tau = std::clamp((float) std::atof(e), 4.0f, 32.0f);
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_SPILL")) {
        cfg.spill_enabled = (std::atoi(e) != 0);
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_KV_VAR_U2")) {
        cfg.var_u2 = (std::atoi(e) != 0);
    }
    const char * ratio = ggml_ri739_option("HARO_SPLAT_KV_RATIO");
    if (!ratio) ratio = ggml_ri739_option("HARO_SPLAT_KV_TIER_RATIO");
    if (ratio) cfg.ratio = ri739_ratio(ratio); // HW_INVARIANT: uint32_t wire
    const char * sal = ggml_ri739_option("HARO_SPLAT_KV_SAL_FRAC");
    if (sal) {
        char * end = nullptr;
        float f = std::strtof(sal, &end);
        if (end == sal || *end || !(f > 0 && f < 1)) throw std::invalid_argument("invalid Splat salience");
        cfg.salient_frac = f;
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_KV_MGF_SCALE")) {
        cfg.mgf_scale = std::clamp((float) std::atof(e), 0.0f, 2.0f);
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_KV_CHUNK")) {
        cfg.chunk_size = ri739_count(e, 2);
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_KV_SINK")) {
        cfg.sink_len = ri739_count(e, 0);
    }
    if (const char * e = ggml_ri739_option("HARO_SPLAT_KV_RECENT")) {
        cfg.recent_len = ri739_count(e, 0);
    }
    return cfg;
}

static inline void haro_splat_kv_chunk_counts(const haro_splat_kv_config & cfg, uint32_t & n_sal, uint32_t & n_splat) {
    n_sal = (uint32_t) std::ceil((double) cfg.chunk_size * (double) cfg.salient_frac);
    n_sal = std::clamp(n_sal, 1u, cfg.chunk_size - 1u);
    const uint32_t n_cold = cfg.chunk_size - n_sal;
    n_splat = uint32_t(ri739_ceil(n_cold, cfg.ratio));
}

static inline uint32_t haro_splat_kv_phys_size(uint32_t n_ctx_logical, const haro_splat_kv_config & cfg, uint32_t ubatch) {
    if (!cfg.enabled || n_ctx_logical <= 16384u) {
        return n_ctx_logical;
    }
    uint32_t n_sal = 0, n_splat = 0;
    haro_splat_kv_chunk_counts(cfg, n_sal, n_splat);
    const uint32_t out_per_chunk = n_sal + n_splat;
    const uint64_t n_chunks = ri739_ceil(n_ctx_logical, cfg.chunk_size);
    // Headroom: sink + recent + 1 uncompressed incoming chunk + all compacted chunks + the larger of the control margin and one complete incoming microbatch
    const uint64_t need = (uint64_t) cfg.sink_len + cfg.recent_len + cfg.chunk_size
                        + (uint64_t) n_chunks * out_per_chunk + std::max<uint64_t>(4096ull, ubatch);
    const uint64_t aligned = ri739_ceil(need, 256) * 256;
    return uint32_t(std::min<uint64_t>(aligned, n_ctx_logical));
}

static inline uint32_t haro_splat_kv_max_splats(uint32_t n_ctx_logical, const haro_splat_kv_config & cfg) {
    uint32_t n_sal = 0, n_splat = 0;
    haro_splat_kv_chunk_counts(cfg, n_sal, n_splat);
    const uint64_t n_chunks = ri739_ceil(n_ctx_logical, cfg.chunk_size);
    const uint64_t count = ri739_ceil(n_chunks*n_splat + 512, 64)*64;
    if (count > INT32_MAX) throw std::overflow_error("Splat signed ID overflow");
    return uint32_t(count);
}

static inline void haro_splat_pack_var_u4_row(const float * src, haro_splat_var_u4_t * dst, int64_t n_dims) {
    const int64_t nb = n_dims / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float vmax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = (std::isfinite(x[i]) && x[i] > 0.0f) ? x[i] : 0.0f;
            if (v > vmax) vmax = v;
        }
        const float d = vmax / 15.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = ggml_fp32_to_fp16(d);
        for (int i = 0; i < 16; ++i) {
            const float v0 = (std::isfinite(x[2 * i + 0]) && x[2 * i + 0] > 0.0f) ? x[2 * i + 0] : 0.0f;
            const float v1 = (std::isfinite(x[2 * i + 1]) && x[2 * i + 1] > 0.0f) ? x[2 * i + 1] : 0.0f;
            const uint8_t q0 = (uint8_t) std::clamp((int) std::lround(v0 * inv_d), 0, 15);
            const uint8_t q1 = (uint8_t) std::clamp((int) std::lround(v1 * inv_d), 0, 15);
            dst[b].qs[i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

static inline void haro_splat_unpack_var_u4_row(const haro_splat_var_u4_t * src, float * dst, int64_t n_dims) {
    const int64_t nb = n_dims / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = ggml_fp16_to_fp32(src[b].d);
        float * y = dst + b * 32;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = src[b].qs[i];
            y[2 * i + 0] = d * (float) (byte & 0x0Fu);
            y[2 * i + 1] = d * (float) ((byte >> 4) & 0x0Fu);
        }
    }
}

static inline void haro_splat_pack_var_u2_row(const float * src, haro_splat_var_u2_t * dst, int64_t n_dims) {
    const int64_t nb = n_dims / 64;
    for (int64_t b = 0; b < nb; ++b) {
        const float * x = src + b * 64;
        float vmax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float v = (std::isfinite(x[i]) && x[i] > 0.0f) ? x[i] : 0.0f;
            if (v > vmax) vmax = v;
        }
        const float d = vmax / 3.0f;
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = ggml_fp32_to_fp16(d);
        for (int s = 0; s < 16; ++s) {
            uint8_t packed = 0;
            for (int k = 0; k < 4; ++k) {
                const float v = (std::isfinite(x[4 * s + k]) && x[4 * s + k] > 0.0f) ? x[4 * s + k] : 0.0f;
                const uint8_t q = (uint8_t) std::clamp((int) std::lround(v * inv_d), 0, 3);
                packed |= (uint8_t) (q << (2 * k));
            }
            dst[b].qs[s] = packed;
        }
    }
}

static inline void haro_splat_unpack_var_u2_row(const haro_splat_var_u2_t * src, float * dst, int64_t n_dims) {
    const int64_t nb = n_dims / 64;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = ggml_fp16_to_fp32(src[b].d);
        float * y = dst + b * 64;
        for (int s = 0; s < 16; ++s) {
            const uint8_t byte = src[b].qs[s];
            for (int k = 0; k < 4; ++k) {
                y[4 * s + k] = d * (float) ((byte >> (2 * k)) & 3u);
            }
        }
    }
}

struct haro_splat_output_slot {
    bool                  is_splat = false;
    int32_t               pos      = 0;
    float                 log_w    = 0.0f;
    std::vector<uint32_t> members; // local indices 0..chunk_size-1
};

// Build exact chronologically-ordered compacted slots from per-token novelty scores & original positions:
//  - Top n_sal tokens preserved verbatim (is_splat=false, log_w=0)
//  - Remaining n_cold tokens grouped chronologically into chunks of ratio (is_splat=true, log_w=ln(count))
//  - Merged in strictly non-decreasing position order!
static inline std::vector<haro_splat_output_slot> haro_splat_kv_plan_chunk(
        const std::vector<float>   & scores,
        const std::vector<int32_t> & orig_pos,
        const haro_splat_kv_config & cfg) {
    if (scores.size() != orig_pos.size() || scores.size() > cfg.chunk_size ||
        !std::all_of(scores.begin(), scores.end(), [](float x){ return std::isfinite(x); }))
        throw std::invalid_argument("bad Splat chunk");
    const uint32_t N = (uint32_t) scores.size();
    uint32_t n_sal = 0, n_splat_est = 0;
    haro_splat_kv_chunk_counts(cfg, n_sal, n_splat_est);
    n_sal = std::min<uint32_t>(n_sal, N > 1 ? N - 1 : 0);

    std::vector<uint32_t> idx(N);
    std::iota(idx.begin(), idx.end(), 0u);
    if (n_sal > 0 && n_sal < N) {
        std::nth_element(idx.begin(), idx.begin() + n_sal, idx.end(),
            [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
    }
    std::vector<uint8_t> is_sal(N, 0);
    for (uint32_t i = 0; i < n_sal; ++i) {
        is_sal[idx[i]] = 1;
    }

    std::vector<haro_splat_output_slot> sal_slots;
    sal_slots.reserve(n_sal);
    std::vector<uint32_t> cold_idxs;
    cold_idxs.reserve(N - n_sal);

    for (uint32_t t = 0; t < N; ++t) {
        if (is_sal[t]) {
            haro_splat_output_slot s{};
            s.is_splat = false;
            s.pos      = orig_pos[t];
            s.log_w    = 0.0f;
            s.members  = { t };
            sal_slots.push_back(std::move(s));
        } else {
            cold_idxs.push_back(t);
        }
    }

    std::vector<haro_splat_output_slot> splat_slots;
    splat_slots.reserve(ri739_ceil(cold_idxs.size(), cfg.ratio));
    for (size_t i = 0; i < cold_idxs.size(); ) {
        const size_t j = i + std::min<size_t>(cold_idxs.size()-i, cfg.ratio);
        haro_splat_output_slot s{};
        s.is_splat = true;
        s.members.assign(cold_idxs.begin() + (ptrdiff_t) i, cold_idxs.begin() + (ptrdiff_t) j);
        s.pos   = orig_pos[s.members[s.members.size() / 2]];
        s.log_w = std::log((float) s.members.size());
        if (s.members.empty() || s.members.size() > cfg.ratio || !std::isfinite(s.log_w))
            throw std::runtime_error("invalid cold group");
        i = j;
        splat_slots.push_back(std::move(s));
    }

    // Merge chronologically by pos
    std::vector<haro_splat_output_slot> out;
    out.reserve(sal_slots.size() + splat_slots.size());
    size_t a = 0, b = 0;
    while (a < sal_slots.size() && b < splat_slots.size()) {
        if (sal_slots[a].pos <= splat_slots[b].pos) {
            out.push_back(std::move(sal_slots[a++]));
        } else {
            out.push_back(std::move(splat_slots[b++]));
        }
    }
    while (a < sal_slots.size())   out.push_back(std::move(sal_slots[a++]));
    while (b < splat_slots.size()) out.push_back(std::move(splat_slots[b++]));
    uint64_t mass = 0;
    for (const auto & slot : out) mass += slot.members.size();
    if (mass != N || (N == cfg.chunk_size && out.size() != uint64_t(n_sal) + n_splat_est))
        throw std::runtime_error("Splat coverage mismatch");
    return out;
}

// Pure FP64 reference analytic Gaussian MGF attention for standalone unit test parity verification
static inline void haro_splat_kv_mgf_attention_ref_f64(
        const float * q,         // [D]
        const float * mu_k,      // [N, D]
        const float * var_k,     // [N, D] (0 for exact slots)
        const float * mu_v,      // [N, D]
        const float * log_w,     // [N]    (0 for exact slots)
        int32_t       N,
        int32_t       D,
        float         mgf_scale,
        float       * out_v) {   // [D]
    const double inv_sqrt_d = 1.0 / std::sqrt((double) D);
    const double inv_2d     = 0.5 / (double) D;
    std::vector<double> logits(N);
    double max_l = -1e300;
    for (int32_t j = 0; j < N; ++j) {
        double dot_qk = 0.0;
        double dot_q2v = 0.0;
        const float * kj = mu_k + (size_t) j * D;
        const float * vj = var_k + (size_t) j * D;
        for (int32_t d = 0; d < D; ++d) {
            const double qd = (double) q[d];
            dot_qk  += qd * (double) kj[d];
            dot_q2v += (qd * qd) * (double) vj[d];
        }
        double mgf = (double) mgf_scale * dot_q2v * inv_2d;
        if (mgf < 0.0) mgf = 0.0;
        if (mgf > 6.0) mgf = 6.0;
        logits[j] = dot_qk * inv_sqrt_d + mgf + (double) log_w[j];
        if (logits[j] > max_l) max_l = logits[j];
    }
    double sum_e = 0.0;
    std::vector<double> acc(D, 0.0);
    for (int32_t j = 0; j < N; ++j) {
        const double p = std::exp(logits[j] - max_l);
        sum_e += p;
        const float * vv = mu_v + (size_t) j * D;
        for (int32_t d = 0; d < D; ++d) {
            acc[d] += p * (double) vv[d];
        }
    }
    const double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
    for (int32_t d = 0; d < D; ++d) {
        out_v[d] = (float) (acc[d] * inv_s);
    }
}

// =================================================================================================
// : Admissible Fanout-16 Barnes-Hut O(log N) Super-Splat Bounding Box Tree
// =================================================================================================
// Exact outward-rounded INT8 bounding box [k_min, k_max] per head (D=256):
//   deq(k_min_q[d]) = k_min_q[d] * d_min <= min_{i in B} mu_k[i, d]  (floor)
//   deq(k_max_q[d]) = k_max_q[d] * d_max >= max_{i in B} mu_k[i, d]  (ceil)
// Guarantees UB(q, B) >= max_{i in B} score(q, i) with ZERO false prunes!
static constexpr uint32_t HARO_SPLAT_BH_FANOUT = 16u;

struct haro_splat_bh_node_256_t {
    float  d_min;       // positive scale for k_min_q (floor)
    float  d_max;       // positive scale for k_max_q (ceil)
    float  max_log_w;   // max_{i in B} log_w_i
    float  max_var_s;   // max_{i in B, d} var_k[i, d] (upper-bounds per-dim diag var)
    int8_t k_min_q[256];
    int8_t k_max_q[256];
};
static_assert(sizeof(haro_splat_bh_node_256_t) == 528, "haro_splat_bh_node_256_t must be 528 bytes");

static inline void haro_splat_bh_pack_node_256(
        const float * k_min, // [256]
        const float * k_max, // [256]
        float         max_log_w,
        float         max_var_s,
        haro_splat_bh_node_256_t & dst) {
    float amax_min = 0.0f, amax_max = 0.0f;
    for (int d = 0; d < 256; ++d) {
        const float a0 = std::fabs(k_min[d]);
        const float a1 = std::fabs(k_max[d]);
        if (a0 > amax_min) amax_min = a0;
        if (a1 > amax_max) amax_max = a1;
    }
    // Use 126.0 so outward floor/ceil never overflows [-127, 127]
    const float sc_min = (amax_min > 0.0f) ? (amax_min / 126.0f) : 1.0f;
    const float sc_max = (amax_max > 0.0f) ? (amax_max / 126.0f) : 1.0f;
    const float inv_min = 1.0f / sc_min;
    const float inv_max = 1.0f / sc_max;
    dst.d_min     = sc_min;
    dst.d_max     = sc_max;
    dst.max_log_w = max_log_w;
    dst.max_var_s = std::max(0.0f, max_var_s);
    for (int d = 0; d < 256; ++d) {
        const int q0 = std::clamp((int) std::floor((double) k_min[d] * (double) inv_min), -127, 127);
        const int q1 = std::clamp((int) std::ceil ((double) k_max[d] * (double) inv_max), -127, 127);
        dst.k_min_q[d] = (int8_t) q0;
        dst.k_max_q[d] = (int8_t) q1;
    }
}

static inline double haro_splat_bh_node_ub_f64(
        const float * q,
        const haro_splat_bh_node_256_t & node,
        float mgf_scale) {
    const double inv_sqrt_d = 1.0 / 16.0; // 1 / sqrt(256)
    const double inv_2d     = 1.0 / 512.0;
    double qk_ub = 0.0;
    double q2_sum = 0.0;
    const double dmin = (double) node.d_min;
    const double dmax = (double) node.d_max;
    for (int d = 0; d < 256; ++d) {
        const double qd = (double) q[d];
        const double lo = (double) node.k_min_q[d] * dmin;
        const double hi = (double) node.k_max_q[d] * dmax;
        qk_ub  += std::max(qd * lo, qd * hi);
        q2_sum += qd * qd;
    }
    double mgf_ub = (double) mgf_scale * (double) node.max_var_s * q2_sum * inv_2d;
    if (mgf_ub < 0.0) mgf_ub = 0.0;
    if (mgf_ub > 6.0) mgf_ub = 6.0;
    return qk_ub * inv_sqrt_d + mgf_ub + (double) node.max_log_w;
}

// =================================================================================================
// : Chunk-Staged Bidirectional GDN<->QSA Prefill Spillover
// =================================================================================================
// Combines standardized z_qsa_key (QSA key novelty norm) and z_gdn (GDN->QSA state-transition
// value residual shock) via max(z_gdn, z_qsa_key) + +/-1 token bidirectional spillover halo.
static inline std::vector<float> haro_splat_spill_combine_scores(
        const std::vector<float> & raw_qsa_key,
        const std::vector<float> & raw_gdn_val) {
    const size_t N = raw_qsa_key.size();
    if (N == 0 || raw_gdn_val.size() != N) return raw_qsa_key;

    auto zscore = [](const std::vector<float> & x) {
        const size_t n = x.size();
        double m = 0.0;
        for (float v : x) m += (double) v;
        m /= (double) n;
        double var = 0.0;
        for (float v : x) {
            const double d = (double) v - m;
            var += d * d;
        }
        const double inv_std = (var > 1e-12) ? (1.0 / std::sqrt(var / (double) n)) : 1.0;
        std::vector<float> z(n);
        for (size_t i = 0; i < n; ++i) z[i] = (float) (((double) x[i] - m) * inv_std);
        return z;
    };

    const auto z_qsa = zscore(raw_qsa_key);
    const auto z_gdn = zscore(raw_gdn_val);

    std::vector<float> comb(N);
    for (size_t i = 0; i < N; ++i) {
        comb[i] = std::max(z_qsa[i], z_gdn[i]);
    }

    // +/-1 token spillover halo so multi-token passkeys/identifiers never drop boundary tokens
    std::vector<float> out(N);
    for (size_t i = 0; i < N; ++i) {
        float s = comb[i];
        if (i > 0)     s = std::max(s, 0.65f * comb[i - 1]);
        if (i + 1 < N) s = std::max(s, 0.65f * comb[i + 1]);
        out[i] = s;
    }
    return out;
}

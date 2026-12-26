// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_qwen4_layout.hpp - Pure C++17 Qwen4-35B-A3B HF-to-Haro WeightTable mapping
// and exact 128-element block permutation helpers commuting with FITQ 2.0 (rot=128, 16x16 tiles).
#pragma once

#include "haro/artifact/fitq2.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace haro::fitq2::qwen4 {

constexpr uint32_t kNumLayers = 40u;
constexpr uint32_t kNumExperts = 256u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kModelDim = 2048u;
constexpr uint32_t kExpertFF = 512u;
constexpr uint32_t kBlock128 = 128u;
constexpr uint32_t kTilesPer128 = 8u;     // 128 / 16
constexpr uint32_t kSignWordsPer128 = 4u; // 128 / 32

// Mirrors include/haro/artifact/mih7_ordinary.hpp exactly:
// GGUF head h reads native head (h % 16) * 2 + (h / 16).
constexpr uint32_t qwen4_head(uint32_t h) noexcept {
    return (h % 16u) * 2u + (h / 16u);
}

constexpr uint32_t qwen4_vector_row(uint32_t r) noexcept {
    return qwen4_head(r / kBlock128) * kBlock128 + (r % kBlock128);
}

enum class Layout : uint8_t {
    same = 0,
    qkv,       // rows 4096..8191 permuted by qwen4_head in 128-row blocks
    zhead,     // rows 0..4095 permuted by qwen4_head in 128-row blocks
    columns,   // cols 0..4095 permuted by qwen4_head in 128-col blocks (ssm_out)
    heads,     // 32 scalar head entries permuted by qwen4_head
    history,   // conv1d [8192, 1, 4], rows 4096..8191 permuted by qwen4_head
    log_a,     // ssm_a = -exp(A_log), permuted by qwen4_head
    gamma,     // RMSNorm weight + 1.0f (NOT ssm_norm.weight)
    conv,      // exact conv1d (PLE)
    query,     // indexer.index_qk_proj [0..512)
    key,       // indexer.index_qk_proj [512..640)
};

struct TensorMap {
    std::string hf_name;
    std::string haro_name;
    int64_t layer = -1; // -1 for global
    Layout layout = Layout::same;
    uint32_t row_offset = 0; // non-zero for indexer.k_proj slice (512)
    uint32_t row_count = 0;  // 0 = full tensor
    bool is_projection = true;
};

inline void require_q4(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("FITQ2_QWEN4_LAYOUT: ") + msg);
}

inline uint32_t source_row(Layout l, uint32_t r) noexcept {
    switch (l) {
        case Layout::key:
            return r + 512u;
        case Layout::zhead:
            return qwen4_vector_row(r);
        case Layout::qkv:
        case Layout::history:
            return (r >= 4096u) ? (4096u + qwen4_vector_row(r - 4096u)) : r;
        case Layout::heads:
        case Layout::log_a:
            return qwen4_head(r);
        default:
            return r;
    }
}

// Scalar exact vector transforms matching Qwen4 / Haro WeightTable conventions.
inline float qwen4_ssm_a_from_alog(float a_log) noexcept {
    return -std::exp(a_log);
}

inline float qwen4_gamma_plus1(float g) noexcept {
    return g + 1.0f;
}

inline float bf16_to_f32_q4(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rn_q4(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline bool parse_layer_prefix(std::string_view hf, uint32_t& layer_out, std::string_view& rest_out) noexcept {
    constexpr std::string_view kPrefix = "model.language_model.layers.";
    if (hf.size() <= kPrefix.size() || hf.substr(0, kPrefix.size()) != kPrefix) return false;
    size_t p = kPrefix.size();
    uint32_t l = 0;
    size_t digits = 0;
    while (p < hf.size() && hf[p] >= '0' && hf[p] <= '9') {
        l = l * 10u + uint32_t(hf[p] - '0');
        ++p;
        ++digits;
    }
    if (digits == 0 || p >= hf.size() || hf[p] != '.') return false;
    layer_out = l;
    rest_out = hf.substr(p + 1);
    return true;
}

// Map one HF tensor name to one or two Haro WeightTable entries.
// Returns true if the HF tensor belongs to the core Qwen4 text WeightTable (excluding routed experts,
// vision, MTP, and PLE ngram shard tables).
inline bool map_hf_to_haro_qwen4(std::string_view hf, std::vector<TensorMap>& out) {
    out.clear();
    auto push = [&](std::string haro, int64_t layer, Layout lay, uint32_t roff = 0, uint32_t rcnt = 0, bool proj = true) {
        out.push_back(TensorMap{std::string(hf), std::move(haro), layer, lay, roff, rcnt, proj});
    };

    // Global tensors
    if (hf == "lm_head.weight") { push("output.weight", -1, Layout::same); return true; }
    if (hf == "model.language_model.embed_tokens.weight") { push("token_embd.weight", -1, Layout::same); return true; }
    if (hf == "model.language_model.hyper_connection_mixer.hc_norm.weight") {
        push("output_hc_norm.weight", -1, Layout::gamma, 0, 0, false); return true;
    }
    if (hf == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight") {
        push("output_hc_down.weight", -1, Layout::same); return true;
    }
    if (hf == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight") {
        push("output_hc_up.weight", -1, Layout::same); return true;
    }

    uint32_t l = 0;
    std::string_view rest;
    if (!parse_layer_prefix(hf, l, rest)) return false;
    if (l >= kNumLayers) return false;
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const int64_t li = static_cast<int64_t>(l);

    // Hyper-connections (all layers)
    if (rest == "attn_hyper_connection.block_inject_weight.weight") { push(pfx + "hc_attn_inject.weight", li, Layout::same, 0, 0, false); return true; }
    if (rest == "attn_hyper_connection.hc_norm.weight")             { push(pfx + "hc_attn_norm.weight",   li, Layout::gamma, 0, 0, false); return true; }
    if (rest == "attn_hyper_connection.input_mix_weight_down.weight") { push(pfx + "hc_attn_down.weight", li, Layout::same); return true; }
    if (rest == "attn_hyper_connection.input_mix_weight_up.weight")   { push(pfx + "hc_attn_up.weight",   li, Layout::same); return true; }
    if (rest == "mlp_hyper_connection.block_inject_weight.weight")  { push(pfx + "hc_ffn_inject.weight",  li, Layout::same, 0, 0, false); return true; }
    if (rest == "mlp_hyper_connection.hc_norm.weight")              { push(pfx + "hc_ffn_norm.weight",    li, Layout::gamma, 0, 0, false); return true; }
    if (rest == "mlp_hyper_connection.input_mix_weight_down.weight"){ push(pfx + "hc_ffn_down.weight",    li, Layout::same); return true; }
    if (rest == "mlp_hyper_connection.input_mix_weight_up.weight")  { push(pfx + "hc_ffn_up.weight",      li, Layout::same); return true; }

    // Router + shared expert (all layers)
    if (rest == "mlp.gate.weight")                   { push(pfx + "ffn_gate_inp.weight",       li, Layout::same); return true; }
    if (rest == "mlp.shared_expert.gate_proj.weight"){ push(pfx + "ffn_gate_shexp.weight",     li, Layout::same); return true; }
    if (rest == "mlp.shared_expert.up_proj.weight")  { push(pfx + "ffn_up_shexp.weight",       li, Layout::same); return true; }
    if (rest == "mlp.shared_expert.down_proj.weight"){ push(pfx + "ffn_down_shexp.weight",     li, Layout::same); return true; }
    if (rest == "mlp.shared_expert_gate.weight")     { push(pfx + "ffn_gate_inp_shexp.weight", li, Layout::same, 0, 0, false); return true; }

    // Linear attention (l % 4 != 3)
    if (l % 4u != 3u) {
        if (rest == "linear_attn.A_log")                { push(pfx + "ssm_a",            li, Layout::log_a,   0, 0, false); return true; }
        if (rest == "linear_attn.conv1d.weight")        { push(pfx + "ssm_conv1d.weight",li, Layout::history, 0, 0, false); return true; }
        if (rest == "linear_attn.dt_bias")              { push(pfx + "ssm_dt.bias",      li, Layout::heads,   0, 0, false); return true; }
        if (rest == "linear_attn.in_proj_a.weight")     { push(pfx + "ssm_alpha.weight", li, Layout::heads); return true; }
        if (rest == "linear_attn.in_proj_b.weight")     { push(pfx + "ssm_beta.weight",  li, Layout::heads); return true; }
        if (rest == "linear_attn.in_proj_qkv.weight")   { push(pfx + "attn_qkv.weight",  li, Layout::qkv); return true; }
        if (rest == "linear_attn.in_proj_z.weight")     { push(pfx + "attn_gate.weight", li, Layout::zhead); return true; }
        if (rest == "linear_attn.norm.weight")          { push(pfx + "ssm_norm.weight",  li, Layout::same,    0, 0, false); return true; } // NOT +1!
        if (rest == "linear_attn.out_proj.weight")      { push(pfx + "ssm_out.weight",   li, Layout::columns); return true; }
    } else {
        // Full attention + indexer (l % 4 == 3)
        if (rest == "self_attn.indexer.index_qk_proj.weight") {
            push(pfx + "indexer.q_proj.weight", li, Layout::query, 0u, 512u, true);
            push(pfx + "indexer.k_proj.weight", li, Layout::key, 512u, 128u, true);
            return true;
        }
        if (rest == "self_attn.indexer.k_layernorm.weight") { push(pfx + "indexer.k_norm.weight", li, Layout::gamma, 0, 0, false); return true; }
        if (rest == "self_attn.indexer.q_layernorm.weight") { push(pfx + "indexer.q_norm.weight", li, Layout::gamma, 0, 0, false); return true; }
        if (rest == "self_attn.k_norm.weight")              { push(pfx + "attn_k_norm.weight",    li, Layout::gamma, 0, 0, false); return true; }
        if (rest == "self_attn.q_norm.weight")              { push(pfx + "attn_q_norm.weight",    li, Layout::gamma, 0, 0, false); return true; }
        if (rest == "self_attn.k_proj.weight")              { push(pfx + "attn_k.weight",         li, Layout::same); return true; }
        if (rest == "self_attn.v_proj.weight")              { push(pfx + "attn_v.weight",         li, Layout::same); return true; }
        if (rest == "self_attn.q_proj.weight")              { push(pfx + "attn_q.weight",         li, Layout::same); return true; }
        if (rest == "self_attn.o_proj.weight")              { push(pfx + "attn_output.weight",    li, Layout::same); return true; }
    }

    // PLE projection tensors on layer 1
    if (l == 1u) {
        if (rest == "ple.conv1d.weight")     { push(pfx + "ple_conv1d.weight",     li, Layout::conv,  0, 0, false); return true; }
        if (rest == "ple.key_proj.weight")   { push(pfx + "ple_key.weight",        li, Layout::same); return true; }
        if (rest == "ple.norm_conv.weight")  { push(pfx + "ple_norm_conv.weight",  li, Layout::gamma, 0, 0, false); return true; }
        if (rest == "ple.norm_key.weight")   { push(pfx + "ple_norm_key.weight",   li, Layout::gamma, 0, 0, false); return true; }
        if (rest == "ple.norm_query.weight") { push(pfx + "ple_norm_query.weight", li, Layout::gamma, 0, 0, false); return true; }
        if (rest == "ple.value_proj.weight") { push(pfx + "ple_value.weight",      li, Layout::same); return true; }
    }

    return false;
}

// ---- Exact 128-element block permutation helpers ----
// Every 128-row or 128-col block consists of 8 consecutive 16x16 FITQ 2.0 tiles and 4 sign uint32s.
// Since rot_in == rot_out == b_a8 == 128, permuting blocks of 128 commutes 100% BIT-EXACTLY with
// packed streams, s_row, in_signs, and out_signs.

// dst_blk -> src_blk mapping function: dst_block_src(dst_b) returns the source 128-block index.
inline void permute_packed_rows_128(
    const uint32_t* src_streams,
    const float* src_s_row,
    const uint32_t* src_out_signs, // may be nullptr
    uint32_t src_n,
    uint32_t k,
    uint32_t tile_words_W,
    uint32_t dst_row_offset, // source row start (e.g. 0 for q_proj, 512 for k_proj)
    uint32_t dst_n,          // output rows (multiple of 128)
    const uint32_t* dst_blk_to_src_blk, // length dst_n / 128; if nullptr, identity offset by dst_row_offset / 128
    uint32_t* dst_streams,
    float* dst_s_row,
    uint32_t* dst_out_signs) {
    require_q4(src_streams && src_s_row && dst_streams && dst_s_row, "null pointer in permute_packed_rows_128");
    require_q4((src_n % kBlock128) == 0u && (dst_n % kBlock128) == 0u && (dst_row_offset % kBlock128) == 0u,
               "row counts/offsets must be multiples of 128");
    require_q4(dst_row_offset + dst_n <= src_n, "row slice out of bounds");
    require_q4((k % 16u) == 0u && tile_words_W > 0u, "invalid k or tile_words_W");

    const uint32_t nt_src_total = src_n >> 4;
    const uint32_t nt_dst_total = dst_n >> 4;
    const uint32_t kt_total = k >> 4;
    const uint32_t n_blk_dst = dst_n / kBlock128;
    const uint32_t src_blk_base = dst_row_offset / kBlock128;
    const uint32_t n_blk_src = src_n / kBlock128;

    for (uint32_t db = 0; db < n_blk_dst; ++db) {
        const uint32_t sb = dst_blk_to_src_blk ? dst_blk_to_src_blk[db] : (src_blk_base + db);
        require_q4(sb < n_blk_src, "source row block out of range");
        std::memcpy(dst_s_row + size_t(db) * kBlock128,
                    src_s_row + size_t(sb) * kBlock128,
                    kBlock128 * sizeof(float));
        if (src_out_signs && dst_out_signs) {
            std::memcpy(dst_out_signs + size_t(db) * kSignWordsPer128,
                        src_out_signs + size_t(sb) * kSignWordsPer128,
                        kSignWordsPer128 * sizeof(uint32_t));
        }
    }

    const size_t block_copy_bytes = size_t(kTilesPer128) * tile_words_W * sizeof(uint32_t);
    for (uint32_t kt = 0; kt < kt_total; ++kt) {
        const uint32_t* s_row_ptr = src_streams + size_t(kt) * nt_src_total * tile_words_W;
        uint32_t* d_row_ptr = dst_streams + size_t(kt) * nt_dst_total * tile_words_W;
        for (uint32_t db = 0; db < n_blk_dst; ++db) {
            const uint32_t sb = dst_blk_to_src_blk ? dst_blk_to_src_blk[db] : (src_blk_base + db);
            std::memcpy(d_row_ptr + size_t(db) * kTilesPer128 * tile_words_W,
                        s_row_ptr + size_t(sb) * kTilesPer128 * tile_words_W,
                        block_copy_bytes);
        }
    }
}

inline void permute_plain8_rows_128(
    const uint8_t* src_u8,
    const float* src_s_row,
    const uint32_t* src_out_signs, // may be nullptr
    uint32_t src_n,
    uint32_t k,
    uint32_t dst_row_offset,
    uint32_t dst_n,
    const uint32_t* dst_blk_to_src_blk,
    uint8_t* dst_u8,
    float* dst_s_row,
    uint32_t* dst_out_signs) {
    require_q4(src_u8 && src_s_row && dst_u8 && dst_s_row, "null pointer in permute_plain8_rows_128");
    require_q4((src_n % kBlock128) == 0u && (dst_n % kBlock128) == 0u && (dst_row_offset % kBlock128) == 0u,
               "row counts/offsets must be multiples of 128");
    require_q4(dst_row_offset + dst_n <= src_n, "row slice out of bounds");

    const uint32_t n_blk_dst = dst_n / kBlock128;
    const uint32_t src_blk_base = dst_row_offset / kBlock128;
    const uint32_t n_blk_src = src_n / kBlock128;
    const size_t blk_bytes = size_t(kBlock128) * k;

    for (uint32_t db = 0; db < n_blk_dst; ++db) {
        const uint32_t sb = dst_blk_to_src_blk ? dst_blk_to_src_blk[db] : (src_blk_base + db);
        require_q4(sb < n_blk_src, "source row block out of range");
        std::memcpy(dst_u8 + size_t(db) * blk_bytes, src_u8 + size_t(sb) * blk_bytes, blk_bytes);
        std::memcpy(dst_s_row + size_t(db) * kBlock128, src_s_row + size_t(sb) * kBlock128, kBlock128 * sizeof(float));
        if (src_out_signs && dst_out_signs) {
            std::memcpy(dst_out_signs + size_t(db) * kSignWordsPer128,
                        src_out_signs + size_t(sb) * kSignWordsPer128,
                        kSignWordsPer128 * sizeof(uint32_t));
        }
    }
}

// Permutes input columns in 128-col blocks for packed tensors (e.g. ssm_out.weight [2048, 4096]).
// streams layout is [K/16, N/16, W]; permuting K in 128-col blocks permutes groups of 8 K-tiles.
inline void permute_packed_cols_128(
    const uint32_t* src_streams,
    const uint32_t* src_in_signs, // may be nullptr
    uint32_t n,
    uint32_t k,
    uint32_t tile_words_W,
    const uint32_t* dst_blk_to_src_blk, // length k / 128
    uint32_t* dst_streams,
    uint32_t* dst_in_signs) {
    require_q4(src_streams && dst_streams && dst_blk_to_src_blk, "null pointer in permute_packed_cols_128");
    require_q4((n % 16u) == 0u && (k % kBlock128) == 0u && tile_words_W > 0u, "invalid dims in permute_packed_cols_128");

    const uint32_t nt_total = n >> 4;
    const uint32_t k_blk = k / kBlock128;
    const size_t kblk_bytes = size_t(kTilesPer128) * nt_total * tile_words_W * sizeof(uint32_t);

    for (uint32_t db = 0; db < k_blk; ++db) {
        const uint32_t sb = dst_blk_to_src_blk[db];
        require_q4(sb < k_blk, "source col block out of range");
        std::memcpy(reinterpret_cast<uint8_t*>(dst_streams) + size_t(db) * kblk_bytes,
                    reinterpret_cast<const uint8_t*>(src_streams) + size_t(sb) * kblk_bytes,
                    kblk_bytes);
        if (src_in_signs && dst_in_signs) {
            std::memcpy(dst_in_signs + size_t(db) * kSignWordsPer128,
                        src_in_signs + size_t(sb) * kSignWordsPer128,
                        kSignWordsPer128 * sizeof(uint32_t));
        }
    }
}

inline void permute_plain8_cols_128(
    const uint8_t* src_u8,
    const uint32_t* src_in_signs, // may be nullptr
    uint32_t n,
    uint32_t k,
    const uint32_t* dst_blk_to_src_blk,
    uint8_t* dst_u8,
    uint32_t* dst_in_signs) {
    require_q4(src_u8 && dst_u8 && dst_blk_to_src_blk, "null pointer in permute_plain8_cols_128");
    require_q4((k % kBlock128) == 0u, "k must be multiple of 128");
    const uint32_t k_blk = k / kBlock128;
    for (uint32_t r = 0; r < n; ++r) {
        const uint8_t* sr = src_u8 + size_t(r) * k;
        uint8_t* dr = dst_u8 + size_t(r) * k;
        for (uint32_t db = 0; db < k_blk; ++db) {
            const uint32_t sb = dst_blk_to_src_blk[db];
            require_q4(sb < k_blk, "source col block out of range");
            std::memcpy(dr + size_t(db) * kBlock128, sr + size_t(sb) * kBlock128, kBlock128);
        }
    }
    if (src_in_signs && dst_in_signs) {
        for (uint32_t db = 0; db < k_blk; ++db) {
            const uint32_t sb = dst_blk_to_src_blk[db];
            std::memcpy(dst_in_signs + size_t(db) * kSignWordsPer128,
                        src_in_signs + size_t(sb) * kSignWordsPer128,
                        kSignWordsPer128 * sizeof(uint32_t));
        }
    }
}

// Build canonical Qwen4 head-permutation block map of length n / 128 for Layout::qkv, zhead, or columns.
inline std::vector<uint32_t> make_qwen4_blk_map(Layout lay, uint32_t dim) {
    require_q4((dim % kBlock128) == 0u, "dim must be multiple of 128");
    const uint32_t nb = dim / kBlock128;
    std::vector<uint32_t> map(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        if (lay == Layout::zhead || lay == Layout::columns) {
            require_q4(nb == 32u, "zhead/columns expects 4096 (32 blocks of 128)");
            map[b] = qwen4_head(b);
        } else if (lay == Layout::qkv) {
            require_q4(nb == 64u, "qkv expects 8192 (64 blocks of 128)");
            map[b] = (b >= 32u) ? (32u + qwen4_head(b - 32u)) : b;
        } else {
            map[b] = b;
        }
    }
    return map;
}

// Exact vector / matrix row permutation helpers (for BF16/F32 small tensors, ssm_conv1d, ssm_a, etc.).
inline std::vector<float> arrange_exact_f32(Layout lay, const uint16_t* bf16_src, uint32_t rows, uint32_t cols) {
    require_q4(bf16_src != nullptr, "null bf16_src");
    std::vector<float> out(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t sr = source_row(lay, r);
        require_q4(sr < rows, "source_row out of range");
        for (uint32_t c = 0; c < cols; ++c) {
            float v = bf16_to_f32_q4(bf16_src[size_t(sr) * cols + c]);
            if (lay == Layout::log_a) v = qwen4_ssm_a_from_alog(v);
            else if (lay == Layout::gamma) v = qwen4_gamma_plus1(v);
            out[size_t(r) * cols + c] = v;
        }
    }
    return out;
}

} // namespace haro::fitq2::qwen4

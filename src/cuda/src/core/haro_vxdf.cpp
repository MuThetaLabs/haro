// src/engine/src/core/haro_vxdf.cpp - Clean-room native VXDF v5 parser, lossless Q6_0->Q8_0 converter & T_OPT tree builder/verifier.
#include "haro/core/haro_vxdf.hpp"

#include <utility>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace haro::vxdf {
namespace {

uint32_t rd_u32(const uint8_t* p) { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }
uint64_t rd_u64(const uint8_t* p) { uint64_t v = 0; std::memcpy(&v, p, 8); return v; }
float    rd_f32(const uint8_t* p) { float    v = 0; std::memcpy(&v, p, 4); return v; }
double   rd_f64(const uint8_t* p) { double   v = 0; std::memcpy(&v, p, 8); return v; }

bool is_f16_finite(const uint8_t* p) {
    uint16_t bits = 0;
    std::memcpy(&bits, p, 2);
    return (bits & 0x7c00u) != 0x7c00u;
}

}  // namespace

const VxdfTensorEntry* VxdfV5File::find(const std::string& name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

bool parse_vxdf_v5_file(const std::string& path, VxdfV5File& out, std::string& err,
                        bool scan_finite, int64_t* out_nonfinite) {
    out = VxdfV5File{};
    out.path = path;
    if (out_nonfinite) *out_nonfinite = 0;

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "vxdf v5: cannot open " + path;
        return false;
    }
    const std::streamoff fsize_off = f.tellg();
    if (fsize_off < (std::streamoff) kVxdfHeaderBytes) {
        err = "vxdf v5: file smaller than 256-byte header";
        return false;
    }
    const uint64_t actual_sz = (uint64_t) fsize_off;
    f.seekg(0, std::ios::beg);

    uint8_t hdr[kVxdfHeaderBytes];
    if (!f.read(reinterpret_cast<char*>(hdr), kVxdfHeaderBytes)) {
        err = "vxdf v5: failed reading 256-byte header";
        return false;
    }

    // HEADER_STRUCT = "<4s17I2d4f4Q5B39s76x" (exact match to the VXDF encoder!)
    const uint32_t magic = rd_u32(hdr + 0);
    if (magic != kVxdfMagic) {
        err = "vxdf v5: bad magic (expected 'VXDF')";
        return false;
    }
    VxdfV5Config& c = out.cfg;
    c.version         = rd_u32(hdr + 4);
    c.header_bytes    = rd_u32(hdr + 8);
    c.flags           = rd_u32(hdr + 12);
    if (c.version != kVxdfVersion5 || c.header_bytes != kVxdfHeaderBytes) {
        err = "vxdf v5: unsupported version=" + std::to_string(c.version) +
              " header_bytes=" + std::to_string(c.header_bytes);
        return false;
    }
    c.hidden_size     = (int) rd_u32(hdr + 16);
    c.num_layers      = (int) rd_u32(hdr + 20);
    c.num_heads       = (int) rd_u32(hdr + 24);
    c.num_kv_heads    = (int) rd_u32(hdr + 28);
    c.head_dim        = (int) rd_u32(hdr + 32);
    c.ffn_size        = (int) rd_u32(hdr + 36);
    c.sliding_window  = (int) rd_u32(hdr + 40);
    c.conv_taps       = (int) rd_u32(hdr + 44);
    c.conv_group_size = (int) rd_u32(hdr + 48);
    const uint32_t n_t5 = rd_u32(hdr + 52);
    c.block_size      = (int) rd_u32(hdr + 56);
    c.full_vocab_size = (int) rd_u32(hdr + 60);
    c.mask_token_id   = (int) rd_u32(hdr + 64);
    const uint32_t n_tensors = rd_u32(hdr + 68);

    c.rope_theta        = rd_f64(hdr + 72);
    c.rms_norm_eps      = rd_f64(hdr + 80);
    c.output_multiplier = rd_f32(hdr + 88);
    c.cal_temp          = rd_f32(hdr + 92);
    c.gamma_branch      = rd_f32(hdr + 96);
    c.ent_blend         = rd_f32(hdr + 100);
    c.dir_off           = rd_u64(hdr + 104);
    c.dir_bytes         = rd_u64(hdr + 112);
    c.data_off          = rd_u64(hdr + 120);
    c.total_bytes       = rd_u64(hdr + 128);

    c.taps_5.clear();
    for (uint32_t i = 0; i < std::min<uint32_t>(n_t5, 5u); ++i) {
        c.taps_5.push_back((int) hdr[136 + i]);
    }
    char tag[40] = {};
    std::memcpy(tag, hdr + 141, 39);
    c.source_tag = std::string(tag);

    if (c.total_bytes != actual_sz) {
        err = "vxdf v5: file size mismatch actual=" + std::to_string(actual_sz) +
              " header=" + std::to_string(c.total_bytes);
        return false;
    }
    if (c.dir_off + c.dir_bytes > actual_sz || c.dir_bytes != (uint64_t) n_tensors * kVxdfEntryBytes) {
        err = "vxdf v5: invalid directory bounds";
        return false;
    }

    f.seekg((std::streamoff) c.dir_off, std::ios::beg);
    out.tensors.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; ++i) {
        uint8_t rec[kVxdfEntryBytes];
        if (!f.read(reinterpret_cast<char*>(rec), kVxdfEntryBytes)) {
            err = "vxdf v5: truncated directory entry " + std::to_string(i);
            return false;
        }
        // ENTRY_STRUCT = "<64s6I2Q24x"
        VxdfTensorEntry e;
        char nm[65] = {};
        std::memcpy(nm, rec, 64);
        e.name = std::string(nm);
        const uint32_t dt_raw = rd_u32(rec + 64);
        e.ndim = rd_u32(rec + 68);
        e.shape[0] = rd_u32(rec + 72);
        e.shape[1] = rd_u32(rec + 76);
        e.shape[2] = rd_u32(rec + 80);
        e.shape[3] = rd_u32(rec + 84);
        e.offset   = rd_u64(rec + 88);
        e.nbytes   = rd_u64(rec + 96);
        if (dt_raw > 3u || e.ndim == 0 || e.ndim > 4 || (e.offset % kVxdfAlign) != 0 || e.offset + e.nbytes > actual_sz) {
            err = "vxdf v5: invalid entry '" + e.name + "'";
            return false;
        }
        e.dtype = static_cast<DType>(dt_raw);
        out.tensors.push_back(std::move(e));
    }

    if (scan_finite) {
        int64_t nf = 0;
        std::vector<uint8_t> buf;
        for (const auto& t : out.tensors) {
            buf.resize((size_t) t.nbytes);
            f.seekg((std::streamoff) t.offset, std::ios::beg);
            if (!f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) t.nbytes)) {
                err = "vxdf v5: failed reading payload for " + t.name;
                return false;
            }
            if (t.dtype == DType::FP32) {
                const size_t n = (size_t) t.nbytes / 4;
                for (size_t k = 0; k < n; ++k) {
                    if (!std::isfinite(rd_f32(buf.data() + k * 4))) ++nf;
                }
            } else {
                const size_t blk_sz = (t.dtype == DType::Q8_0) ? 34u : (t.dtype == DType::Q6_0 ? 26u : 18u);
                const size_t nb = (size_t) t.nbytes / blk_sz;
                for (size_t b = 0; b < nb; ++b) {
                    if (!is_f16_finite(buf.data() + b * blk_sz)) ++nf;
                }
            }
        }
        if (out_nonfinite) *out_nonfinite = nf;
        if (nf > 0) {
            err = "vxdf v5: detected " + std::to_string(nf) + " non-finite values/scales";
            return false;
        }
    }
    return true;
}

void convert_q6_0_to_q8_0_exact(const uint8_t* src_q6, uint8_t* dst_q8, int64_t n_blocks) {
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* s = src_q6 + b * 26;
        uint8_t* d = dst_q8 + b * 34;
        // Identical FP16 block scale!
        d[0] = s[0];
        d[1] = s[1];
        const uint8_t* p_lo = s + 2;   // 16 bytes: lo4[0..15] | (lo4[16..31] << 4)
        const uint8_t* p_hi = s + 18;  //  8 bytes: hi2[0..7] | (hi2[8..15]<<2) | (hi2[16..23]<<4) | (hi2[24..31]<<6)
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo0 = p_lo[j] & 0x0Fu;
            const uint8_t lo1 = (p_lo[j] >> 4) & 0x0Fu;
            const uint8_t hi0 = (p_hi[j & 7] >> (2 * (j >> 3))) & 0x03u;
            const uint8_t hi1 = (p_hi[j & 7] >> (2 * ((j + 16) >> 3))) & 0x03u;
            const int8_t q0 = (int8_t) ((int) (lo0 | (hi0 << 4)) - 32);
            const int8_t q1 = (int8_t) ((int) (lo1 | (hi1 << 4)) - 32);
            d[2 + j]      = (uint8_t) q0;
            d[2 + j + 16] = (uint8_t) q1;
        }
    }
}

TreeMode env_vxdf_tree_mode() {
    static const TreeMode m = [] {
        const char* v = std::getenv("HARO_VXDF_MODE");
        if (!v || !v[0]) return TreeMode::ModeTOpt;
        if (std::strcmp(v, "L") == 0 || std::strcmp(v, "l") == 0) return TreeMode::ModeL;
        if (std::strcmp(v, "T1") == 0 || std::strcmp(v, "t1") == 0) return TreeMode::ModeT1;
        if (std::strcmp(v, "T_OPT") == 0 || std::strcmp(v, "t_opt") == 0 || std::strcmp(v, "TOPT") == 0 ||
            std::strcmp(v, "topt") == 0)
            return TreeMode::ModeTOpt;
        // a name this binary does not know used to fall back to T_OPT without a word ('s "topt_p1_c50"); the
        // fallback is unchanged, but it is now said once, so a config cannot claim a mode that does not run.
        std::fprintf(stderr, "haro vxdf: HARO_VXDF_MODE=%s is not a mode this binary knows (L, T1, T_OPT): running T_OPT\n", v);
        return TreeMode::ModeTOpt;
    }();
    return m;
}

bool env_vxdf_neural_t16() {
    static const bool v = [] {
        const char* e = std::getenv("HARO_VXDF_NEURAL_T16");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

int env_vxdf_tree_max() {
    static const int v = [] {
        const char* e = std::getenv("HARO_VXDF_TREE_MAX");
        if (!e || !e[0]) return env_vxdf_neural_t16() ? 16 : 8;
        return std::clamp(std::atoi(e), 1, kToptMaxNodes);
    }();
    return v;
}

bool env_vxdf_copy_ptr() {
    static const bool v = [] {
        const char* e = std::getenv("HARO_VXDF_COPY_PTR");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

bool env_vxdf_engram() {
    static const bool v = [] {
        const char* e = std::getenv("HARO_VXDF_ENGRAM");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

bool env_vxdf_adaptive_t16() {
    static const bool v = [] {
        const char* e = std::getenv("HARO_VXDF_ADAPTIVE_T16");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return v;
}

VxdfTreeSpec build_vxdf_tree(TreeMode mode, int32_t anchor_tok, int n_drafts,
                             const int32_t* tok1, const float* prob1,
                             const int32_t* tok2, const float* prob2,
                             const float* ent_pred,
                             float gamma_branch, float ent_blend, int max_nodes, const ToptPrice738* shadow) {
    VxdfTreeSpec tr{};
    if (shadow && shadow->result) *shadow->result=ToptDecision738{};
    const int cap = std::clamp(max_nodes, 1, kToptMaxNodes);
    const int nd = std::clamp(n_drafts, 0, cap - 1);

    tr.n_nodes = 1;
    tr.spine_len = 1;
    tr.token_id[0] = anchor_tok;
    tr.parent[0] = -1;
    tr.depth[0] = 0;
    tr.ancestor_mask[0] = 1u;
    tr.cum_prob[0] = 1.0f;
    tr.origin[0] = NodeOrigin::Anchor;
    for (int i = 0; i < kToptMaxNodes; ++i) tr.engram_bucket[i] = -1;

    if (nd == 0 || !tok1 || !prob1) return tr;
    // Invalid proposal mass cannot affect the anchor.
    const auto unit = [](float x) { return std::isfinite(x) && x >= 0.0f && x <= 1.0f; };
    for (int i = 0; i < nd; ++i) {
        if (!unit(prob1[i])) return tr;
        if (mode != TreeMode::ModeL && tok2 && prob2 && cap >= 3 &&
            (!unit(prob2[i]) || (ent_pred && !std::isfinite(ent_pred[i])))) return tr;
    }

    if (mode == TreeMode::ModeL || !tok2 || !prob2 || cap < 3) {
        for (int i = 0; i < nd; ++i) {
            const int idx = tr.n_nodes++;
            tr.spine_len = tr.n_nodes;
            tr.token_id[idx] = tok1[i];
            tr.parent[idx] = (int8_t) (idx - 1);
            tr.depth[idx] = (uint8_t) idx;
            tr.ancestor_mask[idx] = (uint16_t) (tr.ancestor_mask[idx - 1] | (1u << idx));
            tr.cum_prob[idx] = tr.cum_prob[idx - 1] * std::clamp(prob1[i], 1e-6f, 1.0f);
            tr.origin[idx] = NodeOrigin::NeuralDraft;
        }
        return tr;
    }

    // Effective per-slot primary & secondary probabilities:
    // With exact full-distribution LSE softmax, prob1 is already true calibrated survival probability!
    // Do NOT double-penalize eff_p1 with ent_blend (which prematurely truncated high-confidence math/coding chains);
    // apply ent_blend exclusively to branch-leaf weighting eff_p2!
    float eff_p1[kToptMaxNodes] = {};
    float eff_p2[kToptMaxNodes] = {};
    for (int i = 0; i < nd; ++i) {
        const float p1 = std::clamp(prob1[i], 1e-6f, 1.0f);
        const float remainder = 1.0f - p1;
        const float p2 = std::clamp(prob2[i], std::min(1e-6f, remainder), remainder);
        const float e = ent_pred ? std::clamp(ent_pred[i], 0.0f, 1.0f) : (1.0f - p1);
        eff_p1[i] = p1;
        eff_p2[i] = (tok2[i] != tok1[i]) ? std::clamp(p2 * (1.0f + ent_blend * e), 0.0f, 1.0f) : 0.0f;
    }

    if (mode == TreeMode::ModeT1) {
        // Spine of length min(nd, cap - 2) + 1 branch leaf at slot 0 if slot 0 has a viable alt candidate.
        const bool do_branch = (nd >= 1 && tok2[0] != tok1[0] && eff_p2[0] >= 0.05f && cap >= 3);
        const int sp_drafts = do_branch ? std::min(nd, cap - 2) : std::min(nd, cap - 1);
        for (int i = 0; i < sp_drafts; ++i) {
            const int idx = tr.n_nodes++;
            tr.spine_len = tr.n_nodes;
            tr.token_id[idx] = tok1[i];
            tr.parent[idx] = (int8_t) (idx - 1);
            tr.depth[idx] = (uint8_t) idx;
            tr.ancestor_mask[idx] = (uint16_t) (tr.ancestor_mask[idx - 1] | (1u << idx));
            tr.cum_prob[idx] = tr.cum_prob[idx - 1] * eff_p1[i];
            tr.origin[idx] = NodeOrigin::NeuralDraft;
        }
        if (do_branch && tr.n_nodes < cap) {
            const int idx = tr.n_nodes++;
            tr.token_id[idx] = tok2[0];
            tr.parent[idx] = 0;
            tr.depth[idx] = 1;
            tr.ancestor_mask[idx] = (uint16_t) (1u | (1u << idx));
            tr.cum_prob[idx] = eff_p2[0];
            tr.origin[idx] = NodeOrigin::NeuralDraft;
        }
        return tr;
    }

    // Mode T_OPT: Best-First expected-acceptance optimization over spine depth D in [0..nd] and leaf branches.
    // Calibrated T_OPT_trim (HARO_VXDF_CONF_TRIM=1 default ON, or HARO_VXDF_COST_TRIM=1):
    // Optimizes total node budget B in [1..cap] to maximize expected tokens/ms = (1 + E[acc]) / (base + slope * B)
    // using true exact full-distribution prob1/prob2 + entropy MLP! High-confidence math/coding runs T=6..8 trees;
    // uncertain prose/OCR automatically trims down to T=1..4 (~6-9 ms verify).
    float surv[kToptMaxNodes] = {};
    surv[0] = 1.0f;
    for (int i = 0; i < nd; ++i) surv[i + 1] = surv[i] * eff_p1[i];

    static const bool conf_trim = [] {
        if (const char* v = std::getenv("HARO_VXDF_CONF_TRIM"); v != nullptr && v[0] != '\0') {
            return v[0] != '0';
        }
        if (const char* v = std::getenv("HARO_VXDF_COST_TRIM"); v != nullptr && v[0] != '\0') {
            return v[0] != '0';
        }
        return true;   // default ON for calibrated full-vocab T_OPT_trim
    }();
    static const float trim_base = [] {
        if (const char* v = std::getenv("HARO_VXDF_TRIM_BASE"); v != nullptr && v[0] != '\0') {
            const float x = std::strtof(v, nullptr);
            if (x > 0.1f) return x;
        }
        return 7.5f;
    }();
    static const float trim_slope = [] {
        if (const char* v = std::getenv("HARO_VXDF_TRIM_SLOPE"); v != nullptr && v[0] != '\0') {
            const float x = std::strtof(v, nullptr);
            if (x >= 0.0f) return x;
        }
        return 1.05f;
    }();
    static const float trim_wide_pen = [] {
        if (const char* v = std::getenv("HARO_VXDF_TRIM_WIDE_PENALTY"); v != nullptr && v[0] != '\0') {
            const float x = std::strtof(v, nullptr);
            if (x >= 0.0f) return x;
        }
        return 0.0f;
    }();
    static const float trim_slope_wide = [] {
        if (const char* v = std::getenv("HARO_VXDF_TRIM_SLOPE_WIDE"); v != nullptr && v[0] != '\0') {
            const float x = std::strtof(v, nullptr);
            if (x >= 0.0f) return x;
        }
        return -1.0f;
    }();
    static const float chain_floor = [] {
        if (const char* v = std::getenv("HARO_VXDF_CONF_FLOOR"); v != nullptr && v[0] != '\0') {
            const float x = std::strtof(v, nullptr);
            if (x >= 0.0f && x <= 1.0f) return x;
        }
        return 0.0f;
    }();

    int best_sp_d = conf_trim ? 0 : nd;
    float best_score = conf_trim ? (1.0f / (trim_base + trim_slope * 1.0f)) : -1.0f;
    std::vector<int> best_leaves;
    // Observe the original enumeration only. S scales both the cost and
    // comparison margin, so reuse the production float decision exactly.
    const bool observe=shadow && shadow->result && (shadow->kv==4 || shadow->kv==5) &&
        conf_trim && cap<=8 && trim_base==7.5f && trim_slope==1.05f;
    const double intercept=observe && shadow->kv==5 ? 59501.0/3455.0 : 204273.0/11680.0;
    int picked=1, p_budget=1, p_rows=1;
    double p_score=1.0/(intercept+0.50);

    const int b_min = conf_trim ? 2 : cap;
    for (int budget = b_min; budget <= cap; ++budget) {
        float cost_ms = trim_base + trim_slope * (float) budget;
        if (budget > 8) {
            cost_ms += trim_wide_pen;
            if (trim_slope_wide >= 0.0f) {
                cost_ms = trim_base + trim_slope * 8.0f + trim_wide_pen + trim_slope_wide * (float) (budget - 8);
            }
        }
        const int sp_max = std::min(nd, budget - 1);
        for (int sp_d = 1; sp_d <= sp_max; ++sp_d) {
            if (chain_floor > 0.0f && surv[sp_d] < chain_floor) break;
            const int max_leaves = (budget - 1) - sp_d;
            float gain = 0.0f;
            for (int i = 0; i < sp_d; ++i) gain += surv[i + 1];

            std::vector<std::pair<float, int>> cands;
            for (int k = 0; k < sp_d; ++k) {
                if (eff_p2[k] > 0.0f && tok2[k] != tok1[k]) {
                    cands.push_back({surv[k] * eff_p2[k] * gamma_branch, k});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<int> chosen;
            for (int j = 0; j < max_leaves && j < (int) cands.size(); ++j) {
                gain += cands[(size_t) j].first;
                chosen.push_back(cands[(size_t) j].second);
            }
            const float score = conf_trim ? ((1.0f + gain) / cost_ms) : gain;
            if (observe) {
                const double shadow_score=(1.0+double(gain))/(intercept+0.50*budget);
                if (shadow_score>p_score+1e-6) {
                    p_score=shadow_score;
                    p_budget=budget;
                    p_rows=1+sp_d+int(chosen.size());
                }
            }
            if (score > best_score + 1e-6f) {
                picked=budget;
                best_score = score;
                best_sp_d = sp_d;
                best_leaves = std::move(chosen);
            }
        }
    }

    // Build contiguous spine 0 .. best_sp_d, then append chosen leaf branches sorted by parent index!
    for (int i = 0; i < best_sp_d; ++i) {
        const int idx = tr.n_nodes++;
        tr.spine_len = tr.n_nodes;
        tr.token_id[idx] = tok1[i];
        tr.parent[idx] = (int8_t) (idx - 1);
        tr.depth[idx] = (uint8_t) idx;
        tr.ancestor_mask[idx] = (uint16_t) (tr.ancestor_mask[idx - 1] | (1u << idx));
        tr.cum_prob[idx] = surv[i + 1];
        tr.origin[idx] = NodeOrigin::NeuralDraft;
    }
    std::sort(best_leaves.begin(), best_leaves.end());
    for (int pk : best_leaves) {
        if (tr.n_nodes >= cap) break;
        const int idx = tr.n_nodes++;
        tr.token_id[idx] = tok2[pk];
        tr.parent[idx] = (int8_t) pk;
        tr.depth[idx] = (uint8_t) (pk + 1);
        tr.ancestor_mask[idx] = (uint16_t) (tr.ancestor_mask[pk] | (1u << idx));
        tr.cum_prob[idx] = surv[pk] * eff_p2[pk];
        tr.origin[idx] = NodeOrigin::NeuralDraft;
    }
    if (observe) {
        const double z=shadow->kv==5 ? 12938.0/7845.0 : 229333.0/140226.0;
        *shadow->result={picked,int(tr.n_nodes),int(tr.spine_len),p_budget,p_rows,z*(7.5+1.05*picked)};
    }
    return tr;
}

ToptVerifyResult verify_vxdf_tree_greedy(const VxdfTreeSpec& tree, const int32_t* target_argmax) {
    ToptVerifyResult res{};
    if (tree.n_nodes <= 0 || !target_argmax) return res;

    int cur = 0;
    int path_len = 0;
    res.path_nodes[path_len++] = 0;
    res.spine_keep = 1;
    res.accepted_leaf = -1;

    while (true) {
        const int32_t want = target_argmax[cur];
        res.tokens[res.n_emitted++] = want;
        int match_child = -1;
        for (int i = cur + 1; i < tree.n_nodes; ++i) {
            if (tree.parent[i] == cur && tree.token_id[i] == want) {
                match_child = i;
                break;
            }
        }
        if (match_child < 0) break;
        ++res.n_accepted;
        cur = match_child;
        if (tree.origin[cur] == NodeOrigin::CopyPtr) ++res.copy_accepted;
        else if (tree.origin[cur] == NodeOrigin::Engram) ++res.engram_accepted;
        res.path_nodes[path_len++] = (int8_t) cur;
        if (cur < tree.spine_len) {
            res.spine_keep = cur + 1;
        } else {
            res.accepted_leaf = cur;
            // Leaves have no children, emit bonus token from target_argmax[cur] on next iteration!
        }
    }
    return res;
}

}  // namespace haro::vxdf

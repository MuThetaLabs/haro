#pragma once
// include/haro/core/haro_copy_engram.hpp
// Clean-room Zero-VRAM (< 0.08 ms CPU) M2 Context Copy Pointer + M1 Anti-Loop Engram-Draft
// integrated directly into Vortex-D v0.6's T=1..16 T_OPT hybrid tree verifier.
// Zero GPU VRAM allocation (0 B VRAM), 100% lossless greedy verification by target model.

#include "haro/core/haro_engram_table.hpp"
#include "haro/core/haro_vxdf.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace haro::vxdf {

inline uint64_t haro_mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline uint64_t haro_hash2(int32_t a, int32_t b) noexcept {
    const uint64_t u = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                       static_cast<uint64_t>(static_cast<uint32_t>(b));
    return haro_mix64(u);
}

inline uint64_t haro_hash3(int32_t a, int32_t b, int32_t c) noexcept {
    uint64_t h = haro_hash2(a, b);
    return haro_mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0xd6e8feb86659fd93ull));
}

/// Reject degenerate / cyclic phrases (e.g. a,a | a,b,a,b | a,b,c,a,b,c) so M1 Engram never induces loops.
inline bool is_cyclic_phrase(const int32_t* tok, int len) noexcept {
    if (!tok || len < 2) return true;
    bool all_same = true;
    for (int i = 1; i < len; ++i) {
        if (tok[i] != tok[0]) { all_same = false; break; }
    }
    if (all_same) return true;
    if (len >= 4) {
        for (int p = 1; p <= 2; ++p) {
            bool periodic = true;
            for (int i = p; i < len; ++i) {
                if (tok[i] != tok[i - p]) { periodic = false; break; }
            }
            if (periodic) return true;
        }
    }
    if (len >= 6) {
        bool p3 = true;
        for (int i = 3; i < len; ++i) {
            if (tok[i] != tok[i - 3]) { p3 = false; break; }
        }
        if (p3) return true;
    }
    return false;
}

// ============================================================================
// M2: Zero-VRAM O(1) Context Copy Pointer (rolling 3-gram + 2-gram suffix index)
// ============================================================================
class ContextCopyPointer {
public:
    static constexpr uint32_t kTab3Bits = 16;
    static constexpr uint32_t kTab3Size = 1u << kTab3Bits;
    static constexpr uint32_t kTab3Mask = kTab3Size - 1u;

    static constexpr uint32_t kTab2Bits = 16;
    static constexpr uint32_t kTab2Size = 1u << kTab2Bits;
    static constexpr uint32_t kTab2Mask = kTab2Size - 1u;

    struct Slot2 {
        int32_t pos0 = -1;  // most recent index i where (tok[i-1], tok[i]) occurred
        int32_t pos1 = -1;  // 2nd most recent
    };

    ContextCopyPointer() {
        tab3_.assign(kTab3Size, Slot2{});
        tab2_.assign(kTab2Size, Slot2{});
        tokens_.reserve(8192);
    }

    void clear() {
        std::fill(tab3_.begin(), tab3_.end(), Slot2{});
        std::fill(tab2_.begin(), tab2_.end(), Slot2{});
        tokens_.clear();
        consec_2g_miss_ = 0;
    }

    void reset(const int32_t* prompt_toks, size_t n) {
        clear();
        if (!prompt_toks || n == 0) return;
        tokens_.reserve(n + 2048);
        for (size_t i = 0; i < n; ++i) append(prompt_toks[i]);
    }

    void append(int32_t tok) {
        const int32_t idx = static_cast<int32_t>(tokens_.size());
        tokens_.push_back(tok);
        if (idx >= 1) {
            const uint32_t b2 = static_cast<uint32_t>(haro_hash2(tokens_[idx - 1], tok)) & kTab2Mask;
            Slot2& s2 = tab2_[b2];
            if (s2.pos0 != idx) {
                s2.pos1 = s2.pos0;
                s2.pos0 = idx;
            }
        }
        if (idx >= 2) {
            const uint32_t b3 = static_cast<uint32_t>(haro_hash3(tokens_[idx - 2], tokens_[idx - 1], tok)) & kTab3Mask;
            Slot2& s3 = tab3_[b3];
            if (s3.pos0 != idx) {
                s3.pos1 = s3.pos0;
                s3.pos0 = idx;
            }
        }
    }

    size_t size() const noexcept { return tokens_.size(); }
    const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

    void note_2gram_outcome(bool accepted) noexcept {
        if (accepted) consec_2g_miss_ = 0;
        else if (consec_2g_miss_ < 16) ++consec_2g_miss_;
    }

    /// Query O(1) exact suffix match ending at tail[tail_len - 1] (tail is NOT yet appended at end of tokens_,
    /// or may overlap with end of tokens_ if ignore_last_pos is set).
    /// Returns number of proposed continuation tokens in [0..max_out], plus exact match length in *out_match_len.
    int propose(const int32_t* tail, int tail_len, int max_out,
                int32_t* out_toks, int* out_match_len, bool allow_2gram = true) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (!tail || tail_len < 2 || max_out <= 0 || !out_toks || tokens_.size() < 3) return 0;

        const int32_t n = static_cast<int32_t>(tokens_.size());
        const int32_t t0 = tail[tail_len - 1];
        const int32_t t1 = tail[tail_len - 2];
        int best_pos = -1;
        int best_mlen = 0;

        auto eval_cand = [&](int32_t pos) {
            if (pos < 1 || pos >= n - 1) return;  // must have at least 1 continuation token after pos!
            if (tokens_[pos] != t0 || tokens_[pos - 1] != t1) return;
            int ml = 2;
            const int lim = std::min<int>({tail_len, pos + 1, 16});
            while (ml < lim && tokens_[pos - ml] == tail[tail_len - 1 - ml]) ++ml;
            // Prefer longer exact suffix match; break ties by most recent position.
            if (ml > best_mlen || (ml == best_mlen && pos > best_pos)) {
                best_mlen = ml;
                best_pos = pos;
            }
        };

        // 1. Check 3-gram table first (high precision!).
        if (tail_len >= 3) {
            const int32_t t2 = tail[tail_len - 3];
            const uint32_t b3 = static_cast<uint32_t>(haro_hash3(t2, t1, t0)) & kTab3Mask;
            const Slot2& s3 = tab3_[b3];
            if (s3.pos0 >= 2) eval_cand(s3.pos0);
            if (s3.pos1 >= 2) eval_cand(s3.pos1);
        }

        // 2. Fallback to 2-gram only if no 3-gram hit and 2-gram isn't in miss cooldown.
        if (best_pos < 0 && allow_2gram && consec_2g_miss_ < 4) {
            const uint32_t b2 = static_cast<uint32_t>(haro_hash2(t1, t0)) & kTab2Mask;
            const Slot2& s2 = tab2_[b2];
            if (s2.pos0 >= 1) eval_cand(s2.pos0);
            if (s2.pos1 >= 1) eval_cand(s2.pos1);
        }

        if (best_pos < 0) return 0;
        const int avail = std::min<int>(max_out, n - 1 - best_pos);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) {
            out_toks[i] = tokens_[best_pos + 1 + i];
        }
        if (out_match_len) *out_match_len = best_mlen;
        return avail;
    }

private:
    std::vector<int32_t> tokens_;
    std::vector<Slot2> tab3_;
    std::vector<Slot2> tab2_;
    int consec_2g_miss_ = 0;
};

// ============================================================================
// M1: Zero-VRAM O(1) Anti-Loop Engram-Draft (static public syntax + online miner + 2-reject/64-tok cooldown)
// ============================================================================
class AntiLoopEngramDraft {
public:
    static constexpr uint32_t kBits = 14;
    static constexpr uint32_t kSize = 1u << kBits;  // 16,384 buckets
    static constexpr uint32_t kMask = kSize - 1u;
    static constexpr int kMaxPhrase = 6;
    static constexpr int kRejectWindow = 32;
    static constexpr int kMuteDuration = 64;
    static constexpr int kRepeatCooldown = 64;

    struct Bucket {
        int32_t k0 = 0;
        int32_t k1 = 0;
        uint8_t len = 0;
        uint8_t hits = 0;     // >= 2 required for online-mined entries; static entries start at 255
        int32_t tok[kMaxPhrase] = {};
        int32_t rej_pos0 = -100000;
        int32_t rej_pos1 = -100000;
        int32_t mute_until = -1;
        int32_t last_acc_pos = -100000;
    };

    AntiLoopEngramDraft() {
        buckets_.assign(kSize, Bucket{});
        seed_static_table();
    }

    void reset_session() {
        std::fill(buckets_.begin(), buckets_.end(), Bucket{});
        seed_static_table();
        muted_skips_ = 0;
        cyclic_drops_ = 0;
    }

    void seed_static_table() {
        for (int i = 0; i < kEngramStaticCount; ++i) {
            const EngramStaticEntry& e = kEngramStaticTable[i];
            insert_entry(e.k0, e.k1, e.tok, e.len, /*is_static=*/true);
        }
    }

    bool insert_entry(int32_t k0, int32_t k1, const int32_t* cont, int len, bool is_static) {
        if (!cont || len < 2 || len > kMaxPhrase) return false;
        if (is_cyclic_phrase(cont, len)) {
            ++cyclic_drops_;
            return false;
        }
        const uint32_t idx = static_cast<uint32_t>(haro_hash2(k0, k1)) & kMask;
        Bucket& b = buckets_[idx];
        if (b.hits == 255 && !is_static) return false;  // never clobber curated static idiom
        if (b.len > 0 && b.k0 == k0 && b.k1 == k1) {
            // Same key: check if continuation matches prefix
            if (b.tok[0] == cont[0] && b.tok[1] == cont[1]) {
                if (b.hits < 254) ++b.hits;
                if (len > b.len) {
                    b.len = static_cast<uint8_t>(len);
                    for (int i = 0; i < len; ++i) b.tok[i] = cont[i];
                }
                return true;
            }
            if (is_static) {
                b.len = static_cast<uint8_t>(len);
                b.hits = 255;
                for (int i = 0; i < len; ++i) b.tok[i] = cont[i];
                return true;
            }
            // Online collision with different continuation: replace only if weak (hits <= 1)
            if (b.hits <= 1) {
                b.len = static_cast<uint8_t>(len);
                b.hits = 1;
                for (int i = 0; i < len; ++i) b.tok[i] = cont[i];
                return true;
            }
            return false;
        }
        b.k0 = k0;
        b.k1 = k1;
        b.len = static_cast<uint8_t>(len);
        b.hits = is_static ? 255 : 1;
        for (int i = 0; i < len; ++i) b.tok[i] = cont[i];
        b.rej_pos0 = -100000;
        b.rej_pos1 = -100000;
        b.mute_until = -1;
        b.last_acc_pos = -100000;
        return true;
    }

    /// Online mining: observe committed token stream to learn recurring non-cyclic 2..6-token idioms.
    void observe_stream(const int32_t* stream, size_t n) {
        if (!stream || n < 5) return;
        // Mine the suffix newly completed at the tail of `stream`.
        const size_t start = (n > 8) ? (n - 8) : 0;
        for (size_t i = start; i + 4 <= n; ++i) {
            const int len = static_cast<int>(std::min<size_t>(kMaxPhrase, n - (i + 2)));
            if (len >= 2) {
                insert_entry(stream[i], stream[i + 1], stream + i + 2, len, /*is_static=*/false);
            }
        }
    }

    /// O(1) Engram proposal with online anti-loop cooldown (2 rejects in 32 toks OR repeat within 64 toks -> muted!).
    int propose(int32_t k0, int32_t k1, int32_t cur_pos, int max_out,
                int32_t* out_toks, int32_t* out_bucket_id) noexcept {
        if (out_bucket_id) *out_bucket_id = -1;
        if (!out_toks || max_out <= 0) return 0;
        const uint32_t idx = static_cast<uint32_t>(haro_hash2(k0, k1)) & kMask;
        const Bucket& b = buckets_[idx];
        if (b.len < 2 || b.k0 != k0 || b.k1 != k1) return 0;
        if (b.hits < 2) return 0;  // online entries need >= 2 occurrences (static = 255)
        if (cur_pos < b.mute_until) {
            ++muted_skips_;
            return 0;
        }
        if (cur_pos - b.last_acc_pos <= kRepeatCooldown) {
            ++muted_skips_;
            return 0;
        }
        const int n = std::min<int>(max_out, static_cast<int>(b.len));
        for (int i = 0; i < n; ++i) out_toks[i] = b.tok[i];
        if (out_bucket_id) *out_bucket_id = static_cast<int32_t>(idx);
        return n;
    }

    void note_outcome(int32_t bucket_id, bool accepted, int32_t cur_pos) noexcept {
        if (bucket_id < 0 || static_cast<uint32_t>(bucket_id) >= kSize) return;
        Bucket& b = buckets_[static_cast<uint32_t>(bucket_id)];
        if (accepted) {
            b.last_acc_pos = cur_pos;
        } else {
            // Shift recent rejection window; if 2 rejections occurred within 32 tokens, auto-mute for 64 tokens!
            b.rej_pos1 = b.rej_pos0;
            b.rej_pos0 = cur_pos;
            if (b.rej_pos0 - b.rej_pos1 <= kRejectWindow) {
                b.mute_until = cur_pos + kMuteDuration;
            }
        }
    }

    int64_t muted_skips() const noexcept { return muted_skips_; }
    int64_t cyclic_drops() const noexcept { return cyclic_drops_; }

private:
    std::vector<Bucket> buckets_;
    int64_t muted_skips_ = 0;
    int64_t cyclic_drops_ = 0;
};

// ============================================================================
// Combined Zero-VRAM Copy-Pointer + Engram Controller & Hybrid T=1..16 Tree Builder
// ============================================================================
struct CopyEngramStats {
    int64_t copy_proposals = 0;
    int64_t engram_proposals = 0;
    int64_t copy_accepted = 0;
    int64_t engram_accepted = 0;
    int64_t total_draft_accepted = 0;
    int64_t max_accepted_1pass = 0;
    int64_t wide_t_windows = 0;     // windows with T > 8
};

struct CopyEngramState {
    bool copy_ptr_on = false;
    bool engram_on = false;
    bool adaptive_t16 = true;
    int tree_max = 8;
    ContextCopyPointer copy_ptr;
    AntiLoopEngramDraft engram;
    CopyEngramStats stats;

    void configure(bool cp, bool eg, int tmax, bool adapt_t16 = true) {
        copy_ptr_on = cp;
        engram_on = eg;
        adaptive_t16 = adapt_t16;
        tree_max = std::clamp(tmax, 1, kToptMaxNodes);
    }

    void reset(const int32_t* prompt_toks, size_t n) {
        stats = CopyEngramStats{};
        if (copy_ptr_on) copy_ptr.reset(prompt_toks, n);
        if (engram_on) {
            engram.reset_session();
            // Seed online engram patterns from prompt chunks (every 2 tokens up to 8K tail).
            if (prompt_toks && n >= 6) {
                const size_t begin = (n > 8192) ? (n - 8192) : 0;
                for (size_t i = begin; i + 4 <= n; ++i) {
                    const int len = static_cast<int>(std::min<size_t>(AntiLoopEngramDraft::kMaxPhrase, n - (i + 2)));
                    engram.insert_entry(prompt_toks[i], prompt_toks[i + 1], prompt_toks + i + 2, len, /*is_static=*/false);
                }
            }
        }
    }

    void append_committed(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        for (int i = 0; i < n; ++i) {
            if (copy_ptr_on) copy_ptr.append(toks[i]);
        }
        if (engram_on && copy_ptr_on && copy_ptr.size() >= 6) {
            engram.observe_stream(copy_ptr.tokens().data(), copy_ptr.tokens().size());
        }
    }

    void append_committed_with_history(const int32_t* committed_toks, int n,
                                       const int32_t* full_consumed, size_t full_n) {
        if (!committed_toks || n <= 0) return;
        if (copy_ptr_on) {
            for (int i = 0; i < n; ++i) copy_ptr.append(committed_toks[i]);
        }
        if (engram_on && full_consumed && full_n >= 6) {
            engram.observe_stream(full_consumed, full_n);
        }
    }
};

/// Augment Vortex-D v0.6's calibrated T<=8 tree (`base_tree`) with M2 Context Copy Pointer and M1 Anti-Loop Engram
/// up to `tree_max` (8, 12, or 16 nodes). Maintains exact spine-plus-leaves invariant and 0 B VRAM.
inline VxdfTreeSpec augment_vxdf_tree_with_copy_engram(
    CopyEngramState& ce,
    const VxdfTreeSpec& base_tree,
    const int32_t* consumed_toks, size_t n_consumed,
    int32_t anchor_tok,
    const int32_t* vx_tok1, const float* vx_prob1, int n_vx_drafts,
    int32_t cur_pos) {
    if (!ce.copy_ptr_on && !ce.engram_on) return base_tree;
    const int cap = std::clamp(ce.tree_max, 1, kToptMaxNodes);
    if (cap <= 1 || base_tree.n_nodes <= 0) return base_tree;

    // Build anchor tail [consumed[-15..], anchor_tok] (up to 16 tokens for exact suffix length check)
    int32_t tail[16];
    int tail_len = 0;
    const size_t keep_hist = std::min<size_t>(15, n_consumed);
    for (size_t i = 0; i < keep_hist; ++i) {
        tail[tail_len++] = consumed_toks[n_consumed - keep_hist + i];
    }
    tail[tail_len++] = anchor_tok;

    // Helper: check if (parent_idx, tok) already exists in a tree
    auto has_edge = [](const VxdfTreeSpec& t, int p_idx, int32_t tok) -> bool {
        for (int i = p_idx + 1; i < t.n_nodes; ++i) {
            if (t.parent[i] == p_idx && t.token_id[i] == tok) return true;
        }
        return false;
    };

    // Helper: add a 1-hop leaf at parent_idx in [0..spine_len-2]
    auto try_add_leaf = [&](VxdfTreeSpec& t, int p_idx, int32_t tok, NodeOrigin orig, int32_t ebkt, float prob) -> bool {
        if (t.n_nodes >= cap || p_idx < 0 || p_idx >= t.spine_len) return false;
        if (has_edge(t, p_idx, tok)) return false;
        const int idx = t.n_nodes++;
        t.token_id[idx] = tok;
        t.parent[idx] = static_cast<int8_t>(p_idx);
        t.depth[idx] = static_cast<uint8_t>(p_idx + 1);
        t.ancestor_mask[idx] = static_cast<uint16_t>(t.ancestor_mask[p_idx] | (1u << idx));
        t.cum_prob[idx] = prob;
        t.origin[idx] = orig;
        t.engram_bucket[idx] = ebkt;
        return true;
    };

    // 1. Query M2 Context Copy Pointer at anchor (require >= 4-gram exact match for high precision!)
    int32_t cp_toks[kToptMaxNodes] = {};
    int cp_match = 0;
    int cp_len = 0;
    if (ce.copy_ptr_on && tail_len >= 4) {
        cp_len = ce.copy_ptr.propose(tail, tail_len, cap - 1, cp_toks, &cp_match, /*allow_2gram=*/false);
        if (cp_match < 4) { cp_len = 0; cp_match = 0; }
    }

    // 2. Query M1 Anti-Loop Engram at anchor
    int32_t eg_toks[AntiLoopEngramDraft::kMaxPhrase] = {};
    int32_t eg_bkt = -1;
    int eg_len = 0;
    if (ce.engram_on && tail_len >= 2) {
        eg_len = ce.engram.propose(tail[tail_len - 2], tail[tail_len - 1], cur_pos,
                                   std::min<int>(cap - 1, AntiLoopEngramDraft::kMaxPhrase), eg_toks, &eg_bkt);
    }

    const int32_t vx0 = (n_vx_drafts > 0 && vx_tok1) ? vx_tok1[0] : -1;
    const int32_t vx1 = (n_vx_drafts > 1 && vx_tok1) ? vx_tok1[1] : -1;
    const float p0 = (n_vx_drafts > 0 && vx_prob1) ? vx_prob1[0] : 0.0f;

    VxdfTreeSpec out = base_tree;
    const bool base_had_branches = base_tree.has_branches();
    const int fast_cap = std::min<int>(cap, 8);  // fused n<=8 MoE + GDN regime on RTX 3090

    bool modified_spine = false;

    // Rule 1a (Linear-First Verbatim Copy Extension):
    // When M2 matches a >=4-gram verbatim context span AND agrees with Vortex-D's primary token 0:
    //   - Stay in fused T<=8 unless match >= 5 AND cp_len >= 8 (or match >= 4, cp_len >= 10, p0 >= 0.85),
    //     because on a 256-expert MoE T=9..16 reads ~1.8x more unique experts and only wins on long verbatim copies!
    //   - Emit a PURE LINEAR spine (0 tree leaves) so we keep split_attn, qsa_sidem, ple_post, and megaops_df2_overlap!
    if (cp_len >= 3 && cp_match >= 4 && vx0 >= 0 && cp_toks[0] == vx0) {
        int agree_len = 0;
        while (agree_len < cp_len && (agree_len + 1) < base_tree.spine_len &&
               base_tree.token_id[agree_len + 1] == cp_toks[agree_len]) {
            ++agree_len;
        }
        const bool allow_wide_t = (cap > 8) && (
            !ce.adaptive_t16 ||
            (cp_match >= 6 && cp_len >= 12 && agree_len >= 3) ||
            (cp_match >= 8 && cp_len >= 10 && agree_len >= 2)
        );
        const int eff_cap = allow_wide_t ? cap : fast_cap;
        const int target_spine_drafts = std::min<int>(eff_cap - 1, cp_len);
        // Only override when CopyPtr genuinely extends beyond Vortex-D's calibrated spine (or strong >=5-gram verbatim copy)!
        if (target_spine_drafts > base_tree.spine_len - 1 || (cp_match >= 5 && target_spine_drafts >= base_tree.spine_len)) {
            ++ce.stats.copy_proposals;
            out.n_nodes = 1;
            out.spine_len = 1;
            out.token_id[0] = anchor_tok;
            out.parent[0] = -1;
            out.depth[0] = 0;
            out.ancestor_mask[0] = 1u;
            out.cum_prob[0] = 1.0f;
            out.origin[0] = NodeOrigin::Anchor;
            out.engram_bucket[0] = -1;
            for (int i = 0; i < target_spine_drafts; ++i) {
                const int idx = out.n_nodes++;
                out.spine_len = out.n_nodes;
                out.token_id[idx] = cp_toks[i];
                out.parent[idx] = static_cast<int8_t>(idx - 1);
                out.depth[idx] = static_cast<uint8_t>(idx);
                out.ancestor_mask[idx] = static_cast<uint16_t>(out.ancestor_mask[idx - 1] | (1u << idx));
                const bool from_vx = (i < agree_len);
                out.cum_prob[idx] = from_vx ? base_tree.cum_prob[idx] : (out.cum_prob[idx - 1] * 0.92f);
                out.origin[idx] = from_vx ? NodeOrigin::NeuralDraft : NodeOrigin::CopyPtr;
                out.engram_bucket[idx] = -1;
            }
            modified_spine = true;
        }
    }
    // Rule 1b (Ultra-Strong >=6-gram Context Override when Vortex-D is uncertain):
    // Fires ONLY on genuine verbatim file/block copies (cp_match >= 6, cp_len >= 6, p0 < 0.65).
    else if (cp_len >= 6 && cp_match >= 6 && (vx0 < 0 || cp_toks[0] != vx0) && p0 < 0.65f && cap >= 4) {
        ++ce.stats.copy_proposals;
        const bool add_vx_leaf = (vx0 >= 0 && p0 >= 0.35f);
        const int eff_cap = (cap > 8 && (!ce.adaptive_t16 ? cp_len >= 8 : (cp_match >= 8 && cp_len >= 12))) ? cap : fast_cap;
        const int sp_drafts = std::min<int>(eff_cap - (add_vx_leaf ? 2 : 1), cp_len);
        out.n_nodes = 1;
        out.spine_len = 1;
        out.token_id[0] = anchor_tok;
        out.parent[0] = -1;
        out.depth[0] = 0;
        out.ancestor_mask[0] = 1u;
        out.cum_prob[0] = 1.0f;
        out.origin[0] = NodeOrigin::Anchor;
        out.engram_bucket[0] = -1;
        for (int i = 0; i < sp_drafts; ++i) {
            const int idx = out.n_nodes++;
            out.spine_len = out.n_nodes;
            out.token_id[idx] = cp_toks[i];
            out.parent[idx] = static_cast<int8_t>(idx - 1);
            out.depth[idx] = static_cast<uint8_t>(idx);
            out.ancestor_mask[idx] = static_cast<uint16_t>(out.ancestor_mask[idx - 1] | (1u << idx));
            out.cum_prob[idx] = out.cum_prob[idx - 1] * 0.90f;
            out.origin[idx] = NodeOrigin::CopyPtr;
            out.engram_bucket[idx] = -1;
        }
        if (add_vx_leaf) {
            try_add_leaf(out, 0, vx0, NodeOrigin::NeuralDraft, -1, p0);
        }
        modified_spine = true;
    }
    // Rule 1c (Zero-Cost Copy Leaf ONLY when base_tree ALREADY runs on tree path!):
    // Never converts a fast linear window into a slower run_tree() window.
    else if (base_had_branches && cp_len >= 2 && cp_match >= 4 && vx0 >= 0 && cp_toks[0] != vx0 && out.n_nodes < fast_cap) {
        if (try_add_leaf(out, 0, cp_toks[0], NodeOrigin::CopyPtr, -1, 0.30f)) {
            ++ce.stats.copy_proposals;
        }
    }

    // Rule 2 (High-Confidence Spine-Tip Copy Extension -> T=12..16 pure linear!):
    // Fires ONLY when base_tree is already linear, has high survival prob >= 0.60 at spine tip (len >= 5),
    // and the spine tip hits a >=5-gram verbatim context match with >=4 continuation tokens!
    if (ce.copy_ptr_on && !modified_spine && !out.has_branches() && cap > 8 &&
        out.spine_len >= 5 && out.spine_len < cap && out.cum_prob[out.spine_len - 1] >= 0.60f) {
        int32_t tip_tail[16];
        int tt_len = 0;
        const int take_h = std::min<int>(std::max(0, 16 - out.spine_len), static_cast<int>(n_consumed));
        for (int i = 0; i < take_h; ++i) {
            tip_tail[tt_len++] = consumed_toks[n_consumed - static_cast<size_t>(take_h) + static_cast<size_t>(i)];
        }
        for (int i = 0; i < out.spine_len && tt_len < 16; ++i) {
            tip_tail[tt_len++] = out.token_id[i];
        }
        int32_t tip_cp[kToptMaxNodes] = {};
        int tip_match = 0;
        const int room = cap - out.spine_len;
        const int tip_n = ce.copy_ptr.propose(tip_tail, tt_len, room, tip_cp, &tip_match, /*allow_2gram=*/false);
        const int need_tip_n = ce.adaptive_t16 ? 6 : 4;
        const int need_tip_m = ce.adaptive_t16 ? 7 : 5;
        const float need_tip_p = ce.adaptive_t16 ? 0.80f : 0.60f;
        if (tip_n >= need_tip_n && tip_match >= need_tip_m && out.cum_prob[out.spine_len - 1] >= need_tip_p) {
            ++ce.stats.copy_proposals;
            for (int i = 0; i < tip_n && out.n_nodes < cap; ++i) {
                const int idx = out.n_nodes++;
                out.spine_len = out.n_nodes;
                out.token_id[idx] = tip_cp[i];
                out.parent[idx] = static_cast<int8_t>(idx - 1);
                out.depth[idx] = static_cast<uint8_t>(idx);
                out.ancestor_mask[idx] = static_cast<uint16_t>(out.ancestor_mask[idx - 1] | (1u << idx));
                out.cum_prob[idx] = out.cum_prob[idx - 1] * 0.90f;
                out.origin[idx] = NodeOrigin::CopyPtr;
                out.engram_bucket[idx] = -1;
            }
            modified_spine = true;
        }
    }

    // Rule 3 (Agreement-Gated Zero-Penalty M1 Anti-Loop Engram):
    //   - Linear spine extension ONLY when BOTH Vortex-D AND Engram independently agree on the first 2 tokens
    //     (vx0 == eg[0] && vx1 == eg[1]); with HARO_FUSED_N16=1 + ADAPTIVE_T16=1 allow up to min(cap, 12) when eg_len >= 4!
    //   - 1-hop Engram leaf ONLY when out.has_branches() is ALREADY true AND Vortex-D is uncertain (p0 < 0.50).
    if (ce.engram_on && eg_len >= 3 && eg_bkt >= 0) {
        const int eg_cap = (cap > 8 && eg_len >= 4 && !ce.adaptive_t16) ? std::min<int>(cap, 12) : fast_cap;
        if (!modified_spine && !out.has_branches() && vx0 >= 0 && vx1 >= 0 &&
            eg_toks[0] == vx0 && eg_toks[1] == vx1 && (1 + eg_len) > out.spine_len && out.spine_len < eg_cap) {
            int agree = 0;
            while (agree < eg_len && (agree + 1) < out.spine_len && out.token_id[agree + 1] == eg_toks[agree]) ++agree;
            if (agree == out.spine_len - 1) {
                ++ce.stats.engram_proposals;
                for (int i = agree; i < eg_len && out.n_nodes < eg_cap; ++i) {
                    const int idx = out.n_nodes++;
                    out.spine_len = out.n_nodes;
                    out.token_id[idx] = eg_toks[i];
                    out.parent[idx] = static_cast<int8_t>(idx - 1);
                    out.depth[idx] = static_cast<uint8_t>(idx);
                    out.ancestor_mask[idx] = static_cast<uint16_t>(out.ancestor_mask[idx - 1] | (1u << idx));
                    out.cum_prob[idx] = out.cum_prob[idx - 1] * 0.85f;
                    out.origin[idx] = NodeOrigin::Engram;
                    out.engram_bucket[idx] = eg_bkt;
                }
            }
        } else if (out.has_branches() && p0 < 0.50f && eg_toks[0] != out.token_id[1] && out.n_nodes < fast_cap) {
            if (try_add_leaf(out, 0, eg_toks[0], NodeOrigin::Engram, eg_bkt, 0.25f)) {
                ++ce.stats.engram_proposals;
            }
        }
    }

    return out;
}

/// Update online anti-loop Engram cooldown + Zero-FLOP token share telemetry after greedy tree/linear verification.
inline void note_vxdf_copy_engram_outcome(CopyEngramState& ce, const VxdfTreeSpec& tree,
                                          const ToptVerifyResult& vr, int32_t cur_pos) noexcept {
    ce.stats.total_draft_accepted += vr.n_accepted;
    ce.stats.copy_accepted += vr.copy_accepted;
    ce.stats.engram_accepted += vr.engram_accepted;
    if (vr.n_accepted > ce.stats.max_accepted_1pass) ce.stats.max_accepted_1pass = vr.n_accepted;
    if (tree.n_nodes > 8) ++ce.stats.wide_t_windows;

    if (!ce.engram_on) return;
    // Mark which nodes were accepted
    bool acc_mask[kToptMaxNodes] = {};
    for (int i = 0; i <= vr.n_accepted && i < kToptMaxNodes; ++i) {
        const int ni = vr.path_nodes[i];
        if (ni >= 0 && ni < kToptMaxNodes) acc_mask[ni] = true;
    }
    // Deduplicate bucket notifications per step (avoid double-counting same bucket across multiple tokens in one phrase)
    int32_t seen_bkt[kToptMaxNodes];
    bool seen_acc[kToptMaxNodes];
    int n_seen = 0;
    for (int i = 1; i < tree.n_nodes; ++i) {
        if (tree.origin[i] != NodeOrigin::Engram || tree.engram_bucket[i] < 0) continue;
        const int32_t b = tree.engram_bucket[i];
        int slot = -1;
        for (int j = 0; j < n_seen; ++j) {
            if (seen_bkt[j] == b) { slot = j; break; }
        }
        if (slot < 0) {
            slot = n_seen++;
            seen_bkt[slot] = b;
            seen_acc[slot] = acc_mask[i];
        } else if (acc_mask[i]) {
            seen_acc[slot] = true;
        }
    }
    for (int j = 0; j < n_seen; ++j) {
        ce.engram.note_outcome(seen_bkt[j], seen_acc[j], cur_pos);
    }
}

}  // namespace haro::vxdf

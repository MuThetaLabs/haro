#pragma once

// (M2 + M1): Zero-VRAM Rolling Suffix Hash Context Copy Pointer + Anti-Loop Engram Engine
// Ported from to Apple M4 Metal haro-server (+0 B GPU/Metal VRAM, < 0.05 ms/query).
//   - M2 Copy Pointer:
//       * >= 5-gram exact match + continuation len >= 8 (non-cyclic) -> pure linear spine up to T=tree_max (9..16, max_acc up to 15)
//       * >= 4-gram exact match -> linear draft capped at T<=8 (up to 7 draft tokens)
//   - M1 Anti-Loop Engram:
//       * Disjoint public coding/JSON/math idioms + cyclic filter + 2-reject/32-tok mute + 64-tok repeat cooldown

#include "haro_engram_table.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <vector>

enum haro_zero_flop_source : uint8_t {
    HARO_ZF_NONE     = 0,
    HARO_ZF_COPY_PTR = 1,
    HARO_ZF_ENGRAM   = 2,
};

struct haro_copy_engram_config {
    bool    copy_ptr_enabled = false;
    bool    engram_enabled   = false;
    bool    aimd_enabled     = true;
    int32_t tree_max         = 8;   // Total verify batch size T (4..256 -> up to T-1 draft tokens)
    int32_t self_match_max_t = -1;  // -1= legacy, 0=block output self-matches (prompt-only), >0=cap self-match len
};

struct haro_copy_engram_stats {
    uint64_t queries             = 0;
    uint64_t copy_ptr_hits       = 0;
    uint64_t copy_ptr_t16_hits   = 0; // >= 5-gram + len >= 8 spine hits (>7 draft tokens)
    uint64_t copy_ptr_wide_hits  = 0; // wide AIMD spine hits (>15 draft tokens)
    uint64_t self_match_blocked  = 0; // output self-matches suppressed/capped
    uint64_t engram_hits         = 0;
    uint64_t zf_draft_tokens     = 0;
    uint64_t zf_accepted_tokens  = 0;
    uint64_t neural_draft_steps  = 0;
    uint64_t neural_draft_tokens = 0;
    uint64_t neural_acc_tokens   = 0;
    uint64_t total_accept_calls  = 0;
    uint32_t max_acc_in_1_pass   = 0;
    uint32_t max_aimd_win        = 0;
    double   query_time_us       = 0.0;
    double   neural_draft_ms     = 0.0;
};

class haro_copy_engram_engine {
public:
    // Fixed power-of-two open-addressed suffix hash tables per sequence (CPU RAM only, 0 B Metal VRAM!)
    static constexpr uint32_t HASH_BITS = 16;
    static constexpr uint32_t HASH_SIZE = 1u << HASH_BITS;
    static constexpr uint32_t HASH_MASK = HASH_SIZE - 1u;
    static constexpr int32_t  EMPTY_POS = -1;

    void init(const haro_copy_engram_config & cfg, uint32_t n_seq, const llama_vocab * vocab) {
        cfg_ = cfg;
        cfg_.tree_max = std::clamp(cfg_.tree_max, 4, 256);
        n_seq_ = std::max<uint32_t>(1, n_seq);
        seqs_.clear();
        seqs_.resize(n_seq_);
        const int32_t init_win = cfg_.aimd_enabled ? std::min<int32_t>(max_draft_tokens(), 15) : max_draft_tokens();
        for (auto & s : seqs_) {
            s.tab4.assign(HASH_SIZE, EMPTY_POS);
            s.tab5.assign(HASH_SIZE, EMPTY_POS);
            s.hist.reserve(4096);
            s.aimd_win = init_win;
            s.last_draft_len = 0;
        }
        if (cfg_.engram_enabled) {
            engram_.init_from_vocab(vocab, n_seq_);
        } else {
            engram_.clear();
        }
        reset_stats();
    }

    haro_anti_loop_engram & engram() { return engram_; }
    const haro_anti_loop_engram & engram() const { return engram_; }
    const haro_copy_engram_config & config() const { return cfg_; }
    const haro_copy_engram_stats  & stats()  const { return stats_; }

    int32_t max_draft_tokens() const {
        return std::max<int32_t>(1, cfg_.tree_max - 1);
    }

    void reset_stats() {
        stats_ = haro_copy_engram_stats{};
    }

    void begin_seq(llama_seq_id seq_id, const std::vector<llama_token> & prompt) {
        if (seq_id < 0 || (size_t) seq_id >= seqs_.size()) return;
        auto & s = seqs_[(size_t) seq_id];
        s.hist.clear();
        std::fill(s.tab4.begin(), s.tab4.end(), EMPTY_POS);
        std::fill(s.tab5.begin(), s.tab5.end(), EMPTY_POS);
        s.indexed_len    = 0;
        s.prompt_len     = prompt.size();
        s.last_source    = HARO_ZF_NONE;
        s.cooldown       = 0;
        s.last_draft_len = 0;
        s.aimd_win       = cfg_.aimd_enabled ? std::min<int32_t>(max_draft_tokens(), 15) : max_draft_tokens();
        if (cfg_.engram_enabled) {
            engram_.reset_seq(seq_id);
        }
        if (cfg_.copy_ptr_enabled || cfg_.engram_enabled) {
            ingest_full(s, prompt);
        }
    }

    void ingest_delta(llama_seq_id seq_id, const std::vector<llama_token> & prompt, llama_token id_last) {
        if (seq_id < 0 || (size_t) seq_id >= seqs_.size()) return;
        auto & s = seqs_[(size_t) seq_id];

        // If prompt shrank or diverged (new request on same slot), rebuild cleanly
        if (prompt.size() < s.hist.size()) {
            begin_seq(seq_id, prompt);
        } else if (s.hist.size() >= 4 && prompt.size() >= s.hist.size()) {
            const size_t chk = s.hist.size() - 1;
            if (prompt[chk] != s.hist[chk] || prompt[0] != s.hist[0]) {
                begin_seq(seq_id, prompt);
            }
        }

        // Append newly committed tokens from prompt
        if (prompt.size() > s.hist.size()) {
            const size_t old_sz = s.hist.size();
            s.hist.insert(s.hist.end(), prompt.begin() + (ptrdiff_t) old_sz, prompt.end());
            index_range(s, old_sz);
        }

        // Ensure id_last is appended if not already the tail of prompt
        if (s.hist.empty() || s.hist.back() != id_last) {
            const size_t old_sz = s.hist.size();
            s.hist.push_back(id_last);
            index_range(s, old_sz);
        }
    }

    // Main zero-VRAM query: tries M2 Context Copy Pointer first, then M1 Anti-Loop Engram.
    // Returns HARO_ZF_COPY_PTR, HARO_ZF_ENGRAM, or HARO_ZF_NONE.
    haro_zero_flop_source query(
            llama_seq_id seq_id,
            int32_t max_allowed_draft,
            std::vector<llama_token> & out_draft) {
        out_draft.clear();
        if (!cfg_.copy_ptr_enabled && !cfg_.engram_enabled) return HARO_ZF_NONE;
        if (seq_id < 0 || (size_t) seq_id >= seqs_.size()) return HARO_ZF_NONE;

        const auto t0 = std::chrono::steady_clock::now();
        auto & s = seqs_[(size_t) seq_id];
        s.last_source = HARO_ZF_NONE;
        ++stats_.queries;

        const int32_t cap_global = std::min(max_allowed_draft, max_draft_tokens());
        if (cap_global < 2) {
            record_query_us(t0);
            return HARO_ZF_NONE;
        }

        if (s.cooldown > 0) {
            --s.cooldown;
        } else if (cfg_.copy_ptr_enabled && s.hist.size() >= 6) {
            if (lookup_copy_ptr(s, cap_global, out_draft)) {
                s.last_source    = HARO_ZF_COPY_PTR;
                s.last_draft_len = (int32_t) out_draft.size();
                ++stats_.copy_ptr_hits;
                if (out_draft.size() > 7) {
                    ++stats_.copy_ptr_t16_hits;
                }
                if (out_draft.size() > 15) {
                    ++stats_.copy_ptr_wide_hits;
                }
                if ((uint32_t) s.aimd_win > stats_.max_aimd_win) {
                    stats_.max_aimd_win = (uint32_t) s.aimd_win;
                }
                stats_.zf_draft_tokens += out_draft.size();
                record_query_us(t0);
                return HARO_ZF_COPY_PTR;
            }
        }

        if (cfg_.engram_enabled && s.hist.size() >= 2) {
            const int32_t eng_cap = std::min<int32_t>(cap_global, 7);
            const int32_t cur_pos = (int32_t) s.hist.size();
            if (engram_.lookup(seq_id, s.hist, cur_pos, eng_cap, out_draft) >= 0) {
                s.last_source = HARO_ZF_ENGRAM;
                ++stats_.engram_hits;
                stats_.zf_draft_tokens += out_draft.size();
                record_query_us(t0);
                return HARO_ZF_ENGRAM;
            }
        }

        record_query_us(t0);
        return HARO_ZF_NONE;
    }

    void record_neural_draft(size_t n_draft_toks, double elapsed_ms) {
        ++stats_.neural_draft_steps;
        stats_.neural_draft_tokens += n_draft_toks;
        stats_.neural_draft_ms     += elapsed_ms;
    }

    void on_accept(llama_seq_id seq_id, uint16_t n_accepted) {
        if (seq_id < 0 || (size_t) seq_id >= seqs_.size()) return;
        auto & s = seqs_[(size_t) seq_id];
        ++stats_.total_accept_calls;
        if (n_accepted > stats_.max_acc_in_1_pass) {
            stats_.max_acc_in_1_pass = n_accepted;
        }
        const int32_t cur_pos = (int32_t) s.hist.size();
        if (s.last_source == HARO_ZF_COPY_PTR) {
            stats_.zf_accepted_tokens += n_accepted;
            if (cfg_.aimd_enabled && max_draft_tokens() > 15) {
                const int32_t dlen = std::max<int32_t>(1, s.last_draft_len);
                if ((int32_t) n_accepted * 4 >= dlen * 3) {
                    // Strong hit (>= 75% accepted): fast exponential ramp up to max_draft_tokens() (15 -> 31 -> 63 -> 127 -> 255)
                    const int32_t next_w = std::max<int32_t>(s.aimd_win * 2 + 1, s.aimd_win + 16);
                    s.aimd_win = std::min<int32_t>(max_draft_tokens(), next_w);
                } else if ((int32_t) n_accepted * 2 >= dlen) {
                    // Moderate hit (50-74% accepted): additive increase
                    s.aimd_win = std::min<int32_t>(max_draft_tokens(), s.aimd_win + 8);
                } else {
                    // Divergence (< 50% accepted): multiplicative decrease to avoid wasted wide verify/replay
                    s.aimd_win = std::max<int32_t>(7, s.aimd_win / 2);
                }
                if ((uint32_t) s.aimd_win > stats_.max_aimd_win) {
                    stats_.max_aimd_win = (uint32_t) s.aimd_win;
                }
            }
            if (n_accepted < 2) {
                s.cooldown = 4;
            } else {
                s.cooldown = 0;
            }
            s.last_draft_len = 0;
        } else if (s.last_source == HARO_ZF_ENGRAM) {
            stats_.zf_accepted_tokens += n_accepted;
            engram_.on_accept(seq_id, n_accepted, cur_pos);
        } else {
            stats_.neural_acc_tokens += n_accepted;
        }
        s.last_source = HARO_ZF_NONE;
    }

    double zero_flop_token_share_pct() const {
        const uint64_t tot_acc = stats_.zf_accepted_tokens + stats_.neural_acc_tokens;
        if (tot_acc == 0) return 0.0;
        return 100.0 * (double) stats_.zf_accepted_tokens / (double) tot_acc;
    }

    double avg_tau() const {
        if (stats_.total_accept_calls == 0) return 1.0;
        const uint64_t tot_acc = stats_.zf_accepted_tokens + stats_.neural_acc_tokens;
        return 1.0 + (double) tot_acc / (double) stats_.total_accept_calls;
    }

    double avg_query_us() const {
        return stats_.queries > 0 ? (stats_.query_time_us / (double) stats_.queries) : 0.0;
    }

private:
    struct seq_ctx {
        std::vector<llama_token> hist;
        std::vector<int32_t>     tab4; // maps hash(hist[pos-4..pos-1]) -> pos (index of first continuation token)
        std::vector<int32_t>     tab5; // maps hash(hist[pos-5..pos-1]) -> pos
        size_t                   indexed_len    = 0;
        size_t                   prompt_len     = 0;
        haro_zero_flop_source    last_source    = HARO_ZF_NONE;
        int32_t                  cooldown       = 0;
        int32_t                  aimd_win       = 15;
        int32_t                  last_draft_len = 0;
    };

    static inline uint32_t hash4(const llama_token * p) {
        uint64_t h = haro_anti_loop_engram::hash_ngram(p, 4);
        return (uint32_t) (h ^ (h >> 32)) & HASH_MASK;
    }

    static inline uint32_t hash5(const llama_token * p) {
        uint64_t h = haro_anti_loop_engram::hash_ngram(p, 5);
        return (uint32_t) (h ^ (h >> 32)) & HASH_MASK;
    }

    void ingest_full(seq_ctx & s, const std::vector<llama_token> & toks) {
        s.hist = toks;
        index_range(s, 0);
    }

    void index_range(seq_ctx & s, size_t /*from*/) {
        // Index all n-grams ending strictly before the current tail so we always have >= 1 continuation token
        const size_t n = s.hist.size();
        // Keep a 1-token lag so the current suffix doesn't overwrite its own prior match!
        size_t limit = (n > 1) ? (n - 1) : 0;
        // When HARO_SUFFIX_SELF_MATCH_MAX_T=0, freeze index at prompt_len so generated tokens
        // never create false self-matches AND never overwrite prompt-context copy-pointer entries!
        if (cfg_.self_match_max_t == 0 && s.prompt_len > 0) {
            limit = std::min(limit, s.prompt_len);
        }
        while (s.indexed_len < limit) {
            const size_t pos = s.indexed_len; // continuation starts at pos
            if (pos >= 4) {
                s.tab4[hash4(&s.hist[pos - 4])] = (int32_t) pos;
            }
            if (pos >= 5) {
                s.tab5[hash5(&s.hist[pos - 5])] = (int32_t) pos;
            }
            ++s.indexed_len;
        }
    }

    // For wide copy-ptr spans (up to 255 tokens), truncate right before any pathological 3-repeat cycle
    // instead of discarding an entire long verbatim code block.
    static size_t safe_noncyclic_prefix_len(const std::vector<llama_token> & tail, const std::vector<llama_token> & cand) {
        if (cand.empty()) return 0;
        const size_t tkeep = std::min<size_t>(tail.size(), 9);
        std::vector<llama_token> seq;
        seq.reserve(tkeep + cand.size());
        if (tkeep > 0) {
            seq.insert(seq.end(), tail.end() - (ptrdiff_t) tkeep, tail.end());
        }
        seq.insert(seq.end(), cand.begin(), cand.end());
        for (size_t i = tkeep; i < seq.size(); ++i) {
            const bool p1 = (i >= 3 && seq[i] == seq[i - 1] && seq[i - 1] == seq[i - 2] && seq[i - 2] == seq[i - 3]); // 4 identical tokens
            const bool p2 = (i >= 5 && seq[i] == seq[i - 2] && seq[i - 1] == seq[i - 3] && seq[i - 2] == seq[i - 4] && seq[i - 3] == seq[i - 5]); // 3x ab
            const bool p3 = (i >= 8 && seq[i] == seq[i - 3] && seq[i - 1] == seq[i - 4] && seq[i - 2] == seq[i - 5] &&
                             seq[i - 3] == seq[i - 6] && seq[i - 4] == seq[i - 7] && seq[i - 5] == seq[i - 8]); // 3x abc
            if (p1 || p2 || p3) {
                return i - tkeep;
            }
        }
        return cand.size();
    }

    bool lookup_copy_ptr(const seq_ctx & s, int32_t cap_global, std::vector<llama_token> & out) {
        const size_t n = s.hist.size();

        // 1) Wide linear spine / Suffix-AIMD path for T = 9..256: requires >= 5-gram exact match AND >= 8 continuation tokens
        if (cfg_.tree_max > 8 && cap_global > 7 && n >= 7) {
            const int32_t pos5 = s.tab5[hash5(&s.hist[n - 5])];
            if (pos5 >= 5 && (size_t) pos5 + 8 <= n - 1) {
                const bool is_self = (s.prompt_len > 0 && (size_t) pos5 >= s.prompt_len);
                if (is_self && cfg_.self_match_max_t == 0) {
                    ++stats_.self_match_blocked;
                } else {
                    bool eq5 = true;
                    for (size_t k = 0; k < 5; ++k) {
                        if (s.hist[(size_t) pos5 - 5 + k] != s.hist[n - 5 + k]) { eq5 = false; break; }
                    }
                    if (eq5) {
                        const size_t avail = (n - 1) - (size_t) pos5;
                        int32_t eff_cap = cfg_.aimd_enabled ? std::min<int32_t>(cap_global, std::max<int32_t>(8, s.aimd_win)) : cap_global;
                        if (is_self && cfg_.self_match_max_t > 0) {
                            eff_cap = std::min<int32_t>(eff_cap, cfg_.self_match_max_t);
                            ++stats_.self_match_blocked;
                        }
                        const size_t take  = std::min<size_t>(avail, (size_t) eff_cap);
                        if (take >= 8) {
                            std::vector<llama_token> cand(s.hist.begin() + pos5, s.hist.begin() + pos5 + (ptrdiff_t) take);
                            const size_t safe_len = safe_noncyclic_prefix_len(s.hist, cand);
                            if (safe_len >= 8) {
                                cand.resize(safe_len);
                                out = std::move(cand);
                                return true;
                            }
                        }
                    }
                }
            }
        }

        // 2) Standard >= 4-gram exact match path for T <= 8 (up to 7 draft tokens)
        if (n >= 6) {
            const int32_t cap8 = std::min<int32_t>(cap_global, 7);
            const int32_t pos4 = s.tab4[hash4(&s.hist[n - 4])];
            if (pos4 >= 4 && (size_t) pos4 + 2 <= n - 1) {
                const bool is_self = (s.prompt_len > 0 && (size_t) pos4 >= s.prompt_len);
                if (is_self && cfg_.self_match_max_t == 0) {
                    ++stats_.self_match_blocked;
                    return false;
                }
                bool eq4 = true;
                for (size_t k = 0; k < 4; ++k) {
                    if (s.hist[(size_t) pos4 - 4 + k] != s.hist[n - 4 + k]) { eq4 = false; break; }
                }
                if (eq4) {
                    const size_t avail = (n - 1) - (size_t) pos4;
                    int32_t eff_cap8 = cap8;
                    if (is_self && cfg_.self_match_max_t > 0) {
                        eff_cap8 = std::min<int32_t>(eff_cap8, cfg_.self_match_max_t);
                        ++stats_.self_match_blocked;
                    }
                    const size_t take  = std::min<size_t>(avail, (size_t) eff_cap8);
                    if (take >= 2) {
                        std::vector<llama_token> cand(s.hist.begin() + pos4, s.hist.begin() + pos4 + (ptrdiff_t) take);
                        if (!haro_anti_loop_engram::is_cyclic(s.hist, cand)) {
                            out = std::move(cand);
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

    inline void record_query_us(const std::chrono::steady_clock::time_point & t0) {
        const auto dt = std::chrono::steady_clock::now() - t0;
        stats_.query_time_us += std::chrono::duration<double, std::micro>(dt).count();
    }

    haro_copy_engram_config cfg_{};
    uint32_t                n_seq_ = 1;
    std::vector<seq_ctx>    seqs_;
    haro_anti_loop_engram   engram_;
    haro_copy_engram_stats  stats_{};
};

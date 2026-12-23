// include/haro/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in a
// fixed-size open-addressing table, so memory is bounded (~20 bytes per history token) and appends are O(1).
// A proposal checks those candidates, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace haro::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    void reset();
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged; the extra tokens are
    /// only part of the suffix being matched and may be read back as part of a periodic continuation.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    /// End index in history of the matched suffix behind the last proposal (0 if none).
    size_t last_match_pos() const { return last_match_pos_; }
    /// Available continuation tokens following the matched suffix in history (0 if none).
    int last_avail() const { return last_avail_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;             // trigram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(uint64_t key, bool insert);
    uint64_t key_at(size_t end) const;

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    size_t mask_ = 0;
    int last_match_ = 0;
    size_t last_match_pos_ = 0;
    int last_avail_ = 0;
};

/// 2-Regime AIMD T=8..128 Suffix + DFlash2 Hybrid Speculative Controller.
///
/// Grounded in verification roofline on RTX 3090 (Qwen4-35B-A3B UD-Q3_K_XL, 250.00 W):
///   - Regime 0 (DFlash2 b=6, conf=0.60): general prose / codegen / reasoning with no verbatim suffix hit.
///   - Regime 1 (CUDA-graph narrow lookup T<=8): 8-12 ms verify plateau, zero cliff.
///   - Regime 2 (Wide prefill/verify lookup T=128, or AIMD ladder 16->32->64->128 when T=16..64 graphs exist):
///     In 2-regime cliff-skip mode (default before T=16..64 verify graphs are captured), skips the ungraphed
///     T=16..64 cliff (23-125 ms) and jumps directly from T=8 to T=128 (107 ms @ 0K, 1,196 tok/s, 12.9% breakeven)
///     when verbatim suffix confidence is high (match_len >= fast_ramp_match || streak >= 2) and avail >= wide_min_avail.
enum class AimdSource : uint8_t {
    DFlash2 = 0,
    SuffixLookup = 1,
};

struct AimdConfig {
    int dflash2_block = 6;        // DFlash2 b=6 (conf=0.60)
    int min_match = 4;            // 4-gram minimum eliminates Prose/Codegen false positives
    int min_lookup_t = 8;         // Regime 1 CUDA-graph verify plateau (T<=8)
    int max_lookup_t = 128;       // Regime 2 wide verify ceiling (T=128)
    int fast_ramp_match = 24;     // Verbatim suffix match length triggering wide Regime 2 jump
    int wide_min_avail = 64;      // Minimum available continuation tokens to enter Regime 2 (T=128)
    int wide_keep_min_acc = 24;   // Minimum accepted tokens at T=128 (18.75% > 12.9-16.0% breakeven) to stay wide
    int wide_keep_min_pct = 0;    // Optional min accept % (e.g. 50) to stay wide on partial rewind without cooldown
    int wide_streak_req = 2;      // Narrow full-accept streak required to enter Regime 2 without fast_ramp_match
    int wide_cooldown_steps = 0;  // steps to suppress Regime 2 wide probes after a low-accept wide rewind (generate.cpp default: 16)
    bool skip_cliff_to_128 = true; // True: 2-regime {8, 128} skipping ungraphed T=16..64 cliff; False: AIMD {8,16,32,64,128}
};

struct AimdDecision {
    AimdSource source = AimdSource::DFlash2;
    int verify_t = 6;
    int regime = 0;               // 0 = DFlash2, 1 = narrow T<=8, 2 = wide T=16..128
};

class AimdWindowController {
public:
    explicit AimdWindowController(AimdConfig cfg = AimdConfig{})
        : cfg_(cfg), pl_win_(cfg.min_lookup_t) {}

    void reset() {
        pl_win_ = cfg_.min_lookup_t;
        full_accept_streak_ = 0;
        cooldown_rem_ = 0;
    }

    int current_window() const { return pl_win_; }
    int full_accept_streak() const { return full_accept_streak_; }
    int cooldown_remaining() const { return cooldown_rem_; }
    const AimdConfig& config() const { return cfg_; }

    /// Decide draft source and verify width T for the next decoding step from SuffixDrafter's match stats.
    AimdDecision select(int match_len, int avail_tokens) {
        if (match_len < cfg_.min_match || avail_tokens < cfg_.min_match) {
            pl_win_ = cfg_.min_lookup_t;
            full_accept_streak_ = 0;
            return {AimdSource::DFlash2, cfg_.dflash2_block, 0};
        }

        if (cfg_.skip_cliff_to_128) {
            const bool strong_hit = (match_len >= cfg_.fast_ramp_match) || (full_accept_streak_ >= cfg_.wide_streak_req);
            if (cooldown_rem_ == 0 && (pl_win_ >= cfg_.max_lookup_t || strong_hit) && avail_tokens >= cfg_.wide_min_avail) {
                pl_win_ = cfg_.max_lookup_t;
                const int t = avail_tokens < pl_win_ ? avail_tokens : pl_win_;
                return {AimdSource::SuffixLookup, t, 2};
            }
            pl_win_ = cfg_.min_lookup_t;
            const int t = avail_tokens < pl_win_ ? avail_tokens : pl_win_;
            return {AimdSource::SuffixLookup, t, 1};
        }

        // Continuous AIMD ladder {8, 16, 32, 64, 128} (for builds with T=16..64 CUDA verify graphs)
        if (cooldown_rem_ == 0 && match_len >= 8 && avail_tokens >= 32 && pl_win_ < 32) {
            pl_win_ = 32 < cfg_.max_lookup_t ? 32 : cfg_.max_lookup_t;
        }
        const int cap = cooldown_rem_ > 0 ? cfg_.min_lookup_t : pl_win_;
        const int t = avail_tokens < cap ? avail_tokens : cap;
        const int reg = t > cfg_.min_lookup_t ? 2 : 1;
        return {AimdSource::SuffixLookup, t, reg};
    }

    /// Update AIMD window state after target verification returns `n_accepted` out of `verified_t`.
    void observe(AimdSource src, int verified_t, int n_accepted) {
        if (cooldown_rem_ > 0) --cooldown_rem_;
        if (src == AimdSource::DFlash2 || verified_t <= 0) {
            pl_win_ = cfg_.min_lookup_t;
            full_accept_streak_ = 0;
            return;
        }

        const bool wide_probe = (verified_t > cfg_.min_lookup_t);
        if (n_accepted >= verified_t && verified_t >= (cfg_.min_lookup_t - 1)) {
            ++full_accept_streak_;
        } else {
            full_accept_streak_ = 0;
        }

        if (cfg_.skip_cliff_to_128) {
            if (wide_probe || pl_win_ >= cfg_.max_lookup_t) {
                const bool low_abs = (n_accepted < cfg_.wide_keep_min_acc);
                const bool low_pct = (cfg_.wide_keep_min_pct > 0 && n_accepted < verified_t &&
                                      n_accepted * 100 < verified_t * cfg_.wide_keep_min_pct);
                if (low_abs || low_pct) {
                    pl_win_ = cfg_.min_lookup_t;
                    full_accept_streak_ = 0;
                    if (cfg_.wide_cooldown_steps > 0) cooldown_rem_ = cfg_.wide_cooldown_steps;
                }
            } else if (cooldown_rem_ == 0 && full_accept_streak_ >= cfg_.wide_streak_req) {
                pl_win_ = cfg_.max_lookup_t;
            }
            return;
        }

        // Continuous AIMD multiplicative increase / multiplicative decrease
        if (wide_probe && n_accepted < cfg_.wide_keep_min_acc && cfg_.wide_cooldown_steps > 0) {
            cooldown_rem_ = cfg_.wide_cooldown_steps;
        }
        if (n_accepted >= verified_t) {
            const int nxt = pl_win_ * 2;
            pl_win_ = nxt < cfg_.max_lookup_t ? nxt : cfg_.max_lookup_t;
        } else if (n_accepted * 2 < verified_t) {
            const int nxt = pl_win_ / 2;
            pl_win_ = nxt > cfg_.min_lookup_t ? nxt : cfg_.min_lookup_t;
        }
    }

private:
    AimdConfig cfg_;
    int pl_win_ = 8;
    int full_accept_streak_ = 0;
    int cooldown_rem_ = 0;
};

}  // namespace haro::spec

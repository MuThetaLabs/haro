// include/haro/core/lexotomy.hpp - Port Plan B5: Lexotomy CoT token-budget state machine for Qwen4.
//
// Wires directly into r2's CUDA-graph-safe sparse logit_bias parity on BOTH Verifier and MtpDrafter:
//   - Default OFF (think_bias == 0.0f && budget < 0): active() == false -> zero bias calls, zero window
//     clamping, 100% bit-identical G0a baseline.
//   - While inside <think> (248068) and before </think> (248069):
//       * If budget >= 0 && think_tokens >= budget: forces </think> (+kForceCloseBias) with T=1 window.
//       * Else if think_bias != 0.0f: applies +think_bias to </think> (CoT exit bias).
//   - If budget == 0 before <think>: bans <think> (-kBanOpenBias).
//   - Strictly ZERO post-exit bias after </think> is emitted (post_exit_bias_steps == 0 by construction).
#pragma once

#include "haro/kernels/sampler.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace haro::core {

inline constexpr int32_t kLexotomyImStartId    = 248045;
inline constexpr int32_t kLexotomyThinkOpenId  = 248068;  // Qwen4 <think>
inline constexpr int32_t kLexotomyThinkCloseId = 248069;  // Qwen4 </think>
inline constexpr float   kLexotomyForceClose   = 1000.0f;
inline constexpr float   kLexotomyBanOpen      = -1000.0f;

struct LexotomyConfig {
    float   think_bias = 0.0f;                 // --lexotomy-think-bias (additive bias on </think> while thinking)
    int64_t budget     = -1;                   // --lexotomy-budget (< 0 = off/unlimited, 0 = no-think, > 0 = max CoT tokens)
    int32_t open_id    = kLexotomyThinkOpenId;
    int32_t close_id   = kLexotomyThinkCloseId;

    bool active() const noexcept {
        return think_bias != 0.0f || budget >= 0;
    }
};

struct LexotomyState {
    LexotomyConfig cfg{};
    bool    in_thinking          = false;
    bool    think_exited         = false;
    int64_t think_tokens         = 0;
    int64_t bias_steps           = 0;
    int64_t post_exit_bias_steps = 0;

    // Last synced sparse bias payload (for change detection -> avoid redundant mapped writes/re-captures)
    bool                 synced = false;
    std::vector<int32_t> last_ids;
    std::vector<float>   last_vals;

    bool active() const noexcept { return cfg.active(); }

    void reset(const LexotomyConfig& c) {
        cfg = c;
        in_thinking = false;
        think_exited = false;
        think_tokens = 0;
        bias_steps = 0;
        post_exit_bias_steps = 0;
        synced = false;
        last_ids.clear();
        last_vals.clear();
    }

    template <typename IntT>
    void scan_prompt(const IntT* prompt, size_t n) noexcept {
        if (!cfg.active() || prompt == nullptr || n == 0) return;
        // Scan from the last <|im_start|> turn boundary so prior turns' <think>...</think> never pollute this turn.
        size_t start = 0;
        for (size_t i = n; i > 0; --i) {
            if ((int64_t) prompt[i - 1] == (int64_t) kLexotomyImStartId) {
                start = i;
                break;
            }
        }
        bool open_seen = false;
        for (size_t i = start; i < n; ++i) {
            const int64_t t = (int64_t) prompt[i];
            if (t == (int64_t) cfg.open_id) {
                in_thinking = true;
                think_exited = false;
                open_seen = true;
            } else if (t == (int64_t) cfg.close_id) {
                in_thinking = false;
                if (open_seen) think_exited = true;
            }
        }
        think_tokens = 0;
    }

    // Clamp speculative verify window width T so we never step across the exact CoT budget exhaustion boundary
    // or draft past a forced </think> step. Default OFF returns cur_t unchanged (G0a).
    int clamp_window_t(int cur_t) const noexcept {
        if (!cfg.active() || cur_t <= 1 || think_exited) return cur_t;
        if (in_thinking && cfg.budget >= 0) {
            const int64_t rem = cfg.budget - think_tokens;
            if (rem <= 0) return 1;  // force-close step: single-row window so </think> exits cleanly
            if ((int64_t) cur_t > rem) return (int) std::max<int64_t>(1, rem);
        }
        return cur_t;
    }

    // Observe one committed generated token. Strictly zero post-exit bias after </think>.
    void observe(int32_t tok) noexcept {
        if (!cfg.active()) return;
        if (think_exited) return;
        if (tok == cfg.open_id) {
            in_thinking = true;
            think_tokens = 0;
        } else if (tok == cfg.close_id) {
            in_thinking = false;
            think_exited = true;
        } else if (in_thinking) {
            ++think_tokens;
        }
    }

    // Compute the active Lexotomy sparse bias entry (if any): returns false if zero Lexotomy bias applies.
    bool current_entry(int32_t& out_id, float& out_val) const noexcept {
        if (!cfg.active() || think_exited) return false;  // Strictly zero post-exit bias!
        if (in_thinking) {
            if (cfg.budget >= 0 && think_tokens >= cfg.budget && cfg.close_id >= 0) {
                out_id = cfg.close_id;
                out_val = kLexotomyForceClose;
                return true;
            }
            if (cfg.think_bias != 0.0f && cfg.close_id >= 0) {
                out_id = cfg.close_id;
                out_val = cfg.think_bias;
                return true;
            }
            return false;
        }
        // Not yet in thinking and not exited: budget == 0 bans opening <think>.
        if (cfg.budget == 0 && cfg.open_id >= 0) {
            out_id = cfg.open_id;
            out_val = kLexotomyBanOpen;
            return true;
        }
        return false;
    }

    // Merge user base sparse biases (e.g. --serve req_bias) with active Lexotomy bias (<= kSparseLogitBiasMax).
    void build_merged_sparse(const int32_t* base_ids, const float* base_vals, int base_n,
                             int64_t n_vocab,
                             std::vector<int32_t>& out_ids, std::vector<float>& out_vals) const {
        out_ids.clear();
        out_vals.clear();
        const int cap = haro::kernels::kSparseLogitBiasMax;
        if (base_ids != nullptr && base_vals != nullptr && base_n > 0) {
            const int take = std::min(base_n, cap);
            out_ids.assign(base_ids, base_ids + take);
            out_vals.assign(base_vals, base_vals + take);
        }
        int32_t lex_id = -1;
        float lex_val = 0.0f;
        if (current_entry(lex_id, lex_val) && lex_id >= 0 && (int64_t) lex_id < n_vocab) {
            bool merged = false;
            for (size_t i = 0; i < out_ids.size(); ++i) {
                if (out_ids[i] == lex_id) {
                    out_vals[i] += lex_val;
                    merged = true;
                    break;
                }
            }
            if (!merged && (int) out_ids.size() < cap) {
                out_ids.push_back(lex_id);
                out_vals.push_back(lex_val);
            }
        }
    }

    // Record telemetry for one verify round.
    void note_round_applied() noexcept {
        if (!cfg.active()) return;
        int32_t id = -1;
        float val = 0.0f;
        if (current_entry(id, val)) {
            if (think_exited) ++post_exit_bias_steps;
            else ++bias_steps;
        }
    }

    bool needs_sync(const std::vector<int32_t>& ids, const std::vector<float>& vals) const noexcept {
        return !synced || ids != last_ids || vals != last_vals;
    }

    void mark_synced(const std::vector<int32_t>& ids, const std::vector<float>& vals) {
        synced = true;
        last_ids = ids;
        last_vals = vals;
    }
};

}  // namespace haro::core

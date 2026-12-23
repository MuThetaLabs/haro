// include/haro/core/phase_sampler.hpp - Phase-Aware Sampling (SmallTide @raspy135 tweak).
//
// Optional, OFF by default (think_temp < 0 && answer_temp < 0): when OFF, active() == false and
// zero sampling parameters are touched (100% bit-identical baseline).
//
// When enabled via env (HARO_THINK_TEMP / HARO_ANSWER_TEMP, optional HARO_PHASE_TOP_P /
// HARO_PHASE_TOP_K) or CLI (--think-temp / --answer-temp / --phase-top-p / --phase-top-k):
//   - Scans the current assistant turn header (after the last <|im_start|>, id 248045) for
//     <think> (248068) and </think> (248069).
//   - While inside <think> and before </think>: applies think_temp (e.g. 0.9), top_p (default 0.95),
//     top_k (default 20).
//   - Once </think> (248069) is observed (or if thinking already closed in prompt): switches cleanly
//     to answer_temp (e.g. 0.6), top_p (default 0.95), top_k (default 20).
//   - Verifier::set_sampling() runs OUTSIDE captured CUDA graphs, so switching at </think> incurs
//     zero graph re-capture and zero extra kernel launches.
#pragma once

#include "haro/core/lexotomy.hpp"
#include "haro/kernels/sampler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace haro::core {

struct PhaseSamplerConfig {
    float   think_temp  = -1.0f;  // < 0 = unset (OFF unless answer_temp >= 0)
    float   answer_temp = -1.0f;  // < 0 = unset (OFF unless think_temp >= 0)
    float   top_p       = 0.95f;
    int     top_k       = 20;
    int32_t open_id     = kLexotomyThinkOpenId;   // 248068 (<think>)
    int32_t close_id    = kLexotomyThinkCloseId;  // 248069 (</think>)
    int32_t im_start_id = kLexotomyImStartId;     // 248045 (<|im_start|>)

    bool active() const noexcept {
        return think_temp >= 0.0f || answer_temp >= 0.0f;
    }

    bool valid() const noexcept {
        if (!active()) return true;
        if (think_temp >= 0.0f && !std::isfinite(think_temp)) return false;
        if (answer_temp >= 0.0f && !std::isfinite(answer_temp)) return false;
        if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) return false;
        if (top_k < 0) return false;
        return true;
    }
};

inline PhaseSamplerConfig phase_sampler_from_env(const PhaseSamplerConfig& base = {}) noexcept {
    PhaseSamplerConfig c = base;
    if (c.think_temp < 0.0f) {
        if (const char* s = std::getenv("HARO_THINK_TEMP"); s && *s) {
            c.think_temp = (float) std::atof(s);
        }
    }
    if (c.answer_temp < 0.0f) {
        if (const char* s = std::getenv("HARO_ANSWER_TEMP"); s && *s) {
            c.answer_temp = (float) std::atof(s);
        }
    }
    if (const char* s = std::getenv("HARO_PHASE_TOP_P"); s && *s) {
        c.top_p = (float) std::atof(s);
    }
    if (const char* s = std::getenv("HARO_PHASE_TOP_K"); s && *s) {
        c.top_k = std::atoi(s);
    }
    return c;
}

struct PhaseSamplerState {
    enum class Phase : int { None = 0, Think = 1, Answer = 2 };

    PhaseSamplerConfig           cfg{};
    haro::kernels::SamplerParams base_sp{};
    bool    in_thinking  = false;
    bool    think_exited = false;
    int64_t think_tokens = 0;
    int     switches     = 0;
    Phase   applied      = Phase::None;

    bool active() const noexcept { return cfg.active(); }

    void reset(const PhaseSamplerConfig& c, const haro::kernels::SamplerParams& base) noexcept {
        cfg          = c;
        base_sp      = base;
        in_thinking  = false;
        think_exited = false;
        think_tokens = 0;
        switches     = 0;
        applied      = Phase::None;
    }

    template <typename IntT>
    void scan_prompt(const IntT* prompt, size_t n) noexcept {
        if (!cfg.active() || prompt == nullptr || n == 0) return;
        size_t start = 0;
        for (size_t i = n; i > 0; --i) {
            if ((int64_t) prompt[i - 1] == (int64_t) cfg.im_start_id) {
                start = i;
                break;
            }
        }
        bool open_seen = false;
        for (size_t i = start; i < n; ++i) {
            const int64_t t = (int64_t) prompt[i];
            if (t == (int64_t) cfg.open_id) {
                in_thinking  = true;
                think_exited = false;
                open_seen    = true;
            } else if (t == (int64_t) cfg.close_id) {
                in_thinking = false;
                if (open_seen) think_exited = true;
            }
        }
        think_tokens = 0;
    }

    void observe(int32_t tok) noexcept {
        if (!cfg.active() || think_exited) return;
        if (tok == cfg.open_id) {
            in_thinking  = true;
            think_tokens = 0;
        } else if (tok == cfg.close_id) {
            in_thinking  = false;
            think_exited = true;
        } else if (in_thinking) {
            ++think_tokens;
        }
    }

    Phase desired_phase() const noexcept {
        return (in_thinking && !think_exited) ? Phase::Think : Phase::Answer;
    }

    float effective_temp(Phase ph) const noexcept {
        if (ph == Phase::Think) {
            return cfg.think_temp >= 0.0f ? cfg.think_temp : base_sp.temperature;
        }
        return cfg.answer_temp >= 0.0f ? cfg.answer_temp : base_sp.temperature;
    }

    // Apply current phase's sampling params to `sp` if not yet applied or if phase changed.
    // Returns true iff `sp` was updated (so caller syncs Verifier / MtpDrafter only on transitions).
    bool apply(haro::kernels::SamplerParams& sp) noexcept {
        if (!cfg.active()) return false;
        const Phase ph = desired_phase();
        if (applied == ph) return false;
        if (applied != Phase::None) ++switches;
        const float t = effective_temp(ph);
        sp.temperature = t;
        sp.greedy      = (t <= 0.0f);
        sp.top_p       = cfg.top_p;
        sp.top_k       = cfg.top_k;
        applied        = ph;
        return true;
    }
};

}  // namespace haro::core

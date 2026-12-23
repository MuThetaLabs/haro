// src/core/phase_sampler_test.cpp - Unit tests for Phase-Aware Sampling.
#include "haro/core/phase_sampler.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("PASS  %s\n", msg);
        ++g_pass;
    } else {
        std::printf("FAIL  %s\n", msg);
        ++g_fail;
    }
}

bool nearf(float a, float b) { return std::fabs(a - b) < 1e-6f; }

}  // namespace

int main() {
    using namespace haro::core;
    using haro::kernels::SamplerParams;

    // 1. Default OFF: 100% untouched baseline
    {
        PhaseSamplerConfig cfg{};
        check(!cfg.active(), "P0 default config is OFF");
        check(cfg.valid(), "P0 default config is valid");

        SamplerParams sp{};
        sp.greedy = true;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 40;
        sp.seed = 42;

        PhaseSamplerState st;
        st.reset(cfg, sp);
        const int64_t prompt[] = {kLexotomyImStartId, 100, kLexotomyThinkOpenId};
        st.scan_prompt(prompt, 3);
        check(!st.apply(sp), "P1 OFF apply returns false");
        check(sp.greedy && nearf(sp.temperature, 0.0f) && nearf(sp.top_p, 1.0f) && sp.top_k == 40 && sp.seed == 42,
              "P1 OFF leaves SamplerParams untouched");
        st.observe(kLexotomyThinkCloseId);
        check(!st.apply(sp) && st.switches == 0, "P1 OFF observe+apply stays no-op");
    }

    // 2. Active (0.9 -> 0.6, top_p=0.95, top_k=20) with prompt ending in <think>
    {
        PhaseSamplerConfig cfg{};
        cfg.think_temp = 0.9f;
        cfg.answer_temp = 0.6f;
        check(cfg.active() && cfg.valid(), "P2 config active and valid");

        SamplerParams sp{};
        sp.greedy = true;
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 64;
        sp.seed = 12345;
        sp.penalty_repeat = 1.05f;

        PhaseSamplerState st;
        st.reset(cfg, sp);
        // Prior turn had <think>...</think>, current turn opens <think>
        const int64_t prompt[] = {
            kLexotomyImStartId, kLexotomyThinkOpenId, 11, kLexotomyThinkCloseId, 22,
            kLexotomyImStartId, 33, kLexotomyThinkOpenId
        };
        st.scan_prompt(prompt, 8);
        check(st.in_thinking && !st.think_exited, "P2 scan_prompt detects open <think> in latest turn");
        check(st.apply(sp), "P2 initial apply returns true");
        check(!sp.greedy && nearf(sp.temperature, 0.9f) && nearf(sp.top_p, 0.95f) && sp.top_k == 20,
              "P2 think phase sets temp=0.9, top_p=0.95, top_k=20");
        check(sp.seed == 12345 && nearf(sp.penalty_repeat, 1.05f),
              "P2 preserves seed and penalties");
        check(!st.apply(sp), "P2 redundant apply in same phase returns false");

        // Observe thinking tokens: stay in Think
        st.observe(1001);
        st.observe(1002);
        check(st.think_tokens == 2 && !st.apply(sp), "P3 thinking tokens keep think_temp=0.9");

        // Observe </think> inside a multi-token MTP accept window
        st.observe(1003);
        st.observe(kLexotomyThinkCloseId);
        st.observe(2001);
        check(!st.in_thinking && st.think_exited && st.think_tokens == 3,
              "P4 </think> exits thinking cleanly inside multi-token accept window");
        check(st.apply(sp), "P4 apply after </think> returns true");
        check(!sp.greedy && nearf(sp.temperature, 0.6f) && nearf(sp.top_p, 0.95f) && sp.top_k == 20,
              "P4 answer phase sets temp=0.6, top_p=0.95, top_k=20");
        check(st.switches == 1, "P4 recorded exactly 1 phase switch");
        check(!st.apply(sp), "P4 redundant apply in Answer returns false");

        // A literal <think> token echoed in the answer must NOT re-enter Think phase
        st.observe(kLexotomyThinkOpenId);
        check(!st.in_thinking && st.think_exited && !st.apply(sp) && st.switches == 1,
              "P5 literal <think> after exit stays in Answer phase");
    }

    // 3. Prompt with thinking disabled (<think></think> already closed in assistant header)
    {
        PhaseSamplerConfig cfg{};
        cfg.think_temp = 0.9f;
        cfg.answer_temp = 0.6f;

        SamplerParams sp{};
        sp.greedy = true;
        sp.temperature = 0.0f;

        PhaseSamplerState st;
        st.reset(cfg, sp);
        const int64_t prompt[] = {kLexotomyImStartId, kLexotomyThinkOpenId, kLexotomyThinkCloseId};
        st.scan_prompt(prompt, 3);
        check(!st.in_thinking && st.think_exited, "P6 closed <think></think> starts exited");
        check(st.apply(sp) && nearf(sp.temperature, 0.6f) && st.switches == 0,
              "P6 starts directly at answer_temp=0.6 with 0 switches");
    }

    // 4. Greedy answer phase (think=0.9 -> answer=0.0)
    {
        PhaseSamplerConfig cfg{};
        cfg.think_temp = 0.9f;
        cfg.answer_temp = 0.0f;

        SamplerParams sp{};
        PhaseSamplerState st;
        st.reset(cfg, sp);
        const int64_t prompt[] = {kLexotomyImStartId, kLexotomyThinkOpenId};
        st.scan_prompt(prompt, 2);
        st.apply(sp);
        check(!sp.greedy && nearf(sp.temperature, 0.9f), "P07 think=0.9 non-greedy");
        st.observe(kLexotomyThinkCloseId);
        st.apply(sp);
        check(sp.greedy && nearf(sp.temperature, 0.0f) && st.switches == 1,
              "P07 answer=0.0 switches to greedy cleanly");
    }

    // 5. Reset between requests clears state cleanly
    {
        PhaseSamplerConfig cfg{};
        cfg.think_temp = 0.9f;
        cfg.answer_temp = 0.6f;
        SamplerParams sp{};
        PhaseSamplerState st;
        st.reset(cfg, sp);
        const int64_t p1[] = {kLexotomyImStartId, kLexotomyThinkOpenId};
        st.scan_prompt(p1, 2);
        st.apply(sp);
        st.observe(kLexotomyThinkCloseId);
        st.apply(sp);
        // New turn
        st.reset(cfg, sp);
        st.scan_prompt(p1, 2);
        check(st.apply(sp) && nearf(sp.temperature, 0.9f) && st.switches == 0,
              "P8 reset on new request restores think_temp=0.9 and switches=0");
    }

    if (g_fail == 0) {
        std::printf("PHASE_SAMPLER_TEST_OK %d checks\n", g_pass);
        return 0;
    }
    std::printf("PHASE_SAMPLER_TEST_FAIL %d passed, %d failed\n", g_pass, g_fail);
    return 1;
}

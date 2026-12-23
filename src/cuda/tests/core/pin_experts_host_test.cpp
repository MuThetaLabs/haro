// tests/core/pin_experts_host_test.cpp - CPU-only host unit tests for --pin-experts-json & MIH1 VRAM slot pinning.
#include "haro/core/pin_experts.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fails = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

}  // namespace

int main() {
    using namespace haro::core;
    constexpr uint32_t L = 40, E = 256;

    // 1. Parse diagnostics.selected_pairs format (exact shape of step4_r24_pin_pilot1.json), with dedup & bounds check
    {
        const std::string js = R"({
            "diagnostics": {
                "selected_pairs": [[8, 17, 0.02475], [8, 176, 0.02362], [8, 17, 0.01], [99, 1, 0.5], [19, 41, 0.0385]]
            }
        })";
        std::vector<std::pair<int32_t, int32_t>> out;
        std::string err;
        check(parse_pin_experts_json(js, L, E, out, err), "parse diagnostics.selected_pairs");
        check(out.size() == 3, "dedup + out-of-range filter yields 3 valid pairs");
        check(out[0] == std::make_pair(8, 17) && out[1] == std::make_pair(8, 176) && out[2] == std::make_pair(19, 41),
              "order preserved for selected_pairs");
    }

    // 2. Parse object-array format {"experts": [{"layer": ..., "expert": ...}]}
    {
        const std::string js = R"({"experts": [{"layer": 12, "expert": 5}, {"layer": 39, "expert": 255}]})";
        std::vector<std::pair<int32_t, int32_t>> out;
        std::string err;
        check(parse_pin_experts_json(js, L, E, out, err), "parse object experts array");
        check(out.size() == 2 && out[0] == std::make_pair(12, 5) && out[1] == std::make_pair(39, 255),
              "object experts parsed accurately");
    }

    // 3. Parse bare top-level array [[L, E], ...]
    {
        const std::string js = "[[0, 0], [1, 2]]";
        std::vector<std::pair<int32_t, int32_t>> out;
        std::string err;
        check(parse_pin_experts_json(js, L, E, out, err), "parse bare array");
        check(out.size() == 2 && out[1] == std::make_pair(1, 2), "bare array values match");
    }

    // 4. Priority pinning order + bit-exact legacy identity when pinned == nullptr
    {
        std::vector<std::pair<int32_t, int32_t>> prof;
        for (int e = 0; e < 200; ++e) prof.emplace_back(0, e);  // profile favors layer 0
        std::vector<std::pair<int32_t, int32_t>> pin = {{8, 17}, {19, 41}, {0, 3}, {39, 255}};

        // Legacy (pinned == nullptr)
        std::vector<int64_t> slot_leg;
        int64_t pa_leg = -1;
        bool pr_leg = false;
        plan_mih_res_vram_slots(L, E, 10, nullptr, &prof, slot_leg, pa_leg, pr_leg);
        check(pa_leg == 0 && pr_leg, "legacy mode assigns 0 pinned and marks profile_ranked");
        for (int e = 0; e < 10; ++e) check(slot_leg[e] == e, "legacy fills slots 0..9 from profile[0..9]");
        check(slot_leg[8 * E + 17] == -1 && slot_leg[19 * E + 41] == -1, "legacy leaves unprofiled L8/L19 on host");

        // Pinned mode: 4 pinned placed FIRST (slots 0..3), then remaining 6 from profile skipping duplicate (0,3)!
        std::vector<int64_t> slot_pin;
        int64_t pa_pin = 0;
        bool pr_pin = false;
        plan_mih_res_vram_slots(L, E, 10, &pin, &prof, slot_pin, pa_pin, pr_pin);
        check(pa_pin == 4 && pr_pin, "pinned mode places all 4 circuit experts + profile fill");
        check(slot_pin[8 * E + 17] == 0 && slot_pin[19 * E + 41] == 1 && slot_pin[0 * E + 3] == 2 && slot_pin[39 * E + 255] == 3,
              "pinned experts occupy slots 0..3 in exact priority order");
        int vram_cnt = 0;
        for (int64_t s : slot_pin) if (s >= 0) ++vram_cnt;
        check(vram_cnt == 10, "total VRAM experts equals exact target budget (10)");
        check(slot_pin[0 * E + 0] == 4 && slot_pin[0 * E + 1] == 5 && slot_pin[0 * E + 2] == 6 && slot_pin[0 * E + 4] == 7,
              "profile fills remaining slots without duplicating pinned (0,3)");

        // Truncated budget (target_vram_exp < pin.size())
        std::vector<int64_t> slot_small;
        int64_t pa_small = 0;
        bool pr_small = false;
        plan_mih_res_vram_slots(L, E, 2, &pin, &prof, slot_small, pa_small, pr_small);
        check(pa_small == 2 && !pr_small && slot_small[8 * E + 17] == 0 && slot_small[19 * E + 41] == 1,
              "tight VRAM budget pins top-2 circuit experts cleanly");
    }

    if (g_fails == 0) {
        std::puts("PIN_EXPERTS_HOST_TEST_OK");
        return 0;
    }
    std::fprintf(stderr, "PIN_EXPERTS_HOST_TEST_FAIL (%d fails)\n", g_fails);
    return 1;
}

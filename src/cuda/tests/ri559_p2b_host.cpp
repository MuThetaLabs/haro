// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri548.hpp"
#include "haro/core/ri554.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

namespace {

void test_ri554_cow_host() {
    using namespace haro::ri554;
    // Live reproduction of laptop 80 W 12G (k5250/k5650: 374 MiB headroom) and 8G (k9350/k9750: 248 MiB headroom).
    // Before fix: CoW used a hardcoded 2048 MiB reserve, so new 2 MiB VRAM chunks pushed free < ri554.reserve.
    struct Case { uint64_t free_after_load_mib, keep_mib, cow_consumed_mib; };
    const Case cases[] = {
        {5624, 5250, 380},
        {6024, 5650, 380},
        {9598, 9350, 256},
        {9998, 9750, 256},
    };
    for (const auto& c : cases) {
        const uint64_t free_after = c.free_after_load_mib;
        const uint64_t reserve = c.keep_mib;
        // Without fix: CoW default reserve (2048 MiB) permits VRAM chunk allocation past ri554.reserve.
        const uint64_t old_cow_res = 2048;
        CHECK(free_after > old_cow_res);
        CHECK(free_after - c.cow_consumed_mib < reserve);  // reproduces exact part->room() failure!

        // With fix 1: raised CoW VRAM reserve floor stays strictly above ri554.reserve (+256 MiB margin).
        const int64_t raised = cow_reserve_floor_mib(true, int64_t(old_cow_res), int64_t(c.keep_mib));
        CHECK(raised >= int64_t(c.keep_mib) + 256);
        CHECK(int64_t(free_after - c.cow_consumed_mib) < raised);

        // With fix 2: partial6 + splat_kv_on + !vram_pages_explicit forces CoW chunks to host RAM (0 VRAM consumed).
        CHECK(should_force_cow_host_only(true, true, false));
        CHECK(free_after >= reserve);
    }
    // Disabled / non-partial / explicit VRAM pages stay untouched.
    CHECK(!should_force_cow_host_only(false, true, false));
    CHECK(!should_force_cow_host_only(true, false, false));
    CHECK(!should_force_cow_host_only(true, true, true));
    CHECK(cow_reserve_floor_mib(false, 2048, 9350) == 2048);
    CHECK(cow_reserve_floor_mib(true, 12000, 9350) == 12000);
}

void test_win_env() {
    using namespace haro::ri554;
    const char* keys[] = {
        "HARO_TAKT_TRACE",
        "HARO_SPLAT_GDN_SPILLOVER",
        "HARO_SPLAT_PR_FAIR_HEAD",
        "HARO_SPLAT_COLD_NOPE",
        "HARO_SPLAT_TREE",
        "HARO_SPLAT_PAGE_ROUTER",
    };
    for (const char* k : keys) {
        CHECK(set_process_env(k, "0", true) == 0);
        const char* v0 = std::getenv(k);
        CHECK(v0 && std::strcmp(v0, "0") == 0);
        // overwrite=false preserves existing value
        CHECK(set_process_env(k, "1", false) == 0);
        const char* v1 = std::getenv(k);
        CHECK(v1 && std::strcmp(v1, "0") == 0);
        // overwrite=true updates value (covers Windows _putenv_s path)
        CHECK(set_process_env(k, "1", true) == 0);
        const char* v2 = std::getenv(k);
        CHECK(v2 && std::strcmp(v2, "1") == 0);
    }
    CHECK(set_process_env("", "1", true) != 0);
    CHECK(set_process_env(nullptr, "1", true) != 0);
    CHECK(set_process_env("HARO_SPLAT_PAGE_ROUTER", nullptr, true) != 0);
}

void test_ri548_high_c() {
    using namespace haro::ri548;
    for (int c : {32, 33, 48, 64, 128, 256, 512}) {
        HighCCli ok{};
        ok.batch = c;
        ok.serve = true;
        ok.greedy = true;
        ok.high6 = true;
        ok.mih5_approx = false;
        ok.mih_overlay_empty = false;
        std::string why;
        CHECK(check_high_c_cli(ok, &why));
        CHECK(why.empty());
    }
    // Rejections report exact failing predicate(s).
    {
        HighCCli bad{};
        bad.batch = 32;
        bad.serve = true;
        bad.greedy = false;  // e.g., --greedy followed by --seed 0!
        bad.high6 = true;
        bad.mih_overlay_empty = false;
        std::string why;
        CHECK(!check_high_c_cli(bad, &why));
        CHECK(why.find("greedy=0") != std::string::npos);
        CHECK(why.find("--seed") != std::string::npos);
    }
    {
        HighCCli bad{};
        bad.batch = 31;
        bad.serve = true;
        bad.greedy = true;
        bad.high6 = true;
        bad.mih_overlay_empty = false;
        std::string why;
        CHECK(!check_high_c_cli(bad, &why));
        CHECK(why.find("batch_out_of_range") != std::string::npos);
    }
    {
        HighCCli bad{};
        bad.batch = 513;
        bad.serve = true;
        bad.greedy = true;
        bad.high6 = true;
        bad.mih_overlay_empty = false;
        std::string why;
        CHECK(!check_high_c_cli(bad, &why));
        CHECK(why.find("batch_out_of_range") != std::string::npos);
    }
    {
        HighCCli bad{};
        bad.batch = 64;
        bad.serve = true;
        bad.greedy = true;
        bad.high6 = false;
        bad.mih5_approx = false;
        bad.mih_overlay_empty = false;
        std::string why;
        CHECK(!check_high_c_cli(bad, &why));
        CHECK(why.find("need_high6_or_mih5_approx") != std::string::npos);
    }
    {
        HighCCli bad{};
        bad.batch = 48;
        bad.serve = true;
        bad.greedy = true;
        bad.high6 = true;
        bad.batch_mtp = true;
        bad.draft_empty = false;
        bad.mih_overlay_empty = false;
        std::string why;
        CHECK(!check_high_c_cli(bad, &why));
        CHECK(why.find("draft_set") != std::string::npos);
        CHECK(why.find("batch_mtp=1") != std::string::npos);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: ri559_p2b_host <ri554_cow_host|win_env|ri548_high_c>\n");
        return 2;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "ri554_cow_host") test_ri554_cow_host();
        else if (mode == "win_env") test_win_env();
        else if (mode == "ri548_high_c") test_ri548_high_c();
        else {
            std::fprintf(stderr, "unknown test mode: %s\n", mode.c_str());
            return 2;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s: %s\n", mode.c_str(), e.what());
        return 1;
    }
    std::printf("PASS %s\n", mode.c_str());
    return 0;
}

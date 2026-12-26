// SPDX-License-Identifier: Apache-2.0
// mih1_hotpin_host.cpp - CPU-only MSVC /W4 /WX host unit test for RI-554 MIH1 per-expert Heat-LRU residency.
#include "haro/core/mih1_hotpin.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string("CHECK failed: ") + #x); } while (0)

namespace {

constexpr uint32_t kL = 40u;
constexpr uint32_t kE = 256u;
constexpr uint32_t kTotal = kL * kE;  // 10,240
constexpr uint64_t kKv6ExpertBytes = 1228800ull;  // MIH1 kv=6 (12,582,912,000 B total = 11.72 GiB)
constexpr uint64_t kKv5ExpertBytes = 1032192ull;  // MIH1 kv=5 (~9.84 GiB total)
constexpr uint64_t kMiB = 1024ull * 1024ull;

void test_tier_budgets() {
    using namespace haro::core::mih1_hotpin;
    // 24 GiB all-VRAM bypass (10,240 / 10,240)
    {
        const auto b24 = compute_budget(kL, kE, kKv6ExpertBytes, 18000ull * kMiB);
        CHECK(b24.all_vram_bypass);
        CHECK(b24.n_vram == kTotal && b24.n_host == 0u);
        CHECK(!should_enable(-1, false, false, 18000ull * kMiB, kTotal * kKv6ExpertBytes, 1024ull * kMiB));
        CHECK(!should_enable(1, false, false, 18000ull * kMiB, kTotal * kKv6ExpertBytes, 1024ull * kMiB));
    }
    // 16 GiB kv6 (~9,000 MiB -> 7,680 / 10,240 = 75.0%)
    {
        const auto b16_kv6 = compute_budget(kL, kE, kKv6ExpertBytes, 9000ull * kMiB);
        CHECK(!b16_kv6.all_vram_bypass);
        CHECK(b16_kv6.n_vram == 7680u && b16_kv6.n_host == 2560u);
        CHECK(b16_kv6.vram_bytes == 7680ull * kKv6ExpertBytes);
        CHECK(should_enable(-1, false, false, 10792ull * kMiB, kTotal * kKv6ExpertBytes, 1792ull * kMiB));
        CHECK(!should_enable(0, false, false, 10792ull * kMiB, kTotal * kKv6ExpertBytes, 1792ull * kMiB));
        CHECK(!should_enable(-1, true, false, 10792ull * kMiB, kTotal * kKv6ExpertBytes, 1792ull * kMiB));
        CHECK(!should_enable(-1, false, true, 10792ull * kMiB, kTotal * kKv6ExpertBytes, 1792ull * kMiB));
    }
    // 16 GiB kv5 (~9,072 MiB -> 9,216 / 10,240 = 90.0%)
    {
        const auto b16_kv5 = compute_budget(kL, kE, kKv5ExpertBytes, 9072ull * kMiB);
        CHECK(!b16_kv5.all_vram_bypass);
        CHECK(b16_kv5.n_vram == 9216u && b16_kv5.n_host == 1024u);
    }
    // 12 GiB kv6 (~6,000 MiB -> 5,120 / 10,240 = 50.0%)
    {
        const auto b12 = compute_budget(kL, kE, kKv6ExpertBytes, 6000ull * kMiB);
        CHECK(!b12.all_vram_bypass);
        CHECK(b12.n_vram == 5120u && b12.n_host == 5120u);
    }
    // 8 GiB kv6 (~3,000 MiB -> 2,560 / 10,240 = 25.0%)
    {
        const auto b8 = compute_budget(kL, kE, kKv6ExpertBytes, 3000ull * kMiB);
        CHECK(!b8.all_vram_bypass);
        CHECK(b8.n_vram == 2560u && b8.n_host == 7680u);
    }
    std::printf("PASS test_tier_budgets\n");
}

void test_profile_ranking_and_uniform_fallback() {
    using namespace haro::core::mih1_hotpin;
    // 1. Profile-ranked global top-N with duplicates & out-of-range pairs
    std::vector<std::pair<int32_t, int32_t>> prof;
    prof.emplace_back(-1, 5);   // invalid
    prof.emplace_back(40, 0);   // invalid
    prof.emplace_back(3, 256);  // invalid
    // Weight layer 5 heavily (200 experts), layer 12 moderately (100 experts), plus duplicate
    for (int e = 0; e < 200; ++e) prof.emplace_back(5, e);
    prof.emplace_back(5, 0);    // duplicate
    for (int e = 0; e < 100; ++e) prof.emplace_back(12, e);

    const auto p_glob = build_plan(kL, kE, kKv6ExpertBytes, 300u, &prof, 0u);
    CHECK(p_glob.profile_loaded);
    CHECK(p_glob.n_vram == 300u && p_glob.n_host == kTotal - 300u);
    CHECK(p_glob.per_layer_resident[5] == 200u);
    CHECK(p_glob.per_layer_resident[12] == 100u);
    CHECK(p_glob.per_layer_resident[39] == 0u);
    CHECK(p_glob.vram_slot[5u * kE + 0u] == 0);
    CHECK(p_glob.vram_slot[12u * kE + 99u] == 299);

    // 2. With min_per_layer=2 safety floor, every layer gets at least 2 experts when profile supplies them
    std::vector<std::pair<int32_t, int32_t>> prof_full;
    for (int e = 0; e < int(kE); ++e) {
        for (int l = 0; l < int(kL); ++l) prof_full.emplace_back(l, e);
    }
    const auto p_floor = build_plan(kL, kE, kKv6ExpertBytes, 100u, &prof_full, 2u);
    for (uint32_t l = 0u; l < kL; ++l) CHECK(p_floor.per_layer_resident[l] >= 2u);

    // 3. Uniform fallback when no profile is present (equal coverage across all 40 layers!)
    const auto p_uni = build_plan(kL, kE, kKv6ExpertBytes, 7695u, nullptr, 0u);
    CHECK(!p_uni.profile_loaded);
    CHECK(p_uni.n_vram == 7695u && p_uni.n_host == kTotal - 7695u);
    for (uint32_t l = 0u; l < kL; ++l) {
        const uint32_t expected = (7695u / kL) + (l < (7695u % kL) ? 1u : 0u);
        CHECK(p_uni.per_layer_resident[l] == expected);
    }
    std::printf("PASS test_profile_ranking_and_uniform_fallback\n");
}

void test_address_parity_and_bijection() {
    using namespace haro::core::mih1_hotpin;
    const auto plan = build_plan(kL, kE, kKv6ExpertBytes, 7680u, nullptr, 0u);
    const uint64_t vram_base = 0x100000000ull;
    const uint64_t host_base = 0x500000000ull;
    const uint64_t cache_base = host_base;
    std::vector<uint8_t> seen_slot(plan.n_vram, 0u);
    uint32_t n_hit = 0u, n_miss = 0u;
    for (uint32_t l = 0u; l < kL; ++l) {
        const uint64_t h_layer = host_base + uint64_t(l) * kE * kKv6ExpertBytes;
        for (uint32_t e = 0u; e < kE; ++e) {
            const size_t id = size_t(l) * kE + e;
            const int32_t s = plan.vram_slot[id];
            const uint64_t off = resolve_slot_offset(l, e, kE, kKv6ExpertBytes, s, vram_base, h_layer, cache_base);
            const uint64_t addr = cache_base + off;
            if (s >= 0) {
                CHECK(uint32_t(s) < plan.n_vram);
                CHECK(!seen_slot[size_t(s)]);
                seen_slot[size_t(s)] = 1u;
                CHECK(plan.slot_owner[size_t(s)] == int32_t(id));
                CHECK(addr >= vram_base && addr + kKv6ExpertBytes <= vram_base + plan.vram_bytes);
                ++n_hit;
            } else {
                CHECK(addr == h_layer + uint64_t(e) * kKv6ExpertBytes);
                CHECK(addr >= host_base && addr + kKv6ExpertBytes <= host_base + kTotal * kKv6ExpertBytes);
                ++n_miss;
            }
        }
    }
    CHECK(n_hit == 7680u && n_miss == 2560u);
    std::printf("PASS test_address_parity_and_bijection\n");
}

void test_live_zipf_heat_lru() {
    using namespace haro::core::mih1_hotpin;
    constexpr uint32_t n_vram = 7680u;  // 75% capacity
    const auto plan = build_plan(kL, kE, kKv6ExpertBytes, n_vram, nullptr, 0u);

    Mih1HotpinConfig cfg{};
    cfg.promote_hysteresis = 2u;
    cfg.hysteresis_mult = 2u;
    cfg.decay_shift = 6u;
    cfg.decay_interval = 20u;
    cfg.init_uniform_heat = 64u;

    Mih1HotpinCache cache;
    CHECK(cache.init_from_plan(plan, cfg));
    CHECK(cache.verify_bijection());

    const std::string startup = cache.format_startup_line();
    CHECK(startup.find("haro mih1-hotpin: resident=7680/10240 (75.0%, 9000.0 MiB VRAM, 3000.0 MiB pinned host, profile=uniform)") != std::string::npos);

    // Build Zipfian CDF (alpha = 1.25) over 256 experts, shifted per layer so some hot experts start COLD
    // under the uniform 0..191 initial placement (forcing real live promotions & evictions!).
    std::vector<double> cdf(kE, 0.0);
    double sum = 0.0;
    for (uint32_t r = 0u; r < kE; ++r) {
        sum += 1.0 / std::pow(double(r + 1u), 1.25);
        cdf[r] = sum;
    }
    for (double& v : cdf) v /= sum;

    std::mt19937 rng(42u);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    Mih1HotpinSwap swaps[8];
    int32_t ids[8];

    uint64_t half_hits_base = 0u;
    uint64_t half_acc_base = 0u;

    // 10,000 synthetic Zipfian steps (top-8 routing per step across cycling layers).
    for (uint32_t step = 0u; step < 10000u; ++step) {
        if (step == 5000u) {
            half_hits_base = cache.stats().hits;
            half_acc_base = cache.stats().accesses;
        }
        const uint32_t l = step % kL;
        for (int k = 0; k < 8; ++k) {
            const double p = u01(rng);
            const auto it = std::lower_bound(cdf.begin(), cdf.end(), p);
            const uint32_t rank = static_cast<uint32_t>(
                (std::min<size_t>)(static_cast<size_t>(it - cdf.begin()), kE - 1u));
            // Rotate ranks so the hottest experts start in the cold band [192..255] on half the layers.
            const uint32_t offset = (l % 2u == 0u) ? 200u : 0u;
            ids[k] = static_cast<int32_t>((rank + offset) % kE);
        }
        const size_t n_sw = cache.observe_layer_routing(l, ids, 8u, swaps, 8u);
        for (size_t i = 0u; i < n_sw; ++i) {
            CHECK(swaps[i].slot >= 0 && uint32_t(swaps[i].slot) < n_vram);
            CHECK(cache.slot_of(swaps[i].promote_layer, swaps[i].promote_expert) == swaps[i].slot);
            CHECK(cache.slot_of(swaps[i].evict_layer, swaps[i].evict_expert) == -1);
        }
        if ((step & 63u) == 0u || n_sw > 0u) {
            CHECK(cache.verify_bijection());
        }
    }
    CHECK(cache.verify_bijection());
    const auto& st = cache.stats();
    const double steady_hit_pct =
        100.0 * static_cast<double>(st.hits - half_hits_base) /
        static_cast<double>(st.accesses - half_acc_base);
    std::printf("PASS test_live_zipf_heat_lru (%s steady_5k=%.2f%%)\n",
                cache.format_hits_line().c_str(), steady_hit_pct);
    CHECK(st.promotions > 0u);
    CHECK(st.hit_rate_pct() > 94.0);
    CHECK(steady_hit_pct > 95.0);
}

void test_p2j_unlock_profile_coda_and_prefill() {
    using namespace haro::core::mih1_hotpin;
    // 1. HARO_RI554=1 allowed on MIH1 (for --tier 12gb / --tier 8gb), denied on non-MIH1 or explicit mode=0
    CHECK(ri554_allows_mih1(true, -1));
    CHECK(ri554_allows_mih1(true, 1));
    CHECK(!ri554_allows_mih1(true, 0));
    CHECK(!ri554_allows_mih1(false, -1));

    // 2. CoDA 160 MiB headroom reservation: ONLY when CoDA + splat_kv are active for > 64K context!
    // At 64K with CoDA/splat_kv OFF, give 100% of that 160 MiB back to resident hot experts.
    CHECK(coda_headroom_mib(true, 65536, false) == 0);
    CHECK(coda_headroom_mib(true, 65536, true) == 0);
    CHECK(coda_headroom_mib(true, 262144, true) == 160);
    CHECK(coda_headroom_mib(true, 262144, false) == 0);
    CHECK(coda_headroom_mib(false, 262144, true) == 0);

    // 3. Auto-discovery checks --pack dir AND its parent dir (forward slashes: portable on Windows + Linux POSIX!)
    const auto cands = profile_candidate_paths({"D:/models/UD-IQ2_XXS/pack-trunk40"}, /*check_is_file=*/false);
    CHECK(cands.size() >= 4u);
    const std::string want_parent = (std::filesystem::path("D:/models/UD-IQ2_XXS") / "expert-profile-40x256.bin").lexically_normal().string();
    CHECK(std::find(cands.begin(), cands.end(), want_parent) != cands.end());

    // 4. Prefill swap suppression + end-of-prefill batch flush preserves bijection
    const auto plan = build_plan(kL, kE, kKv6ExpertBytes, 7680u, nullptr, 0u);
    Mih1HotpinConfig cfg{};
    cfg.promote_hysteresis = 2u;
    cfg.hysteresis_mult = 2u;
    cfg.init_uniform_heat = 64u;
    Mih1HotpinCache cache;
    CHECK(cache.init_from_plan(plan, cfg));
    cache.set_prefill_active(true);
    CHECK(cache.prefill_active());
    Mih1HotpinSwap swaps[8];
    // Cold expert 250 hit 4 times on layer 0 during prefill -> 0 live swaps emitted!
    const int32_t cold_ids[4] = {250, 250, 250, 250};
    CHECK(cache.observe_layer_routing(0u, cold_ids, 4u, swaps, 8u) == 0u);
    CHECK(cache.slot_of(0u, 250u) == -1);
    CHECK(cache.stats().promotions == 0u);
    // End-of-prefill flush promotes expert 250 cleanly and preserves bijection!
    cache.set_prefill_active(false);
    const size_t nf = cache.flush_pending_swaps(swaps, 8u);
    CHECK(nf == 1u);
    CHECK(swaps[0].promote_layer == 0u && swaps[0].promote_expert == 250u);
    CHECK(cache.slot_of(0u, 250u) == swaps[0].slot);
    CHECK(cache.verify_bijection());
    // 5. RI-569/RI-569b DMA scratch-ring (48 slots ON / 32 slots OFF) + auto-per-tier STAGE_DECODE + 8/12 GiB cap
    CHECK(Mih1DmaScratchRing::kDefaultSlots == 48u);
    CHECK(Mih1DmaScratchRing::kCompactSlots == 32u);
    CHECK(uint64_t(Mih1DmaScratchRing::kDefaultSlots) * kKv6ExpertBytes == 58982400ull);
    CHECK(uint64_t(Mih1DmaScratchRing::kCompactSlots) * kKv6ExpertBytes == 39321600ull);
    CHECK(!allow_d2d_promote_lookup(true));
    CHECK(allow_d2d_promote_lookup(false));
    CHECK(decode_stage_env_override() == -1);
    CHECK(decode_stage_enabled_from_env());

    // Auto-per-tier decode_stage policy (<30% resident -> ON, >=30% -> OFF) + explicit env 0/1 override:
    const char* ds_src = nullptr;
    CHECK(auto_decode_stage(1659u, 10240u) == true);
    CHECK(auto_decode_stage(4400u, 10240u) == false);
    CHECK(auto_decode_stage(7871u, 10240u) == false);
    CHECK(resolve_decode_stage(1659u, 10240u, -1, &ds_src) == true && std::strcmp(ds_src, "auto") == 0);
    CHECK(resolve_decode_stage(4400u, 10240u, -1, &ds_src) == false && std::strcmp(ds_src, "auto") == 0);
    CHECK(resolve_decode_stage(7871u, 10240u, -1, &ds_src) == false && std::strcmp(ds_src, "auto") == 0);
    CHECK(resolve_decode_stage(1659u, 10240u, 0, &ds_src) == false && std::strcmp(ds_src, "env") == 0);
    CHECK(resolve_decode_stage(7871u, 10240u, 1, &ds_src) == true && std::strcmp(ds_src, "env") == 0);

    Mih1DmaScratchRing ring;
    CHECK(ring.init(Mih1DmaScratchRing::kDefaultSlots, kKv6ExpertBytes));
    bool need_h2d = false;
    const int32_t s0 = ring.stage_or_reuse(100, need_h2d);
    CHECK(s0 == 0 && need_h2d);
    const int32_t s0_dup = ring.stage_or_reuse(100, need_h2d);
    CHECK(s0_dup == 0 && !need_h2d && ring.ring_hits() == 1u && ring.staged_experts() == 1u);
    CHECK(ring.acquire_for_d2d_promote(100) == 0 && ring.d2d_promotes() == 1u);
    CHECK(ring.acquire_for_d2d_promote(999) == -1 && ring.d2d_promotes() == 1u);
    for (int i = 1; i <= 48; ++i) {
        (void) ring.stage_or_reuse(200 + i, need_h2d);
        CHECK(need_h2d);
    }
    CHECK(ring.find(100) == -1);  // wrapped cleanly after 48 new experts
    CHECK(ring.find(248) == 0);

    // Simulated --tier 8gb (<10 GiB -> 768 MiB cap reserve) and --tier 12gb (>=10 GiB -> 1216 MiB cap reserve):
    const uint64_t phys16 = 16376ull * kMiB;
    const uint64_t free16 = (16376ull - 3000ull) * kMiB;
    const uint64_t keep = 1200ull * kMiB;
    const uint64_t b_8g = compute_capped_budget_bytes(phys16, free16, keep, 8090ull * kMiB);
    CHECK(b_8g == (8090ull - 3000ull - 768ull) * kMiB);
    CHECK((3000ull * kMiB) + b_8g + (768ull * kMiB) <= 8090ull * kMiB);
    const uint64_t b_12g = compute_capped_budget_bytes(phys16, free16, keep, 12032ull * kMiB);
    CHECK(b_12g == (12032ull - 3000ull - 1200ull) * kMiB);
    CHECK((3000ull * kMiB) + b_12g + (1200ull * kMiB) <= 12032ull * kMiB);
    const uint64_t dma_ring_48 = uint64_t(Mih1DmaScratchRing::kDefaultSlots) * kKv6ExpertBytes;
    const uint64_t dma_ring_32 = uint64_t(Mih1DmaScratchRing::kCompactSlots) * kKv6ExpertBytes;
    const uint64_t b_uncapped = compute_capped_budget_bytes(phys16, free16, keep, 0ull);
    CHECK(b_uncapped == free16 - keep);
    const uint64_t b_uncapped_ex = compute_capped_budget_bytes(phys16, free16, keep, 0ull, dma_ring_48);
    CHECK(b_uncapped_ex == free16 - keep - dma_ring_48);

    // Realistic p2n regression tests: total=16300 MiB, free=10700 MiB (used=5600 MiB)
    // Gb12 AUTO-OFF uses 32-slot ring (37.50 MiB); Gb8 AUTO-ON uses 48-slot ring (56.25 MiB).
    const uint64_t r_tot = 16300ull * kMiB;
    const uint64_t r_free = 10700ull * kMiB;
    const uint64_t r_used = r_tot - r_free;
    const uint64_t b_gb12_48 = compute_capped_budget_bytes(r_tot, r_free, 5250ull * kMiB, 12032ull * kMiB, dma_ring_48);
    const uint64_t b_gb12_32 = compute_capped_budget_bytes(r_tot, r_free, 5250ull * kMiB, 12032ull * kMiB, dma_ring_32);
    const uint64_t b_gb12_coda = compute_capped_budget_bytes(r_tot, r_free, 5250ull * kMiB, 12032ull * kMiB, (160ull * kMiB) + dma_ring_32);
    const uint64_t b_gb8 = compute_capped_budget_bytes(r_tot, r_free, 700ull * kMiB, 8090ull * kMiB, dma_ring_48);
    // p2o: Gb8 >=128K Splat-KV adds 768 MiB extra reserve; Gb8 64K, Gb12, Gb16/24G stay unchanged.
    const uint64_t gb8_splat_ex = splat_extra_reserve_bytes(8090ull * kMiB, true);
    const uint64_t b_gb8_128k_splat = compute_capped_budget_bytes(r_tot, r_free, 700ull * kMiB, 8090ull * kMiB, dma_ring_48 + gb8_splat_ex);
    CHECK(gb8_splat_ex == 768ull * kMiB);
    CHECK(splat_extra_reserve_bytes(8090ull * kMiB, false) == 0ull);
    CHECK(splat_extra_reserve_bytes(12032ull * kMiB, true) == 0ull);
    CHECK(splat_extra_reserve_bytes(0ull, true) == 0ull);
    CHECK(b_gb12_48 == (12032ull - 5600ull - 1216ull) * kMiB - dma_ring_48);
    CHECK(b_gb12_32 == b_gb12_48 + (dma_ring_48 - dma_ring_32));
    CHECK(r_used + b_gb12_32 + (1000ull * kMiB) <= 12032ull * kMiB);
    CHECK(b_gb12_coda + (160ull * kMiB) == b_gb12_32);
    CHECK(b_gb8 == (8090ull - 5600ull - 700ull) * kMiB - dma_ring_48);
    CHECK(b_gb8_128k_splat + (768ull * kMiB) == b_gb8);
    CHECK(r_used + b_gb8 + (600ull * kMiB) <= 8090ull * kMiB);
    std::printf("P2O_BUDGETS Gb12_48=%.2f_MiB(%llu_B) Gb12_32=%.2f_MiB(%llu_B) Gb12_coda160_32=%.2f_MiB(%llu_B) Gb8_64K=%.2f_MiB(%llu_B) Gb8_128K_splat=%.2f_MiB(%llu_B) splat_extra=%.2f_MiB ring48=%.2f_MiB ring32=%.2f_MiB\n",
                double(b_gb12_48) / double(kMiB), static_cast<unsigned long long>(b_gb12_48),
                double(b_gb12_32) / double(kMiB), static_cast<unsigned long long>(b_gb12_32),
                double(b_gb12_coda) / double(kMiB), static_cast<unsigned long long>(b_gb12_coda),
                double(b_gb8) / double(kMiB), static_cast<unsigned long long>(b_gb8),
                double(b_gb8_128k_splat) / double(kMiB), static_cast<unsigned long long>(b_gb8_128k_splat),
                double(gb8_splat_ex) / double(kMiB),
                double(dma_ring_48) / double(kMiB),
                double(dma_ring_32) / double(kMiB));

    std::printf("PASS test_p2j_unlock_profile_coda_and_prefill\n");
}

}  // namespace

int main() {
    try {
        test_tier_budgets();
        test_profile_ranking_and_uniform_fallback();
        test_address_parity_and_bijection();
        test_live_zipf_heat_lru();
        test_p2j_unlock_profile_coda_and_prefill();
        std::printf("MIH1_HOTPIN_HOST_ALL_PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

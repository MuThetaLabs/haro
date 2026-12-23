// src/core/photon_prefill_host_test.cpp - CPU-only unit test for PHOTON cold-prefill policy and window map.
// Run with CUDA_VISIBLE_DEVICES=-1 (zero CUDA calls).
#include "haro/prefill/photon_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_checks = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", label.c_str());
    if (!ok) {
        std::fflush(stdout);
        std::exit(1);
    }
}

void verify_window_invariants(const haro::prefill::PhotonWindowMap& wm, int64_t super_pos, int64_t sn,
                              int64_t prompt_end, const haro::prefill::PhotonConfig& cfg, const std::string& tag) {
    check(wm.n_comp == (int64_t) wm.win_start.size() && wm.n_comp == (int64_t) wm.win_len.size(),
          tag + ": array sizes match n_comp");
    check((int64_t) wm.tok_to_comp.size() == sn, tag + ": tok_to_comp size == sn");
    check(wm.n_comp <= haro::prefill::photon_max_comp_rows(sn, cfg), tag + ": n_comp <= photon_max_comp_rows");

    int64_t cursor = 0;
    for (int64_t c = 0; c < wm.n_comp; ++c) {
        const int32_t s0 = wm.win_start[(size_t) c];
        const int32_t wl = wm.win_len[(size_t) c];
        if ((int64_t) s0 != cursor || wl < 1 || wl > cfg.stride) {
            check(false, tag + ": contiguous non-overlapping partition at c=" + std::to_string(c));
        }
        for (int32_t k = 0; k < wl; ++k) {
            if (wm.tok_to_comp[(size_t) (s0 + k)] != (int32_t) c) {
                check(false, tag + ": inverse mapping tok_to_comp");
            }
        }
        cursor += wl;
    }
    check(cursor == sn, tag + ": sum(win_len) == sn");

    const int64_t tail_start = std::max<int64_t>(0, prompt_end - (int64_t) cfg.tail_guard);
    for (int64_t r = 0; r < sn; ++r) {
        const int64_t pos = super_pos + r;
        const bool guarded = pos < cfg.head_guard || pos >= tail_start;
        const int32_t cid = wm.tok_to_comp[(size_t) r];
        if (guarded) {
            if (wm.win_len[(size_t) cid] != 1 || wm.win_start[(size_t) cid] != (int32_t) r) {
                check(false, tag + ": guarded token at pos=" + std::to_string(pos) + " must stay 1:1");
            }
        }
    }
    check(true, tag + ": all head & tail guard tokens exact 1:1");
}

}  // namespace

int main() {
    using namespace haro::prefill;

    // 1. Default config is OFF
    {
        const PhotonConfig def = photon_config_from(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        check(!def.on, "P1: default config is OFF");
        check(def.layers == 8 && def.stride == 4 && def.tail_guard == 64 && def.head_guard == 64 && def.min_tokens == 2048 && def.mean_mode,
              "P1: default parameters match spec");
        for (int64_t l = 0; l < 40; ++l)
            check(!photon_layer_active(def, l, 40, 32768), "P1: OFF config inactive at layer " + std::to_string(l));
    }

    // 2. Layer gating: last 8 layers of 40 (L32..39 active, L0..31 inactive), min_tokens respected
    {
        const PhotonConfig cfg = photon_config_from("1", "8", "4", "64", "64", "2048", "mean");
        check(cfg.on && cfg.layers == 8 && cfg.stride == 4 && cfg.mean_mode, "P2: parsed stride=4 mean config");
        bool early_ok = true, late_ok = true;
        for (int64_t l = 0; l < 32; ++l) early_ok = early_ok && !photon_layer_active(cfg, l, 40, 32768);
        for (int64_t l = 32; l < 40; ++l) late_ok = late_ok && photon_layer_active(cfg, l, 40, 32768);
        check(early_ok, "P2: L0..31 inactive");
        check(late_ok, "P2: L32..39 active");
        check(!photon_layer_active(cfg, 39, 40, 1024), "P2: prompt_end < min_tokens stays inactive");
        check(photon_layer_active(cfg, 39, 40, 2048), "P2: prompt_end == min_tokens activates");
    }

    // 3. Stride=4 window maps across multi-super-chunk 32K prompt (head + middle + tail)
    {
        const PhotonConfig cfg = photon_config_from("1", "8", "4", "64", "64", "2048", "mean");
        const int64_t prompt_end = 35158;
        const int64_t S = 8192;
        int64_t total_comp = 0;
        for (int64_t pos = 0; pos < prompt_end; pos += S) {
            const int64_t sn = std::min(S, prompt_end - pos);
            const PhotonWindowMap wm = build_photon_window_map(pos, sn, prompt_end, cfg);
            verify_window_invariants(wm, pos, sn, prompt_end, cfg, "P3_s4_pos" + std::to_string(pos));
            total_comp += wm.n_comp;
        }
        const double ratio = (double) prompt_end / (double) total_comp;
        check(ratio > 3.90 && ratio <= 4.01, "P3: 32K stride=4 compression ratio ~3.98x (got " + std::to_string(ratio) + ")");
    }

    // 4. Stride=8 window maps across 256K prompt + tail-only super-chunk
    {
        const PhotonConfig cfg = photon_config_from("1", "8", "8", "64", "64", "2048", "first");
        check(!cfg.mean_mode && cfg.stride == 8, "P4: parsed stride=8 first mode");
        const int64_t prompt_end = 257458;
        const int64_t S = 8192;
        int64_t total_comp = 0;
        for (int64_t pos = 0; pos < prompt_end; pos += S) {
            const int64_t sn = std::min(S, prompt_end - pos);
            const PhotonWindowMap wm = build_photon_window_map(pos, sn, prompt_end, cfg);
            if (pos == 0 || pos + S >= prompt_end || pos == 131072)
                verify_window_invariants(wm, pos, sn, prompt_end, cfg, "P4_s8_pos" + std::to_string(pos));
            total_comp += wm.n_comp;
        }
        const double ratio = (double) prompt_end / (double) total_comp;
        check(ratio > 7.90 && ratio <= 8.01, "P4: 256K stride=8 compression ratio ~7.99x (got " + std::to_string(ratio) + ")");

        // Tiny final super-chunk fully inside tail guard -> n_comp == sn
        const PhotonWindowMap tiny = build_photon_window_map(prompt_end - 32, 32, prompt_end, cfg);
        verify_window_invariants(tiny, prompt_end - 32, 32, prompt_end, cfg, "P4_tiny_tail");
        check(tiny.n_comp == 32, "P4: super-chunk inside tail guard has n_comp == sn");
    }

    // 5. Clamping edge cases
    {
        const PhotonConfig clamped = photon_config_from("1", "999", "99", "-5", "999999", "-10", "mean");
        check(clamped.layers == 128 && clamped.stride == 16 && clamped.tail_guard == 0 && clamped.head_guard == 16384 && clamped.min_tokens == 0,
              "P5: env bounds clamping");
    }

    std::printf("photon_prefill_host_test: ALL %d checks PASSED\n", g_checks);
    return 0;
}

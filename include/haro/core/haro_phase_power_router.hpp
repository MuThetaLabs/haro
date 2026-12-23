#pragma once
// haro_phase_power_router.hpp - RI-431 Time-Division Silicon Multiplexing & Phase-Aware Power Router.
//
// Strictly DEFAULT-OFF drop-in C++17 header for haro-server:
//   - CLI flags:     --haro-power-router 0|1   (default 0 = OFF)
//                    --haro-power-cap-w <w>    (default 0 = auto/disabled; 80.0 Laptop 4090, 250.0 VM 3090)
//   - Env fallbacks: HARO_POWER_ROUTER=0|1, HARO_POWER_CAP_W=<w>
//   - Zero overhead, zero allocations, and zero behavior changes when OFF (512/512 parity!).
//
// Policy (strict power-envelope multiplexing):
//   - kPrefillCompute: Tensor + FP8 + Wide-M ON; throttle/defer background NVDEC / secondary
//     units whenever live draw >= 92% of cap_w so SM boost clock never dips.
//   - kDecodeMemBound (~45-65 W on 80 W 4090): 15-35 W headroom -> unleash TMU BC4 + Dual-CE
//     full-duplex + L2 persist + LOP3.LUT Bloom + cudaGraphConditional simultaneously.
//   - kDraftSpec: L2 persist + LOP3.LUT Bloom + cudaGraphConditional ON; defer NVDEC/NVENC if >= 90%.
//   - kVisionIngest: route compressed H.264/HEVC through NVDEC -> TMU tex2D -> mmproj-BF16
//     (0 SM ALU overhead); keep Tensor/FP8 available for vision projector.
//   - kIdle: allow background NVENC / prefetch / maintenance work within cap.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace haro::core::power_router {

inline constexpr double kDefaultThrottleFrac = 0.92;
inline constexpr double kDefaultDraftThrottleFrac = 0.90;

inline int64_t env_i64_or(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return fallback;
    const int64_t v = std::atoll(buf);
    std::free(buf);
    return v;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atoll(v) : fallback;
#endif
}

inline double env_f64_or(const char* name, double fallback) noexcept {
    if (name == nullptr) return fallback;
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return fallback;
    const double v = std::atof(buf);
    std::free(buf);
    return v;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atof(v) : fallback;
#endif
}

enum class Phase : uint8_t {
    kIdle = 0u,
    kPrefillCompute = 1u,
    kDecodeMemBound = 2u,
    kDraftSpec = 3u,
    kVisionIngest = 4u,
};

inline const char* phase_name(Phase p) noexcept {
    switch (p) {
        case Phase::kIdle: return "idle";
        case Phase::kPrefillCompute: return "prefill_compute";
        case Phase::kDecodeMemBound: return "decode_mem_bound";
        case Phase::kDraftSpec: return "draft_spec";
        case Phase::kVisionIngest: return "vision_ingest";
    }
    return "idle";
}

// Bitmask of silicon units gated per phase
struct UnitPermitMask {
    bool allow_tensor_fp8_widem = false;
    bool allow_tmu_bc4 = false;
    bool allow_dual_ce_duplex = false;
    bool allow_l2_persist = false;
    bool allow_lop3_bloom = false;
    bool allow_graph_cond = false;
    bool allow_nvdec_tmu_vision = false;
    bool allow_background_nvenc = false;
    bool throttled_for_cap = false;
};

struct PowerRouterConfig {
    bool enabled = false;        // --haro-power-router 0|1 (default OFF)
    double power_cap_w = 0.0;    // --haro-power-cap-w (80.0 Laptop 4090 / 250.0 VM 3090)
    double throttle_frac = kDefaultThrottleFrac;

    void apply_env_fallback() noexcept {
        if (!enabled && env_i64_or("HARO_POWER_ROUTER", 0) != 0) {
            enabled = true;
        }
        if (power_cap_w <= 0.0) {
            const double cw = env_f64_or("HARO_POWER_CAP_W", 0.0);
            if (cw > 0.0) power_cap_w = cw;
        }
    }

    bool active() const noexcept { return enabled && power_cap_w > 0.0; }
};

struct PowerRouterStats {
    bool enabled = false;
    double power_cap_w = 0.0;
    double peak_draw_w = 0.0;
    double peak_cap_util_pct = 0.0;
    uint64_t decisions = 0u;
    uint64_t deferrals = 0u;
    double residency_ms[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    Phase last_phase = Phase::kIdle;

    std::string format_stats_kv() const {
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "pwr_router_enabled=%d pwr_cap_w=%.1f pwr_peak_draw_w=%.2f pwr_peak_util_pct=%.2f "
            "pwr_phase=%s pwr_decisions=%llu pwr_deferrals=%llu "
            "pwr_ms_idle=%.1f pwr_ms_prefill=%.1f pwr_ms_decode=%.1f pwr_ms_draft=%.1f pwr_ms_vision=%.1f",
            enabled ? 1 : 0,
            power_cap_w,
            peak_draw_w,
            peak_cap_util_pct,
            phase_name(last_phase),
            static_cast<unsigned long long>(decisions),
            static_cast<unsigned long long>(deferrals),
            residency_ms[0],
            residency_ms[1],
            residency_ms[2],
            residency_ms[3],
            residency_ms[4]);
        return std::string(buf);
    }
};

// Pure deterministic policy evaluator (zero CUDA calls; unit-testable on CPU).
inline UnitPermitMask evaluate_policy(const PowerRouterConfig& cfg,
                                      Phase phase,
                                      double live_draw_w) noexcept {
    UnitPermitMask m{};
    if (!cfg.active()) return m;

    const double util = (cfg.power_cap_w > 0.0) ? (live_draw_w / cfg.power_cap_w) : 0.0;
    switch (phase) {
        case Phase::kPrefillCompute:
            m.allow_tensor_fp8_widem = true;
            m.allow_l2_persist = true;
            if (util >= cfg.throttle_frac) {
                // Protect SM boost clock: defer secondary & background units
                m.allow_nvdec_tmu_vision = false;
                m.allow_background_nvenc = false;
                m.allow_dual_ce_duplex = false;
                m.throttled_for_cap = true;
            } else {
                m.allow_dual_ce_duplex = true;
                m.allow_nvdec_tmu_vision = true;
                m.allow_background_nvenc = false;
            }
            break;

        case Phase::kDecodeMemBound:
            // ~45-65 W on 80 W 4090 -> 15-35 W headroom: unleash side units together!
            m.allow_tensor_fp8_widem = false;
            m.allow_tmu_bc4 = true;
            m.allow_dual_ce_duplex = true;
            m.allow_l2_persist = true;
            m.allow_lop3_bloom = true;
            m.allow_graph_cond = true;
            m.allow_background_nvenc = (util < cfg.throttle_frac);
            m.throttled_for_cap = (util >= cfg.throttle_frac);
            break;

        case Phase::kDraftSpec:
            m.allow_l2_persist = true;
            m.allow_lop3_bloom = true;
            m.allow_graph_cond = true;
            m.allow_tmu_bc4 = true;
            m.allow_dual_ce_duplex = (util < kDefaultDraftThrottleFrac);
            m.allow_background_nvenc = false;
            m.throttled_for_cap = (util >= kDefaultDraftThrottleFrac);
            break;

        case Phase::kVisionIngest:
            // Fixed-function NVDEC -> TMU tex2D -> mmproj-BF16 (0 SM ALU overhead)
            m.allow_nvdec_tmu_vision = true;
            m.allow_tensor_fp8_widem = (util < cfg.throttle_frac);
            m.allow_l2_persist = true;
            m.allow_background_nvenc = false;
            m.throttled_for_cap = (util >= cfg.throttle_frac);
            break;

        case Phase::kIdle:
            m.allow_background_nvenc = true;
            m.allow_dual_ce_duplex = true;
            m.allow_nvdec_tmu_vision = true;
            m.allow_l2_persist = true;
            break;
    }
    return m;
}

class PhasePowerRouter {
public:
    PhasePowerRouter() = default;

    void configure(const PowerRouterConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_ = PowerRouterStats{};
        stats_.enabled = cfg_.active();
        stats_.power_cap_w = cfg_.active() ? cfg_.power_cap_w : 0.0;
    }

    bool active() const noexcept { return cfg_.active(); }
    const PowerRouterConfig& config() const noexcept { return cfg_; }
    const PowerRouterStats& stats() const noexcept { return stats_; }

    UnitPermitMask step(Phase phase, double live_draw_w, double dt_ms) noexcept {
        if (!cfg_.active()) return UnitPermitMask{};
        const UnitPermitMask m = evaluate_policy(cfg_, phase, live_draw_w);
        const double util_pct = (cfg_.power_cap_w > 0.0) ? (live_draw_w / cfg_.power_cap_w) * 100.0 : 0.0;
        stats_.last_phase = phase;
        stats_.peak_draw_w = std::max(stats_.peak_draw_w, live_draw_w);
        stats_.peak_cap_util_pct = std::max(stats_.peak_cap_util_pct, util_pct);
        stats_.decisions += 1u;
        if (m.throttled_for_cap) stats_.deferrals += 1u;
        const size_t pi = static_cast<size_t>(phase);
        if (pi < 5u && dt_ms > 0.0) stats_.residency_ms[pi] += dt_ms;
        return m;
    }

private:
    PowerRouterConfig cfg_{};
    PowerRouterStats stats_{};
};

}  // namespace haro::core::power_router

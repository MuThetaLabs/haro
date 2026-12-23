#pragma once
// haro_unbound_ctx_gate.hpp - RI-419 Threshold-Gated Unbound Context Router.
//
// Drop-in C++17 header implementing:
//   - Strictly opt-in default-OFF (--haro-splat-threshold-tok N, HARO_SPLAT_THRESHOLD_TOK=N,
//     default 0 = exact legacy behavior -> 512/512 parity guaranteed!).
//   - Keeps full_index VRAM ATH speed for all live sequence lengths <= N tokens (e.g., 262,144),
//     and dynamically activates Splat-Tree + ScaleShift Q4 cold pages strictly > N tokens on a
//     single live server without restarting!
//   - Includes hysteresis band on session reset/truncation back below threshold so boundary queries
//     never oscillate between full_index and Splat-Tree.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace haro::core::unbound_ctx {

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

enum class CtxRouteMode : uint8_t {
    kLegacyStatic = 0u,            // threshold_tok == 0 -> untouched r96 static --splat-kv routing
    kFullIndexVram = 1u,           // live_ctx <= threshold_tok -> full_index VRAM ATH speed
    kSplatTreeScaleShiftQ4 = 2u,   // live_ctx >  threshold_tok -> Splat-Tree + ScaleShift Q4 unbound
};

struct UnboundCtxGateConfig {
    int64_t splat_threshold_tok = 0;   // Strictly opt-in default-OFF (--haro-splat-threshold-tok 0)
    int64_t unbound_splat_ctx = 0;     // Haro v13 r5 RI-470 (--haro-unbound-splat-ctx N, >= N trigger; 0 = off)
    bool splat_at_or_above = false;    // false = legacy strict > threshold; true = RI-470 >= threshold
    int64_t exit_hysteresis_tok = 4096;  // Drop below (threshold - hysteresis) before returning to full_index
    bool enable_splat_tree_above = true;
    bool enable_scaleshift_q4_above = true;
    bool disable_precog_gate_above = true;  // Enforce HARO_PRECOG_GATE=0 whenever Splat-KV activates

    void apply_env_fallback() noexcept {
        if (unbound_splat_ctx <= 0) {
            const int64_t ev_u = env_i64_or("HARO_UNBOUND_SPLAT_CTX", 0);
            if (ev_u > 0) unbound_splat_ctx = ev_u;
        }
        if (unbound_splat_ctx > 0) {
            splat_threshold_tok = unbound_splat_ctx;
            splat_at_or_above = true;
            return;
        }
        if (splat_threshold_tok <= 0) {
            const int64_t ev = env_i64_or("HARO_SPLAT_THRESHOLD_TOK", 0);
            if (ev > 0) splat_threshold_tok = ev;
        }
    }

    bool enabled() const noexcept { return splat_threshold_tok > 0; }
};

struct CtxRouteDecision {
    CtxRouteMode mode = CtxRouteMode::kLegacyStatic;
    bool use_splat_kv = false;
    bool use_splat_tree = false;
    bool use_scaleshift_q4 = false;
    bool force_precog_gate_off = false;
    bool transitioned = false;
};

struct UnboundCtxGateStats {
    bool active = false;
    int64_t threshold_tok = 0;
    int64_t unbound_splat_ctx = 0;
    int64_t peak_ctx_tokens = 0;
    uint64_t full_index_steps = 0u;
    uint64_t splat_tree_steps = 0u;
    uint64_t transitions_to_splat = 0u;
    uint64_t transitions_to_full = 0u;
    CtxRouteMode current_mode = CtxRouteMode::kLegacyStatic;

    const char* mode_name() const noexcept {
        switch (current_mode) {
            case CtxRouteMode::kLegacyStatic: return "legacy";
            case CtxRouteMode::kFullIndexVram: return "full_index";
            case CtxRouteMode::kSplatTreeScaleShiftQ4: return "splat_tree_q4";
        }
        return "legacy";
    }

    std::string format_stats_kv() const {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "unbound_gate_enabled=%d unbound_gate_threshold_tok=%lld unbound_splat_ctx=%lld unbound_gate_mode=%s "
            "unbound_gate_peak_ctx=%lld unbound_gate_full_steps=%llu unbound_gate_splat_steps=%llu "
            "unbound_gate_to_splat=%llu unbound_gate_to_full=%llu",
            active ? 1 : 0,
            static_cast<long long>(threshold_tok),
            static_cast<long long>(unbound_splat_ctx),
            mode_name(),
            static_cast<long long>(peak_ctx_tokens),
            static_cast<unsigned long long>(full_index_steps),
            static_cast<unsigned long long>(splat_tree_steps),
            static_cast<unsigned long long>(transitions_to_splat),
            static_cast<unsigned long long>(transitions_to_full));
        return std::string(buf);
    }
};

class UnboundCtxGate {
public:
    UnboundCtxGate() = default;

    void init(const UnboundCtxGateConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        if (cfg_.exit_hysteresis_tok < 0) cfg_.exit_hysteresis_tok = 0;
        if (cfg_.splat_threshold_tok > 0 && cfg_.exit_hysteresis_tok >= cfg_.splat_threshold_tok) {
            cfg_.exit_hysteresis_tok = cfg_.splat_threshold_tok / 4;
        }
        stats_ = UnboundCtxGateStats{};
        stats_.active = cfg_.enabled();
        stats_.threshold_tok = cfg_.splat_threshold_tok;
        stats_.unbound_splat_ctx = cfg_.unbound_splat_ctx;
        stats_.current_mode = cfg_.enabled() ? CtxRouteMode::kFullIndexVram : CtxRouteMode::kLegacyStatic;
    }

    bool active() const noexcept { return stats_.active; }
    const UnboundCtxGateConfig& config() const noexcept { return cfg_; }
    const UnboundCtxGateStats& stats() const noexcept { return stats_; }

    /// Evaluate per-step routing decision for live sequence length `live_ctx_tokens`.
    /// When disabled (`threshold == 0`), returns `kLegacyStatic` with zero overrides (`legacy_splat_on` preserved).
    CtxRouteDecision evaluate(int64_t live_ctx_tokens, bool legacy_splat_on = false) noexcept {
        CtxRouteDecision d{};
        if (live_ctx_tokens > stats_.peak_ctx_tokens) stats_.peak_ctx_tokens = live_ctx_tokens;

        if (!stats_.active) {
            d.mode = CtxRouteMode::kLegacyStatic;
            d.use_splat_kv = legacy_splat_on;
            d.use_splat_tree = false;
            d.use_scaleshift_q4 = false;
            d.force_precog_gate_off = legacy_splat_on;
            return d;
        }

        const CtxRouteMode prev = stats_.current_mode;
        CtxRouteMode next = prev;
        if (prev != CtxRouteMode::kSplatTreeScaleShiftQ4) {
            // RI-470: --haro-unbound-splat-ctx triggers at live_ctx >= N; legacy --haro-splat-threshold-tok uses strict >.
            const bool should_splat = cfg_.splat_at_or_above
                ? (live_ctx_tokens >= cfg_.splat_threshold_tok)
                : (live_ctx_tokens > cfg_.splat_threshold_tok);
            if (should_splat) {
                next = CtxRouteMode::kSplatTreeScaleShiftQ4;
            } else {
                next = CtxRouteMode::kFullIndexVram;
            }
        } else {
            // Already in Splat-Tree: require drop strictly <= (threshold - hysteresis) to switch back
            const int64_t exit_floor = cfg_.splat_threshold_tok - cfg_.exit_hysteresis_tok;
            if (live_ctx_tokens <= exit_floor) {
                next = CtxRouteMode::kFullIndexVram;
            }
        }

        if (next != prev) {
            d.transitioned = true;
            if (next == CtxRouteMode::kSplatTreeScaleShiftQ4) stats_.transitions_to_splat++;
            else stats_.transitions_to_full++;
            stats_.current_mode = next;
        }

        d.mode = next;
        if (next == CtxRouteMode::kFullIndexVram) {
            stats_.full_index_steps++;
            d.use_splat_kv = false;
            d.use_splat_tree = false;
            d.use_scaleshift_q4 = false;
            d.force_precog_gate_off = false;
        } else {
            stats_.splat_tree_steps++;
            d.use_splat_kv = true;
            d.use_splat_tree = cfg_.enable_splat_tree_above;
            d.use_scaleshift_q4 = cfg_.enable_scaleshift_q4_above;
            d.force_precog_gate_off = cfg_.disable_precog_gate_above;
        }
        return d;
    }

    /// Explicit session clear/new-conversation reset back to full_index mode without restarting server.
    void reset_session() noexcept {
        if (!stats_.active) return;
        if (stats_.current_mode == CtxRouteMode::kSplatTreeScaleShiftQ4) {
            stats_.transitions_to_full++;
        }
        stats_.current_mode = CtxRouteMode::kFullIndexVram;
    }

private:
    UnboundCtxGateConfig cfg_{};
    UnboundCtxGateStats stats_{};
};

}  // namespace haro::core::unbound_ctx

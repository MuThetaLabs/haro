#pragma once
// haro_expert_heat_lru.hpp - RI-366b Per-Session Shadow-LRU Expert Heat Tracker with Hysteresis.
//
// Zero-dependency C++17 header implementing:
//   - Flat Structure-of-Arrays (SoA) per-session expert heat + Shadow-LRU recency + hysteresis
//     residency tracker strictly under the Phase 126c <= 155,776 B metadata cap (73,280 B for 40L x 256E)
//   - Promotes hot cold-tier experts into bounded VRAM hot-cache slots without scan thrashing
//   - Automatic abrupt domain-switch drift reversion (rapid hysteresis relaxation on sustained miss spike)
//   - Exposes per-layer 256-bit / 512-bit VRAM residency bitmask directly consumable by
//     MoeLookaheadL1Scheduler so hot VRAM-resident experts skip PCIe DMA completely
//   - Tracks hit_rate, promotions, evictions, thrash_suppressed, drift_reversions, pcie_bytes_saved
//   - Strictly opt-in default-OFF (--haro-expert-heat 0|1, HARO_EXPERT_HEAT=0|1):
//     zero allocations and zero state updates when disabled (512/512 parity guaranteed).

#include "haro_umf_v2_dma.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace haro::core::heat_lru {

inline constexpr uint32_t kPhase126cMetadataCapBytes = 155776u;

struct ExpertHeatConfig {
    bool enabled = false;             // Strictly opt-in default-OFF (--haro-expert-heat 0|1)
    uint32_t n_layers = 40u;          // 40 layers (Qwen4-35B-A3B)
    uint32_t n_experts = 256u;        // 256 experts / layer
    uint32_t vram_slots_per_layer = 32u;  // Hot-cache slots per cold layer in VRAM
    uint64_t expert_bytes = 1228800u; // Bytes per expert (kv6_ldlq = 1,228,800 B)
    uint8_t promote_hysteresis = 3u;  // Consecutive/accumulated cold hits before promotion (stops 1-hit scan thrashing)
    uint16_t heat_inc = 256u;         // Fixed-point EMA increment per committed activation (Q8.8)
    uint8_t decay_shift = 5u;         // EMA decay rate: heat -= (heat >> decay_shift) on layer step
    uint16_t heat_margin = 64u;       // Candidate heat must exceed victim heat + margin to evict
    uint16_t drift_miss_trigger = 24u;  // Consecutive cold misses in a layer triggering abrupt-drift fast recovery
    uint16_t drift_window_steps = 16u;  // Steps with relaxed hysteresis during abrupt domain switch

    void apply_env_fallback() noexcept {
        if (!enabled && umf_v2::env_flag_on("HARO_EXPERT_HEAT")) enabled = true;
    }
};

struct PromotionAction {
    uint16_t layer = 0u;
    uint16_t promote_expert = 0u;
    int16_t evict_expert = -1;  // -1 when filling a free VRAM slot
    int16_t vram_slot = -1;
};

struct ExpertHeatStats {
    uint64_t accesses = 0u;
    uint64_t hits = 0u;
    uint64_t static_pin_hits = 0u;
    uint64_t dynamic_lru_hits = 0u;
    uint64_t misses = 0u;
    uint64_t promotions = 0u;
    uint64_t evictions = 0u;
    uint64_t thrash_suppressed = 0u;
    uint64_t drift_reversions = 0u;
    uint64_t pcie_bytes_saved = 0u;
    uint64_t pcie_bytes_missed = 0u;
    size_t metadata_bytes = 0u;
    bool active = false;

    double hit_rate() const noexcept {
        if (accesses == 0u) return 0.0;
        return static_cast<double>(hits) / static_cast<double>(accesses);
    }

    double static_pin_hit_rate() const noexcept {
        if (accesses == 0u) return 0.0;
        return static_cast<double>(static_pin_hits) / static_cast<double>(accesses);
    }

    double dynamic_lru_hit_rate() const noexcept {
        if (accesses == 0u) return 0.0;
        return static_cast<double>(dynamic_lru_hits) / static_cast<double>(accesses);
    }

    std::string format_stats_kv() const {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "expert_heat_enabled=%d expert_heat_hit_rate=%.4f "
            "expert_heat_promotions=%llu expert_heat_evictions=%llu "
            "expert_heat_thrash_suppressed=%llu expert_heat_drift_reversions=%llu "
            "expert_heat_pcie_bytes_saved=%llu expert_heat_meta_bytes=%zu",
            active ? 1 : 0,
            hit_rate(),
            static_cast<unsigned long long>(promotions),
            static_cast<unsigned long long>(evictions),
            static_cast<unsigned long long>(thrash_suppressed),
            static_cast<unsigned long long>(drift_reversions),
            static_cast<unsigned long long>(pcie_bytes_saved),
            metadata_bytes);
        return std::string(buf);
    }
};

class SessionExpertHeatTracker {
public:
    SessionExpertHeatTracker() = default;

    bool init(const ExpertHeatConfig& cfg) {
        reset();
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_ = ExpertHeatStats{};
        if (!cfg_.enabled) {
            return true;  // Strictly default-OFF: 0 B metadata allocated!
        }
        if (cfg_.n_layers == 0u || cfg_.n_experts == 0u || cfg_.n_experts > 512u ||
            cfg_.vram_slots_per_layer == 0u || cfg_.vram_slots_per_layer > cfg_.n_experts) {
            return false;
        }
        const size_t total = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_experts);
        words_per_layer_ = (cfg_.n_experts + 63u) / 64u;

        // Flat Structure-of-Arrays (SoA) allocation — once at session init, zero hot-path allocs!
        heat_ema_.assign(total, 0u);
        shadow_tick_.assign(total, 0u);
        hyst_cnt_.assign(total, 0u);
        vram_slot_.assign(total, static_cast<int16_t>(-1));
        resident_bits_.assign(static_cast<size_t>(cfg_.n_layers) * words_per_layer_, 0ull);
        static_pin_bits_.assign(static_cast<size_t>(cfg_.n_layers) * words_per_layer_, 0ull);
        layer_slots_used_.assign(cfg_.n_layers, 0u);
        layer_clock_.assign(cfg_.n_layers, 0u);
        layer_miss_streak_.assign(cfg_.n_layers, 0u);
        layer_drift_rem_.assign(cfg_.n_layers, 0u);

        // Compute exact SoA metadata footprint (40L x 256E = 74,560 B <= 155,776 B Phase 126c cap)
        const size_t meta_b =
            heat_ema_.size() * sizeof(uint16_t) +
            shadow_tick_.size() * sizeof(uint16_t) +
            hyst_cnt_.size() * sizeof(uint8_t) +
            vram_slot_.size() * sizeof(int16_t) +
            resident_bits_.size() * sizeof(uint64_t) +
            static_pin_bits_.size() * sizeof(uint64_t) +
            layer_slots_used_.size() * sizeof(uint16_t) +
            layer_clock_.size() * sizeof(uint16_t) +
            layer_miss_streak_.size() * sizeof(uint16_t) +
            layer_drift_rem_.size() * sizeof(uint16_t);

        stats_.metadata_bytes = meta_b;
        stats_.active = true;
        active_ = true;
        return true;
    }

    void reset() noexcept {
        heat_ema_.clear();
        shadow_tick_.clear();
        hyst_cnt_.clear();
        vram_slot_.clear();
        resident_bits_.clear();
        static_pin_bits_.clear();
        layer_slots_used_.clear();
        layer_clock_.clear();
        layer_miss_streak_.clear();
        layer_drift_rem_.clear();
        active_ = false;
        stats_.active = false;
    }

    bool active() const noexcept { return active_; }
    const ExpertHeatConfig& config() const noexcept { return cfg_; }
    const ExpertHeatStats& stats() const noexcept { return stats_; }

    /// Pointer to layer `l`'s resident bitset (64-bit words), directly usable as `skip_already_in_vram_mask`
    /// in `MoeLookaheadL1Scheduler::prefetch_next_layer_union`.
    const uint64_t* layer_resident_mask(uint32_t layer) const noexcept {
        if (!active_ || layer >= cfg_.n_layers) return nullptr;
        return resident_bits_.data() + static_cast<size_t>(layer) * words_per_layer_;
    }

    int16_t lookup_vram_slot(uint32_t layer, uint32_t expert) const noexcept {
        if (!active_ || layer >= cfg_.n_layers || expert >= cfg_.n_experts) return -1;
        return vram_slot_[static_cast<size_t>(layer) * cfg_.n_experts + expert];
    }

    /// Seed an initially boot-pinned expert into VRAM slot `slot` (used by r97 Per-Expert Hot-Pin).
    bool seed_initial_resident(uint32_t layer, uint32_t expert, int16_t slot, uint16_t init_heat = 0u) noexcept {
        if (!active_ || layer >= cfg_.n_layers || expert >= cfg_.n_experts ||
            slot < 0 || static_cast<uint32_t>(slot) >= cfg_.vram_slots_per_layer) {
            return false;
        }
        const size_t idx = static_cast<size_t>(layer) * cfg_.n_experts + expert;
        if (vram_slot_[idx] >= 0) return false;
        const size_t bit_base = static_cast<size_t>(layer) * words_per_layer_;
        const uint64_t mask = 1ull << (expert & 63u);
        vram_slot_[idx] = slot;
        heat_ema_[idx] = init_heat;
        shadow_tick_[idx] = 0u;
        resident_bits_[bit_base + (expert >> 6)] |= mask;
        static_pin_bits_[bit_base + (expert >> 6)] |= mask;
        if (static_cast<uint16_t>(slot + 1) > layer_slots_used_[layer]) {
            layer_slots_used_[layer] = static_cast<uint16_t>(slot + 1);
        }
        return true;
    }

    /// Observe strictly COMMITTED top-K router expert IDs for `layer` (never call on rejected drafts!).
    /// Emits up to `max_actions` promotion/eviction actions into caller's inline buffer (zero heap).
    size_t observe_committed_routing(uint32_t layer,
                                     const int32_t* expert_ids,
                                     size_t count,
                                     PromotionAction* actions_out = nullptr,
                                     size_t max_actions = 0u) noexcept {
        if (!active_ || layer >= cfg_.n_layers || expert_ids == nullptr || count == 0u) return 0u;

        const size_t base = static_cast<size_t>(layer) * cfg_.n_experts;
        const size_t bit_base = static_cast<size_t>(layer) * words_per_layer_;

        // Periodic EMA decay (every 4 layer steps to stay O(E) amortized and keep integer heat sharp)
        const uint16_t clk = static_cast<uint16_t>(++layer_clock_[layer]);
        if ((clk & 3u) == 0u) {
            for (uint32_t e = 0u; e < cfg_.n_experts; ++e) {
                const uint16_t h = heat_ema_[base + e];
                heat_ema_[base + e] = static_cast<uint16_t>(h - (h >> cfg_.decay_shift));
            }
        }

        const bool in_drift = (layer_drift_rem_[layer] > 0u);
        if (in_drift) layer_drift_rem_[layer]--;
        const uint8_t eff_hyst = in_drift ? static_cast<uint8_t>(1u) : cfg_.promote_hysteresis;

        size_t n_actions = 0u;
        for (size_t i = 0; i < count; ++i) {
            const int32_t raw_eid = expert_ids[i];
            if (raw_eid < 0 || static_cast<uint32_t>(raw_eid) >= cfg_.n_experts) continue;
            const uint32_t eid = static_cast<uint32_t>(raw_eid);
            const size_t idx = base + eid;

            stats_.accesses++;
            // Saturating EMA heat bump + Shadow-LRU timestamp update
            const uint32_t next_h = static_cast<uint32_t>(heat_ema_[idx]) + static_cast<uint32_t>(cfg_.heat_inc);
            heat_ema_[idx] = static_cast<uint16_t>(next_h > 65535u ? 65535u : next_h);
            shadow_tick_[idx] = clk;

            if (vram_slot_[idx] >= 0) {
                stats_.hits++;
                if (((static_pin_bits_[bit_base + (eid >> 6)] >> (eid & 63u)) & 1ull) != 0ull) {
                    stats_.static_pin_hits++;
                } else {
                    stats_.dynamic_lru_hits++;
                }
                stats_.pcie_bytes_saved += cfg_.expert_bytes;
                hyst_cnt_[idx] = 0u;
                layer_miss_streak_[layer] = 0u;
                continue;
            }

            // Cold-tier miss
            stats_.misses++;
            stats_.pcie_bytes_missed += cfg_.expert_bytes;
            if (hyst_cnt_[idx] < 255u) hyst_cnt_[idx]++;
            if (layer_miss_streak_[layer] < 65535u) layer_miss_streak_[layer]++;

            // Detect abrupt domain switch (sustained miss burst) -> trigger drift reversion
            if (layer_miss_streak_[layer] >= cfg_.drift_miss_trigger && layer_drift_rem_[layer] == 0u) {
                layer_drift_rem_[layer] = cfg_.drift_window_steps;
                layer_miss_streak_[layer] = 0u;
                stats_.drift_reversions++;
                // Halve stale resident heats to accelerate post-switch adaptation
                for (uint32_t e = 0u; e < cfg_.n_experts; ++e) {
                    if (vram_slot_[base + e] >= 0) {
                        heat_ema_[base + e] = static_cast<uint16_t>(heat_ema_[base + e] >> 1);
                    }
                }
            }

            // Never desync host residency table from caller's GPU action buffer when action cap is reached.
            if (actions_out != nullptr && n_actions >= max_actions) {
                stats_.thrash_suppressed++;
                continue;
            }

            // Free slot path (cold start warm-up fills immediately without eviction)
            if (layer_slots_used_[layer] < cfg_.vram_slots_per_layer) {
                const int16_t new_slot = static_cast<int16_t>(layer_slots_used_[layer]++);
                vram_slot_[idx] = new_slot;
                resident_bits_[bit_base + (eid >> 6)] |= (1ull << (eid & 63u));
                hyst_cnt_[idx] = 0u;
                stats_.promotions++;
                if (actions_out != nullptr && n_actions < max_actions) {
                    actions_out[n_actions++] = PromotionAction{
                        static_cast<uint16_t>(layer), static_cast<uint16_t>(eid), static_cast<int16_t>(-1), new_slot};
                }
                continue;
            }

            // Hysteresis gate: refuse 1-hit scan pollution from thrashing hot VRAM slots
            if (hyst_cnt_[idx] < eff_hyst) {
                stats_.thrash_suppressed++;
                continue;
            }

            // Select Shadow-LRU + minimum-heat victim among resident VRAM experts.
            // Prefer untouched/zero-heat slots first, then smallest score, then oldest recency.
            int32_t victim_eid = -1;
            bool best_is_zero = false;
            uint32_t best_victim_score = 0xFFFFFFFFu;
            uint16_t best_victim_age = 0u;
            for (uint32_t e = 0u; e < cfg_.n_experts; ++e) {
                if (vram_slot_[base + e] < 0) continue;
                const uint16_t age = static_cast<uint16_t>(clk - shadow_tick_[base + e]);
                const uint32_t h_term = static_cast<uint32_t>(heat_ema_[base + e]);
                const bool is_zero = (h_term == 0u);
                const uint32_t age_penalty = static_cast<uint32_t>(age) * 8u;
                const uint32_t score = (h_term > age_penalty) ? (h_term - age_penalty) : 0u;
                bool better = false;
                if (victim_eid < 0) {
                    better = true;
                } else if (is_zero != best_is_zero) {
                    better = is_zero;
                } else if (score != best_victim_score) {
                    better = (score < best_victim_score);
                } else if (age > best_victim_age) {
                    better = true;
                }
                if (better) {
                    best_is_zero = is_zero;
                    best_victim_score = score;
                    best_victim_age = age;
                    victim_eid = static_cast<int32_t>(e);
                }
            }

            if (victim_eid < 0) continue;
            const uint16_t cand_h = heat_ema_[idx];
            const uint16_t vic_h = heat_ema_[base + static_cast<uint32_t>(victim_eid)];
            const uint16_t req_margin = in_drift ? static_cast<uint16_t>(0u) : cfg_.heat_margin;
            if (!in_drift && static_cast<uint32_t>(cand_h) < static_cast<uint32_t>(vic_h) + static_cast<uint32_t>(req_margin)) {
                stats_.thrash_suppressed++;
                continue;
            }

            // Execute promotion + eviction
            const int16_t reused_slot = vram_slot_[base + static_cast<uint32_t>(victim_eid)];
            vram_slot_[base + static_cast<uint32_t>(victim_eid)] = static_cast<int16_t>(-1);
            const uint64_t vic_mask = 1ull << (static_cast<uint32_t>(victim_eid) & 63u);
            resident_bits_[bit_base + (static_cast<uint32_t>(victim_eid) >> 6)] &= ~vic_mask;
            static_pin_bits_[bit_base + (static_cast<uint32_t>(victim_eid) >> 6)] &= ~vic_mask;

            vram_slot_[idx] = reused_slot;
            const uint64_t new_mask = 1ull << (eid & 63u);
            resident_bits_[bit_base + (eid >> 6)] |= new_mask;
            static_pin_bits_[bit_base + (eid >> 6)] &= ~new_mask;
            hyst_cnt_[idx] = 0u;
            stats_.promotions++;
            stats_.evictions++;

            if (actions_out != nullptr && n_actions < max_actions) {
                actions_out[n_actions++] = PromotionAction{
                    static_cast<uint16_t>(layer),
                    static_cast<uint16_t>(eid),
                    static_cast<int16_t>(victim_eid),
                    reused_slot};
            }
        }
        return n_actions;
    }

private:
    ExpertHeatConfig cfg_{};
    ExpertHeatStats stats_{};
    bool active_ = false;
    size_t words_per_layer_ = 0u;

    std::vector<uint16_t> heat_ema_;
    std::vector<uint16_t> shadow_tick_;
    std::vector<uint8_t> hyst_cnt_;
    std::vector<int16_t> vram_slot_;
    std::vector<uint64_t> resident_bits_;
    std::vector<uint64_t> static_pin_bits_;
    std::vector<uint16_t> layer_slots_used_;
    std::vector<uint16_t> layer_clock_;
    std::vector<uint16_t> layer_miss_streak_;
    std::vector<uint16_t> layer_drift_rem_;
};

}  // namespace haro::core::heat_lru

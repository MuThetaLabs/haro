// SPDX-License-Identifier: Apache-2.0
//
// include/haro/core/mih1_hotpin.hpp - Pure C++17 RI-554 per-expert Heat-LRU residency for MIH1 (kv=5, kv=6).
// Zero CUDA / GPU dependencies so it can be unit-tested directly on CPU hosts with MSVC /W4 /WX.
//
// Design:
//   - Zero-regression 24 GiB fast path: when vram_budget >= total_slab_bytes (10,240/10,240 fit),
//     all_vram_bypass=true and the caller leaves the contiguous all-VRAM path 100% untouched.
//   - Partial-VRAM 8/12/16 GiB tiers: flat VRAM expert slab of N_vram = floor(vram_budget / expert_bytes)
//     slots across ALL L layers, indexed by a flat int32_t vram_slot[L * E] table (40 KiB for 40x256):
//       * slot >= 0 -> VRAM slab offset:   slot * expert_bytes
//       * slot <  0 -> pinned host offset: host_layer_addr[l] + e * expert_bytes
//   - Static initialization: global descending-heat ranking across all L * E pairs when a profile
//     is loaded (with optional min_per_layer safety floor), or deterministic uniform per-layer
//     placement when no profile is present (never starves late layers 30..39).
//   - Live Heat-LRU tracker: exact bijection vram_slot_[slot_owner_[s]] == s, hysteresis >= 2x
//     victim heat threshold + periodic EMA decay, zero hot-path heap allocations.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace haro::core::mih1_hotpin {

struct Mih1HotpinBudget {
    uint32_t n_layers = 0u;
    uint32_t n_experts = 0u;
    uint32_t total_experts = 0u;
    uint64_t expert_bytes = 0u;
    uint64_t vram_budget_bytes = 0u;
    uint32_t n_vram = 0u;
    uint32_t n_host = 0u;
    uint64_t vram_bytes = 0u;
    uint64_t host_bytes = 0u;
    bool all_vram_bypass = false;
};

inline int env_override_flag() noexcept {
#if defined(_WIN32)
    char* ev = nullptr;
    size_t len = 0u;
    if (_dupenv_s(&ev, &len, "HARO_MIH1_HOTPIN") != 0 || ev == nullptr) return -1;
    const bool empty = (ev[0] == '\0');
    const bool is_off = (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0 || std::strcmp(ev, "off") == 0);
    std::free(ev);
    if (empty) return -1;
    return is_off ? 0 : 1;
#else
    const char* ev = std::getenv("HARO_MIH1_HOTPIN");
    if (ev == nullptr || ev[0] == '\0') return -1;
    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0 || std::strcmp(ev, "off") == 0) return 0;
    return 1;
#endif
}

/// Auto-enable rule for MIH1 partial-VRAM per-expert Heat-LRU residency.
/// mode: -1 = auto (default ON when partial-VRAM), 0 = force off (A/B whole-layer spillover), 1 = force on.
inline bool should_enable(
    int mode,
    bool is_5trit,
    bool is_per_layer_kv,
    uint64_t free_vram_bytes,
    uint64_t total_slab_bytes,
    uint64_t keep_free_bytes) noexcept {
    if (mode == 0) return false;
    if (is_5trit || is_per_layer_kv) return false;
    if (total_slab_bytes == 0u) return false;
    // Zero-regression 24 GiB all-VRAM bypass: never engage partial residency when all experts fit in VRAM.
    if (keep_free_bytes <= (std::numeric_limits<uint64_t>::max)() - total_slab_bytes &&
        free_vram_bytes >= total_slab_bytes + keep_free_bytes) {
        return false;
    }
    return true;
}

/// Allow HARO_RI554=1 (set automatically by --tier 12gb / --tier 8gb) to route into native MIH1 hotpin.
inline bool ri554_allows_mih1(bool is_mih1_magic, int mode) noexcept {
    return is_mih1_magic && (mode != 0);
}

/// Extra VRAM headroom (MiB) reserved so CoDA keeps all 8,192 slots (144 MiB).
/// Only reserve when CoDA/host-KV CoW (splat_kv) is actually active for > 64K context;
/// at 64K with CoDA OFF, give 100% of that 160 MiB back to resident hot experts!
inline int64_t coda_headroom_mib(bool coda_requested, int64_t max_context, bool splat_kv_on = true) noexcept {
    return (coda_requested && splat_kv_on && max_context > 65536) ? 160 : 0;
}

/// Extra VRAM headroom (bytes) reserved for Splat-KV/CoW/CoDA workspace on < 10 GiB tiers (Gb8)
/// at >= 128K context. Keeps Gb8 64K (splat off), Gb12 (>= 10 GiB), Gb16, and 24 GiB unchanged.
inline uint64_t splat_extra_reserve_bytes(uint64_t tier_cap_bytes, bool splat_active_long_ctx) noexcept {
    constexpr uint64_t kCap10GiB = 10ull * 1024ull * 1024ull * 1024ull;
    return (tier_cap_bytes > 0u && tier_cap_bytes < kCap10GiB && splat_active_long_ctx)
               ? (768ull * 1024ull * 1024ull)
               : 0ull;
}

/// Read HARO_MIH1_DMA_STAGE (default 1 = AUTO-ON for partial-VRAM MIH1; 0 = kill-switch).
inline bool dma_stage_enabled_from_env() noexcept {
#if defined(_WIN32)
    char* ev = nullptr;
    size_t len = 0u;
    if (_dupenv_s(&ev, &len, "HARO_MIH1_DMA_STAGE") != 0 || ev == nullptr) return true;
    const bool is_off = (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0 || std::strcmp(ev, "off") == 0);
    std::free(ev);
    return !is_off;
#else
    const char* ev = std::getenv("HARO_MIH1_DMA_STAGE");
    if (ev == nullptr || ev[0] == '\0') return true;
    return !(std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0 || std::strcmp(ev, "off") == 0);
#endif
}

/// Compute effective VRAM budget for MIH1 hotpin slab, clamping simulated --tier 8gb / --tier 12gb
/// on larger physical GPUs (e.g. 16 GiB RTX 4090) so total VRAM used stays <= tier_cap_bytes.
/// When tier_cap_bytes > 0, cap the post-init safety reserve at 1216 MiB for >= 10 GiB tiers (Gb12:
/// keeps peak <= 11.75 GiB with DFlash2 + 12gb KV/graphs) and 768 MiB for < 10 GiB tiers (Gb8:
/// preserves 7.76 / 7.90 GiB & 46.73 tok/s), so tier_profile.h's pre-load vram_res (e.g. 5250 MiB)
/// is never double-subtracted while always reserving extra_reserved_bytes (CoDA + DMA scratch ring).
inline uint64_t compute_capped_budget_bytes(
    uint64_t total_vram_bytes,
    uint64_t free_vram_bytes,
    uint64_t keep_free_bytes,
    uint64_t tier_cap_bytes,
    uint64_t extra_reserved_bytes = 0ull) noexcept {
    if (tier_cap_bytes == 0u) {
        const uint64_t full_keep = keep_free_bytes + extra_reserved_bytes;
        return (free_vram_bytes > full_keep) ? (free_vram_bytes - full_keep) : 0ull;
    }
    const uint64_t used_bytes = (total_vram_bytes > free_vram_bytes) ? (total_vram_bytes - free_vram_bytes) : 0ull;
    constexpr uint64_t kCap10GiB = 10ull * 1024ull * 1024ull * 1024ull;
    constexpr uint64_t kCapReserveLarge = 1216ull * 1024ull * 1024ull;
    constexpr uint64_t kCapReserveSmall = 768ull * 1024ull * 1024ull;
    const uint64_t cap_reserve_limit = (tier_cap_bytes >= kCap10GiB) ? kCapReserveLarge : kCapReserveSmall;
    const uint64_t eff_cap_reserve = (std::min)(keep_free_bytes, cap_reserve_limit);
    const uint64_t cap_hold = eff_cap_reserve + extra_reserved_bytes;
    const uint64_t base_avail = (free_vram_bytes > cap_hold) ? (free_vram_bytes - cap_hold) : 0ull;
    if (tier_cap_bytes <= used_bytes || tier_cap_bytes - used_bytes <= cap_hold) return 0ull;
    const uint64_t cap_avail = tier_cap_bytes - used_bytes - cap_hold;
    return (std::min)(base_avail, cap_avail);
}

/// Read explicit HARO_MIH1_STAGE_DECODE override: -1 = unset (AUTO), 0 = forced OFF, 1 = forced ON.
inline int decode_stage_env_override() noexcept {
#if defined(_WIN32)
    char* ev = nullptr;
    size_t len = 0u;
    if (_dupenv_s(&ev, &len, "HARO_MIH1_STAGE_DECODE") != 0 || ev == nullptr) return -1;
    int mode = -1;
    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0 || std::strcmp(ev, "off") == 0) {
        mode = 0;
    } else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "true") == 0 || std::strcmp(ev, "on") == 0) {
        mode = 1;
    }
    std::free(ev);
    return mode;
#else
    const char* ev = std::getenv("HARO_MIH1_STAGE_DECODE");
    if (ev == nullptr || ev[0] == '\0') return -1;
    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "false") == 0 || std::strcmp(ev, "off") == 0) return 0;
    if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "true") == 0 || std::strcmp(ev, "on") == 0) return 1;
    return -1;
#endif
}

/// Auto-per-tier decode_stage policy: ON only when < 30% of experts are VRAM-resident.
inline bool auto_decode_stage(uint64_t resident_experts, uint64_t total_experts) noexcept {
    if (total_experts == 0u) return false;
    return resident_experts * 100ull < total_experts * 30ull;
}

/// Resolve decode_stage honoring explicit env override (0/1), else auto_decode_stage.
inline bool resolve_decode_stage(
    uint64_t resident_experts,
    uint64_t total_experts,
    int env_override,
    const char** source_out = nullptr) noexcept {
    if (env_override == 0 || env_override == 1) {
        if (source_out != nullptr) *source_out = "env";
        return env_override == 1;
    }
    if (source_out != nullptr) *source_out = "auto";
    return auto_decode_stage(resident_experts, total_experts);
}

/// Read HARO_MIH1_STAGE_DECODE (returns false only when explicitly set to 0/false/off).
inline bool decode_stage_enabled_from_env() noexcept {
    return decode_stage_env_override() != 0;
}

/// Stale-slot safety invariant: when in-graph decode staging owns mih1_dma_slab_ and overwrites
/// slots 0..ring_slots-1 sequentially per layer inside the captured CUDA Graph, host-side D2D
/// promote lookups MUST be disabled so Heat-LRU never copies an overwritten decode slot.
inline bool allow_d2d_promote_lookup(bool decode_stage_active) noexcept {
    return !decode_stage_active;
}

/// Pure host planner for the RI-569/RI-569b bulk DMA scratch ring (48 slots when decode_stage ON, 32 when OFF).
/// Deduplicates active cold-miss experts and enables D2D-promote reuse when decode staging is inactive.
class Mih1DmaScratchRing {
public:
    static constexpr uint32_t kDefaultSlots = 48u;
    static constexpr uint32_t kCompactSlots = 32u;

    void reset() noexcept {
        active_ = false;
        n_slots_ = 0u;
        expert_bytes_ = 0u;
        cursor_ = 0u;
        staged_experts_ = 0u;
        d2d_promotes_ = 0u;
        ring_hits_ = 0u;
        slot_id_.clear();
    }

    bool init(uint32_t n_slots, uint64_t expert_bytes) {
        reset();
        if (n_slots == 0u || expert_bytes == 0u) return false;
        n_slots_ = n_slots;
        expert_bytes_ = expert_bytes;
        slot_id_.assign(static_cast<size_t>(n_slots), -1);
        active_ = true;
        return true;
    }

    bool active() const noexcept { return active_; }
    uint32_t n_slots() const noexcept { return n_slots_; }
    uint64_t expert_bytes() const noexcept { return expert_bytes_; }
    uint64_t total_bytes() const noexcept { return static_cast<uint64_t>(n_slots_) * expert_bytes_; }
    uint64_t staged_experts() const noexcept { return staged_experts_; }
    uint64_t d2d_promotes() const noexcept { return d2d_promotes_; }
    uint64_t ring_hits() const noexcept { return ring_hits_; }

    /// Look up flat expert id in the scratch ring. Returns slot [0..n_slots-1] or -1 if absent.
    int32_t find(int32_t flat_id) const noexcept {
        if (!active_ || flat_id < 0) return -1;
        for (uint32_t s = 0u; s < n_slots_; ++s) {
            if (slot_id_[s] == flat_id) return static_cast<int32_t>(s);
        }
        return -1;
    }

    /// Record a D2D promote hit when Heat-LRU promotes an expert already resident in the scratch ring.
    int32_t acquire_for_d2d_promote(int32_t flat_id) noexcept {
        const int32_t s = find(flat_id);
        if (s >= 0) ++d2d_promotes_;
        return s;
    }

    /// Allocate or reuse a scratch-ring slot for a cold-miss expert.
    /// Sets `need_h2d=true` iff a fresh 1.20 MiB H2D burst copy is required (deduplicated!).
    int32_t stage_or_reuse(int32_t flat_id, bool& need_h2d) noexcept {
        need_h2d = false;
        if (!active_ || flat_id < 0) return -1;
        const int32_t existing = find(flat_id);
        if (existing >= 0) {
            ++ring_hits_;
            return existing;
        }
        const uint32_t s = cursor_;
        cursor_ = (cursor_ + 1u) % n_slots_;
        slot_id_[s] = flat_id;
        ++staged_experts_;
        need_h2d = true;
        return static_cast<int32_t>(s);
    }

    std::string format_stats_line() const {
        char buf[192];
        std::snprintf(
            buf, sizeof(buf),
            "mih1_dma_stage: active=%d ring_slots=%u staged_experts=%llu d2d_promotes=%llu ring_hits=%llu",
            active_ ? 1 : 0,
            n_slots_,
            static_cast<unsigned long long>(staged_experts_),
            static_cast<unsigned long long>(d2d_promotes_),
            static_cast<unsigned long long>(ring_hits_));
        return std::string(buf);
    }

private:
    bool active_ = false;
    uint32_t n_slots_ = 0u;
    uint64_t expert_bytes_ = 0u;
    uint32_t cursor_ = 0u;
    uint64_t staged_experts_ = 0u;
    uint64_t d2d_promotes_ = 0u;
    uint64_t ring_hits_ = 0u;
    std::vector<int32_t> slot_id_;
};

/// Build ordered auto-discovery candidate paths for expert-profile-40x256.bin / expert_profile.bin.
/// Checks each dir AND its parent dir (so --pack .../UD-IQ2_XXS/pack-trunk40 finds .../UD-IQ2_XXS/expert-profile-40x256.bin).
inline std::vector<std::string> profile_candidate_paths(
    const std::vector<std::string>& raw_dirs,
    bool check_is_file = true) {
    std::vector<std::string> out;
    auto push_pair = [&](const std::filesystem::path& bd) {
        if (bd.empty()) return;
        const std::filesystem::path cands[2] = {
            bd / "expert-profile-40x256.bin",
            bd / "expert_profile.bin",
        };
        for (const auto& c : cands) {
            const std::string s = c.string();
            if (std::find(out.begin(), out.end(), s) != out.end()) continue;
            if (!check_is_file) {
                out.push_back(s);
            } else {
                std::error_code ec;
                if (std::filesystem::is_regular_file(c, ec)) out.push_back(s);
            }
        }
    };
    for (const std::string& raw : raw_dirs) {
        if (raw.empty()) continue;
        std::filesystem::path bd(raw);
        std::error_code ec;
        if (check_is_file && std::filesystem::is_regular_file(bd, ec)) {
            bd = bd.parent_path();
        } else {
            // Strip trailing separator so parent_path() always steps up one directory level.
            const std::string trimmed = bd.lexically_normal().string();
            bd = std::filesystem::path(trimmed);
            if (!bd.has_filename() && bd.has_parent_path()) bd = bd.parent_path();
        }
        push_pair(bd);
        if (bd.has_parent_path() && bd.parent_path() != bd) {
            push_pair(bd.parent_path());
        }
    }
    return out;
}

inline Mih1HotpinBudget compute_budget(
    uint32_t n_layers,
    uint32_t n_experts,
    uint64_t expert_bytes,
    uint64_t vram_budget_bytes) noexcept {
    Mih1HotpinBudget b{};
    b.n_layers = n_layers;
    b.n_experts = n_experts;
    const uint64_t total_u64 = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(n_experts);
    b.total_experts = static_cast<uint32_t>(
        (std::min)(total_u64, static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())));
    b.expert_bytes = expert_bytes;
    b.vram_budget_bytes = vram_budget_bytes;
    if (expert_bytes == 0u || b.total_experts == 0u) return b;

    b.host_bytes = total_u64 * expert_bytes;
    const uint64_t fit = vram_budget_bytes / expert_bytes;
    if (fit >= total_u64) {
        b.n_vram = b.total_experts;
        b.n_host = 0u;
        b.vram_bytes = b.host_bytes;
        b.all_vram_bypass = true;
    } else {
        b.n_vram = static_cast<uint32_t>(fit);
        b.n_host = b.total_experts - b.n_vram;
        b.vram_bytes = static_cast<uint64_t>(b.n_vram) * expert_bytes;
        b.all_vram_bypass = false;
    }
    return b;
}

struct Mih1HotpinPlan {
    uint32_t n_layers = 0u;
    uint32_t n_experts = 0u;
    uint32_t n_vram = 0u;
    uint32_t n_host = 0u;
    uint64_t expert_bytes = 0u;
    uint64_t vram_bytes = 0u;
    uint64_t host_bytes = 0u;
    bool profile_loaded = false;
    // Flat [n_layers * n_experts]: >= 0 gives VRAM slot index [0..n_vram-1]; -1 means pinned host RAM.
    std::vector<int32_t> vram_slot;
    // Inverse map [n_vram]: slot_owner[s] = l * n_experts + e (exact bijection with vram_slot).
    std::vector<int32_t> slot_owner;
    std::vector<uint32_t> per_layer_resident;
};

/// Build a duplicate-free global slot assignment for `n_vram` slots across `n_layers * n_experts`.
/// - When `profile` is non-null and non-empty: ranks globally by descending profile order, optionally
///   reserving up to `min_per_layer` hottest experts per layer (when affordable), then filling remaining
///   slots from `profile` and finally round-robin across layers (e outer, l inner).
/// - When `profile` is null or empty: deterministic uniform per-layer budget (floor(n_vram / L),
///   remainder spread across layers 0..rem-1) so no layer is starved.
inline Mih1HotpinPlan build_plan(
    uint32_t n_layers,
    uint32_t n_experts,
    uint64_t expert_bytes,
    uint32_t n_vram_requested,
    const std::vector<std::pair<int32_t, int32_t>>* profile,
    uint32_t min_per_layer = 0u) {
    Mih1HotpinPlan plan{};
    const uint64_t total_u64 = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(n_experts);
    const uint32_t total = static_cast<uint32_t>(total_u64);
    const uint32_t n_vram = (std::min)(n_vram_requested, total);
    plan.n_layers = n_layers;
    plan.n_experts = n_experts;
    plan.n_vram = n_vram;
    plan.n_host = total - n_vram;
    plan.expert_bytes = expert_bytes;
    plan.vram_bytes = static_cast<uint64_t>(n_vram) * expert_bytes;
    plan.host_bytes = static_cast<uint64_t>(plan.n_host) * expert_bytes;
    plan.profile_loaded = (profile != nullptr && !profile->empty());
    plan.vram_slot.assign(static_cast<size_t>(total), -1);
    plan.slot_owner.assign(static_cast<size_t>(n_vram), -1);
    plan.per_layer_resident.assign(static_cast<size_t>(n_layers), 0u);

    if (n_vram == 0u || n_layers == 0u || n_experts == 0u) return plan;

    uint32_t assigned = 0u;
    auto assign_one = [&](uint32_t l, uint32_t e) -> bool {
        if (assigned >= n_vram || l >= n_layers || e >= n_experts) return false;
        const size_t id = static_cast<size_t>(l) * n_experts + e;
        if (plan.vram_slot[id] >= 0) return false;
        const int32_t s = static_cast<int32_t>(assigned++);
        plan.vram_slot[id] = s;
        plan.slot_owner[static_cast<size_t>(s)] = static_cast<int32_t>(id);
        plan.per_layer_resident[l]++;
        return true;
    };

    if (plan.profile_loaded) {
        // Optional per-layer safety floor (only when total floor fits inside n_vram).
        const uint32_t eff_floor = (min_per_layer > 0u &&
                                    static_cast<uint64_t>(min_per_layer) * n_layers <= n_vram)
                                       ? (std::min)(min_per_layer, n_experts)
                                       : 0u;
        if (eff_floor > 0u) {
            for (const auto& pr : *profile) {
                if (pr.first < 0 || pr.second < 0) continue;
                const uint32_t l = static_cast<uint32_t>(pr.first);
                const uint32_t e = static_cast<uint32_t>(pr.second);
                if (l >= n_layers || e >= n_experts) continue;
                if (plan.per_layer_resident[l] < eff_floor) {
                    (void) assign_one(l, e);
                }
            }
        }
        // Global descending-heat ranking across all L * E pairs.
        for (const auto& pr : *profile) {
            if (assigned >= n_vram) break;
            if (pr.first < 0 || pr.second < 0) continue;
            const uint32_t l = static_cast<uint32_t>(pr.first);
            const uint32_t e = static_cast<uint32_t>(pr.second);
            if (l < n_layers && e < n_experts) {
                (void) assign_one(l, e);
            }
        }
        // Fill any remaining slots (if profile was shorter than n_vram) round-robin across layers.
        for (uint32_t e = 0u; e < n_experts && assigned < n_vram; ++e) {
            for (uint32_t l = 0u; l < n_layers && assigned < n_vram; ++l) {
                (void) assign_one(l, e);
            }
        }
    } else {
        // Uniform per-layer fallback: floor(n_vram / L) per layer, remainder spread across layers 0..rem-1.
        const uint32_t base_per_l = n_vram / n_layers;
        const uint32_t rem = n_vram % n_layers;
        for (uint32_t l = 0u; l < n_layers; ++l) {
            const uint32_t quota = (std::min)(n_experts, base_per_l + (l < rem ? 1u : 0u));
            for (uint32_t e = 0u; e < quota && assigned < n_vram; ++e) {
                (void) assign_one(l, e);
            }
        }
    }

    return plan;
}

/// Exact mod-2^64 byte offset resolver compatible with MIH1's `slot_off_host_[l * E + e]`.
inline uint64_t resolve_slot_offset(
    uint32_t layer,
    uint32_t expert,
    uint32_t n_experts,
    uint64_t expert_bytes,
    int32_t slot,
    uint64_t vram_slab_addr,
    uint64_t host_layer_addr,
    uint64_t cache_base_addr) noexcept {
    const uint64_t target = (slot >= 0)
                                ? (vram_slab_addr + static_cast<uint64_t>(slot) * expert_bytes)
                                : (host_layer_addr + static_cast<uint64_t>(expert) * expert_bytes);
    (void) layer;
    (void) n_experts;
    return target - cache_base_addr;
}

struct Mih1HotpinSwap {
    int32_t slot = -1;
    uint32_t promote_layer = 0u;
    uint32_t promote_expert = 0u;
    uint32_t evict_layer = 0u;
    uint32_t evict_expert = 0u;
};

struct Mih1HotpinConfig {
    uint32_t heat_inc = 256u;          // Q8.8 EMA increment per committed activation
    uint32_t decay_shift = 7u;         // Periodic decay: heat -= (heat >> decay_shift)
    uint32_t decay_interval = 32u;     // Layer steps between global EMA decay passes
    uint8_t promote_hysteresis = 2u;   // Cold hits required before considering promotion
    uint32_t hysteresis_mult = 2u;     // Candidate heat must be >= hysteresis_mult * victim_heat
    uint32_t init_profile_heat = 512u; // Initial heat seed for profile-pinned experts
    uint32_t init_uniform_heat = 64u;  // Low seed for unprofiled uniform slots so live Heat-LRU replaces unused slots quickly
};

struct Mih1HotpinStats {
    uint64_t accesses = 0u;
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t promotions = 0u;
    uint64_t evictions = 0u;
    uint64_t thrash_suppressed = 0u;

    double hit_rate_pct() const noexcept {
        if (accesses == 0u) return 0.0;
        return 100.0 * static_cast<double>(hits) / static_cast<double>(accesses);
    }
};

class Mih1HotpinCache {
public:
    Mih1HotpinCache() = default;

    void reset() noexcept {
        active_ = false;
        prefill_active_ = false;
        profile_loaded_ = false;
        n_layers_ = 0u;
        n_experts_ = 0u;
        n_vram_ = 0u;
        expert_bytes_ = 0u;
        tick_ = 0u;
        step_count_ = 0u;
        vram_slot_.clear();
        slot_owner_.clear();
        heat_.clear();
        last_tick_.clear();
        hyst_hits_.clear();
        stats_ = Mih1HotpinStats{};
    }

    bool init_from_plan(const Mih1HotpinPlan& plan, const Mih1HotpinConfig& cfg = Mih1HotpinConfig{}) {
        reset();
        const size_t total = static_cast<size_t>(plan.n_layers) * static_cast<size_t>(plan.n_experts);
        if (plan.n_layers == 0u || plan.n_experts == 0u ||
            plan.vram_slot.size() != total ||
            plan.slot_owner.size() != static_cast<size_t>(plan.n_vram)) {
            return false;
        }
        // Verify bijection before accepting the plan.
        for (uint32_t s = 0u; s < plan.n_vram; ++s) {
            const int32_t owner = plan.slot_owner[s];
            if (owner < 0 || static_cast<size_t>(owner) >= total ||
                plan.vram_slot[static_cast<size_t>(owner)] != static_cast<int32_t>(s)) {
                return false;
            }
        }
        cfg_ = cfg;
        n_layers_ = plan.n_layers;
        n_experts_ = plan.n_experts;
        n_vram_ = plan.n_vram;
        expert_bytes_ = plan.expert_bytes;
        profile_loaded_ = plan.profile_loaded;
        vram_slot_ = plan.vram_slot;
        slot_owner_ = plan.slot_owner;
        heat_.assign(total, 0u);
        last_tick_.assign(total, 0u);
        hyst_hits_.assign(total, 0u);
        const uint32_t seed_h = profile_loaded_ ? cfg_.init_profile_heat : cfg_.init_uniform_heat;
        for (uint32_t s = 0u; s < n_vram_; ++s) {
            const size_t owner = static_cast<size_t>(slot_owner_[s]);
            heat_[owner] = seed_h;
            last_tick_[owner] = 1u;
        }
        tick_ = 2u;
        active_ = true;
        return true;
    }

    bool active() const noexcept { return active_; }
    void set_prefill_active(bool on) noexcept { prefill_active_ = on; }
    bool prefill_active() const noexcept { return prefill_active_; }
    bool profile_loaded() const noexcept { return profile_loaded_; }
    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t n_experts() const noexcept { return n_experts_; }
    uint32_t n_vram() const noexcept { return n_vram_; }
    uint32_t n_host() const noexcept { return n_layers_ * n_experts_ - n_vram_; }
    uint64_t expert_bytes() const noexcept { return expert_bytes_; }
    const Mih1HotpinStats& stats() const noexcept { return stats_; }
    const std::vector<int32_t>& vram_slot_table() const noexcept { return vram_slot_; }
    const std::vector<int32_t>& slot_owner_table() const noexcept { return slot_owner_; }

    int32_t slot_of(uint32_t layer, uint32_t expert) const noexcept {
        if (!active_ || layer >= n_layers_ || expert >= n_experts_) return -1;
        return vram_slot_[static_cast<size_t>(layer) * n_experts_ + expert];
    }

    /// Observe committed routed expert IDs for one layer, update heat & recency, and emit up to
    /// `max_swaps` global Heat-LRU swaps while strictly preserving the bijection.
    size_t observe_layer_routing(
        uint32_t layer,
        const int32_t* ids,
        size_t n_ids,
        Mih1HotpinSwap* out_swaps,
        size_t max_swaps) noexcept {
        if (!active_ || layer >= n_layers_ || ids == nullptr || n_ids == 0u) return 0u;

        ++step_count_;
        if (cfg_.decay_interval > 0u && (step_count_ % cfg_.decay_interval) == 0u) {
            const uint32_t sh = cfg_.decay_shift;
            for (uint32_t& h : heat_) {
                if (h > 0u) h -= (h >> sh) ? (h >> sh) : 1u;
            }
        }

        const size_t row = static_cast<size_t>(layer) * n_experts_;
        size_t emitted = 0u;
        const uint32_t cur_tick = ++tick_;

        for (size_t i = 0u; i < n_ids; ++i) {
            const int32_t e_i = ids[i];
            if (e_i < 0 || static_cast<uint32_t>(e_i) >= n_experts_) continue;
            const uint32_t e = static_cast<uint32_t>(e_i);
            const size_t id = row + e;
            ++stats_.accesses;
            last_tick_[id] = cur_tick;
            const uint32_t prev_h = heat_[id];
            heat_[id] = (prev_h <= (std::numeric_limits<uint32_t>::max)() - cfg_.heat_inc)
                            ? (prev_h + cfg_.heat_inc)
                            : (std::numeric_limits<uint32_t>::max)();

            if (vram_slot_[id] >= 0) {
                ++stats_.hits;
                hyst_hits_[id] = 0u;
                continue;
            }

            ++stats_.misses;
            if (n_vram_ == 0u) continue;

            if (hyst_hits_[id] < 255u) ++hyst_hits_[id];
            if (prefill_active_ || emitted >= max_swaps || out_swaps == nullptr) continue;
            const uint8_t req_hyst = profile_loaded_
                                         ? static_cast<uint8_t>((std::max<uint32_t>)(cfg_.promote_hysteresis, 3u))
                                         : cfg_.promote_hysteresis;
            if (hyst_hits_[id] < req_hyst) {
                ++stats_.thrash_suppressed;
                continue;
            }

            // Select global coldest resident expert (lowest heat, oldest tick tie-break).
            int32_t victim_slot = 0;
            int32_t victim_id = slot_owner_[0];
            uint32_t victim_h = heat_[static_cast<size_t>(victim_id)];
            uint32_t victim_t = last_tick_[static_cast<size_t>(victim_id)];
            for (uint32_t s = 1u; s < n_vram_; ++s) {
                const int32_t oid = slot_owner_[s];
                const uint32_t oh = heat_[static_cast<size_t>(oid)];
                const uint32_t ot = last_tick_[static_cast<size_t>(oid)];
                if (oh < victim_h || (oh == victim_h && ot < victim_t)) {
                    victim_slot = static_cast<int32_t>(s);
                    victim_id = oid;
                    victim_h = oh;
                    victim_t = ot;
                }
            }

            // Hysteresis guard: candidate must exceed hysteresis_mult * victim_heat (when victim_heat > 0).
            const uint64_t threshold = static_cast<uint64_t>(victim_h) * static_cast<uint64_t>(cfg_.hysteresis_mult);
            if (victim_h > 0u && static_cast<uint64_t>(heat_[id]) < threshold) {
                ++stats_.thrash_suppressed;
                continue;
            }

            // Swap while strictly preserving bijection: vram_slot_[slot_owner_[s]] == s.
            vram_slot_[static_cast<size_t>(victim_id)] = -1;
            hyst_hits_[static_cast<size_t>(victim_id)] = 0u;
            vram_slot_[id] = victim_slot;
            hyst_hits_[id] = 0u;
            slot_owner_[static_cast<size_t>(victim_slot)] = static_cast<int32_t>(id);

            Mih1HotpinSwap sw{};
            sw.slot = victim_slot;
            sw.promote_layer = layer;
            sw.promote_expert = e;
            sw.evict_layer = static_cast<uint32_t>(victim_id) / n_experts_;
            sw.evict_expert = static_cast<uint32_t>(victim_id) % n_experts_;
            out_swaps[emitted++] = sw;
            ++stats_.promotions;
            ++stats_.evictions;
        }
        return emitted;
    }

    /// Flush hottest cold experts accumulated during prefill in one batch (end-of-prefill sync).
    size_t flush_pending_swaps(Mih1HotpinSwap* out_swaps, size_t max_swaps) noexcept {
        if (!active_ || n_vram_ == 0u || out_swaps == nullptr || max_swaps == 0u) return 0u;
        const size_t total = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
        size_t emitted = 0u;
        while (emitted < max_swaps) {
            int32_t best_cold = -1;
            uint32_t best_h = 0u;
            for (size_t id = 0u; id < total; ++id) {
                if (vram_slot_[id] < 0 && hyst_hits_[id] >= cfg_.promote_hysteresis && heat_[id] > best_h) {
                    best_cold = static_cast<int32_t>(id);
                    best_h = heat_[id];
                }
            }
            if (best_cold < 0) break;
            int32_t victim_slot = 0;
            int32_t victim_id = slot_owner_[0];
            uint32_t victim_h = heat_[static_cast<size_t>(victim_id)];
            uint32_t victim_t = last_tick_[static_cast<size_t>(victim_id)];
            for (uint32_t s = 1u; s < n_vram_; ++s) {
                const int32_t oid = slot_owner_[s];
                const uint32_t oh = heat_[static_cast<size_t>(oid)];
                const uint32_t ot = last_tick_[static_cast<size_t>(oid)];
                if (oh < victim_h || (oh == victim_h && ot < victim_t)) {
                    victim_slot = static_cast<int32_t>(s);
                    victim_id = oid;
                    victim_h = oh;
                    victim_t = ot;
                }
            }
            const uint64_t threshold = static_cast<uint64_t>(victim_h) * static_cast<uint64_t>(cfg_.hysteresis_mult);
            if (victim_h > 0u && static_cast<uint64_t>(best_h) < threshold) break;
            vram_slot_[static_cast<size_t>(victim_id)] = -1;
            hyst_hits_[static_cast<size_t>(victim_id)] = 0u;
            vram_slot_[static_cast<size_t>(best_cold)] = victim_slot;
            hyst_hits_[static_cast<size_t>(best_cold)] = 0u;
            slot_owner_[static_cast<size_t>(victim_slot)] = best_cold;
            Mih1HotpinSwap sw{};
            sw.slot = victim_slot;
            sw.promote_layer = static_cast<uint32_t>(best_cold) / n_experts_;
            sw.promote_expert = static_cast<uint32_t>(best_cold) % n_experts_;
            sw.evict_layer = static_cast<uint32_t>(victim_id) / n_experts_;
            sw.evict_expert = static_cast<uint32_t>(victim_id) % n_experts_;
            out_swaps[emitted++] = sw;
            ++stats_.promotions;
            ++stats_.evictions;
        }
        return emitted;
    }

    bool verify_bijection() const noexcept {
        if (!active_) return true;
        const size_t total = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
        if (vram_slot_.size() != total || slot_owner_.size() != static_cast<size_t>(n_vram_)) return false;
        uint32_t count_res = 0u;
        for (size_t id = 0u; id < total; ++id) {
            const int32_t s = vram_slot_[id];
            if (s < -1) return false;
            if (s >= 0) {
                if (static_cast<uint32_t>(s) >= n_vram_) return false;
                if (slot_owner_[static_cast<size_t>(s)] != static_cast<int32_t>(id)) return false;
                ++count_res;
            }
        }
        if (count_res != n_vram_) return false;
        for (uint32_t s = 0u; s < n_vram_; ++s) {
            const int32_t oid = slot_owner_[s];
            if (oid < 0 || static_cast<size_t>(oid) >= total) return false;
            if (vram_slot_[static_cast<size_t>(oid)] != static_cast<int32_t>(s)) return false;
        }
        return true;
    }

    std::string format_startup_line() const {
        const uint32_t total = n_layers_ * n_experts_;
        const double pct = total > 0u ? (100.0 * static_cast<double>(n_vram_) / static_cast<double>(total)) : 0.0;
        const double vram_mib = static_cast<double>(static_cast<uint64_t>(n_vram_) * expert_bytes_) / 1048576.0;
        const double host_mib = static_cast<double>(static_cast<uint64_t>(total - n_vram_) * expert_bytes_) / 1048576.0;
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "haro mih1-hotpin: resident=%u/%u (%.1f%%, %.1f MiB VRAM, %.1f MiB pinned host, profile=%s)",
            n_vram_, total, pct, vram_mib, host_mib, profile_loaded_ ? "loaded" : "uniform");
        return std::string(buf);
    }

    std::string format_hits_line() const {
        char buf[192];
        std::snprintf(
            buf, sizeof(buf),
            "mih1-hotpin: hits=%llu misses=%llu hit_rate=%.2f%% swaps=%llu",
            static_cast<unsigned long long>(stats_.hits),
            static_cast<unsigned long long>(stats_.misses),
            stats_.hit_rate_pct(),
            static_cast<unsigned long long>(stats_.promotions));
        return std::string(buf);
    }

private:
    bool active_ = false;
    bool prefill_active_ = false;
    bool profile_loaded_ = false;
    uint32_t n_layers_ = 0u;
    uint32_t n_experts_ = 0u;
    uint32_t n_vram_ = 0u;
    uint64_t expert_bytes_ = 0u;
    uint32_t tick_ = 0u;
    uint64_t step_count_ = 0u;
    Mih1HotpinConfig cfg_{};
    std::vector<int32_t> vram_slot_;
    std::vector<int32_t> slot_owner_;
    std::vector<uint32_t> heat_;
    std::vector<uint32_t> last_tick_;
    std::vector<uint8_t> hyst_hits_;
    Mih1HotpinStats stats_{};
};

}  // namespace haro::core::mih1_hotpin

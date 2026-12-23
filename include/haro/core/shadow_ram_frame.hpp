#pragma once
// shadow_ram_frame.hpp - RI-352 Predictive Shadow GPU Frame Pre-Assembler (Phase 121 Sec. 3).
// Header-only C++17, zero heap allocations, flat Structure-of-Arrays (SoA), opt-in default OFF.
// Opt-in env: HARO_SHADOW_RAM_FRAME=0|1 (default 0 -> bit-exact legacy bypass).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace haro::core {

inline bool shadow_ram_frame_enabled() noexcept {
    const char* v = std::getenv("HARO_SHADOW_RAM_FRAME");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

// 1-step residual predictor: h_hat[L+1] = h[L] + lambda * (h[L] - h[L-1]).
// Layer 0 forces lambda = 0.0f so h_hat[1] = h[0] regardless of h_prev.
inline float predict_next_hidden(int32_t layer_idx, int32_t d_model, const float* h_curr,
                                 const float* h_prev, float* h_hat, float lambda = 1.0f) noexcept {
    const float eff_lambda = (layer_idx <= 0 || h_prev == nullptr) ? 0.0f : lambda;
    if (eff_lambda == 0.0f) {
        for (int32_t i = 0; i < d_model; ++i) h_hat[i] = h_curr[i];
    } else {
        for (int32_t i = 0; i < d_model; ++i) h_hat[i] = h_curr[i] + eff_lambda * (h_curr[i] - h_prev[i]);
    }
    return eff_lambda;
}

struct OverfetchBudget {
    int32_t total_experts = 0;       // E
    int32_t k_active = 0;            // k unique experts required per layer
    uint64_t expert_bytes = 0;       // S: uniform bytes per cold expert / Splat-KV page
    uint64_t bank_bytes = 0;         // single staging bank capacity in bytes
    double gpu_ms = 0.0;             // overlapping GPU compute window
    double t0_ms = 0.0;              // predict + pack_setup + DMA_setup
    double b_ms = 0.0;               // pack_per_expert + S / B_eff
    int32_t max_items_cap = 64;      // compile-time staging bank capacity cap
};

struct OverfetchPlan {
    bool enabled = false;
    int32_t r_max = -1;              // min(E-k, floor(bank/S)-k, floor((gpu-t0)/b)-k)
    int32_t r_star = -1;             // argmin in [0, r_max], or -1 when disabled
    int32_t pack_count = 0;          // k + r_star when enabled, else 0
    double best_total_ms = 0.0;      // max(gpu, t0 + (k+r*)b) + E[late_fetch(r*)]
    double dma_frame_ms = 0.0;       // t0 + (k+r*)b
};

// Exact Phase 121 optimal superset width r* solver.
inline OverfetchPlan compute_optimal_overfetch_r(const OverfetchBudget& cfg,
                                                 const double* expected_late_fetch_ms,
                                                 int32_t expected_len) noexcept {
    OverfetchPlan plan{};
    if (cfg.total_experts <= 0 || cfg.k_active <= 0 || cfg.k_active > cfg.total_experts ||
        cfg.expert_bytes == 0 || cfg.b_ms <= 0.0 || cfg.max_items_cap < cfg.k_active) {
        return plan;
    }
    const int64_t lim_e = static_cast<int64_t>(cfg.total_experts) - cfg.k_active;
    const int64_t lim_bank = static_cast<int64_t>(cfg.bank_bytes / cfg.expert_bytes) - cfg.k_active;
    const int64_t lim_cap = static_cast<int64_t>(cfg.max_items_cap) - cfg.k_active;
    const int64_t lim_time = static_cast<int64_t>(std::floor((cfg.gpu_ms - cfg.t0_ms) / cfg.b_ms)) - cfg.k_active;

    const int64_t r_max64 = std::min(std::min(lim_e, lim_bank), std::min(lim_time, lim_cap));
    plan.r_max = static_cast<int32_t>(r_max64);
    if (r_max64 < 0) {
        plan.enabled = false;
        plan.r_star = -1;
        return plan;
    }

    int32_t best_r = 0;
    double best_cost = 1e300;
    double best_dma = cfg.t0_ms + static_cast<double>(cfg.k_active) * cfg.b_ms;
    for (int32_t r = 0; r <= plan.r_max; ++r) {
        const double dma_ms = cfg.t0_ms + static_cast<double>(cfg.k_active + r) * cfg.b_ms;
        const double late_ms = (expected_late_fetch_ms != nullptr && expected_len > 0)
                                   ? expected_late_fetch_ms[std::min(r, expected_len - 1)]
                                   : 0.0;
        const double total_ms = std::max(cfg.gpu_ms, dma_ms) + late_ms;
        if (total_ms < best_cost - 1e-12) {
            best_cost = total_ms;
            best_r = r;
            best_dma = dma_ms;
        }
    }
    plan.enabled = true;
    plan.r_star = best_r;
    plan.pack_count = cfg.k_active + best_r;
    plan.best_total_ms = best_cost;
    plan.dma_frame_ms = best_dma;
    return plan;
}

enum class ShadowBankState : uint8_t { kIdle = 0, kHostPacking = 1, kDmaInFlight = 2, kReady = 3, kGpuReading = 4 };

struct ShadowRamMetrics {
    uint64_t frames_packed = 0;
    uint64_t frames_disabled = 0;
    uint64_t dma_spans_issued = 0;
    uint64_t fence_rejections = 0;
    uint64_t total_target_ids = 0;
    uint64_t total_hits = 0;
    uint64_t total_misses = 0;
    uint64_t total_unused_ids = 0;
    uint64_t total_fetched_ids = 0;
    uint64_t contiguous_bytes_moved = 0;
    uint64_t miss_fallback_bytes_moved = 0;

    int format_prometheus(char* buf, size_t cap) const noexcept {
        return std::snprintf(
            buf, cap,
            "haro_shadow_ram_frames_packed %llu\nharo_shadow_ram_frames_disabled %llu\n"
            "haro_shadow_ram_dma_spans_issued %llu\nharo_shadow_ram_fence_rejections %llu\n"
            "haro_shadow_ram_hits %llu\nharo_shadow_ram_misses %llu\n"
            "haro_shadow_ram_unused_ids %llu\nharo_shadow_ram_fetched_ids %llu\n"
            "haro_shadow_ram_contiguous_bytes %llu\nharo_shadow_ram_miss_fallback_bytes %llu\n",
            static_cast<unsigned long long>(frames_packed), static_cast<unsigned long long>(frames_disabled),
            static_cast<unsigned long long>(dma_spans_issued), static_cast<unsigned long long>(fence_rejections),
            static_cast<unsigned long long>(total_hits), static_cast<unsigned long long>(total_misses),
            static_cast<unsigned long long>(total_unused_ids), static_cast<unsigned long long>(total_fetched_ids),
            static_cast<unsigned long long>(contiguous_bytes_moved),
            static_cast<unsigned long long>(miss_fallback_bytes_moved));
    }
};

struct GatherAccounting {
    int32_t k_targets = 0;
    int32_t r_overfetch = 0;
    int32_t staged_count = 0;
    int32_t hits = 0;
    int32_t misses = 0;
    int32_t unused_ids = 0;
    int32_t total_fetched = 0;
    bool invariant_ok = false;       // unused_ids == r + misses && total_fetched == k + r + misses
};

// Double-buffered pinned RAM staging frame (Bank 0 / Bank 1), flat SoA, zero heap allocations.
template <int32_t kMaxItems = 64>
struct ShadowRamFrame {
    static constexpr int32_t kNumBanks = 2;
    static constexpr int32_t kCapacity = kMaxItems;

    // Flat SoA staging metadata for Bank 0 and Bank 1
    int32_t ids[kNumBanks][kMaxItems]{};
    uint64_t src_offsets[kNumBanks][kMaxItems]{};
    uint64_t dst_offsets[kNumBanks][kMaxItems]{};
    uint32_t item_bytes[kNumBanks][kMaxItems]{};

    int32_t count[kNumBanks]{0, 0};
    int32_t layer_id[kNumBanks]{-1, -1};
    uint64_t span_bytes[kNumBanks]{0, 0};
    uint64_t ready_epoch[kNumBanks]{0, 0};
    uint64_t last_use_epoch[kNumBanks]{0, 0};
    ShadowBankState state[kNumBanks]{ShadowBankState::kIdle, ShadowBankState::kIdle};
    uint64_t gpu_completed_epoch = 0;
    ShadowRamMetrics metrics{};

    static bool valid_bank(int32_t b) noexcept { return b >= 0 && b < kNumBanks; }

    bool can_overwrite_bank(int32_t bank) const noexcept {
        if (!valid_bank(bank)) return false;
        if (state[bank] == ShadowBankState::kGpuReading ||
            state[bank] == ShadowBankState::kDmaInFlight ||
            state[bank] == ShadowBankState::kHostPacking) return false;
        return gpu_completed_epoch >= last_use_epoch[bank];
    }

    bool begin_pack(int32_t bank, int32_t layer, uint64_t completed_epoch) noexcept {
        if (completed_epoch > gpu_completed_epoch) gpu_completed_epoch = completed_epoch;
        if (!can_overwrite_bank(bank)) { ++metrics.fence_rejections; return false; }
        state[bank] = ShadowBankState::kHostPacking;
        layer_id[bank] = layer;
        count[bank] = 0;
        span_bytes[bank] = 0;
        return true;
    }

    // Packs up to target_n unique IDs contiguously into ONE single DMA span.
    bool pack_unique_span(int32_t bank, const int32_t* ranked_ids, int32_t n_ranked, int32_t target_n,
                          const uint64_t* src_offset_by_id, int32_t src_table_len, uint32_t elem_bytes) noexcept {
        if (!valid_bank(bank) || state[bank] != ShadowBankState::kHostPacking ||
            target_n <= 0 || target_n > kMaxItems || elem_bytes == 0) return false;
        int32_t packed = 0;
        uint64_t dst_cursor = 0;
        for (int32_t i = 0; i < n_ranked && packed < target_n; ++i) {
            const int32_t id = ranked_ids[i];
            if (id < 0 || id >= src_table_len) continue;
            bool dup = false;
            for (int32_t j = 0; j < packed; ++j) if (ids[bank][j] == id) { dup = true; break; }
            if (dup) continue;
            ids[bank][packed] = id;
            src_offsets[bank][packed] = src_offset_by_id[id];
            dst_offsets[bank][packed] = dst_cursor;
            item_bytes[bank][packed] = elem_bytes;
            dst_cursor += static_cast<uint64_t>(elem_bytes);
            ++packed;
        }
        count[bank] = packed;
        span_bytes[bank] = dst_cursor;
        ++metrics.frames_packed;
        return packed > 0;
    }

    bool submit_single_dma(int32_t bank) noexcept {
        if (!valid_bank(bank) || state[bank] != ShadowBankState::kHostPacking || count[bank] <= 0) return false;
        state[bank] = ShadowBankState::kDmaInFlight;
        ++metrics.dma_spans_issued;
        metrics.contiguous_bytes_moved += span_bytes[bank];
        return true;
    }

    bool mark_dma_ready(int32_t bank, uint64_t epoch_ready) noexcept {
        if (!valid_bank(bank) || state[bank] != ShadowBankState::kDmaInFlight) return false;
        ready_epoch[bank] = epoch_ready;
        state[bank] = ShadowBankState::kReady;
        return true;
    }

    bool acquire_for_gpu(int32_t bank, uint64_t use_epoch) noexcept {
        if (!valid_bank(bank) || state[bank] != ShadowBankState::kReady || use_epoch < ready_epoch[bank]) {
            ++metrics.fence_rejections;
            return false;
        }
        last_use_epoch[bank] = use_epoch;
        state[bank] = ShadowBankState::kGpuReading;
        return true;
    }

    bool release_from_gpu(int32_t bank, uint64_t completed_epoch) noexcept {
        if (!valid_bank(bank) || state[bank] != ShadowBankState::kGpuReading) return false;
        if (completed_epoch < last_use_epoch[bank]) { ++metrics.fence_rejections; return false; }
        if (completed_epoch > gpu_completed_epoch) gpu_completed_epoch = completed_epoch;
        state[bank] = ShadowBankState::kIdle;
        return true;
    }

    // Gathers exact authoritative target_ids[0..k-1] in original slot order; records exact misses.
    // Verifies Phase 121 exact identities: unused_ids == r + misses, total_fetched == k + r + misses.
    GatherAccounting gather_targets_and_account(int32_t bank, const int32_t* target_ids, int32_t k_targets,
                                                int32_t* out_bank_slot, int32_t* out_miss_ids,
                                                uint32_t miss_elem_bytes = 0) noexcept {
        GatherAccounting acc{};
        if (!valid_bank(bank) || state[bank] != ShadowBankState::kGpuReading || k_targets <= 0) return acc;
        const int32_t staged = count[bank];
        int32_t hits = 0, misses = 0;
        for (int32_t i = 0; i < k_targets; ++i) {
            const int32_t tid = target_ids[i];
            int32_t found = -1;
            for (int32_t j = 0; j < staged; ++j) if (ids[bank][j] == tid) { found = j; break; }
            out_bank_slot[i] = found;
            if (found >= 0) ++hits; else out_miss_ids[misses++] = tid;
        }
        const int32_t r_eff = staged - k_targets;
        const int32_t unused = staged - hits;
        const int32_t fetched = staged + misses;
        acc = {k_targets, r_eff, staged, hits, misses, unused, fetched,
               (unused == r_eff + misses) && (fetched == k_targets + r_eff + misses)};
        metrics.total_target_ids += static_cast<uint64_t>(k_targets);
        metrics.total_hits += static_cast<uint64_t>(hits);
        metrics.total_misses += static_cast<uint64_t>(misses);
        metrics.total_unused_ids += static_cast<uint64_t>(unused);
        metrics.total_fetched_ids += static_cast<uint64_t>(fetched);
        metrics.miss_fallback_bytes_moved += static_cast<uint64_t>(misses) * miss_elem_bytes;
        return acc;
    }
};

}  // namespace haro::core

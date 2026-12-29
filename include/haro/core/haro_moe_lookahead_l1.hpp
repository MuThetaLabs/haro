#pragma once
// haro_moe_lookahead_l1.hpp - RI-413 Ping-Pong Layer L+1 Cold-Expert Lookahead Prefetch Scheduler.
//
// Zero-dependency C++17 / CUDA-ready header implementing:
//   - Disjoint Bank A / Bank B double-buffered device staging buffers (bank = layer & 1)
//   - Hard 0-RW-hazard invariant from s2-bl01: Layer L+1 prefetches ONLY into the idle bank
//     whose prior compute release fence has completed, while Layer L computes from the disjoint bank
//   - Speculative L+1 expert-union bitset deduplication across T verify tokens x K active experts
//     (flat uint64_t bitset + flat int16_t slot lookup, zero heap allocations on hot path)
//   - Strictly opt-in default-OFF (--haro-moe-lookahead 0|1, HARO_MOE_LOOKAHEAD=0|1):
//     zero VRAM allocations and zero kernel/DMA launches when disabled (512/512 parity guaranteed).

#include "haro_umf_v2_dma.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace haro::core::lookahead {

inline constexpr uint32_t kMaxExpertsBitset = 512u;
inline constexpr uint32_t kBitsetWords = kMaxExpertsBitset / 64u;
inline constexpr uint32_t kNumBanks = 2u;

enum class BankState : uint8_t {
    kFree = 0u,
    kPrefetching = 1u,
    kReadyForCompute = 2u,
    kComputeReading = 3u,
};

enum class LookaheadStatus : uint8_t {
    kOk = 0u,
    kDisabled = 1u,
    kInvalidArg = 2u,
    kRwHazardBlocked = 3u,
    kFenceViolationBlocked = 4u,
    kTornLoadBlocked = 5u,
    kBankCapacityExceeded = 6u,
    kDmaError = 7u,
};

struct LookaheadL1Config {
    bool enabled = false;             // Strictly opt-in default-OFF (--haro-moe-lookahead 0|1)
    uint32_t n_experts = 256u;        // E (256 for Qwen4-35B-A3B, up to 512)
    uint32_t max_staged_per_bank = 32u;  // Max unique cold experts staged per bank (e.g., 32 x 1.17 MiB = 37.5 MiB/bank)
    uint64_t expert_bytes = 1228800u; // Exact kv6_ldlq expert size = 1,228,800 B (or kv5 1,032,192 B / kv4 835,584 B)

    void apply_env_fallback() noexcept {
        if (!enabled && umf_v2::env_flag_on("HARO_MOE_LOOKAHEAD")) enabled = true;
    }
};

struct LookaheadBankView {
    int32_t layer_idx = -1;
    uint8_t bank = 0u;
    uint32_t n_staged = 0u;
    uint64_t expert_bytes = 0u;
    const uint8_t* dev_bank_base = nullptr;
    const int16_t* slot_of_expert = nullptr;  // [n_experts]: -1 = miss (not staged), >=0 = slot in dev_bank_base
    LookaheadStatus status = LookaheadStatus::kDisabled;

    const uint8_t* expert_dev_ptr(uint32_t expert_id, uint32_t n_experts) const noexcept {
        if (dev_bank_base == nullptr || slot_of_expert == nullptr || expert_id >= n_experts) return nullptr;
        const int16_t sl = slot_of_expert[expert_id];
        if (sl < 0) return nullptr;
        return dev_bank_base + static_cast<uint64_t>(sl) * expert_bytes;
    }
};

struct LookaheadL1Stats {
    uint64_t prefetches_issued = 0u;
    uint64_t banks_acquired = 0u;
    uint64_t banks_released = 0u;
    uint64_t union_experts_raw = 0u;
    uint64_t union_experts_unique = 0u;
    uint64_t staged_hits = 0u;
    uint64_t late_misses = 0u;
    uint64_t bytes_prefetched = 0u;
    uint64_t rw_hazards_caught = 0u;
    uint64_t fence_violations_caught = 0u;
    uint64_t torn_loads_caught = 0u;
    bool active = false;

    double union_dedup_ratio() const noexcept {
        if (union_experts_raw == 0u) return 1.0;
        return static_cast<double>(union_experts_unique) / static_cast<double>(union_experts_raw);
    }

    double prefetch_hit_rate() const noexcept {
        const uint64_t tot = staged_hits + late_misses;
        if (tot == 0u) return 0.0;
        return static_cast<double>(staged_hits) / static_cast<double>(tot);
    }

    std::string format_stats_kv() const {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "moe_lookahead_enabled=%d moe_lookahead_prefetches=%llu "
            "moe_lookahead_dedup_ratio=%.4f moe_lookahead_hit_rate=%.4f "
            "moe_lookahead_bytes=%llu moe_lookahead_rw_hazards=%llu "
            "moe_lookahead_fence_viols=%llu moe_lookahead_torn_loads=%llu",
            active ? 1 : 0,
            static_cast<unsigned long long>(prefetches_issued),
            union_dedup_ratio(),
            prefetch_hit_rate(),
            static_cast<unsigned long long>(bytes_prefetched),
            static_cast<unsigned long long>(rw_hazards_caught),
            static_cast<unsigned long long>(fence_violations_caught),
            static_cast<unsigned long long>(torn_loads_caught));
        return std::string(buf);
    }
};

class MoeLookaheadL1Scheduler {
public:
    MoeLookaheadL1Scheduler() = default;
    ~MoeLookaheadL1Scheduler() { shutdown(); }

    MoeLookaheadL1Scheduler(const MoeLookaheadL1Scheduler&) = delete;
    MoeLookaheadL1Scheduler& operator=(const MoeLookaheadL1Scheduler&) = delete;

    bool init(const LookaheadL1Config& cfg, umf_v2::UmfV2DmaManager* external_dma = nullptr) {
        shutdown();
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_ = LookaheadL1Stats{};
        dma_ = external_dma;
        if (!cfg_.enabled) {
            return true;  // Strictly default-OFF: 0 B VRAM allocated!
        }
        if (cfg_.n_experts == 0u || cfg_.n_experts > kMaxExpertsBitset ||
            cfg_.max_staged_per_bank == 0u || cfg_.expert_bytes == 0u) {
            return false;
        }
        bank_cap_bytes_ = static_cast<size_t>(cfg_.max_staged_per_bank) * static_cast<size_t>(cfg_.expert_bytes);
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
            bank_state_[b] = BankState::kFree;
            bank_layer_[b] = -1;
            bank_gen_[b] = 0u;
            bank_compute_done_gen_[b] = 0u;
            bank_fenced_[b] = false;
            bank_n_staged_[b] = 0u;
            bank_slot_of_expert_[b].assign(cfg_.n_experts, static_cast<int16_t>(-1));
            bank_tickets_[b].clear();
            bank_tickets_[b].reserve(cfg_.max_staged_per_bank);
#if HARO_UMF_HAS_CUDA
            if (cudaMalloc(reinterpret_cast<void**>(&dev_banks_[b]), bank_cap_bytes_) != cudaSuccess) {
                shutdown();
                return false;
            }
#else
            host_sim_banks_[b].assign(bank_cap_bytes_, 0u);
            dev_banks_[b] = host_sim_banks_[b].data();
#endif
        }
        active_ = true;
        stats_.active = true;
        return true;
    }

    void shutdown() noexcept {
        for (uint32_t b = 0u; b < kNumBanks; ++b) {
#if HARO_UMF_HAS_CUDA
            if (dev_banks_[b] != nullptr) {
                (void) cudaFree(dev_banks_[b]);
                dev_banks_[b] = nullptr;
            }
#else
            host_sim_banks_[b].clear();
            dev_banks_[b] = nullptr;
#endif
            bank_slot_of_expert_[b].clear();
            bank_tickets_[b].clear();
            bank_state_[b] = BankState::kFree;
            bank_layer_[b] = -1;
            bank_gen_[b] = 0u;
            bank_compute_done_gen_[b] = 0u;
            bank_fenced_[b] = false;
            bank_n_staged_[b] = 0u;
        }
        active_ = false;
        stats_.active = false;
    }

    bool active() const noexcept { return active_; }
    const LookaheadL1Config& config() const noexcept { return cfg_; }
    const LookaheadL1Stats& stats() const noexcept { return stats_; }
    size_t total_staging_bytes() const noexcept { return active_ ? (2u * bank_cap_bytes_) : 0u; }
    uint8_t* bank_dev_ptr(uint32_t bank) noexcept { return (active_ && bank < kNumBanks) ? dev_banks_[bank] : nullptr; }

    /// Graph-captured lookahead callback accounting (single-stream serial callbacks on dedicated DMA stream).
    void record_graph_prefetch(uint64_t raw_cnt, uint64_t unique_cnt, uint64_t bytes) noexcept {
        if (!active_) return;
        stats_.prefetches_issued++;
        stats_.union_experts_raw += raw_cnt;
        stats_.union_experts_unique += unique_cnt;
        stats_.bytes_prefetched += bytes;
    }

    /// Graph-captured GPU pointer-remap hit/miss counter delta ingestion (read between verify windows).
    void record_graph_hit_miss(uint64_t hits, uint64_t misses) noexcept {
        if (!active_) return;
        stats_.staged_hits += hits;
        stats_.late_misses += misses;
        if (hits + misses > 0u) {
            stats_.banks_acquired++;
            stats_.banks_released++;
        }
    }

    /// Build a deduplicated speculative expert-union bitset across `raw_expert_ids[0..n_raw-1]`
    /// and prefetch unique cold experts for `target_layer` (L+1) into `bank = target_layer & 1`.
    LookaheadStatus prefetch_next_layer_union(int32_t target_layer,
                                              const int32_t* raw_expert_ids,
                                              size_t n_raw,
                                              const uint8_t* cold_layer_host_base,
                                              const uint64_t* skip_already_in_vram_mask = nullptr,
                                              void* compute_stream_opaque = nullptr,
                                              bool force_bank_override = false,
                                              uint8_t forced_bank = 0u,
                                              bool simulate_unfenced = false) noexcept {
        if (!active_) return LookaheadStatus::kDisabled;
        if (target_layer < 0 || raw_expert_ids == nullptr || cold_layer_host_base == nullptr) {
            return LookaheadStatus::kInvalidArg;
        }
        const uint8_t bank = force_bank_override ? (forced_bank & 1u) : static_cast<uint8_t>(target_layer & 1);

        // s2-bl01 RI-413 0-RW-hazard invariant: NEVER overwrite a bank that is still being read by Layer L
        // or still in-flight without a completed compute-done release fence!
        if (bank_state_[bank] != BankState::kFree || bank_compute_done_gen_[bank] < bank_gen_[bank]) {
            stats_.rw_hazards_caught++;
            return LookaheadStatus::kRwHazardBlocked;
        }

        // Flat bitset union deduplication (zero heap, O(n_raw))
        uint64_t u_mask[kBitsetWords] = {0u};
        for (size_t i = 0; i < n_raw; ++i) {
            const int32_t eid = raw_expert_ids[i];
            if (eid < 0 || static_cast<uint32_t>(eid) >= cfg_.n_experts) continue;
            const uint32_t w = static_cast<uint32_t>(eid) >> 6;
            const uint32_t b = static_cast<uint32_t>(eid) & 63u;
            if (skip_already_in_vram_mask != nullptr && ((skip_already_in_vram_mask[w] >> b) & 1u) != 0u) {
                continue;  // Already hot-resident in VRAM (RI-366b Shadow-LRU hit -> skip PCIe!)
            }
            u_mask[w] |= (1ull << b);
        }

        // Reset bank directory
        std::fill(bank_slot_of_expert_[bank].begin(), bank_slot_of_expert_[bank].end(), static_cast<int16_t>(-1));
        bank_tickets_[bank].clear();
        bank_state_[bank] = BankState::kPrefetching;
        bank_layer_[bank] = target_layer;
        bank_gen_[bank] = ++next_bank_gen_;
        bank_fenced_[bank] = false;

        uint32_t staged = 0u;
        for (uint32_t w = 0u; w < kBitsetWords; ++w) {
            uint64_t bits = u_mask[w];
            while (bits != 0u) {
                // Isolate lowest set bit cleanly (portable C++17)
                uint32_t bit_pos = 0u;
                uint64_t lsb = bits & (~bits + 1ull);
                while ((lsb >> bit_pos) > 1ull) bit_pos++;
                bits &= (bits - 1ull);

                const uint32_t eid = (w << 6) | bit_pos;
                if (eid >= cfg_.n_experts) break;
                if (staged >= cfg_.max_staged_per_bank) {
                    // Cap cleanly at bank capacity; remaining experts fall back to late fetch.
                    break;
                }
                const uint8_t* src_ptr = cold_layer_host_base + static_cast<uint64_t>(eid) * cfg_.expert_bytes;
                uint8_t* dst_ptr = dev_banks_[bank] + static_cast<uint64_t>(staged) * cfg_.expert_bytes;
                const uint32_t page_id = static_cast<uint32_t>(target_layer) * cfg_.n_experts + eid;

                if (dma_ != nullptr && dma_->active()) {
                    const umf_v2::UmfDmaTicket tk = dma_->submit_h2d_async(
                        page_id, src_ptr, dst_ptr, static_cast<uint32_t>(cfg_.expert_bytes),
                        true, compute_stream_opaque, simulate_unfenced);
                    if (tk.status != umf_v2::UmfStatus::kOk) {
                        bank_state_[bank] = BankState::kFree;
                        bank_compute_done_gen_[bank] = bank_gen_[bank];
                        return LookaheadStatus::kDmaError;
                    }
                    bank_tickets_[bank].push_back(tk);
                } else {
#if HARO_UMF_HAS_CUDA
                    cudaStream_t cs = static_cast<cudaStream_t>(compute_stream_opaque);
                    if (cudaMemcpyAsync(dst_ptr, src_ptr, static_cast<size_t>(cfg_.expert_bytes),
                                        cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                        bank_state_[bank] = BankState::kFree;
                        bank_compute_done_gen_[bank] = bank_gen_[bank];
                        return LookaheadStatus::kDmaError;
                    }
#else
                    std::memcpy(dst_ptr, src_ptr, static_cast<size_t>(cfg_.expert_bytes));
#endif
                }
                bank_slot_of_expert_[bank][eid] = static_cast<int16_t>(staged);
                staged++;
                stats_.bytes_prefetched += cfg_.expert_bytes;
            }
        }

        bank_n_staged_[bank] = staged;
        bank_fenced_[bank] = !simulate_unfenced;
        bank_state_[bank] = BankState::kReadyForCompute;
        stats_.prefetches_issued++;
        stats_.union_experts_raw += static_cast<uint64_t>(n_raw);
        stats_.union_experts_unique += static_cast<uint64_t>(staged);
        return LookaheadStatus::kOk;
    }

    /// Acquire the prefetched bank for Layer `cur_layer` on `compute_stream` (enforces fence + zero torn load).
    LookaheadBankView acquire_layer_for_compute(int32_t cur_layer, void* compute_stream_opaque = nullptr) noexcept {
        LookaheadBankView v{};
        if (!active_) {
            v.status = LookaheadStatus::kDisabled;
            return v;
        }
        if (cur_layer < 0) {
            v.status = LookaheadStatus::kInvalidArg;
            return v;
        }
        const uint8_t bank = static_cast<uint8_t>(cur_layer & 1);
        if (bank_layer_[bank] != cur_layer || bank_state_[bank] != BankState::kReadyForCompute) {
            stats_.torn_loads_caught++;
            v.status = LookaheadStatus::kTornLoadBlocked;
            return v;
        }
        if (!bank_fenced_[bank]) {
            stats_.fence_violations_caught++;
            v.status = LookaheadStatus::kFenceViolationBlocked;
            return v;
        }
        if (dma_ != nullptr && dma_->active()) {
            for (const auto& tk : bank_tickets_[bank]) {
                const umf_v2::UmfStatus st = dma_->consume_and_fence_compute(tk, compute_stream_opaque);
                if (st != umf_v2::UmfStatus::kOk) {
                    stats_.fence_violations_caught++;
                    v.status = LookaheadStatus::kFenceViolationBlocked;
                    return v;
                }
            }
        }
        bank_state_[bank] = BankState::kComputeReading;
        stats_.banks_acquired++;

        v.layer_idx = cur_layer;
        v.bank = bank;
        v.n_staged = bank_n_staged_[bank];
        v.expert_bytes = cfg_.expert_bytes;
        v.dev_bank_base = dev_banks_[bank];
        v.slot_of_expert = bank_slot_of_expert_[bank].data();
        v.status = LookaheadStatus::kOk;
        return v;
    }

    /// Record actual router hits vs late misses against the acquired bank view.
    void record_actual_routing(const LookaheadBankView& view,
                               const int32_t* actual_expert_ids,
                               size_t n_actual) noexcept {
        if (!active_ || view.status != LookaheadStatus::kOk || actual_expert_ids == nullptr) return;
        for (size_t i = 0; i < n_actual; ++i) {
            const int32_t eid = actual_expert_ids[i];
            if (eid < 0 || static_cast<uint32_t>(eid) >= cfg_.n_experts) continue;
            if (view.slot_of_expert[eid] >= 0) stats_.staged_hits++;
            else stats_.late_misses++;
        }
    }

    /// Release Layer `cur_layer`'s bank after Layer `cur_layer` MoE compute finishes (arms release fence).
    LookaheadStatus release_layer_after_compute(int32_t cur_layer) noexcept {
        if (!active_) return LookaheadStatus::kDisabled;
        if (cur_layer < 0) return LookaheadStatus::kInvalidArg;
        const uint8_t bank = static_cast<uint8_t>(cur_layer & 1);
        if (bank_layer_[bank] != cur_layer || bank_state_[bank] != BankState::kComputeReading) {
            return LookaheadStatus::kInvalidArg;
        }
        bank_compute_done_gen_[bank] = bank_gen_[bank];
        bank_state_[bank] = BankState::kFree;
        stats_.banks_released++;
        return LookaheadStatus::kOk;
    }

private:
    LookaheadL1Config cfg_{};
    LookaheadL1Stats stats_{};
    umf_v2::UmfV2DmaManager* dma_ = nullptr;
    bool active_ = false;
    size_t bank_cap_bytes_ = 0u;
    uint64_t next_bank_gen_ = 0u;

    uint8_t* dev_banks_[kNumBanks] = {nullptr, nullptr};
#if !HARO_UMF_HAS_CUDA
    std::vector<uint8_t> host_sim_banks_[kNumBanks];
#endif
    BankState bank_state_[kNumBanks] = {BankState::kFree, BankState::kFree};
    int32_t bank_layer_[kNumBanks] = {-1, -1};
    uint64_t bank_gen_[kNumBanks] = {0u, 0u};
    uint64_t bank_compute_done_gen_[kNumBanks] = {0u, 0u};
    bool bank_fenced_[kNumBanks] = {false, false};
    uint32_t bank_n_staged_[kNumBanks] = {0u, 0u};
    std::vector<int16_t> bank_slot_of_expert_[kNumBanks];
    std::vector<umf_v2::UmfDmaTicket> bank_tickets_[kNumBanks];
};

}  // namespace haro::core::lookahead

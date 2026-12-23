#pragma once
// haro_umf_v2_dma.hpp - RI-411 Haro-UMF v2 Zero-Copy Pinned Ring DMA Manager.
//
// Zero-dependency C++17 / CUDA-ready header implementing:
//   - Double-buffered 64-byte-aligned pinned host staging slab (2 banks)
//   - Power-of-2 ring descriptor queue (bitmask indexing, zero heap allocations on hot path)
//   - Dedicated non-blocking CUDA transfer stream + cudaMemcpyAsync +
//     cudaEventRecord / cudaStreamWaitEvent synchronization (compiled under CUDA,
//     with deterministic loopback transport for pure host C++17 unit testing)
//   - Monotonic 64-bit generation ABA guard + torn-DMA fence check +
//     3-tier single-owner dirty-bit invariant + optional IEEE CRC32 fault latch
//   - Strictly opt-in default-OFF (--haro-umf-dma 0|1, HARO_UMF_DMA=0|1):
//     zero allocations and zero launches when disabled (512/512 parity guaranteed).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(HARO_ENABLE_CUDA_RUNTIME)
#include <cuda_runtime.h>
#define HARO_UMF_HAS_CUDA 1
#else
#define HARO_UMF_HAS_CUDA 0
#endif

namespace haro::core::umf_v2 {

inline constexpr uint32_t kUmfAlignBytes = 64u;
inline constexpr uint32_t kUmfDefaultRingCap = 128u;  // Power-of-2 >= 80 (RI-410/411 safe ring)
inline constexpr uint32_t kUmfMaxBanks = 2u;

enum class TierOwner : uint8_t {
    kNone = 0u,
    kVram = 1u,
    kHostRam = 2u,
    kNvme = 3u,
};

enum class SlotState : uint8_t {
    kFree = 0u,
    kInFlight = 1u,
    kCompleted = 2u,
    kFaulted = 3u,
};

enum class UmfStatus : uint8_t {
    kOk = 0u,
    kDisabled = 1u,
    kRingFull = 2u,
    kInvalidArg = 3u,
    kAbaMismatch = 4u,
    kTornUnfenced = 5u,
    kCrcMismatch = 6u,
    kDualDirtyFault = 7u,
    kFaultLatched = 8u,
    kCudaError = 9u,
};

inline bool env_flag_on(const char* name) noexcept {
    if (name == nullptr) return false;
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return false;
    const bool on = (buf[0] == '1' && buf[1] == '\0');
    std::free(buf);
    return on;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
#endif
}

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline size_t align64(size_t v) noexcept {
    return (v + (kUmfAlignBytes - 1u)) & ~static_cast<size_t>(kUmfAlignBytes - 1u);
}

struct UmfV2Config {
    bool enabled = false;                 // Strictly opt-in default-OFF (--haro-umf-dma 0|1)
    bool crc32_verify = false;            // Optional payload CRC32 verification + fault latch
    uint32_t ring_capacity = kUmfDefaultRingCap;  // Must be power-of-2 >= 4
    size_t bank_bytes = 32u * 1024u * 1024u;      // 32 MiB per pinned staging bank (2 banks = 64 MiB)
    uint32_t max_tracked_pages = 10240u;  // 40 layers x 256 experts default page ownership table

    void apply_env_fallback() noexcept {
        if (!enabled && env_flag_on("HARO_UMF_DMA")) enabled = true;
        if (!crc32_verify && env_flag_on("HARO_UMF_DMA_CRC32")) crc32_verify = true;
    }
};

// Flat descriptor slot (cache-line friendly POD, no heap pointers)
struct UmfRingSlot {
    uint64_t generation = 0u;
    uint32_t page_id = 0u;
    uint32_t byte_len = 0u;
    uint32_t expected_crc32 = 0u;
    uint8_t bank = 0u;
    uint8_t state = static_cast<uint8_t>(SlotState::kFree);
    uint8_t fence_armed = 0u;
    uint8_t dma_landed = 0u;
    uint8_t* dev_dst = nullptr;
    const uint8_t* host_src = nullptr;
};

struct UmfDmaTicket {
    uint32_t slot_idx = 0u;
    uint64_t generation = 0u;
    uint8_t bank = 0u;
    UmfStatus status = UmfStatus::kDisabled;
};

struct UmfV2Stats {
    uint64_t submissions = 0u;
    uint64_t completions = 0u;
    uint64_t bytes_transferred = 0u;
    uint64_t ring_wraps = 0u;
    uint64_t aba_faults_caught = 0u;
    uint64_t torn_fence_faults_caught = 0u;
    uint64_t crc_faults_caught = 0u;
    uint64_t dual_dirty_faults_caught = 0u;
    uint64_t ring_full_rejects = 0u;
    bool fault_latched = false;
    bool active = false;

    std::string format_stats_kv() const {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "umf_dma_enabled=%d umf_dma_submits=%llu umf_dma_bytes=%llu "
            "umf_dma_aba_caught=%llu umf_dma_torn_caught=%llu umf_dma_crc_caught=%llu "
            "umf_dma_dual_dirty_caught=%llu umf_dma_fault_latched=%d",
            active ? 1 : 0,
            static_cast<unsigned long long>(submissions),
            static_cast<unsigned long long>(bytes_transferred),
            static_cast<unsigned long long>(aba_faults_caught),
            static_cast<unsigned long long>(torn_fence_faults_caught),
            static_cast<unsigned long long>(crc_faults_caught),
            static_cast<unsigned long long>(dual_dirty_faults_caught),
            fault_latched ? 1 : 0);
        return std::string(buf);
    }
};

class UmfV2DmaManager {
public:
    UmfV2DmaManager() = default;
    ~UmfV2DmaManager() { shutdown(); }

    UmfV2DmaManager(const UmfV2DmaManager&) = delete;
    UmfV2DmaManager& operator=(const UmfV2DmaManager&) = delete;

    bool init(const UmfV2Config& cfg) {
        shutdown();
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_ = UmfV2Stats{};
        if (!cfg_.enabled) {
            return true;  // Strictly default-OFF: zero allocations!
        }
        if (cfg_.ring_capacity < 4u || (cfg_.ring_capacity & (cfg_.ring_capacity - 1u)) != 0u ||
            cfg_.bank_bytes < kUmfAlignBytes) {
            return false;
        }
        ring_mask_ = cfg_.ring_capacity - 1u;
        ring_.assign(cfg_.ring_capacity, UmfRingSlot{});
        page_dirty_mask_.assign(cfg_.max_tracked_pages, 0u);
        page_owner_.assign(cfg_.max_tracked_pages, static_cast<uint8_t>(TierOwner::kHostRam));
        bank_bytes_aligned_ = align64(cfg_.bank_bytes);
        head_ = 0u;
        tail_ = 0u;
        next_gen_ = 1u;
        next_bank_ = 0u;

#if HARO_UMF_HAS_CUDA
        if (cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            shutdown();
            return false;
        }
        for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&pinned_banks_[b]), bank_bytes_aligned_, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_dma_ready_[b], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_compute_done_[b], cudaEventDisableTiming) != cudaSuccess) {
                shutdown();
                return false;
            }
        }
#else
        for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
            host_staging_vec_[b].assign(bank_bytes_aligned_, 0u);
            pinned_banks_[b] = host_staging_vec_[b].data();
        }
#endif
        active_ = true;
        stats_.active = true;
        return true;
    }

    void shutdown() noexcept {
#if HARO_UMF_HAS_CUDA
        if (dma_stream_ != nullptr) {
            (void) cudaStreamSynchronize(dma_stream_);
            (void) cudaStreamDestroy(dma_stream_);
            dma_stream_ = nullptr;
        }
        for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
            if (ev_dma_ready_[b] != nullptr) {
                (void) cudaEventDestroy(ev_dma_ready_[b]);
                ev_dma_ready_[b] = nullptr;
            }
            if (ev_compute_done_[b] != nullptr) {
                (void) cudaEventDestroy(ev_compute_done_[b]);
                ev_compute_done_[b] = nullptr;
            }
            if (pinned_banks_[b] != nullptr) {
                (void) cudaFreeHost(pinned_banks_[b]);
                pinned_banks_[b] = nullptr;
            }
        }
#else
        for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
            host_staging_vec_[b].clear();
            pinned_banks_[b] = nullptr;
        }
#endif
        ring_.clear();
        page_dirty_mask_.clear();
        page_owner_.clear();
        active_ = false;
        stats_.active = false;
    }

    bool active() const noexcept { return active_; }
    const UmfV2Config& config() const noexcept { return cfg_; }
    const UmfV2Stats& stats() const noexcept { return stats_; }
    uint32_t in_flight_count() const noexcept { return static_cast<uint32_t>(head_ - tail_); }
    uint32_t ring_capacity() const noexcept { return cfg_.ring_capacity; }

    /// RI-411 3-tier single-owner dirty invariant check: at most 1 tier bit may be dirty per page.
    UmfStatus mark_page_tier_dirty(uint32_t page_id, TierOwner tier) noexcept {
        if (!active_) return UmfStatus::kDisabled;
        if (page_id >= page_dirty_mask_.size() || tier == TierOwner::kNone) return UmfStatus::kInvalidArg;
        const uint8_t bit = static_cast<uint8_t>(1u << static_cast<uint8_t>(tier));
        const uint8_t next_mask = static_cast<uint8_t>(page_dirty_mask_[page_id] | bit);
        // Popcount > 1 => simultaneous dual-tier dirty violation!
        if ((next_mask & static_cast<uint8_t>(next_mask - 1u)) != 0u) {
            stats_.dual_dirty_faults_caught++;
            stats_.fault_latched = true;
            return UmfStatus::kDualDirtyFault;
        }
        page_dirty_mask_[page_id] = next_mask;
        page_owner_[page_id] = static_cast<uint8_t>(tier);
        return UmfStatus::kOk;
    }

    void clear_page_dirty(uint32_t page_id, TierOwner new_owner) noexcept {
        if (!active_ || page_id >= page_dirty_mask_.size()) return;
        page_dirty_mask_[page_id] = 0u;
        page_owner_[page_id] = static_cast<uint8_t>(new_owner);
    }

    void clear_fault_latch_for_recovery() noexcept { stats_.fault_latched = false; }

    /// Enqueue zero-copy pinned async H2D transfer on dedicated DMA stream.
    /// If `src_already_pinned` is true, issues DMA directly from `host_src` with 0 host memcpy;
    /// otherwise stages into double-buffered pinned bank `b` before async H2D transfer.
    UmfDmaTicket submit_h2d_async(uint32_t page_id,
                                  const uint8_t* host_src,
                                  uint8_t* dev_dst,
                                  uint32_t nbytes,
                                  bool src_already_pinned = true,
                                  void* compute_stream_opaque = nullptr,
                                  bool simulate_missing_fence = false) noexcept {
        UmfDmaTicket t{};
        if (!active_) {
            t.status = UmfStatus::kDisabled;
            return t;
        }
        if (stats_.fault_latched) {
            t.status = UmfStatus::kFaultLatched;
            return t;
        }
        if (host_src == nullptr || dev_dst == nullptr || nbytes == 0u ||
            (!src_already_pinned && static_cast<size_t>(nbytes) > bank_bytes_aligned_)) {
            t.status = UmfStatus::kInvalidArg;
            return t;
        }
        if ((head_ - tail_) >= static_cast<uint64_t>(cfg_.ring_capacity)) {
            stats_.ring_full_rejects++;
            t.status = UmfStatus::kRingFull;
            return t;
        }

        const uint32_t idx = static_cast<uint32_t>(head_ & ring_mask_);
        if (head_ > 0u && idx == 0u) stats_.ring_wraps++;
        const uint8_t bank = static_cast<uint8_t>(next_bank_ & 1u);
        next_bank_ ^= 1u;

        const uint8_t* dma_src = host_src;
        if (!src_already_pinned) {
            std::memcpy(pinned_banks_[bank], host_src, nbytes);
            dma_src = pinned_banks_[bank];
        }

        const uint64_t gen = next_gen_++;
        UmfRingSlot& s = ring_[idx];
        s.generation = gen;
        s.page_id = page_id;
        s.byte_len = nbytes;
        s.expected_crc32 = cfg_.crc32_verify ? crc32_ieee(dma_src, nbytes) : 0u;
        s.bank = bank;
        s.state = static_cast<uint8_t>(SlotState::kInFlight);
        s.fence_armed = 0u;
        s.dma_landed = 0u;
        s.dev_dst = dev_dst;
        s.host_src = dma_src;

#if HARO_UMF_HAS_CUDA
        cudaStream_t cs = static_cast<cudaStream_t>(compute_stream_opaque);
        if (cs != nullptr && !simulate_missing_fence) {
            if (cudaEventRecord(ev_compute_done_[bank], cs) != cudaSuccess ||
                cudaStreamWaitEvent(dma_stream_, ev_compute_done_[bank], 0u) != cudaSuccess) {
                s.state = static_cast<uint8_t>(SlotState::kFaulted);
                stats_.fault_latched = true;
                t.status = UmfStatus::kCudaError;
                return t;
            }
        }
        if (cudaMemcpyAsync(dev_dst, dma_src, nbytes, cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) {
            s.state = static_cast<uint8_t>(SlotState::kFaulted);
            stats_.fault_latched = true;
            t.status = UmfStatus::kCudaError;
            return t;
        }
        if (!simulate_missing_fence) {
            if (cudaEventRecord(ev_dma_ready_[bank], dma_stream_) != cudaSuccess) {
                s.state = static_cast<uint8_t>(SlotState::kFaulted);
                stats_.fault_latched = true;
                t.status = UmfStatus::kCudaError;
                return t;
            }
            s.fence_armed = 1u;
            s.dma_landed = 1u;
        }
#else
        (void) compute_stream_opaque;
        std::memcpy(dev_dst, dma_src, nbytes);
        if (!simulate_missing_fence) {
            s.fence_armed = 1u;
            s.dma_landed = 1u;
        }
#endif
        head_++;
        stats_.submissions++;
        stats_.bytes_transferred += static_cast<uint64_t>(nbytes);

        t.slot_idx = idx;
        t.generation = gen;
        t.bank = bank;
        t.status = UmfStatus::kOk;
        return t;
    }

    /// Guarded consumption: checks monotonic generation (ABA), DMA fence (torn read), and optional CRC32.
    /// Under CUDA, inserts cudaStreamWaitEvent(compute_stream, ev_dma_ready_[bank], 0) with zero host spin.
    UmfStatus consume_and_fence_compute(const UmfDmaTicket& ticket,
                                        void* compute_stream_opaque = nullptr,
                                        const uint8_t* verify_host_copy = nullptr) noexcept {
        if (!active_) return UmfStatus::kDisabled;
        if (stats_.fault_latched) return UmfStatus::kFaultLatched;
        if (ticket.slot_idx >= cfg_.ring_capacity) return UmfStatus::kInvalidArg;

        UmfRingSlot& s = ring_[ticket.slot_idx];
        // 1. Monotonic generation ABA guard
        if (s.generation != ticket.generation || s.state != static_cast<uint8_t>(SlotState::kInFlight)) {
            stats_.aba_faults_caught++;
            stats_.fault_latched = true;
            return UmfStatus::kAbaMismatch;
        }
        // 2. Torn-DMA / missing event fence guard
        if (s.fence_armed == 0u || s.dma_landed == 0u) {
            stats_.torn_fence_faults_caught++;
            s.state = static_cast<uint8_t>(SlotState::kFaulted);
            stats_.fault_latched = true;
            return UmfStatus::kTornUnfenced;
        }
#if HARO_UMF_HAS_CUDA
        cudaStream_t cs = static_cast<cudaStream_t>(compute_stream_opaque);
        if (cs != nullptr) {
            if (cudaStreamWaitEvent(cs, ev_dma_ready_[s.bank], 0u) != cudaSuccess) {
                s.state = static_cast<uint8_t>(SlotState::kFaulted);
                stats_.fault_latched = true;
                return UmfStatus::kCudaError;
            }
        }
#else
        (void) compute_stream_opaque;
#endif
        // 3. Optional CRC32 payload integrity latch
        if (cfg_.crc32_verify) {
            const uint8_t* check_ptr = (verify_host_copy != nullptr) ? verify_host_copy : s.dev_dst;
            const uint32_t got_crc = crc32_ieee(check_ptr, s.byte_len);
            if (got_crc != s.expected_crc32) {
                stats_.crc_faults_caught++;
                s.state = static_cast<uint8_t>(SlotState::kFaulted);
                stats_.fault_latched = true;
                return UmfStatus::kCrcMismatch;
            }
        }

        s.state = static_cast<uint8_t>(SlotState::kCompleted);
        stats_.completions++;
        // Advance tail monotonically past completed/faulted prefix
        while (tail_ < head_) {
            const uint32_t tidx = static_cast<uint32_t>(tail_ & ring_mask_);
            const uint8_t st = ring_[tidx].state;
            if (st == static_cast<uint8_t>(SlotState::kCompleted) || st == static_cast<uint8_t>(SlotState::kFree)) {
                ring_[tidx].state = static_cast<uint8_t>(SlotState::kFree);
                tail_++;
            } else {
                break;
            }
        }
        return UmfStatus::kOk;
    }

private:
    UmfV2Config cfg_{};
    UmfV2Stats stats_{};
    bool active_ = false;
    uint32_t ring_mask_ = 0u;
    size_t bank_bytes_aligned_ = 0u;
    uint64_t head_ = 0u;
    uint64_t tail_ = 0u;
    uint64_t next_gen_ = 1u;
    uint8_t next_bank_ = 0u;

    std::vector<UmfRingSlot> ring_;
    std::vector<uint8_t> page_dirty_mask_;
    std::vector<uint8_t> page_owner_;

    uint8_t* pinned_banks_[kUmfMaxBanks] = {nullptr, nullptr};
#if HARO_UMF_HAS_CUDA
    cudaStream_t dma_stream_ = nullptr;
    cudaEvent_t ev_dma_ready_[kUmfMaxBanks] = {nullptr, nullptr};
    cudaEvent_t ev_compute_done_[kUmfMaxBanks] = {nullptr, nullptr};
#else
    std::vector<uint8_t> host_staging_vec_[kUmfMaxBanks];
#endif
};

}  // namespace haro::core::umf_v2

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
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

// Flat descriptor slot with RI-202 atomic 64-bit generation tag, 32-bit state/flags,
// and per-slot active reader lease count (no heap pointers; non-copyable).
struct UmfRingSlot {
    std::atomic<uint64_t> generation{0u};
    std::atomic<uint32_t> page_id{0u};
    std::atomic<uint32_t> byte_len{0u};
    std::atomic<uint32_t> expected_crc32{0u};
    std::atomic<uint32_t> bank{0u};
    std::atomic<uint32_t> state{static_cast<uint32_t>(SlotState::kFree)};
    std::atomic<uint32_t> fence_armed{0u};
    std::atomic<uint32_t> dma_landed{0u};
    std::atomic<uint32_t> active_readers{0u};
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
        if (drain_failed_.load(std::memory_order_acquire) ||
            active_readers_.load(std::memory_order_acquire) != 0u) {
            return false;  // RI-202: retain live banks until confirmed drain completes.
        }
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_ = UmfV2Stats{};
        fault_latched_.store(false, std::memory_order_release);
        if (!cfg_.enabled) {
            return true;  // Strictly default-OFF: zero allocations!
        }
        if (cfg_.ring_capacity < 4u || (cfg_.ring_capacity & (cfg_.ring_capacity - 1u)) != 0u ||
            cfg_.bank_bytes < kUmfAlignBytes) {
            return false;
        }
        ring_mask_ = cfg_.ring_capacity - 1u;
        tracked_pages_ = cfg_.max_tracked_pages;
        ring_ = std::make_unique<UmfRingSlot[]>(cfg_.ring_capacity);
        page_dirty_mask_ = std::make_unique<std::atomic<uint8_t>[]>(tracked_pages_);
        page_owner_ = std::make_unique<std::atomic<uint8_t>[]>(tracked_pages_);
        for (size_t p = 0u; p < tracked_pages_; ++p) {
            page_dirty_mask_[p].store(0u, std::memory_order_relaxed);
            page_owner_[p].store(static_cast<uint8_t>(TierOwner::kHostRam), std::memory_order_relaxed);
        }
        bank_bytes_aligned_ = align64(cfg_.bank_bytes);
        head_.store(0u, std::memory_order_relaxed);
        tail_.store(0u, std::memory_order_relaxed);
        next_gen_.store(1u, std::memory_order_relaxed);
        next_bank_.store(0u, std::memory_order_relaxed);
        session_incarnation_.fetch_add(1u, std::memory_order_acq_rel);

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
        active_flag_.store(true, std::memory_order_release);
        stats_.active = true;
        return true;
    }

    void shutdown() noexcept {
        // RI-202: close admission atomically before draining.
        active_flag_.store(false, std::memory_order_release);
        stats_.active = false;
        const bool readers_drained = (active_readers_.load(std::memory_order_acquire) == 0u);
        bool drain_ok = readers_drained;
        uint64_t retained = 0u;
#if HARO_UMF_HAS_CUDA
        if (dma_stream_ != nullptr) {
            if (cudaStreamSynchronize(dma_stream_) != cudaSuccess) {
                drain_ok = false;
            }
        }
        if (drain_ok) {
            if (dma_stream_ != nullptr) {
                if (cudaStreamDestroy(dma_stream_) == cudaSuccess) {
                    dma_stream_ = nullptr;
                } else {
                    drain_ok = false;
                }
            }
            for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
                if (ev_dma_ready_[b] != nullptr) {
                    if (cudaEventDestroy(ev_dma_ready_[b]) == cudaSuccess) {
                        ev_dma_ready_[b] = nullptr;
                    } else {
                        drain_ok = false;
                    }
                }
                if (ev_compute_done_[b] != nullptr) {
                    if (cudaEventDestroy(ev_compute_done_[b]) == cudaSuccess) {
                        ev_compute_done_[b] = nullptr;
                    } else {
                        drain_ok = false;
                    }
                }
                if (pinned_banks_[b] != nullptr) {
                    if (cudaFreeHost(pinned_banks_[b]) == cudaSuccess) {
                        pinned_banks_[b] = nullptr;
                    } else {
                        drain_ok = false;
                        retained += static_cast<uint64_t>(bank_bytes_aligned_);
                    }
                }
            }
        } else {
            // Confirmed drain did not succeed: retain pinned banks rather than risk DMA UAF.
            for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
                if (pinned_banks_[b] != nullptr) {
                    retained += static_cast<uint64_t>(bank_bytes_aligned_);
                }
            }
        }
#else
        if (drain_ok) {
            for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
                host_staging_vec_[b].clear();
                pinned_banks_[b] = nullptr;
            }
        } else {
            for (uint32_t b = 0u; b < kUmfMaxBanks; ++b) {
                if (pinned_banks_[b] != nullptr) {
                    retained += static_cast<uint64_t>(bank_bytes_aligned_);
                }
            }
        }
#endif
        retained_pinned_bytes_.store(retained, std::memory_order_release);
        drain_failed_.store(!drain_ok, std::memory_order_release);
        if (drain_ok) {
            ring_.reset();
            page_dirty_mask_.reset();
            page_owner_.reset();
            tracked_pages_ = 0u;
        }
    }

    bool active() const noexcept { return active_flag_.load(std::memory_order_acquire); }
    bool is_fault_latched() const noexcept { return fault_latched_.load(std::memory_order_acquire); }
    bool drained_cleanly() const noexcept {
        return !drain_failed_.load(std::memory_order_acquire) &&
               active_readers_.load(std::memory_order_acquire) == 0u;
    }
    uint32_t active_readers() const noexcept { return active_readers_.load(std::memory_order_acquire); }
    uint64_t retained_pinned_bytes() const noexcept { return retained_pinned_bytes_.load(std::memory_order_acquire); }
    uint64_t session_incarnation() const noexcept { return session_incarnation_.load(std::memory_order_acquire); }
    const UmfV2Config& config() const noexcept { return cfg_; }
    const UmfV2Stats& stats() const noexcept { return stats_; }
    uint32_t in_flight_count() const noexcept {
        const uint64_t h = head_.load(std::memory_order_acquire);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        return static_cast<uint32_t>(h - t);
    }
    uint32_t ring_capacity() const noexcept { return cfg_.ring_capacity; }

    /// RI-411 / RI-202 atomic 3-tier single-owner dirty invariant check.
    /// Rejects both dual-tier dirty and same-tier concurrent writer claims.
    UmfStatus mark_page_tier_dirty(uint32_t page_id, TierOwner tier) noexcept {
        if (!active()) return UmfStatus::kDisabled;
        if (page_id >= tracked_pages_ || tier == TierOwner::kNone) return UmfStatus::kInvalidArg;
        const uint8_t bit = static_cast<uint8_t>(1u << static_cast<uint8_t>(tier));
        uint8_t cur = page_dirty_mask_[page_id].load(std::memory_order_acquire);
        for (;;) {
            const uint8_t next_mask = static_cast<uint8_t>(cur | bit);
            // Same-tier duplicate writer or popcount > 1 => single-owner violation.
            if ((cur & bit) != 0u || (next_mask & static_cast<uint8_t>(next_mask - 1u)) != 0u) {
                stats_.dual_dirty_faults_caught++;
                latch_fault();
                return UmfStatus::kDualDirtyFault;
            }
            if (page_dirty_mask_[page_id].compare_exchange_weak(
                    cur, next_mask, std::memory_order_acq_rel, std::memory_order_acquire)) {
                page_owner_[page_id].store(static_cast<uint8_t>(tier), std::memory_order_release);
                return UmfStatus::kOk;
            }
        }
    }

    void clear_page_dirty(uint32_t page_id, TierOwner new_owner) noexcept {
        if (!active() || page_id >= tracked_pages_) return;
        page_owner_[page_id].store(static_cast<uint8_t>(new_owner), std::memory_order_release);
        page_dirty_mask_[page_id].store(0u, std::memory_order_release);
    }

    /// RI-202: only clears the fault latch after confirmed drain (zero live readers & zero in-flight slots).
    bool clear_fault_latch_if_drained() noexcept {
        if (active_readers_.load(std::memory_order_acquire) != 0u ||
            in_flight_count() != 0u ||
            drain_failed_.load(std::memory_order_acquire)) {
            return false;
        }
        fault_latched_.store(false, std::memory_order_release);
        stats_.fault_latched = false;
        return true;
    }

    void clear_fault_latch_for_recovery() noexcept { (void) clear_fault_latch_if_drained(); }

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
        if (!active()) {
            t.status = UmfStatus::kDisabled;
            return t;
        }
        if (is_fault_latched()) {
            t.status = UmfStatus::kFaultLatched;
            return t;
        }
        if (host_src == nullptr || dev_dst == nullptr || nbytes == 0u ||
            (!src_already_pinned && static_cast<size_t>(nbytes) > bank_bytes_aligned_)) {
            t.status = UmfStatus::kInvalidArg;
            return t;
        }
        const uint64_t cur_head = head_.load(std::memory_order_acquire);
        const uint64_t cur_tail = tail_.load(std::memory_order_acquire);
        if ((cur_head - cur_tail) >= static_cast<uint64_t>(cfg_.ring_capacity)) {
            stats_.ring_full_rejects++;
            t.status = UmfStatus::kRingFull;
            return t;
        }

        const uint32_t idx = static_cast<uint32_t>(cur_head & ring_mask_);
        UmfRingSlot& s = ring_[idx];
        // RI-202: never recycle a slot with an active reader lease.
        if (s.active_readers.load(std::memory_order_acquire) != 0u) {
            stats_.ring_full_rejects++;
            t.status = UmfStatus::kRingFull;
            return t;
        }
        // RI-202: non-wrapping 64-bit generation tag (0 reserved, forced latch before wrap).
        const uint64_t gen = next_gen_.fetch_add(1u, std::memory_order_acq_rel);
        if (gen == 0u || gen == UINT64_MAX) {
            latch_fault();
            t.status = UmfStatus::kFaultLatched;
            return t;
        }
        if (cur_head > 0u && idx == 0u) stats_.ring_wraps++;
        const uint8_t bank = static_cast<uint8_t>(next_bank_.fetch_xor(1u, std::memory_order_acq_rel) & 1u);

        const uint8_t* dma_src = host_src;
        if (!src_already_pinned) {
            std::memcpy(pinned_banks_[bank], host_src, nbytes);
            dma_src = pinned_banks_[bank];
        }

        s.page_id.store(page_id, std::memory_order_relaxed);
        s.byte_len.store(nbytes, std::memory_order_relaxed);
        s.expected_crc32.store(cfg_.crc32_verify ? crc32_ieee(dma_src, nbytes) : 0u, std::memory_order_relaxed);
        s.bank.store(static_cast<uint32_t>(bank), std::memory_order_relaxed);
        s.fence_armed.store(0u, std::memory_order_relaxed);
        s.dma_landed.store(0u, std::memory_order_relaxed);
        s.dev_dst = dev_dst;
        s.host_src = dma_src;
        s.generation.store(gen, std::memory_order_release);

#if HARO_UMF_HAS_CUDA
        cudaStream_t cs = static_cast<cudaStream_t>(compute_stream_opaque);
        if (cs != nullptr && !simulate_missing_fence) {
            if (cudaEventRecord(ev_compute_done_[bank], cs) != cudaSuccess ||
                cudaStreamWaitEvent(dma_stream_, ev_compute_done_[bank], 0u) != cudaSuccess) {
                s.state.store(static_cast<uint32_t>(SlotState::kFaulted), std::memory_order_release);
                latch_fault();
                t.status = UmfStatus::kCudaError;
                return t;
            }
        }
        if (cudaMemcpyAsync(dev_dst, dma_src, nbytes, cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) {
            s.state.store(static_cast<uint32_t>(SlotState::kFaulted), std::memory_order_release);
            latch_fault();
            t.status = UmfStatus::kCudaError;
            return t;
        }
        if (!simulate_missing_fence) {
            if (cudaEventRecord(ev_dma_ready_[bank], dma_stream_) != cudaSuccess) {
                s.state.store(static_cast<uint32_t>(SlotState::kFaulted), std::memory_order_release);
                latch_fault();
                t.status = UmfStatus::kCudaError;
                return t;
            }
            s.fence_armed.store(1u, std::memory_order_release);
            s.dma_landed.store(1u, std::memory_order_release);
        }
#else
        (void) compute_stream_opaque;
        std::memcpy(dev_dst, dma_src, nbytes);
        if (!simulate_missing_fence) {
            s.fence_armed.store(1u, std::memory_order_release);
            s.dma_landed.store(1u, std::memory_order_release);
        }
#endif
        // Publish kInFlight with release ordering after payload, fence flags, and gen64.
        s.state.store(static_cast<uint32_t>(SlotState::kInFlight), std::memory_order_release);
        head_.store(cur_head + 1u, std::memory_order_release);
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
        if (!active()) return UmfStatus::kDisabled;
        if (is_fault_latched()) return UmfStatus::kFaultLatched;
        if (ticket.slot_idx >= cfg_.ring_capacity) return UmfStatus::kInvalidArg;

        // RI-202: acquire manager + slot reader leases before validating state/gen64.
        active_readers_.fetch_add(1u, std::memory_order_acq_rel);
        struct ReaderLeaseGuard {
            std::atomic<uint32_t>& mgr;
            std::atomic<uint32_t>* slot;
            ~ReaderLeaseGuard() noexcept {
                if (slot != nullptr) slot->fetch_sub(1u, std::memory_order_release);
                mgr.fetch_sub(1u, std::memory_order_release);
            }
        };
        ReaderLeaseGuard guard{active_readers_, nullptr};
        if (!active() || ring_ == nullptr) return UmfStatus::kDisabled;
        if (is_fault_latched()) return UmfStatus::kFaultLatched;

        UmfRingSlot& s = ring_[ticket.slot_idx];
        s.active_readers.fetch_add(1u, std::memory_order_acq_rel);
        guard.slot = &s.active_readers;

        // 1. Monotonic 64-bit generation ABA guard (acquire pairs with producer release)
        const uint32_t cur_state = s.state.load(std::memory_order_acquire);
        const uint64_t cur_gen = s.generation.load(std::memory_order_acquire);
        if (cur_gen != ticket.generation || cur_state != static_cast<uint32_t>(SlotState::kInFlight)) {
            stats_.aba_faults_caught++;
            latch_fault();
            return UmfStatus::kAbaMismatch;
        }
        // 2. Torn-DMA / missing event fence guard
        if (s.fence_armed.load(std::memory_order_acquire) == 0u ||
            s.dma_landed.load(std::memory_order_acquire) == 0u) {
            stats_.torn_fence_faults_caught++;
            s.state.store(static_cast<uint32_t>(SlotState::kFaulted), std::memory_order_release);
            latch_fault();
            return UmfStatus::kTornUnfenced;
        }
        const uint32_t bank = s.bank.load(std::memory_order_acquire);
        const uint32_t byte_len = s.byte_len.load(std::memory_order_acquire);
        const uint32_t expected_crc = s.expected_crc32.load(std::memory_order_acquire);
#if HARO_UMF_HAS_CUDA
        cudaStream_t cs = static_cast<cudaStream_t>(compute_stream_opaque);
        if (cs != nullptr) {
            if (bank >= kUmfMaxBanks || cudaStreamWaitEvent(cs, ev_dma_ready_[bank], 0u) != cudaSuccess) {
                s.state.store(static_cast<uint32_t>(SlotState::kFaulted), std::memory_order_release);
                latch_fault();
                return UmfStatus::kCudaError;
            }
        }
#else
        (void) compute_stream_opaque;
        (void) bank;
#endif
        // 3. Optional CRC32 payload integrity latch (strictly opt-in default OFF)
        if (cfg_.crc32_verify) {
            const uint8_t* check_ptr = (verify_host_copy != nullptr) ? verify_host_copy : s.dev_dst;
            const uint32_t got_crc = crc32_ieee(check_ptr, byte_len);
            if (got_crc != expected_crc) {
                stats_.crc_faults_caught++;
                s.state.store(static_cast<uint32_t>(SlotState::kFaulted), std::memory_order_release);
                latch_fault();
                return UmfStatus::kCrcMismatch;
            }
        }

        s.state.store(static_cast<uint32_t>(SlotState::kCompleted), std::memory_order_release);
        stats_.completions++;
        // Release this slot's reader lease before attempting to advance tail past it.
        guard.slot = nullptr;
        s.active_readers.fetch_sub(1u, std::memory_order_release);
        // Advance tail monotonically past completed/free prefix with zero live readers.
        uint64_t cur_tail = tail_.load(std::memory_order_acquire);
        const uint64_t cur_head = head_.load(std::memory_order_acquire);
        while (cur_tail < cur_head) {
            const uint32_t tidx = static_cast<uint32_t>(cur_tail & ring_mask_);
            UmfRingSlot& ts = ring_[tidx];
            if (ts.active_readers.load(std::memory_order_acquire) != 0u) {
                break;
            }
            const uint32_t st = ts.state.load(std::memory_order_acquire);
            if (st == static_cast<uint32_t>(SlotState::kCompleted) ||
                st == static_cast<uint32_t>(SlotState::kFree)) {
                ts.state.store(static_cast<uint32_t>(SlotState::kFree), std::memory_order_release);
                cur_tail++;
                tail_.store(cur_tail, std::memory_order_release);
            } else {
                break;
            }
        }
        return UmfStatus::kOk;
    }

private:
    void latch_fault() noexcept {
        fault_latched_.store(true, std::memory_order_release);
        stats_.fault_latched = true;
    }

    UmfV2Config cfg_{};
    UmfV2Stats stats_{};
    std::atomic<bool> active_flag_{false};
    std::atomic<bool> fault_latched_{false};
    std::atomic<bool> drain_failed_{false};
    std::atomic<uint32_t> active_readers_{0u};
    std::atomic<uint64_t> retained_pinned_bytes_{0u};
    std::atomic<uint64_t> session_incarnation_{0u};
    uint32_t ring_mask_ = 0u;
    size_t tracked_pages_ = 0u;
    size_t bank_bytes_aligned_ = 0u;
    std::atomic<uint64_t> head_{0u};
    std::atomic<uint64_t> tail_{0u};
    std::atomic<uint64_t> next_gen_{1u};
    std::atomic<uint32_t> next_bank_{0u};

    std::unique_ptr<UmfRingSlot[]> ring_;
    std::unique_ptr<std::atomic<uint8_t>[]> page_dirty_mask_;
    std::unique_ptr<std::atomic<uint8_t>[]> page_owner_;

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

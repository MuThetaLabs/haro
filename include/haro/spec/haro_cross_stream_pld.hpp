// haro_cross_stream_pld.hpp - Haro Lock-Free CPU Cross-Stream Shared Suffix Pool
//
// Zero GPU VRAM (0 B), fixed <= 4 MiB CPU RAM (~2.25 MiB):
//   - 262,144-token circular ring (1.0 MiB) + per-token stream tag (0.25 MiB)
//   - 262,144-entry 4-gram hash index (1.0 MiB)
//   - Exact 4-token verification (zero hash-collision false positives)
//   - 6-step per-slot cooldown on low acceptance (< 2 accepted)
//   - Flag-gated OFF by default: HARO_CROSS_STREAM_PLD=1 enables
//   - 100% lossless greedy verification by target model (bit-exact parity)
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace haro::spec {

class CrossStreamPldPool {
public:
    static constexpr uint32_t kRingCap = 262144u;        // 1.0 MiB int32 ring
    static constexpr uint32_t kRingMask = kRingCap - 1u;
    static constexpr uint32_t kTableCap = 262144u;       // 1.0 MiB uint32 index
    static constexpr uint32_t kTableMask = kTableCap - 1u;
    static constexpr int kMaxSlots = 64;
    static constexpr int kCooldownSteps = 6;
    static constexpr int kMinAcceptKeep = 2;

    struct Stats {
        int64_t ingests = 0;
        int64_t probes = 0;
        int64_t hits_total = 0;
        int64_t hits_cross_stream = 0;
        int64_t hits_self = 0;
        int64_t cooldown_skips = 0;
        int64_t tokens_offered = 0;
        int64_t tokens_accepted = 0;
    };

    static bool enabled_env() noexcept {
        static const bool on = [] {
            const char* e = std::getenv("HARO_CROSS_STREAM_PLD");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        return on;
    }

    static constexpr size_t cpu_ram_bytes() noexcept {
        return kRingCap * sizeof(int32_t) + kRingCap * sizeof(uint8_t) + kTableCap * sizeof(uint32_t);
    }

    void ensure_init() {
        if (!ring_.empty()) return;
        ring_.assign(kRingCap, -1);
        ring_stream_.assign(kRingCap, 0xFFu);
        table_.assign(kTableCap, 0u);
        write_pos_.store(0u, std::memory_order_relaxed);
        std::memset(cooldown_, 0, sizeof(cooldown_));
    }

    void reset() {
        if (ring_.empty()) return;
        std::fill(ring_.begin(), ring_.end(), -1);
        std::fill(ring_stream_.begin(), ring_stream_.end(), (uint8_t) 0xFFu);
        std::fill(table_.begin(), table_.end(), 0u);
        write_pos_.store(0u, std::memory_order_relaxed);
        std::memset(cooldown_, 0, sizeof(cooldown_));
        stats_ = Stats{};
    }

    void reset_slot_cooldown(int slot_id) noexcept {
        if (slot_id >= 0 && slot_id < kMaxSlots) cooldown_[slot_id] = 0;
    }

    /// Ingest a contiguous slice of committed tokens from `stream_id` (prompt or accepted decode tokens).
    /// Also records the boundary 4-grams spanning from `prev3` (the 3 tokens immediately preceding `toks[0]`).
    void ingest(const int32_t* toks, int64_t n, uint32_t stream_id, const int32_t* prev3 = nullptr, int n_prev = 0) {
        if (!toks || n <= 0) return;
        ensure_init();
        const uint8_t stag = (uint8_t) (stream_id & 0xFEu);   // 0xFF reserved for empty
        // Avoid writing huge repeated prompt slices more than kRingCap/2 at once.
        const int64_t start_i = (n > (int64_t) (kRingCap / 2u)) ? (n - (int64_t) (kRingCap / 2u)) : 0;
        uint32_t wp = write_pos_.load(std::memory_order_relaxed);
        // Reserve 1 sentinel boundary token (-2) between disconnected ingests so cross-document 4-grams never form.
        if (n_prev <= 0 || !prev3) {
            ring_[wp & kRingMask] = -2;
            ring_stream_[wp & kRingMask] = 0xFFu;
            ++wp;
        } else {
            // Re-seed the last up to 3 tokens of the same stream before appending the new slice if disconnected.
            const int np = n_prev > 3 ? 3 : n_prev;
            bool contiguous = (wp >= (uint32_t) np);
            if (contiguous) {
                for (int k = 0; k < np; ++k) {
                    const uint32_t idx = (wp - (uint32_t) (np - k)) & kRingMask;
                    if (ring_[idx] != prev3[n_prev - np + k] || ring_stream_[idx] != stag) {
                        contiguous = false;
                        break;
                    }
                }
            }
            if (!contiguous) {
                ring_[wp & kRingMask] = -2;
                ring_stream_[wp & kRingMask] = 0xFFu;
                ++wp;
                for (int k = 0; k < np; ++k) {
                    ring_[wp & kRingMask] = prev3[n_prev - np + k];
                    ring_stream_[wp & kRingMask] = stag;
                    ++wp;
                }
            }
        }
        for (int64_t i = start_i; i < n; ++i) {
            const uint32_t pos = wp;
            ring_[pos & kRingMask] = toks[i];
            ring_stream_[pos & kRingMask] = stag;
            ++wp;
            if (pos >= 3u) {
                const int32_t t0 = ring_[(pos - 3u) & kRingMask];
                const int32_t t1 = ring_[(pos - 2u) & kRingMask];
                const int32_t t2 = ring_[(pos - 1u) & kRingMask];
                const int32_t t3 = toks[i];
                if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0) {
                    const uint32_t h = hash4(t0, t1, t2, t3);
                    // Store 1-based monotonic position (pos + 1) pointing to the last token of the 4-gram.
                    table_[h & kTableMask] = pos + 1u;
                }
            }
        }
        write_pos_.store(wp, std::memory_order_release);
        stats_.ingests += (n - start_i);
    }

    /// Probe exact 4-gram `tail4[0..3]` (ending with current anchor token `tail4[3]`) for up to `max_drafts`
    /// lossless continuation tokens. Returns count in [0..max_drafts].
    int propose(const int32_t tail4[4], int max_drafts, int slot_id, uint32_t stream_id,
                int32_t* out_drafts, bool* out_cross_stream = nullptr) {
        if (out_cross_stream) *out_cross_stream = false;
        if (!tail4 || !out_drafts || max_drafts <= 0 || ring_.empty()) return 0;
        if (slot_id >= 0 && slot_id < kMaxSlots && cooldown_[slot_id] > 0) {
            --cooldown_[slot_id];
            ++stats_.cooldown_skips;
            return 0;
        }
        if (tail4[0] < 0 || tail4[1] < 0 || tail4[2] < 0 || tail4[3] < 0) return 0;
        ++stats_.probes;

        const uint32_t wp = write_pos_.load(std::memory_order_acquire);
        const uint32_t entry = table_[hash4(tail4[0], tail4[1], tail4[2], tail4[3]) & kTableMask];
        if (entry == 0u) return 0;
        const uint32_t end_pos = entry - 1u;
        // Must still be live inside the circular ring and have at least 1 token following it.
        if (end_pos < 3u || end_pos + 1u >= wp || (wp - (end_pos - 3u)) > kRingCap) return 0;

        // Exact 4-token verification (zero hash-collision pollution).
        if (ring_[(end_pos - 3u) & kRingMask] != tail4[0] ||
            ring_[(end_pos - 2u) & kRingMask] != tail4[1] ||
            ring_[(end_pos - 1u) & kRingMask] != tail4[2] ||
            ring_[end_pos & kRingMask] != tail4[3]) {
            return 0;
        }

        const uint32_t avail = wp - (end_pos + 1u);
        const int take = (int) (avail < (uint32_t) max_drafts ? avail : (uint32_t) max_drafts);
        int produced = 0;
        for (int j = 0; j < take; ++j) {
            const int32_t tok = ring_[(end_pos + 1u + (uint32_t) j) & kRingMask];
            if (tok < 0) break;   // stop at sentinel boundary
            out_drafts[produced++] = tok;
        }
        if (produced <= 0) return 0;

        const uint8_t my_tag = (uint8_t) (stream_id & 0xFEu);
        const bool is_cross = (ring_stream_[end_pos & kRingMask] != my_tag);
        if (out_cross_stream) *out_cross_stream = is_cross;
        ++stats_.hits_total;
        if (is_cross) ++stats_.hits_cross_stream;
        else ++stats_.hits_self;
        return produced;
    }

    /// Lock-free O(1) read-only peek: returns true if `tail4` currently has at least `min_need`
    /// lossless continuation tokens in the shared ring and `slot_id` is not in cooldown.
    bool peek_match(const int32_t tail4[4], int min_need, int slot_id) const noexcept {
        if (!tail4 || min_need <= 0 || ring_.empty()) return false;
        if (slot_id >= 0 && slot_id < kMaxSlots && cooldown_[slot_id] > 0) return false;
        if (tail4[0] < 0 || tail4[1] < 0 || tail4[2] < 0 || tail4[3] < 0) return false;
        const uint32_t wp = write_pos_.load(std::memory_order_acquire);
        const uint32_t entry = table_[hash4(tail4[0], tail4[1], tail4[2], tail4[3]) & kTableMask];
        if (entry == 0u) return false;
        const uint32_t end_pos = entry - 1u;
        if (end_pos < 3u || end_pos + 1u >= wp || (wp - (end_pos - 3u)) > kRingCap) return false;
        if (ring_[(end_pos - 3u) & kRingMask] != tail4[0] ||
            ring_[(end_pos - 2u) & kRingMask] != tail4[1] ||
            ring_[(end_pos - 1u) & kRingMask] != tail4[2] ||
            ring_[end_pos & kRingMask] != tail4[3]) {
            return false;
        }
        const uint32_t avail = wp - (end_pos + 1u);
        if ((int) avail < min_need) return false;
        for (int j = 0; j < min_need; ++j) {
            if (ring_[(end_pos + 1u + (uint32_t) j) & kRingMask] < 0) return false;
        }
        return true;
    }

    void note_result(int slot_id, int offered, int accepted) noexcept {
        if (offered <= 0) return;
        stats_.tokens_offered += offered;
        stats_.tokens_accepted += accepted;
        const int need_keep = offered < kMinAcceptKeep ? offered : kMinAcceptKeep;
        if (slot_id >= 0 && slot_id < kMaxSlots && accepted < need_keep) {
            cooldown_[slot_id] = kCooldownSteps;
        }
    }

    const Stats& stats() const noexcept { return stats_; }

private:
    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = (uint64_t) (uint32_t) a * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t) (uint32_t) b * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t) (uint32_t) c * 0x94D049BB133111EBULL;
        h ^= (uint64_t) (uint32_t) d * 0xD6E8FEB86659FD93ULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        return (uint32_t) h;
    }

    std::vector<int32_t> ring_;
    std::vector<uint8_t> ring_stream_;
    std::vector<uint32_t> table_;
    std::atomic<uint32_t> write_pos_{0u};
    int cooldown_[kMaxSlots] = {};
    Stats stats_{};
};

}  // namespace haro::spec

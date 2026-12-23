#pragma once
// haro_waveguide_4hop.hpp - RI-445 40-Layer Hot-Path Waveguide 4-Hop MoE Corridor Prefetch
// Header-only C++17 drop-in pack. Strictly DEFAULT-OFF:
//   - HARO_WAVEGUIDE_HOPS=0 / --haro-waveguide-hops 0 / --haro-waveguide-table ""
//   - Allocates 0 B when disabled or unloaded.
//
// Binary format HWGV v1 (64-byte header + flat uint16_t table):
//   table[layer][hop - 1][active_expert][rank] = predicted cold expert id (uint16_t)
//   Default geometry (40, 4, 256, 8) = 40 * 4 * 256 * 8 * 2 B = 655,360 B (640 KiB exact,
//   100% L2-resident on RTX 4090 / RTX 3090 / L4 / H100!).

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace haro {
namespace waveguide {

static constexpr uint32_t HWGV_VERSION = 1u;
static constexpr uint32_t HWGV_MAX_LAYERS = 40u;
static constexpr uint32_t HWGV_MAX_HOPS = 4u;
static constexpr uint32_t HWGV_MAX_EXPERTS = 256u;
static constexpr uint32_t HWGV_DEFAULT_TOP_K = 8u;
static constexpr uint16_t HWGV_INVALID_EXPERT = 0xFFFFu;

#pragma pack(push, 1)
struct HwgvHeader {
    char magic[4];            // "HWGV"
    uint32_t version;         // 1
    uint32_t num_layers;      // 40
    uint32_t max_hops;        // 4
    uint32_t num_experts;     // 256
    uint32_t top_k;           // 8
    uint32_t reserved[10];    // 0
};
#pragma pack(pop)

static_assert(sizeof(HwgvHeader) == 64, "HWGV v1 header must be exactly 64 bytes");

struct WaveguideStats {
    uint64_t prefetches_issued = 0;
    uint64_t prefetches_hit = 0;
    uint64_t prefetches_wasted = 0;
    uint64_t skipped_hotpin = 0;
    uint64_t skipped_dedup = 0;
    double hit_rate_pct = 0.0;
};

class Waveguide4HopPrefetcher {
public:
    Waveguide4HopPrefetcher() = default;

    // Default-OFF: 0 bytes allocated until load_hwgv_v1() succeeds with active_hops > 0.
    bool is_enabled() const noexcept {
        return active_hops_ > 0 && !table_.empty();
    }

    int active_hops() const noexcept { return active_hops_; }
    size_t table_bytes() const noexcept { return table_.size() * sizeof(uint16_t); }

    void reset_stats() noexcept {
        issued_.store(0, std::memory_order_relaxed);
        hits_.store(0, std::memory_order_relaxed);
        wasted_.store(0, std::memory_order_relaxed);
        skipped_hotpin_.store(0, std::memory_order_relaxed);
        skipped_dedup_.store(0, std::memory_order_relaxed);
        std::memset(pending_bits_, 0, sizeof(pending_bits_));
    }

    // Load and validate HWGV v1 binary. If path is empty or hops <= 0, stays disabled (0 B).
    bool load_hwgv_v1(const std::string& path, int requested_hops, std::string* err_out = nullptr) {
        active_hops_ = 0;
        table_.clear();
        table_.shrink_to_fit();
        reset_stats();
        if (path.empty() || requested_hops <= 0) {
            return true;  // Clean default-OFF
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            if (err_out) *err_out = "HWGV open failed: " + path;
            return false;
        }
        const std::streamsize fsize = ifs.tellg();
        if (fsize < static_cast<std::streamsize>(sizeof(HwgvHeader))) {
            if (err_out) *err_out = "HWGV file truncated";
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        HwgvHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (std::memcmp(hdr.magic, "HWGV", 4) != 0 || hdr.version != HWGV_VERSION) {
            if (err_out) *err_out = "HWGV bad magic/version";
            return false;
        }
        if (hdr.num_layers == 0 || hdr.num_layers > HWGV_MAX_LAYERS ||
            hdr.max_hops == 0 || hdr.max_hops > HWGV_MAX_HOPS ||
            hdr.num_experts == 0 || hdr.num_experts > HWGV_MAX_EXPERTS ||
            hdr.top_k == 0 || hdr.top_k > 32) {
            if (err_out) *err_out = "HWGV geometry out of bounds";
            return false;
        }
        const size_t n_entries = static_cast<size_t>(hdr.num_layers) *
                                 static_cast<size_t>(hdr.max_hops) *
                                 static_cast<size_t>(hdr.num_experts) *
                                 static_cast<size_t>(hdr.top_k);
        const std::streamsize exp_size = static_cast<std::streamsize>(sizeof(HwgvHeader) + n_entries * sizeof(uint16_t));
        if (fsize != exp_size) {
            if (err_out) *err_out = "HWGV payload size mismatch";
            return false;
        }
        table_.resize(n_entries);
        if (!ifs.read(reinterpret_cast<char*>(table_.data()), static_cast<std::streamsize>(n_entries * sizeof(uint16_t)))) {
            table_.clear();
            table_.shrink_to_fit();
            if (err_out) *err_out = "HWGV payload read failed";
            return false;
        }
        num_layers_ = static_cast<int>(hdr.num_layers);
        max_hops_ = static_cast<int>(hdr.max_hops);
        num_experts_ = static_cast<int>(hdr.num_experts);
        top_k_ = static_cast<int>(hdr.top_k);
        active_hops_ = (requested_hops < max_hops_) ? requested_hops : max_hops_;
        return true;
    }

    // Lock-free 4-hop corridor prefetch enqueue.
    // hotpin_bitset: optional 256-bit bitset (4 x uint64_t) for target_layer or nullptr.
    // enqueue_fn(int target_layer, uint16_t expert_id) -> bool (true if queued to UMF ring).
    template <typename HotpinFn, typename RingEnqueueFn>
    void enqueue_corridor_prefetch(
        int layer,
        const uint16_t* active_experts,
        int n_active,
        HotpinFn&& is_hot_pinned,
        RingEnqueueFn&& enqueue_fn) noexcept
    {
        if (!is_enabled() || layer < 0 || layer >= num_layers_ || active_experts == nullptr || n_active <= 0) {
            return;
        }
        for (int hop = 1; hop <= active_hops_; ++hop) {
            const int tgt_layer = layer + hop;
            if (tgt_layer >= num_layers_) break;

            // Stack-allocated 256-bit dedup bitset (zero heap allocation!)
            uint64_t seen[4] = {0ull, 0ull, 0ull, 0ull};
            for (int a = 0; a < n_active; ++a) {
                const int e = static_cast<int>(active_experts[a]);
                if (e < 0 || e >= num_experts_) continue;
                const uint16_t* row = row_ptr_(layer, hop - 1, e);
                for (int r = 0; r < top_k_; ++r) {
                    const uint16_t pred = row[r];
                    if (pred == HWGV_INVALID_EXPERT || static_cast<int>(pred) >= num_experts_) continue;
                    const uint32_t word = static_cast<uint32_t>(pred) >> 6;
                    const uint64_t mask = 1ull << (static_cast<uint32_t>(pred) & 63u);
                    if ((seen[word] & mask) != 0ull) {
                        skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    seen[word] |= mask;
                    if (is_hot_pinned(tgt_layer, pred)) {
                        skipped_hotpin_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    const uint64_t prev = pending_bits_[tgt_layer][word].fetch_or(mask, std::memory_order_relaxed);
                    if ((prev & mask) != 0ull) {
                        skipped_dedup_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (enqueue_fn(tgt_layer, pred)) {
                        issued_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
    }

    // Record actual active experts when tgt_layer executes; accounts hits vs wasted prefetches.
    void record_layer_demand(int layer, const uint16_t* actual_experts, int n_actual) noexcept {
        if (!is_enabled() || layer < 0 || layer >= num_layers_ || actual_experts == nullptr) {
            return;
        }
        uint64_t used[4] = {0ull, 0ull, 0ull, 0ull};
        for (int i = 0; i < n_actual; ++i) {
            const uint16_t e = actual_experts[i];
            if (static_cast<int>(e) >= num_experts_) continue;
            used[e >> 6] |= (1ull << (e & 63u));
        }
        for (int w = 0; w < 4; ++w) {
            const uint64_t pref = pending_bits_[layer][w].exchange(0ull, std::memory_order_relaxed);
            if (pref == 0ull) continue;
            const uint64_t h = pref & used[w];
            const uint64_t m = pref & ~used[w];
            if (h) {
#ifdef _MSC_VER
                hits_.fetch_add(static_cast<uint64_t>(__popcnt64(h)), std::memory_order_relaxed);
#else
                hits_.fetch_add(static_cast<uint64_t>(__builtin_popcountll(h)), std::memory_order_relaxed);
#endif
            }
            if (m) {
#ifdef _MSC_VER
                wasted_.fetch_add(static_cast<uint64_t>(__popcnt64(m)), std::memory_order_relaxed);
#else
                wasted_.fetch_add(static_cast<uint64_t>(__builtin_popcountll(m)), std::memory_order_relaxed);
#endif
            }
        }
    }

    WaveguideStats stats() const noexcept {
        WaveguideStats s;
        s.prefetches_issued = issued_.load(std::memory_order_relaxed);
        s.prefetches_hit = hits_.load(std::memory_order_relaxed);
        s.prefetches_wasted = wasted_.load(std::memory_order_relaxed);
        s.skipped_hotpin = skipped_hotpin_.load(std::memory_order_relaxed);
        s.skipped_dedup = skipped_dedup_.load(std::memory_order_relaxed);
        const uint64_t denom = s.prefetches_hit + s.prefetches_wasted;
        s.hit_rate_pct = denom > 0 ? (100.0 * static_cast<double>(s.prefetches_hit) / static_cast<double>(denom)) : 0.0;
        return s;
    }

    std::string format_stats_kv() const {
        const WaveguideStats s = stats();
        std::ostringstream oss;
        oss << "waveguide_hops=" << active_hops_
            << " prefetches_issued=" << s.prefetches_issued
            << " prefetches_hit=" << s.prefetches_hit
            << " prefetches_wasted=" << s.prefetches_wasted
            << " skipped_hotpin=" << s.skipped_hotpin
            << " skipped_dedup=" << s.skipped_dedup
            << " hit_rate_pct=" << s.hit_rate_pct;
        return oss.str();
    }

private:
    const uint16_t* row_ptr_(int layer, int hop_idx, int expert) const noexcept {
        const size_t idx = (((static_cast<size_t>(layer) * static_cast<size_t>(max_hops_) +
                              static_cast<size_t>(hop_idx)) * static_cast<size_t>(num_experts_) +
                             static_cast<size_t>(expert)) * static_cast<size_t>(top_k_));
        return table_.data() + idx;
    }

    int num_layers_ = 0;
    int max_hops_ = 0;
    int num_experts_ = 0;
    int top_k_ = 0;
    int active_hops_ = 0;
    std::vector<uint16_t> table_;

    // 40 * 4 * 8 B = 1.28 KiB lock-free pending prefetch bitsets
    std::atomic<uint64_t> pending_bits_[HWGV_MAX_LAYERS][4]{};
    std::atomic<uint64_t> issued_{0};
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> wasted_{0};
    std::atomic<uint64_t> skipped_hotpin_{0};
    std::atomic<uint64_t> skipped_dedup_{0};
};

}  // namespace waveguide
}  // namespace haro

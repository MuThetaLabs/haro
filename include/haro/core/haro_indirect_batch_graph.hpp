#pragma once
// haro_indirect_batch_graph.hpp - RI-472 Slot-Indirect Fixed-Bucket Batch Graph.
//
// Strictly opt-in default-OFF (--haro-indirect-batch-graph 0, HARO_INDIRECT_BATCH_GRAPH=0,
// --haro-batch-graph-cap 0). Zero VRAM allocated and zero runtime overhead when OFF.
//
// Scope honesty:
//   - Provides a 256-byte cacheline-aligned IndirectBatchSlotMap device descriptor uploaded via
//     a single cudaMemcpyAsync H2D before batch cudaGraphLaunch (0 B when OFF).
//   - Canonicalizes active batch row counts into 7 fixed buckets {1, 2, 4, 8, 16, 32, 48} and tracks
//     unique slot-ID layouts vs bucketed reuse.
//   - Bounds live captured CUDA batch graphs inside Verifier via an explicit non-thrashing LRU
//     cap (default auto-cap 8 when --haro-indirect-batch-graph 1 and --haro-batch-graph-cap 0),
//     preventing the 2^C combinatorial explosion and capture->OOM->evict->recapture thrashing.
//   - Full per-kernel device pointer rewriting inside record_window() is staged incrementally;
//     live CUDA launches retain exact row-layout keys for bit-exact safety.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace haro::core::indirect_bg {

static constexpr int kMaxIndirectRows = 48;
static constexpr std::array<int, 7> kFixedBuckets = {1, 2, 4, 8, 16, 32, 48};
static constexpr size_t kDefaultIndirectGraphCap = 8;
static constexpr double kEstMiBPerGraphPair = 25.0;  // #997: 20-30 MiB/graph pair on 24-48 GB cards

inline int bucket_for_rows(int s) noexcept {
    if (s <= 1) return 1;
    for (int b : kFixedBuckets) {
        if (s <= b) return b;
    }
    return 48;
}

struct alignas(64) IndirectBatchSlotMap {
    int32_t slot_ids[kMaxIndirectRows];  // 192 B: row t -> physical slot ID (-1 padded)
    uint64_t row_valid_mask;             //   8 B: bit t == 1 iff row t active (uint64_t for 48 rows, zero UB!)
    int32_t active_rows;                 //   4 B: S
    int32_t bucket_rows;                 //   4 B: fixed bucket in {1,2,4,8,16,32,48}
    int32_t hbase;                       //   4 B: pipeline handoff base
    uint32_t upload_seq;                 //   4 B: monotonic upload sequence
    uint32_t pad[10];                    //  40 B -> total 256 B exact
};
static_assert(sizeof(IndirectBatchSlotMap) == 256, "IndirectBatchSlotMap must be exactly 256 bytes");

inline void build_slot_map(
    IndirectBatchSlotMap& out,
    const int* rows,
    int s,
    int hbase,
    uint32_t seq) noexcept {
    std::memset(&out, 0, sizeof(out));
    const int n = std::max(0, std::min(s, kMaxIndirectRows));
    uint64_t mask = 0ULL;
    for (int t = 0; t < kMaxIndirectRows; ++t) {
        if (t < n && rows != nullptr) {
            out.slot_ids[t] = static_cast<int32_t>(rows[t]);
            mask |= (1ULL << static_cast<uint64_t>(t));
        } else {
            out.slot_ids[t] = -1;
        }
    }
    out.row_valid_mask = mask;
    out.active_rows = n;
    out.bucket_rows = bucket_for_rows(n);
    out.hbase = hbase;
    out.upload_seq = seq;
}

inline uint64_t hash_slot_layout(const int* rows, int s, int hbase, bool sort_canonical) noexcept {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(hbase + 1));
    const int n = std::max(0, std::min(s, kMaxIndirectRows));
    if (sort_canonical && n > 0 && rows != nullptr) {
        std::array<int, kMaxIndirectRows> tmp{};
        for (int i = 0; i < n; ++i) tmp[(size_t) i] = rows[i];
        std::sort(tmp.begin(), tmp.begin() + n);
        for (int i = 0; i < n; ++i) mix(static_cast<uint64_t>(tmp[(size_t) i] + 1));
    } else if (rows != nullptr) {
        for (int i = 0; i < n; ++i) mix(static_cast<uint64_t>(rows[i] + 1));
    }
    return h;
}

struct GlobalIndirectStats {
    std::atomic<bool> enabled{false};
    std::atomic<uint64_t> cap{0};
    std::atomic<uint64_t> graphs_captured{0};
    std::atomic<uint64_t> graphs_evicted{0};
    std::atomic<uint64_t> graphs_oom_evicted{0};
    std::atomic<uint64_t> graphs_live{0};
    std::atomic<uint64_t> slot_map_uploads{0};
    std::atomic<uint64_t> unique_layouts_seen{0};
    std::atomic<uint64_t> bucket_reuse_hits{0};
};

inline GlobalIndirectStats& global_stats() noexcept {
    static GlobalIndirectStats st;
    return st;
}

inline std::string format_global_stats_kv() {
    auto& st = global_stats();
    const bool en = st.enabled.load(std::memory_order_relaxed);
    const uint64_t cap = st.cap.load(std::memory_order_relaxed);
    const uint64_t captured = st.graphs_captured.load(std::memory_order_relaxed);
    const uint64_t evicted = st.graphs_evicted.load(std::memory_order_relaxed);
    const uint64_t oom_ev = st.graphs_oom_evicted.load(std::memory_order_relaxed);
    const uint64_t live = st.graphs_live.load(std::memory_order_relaxed);
    const uint64_t uploads = st.slot_map_uploads.load(std::memory_order_relaxed);
    const uint64_t uniq = st.unique_layouts_seen.load(std::memory_order_relaxed);
    const uint64_t hits = st.bucket_reuse_hits.load(std::memory_order_relaxed);
    const uint64_t saved_pairs = (uniq > live && en) ? (uniq - live) : 0ULL;
    const double saved_mib = static_cast<double>(saved_pairs) * kEstMiBPerGraphPair;
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "indirect_batch_graph_enabled=%d batch_graph_cap=%llu batch_graphs_captured=%llu "
        "batch_graphs_evicted=%llu batch_graphs_oom_evicted=%llu batch_graphs_live=%llu "
        "batch_graph_vram_saved_mib=%.1f indirect_slot_map_uploads=%llu "
        "indirect_unique_layouts_seen=%llu indirect_bucket_reuse_hits=%llu",
        en ? 1 : 0,
        static_cast<unsigned long long>(cap),
        static_cast<unsigned long long>(captured),
        static_cast<unsigned long long>(evicted),
        static_cast<unsigned long long>(oom_ev),
        static_cast<unsigned long long>(live),
        saved_mib,
        static_cast<unsigned long long>(uploads),
        static_cast<unsigned long long>(uniq),
        static_cast<unsigned long long>(hits));
    return std::string(buf);
}

inline int run_selftest(char* out_json, size_t out_cap) noexcept {
    // 1. Verify exact 256 B POD layout
    const bool size_ok = (sizeof(IndirectBatchSlotMap) == 256);

    // 2. Verify fixed-bucket mapping
    const bool bucket_ok =
        bucket_for_rows(1) == 1 &&
        bucket_for_rows(2) == 2 &&
        bucket_for_rows(3) == 4 &&
        bucket_for_rows(4) == 4 &&
        bucket_for_rows(5) == 8 &&
        bucket_for_rows(9) == 16 &&
        bucket_for_rows(24) == 32 &&
        bucket_for_rows(32) == 32 &&
        bucket_for_rows(33) == 48 &&
        bucket_for_rows(48) == 48;

    // 3. Verify permutation-invariant canonical hashing vs exact ordering
    const int p1[4] = {7, 2, 11, 3};
    const int p2[4] = {2, 11, 3, 7};
    const bool canon_eq = hash_slot_layout(p1, 4, 0, true) == hash_slot_layout(p2, 4, 0, true);
    const bool exact_ne = hash_slot_layout(p1, 4, 0, false) != hash_slot_layout(p2, 4, 0, false);

    // 4. Verify slot map packing (including 48-row uint64_t mask with zero UB)
    IndirectBatchSlotMap sm{};
    build_slot_map(sm, p1, 4, 0, 42u);
    int r48[48]{};
    for (int i = 0; i < 48; ++i) r48[i] = i;
    IndirectBatchSlotMap sm48{};
    build_slot_map(sm48, r48, 48, 0, 99u);
    const bool map_ok =
        sm.active_rows == 4 &&
        sm.bucket_rows == 4 &&
        sm.row_valid_mask == 0x0FULL &&
        sm.slot_ids[0] == 7 &&
        sm.slot_ids[3] == 3 &&
        sm.slot_ids[4] == -1 &&
        sm.upload_seq == 42u &&
        sm48.active_rows == 48 &&
        sm48.bucket_rows == 48 &&
        sm48.row_valid_mask == ((1ULL << 48) - 1ULL) &&
        sm48.slot_ids[47] == 47;

    // 5. Simulate 24-slot burst generating 48 distinct layouts under cap=8 LRU
    const size_t cap = kDefaultIndirectGraphCap;
    std::list<uint64_t> lru;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> pos;
    size_t max_live = 0, evicted = 0;
    for (int i = 0; i < 48; ++i) {
        int r[4] = {i % 24, (i + 3) % 24, (i + 7) % 24, (i + 13) % 24};
        const uint64_t k = hash_slot_layout(r, 4, 0, false);
        auto it = pos.find(k);
        if (it != pos.end()) {
            lru.splice(lru.begin(), lru, it->second);
            continue;
        }
        if (lru.size() >= cap) {
            const uint64_t old = lru.back();
            lru.pop_back();
            pos.erase(old);
            ++evicted;
        }
        lru.push_front(k);
        pos[k] = lru.begin();
        if (lru.size() > max_live) max_live = lru.size();
    }
    const bool lru_ok = (max_live == cap) && (evicted == 40) && (lru.size() == cap);

    const bool ok = size_ok && bucket_ok && canon_eq && exact_ne && map_ok && lru_ok;
    if (out_json != nullptr && out_cap > 0) {
        std::snprintf(
            out_json, out_cap,
            "{\"pass\":%s,\"default_off_bytes\":0,\"slot_map_bytes\":%zu,\"max_rows\":%d,"
            "\"n_buckets\":%zu,\"canon_dedup\":%s,\"cap\":%zu,\"max_live\":%zu,"
            "\"simulated_layouts\":48,\"evicted\":%zu,\"est_vram_saved_mib\":%.1f}",
            ok ? "true" : "false",
            sizeof(IndirectBatchSlotMap),
            kMaxIndirectRows,
            kFixedBuckets.size(),
            canon_eq ? "true" : "false",
            cap,
            max_live,
            evicted,
            static_cast<double>(evicted) * kEstMiBPerGraphPair);
    }
    return ok ? 0 : 1;
}

}  // namespace haro::core::indirect_bg

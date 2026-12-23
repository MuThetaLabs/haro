// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

// Host policy shared by verification, launch validation and allocator planning.
// Keep this independent of the device runtime for CPU regression tests.
namespace haro::kernels::splat_policy {

template<class State>
inline constexpr int certified_pages(const State& st, int shared_end) {
    if (!st.enabled || !st.cfg.page_router_host || !st.cow_origin ||
        st.cfg.sink_len < 0 || st.pr_max_pages < 1) return 0;
    int64_t end = shared_end;
    if (end > st.cow_until) end = st.cow_until;
    if (end > st.host_cold_end) end = st.host_cold_end;
    if (end <= st.cfg.sink_len) return 0;
    const int64_t pages = (end - st.cfg.sink_len) / 64;
    return int(pages < st.pr_max_pages ? pages : st.pr_max_pages);
}

template<class State>
inline constexpr bool cascade_member(const State& st, const State& leader, int shared_end) {
    return shared_end >= 4096 && st.cow_origin != 0 && st.cow_origin == leader.cow_origin &&
           st.cow_until >= 4096 && st.host_cold_end >= 4096 &&
           st.cfg.sink_len == leader.cfg.sink_len && certified_pages(st, shared_end) > 0;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr uint32_t private_tag(int stream) {
    return 0x80000000u | static_cast<uint32_t>(stream);
}

// The first run number is a bounded, injective label for a full 64-bit origin
// within this launch. Never truncate an origin or borrow a preceding run's tag.
template<class Run>
inline constexpr uint32_t origin_tag(const Run* runs, int i) {
    const auto* st = runs[i].st;
    if (!st || !st->cow_origin || runs[i].cert_pages <= 0) return private_tag(i);
    for (int j = 0; j < i; ++j) {
        const auto* prev = runs[j].st;
        if (prev && prev->cow_origin == st->cow_origin && prev->cfg.sink_len == st->cfg.sink_len)
            return static_cast<uint32_t>(j + 1);
    }
    return static_cast<uint32_t>(i + 1);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr uint32_t page_tag(int stream, uint32_t origin, int page, int shared_pages) {
    return page >= 0 && page < shared_pages && origin != 0 && origin <= 0x7fffffffu
        ? origin : private_tag(stream);
}

inline constexpr uint64_t mib = 1048576ull;
inline constexpr uint64_t available_bytes(uint64_t free_bytes, int64_t reserve_mib) {
    if (reserve_mib < 0 || uint64_t(reserve_mib) > free_bytes / mib) return 0;
    return free_bytes - uint64_t(reserve_mib) * mib;
}
inline constexpr uint64_t capacity(uint64_t free_bytes, int64_t reserve_mib, uint64_t chunk_bytes) {
    return chunk_bytes ? available_bytes(free_bytes, reserve_mib) / chunk_bytes : 0;
}

// Resident chunks already consume memory. Count a shared physical chunk once
// and project each untouched mapping as one future private allocation.
struct Demand {
    int64_t reserve_mib = 0;
    uint64_t chunk_bytes = 0;
    uint64_t device = 0;
    uint64_t host = 0;
    uint64_t pending = 0;
    constexpr uint64_t total() const { return device + host + pending; }
    constexpr uint64_t projected_host(uint64_t free_bytes) const {
        const uint64_t fit = capacity(free_bytes, reserve_mib, chunk_bytes);
        return host + (pending > fit ? pending - fit : 0);
    }
    constexpr bool half_on_host(uint64_t host_chunks) const {
        const uint64_t n = total();
        return n != 0 && host_chunks >= n / 2 + n % 2;
    }
};

} // namespace haro::kernels::splat_policy

#pragma once
// ddr4_route122.hpp - Phase 122 DDR4 MoE-to-Dense Route Engine Hook (HARO_DDR4_ROUTE=0|1, default 0).
// Header-only C++17, zero heap allocations on hot path, strict bit-exact bypass when OFF.

#include "haro/core/route122.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace haro::core {

inline bool ddr4_route_enabled() noexcept {
    const char* v = std::getenv("HARO_DDR4_ROUTE");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

struct Ddr4RouteMetrics {
    uint64_t scheduled_batches = 0;
    uint64_t scheduled_subscribers = 0;
    uint64_t schedule_rejections = 0;
    uint64_t nt_stream_copies = 0;
    uint64_t nt_stream_bytes = 0;
    uint64_t nt_copy_fallbacks = 0;
    uint64_t fence_aborts = 0;
    uint64_t pull_fallbacks = 0;
};

struct Ddr4RouteAtomicCounters {
    std::atomic<uint64_t> scheduled_batches{0};
    std::atomic<uint64_t> scheduled_subscribers{0};
    std::atomic<uint64_t> schedule_rejections{0};
    std::atomic<uint64_t> nt_stream_copies{0};
    std::atomic<uint64_t> nt_stream_bytes{0};
    std::atomic<uint64_t> nt_copy_fallbacks{0};
    std::atomic<uint64_t> fence_aborts{0};
    std::atomic<uint64_t> pull_fallbacks{0};

    Ddr4RouteMetrics snapshot() const noexcept {
        Ddr4RouteMetrics m{};
        m.scheduled_batches = scheduled_batches.load(std::memory_order_relaxed);
        m.scheduled_subscribers = scheduled_subscribers.load(std::memory_order_relaxed);
        m.schedule_rejections = schedule_rejections.load(std::memory_order_relaxed);
        m.nt_stream_copies = nt_stream_copies.load(std::memory_order_relaxed);
        m.nt_stream_bytes = nt_stream_bytes.load(std::memory_order_relaxed);
        m.nt_copy_fallbacks = nt_copy_fallbacks.load(std::memory_order_relaxed);
        m.fence_aborts = fence_aborts.load(std::memory_order_relaxed);
        m.pull_fallbacks = pull_fallbacks.load(std::memory_order_relaxed);
        return m;
    }
};

inline Ddr4RouteAtomicCounters& ddr4_route_counters() noexcept {
    static Ddr4RouteAtomicCounters g_counters{};
    return g_counters;
}

inline Ddr4RouteMetrics haro_ddr4_route_stats_snapshot() noexcept {
    return ddr4_route_counters().snapshot();
}

}  // namespace haro::core

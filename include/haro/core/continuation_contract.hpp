#pragma once
#include "haro/core/tree_layout.hpp"
#include <cstdint>
#include <limits>

namespace haro::continuation {
// Host and device code use the same split ABI. Other split counts stay interleaved.
template<int N>
struct SplitLayout {
    static_assert(N == 8 || N == 16 || N == 32);
    static constexpr int stride = N == 32 ? 256 : 258;
    static constexpr int stats = N == 32 ? N * 256 : 256;
    static constexpr int stats_stride = N == 32 ? 2 : 258;
    static constexpr int words = N * 258;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline constexpr int ring_slot(int offset, int delta, int capacity) {
    // A live item starts at a normalized slot and has nonnegative displacement.
    return delta < capacity ? (offset < capacity ? offset : offset - capacity) : offset % capacity;
}
inline constexpr bool ab_rows(bool reference, int64_t width, int64_t tokens) {
    return !reference && width == 2048 && tokens >= 7 && tokens <= 16;
}
inline constexpr bool tile21(int64_t reach) {
    return reach > 0 && reach <= 21 * 1024;
}
inline constexpr bool resident_shape(bool reference, bool resident, bool supported_tag,
                                     int64_t width, int64_t hidden, int64_t residual, int64_t tokens) {
    return !reference && resident && supported_tag && width == 2048 && hidden == 512 &&
           residual == 0 && tokens >= 1 && tokens <= 16;
}
inline constexpr bool reserve_device(int major, int minor, uint64_t bytes) {
    constexpr uint64_t gib = 1024ull * 1024 * 1024;
    return major == 8 && minor == 6 && bytes >= 23 * gib && bytes <= 24 * gib;
}
inline constexpr int64_t reserve_floor(bool qualified, int64_t minimum, int64_t asked) {
    const int64_t floor = !qualified ? 2048 : minimum == 1280 ? 1280 : 1536;
    return asked > floor ? asked : floor;
}
inline bool counters(const int32_t* c, int64_t pages, int64_t cold_end) {
    return pages >= 0 && pages <= INT32_MAX && cold_end >= 0 && cold_end <= INT32_MAX &&
           c[0] == pages && c[1] == 0 && c[2] == cold_end && c[3] == pages;
}
inline bool ancestry(int t, int spine, int parent, int depth, uint32_t mask) {
    if (t < 0 || t >= tree::kMaxTreeNodes || spine < 1 || spine > tree::kMaxTreeNodes ||
        (t < spine ? parent != t-1 : (parent < 0 || parent >= spine))) return false;
    return depth == parent+1 && mask == (((1u << (parent+1))-1u) | (1u << t));
}
inline bool leaf_commit(int t, int nodes, int spine, int kept, const int32_t* parents) {
    return kept >= 1 && spine >= kept && t >= spine && t < nodes && nodes <= tree::kMaxTreeNodes && parents && parents[t] == kept-1;
}
} // namespace haro::continuation

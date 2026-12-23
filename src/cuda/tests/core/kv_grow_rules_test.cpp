// The elastic K/V once the expert cache is known (haro/core/kv_grow_rules.hpp): pools made elastic always grow, from
// the cache's slots only when the cache can give them, else from new VRAM; a grow covers the request, never past the context.
#include "haro/core/kv_grow_rules.hpp"

#include <cstdio>

using namespace haro::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
}  // namespace

int main() {
    // pools not elastic (no --kv-grow, or it was turned off at init): nothing to grow
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).on);
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).from_cache);
    // every condition met: grows from the cache's slots
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).on);
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).from_cache);
    // the refused states: the pools are elastic, so the K/V still grows (new VRAM), the cache gives nothing
    const KvGrowStart floor_hit = kv_grow_start(true, true, true, true, 128, 128);   // --expert-cache 100 -> 128 slots
    CHECK(floor_hit.on && !floor_hit.from_cache);
    CHECK(kv_grow_start(true, true, true, true, 0, 128).on);   // a loan that starts at slot 0
    CHECK(!kv_grow_start(true, true, true, true, 0, 128).from_cache);
    CHECK(kv_grow_start(true, false, true, true, 9000, 128).on);   // no VMM range for the cache
    CHECK(!kv_grow_start(true, false, true, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, false, true, 9000, 128).on);   // no residency table
    CHECK(!kv_grow_start(true, true, false, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, false, 9000, 128).on);   // no expert source
    CHECK(!kv_grow_start(true, true, true, false, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, true, 129, 128).from_cache);   // one slot above the floor
    // the grow target: whole steps, covering the request, at most the context (never a smaller context)
    CHECK(kv_grow_target(20256, 8192, 131072) == 24576);
    CHECK(kv_grow_target(16384, 8192, 131072) == 16384);
    CHECK(kv_grow_target(16385, 8192, 131072) == 24576);
    CHECK(kv_grow_target(1, 8192, 131072) == 8192);
    CHECK(kv_grow_target(130000, 8192, 131072) == 131072);
    CHECK(kv_grow_target(131072 + 256, 8192, 131072) == 131072);
    for (int64_t c = 1; c <= 131072; c += 997) {
        const int64_t t = kv_grow_target(c, 8192, 131072);
        CHECK(t >= c && t <= 131072 && t % 8192 == 0);
    }
    for (int64_t c = 1; c <= 100000; c += 991) CHECK(kv_grow_target(c, 8192, 100000) >= c);
    // VRAM ceiling clamp: never let fresh VMM allocations cross reserve_bytes (12 / 16 / 24 GB GPUs)
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kG = 2ULL * kMiB;  // 2 MiB VMM granularity
    // 0 fresh chunks always allowed (e.g., all chunks recycled from expert cache spare pool)
    CHECK(kv_grow_vram_budget_ok(0, kG, 0, 768ULL * kMiB));
    CHECK(kv_grow_vram_budget_ok(-1, kG, 100ULL * kMiB, 768ULL * kMiB));
    // Free <= reserve => 0 fresh chunks allowed
    CHECK(kv_grow_max_fresh_chunks(768ULL * kMiB, 768ULL * kMiB, kG) == 0);
    CHECK(kv_grow_max_fresh_chunks(512ULL * kMiB, 768ULL * kMiB, kG) == 0);
    CHECK(!kv_grow_vram_budget_ok(1, kG, 768ULL * kMiB, 768ULL * kMiB));
    CHECK(!kv_grow_vram_budget_ok(1, kG, 512ULL * kMiB, 768ULL * kMiB));
    // Exact boundary: 1024 MiB free, 768 MiB reserve => 256 MiB headroom = 128 x 2 MiB chunks
    CHECK(kv_grow_max_fresh_chunks(1024ULL * kMiB, 768ULL * kMiB, kG) == 128);
    CHECK(kv_grow_vram_budget_ok(128, kG, 1024ULL * kMiB, 768ULL * kMiB));
    CHECK(!kv_grow_vram_budget_ok(129, kG, 1024ULL * kMiB, 768ULL * kMiB));
    // 12 GB / 16 GB / 24 GB tight-headroom scenarios (e.g., Mih-4.1 Pro + vision leaving 900 MiB free vs 768 MiB reserve)
    CHECK(kv_grow_max_fresh_chunks(900ULL * kMiB, 768ULL * kMiB, kG) == 66);
    CHECK(kv_grow_vram_budget_ok(66, kG, 900ULL * kMiB, 768ULL * kMiB));
    CHECK(!kv_grow_vram_budget_ok(67, kG, 900ULL * kMiB, 768ULL * kMiB));
    // Granularity 0 guard
    CHECK(kv_grow_max_fresh_chunks(4096ULL * kMiB, 768ULL * kMiB, 0) == 0);
    CHECK(!kv_grow_vram_budget_ok(1, 0, 4096ULL * kMiB, 768ULL * kMiB));
    if (failed) {
        std::fprintf(stderr, "kv_grow_rules_test: %d failed\n", failed);
        return 1;
    }
    std::printf("kv_grow_rules_test: ok\n");
    return 0;
}

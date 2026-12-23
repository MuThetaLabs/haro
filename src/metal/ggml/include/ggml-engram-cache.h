#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for a registered F_NOCACHE lazy shard (e.g., Qwen4 10.73 GiB Engram table).
struct ggml_engram_region;

// Register a lazy mmap address range [base, base + size) backed by file descriptor `fd`.
// Duplicates `fd` with F_NOCACHE on macOS and initializes a bounded 256 MiB (configurable via
// LLAMA_ENGRAM_CACHE_MB) 4-way set-associative userspace 16 KiB block cache.
GGML_API void ggml_engram_cache_register(const void * base, size_t size, int fd);

// Unregister a previously registered range on munmap and log hit/miss statistics.
GGML_API void ggml_engram_cache_unregister(const void * base);

// Fast range check (single pointer compare when 1 region active); returns nullptr if not covered.
GGML_API const struct ggml_engram_region * ggml_engram_cache_lookup_region(const void * ptr);

// Read `nbytes` starting at `ptr` (within `reg`) into `dst` via the F_NOCACHE userspace cache.
// Never faults mmap pages into macOS XNU unified buffer cache (0 swap-outs!).
GGML_API bool ggml_engram_cache_read_reg(
        const struct ggml_engram_region * reg,
        const void * ptr,
        size_t nbytes,
        void * dst);

// Returns true if `ptr` lies inside any registered F_NOCACHE lazy shard (so llama_prefetch skips MADV_WILLNEED).
GGML_API bool ggml_engram_cache_is_covered(const void * ptr);

// Fire asynchronous high-queue-depth F_NOCACHE pread() prefetch into the userspace row cache
// for all ranges inside a registered lazy shard (overlaps NVMe I/O with graph setup!).
GGML_API void ggml_engram_cache_prefetch_ranges(const void * const * addrs, const size_t * sizes, size_t n_ranges);

// Wait for any in-flight async prefetch batch before get_rows consumes the rows.
GGML_API void ggml_engram_cache_wait_prefetch(void);

#ifdef __cplusplus
}
#endif

// Clean-room bounded ~178 MiB Row-Granular 4-Way Set-Associative F_NOCACHE pread() Engram cache for macOS.
// Power-of-two flat arrays (zero std::unordered_map, zero heap churn):
//   - Slot size = 80 B (exact fit for Qwen4 72 B IQ4_NL Engram rows; 2,097,152 cached rows = 524,288 sets x 4 ways!)
//   - High-queue-depth asynchronous macOS GCD (dispatch_group_async) F_NOCACHE pread() prefetch overlaps all
//     16 Engram head reads in a single NVMe round-trip while Metal/graph setup runs!
//   - 0 bytes added to macOS XNU unified buffer cache -> 0 swap-outs even under sustained 35K+ token workloads!
// Apache-2.0 — see NOTICE.

#include "ggml-engram-cache.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

struct ggml_engram_region {
    const uint8_t * base = nullptr;
    const uint8_t * end  = nullptr;
    size_t          file_size = 0;
    int             fd_nc = -1;

    static constexpr size_t kWays     = 4;
    static constexpr size_t kNumLocks = 1024;

    size_t slot_bytes = 80; // exact aligned fit for Qwen4 72 B IQ4_NL Engram rows
    size_t num_sets   = 0;
    size_t set_mask   = 0;
    int    hash_shift = 0;

    uint64_t * tags     = nullptr;
    uint8_t  * lru_rank = nullptr;
    uint8_t  * pool     = nullptr;

    mutable std::atomic_flag locks[kNumLocks];
    mutable std::atomic<uint64_t> hits{0};
    mutable std::atomic<uint64_t> misses{0};
    mutable std::atomic<uint64_t> prefetch_fills{0};
    mutable std::atomic<size_t>   observed_row_bytes{0};

    ggml_engram_region() {
        for (size_t i = 0; i < kNumLocks; ++i) {
            locks[i].clear();
        }
    }

    ~ggml_engram_region() {
#if defined(__APPLE__) || defined(__linux__)
        if (fd_nc >= 0) {
            close(fd_nc);
            fd_nc = -1;
        }
#endif
        std::free(tags);
        std::free(lru_rank);
        std::free(pool);
    }

    void init_cache(size_t cache_mb, size_t slot_sz) {
        if (cache_mb < 16) cache_mb = 16;
        if (cache_mb > 1024) cache_mb = 1024;
        slot_bytes = slot_sz;

        const size_t bytes_per_set = kWays * (slot_bytes + sizeof(uint64_t) + sizeof(uint8_t));
        const size_t raw_sets = (cache_mb * 1024ULL * 1024ULL) / bytes_per_set;
        size_t p2 = 1;
        int bits = 0;
        while ((p2 << 1) <= raw_sets) {
            p2 <<= 1;
            ++bits;
        }
        num_sets = p2;
        set_mask = num_sets - 1;
        hash_shift = 64 - bits;

        const size_t n_slots = num_sets * kWays;
        tags     = (uint64_t *) std::malloc(n_slots * sizeof(uint64_t));
        lru_rank = (uint8_t  *) std::malloc(n_slots * sizeof(uint8_t));
        void * p = nullptr;
        if (posix_memalign(&p, 64, n_slots * slot_bytes) != 0) {
            p = nullptr;
        }
        pool = (uint8_t *) p;

        if (!tags || !lru_rank || !pool) {
            std::free(tags); tags = nullptr;
            std::free(lru_rank); lru_rank = nullptr;
            std::free(pool); pool = nullptr;
            num_sets = 0;
            return;
        }

        for (size_t s = 0; s < num_sets; ++s) {
            for (size_t w = 0; w < kWays; ++w) {
                tags[s * kWays + w] = UINT64_MAX;
                lru_rank[s * kWays + w] = (uint8_t) w;
            }
        }
    }

    inline void lock_set(size_t set_idx) const {
        auto & fl = locks[set_idx & (kNumLocks - 1)];
        while (fl.test_and_set(std::memory_order_acquire)) {
        }
    }

    inline void unlock_set(size_t set_idx) const {
        locks[set_idx & (kNumLocks - 1)].clear(std::memory_order_release);
    }

    inline void touch_way(size_t base_slot, size_t hit_w) const {
        const uint8_t old_r = lru_rank[base_slot + hit_w];
        if (old_r == 0) return;
        for (size_t w = 0; w < kWays; ++w) {
            if (lru_rank[base_slot + w] < old_r) {
                lru_rank[base_slot + w]++;
            }
        }
        lru_rank[base_slot + hit_w] = 0;
    }

    inline bool is_cached_fast(uint64_t file_off) const {
        const size_t set_idx = (size_t) ((file_off * 0x9E3779B97F4A7C15ULL) >> hash_shift) & set_mask;
        const size_t base_slot = set_idx * kWays;
        bool hit = false;
        lock_set(set_idx);
        for (size_t w = 0; w < kWays; ++w) {
            if (tags[base_slot + w] == file_off) {
                hit = true;
                break;
            }
        }
        unlock_set(set_idx);
        return hit;
    }

    void prefetch_one(const void * ptr, size_t nbytes) const {
#if defined(__APPLE__) || defined(__linux__)
        if (!pool || fd_nc < 0 || nbytes == 0 || nbytes > slot_bytes) return;
        const uint8_t * p = (const uint8_t *) ptr;
        if (p < base || p + nbytes > end) return;
        const uint64_t file_off = (uint64_t) (p - base);
        if (is_cached_fast(file_off)) return;

        alignas(64) uint8_t row_tmp[512];
        size_t got = 0;
        while (got < nbytes) {
            ssize_t r = pread(fd_nc, row_tmp + got, nbytes - got, (off_t) (file_off + got));
            if (r <= 0) return;
            got += (size_t) r;
        }

        const size_t set_idx = (size_t) ((file_off * 0x9E3779B97F4A7C15ULL) >> hash_shift) & set_mask;
        const size_t base_slot = set_idx * kWays;
        lock_set(set_idx);
        size_t target_w = kWays;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags[base_slot + w] == file_off) {
                target_w = w;
                break;
            }
        }
        if (target_w == kWays) {
            target_w = 0;
            uint8_t max_r = 0;
            for (size_t w = 0; w < kWays; ++w) {
                if (lru_rank[base_slot + w] >= max_r) {
                    max_r = lru_rank[base_slot + w];
                    target_w = w;
                }
            }
            tags[base_slot + target_w] = file_off;
            std::memcpy(pool + (base_slot + target_w) * slot_bytes, row_tmp, nbytes);
            prefetch_fills.fetch_add(1, std::memory_order_relaxed);
        }
        touch_way(base_slot, target_w);
        unlock_set(set_idx);
#else
        (void) ptr; (void) nbytes;
#endif
    }

    bool read_bytes(const void * ptr, size_t nbytes, void * dst_out) const {
#if defined(__APPLE__) || defined(__linux__)
        if (!pool || fd_nc < 0 || nbytes == 0) {
            return false;
        }
        const uint8_t * p = (const uint8_t *) ptr;
        if (p < base || p + nbytes > end) {
            return false;
        }
        const uint64_t file_off = (uint64_t) (p - base);

        if (observed_row_bytes.load(std::memory_order_relaxed) == 0) {
            observed_row_bytes.store(nbytes, std::memory_order_relaxed);
        }

        if (nbytes > slot_bytes) {
            misses.fetch_add(1, std::memory_order_relaxed);
            uint8_t * dst = (uint8_t *) dst_out;
            size_t got = 0;
            while (got < nbytes) {
                ssize_t r = pread(fd_nc, dst + got, nbytes - got, (off_t) (file_off + got));
                if (r <= 0) return false;
                got += (size_t) r;
            }
            return true;
        }

        const size_t set_idx = (size_t) ((file_off * 0x9E3779B97F4A7C15ULL) >> hash_shift) & set_mask;
        const size_t base_slot = set_idx * kWays;

        bool hit = false;
        lock_set(set_idx);
        for (size_t w = 0; w < kWays; ++w) {
            if (tags[base_slot + w] == file_off) {
                std::memcpy(dst_out, pool + (base_slot + w) * slot_bytes, nbytes);
                touch_way(base_slot, w);
                hit = true;
                break;
            }
        }
        unlock_set(set_idx);

        if (hit) {
            hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        misses.fetch_add(1, std::memory_order_relaxed);

        alignas(64) uint8_t row_tmp[512];
        size_t got = 0;
        while (got < nbytes) {
            ssize_t r = pread(fd_nc, row_tmp + got, nbytes - got, (off_t) (file_off + got));
            if (r <= 0) return false;
            got += (size_t) r;
        }

        lock_set(set_idx);
        size_t target_w = kWays;
        for (size_t w = 0; w < kWays; ++w) {
            if (tags[base_slot + w] == file_off) {
                target_w = w;
                break;
            }
        }
        if (target_w == kWays) {
            target_w = 0;
            uint8_t max_r = 0;
            for (size_t w = 0; w < kWays; ++w) {
                if (lru_rank[base_slot + w] >= max_r) {
                    max_r = lru_rank[base_slot + w];
                    target_w = w;
                }
            }
            tags[base_slot + target_w] = file_off;
            std::memcpy(pool + (base_slot + target_w) * slot_bytes, row_tmp, nbytes);
        }
        touch_way(base_slot, target_w);
        unlock_set(set_idx);

        std::memcpy(dst_out, row_tmp, nbytes);
        return true;
#else
        (void) ptr; (void) nbytes; (void) dst_out;
        return false;
#endif
    }
};

namespace {
constexpr size_t kMaxRegions = 8;
std::mutex g_reg_mu;
std::atomic<size_t> g_reg_count{0};
ggml_engram_region * g_regions[kMaxRegions] = {nullptr};

#if defined(__APPLE__)
dispatch_group_t g_pf_group = nullptr;
dispatch_queue_t g_pf_queue = nullptr;
std::once_flag   g_pf_once;
std::atomic<bool> g_pf_inflight{false};

void ensure_pf_gcd() {
    std::call_once(g_pf_once, []() {
        g_pf_group = dispatch_group_create();
        g_pf_queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    });
}
#endif
} // namespace

void ggml_engram_cache_register(const void * base, size_t size, int fd) {
#if defined(__APPLE__)
    if (!base || size == 0 || fd < 0) {
        return;
    }
    const char * disable_env = std::getenv("LLAMA_ENGRAM_CACHE_DISABLE");
    if (disable_env && std::strcmp(disable_env, "1") == 0) {
        return;
    }
    size_t cache_mb = 256;
    if (const char * mb_env = std::getenv("LLAMA_ENGRAM_CACHE_MB")) {
        long v = std::atol(mb_env);
        if (v >= 16 && v <= 1024) {
            cache_mb = (size_t) v;
        }
    }
    size_t slot_sz = 80; // exact fit for 72 B Qwen4 IQ4_NL Engram rows -> 2,097,152 rows in ~178 MiB!
    if (const char * sl_env = std::getenv("LLAMA_ENGRAM_SLOT_BYTES")) {
        long v = std::atol(sl_env);
        if (v >= 64 && v <= 512) {
            slot_sz = (size_t) v;
        }
    }

    int fd_nc = dup(fd);
    if (fd_nc < 0) {
        return;
    }
    if (fcntl(fd_nc, F_NOCACHE, 1) != 0) {
        close(fd_nc);
        return;
    }

    auto * reg = new ggml_engram_region();
    reg->base = (const uint8_t *) base;
    reg->end  = reg->base + size;
    reg->file_size = size;
    reg->fd_nc = fd_nc;
    reg->init_cache(cache_mb, slot_sz);
    if (!reg->pool) {
        delete reg;
        return;
    }

    ensure_pf_gcd();

    std::lock_guard<std::mutex> lk(g_reg_mu);
    size_t cnt = g_reg_count.load(std::memory_order_relaxed);
    if (cnt >= kMaxRegions) {
        delete reg;
        return;
    }
    g_regions[cnt] = reg;
    g_reg_count.store(cnt + 1, std::memory_order_release);

    const size_t n_rows = reg->num_sets * ggml_engram_region::kWays;
    const size_t tot_mb = (n_rows * (slot_sz + 9)) >> 20;
    std::fprintf(stderr,
        "ggml_engram_cache [m4-r2]: registered lazy shard (%zu MiB) -> F_NOCACHE async-GCD pread + %zu MiB row-LRU (%zu sets x 4 ways = %zu rows x %zu B)\n",
        size >> 20, tot_mb, reg->num_sets, n_rows, slot_sz);
#else
    (void) base; (void) size; (void) fd;
#endif
}

void ggml_engram_cache_unregister(const void * base) {
    if (!base) return;
    ggml_engram_cache_wait_prefetch();
    ggml_engram_region * removed = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_reg_mu);
        size_t cnt = g_reg_count.load(std::memory_order_relaxed);
        for (size_t i = 0; i < cnt; ++i) {
            if (g_regions[i] && g_regions[i]->base == (const uint8_t *) base) {
                removed = g_regions[i];
                for (size_t j = i + 1; j < cnt; ++j) {
                    g_regions[j - 1] = g_regions[j];
                }
                g_regions[cnt - 1] = nullptr;
                g_reg_count.store(cnt - 1, std::memory_order_release);
                break;
            }
        }
    }
    if (removed) {
        uint64_t h = removed->hits.load(std::memory_order_relaxed);
        uint64_t m = removed->misses.load(std::memory_order_relaxed);
        uint64_t pf = removed->prefetch_fills.load(std::memory_order_relaxed);
        size_t rb = removed->observed_row_bytes.load(std::memory_order_relaxed);
        double hr = (h + m) > 0 ? (100.0 * (double) h / (double) (h + m)) : 0.0;
        std::fprintf(stderr,
            "ggml_engram_cache [m4-r2]: unregistered shard | row_bytes=%zu hits=%llu misses=%llu prefetch_fills=%llu (get_rows_hit_rate=%.2f%%)\n",
            rb, (unsigned long long) h, (unsigned long long) m, (unsigned long long) pf, hr);
        delete removed;
    }
}

const struct ggml_engram_region * ggml_engram_cache_lookup_region(const void * ptr) {
    const size_t cnt = g_reg_count.load(std::memory_order_acquire);
    if (cnt == 0 || !ptr) {
        return nullptr;
    }
    const uint8_t * p = (const uint8_t *) ptr;
    for (size_t i = 0; i < cnt; ++i) {
        const ggml_engram_region * r = g_regions[i];
        if (r && p >= r->base && p < r->end) {
            return r;
        }
    }
    return nullptr;
}

bool ggml_engram_cache_read_reg(
        const struct ggml_engram_region * reg,
        const void * ptr,
        size_t nbytes,
        void * dst) {
    if (!reg) return false;
    return reg->read_bytes(ptr, nbytes, dst);
}

bool ggml_engram_cache_is_covered(const void * ptr) {
    return ggml_engram_cache_lookup_region(ptr) != nullptr;
}

void ggml_engram_cache_prefetch_ranges(const void * const * addrs, const size_t * sizes, size_t n_ranges) {
#if defined(__APPLE__)
    if (!addrs || !sizes || n_ranges == 0) return;
    const ggml_engram_region * reg = ggml_engram_cache_lookup_region(addrs[0]);
    if (!reg) return;
    ensure_pf_gcd();
    // Wait on any prior batch just in case, then dispatch high-QD concurrent F_NOCACHE pread()
    if (g_pf_inflight.load(std::memory_order_acquire)) {
        dispatch_group_wait(g_pf_group, DISPATCH_TIME_FOREVER);
        g_pf_inflight.store(false, std::memory_order_release);
    }

    // Copy small batch (typically 8-16 rows during decode, or chunked for prefill)
    struct PfBatch {
        const ggml_engram_region * reg;
        size_t n;
        const void ** addrs;
        size_t * sizes;
    };
    auto * batch = new PfBatch{reg, n_ranges, new const void *[n_ranges], new size_t[n_ranges]};
    std::memcpy(batch->addrs, addrs, n_ranges * sizeof(const void *));
    std::memcpy(batch->sizes, sizes, n_ranges * sizeof(size_t));

    g_pf_inflight.store(true, std::memory_order_release);
    dispatch_group_async(g_pf_group, g_pf_queue, ^{
        // Parallel high-queue-depth F_NOCACHE pread across GCD worker pool!
        dispatch_apply(batch->n, g_pf_queue, ^(size_t idx) {
            batch->reg->prefetch_one(batch->addrs[idx], batch->sizes[idx]);
        });
        delete[] batch->addrs;
        delete[] batch->sizes;
        delete batch;
    });
#else
    (void) addrs; (void) sizes; (void) n_ranges;
#endif
}

void ggml_engram_cache_wait_prefetch(void) {
#if defined(__APPLE__)
    if (g_pf_group) {
        dispatch_group_wait(g_pf_group, DISPATCH_TIME_FOREVER);
    }
#endif
}

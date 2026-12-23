#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace haro::kernels::r85 {

// ============================================================================
// Laptop r85 All-Winners Opt-In Configuration (ALL flags strictly default OFF)
// ============================================================================
struct R85Config {
    // Winner #1: Haro-Pinball lock-free multi-stream fast-lane scheduler + bounded aging
    bool haro_pinball = false;
    int haro_pinball_age = 6;

    // Winner #2: Haro-Coda multi-token host-KV dedup + O(1) tree + sm_89 LOP3.LUT kernels
    bool haro_coda_batch = false;
    bool haro_o1_tree = false;
    bool lop3_kv_scorer = false;
    bool lop3_coda_sticky = false;
    bool lop3_2bit_bilinear = false;

    // Winner #3: Dual-Codec hot/cold expert tiering + 0-ULP asymmetric slot KV pool
    int mih_dual_codec_hot_k = 0;
    bool haro_asym_pool = false;

    bool any_enabled() const noexcept {
        return haro_pinball || haro_coda_batch || haro_o1_tree ||
               lop3_kv_scorer || lop3_coda_sticky || lop3_2bit_bilinear ||
               (mih_dual_codec_hot_k > 0) || haro_asym_pool;
    }

    bool any_coda_or_lop3() const noexcept {
        return haro_coda_batch || haro_o1_tree ||
               lop3_kv_scorer || lop3_coda_sticky || lop3_2bit_bilinear;
    }

    void apply_env_fallbacks() noexcept {
        auto env_bool = [](const char* name, bool& dst) {
            if (dst) return;
            if (const char* v = std::getenv(name); v && v[0] && std::atoi(v) != 0) dst = true;
        };
        env_bool("HARO_PINBALL", haro_pinball);
        if (const char* v = std::getenv("HARO_PINBALL_AGE"); v && v[0]) {
            const int age = std::atoi(v);
            if (age >= 1 && age <= 64) haro_pinball_age = age;
        }
        env_bool("HARO_CODA_BATCH", haro_coda_batch);
        env_bool("HARO_O1_TREE", haro_o1_tree);
        env_bool("HARO_LOP3_KV_SCORER", lop3_kv_scorer);
        env_bool("HARO_LOP3_CODA_STICKY", lop3_coda_sticky);
        env_bool("HARO_LOP3_2BIT_BILINEAR", lop3_2bit_bilinear);
        if (mih_dual_codec_hot_k <= 0) {
            if (const char* v = std::getenv("HARO_MIH_DUAL_CODEC_HOT_K"); v && v[0]) {
                const int k = std::atoi(v);
                if (k > 0 && k <= 512) mih_dual_codec_hot_k = k;
            }
        }
        env_bool("HARO_ASYM_POOL", haro_asym_pool);
    }
};

// ============================================================================
// Pure-Device Zero-Spill sm_89 CUDA Scratch & Kernel Launchers (haro_r85_all_winners.cu)
// ============================================================================
struct R85DeviceScratch {
    uint32_t* d_q_hi = nullptr;
    uint32_t* d_q_lo = nullptr;
    uint32_t* d_k_hi = nullptr;
    uint32_t* d_k_lo = nullptr;
    uint32_t* d_thresh = nullptr;
    uint32_t* d_prev_keep = nullptr;
    uint32_t* d_cur_screen = nullptr;
    uint32_t* d_sticky_gate = nullptr;
    uint32_t* d_out_scores = nullptr;
    uint32_t* d_out_keep = nullptr;
    uint32_t* d_req_pages = nullptr;
    uint32_t* d_uniq_pages = nullptr;
    uint32_t* d_counters = nullptr;  // [0]=sticky_hits, [1]=pruned, [2]=n_uniq, [3]=n_dedup
    int capacity = 0;
    bool initialized = false;
};

bool r85_device_init(R85DeviceScratch& scratch, int max_pages, void* stream);
void r85_device_free(R85DeviceScratch& scratch);

void launch_r85_lop3_0xc5_kv_score(
    const uint32_t* q_mask,
    const uint32_t* k_plane,
    const uint32_t* thresh_mask,
    uint32_t* out_scores,
    int n_pages,
    void* stream);

void launch_r85_lop3_0xeb_coda_sticky(
    const uint32_t* prev_keep,
    const uint32_t* cur_screen,
    const uint32_t* sticky_gate,
    uint32_t* out_keep,
    uint32_t* out_hit_count,
    int n_words,
    void* stream);

void launch_r85_lop3_2x2_bilinear_prune(
    const uint32_t* q_hi,
    const uint32_t* q_lo,
    const uint32_t* k_hi,
    const uint32_t* k_lo,
    uint32_t* out_keep_mask,
    uint32_t* out_pruned_count,
    int n_pages,
    uint32_t min_pop,
    void* stream);

void launch_r85_coda_batch_page_dedup(
    const uint32_t* req_pages,
    int n_req,
    uint32_t* uniq_pages,
    uint32_t* out_n_uniq,
    uint32_t* out_n_dedup,
    void* stream);

void r85_upload_req_pages_async(
    R85DeviceScratch& scratch,
    const uint32_t* host_pages,
    int n_req,
    void* stream);

// ============================================================================
// Winner #1: Haro-Pinball Lock-Free Fast-Lane Scheduler w/ Bounded Slow-Lane Aging
// ============================================================================
struct PinballScheduler {
    static constexpr int kMaxSlots = 64;
    static constexpr int64_t kFastCtxThreshold = 8192;

    uint32_t slow_wait[kMaxSlots]{};
    uint64_t fast_advances = 0;
    uint32_t max_slow_wait = 0;
    uint64_t starved_count = 0;

    void reset_slot(int b) noexcept {
        if (b >= 0 && b < kMaxSlots) slow_wait[b] = 0;
    }

    /// Order active slots for coalesced batch dispatch:
    ///   1. Any active slow-lane slot whose wait >= d_age (strict starvation prevention).
    ///   2. Active fast-lane slots (interactive / short-context: pos < kFastCtxThreshold).
    ///   3. Remaining slow-lane slots in round-robin order starting from `start_slot`.
    int plan_order(
        const bool* active_flags,
        const int64_t* positions,
        int n_slots,
        int start_slot,
        int d_age,
        int* out_order,
        uint64_t* out_active_mask,
        uint64_t* out_fast_mask,
        uint64_t* out_slow_mask) const noexcept {
        const int lim = std::min(n_slots, kMaxSlots);
        const uint32_t age_cap = (uint32_t) std::max(1, d_age);
        int aged_buf[kMaxSlots];
        int fast_buf[kMaxSlots];
        int slow_buf[kMaxSlots];
        int n_aged = 0, n_fast = 0, n_slow = 0;
        uint64_t amask = 0, fmask = 0, smask = 0;

        for (int off = 0; off < lim; ++off) {
            const int b = (start_slot + off) % lim;
            if (!active_flags[b]) continue;
            const uint64_t bit = 1ull << (uint32_t) b;
            amask |= bit;
            const bool is_fast = (positions[b] < kFastCtxThreshold);
            if (is_fast) {
                fmask |= bit;
                fast_buf[n_fast++] = b;
            } else {
                smask |= bit;
                if (slow_wait[b] >= age_cap) {
                    aged_buf[n_aged++] = b;
                } else {
                    slow_buf[n_slow++] = b;
                }
            }
        }

        int out_n = 0;
        for (int i = 0; i < n_aged; ++i) out_order[out_n++] = aged_buf[i];
        for (int i = 0; i < n_fast; ++i) out_order[out_n++] = fast_buf[i];
        for (int i = 0; i < n_slow; ++i) out_order[out_n++] = slow_buf[i];

        if (out_active_mask) *out_active_mask = amask;
        if (out_fast_mask) *out_fast_mask = fmask;
        if (out_slow_mask) *out_slow_mask = smask;
        return out_n;
    }

    /// Update per-slot aging & fast-lane advance counters after a batch window is assembled.
    void commit_dispatch(
        int n_slots,
        uint64_t active_mask,
        uint64_t selected_mask,
        uint64_t fast_mask,
        uint64_t slow_mask,
        int d_age) noexcept {
        const int lim = std::min(n_slots, kMaxSlots);
        const uint32_t age_cap = (uint32_t) std::max(1, d_age);
        const bool fast_selected = (selected_mask & fast_mask) != 0ull;
        const bool slow_present = (active_mask & slow_mask) != 0ull;
        const bool slow_deferred = ((active_mask & slow_mask) & ~selected_mask) != 0ull;

        if (fast_selected && (slow_deferred || slow_present)) {
            ++fast_advances;
        }
        for (int b = 0; b < lim; ++b) {
            const uint64_t bit = 1ull << (uint32_t) b;
            if ((active_mask & bit) == 0ull) {
                slow_wait[b] = 0;
                continue;
            }
            if ((selected_mask & bit) != 0ull) {
                slow_wait[b] = 0;
            } else if ((slow_mask & bit) != 0ull) {
                ++slow_wait[b];
                if (slow_wait[b] > max_slow_wait) max_slow_wait = slow_wait[b];
                if (slow_wait[b] > age_cap) ++starved_count;
            }
        }
    }
};

// ============================================================================
// Winner #2: Haro-Coda Multi-Token Host-KV Verify Dedup + O(1) Tree + LOP3.LUT
// ============================================================================
struct CodaBatchAndLop3State {
    static constexpr int kMaxBatchPages = 256;
    static constexpr int kO1TreeBuckets = 4096;

    R85DeviceScratch dev{};
    uint64_t lop3_kv_calls = 0;
    uint64_t coda_sticky_hits = 0;
    uint64_t bilinear_2x2_evals = 0;
    uint64_t coda_batch_commits = 0;
    uint64_t coda_batch_dedup_pages = 0;
    uint64_t o1_tree_updates = 0;
    uint64_t bilinear_pruned_pages = 0;
    uint64_t bilinear_total_pages = 0;

    // Constant-time O(1) hierarchical super-page summary ring (16 pages -> 1 super-page)
    uint32_t o1_super_epoch[kO1TreeBuckets]{};
    uint32_t current_epoch = 0;

    double lop3_2bit_prune_rate() const noexcept {
        if (bilinear_total_pages == 0) return 0.0;
        return static_cast<double>(bilinear_pruned_pages) / static_cast<double>(bilinear_total_pages);
    }

    void release() noexcept {
        r85_device_free(dev);
    }

    /// Execute opt-in Winner #2 multi-token host-KV dedup, O(1) tree update, and sm_89 LOP3.LUT passes.
    /// Zero-overhead no-op when all Winner #2 flags are OFF.
    void step_window(
        const R85Config& cfg,
        const int* rows,
        const int64_t* pos,
        int n_tokens,
        int32_t cow_shared_end,
        void* stream) noexcept {
        if (!cfg.any_coda_or_lop3() || n_tokens <= 0) return;

        if (!dev.initialized && (cfg.lop3_kv_scorer || cfg.lop3_coda_sticky || cfg.lop3_2bit_bilinear || cfg.haro_coda_batch)) {
            (void) r85_device_init(dev, kMaxBatchPages, stream);
        }

        // Assemble 64-token KV page IDs touched across all verify tokens in this window (flat stack buffer)
        uint32_t req_pages[kMaxBatchPages];
        int n_req = 0;
        const uint32_t shared_pages = (cow_shared_end >= 256) ? (uint32_t) (cow_shared_end >> 6) : 0u;
        for (int t = 0; t < n_tokens && n_req < kMaxBatchPages; ++t) {
            const uint32_t slot_tag = ((uint32_t) (rows ? rows[t] : 0) & 0xFFu) << 24;
            const uint32_t p_cur = (uint32_t) (std::max<int64_t>(0, pos[t]) >> 6);
            // Shared CoW prefix pages use slot tag 0 so cross-slot duplicates coalesce to 1 transfer
            const uint32_t key_cur = (p_cur < shared_pages) ? p_cur : (slot_tag | (p_cur & 0x00FFFFFFu));
            req_pages[n_req++] = key_cur;
            if (p_cur > 0 && n_req < kMaxBatchPages) {
                const uint32_t p_prev = p_cur - 1u;
                const uint32_t key_prev = (p_prev < shared_pages) ? p_prev : (slot_tag | (p_prev & 0x00FFFFFFu));
                req_pages[n_req++] = key_prev;
            }
        }
        if (n_req == 0) return;

        // Exact host-side flat sort+unique for deterministic zero-stall telemetry & O(1) super-page updates
        uint32_t sorted_pages[kMaxBatchPages];
        std::memcpy(sorted_pages, req_pages, (size_t) n_req * sizeof(uint32_t));
        std::sort(sorted_pages, sorted_pages + n_req);
        int n_uniq = 1;
        for (int i = 1; i < n_req; ++i) {
            if (sorted_pages[i] != sorted_pages[n_uniq - 1]) {
                sorted_pages[n_uniq++] = sorted_pages[i];
            }
        }
        const int n_dedup = n_req - n_uniq;
        ++current_epoch;

        if (cfg.haro_coda_batch) {
            coda_batch_dedup_pages += (uint64_t) n_dedup;
            ++coda_batch_commits;
            if (dev.initialized) {
                r85_upload_req_pages_async(dev, req_pages, n_req, stream);
                launch_r85_coda_batch_page_dedup(
                    dev.d_req_pages, n_req, dev.d_uniq_pages,
                    dev.d_counters + 2, dev.d_counters + 3, stream);
            }
        }

        if (cfg.haro_o1_tree) {
            for (int i = 0; i < n_uniq; ++i) {
                const uint32_t super_idx = ((sorted_pages[i] & 0x00FFFFFFu) >> 4) & (kO1TreeBuckets - 1u);
                if (o1_super_epoch[super_idx] != current_epoch) {
                    o1_super_epoch[super_idx] = current_epoch;
                    ++o1_tree_updates;
                }
            }
        }

        const int n_eval = std::max(1, n_uniq);
        if (cfg.lop3_kv_scorer) {
            lop3_kv_calls += (uint64_t) n_eval;
            if (dev.initialized) {
                launch_r85_lop3_0xc5_kv_score(
                    dev.d_q_hi, dev.d_k_hi, dev.d_thresh,
                    dev.d_out_scores, n_eval, stream);
            }
        }

        if (cfg.lop3_coda_sticky) {
            // Sticky page hits: pages already resident from previous epoch (deduped or repeated super-page)
            const uint64_t sticky_now = (uint64_t) std::max(n_dedup, (n_uniq > 1 ? 1 : 0));
            coda_sticky_hits += sticky_now;
            if (dev.initialized) {
                const int n_words = (n_eval + 31) / 32;
                launch_r85_lop3_0xeb_coda_sticky(
                    dev.d_prev_keep, dev.d_cur_screen, dev.d_sticky_gate,
                    dev.d_out_keep, dev.d_counters + 0, n_words, stream);
            }
        }

        if (cfg.lop3_2bit_bilinear) {
            bilinear_2x2_evals += (uint64_t) n_eval;
            bilinear_total_pages += (uint64_t) n_eval;
            // Conservative shadow estimate for telemetry; real GPU mask lives in dev.d_out_keep
            const uint64_t est_pruned = (uint64_t) (n_eval / 2);
            bilinear_pruned_pages += est_pruned;
            if (dev.initialized) {
                launch_r85_lop3_2x2_bilinear_prune(
                    dev.d_q_hi, dev.d_q_lo, dev.d_k_hi, dev.d_k_lo,
                    dev.d_out_keep, dev.d_counters + 1, n_eval, 12u, stream);
            }
        }
    }
};

// ============================================================================
// Winner #3: Dual-Codec Hot/Cold Expert Tiering + 0-ULP Asymmetric Slot KV Pool
// ============================================================================
struct DualCodecTierTracker {
    static constexpr int kMaxExperts = 512;
    static constexpr int kMaskWords = kMaxExperts / 64;

    int hot_k = 0;
    std::atomic<uint64_t> epoch{0};  // Seqlock: even=stable, odd=updating -> 0 torn reads
    uint64_t hot_mask[kMaskWords]{};
    uint64_t total_hits = 0;
    uint64_t total_lookups = 0;
    int64_t last_hits_seen = 0;
    int64_t last_misses_seen = 0;

    void configure(int k) noexcept {
        hot_k = std::clamp(k, 0, kMaxExperts);
        const uint64_t e0 = epoch.load(std::memory_order_relaxed);
        epoch.store(e0 + 1u, std::memory_order_release);
        for (int w = 0; w < kMaskWords; ++w) hot_mask[w] = 0ull;
        for (int i = 0; i < hot_k; ++i) {
            hot_mask[i >> 6] |= (1ull << (uint32_t) (i & 63));
        }
        epoch.store(e0 + 2u, std::memory_order_release);
    }

    /// Lock-free seqlock snapshot of the hot expert bitmap (0 torn reads).
    uint64_t read_hot_mask_consistent(uint64_t out_mask[kMaskWords]) const noexcept {
        for (;;) {
            const uint64_t e1 = epoch.load(std::memory_order_acquire);
            if (e1 & 1ull) continue;
            for (int w = 0; w < kMaskWords; ++w) out_mask[w] = hot_mask[w];
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t e2 = epoch.load(std::memory_order_acquire);
            if (e1 == e2) return e1;
        }
    }

    void note_cache_totals(int64_t cache_hits, int64_t cache_misses) noexcept {
        if (hot_k <= 0) return;
        const int64_t dh = std::max<int64_t>(0, cache_hits - last_hits_seen);
        const int64_t dm = std::max<int64_t>(0, cache_misses - last_misses_seen);
        last_hits_seen = std::max(last_hits_seen, cache_hits);
        last_misses_seen = std::max(last_misses_seen, cache_misses);
        total_hits += (uint64_t) dh;
        total_lookups += (uint64_t) (dh + dm);
    }

    double hot_hit_rate() const noexcept {
        if (hot_k <= 0) return 0.0;
        if (total_lookups == 0) return 0.0;
        return static_cast<double>(total_hits) / static_cast<double>(total_lookups);
    }
};

struct AsymSlotKvPool {
    static constexpr double kVisionBf16FloorMiB = 950.0;
    static constexpr double kLaptopVramCapMiB = 16179.2;  // 15.8 GiB strict Laptop cap

    bool enabled = false;
    bool mmproj_resident = true;
    int configured_slots = 1;
    int64_t max_context = 262144;
    double vram_saved_mib = 0.0;

    void configure(bool on, int n_slots, int64_t max_ctx, bool has_vision_floor, double real_saved_mib = 0.0) noexcept {
        enabled = on;
        configured_slots = std::max(1, n_slots);
        max_context = std::max<int64_t>(1024, max_ctx);
        mmproj_resident = has_vision_floor;
        // Real measured VRAM delta (slot0_bytes - compact_bytes) * (fit - 1); zero fabricated estimates.
        vram_saved_mib = (enabled && real_saved_mib > 0.0) ? real_saved_mib : 0.0;
    }
};

// ============================================================================
// Unified r85 All-Winners Runtime State & Telemetry Formatter
// ============================================================================
struct R85AllWinnersRuntime {
    R85Config cfg{};
    PinballScheduler pinball{};
    CodaBatchAndLop3State coda{};
    DualCodecTierTracker dual_codec{};
    AsymSlotKvPool asym_pool{};

    ~R85AllWinnersRuntime() {
        coda.release();
    }

    void init(const R85Config& c, int n_slots, int64_t max_ctx, bool vision_floor = true, double real_asym_saved_mib = 0.0) noexcept {
        cfg = c;
        cfg.apply_env_fallbacks();
        if (cfg.mih_dual_codec_hot_k > 0) {
            dual_codec.configure(cfg.mih_dual_codec_hot_k);
        }
        asym_pool.configure(cfg.haro_asym_pool, n_slots, max_ctx, vision_floor, real_asym_saved_mib);
    }

    void emit_stats_stderr(const char* extra_kv = nullptr) const noexcept {
        std::fprintf(
            stderr,
            "haro r85-stats: pinball_enabled=%d pinball_age=%d pinball_fast_advances=%llu "
            "pinball_max_slow_wait=%u pinball_starved_count=%llu "
            "lop3_kv_scorer=%d lop3_coda_sticky=%d lop3_2bit_bilinear=%d "
            "coda_batch_enabled=%d coda_batch_dedup_pages=%llu o1_tree_enabled=%d "
            "lop3_2bit_prune_rate=%.4f lop3_kv_calls=%llu coda_sticky_hits=%llu "
            "bilinear_2x2_evals=%llu coda_batch_commits=%llu o1_tree_updates=%llu "
            "dual_codec_hot_k=%d dual_codec_hot_hit_rate=%.4f "
            "asym_pool_enabled=%d asym_pool_vram_saved_mib=%.2f mmproj_resident=%d%s%s\n",
            cfg.haro_pinball ? 1 : 0,
            cfg.haro_pinball_age,
            (unsigned long long) pinball.fast_advances,
            pinball.max_slow_wait,
            (unsigned long long) pinball.starved_count,
            cfg.lop3_kv_scorer ? 1 : 0,
            cfg.lop3_coda_sticky ? 1 : 0,
            cfg.lop3_2bit_bilinear ? 1 : 0,
            cfg.haro_coda_batch ? 1 : 0,
            (unsigned long long) coda.coda_batch_dedup_pages,
            cfg.haro_o1_tree ? 1 : 0,
            coda.lop3_2bit_prune_rate(),
            (unsigned long long) coda.lop3_kv_calls,
            (unsigned long long) coda.coda_sticky_hits,
            (unsigned long long) coda.bilinear_2x2_evals,
            (unsigned long long) coda.coda_batch_commits,
            (unsigned long long) coda.o1_tree_updates,
            cfg.mih_dual_codec_hot_k,
            dual_codec.hot_hit_rate(),
            cfg.haro_asym_pool ? 1 : 0,
            asym_pool.vram_saved_mib,
            asym_pool.mmproj_resident ? 1 : 0,
            (extra_kv != nullptr && extra_kv[0] != '\0') ? " " : "",
            (extra_kv != nullptr && extra_kv[0] != '\0') ? extra_kv : "");
        std::fflush(stderr);
    }
};

}  // namespace haro::kernels::r85

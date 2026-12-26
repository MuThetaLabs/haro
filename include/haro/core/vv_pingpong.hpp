#pragma once
// Phase 3 R3 — Gate 2 & Gate 3: Real 2-Slot Ping-Pong Tiered KV Paging Engine
// Implements:
//   - 2 active VRAM SessionState slots (Slot 0 = ss, Slot 1 = vv_ss1) keeping 100% experts in VRAM at 64K/128K/256K
//   - 2 CUDA-Graph Verifier instances (ver0, ver1) + 2 shared-weight MtpDrafter instances (mtp0, mtp1)
//   - Pinned host RAM session pool (cudaHostAlloc) holding N independent full-context agents (up to 58 @ 64K, 7 @ 1M)
//   - Dirty-Delta D2H save: copies ONLY ~63 MiB running state (GDN+PLE+open SealKV/TQT+LSA+MTP ring)
//     + newly sealed 64-tok blocks [saved_sealed_blocks .. open_block] (skipping 99.9% read-only prefix!)
//   - Async H2D prefetch of next agent into idle VRAM slot on cudaStreamNonBlocking overlapped with active Q-token decode!

#include "haro/core/conversation_snapshot.hpp"
#if defined(HARO_HAVE_DFLASH2)
#include "haro/core/dflash2.hpp"
#endif
#include "haro/core/layer.hpp"
#include "haro/core/mtp.hpp"
#include "haro/core/verify.hpp"
#include "haro/kernels/kv_q4.hpp"
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/kernels/kv_tqt.hpp"
#include "haro/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace haro::vv_pingpong {

struct QsaLayerGeom {
    bool is_tqt = false;
    bool is_sealkv = false;
    int kv_tqt = 0;
    int lsa_rank = 0;
    int64_t n_blocks_cap = 0;     // total blocks in VRAM SessionState
    int64_t lsa_n_pages = 0;
    size_t row_bytes = 0;         // 68 for tqt_kv4, 112 for sealkv_q3
    size_t block_kv_bytes = 0;    // 64 * n_head_kv * row_bytes
    size_t mu_row_bytes = 0;      // n_head_kv * head_dim * 2
    size_t z_row_bytes = 0;       // n_head_kv * lsa_rank * 2
    size_t stage_bytes = 0;       // (kTqtStageTotalRows or kSealStageRows) * n_head_kv * head_dim * 2
    size_t sealed_end_bytes = 0;  // 4 if tqt, else 0
    size_t lsa_p_bytes = 0;       // n_head_kv * head_dim * lsa_rank * 2
    size_t lsa_mean_bytes = 0;    // n_head_kv * head_dim * 2
    size_t lsa_open_bytes = 0;    // kSealStageRows * n_head_kv * head_dim * 2 if tqt && lsa
    size_t idx_tail_bytes = 0;
    size_t idx_dead_bytes = 0;
    size_t idx_pos_bytes = sizeof(int32_t);
};

struct VvGeom {
    size_t gdn_bytes = 0;
    size_t ple_bytes = 0;
    size_t mtp_plane_bytes = 0;
    bool mtp_is_q4 = false;
    bool mtp_is_ring = false;
    // Haro v1.0 Wave 2B: DFlash2 sliding-window KV ring + tags (20.17 MiB on Qwen4)
    int df2_layers = 0;
    size_t df2_kv_bytes = 0;
    size_t df2_tag_bytes = 0;
    int n_qsa = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    std::vector<QsaLayerGeom> qsa;

    bool init(const haro::core::ModelGeometry& g,
              const haro::core::SessionState& ss,
              const haro::core::ModelGeometry& draft_g,
              const haro::core::MtpDrafter* mtp,
              std::string& err,
              int df2_n_layers = 0,
              size_t df2_ring_kv_bytes = 0,
              size_t df2_ring_tag_bytes = 0) {
        haro::core::ConversationStateSizes csz{};
        if (!haro::core::conversation_session_sizes(g, ss, csz, err)) return false;
        gdn_bytes = csz.gdn;
        ple_bytes = csz.ple;
        n_qsa = (int) ss.qsa_alloc;
        n_head_kv = (int) g.n_head_kv;
        head_dim = (int) g.head_dim;
        qsa.resize((size_t) n_qsa);
        const auto s = haro::kernels::qsa_real_shapes();
        for (int j = 0; j < n_qsa; ++j) {
            const auto& st = ss.qsa_states[(size_t) ss.qsa_ord0 + (size_t) j];
            if (st.kv_mode != 0) {
                err = "vv_pingpong requires resident VRAM slots (kv_mode == 0)";
                return false;
            }
            if (st.kv_tqt <= 0 && !st.kv_sealkv_q3) {
                err = "vv_pingpong requires Seal-TQT or SealKV-Q3 KV format";
                return false;
            }
            auto& lg = qsa[(size_t) j];
            lg.is_tqt = st.kv_tqt > 0;
            lg.is_sealkv = st.kv_sealkv_q3;
            lg.kv_tqt = st.kv_tqt;
            lg.lsa_rank = st.lsa_rank;
            lg.n_blocks_cap = haro::kernels::kv_sealkv_n_blocks(st.max_cells);
            lg.lsa_n_pages = st.lsa_n_pages;
            lg.row_bytes = lg.is_tqt
                ? (size_t) haro::kernels::kv_tqt_bytes_per_head(st.kv_tqt, (int) g.head_dim)
                : (size_t) haro::kernels::kv_sealkv_q3_bytes_per_head((int) g.head_dim);
            lg.block_kv_bytes = (size_t) haro::kernels::kSealBlockSize * (size_t) g.n_head_kv * lg.row_bytes;
            const size_t hkd = (size_t) g.n_head_kv * (size_t) g.head_dim;
            lg.mu_row_bytes = hkd * sizeof(uint16_t);
            lg.z_row_bytes = st.lsa_rank > 0 ? ((size_t) g.n_head_kv * (size_t) st.lsa_rank * sizeof(uint16_t)) : 0;
            const size_t stg_rows = lg.is_tqt ? (size_t) haro::kernels::kTqtStageTotalRows
                                              : (size_t) haro::kernels::kSealStageRows;
            lg.stage_bytes = stg_rows * hkd * sizeof(uint16_t);
            lg.sealed_end_bytes = lg.is_tqt ? (size_t) haro::kernels::kTqtCtlInts * sizeof(int32_t) : 0;
            if (st.lsa_rank > 0) {
                lg.lsa_p_bytes = hkd * (size_t) st.lsa_rank * sizeof(uint16_t);
                lg.lsa_mean_bytes = lg.mu_row_bytes;
                lg.lsa_open_bytes = lg.is_tqt ? ((size_t) haro::kernels::kSealStageRows * hkd * sizeof(uint16_t)) : 0;
            }
            lg.idx_tail_bytes = csz.tail;
            lg.idx_dead_bytes = csz.dead;
            lg.idx_pos_bytes = csz.block_pos;
        }
        mtp_plane_bytes = 0;
        if (mtp != nullptr) {
            const auto& ms = mtp->kv_state();
            mtp_is_q4 = ms.kv_q4;
            mtp_is_ring = (ms.kv_mode == 2);
            const size_t cells = (size_t) (mtp_is_ring ? ms.n_slots : ms.n_pages) * (size_t) s.page_size;
            const size_t bph = ms.kv_q4
                ? (size_t) haro::kernels::kv_q4_bytes_per_head((int) draft_g.head_dim)
                : (size_t) draft_g.head_dim * (ms.kv_int8 ? 1u : 2u);
            mtp_plane_bytes = cells * (size_t) draft_g.n_head_kv * bph;
        }
        df2_layers = df2_n_layers;
        df2_kv_bytes = df2_ring_kv_bytes;
        df2_tag_bytes = df2_ring_tag_bytes;
        return true;
    }
};

struct LayerSlabPtrs {
    uint8_t* k_kv = nullptr;
    uint8_t* v_kv = nullptr;
    uint8_t* k_mu = nullptr;
    uint8_t* v_mu = nullptr;
    uint8_t* lsa_z_mu = nullptr;
    uint8_t* stage_k = nullptr;
    uint8_t* stage_v = nullptr;
    uint8_t* sealed_end = nullptr;
    uint8_t* lsa_P = nullptr;
    uint8_t* lsa_mean = nullptr;
    uint8_t* lsa_open = nullptr;
    uint8_t* idx_tail = nullptr;
    uint8_t* idx_dead = nullptr;
    uint8_t* idx_pos = nullptr;
};

struct VvHostSession {
    int id = -1;
    void* slab = nullptr;          // single cudaHostAlloc pinned buffer
    size_t slab_bytes = 0;
    int64_t alloc_blocks = 0;      // max 64-tok blocks allocated in this slab

    // Running state pointers inside slab
    uint8_t* gdn = nullptr;
    uint8_t* ple = nullptr;
    uint8_t* mtp_k = nullptr;
    uint8_t* mtp_v = nullptr;
    uint8_t* df2_k[8] = {};
    uint8_t* df2_v[8] = {};
    uint8_t* df2_tag = nullptr;
    int32_t df2_epoch = 1;
    std::vector<LayerSlabPtrs> layers;

    // Live logical state
    std::vector<int32_t> consumed;
    std::vector<int32_t> generated;
    int32_t ple_prev[2] = {-1, -1};
    std::vector<uint8_t> lsa_ready;
    int32_t next_x = 0;
    int64_t pos = 0;                   // tokens committed in SessionState (== consumed.size())
    int64_t saved_sealed_blocks = 0;   // dirty-delta watermark: blocks [0..saved_sealed_blocks) immutable in host RAM
    int64_t mtp_prompt_len = 0;
    bool has_drafts = false;
    int32_t drafts[16] = {};
    float dprob[16] = {};
    int64_t target_gen = 0;
    bool done = false;

    // Haro v1: per-agent runtime spec & suffix-draft override + rolling stats
    int spec_override = -1;       // -1 = engine default, 0 = no MTP, 2 = spec=2 (1 draft), 4 = spec=4 (3 drafts)
    int suffix_k_override = 0;    // 0 = off, >0 = max prompt-lookup suffix tokens (e.g. 8)
    std::unique_ptr<haro::spec::SuffixDrafter> sfx;
    int64_t mtp_drafted = 0;
    int64_t mtp_accepted = 0;
    int64_t sfx_drafted = 0;
    int64_t sfx_accepted = 0;
    int64_t mtp_windows = 0;
    int64_t sfx_windows = 0;
    int64_t base_windows = 0;

    void reset_draft_stats() {
        mtp_drafted = mtp_accepted = 0;
        sfx_drafted = sfx_accepted = 0;
        mtp_windows = sfx_windows = base_windows = 0;
    }

    void ensure_suffix_synced(size_t max_cap) {
        if (!sfx) {
            sfx = std::make_unique<haro::spec::SuffixDrafter>(3, 64, max_cap);
            if (!consumed.empty()) sfx->append(consumed.data(), consumed.size());
            sfx->append(next_x);
        }
    }

    // Optional lightweight initial running backup (for bit-exact parity reset on parity-checked agents)
    std::vector<uint8_t> init_run_backup;
    std::vector<uint8_t> init_open_blk_backup;
    size_t run_region_bytes = 0;
    int64_t init_pos = 0;
    int32_t init_next_x = 0;
    int32_t init_ple_prev[2] = {-1, -1};
    int64_t init_mtp_prompt_len = 0;
    int32_t init_df2_epoch = 1;
    bool init_has_drafts = false;
    int32_t init_drafts[16] = {};
    float init_dprob[16] = {};
    std::vector<int32_t> init_consumed;
    std::vector<uint8_t> init_lsa_ready;

    static size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

    bool allocate(const VvGeom& vg, int64_t max_blocks_needed, std::string& err) {
        free_slab();
        alloc_blocks = max_blocks_needed;
        size_t off = 0;
        auto reserve = [&](size_t n) -> size_t {
            const size_t at = align64(off);
            off = at + n;
            return at;
        };

        // Pack ALL running state contiguously at the front of the slab (for optional parity backup!)
        const size_t o_gdn = reserve(vg.gdn_bytes);
        const size_t o_ple = reserve(vg.ple_bytes);
        const size_t o_mtpk = reserve(vg.mtp_plane_bytes);
        const size_t o_mtpv = reserve(vg.mtp_plane_bytes);
        size_t o_df2k[8] = {}, o_df2v[8] = {};
        for (int l = 0; l < vg.df2_layers; ++l) {
            o_df2k[l] = reserve(vg.df2_kv_bytes);
            o_df2v[l] = reserve(vg.df2_kv_bytes);
        }
        const size_t o_df2tag = reserve(vg.df2_tag_bytes);
        struct LOff {
            size_t stgk, stgv, se, lp, lm, lo, it, id, ip;
            size_t kkv, vkv, kmu, vmu, zmu;
        };
        std::vector<LOff> loffs((size_t) vg.n_qsa);
        for (int j = 0; j < vg.n_qsa; ++j) {
            const auto& lg = vg.qsa[(size_t) j];
            auto& o = loffs[(size_t) j];
            o.stgk = reserve(lg.stage_bytes);
            o.stgv = reserve(lg.stage_bytes);
            o.se   = reserve(lg.sealed_end_bytes);
            o.lp   = reserve(lg.lsa_p_bytes);
            o.lm   = reserve(lg.lsa_mean_bytes);
            o.lo   = reserve(lg.lsa_open_bytes);
            o.it   = reserve(lg.idx_tail_bytes);
            o.id   = reserve(lg.idx_dead_bytes);
            o.ip   = reserve(lg.idx_pos_bytes);
        }
        run_region_bytes = align64(off);

        // KV prefix arrays per layer
        for (int j = 0; j < vg.n_qsa; ++j) {
            const auto& lg = vg.qsa[(size_t) j];
            auto& o = loffs[(size_t) j];
            o.kkv = reserve((size_t) alloc_blocks * lg.block_kv_bytes);
            o.vkv = reserve((size_t) alloc_blocks * lg.block_kv_bytes);
            o.kmu = reserve((size_t) alloc_blocks * lg.mu_row_bytes);
            o.vmu = reserve((size_t) alloc_blocks * lg.mu_row_bytes);
            o.zmu = reserve((size_t) alloc_blocks * lg.z_row_bytes);
        }
        slab_bytes = align64(off);

        const cudaError_t e = cudaHostAlloc(&slab, slab_bytes, cudaHostAllocDefault);
        if (e != cudaSuccess) {
            slab = nullptr;
            slab_bytes = 0;
            err = std::string("vv_pingpong: cudaHostAlloc failed (") +
                  std::to_string(off >> 20) + " MiB): " + cudaGetErrorString(e);
            return false;
        }
        uint8_t* base = static_cast<uint8_t*>(slab);
        gdn = base + o_gdn;
        ple = base + o_ple;
        mtp_k = vg.mtp_plane_bytes ? (base + o_mtpk) : nullptr;
        mtp_v = vg.mtp_plane_bytes ? (base + o_mtpv) : nullptr;
        for (int l = 0; l < 8; ++l) {
            df2_k[l] = (l < vg.df2_layers && vg.df2_kv_bytes) ? (base + o_df2k[l]) : nullptr;
            df2_v[l] = (l < vg.df2_layers && vg.df2_kv_bytes) ? (base + o_df2v[l]) : nullptr;
        }
        df2_tag = vg.df2_tag_bytes ? (base + o_df2tag) : nullptr;
        layers.resize((size_t) vg.n_qsa);
        lsa_ready.assign((size_t) vg.n_qsa, 0);
        for (int j = 0; j < vg.n_qsa; ++j) {
            const auto& lg = vg.qsa[(size_t) j];
            const auto& o = loffs[(size_t) j];
            auto& p = layers[(size_t) j];
            p.stage_k    = base + o.stgk;
            p.stage_v    = base + o.stgv;
            p.sealed_end = lg.sealed_end_bytes ? (base + o.se) : nullptr;
            p.lsa_P      = lg.lsa_p_bytes ? (base + o.lp) : nullptr;
            p.lsa_mean   = lg.lsa_mean_bytes ? (base + o.lm) : nullptr;
            p.lsa_open   = lg.lsa_open_bytes ? (base + o.lo) : nullptr;
            p.idx_tail   = base + o.it;
            p.idx_dead   = base + o.id;
            p.idx_pos    = base + o.ip;
            p.k_kv       = base + o.kkv;
            p.v_kv       = base + o.vkv;
            p.k_mu       = base + o.kmu;
            p.v_mu       = base + o.vmu;
            p.lsa_z_mu   = lg.z_row_bytes ? (base + o.zmu) : nullptr;
        }
        return true;
    }

    void snapshot_initial_for_parity(const VvGeom& vg) {
        init_pos = pos;
        init_next_x = next_x;
        init_ple_prev[0] = ple_prev[0];
        init_ple_prev[1] = ple_prev[1];
        init_mtp_prompt_len = mtp_prompt_len;
        init_df2_epoch = df2_epoch;
        init_has_drafts = has_drafts;
        std::memcpy(init_drafts, drafts, sizeof(drafts));
        std::memcpy(init_dprob, dprob, sizeof(dprob));
        init_consumed = consumed;
        init_lsa_ready = lsa_ready;
        init_run_backup.resize(run_region_bytes);
        std::memcpy(init_run_backup.data(), slab, run_region_bytes);
        // Also back up the single open block (init_pos / 64) across all QSA layers so dirty-delta D2H
        // sealing that block during a later VV_EXEC run never mutates the initial parity snapshot!
        const int64_t ob = init_pos / haro::kernels::kSealBlockSize;
        size_t ob_bytes = 0;
        for (int j = 0; j < vg.n_qsa; ++j) {
            const auto& lg = vg.qsa[(size_t) j];
            ob_bytes += 2 * lg.block_kv_bytes + 2 * lg.mu_row_bytes + lg.z_row_bytes;
        }
        init_open_blk_backup.resize(ob_bytes);
        uint8_t* dst = init_open_blk_backup.data();
        for (int j = 0; j < vg.n_qsa; ++j) {
            const auto& lg = vg.qsa[(size_t) j];
            const auto& lp = layers[(size_t) j];
            std::memcpy(dst, lp.k_kv + (size_t) ob * lg.block_kv_bytes, lg.block_kv_bytes); dst += lg.block_kv_bytes;
            std::memcpy(dst, lp.v_kv + (size_t) ob * lg.block_kv_bytes, lg.block_kv_bytes); dst += lg.block_kv_bytes;
            std::memcpy(dst, lp.k_mu + (size_t) ob * lg.mu_row_bytes, lg.mu_row_bytes); dst += lg.mu_row_bytes;
            std::memcpy(dst, lp.v_mu + (size_t) ob * lg.mu_row_bytes, lg.mu_row_bytes); dst += lg.mu_row_bytes;
            if (lg.z_row_bytes > 0) {
                std::memcpy(dst, lp.lsa_z_mu + (size_t) ob * lg.z_row_bytes, lg.z_row_bytes); dst += lg.z_row_bytes;
            }
        }
    }

    void reset_to_initial_for_parity(const VvGeom& vg) {
        if (init_run_backup.empty()) return;
        std::memcpy(slab, init_run_backup.data(), run_region_bytes);
        if (!init_open_blk_backup.empty()) {
            const int64_t ob = init_pos / haro::kernels::kSealBlockSize;
            const uint8_t* src = init_open_blk_backup.data();
            for (int j = 0; j < vg.n_qsa; ++j) {
                const auto& lg = vg.qsa[(size_t) j];
                const auto& lp = layers[(size_t) j];
                std::memcpy(lp.k_kv + (size_t) ob * lg.block_kv_bytes, src, lg.block_kv_bytes); src += lg.block_kv_bytes;
                std::memcpy(lp.v_kv + (size_t) ob * lg.block_kv_bytes, src, lg.block_kv_bytes); src += lg.block_kv_bytes;
                std::memcpy(lp.k_mu + (size_t) ob * lg.mu_row_bytes, src, lg.mu_row_bytes); src += lg.mu_row_bytes;
                std::memcpy(lp.v_mu + (size_t) ob * lg.mu_row_bytes, src, lg.mu_row_bytes); src += lg.mu_row_bytes;
                if (lg.z_row_bytes > 0) {
                    std::memcpy(lp.lsa_z_mu + (size_t) ob * lg.z_row_bytes, src, lg.z_row_bytes); src += lg.z_row_bytes;
                }
            }
        }
        pos = init_pos;
        next_x = init_next_x;
        ple_prev[0] = init_ple_prev[0];
        ple_prev[1] = init_ple_prev[1];
        mtp_prompt_len = init_mtp_prompt_len;
        df2_epoch = init_df2_epoch;
        consumed = init_consumed;
        lsa_ready = init_lsa_ready;
        saved_sealed_blocks = init_pos / 64;
        has_drafts = init_has_drafts;
        std::memcpy(drafts, init_drafts, sizeof(drafts));
        std::memcpy(dprob, init_dprob, sizeof(dprob));
        generated.clear();
        done = false;
        sfx.reset();
        reset_draft_stats();
    }

    void free_slab() {
        if (slab != nullptr) {
            cudaFreeHost(slab);
            slab = nullptr;
        }
        slab_bytes = 0;
        alloc_blocks = 0;
    }

    ~VvHostSession() { free_slab(); }
    VvHostSession() = default;
    VvHostSession(const VvHostSession&) = delete;
    VvHostSession& operator=(const VvHostSession&) = delete;
};

struct DmaStats {
    uint64_t bytes_copied = 0;
    uint64_t bytes_skipped_prefix = 0;
};

// Enqueue DIRTY-DELTA D2H from VRAM (slot_ss, slot_mtp) -> pinned host slab (agent) on copy_stream!
// Copies ONLY ~63 MiB running state + blocks [agent.saved_sealed_blocks .. open_block] inclusive!
inline bool enqueue_dirty_d2h_async(const VvGeom& vg,
                                    const haro::core::SessionState& ss,
                                    const haro::core::MtpDrafter* mtp,
                                    VvHostSession& ag,
                                    cudaStream_t cs,
                                    DmaStats& stats,
                                    std::string& err,
                                    const void* df2_ptr = nullptr) {
    stats = {};
    auto cp = [&](void* dst, const void* src, size_t n) -> bool {
        if (!n) return true;
        const cudaError_t e = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, cs);
        if (e != cudaSuccess) {
            err = std::string("vv_pingpong D2H: ") + cudaGetErrorString(e);
            return false;
        }
        stats.bytes_copied += n;
        return true;
    };

    if (!cp(ag.gdn, ss.gdn_state, vg.gdn_bytes)) return false;
    if (!cp(ag.ple, ss.ple.hist, vg.ple_bytes)) return false;
    ag.ple_prev[0] = ss.ple_prev[0];
    ag.ple_prev[1] = ss.ple_prev[1];

    const int64_t open_blk = ag.pos / haro::kernels::kSealBlockSize;
    const int64_t b_start = std::min<int64_t>(ag.saved_sealed_blocks, open_blk);
    const int64_t b_end = std::min<int64_t>(open_blk + 1, ag.alloc_blocks);
    const int64_t nb_copy = std::max<int64_t>(0, b_end - b_start);

    for (int j = 0; j < vg.n_qsa; ++j) {
        const auto& st = ss.qsa_states[(size_t) ss.qsa_ord0 + (size_t) j];
        const auto& lg = vg.qsa[(size_t) j];
        const auto& lp = ag.layers[(size_t) j];
        ag.lsa_ready[(size_t) j] = st.lsa_ready ? 1 : 0;

        const uint8_t* kp = lg.is_tqt ? st.k_q4 : st.k_q3;
        const uint8_t* vp = lg.is_tqt ? st.v_q4 : st.v_q3;

        // Track immutable prefix bytes skipped by dirty-delta D2H!
        if (b_start > 0) {
            stats.bytes_skipped_prefix += (uint64_t) b_start *
                (2 * lg.block_kv_bytes + 2 * lg.mu_row_bytes + lg.z_row_bytes);
        }
        if (nb_copy > 0) {
            const size_t kv_off = (size_t) b_start * lg.block_kv_bytes;
            const size_t kv_n   = (size_t) nb_copy * lg.block_kv_bytes;
            const size_t mu_off = (size_t) b_start * lg.mu_row_bytes;
            const size_t mu_n   = (size_t) nb_copy * lg.mu_row_bytes;
            if (!cp(lp.k_kv + kv_off, kp + kv_off, kv_n)) return false;
            if (!cp(lp.v_kv + kv_off, vp + kv_off, kv_n)) return false;
            if (!cp(lp.k_mu + mu_off, reinterpret_cast<const uint8_t*>(st.k_mu) + mu_off, mu_n)) return false;
            if (!cp(lp.v_mu + mu_off, reinterpret_cast<const uint8_t*>(st.v_mu) + mu_off, mu_n)) return false;
            if (lg.z_row_bytes > 0) {
                const size_t z_off = (size_t) b_start * lg.z_row_bytes;
                const size_t z_n   = (size_t) nb_copy * lg.z_row_bytes;
                if (!cp(lp.lsa_z_mu + z_off, reinterpret_cast<const uint8_t*>(st.lsa_z_mu) + z_off, z_n)) return false;
            }
        }
        if (!cp(lp.stage_k, st.seal_stage_k, lg.stage_bytes)) return false;
        if (!cp(lp.stage_v, st.seal_stage_v, lg.stage_bytes)) return false;
        if (lg.sealed_end_bytes && !cp(lp.sealed_end, st.tqt_sealed_end, lg.sealed_end_bytes)) return false;
        if (lg.lsa_p_bytes && !cp(lp.lsa_P, st.lsa_P, lg.lsa_p_bytes)) return false;
        if (lg.lsa_mean_bytes && !cp(lp.lsa_mean, st.lsa_mean_k, lg.lsa_mean_bytes)) return false;
        if (lg.lsa_open_bytes && !cp(lp.lsa_open, st.lsa_open_k, lg.lsa_open_bytes)) return false;
        if (!cp(lp.idx_tail, st.idx_tail, lg.idx_tail_bytes)) return false;
        if (!cp(lp.idx_dead, st.idx_dead, lg.idx_dead_bytes)) return false;
        if (!cp(lp.idx_pos, st.idx_block_pos, lg.idx_pos_bytes)) return false;
    }

    if (mtp != nullptr && vg.mtp_plane_bytes > 0) {
        const auto& ms = mtp->kv_state();
        const void* mk = vg.mtp_is_q4 ? (const void*) ms.k_q4 : (const void*) ms.k_pool;
        const void* mv = vg.mtp_is_q4 ? (const void*) ms.v_q4 : (const void*) ms.v_pool;
        if (!cp(ag.mtp_k, mk, vg.mtp_plane_bytes)) return false;
        if (!cp(ag.mtp_v, mv, vg.mtp_plane_bytes)) return false;
    }
#if defined(HARO_HAVE_DFLASH2)
    if (df2_ptr != nullptr && vg.df2_layers > 0) {
        const auto* df2 = static_cast<const haro::core::Dflash2Drafter*>(df2_ptr);
        for (int l = 0; l < vg.df2_layers; ++l) {
            if (!cp(ag.df2_k[l], df2->vv_kring(l), vg.df2_kv_bytes)) return false;
            if (!cp(ag.df2_v[l], df2->vv_vring(l), vg.df2_kv_bytes)) return false;
        }
        if (!cp(ag.df2_tag, df2->vv_tag(), vg.df2_tag_bytes)) return false;
        ag.df2_epoch = df2->vv_epoch();
    }
#else
    (void) df2_ptr;
#endif

    // Keep a 2-block safety margin behind open_blk for TQT's 128-row (2x64) double-buffered staging seal lag!
    ag.saved_sealed_blocks = std::max<int64_t>(0, open_blk - 2);
    return true;
}

// Enqueue ASYNC H2D PREFETCH from pinned host slab (agent) -> idle VRAM slot (slot_ss, slot_mtp) on copy_stream!
inline bool enqueue_h2d_prefetch_async(const VvGeom& vg,
                                       const VvHostSession& ag,
                                       haro::core::SessionState& ss,
                                       haro::core::MtpDrafter* mtp,
                                       cudaStream_t cs,
                                       DmaStats& stats,
                                       std::string& err,
                                       void* df2_ptr = nullptr) {
#if defined(HARO_HAVE_DFLASH2)
    // Reject a leased destination before the first copy, including target KV.
    auto* restore_df=vg.df2_layers>0 ? static_cast<haro::core::Dflash2Drafter*>(df2_ptr) : nullptr;
    haro::v096::SideLease::Guard restore_guard;
    if (restore_df) {
        restore_guard=restore_df->lock_for_restore();
        if (!restore_df->vv_idle(err)) return false;
    }
#endif
    stats = {};
    auto cp = [&](void* dst, const void* src, size_t n) -> bool {
        if (!n) return true;
        const cudaError_t e = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, cs);
        if (e != cudaSuccess) {
            err = std::string("vv_pingpong H2D: ") + cudaGetErrorString(e);
            return false;
        }
        stats.bytes_copied += n;
        return true;
    };

    if (!cp(ss.gdn_state, ag.gdn, vg.gdn_bytes)) return false;
    if (!cp(ss.ple.hist, ag.ple, vg.ple_bytes)) return false;
    ss.ple_prev[0] = ag.ple_prev[0];
    ss.ple_prev[1] = ag.ple_prev[1];

    const int64_t open_blk = ag.pos / haro::kernels::kSealBlockSize;
    const int64_t nb = std::min<int64_t>(open_blk + 1, ag.alloc_blocks);

    for (int j = 0; j < vg.n_qsa; ++j) {
        auto& st = ss.qsa_states[(size_t) ss.qsa_ord0 + (size_t) j];
        const auto& lg = vg.qsa[(size_t) j];
        const auto& lp = ag.layers[(size_t) j];
        st.lsa_ready = ag.lsa_ready[(size_t) j] != 0;

        uint8_t* kp = lg.is_tqt ? st.k_q4 : st.k_q3;
        uint8_t* vp = lg.is_tqt ? st.v_q4 : st.v_q3;

        if (nb > 0) {
            const size_t kv_n = (size_t) nb * lg.block_kv_bytes;
            const size_t mu_n = (size_t) nb * lg.mu_row_bytes;
            if (!cp(kp, lp.k_kv, kv_n)) return false;
            if (!cp(vp, lp.v_kv, kv_n)) return false;
            if (!cp(st.k_mu, lp.k_mu, mu_n)) return false;
            if (!cp(st.v_mu, lp.v_mu, mu_n)) return false;
            if (lg.z_row_bytes > 0) {
                const size_t z_n = (size_t) nb * lg.z_row_bytes;
                if (!cp(st.lsa_z_mu, lp.lsa_z_mu, z_n)) return false;
            }
        }
        // Zero mu and z_mu rows strictly past open_blk (matching conversation_state.cpp:seal_zero_past)
        if (nb < lg.n_blocks_cap) {
            const size_t mu_off = (size_t) nb * lg.mu_row_bytes;
            const size_t mu_rem = (size_t) (lg.n_blocks_cap - nb) * lg.mu_row_bytes;
            if (cudaMemsetAsync(reinterpret_cast<uint8_t*>(st.k_mu) + mu_off, 0, mu_rem, cs) != cudaSuccess ||
                cudaMemsetAsync(reinterpret_cast<uint8_t*>(st.v_mu) + mu_off, 0, mu_rem, cs) != cudaSuccess) {
                err = "vv_pingpong H2D: cudaMemsetAsync mu failed";
                return false;
            }
        }
        if (lg.z_row_bytes > 0 && nb < lg.lsa_n_pages) {
            const size_t z_off = (size_t) nb * lg.z_row_bytes;
            const size_t z_rem = (size_t) (lg.lsa_n_pages - nb) * lg.z_row_bytes;
            if (cudaMemsetAsync(reinterpret_cast<uint8_t*>(st.lsa_z_mu) + z_off, 0, z_rem, cs) != cudaSuccess) {
                err = "vv_pingpong H2D: cudaMemsetAsync z_mu failed";
                return false;
            }
        }
        if (!cp(st.seal_stage_k, lp.stage_k, lg.stage_bytes)) return false;
        if (!cp(st.seal_stage_v, lp.stage_v, lg.stage_bytes)) return false;
        if (lg.sealed_end_bytes && !cp(st.tqt_sealed_end, lp.sealed_end, lg.sealed_end_bytes)) return false;
        if (lg.lsa_p_bytes && !cp(st.lsa_P, lp.lsa_P, lg.lsa_p_bytes)) return false;
        if (lg.lsa_mean_bytes && !cp(st.lsa_mean_k, lp.lsa_mean, lg.lsa_mean_bytes)) return false;
        if (lg.lsa_open_bytes && !cp(st.lsa_open_k, lp.lsa_open, lg.lsa_open_bytes)) return false;
        // : Rebuild 1-bit b1 TC page codes + norms asynchronously on H2D restore (0 extra host RAM!).
        if (st.lsa_ready && st.lsa_b1_codes != nullptr && st.lsa_b1_norms != nullptr && nb > 0 && lg.lsa_rank > 0) {
            haro::kernels::lsa_project_pages_from_mu_cuda(
                st.k_mu, st.lsa_P, st.lsa_mean_k, st.lsa_z_mu, 0, nb,
                vg.n_head_kv, vg.head_dim, lg.lsa_rank, cs, st.lsa_b1_codes, st.lsa_b1_norms);
        }
        if (!cp(st.idx_tail, lp.idx_tail, lg.idx_tail_bytes)) return false;
        if (!cp(st.idx_dead, lp.idx_dead, lg.idx_dead_bytes)) return false;
        if (!cp(st.idx_block_pos, lp.idx_pos, lg.idx_pos_bytes)) return false;
    }

    if (mtp != nullptr && vg.mtp_plane_bytes > 0) {
        const auto& ms = mtp->kv_state();
        void* mk = vg.mtp_is_q4 ? (void*) ms.k_q4 : (void*) ms.k_pool;
        void* mv = vg.mtp_is_q4 ? (void*) ms.v_q4 : (void*) ms.v_pool;
        if (!cp(mk, ag.mtp_k, vg.mtp_plane_bytes)) return false;
        if (!cp(mv, ag.mtp_v, vg.mtp_plane_bytes)) return false;
        mtp->set_prompt_len(ag.mtp_prompt_len);
    }
#if defined(HARO_HAVE_DFLASH2)
    if (restore_df) {
        auto restore=[&](void* dst,const void* src,size_t n) {
            if (cp(dst,src,n)) return true;
            restore_df->vv_fail_restore();
            return false;
        };
        for (int l=0;l<vg.df2_layers;++l) {
            if (!restore(restore_df->vv_kring(l),ag.df2_k[l],vg.df2_kv_bytes) ||
                !restore(restore_df->vv_vring(l),ag.df2_v[l],vg.df2_kv_bytes)) return false;
        }
        if (!restore(restore_df->vv_tag(),ag.df2_tag,vg.df2_tag_bytes) ||
            !restore_df->vv_publish_restore(ag.df2_epoch,cs,err)) return false;
    }
#else
    (void) df2_ptr;
#endif
    return true;
}

} // namespace haro::vv_pingpong

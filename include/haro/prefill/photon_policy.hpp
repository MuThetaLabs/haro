// include/haro/prefill/photon_policy.hpp - clean-room PHOTON cold-prefill policy and window map.
//
// Flag-gated (default OFF: HARO_PHOTON_PREFILL=0).  When enabled (HARO_PHOTON_PREFILL=1), compresses the MoE FFN
// sub-block input on the last `layers` transformer layers (default 8 -> L32..39 on 40-layer Qwen4) across contiguous
// unguarded cold-prefill tokens using stride-S pooling, then broadcasts the FFN outputs back to each token before the
// layer's full-resolution hyper-connection write (`gr_write` with per-token `m.inj`).
//
// Invariants preserved by design:
//  - Attention halves (GDN recurrence, QSA projections/KV append/LSA-32/selection/attention), DFlash2 block-input taps,
//    hyper-connection reads/writes, head_guard tokens [0, head_guard), tail_guard tokens [prompt_end - tail_guard, prompt_end),
//    and 100% of decode steps are NEVER compressed.
//  - Pure host C++ (no CUDA headers) so unit tests run with CUDA_VISIBLE_DEVICES=-1.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace haro::prefill {

struct PhotonConfig {
    bool on = false;
    int layers = 8;              ///< number of LAST trunk layers to compress (default 8 -> L32..39)
    int stride = 4;              ///< compression stride S for unguarded tokens (2..16, default 4)
    int tail_guard = 64;         ///< uncompressed tail guard tokens at end of prompt (0..4096, default 64)
    int head_guard = 64;         ///< uncompressed head guard tokens at start of prompt (0..16384, default 64)
    int64_t min_tokens = 2048;   ///< minimum prompt length to activate PHOTON (default 2048)
    bool mean_mode = true;       ///< true = mean-pool window rows; false = pick first token of window
};

inline int photon_parse_int(const char* v, int def, int lo, int hi) {
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return def;
    return (int) std::clamp<long>(x, lo, hi);
}

inline int64_t photon_parse_i64(const char* v, int64_t def, int64_t lo, int64_t hi) {
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0') return def;
    return (int64_t) std::clamp<long long>(x, lo, hi);
}

inline PhotonConfig photon_config_from(const char* env_on, const char* env_layers, const char* env_stride,
                                       const char* env_guard, const char* env_head_guard,
                                       const char* env_min_tokens, const char* env_mode) {
    PhotonConfig c;
    c.on = env_on != nullptr && env_on[0] == '1';
    c.layers = photon_parse_int(env_layers, 8, 0, 128);
    c.stride = photon_parse_int(env_stride, 4, 2, 16);
    c.tail_guard = photon_parse_int(env_guard, 64, 0, 4096);
    c.head_guard = photon_parse_int(env_head_guard, 64, 0, 16384);
    c.min_tokens = photon_parse_i64(env_min_tokens, 2048, 0, 10000000);
    c.mean_mode = !(env_mode != nullptr && std::strcmp(env_mode, "first") == 0);
    return c;
}

inline const PhotonConfig& photon_config() {
    static const PhotonConfig cfg = photon_config_from(
        std::getenv("HARO_PHOTON_PREFILL"),
        std::getenv("HARO_PHOTON_LAYERS"),
        std::getenv("HARO_PHOTON_STRIDE"),
        std::getenv("HARO_PHOTON_GUARD"),
        std::getenv("HARO_PHOTON_HEAD_GUARD"),
        std::getenv("HARO_PHOTON_MIN_TOKENS"),
        std::getenv("HARO_PHOTON_MODE"));
    return cfg;
}

/// Whether layer `l` of an `n_layers`-layer trunk activates PHOTON FFN compression for a prompt ending at `prompt_end`.
inline bool photon_layer_active(const PhotonConfig& cfg, int64_t layer, int64_t n_layers, int64_t prompt_end) {
    if (!cfg.on || cfg.layers <= 0 || cfg.stride < 2) return false;
    if (n_layers <= 0 || layer < 0 || layer >= n_layers) return false;
    if (prompt_end < cfg.min_tokens) return false;
    const int64_t start_layer = std::max<int64_t>(0, n_layers - (int64_t) cfg.layers);
    return layer >= start_layer;
}

/// Upper bound on compressed rows produced for any super-chunk of length `sn` under `cfg`.
inline int64_t photon_max_comp_rows(int64_t sn, const PhotonConfig& cfg) {
    if (sn <= 0) return 0;
    if (!cfg.on || cfg.stride < 2) return sn;
    const int64_t guard_budget = (int64_t) cfg.head_guard + (int64_t) cfg.tail_guard;
    const int64_t unguarded = std::max<int64_t>(0, sn - guard_budget);
    const int64_t comp = std::min<int64_t>(sn, guard_budget) + (unguarded + cfg.stride - 1) / cfg.stride + 2;
    return std::min<int64_t>(sn, comp);
}

struct PhotonWindowMap {
    int64_t n_comp = 0;
    std::vector<int32_t> win_start;    ///< [n_comp] start row index in [0, sn)
    std::vector<int32_t> win_len;      ///< [n_comp] rows in window (1 for guarded, 1..stride for unguarded)
    std::vector<int32_t> tok_to_comp;  ///< [sn] compressed row index in [0, n_comp)
};

/// Partition super-chunk rows `[0, sn)` (at global prompt positions `[super_pos, super_pos + sn)`) into guarded 1:1
/// windows and stride-S compressed windows for unguarded tokens.
inline PhotonWindowMap build_photon_window_map(int64_t super_pos, int64_t sn, int64_t prompt_end,
                                               const PhotonConfig& cfg) {
    PhotonWindowMap m;
    if (sn <= 0) return m;
    m.tok_to_comp.resize((size_t) sn, 0);
    const int64_t tail_start = std::max<int64_t>(0, prompt_end - (int64_t) cfg.tail_guard);
    const int64_t head_end = (int64_t) cfg.head_guard;
    const int stride = std::max(cfg.stride, 1);

    auto is_guarded = [&](int64_t local_r) -> bool {
        const int64_t pos = super_pos + local_r;
        return pos < head_end || pos >= tail_start;
    };

    m.win_start.reserve((size_t) photon_max_comp_rows(sn, cfg));
    m.win_len.reserve((size_t) photon_max_comp_rows(sn, cfg));

    int64_t r = 0;
    while (r < sn) {
        if (is_guarded(r)) {
            const int32_t cid = (int32_t) m.win_start.size();
            m.win_start.push_back((int32_t) r);
            m.win_len.push_back(1);
            m.tok_to_comp[(size_t) r] = cid;
            ++r;
        } else {
            int64_t run_end = r;
            while (run_end < sn && !is_guarded(run_end)) ++run_end;
            while (r < run_end) {
                const int32_t wlen = (int32_t) std::min<int64_t>(stride, run_end - r);
                const int32_t cid = (int32_t) m.win_start.size();
                m.win_start.push_back((int32_t) r);
                m.win_len.push_back(wlen);
                for (int32_t k = 0; k < wlen; ++k) m.tok_to_comp[(size_t) (r + k)] = cid;
                r += wlen;
            }
        }
    }
    m.n_comp = (int64_t) m.win_start.size();
    return m;
}

}  // namespace haro::prefill

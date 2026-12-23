#include "haro/core/conversation_snapshot.hpp"
#include "haro/kernels/kv_sealkv_lsa.hpp"   // SealKV q3 / LSA geometry (seal blocks, stage rows, q3 row bytes)
#include "haro/kernels/kv_tqt.hpp"          // Seal-TQT running-state parking (stage+sink, sealed_end, lsa_open_k)
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "conversation_trace.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <future>
#include <limits>
#include <mutex>

namespace haro::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

bool sync(std::string& error) {
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

bool copy(void* dst, const void* src, size_t bytes, std::string& error, bool queued = false) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    const auto status = conversation_detail::copy_nonblocking(dst, src, bytes, queued);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
    return false;
}

// The session's carve (#216): `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

// ----: SealKV q3 / LSA running state (laptop-haro- -convcache-fix) ----
// Root cause fixed here.  Under --lsa-rank 32 the LSA page index replaces the QSA indexer: the indexer never runs
// (layer.cpp and prefill.cpp gate it on lsa_rank == 0) and kv_plan gives idx_pooled a 2-row stub (layer.cpp:747).'s
// checkpoint_targets still required tokens / idx_block < idx_pooled_rows, i.e. fewer than 8 tokens, so every checkpoint
// and every park failed with "invalid indexer running-state target".  The indexer bound and the restore's write into the
// pooled row (row tokens / 4, past the 2-row stub) now apply only when the indexer runs (lsa_rank == 0).
//
// SealKV's own running state goes into ConversationCheckpoint::seal.  A 64-token block is sealed when its last cell is
// appended (kv_sealkv_lsa.cu: kv_seal_q3_*_kernel): its mu row is written, every one of its 64 cells is quantized again
// against that mu, and its z_mu row is projected.  Until then its cells are provisional (quantized against its mu row,
// 0 unless a rejected draft sealed it) and the FP16 stage holds its exact keys and values.  So a position's state is:
//   * sealed blocks [0, S), S = tokens / 64: final cells, mu and z_mu rows - positional, in the K/V image
//     (conversation_snapshot.cpp's SealKV layout);
//   * the open block S: its 64 cells, its mu rows and its z_mu row, and the whole 128-row stage - running state, here;
//   * the LSA basis P, mean_k and lsa_ready (fitted once per sequence, on the first prompt chunk of >= 64 tokens) - here.
// A restore writes these back and zeroes the mu and z_mu rows past S, as session_zero leaves them for a fresh sequence: an
// append in a later block subtracts that block's mu row, so a stale row there would change its provisional cells.
bool sealkv_park_env_on() {
    static const bool on = [] { const char* v = std::getenv("HARO_SEALKV_PARK"); return v == nullptr || v[0] != '0'; }();
    return on;
}
bool sealkv_state(const QsaState& st) { return !st.splat.enabled && (st.kv_sealkv_q3 || st.lsa_rank > 0 || st.kv_tqt > 0); }
// The indexer runs only without LSA: its pooled rows and the restore's pooled-row write apply only then.
bool indexer_runs(const QsaState& st) {
    // (F1): a Splat-KV layer has no QSA indexer either (kv_plan gives it the 2-row stub, layer.cpp): its own
    // running state goes into ConversationCheckpoint::splat (haro_splat_kv_ckpt_*)
    if (st.splat.enabled) return false;
    return st.lsa_rank <= 0 || !sealkv_park_env_on();
}
bool splat_session(const SessionState& ss) {
    if (!ss.qsa_states) return false;
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (owned(ss, j).splat.enabled) return true;
    return false;
}
// (F1): every owned layer's Splat-KV running state at c.ids.size (the device is synchronized by the caller)
bool splat_save(ConversationCheckpoint& c, const SessionState& ss, size_t layers, std::string& error) {
    c.splat.clear();
    c.page_owners.clear();
    if (!splat_session(ss)) return true;
    std::vector<uint64_t> sizes(layers, 0);
    uint64_t total = 0;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!st.splat.enabled) return fail(error, "Splat-KV settings differ between QSA layers");
        const char* why = nullptr;
        sizes[j] = haro::kernels::haro_splat_kv_ckpt_bytes(st.splat, (int64_t) c.ids.size(), &why);
        if (sizes[j] == 0) return fail(error, why != nullptr ? why : "Splat-KV running state");
        if (sizes[j] > SIZE_MAX - total) return fail(error, "Splat-KV checkpoint too large");
        const auto& x = st.splat;
        c.page_owners.push_back({&ss, x.hot_sink_k, x.hot_sink_v, x.pr_host_pinned,
                                 x.pr_pages_vram, x.pr_cow, x.page_generation});
        total += sizes[j];
    }
    c.splat.resize((size_t) total);
    uint64_t at = 0;
    for (size_t j = 0; j < layers; ++j) {
        const char* why = nullptr;
        if (!haro::kernels::haro_splat_kv_ckpt_save(owned(ss, j).splat, (int64_t) c.ids.size(), c.splat.data() + at,
                                                      sizes[j], &why))
            return fail(error, why != nullptr ? why : "Splat-KV running state");
        at += sizes[j];
    }
    return true;
}
bool splat_check(const ConversationCheckpoint& c, const SessionState& ss, size_t layers, std::string& error) {
    if (!splat_session(ss)) {
        if (!c.splat.empty()) return fail(error, "invalid checkpoint Splat-KV running-state payload");
        return true;
    }
    if (c.page_owners.size() != layers || c.splat.empty())
        return fail(error, "Splat-KV missing layer ownership");
    uint64_t at = 0;
    for (size_t j = 0; j < layers; ++j) {
        const auto& owner = c.page_owners[j];
        const auto& x = owned(ss, j).splat;
        if (owner.session != &ss || !owner.generation || x.page_generation != owner.generation ||
            owner.sink_k != x.hot_sink_k || owner.sink_v != x.hot_sink_v ||
            owner.host_pages != x.pr_host_pinned || owner.device_pages != x.pr_pages_vram ||
            owner.cow_store != x.pr_cow)
            return fail(error, "Splat-KV stale or foreign pages");
        const char* why = nullptr;
        const uint64_t n = at < c.splat.size()
                               ? haro::kernels::haro_splat_kv_ckpt_check(owned(ss, j).splat, (int64_t) c.ids.size(),
                                                                           c.splat.data() + at, c.splat.size() - at, &why)
                               : 0;
        if (n == 0) return fail(error, why != nullptr ? why : "invalid checkpoint Splat-KV running-state payload");
        at += n;
    }
    if (at != c.splat.size()) return fail(error, "invalid checkpoint Splat-KV running-state payload");
    return true;
}
bool splat_restore(const ConversationCheckpoint& c, SessionState& ss, size_t layers, std::string& error) {
    if (!splat_session(ss)) return true;
    uint64_t at = 0;
    for (size_t j = 0; j < layers; ++j) {
        auto& st = ss.qsa_states[(size_t) ss.qsa_ord0 + j].splat;
        const char* why = nullptr;
        const uint64_t n = haro::kernels::haro_splat_kv_ckpt_check(st, (int64_t) c.ids.size(), c.splat.data() + at,
                                                                     c.splat.size() - at, &why);
        if (n == 0 || !haro::kernels::haro_splat_kv_ckpt_restore(st, (int64_t) c.ids.size(), c.splat.data() + at, n, &why))
            return fail(error, why != nullptr ? why : "Splat-KV running state could not be restored");
        at += n;
    }
    return true;
}

struct SealLayout {
    // per owned QSA layer, back to back:
    //   SealKV:   head | k cells | v cells | k mu | v mu | k stage | v stage | z_mu | P | mean_k
    //   Seal-TQT: head | k cells | v cells | k mu | v mu | k stage(+sink) | v stage(+sink) | sealed_end | z_mu | P | mean_k | lsa_open_k
    size_t head = 16, cells = 0, mu = 0, stage = 0, sealed_end = 0, z = 0, p = 0, mean = 0, lsa_open = 0, total = 0;
    int64_t cells_per_page_bytes = 0;   // n_head_kv * page_size * row bytes
};
constexpr uint32_t kSealMagic    = 0x53363152u;   // "R16S" (SealKV q3)
constexpr uint32_t kTqtSealMagic = 0x51543252u;   // "R2TQ" (Seal-TQT4 / Seal-TQT5)
bool seal_layout(const QsaState& st, const ModelGeometry& g, SealLayout& l, std::string& error) {
    l = {};
    if (!st.kv_sealkv_q3 && st.kv_tqt <= 0) {
        error = "conversation snapshot: --lsa-rank without --kv sealkv_q3 is not parked (parks sealkv_q3, with or without LSA)";
        return false;
    }
    const auto s = haro::kernels::qsa_real_shapes();
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim % haro::kernels::QK3_0 != 0 || s.page_size <= 0 ||
        haro::kernels::kSealBlockSize % s.page_size != 0 || st.lsa_rank < 0 || st.lsa_rank > haro::kernels::kLsaMaxRank) {
        error = "conversation snapshot: invalid SealKV geometry";
        return false;
    }
    const uint64_t row = st.kv_tqt > 0 ? haro::kernels::kv_tqt_bytes_per_head(st.kv_tqt, (int) g.head_dim)
                                       : haro::kernels::kv_sealkv_q3_bytes_per_head((int) g.head_dim);
    const uint64_t hkd = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
    const uint64_t stage_rows = st.kv_tqt > 0 ? (uint64_t) haro::kernels::kTqtStageTotalRows
                                              : (uint64_t) haro::kernels::kSealStageRows;
    l.cells_per_page_bytes = (int64_t) ((uint64_t) g.n_head_kv * (uint64_t) s.page_size * row);
    l.cells = (size_t) ((uint64_t) haro::kernels::kSealBlockSize * (uint64_t) g.n_head_kv * row);
    l.mu = (size_t) (hkd * sizeof(uint16_t));
    l.stage = (size_t) (stage_rows * hkd * sizeof(uint16_t));
    if (st.kv_tqt > 0) l.sealed_end = sizeof(int32_t);
    if (st.lsa_rank > 0) {
        l.z = (size_t) ((uint64_t) g.n_head_kv * (uint64_t) st.lsa_rank * sizeof(uint16_t));
        l.p = (size_t) (hkd * (uint64_t) st.lsa_rank * sizeof(uint16_t));
        l.mean = l.mu;
        if (st.kv_tqt > 0) l.lsa_open = (size_t) ((uint64_t) haro::kernels::kSealStageRows * hkd * sizeof(uint16_t));
    }
    l.total = l.head + 2 * l.cells + 2 * l.mu + 2 * l.stage + l.sealed_end + l.z + l.p + l.mean + l.lsa_open;
    return true;
}
// Resident (kv_mode 0) or streamed-with-host-copy (kv_mode 1) SealKV / Seal-TQT: open block cells are identity-indexed.
bool seal_targets(const QsaState& st, std::string& error) {
    if (st.kv_mode != 0 && (st.kv_mode != 1 || !st.host.present())) {
        error = "conversation snapshot: SealKV parking needs a resident K/V (kv_mode 0; not --kv-resident streaming)";
        return false;
    }
    const bool use_host = st.kv_mode != 0;
    if (st.kv_tqt > 0) {
        uint8_t* kp = use_host ? st.host.k_q4 : st.k_q4;
        uint8_t* vp = use_host ? st.host.v_q4 : st.v_q4;
        if (!kp || !vp || !st.k_mu || !st.v_mu || !st.seal_stage_k || !st.seal_stage_v || !st.tqt_sealed_end ||
            st.n_pages <= 0 ||
            (st.lsa_rank > 0 && (!st.lsa_z_mu || !st.lsa_P || !st.lsa_mean_k || !st.lsa_open_k || st.lsa_n_pages <= 0))) {
            error = "conversation snapshot: missing Seal-TQT / LSA running-state buffer";
            return false;
        }
        return true;
    }
    uint8_t* kp = use_host ? st.host.k_q3 : st.k_q3;
    uint8_t* vp = use_host ? st.host.v_q3 : st.v_q3;
    if (!kp || !vp || !st.k_mu || !st.v_mu || !st.seal_stage_k || !st.seal_stage_v || st.n_pages <= 0 ||
        (st.lsa_rank > 0 && (!st.lsa_z_mu || !st.lsa_P || !st.lsa_mean_k || st.lsa_n_pages <= 0))) {
        error = "conversation snapshot: missing SealKV / LSA running-state buffer";
        return false;
    }
    return true;
}
// What block S of a state with `tokens` cells has in its buffers: its cells (bytes; the block may end past the last
// page) and whether its mu row and its z_mu row exist (a block at max_cells has none).
struct SealOpen { int64_t block = 0; size_t cell_off = 0, cell_bytes = 0; bool mu = false, z = false; };
SealOpen seal_open(const QsaState& st, const SealLayout& l, uint64_t tokens) {
    SealOpen o;
    const auto s = haro::kernels::qsa_real_shapes();
    const int64_t pages_per_block = haro::kernels::kSealBlockSize / s.page_size;
    o.block = (int64_t) (tokens / (uint64_t) haro::kernels::kSealBlockSize);
    const int64_t p0 = o.block * pages_per_block;
    const int64_t np = std::max<int64_t>(0, std::min<int64_t>(pages_per_block, st.n_pages - p0));
    o.cell_off = (size_t) (p0 * l.cells_per_page_bytes);
    o.cell_bytes = (size_t) (np * l.cells_per_page_bytes);
    o.mu = o.block < haro::kernels::kv_sealkv_n_blocks(st.max_cells);
    o.z = st.lsa_rank > 0 && o.block < st.lsa_n_pages;
    return o;
}
// One layer's pieces in blob order: (device pointer, offset in the layer's blob, bytes to copy).
struct SealPiece { void* dev; size_t off, bytes; };
std::vector<SealPiece> seal_pieces(const QsaState& st, const ModelGeometry& g, const SealLayout& l, const SealOpen& o) {
    std::vector<SealPiece> v;
    const size_t mu_row = (size_t) o.block * (size_t) g.n_head_kv * (size_t) g.head_dim;
    const size_t z_row = (size_t) o.block * (size_t) g.n_head_kv * (size_t) std::max(st.lsa_rank, 0);
    const bool use_host = st.kv_mode != 0;
    uint8_t* kp = st.kv_tqt > 0 ? (use_host ? st.host.k_q4 : st.k_q4) : (use_host ? st.host.k_q3 : st.k_q3);
    uint8_t* vp = st.kv_tqt > 0 ? (use_host ? st.host.v_q4 : st.v_q4) : (use_host ? st.host.v_q3 : st.v_q3);
    size_t at = l.head;
    v.push_back({kp + o.cell_off, at, o.cell_bytes}); at += l.cells;
    v.push_back({vp + o.cell_off, at, o.cell_bytes}); at += l.cells;
    v.push_back({o.mu ? st.k_mu + mu_row : nullptr, at, o.mu ? l.mu : 0}); at += l.mu;
    v.push_back({o.mu ? st.v_mu + mu_row : nullptr, at, o.mu ? l.mu : 0}); at += l.mu;
    v.push_back({st.seal_stage_k, at, l.stage}); at += l.stage;
    v.push_back({st.seal_stage_v, at, l.stage}); at += l.stage;
    if (l.sealed_end) {
        v.push_back({st.tqt_sealed_end, at, l.sealed_end}); at += l.sealed_end;
    }
    if (st.lsa_rank > 0) {
        v.push_back({o.z ? st.lsa_z_mu + z_row : nullptr, at, o.z ? l.z : 0}); at += l.z;
        v.push_back({st.lsa_P, at, l.p}); at += l.p;
        v.push_back({st.lsa_mean_k, at, l.mean}); at += l.mean;
        if (l.lsa_open) {
            v.push_back({st.lsa_open_k, at, l.lsa_open}); at += l.lsa_open;
        }
    }
    return v;
}
void seal_head_write(uint8_t* h, const QsaState& st, const SealOpen& o) {
    std::memset(h, 0, 16);
    const uint32_t magic = st.kv_tqt > 0 ? kTqtSealMagic : kSealMagic;
    std::memcpy(h, &magic, 4);
    h[4] = st.lsa_ready ? 1 : 0;
    h[5] = st.lsa_rank > 0 ? 1 : 0;
    h[6] = (uint8_t) st.kv_tqt;
    const int64_t b = o.block;
    std::memcpy(h + 8, &b, 8);
}
bool seal_head_check(const uint8_t* h, const QsaState& st, const SealOpen& o) {
    uint32_t m = 0;
    int64_t b = -1;
    std::memcpy(&m, h, 4);
    std::memcpy(&b, h + 8, 8);
    const uint32_t expect = st.kv_tqt > 0 ? kTqtSealMagic : kSealMagic;
    return m == expect && h[4] <= 1 && h[5] == (st.lsa_rank > 0 ? 1 : 0) && h[6] == (uint8_t) st.kv_tqt && b == o.block;
}
// The mu rows (both planes) and the z_mu rows past the open block, zeroed on the legacy stream: ordered before the
// caller's closing device synchronize, and disjoint from every copy of the restore (rows <= S).
bool seal_zero_past(const QsaState& st, const ModelGeometry& g, const SealOpen& o, std::string& error) {
    const int64_t nb = haro::kernels::kv_sealkv_n_blocks(st.max_cells);
    const size_t row = (size_t) g.n_head_kv * (size_t) g.head_dim;   // elements
    cudaError_t e = cudaSuccess;
    if (o.block + 1 < nb) {
        const size_t off = (size_t) (o.block + 1) * row, n = (size_t) (nb - o.block - 1) * row * sizeof(uint16_t);
        e = cudaMemsetAsync(st.k_mu + off, 0, n, nullptr);
        if (e == cudaSuccess) e = cudaMemsetAsync(st.v_mu + off, 0, n, nullptr);
    }
    if (e == cudaSuccess && st.lsa_rank > 0 && o.block + 1 < st.lsa_n_pages) {
        const size_t zr = (size_t) g.n_head_kv * (size_t) st.lsa_rank;
        e = cudaMemsetAsync(st.lsa_z_mu + (size_t) (o.block + 1) * zr, 0,
                            (size_t) (st.lsa_n_pages - o.block - 1) * zr * sizeof(uint16_t), nullptr);
    }
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot SealKV zero: ") + cudaGetErrorString(e);
    return false;
}

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        const auto block = haro::kernels::qsa_real_shapes().idx_block;
        size_t pooled_bytes = 0;
        // the pooled-row bound only where the indexer runs (with LSA it is a 2-row stub nothing reads or writes)
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.max_cells < 0 || tokens > (uint64_t) st.max_cells ||
            (indexer_runs(st) && tokens && tokens / (uint64_t) block >= (uint64_t) std::max<int64_t>(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
        if (sealkv_park_env_on() && st.lsa_rank > 0 && !st.kv_sealkv_q3 && st.kv_tqt <= 0) {   // its open page (lsa_open_k) is not captured
            SealLayout unused;
            (void) seal_layout(st, g, unused, error);   // (always false here: it sets the refusal message)
            return false;
        }
        if (sealkv_state(st) && z.seal && !seal_targets(st, error)) return false;
    }
    return true;
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, std::string& error) {
    // (F1): a Splat-KV session is checkpointed (running state, the pages in place) but never parked: the image
    // below holds the QSA K/V cells, not the Splat-KV page store, sink and ring
    if (splat_session(ss)) return fail(error, "Splat-KV sessions are not parked (checkpoints only)");
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints) {
        if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    }
    return true;
}

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.gdn.size(), c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size(), c.seal.size(),
                     c.splat.size()})
        if (!add(total, n)) return false;
    return true;
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0 || (i != 1 && key[i] == 0)) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}))
        return fail(error, "running-state byte count overflow");
    if (haro_gdn_state_q8()) recurrence = (recurrence / 4) + (recurrence / 256);
    else if (haro_gdn_state_bf16()) recurrence /= 2;
    if (!add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {haro::kernels::NG_HIST, haro::kernels::NG_HC_DIM, sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (haro::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    // r3-keep unified: SealKV-Q3 / Seal-TQT + LSA running state per owned QSA layer.
    // Supports heterogeneous hi_tail layers (e.g. QSA 0..7 Seal-TQT4 + QSA 8..9 SealKV-Q3) using
    // a uniform per-layer stride z.seal = max_j l_j.total (shorter layers zero-padded in c.seal).
    z.seal = 0;
    if (sealkv_park_env_on() && owned_qsa(ss) > 0 && ss.qsa_states) {
        const QsaState& q0 = owned(ss, 0);
        if (q0.kv_sealkv_q3 || q0.kv_tqt > 0) {   // (LSA without SealKV/Seal-TQT: 0 here; checkpoint_targets refuses those states)
            size_t max_seal = 0;
            for (size_t j = 0; j < owned_qsa(ss); ++j) {
                const QsaState& q = owned(ss, j);
                if (!(q.kv_sealkv_q3 || q.kv_tqt > 0) || q.lsa_rank != q0.lsa_rank ||
                    q.max_cells != q0.max_cells)
                    return fail(error, "SealKV / LSA settings differ between QSA layers");
                SealLayout l;
                if (!seal_layout(q, g, l, error)) return false;
                if (l.total > max_seal) max_seal = l.total;
            }
            z.seal = max_seal;
        } else {
            for (size_t j = 1; j < owned_qsa(ss); ++j)
                if (owned(ss, j).kv_sealkv_q3 || owned(ss, j).kv_tqt > 0)
                    return fail(error, "SealKV / LSA settings differ between QSA layers");
        }
    }
    return true;
}

bool conversation_sealkv_park_on() { return sealkv_park_env_on(); }

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    const bool gdn_ok = (c.gdn_dev_override != nullptr && c.gdn_dev_bytes >= z.gdn) || (c.gdn.size() == z.gdn);
    if (!gdn_ok || c.ple.size() != (ss.ple_hist ? z.ple : 0) ||
        c.tails.size() != layers * z.tail || c.dead.size() != layers * z.dead ||
        c.block_pos.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
    if (c.seal.size() != layers * z.seal) return fail(error, "invalid checkpoint SealKV running-state payload");
    if (!splat_check(c, ss, layers, error)) return false;   // (F1)
    if (z.seal) {   // each layer's blob names the open block of these tokens
        for (size_t j = 0; j < layers; ++j) {
            SealLayout l;
            if (!seal_layout(owned(ss, j), g, l, error)) return false;
            if (l.total > z.seal) return fail(error, "SealKV blob size exceeds checkpoint stride");
            if (!seal_head_check(c.seal.data() + j * z.seal, owned(ss, j), seal_open(owned(ss, j), l, c.ids.size())))
                return fail(error, "SealKV running state does not belong to this checkpoint");
        }
    }
    return true;
}

#if defined(HARO_GPU_METAL)
}  // namespace haro::core
namespace haro::metal_engine {
// the running state lives in the Metal decode window (metal/src/engine/window.cpp), not in the session's buffers
bool window_checkpoint_save(haro::core::ConversationCheckpoint& c, const haro::core::SessionState* ss, std::string& error);
bool window_checkpoint_restore(const haro::core::ConversationCheckpoint& c, const haro::core::SessionState* ss, std::string& error);
}  // namespace haro::metal_engine
namespace haro::core {
#endif

namespace {
struct CkptAsync {
    std::mutex mu;
    std::future<cudaError_t> pending;
    const void* dst = nullptr;   // the checkpoint bytes the copy in flight writes
    void* stage = nullptr;
    void* host = nullptr;   // pinned: the DMA lands here, then a plain memcpy (no driver staging beside the decode)
    cudaStream_t stream = nullptr;
    size_t cap = 0;
    int dev = -1;
};
CkptAsync& ckpt_async() { static CkptAsync a; return a; }
std::atomic<void (*)(int)> ckpt_test_hook{nullptr};   // (conversation_checkpoint_test_hook: tests only)
void ckpt_test_point(int point) {
    if (void (*h)(int) = ckpt_test_hook.load(std::memory_order_acquire)) h(point);
}
// HARO_CKPT_VRAM_SLOTS=N (with HARO_CKPT_ASYNC): the last N saved GDN states stay in VRAM (allocated only while
// more than 1.5 GB stays free); a restore of a checkpoint whose tag a slot holds copies device to device.
struct VramSlot { void* p = nullptr; size_t n = 0; uint64_t tag = 0, used = 0; int dev = -1; };
struct VramSlots { std::vector<VramSlot> s; uint64_t clock = 0, next_tag = 0; };
VramSlots& vram_slots() { static VramSlots v; return v; }
int vram_slots_n() {
    static const int n = [] { const char* v = std::getenv("HARO_CKPT_VRAM_SLOTS"); return v ? std::max(0, std::min(16, std::atoi(v))) : 0; }();
    return n;
}
// a slot for `n` bytes on `dev`: a free one, a new one if VRAM allows, else the least recently used (nullptr: none)
VramSlot* vram_slot_for(size_t n, int dev) {
    VramSlots& v = vram_slots();
    VramSlot* best = nullptr;
    for (VramSlot& x : v.s)
        if (x.dev == dev && x.n == n && (best == nullptr || x.used < best->used)) best = &x;
    if ((int) v.s.size() < vram_slots_n()) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > n + ((size_t) 3 << 29)) {
            VramSlot x;
            if (cudaMalloc(&x.p, n) == cudaSuccess) { x.n = n; x.dev = dev; v.s.push_back(x); return &v.s.back(); }
        }
        (void) cudaGetLastError();
    }
    return best;
}
bool ckpt_async_on() {
#if defined(HARO_USE_HIP) || defined(HARO_HIP_GFX906) || defined(HARO_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("HARO_CKPT_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
#endif
}
// HARO_CKPT_GATHER=1 (CUDA, opt-in): the small running-state vectors (ple, then each layer's indexer tail, dead row
// and block position: 1 + 3 x layers pieces) are gathered device to device into one buffer, allocated once, and
// fetched with ONE copy into a pinned buffer, then copied into the vectors.  A small D2H copy issued while the
// checkpoint DMA (HARO_CKPT_ASYNC) is in flight waits behind the 4 MiB piece on the copy engine: one such wait
// instead of 37.  The same bytes in the same places.  One set of buffers: the mutex serializes the saves a layer
// split runs on one thread per stage (HARO_CKPT_THREADS), which otherwise gather through the same buffer.
struct CkptGather { std::mutex mu; void* stage = nullptr; void* host = nullptr; size_t cap = 0; int dev = -1; };
CkptGather& ckpt_gather() { static CkptGather a; return a; }
bool ckpt_gather_on() {
#if defined(HARO_USE_HIP) || defined(HARO_HIP_GFX906) || defined(HARO_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("HARO_CKPT_GATHER"); return v != nullptr && v[0] == '1'; }();
    return on;
#endif
}
// 1: the vectors are filled; 0: no buffers (the caller copies them one by one); -1: a copy failed (`error` set)
int ckpt_gather_small(ConversationCheckpoint& c, const SessionState& ss, const ConversationStateSizes& z,
                      size_t layers, std::string& error) {
    const size_t ple = c.ple.size(), tails = c.tails.size(), dead = c.dead.size(), block_pos = c.block_pos.size();
    const size_t total = ple + tails + dead + block_pos;
    if (total == 0) return 1;
    CkptGather& a = ckpt_gather();
    std::lock_guard<std::mutex> lk(a.mu);
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (a.stage != nullptr && (a.cap < total || a.dev != dev)) {
        const int cur = dev;
        (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host); (void) cudaSetDevice(cur);
        a.stage = a.host = nullptr; a.cap = 0;
    }
    if (a.stage == nullptr) {
        if (cudaMalloc(&a.stage, total) == cudaSuccess && cudaMallocHost(&a.host, total) == cudaSuccess) { a.cap = total; a.dev = dev; }
        else { if (a.stage) (void) cudaFree(a.stage); if (a.host) (void) cudaFreeHost(a.host); a.stage = a.host = nullptr; }
        (void) cudaGetLastError();
        if (a.stage == nullptr) return 0;
    }
    // the pieces in the vectors' order, queued on the private stream (in order), then the one copy to the host
    uint8_t* s = (uint8_t*) a.stage;
    if (!copy(s, ss.ple_hist, ple, error, true)) return -1;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!copy(s + ple + j * z.tail, st.idx_tail, z.tail, error, true) ||
            !copy(s + ple + tails + j * z.dead, st.idx_dead, z.dead, error, true) ||
            !copy(s + ple + tails + dead + j * z.block_pos, st.idx_block_pos, z.block_pos, error, true)) return -1;
    }
    if (!copy(a.host, a.stage, total, error)) return -1;
    const uint8_t* h = (const uint8_t*) a.host;
    if (ple) std::memcpy(c.ple.data(), h, ple);
    if (tails) std::memcpy(c.tails.data(), h + ple, tails);
    if (dead) std::memcpy(c.dead.data(), h + ple + tails, dead);
    if (block_pos) std::memcpy(c.block_pos.data(), h + ple + tails + dead, block_pos);
    return 1;
}
// the copy in flight (all of them: only == nullptr; else only the one writing `only`) has landed; the caller holds a.mu
void join_locked(CkptAsync& a, const void* only) {
    if (a.pending.valid() && (only == nullptr || only == a.dst)) {
        const cudaError_t e = a.pending.get();
        if (e != cudaSuccess) std::fprintf(stderr, "haro: HARO_CKPT_ASYNC: a checkpoint copy failed (%s)\n", cudaGetErrorString(e));
    }
}
}  // namespace

void conversation_checkpoint_test_hook(void (*hook)(int point)) { ckpt_test_hook.store(hook, std::memory_order_release); }

void conversation_checkpoint_join(const void* only) {
    CkptAsync& a = ckpt_async();
    std::lock_guard<std::mutex> lk(a.mu);
    join_locked(a, only);
}

namespace {
// each owned SealKV layer's open block, stage and LSA basis into c.seal (synchronous copies; a few hundred KiB)
bool seal_save(ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, const ConversationStateSizes& z,
               size_t layers, std::string& error) {
    c.seal.resize(layers * z.seal);
    if (!z.seal) return true;
    std::fill(c.seal.begin(), c.seal.end(), (uint8_t) 0);   // a block past the last page leaves its bytes 0
    for (size_t j = 0; j < layers; ++j) {
        const QsaState& st = owned(ss, j);
        SealLayout l;
        if (!seal_layout(st, g, l, error)) return false;
        if (l.total > z.seal) return fail(error, "SealKV blob size exceeds checkpoint stride");
        const SealOpen o = seal_open(st, l, c.ids.size());
        uint8_t* blob = c.seal.data() + j * z.seal;
        for (const SealPiece& p : seal_pieces(st, g, l, o))
            if (!copy(blob + p.off, p.dev, p.bytes, error)) return false;
        seal_head_write(blob, st, o);
    }
    return true;
}
// c.seal back into each owned layer, then the mu / z_mu rows past the open block zeroed (the caller synchronizes)
bool seal_restore(const ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g,
                  const ConversationStateSizes& z, std::string& error) {
    if (!z.seal) return true;
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const QsaState& st = owned(ss, j);
        SealLayout l;
        if (!seal_layout(st, g, l, error)) return false;
        if (l.total > z.seal) return fail(error, "SealKV blob size exceeds checkpoint stride");
        const SealOpen o = seal_open(st, l, c.ids.size());
        const uint8_t* blob = c.seal.data() + j * z.seal;
        for (const SealPiece& p : seal_pieces(st, g, l, o))
            if (!copy(p.dev, blob + p.off, p.bytes, error)) return false;
        st.lsa_ready = blob[4] != 0;
        if (!seal_zero_past(st, g, o, error)) return false;
    }
    return true;
}
// the same running state from one session's layers into another's, device to device (conversation_checkpoint_copy)
bool seal_copy(const SessionState& from, SessionState& to, size_t tokens, const ModelGeometry& g,
               const ConversationStateSizes& z, std::string& error, bool queued) {
    if (!z.seal) return true;
    for (size_t j = 0; j < owned_qsa(from); ++j) {
        const QsaState& a = owned(from, j);
        const QsaState& b = owned(to, j);
        SealLayout la, lb;
        if (!seal_layout(a, g, la, error) || !seal_layout(b, g, lb, error)) return false;
        const SealOpen oa = seal_open(a, la, tokens), ob = seal_open(b, lb, tokens);
        const auto pa = seal_pieces(a, g, la, oa), pb = seal_pieces(b, g, lb, ob);
        if (la.total != lb.total || pa.size() != pb.size() || a.max_cells != b.max_cells || a.n_pages != b.n_pages)
            return fail(error, "direct SealKV copy between differently sized states");
        for (size_t i = 0; i < pa.size(); ++i)
            if (!copy(pb[i].dev, pa[i].dev, std::min(pa[i].bytes, pb[i].bytes), error, queued)) return false;
        b.lsa_ready = a.lsa_ready;
        if (!seal_zero_past(b, g, ob, error)) return false;
    }
    return true;
}

// conversation_checkpoint_save; `staged` (HARO_CKPT_ASYNC): the GDN bytes land in `c.gdn` on the background thread
// after this returns (conversation_checkpoint_join waits for them)
bool checkpoint_save(ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error,
                     bool& staged) {
    staged = false;
    const auto j0 = std::chrono::steady_clock::now();
    conversation_checkpoint_join(nullptr);   // (the staging buffer is reused)
    if (std::getenv("HARO_PARK_TRACE")) std::fprintf(stderr, "haro parktrace: save join %.2f ms\n",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - j0).count());
#if defined(HARO_GPU_METAL)
    (void) g;
    return haro::metal_engine::window_checkpoint_save(c, &ss, error);
#endif
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    static const bool atr = std::getenv("HARO_PARK_TRACE") != nullptr;
    const bool gdn_vram_direct = (c.gdn_dev_override != nullptr && c.gdn_dev_bytes >= z.gdn);
    const bool ready = gdn_vram_direct || (c.gdn.size() == z.gdn);   // (a pooled checkpoint's pages are in; a fresh vector faults them all)
    const auto r0 = std::chrono::steady_clock::now();
    const long rf0 = atr ? conversation_trace::thread_minflt() : 0;
    if (!gdn_vram_direct) c.gdn.resize(z.gdn);
    c.ple.resize(ss.ple_hist ? z.ple : 0);
    c.tails.resize(layers * z.tail); c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.block_pos);
    if (atr) std::fprintf(stderr, "haro parktrace: save vectors %s, resize %.2f ms, %ld faults, gdn %zu MB at %p (%s)\n",
        gdn_vram_direct ? "vram-d2d" : (ready ? "ready" : "fresh"),
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count(),
        conversation_trace::thread_minflt() - rf0, (gdn_vram_direct ? z.gdn : c.gdn.size()) >> 20,
        gdn_vram_direct ? c.gdn_dev_override : (const void*) c.gdn.data(),
        gdn_vram_direct ? "vram" : conversation_trace::where(c.gdn.data()));
    if (gdn_vram_direct) {
        c.dev_tag = 0;
        if (!copy(c.gdn_dev_override, ss.gdn_state, z.gdn, error)) return false;
    } else {
    if (ckpt_async_on() && c.gdn.size() >= ((size_t) 1 << 20)) {
        CkptAsync& a = ckpt_async();
        // #6075: one owner from here to the launch.  The staging buffer, its pinned twin, the stream and the VRAM slots
        // are one set for the process, and a layer split saves its stages' parts on several threads: a save that resized
        // or refilled the set between its join and its launch freed or overwrote what another stage's copy was about to
        // read ("invalid resource handle", then a crash).  Under the lock the copy in flight lands first, then the set
        // is resized, filled and handed to the new copy; the background copy itself takes no lock.
        std::lock_guard<std::mutex> lk(a.mu);
        join_locked(a, nullptr);
        ckpt_test_point(1);
        int dev = 0;
        (void) cudaGetDevice(&dev);
        if (a.stage != nullptr && (a.cap < c.gdn.size() || a.dev != dev)) {
            const int cur = dev;
            (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host);
            (void) cudaStreamDestroy(a.stream); (void) cudaSetDevice(cur);
            a.stage = a.host = nullptr; a.stream = nullptr; a.cap = 0;
        }
        if (a.stage == nullptr) {
            if (cudaMalloc(&a.stage, c.gdn.size()) == cudaSuccess && cudaMallocHost(&a.host, c.gdn.size()) == cudaSuccess &&
                cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) == cudaSuccess) { a.cap = c.gdn.size(); a.dev = dev; }
            else { if (a.stage) (void) cudaFree(a.stage); if (a.host) (void) cudaFreeHost(a.host); a.stage = a.host = nullptr; }
        }
        (void) cudaGetLastError();
        const auto q0 = std::chrono::steady_clock::now();
        VramSlot* slot = vram_slots_n() > 0 ? vram_slot_for(c.gdn.size(), dev) : nullptr;
        if (slot != nullptr) slot->tag = 0;   // (being rewritten)
        void* dsrc = slot != nullptr ? slot->p : a.stage;
        c.dev_tag = 0;
        // (a VRAM slot without the pinned buffer and stream - their allocation failed - has nowhere to copy to: plain copy)
        if (dsrc != nullptr && a.host != nullptr && a.stream != nullptr &&
            copy(dsrc, ss.gdn_state, c.gdn.size(), error)) {   // device to device: fast
            const auto q1 = std::chrono::steady_clock::now();
            if (slot != nullptr) {
                VramSlots& v = vram_slots();
                slot->tag = c.dev_tag = ++v.next_tag;
                slot->used = ++v.clock;
            }
            uint8_t* dst = c.gdn.data();
            const size_t n = c.gdn.size();
            void* host = a.host;
            const uint8_t* stage = (const uint8_t*) dsrc;
            cudaStream_t st = a.stream;
            if (atr) std::fprintf(stderr, "haro parktrace: async ckpt d2d %.2f ms\n",
                std::chrono::duration<double, std::milli>(q1 - q0).count());
            ckpt_test_point(3);
            // the DMA in 4 MiB pieces, one in flight: a D2H copy queues behind the one before it on the copy engine, and
            // the decode's own small reads would otherwise wait for the whole 100+ MB at the link's ~1.6 GB/s
            a.dst = dst;
            a.pending = std::async(std::launch::async, [dst, host, stage, n, st, dev] {
                conversation_detail::background_thread_placement();
                (void) cudaSetDevice(dev);
                ckpt_test_point(2);
                cudaEvent_t done = nullptr;
                cudaError_t e = cudaEventCreateWithFlags(&done, cudaEventDisableTiming | cudaEventBlockingSync);
                constexpr size_t PIECE = (size_t) 4 << 20;
                for (size_t o = 0; e == cudaSuccess && o < n; o += PIECE) {
                    const size_t k = std::min(PIECE, n - o);
                    e = cudaMemcpyAsync((uint8_t*) host + o, stage + o, k, cudaMemcpyDeviceToHost, st);
                    if (e == cudaSuccess) e = cudaEventRecord(done, st);
                    if (e == cudaSuccess) e = cudaEventSynchronize(done);
                    if (e == cudaSuccess) std::memcpy(dst + o, (const uint8_t*) host + o, k);
                }
                if (done) (void) cudaEventDestroy(done);
                return e;
            });
            staged = true;
        }
    }
    if (!staged && !copy(c.gdn.data(), ss.gdn_state, c.gdn.size(), error)) return false;
    }
    const auto s0 = std::chrono::steady_clock::now();
    const bool ok = [&] {
        // HARO_CKPT_GATHER=1: the small vectors through one device gather and one copy (else one copy each)
        if (ckpt_gather_on()) {
            const int r = ckpt_gather_small(c, ss, z, layers, error);
            if (r != 0) return r > 0;
        }
        if (!copy(c.ple.data(), ss.ple_hist, c.ple.size(), error)) return false;
        for (size_t j = 0; j < layers; ++j) {
            const auto& st = owned(ss, j);
            if (!copy(c.tails.data() + j * z.tail, st.idx_tail, z.tail, error) ||
                !copy(c.dead.data() + j * z.dead, st.idx_dead, z.dead, error) ||
                !copy(c.block_pos.data() + j * z.block_pos, st.idx_block_pos, z.block_pos, error)) return false;
        }
        return true;
    }();
    if (atr) std::fprintf(stderr, "haro parktrace: save small copies %.2f ms\n",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
    return ok && seal_save(c, ss, g, z, layers, error) && splat_save(c, ss, layers, error);   // (F1: Splat-KV)
}
}  // namespace

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
    bool staged = false;
    return checkpoint_save(c, ss, g, error, staged);
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error) {
#if defined(HARO_GPU_METAL)
    conversation_checkpoint_join(c.gdn.data());
    (void) g;
    if (!haro::metal_engine::window_checkpoint_restore(c, &ss, error)) return false;
    ss.ple_prev[0] = c.ids.size() >= 2 ? c.ids[c.ids.size() - 2] : -1;
    ss.ple_prev[1] = c.ids.size() >= 1 ? c.ids[c.ids.size() - 1] : -1;
    return true;
#endif
    if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (!sync(error)) return false;   // the copies below no longer ride the legacy stream's implicit ordering
    bool from_slot = false;
    if (c.gdn_dev_override != nullptr && c.gdn_dev_bytes >= z.gdn) {
        if (!copy(ss.gdn_state, c.gdn_dev_override, z.gdn, error)) return false;
        from_slot = true;
    } else if (c.dev_tag != 0) {
        // HARO_CKPT_VRAM_SLOTS (#6075): looked up and read under the lock a save holds while it takes or refills a slot
        CkptAsync& a = ckpt_async();
        std::lock_guard<std::mutex> lk(a.mu);
        int dev = 0;
        (void) cudaGetDevice(&dev);
        for (VramSlot& x : vram_slots().s)
            if (x.tag == c.dev_tag && x.dev == dev && x.n == c.gdn.size()) {
                x.used = ++vram_slots().clock;
                if (!copy(ss.gdn_state, x.p, c.gdn.size(), error)) return false;
                from_slot = true;
                break;
            }
    }
    if (!from_slot) {
        conversation_checkpoint_join(c.gdn.data());
        if (!copy(ss.gdn_state, c.gdn.data(), c.gdn.size(), error)) return false;
    }
    if (!copy(ss.ple_hist, c.ple.data(), c.ple.size(), error)) return false;
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        if (!copy(st.idx_tail, c.tails.data() + j * z.tail, z.tail, error) ||
            !copy(st.idx_dead, c.dead.data() + j * z.dead, z.dead, error) ||
            !copy(st.idx_block_pos, c.block_pos.data() + j * z.block_pos, z.block_pos, error)) return false;
        if (!c.ids.empty() && indexer_runs(st)) {   // no pooled row to write when LSA replaces the indexer
            const size_t row = c.ids.size() / haro::kernels::qsa_real_shapes().idx_block;
            if (!copy(st.idx_pooled + row * g.idx_key_dim, c.dead.data() + j * z.dead, z.dead, error)) return false;
        }
    }
    if (!seal_restore(c, ss, g, z, error)) return false;
    if (!splat_restore(c, ss, owned_qsa(ss), error)) return false;   // (F1)
    const size_t tokens = c.ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
    return sync(error);
}

bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued) {
    // conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) without the host image, for two
    // sessions carved alike on the same device (a stage's own session and its batch slots): the same bytes into
    // the same places, through copy() like the restore (the private non-blocking stream, complete on return unless
    // `queued`: then the caller synchronizes the device).
    ConversationStateSizes zf, zt;
    if (!checkpoint_targets(from, g, ids.size(), zf, error) || !checkpoint_targets(to, g, ids.size(), zt, error))
        return false;
    if (zf.gdn != zt.gdn || zf.tail != zt.tail || zf.dead != zt.dead || zf.block_pos != zt.block_pos ||
        zf.seal != zt.seal ||
        owned_qsa(from) != owned_qsa(to) || (from.ple_hist != nullptr) != (to.ple_hist != nullptr))
        return fail(error, "direct copy between differently carved sessions");
    auto acopy = [&](void* dst, const void* src, size_t bytes) { return copy(dst, src, bytes, error, queued); };
    if (!acopy(to.gdn_state, from.gdn_state, zf.gdn) ||
        !acopy(to.ple_hist, from.ple_hist, from.ple_hist ? zf.ple : 0)) return false;
    for (size_t j = 0; j < owned_qsa(from); ++j) {
        const auto& a = owned(from, j);
        const auto& b = owned(to, j);
        if (!acopy(b.idx_tail, a.idx_tail, zf.tail) || !acopy(b.idx_dead, a.idx_dead, zf.dead) ||
            !acopy(b.idx_block_pos, a.idx_block_pos, zf.block_pos)) return false;
        if (!ids.empty() && indexer_runs(b)) {   // restore writes the saved `dead` row into the pooled row the next token fills
            const size_t row = ids.size() / haro::kernels::qsa_real_shapes().idx_block;
            if (!acopy(b.idx_pooled + row * g.idx_key_dim, a.idx_dead, zf.dead)) return false;
        }
    }
    if (!seal_copy(from, to, ids.size(), g, zf, error, queued)) return false;   //
    if (splat_session(from) != splat_session(to)) return fail(error, "direct copy between differently carved sessions");
    if (splat_session(from)) {   // (F1): the whole Splat-KV state, pages included (as a --batch admission copies it)
        if (!sync(error)) return false;
        for (size_t j = 0; j < owned_qsa(from); ++j)
            if (!haro::kernels::haro_splat_kv_copy_state_cuda(owned(from, j).splat,
                                                                to.qsa_states[(size_t) to.qsa_ord0 + j].splat,
                                                                (int64_t) ids.size(), nullptr))
                return fail(error, "Splat-KV state copy failed");
    }
    const size_t tokens = ids.size();
    to.ple_prev[0] = tokens >= 2 ? ids[tokens - 2] : -1;
    to.ple_prev[1] = tokens >= 1 ? ids[tokens - 1] : -1;
    return true;
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0, seal = 0;
    const auto qsa = (uint64_t) owned_qsa(ss);
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos}) || !product(seal, {qsa, z.seal}))
        return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, seal, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i < qsa + (draft ? 1 : 0); ++i) {
        const auto& st = i == qsa ? *draft : owned(ss, (size_t) i);
        const size_t n = conversation_kv_bytes(st, g, upto, i != qsa);
        if (!n || !add(bytes, n)) {
            // #4384: say which part and why - the estimate itself only goes to zero; the capture's check has the reason
            std::string why;
            size_t unused = 0;
            if (!n) (void) conversation_kv_capture_bytes(ConversationKv{}, st, g, upto, i != qsa, unused, why);
            const std::string what = std::string("invalid or overflowing K/V byte estimate (") +
                                     (i == qsa ? std::string("the draft part") : "layer " + std::to_string(i)) +
                                     (why.empty() ? std::string() : ": " + why) + ")";
            return fail(error, what.c_str());
        }
    }
    return true;
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    if (!conversation_snapshot_bytes(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss) + (draft ? 1 : 0);
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > int64_t(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned_qsa(ss);
        const auto& st = index ? owned(ss, i) : *draft;
        if (!conversation_kv_validate(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = conversation_kv_bytes(st, g, int64_t(view.ids.size()), index);
        size_t retained = 0;
        if (!conversation_kv_capture_bytes(reuse.kv[i], st, g, int64_t(view.ids.size()), index, retained, error)) return false;
        bytes -= fresh;
        if (!add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!product(directory, {reuse.kv.capacity() - layers, sizeof(ConversationKv)}) || !add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

// (conversation_snapshot.cpp) HARO_PARK_TRACE: conversation_kv_save's time since the park's begin, by part (ms)
void conversation_kv_save_trace(double& attrs_ms, double& resize_ms, double& copy_ms);
long conversation_kv_save_trace_faults();   // (E1) minor faults of the K/V buffer resizes of this park's saves

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes,
                                std::vector<ConversationCheckpoint>* storage,
                                std::vector<ConversationCheckpoint>* moved) {
    static const bool ptr = std::getenv("HARO_PARK_TRACE") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto pj = now();
    conversation_checkpoint_join(nullptr);   // the last turn checkpoint's DMA (HARO_CKPT_ASYNC)
    conversation_park_join();                // the previous park's K/V DMA
    const auto p0 = now();
    size_t estimate = 0;
    if (!conversation_snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) || !sync(error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    if (storage != nullptr && !storage->empty()) {   // the running state into a dropped checkpoint's vectors
        captured.live = std::move(storage->back());
        storage->pop_back();
        captured.live.stage_parts.clear();
    }
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    const auto p1 = now();
    const long cf0 = ptr ? conversation_trace::thread_minflt() : 0;
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints, storage);
    const long ck_faults = ptr ? conversation_trace::thread_minflt() - cf0 : 0;
    if (ptr)   // (E1: where each copied checkpoint's running state went: faults of the whole copy, address, heap or mapping)
        for (const auto& c : captured.checkpoints)
            std::fprintf(stderr, "haro parktrace: ckpt copy gdn %zu MB at %p (%s)\n", c.gdn.size() >> 20,
                         (const void*) c.gdn.data(), conversation_trace::where(c.gdn.data()));
    if (moved != nullptr)
        for (auto& c : *moved) {
            conversation_checkpoint_join(c.gdn.data());
            captured.checkpoints.push_back(std::move(c));
        }
    const auto p2 = now();
    const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    // HARO_PARK_VRAM_MIB: the retained layers' tokens go now (joined above, so no wait): held past the launch below,
    // their replacement would join the copy just launched
    for (auto& k : captured.kv) k.pending.reset();
    bool live_staged = false;
    const bool live_saved = checkpoint_save(captured.live, ss, g, error, live_staged);
    // HARO_CKPT_ASYNC: the running state lands in live.gdn after the save returns; the image waits for that copy
    // before the vector is freed (an eviction within the copy's ~70 ms), as `pending` does for the K/V.  The join is
    // selective: a no-op once the copy has landed or another checkpoint's is in flight.
    if (live_staged)
        captured.live_pending = std::shared_ptr<void>(new char, [dst = (const void*) captured.live.gdn.data()](void* p) {
            conversation_checkpoint_join(dst);
            delete (char*) p;
        });
    if (!live_saved) return false;
    const auto p3 = now();
    const int64_t upto = (int64_t) view.ids.size();
    // HARO_PARK_ASYNC / HARO_PARK_VRAM_MIB: size the VRAM stage by device-resident bytes only.
    // Under streamed KV (kv_mode != 0), parts 0..3 live in st.host.* and are never staged in VRAM;
    // only part 4 (idx_pooled, or 0 for the draft layer) is device-resident, avoiding ~9x VRAM over-reservation.
    size_t kv_need = 0;
    auto stage_bytes = [&](const QsaState& q, bool idx) -> size_t {
        if (q.kv_mode == 0) return conversation_kv_bytes(q, g, upto, idx);
        std::array<uint64_t, 5> parts{};
        std::string ignore;
        if (conversation_kv_part_sizes(q, g, upto, idx, parts, ignore)) return (size_t) parts[4];
        return conversation_kv_bytes(q, g, upto, idx);
    };
    for (size_t j = 0; j < layers; ++j) kv_need += stage_bytes(owned(ss, j), true);
    if (draft) kv_need += stage_bytes(*draft, false);
    const bool staged = conversation_park_async_begin(kv_need);
    const auto p4 = now();
    struct Abandon { bool on; ~Abandon() { if (on) conversation_park_async_abandon(); } } abandon{staged};
    double kv_max = 0, kv_sum = 0;   // (HARO_PARK_TRACE: the per-layer save time)
    const long kf0 = ptr ? conversation_trace::thread_minflt() : 0;
    for (size_t j = 0; j < layers; ++j) {
        const auto k0 = now();
        if (!conversation_kv_save(captured.kv[j], owned(ss, j), g, upto, true, error,
                                  unchanged, reused_bytes)) return false;
        const double kt = ms(k0, now());
        kv_sum += kt; kv_max = std::max(kv_max, kt);
    }
    const long kv_faults_total = ptr ? conversation_trace::thread_minflt() - kf0 : 0;
    if (ptr) {
        size_t kvb = 0;
        for (const auto& k : captured.kv) kvb += k.bytes();
        double attrs_ms = 0, resize_ms = 0, copy_ms = 0;
        conversation_kv_save_trace(attrs_ms, resize_ms, copy_ms);   // (the main layers' saves above)
        std::fprintf(stderr, "haro parktrace: joins %.1f ms, sync %.1f ms, %zu checkpoints copied %.1f ms, live state %.1f ms, "
                             "begin %.1f ms, K/V %zu MB %.1f ms (layer max %.2f, sum %.2f; attrs %.2f, resize %.2f, copy %.2f)\n",
                     ms(pj, p0), ms(p0, p1), captured.checkpoints.size(), ms(p1, p2), ms(p2, p3), ms(p3, p4), kvb >> 20,
                     ms(p4, now()), kv_max, kv_sum, attrs_ms, resize_ms, copy_ms);
        static const bool thp_said = [] {
            std::fprintf(stderr, "haro parktrace: THP enabled %s; defrag %s; page size %ld; sbrk end %p\n",
                         conversation_trace::sys_line("/sys/kernel/mm/transparent_hugepage/enabled").c_str(),
                         conversation_trace::sys_line("/sys/kernel/mm/transparent_hugepage/defrag").c_str(),
                         conversation_trace::page_size(), conversation_trace::brk_end());
            return true;
        }();
        (void) thp_said;
        // E1: page faults per phase (a 4 KiB first touch = 1, a 2 MiB huge page = 1).  (Not AnonHugePages: reading /proc/self/smaps_rollup
        // walks the 47 GB expert mapping and costs ~0.5 s a read, which the first E1 job (e1, 11-11) put inside the park's own times.)
        std::fprintf(stderr, "haro parktrace: faults: checkpoint copies %ld, K/V resize %ld (copy phase included in the layer loop: %ld)\n",
                     ck_faults, conversation_kv_save_trace_faults(), kv_faults_total);
        if (!captured.kv.empty()) {
            const auto& k0 = captured.kv.front();
            std::fprintf(stderr, "haro parktrace: K/V layer 0 buffers (bytes): k %zu v %zu k_scale %zu v_scale %zu pooled %zu; %zu layers; "
                                 "segment %zu MiB\n", k0.k.size(), k0.v.size(), k0.k_scale.size(), k0.v_scale.size(), k0.pooled.size(),
                         captured.kv.size(), ConversationBuffer::segment_bytes >> 20);
        }
    }
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    if (draft && !conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                       std::max<int64_t>(0, unchanged - 1), reused_bytes)) return false;
    abandon.on = false;
    if (staged && !conversation_park_async_launch(error)) return false;
    if (staged) {
        // HARO_PARK_VRAM_MIB: the image's slot goes with the image, after the copy that reads it; each K/V layer
        // carries a token of its own too (the layers outlive the image when they are retained for the next park, and
        // the copy fills their buffers).  Without a slot: the image's join as before, no layer tokens.
        const uint64_t slot = conversation_park_slot_tag();
        auto token = [slot] {
            return std::shared_ptr<void>(new char, [slot](void* p) {
                conversation_park_join();
                conversation_park_slot_release(slot);
                delete (char*) p;
            });
        };
        captured.pending = token();
        if (slot != 0)
            for (auto& k : captured.kv) k.pending = token();
    }
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState* draft, std::string& error) {
    if (!view_validate(view, ss, g, error) || !sync(error)) return false;
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    // HARO_CKPT_ASYNC: the caller writes `meta` to the session file at once, so the running state's copy lands first
    conversation_checkpoint_join(captured.live.gdn.data());
    const int64_t upto = (int64_t) view.ids.size();
    const size_t layers = owned_qsa(ss);
    std::vector<SessionKvSource> out(layers + (draft ? 1 : 0));
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_source(out[j], owned(ss, j), g, upto, true, error)) return false;
    if (draft && !conversation_kv_source(out.back(), *draft, g, upto, false, error)) return false;
    meta = std::move(captured);
    sources = std::move(out);
    return true;
}

bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState* draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0) return fail(error, "invalid session cells");
    const uint64_t tokens = std::min<uint64_t>(max_tokens, (uint64_t) ss.max_cells);
    const size_t layers = owned_qsa(ss);
    if ((owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    size_t tails = 0, dead = 0, block_pos = 0;
    if (!product(tails, {layers, z.tail}) || !product(dead, {layers, z.dead}) ||
        !product(block_pos, {layers, z.block_pos})) return fail(error, "indexer byte count overflow");
    SessionReadLimits l = limits;   // keeps the caller's admit / progress / max_file_bytes
    l.max_tokens = tokens;
    l.max_checkpoints = max_checkpoints;
    l.max_kv_layers = layers + (draft ? 1 : 0);
    l.geometry = geometry_key(g);
    l.layer_range = std::make_pair(ss.layer_lo, ss.layer_hi);
    l.max_state_bytes = {z.gdn, ss.ple_hist ? z.ple : 0, tails, dead, block_pos};
    l.max_kv_bytes.assign(l.max_kv_layers, {});
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        const int64_t upto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(st.max_cells, 0));
        if (!conversation_kv_part_sizes(st, g, upto, true, l.max_kv_bytes[j], error)) return false;
    }
    if (draft) {
        const int64_t dupto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(draft->max_cells, 0));
        if (!conversation_kv_part_sizes(*draft, g, dupto, false, l.max_kv_bytes.back(), error)) return false;
    }
    limits = std::move(l);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    if (!view_validate(view, ss, g, error) || !conversation_checkpoint_validate(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_validate(image.kv[j], owned(ss, j), g, upto, true, error)) return false;
    return !draft || conversation_kv_validate(image.kv.back(), *draft, g, upto, false, error);
}

bool conversation_copy_stream_ready(int device) { return conversation_detail::copy_stream_ready(device); }

bool conversation_snapshot_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                        const ConversationView& active, const SessionState& ss,
                                        const ModelGeometry& g, const QsaState* draft, size_t block_bytes,
                                        std::string& error) {
    error.clear();
    plan = {};
    // The background park join reports a failed copy only in the log.  Do not
    // destructively exchange an image that could have been filled that way.
    if (!block_bytes || incoming.pending || incoming.live_pending || !incoming.stage_images.empty() ||
        std::getenv("HARO_PARK_ASYNC") || std::getenv("HARO_CKPT_ASYNC") ||
        std::getenv("HARO_SNAPSHOT_VERIFY") || std::getenv("HARO_SNAPSHOT_FULL_CAPTURE") ||
        std::getenv("HARO_CKPT_REREAD") || incoming.live.dev_tag) return false;
    // the in-place exchange moves the indexer's pooled rows as part 4; a SealKV / LSA image keeps z_mu there and its
    // open block in the checkpoints.  Not applicable: the caller parks and restores through the copies instead.
    if (!incoming.live.seal.empty()) return false;
    for (size_t j = 0; j < owned_qsa(ss); ++j) if (sealkv_state(owned(ss, j))) return false;
    for (const auto& c : incoming.checkpoints) if (c.dev_tag) return false;
    for (const auto& c : active.checkpoints) if (c.dev_tag) return false;
    size_t image_bytes = 0;
    if (!conversation_snapshot_validate(incoming, ss, g, draft, error) ||
        !conversation_snapshot_bytes(active, ss, g, draft, image_bytes, error) ||
        !conversation_kv_swap_prepare(plan, incoming, ss, g, draft, (int64_t) active.ids.size(), error)) return false;

    size_t shared = 0, directory = 0;
    if (!product(shared, {incoming.kv.capacity(), sizeof(ConversationKv)}) ||
        !product(directory, {incoming.kv.capacity() - incoming.kv.size(), sizeof(ConversationKv)}) ||
        !add(image_bytes, directory)) return fail(error, "swap directory byte count overflow");
    for (size_t j = 0; j < plan.layers.size(); ++j) {
        auto& layer = plan.layers[j];
        const size_t fresh = conversation_kv_bytes(*layer.state, g, (int64_t) active.ids.size(), j < owned_qsa(ss));
        if (!fresh || fresh > image_bytes) return fail(error, "invalid swap K/V estimate");
        image_bytes -= fresh;
        const std::array<ConversationBuffer*, 4> buffers = {
            &layer.image->k, &layer.image->v, &layer.image->k_scale, &layer.image->v_scale};
        for (size_t i = 0; i < buffers.size(); ++i) {
            const size_t peak = buffers[i]->allocation_peak(std::max(layer.active_bytes[i], layer.incoming_bytes[i]));
            if (peak == SIZE_MAX || !add(image_bytes, peak) || !add(shared, buffers[i]->bytes()))
                return fail(error, "swap K/V byte count overflow");
        }
        const size_t pooled = layer.pooled.allocation_peak(layer.active_bytes[4]);
        if (pooled == SIZE_MAX || !add(image_bytes, pooled)) return fail(error, "swap index byte count overflow");
    }
    const size_t incoming_bytes = incoming.bytes();
    if (shared > incoming_bytes || shared > image_bytes) return fail(error, "invalid shared swap capacity");
    plan.image_bytes = image_bytes;
    plan.held_bytes = incoming_bytes - shared; // B's state and device-index image, not its shared K/V
    plan.additional_bytes = image_bytes - shared;
    size_t plan_bytes = 0;
    if (!product(plan_bytes, {plan.layers.capacity(), sizeof(ConversationKvSwapLayer)}) ||
        !add(plan.additional_bytes, plan_bytes) || !add(plan.additional_bytes, block_bytes))
        return fail(error, "swap working byte count overflow");
    return true;
}

ConversationSwap conversation_snapshot_swap(ConversationSwapPlan& plan, SavedConversation& incoming,
                                            SavedConversation& outgoing, const ConversationView& active,
                                            SessionState& ss, const ModelGeometry& g, size_t block_bytes,
                                            const std::function<bool(size_t, size_t)>& ready, std::string& error) {
    bool written = false;
    try {
        conversation_checkpoint_join(nullptr);
        conversation_park_join();
        if (!sync(error)) return ConversationSwap::transfer_failed;
        SavedConversation captured;
        captured.geometry = geometry_key(g);
        captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
        captured.cvec = active.cvec;
        captured.live.ids = conversation_detail::copy_beating(active.ids);
        captured.live.imgs = conversation_detail::copy_beating(active.images);
        captured.checkpoints = conversation_detail::copy_checkpoints_beating(active.checkpoints);
        bool staged = false;
        if (!checkpoint_save(captured.live, ss, g, error, staged) || staged) {
            if (staged) conversation_checkpoint_join(captured.live.gdn.data());
            return ConversationSwap::transfer_failed;
        }
        std::unique_ptr<uint8_t[]> scratch(new uint8_t[block_bytes]);
        bool transfer_failed = false;
        if (!conversation_kv_swap_reserve(plan, scratch.get(), block_bytes, transfer_failed, error)) {
            conversation_kv_swap_rollback(plan);
            return transfer_failed ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
        }
        size_t shared = 0, actual = captured.bytes();
        if (!product(shared, {incoming.kv.capacity(), sizeof(ConversationKv)})) {
            conversation_kv_swap_rollback(plan);
            return ConversationSwap::unavailable;
        }
        for (const auto& layer : plan.layers) {
            for (const ConversationBuffer* b : {&layer.image->k, &layer.image->v,
                                                 &layer.image->k_scale, &layer.image->v_scale})
                if (!add(shared, b->bytes())) {
                    conversation_kv_swap_rollback(plan);
                    return ConversationSwap::unavailable;
                }
            if (!add(actual, layer.pooled.bytes())) {
                conversation_kv_swap_rollback(plan);
                return ConversationSwap::unavailable;
            }
        }
        // Captured state and the used pooled indices have already been copied;
        // reserve counted scratch, growth and unused pooled capacity separately.
        const size_t held = incoming.bytes();
        if (shared > held || !add(actual, shared) || !ready || !ready(actual, held - shared)) {
            conversation_kv_swap_rollback(plan);
            return ConversationSwap::unavailable;
        }
        if (!sync(error)) {
            conversation_kv_swap_rollback(plan);
            return ConversationSwap::transfer_failed;
        }
        if (!conversation_kv_swap_exchange(plan, g, (int64_t) incoming.live.ids.size(),
                                           scratch.get(), block_bytes, written, error)) {
            if (!written) conversation_kv_swap_rollback(plan);
            return written ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
        }
        if (!conversation_checkpoint_restore(incoming.live, ss, g, error)) return ConversationSwap::transfer_failed;
        conversation_kv_swap_publish(plan, incoming, captured, g);
        outgoing = std::move(captured);
        return ConversationSwap::swapped;
    } catch (const std::bad_alloc&) {
        if (!written) conversation_kv_swap_rollback(plan);
        return written ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
    }
}

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (HARO_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore(image.kv[j], owned(ss, j), g, upto, true, error))
            return ConversationRestore::transfer_failed;
    if ((draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error)) ||
        !conversation_checkpoint_restore(image.live, ss, g, error)) return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState& draft, std::string& error) {
    return conversation_snapshot_sources(meta, sources, view, ss, g, &draft, error);
}
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    return conversation_session_read_limits(limits, ss, g, &draft, max_tokens, max_checkpoints, error);
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) return fail(error, "a layer split's image restored as a single session");
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (HARO_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (HARO_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    return conversation_snapshot_restore_prefix(image, upto, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (HARO_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    // a layer split's image (stage images) is restored stage by stage, never in part
    if (!image.stage_images.empty()) {
        fail(error, "a layer split's image restored as a single session");
        return ConversationRestore::invalid;
    }
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    const int64_t captured = (int64_t) image.live.ids.size();
    if (upto < 1 || upto > captured) {
        fail(error, "the borrowed prefix is not inside the parked conversation");
        return ConversationRestore::invalid;
    }
    if (!sync(error)) return ConversationRestore::transfer_failed;
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore_prefix(image.kv[j], owned(ss, j), g, captured, upto, true, error))
            return ConversationRestore::transfer_failed;
    if (draft && !conversation_kv_restore_prefix(image.kv.back(), *draft, g, captured, upto, false, error))
        return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}
} // namespace haro::core

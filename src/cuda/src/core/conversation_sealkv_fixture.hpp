// (laptop-haro- -convcache-fix): a SealKV q3 / LSA session fixture shared by
//   conversation_sealkv_host_test.cpp  - host memory, CUDA linked but never initialized (validation and sizes only), and
//   conversation_sealkv_test.cpp       - device memory, byte-exact park / restore / prefix / rewind round trips.
// Qwen4-35B-A3B's QSA shapes: n_head_kv 2, head_dim 256, idx_key_dim 128, page_size 4, seal block 64, LSA rank 32; two QSA
// layers (n_layers 8, interval 4) and a context of 1,024 cells (256 pages, 16 seal blocks, 16 LSA pages).
#pragma once

#include "haro/core/conversation_snapshot.hpp"
#include "haro/kernels/kv_sealkv_lsa.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace sealkv_fixture {
using namespace haro::core;
namespace k = haro::kernels;

constexpr int64_t kCells = 1024;
constexpr int kRank = 32;
constexpr int64_t kPages = kCells / 4;
constexpr int64_t kBlocks = kCells / k::kSealBlockSize;

inline ModelGeometry geometry() {
    ModelGeometry g;
    g.n_layers = 8;   // 2 QSA layers, 6 GDN layers
    g.ssm_state_size = 2; g.ssm_v_heads = 2; g.ssm_conv_channels = 8;
    // n_head_kv 2, head_dim 256, idx_key_dim 128: the defaults, which are Qwen4's QSA shapes
    return g;
}

// The bytes of every buffer of one SealKV layer, in a fixed order (the host mirror of a device layer, or the layer
// itself in host memory).
enum Buf { kQ3K, kQ3V, kMuK, kMuV, kStageK, kStageV, kZ, kP, kMean, kTail, kDead, kPooled, kBlockPos, kBufs };
inline std::array<size_t, kBufs> buffer_bytes(bool lsa) {
    const size_t q3 = (size_t) kPages * 2 * 4 * 112;
    const size_t mu = (size_t) kBlocks * 2 * 256 * 2;
    const size_t stage = (size_t) k::kSealStageRows * 2 * 256 * 2;
    const size_t rows = lsa ? 2 : (size_t) kPages + 2;   // kv_plan: the 2-row stub under LSA
    return {q3, q3, mu, mu, stage, stage, lsa ? (size_t) kBlocks * 2 * kRank * 2 : 0, lsa ? (size_t) 2 * 256 * kRank * 2 : 0,
            lsa ? (size_t) 2 * 256 * 2 : 0, (size_t) 3 * 128 * 4, (size_t) 128 * 4, rows * 128 * 4, 4};
}

struct Layer {
    QsaState st;
    std::array<void*, kBufs> p{};
    // `alloc` gives zeroed memory of the size asked (host vector or cudaMalloc + cudaMemset)
    Layer(const std::function<void*(size_t)>& alloc, bool lsa, int kv_mode = 0) {
        const auto b = buffer_bytes(lsa);
        for (int i = 0; i < kBufs; ++i) p[(size_t) i] = b[(size_t) i] ? alloc(b[(size_t) i]) : nullptr;
        st.max_cells = kCells; st.n_pages = st.n_slots = kPages; st.kv_mode = kv_mode;
        st.kv_sealkv_q3 = true; st.lsa_rank = lsa ? kRank : 0; st.lsa_n_pages = lsa ? kBlocks : 0;
        st.idx_pooled_rows = lsa ? 2 : kPages + 2;
        st.k_q3 = (uint8_t*) p[kQ3K]; st.v_q3 = (uint8_t*) p[kQ3V];
        st.k_mu = (uint16_t*) p[kMuK]; st.v_mu = (uint16_t*) p[kMuV];
        st.seal_stage_k = (uint16_t*) p[kStageK]; st.seal_stage_v = (uint16_t*) p[kStageV];
        st.lsa_z_mu = (uint16_t*) p[kZ]; st.lsa_P = (uint16_t*) p[kP]; st.lsa_mean_k = (uint16_t*) p[kMean];
        st.idx_tail = (float*) p[kTail]; st.idx_dead = (float*) p[kDead]; st.idx_pooled = (float*) p[kPooled];
        st.idx_pooled_allocation = st.idx_pooled; st.idx_pooled_allocation_bytes = buffer_bytes(lsa)[kPooled];
        st.idx_block_pos = (int32_t*) p[kBlockPos];
    }
};

struct Session {
    ModelGeometry g = geometry();
    ConversationStateSizes z0;   // geometry-only sizes (the GDN bytes)
    std::vector<Layer> layers;
    std::array<QsaState, 2> states;
    void* gdn = nullptr;
    SessionState ss;
    Session(const std::function<void*(size_t)>& alloc, bool lsa, int kv_mode = 0) {
        std::string error;
        conversation_state_sizes(g, z0, error);
        layers.emplace_back(alloc, lsa, kv_mode);
        layers.emplace_back(alloc, lsa, kv_mode);
        states = {layers[0].st, layers[1].st};
        gdn = alloc(z0.gdn);
        ss.max_cells = kCells; ss.gdn_state = (float*) gdn;
        ss.layer_hi = g.n_layers; ss.gdn_alloc = g.n_gdn_layers(); ss.qsa_alloc = g.n_qsa_layers();
        ss.qsa_states = states.data();
    }
    // the per-layer QsaState the session reads (lsa_ready lives there, not in `layers`)
    const QsaState& st(size_t j) const { return states[j]; }
};

// The SealKV blob's expected size per layer (conversation_state.cpp, SealLayout): head 16, 2 x 64 cells x 2 heads x 112 B,
// 2 mu rows of 2 x 256 FP16, 2 stages of 128 x 2 x 256 FP16; with LSA a z_mu row (2 x 32 FP16), P (2 x 256 x 32 FP16) and
// mean_k (2 x 256 FP16).
inline size_t expected_seal_bytes(bool lsa) {
    const size_t base = 16 + 2 * (64 * 2 * 112) + 2 * (2 * 256 * 2) + 2 * (128 * 2 * 256 * 2);
    return lsa ? base + 2 * kRank * 2 + 2 * 256 * kRank * 2 + 2 * 256 * 2 : base;
}

// A blob header as conversation_state.cpp writes it ("R16S", lsa_ready, has_lsa, the open block)
inline void write_seal_head(uint8_t* h, bool ready, bool lsa, int64_t tokens) {
    std::memset(h, 0, 16);
    const uint32_t magic = 0x53363152u;
    std::memcpy(h, &magic, 4);
    h[4] = ready ? 1 : 0;
    h[5] = lsa ? 1 : 0;
    const int64_t block = tokens / k::kSealBlockSize;
    std::memcpy(h + 8, &block, 8);
}
}  // namespace sealkv_fixture

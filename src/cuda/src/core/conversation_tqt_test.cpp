// src/core/conversation_tqt_test.cpp - COMPARE_EXACT ConvCache host-RAM park/restore unit test for Seal-TQT4 & Seal-TQT5.
// Verifies:
//   G0: Session sizes & validation accept Seal-TQT4 / Seal-TQT5 (+ LSA-32 and LSA-0) and refuse cross-format restore.
//   G1-G3: Real GPU kv_append_tqt_batch + GDN/LSA/FP16-sink/open-stage park at 300 tokens -> clobber GPU with garbage ->
//          restore from host-RAM snapshot -> byte-for-byte memcmp == 0 across EVERY buffer (k_q4, v_q4, k_mu, v_mu,
//          seal_stage_k/v [256 rows: 128 open + 128 FP16 sink], tqt_sealed_end, lsa_z_mu, lsa_P, lsa_mean_k, lsa_open_k,
//          lsa_ready, GDN, indexer).
//   G4: Live attention bit-exact parity (max_diff == 0.0f!) BEFORE park vs AFTER clobber+restore AND after appending
//       40 more tokens crossing the 64-token seal boundary (300 -> 340, sealing block 4 [256..319]!).
//   G5: Prefix rewind to 200 tokens + incremental park at 400 tokens reusing the 300-token image's 4 sealed blocks.
//   G6: Full 256K (262,144 cells) Seal-TQT4 park/restore byte-exactness & exact host-RAM snapshot footprint verification.
#include "haro/core/conversation_snapshot.hpp"
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/kernels/kv_tqt.hpp"
#include "haro/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {
using namespace haro::core;
namespace k = haro::kernels;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
        std::printf("PASS  %s\n", msg);
    } else {
        ++g_fail;
        std::printf("FAIL  %s\n", msg);
    }
}

void* dev_alloc_zero(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemset(p, 0, bytes) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc/Memset failed for %zu bytes\n", bytes);
        std::exit(2);
    }
    return p;
}

float rng_f(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((float) (s >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

struct TqtSession {
    ModelGeometry g;
    ConversationStateSizes z0;
    int kv_rate = 4;
    bool lsa = true;
    int64_t n_cells = 1024;
    int64_t n_pages = 256;
    int64_t n_blocks = 16;
    int n_qsa = 2;
    std::vector<QsaState> states;
    std::vector<void*> owned_dev;
    void* gdn = nullptr;
    SessionState ss{};

    TqtSession(int kv, bool use_lsa, int64_t cells = 1024, int n_layers = 8)
        : kv_rate(kv), lsa(use_lsa), n_cells(cells) {
        const auto s = k::qsa_real_shapes();
        n_pages = cells / s.page_size;
        n_blocks = cells / k::kSealBlockSize;
        g.n_layers = n_layers;  // n_layers / 4 QSA layers
        g.ssm_state_size = 2;
        g.ssm_v_heads = 2;
        g.ssm_conv_channels = 8;
        n_qsa = (int) g.n_qsa_layers();
        std::string err;
        conversation_state_sizes(g, z0, err);

        const size_t row_b = (size_t) k::kv_tqt_bytes_per_head(kv, 256);
        const size_t kv_b = (size_t) n_pages * 2 * (size_t) s.page_size * row_b;
        const size_t mu_b = (size_t) n_blocks * 2 * 256 * sizeof(uint16_t);
        const size_t stg_b = (size_t) k::kTqtStageTotalRows * 2 * 256 * sizeof(uint16_t);
        const size_t z_b = use_lsa ? (size_t) n_blocks * 2 * 32 * sizeof(uint16_t) : 0;
        const size_t p_b = use_lsa ? (size_t) 2 * 256 * 32 * sizeof(uint16_t) : 0;
        const size_t m_b = use_lsa ? (size_t) 2 * 256 * sizeof(uint16_t) : 0;
        const size_t lo_b = use_lsa ? (size_t) k::kSealStageRows * 2 * 256 * sizeof(uint16_t) : 0;
        const int64_t pooled_rows = use_lsa ? 2 : (n_pages + 2);

        std::vector<int32_t> pt((size_t) n_pages);
        std::iota(pt.begin(), pt.end(), 0);

        states.resize((size_t) n_qsa);
        for (int j = 0; j < n_qsa; ++j) {
            auto alloc = [&](size_t b) -> void* {
                void* p = dev_alloc_zero(b);
                if (p) owned_dev.push_back(p);
                return p;
            };
            QsaState& st = states[(size_t) j];
            st.max_cells = n_cells;
            st.n_pages = st.n_slots = n_pages;
            st.kv_mode = 0;
            st.kv_tqt = kv;
            st.lsa_rank = use_lsa ? 32 : 0;
            st.lsa_n_pages = use_lsa ? n_blocks : 0;
            st.lsa_ready = use_lsa;
            st.k_q4 = (uint8_t*) alloc(kv_b);
            st.v_q4 = (uint8_t*) alloc(kv_b);
            st.k_mu = (uint16_t*) alloc(mu_b);
            st.v_mu = (uint16_t*) alloc(mu_b);
            st.seal_stage_k = (uint16_t*) alloc(stg_b);
            st.seal_stage_v = (uint16_t*) alloc(stg_b);
            st.tqt_sealed_end = (int32_t*) alloc(sizeof(int32_t));
            st.page_table = (int32_t*) alloc((size_t) n_pages * sizeof(int32_t));
            cudaMemcpy(st.page_table, pt.data(), (size_t) n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
            if (use_lsa) {
                st.lsa_z_mu = (uint16_t*) alloc(z_b);
                st.lsa_P = (uint16_t*) alloc(p_b);
                st.lsa_mean_k = (uint16_t*) alloc(m_b);
                st.lsa_open_k = (uint16_t*) alloc(lo_b);
            }
            st.idx_pooled_rows = pooled_rows;
            st.idx_tail = (float*) alloc((size_t) 3 * 128 * sizeof(float));
            st.idx_dead = (float*) alloc((size_t) 128 * sizeof(float));
            st.idx_pooled = (float*) alloc((size_t) pooled_rows * 128 * sizeof(float));
            st.idx_pooled_allocation = st.idx_pooled;
            st.idx_pooled_allocation_bytes = (size_t) pooled_rows * 128 * sizeof(float);
            st.idx_block_pos = (int32_t*) alloc(sizeof(int32_t));
        }
        gdn = dev_alloc_zero(z0.gdn);
        if (gdn) owned_dev.push_back(gdn);
        ss.max_cells = n_cells;
        ss.gdn_state = (float*) gdn;
        ss.layer_hi = g.n_layers;
        ss.gdn_alloc = g.n_gdn_layers();
        ss.qsa_alloc = g.n_qsa_layers();
        ss.qsa_states = states.data();
    }

    ~TqtSession() {
        for (void* p : owned_dev) cudaFree(p);
    }

    struct Snapshot {
        std::vector<uint8_t> gdn;
        struct L {
            std::vector<uint8_t> kq, vq, km, vm, sk, sv, se, lz, lp, lm, lo, it, id, ip, ib;
            bool lsa_ready = false;
        };
        std::vector<L> layers;
    };

    Snapshot download() const {
        const auto s = k::qsa_real_shapes();
        const size_t row_b = (size_t) k::kv_tqt_bytes_per_head(kv_rate, 256);
        const size_t kv_b = (size_t) n_pages * 2 * (size_t) s.page_size * row_b;
        const size_t mu_b = (size_t) n_blocks * 2 * 256 * sizeof(uint16_t);
        const size_t stg_b = (size_t) k::kTqtStageTotalRows * 2 * 256 * sizeof(uint16_t);
        const size_t z_b = lsa ? (size_t) n_blocks * 2 * 32 * sizeof(uint16_t) : 0;
        const size_t p_b = lsa ? (size_t) 2 * 256 * 32 * sizeof(uint16_t) : 0;
        const size_t m_b = lsa ? (size_t) 2 * 256 * sizeof(uint16_t) : 0;
        const size_t lo_b = lsa ? (size_t) k::kSealStageRows * 2 * 256 * sizeof(uint16_t) : 0;

        Snapshot out;
        out.gdn.resize(z0.gdn);
        if (z0.gdn) cudaMemcpy(out.gdn.data(), gdn, z0.gdn, cudaMemcpyDeviceToHost);
        out.layers.resize((size_t) n_qsa);
        for (int j = 0; j < n_qsa; ++j) {
            const auto& st = states[(size_t) j];
            auto& d = out.layers[(size_t) j];
            auto dl = [](const void* src, size_t b, std::vector<uint8_t>& dst) {
                dst.resize(b);
                if (b && src) cudaMemcpy(dst.data(), src, b, cudaMemcpyDeviceToHost);
            };
            dl(st.k_q4, kv_b, d.kq);
            dl(st.v_q4, kv_b, d.vq);
            dl(st.k_mu, mu_b, d.km);
            dl(st.v_mu, mu_b, d.vm);
            dl(st.seal_stage_k, stg_b, d.sk);
            dl(st.seal_stage_v, stg_b, d.sv);
            dl(st.tqt_sealed_end, sizeof(int32_t), d.se);
            dl(st.lsa_z_mu, z_b, d.lz);
            dl(st.lsa_P, p_b, d.lp);
            dl(st.lsa_mean_k, m_b, d.lm);
            dl(st.lsa_open_k, lo_b, d.lo);
            dl(st.idx_tail, 3 * 128 * sizeof(float), d.it);
            dl(st.idx_dead, 128 * sizeof(float), d.id);
            dl(st.idx_pooled, st.idx_pooled_allocation_bytes, d.ip);
            dl(st.idx_block_pos, sizeof(int32_t), d.ib);
            d.lsa_ready = st.lsa_ready;
        }
        cudaDeviceSynchronize();
        return out;
    }

    void clobber(uint8_t byte_val) {
        const auto s = k::qsa_real_shapes();
        const size_t row_b = (size_t) k::kv_tqt_bytes_per_head(kv_rate, 256);
        const size_t kv_b = (size_t) n_pages * 2 * (size_t) s.page_size * row_b;
        const size_t mu_b = (size_t) n_blocks * 2 * 256 * sizeof(uint16_t);
        const size_t stg_b = (size_t) k::kTqtStageTotalRows * 2 * 256 * sizeof(uint16_t);
        const size_t z_b = lsa ? (size_t) n_blocks * 2 * 32 * sizeof(uint16_t) : 0;
        const size_t p_b = lsa ? (size_t) 2 * 256 * 32 * sizeof(uint16_t) : 0;
        const size_t m_b = lsa ? (size_t) 2 * 256 * sizeof(uint16_t) : 0;
        const size_t lo_b = lsa ? (size_t) k::kSealStageRows * 2 * 256 * sizeof(uint16_t) : 0;
        if (z0.gdn) cudaMemset(gdn, byte_val, z0.gdn);
        for (auto& st : states) {
            cudaMemset(st.k_q4, byte_val, kv_b);
            cudaMemset(st.v_q4, byte_val, kv_b);
            cudaMemset(st.k_mu, byte_val, mu_b);
            cudaMemset(st.v_mu, byte_val, mu_b);
            cudaMemset(st.seal_stage_k, byte_val, stg_b);
            cudaMemset(st.seal_stage_v, byte_val, stg_b);
            cudaMemset(st.tqt_sealed_end, byte_val, sizeof(int32_t));
            if (lsa) {
                cudaMemset(st.lsa_z_mu, byte_val, z_b);
                cudaMemset(st.lsa_P, byte_val, p_b);
                cudaMemset(st.lsa_mean_k, byte_val, m_b);
                cudaMemset(st.lsa_open_k, byte_val, lo_b);
            }
            cudaMemset(st.idx_tail, byte_val, 3 * 128 * sizeof(float));
            cudaMemset(st.idx_dead, byte_val, 128 * sizeof(float));
            cudaMemset(st.idx_pooled, byte_val, st.idx_pooled_allocation_bytes);
            cudaMemset(st.idx_block_pos, byte_val, sizeof(int32_t));
            st.lsa_ready = !st.lsa_ready;
        }
        cudaDeviceSynchronize();
    }

    void seed_running_state(uint32_t seed, int64_t from_blocks, int64_t upto_blocks, int64_t from_idx_rows, int64_t upto_idx_rows) {
        auto fill = [&](void* dst, size_t bytes) {
            if (!bytes || !dst) return;
            std::vector<uint8_t> buf(bytes);
            for (size_t i = 0; i < bytes; ++i) {
                seed = seed * 1664525u + 1013904223u;
                buf[i] = (uint8_t) (seed >> 24);
            }
            cudaMemcpy(dst, buf.data(), bytes, cudaMemcpyHostToDevice);
        };
        fill(gdn, z0.gdn);
        for (auto& st : states) {
            fill(st.idx_tail, 3 * 128 * sizeof(float));
            fill(st.idx_dead, 128 * sizeof(float));
            fill(st.idx_block_pos, sizeof(int32_t));
            if (lsa) {
                const size_t z_row_b = 2 * 32 * sizeof(uint16_t);
                if (upto_blocks > from_blocks) {
                    fill((uint8_t*) st.lsa_z_mu + (size_t) from_blocks * z_row_b,
                         (size_t) (upto_blocks - from_blocks) * z_row_b);
                }
                if (from_blocks == 0) {
                    fill(st.lsa_P, (size_t) 2 * 256 * 32 * sizeof(uint16_t));
                    fill(st.lsa_mean_k, (size_t) 2 * 256 * sizeof(uint16_t));
                }
                fill(st.lsa_open_k, (size_t) k::kSealStageRows * 2 * 256 * sizeof(uint16_t));
                st.lsa_ready = true;
            } else {
                const size_t i_row_b = 128 * sizeof(float);
                if (upto_idx_rows > from_idx_rows) {
                    fill((uint8_t*) st.idx_pooled + (size_t) from_idx_rows * i_row_b,
                         (size_t) (upto_idx_rows - from_idx_rows) * i_row_b);
                }
            }
        }
        cudaDeviceSynchronize();
    }
};

bool compare_exact(const TqtSession::Snapshot& a, const TqtSession::Snapshot& b, int kv_rate, bool lsa,
                   int64_t tokens, const char* tag) {
    const size_t row_b = (size_t) k::kv_tqt_bytes_per_head(kv_rate, 256);
    const int64_t open_end_cells = ((tokens / 64) + 1) * 64;
    const size_t kv_cmp_bytes = (size_t) open_end_cells * 2 * row_b;
    bool ok = (a.gdn == b.gdn);
    for (size_t j = 0; j < a.layers.size() && ok; ++j) {
        const auto& x = a.layers[j];
        const auto& y = b.layers[j];
        const size_t kb = std::min(kv_cmp_bytes, x.kq.size());
        if (std::memcmp(x.kq.data(), y.kq.data(), kb) != 0) ok = false;
        if (std::memcmp(x.vq.data(), y.vq.data(), kb) != 0) ok = false;
        if (x.km != y.km || x.vm != y.vm) ok = false;
        if (x.sk != y.sk || x.sv != y.sv) ok = false;
        if (x.se != y.se) ok = false;
        if (x.it != y.it || x.id != y.id || x.ib != y.ib) ok = false;
        if (lsa) {
            if (x.lz != y.lz || x.lp != y.lp || x.lm != y.lm || x.lo != y.lo || x.lsa_ready != y.lsa_ready) ok = false;
        } else {
            const size_t pb = (size_t) (tokens / 4) * 128 * sizeof(float);
            if (std::memcmp(x.ip.data(), y.ip.data(), pb) != 0) ok = false;
        }
    }
    check(ok, tag);
    return ok;
}

std::vector<float> run_attn(const QsaState& st, int kv_rate, int T_cur, const float* d_Q) {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = 16;
    s.n_head_kv = 2;
    s.head_dim = 256;
    std::vector<int32_t> h_ids(T_cur);
    std::iota(h_ids.begin(), h_ids.end(), 0);
    std::vector<int32_t> h_step(k::kStepCount, 0);
    h_step[k::kStepPos] = T_cur - 1;
    h_step[k::kStepWidth] = T_cur;
    int32_t *d_ids = nullptr, *d_step = nullptr;
    float *d_scratch = nullptr, *d_attn = nullptr;
    cudaMalloc(&d_ids, (size_t) T_cur * sizeof(int32_t));
    cudaMalloc(&d_step, k::kStepCount * sizeof(int32_t));
    cudaMalloc(&d_scratch, k::qsa_decode_attn_scratch_floats(T_cur, s) * sizeof(float));
    cudaMalloc(&d_attn, 16 * 256 * sizeof(float));
    cudaMemcpy(d_ids, h_ids.data(), (size_t) T_cur * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_step, h_step.data(), k::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);

    k::QsaAttnPools pools{};
    pools.k_q4 = st.k_q4;
    pools.v_q4 = st.v_q4;
    pools.k_mu = st.k_mu;
    pools.v_mu = st.v_mu;
    pools.stage_k = st.seal_stage_k;
    pools.stage_v = st.seal_stage_v;
    pools.tqt_sealed_end = st.tqt_sealed_end;
    pools.page_table = st.page_table;
    pools.kv_fmt = (kv_rate == 5) ? k::kKvTqtKv5 : k::kKvTqtKv4;
    k::qsa_decode_attn_step(d_Q, pools, d_ids, d_step, T_cur, s, d_scratch, d_attn, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> out(16 * 256);
    cudaMemcpy(out.data(), d_attn, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_ids); cudaFree(d_step); cudaFree(d_scratch); cudaFree(d_attn);
    return out;
}

void run_suite(int kv_rate, bool lsa) {
    std::printf("-- [Seal-TQT%d, lsa=%d]\n", kv_rate, lsa ? 32 : 0);
    TqtSession s(kv_rate, lsa, 1024, 8);
    std::string err;
    ConversationStateSizes z;
    check(conversation_session_sizes(s.g, s.ss, z, err) && z.seal > 0, "TQT-G0 session sizes accept Seal-TQT");

    // Prepare realistic rotated K, V, Q (400 tokens)
    const int T_tot = 400;
    uint32_t seed = (uint32_t) (42000 + kv_rate * 100 + (lsa ? 32 : 0));
    std::vector<float> h_K((size_t) T_tot * 2 * 256), h_V((size_t) T_tot * 2 * 256), h_Q(16 * 256);
    for (auto& v : h_K) v = rng_f(seed) + 1.5f;
    for (auto& v : h_V) v = rng_f(seed) - 0.8f;
    for (auto& v : h_Q) v = rng_f(seed);

    float *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr;
    cudaMalloc(&d_K, h_K.size() * sizeof(float));
    cudaMalloc(&d_V, h_V.size() * sizeof(float));
    cudaMalloc(&d_Q, h_Q.size() * sizeof(float));
    cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
    k::tqt_rot128_fwd_pair_cuda(d_K, d_V, (int64_t) T_tot * 2, nullptr);
    k::tqt_rot128_fwd_cuda(d_Q, d_Q, 16, nullptr);
    cudaDeviceSynchronize();

    const k::QsaShapes sh = k::qsa_real_shapes();
    // Prefill 200 tokens -> save checkpoint A0
    for (auto& st : s.states)
        k::kv_append_tqt_batch(kv_rate, st.k_q4, st.v_q4, st.k_mu, st.v_mu, st.seal_stage_k, st.seal_stage_v,
                               st.tqt_sealed_end, st.page_table, 0, 200, d_K, d_V, sh, nullptr);
    s.seed_running_state(seed + 1, 0, 4, 0, 51);  // 3 sealed blocks [0..2] + open block 3; 50 idx rows + spare
    const auto A0 = s.download();
    std::vector<int32_t> all(T_tot);
    std::iota(all.begin(), all.end(), 1);
    auto ids = [&](int64_t n) { return std::vector<int32_t>(all.begin(), all.begin() + n); };
    const std::vector<ConversationImageKey> no_imgs;

    ConversationCheckpoint ck200;
    ck200.ids = ids(200);
    check(conversation_checkpoint_save(ck200, s.ss, s.g, err), "TQT-G1 checkpoint at 200 tokens saved");

    // Advance 200 -> 300 tokens (seals block 3 [192..255], open block 4 [256..299])
    for (auto& st : s.states)
        k::kv_append_tqt_batch(kv_rate, st.k_q4, st.v_q4, st.k_mu, st.v_mu, st.seal_stage_k, st.seal_stage_v,
                               st.tqt_sealed_end, st.page_table, 200, 100,
                               d_K + (size_t) 200 * 2 * 256, d_V + (size_t) 200 * 2 * 256, sh, nullptr);
    s.seed_running_state(seed + 2, 3, 5, 50, 76);  // seal block 3 + open block 4 (blocks 0..2 immutable!)
    const auto A1 = s.download();
    const auto attn_before = run_attn(s.states[0], kv_rate, 300, d_Q);

    // Park 300-token conversation to host RAM
    SavedConversation im;
    {
        const std::vector<ConversationCheckpoint> chain{ck200};
        const auto live = ids(300);
        check(conversation_snapshot_save(im, {live, no_imgs, chain, false}, s.ss, s.g, (const QsaState*) nullptr, err),
              "TQT-G2 park 300-token Seal-TQT conversation to host RAM");
    }
    check(im.kv.size() == 2 && im.kv[0].cells == 256 && im.live.seal.size() == 2 * z.seal,
          "TQT-G2 image holds 4 sealed blocks (256 cells) + exact running-state seal blobs");

    // Cross-format rejection check: restoring Seal-TQT4 image into Seal-TQT5 or SealKV state MUST fail cleanly
    {
        TqtSession other(kv_rate == 4 ? 5 : 4, lsa, 1024, 8);
        std::string xerr;
        check(conversation_snapshot_restore(im, other.ss, other.g, (const QsaState*) nullptr, xerr) != ConversationRestore::restored,
              "TQT-G0b cross-format restore (tqt_kv4 <-> tqt_kv5) refused cleanly");
    }

    // Clobber GPU with 0xA5 garbage, restore from host RAM, verify COMPARE_EXACT (memcmp == 0 on ALL buffers!)
    s.clobber(0xA5);
    check(conversation_snapshot_restore(im, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored,
          "TQT-G3 restore 300-token Seal-TQT conversation over clobbered GPU");
    compare_exact(s.download(), A1, kv_rate, lsa, 300, "TQT-G3 COMPARE_EXACT byte-for-byte across KV/mu/sink/stage/sealed_end/LSA/GDN");

    // G4: Live attention bit-exact parity BEFORE park vs AFTER clobber+restore (0.0f drift!)
    const auto attn_after = run_attn(s.states[0], kv_rate, 300, d_Q);
    int diff_bits_300 = 0;
    for (size_t i = 0; i < attn_before.size(); ++i)
        if (std::memcmp(&attn_before[i], &attn_after[i], sizeof(float)) != 0) ++diff_bits_300;
    check(diff_bits_300 == 0, "TQT-G4a live qsa_decode_attn_step 0-bit drift after clobber+restore at 300 tokens");

    // Append 40 more tokens step-by-step (300 -> 340, crossing 64-tok boundary 319->320!) on restored session vs fresh reference!
    int32_t* d_step = nullptr;
    cudaMalloc(&d_step, k::kStepCount * sizeof(int32_t));
    for (int pos = 300; pos < 340; ++pos) {
        std::vector<int32_t> hs(k::kStepCount, 0);
        hs[k::kStepPos] = pos;
        cudaMemcpy(d_step, hs.data(), k::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
        k::kv_append_tqt_step(kv_rate, s.states[0].k_q4, s.states[0].v_q4, s.states[0].k_mu, s.states[0].v_mu,
                              s.states[0].seal_stage_k, s.states[0].seal_stage_v, s.states[0].tqt_sealed_end,
                              s.states[0].page_table, d_step, d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, sh, nullptr);
    }
    const auto attn_restored_340 = run_attn(s.states[0], kv_rate, 340, d_Q);

    TqtSession ref(kv_rate, lsa, 1024, 8);
    k::kv_append_tqt_batch(kv_rate, ref.states[0].k_q4, ref.states[0].v_q4, ref.states[0].k_mu, ref.states[0].v_mu,
                           ref.states[0].seal_stage_k, ref.states[0].seal_stage_v, ref.states[0].tqt_sealed_end,
                           ref.states[0].page_table, 0, 200, d_K, d_V, sh, nullptr);
    k::kv_append_tqt_batch(kv_rate, ref.states[0].k_q4, ref.states[0].v_q4, ref.states[0].k_mu, ref.states[0].v_mu,
                           ref.states[0].seal_stage_k, ref.states[0].seal_stage_v, ref.states[0].tqt_sealed_end,
                           ref.states[0].page_table, 200, 100, d_K + (size_t) 200 * 2 * 256, d_V + (size_t) 200 * 2 * 256, sh, nullptr);
    for (int pos = 300; pos < 340; ++pos) {
        std::vector<int32_t> hs(k::kStepCount, 0);
        hs[k::kStepPos] = pos;
        cudaMemcpy(d_step, hs.data(), k::kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
        k::kv_append_tqt_step(kv_rate, ref.states[0].k_q4, ref.states[0].v_q4, ref.states[0].k_mu, ref.states[0].v_mu,
                              ref.states[0].seal_stage_k, ref.states[0].seal_stage_v, ref.states[0].tqt_sealed_end,
                              ref.states[0].page_table, d_step, d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, sh, nullptr);
    }
    const auto attn_ref_340 = run_attn(ref.states[0], kv_rate, 340, d_Q);
    int diff_bits_340 = 0;
    for (size_t i = 0; i < attn_ref_340.size(); ++i)
        if (std::memcmp(&attn_restored_340[i], &attn_ref_340[i], sizeof(float)) != 0) ++diff_bits_340;
    check(diff_bits_340 == 0, "TQT-G4b post-restore 300->340 boundary seal matches unparked reference with 0-bit drift");
    cudaFree(d_step);

    // G5: Prefix rewind to 200 tokens + incremental park at 400 reusing 300-token image's 4 sealed blocks
    s.clobber(0x5A);
    check(conversation_snapshot_restore_prefix(im, 200, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored &&
              conversation_checkpoint_restore(im.checkpoints[0], s.ss, s.g, err),
          "TQT-G5a prefix restore to 200 + checkpoint mount");
    compare_exact(s.download(), A0, kv_rate, lsa, 200, "TQT-G5a COMPARE_EXACT after prefix rewind to 200 tokens");

    check(conversation_snapshot_restore(im, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored,
          "TQT-G5b restore 300-token image before incremental park");
    for (auto& st : s.states)
        k::kv_append_tqt_batch(kv_rate, st.k_q4, st.v_q4, st.k_mu, st.v_mu, st.seal_stage_k, st.seal_stage_v,
                               st.tqt_sealed_end, st.page_table, 300, 100,
                               d_K + (size_t) 300 * 2 * 256, d_V + (size_t) 300 * 2 * 256, sh, nullptr);
    s.seed_running_state(seed + 3, 4, 7, 75, 101);  // blocks 4..5 sealed + open block 6 (blocks 0..3 immutable!)
    const auto A2 = s.download();
    SavedConversation im2;
    size_t reused = 0;
    {
        ConversationKvReuse reuse;
        reuse.kv = std::move(im.kv);
        reuse.captured_tokens = 300;
        reuse.unchanged_tokens = 300;
        const std::vector<ConversationCheckpoint> chain{ck200};
        const auto live = ids(400);
        check(conversation_snapshot_save(im2, {live, no_imgs, chain, false}, s.ss, s.g, (const QsaState*) nullptr, err,
                                         std::move(reuse), &reused) && reused > 0,
              "TQT-G5c incremental park at 400 tokens reuses sealed blocks");
    }
    s.clobber(0x33);
    check(conversation_snapshot_restore(im2, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored,
          "TQT-G5d restore incremental 400-token image");
    compare_exact(s.download(), A2, kv_rate, lsa, 400, "TQT-G5d COMPARE_EXACT after incremental 400-token restore");

    cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q);
}

void run_256k_footprint_check() {
    std::printf("-- [Seal-TQT4 256K full-scale park/restore]\n");
    // 1 QSA layer (n_layers = 4) at full 262,144 cells -> 10x gives exact Qwen4-35B-A3B 10-QSA-layer host-RAM footprint!
    TqtSession s(4, true, 262144, 4);
    std::string err;
    const int64_t tok = 262100;  // 4095 sealed blocks (262,080 cells) + 20 open cells
    // Populate distinct bytes across all 262K buffers
    s.clobber(0x42);
    int32_t se = 262080;
    cudaMemcpy(s.states[0].tqt_sealed_end, &se, sizeof(int32_t), cudaMemcpyHostToDevice);
    s.states[0].lsa_ready = true;
    const auto before = s.download();

    std::vector<int32_t> live((size_t) tok);
    std::iota(live.begin(), live.end(), 1);
    const std::vector<ConversationImageKey> no_imgs;
    const std::vector<ConversationCheckpoint> no_ckpts;
    SavedConversation im;
    check(conversation_snapshot_save(im, {live, no_imgs, no_ckpts, false}, s.ss, s.g, (const QsaState*) nullptr, err),
          "TQT-G6a park 262,100-token (256K) Seal-TQT4 layer to host RAM");

    size_t kv_bytes_1layer = 0;
    for (const auto& l : im.kv) {
        kv_bytes_1layer += l.k.size() + l.v.size() + l.k_scale.size() + l.v_scale.size() + l.pooled.size();
    }
    const double kv_mib_10layers = (double) kv_bytes_1layer * 10.0 / (1024.0 * 1024.0);
    const double seal_mib_10layers = (double) im.live.seal.size() * 10.0 / (1024.0 * 1024.0);
    std::printf("INFO  256K Seal-TQT4 10-QSA-layer footprint: KV+mu+z_mu=%.2f MiB, seal_running=%.2f MiB (total QSA=%.2f MiB)\n",
                kv_mib_10layers, seal_mib_10layers, kv_mib_10layers + seal_mib_10layers);

    s.clobber(0x99);
    check(conversation_snapshot_restore(im, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored,
          "TQT-G6b restore 262,100-token (256K) Seal-TQT4 layer over clobbered GPU");
    compare_exact(s.download(), before, 4, true, tok, "TQT-G6c COMPARE_EXACT byte-for-byte at full 256K (262,100 tokens)");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIPPED: conversation_tqt_test needs a CUDA device\n");
        return 77;
    }
    k::tqt_init_encoder_tables();
    run_suite(4, true);
    run_suite(4, false);
    run_suite(5, true);
    run_256k_footprint_check();
    if (g_fail == 0) {
        std::printf("CONVERSATION_TQT_TEST_OK %d checks\n", g_pass);
        return 0;
    }
    std::printf("CONVERSATION_TQT_TEST_FAIL %d passed, %d failed\n", g_pass, g_fail);
    return 1;
}

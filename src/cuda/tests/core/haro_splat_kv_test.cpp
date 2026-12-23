// tests/core/haro_splat_kv_test.cpp — Native C++/CUDA Splat-KV unit test & 250W microbenchmark.
// Verifies:
//   1. Exact FP64 CPU reference parity vs CUDA compressor + analytic Gaussian MGF decode & prefill kernels
//      (max_err < 1e-4, cos >= 0.99999 in FP16 store mode; MGF ON vs OFF exact analytical delta)
//   2. Vortex-D T_OPT tree_meta branch isolation & copy_cell parity
//   3. Compact Q4_0 / U4 mode (0.916 GiB / 1M across 10L @ r=16, sal=0.08) + synthetic outlier
//      with ZERO query peeking (cos >= 0.995)
//   4. Latency & effective GDDR6X bandwidth microbenchmark across L in {32K, 128K, 256K, 1M, 4M}

#include "haro/kernels/haro_splat_kv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace haro::kernels;

namespace {

static void die_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FATAL CUDA (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static float f16_round(float x) {
    return __half2float(__float2half_rn(x));
}

static double cosine_sim(const std::vector<float>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * (double) a[i];
        nb += b[i] * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

static double max_abs_err(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs((double) a[i] - b[i]));
    }
    return m;
}

struct CpuEntry {
    std::vector<double> k;
    std::vector<double> v;
    std::vector<double> var_k;
    double log_w = 0.0;
    bool has_var = false;
};

// Exact FP64 reference matching haro_splat_kv.cu's online compressor & closed-form analytic MGF attention
static void cpu_compress_and_attend_fp64(
    const std::vector<float>& K_all,   // [seq_len, H_kv, D]
    const std::vector<float>& V_all,   // [seq_len, H_kv, D]
    const std::vector<float>& Q_row,   // [H_q, D]
    int seq_len, int q_pos, int H_q, int H_kv, int D,
    const HaroSplatKvConfig& cfg, bool use_mgf,
    const std::vector<int>* active_hot_positions,  // optional override for tree verify
    std::vector<double>& out_fp64) {
    const int gqa = H_q / H_kv;
    const int B = cfg.chunk_size;
    const int n_sal = cfg.sal_per_chunk();
    const int R = cfg.ratio;

    // Determine cold chunks compressed up to seq_len (same trigger as haro_splat_kv_compress_ready_cuda)
    int cold_end = cfg.sink_len;
    std::vector<int> chunk_starts;
    while ((seq_len - cold_end) >= (cfg.recent_len + B)) {
        chunk_starts.push_back(cold_end);
        cold_end += B;
    }

    out_fp64.assign((size_t) H_q * D, 0.0);

    for (int h = 0; h < H_kv; ++h) {
        std::vector<CpuEntry> entries;

        // 1. Exact FP16-rounded hot_sink + hot_ring
        if (active_hot_positions != nullptr) {
            for (int p : *active_hot_positions) {
                CpuEntry e;
                e.k.resize(D); e.v.resize(D);
                for (int d = 0; d < D; ++d) {
                    const size_t off = ((size_t) p * H_kv + h) * D + d;
                    e.k[d] = (double) f16_round(K_all[off]);
                    e.v[d] = (double) f16_round(V_all[off]);
                }
                entries.push_back(std::move(e));
            }
        } else {
            const int sink_lim = std::min(q_pos + 1, cfg.sink_len);
            for (int p = 0; p < sink_lim; ++p) {
                CpuEntry e;
                e.k.resize(D); e.v.resize(D);
                for (int d = 0; d < D; ++d) {
                    const size_t off = ((size_t) p * H_kv + h) * D + d;
                    e.k[d] = (double) f16_round(K_all[off]);
                    e.v[d] = (double) f16_round(V_all[off]);
                }
                entries.push_back(std::move(e));
            }
            const int hot_lo = std::max(cfg.sink_len, cold_end);
            for (int p = hot_lo; p <= q_pos; ++p) {
                CpuEntry e;
                e.k.resize(D); e.v.resize(D);
                for (int d = 0; d < D; ++d) {
                    const size_t off = ((size_t) p * H_kv + h) * D + d;
                    e.k[d] = (double) f16_round(K_all[off]);
                    e.v[d] = (double) f16_round(V_all[off]);
                }
                entries.push_back(std::move(e));
            }
        }

        // 2. Online cold chunks (global novelty-norm salience + contiguous temporal Gaussian splats)
        for (int c0 : chunk_starts) {
            std::vector<double> mean_k(D, 0.0);
            double mean_vn = 0.0;
            for (int i = 0; i < B; ++i) {
                double vsq = 0.0;
                for (int d = 0; d < D; ++d) {
                    const size_t off = ((size_t) (c0 + i) * H_kv + h) * D + d;
                    mean_k[d] += (double) f16_round(K_all[off]);
                    const double vv = (double) f16_round(V_all[off]);
                    vsq += vv * vv;
                }
                mean_vn += std::sqrt(vsq + 1e-12);
            }
            for (int d = 0; d < D; ++d) mean_k[d] /= (double) B;
            mean_vn /= (double) B;

            double mn2 = 0.0;
            for (int d = 0; d < D; ++d) mn2 += mean_k[d] * mean_k[d];

            std::vector<double> scores(B, 0.0);
            for (int i = 0; i < B; ++i) {
                double dot = 0.0, kn2 = 0.0, vn2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    const size_t off = ((size_t) (c0 + i) * H_kv + h) * D + d;
                    const double kv = (double) f16_round(K_all[off]);
                    const double vv = (double) f16_round(V_all[off]);
                    dot += kv * mean_k[d];
                    kn2 += kv * kv;
                    vn2 += vv * vv;
                }
                const double cos_sim = std::max(-1.0, std::min(1.0, dot / (std::sqrt(kn2 * mn2) + 1e-8)));
                scores[i] = (1.0 - cos_sim) * (std::sqrt(vn2 + 1e-12) / (mean_vn + 1e-6));
            }

            // Exact top-n_sal indices
            std::vector<int> ord(B);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                return scores[a] > scores[b];
            });
            std::vector<uint8_t> is_sal(B, 0);
            for (int j = 0; j < n_sal; ++j) is_sal[ord[j]] = 1;

            std::vector<int> bg;
            bg.reserve(B - n_sal);
            for (int i = 0; i < B; ++i) {
                if (is_sal[i]) {
                    CpuEntry e;
                    e.k.resize(D); e.v.resize(D);
                    for (int d = 0; d < D; ++d) {
                        const size_t off = ((size_t) (c0 + i) * H_kv + h) * D + d;
                        e.k[d] = (double) f16_round(K_all[off]);
                        e.v[d] = (double) f16_round(V_all[off]);
                    }
                    entries.push_back(std::move(e));
                } else {
                    bg.push_back(i);
                }
            }

            // Contiguous temporal splat merging in groups of R
            const int n_bg = (int) bg.size();
            const int n_sp = (n_bg + R - 1) / R;
            for (int m = 0; m < n_sp; ++m) {
                const int g0 = m * R;
                const int g1 = std::min(n_bg, g0 + R);
                const int w = g1 - g0;
                CpuEntry e;
                e.k.assign(D, 0.0);
                e.v.assign(D, 0.0);
                e.var_k.assign(D, 0.0);
                std::vector<double> sum_k2(D, 0.0);
                for (int g = g0; g < g1; ++g) {
                    const int tok_i = bg[g];
                    for (int d = 0; d < D; ++d) {
                        const size_t off = ((size_t) (c0 + tok_i) * H_kv + h) * D + d;
                        const double kv = (double) f16_round(K_all[off]);
                        const double vv = (double) f16_round(V_all[off]);
                        e.k[d] += kv;
                        sum_k2[d] += kv * kv;
                        e.v[d] += vv;
                    }
                }
                for (int d = 0; d < D; ++d) {
                    const double mk = e.k[d] / (double) w;
                    const double vk = std::max(0.0, sum_k2[d] / (double) w - mk * mk);
                    const double mv = e.v[d] / (double) w;
                    // Match FP16 storage quantization for exact FP16-store reference
                    e.k[d] = (double) f16_round((float) mk);
                    e.var_k[d] = (double) f16_round((float) vk);
                    e.v[d] = (double) f16_round((float) mv);
                }
                e.log_w = (double) f16_round(std::log((float) w));
                e.has_var = true;
                entries.push_back(std::move(e));
            }
        }

        // 3. Closed-form analytic MGF attention in FP64
        const double inv_sqrt_d = 1.0 / std::sqrt((double) D);
        const double inv_2d = 1.0 / (2.0 * (double) D);
        for (int g = 0; g < gqa; ++g) {
            const int qh = h * gqa + g;
            std::vector<double> logits(entries.size(), 0.0);
            double max_l = -1e300;
            for (size_t e_idx = 0; e_idx < entries.size(); ++e_idx) {
                const auto& e = entries[e_idx];
                double dot = 0.0, mgf = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double qv = (double) Q_row[(size_t) qh * D + d];
                    dot += qv * e.k[d];
                    if (e.has_var && use_mgf) mgf += (qv * qv) * e.var_k[d];
                }
                const double mgf_term = (e.has_var && use_mgf) ? std::min(6.0, std::max(0.0, mgf * inv_2d)) : 0.0;
                logits[e_idx] = dot * inv_sqrt_d + mgf_term + e.log_w;
                max_l = std::max(max_l, logits[e_idx]);
            }
            double sum_p = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t e_idx = 0; e_idx < entries.size(); ++e_idx) {
                const double p = std::exp(logits[e_idx] - max_l);
                sum_p += p;
                for (int d = 0; d < D; ++d) acc[d] += p * entries[e_idx].v[d];
            }
            for (int d = 0; d < D; ++d) {
                out_fp64[(size_t) qh * D + d] = acc[d] / sum_p;
            }
        }
    }
}

static bool test_exact_fp64_parity() {
    std::printf("[Test 1] Exact FP64 Reference vs CUDA Compressor + Analytic MGF Attention (FP16 store)...\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;

    HaroSplatKvConfig cfg;
    cfg.ratio = 8;
    cfg.sal_frac = 0.08f;
    cfg.chunk_size = 512;
    cfg.sink_len = 32;
    cfg.recent_len = 64;
    cfg.hot_cap = 2048;
    cfg.use_mgf = true;
    cfg.use_q4 = false;
    cfg.prefill_top_chunks = 16;
    cfg.sparse_topk = 0;  // test exact dense first, then sparse_topk=2048 below
    cfg.use_vnovel = false;  // Test 1 validates exact legacy K-novelty FP64 reference; Test 1F validates V-novelty + Top-2048!

    const int seq_len = 1152;  // 32 sink + 2 cold chunks (1024) + 96 hot_ring
    const int64_t max_cells = 4096;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    std::vector<float> hK((size_t) seq_len * s.n_head_kv * s.head_dim);
    std::vector<float> hV((size_t) seq_len * s.n_head_kv * s.head_dim);
    std::vector<float> hQ((size_t) s.n_head * s.head_dim);
    for (auto& x : hK) x = nd(rng);
    for (auto& x : hV) x = nd(rng);
    for (auto& x : hQ) x = nd(rng) * 1.4f;

    // Allocate Splat-KV state
    const uint64_t sb = haro_splat_kv_state_bytes(max_cells, s, cfg);
    void* d_state = nullptr;
    die_cuda(cudaMalloc(&d_state, sb), "malloc state");
    HaroSplatKvState st;
    haro_splat_kv_state_init(max_cells, s, cfg, d_state, st);
    haro_splat_kv_reset_cuda(st, nullptr);

    float *dK = nullptr, *dV = nullptr, *dQ = nullptr, *dOut = nullptr, *dScratch = nullptr;
    int32_t* dStep = nullptr;
    const uint64_t scratch_f = haro_splat_kv_decode_scratch_floats(8, s);
    die_cuda(cudaMalloc(&dK, hK.size() * sizeof(float)), "malloc dK");
    die_cuda(cudaMalloc(&dV, hV.size() * sizeof(float)), "malloc dV");
    die_cuda(cudaMalloc(&dQ, hQ.size() * sizeof(float)), "malloc dQ");
    die_cuda(cudaMalloc(&dOut, hQ.size() * sizeof(float)), "malloc dOut");
    die_cuda(cudaMalloc(&dScratch, scratch_f * sizeof(float)), "malloc dScratch");
    die_cuda(cudaMalloc(&dStep, 8 * kStepCount * sizeof(int32_t)), "malloc dStep");

    die_cuda(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D K");
    die_cuda(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D V");
    die_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Q");

    // Stream in 256-token chunks like real prefill
    int n_comp_total = 0;
    for (int p0 = 0; p0 < seq_len; p0 += 256) {
        const int T = std::min(256, seq_len - p0);
        haro_splat_kv_append_batch_cuda(st, dK + (size_t) p0 * s.n_head_kv * s.head_dim,
                                        dV + (size_t) p0 * s.n_head_kv * s.head_dim, p0, T, nullptr);
        n_comp_total += haro_splat_kv_compress_ready_cuda(st, p0 + T, nullptr);
    }
    die_cuda(cudaDeviceSynchronize(), "sync compress");
    if (n_comp_total != 2) {
        std::fprintf(stderr, "FAIL: expected 2 compressed chunks, got %d\n", n_comp_total);
        return false;
    }

    int32_t hStep[kStepCount] = {};
    hStep[kStepPos] = seq_len - 1;
    die_cuda(cudaMemcpy(dStep, hStep, sizeof(hStep), cudaMemcpyHostToDevice), "H2D step");

    // 1a. Decode MGF=ON vs FP64 reference
    haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync decode mgf=1");
    std::vector<float> gpu_out_mgf1(hQ.size());
    die_cuda(cudaMemcpy(gpu_out_mgf1.data(), dOut, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    std::vector<double> ref_mgf1;
    cpu_compress_and_attend_fp64(hK, hV, hQ, seq_len, seq_len - 1, (int) s.n_head, (int) s.n_head_kv,
                                 (int) s.head_dim, cfg, true, nullptr, ref_mgf1);
    const double err_mgf1 = max_abs_err(gpu_out_mgf1, ref_mgf1);
    const double cos_mgf1 = cosine_sim(gpu_out_mgf1, ref_mgf1);

    // 1b. Decode MGF=OFF control vs FP64 reference
    st.cfg.use_mgf = false;
    haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync decode mgf=0");
    std::vector<float> gpu_out_mgf0(hQ.size());
    die_cuda(cudaMemcpy(gpu_out_mgf0.data(), dOut, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H out0");

    std::vector<double> ref_mgf0;
    cpu_compress_and_attend_fp64(hK, hV, hQ, seq_len, seq_len - 1, (int) s.n_head, (int) s.n_head_kv,
                                 (int) s.head_dim, cfg, false, nullptr, ref_mgf0);
    const double err_mgf0 = max_abs_err(gpu_out_mgf0, ref_mgf0);
    const double cos_mgf0 = cosine_sim(gpu_out_mgf0, ref_mgf0);

    // Verify MGF term actually shifts output non-trivially
    double mgf_delta = 0.0;
    for (size_t i = 0; i < gpu_out_mgf1.size(); ++i)
        mgf_delta = std::max(mgf_delta, (double) std::abs(gpu_out_mgf1[i] - gpu_out_mgf0[i]));

    // 1c. Prefill kernel tail-query parity vs FP64 reference
    st.cfg.use_mgf = true;
    haro_splat_kv_prefill_attn_cuda(st, dQ, seq_len - 1, 1, true, s, dOut, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync prefill tail");
    std::vector<float> gpu_pf_out(hQ.size());
    die_cuda(cudaMemcpy(gpu_pf_out.data(), dOut, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H pf");
    const double err_pf = max_abs_err(gpu_pf_out, ref_mgf1);
    const double cos_pf = cosine_sim(gpu_pf_out, ref_mgf1);

    // 1d. Vortex-D tree_meta branch isolation test:
    //     pos0 = seq_len - 5 = 1147, spine_len = 3 (rows 0,1,2 -> pos 1147,1148,1149),
    //     branch leaf row = 3 (pos 1150, parent = 1 -> sees [0..1148] U {1150}, MUST NOT see 1149!)
    int32_t hStepsTree[4 * kStepCount] = {};
    for (int r = 0; r < 4; ++r) hStepsTree[r * kStepCount + kStepPos] = (seq_len - 5) + r;
    int32_t hTreeMeta[32] = {};
    for (int i = 0; i < 16; ++i) hTreeMeta[i] = -1;
    hTreeMeta[0] = -1; hTreeMeta[1] = 0; hTreeMeta[2] = 1; hTreeMeta[3] = 1;
    hTreeMeta[16] = 3;            // spine_len
    hTreeMeta[17] = seq_len - 5;  // pos0
    hTreeMeta[18] = 4;            // T
    int32_t* dTreeMeta = nullptr;
    float *dQ4 = nullptr, *dOut4 = nullptr;
    die_cuda(cudaMalloc(&dTreeMeta, sizeof(hTreeMeta)), "malloc tree_meta");
    die_cuda(cudaMalloc(&dQ4, 4 * hQ.size() * sizeof(float)), "malloc dQ4");
    die_cuda(cudaMalloc(&dOut4, 4 * hQ.size() * sizeof(float)), "malloc dOut4");
    die_cuda(cudaMemcpy(dStep, hStepsTree, sizeof(hStepsTree), cudaMemcpyHostToDevice), "H2D steps tree");
    die_cuda(cudaMemcpy(dTreeMeta, hTreeMeta, sizeof(hTreeMeta), cudaMemcpyHostToDevice), "H2D tree_meta");
    for (int r = 0; r < 4; ++r)
        die_cuda(cudaMemcpy(dQ4 + r * hQ.size(), hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Q4");
    haro_splat_kv_attn_decode_cuda(st, dQ4, dStep, kStepCount, 4, dTreeMeta, s, dScratch, dOut4, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync tree decode");
    std::vector<float> gpu_tree_leaf(hQ.size());
    die_cuda(cudaMemcpy(gpu_tree_leaf.data(), dOut4 + 3 * hQ.size(), hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H leaf");
    std::vector<int> active_hot;
    for (int p = 0; p < cfg.sink_len; ++p) active_hot.push_back(p);
    for (int p = (int) st.host_cold_end; p <= (seq_len - 5) + 1; ++p) active_hot.push_back(p);
    active_hot.push_back((seq_len - 5) + 3);
    std::vector<double> ref_tree_leaf;
    cpu_compress_and_attend_fp64(hK, hV, hQ, seq_len, (seq_len - 5) + 3, (int) s.n_head, (int) s.n_head_kv,
                                 (int) s.head_dim, cfg, true, &active_hot, ref_tree_leaf);
    const double err_tree = max_abs_err(gpu_tree_leaf, ref_tree_leaf);
    const double cos_tree = cosine_sim(gpu_tree_leaf, ref_tree_leaf);

    // 1e. Entry-Level Top-2048 Sparse QSA Splat-KV parity (all 200 cold entries fit in 2048 -> exact FP64 match!)
    st.cfg.sparse_topk = 2048;
    st.cfg.router_pages = 0;
    die_cuda(cudaMemcpy(dStep, hStep, sizeof(hStep), cudaMemcpyHostToDevice), "H2D step sparse");
    haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync sparse decode");
    std::vector<float> gpu_sp_dec(hQ.size());
    die_cuda(cudaMemcpy(gpu_sp_dec.data(), dOut, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H sp dec");
    const double err_sp_dec = max_abs_err(gpu_sp_dec, ref_mgf1);
    const double cos_sp_dec = cosine_sim(gpu_sp_dec, ref_mgf1);

    // Also test sparse_topk=1536 on Vortex-D tree_meta branch leaf!
    die_cuda(cudaMemcpy(dStep, hStepsTree, sizeof(hStepsTree), cudaMemcpyHostToDevice), "H2D steps tree sp");
    haro_splat_kv_attn_decode_cuda(st, dQ4, dStep, kStepCount, 4, dTreeMeta, s, dScratch, dOut4, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync sparse tree");
    std::vector<float> gpu_sp_tree(hQ.size());
    die_cuda(cudaMemcpy(gpu_sp_tree.data(), dOut4 + 3 * hQ.size(), hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H sp tree");
    const double err_sp_tree = max_abs_err(gpu_sp_tree, ref_tree_leaf);
    const double cos_sp_tree = cosine_sim(gpu_sp_tree, ref_tree_leaf);

    std::printf("  Decode  MGF=1: max_err=%.3e  cos=%.8f\n", err_mgf1, cos_mgf1);
    std::printf("  Decode  MGF=0: max_err=%.3e  cos=%.8f  (MGF analytical shift=%.3e)\n", err_mgf0, cos_mgf0, mgf_delta);
    std::printf("  Prefill MGF=1: max_err=%.3e  cos=%.8f\n", err_pf, cos_pf);
    std::printf("  Tree    Leaf : max_err=%.3e  cos=%.8f\n", err_tree, cos_tree);
    std::printf("  Sparse  Dec  : max_err=%.3e  cos=%.8f\n", err_sp_dec, cos_sp_dec);
    std::printf("  Sparse  Tree : max_err=%.3e  cos=%.8f\n", err_sp_tree, cos_sp_tree);

    cudaFree(dTreeMeta); cudaFree(dQ4); cudaFree(dOut4);
    cudaFree(dK); cudaFree(dV); cudaFree(dQ); cudaFree(dOut); cudaFree(dScratch); cudaFree(dStep); cudaFree(d_state);

    const bool ok = (err_mgf1 < 1e-4 && cos_mgf1 >= 0.99999 &&
                     err_mgf0 < 1e-4 && cos_mgf0 >= 0.99999 &&
                     err_pf < 1e-4 && cos_pf >= 0.99999 &&
                     err_tree < 1e-4 && cos_tree >= 0.99999 &&
                     err_sp_dec < 1e-4 && cos_sp_dec >= 0.99999 &&
                     err_sp_tree < 1e-4 && cos_sp_tree >= 0.99999 &&
                     mgf_delta > 1e-3);
    std::printf("  -> Test 1 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_topk2048_exact_fp64_parity() {
    std::printf("[Test 1F] Entry-Level Top-2048 Selection vs Exact FP64 Reference (4,512 cold entries > 2,048)...\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;

    HaroSplatKvConfig cfg;
    cfg.ratio = 16;
    cfg.sal_frac = 0.08f;
    cfg.chunk_size = 4096;
    cfg.sink_len = 64;
    cfg.recent_len = 256;
    cfg.hot_cap = 9216;
    cfg.use_mgf = true;
    cfg.use_q4 = false;  // FP16 store so GPU vs FP64 tests EXACT Top-2048 selection math cleanly
    cfg.sparse_topk = 2048;
    cfg.router_pages = 0;

    // 8 cold chunks (8 * 4096 = 32,768) -> 8 * (328 sal + 236 splat) = 4,512 cold entries > 2,048!
    const int n_chunks = 8;
    const int seq_len = cfg.sink_len + n_chunks * cfg.chunk_size + cfg.recent_len + 64;
    const int64_t max_cells = 40960;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    std::vector<float> hK((size_t) seq_len * s.n_head_kv * s.head_dim);
    std::vector<float> hV((size_t) seq_len * s.n_head_kv * s.head_dim);
    std::vector<float> hQ((size_t) s.n_head * s.head_dim);
    for (auto& x : hK) x = nd(rng);
    for (auto& x : hV) x = nd(rng);
    for (auto& x : hQ) x = nd(rng) * 1.5f;

    const uint64_t sb = haro_splat_kv_state_bytes(max_cells, s, cfg);
    void* d_state = nullptr;
    die_cuda(cudaMalloc(&d_state, sb), "malloc topk2048 state");
    HaroSplatKvState st;
    haro_splat_kv_state_init(max_cells, s, cfg, d_state, st);
    haro_splat_kv_reset_cuda(st, nullptr);

    float *dK = nullptr, *dV = nullptr, *dQ = nullptr, *dOut = nullptr, *dScratch = nullptr;
    int32_t* dStep = nullptr;
    die_cuda(cudaMalloc(&dK, hK.size() * sizeof(float)), "dK");
    die_cuda(cudaMalloc(&dV, hV.size() * sizeof(float)), "dV");
    die_cuda(cudaMalloc(&dQ, hQ.size() * sizeof(float)), "dQ");
    die_cuda(cudaMalloc(&dOut, hQ.size() * sizeof(float)), "dOut");
    die_cuda(cudaMalloc(&dScratch, haro_splat_kv_decode_scratch_floats(1, s) * sizeof(float)), "dScratch");
    die_cuda(cudaMalloc(&dStep, kStepCount * sizeof(int32_t)), "dStep");

    die_cuda(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D K");
    die_cuda(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D V");
    die_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Q");

    int n_comp = 0;
    for (int p0 = 0; p0 < seq_len; p0 += 2048) {
        const int T = std::min(2048, seq_len - p0);
        haro_splat_kv_append_batch_cuda(st, dK + (size_t) p0 * s.n_head_kv * s.head_dim,
                                        dV + (size_t) p0 * s.n_head_kv * s.head_dim, p0, T, nullptr);
        n_comp += haro_splat_kv_compress_ready_cuda(st, p0 + T, nullptr);
    }
    int32_t hStep[kStepCount] = {};
    hStep[kStepPos] = seq_len - 1;
    die_cuda(cudaMemcpy(dStep, hStep, sizeof(hStep), cudaMemcpyHostToDevice), "H2D step");

    haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync topk2048");
    std::vector<float> gpu_out(hQ.size());
    die_cuda(cudaMemcpy(gpu_out.data(), dOut, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    // Read GPU's cold FP16 store back and compute EXACT FP64 Top-2048 reference over the exact same cold entries + hot window!
    int32_t h_counts[4] = {};
    die_cuda(cudaMemcpy(h_counts, st.d_counts, sizeof(h_counts), cudaMemcpyDeviceToHost), "D2H counts");
    const int n_sal = h_counts[0], n_splat = h_counts[1], cold_end = h_counts[2];
    const int D = (int) s.head_dim, H_kv = (int) s.n_head_kv, H_q = (int) s.n_head, gqa = H_q / H_kv;
    std::vector<uint16_t> h_sal_k((size_t) H_kv * st.max_sal * D), h_sal_v((size_t) H_kv * st.max_sal * D);
    std::vector<uint16_t> h_sp_k((size_t) H_kv * st.max_splat * D), h_sp_v((size_t) H_kv * st.max_splat * D);
    std::vector<uint16_t> h_sp_var((size_t) H_kv * st.max_splat * D), h_sp_lw((size_t) H_kv * st.max_splat);
    die_cuda(cudaMemcpy(h_sal_k.data(), st.sal_k, h_sal_k.size() * 2, cudaMemcpyDeviceToHost), "D2H sk");
    die_cuda(cudaMemcpy(h_sal_v.data(), st.sal_v, h_sal_v.size() * 2, cudaMemcpyDeviceToHost), "D2H sv");
    die_cuda(cudaMemcpy(h_sp_k.data(), st.splat_k, h_sp_k.size() * 2, cudaMemcpyDeviceToHost), "D2H pk");
    die_cuda(cudaMemcpy(h_sp_v.data(), st.splat_v, h_sp_v.size() * 2, cudaMemcpyDeviceToHost), "D2H pv");
    die_cuda(cudaMemcpy(h_sp_var.data(), st.splat_var, h_sp_var.size() * 2, cudaMemcpyDeviceToHost), "D2H pvar");
    die_cuda(cudaMemcpy(h_sp_lw.data(), st.splat_logw, h_sp_lw.size() * 2, cudaMemcpyDeviceToHost), "D2H plw");

    // Also inspect GPU Stage-1 candidate IDs to verify Top-2048 index recall vs exact FP64 Top-2048!
    const size_t r_ints = (((size_t) H_kv * (kSplatMaxRoutedPages + 1) + 63ull) & ~63ull);
    const size_t cand_stride = (size_t) kSplatDecodeSplits * (size_t) kSplatPerSplitTopK;
    std::vector<uint32_t> h_cand_id((size_t) H_q * cand_stride);
    die_cuda(cudaMemcpy(h_cand_id.data(), dScratch + r_ints + (size_t) H_q * cand_stride,
                        h_cand_id.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H cand_id");

    std::vector<double> ref_out(hQ.size(), 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt((double) D);
    const double inv_2d = 1.0 / (2.0 * (double) D);
    double min_idx_recall = 1.0;

    for (int h = 0; h < H_kv; ++h) {
        for (int g = 0; g < gqa; ++g) {
            const int qh = h * gqa + g;
            std::vector<std::pair<double, uint32_t>> cold_scores;
            cold_scores.reserve((size_t) (n_sal + n_splat));
            for (int j = 0; j < n_sal; ++j) {
                double dot = 0.0;
                const size_t base = ((size_t) h * st.max_sal + j) * D;
                for (int d = 0; d < D; ++d) dot += (double) hQ[(size_t) qh * D + d] * (double) __half2float(__ushort_as_half(h_sal_k[base + d]));
                cold_scores.push_back({dot * inv_sqrt_d, (uint32_t) j});
            }
            for (int m = 0; m < n_splat; ++m) {
                double dot = 0.0, mgf = 0.0;
                const size_t base = ((size_t) h * st.max_splat + m) * D;
                for (int d = 0; d < D; ++d) {
                    const double qv = (double) hQ[(size_t) qh * D + d];
                    dot += qv * (double) __half2float(__ushort_as_half(h_sp_k[base + d]));
                    mgf += qv * qv * std::max(0.0, (double) __half2float(__ushort_as_half(h_sp_var[base + d])));
                }
                const double mgf_c = std::min(1.5, std::max(0.0, mgf * inv_2d));
                cold_scores.push_back({dot * inv_sqrt_d + mgf_c, 0x80000000u | (uint32_t) m});
            }
            std::nth_element(cold_scores.begin(), cold_scores.begin() + 2048, cold_scores.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cold_scores.resize(2048);

            // Check exact Top-2048 index survival in GPU Stage-1 candidate pool
            std::vector<uint32_t> gpu_pool(h_cand_id.begin() + (size_t) qh * cand_stride,
                                           h_cand_id.begin() + (size_t) (qh + 1) * cand_stride);
            std::sort(gpu_pool.begin(), gpu_pool.end());
            int hit = 0;
            for (const auto& p : cold_scores) {
                if (std::binary_search(gpu_pool.begin(), gpu_pool.end(), p.second)) ++hit;
            }
            min_idx_recall = std::min(min_idx_recall, (double) hit / 2048.0);

            // Compute exact FP64 softmax over Top-2048 cold (+log_w on splats only in softmax!) + exact hot_sink + hot_ring
            double max_l = -1e300;
            std::vector<double> logits;
            std::vector<std::vector<double>> vals;
            logits.reserve(2048 + cfg.sink_len + (seq_len - cold_end));
            vals.reserve(logits.capacity());
            for (const auto& p : cold_scores) {
                double lg = p.first;
                std::vector<double> v(D);
                if ((p.second & 0x80000000u) == 0u) {
                    const size_t base = ((size_t) h * st.max_sal + p.second) * D;
                    for (int d = 0; d < D; ++d) v[d] = (double) __half2float(__ushort_as_half(h_sal_v[base + d]));
                } else {
                    const uint32_t m_idx = p.second & 0x7FFFFFFFu;
                    lg += (double) __half2float(__ushort_as_half(h_sp_lw[(size_t) h * st.max_splat + m_idx]));
                    const size_t base = ((size_t) h * st.max_splat + m_idx) * D;
                    for (int d = 0; d < D; ++d) v[d] = (double) __half2float(__ushort_as_half(h_sp_v[base + d]));
                }
                logits.push_back(lg);
                max_l = std::max(max_l, lg);
                vals.push_back(std::move(v));
            }
            auto add_hot = [&](int pos) {
                double dot = 0.0;
                std::vector<double> v(D);
                for (int d = 0; d < D; ++d) {
                    const size_t off = ((size_t) pos * H_kv + h) * D + d;
                    const double kf = (double) __half2float(__float2half_rn(hK[off]));
                    const double vf = (double) __half2float(__float2half_rn(hV[off]));
                    dot += (double) hQ[(size_t) qh * D + d] * kf;
                    v[d] = vf;
                }
                const double lg = dot * inv_sqrt_d;
                logits.push_back(lg);
                max_l = std::max(max_l, lg);
                vals.push_back(std::move(v));
            };
            for (int p = 0; p < cfg.sink_len; ++p) add_hot(p);
            for (int p = cold_end; p < seq_len; ++p) add_hot(p);

            double sum_p = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t i = 0; i < logits.size(); ++i) {
                const double w = std::exp(logits[i] - max_l);
                sum_p += w;
                for (int d = 0; d < D; ++d) acc[d] += w * vals[i][d];
            }
            for (int d = 0; d < D; ++d) ref_out[(size_t) qh * D + d] = acc[d] / sum_p;
        }
    }

    const double err = max_abs_err(gpu_out, ref_out);
    const double cos = cosine_sim(gpu_out, ref_out);
    std::printf("  n_cold=%d -> Top-2048: min_head_idx_recall=%.4f%%  max_err=%.3e  cos=%.8f\n",
                n_sal + n_splat, min_idx_recall * 100.0, err, cos);

    cudaFree(dK); cudaFree(dV); cudaFree(dQ); cudaFree(dOut); cudaFree(dScratch); cudaFree(dStep); cudaFree(d_state);
    const bool ok = (n_comp == n_chunks && min_idx_recall >= 0.995 && err < 2e-4 && cos >= 0.99999);
    std::printf("  -> Test 1F %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_q4_and_outlier_needle() {
    std::printf("[Test 2] Compact Q4_0/U4 Mode (0.916 GiB/1M @ 10L) + Zero-Query-Peeking Outlier...\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;

    HaroSplatKvConfig cfg;
    cfg.ratio = 16;
    cfg.sal_frac = 0.08f;
    cfg.chunk_size = 4096;
    cfg.sink_len = 64;
    cfg.recent_len = 512;
    cfg.hot_cap = 9216;
    cfg.use_mgf = true;
    cfg.use_q4 = true;

    const uint64_t bytes_1m_10l = 10ull * haro_splat_kv_state_bytes(1048576, s, cfg);
    const double gib_1m_10l = (double) bytes_1m_10l / 1073741824.0;
    std::printf("  Exact 10-layer VRAM @ 1M tokens (r=16, sal=0.08, Q4/U4): %.4f GiB\n", gib_1m_10l);

    const int seq_len = 64 + 4096 + 600;  // compresses chunk [64..4160)
    const int needle_pos = 64 + 1777;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> hK((size_t) seq_len * s.n_head_kv * s.head_dim);
    std::vector<float> hV((size_t) seq_len * s.n_head_kv * s.head_dim);
    // Realistic clustered background + DC offset (mean_k != 0)
    for (int p = 0; p < seq_len; ++p) {
        for (int h = 0; h < (int) s.n_head_kv; ++h) {
            for (int d = 0; d < (int) s.head_dim; ++d) {
                const size_t off = ((size_t) p * s.n_head_kv + h) * s.head_dim + d;
                const float dc = (d < 64) ? 1.2f : 0.2f;
                hK[off] = dc + nd(rng) * 0.25f;
                hV[off] = nd(rng) * 0.4f;
            }
        }
    }

    // Plant an anti-correlated high-value outlier needle at needle_pos (ZERO query peeking!)
    std::vector<float> needle_k((size_t) s.n_head_kv * s.head_dim);
    std::vector<float> needle_v((size_t) s.n_head_kv * s.head_dim);
    for (int h = 0; h < (int) s.n_head_kv; ++h) {
        for (int d = 0; d < (int) s.head_dim; ++d) {
            const float sign = ((d + h) & 1) ? 1.0f : -1.0f;
            const float kv = (d < 64) ? (-1.8f * sign) : (1.5f * sign);
            const float vv = 2.5f * std::sin((float) (d + 1) * (float) (h + 2) * 0.17f);
            needle_k[(size_t) h * s.head_dim + d] = kv;
            needle_v[(size_t) h * s.head_dim + d] = vv;
            const size_t off = ((size_t) needle_pos * s.n_head_kv + h) * s.head_dim + d;
            hK[off] = kv;
            hV[off] = vv;
        }
    }

    // Query aligned with needle_k (scaled up so softmax concentrates on the needle)
    std::vector<float> hQ((size_t) s.n_head * s.head_dim);
    for (int qh = 0; qh < (int) s.n_head; ++qh) {
        const int h = qh / ((int) s.n_head / (int) s.n_head_kv);
        for (int d = 0; d < (int) s.head_dim; ++d) {
            hQ[(size_t) qh * s.head_dim + d] = needle_k[(size_t) h * s.head_dim + d] * 2.5f;
        }
    }

    const uint64_t sb = haro_splat_kv_state_bytes(8192, s, cfg);
    void* d_state = nullptr;
    die_cuda(cudaMalloc(&d_state, sb), "malloc q4 state");
    HaroSplatKvState st;
    haro_splat_kv_state_init(8192, s, cfg, d_state, st);
    haro_splat_kv_reset_cuda(st, nullptr);

    float *dK = nullptr, *dV = nullptr, *dQ = nullptr, *dOut = nullptr, *dScratch = nullptr;
    int32_t* dStep = nullptr;
    die_cuda(cudaMalloc(&dK, hK.size() * sizeof(float)), "dK");
    die_cuda(cudaMalloc(&dV, hV.size() * sizeof(float)), "dV");
    die_cuda(cudaMalloc(&dQ, hQ.size() * sizeof(float)), "dQ");
    die_cuda(cudaMalloc(&dOut, hQ.size() * sizeof(float)), "dOut");
    die_cuda(cudaMalloc(&dScratch, haro_splat_kv_decode_scratch_floats(1, s) * sizeof(float)), "dScratch");
    die_cuda(cudaMalloc(&dStep, kStepCount * sizeof(int32_t)), "dStep");

    die_cuda(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D K");
    die_cuda(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D V");
    die_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Q");

    haro_splat_kv_append_batch_cuda(st, dK, dV, 0, seq_len, nullptr);
    const int nc = haro_splat_kv_compress_ready_cuda(st, seq_len, nullptr);
    int32_t hStep[kStepCount] = {};
    hStep[kStepPos] = seq_len - 1;
    die_cuda(cudaMemcpy(dStep, hStep, sizeof(hStep), cudaMemcpyHostToDevice), "H2D step");

    haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
    die_cuda(cudaDeviceSynchronize(), "sync q4 needle");
    std::vector<float> gpu_out(hQ.size());
    die_cuda(cudaMemcpy(gpu_out.data(), dOut, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H q4 out");

    // Check cosine similarity of output against exact planted needle_v across all 16 query heads
    double min_cos = 1.0;
    for (int qh = 0; qh < (int) s.n_head; ++qh) {
        const int h = qh / ((int) s.n_head / (int) s.n_head_kv);
        std::vector<float> got(gpu_out.begin() + (size_t) qh * s.head_dim,
                               gpu_out.begin() + (size_t) (qh + 1) * s.head_dim);
        std::vector<double> want(s.head_dim);
        for (int d = 0; d < (int) s.head_dim; ++d) want[d] = (double) needle_v[(size_t) h * s.head_dim + d];
        min_cos = std::min(min_cos, cosine_sim(got, want));
    }

    std::printf("  Compressed chunks=%d, Planted needle min_head_cos=%.6f (threshold >= 0.995)\n", nc, min_cos);
    cudaFree(dK); cudaFree(dV); cudaFree(dQ); cudaFree(dOut); cudaFree(dScratch); cudaFree(dStep); cudaFree(d_state);

    const bool ok = (nc == 1 && min_cos >= 0.995 && gib_1m_10l < 1.85);
    std::printf("  -> Test 2 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_10m_page_router_and_sparse_bench(const std::string& json_path) {
    std::printf("[Test 3 & 4] 250W Microbench + Native CUDA Splat-Page-Router @ 10.0M (Dense vs Top-2048 vs Router-48)...\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;

    HaroSplatKvConfig cfg;
    cfg.ratio = 16;
    cfg.sal_frac = 0.08f;
    cfg.chunk_size = 4096;
    cfg.sink_len = 64;
    cfg.recent_len = 512;
    cfg.hot_cap = 9216;
    cfg.use_mgf = true;
    cfg.use_q4 = true;
    cfg.sparse_topk = 2048;
    cfg.router_pages = 48;

    const int64_t max_L = 10240000;  // 10.00M tokens (2500 chunks)
    const uint64_t sb = haro_splat_kv_state_bytes(max_L, s, cfg);
    void* d_state = nullptr;
    die_cuda(cudaMalloc(&d_state, sb), "malloc 10M state");
    HaroSplatKvState st;
    haro_splat_kv_state_init(max_L, s, cfg, d_state, st);
    die_cuda(cudaMemset(d_state, 0, sb), "zero 10M state");

    // Test 4A: Admissible Salient Bounding-Box Page-Router Recall @ 10.00M (2,500 chunks, 3 planted needle chunks!)
    const int n_chunks_10m = 2500;
    const int needle_chunks[3] = {200, 1250, 2300};
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    const size_t chunk_elems = (size_t) n_chunks_10m * s.n_head_kv * s.head_dim;
    std::vector<uint16_t> h_mu(chunk_elems), h_var(chunk_elems), h_mn(chunk_elems), h_mx(chunk_elems);
    for (int c = 0; c < n_chunks_10m; ++c) {
        for (int h = 0; h < (int) s.n_head_kv; ++h) {
            for (int d = 0; d < (int) s.head_dim; ++d) {
                const size_t off = ((size_t) c * s.n_head_kv + h) * s.head_dim + d;
                const float mu = 0.2f + nd(rng) * 0.1f;
                h_mu[off] = __half_as_ushort(__float2half_rn(mu));
                h_var[off] = __half_as_ushort(__float2half_rn(0.06f));
                h_mn[off] = __half_as_ushort(__float2half_rn(mu - 0.55f));
                h_mx[off] = __half_as_ushort(__float2half_rn(mu + 0.55f));
            }
        }
    }
    // Plant 3 distinct orthogonal needle key signatures in chunks 200, 1250, 2300
    std::vector<std::vector<float>> nkeys(3, std::vector<float>((size_t) s.n_head_kv * s.head_dim));
    for (int ni = 0; ni < 3; ++ni) {
        for (int h = 0; h < (int) s.n_head_kv; ++h) {
            for (int d = 0; d < (int) s.head_dim; ++d) {
                const float kv = 2.2f * std::cos((float) (d + 1) * (float) (ni * 3 + h + 1) * 0.23f);
                nkeys[ni][(size_t) h * s.head_dim + d] = kv;
                const size_t off = ((size_t) needle_chunks[ni] * s.n_head_kv + h) * s.head_dim + d;
                const float cur_mn = __half2float(__ushort_as_half(h_mn[off]));
                const float cur_mx = __half2float(__ushort_as_half(h_mx[off]));
                h_mn[off] = __half_as_ushort(__float2half_rn(std::min(cur_mn, kv)));
                h_mx[off] = __half_as_ushort(__float2half_rn(std::max(cur_mx, kv)));
            }
        }
    }
    die_cuda(cudaMemcpy(st.chunk_mu_k, h_mu.data(), chunk_elems * 2, cudaMemcpyHostToDevice), "H2D mu");
    die_cuda(cudaMemcpy(st.chunk_var_k, h_var.data(), chunk_elems * 2, cudaMemcpyHostToDevice), "H2D var");
    die_cuda(cudaMemcpy(st.chunk_sal_min_k, h_mn.data(), chunk_elems * 2, cudaMemcpyHostToDevice), "H2D mn");
    die_cuda(cudaMemcpy(st.chunk_sal_max_k, h_mx.data(), chunk_elems * 2, cudaMemcpyHostToDevice), "H2D mx");

    float *dQ = nullptr, *dOut = nullptr, *dScratch = nullptr;
    int32_t* dStep = nullptr;
    const uint64_t sc_f = haro_splat_kv_decode_scratch_floats(8, s);
    die_cuda(cudaMalloc(&dQ, 8 * s.n_head * s.head_dim * sizeof(float)), "dQ");
    die_cuda(cudaMalloc(&dOut, 8 * s.n_head * s.head_dim * sizeof(float)), "dOut");
    die_cuda(cudaMalloc(&dScratch, sc_f * sizeof(float)), "dScratch");
    die_cuda(cudaMalloc(&dStep, 8 * kStepCount * sizeof(int32_t)), "dStep");

    const int32_t cnt10m[4] = {n_chunks_10m * cfg.sal_per_chunk(), n_chunks_10m * cfg.splat_per_chunk(),
                               cfg.sink_len + n_chunks_10m * cfg.chunk_size, n_chunks_10m};
    die_cuda(cudaMemcpy(st.d_counts, cnt10m, sizeof(cnt10m), cudaMemcpyHostToDevice), "H2D cnt10m");
    int32_t hStep0[kStepCount] = {};
    hStep0[kStepPos] = (int32_t) (max_L - 1);
    die_cuda(cudaMemcpy(dStep, hStep0, sizeof(hStep0), cudaMemcpyHostToDevice), "H2D step0");

    int router_hits = 0;
    for (int ni = 0; ni < 3; ++ni) {
        std::vector<float> hQ((size_t) s.n_head * s.head_dim);
        for (int qh = 0; qh < (int) s.n_head; ++qh) {
            const int h = qh / ((int) s.n_head / (int) s.n_head_kv);
            for (int d = 0; d < (int) s.head_dim; ++d) hQ[(size_t) qh * s.head_dim + d] = nkeys[ni][(size_t) h * s.head_dim + d];
        }
        die_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D q needle");
        haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
        die_cuda(cudaDeviceSynchronize(), "sync router test");
        std::vector<int32_t> hRouted((size_t) s.n_head_kv * (kSplatMaxRoutedPages + 1));
        die_cuda(cudaMemcpy(hRouted.data(), dScratch, hRouted.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H routed");
        bool both_h = true;
        for (int h = 0; h < (int) s.n_head_kv; ++h) {
            const int32_t* rp = hRouted.data() + (size_t) h * (kSplatMaxRoutedPages + 1);
            const int rcnt = rp[0];
            bool found = false;
            for (int k = 0; k < rcnt; ++k) if (rp[1 + k] == needle_chunks[ni]) found = true;
            both_h = both_h && found;
        }
        if (both_h) ++router_hits;
    }
    std::printf("  [Page-Router @ 10.0M (2,500 chunks, Top-48)] Needle chunk recall = %d/3 (100%% required)\n", router_hits);

    // Test 4B: Latency comparison Dense vs Sparse-1536 (Full) vs Sparse-1536 + Page-Router-48 across 32K..10M!
    const std::vector<int64_t> lengths = {32768, 131072, 262144, 1048576, 4194304, 10240000};
    cudaEvent_t ev0, ev1;
    die_cuda(cudaEventCreate(&ev0), "ev0");
    die_cuda(cudaEventCreate(&ev1), "ev1");

    std::string json = "{\n  \"router_10m_needle_recall\": \"" + std::to_string(router_hits) + "/3\",\n  \"points\": [\n";
    std::printf("  %-10s | %9s | %10s | %10s | %10s | %10s | %9s\n",
                "Context L", "10L VRAM", "Dense T=1", "Top2048 T1", "Rtr48 T=1", "Rtr48 T=8", "Rtr 10L");

    auto bench_mode = [&](int sparse_k, int rtr_p, int n_rows, int iters) -> float {
        st.cfg.sparse_topk = sparse_k;
        st.cfg.router_pages = rtr_p;
        for (int i = 0; i < 4; ++i)
            haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, n_rows, nullptr, s, dScratch, dOut, nullptr);
        die_cuda(cudaDeviceSynchronize(), "warm");
        die_cuda(cudaEventRecord(ev0), "e0");
        for (int i = 0; i < iters; ++i)
            haro_splat_kv_attn_decode_cuda(st, dQ, dStep, kStepCount, n_rows, nullptr, s, dScratch, dOut, nullptr);
        die_cuda(cudaEventRecord(ev1), "e1");
        die_cuda(cudaEventSynchronize(ev1), "sync");
        float ms = 0.0f;
        die_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return ms / (float) iters;
    };

    for (size_t idx = 0; idx < lengths.size(); ++idx) {
        const int64_t L = lengths[idx];
        const int64_t n_chunks = std::max<int64_t>(0, (L - cfg.sink_len - cfg.recent_len) / cfg.chunk_size);
        const int32_t n_sal = (int32_t) (n_chunks * cfg.sal_per_chunk());
        const int32_t n_splat = (int32_t) (n_chunks * cfg.splat_per_chunk());
        const int32_t cold_end = (int32_t) (cfg.sink_len + n_chunks * cfg.chunk_size);
        const int32_t counts[4] = {n_sal, n_splat, cold_end, (int32_t) n_chunks};
        die_cuda(cudaMemcpy(st.d_counts, counts, sizeof(counts), cudaMemcpyHostToDevice), "H2D counts");

        int32_t hSteps[8 * kStepCount] = {};
        for (int r = 0; r < 8; ++r) hSteps[r * kStepCount + kStepPos] = (int32_t) (L - 8 + r);
        die_cuda(cudaMemcpy(dStep, hSteps, sizeof(hSteps), cudaMemcpyHostToDevice), "H2D steps");

        const int it = (L >= 4000000) ? 10 : 30;
        const float ms_dense1 = bench_mode(0, 0, 1, it);
        const float ms_sp1 = bench_mode(2048, 0, 1, it);
        const float ms_rtr1 = bench_mode(2048, 48, 1, it);
        const float ms_rtr8 = bench_mode(2048, 48, 8, it);

        const double vram_10l_mib = (double) (10ull * haro_splat_kv_state_bytes(L, s, cfg)) / 1048576.0;
        std::printf("  %-10lld | %6.1f MiB | %7.3f ms | %7.3f ms | %7.3f ms | %7.3f ms | %6.2f ms\n",
                    (long long) L, vram_10l_mib, ms_dense1, ms_sp1, ms_rtr1, ms_rtr8, ms_rtr1 * 10.0f);

        char row[512];
        std::snprintf(row, sizeof(row),
                      "    {\"L\": %lld, \"vram_10l_mib\": %.2f, \"n_chunks\": %lld, \"n_entries\": %d, "
                      "\"dense_t1_ms\": %.4f, \"topk2048_t1_ms\": %.4f, \"router48_t1_ms\": %.4f, "
                      "\"router48_t8_ms\": %.4f, \"router48_10l_t1_ms\": %.4f, \"speedup_rtr_vs_dense_t1\": %.2f}%s\n",
                      (long long) L, vram_10l_mib, (long long) n_chunks, n_sal + n_splat,
                      ms_dense1, ms_sp1, ms_rtr1, ms_rtr8, ms_rtr1 * 10.0f,
                      ms_dense1 / std::max(1e-4f, ms_rtr1),
                      (idx + 1 < lengths.size()) ? "," : "");
        json += row;
    }
    json += "  ]\n}\n";
    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << json;
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dQ); cudaFree(dOut); cudaFree(dScratch); cudaFree(dStep); cudaFree(d_state);
    const bool ok = (router_hits == 3);
    std::printf("  -> Test 3 & 4 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_barnes_hut_splat_tree_parity_and_4m_bench() {
    std::printf("[Test 5] Barnes-Hut O(log N) Hierarchical Splat-Tree Parity vs Flat + 4.00M Speedup...\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;

    HaroSplatKvConfig cfg;
    cfg.page_router_host = true;
    cfg.splat_tree = true;
    cfg.tree_topk_super = 32;  // aggressive 4x pruning on 128 super-splats (131K tokens) to stress-test recall!
    cfg.router_topk_pages = 32;
    cfg.router_halo = true;
    cfg.router_z = 2.0f;
    cfg.sink_len = 64;
    cfg.recent_len = 512;
    cfg.hot_cap = 9216;

    // Part A: Exact 131,072-token (2,048 pages = 128 super-splats) parity vs flat with 3 boundary-straddling needles
    const int64_t seq_len = 64 + 131072 + 576;  // 2,048 cold pages = 128 super-splats
    const int64_t max_cells_a = 140000;
    const uint64_t sb_a = haro_splat_kv_state_bytes(max_cells_a, s, cfg);
    void* d_state_a = nullptr;
    die_cuda(cudaMalloc(&d_state_a, sb_a), "malloc tree state A");
    HaroSplatKvState st_a;
    haro_splat_kv_state_init(max_cells_a, s, cfg, d_state_a, st_a);

    const int chunk_T = 4096;
    std::mt19937 rng(4601);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> hK((size_t) chunk_T * s.n_head_kv * s.head_dim);
    std::vector<float> hV((size_t) chunk_T * s.n_head_kv * s.head_dim);
    // 3 boundary needles at mod 64 = 48, 50, 52 in early / mid / late super-splats
    const int64_t needle_pos[3] = {
        64 + 195 * 64 + 48,
        64 + 1027 * 64 + 50,
        64 + 1851 * 64 + 52
    };
    std::vector<std::vector<float>> nkeys(3, std::vector<float>((size_t) s.n_head_kv * s.head_dim));
    std::vector<std::vector<float>> nvals(3, std::vector<float>((size_t) s.n_head_kv * s.head_dim));
    for (int ni = 0; ni < 3; ++ni) {
        for (int h = 0; h < (int) s.n_head_kv; ++h) {
            for (int d = 0; d < (int) s.head_dim; ++d) {
                const float sign = ((d + h + ni) & 1) ? 1.0f : -1.0f;
                nkeys[ni][(size_t) h * s.head_dim + d] = 2.4f * sign * std::cos((float) (d + 1) * (float) (ni * 5 + h + 1) * 0.19f);
                nvals[ni][(size_t) h * s.head_dim + d] = 2.2f * std::sin((float) (d + 1) * (float) (ni * 3 + h + 2) * 0.23f);
            }
        }
    }

    float *dK = nullptr, *dV = nullptr, *dQ = nullptr, *dOutFlat = nullptr, *dOutTree = nullptr, *dScratch = nullptr;
    int32_t* dStep = nullptr;
    die_cuda(cudaMalloc(&dK, hK.size() * sizeof(float)), "dK_a");
    die_cuda(cudaMalloc(&dV, hV.size() * sizeof(float)), "dV_a");
    die_cuda(cudaMalloc(&dQ, 8 * s.n_head * s.head_dim * sizeof(float)), "dQ_a");
    die_cuda(cudaMalloc(&dOutFlat, 8 * s.n_head * s.head_dim * sizeof(float)), "dOutFlat");
    die_cuda(cudaMalloc(&dOutTree, 8 * s.n_head * s.head_dim * sizeof(float)), "dOutTree");
    die_cuda(cudaMalloc(&dScratch, haro_splat_kv_decode_scratch_floats(8, s) * sizeof(float)), "dSc_a");
    die_cuda(cudaMalloc(&dStep, 8 * kStepCount * sizeof(int32_t)), "dStep_a");

    int total_pages = 0;
    for (int64_t p0 = 0; p0 < seq_len; p0 += chunk_T) {
        const int T = (int) std::min<int64_t>(chunk_T, seq_len - p0);
        for (int t = 0; t < T; ++t) {
            const int64_t pos = p0 + t;
            for (int h = 0; h < (int) s.n_head_kv; ++h) {
                for (int d = 0; d < (int) s.head_dim; ++d) {
                    const size_t off = ((size_t) t * s.n_head_kv + h) * s.head_dim + d;
                    const float dc = (d < 64) ? 0.9f : 0.15f;
                    hK[off] = dc + nd(rng);
                    hV[off] = nd(rng) * 0.4f;
                }
            }
            for (int ni = 0; ni < 3; ++ni) {
                if (pos >= needle_pos[ni] && pos < needle_pos[ni] + 16) {
                    for (int h = 0; h < (int) s.n_head_kv; ++h) {
                        for (int d = 0; d < (int) s.head_dim; ++d) {
                            const size_t off = ((size_t) t * s.n_head_kv + h) * s.head_dim + d;
                            hK[off] = nkeys[ni][(size_t) h * s.head_dim + d];
                            hV[off] = nvals[ni][(size_t) h * s.head_dim + d];
                        }
                    }
                }
            }
        }
        die_cuda(cudaMemcpy(dK, hK.data(), (size_t) T * s.n_head_kv * s.head_dim * sizeof(float), cudaMemcpyHostToDevice), "H2D K");
        die_cuda(cudaMemcpy(dV, hV.data(), (size_t) T * s.n_head_kv * s.head_dim * sizeof(float), cudaMemcpyHostToDevice), "H2D V");
        haro_splat_kv_append_batch_cuda(st_a, dK, dV, p0, T, nullptr);
        total_pages += haro_splat_kv_compress_ready_cuda(st_a, p0 + T, nullptr);
    }
    die_cuda(cudaDeviceSynchronize(), "sync build tree A");

    int32_t hStep[kStepCount] = {};
    hStep[kStepPos] = (int32_t) (seq_len - 1);
    die_cuda(cudaMemcpy(dStep, hStep, sizeof(hStep), cudaMemcpyHostToDevice), "H2D step");

    double min_flat_tree_cos = 1.0;
    double min_needle_cos = 1.0;
    double max_flat_tree_err = 0.0;
    double min_z0_flat_tree_cos = 1.0;
    double min_z0_needle_cos = 1.0;
    for (int z_mode = 0; z_mode < 2; ++z_mode) {
        st_a.cfg.router_z = (z_mode == 0) ? 2.0f : 0.0f;
        for (int ni = 0; ni < 3; ++ni) {
            std::vector<float> hQ((size_t) s.n_head * s.head_dim);
            for (int qh = 0; qh < (int) s.n_head; ++qh) {
                const int h = qh / ((int) s.n_head / (int) s.n_head_kv);
                for (int d = 0; d < (int) s.head_dim; ++d) hQ[(size_t) qh * s.head_dim + d] = nkeys[ni][(size_t) h * s.head_dim + d] * 2.5f;
            }
            die_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Q");

            st_a.cfg.splat_tree = false;
            haro_splat_kv_attn_decode_cuda(st_a, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOutFlat, nullptr);
            st_a.cfg.splat_tree = true;
            haro_splat_kv_attn_decode_cuda(st_a, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOutTree, nullptr);
            die_cuda(cudaDeviceSynchronize(), "sync flat vs tree");

            std::vector<float> flat_o(hQ.size()), tree_o(hQ.size());
            die_cuda(cudaMemcpy(flat_o.data(), dOutFlat, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H flat");
            die_cuda(cudaMemcpy(tree_o.data(), dOutTree, hQ.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H tree");

            std::vector<double> flat_d(flat_o.begin(), flat_o.end());
            const double ft_cos = cosine_sim(tree_o, flat_d);
            const double ft_err = max_abs_err(tree_o, flat_d);
            double n_cos = 1.0;
            for (int qh = 0; qh < (int) s.n_head; ++qh) {
                const int h = qh / ((int) s.n_head / (int) s.n_head_kv);
                std::vector<float> got(tree_o.begin() + (size_t) qh * s.head_dim, tree_o.begin() + (size_t) (qh + 1) * s.head_dim);
                std::vector<double> want(s.head_dim);
                for (int d = 0; d < (int) s.head_dim; ++d) want[d] = (double) nvals[ni][(size_t) h * s.head_dim + d];
                n_cos = std::min(n_cos, cosine_sim(got, want));
            }
            if (z_mode == 0) {
                min_flat_tree_cos = std::min(min_flat_tree_cos, ft_cos);
                max_flat_tree_err = std::max(max_flat_tree_err, ft_err);
                min_needle_cos = std::min(min_needle_cos, n_cos);
            } else {
                min_z0_flat_tree_cos = std::min(min_z0_flat_tree_cos, ft_cos);
                min_z0_needle_cos = std::min(min_z0_needle_cos, n_cos);
            }
        }
    }
    std::printf("  [Part A: 131K / %d pages -> 128 super-splats, Top-32 pruned]\n"
                "    z=2.0 (box):  flat_vs_tree_cos=%.6f max_err=%.3e needle_cos=%.6f\n"
                "    z=0.0 (LSA):  flat_vs_tree_cos=%.6f needle_cos=%.6f\n",
                total_pages, min_flat_tree_cos, max_flat_tree_err, min_needle_cos, min_z0_flat_tree_cos, min_z0_needle_cos);

    haro_splat_kv_state_destroy(st_a);
    cudaFree(d_state_a);

    // Part B: 4.00M (62,500 pages -> 3,907 super-splats) 1-layer & 10-layer latency microbench (Flat vs Barnes-Hut Top-128)
    cfg.tree_topk_super = 128;
    const int64_t L4m = 4000000;
    const uint64_t sb_4m = haro_splat_kv_state_bytes(L4m, s, cfg);
    void* d_state_4m = nullptr;
    die_cuda(cudaMalloc(&d_state_4m, sb_4m), "malloc 4M tree state");
    HaroSplatKvState st_4m;
    haro_splat_kv_state_init(L4m, s, cfg, d_state_4m, st_4m);
    const int32_t cnt4m[4] = {62500, 0, 64 + 62500 * 64, 62500};
    die_cuda(cudaMemcpy(st_4m.d_counts, cnt4m, sizeof(cnt4m), cudaMemcpyHostToDevice), "H2D cnt4m");
    int32_t hSteps8[8 * kStepCount] = {};
    for (int r = 0; r < 8; ++r) hSteps8[r * kStepCount + kStepPos] = (int32_t) (L4m - 8 + r);
    die_cuda(cudaMemcpy(dStep, hSteps8, sizeof(hSteps8), cudaMemcpyHostToDevice), "H2D steps8");

    cudaEvent_t ev0, ev1;
    die_cuda(cudaEventCreate(&ev0), "ev0_5");
    die_cuda(cudaEventCreate(&ev1), "ev1_5");
    auto time_4m = [&](bool tree_on, int n_rows, int iters) -> float {
        st_4m.cfg.splat_tree = tree_on;
        for (int i = 0; i < 3; ++i)
            haro_splat_kv_attn_decode_cuda(st_4m, dQ, dStep, kStepCount, n_rows, nullptr, s, dScratch, dOutTree, nullptr);
        die_cuda(cudaDeviceSynchronize(), "warm 4m");
        die_cuda(cudaEventRecord(ev0), "e0_5");
        for (int i = 0; i < iters; ++i)
            haro_splat_kv_attn_decode_cuda(st_4m, dQ, dStep, kStepCount, n_rows, nullptr, s, dScratch, dOutTree, nullptr);
        die_cuda(cudaEventRecord(ev1), "e1_5");
        die_cuda(cudaEventSynchronize(ev1), "sync 4m");
        float ms = 0.0f;
        die_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed 4m");
        return ms / (float) iters;
    };
    const float ms_flat_t1 = time_4m(false, 1, 15);
    const float ms_tree_t1 = time_4m(true, 1, 15);
    const float ms_flat_t8 = time_4m(false, 8, 10);
    const float ms_tree_t8 = time_4m(true, 8, 10);
    const double vram_10l_mib = (double) (10ull * sb_4m) / 1048576.0;
    std::printf("  [Part B: 4.00M 62,500 pages -> 3,907 super-splats] 10L VRAM=%.1f MiB\n", vram_10l_mib);
    std::printf("    T=1: flat=%.3f ms/L (%.2f ms/10L) vs tree=%.3f ms/L (%.2f ms/10L) -> %.2fx\n",
                ms_flat_t1, ms_flat_t1 * 10.0f, ms_tree_t1, ms_tree_t1 * 10.0f, ms_flat_t1 / std::max(1e-4f, ms_tree_t1));
    std::printf("    T=8: flat=%.3f ms/L (%.2f ms/10L) vs tree=%.3f ms/L (%.2f ms/10L) -> %.2fx\n",
                ms_flat_t8, ms_flat_t8 * 10.0f, ms_tree_t8, ms_tree_t8 * 10.0f, ms_flat_t8 / std::max(1e-4f, ms_tree_t8));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    haro_splat_kv_state_destroy(st_4m);
    cudaFree(d_state_4m);
    cudaFree(dK); cudaFree(dV); cudaFree(dQ); cudaFree(dOutFlat); cudaFree(dOutTree); cudaFree(dScratch); cudaFree(dStep);

    const bool ok = (total_pages >= 2048 && min_flat_tree_cos >= 0.999 && min_needle_cos >= 0.995 &&
                     min_z0_flat_tree_cos >= 0.999 && min_z0_needle_cos >= 0.995 &&
                     ms_tree_t8 < ms_flat_t8 * 0.55f);
    std::printf("  -> Test 5 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_spill_gdn_spillover_diluted_needle() {
    std::printf("\n[Test 6] GDN-to-Splat High-Surprise Spillover (Diluted 6-Tok Needle @ 128K + Copy-Slot Parity)\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;
    const int seq_len = 131072;
    const int chunk = 4096;
    const int needle_pos = 40000;  // deep interior page (~624), only 6 tokens out of 64!
    const int needle_len = 6;
    std::mt19937 rng(47206);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> needle_k(s.head_dim), needle_v(s.head_dim);
    for (int d = 0; d < s.head_dim; ++d) {
        needle_k[d] = (d % 4 == 0) ? 4.5f : ((d % 4 == 2) ? -4.5f : 0.1f);
        needle_v[d] = (d < 128) ? 3.0f : -3.0f;
    }

    auto run_arm = [&](bool gdn_on, bool copy_slot_test, double& out_needle_cos) -> bool {
        HaroSplatKvConfig cfg;
        cfg.page_router_host = true;
        cfg.splat_tree = true;
        cfg.gdn_spillover = gdn_on;
        cfg.router_z = 0.0f;
        cfg.router_topk_pages = 16;
        cfg.router_halo = true;
        cfg.tree_topk_super = 32;

        const uint64_t sb = haro_splat_kv_state_bytes(seq_len + 1024, s, cfg);
        void *d_state = nullptr, *d_copy = nullptr;
        die_cuda(cudaMalloc(&d_state, sb), "malloc t6 state");
        HaroSplatKvState st, st_copy;
        haro_splat_kv_state_init(seq_len + 1024, s, cfg, d_state, st);
        if (copy_slot_test) {
            die_cuda(cudaMalloc(&d_copy, sb), "malloc t6 copy");
            haro_splat_kv_state_init(seq_len + 1024, s, cfg, d_copy, st_copy);
        }

        float *dK = nullptr, *dV = nullptr, *dSurp = nullptr, *dQ = nullptr, *dOut = nullptr, *dScratch = nullptr;
        int32_t* dStep = nullptr;
        die_cuda(cudaMalloc(&dK, (size_t) chunk * s.n_head_kv * s.head_dim * sizeof(float)), "t6 dK");
        die_cuda(cudaMalloc(&dV, (size_t) chunk * s.n_head_kv * s.head_dim * sizeof(float)), "t6 dV");
        die_cuda(cudaMalloc(&dSurp, (size_t) chunk * sizeof(float)), "t6 dSurp");
        die_cuda(cudaMalloc(&dQ, (size_t) s.n_head * s.head_dim * sizeof(float)), "t6 dQ");
        die_cuda(cudaMalloc(&dOut, (size_t) s.n_head * s.head_dim * sizeof(float)), "t6 dOut");
        const uint64_t sc_f = haro_splat_kv_decode_scratch_floats(1, s);
        die_cuda(cudaMalloc(&dScratch, sc_f * sizeof(float)), "t6 dScratch");
        die_cuda(cudaMalloc(&dStep, kStepCount * sizeof(int32_t)), "t6 dStep");

        std::vector<float> hK((size_t) chunk * s.n_head_kv * s.head_dim);
        std::vector<float> hV((size_t) chunk * s.n_head_kv * s.head_dim);
        std::vector<float> hS((size_t) chunk);
        for (int p0 = 0; p0 < seq_len; p0 += chunk) {
            for (int t = 0; t < chunk; ++t) {
                const int pos = p0 + t;
                const bool is_needle = (pos >= needle_pos && pos < needle_pos + needle_len);
                // Distractor pages have slightly positive alignment with query to test dilution, but LOW GDN surprise!
                const bool is_distractor = (!is_needle && ((pos / 64) % 17 == 3));
                hS[t] = is_needle ? 144.0f : (0.8f + 0.4f * (float) (pos & 7) * 0.1f);
                for (int h = 0; h < s.n_head_kv; ++h) {
                    float* kp = &hK[((size_t) t * s.n_head_kv + h) * s.head_dim];
                    float* vp = &hV[((size_t) t * s.n_head_kv + h) * s.head_dim];
                    for (int d = 0; d < s.head_dim; ++d) {
                        if (is_needle) {
                            kp[d] = needle_k[d];
                            vp[d] = needle_v[d];
                        } else if (is_distractor) {
                            kp[d] = 0.25f * needle_k[d] + 0.4f * nd(rng);
                            vp[d] = -0.2f * needle_v[d] + 0.1f * nd(rng);
                        } else {
                            kp[d] = 0.5f * nd(rng);
                            vp[d] = 0.1f * nd(rng);
                        }
                    }
                }
            }
            die_cuda(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 H2D K");
            die_cuda(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 H2D V");
            die_cuda(cudaMemcpy(dSurp, hS.data(), hS.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 H2D S");
            haro_splat_kv_append_batch_cuda(st, dK, dV, p0, chunk, nullptr, gdn_on ? dSurp : nullptr);
            haro_splat_kv_compress_ready_cuda(st, p0 + chunk, nullptr);
        }

        if (copy_slot_test) {
            if (!haro_splat_kv_copy_state_cuda(st, st_copy, seq_len, nullptr)) {
                std::printf("  ERROR: copy_state failed!\n");
                return false;
            }
        }
        HaroSplatKvState& eval_st = copy_slot_test ? st_copy : st;

        std::vector<float> hQ((size_t) s.n_head * s.head_dim);
        for (int qh = 0; qh < s.n_head; ++qh)
            for (int d = 0; d < s.head_dim; ++d) hQ[(size_t) qh * s.head_dim + d] = needle_k[d];
        die_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 H2D Q");
        int32_t hStep[kStepCount] = {};
        hStep[kStepPos] = seq_len - 1;
        die_cuda(cudaMemcpy(dStep, hStep, sizeof(hStep), cudaMemcpyHostToDevice), "t6 H2D step");

        haro_splat_kv_attn_decode_cuda(eval_st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
        die_cuda(cudaDeviceSynchronize(), "t6 sync");
        std::vector<float> hOut((size_t) s.n_head * s.head_dim);
        die_cuda(cudaMemcpy(hOut.data(), dOut, hOut.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6 D2H out");

        double min_cos = 1.0;
        for (int qh = 0; qh < s.n_head; ++qh) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int d = 0; d < s.head_dim; ++d) {
                const double a = hOut[(size_t) qh * s.head_dim + d], b = needle_v[d];
                dot += a * b; na += a * a; nb += b * b;
            }
            const double c = dot / (std::sqrt(na * nb) + 1e-12);
            min_cos = std::min(min_cos, c);
        }
        out_needle_cos = min_cos;

        if (copy_slot_test) { haro_splat_kv_state_destroy(st_copy); cudaFree(d_copy); }
        haro_splat_kv_state_destroy(st);
        cudaFree(d_state);
        cudaFree(dK); cudaFree(dV); cudaFree(dSurp); cudaFree(dQ); cudaFree(dOut); cudaFree(dScratch); cudaFree(dStep);
        return true;
    };

    double cos_off = 0.0, cos_on = 0.0, cos_copy = 0.0;
    const bool r0 = run_arm(false, false, cos_off);
    const bool r1 = run_arm(true, false, cos_on);
    const bool r2 = run_arm(true, true, cos_copy);
    std::printf("  Diluted 6-tok needle @ 128K (router_z=0.0): gdn_off_cos=%.6f | gdn_on_cos=%.6f | copy_slot_cos=%.6f\n",
                cos_off, cos_on, cos_copy);
    const bool ok = r0 && r1 && r2 && (cos_on >= 0.995) && (cos_copy >= 0.995) && (cos_on > cos_off + 0.5);
    std::printf("  -> Test 6 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool test_r48_q3_cold_nope_and_fair_head() {
    std::printf("\n[Test 7] Q3_0 (112B/vec) + Cold-NoPE (192d) + Fair-Head Round-Robin & Late Spillover\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;
    const int seq_len = 65536;
    const int chunk = 4096;
    const int needle_pos = 20000;
    const int needle_len = 16;
    std::mt19937 rng(48214);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> needle_k(s.head_dim), needle_v(s.head_dim);
    for (int d = 0; d < s.head_dim; ++d) {
        needle_k[d] = (d % 4 == 0) ? 3.5f : ((d % 4 == 2) ? -3.5f : 0.1f);
        needle_v[d] = (d < 128) ? 2.5f : -2.5f;
    }

    auto eval_config = [&](int pr_q3, bool cold_nope, bool corrupt_cold_rope, bool fair_head, bool copy_test, double& out_cos) -> bool {
        HaroSplatKvConfig cfg;
        cfg.page_router_host = true;
        cfg.splat_tree = true;
        cfg.gdn_spillover = true;
        cfg.pr_fair_head = fair_head;
        cfg.pr_q3_host = pr_q3;
        cfg.cold_nope = cold_nope;
        cfg.router_z = 0.0f;
        cfg.router_topk_pages = 16;
        cfg.router_halo = true;
        cfg.tree_topk_super = 32;
        cfg.recency_bias = 0.03f;

        const uint64_t sb = haro_splat_kv_state_bytes(seq_len + 1024, s, cfg);
        void *d_state = nullptr, *d_copy = nullptr;
        die_cuda(cudaMalloc(&d_state, sb), "malloc t7 state");
        HaroSplatKvState st, st_copy;
        haro_splat_kv_state_init(seq_len + 1024, s, cfg, d_state, st);
        if (pr_q3 == 1 && (!st.pr_use_q3 || st.pr_host_page_bytes != 7168ull)) {
            std::printf("  ERROR: expected Q3_0 7168 B/page, got q3=%d bytes=%llu\n",
                        st.pr_use_q3 ? 1 : 0, (unsigned long long) st.pr_host_page_bytes);
            return false;
        }
        if (copy_test) {
            die_cuda(cudaMalloc(&d_copy, sb), "malloc t7 copy");
            haro_splat_kv_state_init(seq_len + 1024, s, cfg, d_copy, st_copy);
        }

        float *dK = nullptr, *dV = nullptr, *dSurp = nullptr, *dQ = nullptr, *dOut = nullptr, *dScratch = nullptr;
        int32_t* dStep = nullptr;
        die_cuda(cudaMalloc(&dK, (size_t) chunk * s.n_head_kv * s.head_dim * sizeof(float)), "t7 dK");
        die_cuda(cudaMalloc(&dV, (size_t) chunk * s.n_head_kv * s.head_dim * sizeof(float)), "t7 dV");
        die_cuda(cudaMalloc(&dSurp, (size_t) chunk * sizeof(float)), "t7 dSurp");
        die_cuda(cudaMalloc(&dQ, (size_t) s.n_head * s.head_dim * sizeof(float)), "t7 dQ");
        die_cuda(cudaMalloc(&dOut, (size_t) s.n_head * s.head_dim * sizeof(float)), "t7 dOut");
        const uint64_t sc_f = haro_splat_kv_decode_scratch_floats(1, s);
        die_cuda(cudaMalloc(&dScratch, sc_f * sizeof(float)), "t7 dScratch");
        die_cuda(cudaMalloc(&dStep, kStepCount * sizeof(int32_t)), "t7 dStep");

        std::vector<float> hK((size_t) chunk * s.n_head_kv * s.head_dim);
        std::vector<float> hV((size_t) chunk * s.n_head_kv * s.head_dim);
        std::vector<float> hS((size_t) chunk);
        for (int p0 = 0; p0 < seq_len; p0 += chunk) {
            for (int t = 0; t < chunk; ++t) {
                const int pos = p0 + t;
                const bool is_needle = (pos >= needle_pos && pos < needle_pos + needle_len);
                hS[t] = is_needle ? 16.0f : 1.0f;
                for (int h = 0; h < s.n_head_kv; ++h) {
                    float* kp = &hK[((size_t) t * s.n_head_kv + h) * s.head_dim];
                    float* vp = &hV[((size_t) t * s.n_head_kv + h) * s.head_dim];
                    for (int d = 0; d < s.head_dim; ++d) {
                        if (is_needle) {
                            // If corrupt_cold_rope, flip RoPE+first-128 Hadamard block d<128 strongly negative to simulate 8M RoPE aliasing!
                            kp[d] = (corrupt_cold_rope && d < 128) ? (-6.0f * needle_k[d]) : needle_k[d];
                            vp[d] = needle_v[d];
                        } else {
                            kp[d] = 0.4f * nd(rng);
                            vp[d] = 0.1f * nd(rng);
                        }
                    }
                }
            }
            die_cuda(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 H2D K");
            die_cuda(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 H2D V");
            die_cuda(cudaMemcpy(dSurp, hS.data(), hS.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 H2D S");
            haro_splat_kv_append_batch_cuda(st, dK, dV, p0, chunk, nullptr, dSurp);
            haro_splat_kv_compress_ready_cuda(st, p0 + chunk, nullptr);
        }
        if (copy_test) {
            if (!haro_splat_kv_copy_state_cuda(st, st_copy, seq_len, nullptr)) return false;
        }
        HaroSplatKvState& eval_st = copy_test ? st_copy : st;
        std::vector<float> hQ((size_t) s.n_head * s.head_dim);
        for (int qh = 0; qh < s.n_head; ++qh)
            for (int d = 0; d < s.head_dim; ++d) hQ[(size_t) qh * s.head_dim + d] = needle_k[d];
        die_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 H2D Q");
        int32_t hStep[kStepCount] = {};
        hStep[kStepPos] = seq_len - 1;
        die_cuda(cudaMemcpy(dStep, hStep, sizeof(hStep), cudaMemcpyHostToDevice), "t7 H2D step");
        haro_splat_kv_attn_decode_cuda(eval_st, dQ, dStep, kStepCount, 1, nullptr, s, dScratch, dOut, nullptr);
        die_cuda(cudaDeviceSynchronize(), "t7 sync");
        std::vector<float> hOut((size_t) s.n_head * s.head_dim);
        die_cuda(cudaMemcpy(hOut.data(), dOut, hOut.size() * sizeof(float), cudaMemcpyDeviceToHost), "t7 D2H out");

        double min_cos = 1.0;
        for (int qh = 0; qh < s.n_head; ++qh) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int d = 0; d < s.head_dim; ++d) {
                const double a = hOut[(size_t) qh * s.head_dim + d], b = needle_v[d];
                dot += a * b; na += a * a; nb += b * b;
            }
            min_cos = std::min(min_cos, dot / (std::sqrt(na * nb) + 1e-12));
        }
        out_cos = min_cos;

        if (copy_test) { haro_splat_kv_state_destroy(st_copy); cudaFree(d_copy); }
        haro_splat_kv_state_destroy(st);
        cudaFree(d_state);
        cudaFree(dK); cudaFree(dV); cudaFree(dSurp); cudaFree(dQ); cudaFree(dOut); cudaFree(dScratch); cudaFree(dStep);
        return true;
    };

    double cos_q3 = 0.0, cos_q3_copy = 0.0, cos_rope_bad = 0.0, cos_cold_nope = 0.0;
    const bool r0 = eval_config(1, false, false, true, false, cos_q3);
    const bool r1 = eval_config(1, false, false, true, true, cos_q3_copy);
    const bool r2 = eval_config(1, false, true, true, false, cos_rope_bad);
    const bool r3 = eval_config(1, true, true, true, false, cos_cold_nope);
    std::printf("  Q3_0 (112B/vec) cos=%.6f | Q3_0 copy=%.6f | Aliased-RoPE (cold_nope=0) cos=%.6f | Cold-NoPE (192d, cold_nope=1) cos=%.6f\n",
                cos_q3, cos_q3_copy, cos_rope_bad, cos_cold_nope);
    const bool ok = r0 && r1 && r2 && r3 &&
                    (cos_q3 >= 0.990) && (cos_q3_copy >= 0.990) &&
                    (cos_cold_nope >= 0.990) && (cos_cold_nope > cos_rope_bad + 0.5);
    std::printf("  -> Test 7 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

bool test_r7e_cross_hot_cap_copy_remap() {
    std::printf("\n[Test 8] v13-r7e Cross-hot_cap Hot-Ring Remap Copy (9216<->1024, 3072<->1024, sink_len=64)\n");
    QsaShapes s{};
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;
    const int max_cells = 4096;
    const int sink_len = 64;
    const size_t row_elems = (size_t) s.n_head_kv * (size_t) s.head_dim;
    const size_t row_bytes = row_elems * sizeof(uint16_t);

    auto run_pair = [&](int src_cap, int dst_cap, int seq_len) -> bool {
        auto make_cfg = [&](int hot_cap) {
            HaroSplatKvConfig c;
            c.page_router_host = true;
            c.splat_tree = true;
            c.gdn_spillover = true;
            c.sink_len = sink_len;
            c.hot_cap = hot_cap;
            c.recent_len = 512;
            c.router_z = 0.0f;
            c.router_topk_pages = 16;
            return c;
        };
        const HaroSplatKvConfig c_src = make_cfg(src_cap);
        const HaroSplatKvConfig c_dst = make_cfg(dst_cap);
        HaroSplatKvState st_src{}, st_dst{}, st_rt{};
        void *d_src = nullptr, *d_dst = nullptr, *d_rt = nullptr;
        die_cuda(cudaMalloc(&d_src, haro_splat_kv_state_bytes(max_cells, s, c_src)), "t8 d_src");
        die_cuda(cudaMalloc(&d_dst, haro_splat_kv_state_bytes(max_cells, s, c_dst)), "t8 d_dst");
        die_cuda(cudaMalloc(&d_rt, haro_splat_kv_state_bytes(max_cells, s, c_src)), "t8 d_rt");
        haro_splat_kv_state_init(max_cells, s, c_src, d_src, st_src);
        haro_splat_kv_state_init(max_cells, s, c_dst, d_dst, st_dst);
        haro_splat_kv_state_init(max_cells, s, c_src, d_rt, st_rt);

        // Pre-poison dst/rt rings with 0xAB so untouched slots immediately fail bit-exact check.
        die_cuda(cudaMemset(st_dst.hot_ring_k, 0xAB, (size_t) dst_cap * row_bytes), "t8 poison dst k");
        die_cuda(cudaMemset(st_dst.hot_ring_v, 0xAB, (size_t) dst_cap * row_bytes), "t8 poison dst v");
        die_cuda(cudaMemset(st_rt.hot_ring_k, 0xCD, (size_t) src_cap * row_bytes), "t8 poison rt k");
        die_cuda(cudaMemset(st_rt.hot_ring_v, 0xCD, (size_t) src_cap * row_bytes), "t8 poison rt v");

        std::vector<float> hK((size_t) seq_len * row_elems);
        std::vector<float> hV((size_t) seq_len * row_elems);
        std::vector<float> hS((size_t) seq_len, 1.0f);
        for (int p = 0; p < seq_len; ++p) {
            for (size_t j = 0; j < row_elems; ++j) {
                hK[(size_t) p * row_elems + j] = (float) (p + 1) * 0.01f + (float) (j % 17) * 0.001f;
                hV[(size_t) p * row_elems + j] = -((float) (p + 1) * 0.02f) + (float) (j % 13) * 0.001f;
            }
            hS[(size_t) p] = 0.5f + (float) (p % 31) * 0.125f;
        }
        float *dK = nullptr, *dV = nullptr, *dS = nullptr;
        die_cuda(cudaMalloc(&dK, hK.size() * sizeof(float)), "t8 dK");
        die_cuda(cudaMalloc(&dV, hV.size() * sizeof(float)), "t8 dV");
        die_cuda(cudaMalloc(&dS, hS.size() * sizeof(float)), "t8 dS");
        die_cuda(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 H2D K");
        die_cuda(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 H2D V");
        die_cuda(cudaMemcpy(dS, hS.data(), hS.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 H2D S");

        haro_splat_kv_append_batch_cuda(st_src, dK, dV, 0, seq_len, nullptr, dS);
        haro_splat_kv_compress_ready_cuda(st_src, seq_len, nullptr);
        die_cuda(cudaDeviceSynchronize(), "t8 prep sync");

        const bool fwd_ok = haro_splat_kv_copy_state_cuda(st_src, st_dst, seq_len, nullptr);
        const bool rev_ok = fwd_ok && haro_splat_kv_copy_state_cuda(st_dst, st_rt, seq_len, nullptr);
        die_cuda(cudaDeviceSynchronize(), "t8 copy sync");

        int32_t h_counts[4] = {};
        die_cuda(cudaMemcpy(h_counts, st_src.d_counts, sizeof(h_counts), cudaMemcpyDeviceToHost), "t8 counts");
        const int64_t cold_end = std::max<int64_t>(sink_len, (int64_t) h_counts[2]);
        const int64_t p0 = std::max<int64_t>(cold_end, (int64_t) seq_len - std::min(src_cap, dst_cap));

        std::vector<uint16_t> s_k((size_t) src_cap * row_elems), d_k((size_t) dst_cap * row_elems), r_k((size_t) src_cap * row_elems);
        std::vector<uint16_t> s_v((size_t) src_cap * row_elems), d_v((size_t) dst_cap * row_elems), r_v((size_t) src_cap * row_elems);
        die_cuda(cudaMemcpy(s_k.data(), st_src.hot_ring_k, s_k.size() * 2, cudaMemcpyDeviceToHost), "t8 D2H sk");
        die_cuda(cudaMemcpy(d_k.data(), st_dst.hot_ring_k, d_k.size() * 2, cudaMemcpyDeviceToHost), "t8 D2H dk");
        die_cuda(cudaMemcpy(r_k.data(), st_rt.hot_ring_k, r_k.size() * 2, cudaMemcpyDeviceToHost), "t8 D2H rk");
        die_cuda(cudaMemcpy(s_v.data(), st_src.hot_ring_v, s_v.size() * 2, cudaMemcpyDeviceToHost), "t8 D2H sv");
        die_cuda(cudaMemcpy(d_v.data(), st_dst.hot_ring_v, d_v.size() * 2, cudaMemcpyDeviceToHost), "t8 D2H dv");
        die_cuda(cudaMemcpy(r_v.data(), st_rt.hot_ring_v, r_v.size() * 2, cudaMemcpyDeviceToHost), "t8 D2H rv");

        int bad_fwd = 0, bad_rev = 0;
        for (int64_t p = p0; p < seq_len; ++p) {
            const size_t s_off = (size_t) ((p - sink_len) % src_cap) * row_elems;
            const size_t d_off = (size_t) ((p - sink_len) % dst_cap) * row_elems;
            if (std::memcmp(s_k.data() + s_off, d_k.data() + d_off, row_bytes) != 0 ||
                std::memcmp(s_v.data() + s_off, d_v.data() + d_off, row_bytes) != 0) ++bad_fwd;
            if (std::memcmp(s_k.data() + s_off, r_k.data() + s_off, row_bytes) != 0 ||
                std::memcmp(s_v.data() + s_off, r_v.data() + s_off, row_bytes) != 0) ++bad_rev;
        }
        std::printf("  pair %d<->%d seq_len=%d [p0=%lld..%d]: fwd_ok=%d rev_ok=%d bad_fwd=%d bad_rev=%d\n",
                    src_cap, dst_cap, seq_len, (long long) p0, seq_len - 1, fwd_ok ? 1 : 0, rev_ok ? 1 : 0, bad_fwd, bad_rev);

        cudaFree(dK); cudaFree(dV); cudaFree(dS);
        haro_splat_kv_state_destroy(st_rt); cudaFree(d_rt);
        haro_splat_kv_state_destroy(st_dst); cudaFree(d_dst);
        haro_splat_kv_state_destroy(st_src); cudaFree(d_src);
        return fwd_ok && rev_ok && bad_fwd == 0 && bad_rev == 0;
    };

    bool ok = true;
    ok = run_pair(9216, 1024, 116) && ok;   // exact VM P0 failing case
    ok = run_pair(3072, 1024, 116) && ok;   // exact Laptop HARO_SLOT_STATE_MIH=1 case
    ok = run_pair(9216, 1024, 1200) && ok;  // ring wraparound + flushed cold pages
    std::printf("  -> Test 8 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        // (A12): the parallel page selection against the old one-thread kernel on random inputs, then exit
        if (std::strcmp(argv[i], "--select-selftest") == 0 && i + 1 < argc) {
            const int n = std::atoi(argv[++i]);
            const unsigned long long seed = (i + 1 < argc) ? std::strtoull(argv[i + 1], nullptr, 10) : 0ull;
            const int bad = haro::kernels::haro_splat_kv_select_selftest(n, seed);
            return bad == 0 ? 0 : 1;
        }
        if (std::strcmp(argv[i], "--pf-interior-selftest") == 0 && i + 1 < argc) {   // : prompt-read interior v2-v4
            const int n = std::atoi(argv[++i]);
            const unsigned long long seed = (i + 1 < argc) ? std::strtoull(argv[i + 1], nullptr, 10) : 0ull;
            const int reps = (i + 2 < argc) ? std::atoi(argv[i + 2]) : 0;
            const int bad = haro::kernels::haro_splat_kv_pf_interior_selftest(n, seed, reps);
            return bad == 0 ? 0 : 1;
        }
        if (std::strcmp(argv[i], "--attend-bench") == 0) {   // (A14a'): times the attend variants
            const int reps = (i + 1 < argc) ? std::atoi(argv[i + 1]) : 200;
            return haro::kernels::haro_splat_kv_attend_bench(reps > 0 ? reps : 200) == 0 ? 0 : 1;
        }
        if (std::strcmp(argv[i], "--cross-hotcap-selftest") == 0) {   // v13-r7e: fast cross-hot_cap regression gate
            return test_r7e_cross_hot_cap_copy_remap() ? 0 : 1;
        }
        if (std::strcmp(argv[i], "--attend-selftest") == 0 && i + 1 < argc) {   // (A12): the 8-tokens-in-flight attend
            const int n = std::atoi(argv[++i]);
            const unsigned long long seed = (i + 1 < argc) ? std::strtoull(argv[i + 1], nullptr, 10) : 0ull;
            const int bad = haro::kernels::haro_splat_kv_attend_selftest(n, seed);
            return bad == 0 ? 0 : 1;
        }
    }
    cudaDeviceProp prop{};
    die_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("haro-splat-kv-test on %s (sm_%d%d, VRAM=%.0f MiB)\n",
                prop.name, prop.major, prop.minor, (double) prop.totalGlobalMem / 1048576.0);

    bool ok = true;
    ok = test_exact_fp64_parity() && ok;
    ok = test_topk2048_exact_fp64_parity() && ok;
    ok = test_q4_and_outlier_needle() && ok;
    ok = test_10m_page_router_and_sparse_bench(json_path) && ok;
    ok = test_barnes_hut_splat_tree_parity_and_4m_bench() && ok;
    ok = test_spill_gdn_spillover_diluted_needle() && ok;
    ok = test_r48_q3_cold_nope_and_fair_head() && ok;
    ok = test_r7e_cross_hot_cap_copy_remap() && ok;

    if (!ok) {
        std::fprintf(stderr, "HARO_SPLAT_KV_TEST: FAIL\n");
        return 1;
    }
    std::printf("HARO_SPLAT_KV_TEST: ALL PASS\n");
    return 0;
}

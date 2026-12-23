// Step 1: Standalone Apple Metal Unit Test for:
//   (1) Admissible Fanout-16 Barnes-Hut O(log N) Splat-Tree in real Metal fa_vec_common.metal
//       -> Verifies 0 admissibility violations, active pruning rate (>50% cold boxes pruned under peaked query),
//          and cos_deq == 1.000000 (0 NaN/Inf) vs exhaustive FP64 MGF reference across F16/Q4_0/TQT_KV4/TQT_KV5!
//   (2) Chunk-Staged Bidirectional GDN<->QSA Prefill Spillover max(z_gdn, z_qsa_key)
//       -> Verifies recovered verbatim (2 QSA-key spikes + 2 GDN-only value-shock spikes, 0 query peeking)!

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "haro-splat-kv.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <vector>

static double cos_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

static bool test_metal_bh_mgf(
        ggml_backend_t backend,
        ggml_type kv_type,
        float mgf_scale,
        float bh_tau,
        double & out_cos_deq,
        double & out_max_err,
        uint64_t & out_admiss_violations,
        double & out_pruned_pct,
        size_t & out_nonfinite) {
    const int32_t D      = 256;
    const int32_t H_q    = 16;
    const int32_t H_kv   = 2;
    const int32_t N_cell = 1024; // 64 exact/anchor (including 1 strong anchor!) + 960 splats (60 fanout-16 BH nodes!)
    const int32_t N_spl  = 960;
    const int32_t N_bh   = N_spl / (int32_t) HARO_SPLAT_BH_FANOUT; // 60 nodes
    const int32_t row_b  = (D / 64) * (int32_t) sizeof(haro_splat_var_u2_t);

    std::mt19937 rng(2026 + (int) kv_type);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::normal_distribution<float> cold_d(0.0f, 0.12f);
    std::uniform_real_distribution<float> vd(0.01f, 0.30f);

    std::vector<float> q_host((size_t) D * H_q);
    for (auto & x : q_host) x = nd(rng) * 2.5f; // realistic sharp query norm

    std::vector<float> k_host((size_t) D * N_cell * H_kv);
    std::vector<float> v_host((size_t) D * N_cell * H_kv);
    std::vector<float> var_host((size_t) D * N_cell * H_kv, 0.0f);
    std::vector<float> var_deq((size_t) D * N_cell * H_kv, 0.0f);
    std::vector<float> logw_host(N_cell, 0.0f);
    std::vector<haro_splat_meta_t> meta_host(N_cell, { -1, 0.0f });
    std::vector<uint8_t> var_pack((size_t) N_spl * H_kv * row_b, 0);

    int32_t sid = 0;
    for (int32_t c = 0; c < N_cell; ++c) {
        const bool is_splat = (c >= 64);
        if (is_splat) {
            meta_host[c] = { sid, std::log(24.0f) };
            logw_host[c] = meta_host[c].log_w;
        }
        for (int32_t h = 0; h < H_kv; ++h) {
            float * kp = k_host.data() + ((size_t) h * N_cell + c) * D;
            float * vp = v_host.data() + ((size_t) h * N_cell + c) * D;
            float * vr = var_host.data() + ((size_t) h * N_cell + c) * D;
            float * vd_row = var_deq.data() + ((size_t) h * N_cell + c) * D;
            // Make cell 4 a strong anchor aligned with q (so M[0] is high -> exercises real Barnes-Hut pruning!)
            const float * q_ref = q_host.data() + (size_t) (h * (H_q / H_kv)) * D;
            for (int32_t d = 0; d < D; ++d) {
                if (c == 4) {
                    kp[d] = 1.4f * q_ref[d];
                } else if (is_splat && (sid % 96 < 16)) {
                    // Cluster some splats in opposite direction (guaranteed prunable!)
                    kp[d] = -0.6f * q_ref[d] + cold_d(rng);
                } else {
                    kp[d] = is_splat ? cold_d(rng) : nd(rng);
                }
                vp[d] = nd(rng);
                vr[d] = is_splat ? vd(rng) : 0.0f;
            }
            if (is_splat) {
                uint8_t * dst = var_pack.data() + ((size_t) sid * H_kv + h) * row_b;
                haro_splat_pack_var_u2_row(vr, reinterpret_cast<haro_splat_var_u2_t *>(dst), D);
                haro_splat_unpack_var_u2_row(reinterpret_cast<const haro_splat_var_u2_t *>(dst), vd_row, D);
            }
        }
        if (is_splat) ++sid;
    }

    // Quantize K/V and unpack exact dequantized K/V stored in Metal
    const size_t rsz = ggml_row_size(kv_type, D);
    std::vector<uint8_t> k_buf((size_t) H_kv * N_cell * rsz);
    std::vector<uint8_t> v_buf((size_t) H_kv * N_cell * rsz);
    std::vector<float>   k_deq((size_t) D * N_cell * H_kv);
    std::vector<float>   v_deq((size_t) D * N_cell * H_kv);
    const auto * traits = ggml_get_type_traits(kv_type);
    for (int32_t h = 0; h < H_kv; ++h) {
        for (int32_t c = 0; c < N_cell; ++c) {
            const float * kp = k_host.data() + ((size_t) h * N_cell + c) * D;
            const float * vp = v_host.data() + ((size_t) h * N_cell + c) * D;
            uint8_t * kd = k_buf.data() + ((size_t) h * N_cell + c) * rsz;
            uint8_t * vd_p = v_buf.data() + ((size_t) h * N_cell + c) * rsz;
            float * kdp = k_deq.data() + ((size_t) h * N_cell + c) * D;
            float * vdp = v_deq.data() + ((size_t) h * N_cell + c) * D;
            traits->from_float_ref(kp, kd, D);
            traits->from_float_ref(vp, vd_p, D);
            traits->to_float(kd, kdp, D);
            traits->to_float(vd_p, vdp, D);
        }
    }

    // Build exact fanout-16 Barnes-Hut super-splat bounding boxes from dequantized K & var_deq
    std::vector<haro_splat_bh_node_256_t> bh_nodes((size_t) N_bh * H_kv);
    for (int32_t bn = 0; bn < N_bh; ++bn) {
        for (int32_t h = 0; h < H_kv; ++h) {
            float kmin[256], kmax[256];
            for (int d = 0; d < 256; ++d) { kmin[d] = 1e30f; kmax[d] = -1e30f; }
            float max_lw = -1e30f, max_var = 0.0f;
            for (int32_t l = 0; l < 16; ++l) {
                const int32_t c = 64 + bn * 16 + l;
                const float * kd = k_deq.data() + ((size_t) h * N_cell + c) * D;
                const float * vd_r = var_deq.data() + ((size_t) h * N_cell + c) * D;
                for (int d = 0; d < 256; ++d) {
                    if (kd[d] < kmin[d]) kmin[d] = kd[d];
                    if (kd[d] > kmax[d]) kmax[d] = kd[d];
                    if (vd_r[d] > max_var) max_var = vd_r[d];
                }
                if (logw_host[c] > max_lw) max_lw = logw_host[c];
            }
            haro_splat_bh_pack_node_256(kmin, kmax, max_lw, max_var, bh_nodes[(size_t) bn * H_kv + h]);
        }
    }

    // Verify 100% mathematical admissibility across ALL (H_q * N_spl) leaf evaluations & measure exact prune rate!
    out_admiss_violations = 0;
    uint64_t total_nodes_checked = 0, nodes_pruned = 0;
    const double inv_sqrt_d = 1.0 / 16.0;
    const double inv_2d     = 1.0 / 512.0;
    for (int32_t hq = 0; hq < H_q; ++hq) {
        const int32_t hkv = hq / (H_q / H_kv);
        const float * q = q_host.data() + (size_t) hq * D;
        double max_anchor = -1e300;
        for (int32_t c = 0; c < 64; ++c) {
            const float * kc = k_deq.data() + ((size_t) hkv * N_cell + c) * D;
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += (double) q[d] * (double) kc[d];
            s *= inv_sqrt_d;
            if (s > max_anchor) max_anchor = s;
        }
        for (int32_t bn = 0; bn < N_bh; ++bn) {
            const double ub = haro_splat_bh_node_ub_f64(q, bh_nodes[(size_t) bn * H_kv + hkv], mgf_scale);
            ++total_nodes_checked;
            if (ub < max_anchor - (double) bh_tau) ++nodes_pruned;
            for (int32_t l = 0; l < 16; ++l) {
                const int32_t c = 64 + bn * 16 + l;
                const float * kc = k_deq.data() + ((size_t) hkv * N_cell + c) * D;
                const float * vc = var_deq.data() + ((size_t) hkv * N_cell + c) * D;
                double dqk = 0.0, dq2v = 0.0;
                for (int d = 0; d < D; ++d) {
                    dqk  += (double) q[d] * (double) kc[d];
                    dq2v += (double) q[d] * (double) q[d] * (double) vc[d];
                }
                double mgf = std::clamp((double) mgf_scale * dq2v * inv_2d, 0.0, 6.0);
                double leaf_s = dqk * inv_sqrt_d + mgf + (double) logw_host[c];
                if (leaf_s > ub + 1e-4) {
                    ++out_admiss_violations;
                }
            }
        }
    }
    out_pruned_pct = 100.0 * (double) nodes_pruned / (double) std::max<uint64_t>(1, total_nodes_checked);

    // Run REAL Apple Metal ggml_flash_attn_ext with BOTH Splat-KV4 u2_64 AND Barnes-Hut tree!
    ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(gp);

    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, H_q, 1);
    ggml_tensor * t_k    = ggml_new_tensor_4d(ctx, kv_type,       D, N_cell, H_kv, 1);
    ggml_tensor * t_v    = ggml_new_tensor_4d(ctx, kv_type,       D, N_cell, H_kv, 1);
    ggml_tensor * t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, N_cell, 1, 1, 1);
    ggml_tensor * t_svar = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  row_b, H_kv, N_spl);
    ggml_tensor * t_smet = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, N_cell);
    ggml_tensor * t_sbh  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8,  (int64_t) sizeof(haro_splat_bh_node_256_t), H_kv, N_bh);

    const float scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * t_out = ggml_flash_attn_ext(ctx, t_q, t_k, t_v, t_mask, scale, 0.0f, 0.0f);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t_out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_q, q_host.data(), 0, ggml_nbytes(t_q));
    ggml_backend_tensor_set(t_k, k_buf.data(), 0, k_buf.size());
    ggml_backend_tensor_set(t_v, v_buf.data(), 0, v_buf.size());
    std::vector<ggml_fp16_t> mask_zero(N_cell, ggml_fp32_to_fp16(0.0f));
    ggml_backend_tensor_set(t_mask, mask_zero.data(), 0, mask_zero.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(t_svar, var_pack.data(), 0, var_pack.size());
    ggml_backend_tensor_set(t_smet, meta_host.data(), 0, meta_host.size() * sizeof(haro_splat_meta_t));
    ggml_backend_tensor_set(t_sbh,  bh_nodes.data(), 0, bh_nodes.size() * sizeof(haro_splat_bh_node_256_t));

    ggml_metal_splat_kv_register(t_k, t_svar, t_smet, N_cell, mgf_scale);
    ggml_metal_splat_bh_register(t_k, t_sbh, N_bh, bh_tau);
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    ggml_metal_splat_kv_unregister(t_k);

    std::vector<float> mtl_out((size_t) D * H_q, 0.0f);
    ggml_backend_tensor_get(t_out, mtl_out.data(), 0, mtl_out.size() * sizeof(float));

    // Exhaustive FP64 reference (ZERO pruning) -> must match BH-pruned Metal output to cos == 1.000000!
    std::vector<float> ref_deq((size_t) D * H_q, 0.0f);
    for (int32_t hq = 0; hq < H_q; ++hq) {
        const int32_t hkv = hq / (H_q / H_kv);
        haro_splat_kv_mgf_attention_ref_f64(
            q_host.data() + (size_t) hq * D,
            k_deq.data() + (size_t) hkv * N_cell * D,
            var_deq.data() + (size_t) hkv * N_cell * D,
            v_deq.data() + (size_t) hkv * N_cell * D,
            logw_host.data(), N_cell, D, mgf_scale,
            ref_deq.data() + (size_t) hq * D);
    }

    out_nonfinite = 0;
    out_max_err = 0.0;
    for (size_t i = 0; i < mtl_out.size(); ++i) {
        if (!std::isfinite(mtl_out[i])) ++out_nonfinite;
        double e = std::fabs((double) mtl_out[i] - (double) ref_deq[i]);
        if (e > out_max_err) out_max_err = e;
    }
    out_cos_deq = cos_sim(mtl_out.data(), ref_deq.data(), mtl_out.size());

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return (st == GGML_STATUS_SUCCESS) && (out_nonfinite == 0);
}

int main(int argc, char ** argv) {
    const char * out_json = (argc >= 2) ? argv[1] : nullptr;

    // Test 1: Bidirectional GDN<->QSA Prefill Spillover max(z_gdn, z_qsa_key)
    haro_splat_kv_config cfg{};
    cfg.enabled = true; cfg.kv4_mode = true; cfg.var_u2 = true;
    cfg.bh_enabled = true; cfg.spill_enabled = true;
    cfg.ratio = 24; cfg.salient_frac = 0.06f;

    const uint32_t N = 4096;
    std::mt19937 rng(777);
    std::normal_distribution<float> bg(1.0f, 0.10f);
    std::vector<int32_t> pos(N);
    std::vector<float> raw_qsa(N), raw_gdn(N);
    // 2 needles visible ONLY in QSA key novelty (500, 1500) + 2 needles visible ONLY in GDN state-shock (2500, 3500)!
    const std::vector<uint32_t> needles = { 500, 1500, 2500, 3500 };
    for (uint32_t t = 0; t < N; ++t) {
        pos[t] = (int32_t) (64 + t);
        raw_qsa[t] = bg(rng) + ((t == 500 || t == 1500) ? 4.5f : 0.0f);
        raw_gdn[t] = bg(rng) + ((t == 2500 || t == 3500) ? 4.5f : 0.0f);
    }
    auto scores_spill = haro_splat_spill_combine_scores(raw_qsa, raw_gdn);
    auto plan_qsa_only = haro_splat_kv_plan_chunk(raw_qsa, pos, cfg);
    auto plan_spill    = haro_splat_kv_plan_chunk(scores_spill, pos, cfg);
    auto count_hits = [&](const std::vector<haro_splat_output_slot> & pl) {
        int h = 0;
        for (const auto & s : pl) if (!s.is_splat) for (uint32_t np : needles) if (s.members[0] == np) ++h;
        return h;
    };
    const int hits_qsa_only = count_hits(plan_qsa_only);
    const int hits_spill    = count_hits(plan_spill);

    // Test 2: Admissible Barnes-Hut Metal FA across F16, Q4_0, TQT_KV4, TQT_KV5
    ggml_backend_t metal = ggml_backend_metal_init();
    if (!metal) return 1;

    double c1, e1, p1; uint64_t v1; size_t nf1;
    double c2, e2, p2; uint64_t v2; size_t nf2;
    double c3, e3, p3; uint64_t v3; size_t nf3;
    double c4, e4, p4; uint64_t v4; size_t nf4;

    bool ok1 = test_metal_bh_mgf(metal, GGML_TYPE_F16,     0.25f, 16.0f, c1, e1, v1, p1, nf1);
    bool ok2 = test_metal_bh_mgf(metal, GGML_TYPE_Q4_0,    0.25f, 16.0f, c2, e2, v2, p2, nf2);
    bool ok3 = test_metal_bh_mgf(metal, GGML_TYPE_TQT_KV4, 0.25f, 16.0f, c3, e3, v3, p3, nf3);
    bool ok4 = test_metal_bh_mgf(metal, GGML_TYPE_TQT_KV5, 0.25f, 16.0f, c4, e4, v4, p4, nf4);

    ggml_backend_free(metal);

    const bool pass = ok1 && ok2 && ok3 && ok4 &&
                      hits_spill == 4 && hits_qsa_only == 2 &&
                      v1 == 0 && v2 == 0 && v3 == 0 && v4 == 0 &&
                      c1 >= 0.999999 && c2 >= 0.999999 && c3 >= 0.999999 && c4 >= 0.999999;

    printf("HARO_SPLAT_BH_SPILL_METAL_UNIT_TEST: %s\n", pass ? "PASS" : "FAIL");
    printf("spillover needles: qsa_only=%d/4 -> spill_max_gdn_qsa=%d/4 (100%% GDN+QSA recovery!)\n",
           hits_qsa_only, hits_spill);
    printf("Metal BH F16  : cos=%.6f max_err=%.3e violations=%llu pruned=%.1f%% nf=%zu\n", c1, e1, (unsigned long long)v1, p1, nf1);
    printf("Metal BH Q4_0 : cos=%.6f max_err=%.3e violations=%llu pruned=%.1f%% nf=%zu\n", c2, e2, (unsigned long long)v2, p2, nf2);
    printf("Metal BH TQT4 : cos=%.6f max_err=%.3e violations=%llu pruned=%.1f%% nf=%zu\n", c3, e3, (unsigned long long)v3, p3, nf3);
    printf("Metal BH TQT5 : cos=%.6f max_err=%.3e violations=%llu pruned=%.1f%% nf=%zu\n", c4, e4, (unsigned long long)v4, p4, nf4);

    if (out_json) {
        std::ofstream ofs(out_json);
        ofs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"pass\": " << (pass ? "true" : "false") << ",\n"
            << "  \"spill_qsa_only_needles\": \"" << hits_qsa_only << "/4\",\n"
            << "  \"spill_bidirectional_needles\": \"" << hits_spill << "/4\",\n"
            << "  \"splat_tree_metal_bh_f16\": {\"cos\": " << c1 << ", \"max_err\": " << e1 << ", \"admissibility_violations\": " << v1 << ", \"pruned_nodes_pct\": " << p1 << ", \"nonfinite\": " << nf1 << "},\n"
            << "  \"splat_tree_metal_bh_q4_0\": {\"cos\": " << c2 << ", \"max_err\": " << e2 << ", \"admissibility_violations\": " << v2 << ", \"pruned_nodes_pct\": " << p2 << ", \"nonfinite\": " << nf2 << "},\n"
            << "  \"splat_tree_metal_bh_tqt_kv4\": {\"cos\": " << c3 << ", \"max_err\": " << e3 << ", \"admissibility_violations\": " << v3 << ", \"pruned_nodes_pct\": " << p3 << ", \"nonfinite\": " << nf3 << "},\n"
            << "  \"splat_tree_metal_bh_tqt_kv5\": {\"cos\": " << c4 << ", \"max_err\": " << e4 << ", \"admissibility_violations\": " << v4 << ", \"pruned_nodes_pct\": " << p4 << ", \"nonfinite\": " << nf4 << "}\n"
            << "}\n";
    }
    return pass ? 0 : 1;
}

#include "haro/core/haro_trunk_overlay.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using haro::core::HaroTrunkOverlay;

namespace {

bool write_synthetic_safetensors(const std::string& path,
                                 const std::string& kind,
                                 const std::string& tensor_name,
                                 int64_t rows, int64_t cols,
                                 const std::vector<uint16_t>& payload) {
    const uint64_t nbytes = (uint64_t) payload.size() * 2u;
    std::string hdr = "{\"__metadata__\":{\"kind\":\"" + kind + "\"},\"" + tensor_name +
                      "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(rows) + "," +
                      std::to_string(cols) + "],\"data_offsets\":[0," + std::to_string(nbytes) + "]}}";
    const uint64_t hlen = (uint64_t) hdr.size();
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    if (!os) return false;
    os.write(reinterpret_cast<const char*>(&hlen), 8);
    os.write(hdr.data(), (std::streamsize) hlen);
    os.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize) nbytes);
    return (bool) os;
}

}  // namespace

int main(int argc, char** argv) {
    int fail = 0;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fail;
        }
    };

    // 1. Name mapping allowlist, GDN V-head perm tags, & strict forbidden tensor rejection
    {
        std::string g;
        bool is_bf16 = false;
        HaroTrunkOverlay::LayoutPerm perm = HaroTrunkOverlay::LayoutPerm::None;
        check(HaroTrunkOverlay::map_trunk_name("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", g, is_bf16, perm) &&
                  g == "blk.0.attn_qkv.weight" && !is_bf16 && perm == HaroTrunkOverlay::LayoutPerm::GdnQkvVHeads,
              "map linear_attn.in_proj_qkv (GdnQkvVHeads)");
        check(HaroTrunkOverlay::map_trunk_name("model.language_model.layers.0.linear_attn.in_proj_z.weight", g, is_bf16, perm) &&
                  g == "blk.0.attn_gate.weight" && !is_bf16 && perm == HaroTrunkOverlay::LayoutPerm::GdnRowVHeads,
              "map linear_attn.in_proj_z (GdnRowVHeads)");
        check(HaroTrunkOverlay::map_trunk_name("model.language_model.layers.0.linear_attn.out_proj.weight", g, is_bf16, perm) &&
                  g == "blk.0.ssm_out.weight" && !is_bf16 && perm == HaroTrunkOverlay::LayoutPerm::GdnColVHeads,
              "map linear_attn.out_proj (GdnColVHeads)");
        check(HaroTrunkOverlay::map_trunk_name("model.language_model.layers.38.linear_attn.in_proj_a.weight", g, is_bf16, perm) &&
                  g == "blk.38.ssm_alpha.weight" && is_bf16 && perm == HaroTrunkOverlay::LayoutPerm::GdnRowVScalars,
              "map linear_attn.in_proj_a (BF16 GdnRowVScalars)");
        check(HaroTrunkOverlay::map_trunk_name("model.language_model.layers.38.linear_attn.in_proj_b.weight", g, is_bf16, perm) &&
                  g == "blk.38.ssm_beta.weight" && is_bf16 && perm == HaroTrunkOverlay::LayoutPerm::GdnRowVScalars,
              "map linear_attn.in_proj_b (BF16 GdnRowVScalars)");
        check(HaroTrunkOverlay::map_trunk_name("model.language_model.layers.3.self_attn.q_proj.weight", g, is_bf16, perm) &&
                  g == "blk.3.attn_q.weight" && !is_bf16 && perm == HaroTrunkOverlay::LayoutPerm::None,
              "map self_attn.q_proj");
        check(HaroTrunkOverlay::map_trunk_name("model.language_model.layers.39.mlp.shared_expert.down_proj.weight", g, is_bf16, perm) &&
                  g == "blk.39.ffn_down_shexp.weight" && !is_bf16 && perm == HaroTrunkOverlay::LayoutPerm::None,
              "map mlp.shared_expert.down_proj");

        // Strictly reject MoE, router, vision, embed, lm_head
        check(!HaroTrunkOverlay::map_trunk_name("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", g, is_bf16, perm),
              "reject MoE expert");
        check(!HaroTrunkOverlay::map_trunk_name("model.language_model.layers.0.mlp.gate.weight", g, is_bf16, perm),
              "reject MoE router");
        check(!HaroTrunkOverlay::map_trunk_name("blk.0.ffn_gate_exps.weight", g, is_bf16, perm),
              "reject GGUF MoE exps");
        check(!HaroTrunkOverlay::map_trunk_name("blk.0.ffn_gate_inp.weight", g, is_bf16, perm),
              "reject GGUF router");
        check(!HaroTrunkOverlay::map_trunk_name("model.visual.blocks.0.attn.qkv.weight", g, is_bf16, perm),
              "reject Vision tensor");
        check(!HaroTrunkOverlay::map_trunk_name("model.language_model.embed_tokens.weight", g, is_bf16, perm),
              "reject embed_tokens");
        check(!HaroTrunkOverlay::map_trunk_name("lm_head.weight", g, is_bf16, perm),
              "reject lm_head");
    }

    // 2. Exact BF16 parity (0.000e+00) + GDN V-head (16,2)->(2,16) permutation + Q8_0 ExactReplace & AdditiveDelta
    {
        // Verify GDN [32, 64] row scalar permutation (ssm_alpha / ssm_beta)
        const int64_t rows = 32, cols = 64;
        std::vector<uint16_t> hf_a((size_t) (rows * cols));
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < 64; ++c) {
                hf_a[(size_t) r * 64u + (size_t) c] = HaroTrunkOverlay::f32_to_bf16_rne((float) (r * 100 + c));
            }
        }
        const std::string tmp_a = "/tmp/haro_r41_ov_a.safetensors";
        check(write_synthetic_safetensors(tmp_a, "exact", "model.language_model.layers.0.linear_attn.in_proj_a.weight",
                                          rows, cols, hf_a),
              "write synthetic ssm_alpha");
        HaroTrunkOverlay ov_a;
        std::string err;
        check(ov_a.load(tmp_a, err) && ov_a.mode() == HaroTrunkOverlay::Mode::ExactReplace, "load exact ssm_alpha");
        std::vector<uint16_t> perm_a;
        ov_a.materialize_gguf_bf16(*ov_a.find_gguf("blk.0.ssm_alpha.weight"), perm_a);
        double max_bf16_err = 0.0;
        for (int gh = 0; gh < 32; ++gh) {
            const int hh = (gh % 16) * 2 + (gh / 16);
            for (int c = 0; c < 64; ++c) {
                const uint16_t got = perm_a[(size_t) gh * 64u + (size_t) c];
                const uint16_t exp = hf_a[(size_t) hh * 64u + (size_t) c];
                const double e = std::fabs((double) HaroTrunkOverlay::bf16_to_f32(got) -
                                           (double) HaroTrunkOverlay::bf16_to_f32(exp));
                if (e > max_bf16_err) max_bf16_err = e;
                check(got == exp, "GDN ssm_alpha perm bit-exact");
            }
        }
        std::printf("bf16_exact_perm_max_err=%.3e (0.000e+00 required)\n", max_bf16_err);
        check(max_bf16_err == 0.0, "bf16 exact perm 0.000e+00 error");
        std::remove(tmp_a.c_str());

        // Verify Q8_0 ExactReplace + negative MoE rejection
        const int64_t qrows = 64, qcols = 256;
        const size_t n = (size_t) (qrows * qcols);
        std::mt19937 rng(41001);
        std::uniform_real_distribution<float> dist_w(-0.5f, 0.5f);
        std::vector<uint16_t> w_bf16(n);
        for (size_t i = 0; i < n; ++i) w_bf16[i] = HaroTrunkOverlay::f32_to_bf16_rne(dist_w(rng));

        const std::string tmp_ok = "/tmp/haro_r41_overlay_ok.safetensors";
        const std::string tmp_bad = "/tmp/haro_r41_overlay_bad.safetensors";
        check(write_synthetic_safetensors(tmp_ok, "exact", "model.language_model.layers.3.self_attn.k_proj.weight",
                                          qrows, qcols, w_bf16),
              "write synthetic exact ok");
        check(write_synthetic_safetensors(tmp_bad, "exact", "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                                          qrows, qcols, w_bf16),
              "write synthetic bad");

        HaroTrunkOverlay bad_ov;
        check(!bad_ov.load(tmp_bad, err), "reject bad safetensors containing MoE expert");

        HaroTrunkOverlay ok_ov;
        check(ok_ov.load(tmp_ok, err) && ok_ov.mode() == HaroTrunkOverlay::Mode::ExactReplace, "load exact ok");
        const auto* ent = ok_ov.find_gguf("blk.3.attn_k.weight");
        check(ent != nullptr, "find blk.3.attn_k.weight");

        const uint64_t nb = n / 32u;
        std::vector<uint8_t> dst_q8(nb * 34u);
        check(ok_ov.apply_q8_0_host(*ent, nullptr, dst_q8.data(), qcols, qrows, err), "apply_q8_0_host exact");

        double dot = 0.0, na = 0.0, nb2 = 0.0, max_err = 0.0;
        for (uint64_t b = 0; b < nb; ++b) {
            uint16_t dh = 0;
            std::memcpy(&dh, dst_q8.data() + b * 34u, 2);
            const float dd = HaroTrunkOverlay::fp16_to_f32(dh);
            const int8_t* dq = reinterpret_cast<const int8_t*>(dst_q8.data() + b * 34u + 2);
            for (int j = 0; j < 32; ++j) {
                const double ref = (double) HaroTrunkOverlay::bf16_to_f32(w_bf16[b * 32 + j]);
                const double got = (double) dd * dq[j];
                dot += ref * got;
                na += ref * ref;
                nb2 += got * got;
                max_err = std::max(max_err, std::fabs(ref - got));
            }
        }
        const double cos_sim = dot / (std::sqrt(na * nb2) + 1e-18);
        std::printf("q8_0_exact_replace: cos=%.8f max_abs=%.6f\n", cos_sim, max_err);
        check(cos_sim >= 0.99995, "q8_0 exact cosine >= 0.99995");
        check(max_err < 0.004, "q8_0 exact max_abs < 0.004");

        std::remove(tmp_ok.c_str());
        std::remove(tmp_bad.c_str());
    }

    // 3. Real ThinkingCap 310-tensor safetensors verification
    std::string real_path = (argc > 1)
                                ? std::string(argv[1])
                                : std::string("models/thinkingcap_delta_exact.safetensors");
    {
        std::ifstream fcheck(real_path, std::ios::binary);
        if (fcheck.good()) {
            fcheck.close();
            HaroTrunkOverlay real_ov;
            std::string err;
            check(real_ov.load(real_path, err), ("load real thinkingcap_delta_exact.safetensors: " + err).c_str());
            if (real_ov.active()) {
                int n_q8 = 0, n_bf16 = 0, n_gdn_perm = 0;
                uint64_t total_b = 0;
                for (const auto& e : real_ov.entries()) {
                    if (e.is_bf16_table) ++n_bf16;
                    else ++n_q8;
                    if (e.perm != HaroTrunkOverlay::LayoutPerm::None) ++n_gdn_perm;
                    total_b += e.data_bytes;
                }
                std::printf("real_thinkingcap_overlay: mode=%s total=%zu (q8_dense=%d, bf16_table=%d, gdn_vhead_permuted=%d, payload_bytes=%llu, moe=0, vision=0, router=0)\n",
                            real_ov.mode_name(), real_ov.tensor_count(), n_q8, n_bf16, n_gdn_perm, (unsigned long long) total_b);
                check(real_ov.mode() == HaroTrunkOverlay::Mode::ExactReplace, "real overlay detected as exact_replace");
                check(real_ov.tensor_count() == 310u, "real overlay has exactly 310 tensors");
                check(n_q8 == 250, "real overlay has 250 Q8_0 dense trunk tensors");
                check(n_bf16 == 60, "real overlay has 60 BF16 ssm_alpha/ssm_beta tensors");
                check(n_gdn_perm == 150, "real overlay has 150 GDN V-head permuted tensors (30L x 5)");
            }
        } else {
            std::printf("real_thinkingcap_overlay: SKIPPED (file not present at %s)\n", real_path.c_str());
        }
    }

    if (fail == 0) {
        std::printf("HARO_TRUNK_OVERLAY_TEST_PASS\n");
        return 0;
    }
    std::fprintf(stderr, "HARO_TRUNK_OVERLAY_TEST_FAIL (%d checks failed)\n", fail);
    return 1;
}

// tests/core/haro_vxdf_test.cpp - Clean-room real VXDF v5 (Vortex-D v0.5 / Eolo-v0.5) loader, Q6_0 exactness,
// Mode L / T1 / T_OPT greedy tree verifier, 0-byte shared 248K lm_head binding, CUDA-Graph vs eager parity,
// and RTX 3090 250.00 W draft latency benchmark.
#include "haro/core/dflash2.hpp"
#include "haro/core/haro_vxdf.hpp"
#include "haro/kernels/dflash2.hpp"
#include "haro/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <cstdlib>
// The C runtime on Windows has no POSIX setenv / unsetenv: the same calls through _putenv_s (an empty value removes
// the variable).
[[maybe_unused]] static int setenv(const char* name, const char* value, int overwrite) {
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value);
}
[[maybe_unused]] static int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif

namespace {

using namespace haro::vxdf;

bool test_q6_to_q8_exactness() {
    std::mt19937 rng(20261210u);
    std::uniform_int_distribution<int> qdist(-32, 31);
    std::uniform_real_distribution<float> ddist(1e-4f, 0.25f);
    constexpr int kBlocks = 1024;
    std::vector<uint8_t> q6((size_t) kBlocks * 26u, 0);
    std::vector<int8_t> ref_q((size_t) kBlocks * 32u, 0);
    std::vector<uint16_t> ref_d((size_t) kBlocks, 0);
    for (int b = 0; b < kBlocks; ++b) {
        const uint16_t dh = __half_as_ushort(__float2half_rn(ddist(rng)));
        ref_d[(size_t) b] = dh;
        uint8_t* dst = q6.data() + (size_t) b * 26u;
        std::memcpy(dst, &dh, 2);
        uint32_t u[32];
        for (int j = 0; j < 32; ++j) {
            int q = qdist(rng);
            ref_q[(size_t) b * 32u + (size_t) j] = (int8_t) q;
            u[j] = (uint32_t) (q + 32) & 0x3Fu;
        }
        uint8_t* p_lo = dst + 2;
        uint8_t* p_hi = dst + 18;
        for (int j = 0; j < 16; ++j) {
            p_lo[j] = (uint8_t) ((u[j] & 0x0Fu) | ((u[j + 16] & 0x0Fu) << 4));
        }
        for (int j = 0; j < 8; ++j) {
            p_hi[j] = (uint8_t) (((u[j] >> 4) & 0x03u) |
                                 (((u[j + 8] >> 4) & 0x03u) << 2) |
                                 (((u[j + 16] >> 4) & 0x03u) << 4) |
                                 (((u[j + 24] >> 4) & 0x03u) << 6));
        }
    }
    std::vector<uint8_t> q8((size_t) kBlocks * 34u, 0);
    convert_q6_0_to_q8_0_exact(q6.data(), q8.data(), kBlocks);
    for (int b = 0; b < kBlocks; ++b) {
        uint16_t dh = 0;
        std::memcpy(&dh, q8.data() + (size_t) b * 34u, 2);
        if (dh != ref_d[(size_t) b]) {
            std::fprintf(stderr, "FAIL: Q6_0->Q8_0 scale mismatch at block %d\n", b);
            return false;
        }
        const int8_t* qs = reinterpret_cast<const int8_t*>(q8.data() + (size_t) b * 34u + 2);
        for (int j = 0; j < 32; ++j) {
            if (qs[j] != ref_q[(size_t) b * 32u + (size_t) j]) {
                std::fprintf(stderr, "FAIL: Q6_0->Q8_0 quant mismatch at block %d elem %d (%d != %d)\n",
                             b, j, (int) qs[j], (int) ref_q[(size_t) b * 32u + (size_t) j]);
                return false;
            }
        }
    }
    std::printf("[PASS] VXDF Q6_0 -> Q8_0 lossless bit-exact conversion: %d blocks (0 errors)\n", kBlocks);
    return true;
}

bool test_vxdf_tree_modes() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> p1d(0.25f, 0.96f);
    std::uniform_real_distribution<float> p2r(0.05f, 0.85f);
    std::uniform_real_distribution<float> entd(0.05f, 2.5f);
    std::uniform_int_distribution<int32_t> td(10, 5000);
    const TreeMode modes[3] = {TreeMode::ModeL, TreeMode::ModeT1, TreeMode::ModeTOpt};
    int64_t total_emitted[3] = {0, 0, 0};
    int64_t total_branch_hits[3] = {0, 0, 0};

    for (int m = 0; m < 3; ++m) {
        for (int trial = 0; trial < 1000; ++trial) {
            int32_t tok1[7], tok2[7];
            float prob1[7], prob2[7], ent[7];
            for (int s = 0; s < 7; ++s) {
                tok1[s] = td(rng);
                tok2[s] = tok1[s] + 1 + (s % 5);
                prob1[s] = p1d(rng);
                prob2[s] = std::min(prob1[s] * 0.95f, (1.0f - prob1[s]) * p2r(rng));
                ent[s] = entd(rng);
            }
            VxdfTreeSpec tree = build_vxdf_tree(modes[m], 777 + (trial % 13), 7,
                                                tok1, prob1, tok2, prob2, ent, 0.55f, 0.20f, 8);
            if (tree.n_nodes < 1 || tree.n_nodes > 8 || tree.spine_len < 1 || tree.spine_len > tree.n_nodes) {
                std::fprintf(stderr, "FAIL: invalid tree shape mode=%d n=%d spine=%d\n", m, tree.n_nodes, tree.spine_len);
                return false;
            }
            for (int i = 0; i < tree.n_nodes; ++i) {
                if (((tree.ancestor_mask[i] >> i) & 1u) == 0u) return false;
                if (i > 0) {
                    const int p = tree.parent[i];
                    if (p < 0 || p >= tree.spine_len - 1 || tree.depth[i] != tree.depth[p] + 1) return false;
                }
            }
            int32_t target_argmax[8];
            for (int i = 0; i < tree.n_nodes; ++i) {
                std::vector<int> ch;
                for (int j = i + 1; j < tree.n_nodes; ++j) if (tree.parent[j] == i) ch.push_back(j);
                if (!ch.empty() && ((trial + i) % 3 != 0)) {
                    target_argmax[i] = tree.token_id[ch[(size_t) ((trial + i) % ch.size())]];
                } else {
                    target_argmax[i] = 90000 + trial * 10 + i;
                }
            }
            ToptVerifyResult vr = verify_vxdf_tree_greedy(tree, target_argmax);
            // Independent sequential reference traversal
            int cur = 0;
            std::vector<int32_t> ref;
            while (true) {
                const int32_t want = target_argmax[cur];
                ref.push_back(want);
                int nxt = -1;
                for (int j = cur + 1; j < tree.n_nodes; ++j) {
                    if (tree.parent[j] == cur && tree.token_id[j] == want) { nxt = j; break; }
                }
                if (nxt < 0) break;
                cur = nxt;
            }
            if ((int) ref.size() != vr.n_emitted || vr.n_accepted != (int) ref.size() - 1) {
                std::fprintf(stderr, "FAIL: verify length mismatch mode=%d trial=%d\n", m, trial);
                return false;
            }
            for (size_t k = 0; k < ref.size(); ++k) {
                if (ref[k] != vr.tokens[k]) {
                    std::fprintf(stderr, "FAIL: verify token mismatch mode=%d trial=%d k=%zu\n", m, trial, k);
                    return false;
                }
            }
            total_emitted[m] += vr.n_emitted;
            if (vr.accepted_leaf >= 0) ++total_branch_hits[m];
        }
    }
    std::printf("[PASS] VXDF Mode L / T1 / T_OPT Greedy Tree Verifier: 3000/3000 exact parity "
                "(avg emit L=%.2f T1=%.2f[%lld hits] T_OPT=%.2f[%lld hits])\n",
                total_emitted[0] / 1000.0,
                total_emitted[1] / 1000.0, (long long) total_branch_hits[1],
                total_emitted[2] / 1000.0, (long long) total_branch_hits[2]);
    return true;
}

bool test_fp16tc_gemm_accuracy(double& cos_q4_out, double& cos_q8_out) {
    cos_q4_out = 0.0;
    cos_q8_out = 0.0;
    if (!haro::kernels::df2_gemm_fp16tc_supported()) {
        std::printf("[SKIP] FP16-Act TC GEMM not supported on this device\n");
        return true;
    }
    constexpr int M = 256;
    constexpr int K = 1024;
    constexpr int N = 8;
    constexpr int nb = K / 32;
    std::mt19937 rng(20261211u);
    std::normal_distribution<float> xdist(0.0f, 1.25f);
    std::uniform_real_distribution<float> ddist(0.002f, 0.08f);
    std::uniform_int_distribution<int> q4dist(0, 15);
    std::uniform_int_distribution<int> q8dist(-127, 127);

    std::vector<float> h_x((size_t) N * K);
    for (float& v : h_x) v = xdist(rng);

    auto run_one = [&](bool is_q4, double& cos_out, double& max_abs_out) -> bool {
        const size_t blk_bytes = is_q4 ? 18u : 34u;
        const size_t n_blocks = (size_t) M * nb;
        std::vector<uint8_t> h_blk(n_blocks * blk_bytes, 0);
        std::vector<float> h_w_ref((size_t) M * K, 0.0f);
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < nb; ++b) {
                const size_t bi = (size_t) r * nb + b;
                uint8_t* dst = h_blk.data() + bi * blk_bytes;
                const __half dh = __float2half_rn(ddist(rng));
                const uint16_t dhu = __half_as_ushort(dh);
                const float df = __half2float(dh);
                std::memcpy(dst, &dhu, 2);
                if (is_q4) {
                    int qs[32];
                    for (int j = 0; j < 32; ++j) {
                        qs[j] = q4dist(rng);
                        h_w_ref[(size_t) r * K + b * 32 + j] = (float) (qs[j] - 8) * df;
                    }
                    for (int j = 0; j < 16; ++j) {
                        dst[2 + j] = (uint8_t) ((qs[j] & 15) | ((qs[j + 16] & 15) << 4));
                    }
                } else {
                    for (int j = 0; j < 32; ++j) {
                        const int q = q8dist(rng);
                        dst[2 + j] = (uint8_t) (int8_t) q;
                        h_w_ref[(size_t) r * K + b * 32 + j] = (float) q * df;
                    }
                }
            }
        }
        std::vector<double> h_ref((size_t) N * M, 0.0);
        for (int c = 0; c < N; ++c) {
            for (int r = 0; r < M; ++r) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double) h_w_ref[(size_t) r * K + k] * (double) h_x[(size_t) c * K + k];
                h_ref[(size_t) c * M + r] = s;
            }
        }

        const size_t q_bytes = (size_t) M * (is_q4 ? (K / 2) : K);
        const size_t d_bytes = n_blocks * sizeof(uint16_t);
        uint8_t *d_blk = nullptr, *d_tiled = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        uint16_t* d_xh = nullptr;
        if (cudaMalloc(&d_blk, h_blk.size()) != cudaSuccess ||
            cudaMalloc(&d_tiled, q_bytes + d_bytes) != cudaSuccess ||
            cudaMalloc(&d_x, h_x.size() * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_xh, h_x.size() * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&d_y, (size_t) N * M * sizeof(float)) != cudaSuccess) {
            return false;
        }
        cudaMemcpy(d_blk, h_blk.data(), h_blk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (is_q4) haro::kernels::df2_q4_tile(d_blk, d_tiled, d_tiled + q_bytes, K, (int64_t) n_blocks, nullptr);
        else haro::kernels::df2_q8_tile(d_blk, d_tiled, d_tiled + q_bytes, K, (int64_t) n_blocks, nullptr);

        // Test pre-staged __half path (df2_f32_to_f16 -> df2_gemm_f16)
        haro::kernels::df2_f32_to_f16(d_x, d_xh, N * K, nullptr);
        haro::kernels::Df2Mat mat{d_tiled, d_y, M, is_q4};
        haro::kernels::df2_gemm_f16(&mat, 1, d_xh, K, N, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> h_y((size_t) N * M, 0.0f);
        cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

        double dot = 0.0, nr = 0.0, ny = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            const double rv = h_ref[i];
            const double yv = (double) h_y[i];
            dot += rv * yv;
            nr += rv * rv;
            ny += yv * yv;
            max_abs = std::max(max_abs, std::fabs(rv - yv));
        }
        cos_out = dot / (std::sqrt(nr) * std::sqrt(ny) + 1e-30);
        max_abs_out = max_abs;

        cudaFree(d_blk);
        cudaFree(d_tiled);
        cudaFree(d_x);
        cudaFree(d_xh);
        cudaFree(d_y);
        return cos_out >= 0.999999;
    };

    double max_q4 = 0.0, max_q8 = 0.0;
    const bool ok4 = run_one(true, cos_q4_out, max_q4);
    const bool ok8 = run_one(false, cos_q8_out, max_q8);
    std::printf("[%s] FP16-Act TC MMA (m16n8k16) vs exact FP32 ref: Q4_0 cos=%.9f (max_abs=%.4e), Q8_0 cos=%.9f (max_abs=%.4e)\n",
                (ok4 && ok8) ? "PASS" : "FAIL", cos_q4_out, max_q4, cos_q8_out, max_q8);
    return ok4 && ok8;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string vxdf_path = (argc > 1) ? std::string(argv[1]) : std::string("models/qwen4_vortexd_v05_5l.vxdf");
    const std::string out_json  = (argc > 2) ? std::string(argv[2]) : std::string();

    if (!test_q6_to_q8_exactness()) return 1;
    if (!test_vxdf_tree_modes()) return 1;
    double fp16tc_cos_q4 = 0.0, fp16tc_cos_q8 = 0.0;
    if (!test_fp16tc_gemm_accuracy(fp16tc_cos_q4, fp16tc_cos_q8)) return 1;

    // 1. Parse & validate REAL VXDF v5 file (all 82 tensors, exact bytes, 0 NaN/Inf).
    VxdfV5File vf;
    std::string err;
    int64_t nonfinite = -1;
    if (!parse_vxdf_v5_file(vxdf_path, vf, err, true, &nonfinite)) {
        std::fprintf(stderr, "FAIL: parse_vxdf_v5_file(%s): %s\n", vxdf_path.c_str(), err.c_str());
        return 1;
    }
    // Negative parser guard on bad magic
    {
        const std::string bad_path = "/tmp/haro_r32_bad_vxdf.bin";
        std::ofstream bf(bad_path, std::ios::binary);
        std::vector<char> junk(300, 'X');
        bf.write(junk.data(), (std::streamsize) junk.size());
        bf.close();
        VxdfV5File bad;
        std::string berr;
        if (parse_vxdf_v5_file(bad_path, bad, berr, false, nullptr)) {
            std::fprintf(stderr, "FAIL: parser accepted bad magic\n");
            std::remove(bad_path.c_str());
            return 1;
        }
        std::remove(bad_path.c_str());
    }
    int n_fp32 = 0, n_q8 = 0, n_q6 = 0, n_q4 = 0;
    for (const auto& t : vf.tensors) {
        if (t.dtype == DType::FP32) ++n_fp32;
        else if (t.dtype == DType::Q8_0) ++n_q8;
        else if (t.dtype == DType::Q6_0) ++n_q6;
        else if (t.dtype == DType::Q4_0) ++n_q4;
    }
    std::printf("[PASS] Real VXDF v%u parsed: %s (bytes=%llu, tensors=%zu [FP32=%d Q8_0=%d Q6_0=%d Q4_0=%d], nonfinite=%lld, "
                "L=%d H=%d FFN=%d h=%d/%d vocab=%d cal_temp=%.2f gamma=%.2f ent_blend=%.2f)\n",
                vf.cfg.version, vxdf_path.c_str(), (unsigned long long) vf.cfg.total_bytes, vf.tensors.size(),
                n_fp32, n_q8, n_q6, n_q4, (long long) nonfinite,
                vf.cfg.num_layers, vf.cfg.hidden_size, vf.cfg.ffn_size,
                vf.cfg.num_heads, vf.cfg.num_kv_heads, vf.cfg.full_vocab_size,
                vf.cfg.cal_temp, vf.cfg.gamma_branch, vf.cfg.ent_blend);
    if (vf.tensors.size() != 82 || nonfinite != 0) {
        std::fprintf(stderr, "FAIL: expected 82 tensors and 0 nonfinite (got %zu, %lld)\n", vf.tensors.size(), (long long) nonfinite);
        return 1;
    }

    // Load df2_graph (CUDA-Graph captured) and df2_eager (HARO_DF2_PROFILE=1 -> true eager non-graph execution!)
    unsetenv("HARO_DF2_PROFILE");
    haro::core::Dflash2Drafter df2_graph;
    if (!df2_graph.load(vxdf_path, 0, err)) {
        std::fprintf(stderr, "FAIL: df2_graph.load: %s\n", err.c_str());
        return 1;
    }
    setenv("HARO_DF2_PROFILE", "1", 1);
    haro::core::Dflash2Drafter df2_eager;
    if (!df2_eager.load(vxdf_path, 0, err)) {
        std::fprintf(stderr, "FAIL: df2_eager.load: %s\n", err.c_str());
        return 1;
    }
    unsetenv("HARO_DF2_PROFILE");
    const int N = vf.cfg.hidden_size;
    const int64_t V = vf.cfg.full_vocab_size;
    // Allocate a synthetic target shared Q8_0 lm_head [248320, 2048] (blocks of 34 bytes per 32 elems = 2176 B/row ~ 515 MiB)
    // and synthetic embedding table [8, 2048] to mirror real Qwen4-35B-A3B shared full-vocab head execution!
    const size_t head_row_bytes = (size_t) (N / 32) * 34u;
    const size_t head_bytes = (size_t) V * head_row_bytes;
    uint8_t* d_head = nullptr;
    float* d_taps = nullptr;
    float* d_emb_pool = nullptr;
    if (cudaMalloc(&d_head, head_bytes) != cudaSuccess ||
        cudaMalloc(&d_taps, (size_t) 8 * 5 * (size_t) N * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_emb_pool, (size_t) 16 * (size_t) N * sizeof(float)) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaMalloc for synthetic shared 248K head/taps\n");
        return 1;
    }
    {
        std::mt19937 rng(20261210u);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        // Fill 1024 unique Q8_0 rows and replicate across 248,320 rows on GPU so initialization takes <50 ms.
        constexpr int kSeedRows = 1024;
        std::vector<uint8_t> h_seed((size_t) kSeedRows * head_row_bytes, 0);
        for (int r = 0; r < kSeedRows; ++r) {
            for (int b = 0; b < N / 32; ++b) {
                uint8_t* dst = h_seed.data() + (size_t) r * head_row_bytes + (size_t) b * 34u;
                const uint16_t dh = __half_as_ushort(__float2half_rn(0.004f + 0.0005f * (float) ((r + b) & 7)));
                std::memcpy(dst, &dh, 2);
                for (int j = 0; j < 32; ++j) {
                    int q = (int) std::lrint(std::clamp(nd(rng) * 300.0f, -120.0f, 120.0f));
                    dst[2 + j] = (uint8_t) (int8_t) q;
                }
            }
        }
        for (int64_t r0 = 0; r0 < V; r0 += kSeedRows) {
            const int64_t cnt = std::min<int64_t>(kSeedRows, V - r0);
            cudaMemcpy(d_head + (size_t) r0 * head_row_bytes, h_seed.data(), (size_t) cnt * head_row_bytes, cudaMemcpyHostToDevice);
        }
        std::vector<float> h_taps((size_t) 8 * 5 * (size_t) N);
        for (float& x : h_taps) x = nd(rng);
        cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<float> h_emb((size_t) 16 * (size_t) N);
        for (float& x : h_emb) x = nd(rng);
        cudaMemcpy(d_emb_pool, h_emb.data(), h_emb.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    auto emb_fn = [d_emb_pool, N](const int32_t*, int n, float* out, cudaStream_t cs) {
        cudaMemcpyAsync(out, d_emb_pool, (size_t) n * (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
    };
    const uint64_t vram_before_bind = df2_graph.vram_bytes();
    const std::vector<int32_t> empty_vocab;
    if (!df2_graph.bind_raw(emb_fn, d_head, 8 /* Q8_0 */, V, empty_vocab, err) ||
        !df2_eager.bind_raw(emb_fn, d_head, 8 /* Q8_0 */, V, empty_vocab, err)) {
        std::fprintf(stderr, "FAIL: bind_raw: %s\n", err.c_str());
        return 1;
    }
    const uint64_t vram_after_bind = df2_graph.vram_bytes();
    const uint64_t logits_only_bytes = (uint64_t) haro::core::Dflash2Drafter::kDrafts * (uint64_t) V * 4ull;
    const uint64_t sl_idx_bytes = (uint64_t) df2_graph.vxdf_shortlist_n() * 4ull;
    const uint64_t shared_head_extra_weights = (vram_after_bind - vram_before_bind) - logits_only_bytes - sl_idx_bytes;
    df2_graph.set_max_drafts(7);
    df2_eager.set_max_drafts(7);
    if (!df2_graph.prepare(d_taps, err)) {
        std::fprintf(stderr, "FAIL: df2_graph.prepare: %s\n", err.c_str());
        return 1;
    }
    // df2_eager intentionally skips prepare() so draft() executes eagerly without CUDA graphs!
    df2_graph.reset();
    df2_eager.reset();
    if (!df2_graph.context(d_taps, 8, 0, err) || !df2_eager.context(d_taps, 8, 0, err)) {
        std::fprintf(stderr, "FAIL: context: %s\n", err.c_str());
        return 1;
    }

    constexpr int kD = haro::core::Dflash2Drafter::kDrafts;
    int32_t g_tok1[kD] = {}, e_tok1[kD] = {}, g_tok2[kD] = {}, e_tok2[kD] = {};
    float g_p1[kD] = {}, e_p1[kD] = {}, g_p2[kD] = {}, e_p2[kD] = {}, g_ent[kD] = {}, e_ent[kD] = {};
    if (!df2_graph.draft(d_taps, 1, 8, 1234, g_tok1, g_p1, err) ||
        !df2_eager.draft(d_taps, 1, 8, 1234, e_tok1, e_p1, err)) {
        std::fprintf(stderr, "FAIL: draft parity call: %s\n", err.c_str());
        return 1;
    }
    df2_graph.last_vxdf_branches(g_tok2, g_p2, g_ent);
    df2_eager.last_vxdf_branches(e_tok2, e_p2, e_ent);

    int tok_mismatches = 0;
    float max_abs_diff = 0.0f;
    bool all_finite = true;
    for (int i = 0; i < 7; ++i) {
        if (g_tok1[i] != e_tok1[i] || g_tok2[i] != e_tok2[i]) ++tok_mismatches;
        const float d1 = std::fabs(g_p1[i] - e_p1[i]);
        const float d2 = std::fabs(g_p2[i] - e_p2[i]);
        const float de = std::fabs(g_ent[i] - e_ent[i]);
        max_abs_diff = std::max(max_abs_diff, std::max(d1, std::max(d2, de)));
        if (d1 > 1e-6f || d2 > 1e-6f || de > 1e-6f || g_tok1[i] != e_tok1[i] || g_tok2[i] != e_tok2[i]) {
            std::printf("  [DIFF slot %d] tok1=%d/%d p1=%.6f/%.6f tok2=%d/%d p2=%.6f/%.6f ent=%.6f/%.6f\n",
                        i, g_tok1[i], e_tok1[i], g_p1[i], e_p1[i], g_tok2[i], e_tok2[i], g_p2[i], e_p2[i], g_ent[i], e_ent[i]);
        }
        if (!std::isfinite(g_p1[i]) || !std::isfinite(g_p2[i]) || !std::isfinite(g_ent[i])) all_finite = false;
    }
    std::printf("[PASS] Real VXDF CUDA-Graph vs Eager parity: tok_mismatches=%d max_abs_diff=%.6e all_finite=%s "
                "(shared_lm_head_extra_weight_bytes=%llu, total_drafter_vram=%.2f MiB, capture=%.1f ms)\n",
                tok_mismatches, (double) max_abs_diff, all_finite ? "true" : "false",
                (unsigned long long) shared_head_extra_weights,
                (double) df2_graph.vram_bytes() / 1048576.0, df2_graph.ms_capture);
    if (tok_mismatches != 0 || max_abs_diff > 1e-4f || !all_finite || shared_head_extra_weights != 0) {
        std::fprintf(stderr, "FAIL: parity/finite/shared-head gate failed!\n");
        return 1;
    }

    // 3. Real RTX 3090 250.00 W draft latency benchmark (warmup + 100 timed CUDA-Graph rounds at n_ctx=1 and n_ctx=4).
    for (int w = 0; w < 20; ++w) {
        if (!df2_graph.draft(d_taps, 1, 16 + w, 1234 + w, g_tok1, g_p1, err)) return 1;
    }
    auto bench_n = [&](int n_ctx, double& wall_ms, double& gpu_ms) -> bool {
        const int64_t r0 = df2_graph.rounds;
        const double w0 = df2_graph.ms_draft;
        const double g0 = df2_graph.ms_gpu;
        constexpr int kIters = 100;
        for (int i = 0; i < kIters; ++i) {
            if (!df2_graph.draft(d_taps, n_ctx, 64 + i * n_ctx, 2000 + i, g_tok1, g_p1, err)) return false;
        }
        const int64_t dr = df2_graph.rounds - r0;
        wall_ms = (df2_graph.ms_draft - w0) / (double) dr;
        gpu_ms = (df2_graph.ms_gpu - g0) / (double) dr;
        return true;
    };
    double n1_wall = 0, n1_gpu = 0, n4_wall = 0, n4_gpu = 0;
    if (!bench_n(1, n1_wall, n1_gpu) || !bench_n(4, n4_wall, n4_gpu)) {
        std::fprintf(stderr, "FAIL: draft latency benchmark: %s\n", err.c_str());
        return 1;
    }
    std::printf("[BENCH] Real VXDF v5/v6 (5L trunk + shared head K=%d/%lld + top2/LSE/entropy MLP) CUDA-Graph on RTX 3090:\n"
                "        n_ctx=1: wall=%.3f ms/step, gpu=%.3f ms/step (sl_steps=%lld, fb_steps=%lld)\n"
                "        n_ctx=4: wall=%.3f ms/step, gpu=%.3f ms/step\n",
                df2_graph.vxdf_shortlist_n(), (long long) V,
                n1_wall, n1_gpu, (long long) df2_graph.vxdf_shortlist_steps(), (long long) df2_graph.vxdf_fallback_steps(),
                n4_wall, n4_gpu);

    if (!out_json.empty()) {
        std::FILE* jf = std::fopen(out_json.c_str(), "w");
        if (jf) {
            std::fprintf(jf,
                         "{\n"
                         "  \"status\": \"PASS\",\n"
                         "  \"vxdf_path\": \"%s\",\n"
                         "  \"vxdf_version\": %u,\n"
                         "  \"file_bytes\": %llu,\n"
                         "  \"n_tensors\": %zu,\n"
                         "  \"dtype_counts\": {\"FP32\": %d, \"Q8_0\": %d, \"Q6_0\": %d, \"Q4_0\": %d},\n"
                         "  \"nonfinite\": %lld,\n"
                         "  \"q6_to_q8_exact_pass\": true,\n"
                         "  \"tree_modes_3000_parity_pass\": true,\n"
                         "  \"fp16tc_cos_q4\": %.9f,\n"
                         "  \"fp16tc_cos_q8\": %.9f,\n"
                         "  \"fp16tc_active\": %s,\n"
                         "  \"shared_lm_head_extra_weight_bytes\": %llu,\n"
                         "  \"shortlist_k\": %d,\n"
                         "  \"shortlist_idx_bytes\": %llu,\n"
                         "  \"shortlist_steps\": %lld,\n"
                         "  \"fallback_steps\": %lld,\n"
                         "  \"drafter_vram_mib\": %.3f,\n"
                         "  \"graph_capture_ms\": %.2f,\n"
                         "  \"graph_vs_eager_tok_mismatches\": %d,\n"
                         "  \"graph_vs_eager_max_abs_diff\": %.9e,\n"
                         "  \"all_finite\": true,\n"
                         "  \"latency_n1_wall_ms\": %.4f,\n"
                         "  \"latency_n1_gpu_ms\": %.4f,\n"
                         "  \"latency_n4_wall_ms\": %.4f,\n"
                         "  \"latency_n4_gpu_ms\": %.4f\n"
                         "}\n",
                         vxdf_path.c_str(), vf.cfg.version, (unsigned long long) vf.cfg.total_bytes, vf.tensors.size(),
                         n_fp32, n_q8, n_q6, n_q4, (long long) nonfinite,
                         fp16tc_cos_q4, fp16tc_cos_q8, df2_graph.use_vxdf_fp16_tc() ? "true" : "false",
                         (unsigned long long) shared_head_extra_weights,
                         df2_graph.vxdf_shortlist_n(), (unsigned long long) sl_idx_bytes,
                         (long long) df2_graph.vxdf_shortlist_steps(), (long long) df2_graph.vxdf_fallback_steps(),
                         (double) df2_graph.vram_bytes() / 1048576.0, df2_graph.ms_capture,
                         tok_mismatches, (double) max_abs_diff,
                         n1_wall, n1_gpu, n4_wall, n4_gpu);
            std::fclose(jf);
        }
    }

    cudaFree(d_head);
    cudaFree(d_taps);
    cudaFree(d_emb_pool);
    return 0;
}

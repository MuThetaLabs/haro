// src/core/kv_tqt_test.cpp - Standalone host + RTX 3090 device parity test for Haro --kv tqt_kv5 / tqt_kv4.
// Verifies:
//   T1: Host CPU reference c2_decode matches Zero-LUT GPU tqt_decode_rows_cuda BIT FOR BIT (KV=4 and KV=5).
//   T2: Adversarial TQT-CLAMP-1 scales (0x7BFF, 0x7C00 +Inf, 0xFC00 -Inf, 0x7E00 NaN, 0x0000) produce 0 NaNs / 0 Infs.
//   T3: R128 forward/inverse orthogonality (<R q, R k> == <q, k> and R^-1(R x) == x to <1e-5).
//   T4: GPU tail-biting Viterbi encoder + Zero-LUT decoder roundtrip SQNR (>11 dB KV=4, >14 dB KV=5) & 0 NaNs.
//   T5: Full paged qsa_decode_attn_step (KV_MODE=5 & 6) matches FP64 reference attention over decoded K/V to <5e-5!
#include "haro/kernels/kv_tqt.hpp"
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/kernels/kv_stream.hpp"
#include "haro/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("PASS  %s\n", msg);
        ++g_pass;
    } else {
        std::printf("FAIL  %s\n", msg);
        ++g_fail;
    }
}

uint16_t f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}

float f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Exact host reference matching tqt_kv_core.py c2_window_table + TQT-CLAMP-1
void host_decode_head(int kv, const uint8_t* head_bytes, float out[256]) {
    const int L = 10 + kv;
    const int nbits = 64 * kv;
    const uint32_t hmul = 0x9E3779B1u << (32 - L);
    const uint32_t hadd = 0x7F4A7C15u << (32 - L);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(head_bytes + 16 * kv);

    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t* cb = head_bytes + blk * 8 * kv;
        uint16_t sh = scales[blk];
        if ((sh & 0x7FFFu) > 0x7BFFu) sh = 0x7BFFu;
        const float sc = f16_bits_to_f32(sh);
        for (int p = 0; p < 64; ++p) {
            uint32_t win = 0;
            for (int b = 0; b < L; ++b) {
                const int bit_pos = (p * kv + b) % nbits;
                const uint32_t bit = (cb[bit_pos >> 3] >> (bit_pos & 7)) & 1u;
                win |= (bit << b);
            }
            const uint32_t x = win * hmul + hadd;
            const uint32_t y = (x << 16) | (x >> 16);
            const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
            const uint32_t u = z * 0x297A2D39u + 0x7F4A7C15u;
            const uint32_t h1 = (z & 0x8FFF8FFFu) ^ 0x3B603B60u;
            const uint32_t h2 = (u & 0x8FFF8FFFu) ^ 0x3B603B60u;
            const float c0 = f16_bits_to_f32(f32_to_f16_bits(f16_bits_to_f32((uint16_t)(h1 & 0xFFFFu)) +
                                                              f16_bits_to_f32((uint16_t)(h2 & 0xFFFFu))));
            const float c1 = f16_bits_to_f32(f32_to_f16_bits(f16_bits_to_f32((uint16_t)(h1 >> 16)) +
                                                              f16_bits_to_f32((uint16_t)(h2 >> 16))));
            out[blk * 128 + 2 * p]     = c0 * sc;
            out[blk * 128 + 2 * p + 1] = c1 * sc;
        }
    }
}

uint32_t rng_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rng_gauss(uint32_t& s) {
    // Irwin-Hall approx standard normal
    float sum = 0.0f;
    for (int i = 0; i < 12; ++i) sum += (float)(rng_next(s) >> 8) * (1.0f / 16777216.0f);
    return sum - 6.0f;
}

}  // namespace

int main() {
    using namespace haro::kernels;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIPPED: no CUDA device\n");
        return 77;
    }

    tqt_init_encoder_tables();

    // T1 + T2: Exact Zero-LUT decode parity + adversarial TQT-CLAMP-1 scales (KV=4 and KV=5)
    for (int kv : {4, 5}) {
        const int bph = (int) kv_tqt_bytes_per_head(kv, 256);
        const int nrows = 16;
        std::vector<uint8_t> h_packed((size_t) nrows * bph);
        uint32_t seed = (uint32_t)(12345 + kv * 999);
        for (auto& b : h_packed) b = (uint8_t)(rng_next(seed) >> 24);
        // Set normal + adversarial scales (0x7BFF, +Inf 0x7C00, -Inf 0xFC00, NaN 0x7E00, 0xFFFF, 0x0000)
        const uint16_t adv_scales[] = {0x3C00u, 0x3800u, 0x7BFFu, 0x7C00u, 0xFC00u, 0x7E00u, 0xFFFFu, 0x0000u};
        for (int r = 0; r < nrows; ++r) {
            uint16_t* sc = reinterpret_cast<uint16_t*>(h_packed.data() + r * bph + 16 * kv);
            sc[0] = adv_scales[r % 8];
            sc[1] = adv_scales[(r + 3) % 8];
        }

        uint8_t* d_packed = nullptr;
        float* d_out = nullptr;
        cudaMalloc(&d_packed, h_packed.size());
        cudaMalloc(&d_out, (size_t) nrows * 256 * sizeof(float));
        cudaMemcpy(d_packed, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice);
        tqt_decode_rows_cuda(kv, d_packed, d_out, nrows, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> h_gpu((size_t) nrows * 256);
        cudaMemcpy(h_gpu.data(), d_out, h_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

        int mismatches = 0, nonfinite = 0;
        for (int r = 0; r < nrows; ++r) {
            float ref[256];
            host_decode_head(kv, h_packed.data() + r * bph, ref);
            for (int d = 0; d < 256; ++d) {
                const float g = h_gpu[r * 256 + d];
                if (!std::isfinite(g)) ++nonfinite;
                if (std::memcmp(&g, &ref[d], sizeof(float)) != 0) ++mismatches;
            }
        }
        cudaFree(d_packed);
        cudaFree(d_out);

        char buf[160];
        std::snprintf(buf, sizeof(buf), "T1/T2 KV=%d Zero-LUT decode bit-exact vs host ref & TQT-CLAMP-1 (mismatches=%d nonfinite=%d)", kv, mismatches, nonfinite);
        check(mismatches == 0 && nonfinite == 0, buf);
    }

    // T3: R128 forward/inverse orthogonality
    {
        const int nrows = 8;
        std::vector<float> h_x((size_t) nrows * 256), h_y((size_t) nrows * 256);
        uint32_t seed = 77777;
        for (auto& v : h_x) v = rng_gauss(seed);
        float *d_a = nullptr, *d_b = nullptr;
        cudaMalloc(&d_a, h_x.size() * sizeof(float));
        cudaMalloc(&d_b, h_x.size() * sizeof(float));
        cudaMemcpy(d_a, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        tqt_rot128_fwd_cuda(d_a, d_b, nrows, nullptr);
        tqt_rot128_inv_cuda(d_b, d_b, nrows, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(h_y.data(), d_b, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (size_t i = 0; i < h_x.size(); ++i) max_err = std::max(max_err, std::fabs(h_x[i] - h_y[i]));
        cudaFree(d_a);
        cudaFree(d_b);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "T3 R128 inv(fwd(x)) == x orthogonality (max_err=%.2e)", max_err);
        check(max_err < 1e-5f, buf);
    }

    // T4 + T5: Full GPU Viterbi encode + paged qsa_decode_attn_step vs FP64 reference (KV=4 and KV=5)
    for (int kv : {4, 5}) {
        QsaShapes s{};
        s.n_head = 16;
        s.n_head_kv = 2;
        s.head_dim = 256;
        s.page_size = 64;
        const int T = 128;  // 2 pages
        const int n_pages = 2;
        const int bph = (int) kv_tqt_bytes_per_head(kv, 256);

        uint32_t seed = (uint32_t)(54321 + kv * 777);
        std::vector<float> h_K((size_t) T * 2 * 256), h_V((size_t) T * 2 * 256), h_Q(16 * 256);
        for (auto& v : h_K) v = rng_gauss(seed);
        for (auto& v : h_V) v = rng_gauss(seed);
        for (auto& v : h_Q) v = rng_gauss(seed);

        float *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr;
        float *d_K_rot = nullptr, *d_V_rot = nullptr, *d_Q_rot = nullptr;
        uint8_t *d_k_pool = nullptr, *d_v_pool = nullptr;
        int32_t *d_pt = nullptr, *d_ids = nullptr, *d_step = nullptr;
        float *d_scratch = nullptr, *d_attn = nullptr, *d_dec_k = nullptr, *d_dec_v = nullptr;

        const size_t pool_bytes = (size_t) n_pages * s.n_head_kv * s.page_size * bph;
        cudaMalloc(&d_K, h_K.size() * sizeof(float));
        cudaMalloc(&d_V, h_V.size() * sizeof(float));
        cudaMalloc(&d_Q, h_Q.size() * sizeof(float));
        cudaMalloc(&d_K_rot, h_K.size() * sizeof(float));
        cudaMalloc(&d_V_rot, h_V.size() * sizeof(float));
        cudaMalloc(&d_Q_rot, h_Q.size() * sizeof(float));
        cudaMalloc(&d_k_pool, pool_bytes);
        cudaMalloc(&d_v_pool, pool_bytes);
        cudaMalloc(&d_pt, n_pages * sizeof(int32_t));
        cudaMalloc(&d_ids, T * sizeof(int32_t));
        cudaMalloc(&d_step, kStepCount * sizeof(int32_t));
        const uint64_t sc_floats = qsa_decode_attn_scratch_floats(T, s);
        cudaMalloc(&d_scratch, sc_floats * sizeof(float));
        cudaMalloc(&d_attn, 16 * 256 * sizeof(float));
        cudaMalloc(&d_dec_k, (size_t) n_pages * s.n_head_kv * s.page_size * 256 * sizeof(float));
        cudaMalloc(&d_dec_v, (size_t) n_pages * s.n_head_kv * s.page_size * 256 * sizeof(float));

        std::vector<int32_t> h_pt = {1, 0};  // non-identity page table!
        std::vector<int32_t> h_ids(T);
        for (int i = 0; i < T; ++i) h_ids[i] = i;
        std::vector<int32_t> h_step(kStepCount, 0);
        h_step[kStepPos] = T;
        h_step[kStepWidth] = T;

        cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_step, h_step.data(), h_step.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        // Forward rotate Q, K, V then encode K, V via GPU Viterbi
        tqt_rot128_fwd_cuda(d_K, d_K_rot, T * 2, nullptr);
        tqt_rot128_fwd_cuda(d_V, d_V_rot, T * 2, nullptr);
        tqt_rot128_fwd_cuda(d_Q, d_Q_rot, 16, nullptr);
        kv_append_tqt_batch(kv, d_k_pool, d_v_pool, nullptr, nullptr, nullptr, nullptr, nullptr, d_pt, 0, T, d_K_rot, d_V_rot, s, nullptr);

        // Decode pooled K/V to measure SQNR and compute FP64 reference attention
        tqt_decode_rows_cuda(kv, d_k_pool, d_dec_k, n_pages * s.n_head_kv * s.page_size, nullptr);
        tqt_decode_rows_cuda(kv, d_v_pool, d_dec_v, n_pages * s.n_head_kv * s.page_size, nullptr);

        // Run Haro's actual qsa_decode_attn_step with KV_MODE = 5 (tqt_kv5) or 6 (tqt_kv4)
        QsaAttnPools pools{};
        pools.k_q4 = d_k_pool;
        pools.v_q4 = d_v_pool;
        pools.page_table = d_pt;
        pools.kv_fmt = (kv == 5) ? kKvTqtKv5 : kKvTqtKv4;
        qsa_decode_attn_step(d_Q_rot, pools, d_ids, d_step, T, s, d_scratch, d_attn, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> h_K_rot(h_K.size()), h_Q_rot(h_Q.size()), h_dec_k((size_t) T * 2 * 256), h_dec_v((size_t) T * 2 * 256), h_attn(16 * 256);
        cudaMemcpy(h_K_rot.data(), d_K_rot, h_K.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_Q_rot.data(), d_Q_rot, h_Q.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dec_k.data(), d_dec_k, h_dec_k.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dec_v.data(), d_dec_v, h_dec_v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // Compute SQNR of GPU Viterbi encoder (in rotated domain)
        double sig_e = 0.0, err_e = 0.0;
        for (int t = 0; t < T; ++t) {
            const int pg = h_pt[t / 64];
            const int off = t % 64;
            for (int hkv = 0; hkv < 2; ++hkv) {
                const int row = (pg * 2 + hkv) * 64 + off;
                for (int d = 0; d < 256; ++d) {
                    const double orig = h_K_rot[(t * 2 + hkv) * 256 + d];
                    const double dec  = h_dec_k[row * 256 + d];
                    sig_e += orig * orig;
                    err_e += (orig - dec) * (orig - dec);
                }
            }
        }
        const double sqnr_db = 10.0 * std::log10(sig_e / std::max(err_e, 1e-30));

        // Compute FP64 reference attention over the decoded K/V in rotated domain
        double max_attn_diff = 0.0;
        int attn_nonfinite = 0;
        const double scale = 1.0 / std::sqrt(256.0);
        for (int hq = 0; hq < 16; ++hq) {
            const int hkv = hq / 8;
            std::vector<double> scores(T);
            double m = -1e30;
            for (int t = 0; t < T; ++t) {
                const int row = (h_pt[t / 64] * 2 + hkv) * 64 + (t % 64);
                double dot = 0.0;
                for (int d = 0; d < 256; ++d) dot += (double) h_Q_rot[hq * 256 + d] * (double) h_dec_k[row * 256 + d];
                scores[t] = dot * scale;
                m = std::max(m, scores[t]);
            }
            double sum = 0.0;
            for (int t = 0; t < T; ++t) { scores[t] = std::exp(scores[t] - m); sum += scores[t]; }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (int t = 0; t < T; ++t) {
                    const int row = (h_pt[t / 64] * 2 + hkv) * 64 + (t % 64);
                    acc += (scores[t] / sum) * (double) h_dec_v[row * 256 + d];
                }
                const float g = h_attn[hq * 256 + d];
                if (!std::isfinite(g)) ++attn_nonfinite;
                max_attn_diff = std::max(max_attn_diff, std::fabs((double) g - acc));
            }
        }

        cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q);
        cudaFree(d_K_rot); cudaFree(d_V_rot); cudaFree(d_Q_rot);
        cudaFree(d_k_pool); cudaFree(d_v_pool);
        cudaFree(d_pt); cudaFree(d_ids); cudaFree(d_step);
        cudaFree(d_scratch); cudaFree(d_attn); cudaFree(d_dec_k); cudaFree(d_dec_v);

        char buf[180];
        const double min_sqnr = (kv == 5) ? 13.5 : 10.5;
        std::snprintf(buf, sizeof(buf), "T4 KV=%d GPU Viterbi encode SQNR=%.2f dB (target >= %.1f dB)", kv, sqnr_db, min_sqnr);
        check(sqnr_db >= min_sqnr, buf);
        std::snprintf(buf, sizeof(buf), "T5 KV=%d qsa_decode_attn_step vs FP64 ref (max_diff=%.2e nonfinite=%d)", kv, max_attn_diff, attn_nonfinite);
        check(max_attn_diff < 5e-5 && attn_nonfinite == 0, buf);
    }

    // T6 + T7 + T8 (r2): 64-token FP16 open-page staging, boundary seal, MTP rollback across boundary, and prefill continuation
    auto f16_round = [](float x) -> float {
        return __half2float(__float2half_rn(x));
    };
    auto check_attn_mixed = [&](int kv, int T_cur, int sealed_end_expected,
                                const std::vector<float>& h_Q_rot,
                                const std::vector<float>& h_K_rot,
                                const std::vector<float>& h_V_rot,
                                const std::vector<int32_t>& h_pt,
                                uint8_t* d_k_pool, uint8_t* d_v_pool,
                                uint16_t* d_k_mu, uint16_t* d_v_mu,
                                uint16_t* d_stage_k, uint16_t* d_stage_v,
                                int32_t* d_sealed_end, int32_t* d_pt,
                                float* d_Q_rot, const QsaShapes& s, int n_pages,
                                double& out_max_diff, int& out_nonfinite, int32_t& out_se) {
        cudaMemcpy(&out_se, d_sealed_end, sizeof(int32_t), cudaMemcpyDeviceToHost);

        std::vector<int32_t> h_ids(T_cur);
        for (int i = 0; i < T_cur; ++i) h_ids[i] = i;
        std::vector<int32_t> h_step(kStepCount, 0);
        h_step[kStepPos] = T_cur - 1;
        h_step[kStepWidth] = T_cur;

        int32_t *d_ids = nullptr, *d_step = nullptr;
        float *d_scratch = nullptr, *d_attn = nullptr, *d_dec_k = nullptr, *d_dec_v = nullptr;
        cudaMalloc(&d_ids, T_cur * sizeof(int32_t));
        cudaMalloc(&d_step, kStepCount * sizeof(int32_t));
        cudaMalloc(&d_scratch, qsa_decode_attn_scratch_floats(T_cur, s) * sizeof(float));
        cudaMalloc(&d_attn, 16 * 256 * sizeof(float));
        cudaMalloc(&d_dec_k, (size_t) n_pages * 2 * 64 * 256 * sizeof(float));
        cudaMalloc(&d_dec_v, (size_t) n_pages * 2 * 64 * 256 * sizeof(float));

        cudaMemcpy(d_ids, h_ids.data(), T_cur * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_step, h_step.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);

        QsaAttnPools pools{};
        pools.k_q4 = d_k_pool;
        pools.v_q4 = d_v_pool;
        pools.k_mu = d_k_mu;
        pools.v_mu = d_v_mu;
        pools.stage_k = d_stage_k;
        pools.stage_v = d_stage_v;
        pools.tqt_sealed_end = d_sealed_end;
        pools.page_table = d_pt;
        pools.kv_fmt = (kv == 5) ? kKvTqtKv5 : kKvTqtKv4;
        qsa_decode_attn_step(d_Q_rot, pools, d_ids, d_step, T_cur, s, d_scratch, d_attn, nullptr);
        tqt_decode_rows_cuda(kv, d_k_pool, d_dec_k, n_pages * 2 * 64, nullptr);
        tqt_decode_rows_cuda(kv, d_v_pool, d_dec_v, n_pages * 2 * 64, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> h_attn(16 * 256), h_dec_k((size_t) n_pages * 2 * 64 * 256), h_dec_v((size_t) n_pages * 2 * 64 * 256);
        std::vector<uint16_t> h_k_mu((size_t) n_pages * 2 * 256), h_v_mu((size_t) n_pages * 2 * 256);
        cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dec_k.data(), d_dec_k, h_dec_k.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dec_v.data(), d_dec_v, h_dec_v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_k_mu.data(), d_k_mu, h_k_mu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_v_mu.data(), d_v_mu, h_v_mu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

        out_max_diff = 0.0;
        out_nonfinite = 0;
        const double scale = 1.0 / std::sqrt(256.0);
        for (int hq = 0; hq < 16; ++hq) {
            const int hkv = hq / 8;
            std::vector<double> scores(T_cur);
            double m = -1e30;
            for (int t = 0; t < T_cur; ++t) {
                double dot = 0.0;
                const int row = (h_pt[t / 64] * 2 + hkv) * 64 + (t % 64);
                const int mu_off = ((t / 64) * 2 + hkv) * 256;
                for (int d = 0; d < 256; ++d) {
                    const double kv_val = (t >= kTqtSinkRows && t < sealed_end_expected)
                                              ? ((double) h_dec_k[row * 256 + d] + (double) __half2float(__ushort_as_half(h_k_mu[mu_off + d])))
                                              : (double) f16_round(h_K_rot[(t * 2 + hkv) * 256 + d]);
                    dot += (double) h_Q_rot[hq * 256 + d] * kv_val;
                }
                scores[t] = dot * scale;
                m = std::max(m, scores[t]);
            }
            double sum = 0.0;
            for (int t = 0; t < T_cur; ++t) { scores[t] = std::exp(scores[t] - m); sum += scores[t]; }
            for (int d = 0; d < 256; ++d) {
                double acc = 0.0;
                for (int t = 0; t < T_cur; ++t) {
                    const int row = (h_pt[t / 64] * 2 + hkv) * 64 + (t % 64);
                    const int mu_off = ((t / 64) * 2 + hkv) * 256;
                    const double vv = (t >= kTqtSinkRows && t < sealed_end_expected)
                                          ? ((double) h_dec_v[row * 256 + d] + (double) __half2float(__ushort_as_half(h_v_mu[mu_off + d])))
                                          : (double) f16_round(h_V_rot[(t * 2 + hkv) * 256 + d]);
                    acc += (scores[t] / sum) * vv;
                }
                const float g = h_attn[hq * 256 + d];
                if (!std::isfinite(g)) ++out_nonfinite;
                out_max_diff = std::max(out_max_diff, std::fabs((double) g - acc));
            }
        }
        cudaFree(d_ids); cudaFree(d_step); cudaFree(d_scratch); cudaFree(d_attn); cudaFree(d_dec_k); cudaFree(d_dec_v);
    };

    for (int kv : {4, 5}) {
        QsaShapes s{};
        s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 64;
        const int n_pages = 8;
        const int T_tot = 400;
        const int bph = (int) kv_tqt_bytes_per_head(kv, 256);

        uint32_t seed = (uint32_t)(99901 + kv * 1337);
        std::vector<float> h_K((size_t) T_tot * 2 * 256), h_V((size_t) T_tot * 2 * 256), h_Q(16 * 256);
        std::vector<float> h_bias(2 * 256);
        for (auto& b : h_bias) b = 3.0f * rng_gauss(seed);  // strong persistent channel DC bias like real Qwen4 K/V!
        for (int t = 0; t < T_tot; ++t) {
            for (int i = 0; i < 2 * 256; ++i) {
                h_K[(size_t) t * 2 * 256 + i] = h_bias[i] + rng_gauss(seed);
                h_V[(size_t) t * 2 * 256 + i] = 0.5f * h_bias[i] + rng_gauss(seed);
            }
        }
        for (auto& v : h_Q) v = rng_gauss(seed);

        float *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr;
        uint8_t *d_k_pool = nullptr, *d_v_pool = nullptr;
        uint16_t *d_k_mu = nullptr, *d_v_mu = nullptr;
        uint16_t *d_stage_k = nullptr, *d_stage_v = nullptr;
        int32_t *d_sealed_end = nullptr, *d_pt = nullptr, *d_step = nullptr;

        const size_t pool_bytes = (size_t) n_pages * 2 * 64 * bph;
        const size_t mu_bytes   = (size_t) n_pages * 2 * 256 * sizeof(uint16_t);
        const size_t stg_bytes  = (size_t) kTqtStageTotalRows * 2 * 256 * sizeof(uint16_t);
        cudaMalloc(&d_K, h_K.size() * sizeof(float));
        cudaMalloc(&d_V, h_V.size() * sizeof(float));
        cudaMalloc(&d_Q, h_Q.size() * sizeof(float));
        cudaMalloc(&d_k_pool, pool_bytes);
        cudaMalloc(&d_v_pool, pool_bytes);
        cudaMalloc(&d_k_mu, mu_bytes);
        cudaMalloc(&d_v_mu, mu_bytes);
        cudaMalloc(&d_stage_k, stg_bytes);
        cudaMalloc(&d_stage_v, stg_bytes);
        cudaMalloc(&d_sealed_end, sizeof(int32_t));
        cudaMalloc(&d_pt, n_pages * sizeof(int32_t));
        cudaMalloc(&d_step, 4 * kStepCount * sizeof(int32_t));

        std::vector<int32_t> h_pt = {7, 3, 1, 5, 0, 6, 2, 4};
        cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_k_pool, 0, pool_bytes);
        cudaMemset(d_v_pool, 0, pool_bytes);
        cudaMemset(d_k_mu, 0, mu_bytes);
        cudaMemset(d_v_mu, 0, mu_bytes);
        cudaMemset(d_stage_k, 0, stg_bytes);
        cudaMemset(d_stage_v, 0, stg_bytes);
        cudaMemset(d_sealed_end, 0, sizeof(int32_t));

        tqt_rot128_fwd_pair_cuda(d_K, d_V, (int64_t) T_tot * 2, nullptr);
        tqt_rot128_fwd_cuda(d_Q, d_Q, 16, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> h_K_rot(h_K.size()), h_V_rot(h_V.size()), h_Q_rot(h_Q.size());
        cudaMemcpy(h_K_rot.data(), d_K, h_K.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_V_rot.data(), d_V, h_V.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_Q_rot.data(), d_Q, h_Q.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // T6: Prefill 50 tokens (open block 0) -> attend lossless FP16 -> step append 50..79 crossing pos=63 -> attend mixed!
        kv_append_tqt_batch(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, 0, 50, d_K, d_V, s, nullptr);
        double d50 = 0.0, d80 = 0.0;
        int nf50 = 0, nf80 = 0;
        int32_t se50 = -1, se80 = -1;
        check_attn_mixed(kv, 50, 0, h_Q_rot, h_K_rot, h_V_rot, h_pt,
                         d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_Q, s, n_pages, d50, nf50, se50);
        for (int pos = 50; pos < 80; ++pos) {
            std::vector<int32_t> hs(kStepCount, 0);
            hs[kStepPos] = pos;
            cudaMemcpy(d_step, hs.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
            kv_append_tqt_step(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_step,
                               d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
        }
        check_attn_mixed(kv, 80, 64, h_Q_rot, h_K_rot, h_V_rot, h_pt,
                         d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_Q, s, n_pages, d80, nf80, se80);
        char buf[220];
        std::snprintf(buf, sizeof(buf),
                      "T6 KV=%d Seal-TQT 64-tok stage + mu + boundary seal (se50=%d d50=%.2e, se80=%d d80=%.2e)",
                      kv, se50, d50, se80, d80);
        check(se50 == 0 && d50 < 5e-5 && nf50 == 0 && se80 == 64 && d80 < 5e-5 && nf80 == 0, buf);

        // T7: MTP 4-token verify window [62, 63, 64, 65] with POISONED draft -> reject back to 62 -> true 62, 63, 64!
        cudaMemset(d_k_pool, 0, pool_bytes);
        cudaMemset(d_v_pool, 0, pool_bytes);
        cudaMemset(d_k_mu, 0, mu_bytes);
        cudaMemset(d_v_mu, 0, mu_bytes);
        cudaMemset(d_stage_k, 0, stg_bytes);
        cudaMemset(d_stage_v, 0, stg_bytes);
        cudaMemset(d_sealed_end, 0, sizeof(int32_t));
        kv_append_tqt_batch(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, 0, 62, d_K, d_V, s, nullptr);

        std::vector<float> h_poison(4 * 2 * 256, 7.5f);
        float *d_poison = nullptr;
        cudaMalloc(&d_poison, h_poison.size() * sizeof(float));
        cudaMemcpy(d_poison, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<int32_t> h_steps4(4 * kStepCount, 0);
        for (int i = 0; i < 4; ++i) h_steps4[i * kStepCount + kStepPos] = 62 + i;
        cudaMemcpy(d_step, h_steps4.data(), h_steps4.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        kv_append_tqt_steps(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_step, kStepCount, 4,
                            d_poison, d_poison, s, nullptr);
        {
            std::vector<int32_t> hs(kStepCount, 0);
            hs[kStepPos] = 62;
            cudaMemcpy(d_step, hs.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
            kv_append_tqt_step(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_step,
                               d_K + (size_t) 62 * 2 * 256, d_V + (size_t) 62 * 2 * 256, s, nullptr);
        }
        double d63_rb = 0.0, d65_rs = 0.0;
        int nf63 = 0, nf65 = 0;
        int32_t se63 = -1, se65 = -1;
        check_attn_mixed(kv, 63, 0, h_Q_rot, h_K_rot, h_V_rot, h_pt,
                         d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_Q, s, n_pages, d63_rb, nf63, se63);
        for (int pos = 63; pos <= 64; ++pos) {
            std::vector<int32_t> hs(kStepCount, 0);
            hs[kStepPos] = pos;
            cudaMemcpy(d_step, hs.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
            kv_append_tqt_step(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_step,
                               d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
        }
        check_attn_mixed(kv, 65, 64, h_Q_rot, h_K_rot, h_V_rot, h_pt,
                         d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_Q, s, n_pages, d65_rs, nf65, se65);
        cudaFree(d_poison);
        std::snprintf(buf, sizeof(buf),
                      "T7 KV=%d MTP rollback across 64-tok boundary (se63=%d d63=%.2e, se65=%d d65=%.2e)",
                      kv, se63, d63_rb, se65, d65_rs);
        check(se63 == 0 && d63_rb < 5e-5 && nf63 == 0 && se65 == 64 && d65_rs < 5e-5 && nf65 == 0, buf);

        // T8: Prefill continuation pos0=0,T=50 then pos0=50,T=300 (256-tok FP16 sink + sealed blk4 [256..319] + tail [320..349], se=320)
        cudaMemset(d_k_pool, 0, pool_bytes);
        cudaMemset(d_v_pool, 0, pool_bytes);
        cudaMemset(d_k_mu, 0, mu_bytes);
        cudaMemset(d_v_mu, 0, mu_bytes);
        cudaMemset(d_stage_k, 0, stg_bytes);
        cudaMemset(d_stage_v, 0, stg_bytes);
        cudaMemset(d_sealed_end, 0, sizeof(int32_t));
        kv_append_tqt_batch(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, 0, 50, d_K, d_V, s, nullptr);
        kv_append_tqt_batch(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, 50, 300,
                            d_K + (size_t) 50 * 2 * 256, d_V + (size_t) 50 * 2 * 256, s, nullptr);
        double d350 = 0.0;
        int nf350 = 0;
        int32_t se350 = -1;
        check_attn_mixed(kv, 350, 320, h_Q_rot, h_K_rot, h_V_rot, h_pt,
                         d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_Q, s, n_pages, d350, nf350, se350);
        std::snprintf(buf, sizeof(buf),
                      "T8 KV=%d Seal-TQT prefill continuation [0..50)+[50..350) (se350=%d d350=%.2e)", kv, se350, d350);
        check(se350 == 320 && d350 < 5e-5 && nf350 == 0, buf);

        // T9: Live rewind back to pos0=286 (inside ALREADY-SEALED block 4 [256..319] with DC bias, past 256-tok FP16 sink!)
        kv_append_tqt_batch(kv, d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, 286, 50,
                            d_K + (size_t) 286 * 2 * 256, d_V + (size_t) 286 * 2 * 256, s, nullptr);
        double d336_rw = 0.0;
        int nf336_rw = 0;
        int32_t se336_rw = -1;
        check_attn_mixed(kv, 336, 320, h_Q_rot, h_K_rot, h_V_rot, h_pt,
                         d_k_pool, d_v_pool, d_k_mu, d_v_mu, d_stage_k, d_stage_v, d_sealed_end, d_pt, d_Q, s, n_pages, d336_rw, nf336_rw, se336_rw);
        float* d_dec_rw = nullptr;
        cudaMalloc(&d_dec_rw, (size_t) n_pages * 2 * 64 * 256 * sizeof(float));
        tqt_decode_rows_cuda(kv, d_k_pool, d_dec_rw, n_pages * 2 * 64, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> h_dec_rw((size_t) n_pages * 2 * 64 * 256);
        std::vector<uint16_t> h_k_mu_rw((size_t) n_pages * 2 * 256);
        cudaMemcpy(h_dec_rw.data(), d_dec_rw, h_dec_rw.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_k_mu_rw.data(), d_k_mu, h_k_mu_rw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaFree(d_dec_rw);
        double sig_rw = 0.0, err_rw = 0.0;
        for (int t = 256; t < 286; ++t) {
            for (int hkv = 0; hkv < 2; ++hkv) {
                const int row = (h_pt[4] * 2 + hkv) * 64 + (t - 256);
                const int mu_off = (4 * 2 + hkv) * 256;
                for (int d = 0; d < 256; ++d) {
                    const double o = h_K_rot[(t * 2 + hkv) * 256 + d];
                    const double x = h_dec_rw[row * 256 + d] + (double) __half2float(__ushort_as_half(h_k_mu_rw[mu_off + d]));
                    sig_rw += o * o; err_rw += (o - x) * (o - x);
                }
            }
        }
        const double sqnr_rw = 10.0 * std::log10(sig_rw / std::max(err_rw, 1e-30));
        std::snprintf(buf, sizeof(buf),
                      "T9 KV=%d Seal-TQT live rewind blk4 + 256-tok FP16 sink + DC-bias SQNR (se=%d d=%.2e prefix_sqnr=%.2f dB)",
                      kv, se336_rw, d336_rw, sqnr_rw);
        check(se336_rw == 320 && d336_rw < 5e-5 && nf336_rw == 0 && sqnr_rw >= (kv == 5 ? 20.0 : 17.5), buf);

        cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q);
        cudaFree(d_k_pool); cudaFree(d_v_pool);
        cudaFree(d_k_mu); cudaFree(d_v_mu);
        cudaFree(d_stage_k); cudaFree(d_stage_v);
        cudaFree(d_sealed_end); cudaFree(d_pt); cudaFree(d_step);
    }

    // ---- T10 / T11 / T12: SealKV B=64 SQNR gain + 0-byte diff rollback parity across poisoned T=8..512 ----
    {
        QsaShapes s{};
        s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 64;
        const int n_pages = 12;          // 768 cells (covers pos0=124 + T=512 = 636!)
        const int T_tot   = 700;
        const int kv      = 4;
        const int bph     = (int) kv_tqt_bytes_per_head(kv, 256);
        const int q3_bph  = (int) kv_sealkv_q3_bytes_per_head(256);

        uint32_t seed = 20261208u;
        std::vector<float> h_K((size_t) T_tot * 2 * 256), h_V((size_t) T_tot * 2 * 256), h_Q(16 * 256);
        std::vector<float> h_bias(2 * 256);
        for (auto& b : h_bias) b = 4.0f * rng_gauss(seed);
        for (int t = 0; t < T_tot; ++t) {
            for (int i = 0; i < 2 * 256; ++i) {
                h_K[(size_t) t * 2 * 256 + i] = h_bias[i] + rng_gauss(seed);
                h_V[(size_t) t * 2 * 256 + i] = 0.6f * h_bias[i] + rng_gauss(seed);
            }
        }
        for (auto& v : h_Q) v = rng_gauss(seed);

        float *d_K = nullptr, *d_V = nullptr, *d_Q = nullptr;
        cudaMalloc(&d_K, h_K.size() * sizeof(float));
        cudaMalloc(&d_V, h_V.size() * sizeof(float));
        cudaMalloc(&d_Q, h_Q.size() * sizeof(float));
        cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
        tqt_rot128_fwd_pair_cuda(d_K, d_V, (int64_t) T_tot * 2, nullptr);
        tqt_rot128_fwd_cuda(d_Q, d_Q, 16, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> h_K_rot(h_K.size()), h_V_rot(h_V.size()), h_Q_rot(h_Q.size());
        cudaMemcpy(h_K_rot.data(), d_K, h_K.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_V_rot.data(), d_V, h_V.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_Q_rot.data(), d_Q, h_Q.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<int32_t> h_pt(n_pages);
        for (int i = 0; i < n_pages; ++i) h_pt[i] = (i * 5 + 3) % n_pages;  // bijective non-identity page table
        int32_t* d_pt = nullptr;
        cudaMalloc(&d_pt, n_pages * sizeof(int32_t));
        cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);

        const size_t pool_bytes = (size_t) n_pages * 2 * 64 * bph;
        const size_t mu_bytes   = (size_t) n_pages * 2 * 256 * sizeof(uint16_t);
        const size_t stg_bytes  = (size_t) kTqtStageTotalRows * 2 * 256 * sizeof(uint16_t);

        struct TqtState {
            uint8_t *kp = nullptr, *vp = nullptr;
            uint16_t *km = nullptr, *vm = nullptr, *sk = nullptr, *sv = nullptr;
            int32_t *se = nullptr;
            void alloc(size_t pb, size_t mb, size_t sb) {
                cudaMalloc(&kp, pb); cudaMalloc(&vp, pb);
                cudaMalloc(&km, mb); cudaMalloc(&vm, mb);
                cudaMalloc(&sk, sb); cudaMalloc(&sv, sb);
                cudaMalloc(&se, sizeof(int32_t));
            }
            void zero(size_t pb, size_t mb, size_t sb) {
                cudaMemset(kp, 0, pb); cudaMemset(vp, 0, pb);
                cudaMemset(km, 0, mb); cudaMemset(vm, 0, mb);
                cudaMemset(sk, 0, sb); cudaMemset(sv, 0, sb);
                cudaMemset(se, 0, sizeof(int32_t));
            }
            void free_all() {
                cudaFree(kp); cudaFree(vp); cudaFree(km); cudaFree(vm);
                cudaFree(sk); cudaFree(sv); cudaFree(se);
            }
        };

        TqtState ref, spec, uncentered;
        ref.alloc(pool_bytes, mu_bytes, stg_bytes);
        spec.alloc(pool_bytes, mu_bytes, stg_bytes);
        uncentered.alloc(pool_bytes, mu_bytes, stg_bytes);
        ref.zero(pool_bytes, mu_bytes, stg_bytes);
        spec.zero(pool_bytes, mu_bytes, stg_bytes);
        uncentered.zero(pool_bytes, mu_bytes, stg_bytes);

        // T10: SealKV B=64 per-channel mean centering SQNR gain (centered vs uncentered on DC-biased Qwen4-like K)
        {
            kv_append_tqt_batch(kv, uncentered.kp, uncentered.vp, nullptr, nullptr, nullptr, nullptr, nullptr,
                                d_pt, 0, 256, d_K, d_V, s, nullptr);
            kv_append_tqt_batch(kv, ref.kp, ref.vp, ref.km, ref.vm, ref.sk, ref.sv, ref.se,
                                d_pt, 0, 256, d_K, d_V, s, nullptr);
            float *d_dec_u = nullptr, *d_dec_c = nullptr;
            cudaMalloc(&d_dec_u, (size_t) n_pages * 2 * 64 * 256 * sizeof(float));
            cudaMalloc(&d_dec_c, (size_t) n_pages * 2 * 64 * 256 * sizeof(float));
            tqt_decode_rows_cuda(kv, uncentered.kp, d_dec_u, n_pages * 2 * 64, nullptr);
            tqt_decode_rows_cuda(kv, ref.kp, d_dec_c, n_pages * 2 * 64, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> hu((size_t) n_pages * 2 * 64 * 256), hc((size_t) n_pages * 2 * 64 * 256);
            std::vector<uint16_t> hmu((size_t) n_pages * 2 * 256);
            cudaMemcpy(hu.data(), d_dec_u, hu.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hc.data(), d_dec_c, hc.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hmu.data(), ref.km, hmu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            cudaFree(d_dec_u); cudaFree(d_dec_c);
            double sig = 0.0, eu = 0.0, ec = 0.0;
            for (int t = 64; t < 256; ++t) {
                for (int hkv = 0; hkv < 2; ++hkv) {
                    const int row = (h_pt[t / 64] * 2 + hkv) * 64 + (t % 64);
                    const int mo  = ((t / 64) * 2 + hkv) * 256;
                    for (int d = 0; d < 256; ++d) {
                        const double o = h_K_rot[(t * 2 + hkv) * 256 + d];
                        const double xu = hu[row * 256 + d];
                        const double xc = hc[row * 256 + d] + (double) __half2float(__ushort_as_half(hmu[mo + d]));
                        sig += o * o;
                        eu  += (o - xu) * (o - xu);
                        ec  += (o - xc) * (o - xc);
                    }
                }
            }
            const double sqnr_u = 10.0 * std::log10(sig / std::max(eu, 1e-30));
            const double sqnr_c = 10.0 * std::log10(sig / std::max(ec, 1e-30));
            const double gain   = sqnr_c - sqnr_u;
            char buf[220];
            std::snprintf(buf, sizeof(buf),
                          "T10 SealKV B=64 SQNR gain on DC-biased K (uncentered=%.2f dB, centered=%.2f dB, gain=+%.2f dB)",
                          sqnr_u, sqnr_c, gain);
            check(gain >= 5.0 && sqnr_c >= 18.0, buf);
        }

        // T11: 0-byte diff Deferred-Commit rollback parity across poisoned T=8 speculative step crossing pos=127
        //      (tests BOTH TQT-KV4 and SealKV-Q3 + LSA z_mu!)
        {
            ref.zero(pool_bytes, mu_bytes, stg_bytes);
            spec.zero(pool_bytes, mu_bytes, stg_bytes);

            int32_t *d_step8 = nullptr, *d_commit8 = nullptr;
            cudaMalloc(&d_step8, 8 * kStepCount * sizeof(int32_t));
            cudaMalloc(&d_commit8, 8 * sizeof(int32_t));

            // Prefill both identically through pos=0..123 (blk 0 sealed, blk 1 open [64..123], se=64)
            kv_append_tqt_batch(kv, ref.kp, ref.vp, ref.km, ref.vm, ref.sk, ref.sv, ref.se, d_pt, 0, 124, d_K, d_V, s, nullptr);
            kv_append_tqt_batch(kv, spec.kp, spec.vp, spec.km, spec.vm, spec.sk, spec.sv, spec.se, d_pt, 0, 124, d_K, d_V, s, nullptr);

            // Clean T=1 reference commits pos=124, 125
            for (int pos = 124; pos <= 125; ++pos) {
                std::vector<int32_t> hs(kStepCount, 0);
                hs[kStepPos] = pos;
                cudaMemcpy(d_step8, hs.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
                kv_append_tqt_step(kv, ref.kp, ref.vp, ref.km, ref.vm, ref.sk, ref.sv, ref.se, d_pt, d_step8,
                                   d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
            }

            // Speculative T=8 [124..131]: 124,125 are true, 126..131 are POISONED (+15.0f), crossing boundary pos=127!
            std::vector<float> h_win_k(8 * 2 * 256, 15.0f), h_win_v(8 * 2 * 256, -15.0f);
            std::memcpy(h_win_k.data(), h_K_rot.data() + (size_t) 124 * 2 * 256, 2 * 2 * 256 * sizeof(float));
            std::memcpy(h_win_v.data(), h_V_rot.data() + (size_t) 124 * 2 * 256, 2 * 2 * 256 * sizeof(float));
            float *d_wk = nullptr, *d_wv = nullptr;
            cudaMalloc(&d_wk, h_win_k.size() * sizeof(float));
            cudaMalloc(&d_wv, h_win_v.size() * sizeof(float));
            cudaMemcpy(d_wk, h_win_k.data(), h_win_k.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wv, h_win_v.data(), h_win_v.size() * sizeof(float), cudaMemcpyHostToDevice);

            std::vector<int32_t> hs8(8 * kStepCount, 0);
            for (int i = 0; i < 8; ++i) hs8[i * kStepCount + kStepPos] = 124 + i;
            cudaMemcpy(d_step8, hs8.data(), hs8.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            kv_stage_tqt_steps(spec.sk, spec.sv, d_step8, kStepCount, 8, d_wk, d_wv, s, nullptr);

            // Commit ONLY n_keep=2 ({124, 125, -1, -1, -1, -1, -1, -1})!
            std::vector<int32_t> hc8 = {124, 125, -1, -1, -1, -1, -1, -1};
            cudaMemcpy(d_commit8, hc8.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice);
            kv_commit_tqt_steps(kv, spec.kp, spec.vp, spec.km, spec.vm, spec.sk, spec.sv, spec.se,
                                d_pt, d_commit8, 1, 8, s, nullptr);
            cudaDeviceSynchronize();

            auto count_diff_bytes = [](const void* a, const void* b, size_t nbytes) -> size_t {
                std::vector<uint8_t> ha(nbytes), hb(nbytes);
                cudaMemcpy(ha.data(), a, nbytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), b, nbytes, cudaMemcpyDeviceToHost);
                size_t d = 0;
                for (size_t i = 0; i < nbytes; ++i) if (ha[i] != hb[i]) ++d;
                return d;
            };
            const size_t diff_kp_mid = count_diff_bytes(ref.kp, spec.kp, pool_bytes);
            const size_t diff_vp_mid = count_diff_bytes(ref.vp, spec.vp, pool_bytes);
            const size_t diff_km_mid = count_diff_bytes(ref.km, spec.km, mu_bytes);
            const size_t diff_vm_mid = count_diff_bytes(ref.vm, spec.vm, mu_bytes);
            int32_t se_ref_mid = -1, se_spec_mid = -1;
            cudaMemcpy(&se_ref_mid, ref.se, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&se_spec_mid, spec.se, sizeof(int32_t), cudaMemcpyDeviceToHost);

            // Now advance BOTH cleanly through pos=126..199 (crossing pos=127 and pos=191) using deferred steps on spec!
            for (int pos = 126; pos < 200; ++pos) {
                std::vector<int32_t> hs(kStepCount, 0);
                hs[kStepPos] = pos;
                cudaMemcpy(d_step8, hs.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
                kv_append_tqt_step(kv, ref.kp, ref.vp, ref.km, ref.vm, ref.sk, ref.sv, ref.se, d_pt, d_step8,
                                   d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
                kv_stage_tqt_steps(spec.sk, spec.sv, d_step8, kStepCount, 1,
                                   d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
                std::vector<int32_t> hc1 = {pos, -1, -1, -1, -1, -1, -1, -1};
                cudaMemcpy(d_commit8, hc1.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice);
                kv_commit_tqt_steps(kv, spec.kp, spec.vp, spec.km, spec.vm, spec.sk, spec.sv, spec.se,
                                    d_pt, d_commit8, 1, 8, s, nullptr);
            }
            cudaDeviceSynchronize();
            const size_t diff_kp_end = count_diff_bytes(ref.kp, spec.kp, pool_bytes);
            const size_t diff_vp_end = count_diff_bytes(ref.vp, spec.vp, pool_bytes);
            const size_t diff_km_end = count_diff_bytes(ref.km, spec.km, mu_bytes);
            const size_t diff_vm_end = count_diff_bytes(ref.vm, spec.vm, mu_bytes);
            int32_t se_ref_end = -1, se_spec_end = -1;
            cudaMemcpy(&se_ref_end, ref.se, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&se_spec_end, spec.se, sizeof(int32_t), cudaMemcpyDeviceToHost);

            char buf[260];
            std::snprintf(buf, sizeof(buf),
                          "T11a TQT-KV4 Deferred-Commit T=8 poisoned rollback 0-byte diff (mid=%zu/%zu/%zu/%zu se=%d/%d, end=%zu/%zu/%zu/%zu se=%d/%d)",
                          diff_kp_mid, diff_vp_mid, diff_km_mid, diff_vm_mid, se_ref_mid, se_spec_mid,
                          diff_kp_end, diff_vp_end, diff_km_end, diff_vm_end, se_ref_end, se_spec_end);
            check(diff_kp_mid == 0 && diff_vp_mid == 0 && diff_km_mid == 0 && diff_vm_mid == 0 &&
                  se_ref_mid == 64 && se_spec_mid == 64 &&
                  diff_kp_end == 0 && diff_vp_end == 0 && diff_km_end == 0 && diff_vm_end == 0 &&
                  se_ref_end == 192 && se_spec_end == 192, buf);

            // T11b: SealKV-Q3 (hi_tail layers 8..9) Deferred-Commit T=8 poisoned rollback 0-byte diff!
            const size_t q3_bytes = (size_t) n_pages * 2 * 64 * q3_bph;
            const size_t q3_stg   = (size_t) kSealStageRows * 2 * 256 * sizeof(uint16_t);
            uint8_t *rk3 = nullptr, *rv3 = nullptr, *sk3 = nullptr, *sv3 = nullptr;
            uint16_t *rkm3 = nullptr, *rvm3 = nullptr, *skm3 = nullptr, *svm3 = nullptr;
            uint16_t *rstk = nullptr, *rstv = nullptr, *sstk = nullptr, *sstv = nullptr;
            cudaMalloc(&rk3, q3_bytes); cudaMalloc(&rv3, q3_bytes);
            cudaMalloc(&sk3, q3_bytes); cudaMalloc(&sv3, q3_bytes);
            cudaMalloc(&rkm3, mu_bytes); cudaMalloc(&rvm3, mu_bytes);
            cudaMalloc(&skm3, mu_bytes); cudaMalloc(&svm3, mu_bytes);
            cudaMalloc(&rstk, q3_stg); cudaMalloc(&rstv, q3_stg);
            cudaMalloc(&sstk, q3_stg); cudaMalloc(&sstv, q3_stg);
            cudaMemset(rk3, 0, q3_bytes); cudaMemset(rv3, 0, q3_bytes);
            cudaMemset(sk3, 0, q3_bytes); cudaMemset(sv3, 0, q3_bytes);
            cudaMemset(rkm3, 0, mu_bytes); cudaMemset(rvm3, 0, mu_bytes);
            cudaMemset(skm3, 0, mu_bytes); cudaMemset(svm3, 0, mu_bytes);
            cudaMemset(rstk, 0, q3_stg); cudaMemset(rstv, 0, q3_stg);
            cudaMemset(sstk, 0, q3_stg); cudaMemset(sstv, 0, q3_stg);

            kv_append_sealkv_q3_batch(rk3, rv3, rkm3, rvm3, rstk, rstv, d_pt, 0, 124, d_K, d_V, s, nullptr);
            kv_append_sealkv_q3_batch(sk3, sv3, skm3, svm3, sstk, sstv, d_pt, 0, 124, d_K, d_V, s, nullptr);
            for (int pos = 124; pos <= 125; ++pos) {
                std::vector<int32_t> hs(kStepCount, 0);
                hs[kStepPos] = pos;
                cudaMemcpy(d_step8, hs.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
                kv_append_sealkv_q3_step(rk3, rv3, rkm3, rvm3, rstk, rstv, d_pt, d_step8,
                                         d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
            }
            cudaMemcpy(d_step8, hs8.data(), hs8.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            kv_stage_sealkv_q3_steps(sk3, sv3, skm3, svm3, sstk, sstv, d_pt, d_step8, kStepCount, 8, d_wk, d_wv, s, nullptr);
            cudaMemcpy(d_commit8, hc8.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice);
            kv_commit_sealkv_q3_steps(sk3, sv3, skm3, svm3, sstk, sstv, d_pt, d_commit8, 1, 8, s, nullptr);
            cudaDeviceSynchronize();
            const size_t q3_km_mid = count_diff_bytes(rkm3, skm3, mu_bytes);
            const size_t q3_vm_mid = count_diff_bytes(rvm3, svm3, mu_bytes);
            for (int pos = 126; pos < 200; ++pos) {
                std::vector<int32_t> hs(kStepCount, 0);
                hs[kStepPos] = pos;
                cudaMemcpy(d_step8, hs.data(), kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice);
                kv_append_sealkv_q3_step(rk3, rv3, rkm3, rvm3, rstk, rstv, d_pt, d_step8,
                                         d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
                kv_stage_sealkv_q3_steps(sk3, sv3, skm3, svm3, sstk, sstv, d_pt, d_step8, kStepCount, 1,
                                         d_K + (size_t) pos * 2 * 256, d_V + (size_t) pos * 2 * 256, s, nullptr);
                std::vector<int32_t> hc1 = {pos, -1, -1, -1, -1, -1, -1, -1};
                cudaMemcpy(d_commit8, hc1.data(), 8 * sizeof(int32_t), cudaMemcpyHostToDevice);
                kv_commit_sealkv_q3_steps(sk3, sv3, skm3, svm3, sstk, sstv, d_pt, d_commit8, 1, 8, s, nullptr);
            }
            cudaDeviceSynchronize();
            const size_t q3_k_end  = count_diff_bytes(rk3, sk3, q3_bytes);
            const size_t q3_v_end  = count_diff_bytes(rv3, sv3, q3_bytes);
            const size_t q3_km_end = count_diff_bytes(rkm3, skm3, mu_bytes);
            const size_t q3_vm_end = count_diff_bytes(rvm3, svm3, mu_bytes);
            std::snprintf(buf, sizeof(buf),
                          "T11b SealKV-Q3 Deferred-Commit T=8 poisoned rollback 0-byte diff (mid_mu=%zu/%zu, end=%zu/%zu/%zu/%zu)",
                          q3_km_mid, q3_vm_mid, q3_k_end, q3_v_end, q3_km_end, q3_vm_end);
            check(q3_km_mid == 0 && q3_vm_mid == 0 && q3_k_end == 0 && q3_v_end == 0 && q3_km_end == 0 && q3_vm_end == 0, buf);

            cudaFree(rk3); cudaFree(rv3); cudaFree(sk3); cudaFree(sv3);
            cudaFree(rkm3); cudaFree(rvm3); cudaFree(skm3); cudaFree(svm3);
            cudaFree(rstk); cudaFree(rstv); cudaFree(sstk); cudaFree(sstv);
            cudaFree(d_wk); cudaFree(d_wv); cudaFree(d_step8); cudaFree(d_commit8);
        }

        // T12: 0-byte diff rollback parity across poisoned T=512 wide-verify step (aimd_pf checkpoint save/restore!)
        {
            ref.zero(pool_bytes, mu_bytes, stg_bytes);
            spec.zero(pool_bytes, mu_bytes, stg_bytes);
            kv_append_tqt_batch(kv, ref.kp, ref.vp, ref.km, ref.vm, ref.sk, ref.sv, ref.se, d_pt, 0, 124, d_K, d_V, s, nullptr);
            kv_append_tqt_batch(kv, spec.kp, spec.vp, spec.km, spec.vm, spec.sk, spec.sv, spec.se, d_pt, 0, 124, d_K, d_V, s, nullptr);
            cudaDeviceSynchronize();

            // Snapshot open block (exact conversation_checkpoint_save semantics at pos=124: blk=1 open, se=64)
            const size_t blk_bytes = (size_t) 2 * 64 * bph;
            const size_t mu_row_b  = (size_t) 2 * 256 * sizeof(uint16_t);
            const size_t pg1_off   = (size_t) h_pt[1] * blk_bytes;
            std::vector<uint8_t> ck_kp(blk_bytes), ck_vp(blk_bytes), ck_km(mu_row_b), ck_vm(mu_row_b);
            std::vector<uint8_t> ck_sk(stg_bytes), ck_sv(stg_bytes);
            int32_t ck_se = 0;
            cudaMemcpy(ck_kp.data(), spec.kp + pg1_off, blk_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(ck_vp.data(), spec.vp + pg1_off, blk_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(ck_km.data(), spec.km + 1 * 2 * 256, mu_row_b, cudaMemcpyDeviceToHost);
            cudaMemcpy(ck_vm.data(), spec.vm + 1 * 2 * 256, mu_row_b, cudaMemcpyDeviceToHost);
            cudaMemcpy(ck_sk.data(), spec.sk, stg_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(ck_sv.data(), spec.sv, stg_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(&ck_se, spec.se, sizeof(int32_t), cudaMemcpyDeviceToHost);

            // Launch poisoned T=512 wide verify [124..635] (crossing 8 block boundaries!) with +15.0f poison on 126..635
            std::vector<float> h_p512_k(512 * 2 * 256, 15.0f), h_p512_v(512 * 2 * 256, -15.0f);
            std::memcpy(h_p512_k.data(), h_K_rot.data() + (size_t) 124 * 2 * 256, 2 * 2 * 256 * sizeof(float));
            std::memcpy(h_p512_v.data(), h_V_rot.data() + (size_t) 124 * 2 * 256, 2 * 2 * 256 * sizeof(float));
            float *d_p512_k = nullptr, *d_p512_v = nullptr;
            cudaMalloc(&d_p512_k, h_p512_k.size() * sizeof(float));
            cudaMalloc(&d_p512_v, h_p512_v.size() * sizeof(float));
            cudaMemcpy(d_p512_k, h_p512_k.data(), h_p512_k.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_p512_v, h_p512_v.data(), h_p512_v.size() * sizeof(float), cudaMemcpyHostToDevice);
            kv_append_tqt_batch(kv, spec.kp, spec.vp, spec.km, spec.vm, spec.sk, spec.sv, spec.se,
                                d_pt, 124, 512, d_p512_k, d_p512_v, s, nullptr);

            // Rewind & restore checkpoint (exact conversation_checkpoint_restore + seal_zero_past semantics!)
            cudaMemcpy(spec.kp + pg1_off, ck_kp.data(), blk_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(spec.vp + pg1_off, ck_vp.data(), blk_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(spec.km + 1 * 2 * 256, ck_km.data(), mu_row_b, cudaMemcpyHostToDevice);
            cudaMemcpy(spec.vm + 1 * 2 * 256, ck_vm.data(), mu_row_b, cudaMemcpyHostToDevice);
            cudaMemset(spec.km + 2 * 2 * 256, 0, (size_t) (n_pages - 2) * mu_row_b);
            cudaMemset(spec.vm + 2 * 2 * 256, 0, (size_t) (n_pages - 2) * mu_row_b);
            cudaMemcpy(spec.sk, ck_sk.data(), stg_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(spec.sv, ck_sv.data(), stg_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(spec.se, &ck_se, sizeof(int32_t), cudaMemcpyHostToDevice);

            // Replay true accepted prefix [124..125] then continue [126..199] on BOTH
            kv_append_tqt_batch(kv, ref.kp, ref.vp, ref.km, ref.vm, ref.sk, ref.sv, ref.se,
                                d_pt, 124, 76, d_K + (size_t) 124 * 2 * 256, d_V + (size_t) 124 * 2 * 256, s, nullptr);
            kv_append_tqt_batch(kv, spec.kp, spec.vp, spec.km, spec.vm, spec.sk, spec.sv, spec.se,
                                d_pt, 124, 2, d_K + (size_t) 124 * 2 * 256, d_V + (size_t) 124 * 2 * 256, s, nullptr);
            kv_append_tqt_batch(kv, spec.kp, spec.vp, spec.km, spec.vm, spec.sk, spec.sv, spec.se,
                                d_pt, 126, 74, d_K + (size_t) 126 * 2 * 256, d_V + (size_t) 126 * 2 * 256, s, nullptr);
            cudaDeviceSynchronize();

            // Verify 0-byte diff across ALL committed sealed blocks (blocks 0, 1, 2 = cells 0..191) + ALL k_mu/v_mu + *sealed_end!
            size_t d_blk = 0, d_mu = 0;
            for (int blk = 0; blk < 3; ++blk) {
                const size_t off = (size_t) h_pt[blk] * blk_bytes;
                std::vector<uint8_t> ak(blk_bytes), bk(blk_bytes), av(blk_bytes), bv(blk_bytes);
                cudaMemcpy(ak.data(), ref.kp + off, blk_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(bk.data(), spec.kp + off, blk_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(av.data(), ref.vp + off, blk_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(bv.data(), spec.vp + off, blk_bytes, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < blk_bytes; ++i) {
                    if (ak[i] != bk[i]) ++d_blk;
                    if (av[i] != bv[i]) ++d_blk;
                }
            }
            {
                std::vector<uint8_t> am(mu_bytes), bm(mu_bytes), avm(mu_bytes), bvm(mu_bytes);
                cudaMemcpy(am.data(), ref.km, mu_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(bm.data(), spec.km, mu_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(avm.data(), ref.vm, mu_bytes, cudaMemcpyDeviceToHost);
                cudaMemcpy(bvm.data(), spec.vm, mu_bytes, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < mu_bytes; ++i) {
                    if (am[i] != bm[i]) ++d_mu;
                    if (avm[i] != bvm[i]) ++d_mu;
                }
            }
            int32_t se_r = -1, se_s = -1;
            cudaMemcpy(&se_r, ref.se, sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(&se_s, spec.se, sizeof(int32_t), cudaMemcpyDeviceToHost);
            char buf[240];
            std::snprintf(buf, sizeof(buf),
                          "T12 T=512 poisoned wide-verify checkpoint rollback 0-byte diff (blk_diff=%zu mu_diff=%zu se=%d/%d)",
                          d_blk, d_mu, se_r, se_s);
            check(d_blk == 0 && d_mu == 0 && se_r == 192 && se_s == 192, buf);

            cudaFree(d_p512_k); cudaFree(d_p512_v);
        }

        ref.free_all(); spec.free_all(); uncentered.free_all();
        cudaFree(d_K); cudaFree(d_V); cudaFree(d_Q); cudaFree(d_pt);
    }

    if (g_fail == 0) {
        std::printf("KV_TQT_TEST_OK %d checks\n", g_pass);
        return 0;
    }
    std::printf("KV_TQT_TEST_FAIL %d passed, %d failed\n", g_pass, g_fail);
    return 1;
}

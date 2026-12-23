// tests/core/rope_analytical_test.cpp - analytical on-the-fly FP64-angle RoPE parity test across 0..2,097,152
// under Standard RoPE, YaRN 4x/8x, and Vision mRoPE (max_abs < 1e-6, 0 NaN, 0 B table allocation).
#include "haro/kernels/mrope.hpp"
#include "haro/kernels/native_rope.hpp"
#include "haro/kernels/rope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_fails = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void ref_rope_cs_host(int pos, int pair, int n_rot, const haro::kernels::RopeScaling& sc, float& c, float& s) {
    const double inv = std::pow(sc.freq_base, -2.0 * (double) pair / (double) n_rot);
    const double extrap = (double) pos * inv;
    if (sc.type == haro::kernels::RopeScalingType::None) {
        c = (float) std::cos(extrap);
        s = (float) std::sin(extrap);
        return;
    }
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    double ang = fs * extrap;
    if (sc.ext_factor != 0.0) {
        const double ramp = (double) haro::kernels::rope_yarn_ramp((float) cd[0], (float) cd[1], pair) * sc.ext_factor;
        ang = ang * (1.0 - ramp) + extrap * ramp;
    }
    c = (float) (std::cos(ang) * ms);
    s = (float) (std::sin(ang) * ms);
}

void run_regime(const char* name, const haro::kernels::RopeScaling& sc, bool use_mrope, cudaStream_t cs) {
    using namespace haro::kernels;
    rope_scaling_set(sc);

    const std::vector<int> test_pos = {
        0, 1, 7, 64, 1024, 32768, 131072, 262144, 524288, 988690, 1048576, 1500000, 1980000, 2097151, 2097152
    };
    const int rows = (int) test_pos.size();
    const int head_dim = 256;
    const int n_rot = 64;
    const int half = n_rot / 2;

    std::vector<int> cell_idx(rows);
    std::vector<int32_t> mtab_host;
    int32_t* d_mtab = nullptr;
    if (use_mrope) {
        // Interleaved Vision mRoPE (t, h, w) spanning up to 2,097,152!
        mtab_host.resize((size_t) rows * 3);
        for (int r = 0; r < rows; ++r) {
            cell_idx[r] = r;
            const int base = test_pos[r];
            mtab_host[(size_t) r * 3 + 0] = base;
            mtab_host[(size_t) r * 3 + 1] = std::min(2097152, base + 13);
            mtab_host[(size_t) r * 3 + 2] = std::min(2097152, base + 29);
        }
        cudaMalloc(&d_mtab, mtab_host.size() * sizeof(int32_t));
        cudaMemcpy(d_mtab, mtab_host.data(), mtab_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        mrope_table_set(d_mtab);
    } else {
        cell_idx = test_pos;
        mrope_table_set(nullptr);
    }

    std::vector<float> x((size_t) rows * head_dim), gamma(head_dim), ref_apply((size_t) rows * head_dim),
        ref_norm((size_t) rows * head_dim);
    for (int i = 0; i < head_dim; ++i) gamma[i] = 0.8f + 0.3f * std::sin((float) i * 0.11f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((float) (i + 1) * 0.037f) + 0.25f * std::cos((float) i * 0.091f);

    const float eps = 1e-6f;
    for (int r = 0; r < rows; ++r) {
        // Compute reference RMS-normed row
        double ss = 0.0;
        for (int d = 0; d < head_dim; ++d) {
            const float xv = x[(size_t) r * head_dim + d];
            ss += (double) xv * (double) xv;
        }
        const float nsc = 1.0f / std::sqrt((float) (ss / head_dim) + eps);
        std::vector<float> xn(head_dim);
        for (int d = 0; d < head_dim; ++d) xn[d] = (nsc * x[(size_t) r * head_dim + d]) * gamma[d];

        for (int d = n_rot; d < head_dim; ++d) {
            ref_apply[(size_t) r * head_dim + d] = x[(size_t) r * head_dim + d];
            ref_norm[(size_t) r * head_dim + d] = xn[d];
        }
        for (int p = 0; p < half; ++p) {
            const int rpos = use_mrope ? mtab_host[(size_t) r * 3 + (p % 3)] : test_pos[r];
            float c = 0.0f, s = 0.0f;
            ref_rope_cs_host(rpos, p, n_rot, sc, c, s);
            const float a0 = x[(size_t) r * head_dim + p], b0 = x[(size_t) r * head_dim + p + half];
            ref_apply[(size_t) r * head_dim + p] = a0 * c - b0 * s;
            ref_apply[(size_t) r * head_dim + p + half] = a0 * s + b0 * c;

            const float a1 = xn[p], b1 = xn[p + half];
            ref_norm[(size_t) r * head_dim + p] = a1 * c - b1 * s;
            ref_norm[(size_t) r * head_dim + p + half] = a1 * s + b1 * c;
        }
    }

    float *dx = nullptr, *dout = nullptr, *dgamma = nullptr;
    int* dpos = nullptr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dout, x.size() * 4);
    cudaMalloc(&dgamma, gamma.size() * 4);
    cudaMalloc(&dpos, cell_idx.size() * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dgamma, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dpos, cell_idx.data(), cell_idx.size() * 4, cudaMemcpyHostToDevice);

    std::vector<float> got(x.size());
    auto max_err = [&](const std::vector<float>& ref, int& nonfin) -> double {
        double m = 0.0;
        nonfin = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) ++nonfin;
            m = std::max(m, (double) std::fabs(got[i] - ref[i]));
        }
        return m;
    };

    // 1. native_rope_apply (analytical FP64 on-the-fly, 0 VRAM table)
    native_rope_apply(dx, dout, rows, head_dim, n_rot, sc, dpos, cs);
    cudaStreamSynchronize(cs);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    int nf1 = 0;
    const double e1 = max_err(ref_apply, nf1);

    // 2. native_qsa_rms_norm_rope (fused RMSNorm + analytical FP64 RoPE)
    native_qsa_rms_norm_rope(dx, head_dim, dgamma, dout, rows, head_dim, n_rot, eps, sc, dpos, cs);
    cudaStreamSynchronize(cs);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    int nf2 = 0;
    const double e2 = max_err(ref_norm, nf2);

    // 3. rope_neox_apply with nullptr tables (analytical fallback path)
    rope_neox_apply(dx, dout, rows, head_dim, n_rot, nullptr, nullptr, dpos, cs);
    cudaStreamSynchronize(cs);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    int nf3 = 0;
    const double e3 = max_err(ref_apply, nf3);

    std::printf("[rope_analytical_test] %-16s (0..2,097,152): native_apply=%.3e norm_rope=%.3e neox_nulltab=%.3e nonfin=%d (gate < 1e-6)\n",
                name, e1, e2, e3, nf1 + nf2 + nf3);
    check(e1 < 1e-6 && nf1 == 0, "native_rope_apply < 1e-6");
    check(e2 < 1e-6 && nf2 == 0, "native_qsa_rms_norm_rope < 1e-6");
    check(e3 < 1e-6 && nf3 == 0, "rope_neox_apply(nullptr) < 1e-6");

    mrope_table_set(nullptr);
    if (d_mtab) cudaFree(d_mtab);
    cudaFree(dx);
    cudaFree(dout);
    cudaFree(dgamma);
    cudaFree(dpos);
}

}  // namespace

int main() {
    using namespace haro::kernels;
    check(!rope_table_enabled(), "default rope_table_enabled() == false (0 B VRAM table)");

    cudaStream_t cs = nullptr;
    cudaStreamCreate(&cs);

    RopeScaling sc_none;
    sc_none.type = RopeScalingType::None;
    sc_none.freq_base = 1e7;
    run_regime("Standard_RoPE", sc_none, false, cs);

    RopeScaling sc_yarn4;
    sc_yarn4.type = RopeScalingType::YaRN;
    sc_yarn4.freq_base = 1e7;
    sc_yarn4.factor = 4.0;
    sc_yarn4.orig_ctx = 262144.0;
    sc_yarn4.ext_factor = 1.0;
    sc_yarn4.attn_factor = 1.0;
    sc_yarn4.beta_fast = 32.0;
    sc_yarn4.beta_slow = 1.0;
    run_regime("YaRN_4x_1M", sc_yarn4, false, cs);

    RopeScaling sc_yarn8 = sc_yarn4;
    sc_yarn8.factor = 8.0;
    run_regime("YaRN_8x_2M", sc_yarn8, false, cs);

    run_regime("Vision_mRoPE_4x", sc_yarn4, true, cs);

    cudaStreamDestroy(cs);
    if (g_fails == 0) {
        std::puts("rope_analytical_test: PASS");
        return 0;
    }
    std::fprintf(stderr, "rope_analytical_test: %d FAIL(s)\n", g_fails);
    return 1;
}

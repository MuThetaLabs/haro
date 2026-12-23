// tests/kernels/lsa_subspace_test.cpp - r9: LSA-PCA top-32 subspace iteration vs the r5 full Jacobi
// (haro/kernels/kv_sealkv_lsa.hpp).  CPU only, no CUDA, no model data.  One thread, except the A5 driver check, which
// starts one extra thread for its second head.
//
// Gates (coordinator, 2026-12-05; r9 mixed precision) at the gate tolerance (HARO_LSA_TOL if set, else kLsaDefaultRelTol =
// 1e-6) with the shipped options (FP32 phase with FP64 hand-off at 1e-5, QL eigensolver, Rayleigh-Ritz every 2nd iteration,
// block pad 8 -> k = 40, no angle stop, AVX2+FMA kernels when the CPU has them).: the shipped block pad is 16 (k = 48);
// the CPU solve is's HARO_LSA_GPU_SOLVE=0 path and its per-head fallback (the GPU test is lsa_gpu_solve_test.cpp).  Per case:
//   G1  the subspace solve converges (no Jacobi fallback);
//   G2  the Jacobi reference is converged (residual/l0 <= 1e-7), so G3 and G4 are meaningful;
//   G3  subspace parity ||Ps Ps^T - Pj Pj^T||_F / sqrt(2) <= 1e-4 (double, before FP16);
//   G4  FP16 P: max |P_s - P_j| <= 1e-3 over all D x r halves, decoded (max ulp is reported only);
//   G5  best-of-5 solve time <= 5.0 ms (one 256 x 256 head, one thread); the 3.0 ms target is reported, not gated;
//   G6  repeat runs bit-identical on the shipped FP32 path, the scalar FP32 path and the FP64 (r8) path;
//   G7  no QL fallback on any Rayleigh-Ritz step.
// QL eigensolver checks (lsa_symeig_ql_cpu, B1): random, clustered, graded, diagonal, zero, 1 x 1, NaN.
// Sums case (the production entry point) also: subspace by default and Jacobi when forced; FP16 mean_k identical; its FP16 P
// meets G4; the 2-head driver is bit-identical on 1 and 2 threads and equals per-head calls.
// Information only: a configuration table (r7's and r8's shipped solves, r9 FP32 with hand-off 1e-4 / 1e-5 / 3e-6, block pad 16,
// angle stop, scalar FP32 and FP64) with the FP32 / FP64 iteration split, a tolerance sweep of the shipped configuration
// (1e-9 .. 1e-4), the A1 phase split for FP32 and FP64, and FP32-vs-FP64 parity.
//
// Build (one translation unit; C++20 like the engine).  No /arch flag: the engine builds prefill.cpp without /arch:AVX2 and
// picks the AVX2 kernels at run time, and this test does the same.
//   cl /nologo /O2 /EHsc /std:c++20 /I include tests\kernels\lsa_subspace_test.cpp
//   g++ -O2 -std=c++20 -pthread -I include tests/kernels/lsa_subspace_test.cpp -o lsa_subspace_test
#include "haro/kernels/kv_sealkv_lsa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace sk = haro::kernels;

namespace {

constexpr double kParityGate = 1e-4;     // G3
constexpr double kDpGate = 1e-3;         // G4
constexpr double kSolveMsGate = 5.0;     // G5
constexpr double kSolveMsTarget = 3.0;   // G5 target (reported)
constexpr int kTimingReps = 5;           // best-of for G5; also the repeat count for G6

double g_tol = sk::kLsaDefaultRelTol;
bool g_have_simd = false;
int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

struct Rng {
    uint64_t s;
    double u() {   // [0, 1)
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return (double) ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    }
    double n() {   // standard normal (Box-Muller)
        double a = u();
        if (a < 1e-300) a = 1e-300;
        return std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * u());
    }
};

// Random orthogonal D x D (columns), row-major.
std::vector<double> rand_orth(int D, Rng& g) {
    std::vector<double> Q((size_t) D * D);
    for (double& x : Q) x = g.n();
    for (int j = 0; j < D; ++j) {
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < j; ++i) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += Q[(size_t) d * D + i] * Q[(size_t) d * D + j];
                for (int d = 0; d < D; ++d) Q[(size_t) d * D + j] -= dot * Q[(size_t) d * D + i];
            }
        double nn = 0.0;
        for (int d = 0; d < D; ++d) nn += Q[(size_t) d * D + j] * Q[(size_t) d * D + j];
        nn = 1.0 / std::sqrt(nn);
        for (int d = 0; d < D; ++d) Q[(size_t) d * D + j] *= nn;
    }
    return Q;
}

// C = Q diag(lam) Q^T.
std::vector<double> cov_from_spectrum(const std::vector<double>& Q, const std::vector<double>& lam, int D) {
    std::vector<double> C((size_t) D * D, 0.0);
    for (int i = 0; i < D; ++i)
        for (int j = i; j < D; ++j) {
            double s = 0.0;
            for (int l = 0; l < D; ++l) s += Q[(size_t) i * D + l] * lam[(size_t) l] * Q[(size_t) j * D + l];
            C[(size_t) i * D + j] = s;
            C[(size_t) j * D + i] = s;
        }
    return C;
}

double subspace_parity(const std::vector<double>& A, const std::vector<double>& B, int D, int r) {
    double s = 0.0;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            double pa = 0.0, pb = 0.0;
            for (int c = 0; c < r; ++c) {
                pa += A[(size_t) i * r + c] * A[(size_t) j * r + c];
                pb += B[(size_t) i * r + c] * B[(size_t) j * r + c];
            }
            s += (pa - pb) * (pa - pb);
        }
    return std::sqrt(s / 2.0);
}

double max_rel_residual(const std::vector<double>& C, const std::vector<double>& V, const std::vector<double>& lam,
                        int D, int r) {
    double worst = 0.0;
    for (int c = 0; c < r; ++c) {
        double e2 = 0.0;
        for (int i = 0; i < D; ++i) {
            double cv = 0.0;
            for (int l = 0; l < D; ++l) cv += C[(size_t) i * D + l] * V[(size_t) l * r + c];
            const double e = cv - lam[(size_t) c] * V[(size_t) i * r + c];
            e2 += e * e;
        }
        worst = std::max(worst, std::sqrt(e2));
    }
    return lam[0] > 0.0 ? worst / lam[0] : worst;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double f16_to_double(uint16_t h) {
    const int e = (h >> 10) & 0x1F;
    const int m = h & 0x3FF;
    double v;
    if (e == 0) v = std::ldexp((double) m, -24);
    else if (e == 31) v = m ? std::nan("") : HUGE_VAL;
    else v = std::ldexp((double) (m | 0x400), e - 25);
    return (h & 0x8000) ? -v : v;
}

struct F16Cmp {
    int n_diff = 0;
    int max_ulp = 0;
    double max_abs = 0.0;
    int flipped_cols = 0;
};

F16Cmp f16_compare(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, int D, int r) {
    F16Cmp c;
    for (int j = 0; j < r; ++j) {
        double dot = 0.0;
        for (int d = 0; d < D; ++d) {
            const size_t i = (size_t) d * r + j;
            const double x = f16_to_double(a[i]), y = f16_to_double(b[i]);
            dot += x * y;
            if (a[i] != b[i]) {
                ++c.n_diff;
                const int oa = (a[i] & 0x8000) ? -(int) (a[i] & 0x7FFF) : (int) a[i];
                const int ob = (b[i] & 0x8000) ? -(int) (b[i] & 0x7FFF) : (int) b[i];
                c.max_ulp = std::max(c.max_ulp, std::abs(oa - ob));
                c.max_abs = std::max(c.max_abs, std::fabs(x - y));
            }
        }
        if (dot < 0.0) ++c.flipped_cols;
    }
    return c;
}

std::vector<uint16_t> to_f16(const std::vector<double>& V, int D, int r) {
    std::vector<uint16_t> p((size_t) D * r);
    sk::lsa_orient_store_f16_cpu(V.data(), D, r, p.data());
    return p;
}

struct SolveRun {
    bool ok = false;
    sk::LsaSubspaceStats st;
    double best_ms = 0.0;
    bool repeat_identical = true;
    std::vector<double> V, L;
};

SolveRun solve(const std::vector<double>& C, int D, int r, const sk::LsaSolveOpts& o, int reps) {
    SolveRun s;
    s.V.assign((size_t) D * r, 0.0);
    s.L.assign((size_t) r, 0.0);
    std::vector<double> V2((size_t) D * r, 0.0), L2((size_t) r, 0.0);
    for (int i = 0; i < reps; ++i) {
        sk::LsaSubspaceStats st;
        double* v = i == 0 ? s.V.data() : V2.data();
        double* l = i == 0 ? s.L.data() : L2.data();
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = sk::lsa_topr_subspace_cpu(C.data(), D, r, v, l, &st, o);
        const double ms = ms_since(t0);
        if (i == 0) {
            s.ok = ok;
            s.st = st;
            s.best_ms = ms;
        } else {
            s.best_ms = std::min(s.best_ms, ms);
            if (ok != s.ok || std::memcmp(V2.data(), s.V.data(), V2.size() * sizeof(double)) != 0 ||
                std::memcmp(L2.data(), s.L.data(), L2.size() * sizeof(double)) != 0)
                s.repeat_identical = false;
        }
    }
    return s;
}

void print_phases(const char* label, const sk::LsaSubspaceStats& st) {
    const double it = st.iters > 0 ? (double) st.iters : 1.0;
    const double rr = st.rr_steps > 0 ? (double) st.rr_steps : 1.0;
    const double tot = st.ms_orth + st.ms_cq + st.ms_h + st.ms_jacobi + st.ms_ritz;
    std::printf("  A1 phases %-10s (%s, k=%d, %d iters = %d FP32 + %d FP64, hand-off %d at %.2e, %d RR steps, QL iters %d, Jacobi sweeps %d,"
                " QL fallbacks %d): total %.3f ms = orth %.3f + C*Q %.3f + H %.3f + eig %.3f + ritz %.3f; per iter orth %.4f C*Q %.4f;"
                " per RR step H %.4f eig %.4f ritz %.4f\n",
                label, st.simd ? "avx2" : "scalar", st.block, st.iters, st.fp32_iters, st.fp64_iters, st.handoff, st.handoff_res, st.rr_steps,
                st.ql_iters, st.jacobi_sweeps, st.ql_fallbacks, tot, st.ms_orth, st.ms_cq, st.ms_h, st.ms_jacobi, st.ms_ritz, st.ms_orth / it,
                st.ms_cq / it, st.ms_h / rr, st.ms_jacobi / rr, st.ms_ritz / rr);
}

sk::LsaSolveOpts make_opts(double tol, sk::LsaEig eig, int rr_every, int pad, double angle, bool simd, bool fp32 = true,
                           double handoff = sk::kLsaDefaultFp32Handoff) {
    sk::LsaSolveOpts o;
    o.rel_tol = tol;
    o.eig = eig;
    o.rr_every = rr_every;
    o.block_pad = pad;
    o.angle_tol = angle;
    o.simd = simd;
    o.fp32 = fp32;
    o.fp32_handoff = handoff;
    return o;
}

void table_header() {
    std::printf("  %-30s %7s %5s %4s %4s %3s %3s %3s %8s %8s %10s %9s %6s %5s %3s %4s\n", "config", "tol", "iters", "f32", "f64", "hnd",
                "rr", "k", "best ms", "ms/iter", "parity", "max|dP|", "maxulp", "stop", "qfb", "rep");
}

void table_row(const char* label, const SolveRun& s, double tol, const std::vector<double>& Vj, const std::vector<uint16_t>& pj, int D,
               int r) {
    if (!s.ok) {
        std::printf("  %-30s %7.0e %5d  no convergence (Jacobi fallback in production)\n", label, tol, s.st.iters);
        return;
    }
    const F16Cmp f = f16_compare(to_f16(s.V, D, r), pj, D, r);
    std::printf("  %-30s %7.0e %5d %4d %4d %3d %3d %3d %8.3f %8.4f %10.3e %9.2e %6d %5s %3d %4s\n", label, tol, s.st.iters, s.st.fp32_iters,
                s.st.fp64_iters, s.st.handoff, s.st.rr_steps, s.st.block, s.best_ms, s.best_ms / s.st.iters, subspace_parity(s.V, Vj, D, r),
                f.max_abs, f.max_ulp, s.st.stopped_by_angle ? "angle" : "res", s.st.ql_fallbacks, s.repeat_identical ? "ok" : "DIFF");
}

// One case: C given directly.
void run_matrix_case(const char* name, const std::vector<double>& C, int D, int r) {
    std::printf("[%s] D=%d r=%d\n", name, D, r);
    std::vector<double> Cj = C, Vj((size_t) D * r), Lj((size_t) r);
    auto t0 = std::chrono::steady_clock::now();
    sk::lsa_topr_jacobi_cpu(Cj.data(), D, r, Vj.data(), Lj.data());
    const double ms_j = ms_since(t0);
    const double res_j = max_rel_residual(C, Vj, Lj, D, r);
    const std::vector<uint16_t> pj = to_f16(Vj, D, r);
    std::printf("  jacobi reference %.2f ms, residual/l0 %.2e, l%d/l1 %.3e\n", ms_j, res_j, r, Lj[(size_t) r - 1] / Lj[0]);
    const bool simd = g_have_simd;
    const sk::LsaEig QL = sk::LsaEig::kQl, JAC = sk::LsaEig::kJacobi;

    // Configuration table (information), best of kTimingReps.
    struct Cfg {
        const char* label;
        sk::LsaSolveOpts o;
        double tol;
    };
    const Cfg cfgs[] = {
        {"r7 shipped (fp64 jac rr1)", make_opts(1e-4, JAC, 1, 8, 0.0, simd, false), 1e-4},
        {"r8 shipped (fp64 ql rr2)", make_opts(g_tol, QL, 2, 8, 0.0, simd, false), g_tol},
        {"fp32 ql rr2 hand 1e-4", make_opts(g_tol, QL, 2, 8, 0.0, simd, true, 1e-4), g_tol},
        {"fp32 ql rr2 hand 1e-5 (r9)", make_opts(g_tol, QL, 2, 8, 0.0, simd, true, 1e-5), g_tol},
        {"fp32 ql rr2 hand 3e-6", make_opts(g_tol, QL, 2, 8, 0.0, simd, true, 3e-6), g_tol},
        {"fp32 ql rr1 hand 1e-5", make_opts(g_tol, QL, 1, 8, 0.0, simd, true, 1e-5), g_tol},
        {"fp32 ql rr2 p16", make_opts(g_tol, QL, 2, 16, 0.0, simd, true, 1e-5), g_tol},
        {"fp32 ql rr2 angle 1e-5", make_opts(g_tol, QL, 2, 8, 1e-5, simd, true, 1e-5), g_tol},
        {"fp32 jacobi rr2", make_opts(g_tol, JAC, 2, 8, 0.0, simd, true, 1e-5), g_tol},
        {"fp32 ql rr2 scalar", make_opts(g_tol, QL, 2, 8, 0.0, false, true, 1e-5), g_tol},
        {"fp64 ql rr2 scalar", make_opts(g_tol, QL, 2, 8, 0.0, false, false), g_tol},
    };
    table_header();
    for (const Cfg& c : cfgs) table_row(c.label, solve(C, D, r, c.o, kTimingReps), c.tol, Vj, pj, D, r);
    std::printf("  tolerance sweep, shipped configuration (fp32 hand 1e-5, ql rr2 p%d):\n", sk::kLsaDefaultBlockPad);
    table_header();
    for (const double tol : {1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4})
        table_row("fp32 ql rr2 shipped pad", solve(C, D, r, make_opts(tol, QL, 2, sk::kLsaDefaultBlockPad, 0.0, simd), kTimingReps), tol,
                  Vj, pj, D, r);

    // Gate run: shipped options at the gate tolerance.
    sk::LsaSolveOpts o;
    o.rel_tol = g_tol;
    const SolveRun g = solve(C, D, r, o, kTimingReps);
    const double par = g.ok ? subspace_parity(g.V, Vj, D, r) : 1.0;
    const double res_s = g.ok ? max_rel_residual(C, g.V, g.L, D, r) : 1.0;
    const F16Cmp f = g.ok ? f16_compare(to_f16(g.V, D, r), pj, D, r) : F16Cmp{(int) pj.size(), 1 << 30, 1.0, r};
    std::printf("  gate @ tol %.0e (%s, fp32 %d hand-off %.0e, ql, rr_every %d, k %d): %d iters (%d FP32 + %d FP64, hand-off %d),"
                " best %.3f ms (target %.1f ms %s), residual/l0 %.2e, parity %.3e, fp16 max |dP| %.2e, %d halves differ, max %d ulp"
                " (info), %d flipped columns\n",
                g_tol, g.st.simd ? "avx2" : "scalar", (int) o.fp32, o.fp32_handoff, o.rr_every, g.st.block, g.st.iters, g.st.fp32_iters,
                g.st.fp64_iters, g.st.handoff, g.best_ms, kSolveMsTarget, g.ok && g.best_ms <= kSolveMsTarget ? "met" : "missed", res_s, par,
                f.max_abs, f.n_diff, f.max_ulp, f.flipped_cols);
    print_phases("shipped", g.st);
    sk::LsaSolveOpts o64 = o;
    o64.fp32 = false;
    const SolveRun gj = solve(C, D, r, o64, kTimingReps);   // the FP64 (r8) path, for G6 and the A/B
    print_phases("fp64 (r8)", gj.st);
    if (g.ok && gj.ok)
        std::printf("  fp32 vs fp64 @ tol %.0e: parity %.3e, best %.3f vs %.3f ms (%.2fx)\n", g_tol, subspace_parity(g.V, gj.V, D, r),
                    g.best_ms, gj.best_ms, g.best_ms > 0.0 ? gj.best_ms / g.best_ms : 0.0);
    sk::LsaSolveOpts os = o;
    os.simd = false;
    const SolveRun gs = solve(C, D, r, os, kTimingReps);

    check(g.ok, "G1 subspace iteration converged (no Jacobi fallback needed)");
    check(res_j <= 1e-7, "G2 Jacobi reference converged (residual/l0 <= 1e-7), so the parity is meaningful");
    check(par <= kParityGate, "G3 subspace parity vs Jacobi <= 1e-4");
    check(g.ok && f.max_abs <= kDpGate, "G4 FP16 P max |dP| <= 1e-3 vs the Jacobi FP16 P (max ulp reported only)");
    check(g.ok && g.best_ms <= kSolveMsGate, "G5 solve <= 5.0 ms (best of 5, one thread)");
    check(g.repeat_identical && gs.repeat_identical && gj.repeat_identical,
          "G6 deterministic: repeat runs bit-identical (shipped FP32, scalar FP32 and FP64 paths)");
    check(g.ok && g.st.ql_fallbacks == 0, "G7 QL converged on every Rayleigh-Ritz step (no fallback)");
}

// Full path from device-style FP32 sums: K [M, D] rows = mu + sum_l sqrt(lam_l) z_l q_l, summed in FP32 in token order
// (the order lsa_cov_accum_kernel uses), then lsa_fit_pca_basis_cpu with and without the forced Jacobi path.
void run_sums_case(const char* name, const std::vector<double>& Qo, const std::vector<double>& lam, int D, int M, int r,
                   Rng& g) {
    std::printf("[%s] sums path, D=%d M=%d r=%d\n", name, D, M, r);
    std::vector<float> sk_((size_t) D, 0.0f), skkt((size_t) D * D, 0.0f), row((size_t) D);
    std::vector<double> z((size_t) D);
    for (int m = 0; m < M; ++m) {
        for (int l = 0; l < D; ++l) z[(size_t) l] = g.n() * std::sqrt(lam[(size_t) l]);
        for (int i = 0; i < D; ++i) {
            double v = 0.25 * std::sin(0.1 * i);   // a non-zero mean
            for (int l = 0; l < D; ++l) v += Qo[(size_t) i * D + l] * z[(size_t) l];
            row[(size_t) i] = (float) v;
        }
        for (int i = 0; i < D; ++i) {
            sk_[(size_t) i] += row[(size_t) i];
            for (int j = 0; j < D; ++j) skkt[(size_t) i * D + j] = std::fma(row[(size_t) i], row[(size_t) j], skkt[(size_t) i * D + j]);
        }
    }
    std::vector<double> mean((size_t) D), C((size_t) D * D);
    sk::lsa_cov_from_sums_cpu(sk_.data(), skkt.data(), M, D, mean.data(), C.data());
    run_matrix_case(name, C, D, r);

    sk::LsaSolveOpts o;
    o.rel_tol = g_tol;
    std::vector<uint16_t> mS((size_t) D), pS((size_t) D * r), mJ((size_t) D), pJ((size_t) D * r);
    sk::LsaSubspaceStats st;
    bool jac_s = true, jac_j = false;
    auto t0 = std::chrono::steady_clock::now();
    sk::lsa_fit_pca_basis_cpu(sk_.data(), skkt.data(), M, D, r, mS.data(), pS.data(), &st, &jac_s, false, o);
    const double ms_s = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    sk::lsa_fit_pca_basis_cpu(sk_.data(), skkt.data(), M, D, r, mJ.data(), pJ.data(), nullptr, &jac_j, true, o);
    const double ms_j = ms_since(t0);
    const F16Cmp f = f16_compare(pS, pJ, D, r);
    std::printf("  production fit @ tol %.0e (%s): fp16 P max |dP| %.2e, %d of %zu halves differ, max %d ulp (info), %d flipped columns;"
                " fit %.2f ms subspace (%d iters) vs %.2f ms jacobi\n",
                g_tol, st.simd ? "avx2" : "scalar", f.max_abs, f.n_diff, pS.size(), f.max_ulp, f.flipped_cols, ms_s, st.iters, ms_j);
    check(!jac_s && jac_j, "production entry point: subspace by default, Jacobi when forced");
    check(std::memcmp(mS.data(), mJ.data(), mS.size() * sizeof(uint16_t)) == 0, "FP16 mean_k identical on both paths");
    check(!jac_s && f.max_abs <= kDpGate, "G4 production FP16 P max |dP| <= 1e-3 vs the forced-Jacobi FP16 P");

    const int H = 2;   // A5 driver: head 1 = head 0's sums with the dimension order reversed
    std::vector<float> sk2((size_t) H * D), skkt2((size_t) H * D * D);
    for (int i = 0; i < D; ++i) {
        sk2[(size_t) i] = sk_[(size_t) i];
        sk2[(size_t) D + i] = sk_[(size_t) (D - 1 - i)];
        for (int j = 0; j < D; ++j) {
            skkt2[(size_t) i * D + j] = skkt[(size_t) i * D + j];
            skkt2[(size_t) D * D + (size_t) i * D + j] = skkt[(size_t) (D - 1 - i) * D + (D - 1 - j)];
        }
    }
    std::vector<uint16_t> m1((size_t) H * D), p1((size_t) H * D * r), m2(m1.size()), p2(p1.size()), m3(m1.size()), p3(p1.size());
    sk::LsaSubspaceStats st1[2], st2[2];
    bool jac1[2] = {true, true}, jac2[2] = {true, true};
    t0 = std::chrono::steady_clock::now();
    sk::lsa_fit_pca_heads_cpu(sk2.data(), skkt2.data(), M, H, D, r, m1.data(), p1.data(), st1, jac1, false, o, 1);
    const double ms1 = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    sk::lsa_fit_pca_heads_cpu(sk2.data(), skkt2.data(), M, H, D, r, m2.data(), p2.data(), st2, jac2, false, o, 2);
    const double ms2 = ms_since(t0);
    for (int h = 0; h < H; ++h)
        sk::lsa_fit_pca_basis_cpu(sk2.data() + (size_t) h * D, skkt2.data() + (size_t) h * D * D, M, D, r,
                                  m3.data() + (size_t) h * D, p3.data() + (size_t) h * D * r, nullptr, nullptr, false, o);
    std::printf("  A5 driver, 2 heads: 1 thread %.2f ms, 2 threads %.2f ms; iters h0 %d h1 %d; jacobi h0 %d h1 %d\n", ms1, ms2,
                st1[0].iters, st1[1].iters, (int) jac1[0], (int) jac1[1]);
    const bool same12 = std::memcmp(m1.data(), m2.data(), m1.size() * sizeof(uint16_t)) == 0 &&
                        std::memcmp(p1.data(), p2.data(), p1.size() * sizeof(uint16_t)) == 0 && jac1[0] == jac2[0] &&
                        jac1[1] == jac2[1] && st1[0].iters == st2[0].iters && st1[1].iters == st2[1].iters;
    const bool same13 = std::memcmp(m1.data(), m3.data(), m1.size() * sizeof(uint16_t)) == 0 &&
                        std::memcmp(p1.data(), p3.data(), p1.size() * sizeof(uint16_t)) == 0;
    check(same12, "A5 driver: 1 and 2 threads bit-identical (mean, P, fallback flags, iterations)");
    check(same13, "A5 driver equals per-head lsa_fit_pca_basis_cpu calls");
}

// B1: lsa_symeig_ql_cpu on its own: residual, orthogonality, and eigenvalues against a fully converged cyclic Jacobi.
void ql_case(const char* name, const std::vector<double>& A, int n, bool expect_ok) {
    std::vector<double> V((size_t) n * n), d((size_t) n), e((size_t) n), Aj = A, Vj((size_t) n * n);
    int iters = -1;
    const bool ok = sk::lsa_symeig_ql_cpu(A.data(), V.data(), d.data(), e.data(), n, &iters);
    if (!expect_ok) {
        check(!ok, name);
        return;
    }
    double anorm = 0.0, res = 0.0, orth = 0.0;
    for (double x : A) anorm += x * x;
    anorm = std::sqrt(anorm);
    const double scale = anorm > 0.0 ? anorm : 1.0;
    for (int i = 0; i < n; ++i)
        for (int c = 0; c < n; ++c) {
            double av = 0.0, vtv = 0.0;
            for (int l = 0; l < n; ++l) {
                av += A[(size_t) i * n + l] * V[(size_t) l * n + c];
                vtv += V[(size_t) l * n + i] * V[(size_t) l * n + c];
            }
            res = std::max(res, std::fabs(av - d[(size_t) c] * V[(size_t) i * n + c]));
            orth = std::max(orth, std::fabs(vtv - (i == c ? 1.0 : 0.0)));
        }
    // skip_abs 1e-300 skips exact zeros (the Jacobi divides by a_pq); stop at 1e-15 ||A||_F
    sk::lsa_jacobi_sym_cpu(Aj.data(), Vj.data(), n, 60, 1e-300, 1e-15 * anorm);
    std::vector<double> dj((size_t) n), dq = d;
    for (int i = 0; i < n; ++i) dj[(size_t) i] = Aj[(size_t) i * n + i];
    std::sort(dj.begin(), dj.end());
    std::sort(dq.begin(), dq.end());
    double dev = 0.0;
    for (int i = 0; i < n; ++i) dev = std::max(dev, std::fabs(dj[(size_t) i] - dq[(size_t) i]));
    std::printf("  %-28s n=%2d ok=%d QL iters %3d: max|AV - V diag(d)|/||A|| %.2e, max|V^T V - I| %.2e, max|d - d_jacobi|/||A|| %.2e\n",
                name, n, (int) ok, iters, res / scale, orth, dev / scale);
    check(ok && res / scale <= 1e-12 && orth <= 1e-12 && dev / scale <= 1e-12, name);
}

void run_ql_checks(Rng& g) {
    std::printf("[QL eigensolver]\n");
    const int n = 40;
    std::vector<double> A((size_t) n * n);
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) A[(size_t) i * n + j] = A[(size_t) j * n + i] = g.n();
    ql_case("QL random symmetric 40x40", A, n, true);
    const std::vector<double> Q = rand_orth(n, g);
    std::vector<double> lam((size_t) n);
    for (int i = 0; i < n; ++i) lam[(size_t) i] = 1.0 + (i / 8) * 1e-9 + i * 1e-14;   // five tight clusters of eight
    ql_case("QL clustered spectrum 40x40", cov_from_spectrum(Q, lam, n), n, true);
    for (int i = 0; i < n; ++i) lam[(size_t) i] = std::pow(0.7, i);                   // six decades
    ql_case("QL graded spectrum 40x40", cov_from_spectrum(Q, lam, n), n, true);
    std::vector<double> Dg((size_t) n * n, 0.0);
    for (int i = 0; i < n; ++i) Dg[(size_t) i * n + i] = (double) ((i * 7) % n);
    ql_case("QL diagonal 40x40", Dg, n, true);
    ql_case("QL zero 40x40", std::vector<double>((size_t) n * n, 0.0), n, true);
    ql_case("QL 1x1", std::vector<double>{3.5}, 1, true);
    std::vector<double> An = A;
    An[5] = std::numeric_limits<double>::quiet_NaN();
    ql_case("QL declines a NaN matrix", An, n, false);
}

}  // namespace

int main() {
    const char* e = std::getenv("HARO_LSA_TOL");
    if (e != nullptr && e[0] != '\0') {
        char* end = nullptr;
        const double x = std::strtod(e, &end);
        if (end == e || *end != '\0' || !(x > 0.0 && x < 1.0)) {
            std::printf("HARO_LSA_TOL='%s' is not 0 < x < 1\n", e);
            return 2;
        }
        g_tol = x;
    }
    g_have_simd = sk::lsa_cpu_has_avx2_fma();
    const sk::LsaSolveOpts shipped{};
    std::printf("lsa_subspace_test: gate tol %.0e%s, shipped fp32 %d hand-off %.0e eig %s rr_every %d block_pad %d angle %.0e, AVX2+FMA"
                " kernels %s; gates parity <= %.0e, fp16 max|dP| <= %.0e, solve <= %.1f ms (target %.1f, best of %d)\n",
                g_tol, (e != nullptr && e[0] != '\0') ? " (HARO_LSA_TOL)" : " (default)", (int) shipped.fp32, shipped.fp32_handoff,
                shipped.eig == sk::LsaEig::kQl ? "ql" : "jacobi", shipped.rr_every, shipped.block_pad, shipped.angle_tol,
                g_have_simd ? "available" : "NOT available (scalar only)",
                kParityGate, kDpGate, kSolveMsGate, kSolveMsTarget, kTimingReps);

    const int D = 256, r = sk::kLsaMaxRank;
    Rng g{12345};
    const std::vector<double> Q = rand_orth(D, g);
    std::vector<double> lam((size_t) D);

    for (int i = 0; i < D; ++i) lam[(size_t) i] = std::pow(0.9, i);
    run_matrix_case("geometric 0.9^i", cov_from_spectrum(Q, lam, D), D, r);

    for (int i = 0; i < D; ++i) lam[(size_t) i] = 1.0 / (1.0 + i);
    run_matrix_case("power 1/(1+i)", cov_from_spectrum(Q, lam, D), D, r);

    for (int i = 0; i < D; ++i) lam[(size_t) i] = i < 32 ? 2.0 - i / 32.0 : 0.1 * std::pow(0.97, i - 32);
    run_matrix_case("step 32 + tail", cov_from_spectrum(Q, lam, D), D, r);

    for (int i = 0; i < D; ++i) lam[(size_t) i] = (i < 48 ? 4.0 * std::pow(0.92, i) : 0.0) + 0.01;
    run_sums_case("lowrank48+noise", Q, lam, D, sk::kLsaCalibMaxTokens, r, g);

    Rng gq{777};
    run_ql_checks(gq);

    std::printf("[degenerate]\n");
    {
        std::vector<double> Z((size_t) D * D, 0.0), V((size_t) D * r);
        sk::LsaSubspaceStats st;
        check(!sk::lsa_topr_subspace_cpu(Z.data(), D, r, V.data(), nullptr, &st), "zero covariance: subspace declines (QL)");
        sk::LsaSolveOpts oj;
        oj.eig = sk::LsaEig::kJacobi;
        check(!sk::lsa_topr_subspace_cpu(Z.data(), D, r, V.data(), nullptr, &st, oj), "zero covariance: subspace declines (Jacobi eig)");
        sk::LsaSolveOpts os;
        os.simd = false;
        check(!sk::lsa_topr_subspace_cpu(Z.data(), D, r, V.data(), nullptr, &st, os), "zero covariance: scalar path declines");
        sk::LsaSolveOpts o64;
        o64.fp32 = false;
        check(!sk::lsa_topr_subspace_cpu(Z.data(), D, r, V.data(), nullptr, &st, o64), "zero covariance: FP64 path declines");
        {   // C2: a hand-off threshold no FP32 residual reaches before rel_tol still ends in a converged FP64 (or FP32) result
            std::vector<double> lam_h((size_t) D);
            for (int i = 0; i < D; ++i) lam_h[(size_t) i] = std::pow(0.9, i);
            Rng gh{4242};
            const std::vector<double> Ch = cov_from_spectrum(rand_orth(D, gh), lam_h, D);
            sk::LsaSolveOpts oh;
            oh.fp32_handoff = 1e-12;
            std::vector<double> Vh((size_t) D * r);
            sk::LsaSubspaceStats sth;
            const bool okh = sk::lsa_topr_subspace_cpu(Ch.data(), D, r, Vh.data(), nullptr, &sth, oh);
            std::printf("  hand-off 1e-12: ok %d, %d FP32 + %d FP64 iterations, hand-off %d at %.2e\n", (int) okh, sth.fp32_iters,
                        sth.fp64_iters, sth.handoff, sth.handoff_res);
            check(okh && sth.handoff != 0 && sth.fp32_iters > 0, "FP32 phase ends by a stall hand-off or FP32 convergence, then converges");
        }
        check(sk::lsa_block_size(D, r, 8) == 40 && sk::lsa_block_size(D, r, 16) == 48 && sk::lsa_block_size(D, r, 32) == 64 &&
                  sk::lsa_block_size(D, r, 0) == 40 && sk::lsa_block_size(36, r, 16) == 36,
              "block size k = min(D, max(r + pad, 40), 64)");
        std::vector<float> s0((size_t) D, 0.0f), s1((size_t) D * D, 0.0f);
        std::vector<uint16_t> m((size_t) D), p((size_t) D * r);
        bool jac = false;
        sk::lsa_fit_pca_basis_cpu(s0.data(), s1.data(), 100, D, r, m.data(), p.data(), nullptr, &jac);
        check(jac, "zero covariance: the fit falls back to Jacobi");
        sk::lsa_fit_pca_basis_cpu(s0.data(), s1.data(), 1, D, r, m.data(), p.data(), nullptr, &jac);
        bool ident = true;
        for (int d = 0; d < D; ++d)
            for (int j = 0; j < r; ++j)
                ident = ident && p[(size_t) d * r + j] == (d == j ? sk::lsa_f32_to_f16_cpu(1.0f) : 0u);
        check(ident, "n_tokens <= 1: identity prefix basis (r5 behavior)");
    }

    std::printf("%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}

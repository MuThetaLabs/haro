// include/haro/kernels/kv_sealkv_lsa.hpp - Port Plan A: SealKV 3-bit KV (`--kv sealkv_q3`)
// + C16 LSA-PCA rank=32 FP16 latent page index (`--lsa-rank 0|32`) for Qwen4's 10 QSA layers.
//
// Exact byte layout for Qwen4-35B-A3B (head_dim=256, n_head_kv=2, page_size=4, seal_block=64):
//   - block_q3_0 (32 vals): 2 B FP16 scale + 12 B packed 3-bit codes = 14 B (3.50 bpw)
//   - Per head per cell (8 blocks): 112 B; per cell (K+V, 2 KV heads): 448 B/tok/layer
//   - Per Haro page (4 cells, 2 KV heads): 896 B for K + 896 B for V (896 % 16 == 0 -> uint4 stream-safe!)
//   - Per-64-token SealKV FP16 channel offsets k_mu, v_mu: 4096 * 2 * 256 * 2 B * 2 = 8.00 MiB/layer at 256K
//   - Double-buffered open-block FP16 stage [128, n_head_kv, head_dim]: 256 KiB/layer (rollback-safe under MTP!)
//   - LSA-PCA rank=32 FP16 page index lsa_z_mu [n_lsa_pages, n_head_kv, 32]: 0.50 MiB/layer -> 5.00 MiB/slot
//     across 10 QSA layers (64x smaller than native 320 MiB FP32 idx_pooled!).
//   - Default OFF (--kv != sealkv_q3 && --lsa-rank 0): 0 extra VRAM bytes, 0 extra launches (G0a bit-identical).
#pragma once

#include "haro/kernels/kv_stream.hpp"
#include "haro/kernels/qsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <vector>

// r7: host-only pieces of the CPU PCA fit (timers, the per-head thread driver, the AVX2+FMA kernels).  CUDA and HIP
// translation units (.cu files, both backends) include this header for the declarations only and never see them: the
// whole CPU fit section is compiled in host C++ units only (prefill.cpp, the unit test).
#if !defined(__CUDACC__) && !defined(__HIP__)
#define HARO_LSA_HOST_FIT 1
#include <chrono>
#include <exception>
#include <thread>
#if defined(_M_X64) || defined(__x86_64__)
#if defined(_MSC_VER) && !defined(__clang__)
// MSVC accepts AVX2 intrinsics without /arch:AVX2 (prefill.cpp is built without it); a CPU check picks the path at run time.
#include <intrin.h>
#include <immintrin.h>
#define HARO_LSA_AVX2 1
#define HARO_LSA_AVX2_FN
#elif defined(__GNUC__)
#include <immintrin.h>
#define HARO_LSA_AVX2 1
#define HARO_LSA_AVX2_FN __attribute__((target("avx2,fma")))
#endif
#endif
#endif

namespace haro::kernels {

inline constexpr int QK3_0              = 32;
inline constexpr int kSealBlockSize     = 64;
inline constexpr int kSealBlockShift    = 6;
inline constexpr int kSealStageRows     = 128;  // double-buffered (2 x 64) for speculative rollback safety
inline constexpr int kLsaPageSize       = 64;
inline constexpr int kLsaPageShift      = 6;
inline constexpr int kLsaMaxRank        = 32;
inline constexpr int kLsaCalibMaxTokens = 4096;

#pragma pack(push, 1)
struct block_q3_0 {
    uint16_t d;       // FP16 scale = amax / 3.5f
    uint8_t  qs[12];  // 32 x 3-bit unsigned codes (four 24-bit groups of 8 codes; val = (qi - 3.5f) * d)
};
#pragma pack(pop)
static_assert(sizeof(block_q3_0) == 14, "block_q3_0 must be 14 bytes");

inline uint64_t kv_sealkv_q3_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / QK3_0) * sizeof(block_q3_0);  // 256 -> 112 B
}

inline uint64_t kv_sealkv_q3_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_sealkv_q3_bytes_per_head((int) s.head_dim) * 2;  // 448 B
}

inline int64_t kv_sealkv_n_blocks(int64_t max_cells) {
    return (max_cells + kSealBlockSize - 1) / kSealBlockSize;
}

inline uint64_t kv_sealkv_mu_bytes_per_plane(int64_t max_cells, const QsaShapes& s) {
    return (uint64_t) kv_sealkv_n_blocks(max_cells) * (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * sizeof(uint16_t);
}

inline uint64_t kv_sealkv_stage_bytes_per_plane(const QsaShapes& s) {
    return (uint64_t) kSealStageRows * (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * sizeof(uint16_t);
}

inline int64_t lsa_n_pages_of(int64_t max_cells) {
    return (max_cells + kLsaPageSize - 1) / kLsaPageSize;
}

// : Runtime toggle for 1-Bit Binary Tensor Core (sm_86 m16n8k256.xor.popc) + FWHT-256 + SealKV coarse pre-filter.
// Default OFF (=0) keeps bit-exact with 0 extra VRAM; HARO_LSA_B1_PREFILTER=1 enables 34 B/page/head binary codes.
inline bool lsa_b1_prefilter_on() {
    static const bool on = []() -> bool {
        const char* v = std::getenv("HARO_LSA_B1_PREFILTER");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
        const char* v2 = std::getenv("HARO_B1_KV");
        return v2 != nullptr && v2[0] == '1';
    }();
    return on;
}

// Deduplicated ±1 neighbor-page halo around top LSA content anchors (cures 64-tok page-boundary straddling
// needles at pos % 64 = 42..54 with 0 extra KV VRAM and <1% latency overhead). Default ON (=1); HARO_LSA_HALO=0
// restores exact legacy selection parity.
bool lsa_halo_enabled();
void lsa_set_halo_override(int mode);  // -1 = env default, 0 = force off, 1 = force on (unit tests)

inline uint64_t lsa_state_bytes(int64_t max_cells, int rank, const QsaShapes& s, bool share_seal_stage) {
    if (rank <= 0) return 0;
    const uint64_t npg = (uint64_t) lsa_n_pages_of(max_cells);
    uint64_t n = 0;
    n += npg * (uint64_t) s.n_head_kv * (uint64_t) rank * sizeof(uint16_t) + 16;                // lsa_z_mu (0.50 MiB/L @ 256K r=32)
    n += (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * (uint64_t) rank * sizeof(uint16_t) + 16;  // lsa_P (32 KiB/L)
    n += (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * sizeof(uint16_t) + 16;               // lsa_mean_k (1 KiB/L)
    if (!share_seal_stage) {
        n += (uint64_t) kSealStageRows * (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * sizeof(uint16_t) + 16;  // lsa_open_k
    }
    if (lsa_b1_prefilter_on()) {
        n += npg * (uint64_t) s.n_head_kv * 8ull * sizeof(uint32_t) + 16;  // lsa_b1_codes (256 KiB/L @ 256K)
        n += npg * (uint64_t) s.n_head_kv * sizeof(uint16_t) + 16;         // lsa_b1_norms (16 KiB/L @ 256K)
    }
    return n;
}

// IEEE-754 float32 -> float16 (round-to-nearest-even) for CPU Jacobi PCA upload (zero CUDA header dependency).
inline uint16_t lsa_f32_to_f16_cpu(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    if (((x >> 23) & 0xFFu) == 0xFFu) return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        const uint32_t lsb = (mant >> 13) & 1u;
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && lsb)) mant += 0x2000u;
        return (uint16_t) (sign | (mant >> 13));
    }
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && lsb)) {
        mant += 0x2000u;
        if (mant & 0x00800000u) {
            mant = 0;
            exp += 1;
            if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
        }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

// ---- CPU PCA fit (prefill, once per QSA layer and sequence) ----
// r6: the basis comes from top-r orthogonal subspace iteration (block k = r + 8 = 40, Rayleigh-Ritz every step) instead
// of a full 256 x 256 cyclic Jacobi.  The r5 Jacobi path stays below, unchanged, as the reference and the fallback.
// r7 (laptop-haro-r7-plan-r1, Part A):
//   A1  per-phase timers in LsaSubspaceStats (orthonormalize, C Q, H = Q^T Z, k x k Jacobi, Ritz rotation).
//   A2  the stopping tolerance is a run-time value (LsaSolveOpts::rel_tol; prefill reads HARO_LSA_TOL), default 1e-4.
//   A3  the dense loops run as one GEMM kernel and a row-contiguous MGS, AVX2+FMA when the CPU has it (checked at run
//       time), else the scalar loops, which keep r6's operation order element for element.
//   A4  optional Rayleigh-Ritz every n-th iteration (LsaSolveOpts::rr_every; prefill reads HARO_LSA_RR_EVERY).
//   A5  optional per-head threads (lsa_fit_pca_heads_cpu; prefill reads HARO_LSA_THREADS).  Heads are independent,
//       so the output does not depend on the thread count.
// r8 (Stage B, R8-NEXT-DESIGN.md):
//   B1  the k x k Rayleigh-Ritz eigenproblem is solved by Householder tridiagonalization + implicit QL (lsa_symeig_ql_cpu,
//       EISPACK tred2 / tql2 as in JAMA) instead of the cyclic Jacobi; LsaSolveOpts::eig (HARO_LSA_EIG=ql|jacobi) keeps the
//       Jacobi for A/B; a QL step that does not converge falls back to the Jacobi for that step.
//   B2  shipped defaults: rel_tol 1e-6, Rayleigh-Ritz every 2nd iteration.
//   B3  block padding k = min(D, max(r + block_pad, 40), 64) (HARO_LSA_BLOCK_PAD, default 8 -> k = 40); optional
//       subspace-angle stop (LsaSolveOpts::angle_tol, HARO_LSA_ANGLE_TOL; 0 = off): stop when the top-r Ritz subspace moved
//       by <= angle_tol (sqrt(r - ||X_prev^T X||_F^2), the parity metric between successive Rayleigh-Ritz steps).
// r9 (mixed precision, R9-NOTES.md):
//   C1  an FP32 phase first (LsaSolveOpts::fp32, HARO_LSA_FP32=1 default): C*Q, the two-pass MGS and the Ritz rotations run
//       on FP32 copies (8 floats per ymm; C is 256 KiB instead of 512 KiB), with the same AVX2+FMA / scalar kernel structure.
//       H = Q^T Z (inputs promoted to double), the k x k QL / Jacobi, the residual sums and the output stay FP64.
//   C2  FP32 rounding puts a floor near 1e-6 relative under the computed Ritz residual, so the FP32 phase hands over to FP64:
//       at the first Rayleigh-Ritz step whose residual is <= rel_tol the FP32 result is accepted; at <= fp32_handoff
//       (HARO_LSA_FP32_HANDOFF, default 1e-5) or when the residual stalls (3 Rayleigh-Ritz steps without falling below 0.9 x
//       its best) the current block is promoted to FP64 and the r8 FP64 iteration finishes to rel_tol.  The angle stop runs in
//       the FP64 phase only (FP32 rounding swamps sqrt(r - ||O||^2)).
//   C3  HARO_LSA_FP32=0 runs r8's FP64 solve (same operations in the same order) for A/B in one binary.
// (-NOTES.md): the GPU fit's Cholesky-QR runs fused (orth_fused, default 1): bit-identical to's, 7 barriers fewer per
//   iteration at k = 48 and no shared-memory round trip of the diagonal blocks.
// (-NOTES.md): the GPU fit schedules each head's next Rayleigh-Ritz step at the iteration its observed residual rate
//   predicts convergence (a full Jacobi there), and its Jacobi rotates only the significant pairs, in greedy disjoint rounds, when
//   H is near diagonal; prefill's trace times the sums and the fit with CUDA events instead of draining the stream.
// (-NOTES.md): the GPU fit runs Rayleigh-Ritz every 4th iteration by default (plain iterations only orthonormalize), a
//   blocked Cholesky over the whole CTA, a two-sided Jacobi with relative skips that sweeps fully only near convergence (capped
//   otherwise), the per-head status on all threads; the sums kernel uses 64 x 64 register tiles, symmetric tiles only, 16 splits.
// (-NOTES.md): the GPU fit runs on 32 CTAs per KV head in one cooperative launch (CUDA builds; HIP keeps's one-CTA
//   kernel), with Cholesky-QR instead of the column Gram-Schmidt and a one-sided Jacobi for the k x k eigenproblem; the sums
//   kernel can split the tokens over 8 CTA groups (lsa_cov_accum_split_cuda).  The CPU solve below is unchanged.
// (GPU-resident solve, -NOTES.md): the default block pad is 16 (k = 48 at r = 32; r9's run.log: the power-law case passes
//   the parity gate at k = 48 and fails it at k = 40).  The fit itself moves to the GPU (lsa_fit_pca_gpu_cuda below, prefill's
//   HARO_LSA_GPU_SOLVE=1 default); this CPU solve stays as the HARO_LSA_GPU_SOLVE=0 path and as the per-head fallback.
// The Jacobi fallback (no convergence, C = 0), the forced-Jacobi path and the full D x D Jacobi are unchanged.
// Host-only: no CUDA or HIP translation unit calls the CPU fit (the trailing GPU declarations stay visible to all).
#if defined(HARO_LSA_HOST_FIT)

inline constexpr double kLsaDefaultRelTol   = 1e-6;   // r8 default; r7 1e-4, r6 1e-9 (HARO_LSA_TOL overrides)
inline constexpr int    kLsaDefaultMaxIters = 200;
inline constexpr int    kLsaDefaultRrEvery  = 2;      // r8 default; r6 / r7 1 (HARO_LSA_RR_EVERY overrides)
inline constexpr int    kLsaDefaultBlockPad = 16;     // default: k = max(r + 16, 40) = 48 at r = 32 (r6..r9: 8 -> k = 40)
inline constexpr int    kLsaMaxBlock        = 64;
inline constexpr bool   kLsaDefaultFp32     = true;   // r9 default (HARO_LSA_FP32=0 = r8's FP64 solve)
inline constexpr double kLsaDefaultFp32Handoff = 1e-5;   // r9: FP32 -> FP64 at this relative Ritz residual (HARO_LSA_FP32_HANDOFF)
inline constexpr int    kLsaDefaultGpuAdaptiveRr = 1;    // default (HARO_LSA_GPU_ADAPTIVE_RR overrides); 1, 0

enum class LsaEig : int { kQl = 0, kJacobi = 1 };

struct LsaSolveOpts {
    double rel_tol = kLsaDefaultRelTol;   ///< stop when every top-r Ritz residual <= rel_tol * theta_0
    int max_iters = kLsaDefaultMaxIters;  ///< cap on iterations (Rayleigh-Ritz and plain steps both count)
    int rr_every = kLsaDefaultRrEvery;    ///< Rayleigh-Ritz + convergence check on every n-th iteration (1 = r6 / r7)
    bool simd = true;                     ///< false forces the scalar kernels; true still needs AVX2+FMA on the CPU
    int block_pad = kLsaDefaultBlockPad;  ///< r8: block k = min(D, max(r + block_pad, 40), 64)
    LsaEig eig = LsaEig::kQl;             ///< r8: k x k Rayleigh-Ritz eigensolver (kJacobi = r7)
    double angle_tol = 0.0;               ///< r8: > 0 also stops when the top-r subspace moved <= angle_tol (0 = off)
    bool fp32 = kLsaDefaultFp32;          ///< r9: FP32 phase first (C*Q, MGS, Ritz rotations), then FP64 (false = r8)
    double fp32_handoff = kLsaDefaultFp32Handoff;   ///< r9: FP32 -> FP64 at this relative Ritz residual
};

inline int lsa_block_size(int D, int r, int block_pad) {
    return std::min(std::min(D, std::max(r + std::max(0, block_pad), 40)), kLsaMaxBlock);
}

// Centered covariance C [D, D] (double, symmetrized) and mean [D] from the device sums over n_tokens rows.
inline void lsa_cov_from_sums_cpu(const float* sum_k, const float* sum_kkt, int n_tokens, int D, double* mean, double* C) {
    const double inv_n = n_tokens > 0 ? (1.0 / (double) n_tokens) : 0.0;
    for (int i = 0; i < D; ++i) mean[i] = (double) sum_k[i] * inv_n;
    for (int i = 0; i < D; ++i) {
        for (int j = i; j < D; ++j) {
            const double c_ij = 0.5 * ((double) sum_kkt[(size_t) i * (size_t) D + (size_t) j] +
                                       (double) sum_kkt[(size_t) j * (size_t) D + (size_t) i]) * inv_n -
                                mean[i] * mean[j];
            C[(size_t) i * (size_t) D + (size_t) j] = c_ij;
            C[(size_t) j * (size_t) D + (size_t) i] = c_ij;
        }
    }
}

// Cyclic Jacobi on symmetric row-major A [n, n] (overwritten: its diagonal ends as the eigenvalues); V [n, n] receives
// the eigenvectors as columns.  skip_abs / stop_abs are absolute thresholds; (10, 1e-10, 1e-8) is the r5 PCA solver.
// sweeps_out (r7, optional) receives the number of sweeps run; the arithmetic is r5's.
inline void lsa_jacobi_sym_cpu(double* A, double* V, int n, int max_sweeps, double skip_abs, double stop_abs,
                               int* sweeps_out = nullptr) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) V[(size_t) i * (size_t) n + (size_t) j] = (i == j) ? 1.0 : 0.0;
    int sweeps_done = 0;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_max = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[(size_t) p * (size_t) n + (size_t) q];
                const double abs_apq = std::fabs(apq);
                if (abs_apq > off_max) off_max = abs_apq;
                if (abs_apq < skip_abs) continue;
                const double app = A[(size_t) p * (size_t) n + (size_t) p];
                const double aqq = A[(size_t) q * (size_t) n + (size_t) q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = tau >= 0.0 ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                A[(size_t) p * (size_t) n + (size_t) p] = app - t * apq;
                A[(size_t) q * (size_t) n + (size_t) q] = aqq + t * apq;
                A[(size_t) p * (size_t) n + (size_t) q] = 0.0;
                A[(size_t) q * (size_t) n + (size_t) p] = 0.0;
                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = A[(size_t) k * (size_t) n + (size_t) p];
                    const double akq = A[(size_t) k * (size_t) n + (size_t) q];
                    const double np = c * akp - s * akq;
                    const double nq = s * akp + c * akq;
                    A[(size_t) k * (size_t) n + (size_t) p] = np;
                    A[(size_t) p * (size_t) n + (size_t) k] = np;
                    A[(size_t) k * (size_t) n + (size_t) q] = nq;
                    A[(size_t) q * (size_t) n + (size_t) k] = nq;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = V[(size_t) k * (size_t) n + (size_t) p];
                    const double vkq = V[(size_t) k * (size_t) n + (size_t) q];
                    V[(size_t) k * (size_t) n + (size_t) p] = c * vkp - s * vkq;
                    V[(size_t) k * (size_t) n + (size_t) q] = s * vkp + c * vkq;
                }
            }
        }
        sweeps_done = sweep + 1;
        if (off_max < stop_abs) break;
    }
    if (sweeps_out) *sweeps_out = sweeps_done;
}

// Reference: r5's full Jacobi.  C [D, D] is consumed.  out_vecs [D, r] row-major (double, unoriented), descending.
inline void lsa_topr_jacobi_cpu(double* C, int D, int r, double* out_vecs, double* out_vals = nullptr) {
    std::vector<double> V((size_t) D * (size_t) D);
    lsa_jacobi_sym_cpu(C, V.data(), D, 10, 1e-10, 1e-8);
    std::vector<int> order((size_t) D);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int i, int j) { return C[(size_t) i * (size_t) D + (size_t) i] > C[(size_t) j * (size_t) D + (size_t) j]; });
    for (int j = 0; j < r; ++j) {
        const int col = order[(size_t) j];
        if (out_vals) out_vals[j] = C[(size_t) col * (size_t) D + (size_t) col];
        for (int d = 0; d < D; ++d) out_vecs[(size_t) d * (size_t) r + (size_t) j] = V[(size_t) d * (size_t) D + (size_t) col];
    }
}

// r8 (B1): eigen-decomposition of symmetric row-major A [n, n] (not modified) by Householder tridiagonalization and the implicit
// QL algorithm (EISPACK tred2 / tql2, as in JAMA's EigenvalueDecomposition).  V [n, n] receives the eigenvectors as columns,
// d [n] the eigenvalues (unsorted), e [n] is scratch.  Deterministic.  Returns false when an eigenvalue needs more than
// max_iter QL iterations (the caller falls back to the Jacobi); iters_out (optional) receives the QL iterations used.
inline bool lsa_symeig_ql_cpu(const double* A, double* V, double* d, double* e, int n, int* iters_out = nullptr,
                              int max_iter = 60) {
    auto v = [V, n](int i, int j) -> double& { return V[(size_t) i * (size_t) n + (size_t) j]; };
    if (iters_out) *iters_out = 0;
    if (n <= 0) return true;
    for (size_t i = 0; i < (size_t) n * (size_t) n; ++i) {
        if (!std::isfinite(A[i])) return false;   // NaN / Inf: tql2's small-subdiagonal search would run past d[n - 1]
        V[i] = A[i];
    }
    // tred2: Householder reduction to tridiagonal form (d = diagonal, e = subdiagonal), transformations accumulated in V.
    for (int j = 0; j < n; ++j) d[j] = v(n - 1, j);
    for (int i = n - 1; i > 0; --i) {
        double scale = 0.0, h = 0.0;
        for (int k = 0; k < i; ++k) scale += std::fabs(d[k]);
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (int j = 0; j < i; ++j) {
                d[j] = v(i - 1, j);
                v(i, j) = 0.0;
                v(j, i) = 0.0;
            }
        } else {
            for (int k = 0; k < i; ++k) {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            double f = d[i - 1];
            double g = std::sqrt(h);
            if (f > 0) g = -g;
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for (int j = 0; j < i; ++j) e[j] = 0.0;
            for (int j = 0; j < i; ++j) {
                f = d[j];
                v(j, i) = f;
                g = e[j] + v(j, j) * f;
                for (int k = j + 1; k <= i - 1; ++k) {
                    g += v(k, j) * d[k];
                    e[k] += v(k, j) * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; ++j) {
                e[j] /= h;
                f += e[j] * d[j];
            }
            const double hh = f / (h + h);
            for (int j = 0; j < i; ++j) e[j] -= hh * d[j];
            for (int j = 0; j < i; ++j) {
                f = d[j];
                g = e[j];
                for (int k = j; k <= i - 1; ++k) v(k, j) -= (f * e[k] + g * d[k]);
                d[j] = v(i - 1, j);
                v(i, j) = 0.0;
            }
        }
        d[i] = h;
    }
    for (int i = 0; i < n - 1; ++i) {
        v(n - 1, i) = v(i, i);
        v(i, i) = 1.0;
        const double h = d[i + 1];
        if (h != 0.0) {
            for (int k = 0; k <= i; ++k) d[k] = v(k, i + 1) / h;
            for (int j = 0; j <= i; ++j) {
                double g = 0.0;
                for (int k = 0; k <= i; ++k) g += v(k, i + 1) * v(k, j);
                for (int k = 0; k <= i; ++k) v(k, j) -= g * d[k];
            }
        }
        for (int k = 0; k <= i; ++k) v(k, i + 1) = 0.0;
    }
    for (int j = 0; j < n; ++j) {
        d[j] = v(n - 1, j);
        v(n - 1, j) = 0.0;
    }
    v(n - 1, n - 1) = 1.0;
    e[0] = 0.0;
    // tql2: implicit QL iterations on the tridiagonal matrix, rotations accumulated in V.
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    double f = 0.0, tst1 = 0.0;
    const double eps = 2.220446049250313e-16;   // 2^-52
    int total = 0;
    for (int l = 0; l < n; ++l) {
        tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
        int m = l;
        while (m < n - 1) {                       // e[n - 1] == 0 always ends the search (JAMA: m < n)
            if (std::fabs(e[m]) <= eps * tst1) break;
            ++m;
        }
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > max_iter) {
                    if (iters_out) *iters_out = total;
                    return false;
                }
                ++total;
                double g = d[l];
                double p = (d[l + 1] - g) / (2.0 * e[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (int i = l + 2; i < n; ++i) d[i] -= h;
                f += h;
                p = d[m];
                double c = 1.0, c2 = c, c3 = c;
                const double el1 = e[l + 1];
                double s = 0.0, s2 = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = std::hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for (int k = 0; k < n; ++k) {
                        h = v(k, i + 1);
                        v(k, i + 1) = s * v(k, i) + c * h;
                        v(k, i) = c * v(k, i) - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (std::fabs(e[l]) > eps * tst1);
        }
        d[l] += f;
        e[l] = 0.0;
    }
    if (iters_out) *iters_out = total;
    return true;
}

struct LsaSubspaceStats {
    int iters = 0;
    bool converged = false;
    double max_rel_res = 0.0;   ///< max_j ||C q_j - theta_j q_j|| / theta_0 over the top r Ritz pairs at exit
    // r7 (A1): filled whenever stats is passed.  Wall time in ms summed over all iterations.
    bool simd = false;          ///< the AVX2+FMA kernels ran (else the scalar ones)
    int rr_steps = 0;           ///< Rayleigh-Ritz steps (== iters when rr_every == 1)
    int jacobi_sweeps = 0;      ///< k x k Jacobi sweeps summed over the Rayleigh-Ritz steps (r8: Jacobi steps and QL fallbacks)
    // r8 (Stage B)
    int eig = 0;                ///< 0 QL, 1 Jacobi (as requested)
    int block = 0;              ///< block size k used
    int ql_iters = 0;           ///< QL iterations summed over the Rayleigh-Ritz steps
    int ql_fallbacks = 0;       ///< Rayleigh-Ritz steps whose QL did not converge (the Jacobi solved them)
    bool stopped_by_angle = false;   ///< the subspace-angle test stopped it (the residual test had not)
    double last_angle = -1.0;   ///< last measured top-r subspace movement (-1 = not measured)
    // r9 (mixed precision)
    int fp32_iters = 0;         ///< iterations run in the FP32 phase
    int fp64_iters = 0;         ///< iterations run in the FP64 phase
    int handoff = 0;            ///< 0 FP64 only (fp32 off) or no handoff yet, 1 handoff at fp32_handoff, 2 handoff on a stall,
                                ///< 3 converged in the FP32 phase (accepted without FP64)
    double handoff_res = -1.0;  ///< relative Ritz residual at the handoff (-1 = none)
    double ms_orth = 0.0;       ///< two-pass MGS, including the Q <-> Q^T transposes
    double ms_cq = 0.0;         ///< Z = C Q
    double ms_h = 0.0;          ///< H = Q^T Z and its symmetrization
    double ms_jacobi = 0.0;     ///< k x k eigensolver (r8: QL, or Jacobi) and the descending sort
    double ms_ritz = 0.0;       ///< Ritz rotation X = Q W, C X = Z W, residuals, copy-out
};

// ---- r7 (A3) kernels of the subspace solve ----
// Each kernel computes every output element with one fixed operation order, independent of tiling, so repeat runs are
// bit-identical.  The AVX2 path rounds once per multiply-add (FMA), the scalar path twice; the two paths therefore differ
// in the last bits.  The path is fixed per process (CPU check) and per call (LsaSolveOpts::simd).

// True when the CPU and the OS support AVX2 and FMA (checked once).  False in builds without the AVX2 kernels.
inline bool lsa_cpu_has_avx2_fma() noexcept {
#if defined(HARO_LSA_AVX2) && defined(_MSC_VER) && !defined(__clang__)
    static const bool v = [] {
        int r[4] = {0, 0, 0, 0};
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        const bool fma = (r[2] & (1 << 12)) != 0;
        const bool osxsave = (r[2] & (1 << 27)) != 0;
        const bool avx = (r[2] & (1 << 28)) != 0;
        if (!fma || !osxsave || !avx) return false;
        if ((_xgetbv(0) & 6u) != 6u) return false;   // the OS saves XMM and YMM state
        __cpuidex(r, 7, 0);
        return (r[1] & (1 << 5)) != 0;               // AVX2
    }();
    return v;
#elif defined(HARO_LSA_AVX2)
    static const bool v = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
    }();
    return v;
#else
    return false;
#endif
}

// O [m, kk] (row stride ldc) = A [m, n] (row stride lda) * B [n, kk] (row stride ldb); O is overwritten.
// Per element: o = 0, then o += a[l] * b[l] for l = 0..n-1 (r6's i, l, j loop order).
inline void lsa_gemm_scalar(const double* A, int lda, const double* B, int ldb, double* O, int ldc, int m, int n, int kk) {
    for (int i = 0; i < m; ++i) {
        double* o = O + (size_t) i * (size_t) ldc;
        for (int j = 0; j < kk; ++j) o[j] = 0.0;
        const double* a = A + (size_t) i * (size_t) lda;
        for (int l = 0; l < n; ++l) {
            const double c = a[l];
            const double* b = B + (size_t) l * (size_t) ldb;
            for (int j = 0; j < kk; ++j) o[j] += c * b[j];
        }
    }
}

// Two-pass modified Gram-Schmidt of row j of Qt [k, D] (Q^T, rows contiguous) against rows 0..j-1, then normalization.
// Same operations as r6's column MGS.  Returns false when the row collapsed (the caller reseeds it and retries).
inline bool lsa_orth_row_scalar(double* Qt, int D, int j) {
    double* qj = Qt + (size_t) j * (size_t) D;
    double n0 = 0.0;
    for (int d = 0; d < D; ++d) n0 += qj[d] * qj[d];
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < j; ++i) {
            const double* qi = Qt + (size_t) i * (size_t) D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += qi[d] * qj[d];
            for (int d = 0; d < D; ++d) qj[d] -= dot * qi[d];
        }
    }
    double n1 = 0.0;
    for (int d = 0; d < D; ++d) n1 += qj[d] * qj[d];
    if (n1 > 1e-24 * n0 && n1 > 1e-300) {
        const double inv = 1.0 / std::sqrt(n1);
        for (int d = 0; d < D; ++d) qj[d] *= inv;
        return true;
    }
    return false;
}

#if defined(HARO_LSA_AVX2)
// Two rows of O at once: 2 x 16 doubles in 8 accumulators, then 2 x 4, then scalar FMA columns.  Every element is the
// same FMA chain over l = 0..n-1 starting from 0, whichever branch computes it.
HARO_LSA_AVX2_FN inline void lsa_gemm_avx2_rows2(const double* a0, const double* a1, const double* B, int ldb,
                                                   double* o0, double* o1, int n, int kk) {
    int j = 0;
    for (; j + 16 <= kk; j += 16) {
        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(), c02 = _mm256_setzero_pd(), c03 = _mm256_setzero_pd();
        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(), c12 = _mm256_setzero_pd(), c13 = _mm256_setzero_pd();
        const double* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m256d b0 = _mm256_loadu_pd(b);
            const __m256d b1 = _mm256_loadu_pd(b + 4);
            const __m256d b2 = _mm256_loadu_pd(b + 8);
            const __m256d b3 = _mm256_loadu_pd(b + 12);
            const __m256d x0 = _mm256_broadcast_sd(a0 + l);
            const __m256d x1 = _mm256_broadcast_sd(a1 + l);
            c00 = _mm256_fmadd_pd(x0, b0, c00);
            c01 = _mm256_fmadd_pd(x0, b1, c01);
            c02 = _mm256_fmadd_pd(x0, b2, c02);
            c03 = _mm256_fmadd_pd(x0, b3, c03);
            c10 = _mm256_fmadd_pd(x1, b0, c10);
            c11 = _mm256_fmadd_pd(x1, b1, c11);
            c12 = _mm256_fmadd_pd(x1, b2, c12);
            c13 = _mm256_fmadd_pd(x1, b3, c13);
        }
        _mm256_storeu_pd(o0 + j, c00);
        _mm256_storeu_pd(o0 + j + 4, c01);
        _mm256_storeu_pd(o0 + j + 8, c02);
        _mm256_storeu_pd(o0 + j + 12, c03);
        _mm256_storeu_pd(o1 + j, c10);
        _mm256_storeu_pd(o1 + j + 4, c11);
        _mm256_storeu_pd(o1 + j + 8, c12);
        _mm256_storeu_pd(o1 + j + 12, c13);
    }
    for (; j + 4 <= kk; j += 4) {
        __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
        const double* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m256d bv = _mm256_loadu_pd(b);
            c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(a0 + l), bv, c0);
            c1 = _mm256_fmadd_pd(_mm256_broadcast_sd(a1 + l), bv, c1);
        }
        _mm256_storeu_pd(o0 + j, c0);
        _mm256_storeu_pd(o1 + j, c1);
    }
    for (; j < kk; ++j) {
        __m128d c0 = _mm_setzero_pd(), c1 = _mm_setzero_pd();
        const double* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m128d bv = _mm_load_sd(b);
            c0 = _mm_fmadd_sd(_mm_load_sd(a0 + l), bv, c0);
            c1 = _mm_fmadd_sd(_mm_load_sd(a1 + l), bv, c1);
        }
        o0[j] = _mm_cvtsd_f64(c0);
        o1[j] = _mm_cvtsd_f64(c1);
    }
}

// One row of O (odd m): the same per-element FMA chains as lsa_gemm_avx2_rows2.
HARO_LSA_AVX2_FN inline void lsa_gemm_avx2_rows1(const double* a0, const double* B, int ldb, double* o0, int n, int kk) {
    int j = 0;
    for (; j + 16 <= kk; j += 16) {
        __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd(), c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
        const double* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m256d x0 = _mm256_broadcast_sd(a0 + l);
            c0 = _mm256_fmadd_pd(x0, _mm256_loadu_pd(b), c0);
            c1 = _mm256_fmadd_pd(x0, _mm256_loadu_pd(b + 4), c1);
            c2 = _mm256_fmadd_pd(x0, _mm256_loadu_pd(b + 8), c2);
            c3 = _mm256_fmadd_pd(x0, _mm256_loadu_pd(b + 12), c3);
        }
        _mm256_storeu_pd(o0 + j, c0);
        _mm256_storeu_pd(o0 + j + 4, c1);
        _mm256_storeu_pd(o0 + j + 8, c2);
        _mm256_storeu_pd(o0 + j + 12, c3);
    }
    for (; j + 4 <= kk; j += 4) {
        __m256d c0 = _mm256_setzero_pd();
        const double* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) c0 = _mm256_fmadd_pd(_mm256_broadcast_sd(a0 + l), _mm256_loadu_pd(b), c0);
        _mm256_storeu_pd(o0 + j, c0);
    }
    for (; j < kk; ++j) {
        __m128d c0 = _mm_setzero_pd();
        const double* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) c0 = _mm_fmadd_sd(_mm_load_sd(a0 + l), _mm_load_sd(b), c0);
        o0[j] = _mm_cvtsd_f64(c0);
    }
}

// lsa_gemm_scalar's contract with FMA rounding.
HARO_LSA_AVX2_FN inline void lsa_gemm_avx2(const double* A, int lda, const double* B, int ldb, double* O, int ldc, int m,
                                             int n, int kk) {
    int i = 0;
    for (; i + 2 <= m; i += 2)
        lsa_gemm_avx2_rows2(A + (size_t) i * (size_t) lda, A + (size_t) (i + 1) * (size_t) lda, B, ldb,
                            O + (size_t) i * (size_t) ldc, O + (size_t) (i + 1) * (size_t) ldc, n, kk);
    if (i < m) lsa_gemm_avx2_rows1(A + (size_t) i * (size_t) lda, B, ldb, O + (size_t) i * (size_t) ldc, n, kk);
    _mm256_zeroupper();
}

// Dot product with 4 x 4 lanes; fixed reduction order: ((s0 + s1) + (s2 + s3)), lanes (0 + 1) + (2 + 3), then the tail.
HARO_LSA_AVX2_FN inline double lsa_dot_avx2(const double* x, const double* y, int n) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    int d = 0;
    for (; d + 16 <= n; d += 16) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + d), _mm256_loadu_pd(y + d), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + d + 4), _mm256_loadu_pd(y + d + 4), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(x + d + 8), _mm256_loadu_pd(y + d + 8), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(x + d + 12), _mm256_loadu_pd(y + d + 12), s3);
    }
    for (; d + 4 <= n; d += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + d), _mm256_loadu_pd(y + d), s0);
    const __m256d s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    alignas(32) double t[4];
    _mm256_store_pd(t, s);
    double acc = (t[0] + t[1]) + (t[2] + t[3]);
    for (; d < n; ++d) acc = _mm_cvtsd_f64(_mm_fmadd_sd(_mm_load_sd(x + d), _mm_load_sd(y + d), _mm_set_sd(acc)));
    return acc;
}

// lsa_orth_row_scalar's contract: y -= dot * x as one FMA per element, the norms and dots by lsa_dot_avx2.
HARO_LSA_AVX2_FN inline bool lsa_orth_row_avx2(double* Qt, int D, int j) {
    double* qj = Qt + (size_t) j * (size_t) D;
    const double n0 = lsa_dot_avx2(qj, qj, D);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < j; ++i) {
            const double* qi = Qt + (size_t) i * (size_t) D;
            const double dot = lsa_dot_avx2(qi, qj, D);
            const __m256d dv = _mm256_set1_pd(dot);
            int d = 0;
            for (; d + 4 <= D; d += 4)
                _mm256_storeu_pd(qj + d, _mm256_fnmadd_pd(dv, _mm256_loadu_pd(qi + d), _mm256_loadu_pd(qj + d)));
            for (; d < D; ++d) qj[d] = _mm_cvtsd_f64(_mm_fnmadd_sd(_mm_set_sd(dot), _mm_load_sd(qi + d), _mm_load_sd(qj + d)));
        }
    }
    const double n1 = lsa_dot_avx2(qj, qj, D);
    bool ok = false;
    if (n1 > 1e-24 * n0 && n1 > 1e-300) {
        const double inv = 1.0 / std::sqrt(n1);
        const __m256d iv = _mm256_set1_pd(inv);
        int d = 0;
        for (; d + 4 <= D; d += 4) _mm256_storeu_pd(qj + d, _mm256_mul_pd(_mm256_loadu_pd(qj + d), iv));
        for (; d < D; ++d) qj[d] *= inv;
        ok = true;
    }
    _mm256_zeroupper();
    return ok;
}
#endif  // HARO_LSA_AVX2

inline void lsa_gemm(bool simd, const double* A, int lda, const double* B, int ldb, double* O, int ldc, int m, int n, int kk) {
#if defined(HARO_LSA_AVX2)
    if (simd) {
        lsa_gemm_avx2(A, lda, B, ldb, O, ldc, m, n, kk);
        return;
    }
#else
    (void) simd;
#endif
    lsa_gemm_scalar(A, lda, B, ldb, O, ldc, m, n, kk);
}

inline bool lsa_orth_row(bool simd, double* Qt, int D, int j) {
#if defined(HARO_LSA_AVX2)
    if (simd) return lsa_orth_row_avx2(Qt, D, j);
#else
    (void) simd;
#endif
    return lsa_orth_row_scalar(Qt, D, j);
}

// ---- r9 (C1) FP32 kernels: the FP64 kernels' structure on floats ----
// Same contracts as lsa_gemm_scalar / lsa_orth_row_scalar.  Every output element has one fixed operation order, so repeat
// runs are bit-identical; the FP32 AVX2 path (8 floats per ymm, FMA) and the FP32 scalar path differ in the last bits.

inline void lsa_gemm_scalar_f(const float* A, int lda, const float* B, int ldb, float* O, int ldc, int m, int n, int kk) {
    for (int i = 0; i < m; ++i) {
        float* o = O + (size_t) i * (size_t) ldc;
        for (int j = 0; j < kk; ++j) o[j] = 0.0f;
        const float* a = A + (size_t) i * (size_t) lda;
        for (int l = 0; l < n; ++l) {
            const float c = a[l];
            const float* b = B + (size_t) l * (size_t) ldb;
            for (int j = 0; j < kk; ++j) o[j] += c * b[j];
        }
    }
}

// FP32 two-pass MGS of row j of Qt [k, D].  A row whose remaining norm^2 is <= 1e-10 of its start (FP32 noise) collapsed.
inline bool lsa_orth_row_scalar_f(float* Qt, int D, int j) {
    float* qj = Qt + (size_t) j * (size_t) D;
    float n0 = 0.0f;
    for (int d = 0; d < D; ++d) n0 += qj[d] * qj[d];
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < j; ++i) {
            const float* qi = Qt + (size_t) i * (size_t) D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += qi[d] * qj[d];
            for (int d = 0; d < D; ++d) qj[d] -= dot * qi[d];
        }
    }
    float n1 = 0.0f;
    for (int d = 0; d < D; ++d) n1 += qj[d] * qj[d];
    if (n1 > 1e-10f * n0 && n1 > 1e-30f) {
        const float inv = 1.0f / std::sqrt(n1);
        for (int d = 0; d < D; ++d) qj[d] *= inv;
        return true;
    }
    return false;
}

#if defined(HARO_LSA_AVX2)
// Two rows of O: 2 x 32 floats in 8 accumulators, then 2 x 8, then scalar FMA columns (same per-element FMA chain).
HARO_LSA_AVX2_FN inline void lsa_gemm_avx2_f_rows2(const float* a0, const float* a1, const float* B, int ldb, float* o0, float* o1,
                                                     int n, int kk) {
    int j = 0;
    for (; j + 32 <= kk; j += 32) {
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        const float* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m256 b0 = _mm256_loadu_ps(b);
            const __m256 b1 = _mm256_loadu_ps(b + 8);
            const __m256 b2 = _mm256_loadu_ps(b + 16);
            const __m256 b3 = _mm256_loadu_ps(b + 24);
            const __m256 x0 = _mm256_broadcast_ss(a0 + l);
            const __m256 x1 = _mm256_broadcast_ss(a1 + l);
            c00 = _mm256_fmadd_ps(x0, b0, c00);
            c01 = _mm256_fmadd_ps(x0, b1, c01);
            c02 = _mm256_fmadd_ps(x0, b2, c02);
            c03 = _mm256_fmadd_ps(x0, b3, c03);
            c10 = _mm256_fmadd_ps(x1, b0, c10);
            c11 = _mm256_fmadd_ps(x1, b1, c11);
            c12 = _mm256_fmadd_ps(x1, b2, c12);
            c13 = _mm256_fmadd_ps(x1, b3, c13);
        }
        _mm256_storeu_ps(o0 + j, c00);
        _mm256_storeu_ps(o0 + j + 8, c01);
        _mm256_storeu_ps(o0 + j + 16, c02);
        _mm256_storeu_ps(o0 + j + 24, c03);
        _mm256_storeu_ps(o1 + j, c10);
        _mm256_storeu_ps(o1 + j + 8, c11);
        _mm256_storeu_ps(o1 + j + 16, c12);
        _mm256_storeu_ps(o1 + j + 24, c13);
    }
    for (; j + 8 <= kk; j += 8) {
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
        const float* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m256 bv = _mm256_loadu_ps(b);
            c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(a0 + l), bv, c0);
            c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(a1 + l), bv, c1);
        }
        _mm256_storeu_ps(o0 + j, c0);
        _mm256_storeu_ps(o1 + j, c1);
    }
    for (; j < kk; ++j) {
        __m128 c0 = _mm_setzero_ps(), c1 = _mm_setzero_ps();
        const float* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m128 bv = _mm_load_ss(b);
            c0 = _mm_fmadd_ss(_mm_load_ss(a0 + l), bv, c0);
            c1 = _mm_fmadd_ss(_mm_load_ss(a1 + l), bv, c1);
        }
        o0[j] = _mm_cvtss_f32(c0);
        o1[j] = _mm_cvtss_f32(c1);
    }
}

HARO_LSA_AVX2_FN inline void lsa_gemm_avx2_f_rows1(const float* a0, const float* B, int ldb, float* o0, int n, int kk) {
    int j = 0;
    for (; j + 32 <= kk; j += 32) {
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        const float* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) {
            const __m256 x0 = _mm256_broadcast_ss(a0 + l);
            c0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b), c0);
            c1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b + 8), c1);
            c2 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b + 16), c2);
            c3 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(b + 24), c3);
        }
        _mm256_storeu_ps(o0 + j, c0);
        _mm256_storeu_ps(o0 + j + 8, c1);
        _mm256_storeu_ps(o0 + j + 16, c2);
        _mm256_storeu_ps(o0 + j + 24, c3);
    }
    for (; j + 8 <= kk; j += 8) {
        __m256 c0 = _mm256_setzero_ps();
        const float* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(a0 + l), _mm256_loadu_ps(b), c0);
        _mm256_storeu_ps(o0 + j, c0);
    }
    for (; j < kk; ++j) {
        __m128 c0 = _mm_setzero_ps();
        const float* b = B + j;
        for (int l = 0; l < n; ++l, b += ldb) c0 = _mm_fmadd_ss(_mm_load_ss(a0 + l), _mm_load_ss(b), c0);
        o0[j] = _mm_cvtss_f32(c0);
    }
}

HARO_LSA_AVX2_FN inline void lsa_gemm_avx2_f(const float* A, int lda, const float* B, int ldb, float* O, int ldc, int m, int n,
                                               int kk) {
    int i = 0;
    for (; i + 2 <= m; i += 2)
        lsa_gemm_avx2_f_rows2(A + (size_t) i * (size_t) lda, A + (size_t) (i + 1) * (size_t) lda, B, ldb,
                              O + (size_t) i * (size_t) ldc, O + (size_t) (i + 1) * (size_t) ldc, n, kk);
    if (i < m) lsa_gemm_avx2_f_rows1(A + (size_t) i * (size_t) lda, B, ldb, O + (size_t) i * (size_t) ldc, n, kk);
    _mm256_zeroupper();
}

// FP32 dot: 4 x 8 lanes; fixed reduction ((s0 + s1) + (s2 + s3)), lanes ((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7)), then the tail.
HARO_LSA_AVX2_FN inline float lsa_dot_avx2_f(const float* x, const float* y, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 32 <= n; d += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + d), _mm256_loadu_ps(y + d), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + d + 8), _mm256_loadu_ps(y + d + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + d + 16), _mm256_loadu_ps(y + d + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + d + 24), _mm256_loadu_ps(y + d + 24), s3);
    }
    for (; d + 8 <= n; d += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + d), _mm256_loadu_ps(y + d), s0);
    const __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    alignas(32) float t[8];
    _mm256_store_ps(t, s);
    float acc = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    for (; d < n; ++d) acc = _mm_cvtss_f32(_mm_fmadd_ss(_mm_load_ss(x + d), _mm_load_ss(y + d), _mm_set_ss(acc)));
    return acc;
}

HARO_LSA_AVX2_FN inline bool lsa_orth_row_avx2_f(float* Qt, int D, int j) {
    float* qj = Qt + (size_t) j * (size_t) D;
    const float n0 = lsa_dot_avx2_f(qj, qj, D);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < j; ++i) {
            const float* qi = Qt + (size_t) i * (size_t) D;
            const float dot = lsa_dot_avx2_f(qi, qj, D);
            const __m256 dv = _mm256_set1_ps(dot);
            int d = 0;
            for (; d + 8 <= D; d += 8)
                _mm256_storeu_ps(qj + d, _mm256_fnmadd_ps(dv, _mm256_loadu_ps(qi + d), _mm256_loadu_ps(qj + d)));
            for (; d < D; ++d) qj[d] = _mm_cvtss_f32(_mm_fnmadd_ss(_mm_set_ss(dot), _mm_load_ss(qi + d), _mm_load_ss(qj + d)));
        }
    }
    const float n1 = lsa_dot_avx2_f(qj, qj, D);
    bool ok = false;
    if (n1 > 1e-10f * n0 && n1 > 1e-30f) {
        const float inv = 1.0f / std::sqrt(n1);
        const __m256 iv = _mm256_set1_ps(inv);
        int d = 0;
        for (; d + 8 <= D; d += 8) _mm256_storeu_ps(qj + d, _mm256_mul_ps(_mm256_loadu_ps(qj + d), iv));
        for (; d < D; ++d) qj[d] *= inv;
        ok = true;
    }
    _mm256_zeroupper();
    return ok;
}
#endif  // HARO_LSA_AVX2

// Precision dispatch: the FP64 overloads are r8's kernels; the FP32 overloads are the kernels above.
inline void lsa_gemm_t(bool simd, const double* A, int lda, const double* B, int ldb, double* O, int ldc, int m, int n, int kk) {
    lsa_gemm(simd, A, lda, B, ldb, O, ldc, m, n, kk);
}

inline void lsa_gemm_t(bool simd, const float* A, int lda, const float* B, int ldb, float* O, int ldc, int m, int n, int kk) {
#if defined(HARO_LSA_AVX2)
    if (simd) {
        lsa_gemm_avx2_f(A, lda, B, ldb, O, ldc, m, n, kk);
        return;
    }
#else
    (void) simd;
#endif
    lsa_gemm_scalar_f(A, lda, B, ldb, O, ldc, m, n, kk);
}

inline bool lsa_orth_row_t(bool simd, double* Qt, int D, int j) { return lsa_orth_row(simd, Qt, D, j); }

inline bool lsa_orth_row_t(bool simd, float* Qt, int D, int j) {
#if defined(HARO_LSA_AVX2)
    if (simd) return lsa_orth_row_avx2_f(Qt, D, j);
#else
    (void) simd;
#endif
    return lsa_orth_row_scalar_f(Qt, D, j);
}

// Per-precision block buffers of the subspace iteration: Q [D, k], Qt [k, D], Z = C Q [D, k], Wp [k, k], X (Ritz) [D, k].
template <typename T>
struct LsaBlockBufs {
    std::vector<T> Q, Qt, Z, Wp, X;
    void init(int D, int k) {
        Q.assign((size_t) D * (size_t) k, T(0));
        Qt.assign((size_t) k * (size_t) D, T(0));
        Z.assign((size_t) D * (size_t) k, T(0));
        Wp.assign((size_t) k * (size_t) k, T(0));
        X.assign((size_t) D * (size_t) k, T(0));
    }
};

// Top-r eigenpairs of symmetric PSD C [D, D] (not modified) by orthogonal subspace iteration on a k-column block
// (k = lsa_block_size(D, r, opts.block_pad) = min(D, max(r + pad, 40), 64); r > k returns false) with Rayleigh-Ritz on every
// opts.rr_every-th step, its k x k eigenproblem by QL (opts.eig = kQl; Jacobi when QL does not converge) or by the Jacobi.
// r9: with opts.fp32 the iterations start in FP32 (C1) and hand over to FP64 (C2); H, the eigensolver and the residual sums are
// FP64 in both phases.  Deterministic (fixed splitmix64 start).  Stops when every top-r Ritz residual is <= opts.rel_tol * theta_0,
// or (opts.angle_tol > 0, FP64 phase) when the top-r Ritz subspace moved by <= opts.angle_tol since the previous FP64
// Rayleigh-Ritz step.  Returns false (out_vecs undefined) when it does not converge in opts.max_iters or C is zero; the caller then
// takes the Jacobi path.  out_vecs [D, r] row-major, descending, unoriented.  r8's solve is opts.fp32 = false; r7's is that with
// {eig kJacobi, rr_every 1, block_pad 8, angle_tol 0}; r6's is r7's on the scalar path at rel_tol 1e-9.
inline bool lsa_topr_subspace_cpu(const double* C, int D, int r, double* out_vecs, double* out_vals = nullptr,
                                  LsaSubspaceStats* stats = nullptr, const LsaSolveOpts& opts = LsaSolveOpts{}) {
    // k <= 64 is clamped here (OMP #2 review), not only by the caller.
    const int k = lsa_block_size(D, r, opts.block_pad);
    if (r < 1 || r > k) {
        if (stats) *stats = LsaSubspaceStats{};
        return false;
    }
    const double rel_tol = opts.rel_tol;
    const int max_iters = std::max(1, opts.max_iters);
    const int rr_every = std::max(1, opts.rr_every);
    const bool simd = opts.simd && lsa_cpu_has_avx2_fma();
    using clk = std::chrono::steady_clock;
    const bool timed = stats != nullptr;
    clk::time_point tp{};
    auto lap = [&](double& acc) {   // adds the time since tp to acc and restarts tp
        if (!timed) return;
        const clk::time_point now = clk::now();
        acc += std::chrono::duration<double, std::milli>(now - tp).count();
        tp = now;
    };
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&seed]() {   // splitmix64 -> [-0.5, 0.5)
        uint64_t z = (seed += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return (double) ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
    };
    LsaSubspaceStats st;
    st.simd = simd;
    st.block = k;
    st.eig = opts.eig == LsaEig::kJacobi ? 1 : 0;
    std::vector<int> order((size_t) k);
    std::vector<double> H((size_t) k * k), W((size_t) k * k), rr((size_t) r), dvals((size_t) k), ework((size_t) k);
    const bool use_angle = opts.angle_tol > 0.0;
    std::vector<double> Xpt(use_angle ? (size_t) r * D : 0), O(use_angle ? (size_t) r * r : 0);   // previous top-r X^T, overlap
    bool have_prev = false;
    LsaBlockBufs<double> bd;
    LsaBlockBufs<float> bf;
    std::vector<float> Cf;                 // C1: the FP32 copy of C (256 KiB at D = 256)
    std::vector<double> Hq, Hz;            // C1: Q^T and Z promoted to FP64 for H
    bool phase32 = opts.fp32;
    if (phase32) {
        bf.init(D, k);
        Cf.resize((size_t) D * (size_t) D);
        for (size_t i = 0; i < Cf.size(); ++i) Cf[i] = (float) C[i];
        Hq.resize((size_t) k * D);
        Hz.resize((size_t) D * k);
        for (float& x : bf.Q) x = (float) rnd();
    } else {
        bd.init(D, k);
        for (double& x : bd.Q) x = rnd();
    }
    double best_res = 1e300;               // C2 stall test (FP32 phase)
    int stall = 0;

    // One iteration on block b with the covariance CT of the same precision.  Returns -1 failure (a column collapsed three
    // times, or C == 0), 0 continue, 1 converged (out_vecs / out_vals written), 2 FP32 -> FP64 hand-off.
    auto step = [&](auto& b, const auto* CT, int it) -> int {
        using T = typename std::remove_reference_t<decltype(b.Q)>::value_type;
        constexpr bool f32 = std::is_same_v<T, float>;
        if (timed) tp = clk::now();
        // 1. Orthonormalize Q's columns: two-pass MGS on the rows of Qt = Q^T; a collapsed column is reseeded (3 tries).
        for (int d = 0; d < D; ++d)
            for (int j = 0; j < k; ++j) b.Qt[(size_t) j * D + d] = b.Q[(size_t) d * k + j];
        for (int j = 0; j < k; ++j) {
            bool ok = false;
            for (int attempt = 0; attempt < 3 && !ok; ++attempt) {
                ok = lsa_orth_row_t(simd, b.Qt.data(), D, j);
                if (!ok) {
                    T* qj = b.Qt.data() + (size_t) j * D;
                    for (int d = 0; d < D; ++d) qj[d] = (T) rnd();
                }
            }
            if (!ok) return -1;
        }
        for (int d = 0; d < D; ++d)
            for (int j = 0; j < k; ++j) b.Q[(size_t) d * k + j] = b.Qt[(size_t) j * D + d];
        lap(st.ms_orth);
        // 2. Z = C Q.
        lsa_gemm_t(simd, CT, D, b.Q.data(), k, b.Z.data(), k, D, D, k);
        lap(st.ms_cq);
        st.iters = it;
        if (f32) ++st.fp32_iters;
        else ++st.fp64_iters;
        if (it % rr_every != 0) {   // A4 plain step: the next block is C Q; no Rayleigh-Ritz, no convergence check
            b.Q.swap(b.Z);
            return 0;
        }
        // 3. Rayleigh-Ritz in FP64: H = Q^T Z (symmetrized), H = W diag(theta) W^T, sorted descending.
        if constexpr (f32) {
            for (size_t i = 0; i < b.Qt.size(); ++i) Hq[i] = (double) b.Qt[i];
            for (size_t i = 0; i < b.Z.size(); ++i) Hz[i] = (double) b.Z[i];
            lsa_gemm(simd, Hq.data(), D, Hz.data(), k, H.data(), k, k, D, k);
        } else {
            lsa_gemm(simd, b.Qt.data(), D, b.Z.data(), k, H.data(), k, k, D, k);
        }
        double hscale = 0.0;
        for (int a = 0; a < k; ++a) {
            for (int c = a + 1; c < k; ++c) {
                const double m = 0.5 * (H[(size_t) a * k + c] + H[(size_t) c * k + a]);
                H[(size_t) a * k + c] = m;
                H[(size_t) c * k + a] = m;
            }
            hscale = std::max(hscale, std::fabs(H[(size_t) a * k + a]));
        }
        if (!(hscale > 0.0)) return -1;   // C == 0 (or NaN): no direction to prefer
        lap(st.ms_h);
        bool eig_ok = false;
        if (opts.eig == LsaEig::kQl) {   // B1: H is read, not modified; its diagonal then takes the eigenvalues
            int qi = 0;
            eig_ok = lsa_symeig_ql_cpu(H.data(), W.data(), dvals.data(), ework.data(), k, &qi);
            st.ql_iters += qi;
            if (eig_ok) {
                for (int a = 0; a < k; ++a) H[(size_t) a * k + a] = dvals[(size_t) a];
            } else {
                ++st.ql_fallbacks;
            }
        }
        if (!eig_ok) {
            int sweeps = 0;
            lsa_jacobi_sym_cpu(H.data(), W.data(), k, 60, 1e-15 * hscale, 1e-14 * hscale, &sweeps);
            st.jacobi_sweeps += sweeps;
        }
        ++st.rr_steps;
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int c) { return H[(size_t) a * k + a] > H[(size_t) c * k + c] || (H[(size_t) a * k + a] == H[(size_t) c * k + c] && a < c); });
        lap(st.ms_jacobi);
        // 4. Ritz vectors X = Q Wp, and C X = Z Wp into Q (Q is not read again this step); Wp = W's columns in descending theta
        //    order, in the block's precision.
        const double theta0 = H[(size_t) order[0] * k + order[0]];
        for (int a = 0; a < k; ++a)
            for (int j = 0; j < k; ++j) b.Wp[(size_t) a * k + j] = (T) W[(size_t) a * k + order[(size_t) j]];
        lsa_gemm_t(simd, b.Q.data(), k, b.Wp.data(), k, b.X.data(), k, D, k, k);
        lsa_gemm_t(simd, b.Z.data(), k, b.Wp.data(), k, b.Q.data(), k, D, k, k);
        std::fill(rr.begin(), rr.end(), 0.0);
        for (int d = 0; d < D; ++d) {
            const T* xd = b.X.data() + (size_t) d * k;
            const T* yd = b.Q.data() + (size_t) d * k;
            for (int j = 0; j < r; ++j) {
                const double e = (double) yd[j] - H[(size_t) order[(size_t) j] * k + order[(size_t) j]] * (double) xd[j];
                rr[(size_t) j] += e * e;
            }
        }
        double max_res = 0.0;
        for (int j = 0; j < r; ++j) max_res = std::max(max_res, std::sqrt(rr[(size_t) j]));
        st.max_rel_res = theta0 > 0.0 ? max_res / theta0 : 0.0;
        double angle = -1.0;   // B3: subspace moved since the previous FP64 Rayleigh-Ritz step (-1 = not measured)
        if constexpr (!f32) {
            if (use_angle) {
                if (have_prev) {   // O = X_prev^T X over the top-r columns of X; angle = sqrt(r - ||O||_F^2)
                    lsa_gemm(simd, Xpt.data(), D, b.X.data(), k, O.data(), r, r, D, r);
                    double fro = 0.0;
                    for (double x : O) fro += x * x;
                    angle = std::sqrt(std::max(0.0, (double) r - fro));
                    st.last_angle = angle;
                }
                for (int d = 0; d < D; ++d)
                    for (int j = 0; j < r; ++j) Xpt[(size_t) j * D + d] = b.X[(size_t) d * k + j];
                have_prev = true;
            }
        }
        const bool by_res = theta0 > 0.0 && max_res <= rel_tol * theta0;
        const bool by_angle = theta0 > 0.0 && angle >= 0.0 && angle <= opts.angle_tol;
        int ret = 0;
        if (by_res || by_angle) {
            st.converged = true;
            st.stopped_by_angle = by_angle && !by_res;
            if (f32) st.handoff = 3;
            for (int d = 0; d < D; ++d)
                for (int j = 0; j < r; ++j) out_vecs[(size_t) d * (size_t) r + (size_t) j] = (double) b.X[(size_t) d * k + j];
            if (out_vals)
                for (int j = 0; j < r; ++j) out_vals[j] = H[(size_t) order[(size_t) j] * k + order[(size_t) j]];
            ret = 1;
        } else if constexpr (f32) {   // C2: hand over at fp32_handoff, or after 3 Rayleigh-Ritz steps without a 10 % gain
            const double rel = st.max_rel_res;
            if (theta0 > 0.0 && rel <= opts.fp32_handoff) {
                st.handoff = 1;
                ret = 2;
            } else if (rel < 0.9 * best_res) {
                best_res = rel;
                stall = 0;
            } else if (++stall >= 3) {
                st.handoff = 2;
                ret = 2;
            }
            if (ret == 2) st.handoff_res = rel;
        }
        lap(st.ms_ritz);
        return ret;
    };

    for (int it = 1; it <= max_iters; ++it) {
        const int rc = phase32 ? step(bf, (const float*) Cf.data(), it) : step(bd, C, it);
        if (rc < 0) {
            if (stats) *stats = st;
            return false;
        }
        if (rc == 1) break;
        if (rc == 2) {   // C2: promote the next block (Q holds C X after the Rayleigh-Ritz step) to FP64 and continue there
            bd.init(D, k);
            for (size_t i = 0; i < bf.Q.size(); ++i) bd.Q[i] = (double) bf.Q[i];
            phase32 = false;
        }
    }
    if (stats) *stats = st;
    return st.converged;
}

// Orient each column so its largest-|.| entry is positive (r5 rule: the first such entry wins) and store FP16 P [D, r].
inline void lsa_orient_store_f16_cpu(const double* vecs, int D, int r, uint16_t* out_p_f16) {
    for (int j = 0; j < r; ++j) {
        int best_d = 0;
        double best_abs = -1.0;
        for (int d = 0; d < D; ++d) {
            const double av = std::fabs(vecs[(size_t) d * (size_t) r + (size_t) j]);
            if (av > best_abs) { best_abs = av; best_d = d; }
        }
        const double sgn = vecs[(size_t) best_d * (size_t) r + (size_t) j] < 0.0 ? -1.0 : 1.0;
        for (int d = 0; d < D; ++d)
            out_p_f16[(size_t) d * (size_t) r + (size_t) j] = lsa_f32_to_f16_cpu((float) (vecs[(size_t) d * (size_t) r + (size_t) j] * sgn));
    }
}

// Fits FP16 mean_k [D] and the oriented top-r FP16 basis P [D, r] row-major from the device sums.
// use_jacobi = true forces the r5 path (reference / A-B).  stats (optional) reports the subspace solve; opts (r7) sets
// its tolerance, Rayleigh-Ritz cadence and kernel path.
inline void lsa_fit_pca_basis_cpu(const float* sum_k, const float* sum_kkt, int n_tokens, int D, int rank,
                                  uint16_t* out_mean_f16, uint16_t* out_p_f16,
                                  LsaSubspaceStats* stats = nullptr, bool* used_jacobi = nullptr, bool use_jacobi = false,
                                  const LsaSolveOpts& opts = LsaSolveOpts{}) {
    const int r = std::max(1, std::min(rank, D));
    std::vector<double> mean((size_t) D), C((size_t) D * (size_t) D);
    lsa_cov_from_sums_cpu(sum_k, sum_kkt, n_tokens, D, mean.data(), C.data());
    for (int i = 0; i < D; ++i) out_mean_f16[i] = lsa_f32_to_f16_cpu((float) mean[(size_t) i]);
    if (used_jacobi) *used_jacobi = false;
    if (n_tokens <= 1) {
        std::memset(out_p_f16, 0, (size_t) D * (size_t) r * sizeof(uint16_t));
        for (int j = 0; j < r; ++j) out_p_f16[(size_t) j * (size_t) r + (size_t) j] = lsa_f32_to_f16_cpu(1.0f);
        return;
    }
    std::vector<double> vecs((size_t) D * (size_t) r);
    if (use_jacobi || r + 8 > 64 || !lsa_topr_subspace_cpu(C.data(), D, r, vecs.data(), nullptr, stats, opts)) {
        if (used_jacobi) *used_jacobi = true;
        lsa_topr_jacobi_cpu(C.data(), D, r, vecs.data());
    }
    lsa_orient_store_f16_cpu(vecs.data(), D, r, out_p_f16);
}

// r7 (A5): fits n_heads independent KV heads.  Head h reads sum_k + h*D and sum_kkt + h*D*D and writes only
// out_mean_f16 + h*D, out_p_f16 + h*D*r, stats[h] and used_jacobi[h] (both arrays optional), so the output is
// bit-identical for any n_threads.  Head h runs on thread h % nt, nt = min(n_threads, n_heads); thread 0 is the caller.
// n_threads <= 1 is r6's loop.  A thread that cannot start runs its heads on the calling thread.  An exception in any
// head is rethrown here after every thread has joined.
inline void lsa_fit_pca_heads_cpu(const float* sum_k, const float* sum_kkt, int n_tokens, int n_heads, int D, int rank,
                                  uint16_t* out_mean_f16, uint16_t* out_p_f16, LsaSubspaceStats* stats,
                                  bool* used_jacobi, bool use_jacobi, const LsaSolveOpts& opts, int n_threads) {
    if (n_heads <= 0) return;
    const int r = std::max(1, std::min(rank, D));
    const int nt = std::max(1, std::min(n_threads, n_heads));
    std::vector<std::exception_ptr> errs((size_t) nt);
    auto work = [&](int t) {
        try {
            for (int h = t; h < n_heads; h += nt)
                lsa_fit_pca_basis_cpu(sum_k + (size_t) h * (size_t) D, sum_kkt + (size_t) h * (size_t) D * (size_t) D,
                                      n_tokens, D, rank, out_mean_f16 + (size_t) h * (size_t) D,
                                      out_p_f16 + (size_t) h * (size_t) D * (size_t) r, stats ? stats + h : nullptr,
                                      used_jacobi ? used_jacobi + h : nullptr, use_jacobi, opts);
        } catch (...) {
            errs[(size_t) t] = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    std::vector<int> on_caller;
    pool.reserve((size_t) nt);
    on_caller.reserve((size_t) nt);
    for (int t = 1; t < nt; ++t) {
        try {
            pool.emplace_back(work, t);
        } catch (...) {   // std::system_error: no thread; its heads run below
            on_caller.push_back(t);
        }
    }
    work(0);
    for (int t : on_caller) work(t);
    for (std::thread& th : pool) th.join();
    for (const std::exception_ptr& e : errs)
        if (e) std::rethrow_exception(e);
}

#endif  // HARO_LSA_HOST_FIT

// ---- SealKV q3 append / seal / gather CUDA entry points ----

void kv_append_sealkv_q3_steps(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                               uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                               const int32_t* step, int step_stride, int n_steps,
                               const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                               const KvHostPools* host = nullptr,
                               const uint16_t* lsa_P = nullptr, const uint16_t* lsa_mean_k = nullptr,
                               uint16_t* lsa_z_mu = nullptr, int lsa_rank = 0,
                               uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

void kv_append_sealkv_q3_step(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                              uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                              const int32_t* step, const float* kcur, const float* vcur,
                              const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                              const uint16_t* lsa_P = nullptr, const uint16_t* lsa_mean_k = nullptr,
                              uint16_t* lsa_z_mu = nullptr, int lsa_rank = 0,
                              uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

// Deferred-Commit SealKV B=64 for sealkv_q3 (stage-only during speculative verify; commit-only seal on accept).
void kv_stage_sealkv_q3_steps(uint8_t* k_q3, uint8_t* v_q3, const uint16_t* k_mu, const uint16_t* v_mu,
                              uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                              const int32_t* step, int step_stride, int n_steps,
                              const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                              const KvHostPools* host = nullptr);

void kv_commit_sealkv_q3_steps(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                               const uint16_t* stage_k, const uint16_t* stage_v, const int32_t* page_table,
                               const int32_t* step, int step_stride, int n_steps,
                               const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                               const uint16_t* lsa_P = nullptr, const uint16_t* lsa_mean_k = nullptr,
                               uint16_t* lsa_z_mu = nullptr, int lsa_rank = 0,
                               uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

void kv_append_sealkv_q3_batch(uint8_t* k_q3, uint8_t* v_q3, uint16_t* k_mu, uint16_t* v_mu,
                               uint16_t* stage_k, uint16_t* stage_v, const int32_t* page_table,
                               int64_t pos0, int64_t T, const float* K, const float* V,
                               const QsaShapes& s, void* stream,
                               const KvHostPools* host = nullptr, const KvHostPools* stage_pool = nullptr,
                               const uint16_t* lsa_P = nullptr, const uint16_t* lsa_mean_k = nullptr,
                               uint16_t* lsa_z_mu = nullptr, int lsa_rank = 0,
                               uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

void kv_gather_sealkv_q3_step(const uint8_t* k_q3, const uint8_t* v_q3, const uint16_t* k_mu, const uint16_t* v_mu,
                              const int32_t* page_table, const int32_t* ids, const int32_t* step,
                              int64_t max_ids, const QsaShapes& s,
                              uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

// ---- LSA-PCA rank=32 FP16 index update, calibration, and cell selection ----

void lsa_cov_accum_cuda(const float* K, int64_t M, int n_kv_heads, int head_dim,
                        float* sum_k, float* sum_kkt, void* stream);

void lsa_project_pages_from_mu_cuda(const uint16_t* k_mu, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                    uint16_t* lsa_z_mu, int64_t pg0, int64_t n_pages,
                                    int n_kv_heads, int head_dim, int rank, void* stream,
                                    uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

void lsa_update_nonseal_batch_cuda(const float* K, int64_t pos0, int64_t T,
                                   uint16_t* open_k, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                   uint16_t* lsa_z_mu, const QsaShapes& s, int rank, void* stream,
                                   uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

void lsa_update_nonseal_steps_cuda(const float* kcur, const int32_t* step, int step_stride, int n_steps,
                                   uint16_t* open_k, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                   uint16_t* lsa_z_mu, const QsaShapes& s, int rank, void* stream,
                                   uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

/// Deferred-Commit SealKV B=64: stage speculative K rows into `open_k` without projecting `lsa_z_mu`.
void lsa_stage_nonseal_steps_cuda(const float* kcur, const int32_t* step, int step_stride, int n_steps,
                                  uint16_t* open_k, const QsaShapes& s, int rank, void* stream);

void lsa_commit_nonseal_steps_cuda(const int32_t* step, int step_stride, int n_steps,
                                   const uint16_t* open_k, const uint16_t* lsa_P, const uint16_t* lsa_mean_k,
                                   uint16_t* lsa_z_mu, const QsaShapes& s, int rank, void* stream,
                                   uint32_t* lsa_b1_codes = nullptr, uint16_t* lsa_b1_norms = nullptr);

/// Batched Multi-Slot Conditional LSA Non-Seal Commit (1 launch per QSA layer for up to 32 distinct slots).
inline constexpr int kLsaCommitMaxSlots = 48;
struct LsaCommitSlotBatch {
    const uint16_t* open_k[kLsaCommitMaxSlots] = {};
    const uint16_t* lsa_P[kLsaCommitMaxSlots] = {};
    const uint16_t* lsa_mean_k[kLsaCommitMaxSlots] = {};
    uint16_t* lsa_z_mu[kLsaCommitMaxSlots] = {};
    uint32_t* lsa_b1_codes[kLsaCommitMaxSlots] = {};
    uint16_t* lsa_b1_norms[kLsaCommitMaxSlots] = {};
    int n = 0;
};
void lsa_commit_nonseal_slots_cuda(const LsaCommitSlotBatch& batch,
                                   const int32_t* step, int step_stride,
                                   const QsaShapes& s, int rank, void* stream);

// CUDA-graph-capturable LSA-PCA rank=32 FP16 page scorer + top-K selector -> ascending cell IDs[0..width-1].
// When `scores_scratch != nullptr` and `scores_stride >= max_pages` (and HARO_LSA_SPLITP != 0, default on),
// runs exact two-stage Split-P parallel scoring across all SMs + warp-ballot exact top-K selection (0.00 MiB
// extra VRAM by reusing verifier/layer score scratch; 100% bit-exact tie-break parity with legacy 1-CTA kernel).
// : When `HARO_B1_KV=1` or `HARO_LSA_B1_PREFILTER=1` and `lsa_b1_codes`/`lsa_b1_norms` are non-null,
// runs two-stage sm_80+/sm_89 1-bit Binary Tensor Core (m16n8k256.xor.popc) + FWHT-256 coarse pre-filter -> exact LSA-32 re-rank.
void lsa_select_cells_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                           const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                           const QsaShapes& s, int rank, int32_t* ids, void* stream,
                           float* scores_scratch = nullptr, int64_t scores_stride = 0,
                           const uint32_t* lsa_b1_codes = nullptr, const uint16_t* lsa_b1_norms = nullptr);

/// Batched Multi-Slot LSA-32 Selector: selects cells for up to 32 rows from distinct slots in 3 batched launches
/// per QSA layer instead of up to 96 serial launches (100% bit-exact to per-slot lsa_select_cells_splitp_cuda).
inline constexpr int kLsaMaxBatchSlots = 48;
struct LsaSlotPools {
    const uint16_t* lsa_P[kLsaMaxBatchSlots] = {};
    const uint16_t* lsa_z_mu[kLsaMaxBatchSlots] = {};
    int n = 0;
};
bool lsa_select_cells_slots_cuda(const float* qcur, const LsaSlotPools& pools,
                                 const int32_t* steps, int64_t max_pages, int64_t cap,
                                 const QsaShapes& s, int rank,
                                 float* scores_scratch, int64_t scores_stride,
                                 int32_t* ids, void* stream);

// standalone sm_86 b1 TC entry points (for unit parity, Top-32 recall, and 1M-key 0.1885ms benchmark).
void b1_fwht256_pack_b1_cuda(const float* src_f32, uint32_t* dst_b1, uint16_t* dst_norm,
                                int64_t n_rows, void* stream);
void b1_tc_hamming_d256_cuda(const uint32_t* q_b1_16x8, const uint32_t* k_b1_nx8,
                                   int32_t* dist_16xn, int64_t n_keys, void* stream);
void lsa_select_cells_b1_prefilter_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                                        const uint32_t* lsa_b1_codes, const uint16_t* lsa_b1_norms,
                                        const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                                        const QsaShapes& s, int rank, float* scores_scratch, int64_t scores_stride,
                                        int32_t* ids, void* stream);

// Direct entry points for standalone CUDA parity & microbenchmark verification.
void lsa_select_cells_legacy_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                                  const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                                  const QsaShapes& s, int rank, int32_t* ids, void* stream);

void lsa_select_cells_splitp_cuda(const float* qcur, const uint16_t* lsa_P, const uint16_t* lsa_z_mu,
                                  const int32_t* steps, int64_t nq, int64_t max_pages, int64_t cap,
                                  const QsaShapes& s, int rank, float* scores_scratch, int64_t scores_stride,
                                  int32_t* ids, void* stream);

// ----: GPU-resident LSA-PCA fit (HARO_LSA_GPU_SOLVE=1, default on in prefill) ----
// The covariance sums never leave the GPU.  lsa_fit_pca_gpu_cuda launches two kernels on `stream`:
//   1. C = sym(sum_kkt) / n - mean mean^T per head, in double with the CPU's operations in the CPU's order (lsa_cov_from_sums_cpu),
//      stored as FP32 (bit-identical to the CPU FP32 copy of C), and the FP16 mean_k (bit-identical to lsa_fit_pca_basis_cpu's);
//   2. one CTA of 512 threads per KV head runs the whole FP32 subspace iteration with Q [256, k] in shared memory: two-pass
//      classical Gram-Schmidt, Z = C Q (C read from L2), Rayleigh-Ritz every rr_every-th iteration with H = Q^T Z and a parallel
//      cyclic Jacobi of the k x k H (k / 2 disjoint rotations per round), the Ritz rotation, the residual test, then the
//      orientation (largest |entry| positive, first on ties) and the FP16 store of P [256, r].
// Deterministic: fixed operation order, fixed reductions, no atomics, so repeat runs are bit-identical on one GPU and binary.
// The start block is the CPU solver's splitmix64 stream, so iteration 1 starts from the same Q as lsa_topr_subspace_cpu's FP32
// phase.  A head writes its P only when it converged (status 1, or 3 when a stall is accepted by accept_tol); the caller fits
// every other head on the CPU (lsa_fit_pca_basis_cpu) from its read-back sums.  Not available (returns false, launches nothing)
// unless head_dim == 256, k is 40, 48 or 56, 1 <= rank <= min(k, kLsaMaxRank), n_tokens > 1 and the device gives the CTA
// lsa_gpu_smem_bytes(k) of shared memory.

struct LsaGpuParams {
    float rel_tol = 1e-6f;       ///< stop when every top-r Ritz residual <= rel_tol * theta_0 (as the CPU solve)
    int max_iters = 200;         ///< iterations (plain and Rayleigh-Ritz)
    int rr_every = 4;            ///< Rayleigh-Ritz + convergence check on every n-th iteration (GPU default 4; 2)
    int block_k = 48;            ///< block size k (40, 48 or 56)
    int stall_steps = 3;         ///< stop as stalled after this many Rayleigh-Ritz steps without a 10 % residual gain (r9's C2 rule)
    float accept_tol = 0.0f;     ///< > 0: a stalled head whose relative residual is <= accept_tol is accepted (status 3); 0 = never
    int jac_max_sweeps = 15;     ///< k x k Jacobi sweeps per Rayleigh-Ritz step
    float jac_skip_rel = 1e-8f;  ///< a pair rotates only when |h_ij| > jac_skip_rel * hscale (hscale = max |h_ii|)
    float jac_stop_rel = 2e-7f;  ///< the Jacobi stops when max_{i != j} |h_ij| <= jac_stop_rel * hscale (FP32: about 3 ulp)
    //
    int coop = 1;                ///< 1: the multi-CTA cooperative solve when the build and the device allow it; 0:'s one-CTA kernel
    float jac1_stop_rel = 5e-7f; ///< one-sided Jacobi: a column pair rotates while |a_i . a_j| > jac1_stop_rel * |a_i| |a_j|;
                                 ///< a sweep with no such pair ends it (at most jac_max_sweeps sweeps).  Unused from on.
    // two-sided Jacobi on H (multi-CTA kernel).  A pair rotates while |h_ij| > rel * sqrt(|h_ii h_jj|); a sweep without a
    // rotation ends it.  "Full" (jac2_full_rel, at most jac_max_sweeps sweeps) once the head's last Ritz residual is
    // <= full_near * rel_tol; "capped" (jac2_cap_rel, at most jac_cap_sweeps sweeps) before that, and on the first Rayleigh-Ritz step.
    float jac2_full_rel = 2e-7f;
    float jac2_cap_rel = 1e-5f;
    int jac_cap_sweeps = 2;
    float full_near = 100.0f;
    //
    int adaptive_rr = 1;         ///< 1: after each Rayleigh-Ritz step, the next one at the iteration the residual rate predicts it
                                 ///< reaches rel_tol (at most rr_max_gap later; after the first, rr_every / 2 >= 2 later); 0: every rr_every
    int rr_max_gap = 8;          ///< the longest gap between two Rayleigh-Ritz steps of a head under adaptive_rr
    //
    int orth_fused = 1;          ///< 1: fused equilibration + register diagonal-block Cholesky (bit-identical to 0); 0:'s passes
};

struct LsaGpuStat {              ///< one per head, written by the solve kernel
    int status = -2;             ///< 1 converged, 3 stall accepted (accept_tol), 2 stalled, 0 max_iters, -1 failed (C = 0, NaN,
                                 ///< a column that collapsed 3 times), -2 not run
    int iters = 0;
    int rr_steps = 0;
    int jac_sweeps = 0;          ///< k x k Jacobi sweeps summed over the Rayleigh-Ritz steps
    int reseeds = 0;             ///< collapsed columns reseeded
    int block = 0;               ///< k
    float max_rel_res = -1.0f;   ///< max_j ||C x_j - theta_j x_j|| / theta_0 over the top r at the last Rayleigh-Ritz step
    float theta0 = 0.0f;
    unsigned long long ns_orth = 0, ns_cq = 0, ns_h = 0, ns_eig = 0, ns_ritz = 0;   ///< %globaltimer sums (0 on HIP)
    //
    int mode = 0;                ///< 1 one-CTA kernel, 2 multi-CTA cooperative kernel
    int ctas = 0;                ///< CTAs that worked on this head
    int chol_shifts = 0;         ///< Cholesky steps that needed a diagonal shift (a breakdown at shift 0)
    //
    int rr_capped = 0;           ///< Rayleigh-Ritz steps whose Jacobi was capped (jac_cap_sweeps, jac2_cap_rel)
    //
    unsigned long long ns_chol = 0;   ///< the Cholesky part of ns_orth (G load, equilibration, blocked Cholesky with its retries)
    int sparse_sweeps = 0;       ///< Jacobi sweeps run as greedy rounds over the significant pairs (the rest: cyclic round-robin)
    int jac_rounds = 0;          ///< Jacobi rounds that rotated at least one pair (rounds with none cost one barrier)
};

// multi-CTA solve: CTAs per head, rows per CTA, the largest head count of one launch; the token splits of the sums kernel.
inline constexpr int kLsaCoopCtas = 32;
inline constexpr int kLsaCoopRows = 8;            // 256 / kLsaCoopCtas
inline constexpr int kLsaCoopMaxHeads = 8;
inline constexpr int kLsaSumsSplit = 16;           // (: 8)
inline constexpr int kLsaGpuDefaultRrEvery = 4;     // the GPU fit's Rayleigh-Ritz cadence unless HARO_LSA_RR_EVERY is set

inline bool lsa_gpu_block_supported(int head_dim, int rank, int block_k) {
    return head_dim == 256 && (block_k == 40 || block_k == 48 || block_k == 56) && rank >= 1 && rank <= block_k && rank <= kLsaMaxRank;
}
/// Floats of device scratch per head.'s kernel: C (FP32) [D, D] then Z [D, k].'s kernel: Q [D, k], the per-CTA partial
/// Gram sums [kLsaCoopCtas][2 k k], their reduction [2 k k] and the per-CTA residual / orientation words [kLsaCoopCtas][4 k + 4].
/// One head's region holds either (the larger of the two).
inline size_t lsa_gpu_scratch_floats(int head_dim, int block_k) {
    const size_t D = (size_t) head_dim, k = (size_t) block_k, nb = (size_t) kLsaCoopCtas;
    const size_t r_10 = D * D + D * k;
    const size_t r_11 = D * k + nb * 2u * k * k + 2u * k * k + nb * (4u * k + 4u);
    return r_10 > r_11 ? r_10 : r_11;
}
/// floats in front of the head regions (the grid barrier words).
inline constexpr size_t kLsaGpuScratchHeader = 64;
/// offset (floats) of the split sums kernel's partials [kLsaSumsSplit][n_heads * D + n_heads * D * D] in the scratch.
inline size_t lsa_gpu_split_offset(int head_dim, int block_k, int n_heads) {
    return kLsaGpuScratchHeader + (size_t) n_heads * lsa_gpu_scratch_floats(head_dim, block_k);
}
/// the whole scratch of lsa_fit_pca_gpu_cuda and lsa_cov_accum_split_cuda for n_heads heads (floats).
inline size_t lsa_gpu_scratch_total_floats(int head_dim, int block_k, int n_heads) {
    const size_t D = (size_t) head_dim;
    return lsa_gpu_split_offset(head_dim, block_k, n_heads) + (size_t) kLsaSumsSplit * (size_t) n_heads * (D + D * D);
}
/// Dynamic shared memory of the solve CTA (D = 256): Q [D, k + 1], H and V [k, k + 1], reductions, the sort and the rotations.
inline size_t lsa_gpu_smem_bytes(int block_k) {
    const size_t k = (size_t) block_k, nw = 16;
    return 4u * (256u * (k + 1) + 2u * k * (k + 1) + 2u * nw * k + 4u * k + 2u * (k / 2) * 2u + 8u);
}

/// the PCA fit of n_heads KV heads on the GPU (see above).  sum_k [n_heads, D], sum_kkt [n_heads, D, D] (device, FP32,
/// from lsa_cov_accum_cuda or lsa_cov_accum_split_cuda); scratch: lsa_gpu_scratch_total_floats(D, k, n_heads) floats; out_mean_f16 [n_heads, D] and out_p_f16
/// [n_heads, D, rank] (device; P is written only for heads with status 1 or 3); stats_dev [n_heads] (device); out_x_f32 (optional,
/// device, [n_heads, D, rank]): the oriented FP32 basis before the FP16 store (unit tests).  Returns false when the arguments are
/// not supported (nothing launched) or the solve kernel was refused (shared memory, launch error; the CUDA error is cleared and
/// printed; out_mean_f16 may already be written); the caller then fits every head on the CPU, which rewrites mean_k and P.
bool lsa_fit_pca_gpu_cuda(const float* sum_k, const float* sum_kkt, int n_tokens, int n_heads, int head_dim, int rank,
                          const LsaGpuParams& prm, float* scratch, uint16_t* out_mean_f16, uint16_t* out_p_f16,
                          LsaGpuStat* stats_dev, float* out_x_f32, void* stream);

/// the covariance sums with the tokens split over kLsaSumsSplit groups of CTAs, each group writing its own partial sums
/// into `partial` (: 64 x 64 register tiles of the upper triangle only, mirrored) (kLsaSumsSplit * (n_kv_heads * D + n_kv_heads * D * D) floats, e.g. scratch +
/// lsa_gpu_split_offset(...)), then a second kernel adds the groups in group order into sum_k / sum_kkt (overwritten, no memset
/// needed).  Deterministic; not bit-identical to lsa_cov_accum_cuda (a different summation order).  head_dim 256 only.
void lsa_cov_accum_split_cuda(const float* K, int64_t M, int n_kv_heads, int head_dim, float* sum_k, float* sum_kkt, float* partial,
                              void* stream);

/// true when this build has the multi-CTA cooperative solve (CUDA builds; false on HIP).
bool lsa_gpu_coop_built();

}  // namespace haro::kernels

// engine/src/inkling2/cuda/ink_sampled_verify.cuh - Exact On-GPU Full-Vocab Leviathan Rejection Sampler (C1 & C2..C64)
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace haro::ink {

__device__ __forceinline__ uint64_t ink_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double ink_u64_to_u01(uint64_t x) {
    return (double)(x >> 11) * (1.0 / 9007199254740992.0); // 2^-53, uniform in [0, 1)
}

// One 256-thread block per verify row m in [0..M-1].
// Supports:
//   - temps[m] <= 0.0f : exact greedy argmax (lowest id on tie)
//   - temps[m] >  0.0f : exact full-vocab (top_k=0, top_p=1.0) softmax + optional min_p + Leviathan rejection sampling
//   - optional single-token logit bias (bias_tok_ids[m] >= 0 adds bias_vals[m] to that token's logit before sampling)
// Writes out_tok[m], out_acc[m] (1 if draft_toks[m] >= 0 accepted else 0), out_finite[m] (1 if all logits finite else 0).
__global__ void __launch_bounds__(256) k_ink_verify_sampled_rows(
    const float* __restrict__ logits,
    int V,
    const int32_t* __restrict__ draft_toks,
    const float* __restrict__ temps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ offs,
    const int32_t* __restrict__ bias_tok_ids,
    const float* __restrict__ bias_vals,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_acc,
    int32_t* __restrict__ out_finite,
    int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* lg = logits + (size_t)m * (size_t)V;
    const int32_t draft_tok = draft_toks ? draft_toks[m] : -1;
    const float T = temps[m];
    const float min_p = min_ps ? min_ps[m] : 0.0f;
    const int32_t btok = bias_tok_ids ? bias_tok_ids[m] : -1;
    const float bval = (btok >= 0 && bias_vals) ? bias_vals[m] : 0.0f;

    auto read_lg = [&](int v) -> float {
        float x = lg[v];
        if (v == btok) x += bval;
        return x;
    };

    // Pass 1: exact max + argmax + finiteness check across full vocab V
    float my_mx = -1e38f;
    int32_t my_id = 0;
    int my_bad = 0;
    for (int v = tid; v < V; v += 256) {
        const float x = read_lg(v);
        if (!isfinite(x)) { my_bad = 1; continue; }
        if (x > my_mx || (x == my_mx && v < my_id)) {
            my_mx = x;
            my_id = v;
        }
    }

    __shared__ float sh_mx[256];
    __shared__ int32_t sh_id[256];
    __shared__ int sh_bad[256];
    __shared__ double sh_z[256];
    __shared__ int sh_win;
    __shared__ double sh_rem;
    __shared__ float sh_gmax;
    __shared__ int32_t sh_gid;

    sh_mx[tid] = my_mx;
    sh_id[tid] = my_id;
    sh_bad[tid] = my_bad;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sh_bad[tid] |= sh_bad[tid + s];
            const float ov = sh_mx[tid + s];
            const int32_t oi = sh_id[tid + s];
            if (ov > sh_mx[tid] || (ov == sh_mx[tid] && oi < sh_id[tid])) {
                sh_mx[tid] = ov;
                sh_id[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (sh_bad[0] != 0) {
        if (tid == 0) {
            out_tok[m] = 0;
            out_acc[m] = 0;
            out_finite[m] = 0;
        }
        return;
    }

    if (tid == 0) {
        sh_gmax = sh_mx[0];
        sh_gid = sh_id[0];
        out_finite[m] = 1;
    }
    __syncthreads();

    if (T <= 0.0f) {
        if (tid == 0) {
            const int32_t best = sh_gid;
            out_tok[m] = best;
            out_acc[m] = (draft_tok >= 0 && best == draft_tok) ? 1 : 0;
        }
        return;
    }

    // Pass 2: exact double-precision partition sum per lane
    const double mx = (double)sh_gmax;
    const double inv_t = 1.0 / (double)T;
    const double min_p_thr = (min_p > 0.0f) ? (mx + (double)T * log((double)min_p)) : -1e300;
    double my_z = 0.0;
    for (int v = tid; v < V; v += 256) {
        const double x = (double)read_lg(v);
        if (x >= min_p_thr) {
            my_z += exp((x - mx) * inv_t);
        }
    }
    sh_z[tid] = my_z;
    __syncthreads();

    if (tid == 0) {
        double Z = 0.0;
        for (int i = 0; i < 256; ++i) Z += sh_z[i];
        double exp_d = 0.0;
        if (draft_tok >= 0 && draft_tok < V) {
            const double xd = (double)read_lg(draft_tok);
            if (xd >= min_p_thr) exp_d = exp((xd - mx) * inv_t);
        }
        const uint64_t h0 = ink_splitmix64(seeds[m] ^ ((offs[m] + (uint64_t)m * 1315423911ULL) * 0x9e3779b97f4a7c15ULL));
        const uint64_t h1 = ink_splitmix64(h0 ^ 0x2545f4914f6cdd1dULL);
        const double u1 = ink_u64_to_u01(h0);
        const double u2 = ink_u64_to_u01(h1);

        sh_win = -1;
        sh_rem = 0.0;
        if (Z <= 0.0) {
            out_tok[m] = sh_gid;
            out_acc[m] = (draft_tok >= 0 && sh_gid == draft_tok) ? 1 : 0;
        } else if (draft_tok >= 0 && exp_d > 0.0 && (u1 * Z < exp_d)) {
            out_tok[m] = draft_tok;
            out_acc[m] = 1;
        } else {
            const double z_rem = Z - exp_d;
            if (z_rem <= 0.0) {
                out_tok[m] = (draft_tok >= 0 && exp_d > 0.0) ? draft_tok : sh_gid;
                out_acc[m] = (draft_tok >= 0 && exp_d > 0.0) ? 1 : 0;
            } else {
                if (draft_tok >= 0 && draft_tok < V && exp_d > 0.0) {
                    const int d_lane = draft_tok & 255;
                    sh_z[d_lane] = fmax(0.0, sh_z[d_lane] - exp_d);
                }
                const double target = u2 * z_rem;
                double pref = 0.0;
                int win = 255;
                double rem = 0.0;
                for (int i = 0; i < 256; ++i) {
                    const double next_p = pref + sh_z[i];
                    if (next_p >= target && sh_z[i] > 0.0) {
                        win = i;
                        rem = target - pref;
                        break;
                    }
                    pref = next_p;
                    if (sh_z[i] > 0.0) {
                        win = i;
                        rem = sh_z[i];
                    }
                }
                sh_win = win;
                sh_rem = rem;
            }
        }
    }
    __syncthreads();

    // Pass 3 (only 1 winning thread, only if rejected): exact residual draw in that lane
    if (tid == sh_win) {
        double c = 0.0;
        int32_t last_valid = sh_gid;
        int32_t chosen = -1;
        for (int v = tid; v < V; v += 256) {
            if (v == draft_tok) continue;
            const double x = (double)read_lg(v);
            if (x < min_p_thr) continue;
            last_valid = v;
            c += exp((x - mx) * inv_t);
            if (c >= sh_rem) {
                chosen = v;
                break;
            }
        }
        out_tok[m] = (chosen >= 0) ? chosen : last_valid;
        out_acc[m] = 0;
    }
}

}  // namespace haro::ink

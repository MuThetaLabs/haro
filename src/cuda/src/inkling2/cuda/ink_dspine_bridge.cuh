// engine/src/inkling2/cuda/ink_dspine_bridge.cuh - Tencent/DSpine Adjacent Causal Injection CUDA Readiness Kernels
// MIT License - Copyright (c) 2026 Strata contributors
//
// Implements the exact Adjacent Causal Injection forward contract audited in cloud-dspine-port-r1/PHASE0-ARCHITECTURE-AUDIT.md:
//   1. normalized = raw / (rms + eps), rms = sqrt(max(mean(raw^2), f32_tiny))
//   2. projected = normalized @ W_read[i].T   ([B, T, C], C = 1024)
//   3. codes = sqrt(C) * projected / (||projected||_2 + eps), with exact anchor override codes[:, 0] = sqrt(C) * codebook[anchor_id]
//   4. [q, s, v] = codes @ [W_gate; W_pred_gate; W_prev].T   ([B, T, 3R], R = 512)
//   5. msg[t] = sigmoid(q[t] + s[t-1] + gate_bias) * v[t-1]  (t >= 1; msg[0] = 0)
//   6. delta = msg @ W_write[i].T   ([B, T, H])
//   7. out = raw + rms * delta * (t > 0)
#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "ink_cuda.cuh"
#include "ink_kernels.cuh"

namespace haro::ink::dspine {

constexpr int kCodeDim  = 1024;
constexpr int kGateRank = 512;

// Compute per-row RMS and normalized activations: norm_out[r, d] = raw[r, d] / (rms[r] + eps).
__global__ void __launch_bounds__(256) k_dspine_rms_normalize(
    const float* __restrict__ raw,
    float* __restrict__ norm_out,
    float* __restrict__ rms_out,
    int R, int H) {
    const int r = blockIdx.x;
    if (r >= R) return;
    const int tid = threadIdx.x;
    const float* src = raw + (size_t)r * H;
    float* dst = norm_out + (size_t)r * H;
    float ss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = src[d];
        ss += v * v;
    }
    __shared__ float sh[32];
    ss = block_sum(ss, sh);
    const float rms = sqrtf(fmaxf(ss / (float)H, 1.17549435e-38f));
    if (tid == 0) rms_out[r] = rms;
    const float inv = 1.0f / (rms + 1e-6f);
    for (int d = tid; d < H; d += 256) dst[d] = src[d] * inv;
}

// Radius-sqrt(C) normalization of projected codes [B*T, C], with exact anchor override on slot t == 0.
__global__ void __launch_bounds__(256) k_dspine_norm_and_anchor_codes(
    float* __restrict__ codes,
    const float* __restrict__ codebook,
    const int32_t* __restrict__ anchor_ids,
    int B, int T, int C) {
    const int row = blockIdx.x;
    if (row >= B * T) return;
    const int tid = threadIdx.x;
    const int b = row / T;
    const int t = row % T;
    const float rad = sqrtf((float)C);
    float* dst = codes + (size_t)row * C;
    if (t == 0 && codebook && anchor_ids) {
        const int32_t aid = anchor_ids[b];
        const float* cb = codebook + (size_t)aid * C;
        for (int c = tid; c < C; c += 256) dst[c] = rad * cb[c];
        return;
    }
    float ss = 0.0f;
    for (int c = tid; c < C; c += 256) {
        const float v = dst[c];
        ss += v * v;
    }
    __shared__ float sh[32];
    ss = block_sum(ss, sh);
    const float scale = rad / (sqrtf(ss) + 1e-6f);
    for (int c = tid; c < C; c += 256) dst[c] *= scale;
}

// Adjacent Causal Injection gate:
// qsv is [B*T, 3*R] with q = [0..R-1], s = [R..2R-1], v = [2R..3R-1].
// msg[b, 0, :] = 0; msg[b, t, r] = sigmoid(q[b,t,r] + s[b,t-1,r] + gate_bias[r]) * v[b,t-1,r].
__global__ void __launch_bounds__(256) k_dspine_adj_inject_gate(
    const float* __restrict__ qsv,
    const float* __restrict__ gate_bias,
    float* __restrict__ msg,
    int B, int T, int R) {
    const int row = blockIdx.x;
    if (row >= B * T) return;
    const int tid = threadIdx.x;
    const int t = row % T;
    float* dst = msg + (size_t)row * R;
    if (t == 0) {
        for (int r = tid; r < R; r += 256) dst[r] = 0.0f;
        return;
    }
    const float* cur_q = qsv + (size_t)row * (3 * R);
    const float* prv_s = qsv + (size_t)(row - 1) * (3 * R) + R;
    const float* prv_v = qsv + (size_t)(row - 1) * (3 * R) + 2 * R;
    for (int r = tid; r < R; r += 256) {
        const float bias = gate_bias ? gate_bias[r] : 0.0f;
        const float g = 1.0f / (1.0f + __expf(-(cur_q[r] + prv_s[r] + bias)));
        dst[r] = g * prv_v[r];
    }
}

// Residual write: out[b, t, d] = raw[b, t, d] + (t > 0 ? rms[b, t] * delta[b, t, d] : 0).
__global__ void __launch_bounds__(256) k_dspine_residual_write(
    const float* __restrict__ raw,
    const float* __restrict__ delta,
    const float* __restrict__ rms,
    float* __restrict__ out,
    int B, int T, int H) {
    const int row = blockIdx.x;
    if (row >= B * T) return;
    const int tid = threadIdx.x;
    const int t = row % T;
    const float* sr = raw + (size_t)row * H;
    const float* sd = delta + (size_t)row * H;
    float* dst = out + (size_t)row * H;
    const float sc = (t > 0) ? rms[row] : 0.0f;
    for (int d = tid; d < H; d += 256) dst[d] = sr[d] + sc * sd[d];
}

// Lightweight GPU-vs-CPU parity self-check for DSpine Adjacent Causal Injection (runs in <1 ms on sm_89).
inline bool selfcheck_dspine_bridge(std::string& err) {
    constexpr int B = 1, T = 8, H = 64, C = 32, R = 16;
    const int N = B * T;
    std::vector<float> h_raw(N * H), h_codes(N * C), h_cb(4 * C), h_qsv(N * 3 * R), h_bias(R), h_delta(N * H);
    for (int i = 0; i < N * H; ++i) { h_raw[i] = std::sin((float)(i + 1) * 0.13f); h_delta[i] = std::cos((float)(i + 3) * 0.07f); }
    for (int i = 0; i < N * C; ++i) h_codes[i] = std::sin((float)(i + 5) * 0.19f);
    for (int i = 0; i < 4 * C; ++i) h_cb[i] = 1.0f / std::sqrt((float)C);
    for (int i = 0; i < N * 3 * R; ++i) h_qsv[i] = std::sin((float)(i + 7) * 0.11f);
    for (int i = 0; i < R; ++i) h_bias[i] = 0.05f * (float)(i - 8);
    int32_t h_aid = 2;

    float *d_raw = dalloc<float>(N * H), *d_norm = dalloc<float>(N * H), *d_rms = dalloc<float>(N);
    float *d_codes = dalloc<float>(N * C), *d_cb = dalloc<float>(4 * C), *d_qsv = dalloc<float>(N * 3 * R);
    float *d_bias = dalloc<float>(R), *d_msg = dalloc<float>(N * R), *d_delta = dalloc<float>(N * H), *d_out = dalloc<float>(N * H);
    int32_t* d_aid = dalloc<int32_t>(1);

    INK_CK(cudaMemcpy(d_raw, h_raw.data(), N * H * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_codes, h_codes.data(), N * C * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_cb, h_cb.data(), 4 * C * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_qsv, h_qsv.data(), N * 3 * R * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_bias, h_bias.data(), R * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_delta, h_delta.data(), N * H * 4, cudaMemcpyHostToDevice));
    INK_CK(cudaMemcpy(d_aid, &h_aid, 4, cudaMemcpyHostToDevice));

    k_dspine_rms_normalize<<<N, 256>>>(d_raw, d_norm, d_rms, N, H);
    k_dspine_norm_and_anchor_codes<<<N, 256>>>(d_codes, d_cb, d_aid, B, T, C);
    k_dspine_adj_inject_gate<<<N, 256>>>(d_qsv, d_bias, d_msg, B, T, R);
    k_dspine_residual_write<<<N, 256>>>(d_raw, d_delta, d_rms, d_out, B, T, H);

    std::vector<float> g_msg(N * R), g_out(N * H), g_codes(N * C);
    INK_CK(cudaMemcpy(g_msg.data(), d_msg, N * R * 4, cudaMemcpyDeviceToHost));
    INK_CK(cudaMemcpy(g_out.data(), d_out, N * H * 4, cudaMemcpyDeviceToHost));
    INK_CK(cudaMemcpy(g_codes.data(), d_codes, N * C * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_raw); cudaFree(d_norm); cudaFree(d_rms); cudaFree(d_codes); cudaFree(d_cb);
    cudaFree(d_qsv); cudaFree(d_bias); cudaFree(d_msg); cudaFree(d_delta); cudaFree(d_out); cudaFree(d_aid);

    // Reference check: anchor override on t=0, zero msg on t=0, gated msg on t>=1, residual write on t>=1
    for (int c = 0; c < C; ++c) {
        if (std::fabs(g_codes[c] - 1.0f) > 1e-4f) { err = "DSpine anchor code mismatch"; return false; }
    }
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            float ref = 0.0f;
            if (t > 0) {
                float z = h_qsv[t * 3 * R + r] + h_qsv[(t - 1) * 3 * R + R + r] + h_bias[r];
                ref = (1.0f / (1.0f + std::exp(-z))) * h_qsv[(t - 1) * 3 * R + 2 * R + r];
            }
            if (std::fabs(g_msg[t * R + r] - ref) > 1e-4f) { err = "DSpine adj_inject_gate mismatch"; return false; }
        }
        double ss = 0.0;
        for (int d = 0; d < H; ++d) ss += (double)h_raw[t * H + d] * (double)h_raw[t * H + d];
        float rms = (float)std::sqrt(std::max(ss / H, 1.17549435e-38));
        for (int d = 0; d < H; ++d) {
            float ref = h_raw[t * H + d] + (t > 0 ? rms * h_delta[t * H + d] : 0.0f);
            if (std::fabs(g_out[t * H + d] - ref) > 1e-4f) { err = "DSpine residual_write mismatch"; return false; }
        }
    }
    return true;
}

}  // namespace haro::ink::dspine

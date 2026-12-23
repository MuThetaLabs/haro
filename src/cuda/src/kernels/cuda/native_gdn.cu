// Arithmetic adapted from gated_delta_net.cu at pinned llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d. Only state addressing differs:
// each warp owns one Haro (head,column) and retains its four rows in registers.
// Compile with --use_fast_math to match the pinned CUDA implementation.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "haro/kernels/native_gdn.hpp"
#include "haro/core/geometry.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "haro/core/gdn_state_mode.hpp"

namespace haro::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int S = 128;
static_assert(S == haro::core::kCompiledGeometry.ssm_state_size, "native_gdn is compiled for core/geometry.hpp");

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffff, value, offset, 32);
    return value;
}

__device__ __forceinline__ float gdn_bf16_to_f32(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ uint16_t gdn_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
static int gdn_state_fmt() {
    return haro::core::haro_gdn_state_fmt();
}

template <int STATE_FMT = 0>
__global__ void __launch_bounds__(128, 2)
step(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
     const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
     float* __restrict__ output, int h_k, int h_v, float scale) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int col = blockIdx.z * blockDim.y + threadIdx.y;
    const int q_head = head % h_k;
    uint16_t* q8_sc = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(state) + (size_t) S * (size_t) h_v * (size_t) S);
    const float sc_in = (STATE_FMT == 2) ? __half2float(__ushort_as_half(q8_sc[head * S + col])) : 0.0f;
    float s_shard[4], k_reg[4], q_reg[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        const size_t idx = (size_t(i) * h_v + head) * S + col;
        if constexpr (STATE_FMT == 2) s_shard[r] = (float) reinterpret_cast<const int8_t*>(state)[idx] * sc_in;
        else if constexpr (STATE_FMT == 1) s_shard[r] = gdn_bf16_to_f32(reinterpret_cast<const uint16_t*>(state)[idx]);
        else s_shard[r] = state[idx];
        k_reg[r] = k[q_head * S + i];
        q_reg[r] = q[q_head * S + i];
    }
    const float g_val = expf(gate[head]);
    float kv_shard = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) kv_shard += s_shard[r] * k_reg[r];
    const float kv_col = warp_sum(kv_shard);
    const float delta_col = (v[head * S + col] - g_val * kv_col) * beta[head];
    float attn_partial = 0.0f;
    float mx = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        attn_partial += s_shard[r] * q_reg[r];
        if constexpr (STATE_FMT == 2) mx = fmaxf(mx, fabsf(s_shard[r]));
    }
    const float attn_col = warp_sum(attn_partial);
    if (lane == 0) output[head * S + col] = attn_col * scale;
    if constexpr (STATE_FMT == 2) {
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const uint16_t sc_h = __half_as_ushort(__float2half_rn(mx * (1.0f / 127.0f)));
        const float sc_f = __half2float(__ushort_as_half(sc_h));
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        if (lane == 0) q8_sc[head * S + col] = sc_h;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            const size_t idx = (size_t(i) * h_v + head) * S + col;
            const float qv = fmaxf(-127.0f, fminf(127.0f, s_shard[r] * inv));
            reinterpret_cast<int8_t*>(state)[idx] = (int8_t) __float2int_rn(qv);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = r * 32 + lane;
            const size_t idx = (size_t(i) * h_v + head) * S + col;
            if constexpr (STATE_FMT == 1) reinterpret_cast<uint16_t*>(state)[idx] = gdn_f32_to_bf16_rn(s_shard[r]);
            else state[idx] = s_shard[r];
        }
    }
}

bool valid_span(const void* pointer, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    return pointer && address % sizeof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}

void native_gdn_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_gdn_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* output,
                     const GdnShapes& shape, void* stream) {
    if (!stream || shape.S != S || shape.h_k <= 0 || shape.h_v <= 0 ||
        shape.h_v > 65535 || shape.h_v % shape.h_k != 0)
        throw std::invalid_argument("native GDN requires a stream, S=128 and positive divisible head counts <=65535");
    const int fmt = gdn_state_fmt();
    const size_t s_elems = size_t(S) * S * size_t(shape.h_v);
    const size_t state_bytes = (fmt == 2) ? (s_elems + (s_elems / 128u) * 2u)
                                          : (s_elems * (fmt == 1 ? sizeof(uint16_t) : sizeof(float)));
    const size_t qk_bytes = size_t(S) * size_t(shape.h_k) * sizeof(float);
    const size_t output_bytes = size_t(S) * size_t(shape.h_v) * sizeof(float);
    const size_t head_bytes = size_t(shape.h_v) * sizeof(float);
    if (!valid_span(state, state_bytes) || !valid_span(output, output_bytes) ||
        overlap(state, state_bytes, output, output_bytes))
        throw std::invalid_argument("native GDN requires aligned, disjoint state and output spans");
    const void* inputs[] = {q, k, v, gate, beta};
    const size_t bytes[] = {qk_bytes, qk_bytes, output_bytes, head_bytes, head_bytes};
    for (int i = 0; i < 5; ++i) {
        if (!valid_span(inputs[i], bytes[i]) || overlap(state, state_bytes, inputs[i], bytes[i]) ||
            overlap(output, output_bytes, inputs[i], bytes[i]))
            throw std::invalid_argument("native GDN requires aligned input spans disjoint from state and output");
    }
    const float scale = 1.0f / sqrtf(float(S));
    if (fmt == 2)
        step<2><<<dim3(unsigned(shape.h_v), 1, S / 4), dim3(32, 4), 0, static_cast<cudaStream_t>(stream)>>>(
            state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
    else if (fmt == 1)
        step<1><<<dim3(unsigned(shape.h_v), 1, S / 4), dim3(32, 4), 0, static_cast<cudaStream_t>(stream)>>>(
            state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
    else
        step<0><<<dim3(unsigned(shape.h_v), 1, S / 4), dim3(32, 4), 0, static_cast<cudaStream_t>(stream)>>>(
            state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace haro::kernels

// haro_r100_engram_graphcond_cuda.cu - Laptop r100 Century Build:
//   - Real CUDA 12.4+/13.0 cudaGraphCondTypeWhile speculative loop kernels (0 stack/local/LDL/STL)
//   - Optional tiny gated residual injection kernel for RI-420 Engram (gate != 0.0 only)

#include "haro/kernels/haro_r100_engram_graphcond.hpp"
#include "haro/kernels/haro_trimodal_vad.hpp"

#ifndef HARO_ENABLE_CUDA_RUNTIME
#define HARO_ENABLE_CUDA_RUNTIME 1
#endif
#include "haro/core/haro_graph_cond_spec.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace haro::kernels {

namespace {

// 0-spill sm_89 device-side WHILE loop body kernel.
__global__ void haro_r100_gc_spec_step_kernel(int32_t* __restrict__ d_iter,
                                              int32_t max_steps,
                                              uint32_t* __restrict__ d_steps_done) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t cur = *d_iter;
        if (cur < max_steps) {
            *d_iter = cur + 1;
            atomicAdd(d_steps_done, 1u);
        }
    }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
// 0-spill sm_89 CUDA 12.4+/13.0 conditional handle updater.
__global__ void haro_r100_gc_cond_update_kernel(cudaGraphConditionalHandle handle,
                                                const int32_t* __restrict__ d_iter,
                                                int32_t max_steps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned int keep_going = (*d_iter < max_steps) ? 1u : 0u;
        cudaGraphSetConditional(handle, keep_going);
    }
#else
    (void) handle;
    (void) d_iter;
    (void) max_steps;
#endif
}
#endif

// Tiny 1-warp gated residual inject kernel (only called when gate != 0.0f and Bloom hits).
// Computes L2 norm of dst[0..dim_e] and eng[0..dim_e], scales by gate * ||h|| / max(||e||, 1e-6).
__global__ void haro_r100_engram_gated_add_kernel(float* __restrict__ d_dst,
                                                  const float* __restrict__ d_eng,
                                                  uint32_t dim_e,
                                                  float gate) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const uint32_t lane = threadIdx.x & 31u;
    if (lane >= 32u) return;
    float h_sq = 0.0f;
    float e_sq = 0.0f;
    for (uint32_t i = lane; i < dim_e; i += 32u) {
        const float hv = d_dst[i];
        const float ev = d_eng[i];
        h_sq = fmaf(hv, hv, h_sq);
        e_sq = fmaf(ev, ev, e_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_xor_sync(0xFFFFFFFFu, h_sq, off);
        e_sq += __shfl_xor_sync(0xFFFFFFFFu, e_sq, off);
    }
    if (e_sq <= 1e-8f) return;
    const float alpha = gate * sqrtf(h_sq) / fmaxf(sqrtf(e_sq), 1e-6f);
    for (uint32_t i = lane; i < dim_e; i += 32u) {
        d_dst[i] = fmaf(alpha, d_eng[i], d_dst[i]);
    }
#else
    (void) d_dst;
    (void) d_eng;
    (void) dim_e;
    (void) gate;
#endif
}

}  // namespace

bool haro_r100_gc_build(haro::core::graph_cond_spec::GraphCondSpecGuard& guard,
                        GraphCondWhileState& state,
                        int32_t max_steps) noexcept {
    haro_r100_gc_destroy(state);
    if (!guard.requested()) return false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    state.max_steps = std::max<int32_t>(1, std::min<int32_t>(max_steps, 16));
    if (cudaMalloc(reinterpret_cast<void**>(&state.d_iter), sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&state.d_steps_done), sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        haro_r100_gc_destroy(state);
        return false;
    }
    (void) cudaMemset(state.d_iter, 0, sizeof(int32_t));
    (void) cudaMemset(state.d_steps_done, 0, sizeof(uint32_t));

    void* step_args[3] = {
        static_cast<void*>(&state.d_iter),
        static_cast<void*>(&state.max_steps),
        static_cast<void*>(&state.d_steps_done),
    };
    cudaGraphConditionalHandle local_handle = 0;
    void* cond_args[3] = {
        static_cast<void*>(&local_handle),
        static_cast<void*>(&state.d_iter),
        static_cast<void*>(&state.max_steps),
    };

    const bool ok = guard.build_while_graph(
        reinterpret_cast<void*>(haro_r100_gc_spec_step_kernel),
        [&]() -> void** { return step_args; },
        reinterpret_cast<void*>(haro_r100_gc_cond_update_kernel),
        [&](cudaGraphConditionalHandle* hp) -> void** {
            if (hp != nullptr) local_handle = *hp;
            return cond_args;
        },
        1u,
        1u);
    state.built = ok;
    if (!ok) {
        std::fprintf(stderr,
                     "haro graph-cond: fallback_to_host (last_cuda_error=%d: %s)\n",
                     guard.stats().last_cuda_error,
                     cudaGetErrorString(static_cast<cudaError_t>(guard.stats().last_cuda_error)));
        haro_r100_gc_destroy(state);
    } else {
        std::fprintf(stderr,
                     "haro graph-cond: ACTIVE mode=%s max_steps=%d (8 B device state, CUDA %d)\n",
                     guard.stats().mode_name(),
                     static_cast<int>(state.max_steps),
                     static_cast<int>(CUDART_VERSION));
    }
    return ok;
#else
    (void) max_steps;
    return false;
#endif
}

bool haro_r100_gc_launch(haro::core::graph_cond_spec::GraphCondSpecGuard& guard,
                         GraphCondWhileState& state,
                         void* stream) noexcept {
    if (!state.built || !guard.active() || state.d_iter == nullptr) return false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(state.d_iter, 0, sizeof(int32_t), cs) != cudaSuccess) {
        return false;
    }
    return guard.launch(cs);
#else
    (void) stream;
    return false;
#endif
}

void haro_r100_gc_destroy(GraphCondWhileState& state) noexcept {
    if (state.d_iter != nullptr) {
        (void) cudaFree(state.d_iter);
        state.d_iter = nullptr;
    }
    if (state.d_steps_done != nullptr) {
        (void) cudaFree(state.d_steps_done);
        state.d_steps_done = nullptr;
    }
    state.built = false;
}

bool haro_r100_engram_add_scaled_f32(float* d_dst,
                                     const float* h_eng_vec,
                                     uint32_t dim_e,
                                     float gate,
                                     void* stream) noexcept {
    if (gate == 0.0f || d_dst == nullptr || h_eng_vec == nullptr || dim_e == 0u || dim_e > 128u) {
        return false;
    }
    // Tiny lazy-allocated 512 B staging buffer kept zero-cost when gate == 0.0f.
    static float* s_d_eng = nullptr;
    if (s_d_eng == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&s_d_eng), 128u * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(s_d_eng, h_eng_vec, static_cast<size_t>(dim_e) * sizeof(float),
                        cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        return false;
    }
    haro_r100_engram_gated_add_kernel<<<1u, 32u, 0u, cs>>>(d_dst, s_d_eng, dim_e, gate);
    return cudaPeekAtLastError() == cudaSuccess;
}

// ---------------------------------------------------------------------------
// Haro v13 (RI-359 / RI-458): Unified Tri-Modal LOP3.LUT VAD Runtime
// Strictly default-OFF (0 B allocated when disabled).
// ---------------------------------------------------------------------------
namespace {
bool g_tri_vad_enabled = false;
uint32_t* g_h_tri_vad = nullptr;
uint32_t* g_d_tri_vad = nullptr;

__global__ __launch_bounds__(32) void haro_ri359_arbiter_probe_kernel(
    const volatile uint32_t* __restrict__ m_tri_vad,
    uint32_t policy_mask,
    uint8_t expected_epoch,
    uint32_t* __restrict__ out_flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_flag = haro::trimodal_vad::haro_ri359_trimodal_arbiter_check_device(
            m_tri_vad, policy_mask, expected_epoch);
    }
}
}  // namespace

void haro_ri359_trimodal_vad_set_enabled(bool on) noexcept {
    g_tri_vad_enabled = on;
    if (on && g_h_tri_vad == nullptr) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, sizeof(uint32_t), cudaHostAllocMapped) == cudaSuccess) {
            void* dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
                g_h_tri_vad = static_cast<uint32_t*>(hp);
                g_d_tri_vad = static_cast<uint32_t*>(dp);
                *g_h_tri_vad = 0u;
            } else {
                (void) cudaGetLastError();
                (void) cudaFreeHost(hp);
            }
        } else {
            (void) cudaGetLastError();
        }
    }
}

bool haro_ri359_trimodal_vad_enabled() noexcept { return g_tri_vad_enabled; }

uint32_t* haro_ri359_trimodal_vad_mapped_host_ptr() noexcept { return g_h_tri_vad; }

bool haro_ri359_visual_vad_launch(
    const uint64_t* d_cur_hash,
    const uint64_t* d_prev_hash,
    const uint32_t* d_noise_mask_bits,
    const uint32_t* d_hist_a_bits,
    const uint32_t* d_hist_b_bits,
    uint32_t* d_out_sparse_mask,
    uint32_t* d_out_changed_count,
    int n_patches,
    void* stream,
    uint32_t* d_out_arbiter_flag) noexcept {
    if (!g_tri_vad_enabled || n_patches <= 0 || !d_cur_hash || !d_prev_hash ||
        !d_noise_mask_bits || !d_hist_a_bits || !d_hist_b_bits ||
        !d_out_sparse_mask || !d_out_changed_count) {
        return false;
    }
    const unsigned grid = static_cast<unsigned>((n_patches + 127) / 128);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    haro::trimodal_vad::haro_ri359_visual_vad_lop3_kernel<<<grid, 128u, 0u, cs>>>(
        d_cur_hash, d_prev_hash, d_noise_mask_bits, d_hist_a_bits, d_hist_b_bits,
        d_out_sparse_mask, d_out_changed_count, n_patches);
    if (g_d_tri_vad != nullptr && d_out_arbiter_flag != nullptr) {
        haro_ri359_arbiter_probe_kernel<<<1u, 32u, 0u, cs>>>(
            g_d_tri_vad,
            haro::trimodal_vad::kDefaultBargeInMask,
            haro::trimodal_vad::tri_vad_epoch(*g_h_tri_vad),
            d_out_arbiter_flag);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

void haro_ri359_trimodal_vad_release() noexcept {
    if (g_h_tri_vad != nullptr) {
        (void) cudaFreeHost(g_h_tri_vad);
        g_h_tri_vad = nullptr;
        g_d_tri_vad = nullptr;
    }
    g_tri_vad_enabled = false;
}

}  // namespace haro::kernels

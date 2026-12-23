// haro_vortex_4pillar_cuda.cu - Zero-spill sm_89 CUDA wrapper for sealed haro_vortex_4pillar.cuh (Laptop r87)
// Compiles both haro_vortex_4pillar_gate_kernel and haro_vortex_moe_union_mask_kernel into haro-server.exe.

#include "haro/kernels/haro_vortex_4pillar.cuh"
#include "haro/kernels/haro_vortex_4pillar_runtime.hpp"

#include <cuda_runtime.h>

namespace haro::vortex4::cuda {

bool vortex4_device_init(Vortex4DeviceScratch& sc, void* stream) {
    if (sc.initialized) return true;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    auto alloc_z = [&](uint32_t*& ptr, size_t count) -> bool {
        const size_t nb = count * sizeof(uint32_t);
        if (cudaMalloc(&ptr, nb) != cudaSuccess) return false;
        (void) cudaMemsetAsync(ptr, 0, nb, cs);
        return true;
    };

    const bool ok =
        alloc_z(sc.d_conf, 32u) &&
        alloc_z(sc.d_ent, 32u) &&
        alloc_z(sc.d_sticky, 32u) &&
        alloc_z(sc.d_prev, 32u) &&
        alloc_z(sc.d_margin, 32u) &&
        alloc_z(sc.d_H, 32u) &&
        alloc_z(sc.d_out_acc, 32u) &&
        alloc_z(sc.d_out_B, 32u) &&
        alloc_z(sc.d_out_commit_r, 32u) &&
        alloc_z(sc.d_out_rb, 32u) &&
        alloc_z(sc.d_out_bonus, 32u) &&
        alloc_z(sc.d_expert_ids, 128u) &&
        alloc_z(sc.d_hot_bitset, 8u) &&
        alloc_z(sc.d_union_bits, 8u) &&
        alloc_z(sc.d_unique_cnt, 4u) &&
        alloc_z(sc.d_cold_cnt, 4u);

    if (!ok) {
        vortex4_device_free(sc);
        return false;
    }
    sc.initialized = true;
    return true;
}

void vortex4_device_free(Vortex4DeviceScratch& sc) {
    auto free_p = [](uint32_t*& p) {
        if (p != nullptr) {
            (void) cudaFree(p);
            p = nullptr;
        }
    };
    free_p(sc.d_conf);
    free_p(sc.d_ent);
    free_p(sc.d_sticky);
    free_p(sc.d_prev);
    free_p(sc.d_margin);
    free_p(sc.d_H);
    free_p(sc.d_out_acc);
    free_p(sc.d_out_B);
    free_p(sc.d_out_commit_r);
    free_p(sc.d_out_rb);
    free_p(sc.d_out_bonus);
    free_p(sc.d_expert_ids);
    free_p(sc.d_hot_bitset);
    free_p(sc.d_union_bits);
    free_p(sc.d_unique_cnt);
    free_p(sc.d_cold_cnt);
    sc.initialized = false;
}

void launch_vortex4_gate_step(
    Vortex4DeviceScratch& sc,
    uint32_t conf_m,
    uint32_t ent_m,
    uint32_t sticky_m,
    uint32_t prev_m,
    uint32_t margin_m,
    uint32_t H_milli_nats,
    uint32_t max_B,
    void* stream) {
    if (!sc.initialized) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    (void) cudaMemcpyAsync(sc.d_conf, &conf_m, sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
    (void) cudaMemcpyAsync(sc.d_ent, &ent_m, sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
    (void) cudaMemcpyAsync(sc.d_sticky, &sticky_m, sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
    (void) cudaMemcpyAsync(sc.d_prev, &prev_m, sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
    (void) cudaMemcpyAsync(sc.d_margin, &margin_m, sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
    (void) cudaMemcpyAsync(sc.d_H, &H_milli_nats, sizeof(uint32_t), cudaMemcpyHostToDevice, cs);

    haro_vortex_4pillar_gate_kernel<<<1, 32, 0, cs>>>(
        sc.d_conf,
        sc.d_ent,
        sc.d_sticky,
        sc.d_prev,
        sc.d_margin,
        sc.d_H,
        sc.d_out_acc,
        sc.d_out_B,
        sc.d_out_commit_r,
        sc.d_out_rb,
        sc.d_out_bonus,
        1u,
        max_B);
}

void launch_vortex4_moe_union_step(
    Vortex4DeviceScratch& sc,
    const uint32_t* h_expert_ids,
    const uint32_t* h_hot_bitset,
    uint32_t n_ids,
    void* stream) {
    if (!sc.initialized || !h_expert_ids || !h_hot_bitset || n_ids == 0u) return;
    const uint32_t n = (n_ids > 128u) ? 128u : n_ids;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    (void) cudaMemcpyAsync(sc.d_expert_ids, h_expert_ids, (size_t) n * sizeof(uint32_t), cudaMemcpyHostToDevice, cs);
    (void) cudaMemcpyAsync(sc.d_hot_bitset, h_hot_bitset, 8u * sizeof(uint32_t), cudaMemcpyHostToDevice, cs);

    haro_vortex_moe_union_mask_kernel<<<1, 32, 0, cs>>>(
        sc.d_expert_ids,
        sc.d_hot_bitset,
        sc.d_union_bits,
        sc.d_unique_cnt,
        sc.d_cold_cnt,
        1u,
        n);
}

}  // namespace haro::vortex4::cuda

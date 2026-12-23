// Note: this description is outdated
//
// An interface allowing to compute ggml_cgraph with Metal
//
// This is a fully functional interface that extends ggml with GPU support for Apple devices.
// A similar interface can be created for other GPU backends (e.g. Vulkan, CUDA, etc.)
//
// How it works?
//
// As long as your program can create and evaluate a ggml_cgraph on the CPU, you can use this
// interface to evaluate the same graph on the GPU. Instead of using ggml_graph_compute(), you
// use ggml_metal_graph_compute() (or ggml_vulkan_graph_compute(), etc.)
//
// You only need to make sure that all memory buffers that you used during the graph creation
// are mapped to the device memory with the ggml_metal_add_buffer() function. This mapping is
// used during the graph evaluation to determine the arguments of the compute kernels.
//
// Synchronization between device and host memory (for example for input and output tensors)
// is done with the ggml_metal_set_tensor() and ggml_metal_get_tensor() functions.
//

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdbool.h>

struct ggml_tensor;
struct ggml_cgraph;

#ifdef __cplusplus
extern "C" {
#endif

//
// backend API
// user-code should use only these functions
//

// TODO: remove in the future
GGML_BACKEND_API ggml_backend_t ggml_backend_metal_init(void);

GGML_BACKEND_API bool ggml_backend_is_metal(ggml_backend_t backend);

GGML_BACKEND_API void ggml_backend_metal_set_abort_callback(ggml_backend_t backend, ggml_abort_callback abort_callback, void * user_data);

// helper to check if the device supports a specific family
// ideally, the user code should be doing these checks
// ref: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
GGML_BACKEND_API bool ggml_backend_metal_supports_family(ggml_backend_t backend, int family);

// capture all command buffers committed the next time `ggml_backend_graph_compute` is called
GGML_BACKEND_API void ggml_backend_metal_capture_next_compute(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_metal_reg(void);

// /R8 Haro SealKV: flag-gated sealed-block per-channel mean subtraction for Metal tqt_kv4/tqt_kv5
struct ggml_metal_haro_seal_slot_state {
    int64_t  block_id;
    uint64_t mask;
    uint8_t  ready_to_seal;
    uint8_t  _pad[7];
};

GGML_BACKEND_API void ggml_metal_haro_seal_register(
        const struct ggml_tensor * kv_tensor,
        struct ggml_tensor * mu_tensor,
        struct ggml_tensor * stage_tensor,
        uint32_t seal_block,
        uint32_t seal_sink_tokens,
        uint32_t n_seq_max);

GGML_BACKEND_API void ggml_metal_haro_seal_unregister(const struct ggml_tensor * kv_tensor);

GGML_BACKEND_API void ggml_metal_haro_seal_reset(const struct ggml_tensor * kv_tensor);

GGML_BACKEND_API void ggml_metal_haro_seal_invalidate(
        const struct ggml_tensor * kv_tensor,
        uint32_t stream,
        uint32_t cell_min,
        uint32_t cell_max);

GGML_BACKEND_API bool ggml_metal_haro_seal_get_stream_state(
        const struct ggml_tensor * kv_tensor,
        uint32_t stream,
        uint8_t * block_sealed_out,
        uint32_t n_blocks_out,
        struct ggml_metal_haro_seal_slot_state * slots_out,
        uint32_t n_slots_out);

GGML_BACKEND_API bool ggml_metal_haro_seal_set_stream_state(
        const struct ggml_tensor * kv_tensor,
        uint32_t stream,
        const uint8_t * block_sealed_in,
        uint32_t n_blocks_in,
        const struct ggml_metal_haro_seal_slot_state * slots_in,
        uint32_t n_slots_in);

GGML_BACKEND_API void ggml_metal_haro_seal_copy_stream(
        const struct ggml_tensor * kv_tensor,
        uint32_t src_stream,
        uint32_t dst_stream);

// Native MIH1 v1 budgeted RES2-LM residual overlay sidecar registry (fused inside MIH1 Metal kernels)
GGML_BACKEND_API void ggml_metal_mih1_res2_register(
        const struct ggml_tensor * base_tensor,
        const struct ggml_tensor * slot_map_tensor,
        const struct ggml_tensor * res2_data_tensor);

GGML_BACKEND_API void ggml_metal_mih1_res2_clear(void);

// Opt-in Native Metal Splat-KV analytic Gaussian MGF attention registry (OFF default)
GGML_BACKEND_API void ggml_metal_splat_kv_register(
        const struct ggml_tensor * k_tensor,
        const struct ggml_tensor * var_k_tensor,
        const struct ggml_tensor * meta_tensor,
        int32_t                    n_cells,
        float                      mgf_scale);
GGML_BACKEND_API void ggml_metal_splat_bh_register(
        const struct ggml_tensor * k_tensor,
        const struct ggml_tensor * bh_tensor,
        int32_t                    n_nodes,
        float                      bh_tau);
GGML_BACKEND_API void ggml_metal_splat_kv_unregister(const struct ggml_tensor * k_tensor);

#ifdef __cplusplus
}
#endif

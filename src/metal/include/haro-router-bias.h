#pragma once

#include "llama.h"
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#define HARO_ROUTER_MAX_LAYERS  64
#define HARO_ROUTER_MAX_EXPERTS 512

#ifdef __cplusplus
extern "C" {
#endif

// Dynamic [MAX_LAYERS][MAX_EXPERTS] FP32 MoE router-logit bias table (40 KiB active for [40][256]).
// Zero-cost bypass when inactive (haro_router_bias_is_active() == false).
LLAMA_API bool     haro_router_bias_is_active(void);
LLAMA_API bool     haro_router_bias_layer_active(int layer);
LLAMA_API uint64_t haro_router_bias_topology_sig(void);
LLAMA_API uint64_t haro_router_bias_generation(void);
LLAMA_API int      haro_router_bias_nonzero_count(void);

LLAMA_API void     haro_router_bias_clear(void);
LLAMA_API void     haro_router_bias_begin_update(bool clear_existing);
LLAMA_API bool     haro_router_bias_set_entry(int layer, int expert, float val);
LLAMA_API void     haro_router_bias_commit_update(void);

// Parses spec like "20:187,5,213;20:255=+2.0" (bare expert id -> -1e9f hard mask; "clear" or "" -> clears).
// If clear_existing is true, clears table before applying spec.
LLAMA_API bool     haro_router_bias_apply_spec(const char * spec, bool clear_existing, char * err_buf, size_t err_buf_len);

// Copies up to n_expert FP32 biases for `layer` into dst.
LLAMA_API void     haro_router_bias_copy_layer(int layer, float * dst, int n_expert);

// Copies all non-zero entries into caller arrays; returns total non-zero count written (up to max_entries).
LLAMA_API int      haro_router_bias_get_nonzero_entries(int * layers, int * experts, float * vals, int max_entries);

// Lightweight MoE top-k expert hit counter ([MAX_LAYERS][MAX_EXPERTS]).
// Controlled by HARO_EXPERT_HITS_DUMP=1 env var or POST /router-hits/reset {"enable": true/false}.
// Zero overhead when disabled.
LLAMA_API bool     haro_router_hits_is_enabled(void);
LLAMA_API void     haro_router_hits_set_enabled(bool enabled);
LLAMA_API void     haro_router_hits_reset(void);
LLAMA_API void     haro_router_hits_record(int layer, const int32_t * expert_ids, int count, int n_tokens);
LLAMA_API void     haro_router_hits_snapshot(int n_layers, int n_experts, uint64_t * out_flat, uint64_t * out_tokens_layer0);

#ifdef __cplusplus
}
#endif

#pragma once
// haro_bf16_stream.hpp - RI-454 r2 Zero-PyTorch Native BF16 Streamer & HSH1 Exporter (Haro v13 r3)
// Strictly default-OFF (0 B overhead when not invoked).

#include <stdint.h>

extern "C" {

int haro_bf16_hsh1_write(
    const char* path,
    uint32_t n_tokens,
    uint32_t hidden_dim,
    uint32_t layer_idx,
    uint32_t dtype_code,
    const void* data_ptr);

int haro_bf16_st_read_header(const char* path, char* out_json, uint64_t cap, uint64_t* out_hdr_len);

int haro_bf16_pingpong_bench(
    uint64_t layer_bytes,
    int n_layers,
    double* out_sync_gbps,
    double* out_pp_gbps);

void* haro_bf16_ctx_create(
    int n_layers, int hidden, int n_q_heads, int n_kv_heads, int head_dim,
    int inter_dim, int vocab_size, int max_seq, int chunk_v,
    float rms_eps, float rope_theta,
    const void* embed_ptr, const void* final_norm_ptr, const void* lm_head_ptr,
    const void* const* layer_ptrs_11);

void haro_bf16_ctx_destroy(void* ctx_ptr);

int haro_bf16_forward_export(
    void* ctx_ptr,
    const int32_t* h_tokens,
    int T,
    void* h_out_hidden_bf16,
    float* h_out_logprobs_f32,
    int32_t* h_out_argmax_i32);

int haro_bf16_greedy_decode(
    void* ctx_ptr,
    const int32_t* h_prompt,
    int n_prompt,
    int n_gen,
    int32_t* h_out_tokens);

// Real CUDA BF16 kernel + HSH1 round-trip + pinned-host ping-pong selftest.
int haro_bf16_stream_run_selftest(char* out_json, int cap);

} // extern "C"

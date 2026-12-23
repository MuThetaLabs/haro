/*
 * haro_kv_fp16_tail_cuda.cu - Instantiates RI-462 Rolling FP16 KV Tail kernel into haro_kernels.
 */
#include "haro/kernels/haro_kv_fp16_tail.hpp"
#include <cstdio>

extern "C" int haro_kv_tail_launch_append(
    const void* k_new, const void* v_new,
    void* ring_k, void* ring_v,
    uint8_t* q4_k, uint8_t* q4_v,
    int64_t pos, int64_t max_aged_tokens,
    int tail_tokens, int n_kv_heads, int head_dim,
    void* stream)
{
    if (!k_new || !v_new || !ring_k || !ring_v || tail_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0) {
        return -1;
    }
    const int n_total_groups = n_kv_heads * (head_dim >> 5);
    const int blocks = (n_total_groups + 3) >> 2;
    haro::kv_tail::haro_ri462_kv_ring_append_flush_q4_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __half*>(k_new),
        reinterpret_cast<const __half*>(v_new),
        reinterpret_cast<__half*>(ring_k),
        reinterpret_cast<__half*>(ring_v),
        q4_k, q4_v, pos, max_aged_tokens, tail_tokens, n_kv_heads, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int haro_kv_tail_run_selftest(char* out_json, int cap) {
    haro::kv_tail::Config off_cfg{};
    haro::kv_tail::Config on_cfg{};
    on_cfg.enabled = true;
    const uint64_t off_b = off_cfg.allocated_bytes();
    const uint64_t on_b = on_cfg.allocated_bytes();
    const bool size_ok = (off_b == 0ULL) && (on_b == 20ULL * 1024ULL * 1024ULL);
    float x32[32];
    uint8_t q18[18];
    for (int i = 0; i < 32; ++i) x32[i] = (float)(i - 16) * 0.05f;
    haro::kv_tail::quantize_q4_group_host(x32, q18, 0.8f / 7.0f, 0x2F5Bu);
    const bool slot_ok = (haro::kv_tail::ring_slot_index(1024, 1024) == 0) && (haro::kv_tail::ring_slot_index(1025, 1024) == 1);
    const bool ok = size_ok && slot_ok;
    if (out_json && cap > 0) {
        std::snprintf(out_json, cap,
            "{\"pass\":%s,\"default_off_bytes\":%llu,\"tail_1024_bytes\":%llu,\"tail_1024_mib\":%.3f,\"ring_slot_ok\":%s}",
            ok ? "true" : "false",
            (unsigned long long)off_b,
            (unsigned long long)on_b,
            (double)on_b / (1024.0 * 1024.0),
            slot_ok ? "true" : "false");
    }
    return ok ? 0 : 1;
}

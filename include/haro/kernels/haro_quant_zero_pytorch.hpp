#pragma once
// haro_quant_zero_pytorch.hpp - RI-461 Zero-PyTorch Quantizer & Cardan Solver (Haro v13 r3)
// Strictly default-OFF (0 B overhead when not invoked).

#include <stdint.h>

extern "C" {

int launch_haro_quant_fwht32(
    uint64_t x_in_ptr,
    uint64_t x_out_ptr,
    uint64_t sign_masks_ptr,
    int n_groups,
    int inverse_mode,
    uint64_t stream_ptr);

int launch_haro_quant_ldlq_mih1_pack(
    uint64_t w_in_ptr,
    uint64_t l_fb_ptr,
    uint64_t out_packed_ptr,
    int n_groups,
    int kv,
    int use_ldlq,
    uint64_t stream_ptr);

int launch_haro_quant_mih1_dequant_sqnr(
    uint64_t in_packed_ptr,
    uint64_t ref_w_ptr,
    uint64_t out_deq_ptr,
    uint64_t out_sig2_err2_ptr,
    int n_groups,
    int kv,
    int write_deq,
    uint64_t stream_ptr);

int launch_haro_quant_cardan_ridge_f32(
    uint64_t x_ptr,
    uint64_t y_ptr,
    uint64_t w_out_ptr,
    int N,
    int D_in,
    int D_out,
    float lambda_reg,
    uint64_t stream_ptr);

int launch_haro_quant_procrustes_orth_f32(
    uint64_t m_ptr,
    uint64_t q_out_ptr,
    int D,
    uint64_t stream_ptr);

// Real CUDA FWHT-32 + LDLQ MIH1 kv=5/kv=6 + Cardan/Procrustes selftest.
int haro_quant_run_selftest(char* out_json, int cap);

} // extern "C"

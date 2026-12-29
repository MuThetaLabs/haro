#pragma once
// haro_train_zero_pytorch.hpp - RI-460 Unified Zero-PyTorch C++/CUDA Training Library (Haro v13 r3)
// Strictly default-OFF (0 B overhead when not invoked).

#include <stdint.h>

extern "C" {

int launch_haro_train_moe_step_fp8(
    uint64_t x_ptr, uint64_t mimir_ptr, uint64_t gamma_ptr, float gate,
    uint64_t x_norm_fp8_ptr, uint64_t act_scales_ptr,
    uint64_t gu_w_comp_ptr, uint64_t gu_meta_ptr, uint64_t gu_w_scales_ptr,
    uint64_t down_w_comp_ptr, uint64_t down_meta_ptr, uint64_t down_w_scales_ptr,
    uint64_t expert_ids_ptr, uint64_t expert_weights_ptr,
    uint64_t y_gate_up_ptr, uint64_t y_silu_fp8_ptr, uint64_t y_silu_scales_ptr,
    uint64_t y_down_ptr, uint64_t y_out_ptr,
    int n_tok, int D, int I, int k_top, int is_sm89_plus,
    uint64_t stream_ptr);

int launch_haro_train_ce_rkl_fwd_chunk(
    const void* z_s, const void* z_b, const void* targets,
    void* m_s, void* l_s, void* s_u, void* m_b, void* l_b, void* z_tgt,
    int n_tok, int chunk_v, int row_stride, int v0, int is_first_chunk, void* stream);

int launch_haro_train_ce_rkl_finalize(
    const void* m_s, const void* l_s, const void* s_u,
    const void* m_b, const void* l_b, const void* z_tgt,
    void* lse_s, void* e_u, void* loss_ce_row, void* loss_rkl_row,
    int n_tok, void* stream);

int launch_haro_train_ce_rkl_bwd_dz_inplace(
    void* z_s_inout, const void* z_b, const void* targets,
    const void* lse_s, const void* e_u,
    int n_tok, int chunk_v, int row_stride, int v0, float inv_n, float beta_rkl, void* stream);

int launch_haro_train_rc_muon_step(
    uint64_t w_ptr, uint64_t mom_ptr, uint64_t grad_ptr, uint64_t active_ids_ptr,
    uint64_t norm2_ptr, uint64_t gram_ptr, uint64_t clocks_ptr,
    int M, int N, int n_active, int transpose_gram,
    float beta, float polar_a, float polar_b, float lr, float wd, float eps,
    uint64_t stream_ptr);

int launch_haro_train_sparse_adamw_d64(
    uint64_t w_ptr, uint64_t m1_ptr, uint64_t v2_ptr, uint64_t step_c_ptr,
    uint64_t active_idx_ptr, uint64_t active_grads_ptr,
    int n_active, float lr, float beta1, float beta2, float eps, float wd,
    uint64_t stream_ptr);

// Real sm_89 CUDA parity & timing selftest (returns non-zero if no CUDA device is visible).
int haro_train_run_selftest(char* out_json, int cap);

} // extern "C"

// include/haro/prefill/photon_kernels.hpp - PHOTON CUDA pool & scatter kernels for late-layer MoE FFN.
#pragma once

#include <cstdint>

namespace haro::prefill {

/// Pool `mixed_in` [sn, N] FP32 into `n_comp` compressed rows using `[win_start, win_len)`, writing FP32 (`mixed_out`),
/// BF16/act16 (`bf16_out`, optional `bf16_lo_out`), and FP16 (`f16_out`) in one pass.
/// When `win_len[c] == 1` (all head/tail guard tokens), performs exact 1:1 copy with zero rounding change.
void photon_pool_mixed_cuda(const float* mixed_in, const int32_t* win_start, const int32_t* win_len,
                            float* mixed_out, uint16_t* bf16_out, uint16_t* f16_out, uint16_t* bf16_lo_out,
                            int64_t n_comp, int64_t N, bool mean_mode, void* stream);

/// Broadcast compressed FFN outputs `acc_in` [n_comp, N] back to full-resolution `acc_out` [sn, N] via `tok_to_comp`.
void photon_scatter_acc_cuda(const float* acc_in, const int32_t* tok_to_comp, float* acc_out,
                             int64_t sn, int64_t N, void* stream);

}  // namespace haro::prefill

#pragma once
// haro_r106_fp8_24_qmmasp.hpp - Laptop r106 (RI-449/RI-450 r3):
// Native Ada sm_89 FP8 e4m3 + 2:4 Sparse Tensor Core (`mma.sp::ordered_metadata.m16n8k64`)
// with per-output-channel FP32 weight scaling and dynamic per-row FP8 e4m3 activation quantization.
// Strictly default-OFF for 512/512 parity vs frozen r105.

#include <cstdint>
#include <string>

namespace haro::kernels::r106 {

struct Fp8_24Weight {
    uint8_t* w_fp8 = nullptr;     // [N, K / 2] packed FP8 e4m3 values
    uint32_t* w_meta = nullptr;   // [N, K / 32] ordered 2:4 metadata (2b/index, 8 groups/word)
    float* w_scale = nullptr;     // [N] per-output-channel FP32 scale = amax / 448.0f
    int N = 0;
    int K = 0;
    uint64_t orig_bytes = 0;
    uint64_t packed_bytes = 0;
};

// Feature enable flags & telemetry (strictly default-OFF)
void df2_fp8_24_set_enabled(bool on) noexcept;
bool df2_fp8_24_enabled() noexcept;
void df2_fp8_24_set_active(bool on) noexcept;
bool df2_fp8_24_active() noexcept;
void df2_fp8_24_note_conversion(uint64_t orig_bytes, uint64_t packed_bytes, int layers) noexcept;
void df2_fp8_24_inc_calls(uint64_t n = 1) noexcept;
void df2_fp8_24_reset_stats() noexcept;

void dense_fp8_24_set_enabled(bool on) noexcept;
bool dense_fp8_24_enabled() noexcept;
void dense_fp8_24_set_qkv_only(bool on) noexcept;
bool dense_fp8_24_qkv_only() noexcept;
void dense_fp8_24_set_skip_layers(int n) noexcept;
int dense_fp8_24_skip_layers() noexcept;
bool dense_fp8_24_active() noexcept;
void dense_fp8_24_clear() noexcept;

// Pack row-major FP32 weights [N, K] (K % 64 == 0, N % 8 == 0) into 2:4 FP8 e4m3 + ordered metadata and upload to GPU.
bool pack_and_upload_fp8_24_f32(const float* host_w, int N, int K, uint64_t orig_bytes,
                                Fp8_24Weight& out, std::string& err);

// Dequantize a host GGML matrix (types: 0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 12=Q4_K, 14=Q6_K, 20=IQ4_NL, 23=IQ4_XS, 30=BF16)
// and pack directly into FP8 e4m3 + 2:4 on GPU.
bool pack_and_upload_fp8_24_ggml_host(const void* host_src, int ggml_type, int N, int K,
                                      uint64_t orig_bytes, Fp8_24Weight& out, std::string& err);

void free_fp8_24_weight(Fp8_24Weight& w) noexcept;

// Quantize FP32, FP16, or planar Q8_0 (int8 xq[M,K] + float32 xd[M,K/32]) activation rows [M, K]
// -> FP8 e4m3 [M, K] + FP32 row scale [M].
void quant_fp8_e4m3_rows_f32(const float* x_f32, uint8_t* x_fp8, float* x_scale,
                             int M, int K, void* stream);
void quant_fp8_e4m3_rows_f16(const void* x_f16, uint8_t* x_fp8, float* x_scale,
                             int M, int K, void* stream);
void quant_fp8_e4m3_rows_q8_0(const uint8_t* xq, const float* xd, uint8_t* x_fp8, float* x_scale,
                              int M, int K, void* stream);

// Launch M=1 GEMV or M>=2 native sm_89 mma.sp::ordered_metadata.m16n8k64.e4m3 -> float Y[M, N].
void launch_fp8_24_gemm_f32out(const uint8_t* x_fp8, const float* x_scale,
                               const Fp8_24Weight& w, float* y_f32,
                               int M, void* stream);

// Target dense projection registry (default-OFF; zero overhead when !dense_fp8_24_enabled()).
bool dense_fp8_24_register_dev(const void* orig_dev_ptr, int ggml_type, int N, int K,
                               uint64_t orig_bytes, std::string& err);
bool dense_fp8_24_try_launch(const void* orig_dev_ptr, const float* x_f32, float* y_f32,
                             int M, int N, int K, void* stream);

// Format all 11 telemetry keys for `haro r85-stats:` and `/omni/status`.
std::string format_r106_fp8_24_stats_kv();

}  // namespace haro::kernels::r106

// src/core/moe_q4k_full_test.cpp - unit parity test for full-MoE T_Q4_K (gate_proj + up_proj + down_proj)
// native sm_86 INT8-TC fused experts across M = 16, 32, 128, 256 against exact host FP32 reference.
#include "haro/core/geometry.hpp"
#include "haro/prefill/moe_fused.hpp"
#include "haro/prefill/moe_fused_iq.hpp"
#include "haro/quant/dequant.hpp"
#include "haro/quant/types.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(_WIN32)
#include <cstdlib>
// The C runtime on Windows has no POSIX setenv / unsetenv: the same calls through _putenv_s (an empty value removes
// the variable).
[[maybe_unused]] static int setenv(const char* name, const char* value, int overwrite) {
    if (!overwrite && std::getenv(name) != nullptr) return 0;
    return _putenv_s(name, value);
}
[[maybe_unused]] static int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t f32_to_f16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

// Fill one valid Q4_K super-block (144 bytes = 256 values: f16 d, f16 dmin, 12B scales, 128B qs).
void fill_q4k_block(uint8_t* dst, std::mt19937& rng, float scale_mag) {
    std::uniform_real_distribution<float> ud(0.25f * scale_mag, 1.0f * scale_mag);
    std::uniform_int_distribution<int> u6(1, 31);
    std::uniform_int_distribution<int> u8(0, 255);
    const uint16_t d_bits = f32_to_f16_bits(ud(rng));
    const uint16_t dm_bits = f32_to_f16_bits(0.5f * ud(rng));
    std::memcpy(dst + 0, &d_bits, 2);
    std::memcpy(dst + 2, &dm_bits, 2);
    uint8_t sc[8], mn[8];
    for (int i = 0; i < 8; ++i) { sc[i] = (uint8_t)u6(rng); mn[i] = (uint8_t)u6(rng); }
    uint8_t* s = dst + 4;
    for (int i = 0; i < 4; ++i) {
        s[i] = (uint8_t)((sc[i] & 63) | ((sc[i + 4] >> 4) << 6));
        s[i + 4] = (uint8_t)((mn[i] & 63) | ((mn[i + 4] >> 4) << 6));
        s[i + 8] = (uint8_t)((sc[i + 4] & 15) | ((mn[i + 4] & 15) << 4));
    }
    for (int i = 0; i < 128; ++i) dst[16 + i] = (uint8_t)u8(rng);
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

}  // namespace

int main() {
    setenv("HARO_PF_FUSED", "1", 1);
    setenv("HARO_PF_FUSED_KQ", "1", 1);
    setenv("HARO_PF_FUSED_Q4KD", "1", 1);

    constexpr int T_Q4_K = (int)haro::quant::Type::Q4_K;
    constexpr int N_EMBD = haro::prefill::fused::kMoeEmbd;
    constexpr int N_FF = haro::prefill::fused::kMoeFF;
    constexpr size_t Q4K_BLK = 144;
    static_assert(N_EMBD % 256 == 0 && N_FF % 256 == 0, "geometry must be multiple of 256 for Q4_K");

    if (!haro::prefill::fused::native_supported(T_Q4_K, T_Q4_K)) {
        std::fprintf(stderr, "FAIL: native_supported(T_Q4_K, T_Q4_K) returned false!\n");
        return 1;
    }

    const size_t gu_row = (size_t)(N_EMBD / 256) * Q4K_BLK;
    const size_t d_row = (size_t)(N_FF / 256) * Q4K_BLK;
    const size_t gate_bytes = (size_t)N_FF * gu_row;
    const size_t up_bytes = (size_t)N_FF * gu_row;
    const size_t down_bytes = (size_t)N_EMBD * d_row;
    const size_t blob_bytes = gate_bytes + up_bytes + down_bytes;

    std::mt19937 rng(20261208u);
    std::vector<uint8_t> h_blob(blob_bytes);
    for (size_t off = 0; off < gate_bytes + up_bytes; off += Q4K_BLK) fill_q4k_block(h_blob.data() + off, rng, 0.015f);
    for (size_t off = gate_bytes + up_bytes; off < blob_bytes; off += Q4K_BLK) fill_q4k_block(h_blob.data() + off, rng, 0.015f);

    // Host FP32 dequantization of gate, up, down weights
    std::vector<float> Wg((size_t)N_FF * N_EMBD), Wu((size_t)N_FF * N_EMBD), Wd((size_t)N_EMBD * N_FF);
    for (int r = 0; r < N_FF; ++r) {
        haro::quant::dequant_row(haro::quant::Type::Q4_K, h_blob.data() + (size_t)r * gu_row, &Wg[(size_t)r * N_EMBD], N_EMBD);
        haro::quant::dequant_row(haro::quant::Type::Q4_K, h_blob.data() + gate_bytes + (size_t)r * gu_row, &Wu[(size_t)r * N_EMBD], N_EMBD);
    }
    for (int r = 0; r < N_EMBD; ++r) {
        haro::quant::dequant_row(haro::quant::Type::Q4_K, h_blob.data() + gate_bytes + up_bytes + (size_t)r * d_row, &Wd[(size_t)r * N_FF], N_FF);
    }

    uint8_t* d_blob = nullptr;
    ck(cudaMalloc(&d_blob, blob_bytes), "malloc blob");
    ck(cudaMemcpy(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice), "copy blob");

    haro::prefill::fused::NativeGeom geom;
    geom.gu_type = T_Q4_K;
    geom.d_type = T_Q4_K;
    geom.gu_row = gu_row;
    geom.d_row = d_row;
    geom.up_off = gate_bytes;
    geom.down_off = gate_bytes + up_bytes;

    haro::prefill::fused::Batch batch;
    batch.e0 = 0;
    batch.e1 = 1;
    batch.blob[0] = d_blob;

    const int ms[] = {16, 32, 128, 256};
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (int M : ms) {
        std::vector<float> h_x((size_t)M * N_EMBD);
        for (float& v : h_x) v = nd(rng);
        std::vector<int32_t> h_ids(M, 0);

        float* d_x = nullptr;
        void* d_xa = nullptr;
        void* d_ha = nullptr;
        void* d_scratch = nullptr;
        int32_t* d_ids = nullptr;
        int32_t* d_slot = nullptr;
        int32_t* d_src = nullptr;
        float* d_dm = nullptr;

        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
        ck(cudaMalloc(&d_xa, haro::prefill::fused::act_bytes(M, N_EMBD)), "malloc xa");
        ck(cudaMalloc(&d_ha, haro::prefill::fused::act_bytes(M, N_FF)), "malloc ha");
        ck(cudaMalloc(&d_scratch, haro::prefill::fused::group_bytes(M, 1)), "malloc scratch");
        ck(cudaMalloc(&d_ids, (size_t)M * sizeof(int32_t)), "malloc ids");
        ck(cudaMalloc(&d_slot, (size_t)M * sizeof(int32_t)), "malloc slot");
        ck(cudaMalloc(&d_src, (size_t)M * sizeof(int32_t)), "malloc src");
        ck(cudaMalloc(&d_dm, (size_t)M * N_EMBD * sizeof(float)), "malloc dm");

        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x");
        ck(cudaMemcpy(d_ids, h_ids.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice), "copy ids");

        haro::prefill::fused::quantize_act_native(d_x, M, N_EMBD, d_xa, nullptr);
        haro::prefill::fused::group(d_ids, M, 1, 1, d_scratch, d_slot, d_src, nullptr);
        haro::prefill::fused::experts_native(batch, geom, 1, M, d_scratch, d_xa, d_src, d_ha, d_dm, nullptr);
        ck(cudaDeviceSynchronize(), "sync");

        // Timing (50 iters)
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
        for (int it = 0; it < 50; ++it) {
            haro::prefill::fused::experts_native(batch, geom, 1, M, d_scratch, d_xa, d_src, d_ha, d_dm, nullptr);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms_total = 0.0f;
        cudaEventElapsedTime(&ms_total, ev0, ev1);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);

        std::vector<float> h_dm((size_t)M * N_EMBD);
        std::vector<int32_t> h_src(M);
        ck(cudaMemcpy(h_dm.data(), d_dm, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy dm");
        ck(cudaMemcpy(h_src.data(), d_src, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost), "copy src");

        // Check up to 16 rows against exact FP32 reference
        double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
        int nonfinite = 0;
        const int check_rows = M < 16 ? M : 16;
        std::vector<float> h_hid(N_FF);
        for (int row = 0; row < check_rows; ++row) {
            const int tok = h_src[row];
            const float* xr = &h_x[(size_t)tok * N_EMBD];
            for (int f = 0; f < N_FF; ++f) {
                double gsum = 0.0, usum = 0.0;
                const float* wgr = &Wg[(size_t)f * N_EMBD];
                const float* wur = &Wu[(size_t)f * N_EMBD];
                for (int k = 0; k < N_EMBD; ++k) {
                    gsum += (double)xr[k] * (double)wgr[k];
                    usum += (double)xr[k] * (double)wur[k];
                }
                h_hid[f] = silu_f32((float)gsum) * (float)usum;
            }
            for (int o = 0; o < N_EMBD; ++o) {
                double dsum = 0.0;
                const float* wdr = &Wd[(size_t)o * N_FF];
                for (int f = 0; f < N_FF; ++f) dsum += (double)h_hid[f] * (double)wdr[f];
                const float got = h_dm[(size_t)row * N_EMBD + o];
                if (!std::isfinite(got)) { ++nonfinite; continue; }
                const double ref = dsum;
                dot += (double)got * ref;
                na += (double)got * (double)got;
                nb += ref * ref;
                const double err = std::fabs((double)got - ref);
                if (err > max_abs) max_abs = err;
            }
        }
        const double cos_sim = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        std::printf("[M=%3d] full-MoE T_Q4_K (gate+up+down) INT8-TC vs FP32: cos=%.7f max_abs=%.4e nonfinite=%d avg_ms=%.4f\n",
                    M, cos_sim, max_abs, nonfinite, ms_total / 50.0f);
        if (nonfinite != 0 || cos_sim < 0.999) {
            std::fprintf(stderr, "FAIL: M=%d parity below threshold (cos=%.7f nonfinite=%d)\n", M, cos_sim, nonfinite);
            return 1;
        }

        cudaFree(d_x); cudaFree(d_xa); cudaFree(d_ha); cudaFree(d_scratch);
        cudaFree(d_ids); cudaFree(d_slot); cudaFree(d_src); cudaFree(d_dm);
    }

    const int fallbacks = haro::prefill::fused::staged_blob_fallbacks();
    std::printf("MOE_Q4K_FULL_TEST_OK (staged_fallbacks=%d)\n", fallbacks);
    cudaFree(d_blob);
    return fallbacks == 0 ? 0 : 1;
}

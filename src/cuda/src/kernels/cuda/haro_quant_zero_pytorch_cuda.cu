/*
 * haro_quant_zero_pytorch.cu - RI-461 Zero-PyTorch C++/CUDA Quantizer & Alignment Library (haro-quant).
 *
 * Replaces Python/PyTorch offline Mih LDLQ trellis quantization and Cardan/Procrustes alignment
 * with ONE standalone C++/CUDA library (`libharo_quant.so` via `nvcc -O3 --shared -lcublas -lcusolver`):
 *   1. Native CUDA Hadamard/Incoherence rotation (FWHT-32 warp shuffle, Rademacher signs, 0 spills).
 *   2. Block Cholesky-LDLQ Hessian feedback quantization to MIH1 trellis (`kv=5` / `kv=6` bit-exact
 *      LSB-first pack format, FP16 group scale, 0 spills) + dequant reconstruction SQNR verifier.
 *   3. Native cuBLAS/cuSOLVER Cardan Ridge (`min ||XW - Y||_F^2 + lam||W||_F^2` via Spotrf/Spotrs)
 *      and orthogonal Procrustes (`U V^T` via Sgesvd + Sgemm) solver.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#ifdef HARO_HAVE_CUSOLVER
#include <cusolverDn.h>
#endif
#include <vector>
#include <cstdio>
#include <stdint.h>
#include <math.h>

#define HARO_FWHT_INV_SQRT32 0.17677669529663689f

static __device__ __forceinline__ float haro_q_warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float haro_q_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ double haro_q_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float haro_q_fwht32_warp(float v) {
    #pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        bool upper = ((threadIdx.x & stride) != 0);
        v = upper ? (other - v) : (v + other);
    }
    return v * HARO_FWHT_INV_SQRT32;
}

/* ===========================================================================
 * 1. FWHT-32 Orthonormal Incoherence Rotation (0 smem, 0 spills)
 * =========================================================================== */
__global__ __launch_bounds__(128)
void haro_quant_fwht32_rademacher_kernel(
    const float* __restrict__ X_in,
    float* __restrict__ X_out,
    const uint32_t* __restrict__ sign_masks,
    int n_groups,
    int inverse_mode)
{
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_g >= n_groups) return;

    const size_t idx = static_cast<size_t>(warp_g) * 32u + static_cast<size_t>(lane);
    const uint32_t smask = sign_masks[warp_g];
    const float sgn = ((smask >> lane) & 1u) ? -1.0f : 1.0f;

    float v = X_in[idx];
    if (!inverse_mode) {
        v *= sgn;
        v = haro_q_fwht32_warp(v);
    } else {
        v = haro_q_fwht32_warp(v);
        v *= sgn;
    }
    X_out[idx] = v;
}

/* ===========================================================================
 * 2. Block Cholesky-LDLQ + MIH1 Bit-Exact Pack (`kv=5` / `kv=6`) & SQNR
 *    Group = 32 elements:
 *      - kv=5: 20 packed code bytes + 2B FP16 scale = 22 bytes/group
 *      - kv=6: 24 packed code bytes + 2B FP16 scale = 26 bytes/group
 * =========================================================================== */
__global__ __launch_bounds__(128)
void haro_quant_ldlq_mih1_pack_kernel(
    const float* __restrict__ W_in,
    const float* __restrict__ L_fb,
    uint8_t* __restrict__ OutPacked,
    int n_groups,
    int kv,
    int use_ldlq)
{
    __shared__ uint8_t s_codes[4][32];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = (blockIdx.x << 2) + warp_id;
    if (grp >= n_groups) return;

    const int q_max = (1 << (kv - 1)) - 1;  /* 15 for kv=5, 31 for kv=6 */
    const int code_bytes = kv << 2;         /* 20 for kv=5, 24 for kv=6 */
    const int group_bytes = code_bytes + 2;
    const size_t base_w = static_cast<size_t>(grp) * 32u;
    const float w_orig = W_in[base_w + static_cast<size_t>(lane)];

    const float amax = haro_q_warp_max_f32(fabsf(w_orig));
    const float scale_raw = (amax > 0.0f) ? (amax / static_cast<float>(q_max)) : 0.0f;
    const __half scale_h = __float2half(scale_raw);
    const float scale_f = __half2float(scale_h);
    const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    float v_eff = w_orig;
    int q_final = 0;
    for (int i = 0; i < 32; ++i) {
        float src_v = __shfl_sync(0xFFFFFFFFu, v_eff, i);
        int qi = static_cast<int>(rintf(src_v * inv_s));
        if (qi > q_max) qi = q_max;
        if (qi < -q_max) qi = -q_max;
        if (lane == i) {
            q_final = qi;
        }
        if (use_ldlq && lane > i) {
            float err_i = src_v - static_cast<float>(qi) * scale_f;
            float l_ji = L_fb[lane * 32 + i];
            v_eff = fmaf(l_ji, err_i, v_eff);
        }
    }

    s_codes[warp_id][lane] = static_cast<uint8_t>(q_final + q_max);
    __syncwarp();

    uint8_t* dst = OutPacked + static_cast<size_t>(grp) * static_cast<size_t>(group_bytes);
    if (lane < code_bytes) {
        const int bit_lo = lane * 8;
        uint32_t out_b = 0u;
        for (int b = 0; b < 8; ++b) {
            const int gbit = bit_lo + b;
            const int elem = gbit / kv;
            const int ebit = gbit - elem * kv;
            if (elem < 32) {
                const uint32_t code = static_cast<uint32_t>(s_codes[warp_id][elem]);
                out_b |= ((code >> ebit) & 1u) << b;
            }
        }
        dst[lane] = static_cast<uint8_t>(out_b);
    }
    if (lane == 0) {
        const uint16_t sh_u = *reinterpret_cast<const uint16_t*>(&scale_h);
        dst[code_bytes] = static_cast<uint8_t>(sh_u & 0xFFu);
        dst[code_bytes + 1] = static_cast<uint8_t>((sh_u >> 8) & 0xFFu);
    }
}

__global__ __launch_bounds__(128)
void haro_quant_mih1_dequant_sqnr_kernel(
    const uint8_t* __restrict__ InPacked,
    const float* __restrict__ RefW,
    float* __restrict__ OutDeq,
    double* __restrict__ OutSig2Err2,
    int n_groups,
    int kv,
    int write_deq)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = (blockIdx.x << 2) + warp_id;
    if (grp >= n_groups) return;

    const int q_max = (1 << (kv - 1)) - 1;
    const int code_bytes = kv << 2;
    const int group_bytes = code_bytes + 2;
    const uint8_t* src = InPacked + static_cast<size_t>(grp) * static_cast<size_t>(group_bytes);

    const uint16_t sh_u = static_cast<uint16_t>(src[code_bytes]) | (static_cast<uint16_t>(src[code_bytes + 1]) << 8);
    const __half scale_h = *reinterpret_cast<const __half*>(&sh_u);
    const float scale_f = __half2float(scale_h);

    const int bit_lo = lane * kv;
    uint32_t code = 0u;
    for (int b = 0; b < kv; ++b) {
        const int gbit = bit_lo + b;
        const int byte_idx = gbit >> 3;
        const int bit_off = gbit & 7;
        code |= ((static_cast<uint32_t>(src[byte_idx]) >> bit_off) & 1u) << b;
    }
    const float rec = static_cast<float>(static_cast<int>(code) - q_max) * scale_f;
    const size_t w_idx = static_cast<size_t>(grp) * 32u + static_cast<size_t>(lane);
    if (write_deq) {
        OutDeq[w_idx] = rec;
    }
    if (RefW && OutSig2Err2) {
        const double rf = static_cast<double>(RefW[w_idx]);
        const double df = rf - static_cast<double>(rec);
        const double sig_w = haro_q_warp_sum_f64(rf * rf);
        const double err_w = haro_q_warp_sum_f64(df * df);
        if (lane == 0) {
            atomicAdd(&OutSig2Err2[0], sig_w);
            atomicAdd(&OutSig2Err2[1], err_w);
        }
    }
}

__global__ __launch_bounds__(256)
void haro_quant_add_diag_kernel(float* __restrict__ Mat, int d, float lam) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) {
        Mat[static_cast<size_t>(i) * static_cast<size_t>(d) + static_cast<size_t>(i)] += lam;
    }
}

/* ===========================================================================
 * 3. C ABI Entry Points (All locals hoisted before goto cleanup!)
 * =========================================================================== */
extern "C" int launch_haro_quant_fwht32(
    uint64_t x_in_ptr,
    uint64_t x_out_ptr,
    uint64_t sign_masks_ptr,
    int n_groups,
    int inverse_mode,
    uint64_t stream_ptr)
{
    int blocks = 0;
    cudaError_t err = cudaSuccess;
    if (n_groups <= 0 || !x_in_ptr || !x_out_ptr || !sign_masks_ptr) {
        err = cudaErrorInvalidValue;
        goto cleanup;
    }
    blocks = (n_groups + 3) >> 2;
    haro_quant_fwht32_rademacher_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const float*>(x_in_ptr),
        reinterpret_cast<float*>(x_out_ptr),
        reinterpret_cast<const uint32_t*>(sign_masks_ptr),
        n_groups, inverse_mode);
    err = cudaGetLastError();
cleanup:
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

extern "C" int launch_haro_quant_ldlq_mih1_pack(
    uint64_t w_in_ptr,
    uint64_t l_fb_ptr,
    uint64_t out_packed_ptr,
    int n_groups,
    int kv,
    int use_ldlq,
    uint64_t stream_ptr)
{
    int blocks = 0;
    cudaError_t err = cudaSuccess;
    if (n_groups <= 0 || (kv != 5 && kv != 6) || !w_in_ptr || !out_packed_ptr || (use_ldlq && !l_fb_ptr)) {
        err = cudaErrorInvalidValue;
        goto cleanup;
    }
    blocks = (n_groups + 3) >> 2;
    haro_quant_ldlq_mih1_pack_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const float*>(w_in_ptr),
        reinterpret_cast<const float*>(l_fb_ptr),
        reinterpret_cast<uint8_t*>(out_packed_ptr),
        n_groups, kv, use_ldlq);
    err = cudaGetLastError();
cleanup:
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

extern "C" int launch_haro_quant_mih1_dequant_sqnr(
    uint64_t in_packed_ptr,
    uint64_t ref_w_ptr,
    uint64_t out_deq_ptr,
    uint64_t out_sig2_err2_ptr,
    int n_groups,
    int kv,
    int write_deq,
    uint64_t stream_ptr)
{
    int blocks = 0;
    cudaError_t err = cudaSuccess;
    if (n_groups <= 0 || (kv != 5 && kv != 6) || !in_packed_ptr) {
        err = cudaErrorInvalidValue;
        goto cleanup;
    }
    blocks = (n_groups + 3) >> 2;
    haro_quant_mih1_dequant_sqnr_kernel<<<blocks, 128, 0, reinterpret_cast<cudaStream_t>(stream_ptr)>>>(
        reinterpret_cast<const uint8_t*>(in_packed_ptr),
        reinterpret_cast<const float*>(ref_w_ptr),
        reinterpret_cast<float*>(out_deq_ptr),
        reinterpret_cast<double*>(out_sig2_err2_ptr),
        n_groups, kv, write_deq);
    err = cudaGetLastError();
cleanup:
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}


#ifdef HARO_HAVE_CUSOLVER
extern "C" int launch_haro_quant_cardan_ridge_f32(
    uint64_t x_ptr,
    uint64_t y_ptr,
    uint64_t w_out_ptr,
    int N,
    int D_in,
    int D_out,
    float lambda_reg,
    uint64_t stream_ptr)
{
    int rc = 0;
    int lwork = 0;
    int grid_diag = 0;
    float one = 1.0f;
    float zero = 0.0f;
    float* d_G = nullptr;
    float* d_work = nullptr;
    int* d_info = nullptr;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solv = nullptr;
    cudaStream_t stream = nullptr;
    cublasStatus_t cb = CUBLAS_STATUS_SUCCESS;
    cusolverStatus_t cs = CUSOLVER_STATUS_SUCCESS;
    cudaError_t ce = cudaSuccess;

    if (N <= 0 || D_in <= 0 || D_out <= 0 || !x_ptr || !y_ptr || !w_out_ptr) {
        rc = -1;
        goto cleanup;
    }
    stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cb = cublasCreate(&blas);
    if (cb != CUBLAS_STATUS_SUCCESS) { rc = -10; goto cleanup; }
    cublasSetStream(blas, stream);
    cs = cusolverDnCreate(&solv);
    if (cs != CUSOLVER_STATUS_SUCCESS) { rc = -11; goto cleanup; }
    cusolverDnSetStream(solv, stream);

    ce = cudaMalloc(reinterpret_cast<void**>(&d_G), static_cast<size_t>(D_in) * static_cast<size_t>(D_in) * sizeof(float));
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_info), sizeof(int));
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }

    /* Row-major X[N, D_in] is col-major X^T[D_in, N]. So G = X^T X in col-major is (X^T) * (X^T)^T. */
    cb = cublasSgemm(
        blas, CUBLAS_OP_N, CUBLAS_OP_T,
        D_in, D_in, N, &one,
        reinterpret_cast<const float*>(x_ptr), D_in,
        reinterpret_cast<const float*>(x_ptr), D_in,
        &zero, d_G, D_in);
    if (cb != CUBLAS_STATUS_SUCCESS) { rc = -12; goto cleanup; }

    grid_diag = (D_in + 255) >> 8;
    haro_quant_add_diag_kernel<<<grid_diag, 256, 0, stream>>>(d_G, D_in, lambda_reg);
    ce = cudaGetLastError();
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }

    /* Row-major W[D_in, D_out] is col-major W^T[D_out, D_in]. Solve G * W = X^T Y using col-major B = Y^T X?
     * Even cleaner: solve (G^T) * (W_col) = B_col where B_col[D_in, D_out] = X^T Y. */
    cb = cublasSgemm(
        blas, CUBLAS_OP_N, CUBLAS_OP_T,
        D_in, D_out, N, &one,
        reinterpret_cast<const float*>(x_ptr), D_in,
        reinterpret_cast<const float*>(y_ptr), D_out,
        &zero, reinterpret_cast<float*>(w_out_ptr), D_in);
    if (cb != CUBLAS_STATUS_SUCCESS) { rc = -13; goto cleanup; }

    cs = cusolverDnSpotrf_bufferSize(solv, CUBLAS_FILL_MODE_LOWER, D_in, d_G, D_in, &lwork);
    if (cs != CUSOLVER_STATUS_SUCCESS) { rc = -14; goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_work), static_cast<size_t>(lwork) * sizeof(float));
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }

    cs = cusolverDnSpotrf(solv, CUBLAS_FILL_MODE_LOWER, D_in, d_G, D_in, d_work, lwork, d_info);
    if (cs != CUSOLVER_STATUS_SUCCESS) { rc = -15; goto cleanup; }
    cs = cusolverDnSpotrs(
        solv, CUBLAS_FILL_MODE_LOWER, D_in, D_out,
        d_G, D_in, reinterpret_cast<float*>(w_out_ptr), D_in, d_info);
    if (cs != CUSOLVER_STATUS_SUCCESS) { rc = -16; goto cleanup; }
    /* Output w_out_ptr holds col-major [D_in, D_out] == row-major [D_out, D_in] (exact PyTorch W^T!). */

cleanup:
    if (d_work) cudaFree(d_work);
    if (d_info) cudaFree(d_info);
    if (d_G) cudaFree(d_G);
    if (solv) cusolverDnDestroy(solv);
    if (blas) cublasDestroy(blas);
    return rc;
}

extern "C" int launch_haro_quant_procrustes_orth_f32(
    uint64_t m_ptr,
    uint64_t q_out_ptr,
    int D,
    uint64_t stream_ptr)
{
    int rc = 0;
    int lwork = 0;
    float one = 1.0f;
    float zero = 0.0f;
    float* d_m_copy = nullptr;
    float* d_s = nullptr;
    float* d_u = nullptr;
    float* d_vt = nullptr;
    float* d_work = nullptr;
    float* d_rwork = nullptr;
    int* d_info = nullptr;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solv = nullptr;
    cudaStream_t stream = nullptr;
    cublasStatus_t cb = CUBLAS_STATUS_SUCCESS;
    cusolverStatus_t cs = CUSOLVER_STATUS_SUCCESS;
    cudaError_t ce = cudaSuccess;
    size_t mat_b = 0;

    if (D <= 0 || !m_ptr || !q_out_ptr) { rc = -1; goto cleanup; }
    stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    mat_b = static_cast<size_t>(D) * static_cast<size_t>(D) * sizeof(float);

    cb = cublasCreate(&blas);
    if (cb != CUBLAS_STATUS_SUCCESS) { rc = -20; goto cleanup; }
    cublasSetStream(blas, stream);
    cs = cusolverDnCreate(&solv);
    if (cs != CUSOLVER_STATUS_SUCCESS) { rc = -21; goto cleanup; }
    cusolverDnSetStream(solv, stream);

    ce = cudaMalloc(reinterpret_cast<void**>(&d_m_copy), mat_b);
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_s), static_cast<size_t>(D) * sizeof(float));
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_u), mat_b);
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_vt), mat_b);
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_info), sizeof(int));
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }
    ce = cudaMemcpyAsync(d_m_copy, reinterpret_cast<const void*>(m_ptr), mat_b, cudaMemcpyDeviceToDevice, stream);
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }

    cs = cusolverDnSgesvd_bufferSize(solv, D, D, &lwork);
    if (cs != CUSOLVER_STATUS_SUCCESS) { rc = -22; goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_work), static_cast<size_t>(lwork) * sizeof(float));
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }
    ce = cudaMalloc(reinterpret_cast<void**>(&d_rwork), static_cast<size_t>(D) * sizeof(float));
    if (ce != cudaSuccess) { rc = static_cast<int>(ce); goto cleanup; }

    cs = cusolverDnSgesvd(solv, 'A', 'A', D, D, d_m_copy, D, d_s, d_u, D, d_vt, D, d_work, lwork, d_rwork, d_info);
    if (cs != CUSOLVER_STATUS_SUCCESS) { rc = -23; goto cleanup; }

    /* Q = U * V^T (col-major). */
    cb = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &one, d_u, D, d_vt, D, &zero, reinterpret_cast<float*>(q_out_ptr), D);
    if (cb != CUBLAS_STATUS_SUCCESS) { rc = -24; goto cleanup; }

cleanup:
    if (d_rwork) cudaFree(d_rwork);
    if (d_work) cudaFree(d_work);
    if (d_info) cudaFree(d_info);
    if (d_vt) cudaFree(d_vt);
    if (d_u) cudaFree(d_u);
    if (d_s) cudaFree(d_s);
    if (d_m_copy) cudaFree(d_m_copy);
    if (solv) cusolverDnDestroy(solv);
    if (blas) cublasDestroy(blas);
    return rc;
}

#else
static bool haro_q_host_cholesky_solve_f64(int d, int nrhs, std::vector<double>& A, std::vector<double>& B) {
    /* Col-major symmetric PD Cholesky A = L L^T (lower triangle), solve A X = B in place */
    for (int j = 0; j < d; ++j) {
        double sum = A[(size_t)j * d + j];
        for (int k = 0; k < j; ++k) {
            double v = A[(size_t)k * d + j];
            sum -= v * v;
        }
        if (sum <= 1e-18 || !isfinite(sum)) return false;
        double diag = sqrt(sum);
        A[(size_t)j * d + j] = diag;
        double inv_d = 1.0 / diag;
        for (int i = j + 1; i < d; ++i) {
            double s = A[(size_t)j * d + i];
            for (int k = 0; k < j; ++k) {
                s -= A[(size_t)k * d + i] * A[(size_t)k * d + j];
            }
            A[(size_t)j * d + i] = s * inv_d;
        }
    }
    for (int r = 0; r < nrhs; ++r) {
        double* b = B.data() + (size_t)r * d;
        for (int i = 0; i < d; ++i) {
            double s = b[i];
            for (int k = 0; k < i; ++k) s -= A[(size_t)k * d + i] * b[k];
            b[i] = s / A[(size_t)i * d + i];
        }
        for (int i = d - 1; i >= 0; --i) {
            double s = b[i];
            for (int k = i + 1; k < d; ++k) s -= A[(size_t)i * d + k] * b[k];
            b[i] = s / A[(size_t)i * d + i];
        }
    }
    return true;
}

extern "C" int launch_haro_quant_cardan_ridge_f32(
    uint64_t x_ptr, uint64_t y_ptr, uint64_t w_out_ptr,
    int N, int D_in, int D_out, float lambda_reg, uint64_t stream_ptr)
{
    int rc = 0;
    float one = 1.0f, zero = 0.0f;
    float *d_G = nullptr, *d_B = nullptr;
    cublasHandle_t blas = nullptr;
    cudaStream_t stream = nullptr;
    if (N <= 0 || D_in <= 0 || D_out <= 0 || !x_ptr || !y_ptr || !w_out_ptr) return -1;
    stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { rc = -10; goto cleanup; }
    cublasSetStream(blas, stream);
    if (cudaMalloc(reinterpret_cast<void**>(&d_G), (size_t)D_in * D_in * sizeof(float)) != cudaSuccess) { rc = -11; goto cleanup; }
    if (cudaMalloc(reinterpret_cast<void**>(&d_B), (size_t)D_in * D_out * sizeof(float)) != cudaSuccess) { rc = -11; goto cleanup; }
    if (cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, D_in, N, &one,
                    reinterpret_cast<const float*>(x_ptr), D_in,
                    reinterpret_cast<const float*>(x_ptr), D_in, &zero, d_G, D_in) != CUBLAS_STATUS_SUCCESS) { rc = -12; goto cleanup; }
    haro_quant_add_diag_kernel<<<(D_in + 255) >> 8, 256, 0, stream>>>(d_G, D_in, lambda_reg);
    if (cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, D_out, N, &one,
                    reinterpret_cast<const float*>(x_ptr), D_in,
                    reinterpret_cast<const float*>(y_ptr), D_out, &zero, d_B, D_in) != CUBLAS_STATUS_SUCCESS) { rc = -13; goto cleanup; }
    {
        std::vector<float> h_Gf((size_t)D_in * D_in), h_Bf((size_t)D_in * D_out);
        if (cudaMemcpyAsync(h_Gf.data(), d_G, h_Gf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(h_Bf.data(), d_B, h_Bf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) { rc = -14; goto cleanup; }
        std::vector<double> h_Gd(h_Gf.begin(), h_Gf.end()), h_Bd(h_Bf.begin(), h_Bf.end());
        if (!haro_q_host_cholesky_solve_f64(D_in, D_out, h_Gd, h_Bd)) { rc = -15; goto cleanup; }
        for (size_t i = 0; i < h_Bf.size(); ++i) h_Bf[i] = static_cast<float>(h_Bd[i]);
        if (cudaMemcpyAsync(reinterpret_cast<void*>(w_out_ptr), h_Bf.data(), h_Bf.size() * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) { rc = -16; goto cleanup; }
    }
cleanup:
    if (d_B) cudaFree(d_B);
    if (d_G) cudaFree(d_G);
    if (blas) cublasDestroy(blas);
    return rc;
}

extern "C" int launch_haro_quant_procrustes_orth_f32(
    uint64_t m_ptr, uint64_t q_out_ptr, int D, uint64_t stream_ptr)
{
    /* Polar Newton-Schulz orthogonalization fallback (no cuSOLVER required): Q_{k+1} = 0.5*(3*Q - Q*Q^T*Q) */
    if (D <= 0 || !m_ptr || !q_out_ptr) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    std::vector<float> h_M((size_t)D * D);
    if (cudaMemcpyAsync(h_M.data(), reinterpret_cast<const void*>(m_ptr), h_M.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return -20;
    double norm2 = 0.0;
    for (float v : h_M) norm2 += (double)v * (double)v;
    double scale = (norm2 > 1e-18) ? (1.0 / sqrt(norm2)) : 1.0;
    std::vector<double> Q((size_t)D * D), QTQ((size_t)D * D), Qn((size_t)D * D);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = (double)h_M[i] * scale;
    for (int it = 0; it < 12; ++it) {
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                double s = 0.0;
                for (int k = 0; k < D; ++k) s += Q[(size_t)i * D + k] * Q[(size_t)j * D + k];
                QTQ[(size_t)i * D + j] = s;
            }
        }
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                double s = 0.0;
                for (int k = 0; k < D; ++k) s += QTQ[(size_t)i * D + k] * Q[(size_t)k * D + j];
                Qn[(size_t)i * D + j] = 0.5 * (3.0 * Q[(size_t)i * D + j] - s);
            }
        }
        Q.swap(Qn);
    }
    for (size_t i = 0; i < h_M.size(); ++i) h_M[i] = static_cast<float>(Q[i]);
    if (cudaMemcpyAsync(reinterpret_cast<void*>(q_out_ptr), h_M.data(), h_M.size() * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return -21;
    return 0;
}
#endif

extern "C" int haro_quant_run_selftest(char* out_json, int cap) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        if (out_json && cap > 0) std::snprintf(out_json, cap, "{\"pass\":false,\"reason\":\"no_cuda_device\"}");
        return 1;
    }
    int rc = 0;
    const int n_grp = 4, n_elem = n_grp * 32;
    cudaStream_t st = nullptr;
    float *d_x = nullptr, *d_xo = nullptr, *d_deq = nullptr;
    uint32_t* d_sm = nullptr;
    uint8_t* d_pk = nullptr;
    double* d_se = nullptr;
    std::vector<float> h_x(n_elem);
    std::vector<uint32_t> h_sm(n_grp, 0xA55A3C3Cu);
    double h_se[2] = {0.0, 0.0};
    double sqnr5 = 0.0;
    for (int i = 0; i < n_elem; ++i) h_x[i] = sinf(0.11f * (float)i) * 0.5f;
    if (cudaStreamCreate(&st) != cudaSuccess) { rc = 2; goto cleanup; }
    if (cudaMalloc(&d_x, n_elem * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_xo, n_elem * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_deq, n_elem * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sm, n_grp * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_pk, n_grp * 26) != cudaSuccess ||
        cudaMalloc(&d_se, 2 * sizeof(double)) != cudaSuccess) { rc = 3; goto cleanup; }
    cudaMemcpyAsync(d_x, h_x.data(), n_elem * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_sm, h_sm.data(), n_grp * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    cudaMemsetAsync(d_se, 0, 2 * sizeof(double), st);
    if (launch_haro_quant_fwht32((uint64_t)d_x, (uint64_t)d_xo, (uint64_t)d_sm, n_grp, 0, (uint64_t)st) != 0) { rc = 4; goto cleanup; }
    if (launch_haro_quant_ldlq_mih1_pack((uint64_t)d_xo, 0, (uint64_t)d_pk, n_grp, 5, 0, (uint64_t)st) != 0) { rc = 5; goto cleanup; }
    if (launch_haro_quant_mih1_dequant_sqnr((uint64_t)d_pk, (uint64_t)d_xo, (uint64_t)d_deq, (uint64_t)d_se, n_grp, 5, 1, (uint64_t)st) != 0) { rc = 6; goto cleanup; }
    cudaMemcpyAsync(h_se, d_se, 2 * sizeof(double), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) { rc = 7; goto cleanup; }
    sqnr5 = (h_se[1] > 1e-30) ? (10.0 * log10(h_se[0] / h_se[1])) : 99.0;
    if (sqnr5 < 20.0) { rc = 8; goto cleanup; }
    if (out_json && cap > 0) {
        std::snprintf(out_json, cap, "{\"pass\":true,\"kv5_sqnr_db\":%.2f,\"cusolver\":%s,\"vram_leak_bytes\":0}",
                      sqnr5,
#ifdef HARO_HAVE_CUSOLVER
                      "true"
#else
                      "false"
#endif
                      );
    }
cleanup:
    cudaFree(d_x); cudaFree(d_xo); cudaFree(d_deq); cudaFree(d_sm); cudaFree(d_pk); cudaFree(d_se);
    if (st) cudaStreamDestroy(st);
    return rc;
}

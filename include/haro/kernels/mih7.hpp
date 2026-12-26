// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstddef>
struct CUstream_st;
namespace haro::kernels::mih7 {
using U=uint32_t;
constexpr U cold=0xffffffffu;
constexpr size_t lease_bytes=64ull<<20, plan_bytes=4ull<<20;
constexpr size_t required(U n){return plan_bytes+size_t(n)*122880;}
static_assert(required(512)==lease_bytes);
struct Role {
    const uint8_t* data;
    uint64_t generation;
    U bytes, id, slot, stamp;
    U k, flags; // bit 0 signed H128, bit 1 inverse H16, bit 2 row FP16 scale (v4), bit 3 tile FWHT (v4)
};
// The legacy plan stores a descriptor stride, never a flat expert size.
constexpr size_t descriptor_bytes=3*sizeof(Role);
constexpr bool valid_pitch(int64_t pitch,bool v7){
    return pitch==int64_t(v7?descriptor_bytes:16);
}
struct Owner { U id,stamp,k,reserved; };
struct View {
    const Role* roles;
    const Owner* owners;
    uint64_t generation;
    U layer,slots;
};
struct Request {
    View view;
    const float* input;
    const int32_t* ids;
    const float* weights;
    void* arena;
    size_t capacity;
    U* latch; // 16 words, clear once before the transaction, check before commit
    U n,sms;
    bool approx;
};
struct Matrix {
    const uint8_t* data;
    uint64_t bytes;
    U rows,cols,k,flags;
};
constexpr U width(U hits,bool approx){return approx && hits>=3?8:2;}
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
constexpr U stride(U k){return 16384+65536*k;}
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
constexpr U stride_v4(U k,bool down){return 65536u*k+(down?4096u:1024u);}
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
constexpr U role_stride(U k,bool down,U flags){return (flags&4u)?stride_v4(k,down):stride(k);}
constexpr U grid(U sms){return sms*8;}
int project(const Request&,CUstream_st*);
int combine(const Request&,const float* shared,const float* gate,float* out,CUstream_st*);
int dense(Matrix,const float* input,float* result,U n,bool approx,U sms,void* arena,
          size_t capacity,U* latch,CUstream_st*);

// Profile 1 projection. The matrix points at the original compact bytes.
// K-quant ssm_out blocks cross native head boundaries. Reorder x, not codes.
struct Linear {
    Matrix matrix;
    U fmt,sms;
    bool approx,permute_x,permute_out;
};
enum Input : U { f32, f16, bf16 };
constexpr U stripe7=32, stride7=8192;
constexpr size_t work7=stripe7*(stride7+32);
int apply(const Linear&,const void* x,Input kind,const uint16_t* lo,U ldx,
          float* y,U ldy,U n,float* scratch,U* latch,CUstream_st*);
int lookup(const Linear&,const int32_t* ids,int token,U n,float* y,U* latch,CUstream_st*);
int normalize(const float* r,const float* norm,float eps,float* xn,U n,U* latch,CUstream_st*);
int mix(const float* xn,const float* up,float* y,U n,U* latch,CUstream_st*);
int activate(float* gate,const float* up,U n,U* latch,CUstream_st*);
int gates(float* alpha,float* beta,const float* dt,const float* a,U n,U* latch,CUstream_st*);
}

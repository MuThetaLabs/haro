// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/v095_policy.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "haro/kernels/q8_1_finite.hpp"
#include "haro/kernels/native_mmvq.hpp"
namespace haro::kernels::v095 {
inline bool flag(const char* key) {
    const char* v = std::getenv(key);
    return v && std::strcmp(v, "1") == 0;
}
inline bool tensor_device() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int last = -1, major = 0;
    if (last != dev) {
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        last = dev;
    }
    return major >= 8;
}
inline bool dense_on() {
    return haro::v095::q8_on();
}
// One m16n8k32 fragment. A holds tokens, B holds output rows.
// A and B scales change every 32 columns. Never accumulate across scale boundaries in s32.
__device__ __forceinline__ int4 dot32(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                     unsigned b0, unsigned b1) {
    int4 z = make_int4(0,0,0,0);
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(z.x), "+r"(z.y), "+r"(z.z), "+r"(z.w)
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#endif
    return z;
}
struct X32 { half2 ds; signed char q[32]; };
struct W32 { half d; signed char q[32]; };
static_assert(sizeof(X32)==36 && sizeof(W32)==34, "Q8 block layout");
static __global__ void pack_x(const uint16_t* x, int ld, X32* dst, int count, int blocks, bool bf16) {
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (b >= count) return;
    const int j = threadIdx.x & 31;
    const unsigned short bits=x[(size_t)(b / blocks)*ld+(b % blocks)*32+j];
    const float val = bf16 ? __uint_as_float(unsigned(bits)<<16) : __half2float(__ushort_as_half(bits));
    float mx = fabsf(val), sum = val;
    for (int o=16; o; o>>=1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        sum += __shfl_xor_sync(0xffffffff, sum, o);
    }
    const float scale = q8_1_finite(mx / 127.f);
    dst[b].q[j] = q8_1_quant(val, scale, mx);
    if (!j) dst[b].ds = q8_1_ds(scale, sum);
}
__device__ __forceinline__ unsigned word(const signed char* q) {
    // A raw Q8_0 row may start on a half-word boundary.
    const auto* p = reinterpret_cast<const unsigned short*>(q);
    return unsigned(p[0]) | (unsigned(p[1]) << 16);
}
// The resident Q8 path sums two independent signed 16-byte dots per block.
// Use A=16 output rows and B=8 tokens. Zero the other half of B in each MMA.
// Combining both halves before scaling would change the native FP32 tree.
static __global__ void __launch_bounds__(256) q8_tile_exact16(
        const signed char* __restrict__ codes, const half* __restrict__ scales,
        const X32* __restrict__ x, float* __restrict__ y, int m, int n, int nb) {
    const int tid=threadIdx.x, lane=tid&31, warp=tid>>5, g=lane>>2, j=lane&3;
    const int col=int(blockIdx.x)*16+g;
    __shared__ float4 part[16][33];
    float4 accum[4]={};
    // c = 2*warp + half + 16*phase (mod 32). Preserve c += 32.
    for (int start=warp;start<nb;start+=16) {
        #pragma unroll
        for (int phase=0;phase<2;++phase) {
            const int b=start+8*phase;
            const int w0=col*nb+b, w1=w0+8*nb;
            const unsigned* a0=reinterpret_cast<const unsigned*>(codes)+8*w0+j;
            const unsigned* a1=reinterpret_cast<const unsigned*>(codes)+8*w1+j;
            const X32& xb=x[(g<m?g:0)*nb+b];
            const unsigned* q=reinterpret_cast<const unsigned*>(xb.q)+j;
            const float d=__low2float(xb.ds);
            const float l=__shfl_sync(0xffffffffu,d,8*j);
            const float h=__shfl_sync(0xffffffffu,d,8*j+4);
            const float s=__half2float(scales[w0]), t=__half2float(scales[w1]);
            const int4 lo=dot32(a0[0],a1[0],a0[4],a1[4],q[0],0u);
            const int4 hi=dot32(a0[0],a1[0],a0[4],a1[4],0u,q[4]);
            #pragma unroll
            for (int u=0;u<2;++u) {
                const int4 z=u ? hi : lo;
                float4& dst=accum[phase*2+u];
                dst.x=fmaf(float(z.x),s*l,dst.x);
                dst.y=fmaf(float(z.y),s*h,dst.y);
                dst.z=fmaf(float(z.z),t*l,dst.z);
                dst.w=fmaf(float(z.w),t*h,dst.w);
            }
        }
    }
    #pragma unroll
    for (int u=0;u<2;++u) {
        const float4 a=accum[u], b=accum[u+2];
        part[warp*2+u][lane]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    }
    __syncthreads();
    #pragma unroll
    for (int h=0;h<2;++h) {
        const int elem=tid/16+h*16, r=tid&15;
        float4 a=part[r][elem];
        #pragma unroll
        for (int off=8;off;off>>=1) {
            a.x+=__shfl_xor_sync(0xffffffffu,a.x,off,16);
            a.y+=__shfl_xor_sync(0xffffffffu,a.y,off,16);
            a.z+=__shfl_xor_sync(0xffffffffu,a.z,off,16);
            a.w+=__shfl_xor_sync(0xffffffffu,a.w,off,16);
        }
        const int t=2*(elem&3), c=int(blockIdx.x)*16+(elem>>2);
        if (!r && t<m) { y[t*n+c]=a.x; y[t*n+c+8]=a.z; }
        if (!r && t+1<m) { y[(t+1)*n+c]=a.y; y[(t+1)*n+c+8]=a.w; }
    }
}
template<int BM, bool Packed>
static __global__ void q8_tile(const X32* x, const W32* w, const signed char* codes, const half* scales,
                              float* y, int m, int n, int nb, int ld) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, j = (lane & 3) * 4;
    const int row = blockIdx.y * BM + (warp >> 1)*16 + g;
    const int col = blockIdx.x * 64 + (warp & 1)*32;
    float4 acc[4] = {};
    for (int kb=0; kb<nb; kb+=2) {
        #pragma unroll
        for (int u=0; u<2; ++u) {
            const int b=kb+u;
            if (b>=nb) break;
            const X32* x0 = x + (size_t)(row<m ? row : 0)*nb + b;
            const X32* x1 = x + (size_t)(row+8<m ? row+8 : 0)*nb + b;
            const float ax=__low2float(x0->ds), bx=__low2float(x1->ds);
            const unsigned a0=word(x0->q+j), a1=word(x1->q+j);
            const unsigned a2=word(x0->q+j+16), a3=word(x1->q+j+16);
            #pragma unroll
            for (int t=0;t<4;++t) {
                const int c=col+t*8+g;
                const size_t wi=(size_t)(c<n ? c : 0)*nb+b;
                const signed char* q=Packed ? codes+wi*32 : w[wi].q;
                float wd=__half2float(Packed ? scales[wi] : w[wi].d);
                const int4 z=dot32(a0,a1,a2,a3,word(q+j),word(q+j+16));
                const float d0=__shfl_sync(0xffffffff,wd,(lane&3)*8);
                const float d1=__shfl_sync(0xffffffff,wd,(lane&3)*8+4);
                acc[t].x=fmaf(float(z.x), ax*d0,acc[t].x);
                acc[t].y=fmaf(float(z.y), ax*d1,acc[t].y);
                acc[t].z=fmaf(float(z.z), bx*d0,acc[t].z);
                acc[t].w=fmaf(float(z.w), bx*d1,acc[t].w);
            }
        }
    }
    #pragma unroll
    for (int t=0;t<4;++t) {
        const int c=col+8*t+2*(lane&3);
        if (c<n) {
            if (row<m) { y[(size_t)row*ld+c]=acc[t].x; y[(size_t)row*ld+c+1]=acc[t].y; }
            if (row+8<m) { y[(size_t)(row+8)*ld+c]=acc[t].z; y[(size_t)(row+8)*ld+c+1]=acc[t].w; }
        }
    }
}
// FC only. Q8_1 input is either producer-owned or quantized into the GEMM's existing scratch.
inline bool project(const void* w, const void* xq, float* y, int m, int n, int k, void* stream,
                    int ld=0, const uint16_t* x16=nullptr, int ldx=0, size_t capacity=0, bool bf16=false, bool shared_input=false) {
    if ((shared_input ? (!haro::v095::ri708().shared || x16!=nullptr) : !dense_on()) || m<4 || n<=0 || (n&1) || k<=0 || k%32 || !w || !xq || !y || !tensor_device()) return false;
    if (!ld) ld=n;
    if (!ldx) ldx=k;
    if (ld<n || ldx<k || m>65535*16 || n>=248320) return false;
    const int nb=k/32;
    const int8_t* codes=nullptr;
    const void* sd=nullptr;
    int pk=0,pn=0;
    const bool packed=native_q8_0_packed_lookup(w,&codes,&sd,&pk,&pn);
    if (packed && (pk!=k || pn!=n || !codes || !sd)) return false;
    const auto cs=static_cast<cudaStream_t>(stream);
    const auto* xp=static_cast<const X32*>(xq);
    if (x16) {
        if (size_t(m)*nb>capacity/sizeof(X32) || (size_t)m*nb>0x7ffffff0u) return false;
        pack_x<<<(m*nb+7)/8,256,0,cs>>>(x16,ldx,
                                          const_cast<X32*>(xp),m*nb,nb,bf16);
    }
    const auto* ww=static_cast<const W32*>(w);
    const auto* sc=static_cast<const half*>(sd);
    const int bm=m>=64 ? 64 : 16;
    haro::v095::trace(x16?"q8_prefill_approx":(packed?"q8_soa_approx":"q8_raw_approx"),m,n);
    const dim3 grid((n+63)/64,(m+bm-1)/bm);
    if (bm==64) {
        if (packed) q8_tile<64,true><<<grid,256,0,cs>>>(xp,ww,codes,sc,y,m,n,nb,ld);
        else q8_tile<64,false><<<grid,256,0,cs>>>(xp,ww,codes,sc,y,m,n,nb,ld);
    } else {
        if (packed) q8_tile<16,true><<<grid,64,0,cs>>>(xp,ww,codes,sc,y,m,n,nb,ld);
        else q8_tile<16,false><<<grid,64,0,cs>>>(xp,ww,codes,sc,y,m,n,nb,ld);
    }
    return true;
}
} // namespace haro::kernels::v095

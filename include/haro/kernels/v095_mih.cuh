// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/v095_imma.cuh"
#include "haro/kernels/mih_tqt_core.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"
namespace haro::kernels::mih::v095k {
inline bool layout(const MihLayerDispatch& d) {
    return d.kv==6 && !d.is_5trit && !d.res_tier &&
           haro::v095::kv6_layout(d.d_model,d.d_ff,d.base_expert_bytes,d.base_codes_off,d.base_scales_off);
}
inline bool eligible(const MihLayerDispatch& d) {
    return haro::v095::mih_on() && layout(d) && v095::tensor_device();
}
inline bool exact(const MihLayerDispatch& d) {
    return haro::v095::mih_requested() && !haro::v095::mih_on() && d.base_resident &&
           layout(d) && v095::tensor_device();
}
__device__ __forceinline__ float peak4(float4 a) {
    return fmaxf(fmaxf(fabsf(a.x),fabsf(a.y)),fmaxf(fabsf(a.z),fabsf(a.w)));
}
__device__ __forceinline__ unsigned q4bytes(float4 a, float s) {
    const float inv = s>0 ? 1.f/s : 0.f;
    return (__float2int_rn(a.x*inv)&255u) | ((__float2int_rn(a.y*inv)&255u)<<8)
         | ((__float2int_rn(a.z*inv)&255u)<<16) | ((__float2int_rn(a.w*inv)&255u)<<24);
}
template<int Size> __device__ __forceinline__ float scale(float a) {
    #pragma unroll
    for (int i=Size/2;i;i/=2) a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,i,Size));
    return a/127.f;
}
__device__ __forceinline__ float4 load4(const uint16_t* a) {
    const uint2 p=*reinterpret_cast<const uint2*>(a);
    return make_float4(h2f(p.x & 65535),h2f(p.x>>16),h2f(p.y & 65535),h2f(p.y>>16));
}
// TQT-c2 circular 16-bit windows, two new 6-bit steps per lane, one FP16 scale per 128.
// The input's sign Hadamard transform is performed by the native gather/activation kernels.
// Requantization for integer MMA is an experimental arithmetic change.
__device__ __forceinline__ unsigned weight(const uint8_t* codes,const uint16_t* sc,int block,int lane,float& d) {
    const auto x=lane_bits<6>(reinterpret_cast<const uint32_t*>(codes)+size_t(block)*12,lane);
    const unsigned a=c2_pair_r<6>(x,kHMask,kHXor), b=c2_pair_r<6>(x>>6,kHMask,kHXor);
    const float4 v=make_float4(h2f(a & 65535),h2f(a>>16),h2f(b & 65535),h2f(b>>16));
    const float s=scale<32>(peak4(v));
    d=s*h2f(sc[block]);
    return q4bytes(v,s);
}
struct Plan {
    const unsigned long long* ptr;
    const int* starts;
    const int* groups;
    const int* token;
    const int* dest;
    const uint8_t* single;
    int count;
};
template<bool GU, bool Group, int BM>
static __global__ void __launch_bounds__(BM*8) run(MihLayerDispatch d, Plan p, const uint16_t* x,
                                                    float* y, float* up) {
#if __CUDA_ARCH__ >= 800
    const int e=blockIdx.y;
    if (Group && e>=*p.groups) return;
    const int from=Group ? p.starts[e] : 0;
    const int cnt=Group ? p.starts[e+1]-from : p.count;
    const int tile=blockIdx.z*BM;
    if (tile>=cnt) return;
    const uint8_t* slab=Group ? reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(p.ptr[e])) : p.single;
    constexpr int K=GU ? 2048 : 512, N=GU ? 512 : 2048;
    const int role=GU ? blockIdx.x/(N/8) : 2;
    const int c0=blockIdx.x*8%N;
    const uint8_t* codes=slab+d.base_codes_off[role];
    const uint16_t* sc=reinterpret_cast<const uint16_t*>(slab+d.base_scales_off[role]);
    const int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    auto input=[&](int m) {
        const int r=Group && GU ? p.token[from+m] : from+m;
        return x+size_t(r)*K;
    };
    auto store=[&](int m,int c,float a) {
        if constexpr (GU && Group) (role ? up : y)[size_t(from+m)*N+c]=a;
        else if constexpr (GU) y[size_t(m)*2*N+role*N+c]=a;
        else y[size_t(Group ? p.dest[from+m] : m)*N+c]=a;
    };
    if (cnt<4) {
        // Warp owns one output column. Reuse its decoded weights for 1..3 rows.
        for (int col=warp;col<8;col+=BM/4) {
            float acc[3]={};
            for (int b=0;b<K/128;++b) {
                float dw;
                const int q=int(weight(codes,sc,(c0+col)*(K/128)+b,lane,dw));
                #pragma unroll
                for (int m=0;m<3;++m) if (m<cnt) {
                    const float4 a=load4(input(m)+b*128+lane*4);
                    const float dx=scale<32>(peak4(a));
                    acc[m]=fmaf(float(__dp4a(q,int(q4bytes(a,dx)),0)),dw*dx,acc[m]);
                }
            }
            #pragma unroll
            for (int m=0;m<3;++m) if (m<cnt) {
                float z=acc[m];
                #pragma unroll
                for (int o=16;o;o>>=1) z+=__shfl_xor_sync(0xffffffff,z,o);
                if (!lane) store(m,c0+col,z);
            }
        }
        return;
    }
    // Four independent K partitions per 16x8 tile, reduced in fixed order without atomics.
    constexpr int NW=BM/4;
    __shared__ unsigned sw[NW][8][33];
    __shared__ float ds[NW][8];
    __shared__ float4 partial[NW][32];
    const int j=lane&3,g=lane>>2, m0=tile+(warp/4)*16+g;
    float4 sum=make_float4(0,0,0,0);
    for (int b=warp%4;b<K/128;b+=4) {
        #pragma unroll 1
        for (int c=0;c<8;++c) {
            float dw;
            sw[warp][c][lane]=weight(codes,sc,(c0+c)*(K/128)+b,lane,dw);
            if (!lane) ds[warp][c]=dw;
        }
        __syncwarp();
        const float d0=ds[warp][2*j], d1=ds[warp][2*j+1];
        #pragma unroll 1
        for (int q=0;q<4;++q) {
            const int h=b*128+q*32+j*4;
            const uint16_t* a=input(m0<cnt ? m0 : 0)+h;
            const uint16_t* a1=input(m0+8<cnt ? m0+8 : 0)+h;
            const float4 a00=load4(a), a01=load4(a+16), a10=load4(a1), a11=load4(a1+16);
            const float x0=scale<4>(fmaxf(peak4(a00),peak4(a01)));
            const float x1=scale<4>(fmaxf(peak4(a10),peak4(a11)));
            const int4 z=v095::dot32(q4bytes(a00,x0),q4bytes(a10,x1),q4bytes(a01,x0),q4bytes(a11,x1),
                                     sw[warp][g][q*8+j],sw[warp][g][q*8+j+4]);
            sum.x=fmaf(float(z.x),x0*d0,sum.x); sum.y=fmaf(float(z.y),x0*d1,sum.y);
            sum.z=fmaf(float(z.z),x1*d0,sum.z); sum.w=fmaf(float(z.w),x1*d1,sum.w);
        }
        __syncwarp();
    }
    partial[warp][lane]=sum;
    __syncthreads();
    if (warp%4==0) {
        #pragma unroll
        for (int z=1;z<4;++z) {
            const float4 t=partial[warp+z][lane];
            sum.x+=t.x; sum.y+=t.y; sum.z+=t.z; sum.w+=t.w;
        }
        if (m0<cnt) { store(m0,c0+j*2,sum.x); store(m0,c0+j*2+1,sum.y); }
        if (m0+8<cnt) { store(m0+8,c0+j*2,sum.z); store(m0+8,c0+j*2+1,sum.w); }
    }
#endif
}
template<bool GU,bool Group> inline void launch(MihLayerDispatch d, Plan p, int groups, int rows,
                                               const uint16_t* x,float* y,float* up,cudaStream_t st) {
    constexpr int nx=GU ? 128 : 256;
    if constexpr (GU) haro::v095::trace(Group?"mih_verify_approx":"mih_prefill_approx",rows,groups);
    if (rows>=64)
        run<GU,Group,64><<<dim3(nx,groups,(rows+63)/64),512,0,st>>>(d,p,x,y,up);
    else
        run<GU,Group,16><<<dim3(nx,groups,(rows+15)/16),128,0,st>>>(d,p,x,y,up);
}
} // namespace

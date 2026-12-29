#include "hap1_internal.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <math_constants.h>
#include <initializer_list>
#include <cstdio>

namespace haro::audio::hap1 {
namespace {
__device__ __forceinline__ int channel791(const unsigned char* p) {
    int x=int(p[0])+(int(p[1])<<8);
    return x>=32768 ? x-65536 : x;
}
__device__ __forceinline__ int sample791(Signal s,int j) {
    const auto* p=s.pcm+size_t(j)*s.channels*2;
    return channel791(p)+(s.channels==2?channel791(p+2):0);
}
__device__ __forceinline__ double interp791(Signal s,int64_t i) {
    const int64_t a=i*s.rate;
    int j=int(a/16000), r=int(a%16000);
    int x=sample791(s,j);
    int y=r && j+1<s.samples?sample791(s,j+1):x;
    const int64_t num=int64_t(16000-r)*x+int64_t(r)*y;
    return __ddiv_rn(double(num),16000.0*32768.0*s.channels);
}
__global__ void fftMel791(Weights w,Work u,Signal s,int start) {
    __shared__ double re[512],im[512],power[257];
    int t=threadIdx.x,f=start+int(blockIdx.x);
    #pragma unroll
    for (int q=0;q<2;++q) {
        int i=t+q*256,j=__brev(unsigned(i))>>23;
        re[j]=i<400 ? interp791(s,int64_t(f)*160+i)*double(w.hann[i]) : 0.0;
        im[j]=0.0;
    }
    __syncthreads();
    #pragma unroll 1
    for (int h=1;h<=256;h*=2) {
        int j=t&(h-1),a=2*(t-j)+j,b=a+h,k=j*(256/h);
        double2 v=w.roots[k&127];
        double c=(k&128)?v.y:v.x, d=(k&128)?-v.x:v.y;
        double x=re[b]*c-im[b]*d,y=im[b]*c+re[b]*d;
        double r=re[a],i=im[a];
        re[a]=r+x; im[a]=i+y; re[b]=r-x; im[b]=i-y;
        __syncthreads();
    }
    power[t]=re[t]*re[t]+im[t]*im[t];
    if (!t) power[256]=re[256]*re[256]+im[256]*im[256];
    __syncthreads();
    if (t<128) {
        double e=0;
        #pragma unroll 1
        for (int i=0;i<257;i++) {
            float a=w.mel[t*257+i];
            if (a!=0.f) e=__fma_rn(double(a),power[i],e);
        }
        float z=__double2float_rn(log10(fmax(e,1e-10)));
        if (!isfinite(e)||!isfinite(z)) atomicOr(u.fault,1u);
        u.logmel[size_t(f)*128+t]=z;
    }
}
__global__ void peak791(Work u,size_t n) {
    __shared__ float v[256];
    int t=threadIdx.x;
    float x=-CUDART_INF_F;
    for (size_t i=t;i<n;i+=256) x=fmaxf(x,u.logmel[i]);
    v[t]=x;
    __syncthreads();
    for (int d=128;d;d/=2) {
        if (t<d) v[t]=fmaxf(v[t],v[t+d]);
        __syncthreads();
    }
    if (!t) *u.peak=v[0];
}
template<bool BF> __device__ __forceinline__ uint16_t typed791(float x,unsigned* fault) {
    uint16_t y;
    if constexpr (BF) y=__bfloat16_as_ushort(__float2bfloat16_rn(x));
    else y=__half_as_ushort(__float2half_rn(x));
    constexpr unsigned mask=BF?0x7f80u:0x7c00u;
    if (!isfinite(x) || (y&mask)==mask) atomicOr(fault,2u);
    return y;
}
template<bool BF> __global__ void normalize791(Work u) {
    size_t i=size_t(blockIdx.x)*128+threadIdx.x;
    float y=(fmaxf(u.logmel[i],*u.peak-8.f)+4.f)*0.25f;
    u.logmel[i]=y;
    u.typed[i]=typed791<BF>(y,u.fault);
}

__device__ __forceinline__ unsigned pair791(const uint16_t* p) {
    return unsigned(p[0])|(unsigned(p[1])<<16);
}
template<bool BF> __device__ __forceinline__ void mma791(
    float* o,unsigned a,unsigned b,unsigned c,unsigned d,unsigned e,unsigned f) {
#if __CUDA_ARCH__ >= 800
    if constexpr (BF) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
           "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
           :"+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]):"r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
           "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
           :"+f"(o[0]),"+f"(o[1]),"+f"(o[2]),"+f"(o[3]):"r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
    }
#else
    asm volatile("trap;");
#endif
}
enum Role791 { Stem, Gear, Project };
// A is output x K. B is time x K. Mask the time and output tails before addressing.
template<bool BF,Role791 Role>
__global__ void __launch_bounds__(128) product791(Weights w,Work u,const uint16_t* src,
        const uint16_t* weight,const float* bias,uint16_t* dst,float* rows,
        int in_t,int n,int K,int C,int from) {
    __shared__ uint16_t a[64][24],b[64][24];
    const int tid=threadIdx.x,g=(tid&31)>>2,r=2*(tid&3),o=16*(tid>>5)+g;
    const int oc=int(blockIdx.y)*64,tm=int(blockIdx.x)*64;
    float acc[8][4]={};
    #pragma unroll 1
    for (int pass=0;pass<(Role==Stem?3:Role==Project?2:1);++pass) {
        int width=Role==Project && pass?64:K;
        const uint16_t* x=Role==Project && pass?u.gear:src;
        const uint16_t* z=Role==Project && pass?w.up:weight;
        #pragma unroll 1
        for (int k=0;k<width;k+=16) {
            #pragma unroll
            for (int j=0;j<8;++j) {
                int v=tid/16+j*8,col=tid%16,kk=k+col;
                int t=Role==Stem?2*(tm+v)+pass-1:from+tm+v;
                b[v][col]=(tm+v<n && t>=0 && t<in_t)?x[size_t(t)*width+kk]:0;
                a[v][col]=oc+v<C ? (Role==Stem ?
                     z[(size_t(pass)*C+oc+v)*width+kk]:z[size_t(kk)*C+oc+v]) : 0;
            }
            __syncthreads();
            unsigned a0=pair791(a[o]+r),a1=pair791(a[o+8]+r);
            unsigned a2=pair791(a[o]+r+8),a3=pair791(a[o+8]+r+8);
            #pragma unroll
            for (int j=0;j<8;++j)
                mma791<BF>(acc[j],a0,a1,a2,a3,pair791(b[8*j+g]+r),pair791(b[8*j+g]+r+8));
            __syncthreads();
        }
    }
    #pragma unroll
    for (int j=0;j<8;++j) {
        #pragma unroll
        for (int q=0;q<4;++q) {
            int c=oc+o+8*(q>>1),t=tm+8*j+r+(q&1);
            if (c<C && t<n) {
                float v=acc[j][q]+(bias?bias[c]:0.f);
                if (!isfinite(v)) atomicOr(u.fault,4u);
                if constexpr (Role==Project) rows[size_t(t)*C+c]=v;
                else dst[size_t(t)*C+c]=typed791<BF>(0.5f*v*(1.f+erff(v*0.7071067811865475f)),u.fault);
            }
        }
    }
}
__device__ __forceinline__ float sum791(float* a,float x) {
    int t=threadIdx.x;
    a[t]=x;
    __syncthreads();
    for (int h=128;h;h/=2) {
        if (t<h) a[t]+=a[t+h];
        __syncthreads();
    }
    float result=a[0];
    __syncthreads();
    return result;
}
__global__ void ln791(Weights w,Work u,float* rows) {
    __shared__ float a[256];
    float* row=rows+size_t(blockIdx.x)*w.D;
    float s=0.f;
    for (int i=threadIdx.x;i<w.D;i+=256) s+=row[i];
    float mean=sum791(a,s)/w.D;
    s=0.f;
    for (int i=threadIdx.x;i<w.D;i+=256) {
        float d=row[i]-mean;
        s=__fmaf_rn(d,d,s);
    }
    float var=sum791(a,s)/w.D;
    float inv=1.f/sqrtf(var+w.eps);
    if (!isfinite(var) || !isfinite(mean) || !isfinite(inv)) atomicOr(u.fault,8u);
    for (int i=threadIdx.x;i<w.D;i+=256) {
        float y=w.scale*__fmaf_rn((row[i]-mean)*inv,w.gamma[i],w.beta[i]);
        if (!isfinite(y)) atomicOr(u.fault,16u);
        row[i]=y;
    }
}
template<bool BF>
bool supported791() {
    for (auto fn:{reinterpret_cast<const void*>(fftMel791),reinterpret_cast<const void*>(peak791),
            reinterpret_cast<const void*>(normalize791<BF>),reinterpret_cast<const void*>(product791<BF,Stem>),
            reinterpret_cast<const void*>(product791<BF,Gear>),reinterpret_cast<const void*>(product791<BF,Project>),
            reinterpret_cast<const void*>(ln791)}) {
        cudaFuncAttributes a{};
        if (cudaFuncGetAttributes(&a,fn)!=cudaSuccess || a.binaryVersion<80 || a.localSizeBytes!=0) return false;
    }
    return true;
}
template<bool BF> bool run791(Weights w,Work u,Signal s,cudaStream_t cs) {
    normalize791<BF><<<s.F,128,0,cs>>>(u);
    product791<BF,Stem><<<dim3((s.J+63)/64,20),128,0,cs>>>(w,u,u.typed,w.w1,w.b1,u.first,nullptr,s.F,s.J,128,1280,0);
    product791<BF,Stem><<<dim3((s.A+63)/64,20),128,0,cs>>>(w,u,u.first,w.w2,w.b2,u.z,nullptr,s.J,s.A,1280,1280,0);
    product791<BF,Gear><<<(s.A+63)/64,128,0,cs>>>(w,u,u.z,w.down,nullptr,u.gear,nullptr,s.A,s.A,1280,64,0);
    return cudaPeekAtLastError()==cudaSuccess;
}
} // namespace
bool resources791(int kind) { return kind==1?supported791<true>():supported791<false>(); }
bool frontend791(Weights w,Work u,Signal s,int old,int end,cudaStream_t cs) {
    if (old<end) fftMel791<<<end-old,256,0,cs>>>(w,u,s,old);
    return cudaPeekAtLastError()==cudaSuccess;
}
bool encode791(Weights w,Work u,Signal s,cudaStream_t cs) {
    peak791<<<1,256,0,cs>>>(u,size_t(s.F)*128);
    return w.kind==1?run791<true>(w,u,s,cs):run791<false>(w,u,s,cs);
}
bool project791(Weights w,Work u,int offset,int count,float* rows,cudaStream_t cs) {
    dim3 grid((count+63)/64,(w.D+63)/64);
    if (w.kind==1)
        product791<true,Project><<<grid,128,0,cs>>>(w,u,u.z,w.q,w.bias,nullptr,rows,offset+count,count,1280,w.D,offset);
    else
        product791<false,Project><<<grid,128,0,cs>>>(w,u,u.z,w.q,w.bias,nullptr,rows,offset+count,count,1280,w.D,offset);
    ln791<<<count,256,0,cs>>>(w,u,rows);
    return cudaPeekAtLastError()==cudaSuccess;
}
} // namespace haro::audio::hap1

#include "haro/phase99_cuda.cuh"
#include "haro/detail/phase99_math.hpp"

namespace haro::device99 {
using namespace phase99;
namespace {
__device__ __forceinline__ int inverse16(int x,unsigned bin) {
    #pragma unroll
    for(int d=1;d<=8;d*=2) {
        const int other=__shfl_xor_sync(0xffffffffu,x,d,16);
        x=(bin&d)?other-x:x+other;
    }
    return x*sign_at(bin);
}
// All lanes visit the same frames, including every silent time step. The
// butterfly operates on unscaled integers. The common scale is a multiple
// of 16, so division is exact. The packed path never reads a previous bin.
template<bool shared>
__device__ __forceinline__ void unpack(const U8* p,U16* output,float* tile) {
    const U32 bin=threadIdx.x,b=p[6],n=read16(p+12),mask=read32(p+32);
    const U8* row=p+48+read32(p+20);
    const U8* sw=p+48;
    U16 word=silence;
    for(U32 j=0;j<n;++j) {
        if(mask&(1u<<j)) {
            const i64 a=grid(read16(sw));
            const int z=static_cast<int>(symbol(row,b,bin));
            i64 delta;
            if(b==10) delta=a*(z-512);
            else {
                const int prev=bin%16?int(symbol(row,b,bin-1)&1):1;
                const int coefficient=2*z-(1<<b)+1+prev;
                delta=(a/16)*inverse16(coefficient,bin);
            }
            word=qword(grid(word)+delta);
            sw+=2;row+=16*b;
        } else word=silence;
        if constexpr(shared) tile[(j+2)*128+(bin^((bin>>5)&1))]=__uint_as_float(U32(word)<<16);
        else output[j*128+bin]=word;
    }
}
__device__ __forceinline__ U32 bank(U32 i) {return i^((i>>5)&1);}
}
extern "C" __global__ void haro_mha1_decode(const U8* p,U16* out) {
    if(blockDim.x==128 && blockIdx.x==0) unpack<false>(p,out,nullptr);
}
extern "C" __global__ void haro_mha1_conv(const U8* p,const U16* weights,
    const U16* prior,U16* next,float* out,U32 channels,U32 start,
    U32 first,U32 count,U32 shift) {
    __shared__ float tile[34*128];
    if(blockDim.x!=128) return;
    const U32 i=threadIdx.x,n=read16(p+12);
    for(U32 k=0;k<2;++k) tile[k*128+bank(i)]=__uint_as_float(U32(prior[k*128+i])<<16);
    unpack<true>(p,nullptr,tile);
    __syncthreads();
    if(blockIdx.x==0) for(U32 k=0;k<2;++k)
        next[k*128+i]=static_cast<U16>(__float_as_uint(tile[(n+k)*128+bank(i)])>>16);
    for(U32 local=i;local<16*64;local+=128) {
        const U32 chan=blockIdx.x*16+local/64;
        if(chan>=channels) continue;
        const int freq=int(local%64)*2-1;
        for(U32 u=0;u<count;++u) {
            const int base=int((u+first)*2)-int(start)+1-int(shift);
            float acc=0;
            #pragma unroll
            for(int j=0;j<9;++j) {
                const int t=base+j%3,f=freq+j/3;
                const float x=(t>=0 && t<int(n)+2 && f>=0 && f<128)?tile[t*128+bank(f)]:0.f;
                acc=__fmaf_rn(x,__uint_as_float(U32(weights[9*chan+j])<<16),acc);
            }
            out[(u*channels+chan)*64+local%64]=acc;
        }
    }
}
} // namespace haro::device99

#ifdef HARO_R7F_NATIVE_AUDIO
extern "C" int haro_r7f_decode_packet(const uint8_t* packet,uint16_t* mel,cudaStream_t st) {
    haro::device99::haro_mha1_decode<<<1,128,0,st>>>(packet,mel);
    return int(cudaPeekAtLastError());
}
#endif

// SPDX-License-Identifier: Apache-2.0
// Pure expansion is also compiled by MSVC for the CPU control.
#ifdef __CUDACC__
#define HP_INLINE __device__ __forceinline__
#else
#define HP_INLINE inline
#endif
using W114 = unsigned;
using Q114 = unsigned long long;
template<int K, bool Wide>
HP_INLINE void expand114(const W114* base,const W114* first,const W114* last,W114* out,W114 i) {
    static_assert(K==4 || K==6 || K==8);
    const W114 x0=base[i*2], x1=base[i*2+1];
    if constexpr(K==4){out[2*i]=x0;out[2*i+1]=x1;}
    else {
        W114 a=first[i],b0=0,b1=0;
        if constexpr(K==8) {
            if constexpr(Wide){ b0=last[i*2]; b1=last[i*2+1]; }
            else b0=last[i];
        }
        Q114 lo=0, hi=0;
#ifdef __CUDACC__
        #pragma unroll
#endif
        for(W114 j=0;j<8;++j){
            W114 p=(a>>(2*j))&3u,q=(a>>(16+2*j))&3u;
            if constexpr(K==8 && Wide){
                p=(p+(b0>>(4*j)))&15u;q=(q+(b1>>(4*j)))&15u;
            } else if constexpr(K==8){
                p+=4*((b0>>(2*j))&3u);q+=4*((b0>>(16+2*j))&3u);
            }
            lo|=Q114(((x0>>(4*j))&15u)+(p<<4))<<(K*j);
            hi|=Q114(((x1>>(4*j))&15u)+(q<<4))<<(K*j);
        }
        if constexpr(K==6){
            out[3*i]=W114(lo);out[3*i+1]=W114((lo>>32)|(hi<<16));out[3*i+2]=W114(hi>>16);
        }else{
            out[4*i]=W114(lo);out[4*i+1]=W114(lo>>32);out[4*i+2]=W114(hi);out[4*i+3]=W114(hi>>32);
        }
    }
}
#ifdef __CUDACC__
// Local slice offsets only. Prevalidate extents, alignment and capacities on host.
#define HP_EXPAND(name,k,w) extern "C" __global__ void name( \
 const W114* b,const W114* a,const W114* c,const unsigned short* s, \
 W114* dst,unsigned short* scale,W114 n){ \
 W114 i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=4*n)return; \
 expand114<k,w>(b,a,c,dst,i);if(!(i&3))scale[i/4]=s[i/4]; }
HP_EXPAND(plane4,4,false)
HP_EXPAND(plane6,6,false)
HP_EXPAND(plane8compact,8,false)
HP_EXPAND(plane8wide,8,true)
extern "C" __global__ void route114(const W114* sal,const W114* conf,const W114* must,W114* code,W114 n){
 W114 i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 W114 s=sal[i], c=conf[i],u=max(s,1000u-c);
 code[i]=s>1000 || c>1000 || must[i] || u>=600 ? 8 : (u>=250 ? 6 : 4);
}
// Word transfer after host validation and ready fence. Hint offsets refer to whole immutable records.
extern "C" __global__ void gather114(const W114* pred,const W114* exact,const W114* approved,
                                    W114* dst,W114 recordWords,W114 words){
 W114 i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=words||!recordWords)return;
 W114 j=i/recordWords;dst[i]=approved[j]==1?pred[i]:exact[i];
}
// Alias-free channel-local example. Only the private scratch vector changes.
extern "C" __global__ void latent114(W114* x,const W114* bias,W114 n,W114 steps){
 W114 i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||steps>8)return;
 W114 v=x[i],b=bias[i];
 #pragma unroll 1
 for(W114 j=0;j<steps;++j){W114 z=(v&b)+((v^b)>>1);if(z==v)break;v=z;}
 x[i]=v;
}
extern "C" __global__ void check114(const W114* a,const W114* b,W114* mismatch,W114 n){
 W114 i=blockIdx.x*blockDim.x+threadIdx.x;
 W114 vote=__ballot_sync(0xffffffffu,i<n&&a[i]!=b[i]);
 if((i&31u)==0&&i<n)mismatch[i/32]=vote;
}
#endif

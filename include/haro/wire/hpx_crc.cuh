// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/wire/packet_kernels.cuh"
namespace haro::wire::hpx {
using U=U32;
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr U bit(U x){return (x>>1)^(0xedb88320u & (0u-(x&1u)));}
constexpr U multiply(U a,U b){
    U out=0;
    for(int i=0;i<32;++i){out^=b&(0u-(a>>31));a<<=1;b=bit(b);}
    return out;
}
constexpr U shift(U x,U n){while(n--)x=bit(x);return x;}
// Reflected IEEE polynomial. The top bit represents the multiplicative identity.
struct Tables {
    U word[4][256]{}, stripe[4][256]{},tail[32]{};
    constexpr Tables(){
        U k=0x80000000u;
        for(U i=0;i<32;++i){tail[i]=k;k=shift(k,32);}
        // Build each linear map from its eight basis vectors.
        for(U j=0;j<4;++j)for(U a=1;a<256;a<<=1){
            U x=a<<(8*j),w=shift(x,32),s=multiply(k,x);
            for(U i=0;i<a;++i){
                word[j][a+i]=w^word[j][i];stripe[j][a+i]=s^stripe[j][i];
            }
        }
    }
};
#if defined(__CUDACC__)
#define HARO_HPX_INLINE __device__ __forceinline__
static __device__ __constant__ const Tables tables{};
#else
#define HARO_HPX_INLINE inline
inline constexpr Tables tables{};
#endif
HARO_HPX_INLINE U transform(const U (&map)[4][256],U c){
    return map[0][c&255]^map[1][(c>>8)&255]^map[2][(c>>16)&255]^map[3][c>>24];
}
// HPX1 sizes are multiples of four. Word 7 contains the checksum and is excluded.
HARO_HPX_INLINE U lane_crc(const U* frame,U words,U lane){
    U c=0;
    for(U i=lane;i<words;i+=32){
        U v=frame[i+(i>=7)]^(i==0?~0u:0u);
        c=transform(tables.stripe,c)^transform(tables.word,v);
    }
    const U a=tables.tail[(words-1-lane)&31];
    U out=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
    for(int i=0;i<32;++i){out^=c&(0u-((a>>(31-i))&1));c=bit(c);}
    return out;
}
HARO_HPX_INLINE U plane_value(U code,U mate,U m,U base){
    if(m==1)return code+base;
    return 2*code+(mate&1u);
}
#undef HARO_HPX_INLINE
} // namespace haro::wire::hpx

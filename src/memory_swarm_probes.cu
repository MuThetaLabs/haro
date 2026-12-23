// SPDX-License-Identifier: Apache-2.0
// No host launch path. Inputs are prevalidated, aligned, disjoint spans.
#include "haro/kernels/mih_tqt_core.hpp"
using U=unsigned;
using H=unsigned short;
namespace c2=haro::kernels::mih;
#ifdef __CUDACC__
#define BOTH __host__ __device__ __forceinline__
#else
#define BOTH inline
#endif
BOTH void pair115(float a,float b,float c,float s,float* o,U i){
 o[i]=a*c-b*s; o[i+32]=a*s+b*c;
}
BOTH U combine115(U a,U b){return (a&15u) | ((b&15u)<<4);}
BOTH void block115(const U* words,H h,U j,float* y){
 float v[4]; c2::lane_values_c2<4>(c2::lane_bits<4>(words,j),c2::h2f(h),v);
 y[0]=v[0];y[1]=v[1];y[2]=v[2];y[3]=v[3];
}
#ifdef __CUDACC__
#define ENTRY extern "C" __global__
#define IDX (blockIdx.x*blockDim.x+threadIdx.x)
// Phase table cs[2*(32*row+j)+{0,1}] follows the target position convention.
// One thread owns each pair in the split rotary slice. The tail is copied privately.
ENTRY void rope115(const float* x,const float* cs,float* y,U rows){
 U i=IDX,r=i/128,j=i%128;if(r>=rows)return;
 U t=256*r;
 if(j<32){
  U u=t+j,k=2*(32*r+j);
  pair115(x[u],x[u+32],cs[k],cs[k+1],y,u);
 }else{y[t+2*j]=x[t+2*j];y[t+2*j+1]=x[t+2*j+1];}
}
// Conjugate product. Scaled or non-unit phases require canonical regeneration.
ENTRY void delta115(const float* oldp,const float* newp,float* d,U pairs){
 U i=IDX;if(i>=pairs)return;
 U k=2*i;float a=oldp[k],b=oldp[k+1],c=newp[k],s=newp[k+1];
 d[k]=c*a+s*b;d[k+1]=s*a-c*b;
}
// G blocks. G*32 code bytes then G FP16 scales, starting at payload + 0.
ENTRY void pack115(const unsigned char* digits,const H* scales,U* wire,U g){
 U j=IDX;if(j>=8*g)return;
 U z=0;
 #pragma unroll
 for(U k=0;k<4;k++)z|=combine115(digits[8*j+2*k],digits[8*j+2*k+1])<<(8*k);
 wire[j]=z;
 if(j<g/2)wire[8*g+j]=U(scales[2*j])|(U(scales[2*j+1])<<16);
}
ENTRY void unpack115(const U* wire,unsigned char* digits,H* scales,U g){
 U j=IDX;if(j>=8*g)return;
 U z=wire[j];
 #pragma unroll
 for(U k=0;k<8;k++)digits[8*j+k]=(z>>(4*k))&15u;
 if(j<g)scales[j]=H(wire[8*g+j/2]>>(16*(j%2)));
}
ENTRY void lane115(const U* wire,float* sketch,U g){
 U i=IDX,b=i/32;if(b>=g)return;
 H s=H(wire[8*g+b/2]>>(16*(b%2)));
 block115(wire+8*b,s,i%32,sketch+4*i);
}
// Copy aligned Gaussian and latent spans, in either direction. n in 16B units.
ENTRY void tile115(const uint4* x,uint4* y,U n){
 U i=IDX;if(i<n)y[i]=x[i];
}
// Fixed orthogonal signed permutation (x,y) -> (-y,x) on validated finite BF16.
ENTRY void basis115(const U* x,U* y,U n){
 U i=IDX;if(i<n){U v=x[i];y[i]=(v<<16)|((v>>16)^32768u);}
}
#endif

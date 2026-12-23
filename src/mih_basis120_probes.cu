// SPDX-License-Identifier: Apache-2.0
// Offline probes only. One 128-wide inner block, 128 outputs and up to eight rows per CTA.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
constexpr unsigned fullMask120=0xffffffffu;
__device__ __forceinline__ float reduce120(float a){
 #pragma unroll
 for(int i=16;i>0;i>>=1)a+=__shfl_xor_sync(fullMask120,a,i);
 return a;
}
template<int R> __device__ __forceinline__ float2 pair120(unsigned bits){
 // MIH1 C2 numerical format. The register holds two half values.
 unsigned t=(bits*0x9e3779b1u+0x7f4a7c15u)<<(22-R);
 unsigned a=((t>>16)|(t<<16))*0x2c1b3c6du+0x9e3779b9u;
 unsigned b=a*0x297a2d39u+0x7f4a7c15u;
 a=(a&0x8fff8fffu)^0x3b603b60u;
 b=(b&0x8fff8fffu)^0x3b603b60u;
 __half2 v=__halves2half2(__ushort_as_half(a),__ushort_as_half(a>>16));
 __half2 w=__halves2half2(__ushort_as_half(b),__ushort_as_half(b>>16));
 return __half22float2(__hadd2(v,w));
}
template<int R> __device__ __forceinline__ void tile120(const float *x,const unsigned *payload,
 const unsigned short *scale,float *y,int rows,float *scratch){
 int lane=threadIdx.x%32,warp=threadIdx.x/32,start=blockIdx.x*8;
 int u=lane*4;
 if(start+warp<rows){
  float f[4];
  unsigned bits=lane<8?0xe46a0359u:lane<16?0x42f85949u:lane<24?0xa4c63bbbu:0x49f250a9u;
  #pragma unroll
  for(int j=0;j<4;j++){
   float t=x[128*(start+warp)+u+j]; f[j]=((bits>>((u+j)&31))&1)?-t:t;
  }
  #pragma unroll
  for(int b=1;b<4;b<<=1){
   #pragma unroll
   for(int j=0;j<4;j++)if(!(j&b)){
    float a=f[j],c=f[j+b]; f[j]=a+c; f[j+b]=a-c;
   }
  }
  #pragma unroll
  for(int b=1;b<32;b*=2){
   #pragma unroll
   for(int j=0;j<4;j++){
    float mate=__shfl_xor_sync(fullMask120,f[j],b);
    f[j]=(lane&b)?mate-f[j]:f[j]+mate;
   }
  }
  #pragma unroll
  for(int j=0;j<4;j++)scratch[128*warp+32*j+lane]=f[j]*0.08838834764831845f;
 }
 __syncthreads();
 for(int n=warp;n<128;n+=8){
  unsigned word=lane<2*R?payload[n*2*R+lane]:0;
  int offset=lane*(2*R),from=offset/32;
  unsigned lo=__shfl_sync(fullMask120,word,from),hi=__shfl_sync(fullMask120,word,(from+1)%(2*R));
  unsigned stream=__funnelshift_r(lo,hi,offset&31);
  float2 a=pair120<R>(stream),b=pair120<R>(stream>>R);
  float s=__shfl_sync(fullMask120,lane==0?__half2float(__ushort_as_half(scale[n])):0.f,0);
  #pragma unroll 1
  for(int j=0;j<8 && j+start<rows;j++){
   const float *p=scratch+128*j+lane;
   float acc=__fmaf_rn(p[0],a.x,0.f);
   acc=__fmaf_rn(p[32],a.y,acc); acc=__fmaf_rn(p[64],b.x,acc);
   acc=reduce120(__fmaf_rn(p[96],b.y,acc));
   if(!lane)y[(j+start)*128+n]=s*acc;
  }
 }
}
#define TILE(R) extern "C" __global__ void basis##R(const float*x,const unsigned*w,const unsigned short*s,float*y,int m){ \
 __shared__ float scratch[1024]; if(blockDim.x==256 && m>0)tile120<R>(x,w,s,y,m,scratch); }
TILE(4)
TILE(5)
TILE(6)
TILE(8)
// One warp per 2048-vector. Publish private output only after a separate norm/finite check.
extern "C" __global__ void carry120(const float*h,const float*r,const float*c,float*out){
 if(blockDim.x!=32)return;
 int base=blockIdx.x*2048+threadIdx.x;
 float s=0,t=0;
 #pragma unroll 1
 for(int j=0;j<2048;j+=32){int i=base+j;s=__fmaf_rn(h[i],r[i],s);t=__fmaf_rn(r[i],r[i],t);}
 float d=reduce120(t),v=reduce120(s);float ratio=d>0?v/d:0;
 #pragma unroll 1
 for(int j=0;j<2048;j+=32){int i=base+j;float z=d>0?__fmaf_rn(-ratio,r[i],h[i]):0;
  out[i]=__fmaf_rn(0.125f,z,0.5f*c[i]);}
}
// One warp per bounded label score, launched with an authorized slot-local output slice.
extern "C" __global__ void organ120(const signed char*x,const short*w,const int*b,int*slot){
 int k=blockIdx.x,lane=threadIdx.x;
 if(blockDim.x!=32||k>=120)return;
 int t=0;
 #pragma unroll
 for(int i=0;i<256;i+=32)t+=int(x[i+lane])*int(w[k*256+i+lane]);
 #pragma unroll
 for(int dx=16;dx;dx/=2)t+=__shfl_xor_sync(fullMask120,t,dx);
 if(lane==0)slot[k]=t+b[k];
}

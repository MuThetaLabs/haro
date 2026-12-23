// SPDX-License-Identifier: Apache-2.0
// One warp per compacted head, 256 dimensions. Pointer extents and typed metadata
// are checked by the owner before launch. All rows have a positive attention mask.
#include <cuda_fp16.h>
using Byte=unsigned char;
using U=unsigned;
constexpr U mask=0xffffffffu;
struct Args117 {
 const Byte *key,*val;
 const float *query,*bias; // bias is log_w + clamped MGF in nat units
 float *output;
 U *status;                // 0 complete, 1 rerun whole row, 2 invalid
 U rows, certified;        // certified checks producer, epoch, shape, finite input bounds
 float globalK,globalV;    // positive NV multipliers, at most 128
};
#define DEV __device__ __forceinline__
DEV U halfword(const Byte* x){return *reinterpret_cast<const unsigned short*>(x);}
DEV float e4(U x){ // validated positive finite E4M3FN or zero
 U e=x>>3, m=x&7u;
 return e ? __uint_as_float(((e+120u)<<23)|(m<<20)) : float(m)*(1.f/512.f);
}
DEV float e2(U x){
 U mag=x&7;
 float a=mag<4 ? .5f*float(mag) : __uint_as_float(((126u+(mag>>1))<<23)|((mag&1)<<22));
 return x&8?-a:a;
}
template<int F> struct Block {
 float scale;
 U a,b,c;
 DEV void load(const Byte* row,int lane,float mult){
  if constexpr(F==2){
   const Byte* p=row+9*(lane>>1);
   scale=e4(p[0])*mult;
   p+=1+4*(lane&1);
   a=U(p[0])|(U(p[1])<<8)|(U(p[2])<<16)|(U(p[3])<<24);
  }else{
   const Byte* p=row+(F==0?18:14)*(lane>>2);
   scale=__half2float(__ushort_as_half((unsigned short)halfword(p)));
   p+=2;
   if constexpr(F==0){
    p+=4*(lane&3);a=halfword(p)|(halfword(p+2)<<16);
   }else{
    int s=8*(lane&3);
    a=(halfword(p)|(halfword(p+2)<<16))>>s;
    b=(halfword(p+4)|(halfword(p+6)<<16))>>s;
    c=(halfword(p+8)|(halfword(p+10)<<16))>>s;
   }
  }
 }
 DEV float value(int j) const{
  if constexpr(F==0) return float(int((a>>(8*(j&3)+4*(j>>2)))&15)-8);
  else if constexpr(F==1) return float(((a>>j)&1)|(((b>>j)&1)<<1)|(((c>>j)&1)<<2))-3.5f;
  else return e2((a>>(4*j))&15);
 }
 DEV static int pos(int lane,int j){
  if constexpr(F==0)return (lane>>2)*32+4*(lane&3)+(j&3)+16*(j>>2);
  else return lane*8+j;
 }
};
DEV float pow2approx(float a){
 float b;
 asm("ex2.approx.f32 %0, %1;" : "=f"(b) : "f"(a));
 return b;
}
template<int F,bool fixed> DEV void attend(Args117 p){
 const int lane=threadIdx.x;
 if(blockDim.x!=32 || blockDim.y!=1 || blockDim.z!=1 || blockIdx.x || blockIdx.y || blockIdx.z)return;
 if(p.certified!=1 || p.rows==0 || p.rows>4194304u){if(!lane)*p.status=2;return;}
 constexpr int bytes=F==1?112:144;
 [[maybe_unused]] float mx=-3.402823466e38f;
 float sum=0, out[8]={}, q[8];
 #pragma unroll
 for(int j=0;j<8;j++)q[j]=p.query[Block<F>::pos(lane,j)];
 #pragma unroll 1
 for(U r=0;r<p.rows;r++){
  Block<F> k,v;
  k.load(p.key+bytes*r,lane,p.globalK);
  float dot=0;
  #pragma unroll
  for(int j=0;j<8;j++)dot=fmaf(q[j],fixed?k.value(j):k.scale*k.value(j),dot);
  if constexpr(fixed)dot*=k.scale;
  #pragma unroll
  for(int d=16;d;d>>=1)dot+=__shfl_xor_sync(mask,dot,d);
  const float score=fmaf(dot,0.0625f,p.bias[r])*1.4426950408889634f;
  float keep=1,w;
  if constexpr(fixed){
   // Validate before exponentiation. The owner treats every nonzero status as unpublished.
   if(__any_sync(mask,!(score>=-24.f && score<=48.f))){if(!lane)*p.status=1;return;}
   w=pow2approx(score-16.f);
  }else{
   float next=fmaxf(mx,score);
   keep=(r==0?0.f:pow2approx(mx-next));
   w=pow2approx(score-next);
   mx=next;
  }
  v.load(p.val+bytes*r,lane,p.globalV);
  [[maybe_unused]] const float scaled=w*v.scale;
  #pragma unroll
  for(int j=0;j<8;j++){
   if constexpr(fixed)out[j]=fmaf(scaled,v.value(j),out[j]);
   else out[j]=fmaf(w,v.scale*v.value(j),keep*out[j]);
  }
  sum=fmaf(keep,sum,w);
 }
 if(__any_sync(mask,!(sum>=0x1p-41f && sum<=0x1p58f))){if(!lane)*p.status=fixed?1:2;return;}
 const float inv=__frcp_rn(sum);
 bool bad=false;
 #pragma unroll
 for(int j=0;j<8;j++){
  out[j]*=inv;
  bad|=!(fabsf(out[j])<=0x1p24f);
 }
 if(__any_sync(mask,bad)){if(!lane)*p.status=fixed?1:2;return;}
 #pragma unroll
 for(int j=0;j<8;j++)p.output[Block<F>::pos(lane,j)]=out[j];
 if(!lane)*p.status=0; // consume only after completion event, never by polling this word
}
#define ENTRY(name,F,B) extern "C" __global__ void name(Args117 p){attend<F,B>(p);}
ENTRY(q4_online,0,false)
ENTRY(q4_fixed,0,true)
ENTRY(q3_online,1,false)
ENTRY(q3_fixed,1,true)
ENTRY(nv_online,2,false)
ENTRY(nv_fixed,2,true)

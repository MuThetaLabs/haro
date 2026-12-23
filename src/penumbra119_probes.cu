// SPDX-License-Identifier: Apache-2.0
// Compile-only. Launch pages then stop on the same stream after certificate validation.
// One immutable, disjoint frontier for one head. All exponents use a common Q12 origin.
#include <cuda_runtime.h>
using U64 = unsigned long long;
struct Partial { U64 b; unsigned n; int upper; unsigned bad; };
struct Decision { U64 b,z; int maxUpper; unsigned mayStop; };
constexpr int low=-4000000;
constexpr unsigned maxN=4194304;
__device__ __forceinline__ Partial reduceWarp(Partial a) {
 #pragma unroll
 for(int step=16;step>0;step>>=1) {
   a.b+=__shfl_down_sync(0xffffffff,a.b,step);
   a.n+=__shfl_down_sync(0xffffffff,a.n,step);
   a.upper=max(a.upper,__shfl_down_sync(0xffffffff,a.upper,step));
   a.bad|=__shfl_down_sync(0xffffffff,a.bad,step);
 }
 return a;
}
// First stage. 256 threads per CTA, ceil(pages/256) CTAs.
// q is a signed multiple of 1/16, shadow code c=(nibble-8)/16, head scale 1/16.
// qUpper is ceil(16*norm(q)). parent is validated Q12 or 4000000 for a root.
// bias is a natural logit upper bound in signed Q12 BEFORE the log2 conversion.
extern "C" __global__ void penumbra_pages(
 const short* q,const unsigned char *shadow,const float* radius,
 const unsigned* length,const int *parent,const int* bias,unsigned pages,
 unsigned qUpper,int m,Partial *out) {
 unsigned i=blockIdx.x*256+threadIdx.x;
 if(blockDim.x!=256||gridDim.x>32) return;
 Partial a={0,0,low,0};
 if(i<pages&&i<8192){
  float rr=radius[i];
  unsigned n=length[i]; int cap=parent[i];
  int dp=0; unsigned ss=0;
  #pragma unroll 1
  for(unsigned j=0;j<128;++j){
    unsigned c=shadow[i*128+j];
    int x=q[2*j],y=q[2*j+1];
    // Bound intermediates even for corrupt query words.
    a.bad|=(abs(x)>2047||abs(y)>2047);
    ss+=unsigned(x*x)+unsigned(y*y);
    dp+=x*(int(c&15)-8)+y*(int(c>>4)-8);
  }
  if(!(rr>=0.0f&&rr<=4095.0f)||qUpper>65535||qUpper*qUpper<ss||
     cap< -3030001||cap>4000000||n==0||n>512||m< -3030001||m>3030001) a.bad=1;
  if(!a.bad) {
   unsigned r=__float2uint_ru(rr*16.0f);
   long long x=(long long)dp+(long long)qUpper*r+bias[i];
   if(x< -2097152||x>2097152) a.bad=1;
   else {
    int u=min(cap,int((12102203LL*x+8388607LL)>>23)+1);
    a.upper=u; a.n=n;
    if(u>m) a.bad=1; // force another read / rebase
    else {
     unsigned shift=min(24u,unsigned(m-u)>>12);
     a.b=(U64)n*((1u<<(24-shift))+16u);
    }
   }
  }
 }
 a=reduceWarp(a);
 if((threadIdx.x&31)==0) out[i>>5]=a;
}
// One warp, launched after pages. z is the lower denominator, in Q24 units.
// Host/controller validates frontier membership, certificate epoch and partial sizes.
// mayStop authorizes a mass-limited read stop only. Logit commit needs a separate margin.
extern "C" __global__ void penumbra_stop(
 const Partial* in,unsigned groups,unsigned unread,unsigned read,U64 z,
 unsigned tau,int cutoff,unsigned epochOK,Decision* out) {
 if(blockDim.x!=32||blockIdx.x!=0) return;
 unsigned lane=threadIdx.x;
 Partial a={0,0,low,0};
 for(unsigned i=lane;i<min(groups,256u);i+=32) {
   Partial t=in[i]; a.bad|=t.bad;
   a.bad|=(t.n>16384||t.b>U64(t.n)*16777232ull);
   a.upper=max(a.upper,t.upper); a.n+=t.n; a.b+=t.b;
 }
 a=reduceWarp(a);
 if(!lane){
   bool valid=!a.bad&&epochOK==1&&groups<=256&&a.n==unread&&read>0&&
     read<=maxN&&unread<=maxN-read&&z>0&&z<=U64(read)*16777216ull&&
     tau<=4096&&cutoff>low&&cutoff<=4000000;
   bool ok=valid&&a.upper<cutoff&&4096ull*a.b<=U64(tau)*(z+a.b);
   out[0]=Decision{a.b,z,a.upper,unsigned(ok)};
 }
}

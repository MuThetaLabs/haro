// SPDX-License-Identifier: Apache-2.0
// Input is the existing score plane. Status is sticky, one word per query.
// Launch (queries,1,1) x (1024,1,1). No dynamic shared storage.
#include <cuda_runtime.h>
#include <stdint.h>
using U=uint32_t;
constexpr U All=0xffffffffu;
struct Scratch107 {
 U bins[32][256];
 U totals[32];
 U chosen,left,bad;
};
static_assert(sizeof(Scratch107)==32908,"contract");
__device__ __forceinline__ U key107(U w){
 const U mag=w & 0x7fffffffu;
 if(mag>=0x7f800000u)return 0;
 if(!mag)return 0x80000000u;
 return w>>31? ~w : w | 0x80000000u;
}
__device__ __forceinline__ U weight107(U i,U n,bool pages){
 return pages?1u:min(4u,n-4*i);
}
__device__ __forceinline__ U scan107(U x,U lane){
 #pragma unroll
 for(U delta=1;delta<32;delta*=2){
  U prev=__shfl_up_sync(All,x,delta);
  if(lane>=delta)x+=prev;
 }
 return x;
}
// Exactly one lane per warp supplies a total. The final fence protects readers
// from the next use of totals. All 32 warps execute both barriers.
__device__ __forceinline__ U prior107(U x,U* totals,U w,U l){
 if(l==0)totals[w]=x;
 __syncthreads();
 U s=scan107(totals[l],l);
 U res=__shfl_sync(All,s,(w+31)&31);
 __syncthreads();
 return w?res:0;
}
extern "C" __global__ __launch_bounds__(1024,1)
void haro_radix107(const U* __restrict__ scores,const U* __restrict__ cells,
                   U* __restrict__ output,U* __restrict__ status,
                   U queries,U stride,U pitch,U k){
 __shared__ Scratch107 a;
 const U q=blockIdx.x,t=threadIdx.x,w=t>>5,l=t&31;
 if(q>=queries)return;
 if(blockDim.x!=1024||blockDim.y!=1||blockDim.z!=1||gridDim.x!=queries||
    gridDim.y!=1||gridDim.z!=1||queries>16||pitch<k||pitch>2051||
    (k!=2051&&k!=128&&k!=48)){
  if(!t)atomicOr(status+q,1u);
  return;
 }
 const U n=cells[q];const bool pages=k!=2051;
 const U length=pages?(n>>6):((n>>2)+1);
 const U count=pages?length:((n+3)>>2);
 if(n<65536||n>4194304||stride<length||stride>1048578||(pages&&(n&63))){
  if(!t)atomicOr(status+q,2u);
  return;
 }
 const U* row=scores+uint64_t(q)*stride;
 U* ids=output+uint64_t(q)*pitch;
 if(!t){a.chosen=0;a.left=k;a.bad=status[q];}
 __syncthreads();
 if(a.bad)return;
 // Validate the exact sentinel as well. Only mathematical cells carry mass.
 U bad=0;
 for(U i=t;i<length;i+=1024)bad|=(key107(row[i])==0);
 if(__syncthreads_or(bad)){
  if(!t)atomicOr(status+q,4u);
  return;
 }
 U mask=0;
 #pragma unroll 1
 for(int shift=24;shift>=0;shift-=8){
  U prefix=a.chosen,want=a.left;
  #pragma unroll
  for(U j=l;j<256;j+=32)a.bins[w][j]=0;
  __syncthreads();
  // A warp owns a private histogram. Match exact digits first, then
  // serialize distinct digits sharing one bank. All warp votes use 32 lanes.
  for(U base=w*32;base<count;base+=1024){
   const U i=base+l;
   const U code=i<count?key107(row[i]):0;
   const U digit=(code>>shift)&255;
   const bool valid=i<count&&(code&mask)==prefix;
   const U group=__match_any_sync(All,valid?digit:256u);
   const U bank=__match_any_sync(All,digit&31);
   const U shortTail=__ballot_sync(All,!pages&&i+1==count&&(n&3));
   const U mass=__popc(group)*(pages?1u:4u)-((group&shortTail)?4-(n&3):0);
   const bool leader=valid&&l+1==U(__ffs(group));
   U pending=__ballot_sync(All,leader);
   while(pending){
    bool take=leader && (pending&(1u<<l)) && l+1==U(__ffs(bank&pending));
    if(take)a.bins[w][digit]+=mass;
    __syncwarp(All);
    pending &= ~__ballot_sync(All,take);
   }
  }
  __syncthreads();
  U digit=255-(t&255),sum=0;
  if(t<256){
   #pragma unroll 1
   for(U j=0;j<32;++j)sum+=a.bins[j][digit];
  }
  U v=scan107(sum,l);
  U offset=prior107(__shfl_sync(All,v,31),a.totals,w,l);
  if(t<256&&offset+v-sum<want&&want<=offset+v){
   a.chosen=prefix|(digit<<shift);
   a.left=want-(offset+v-sum);
  }
  mask|=255u<<shift;
  __syncthreads();
 }
 // Stable two-pass scatter. Partition whole ordered intervals across warps.
 const U lo=count*w/32,hi=count*(w+1)/32,th=a.chosen;
 U high=0,eq=0;
 for(U i=lo+l;i<hi;i+=32){
  const U z=key107(row[i]),m=weight107(i,n,pages);
  high+=z>th?m:0;eq+=z==th?m:0;
 }
 high=__shfl_sync(All,scan107(high,l),31);
 eq=__shfl_sync(All,scan107(eq,l),31);
 U prior=prior107(eq,a.totals,w,l);
 U quota=min(eq,a.left-min(a.left,prior));
 U size=high+quota;
 U start=prior107(size,a.totals,w,l);
 U p=start;
 for(U base=lo;base<hi;base+=32){
  U i=base+l,z=i<hi?key107(row[i]):0,m=i<hi?weight107(i,n,pages):0;
  U tie=z==th?m:0;
  U cumulative=scan107(tie,l),pre=cumulative-tie;
  U keep=z>th?m:min(quota,cumulative)-min(quota,pre);
  const U offsets=scan107(keep,l);
  const U dest=p+offsets-keep;
  if(dest+keep<=k){
   #pragma unroll
   for(U j=0;j<4;++j)if(j<keep)ids[dest+j]=pages?i:4*i+j;
  }else atomicOr(status+q,8u);
  p+=__shfl_sync(All,offsets,31);
  quota-=min(quota,__shfl_sync(All,cumulative,31));
 }
 if(l==0&&(quota||p!=start+size||(w==31&&p!=k)))atomicOr(status+q,16u);
}

#include "haro/kernels/qsa_radix_topk_cuda.cuh"
namespace haro::phase102::qsa {
namespace {
void checked(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}
void launch_radix1024(const RadixLayout& b, U32 queries, cudaStream_t stream) {
    haro_radix107<<<queries,1024,0,stream>>>(b.scores.data,b.lengths.data,b.output.data,
                                         b.status.data,queries,b.stride,b.pitch,b.k);
    checked(cudaGetLastError());
}
void select_checked(const RadixLayout& b, const Words& lengths, const Words& pages,
                    DeviceLimits limits, cudaStream_t stream) {
    require(stream != nullptr, "missing selector stream");
    check_radix(b,lengths,pages,limits);
    // Standalone dispatch consumes a completed, error-free input plane.
    const auto q = static_cast<U32>(lengths.size());
    Words bad(q,1), seen(q,0);
    checked(cudaMemsetAsync(b.status.data,0,sizeof(U32)*q,stream));
    launch_radix1024(b,q,stream);
    checked(cudaMemcpyAsync(bad.data(),b.status.data,sizeof(U32)*q,cudaMemcpyDeviceToHost,stream));
    checked(cudaMemcpyAsync(seen.data(),b.lengths.data,sizeof(U32)*q,cudaMemcpyDeviceToHost,stream));
    checked(cudaStreamSynchronize(stream));
    require(seen==lengths,"replayed radix geometry");
    for (auto error : bad) require(!error,"invalid radix output");
}
} // namespace haro::phase102::qsa

// SPDX-License-Identifier: Apache-2.0
// Offline probes. Post-validated dimensions. All launches use complete 128-thread blocks.
// Global arrays must not alias live sources. Position parameters apply to the rotated slice only.
using U=unsigned;
struct Pair {float x,y;};
extern "C" __global__ void rope_shift(const Pair* keys,const Pair* cs,Pair* out,U pairs){
 U i=blockIdx.x*128u+threadIdx.x;
 if(i>=pairs)return;
 Pair in=keys[i],r=cs[i&31u];
 out[i]={r.x*in.x-r.y*in.y,r.y*in.x+r.x*in.y};
}
// Each CTA computes one row of the two ordered 128x128 products.
// Prefix warps use no atomics. One writer per result scalar.
extern "C" __global__ void join_pair(const float* a1,const float* b1,const float* a2,const float* b2,
                                      float* ao,float* bo){
 U r=blockIdx.x,lane=threadIdx.x;
 U base=(r>>7)*16384,idx=r*128+lane;
 float u=0.f,v=0.f;
 #pragma unroll 1
 for(U j=0;j<128;++j){
  float a=a2[r*128+j];U k=base+j*128+lane;
  u+=a*a1[k];v+=a*b1[k];
 }
 ao[idx]=u;bo[idx]=v+b2[idx];
}
// Valid positive row masses computed at the same exponential reference.
// The caller replays canonical ordering if word parity is required.
extern "C" __global__ void cross_stats(const Pair* local,const Pair* older,Pair* out,U n){
 U i=blockIdx.x*128u+threadIdx.x;if(i>=n)return;
 Pair a=local[i],b=older[i];out[i]={a.x+b.x,a.y+b.y};
}
// LCP per stripe, then reduce by minimum in logical order. Ignore padded lanes.
extern "C" __global__ void token_boundary(const U* oldIds,const U* fullIds,U n,U* first){
 U i=blockIdx.x*128u+threadIdx.x,lane=i&31u;
 U m=__ballot_sync(0xffffffffu,i<n&&oldIds[i]!=fullIds[i]);
 if(lane==0&&i<n)first[i>>5]=m?i+U(__ffs(m)-1):n;
}
// Compare one chain per warp. The caller must supply true target per-node causal argmax and an
// independent certificate of all-logit bit equality. Only the prefix before the first error survives.
extern "C" __global__ void root_prefix(const U* proposal,const U* target,const U* parity,
                                       const U* lengths,U* accepted){
 U i=blockIdx.x*128u+threadIdx.x,s=i>>5,j=i&31u,n=lengths[s];
 bool bad=n>8;
 if(j<n)bad=bad||proposal[i]!=target[i]||target[i]>=248320||parity[i]!=1;
 U diff=__ballot_sync(0xffffffffu,bad);
 if(j==0)accepted[s]=diff?U(__ffs(diff)-1):n;
}
// Double-buffered Jacobi sweep. Grid covers output chunks only. No in-place neighbor writes.
extern "C" __global__ void jacobi(const float* a,const float* bias,const float* prev,float* next){
 U i=blockIdx.x*128u+threadIdx.x,j=threadIdx.x,base=(blockIdx.x>>7)*16384u;
 float x=0.f;
 #pragma unroll 1
 for(U k=0;k<128;++k)x+=a[blockIdx.x*128u+k]*prev[base+k*128u+j];
 next[i]=x+bias[i];
}
// Compare every state bit against independent exact transitions. Consumers require every mask == 0.
extern "C" __global__ void residual_mask(const U* observed,const U* expected,U n,U* masks){
 U i=blockIdx.x*128u+threadIdx.x;
 U m=__ballot_sync(0xffffffffu,i<n&&observed[i]!=expected[i]);
 if((i&31u)==0&&i<n)masks[i>>5]=m;
}
extern "C" __global__ void rollback_words(const U* parent,const U* proposal,const U* valid,U* next,U n){
 U i=blockIdx.x*128u+threadIdx.x;if(i<n)next[i]=valid[0]==1?proposal[i]:parent[i];
}

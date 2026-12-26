#include "haro/kernels/mih6.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(__NVCC__)
#include <cuda/atomic>
#endif

namespace haro::kernels::mih6 {
namespace {
using U=uint32_t;
using Expert=::haro::mih6::Expert;
struct Segment { U expert,first,count; };
struct Plan {
    U offset[257], order[4096], counts[12];
    Segment queue[12][3072]; // at most 256+4096/2 sparse segments (256+4096/16 dense)
};
static_assert(sizeof(Plan)<=plan_bytes);
struct Args {
    const uint8_t* file;
    const Expert* directory;
    uint64_t length;
    Plan* plan;
    float* input;
    float* gu;
    float* parts;
    U* latch;
    U layer;
};
// Partial residency uses the tail of the existing 512 KiB plan. Every
// launch is ordered on the caller's stream. No pointer survives a stripe.
struct Extra {
    const uint8_t* resolved[256];
    U demand[256],covered[256],wave_hits[4096];
    U mask[8],wave_count,epoch;
};
constexpr size_t extra_off=(sizeof(Plan)+7)&~size_t(7);
static_assert(extra_off+sizeof(Extra)<=plan_bytes);
__device__ __forceinline__ Extra* extra(Args a) {
    return reinterpret_cast<Extra*>(reinterpret_cast<uint8_t*>(a.plan)+extra_off);
}
__device__ __forceinline__ float checked(float v,U* fault,U layer,U index,U stage) {
    if(!isfinite(v)) {
        if(atomicCAS(fault+3,0u,8u)==0) {
            fault[12]=stage;fault[13]=layer*2;fault[14]=index;fault[15]=__float_as_uint(v)&0x7fffffff;
        }
        return 0;
    }
    return v;
}
// Each expert owns one cursor. Scan input slots in the original order,
// independently of the order in which warps reach the counting pass.
template<int Lo> __global__ void mih6_plan(Args a,const int* ids,U hits,bool approx) {
    __shared__ U n[256],bad;
    U e=threadIdx.x;
    if(!e) bad=0;
    n[e]=0;
    if(e<12)a.plan->counts[e]=0;
    __syncthreads();
    for(U i=e;i<hits;i+=256) {
        const U id=ids[i];
        if(id>=256) atomicOr(&bad,1u);
        else atomicAdd(n+id,1u);
        for(U j=i&~7u;j<i;++j) if(ids[i]==ids[j]) atomicOr(&bad,1u);
    }
    const auto d=a.directory[e];
    if(d.k<Lo || d.k>Lo+3 || d.flags || d.generator || d.cluster!=255 ||
       d.bytes!=49152u+196608u*d.k || (d.offset&255) || d.offset<167936 ||
       d.offset>a.length || d.bytes>a.length-d.offset) atomicOr(&bad,2u);
    __syncthreads();
    if(bad) {
        // A captured graph still runs its later kernels. Give those kernels
        // defined inputs on rejection instead of reusing an older stripe.
        if(!e) atomicOr(a.latch,bad);
        for(U j=e;j<1024*hits;j+=256) a.gu[j]=0;
        for(U j=e;j<2048*hits;j+=256) a.parts[j]=0;
        return;
    }
    if(!e) {
        U cur=0;
        for(U k=Lo;k<=Lo+3;k++) for(U id=0;id<256;id++) if(a.directory[id].k==k) {
            a.plan->offset[id]=cur;
            for(U left=n[id];left;) {
                const U kind=(!approx || left<=2)?0:(left<=8?1:2);
                const U take=min(left,kind?16u:2u), bin=3*(Lo==4?((k-3)&3):(k-3))+kind;
                a.plan->queue[bin][a.plan->counts[bin]++]={id,cur,take};
                cur+=take;left-=take;
            }
        }
        a.plan->offset[256]=cur;
    }
    __syncthreads();
    if(n[e]) {
        U dst=a.plan->offset[e];
        for(U i=0;i<hits;i++) if(U(ids[i])==e) a.plan->order[dst++]=i;
    }
}

// Rotate four adjacent input coordinates per lane, then butterfly the
// remaining five axes. GU is reused in place only after both projections.
template<bool Wave> __device__ __forceinline__ void rotate6(Args a,const float* x,bool down,U blocks) {
    const U id=blockIdx.x*4+threadIdx.x/32;
    if constexpr(Wave) { if(id>=extra(a)->wave_count*4)return; }
    else if(id>=blocks)return;
    const U lane=threadIdx.x&31,hit=Wave?extra(a)->wave_hits[id/4]:id/(down?4:16),off=128*(id%(down?4:16))+4*lane;
    const U m=lane<8?0xe46a0359u:lane<16?0x42f85949u:lane<24?0xa4c63bbbu:0x49f250a9u;
    float* dst=down?a.gu+1024*hit+off:a.input+2048*hit+off;
    const float* src=down?dst:x+2048*hit+off;
    float h[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        const float f=src[j];
        float v=down?(f/(1.0f+expf(-f)))*src[j+512]:f;
        v=checked(v,a.latch,a.layer,hit,down?3:2);
        h[j]=(m>>(4*(lane&7)+j))&1?-v:v;
    }
    #pragma unroll
    for(int d=1;d<=2;d*=2) {
        #pragma unroll
        for(int j=0;j<4;j++) if(!(j&d)) {
            const float p=h[j],q=h[j+d];h[j]=p+q;h[j+d]=p-q;
        }
    }
    #pragma unroll
    for(int j=0;j<4;j++) {
        float v=h[j];
        #pragma unroll
        for(int d=1;d<32;d*=2) {
            const float q=__shfl_xor_sync(0xffffffff,v,d);
            v=lane&d?q-v:v+q;
        }
        dst[j]=checked(__fmul_rn(v,0.08838834764831844f),a.latch,a.layer,hit,4);
    }
}

__global__ void mih6_rotate(Args a,const float* x,bool down,U blocks) {
    rotate6<false>(a,x,down,blocks);
}
__global__ void mih6_wave_rotate(Args a) {
    rotate6<true>(a,nullptr,true,0);
}

__device__ __forceinline__ U half_code(U z) {
    U h;
    asm("lop3.b32 %0,%1,0x8fff8fff,0x3b603b60,0x6a;" : "=r"(h):"r"(z));
    return h;
}
template<int K> __device__ __forceinline__ U pair(U v) {
    U x=(v*0x9e3779b1u+0x7f4a7c15u)<<(22-K);
    U z=((x<<16)|(x>>16))*0x2c1b3c6du+0x9e3779b9u,t=z*0x297a2d39u+0x7f4a7c15u,h;
    asm("add.rn.f16x2 %0,%1,%2;" : "=r"(h):"r"(half_code(z)),"r"(half_code(t)));
    return h;
}
__device__ __forceinline__ float low(U b){return __half2float(__ushort_as_half((unsigned short)b));}
__device__ __forceinline__ float high(U b){return low(b>>16);}
__device__ __forceinline__ const float* input(const Args& a,bool down,U h) {
    return down?a.gu+h*1024:a.input+(h/8)*2048;
}
__device__ __forceinline__ float* output(const Args& a,bool down,U h) {
    return down?a.parts+h*2048:a.gu+h*1024;
}
template<int K,bool Partial> __device__ __forceinline__ const U* role(const Args& a,U e,bool down,U r) {
    const auto* base=Partial?extra(a)->resolved[e]:a.file+a.directory[e].offset;
    return reinterpret_cast<const U*>(base+(down?2u:r/512)*(65536*K+16384));
}
template<int K> __device__ __forceinline__ float scale(const U* p,U b) {
    return __half2float(reinterpret_cast<const __half*>(p+16384*K)[b]);
}

template<int K,bool Partial=false>
__global__ __launch_bounds__(128,8) void mih6_sparse(Args a,bool down) {
    // The k4..6 kernels retain their existing offsets. Ultra replaces k3 by k7.
    constexpr int bin=((K-3)&3)*3;
    const U w=threadIdx.x/32,l=threadIdx.x%32,r=blockIdx.x*4+w;
    const U groups=down?4:16,base=(down?r:r%512)*groups;
    __shared__ uint4 packed[4][K];
    for(U q=blockIdx.y;q<a.plan->counts[bin];q+=gridDim.y) {
        const auto seg=a.plan->queue[bin][q];
        const auto* p=role<K,Partial>(a,seg.expert,down,r);
        const U h=a.plan->order[seg.first];
        const U t=seg.count==2?a.plan->order[seg.first+1]:h;
        float s0=0,s1=0;
        #pragma unroll 1
        for(U j=0;j<groups;j+=2) {
            // K uint4 loads cover exactly two blocks even at 24/40 B.
            if(l<K) packed[w][l]=reinterpret_cast<const uint4*>(p+(base+j)*2*K)[l];
            __syncwarp();
            #pragma unroll 1
            for(U b=0;b<2;b++) {
                const U word=l<2*K?reinterpret_cast<const U*>(packed[w])[b*2*K+l]:0;
                const U bit=2*l*K,ix=bit/32;
                U u=__shfl_sync(~0u,word,ix),v=__shfl_sync(~0u,word,ix+1==2*K?0:ix+1);
                U f=__funnelshift_r(u,v,bit&31);
                U p0=pair<K>(f),p1=pair<K>(f>>K);
                const float m=scale<K>(p,base+j+b);
                const U off=(j+b)*128+4*l;
                float z0=0,z1=0;
                #pragma unroll
                for(int d=0;d<4;d++) {
                    const U c=d<2?p0:p1;
                    float weight=__fmul_rn((d&1)?high(c):low(c),m);
                    z0=__fmaf_rn(weight,input(a,down,h)[off+d],z0);
                    if(seg.count==2)z1=__fmaf_rn(weight,input(a,down,t)[off+d],z1);
                }
                #pragma unroll
                for(int d=16;d;d/=2) {
                    z0+=__shfl_down_sync(~0u,z0,d);z1+=__shfl_down_sync(~0u,z1,d);
                }
                s0+=z0;s1+=z1;
            }
            __syncwarp();
        }
        if(!l) {
            output(a,down,h)[r]=checked(s0,a.latch,a.layer,h,8);
            if(seg.count==2) output(a,down,t)[r]=checked(s1,a.latch,a.layer,t,8);
        }
    }
}
#include "mih6_mma.cuh"

__global__ void mih6_fold(U layer,const float* parts,const float* weights,const float* shared,
                          const float* gates,float* out,U* latch) {
    const U t=blockIdx.y,r=blockIdx.x*128+threadIdx.x;
    float sum=0;
    #pragma unroll
    for(U i=0;i<8;i++) sum=__fmaf_rn(weights[t*8+i],parts[(t*8+i)*2048+r],sum);
    const float gate=gates?1.f/(1.f+expf(-gates[t])):1.f;
    out[t*2048+r]=checked(__fmaf_rn(gate,shared[t*2048+r],sum),latch,layer,t,10);
}
template<int K> void dispatch(Args a,Options o,U rows,bool down,cudaStream_t s) {
    const U n=down?2048:1024;
    const U jobs=rows<8?rows*8:64;
    mih6_sparse<K><<<dim3(n/4,jobs),128,0,s>>>(a,down);
    if(o.approx) {
        mih6_dense<K,8><<<dim3(n/64,jobs),128,0,s>>>(a,down,o.async);
        mih6_dense<K,16><<<dim3(n/64,jobs),128,0,s>>>(a,down,o.async);
    }
}
__device__ void reject_partial(Args a,U hits) {
    const U i=threadIdx.x;
    if(i<12)a.plan->counts[i]=0;
    if(!i){atomicOr(a.latch,16u);extra(a)->wave_count=0;}
    for(U j=i;j<1024*hits;j+=256)a.gu[j]=0;
    for(U j=i;j<2048*hits;j+=256)a.parts[j]=0;
}

// The original planner validates the route and constructs its stable
// permutation. Only this setup pass reads the mutable device owner table.
#if defined(__NVCC__)
#define R554_GRID __grid_constant__
#else
#define R554_GRID
#endif
template<int Lo> __global__ void mih6_resolve(Args a,const R554_GRID ri554::Binding b,uint64_t generation,const int* ids,
                             U hits,unsigned long long* traffic,bool staged) {
    __shared__ U n[256],bad;
    auto* x=extra(a);
    const U e=threadIdx.x, id=a.layer*256+e, epoch=b.map->epoch;
    n[e]=0;
    if(!e){bad=a.latch[0];x->epoch=epoch;x->wave_count=0;}
    if(e<8)x->mask[e]=0;
    __syncthreads();
    for(U j=e;j<hits;j+=256)if(U(ids[j])<256)atomicAdd(n+ids[j],1u);
    const auto d=a.directory[e];
    const auto addr=ri554::resolve6<Lo>(b,a.length,generation,id,d,epoch);
    if(!addr)atomicOr(&bad,1u);
    __syncthreads();
    if(bad){reject_partial(a,hits);return;}
    x->resolved[e]=reinterpret_cast<const uint8_t*>(uintptr_t(addr));
    x->demand[e]=n[e];x->covered[e]=0;
    if(n[e]) {
        const bool cold=b.map->slot[id].id==ri554::cold;
        if(cold)atomicOr(x->mask+(e>>5),1u<<(e&31));
        if(traffic) {
            atomicAdd(traffic+unsigned(cold),(unsigned long long)n[e]);
            if(cold && !staged)atomicAdd(traffic+2,(unsigned long long)d.bytes);
        }
    }
}

// One live token has eight unique slots. Every CTA derives its source
// from the immutable alias, never from the pointer another CTA publishes.
// The subsequent kernel boundary orders every vector write before GU.
template<int Lo> __global__ void mih6_gather(Args a,const int* ids,const ri554::Map* map,
                            const uint8_t* alias,uint8_t* stage) {
    if(a.latch[0])return;
    const U j=blockIdx.y,e=U(ids[j]);
    if(e>=256 || map->slot[a.layer*256+e].id!=ri554::cold)return;
    const auto d=a.directory[e]; // checked by mih6_resolve
    auto* dst=stage+size_t(j)*(49152u+196608u*(Lo+3));
    const U i=blockIdx.x*128+threadIdx.x;
    if(i<d.bytes/16)reinterpret_cast<uint4*>(dst)[i]=reinterpret_cast<const uint4*>(alias+d.offset)[i];
    if(!i)extra(a)->resolved[e]=dst;
}

// Empty Wave selects the hot subset. Later calls can name cold records
// only once, and only within the leased extents. Rebuild complete expert
// segments from the original order, never split across banks.
template<int Lo> __global__ void mih6_select(Args a,const R554_GRID ri554::Wave wave,const R554_GRID Bank bank,U hits,bool approx) {
    const U i=threadIdx.x;
    auto* x=extra(a);
    if(i<12)a.plan->counts[i]=0;
    __shared__ U bad;
    if(!i)bad=a.latch[0];
    __syncthreads();
    if(!i && !bad) {
        U total=0, end0=0, end1=0;
        const U bound=wave.size?wave.size:256u;
        for(U j=0;j<bound;++j) {
            U e=j;
            if(wave.size) {
                const auto item=wave.records[j];
                e=item.e;
                if(e>=256 || item.region>=2 || a.directory[e].k!=item.k ||
                   !(x->mask[e>>5]&(1u<<(e&31)))) {bad=1;break;}
                const U reg=item.region,cap=bank.capacity[reg],bytes=a.directory[e].bytes;
                if(!bank.ptr[reg] || item.offset!=(reg?end1:end0) || (item.offset&255u) ||
                   item.offset>cap || bytes>cap-item.offset) {bad=1;break;}
                if(reg)end1+=bytes;else end0+=bytes;
                x->resolved[e]=bank.ptr[reg]+item.offset;
            } else if((x->mask[e>>5]&(1u<<(e&31))) || !x->demand[e])continue;
            U left=x->demand[e],cur=a.plan->offset[e];
            if(x->covered[e] || !left || cur>hits || left>hits-cur || left>hits-total) {bad=1;break;}
            x->covered[e]=left;
            for(U z=0;z<left;++z)x->wave_hits[total++]=a.plan->order[cur+z];
            while(left) {
                const U kind=(!approx || left<=2)?0:(left<=8?1:2);
                const U take=min(left,kind?16u:2u),bin=3*(Lo==4?((a.directory[e].k-3)&3):(a.directory[e].k-3))+kind;
                if(bin>=12 || a.plan->counts[bin]>=3072){bad=1;break;}
                a.plan->queue[bin][a.plan->counts[bin]++]={e,cur,take};
                cur+=take;left-=take;
            }
            if(bad)break;
        }
        x->wave_count=total;
    }
    __syncthreads();
    if(bad)reject_partial(a,hits);
}

__global__ void mih6_coverage(Args a,U hits,const ri554::Map* map) {
    __shared__ U total,bad,seen[128];
    const U i=threadIdx.x;
    auto* x=extra(a);
    if(!i){total=0;bad=a.latch[0] | unsigned(x->epoch!=map->epoch);}
    if(i<128)seen[i]=0;
    __syncthreads();
    if(!a.latch[0]) {
        const U n=x->covered[i],first=a.plan->offset[i];
        if(n!=x->demand[i] || first>hits || n>hits-first)atomicOr(&bad,1u);
        else {
            atomicAdd(&total,n);
            for(U j=0;j<n;++j) {
                const U h=a.plan->order[first+j],bit=1u<<(h&31);
                if(h>=hits || (atomicOr(seen+(h>>5),bit)&bit))atomicOr(&bad,1u);
            }
        }
    }
    __syncthreads();
    if(bad || total!=hits)reject_partial(a,hits);
}
template<int K> void dispatch_partial(Args a,Options o,U rows,bool down,cudaStream_t s) {
    const U n=down?2048:1024,jobs=rows<8?rows*8:64;
    mih6_sparse<K,true><<<dim3(n/4,jobs),128,0,s>>>(a,down);
    if(o.approx) {
        mih6_dense<K,8,true><<<dim3(n/64,jobs),128,0,s>>>(a,down,o.async);
        mih6_dense<K,16,true><<<dim3(n/64,jobs),128,0,s>>>(a,down,o.async);
    }
}
Args args6(const Partial& r) {
    auto v=r.view;
    auto* x=reinterpret_cast<float*>(static_cast<uint8_t*>(r.work)+plan_bytes);
    return Args{v.file,reinterpret_cast<const Expert*>(v.file+4096+4096*v.layer),v.bytes,
        static_cast<Plan*>(r.work),x,x+2048*r.rows,r.parts,r.latch,v.layer};
}
bool valid6(const Partial& r) {
    auto v=r.view;
    return (v.lo==3 || v.lo==4) && v.file && !(uintptr_t(v.file)&255) && v.generation && v.layer<40 &&
           v.bytes>=::haro::mih6::payload && r.binding.map && r.binding.alias &&
           r.rows && r.rows<=512 && r.work && !(uintptr_t(r.work)&15) &&
           r.capacity>=scratch(r.rows) && r.input && r.ids && r.parts && r.latch;
}
template<int Lo> void prepare_partial(const Partial& r,Args a,bool staged,cudaStream_t s) {
    mih6_plan<Lo><<<1,256,0,s>>>(a,r.ids,r.rows*8,r.opt.approx);
    mih6_resolve<Lo><<<1,256,0,s>>>(a,r.binding,r.view.generation,r.ids,r.rows*8,r.counters,staged);
}
template<int Lo> void gather6(const Partial& r,Args a,cudaStream_t s) {
    constexpr unsigned blocks=::haro::mih6::expert_bytes(Lo+3)/(128*16);
    static_assert(blocks*128*16==::haro::mih6::expert_bytes(Lo+3));
    mih6_gather<Lo><<<dim3(blocks,8),128,0,s>>>(a,r.ids,r.binding.map,r.binding.alias,r.gather);
}
int launch_partial(const Partial& r,bool staged,cudaStream_t s) {
    auto a=args6(r);
    for(bool down:{false,true}) {
        if(down) {
            if(staged)mih6_wave_rotate<<<r.rows*8,128,0,s>>>(a);
            else mih6_rotate<<<r.rows*8,128,0,s>>>(a,nullptr,true,r.rows*32);
        }
        if(r.view.lo==4)dispatch_partial<7>(a,r.opt,r.rows,down,s);
        else dispatch_partial<3>(a,r.opt,r.rows,down,s);
        dispatch_partial<4>(a,r.opt,r.rows,down,s);
        dispatch_partial<5>(a,r.opt,r.rows,down,s);dispatch_partial<6>(a,r.opt,r.rows,down,s);
    }
    return int(cudaPeekAtLastError());
}
} // namespace

int project_partial(const Partial& r,CUstream_st* s) {
    if(!valid6(r))return -1;
    const auto a=args6(r);
    if(r.view.lo==4)prepare_partial<4>(r,a,false,s);
    else prepare_partial<3>(r,a,false,s);
    if(r.gather) {
        if(r.rows!=1 || (uintptr_t(r.gather)&255))return -1;
        if(r.view.lo==4)gather6<4>(r,a,s);else gather6<3>(r,a,s);
    }
    mih6_rotate<<<r.rows*4,128,0,s>>>(a,r.input,false,r.rows*16);
    return launch_partial(r,false,s);
}
int start_stripe(const Partial& r,ri554::Mask* host,CUstream_st* s,void* mask_done) {
    if(!valid6(r) || !host || !mask_done)return -1;
    const auto a=args6(r);
    if(r.view.lo==4)prepare_partial<4>(r,a,true,s);
    else prepare_partial<3>(r,a,true,s);
    auto* x=reinterpret_cast<Extra*>(static_cast<uint8_t*>(r.work)+extra_off);
    if(cudaMemcpyAsync(host,x->mask,sizeof(*host),cudaMemcpyDeviceToHost,s)!=cudaSuccess ||
       cudaEventRecord(static_cast<cudaEvent_t>(mask_done),s)!=cudaSuccess)return -1;
    mih6_rotate<<<r.rows*4,128,0,s>>>(a,r.input,false,r.rows*16);
    if(r.view.lo==4)mih6_select<4><<<1,256,0,s>>>(a,ri554::Wave{},Bank{},r.rows*8,r.opt.approx);
    else mih6_select<3><<<1,256,0,s>>>(a,ri554::Wave{},Bank{},r.rows*8,r.opt.approx);
    return launch_partial(r,true,s);
}
int run_wave(const Partial& r,const ri554::Wave& w,Bank b,CUstream_st* s) {
    if(!valid6(r) || !w.size || w.size>ri554::max_records)return -1;
    if(r.view.lo==4)mih6_select<4><<<1,256,0,s>>>(args6(r),w,b,r.rows*8,r.opt.approx);
    else mih6_select<3><<<1,256,0,s>>>(args6(r),w,b,r.rows*8,r.opt.approx);
    return launch_partial(r,true,s);
}
int check_stripe(const Partial& r,CUstream_st* s) {
    if(!valid6(r))return -1;
    mih6_coverage<<<1,256,0,s>>>(args6(r),r.rows*8,r.binding.map);
    return int(cudaPeekAtLastError());
}

int project(View v,Options opt,U rows,const float* x,const int32_t* ids,void* work,size_t cap,
            float* parts,U* latch,CUstream_st* s) {
    if((v.lo!=3 && v.lo!=4) || !rows || rows>512 || !v.file || (uintptr_t(v.file)&255) || !v.generation || v.layer>=40 ||
       v.bytes < ::haro::mih6::payload || !work || cap<scratch(rows) || (uintptr_t(work)&15) ||
       !x || !ids || !parts || !latch) return -1;
    Args a{v.file,reinterpret_cast<const Expert*>(v.file+4096+4096*v.layer),v.bytes,
           static_cast<Plan*>(work),reinterpret_cast<float*>(static_cast<uint8_t*>(work)+plan_bytes),
           nullptr,parts,latch,v.layer};
    a.gu=a.input+2048*rows;
    if(v.lo==4)mih6_plan<4><<<1,256,0,s>>>(a,ids,rows*8,opt.approx);
    else mih6_plan<3><<<1,256,0,s>>>(a,ids,rows*8,opt.approx);
    mih6_rotate<<<rows*4,128,0,s>>>(a,x,false,rows*16);
    for(bool down:{false,true}) {
        if(down)mih6_rotate<<<rows*8,128,0,s>>>(a,nullptr,true,rows*32);
        if(v.lo==4)dispatch<7>(a,opt,rows,down,s);
        else dispatch<3>(a,opt,rows,down,s);
        dispatch<4>(a,opt,rows,down,s);
        dispatch<5>(a,opt,rows,down,s);dispatch<6>(a,opt,rows,down,s);
    }
    return int(cudaPeekAtLastError());
}
int combine(U layer,U rows,const float* p,const float* w,const float* sh,const float* gates,
            float* out,U* latch,CUstream_st* s) {
    if(!rows || rows>512 || layer>=40 || !p || !w || !sh || !out || !latch)return -1;
    mih6_fold<<<dim3(16,rows),128,0,s>>>(layer,p,w,sh,gates,out,latch);
    return int(cudaPeekAtLastError());
}
#include "mih6_fused.cuh"
} // namespace haro::kernels::mih6

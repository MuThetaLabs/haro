// SPDX-License-Identifier: Apache-2.0
// Included by mih5.cu to share the v1 butterfly, codebook mux and reductions.
#pragma once
#include "haro/kernels/mih5_v2.hpp"
#include <cuda/atomic>

namespace haro::kernels::mih5::v2 {
namespace {
namespace fmt5 = ::haro::mih5;
struct Decode {
    LayerView layer;
    Routes r;
    Header* hdr;
    Segment* segments;
    const float* x;
    float *rot,*z,*down,*out;
    int hits;
    bool scalar;

    __device__ uint32_t generation() const {
        return (r.flight ? r.flight->nonce : uint32_t(*r.step))*41u+r.layer;
    }
    __device__ bool ready() const {
        if (hdr->status) return false; // The plan producer already signalled the host.
        const bool ok=hdr->generation==generation() && hdr->capacity==unsigned(hits) &&
            hdr->count>0 && hdr->count<=unsigned(hits);
        if (!ok && !blockIdx.x && !threadIdx.x) {
            atomicOr(r.error,3u);
            __threadfence_system();
        }
        return ok;
    }
    __device__ const fmt5::Expert& record(int h) const {
        return reinterpret_cast<const fmt5::Expert*>(layer.base)[r.ids[r.dst[h]]];
    }
};

// Each warp stages a row, including widths whose individual 64-column
// subgroups are not vector aligned. The subsequent broadcast is warp local.
__device__ __forceinline__ void stage_words(const uint32_t* src,uint32_t* dst,
                                            unsigned words,bool scalar) {
    unsigned lane=threadIdx.x&31;
    __syncwarp();
    if (!scalar && !(uintptr_t(src)&15u)) {
        #pragma unroll 1
        for (unsigned j=lane;j<words/4;j+=32)
            reinterpret_cast<uint4*>(dst)[j]=reinterpret_cast<const uint4*>(src)[j];
    } else {
        #pragma unroll 1
        for (unsigned j=lane;j<words;j+=32) dst[j]=src[j];
    }
    __syncwarp();
}

// One full rank row per warp. Vector fetches leave the lane's reduction
// sequence j=lane, lane+32, ... unchanged.
template<bool Down,bool Staged=false>
__device__ __forceinline__ void rank32(LayerView layer,int cluster,const float* x,
                                       const float* inv,float* z,uint32_t* stage,bool scalar) {
    constexpr int n=Down ? 512 : 2048;
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    const auto* basis=reinterpret_cast<const uint16_t*>(layer.base+
        fmt5::basis(layer.clusters,Down,cluster));
    uint32_t* buf=stage+warp*128;
    #pragma unroll 1
    for (int r=warp;r<32;r+=blockDim.x/32) {
        float dot=0;
        #pragma unroll 1
        for (int j=0;j<n;j+=256) {
            stage_words(reinterpret_cast<const uint32_t*>(basis+r*n+j),buf,128,scalar);
            if constexpr (Staged) {
                #pragma unroll 8
                for (int k=0;k<256;k+=32) {
                    const int a=k+lane;
                    dot+=fp(reinterpret_cast<const uint16_t*>(buf)[a])*x[j+a];
                }
            } else {
                #pragma unroll 1
                for (int k=0;k<256;k+=32) {
                    const int a=k+lane;
                    dot+=fp(reinterpret_cast<const uint16_t*>(buf)[a])*
                         (Down ? x[j+a] : x[j+a]*inv[j+a]);
                }
            }
        }
        dot=sum32(dot);
        if (!lane) z[r]=dot;
    }
}

template<bool Down,int Tile>
__device__ __forceinline__ void project(LayerView layer,fmt5::Expert rec,int row,
    const float* panel,uint32_t* stage,float (&acc)[Tile],bool scalar) {
    constexpr int n=Down ? 512 : 2048;
    const unsigned lane=threadIdx.x&31, b=rec.tier+2;
    const auto* f=layer.base+rec.rel_offset+fmt5::family_offset(Down,b);
    const auto* book=reinterpret_cast<const uint32_t*>(layer.base+fmt5::book_offset(Down,b));
    const uint32_t entry=book[lane&((1u<<b)-1)];
    uint32_t* w=stage+(threadIdx.x>>5)*(n/64)*5;
    stage_words(reinterpret_cast<const uint32_t*>(f+fmt5::planes(Down))+row*(n/64)*b,
                w,(n/64)*b,scalar);
    const auto* scales=reinterpret_cast<const uint16_t*>(f+fmt5::res_scale(Down))+row*(n/128);
    const float cs=fmaxf(1.e-8f,fp(reinterpret_cast<const uint16_t*>(f+fmt5::coeff_scale(Down))[row]));
    const float c=cs*reinterpret_cast<const int8_t*>(f)[row*32+lane];
    #pragma unroll
    for (int i=0;i<Tile;++i) acc[i]=c*panel[i*(n+32)+n+lane];
    #pragma unroll 1
    for (int t=0;t<n/64;++t) {
        const uint32_t pair=select_pair(w+t*b,b,lane,entry);
        const float scale=fmaxf(1.e-8f,fp(scales[t/2]));
        const float a=fp(uint16_t(pair))*scale, b1=fp(uint16_t(pair>>16))*scale;
        #pragma unroll
        for (int i=0;i<Tile;++i) {
            const float* h=panel+i*(n+32)+t*64+lane;
            acc[i]+=a*h[0]+b1*h[32];
        }
    }
    #pragma unroll
    for (int i=0;i<Tile;++i) acc[i]=sum32(acc[i]);
}

// Split even/odd coordinates in shared memory. Both loads in project are
// unit stride. Invalid tail lanes only see zeros, never a speculative read.
template<int N>
__device__ __forceinline__ void panel_copy(const float* rot,const float* z,float* dst,bool valid) {
    #pragma unroll 1
    for (int j=threadIdx.x;j<N/2;j+=blockDim.x) {
        float2 v=valid ? reinterpret_cast<const float2*>(rot)[j] : make_float2(0,0);
        const int off=(j>>5)*64+(j&31);
        dst[off]=v.x;
        dst[off+32]=v.y;
    }
    if (threadIdx.x<32) dst[N+threadIdx.x]=valid ? z[threadIdx.x] : 0.f;
}

// Input is immutable until every warp has consumed it. The prepared down
// vector and its rank contribution occupy the same 544-float hit record.
__device__ __forceinline__ void prepare_down(LayerView layer,fmt5::Expert rec,
    const float* act,int count,float* down,uint32_t* temp,bool scalar) {
    #pragma unroll 1
    for (int h=0;h<count;++h) {
        const float* x=act+h*512;
        float* dst=down+h*544;
        rank32<true>(layer,rec.down_cluster,x,nullptr,dst+512,temp,scalar);
        #pragma unroll 1
        for (int t=threadIdx.x/32;t<8;t+=blockDim.x/32)
            rotate64(x+t*64,dst+t*64,threadIdx.x&31);
    }
    __syncthreads();
}

template<int Rows>
__device__ __forceinline__ void gate_pairs(LayerView layer,fmt5::Expert rec,
    int start,int count,float* panel,uint32_t* stage,float* act,int stride,bool scalar) {
    #pragma unroll 1
    for (int i=threadIdx.x/32;i<Rows;i+=blockDim.x/32) {
        const int row=start+i;
        // Reuse one projection body. Only the two gate results cross the
        // partner boundary, never two sets of row pointers and scales.
        float g0=0.f,g1=0.f;
        #pragma unroll 1
        for (int part=0;part<2;++part) {
            float y[2];
            project<false,2>(layer,rec,row+part*512,panel,stage,y,scalar);
            if (!part) {
                g0=y[0];
                g1=y[1];
            } else if ((threadIdx.x&31)==0) {
                act[row]=fmt5::swiglu(g0,y[0]);
                if (count==2) act[stride+row]=fmt5::swiglu(g1,y[1]);
            }
        }
    }
}

template<int Tile>
__device__ __forceinline__ void down_rows(LayerView layer,fmt5::Expert rec,int base,int count,
    const float* down,float* panel,uint32_t* temp,float* out,const int32_t* dst,int first,bool scalar) {
    #pragma unroll 1
    for (int i=0;i<Tile;++i) {
        const float* x=down+(i<count ? i : 0)*544;
        panel_copy<512>(x,x+512,panel+i*544,i<count);
    }
    __syncthreads();
    #pragma unroll 1
    for (int row=base+threadIdx.x/32;row<base+32;row+=4) {
        float acc[Tile];
        project<true,Tile>(layer,rec,row,panel,temp,acc,scalar);
        if ((threadIdx.x&31)==0) {
            if constexpr (Tile==2) {
                // Read scatter indices only at the store. Keep both hit
                // accumulators statically indexed, including on odd tails.
                const volatile int32_t* map=dst;
                out[size_t(map ? map[first] : first)*2048+row]=acc[0];
                if (count==2)
                    out[size_t(map ? map[first+1] : first+1)*2048+row]=acc[1];
            } else {
                #pragma unroll
                for (int i=0;i<Tile;++i) {
                    if (i<count) out[size_t(dst ? dst[first+i] : first+i)*2048+row]=acc[i];
                }
            }
        }
    }
    __syncthreads();
}

// P0 uses 4160 panel floats, 2048 inverse floats and 1024 words of rank
// staging. After rank, the latter two regions become planes and activations.
__global__ void __launch_bounds__(256,4) mih5_v2_prefill_gu(LayerView layer,
    const Stripe* plan,const float* x,float* down,bool scalar) {
    __shared__ __align__(16) float sm[4160+2048+1024];
    const Segment seg=plan->pair[blockIdx.x];
    const auto rec=reinterpret_cast<const fmt5::Expert*>(layer.base)[seg.group];
    float* inv=sm+4160;
    const float* dinv=reinterpret_cast<const float*>(layer.base+fmt5::inv_offset);
    #pragma unroll 1
    for (int j=threadIdx.x;j<2048;j+=256) {
        inv[j]=dinv[j];
        sm[j]=x[plan->src[seg.first]*2048+j];
        sm[2080+j]=seg.count==2 ? x[plan->src[seg.first+1]*2048+j] : 0.f;
    }
    if (seg.count==1 && threadIdx.x<32) sm[4128+threadIdx.x]=0;
    __syncthreads();
    #pragma unroll 1
    for (int h=0;h<seg.count;++h) {
        float* row=sm+h*2080;
        rank32<false>(layer,rec.gu_cluster,row,inv,row+2048,
                      reinterpret_cast<uint32_t*>(inv+2048),scalar);
    }
    __syncthreads();
    #pragma unroll 1
    for (int t=threadIdx.x/32;t<32*seg.count;t+=8) {
        float* row=sm+(t/32)*2080+(t%32)*64;
        int lane=threadIdx.x&31;
        rotate64(row,row,lane);
        __syncwarp();
        float lo=row[lane*2],hi=row[lane*2+1];
        __syncwarp();
        row[lane]=lo;
        row[lane+32]=hi;
    }
    __syncthreads();
    auto* tmp=reinterpret_cast<uint32_t*>(inv);
    float* act=inv+1280;
    gate_pairs<512>(layer,rec,0,seg.count,sm,tmp,act,512,scalar);
    __syncthreads();
    prepare_down(layer,rec,act,seg.count,down+seg.first*544,tmp,scalar);
}

template<int Tile>
__global__ void __launch_bounds__(128,8) mih5_v2_prefill_down(LayerView layer,
    const Stripe* plan,const float* down,float* out,bool scalar) {
    __shared__ __align__(16) float sm[Tile*544+4*40];
    const Segment seg=Tile==8 ? plan->octet[blockIdx.y] : plan->pair[blockIdx.y];
    const auto rec=reinterpret_cast<const fmt5::Expert*>(layer.base)[seg.group];
    down_rows<Tile>(layer,rec,blockIdx.x*32,seg.count,down+seg.first*544,sm,
        reinterpret_cast<uint32_t*>(sm+Tile*544),out,nullptr,seg.first,scalar);
}

// The extra block consumes the immutable router outputs. Validate ranges
// before dereference. A permutation of all hits is required, even for T=1.
template<bool V3=false>
__device__ __forceinline__ void build_plan(Decode p,uint32_t* work,int mode=0) {
    const int tid=threadIdx.x, groups=*p.r.count;
    uint32_t* seen=work;
    // Destinations 256..511 must not alias the expert mask.
    uint32_t* used=work+PlanLayout::used;
    uint32_t* invalid=work+PlanLayout::invalid;
    uint32_t* offsets=work+PlanLayout::offsets;
    if (tid<PlanLayout::offsets) work[tid]=0;
    __syncthreads();
    if (!PlanLayout::valid(p.hits,groups) || p.r.start[0]!=0 || p.r.start[groups]!=p.hits) {
        if (!tid) {
            *p.hdr={0,p.generation(),1,unsigned(p.hits)};
            atomicOr(p.r.error,2u);
            __threadfence_system();
        }
        return;
    }
    for (int g=tid;g<groups;g+=128) {
        int a=p.r.start[g], b=p.r.start[g+1];
        bool ok=a>=0 && a<b && b<=p.hits && b-a<=p.hits/8;
        if (ok) {
            int e=-1;
            for (int h=a;h<b;++h) {
                const unsigned d=p.r.dst[h];
                if (d>=unsigned(p.hits) || unsigned(p.r.tok[h])!=d/8) { ok=false; break; }
                const unsigned id=p.r.ids[d];
                if (id>=256 || (h!=a && int(id)!=e)) { ok=false; break; }
                e=int(id);
                const unsigned bit=1u<<(d%32);
                if (atomicOr(seen+d/32,bit)&bit) { ok=false; break; }
                for (unsigned i=d&~7u;i<d;++i) if (p.r.ids[i]==e) ok=false;
            }
            if (ok) {
                const auto* checked=fmt5::directory_entry(p.layer.base,e,p.layer.clusters,p.r.bytes);
                const uint8_t* expected=p.r.pool+size_t(e)*sizeof(fmt5::Expert);
                const unsigned bit=1u<<(e%32);
                ok=checked && p.r.ptr[g]==uintptr_t(expected) && !(atomicOr(used+e/32,bit)&bit);
                if (ok) {
                    const auto r=*reinterpret_cast<const fmt5::Expert*>(expected);
                    ok=r.rel_offset==checked->rel_offset && r.gu_cluster==checked->gu_cluster &&
                       r.down_cluster==checked->down_cluster && r.tier==checked->tier && !r.reserved;
                }
            }
        }
        if (!ok) atomicOr(invalid,1u);
        const int width=V3 && ok ? segment_width(mode,b-a) : 2;
        offsets[g]=ok ? unsigned(b-a+width-1)/width : 0u;
    }
    __syncthreads();
    if (!tid) {
        unsigned s=0;
        for (int g=0;g<groups;++g) {
            unsigned n=offsets[g];
            offsets[g]=s;
            s+=n;
        }
        if (!s || s>unsigned(p.hits)) *invalid=1;
        if (V3 && p.r.flight && (!p.r.flight->nonce || p.r.flight->nonce>max_nonce ||
            p.r.flight->next!=p.generation())) *invalid=1;
        *p.hdr={*invalid ? 0u : s,p.generation(),*invalid,unsigned(p.hits)};
        if (*invalid) { atomicOr(p.r.error,2u); __threadfence_system(); }
    }
    __syncthreads();
    if (*invalid) return;
    for (int g=tid;g<groups;g+=128) {
        unsigned j=offsets[g];
        const int end=p.r.start[g+1];
        const int begin=p.r.start[g];
        const int width=V3 ? segment_width(mode,end-begin) : 2;
        for (int h=begin;h<end;h+=width)
            p.segments[j++]={V3 ? p.r.ids[p.r.dst[h]] : g,h,end-h<width ? end-h : width,
                             unsigned(V3 && width==2)};
    }
}

__global__ void __launch_bounds__(128,4) mih5_v2_prepare(Decode p) {
    __shared__ __align__(16) float sm[4096+512];
    const unsigned d=blockIdx.x;
    if (d==unsigned(p.hits)) { build_plan(p,reinterpret_cast<uint32_t*>(sm)); return; }
    const unsigned t=d/8;
    const auto* rec=fmt5::directory_entry(p.layer.base,p.r.ids[d],p.layer.clusters,p.r.bytes);
    if (!rec) return; // The plan block reports invalid IDs to the mapped error word.
    for (unsigned j=t*8;j<d;++j) {
        auto* prev=fmt5::directory_entry(p.layer.base,p.r.ids[j],p.layer.clusters,p.r.bytes);
        if (!prev || prev->gu_cluster==rec->gu_cluster) return;
    }
    const float* inv=reinterpret_cast<const float*>(p.layer.base+fmt5::inv_offset);
    for (int j=threadIdx.x;j<2048;j+=128) {
        sm[j]=p.x[t*2048+j];
        sm[j+2048]=inv[j];
    }
    __syncthreads();
    if (!(d&7)) for (int i=threadIdx.x/32;i<32;i+=4)
        rotate64(sm+i*64,p.rot+t*2048+i*64,threadIdx.x&31);
    rank32<false>(p.layer,rec->gu_cluster,sm,sm+2048,
        p.z+(t*p.layer.clusters+rec->gu_cluster)*32,reinterpret_cast<uint32_t*>(sm+4096),p.scalar);
}

__device__ __forceinline__ void finish_down(Decode p,const Segment& seg,float* sm) {
    float* down=p.down+seg.first*544;
    #pragma unroll 1
    for (int j=threadIdx.x;j<512*seg.count;j+=128) sm[j]=down[j+(j/512)*32];
    __syncthreads();
    prepare_down(p.layer,p.record(seg.first),sm,seg.count,down,
                 reinterpret_cast<uint32_t*>(sm+1024),p.scalar);
}

template<bool Separate>
__global__ void __launch_bounds__(128,8) mih5_v2_gu(Decode p) {
    __shared__ __align__(16) float sm[4160+640];
    __shared__ unsigned old;
    if (!p.ready()) return;
    #pragma unroll 1
    for (unsigned job=blockIdx.x;job<16*p.hdr->count;job+=gridDim.x) {
        // Never copy the full struct here. Other jobs are updating arrivals.
        const auto& seg=p.segments[job/16];
        const auto rec=p.record(seg.first);
        #pragma unroll 1
        for (int i=0;i<2;++i) {
            const int t=p.r.tok[seg.first+(i<seg.count ? i : 0)];
            panel_copy<2048>(p.rot+t*2048,p.z+(t*p.layer.clusters+rec.gu_cluster)*32,
                             sm+i*2080,i<seg.count);
        }
        __syncthreads();
        gate_pairs<32>(p.layer,rec,(job%16)*32,seg.count,sm,reinterpret_cast<uint32_t*>(sm+4160),
                       p.down+seg.first*544,544,p.scalar);
        __syncthreads();
        if constexpr (!Separate) {
            if (!threadIdx.x) {
                cuda::atomic_ref<uint32_t,cuda::thread_scope_device> arrivals(p.segments[job/16].arrivals);
                old=arrivals.fetch_add(1,cuda::memory_order_acq_rel);
            }
            __syncthreads();
            if (old==15) finish_down(p,seg,sm);
            // No job can overwrite old until all threads have observed it.
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) mih5_v2_prepare_down(Decode p) {
    __shared__ __align__(16) float sm[1024+512];
    if (!p.ready() || blockIdx.x>=p.hdr->count) return;
    Segment& seg=p.segments[blockIdx.x];
    finish_down(p,seg,sm);
    if (!threadIdx.x) seg.arrivals=16;
}

__global__ void __launch_bounds__(128,8) mih5_v2_down(Decode p) {
    __shared__ __align__(16) float sm[1088+160];
    if (!p.ready()) return;
    #pragma unroll 1
    for (unsigned job=blockIdx.x;job<64*p.hdr->count;job+=gridDim.x) {
        const auto& seg=p.segments[job/64];
        if (seg.arrivals!=16) {
            if (!threadIdx.x && !(job%64)) { atomicOr(p.r.error,4u); __threadfence_system(); }
            continue;
        }
        down_rows<2>(p.layer,p.record(seg.first),(job%64)*32,seg.count,p.down+seg.first*544,
            sm,reinterpret_cast<uint32_t*>(sm+1088),p.out,p.r.dst,seg.first,p.scalar);
    }
}
} // namespace

int decode(LayerView layer,Routes r,int tokens,const float* x,void* scratch,size_t bytes,
           float* out,void* stream,int workers) {
    if (!layer.base || (layer.clusters!=8 && layer.clusters!=16) || !r.ptr || !r.start ||
        !r.count || !r.ids || !r.dst || !r.tok || !r.pool || !r.error || !r.step ||
        !r.bytes || r.layer>=40 || tokens<1 || tokens>32 || workers<1 || workers>4096 ||
        bytes<decode_bytes(tokens,layer.clusters) || !disjoint(scratch,bytes,x,size_t(tokens)*8192) ||
        !disjoint(scratch,bytes,out,size_t(tokens)*8*8192) ||
        !disjoint(x,size_t(tokens)*8192,out,size_t(tokens)*8*8192)) return -1;
    const int hits=8*tokens;
    auto* hdr=reinterpret_cast<Header*>((uintptr_t(scratch)+15)&~uintptr_t(15));
    auto* desc=reinterpret_cast<Segment*>(hdr+1);
    float* rot=reinterpret_cast<float*>(desc+hits);
    float* z=rot+2048*tokens;
    auto cs=static_cast<cudaStream_t>(stream);
    Decode d{layer,r,hdr,desc,x,rot,z,z+32*tokens*layer.clusters,out,hits,options().scalar};
    const int bg=16*hits<workers ? 16*hits : workers;
    const int cg=64*hits<4*workers ? 64*hits : 4*workers;
    mih5_v2_prepare<<<hits+1,128,0,cs>>>(d);
    if (cudaPeekAtLastError()!=cudaSuccess) return -2;
    if (options().four) {
        mih5_v2_gu<true><<<bg,128,0,cs>>>(d);
        if (cudaPeekAtLastError()!=cudaSuccess) return -3;
        mih5_v2_prepare_down<<<hits,128,0,cs>>>(d);
    } else {
        mih5_v2_gu<false><<<bg,128,0,cs>>>(d);
    }
    if (cudaPeekAtLastError()!=cudaSuccess) return -4;
    mih5_v2_down<<<cg,128,0,cs>>>(d);
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -5;
}

int prefill_grouped(LayerView layer,const Stripe& host,const Stripe* device,const float* x,
                    float* down,size_t bytes,float* out,void* stream) {
    if (!layer.base || (layer.clusters!=8 && layer.clusters!=16) || !device || !x || !out ||
        !down || (uintptr_t(down)&15) || host.hits<8 || host.hits>hits_max ||
        host.pairs<=0 || host.pairs>host.hits || host.octets<0 || host.octets>host.pairs ||
        bytes<down_bytes*host.hits) return -1;
    const bool scalar=options().scalar;
    auto cs=static_cast<cudaStream_t>(stream);
    mih5_v2_prefill_gu<<<host.pairs,256,0,cs>>>(layer,device,x,down,scalar);
    if (cudaPeekAtLastError()!=cudaSuccess) return -2;
    if (host.octets)
        mih5_v2_prefill_down<8><<<dim3(64,host.octets),128,0,cs>>>(layer,device,down,out,scalar);
    else
        mih5_v2_prefill_down<2><<<dim3(64,host.pairs),128,0,cs>>>(layer,device,down,out,scalar);
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -3;
}
} // namespace haro::kernels::mih5::v2

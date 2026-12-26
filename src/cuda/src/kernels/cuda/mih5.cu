// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "haro/artifact/mih5.hpp"
#include "haro/kernels/mih5.hpp"
#include "haro/kernels/compact_groups.hpp"

namespace haro::kernels::mih5 {
namespace {
namespace fmt = ::haro::mih5;
constexpr unsigned full=0xffffffffu, warps=4, threads=warps*32;
static_assert(fmt::hidden==2048 && fmt::inter==512 && fmt::rank==32 &&
              fmt::group==128 && fmt::block==64 && scratch_bytes(1)==12416);

struct Plan {
    LayerView layer;
    const unsigned long long* ptr;
    const int32_t *start,*count,*dst,*tok;
    const float* x;
    float *rot,*z,*gu,*out;
    int capacity,tokens,expert;
    int32_t* owner=nullptr;

    // A verify grid has a static upper bound on groups. Prefill knows the
    // whole group at launch and stripes independent row tiles over grid.y.
    __device__ bool range(int g,int tile,int& begin,int& end,fmt::Expert& rec) const {
        if (count) {
            if (g>=*count) return false;
            begin=start[g];
            end=start[g+1];
            if (begin<0 || end<=begin || end>capacity) return false;
            rec=*reinterpret_cast<const fmt::Expert*>(ptr[g]);
        } else {
            begin=g*tile;
            end=(begin+tile<capacity) ? begin+tile : capacity;
            rec=reinterpret_cast<const fmt::Expert*>(layer.base)[expert];
        }
        return true;
    }
};

__device__ inline float fp(uint16_t h) { return __half2float(__ushort_as_half(h)); }

__device__ inline float sum32(float x) {
    #pragma unroll
    for (int j=16;j;j>>=1) x+=__shfl_down_sync(full,x,j);
    return x;
}

// One lane holds entries l and l+32 of a contiguous 64-vector.
__device__ inline void rotate64(const float* x,float* h,unsigned lane) {
    float a=x[lane], b=x[lane+32];
    #pragma unroll
    for (unsigned j=1;j<32;j<<=1) {
        const float u=__shfl_xor_sync(full,a,j), v=__shfl_xor_sync(full,b,j);
        a=(lane&j) ? u-a : a+u;
        b=(lane&j) ? v-b : b+v;
    }
    h[lane]=(a+b)*.125f;
    h[lane+32]=(a-b)*.125f;
}

// One block owns the whole plan (T<=32, K<=16). Mark a deterministic
// representative for every (input row, GU cluster), including partial groups.
// The table is rewritten on every graph execution. Down inputs are per expert.
__global__ void mih5_wide_map(Plan p) {
    __shared__ int first[32*16];
    const int g=int(threadIdx.x);
    for (int j=g;j<32*16;j+=256) first[j]=p.capacity;
    __syncthreads();
    int lo=0,hi=0;
    unsigned c=0;
    if (g<*p.count && g<p.capacity) {
        lo=p.start[g]; hi=p.start[g+1];
        if (lo<0 || hi>p.capacity || hi<=lo) hi=lo;
        else c=reinterpret_cast<const fmt::Expert*>(p.ptr[g])->gu_cluster;
        for (int j=lo;j<hi;++j) {
            const unsigned t=unsigned(p.tok[j]);
            if (t<unsigned(p.tokens)) atomicMin(first+t*16+c,j);
        }
    }
    __syncthreads();
    for (int j=lo;j<hi;++j) {
        const unsigned t=unsigned(p.tok[j]);
        p.owner[j]=(t<unsigned(p.tokens)) ? first[t*16+c] : j;
    }
}

// V acts on D^-1 x. The residual was encoded in the original input
// coordinates, so its normalized transform must see the unscaled x.
template<bool Down, bool Wide=false>
__device__ __forceinline__ void mih5_prepare_group(Plan p,int g) {
    int lo,hi;
    fmt::Expert rec;
    if (!p.range(g,1,lo,hi,rec)) return;
    constexpr unsigned n=fmt::cols(Down);
    const unsigned lane=threadIdx.x%32, r=blockIdx.x*warps+threadIdx.x/32;
    const auto* v=reinterpret_cast<const uint16_t*>(p.layer.base+
        fmt::basis(p.layer.clusters,Down,Down ? rec.down_cluster : rec.gu_cluster))+r*n;
    const auto* inv=reinterpret_cast<const float*>(p.layer.base+fmt::inv_offset);
    for (int h=lo;h<hi;++h) {
        const int t=Down ? h : p.tok[h];
        if (!Down && unsigned(t)>=unsigned(p.tokens)) continue;
        const float* x=Down ? p.gu+size_t(h)*1024 : p.x+size_t(t)*n;
        if (r<n/64) rotate64(x+r*64,p.rot+size_t(h)*n+r*64,lane);
        if constexpr (Wide) {
            if (p.owner[h]!=h) continue;
        }
        float z=0;
        #pragma unroll 4
        for (unsigned j=lane;j<n;j+=32)
            z+=fp(v[j])*(Down ? x[j] : x[j]*inv[j]);
        z=sum32(z);
        if (!lane) p.z[h*32+r]=z;
    }
}

template<bool Down, bool Wide=false>
__global__ void mih5_prepare(Plan p) {
    mih5_prepare_group<Down,Wide>(p,int(blockIdx.y));
}

template<bool Down, bool Wide=false>
__global__ void mih5_compact_prepare(Plan p) {
    const int groups=compact::active(*p.count,p.capacity);
    for (int g=int(blockIdx.y);g<groups;g+=int(gridDim.y)) {
        if (compact::span(p.start[g],p.start[g+1],p.capacity,p.tokens))
            mih5_prepare_group<Down,Wide>(p,g);
    }
}

// The third operand is the selector (truth-table index 4a+2b+c).
// A warp loads one packed half pair per lane. The shuffle selects the
// codebook entry once, outside the hit loop, without a per-thread LUT.
__device__ inline uint32_t select_pair(const uint32_t* words,unsigned bits,
                                       unsigned lane,uint32_t entry) {
    unsigned code=0;
    #pragma unroll
    for (unsigned bit=0;bit<5;++bit) {
        if (bit<bits) {
            const uint32_t mask=0u-((words[bit]>>lane)&1u);
            const uint32_t set=code|(1u<<bit);
            asm volatile("lop3.b32 %0, %1, %2, %3, 0xe4;"
                         : "=r"(code) : "r"(set),"r"(code),"r"(mask));
        }
    }
    return __shfl_sync(full,entry,code);
}

// One warp per output row. A tier-dependent pair is consumed by up to
// 16 actual hits. The tail never indexes an inactive row.
template<bool Down,int Tile,bool Reuse=false>
__device__ __forceinline__ void mih5_project_group(Plan p,int g) {
    int lo,hi;
    fmt::Expert rec;
    if (!p.range(g,Tile,lo,hi,rec)) return;
    constexpr unsigned n=fmt::cols(Down), m=fmt::rows(Down);
    const unsigned lane=threadIdx.x%32, row=blockIdx.x*warps+threadIdx.x/32;
    const unsigned b=rec.tier+2;
    const auto* f=p.layer.base+rec.rel_offset+fmt::family_offset(Down,b);
    const auto* book=reinterpret_cast<const uint32_t*>(p.layer.base+fmt::book_offset(Down,b));
    const uint32_t entry=book[lane&((1u<<b)-1)];
    const auto* words=reinterpret_cast<const uint32_t*>(f+fmt::planes(Down))+row*(n/64)*b;
    const auto* scales=reinterpret_cast<const uint16_t*>(f+fmt::res_scale(Down))+row*(n/128);
    const float cs=fmaxf(1.e-8f,fp(reinterpret_cast<const uint16_t*>(f+fmt::coeff_scale(Down))[row]));
    const float c=cs*reinterpret_cast<const int8_t*>(f)[row*32+lane];
    for (int start=lo;start<hi;start+=Tile) {
        float acc[Tile];
        #pragma unroll
        for (int i=0;i<Tile;++i) {
            int j=start+i;
            if constexpr (!Down && Reuse) {
                if (j<hi) j=p.owner[j];
            }
            acc[i]=start+i<hi ? c*p.z[j*32+lane] : 0.f;
        }
        #pragma unroll 1
        for (unsigned t=0;t<n/64;++t) {
            const uint32_t pair=select_pair(words+t*b,b,lane,entry);
            const float scale=fmaxf(1.e-8f,fp(scales[t/2]));
            const float a=fp(uint16_t(pair))*scale, b1=fp(uint16_t(pair>>16))*scale;
            #pragma unroll
            for (int i=0;i<Tile;++i) {
                if (start+i<hi) {
                    const float* h=p.rot+size_t(start+i)*n+t*64+2*lane;
                    acc[i]+=a*h[0]+b1*h[1];
                }
            }
        }
        #pragma unroll
        for (int i=0;i<Tile;++i) {
            if (start+i<hi) {
                const float val=sum32(acc[i]);
                if (!lane) {
                    const int dst=Down && p.dst ? p.dst[start+i] : start+i;
                    if (unsigned(dst)<unsigned(p.capacity))
                        (Down ? p.out : p.gu)[size_t(dst)*m+row]=val;
                }
            }
        }
    }
}

template<bool Down,int Tile,bool Reuse=false>
__global__ void mih5_project(Plan p) {
    mih5_project_group<Down,Tile,Reuse>(p,int(blockIdx.y));
}

// Bound only the wide scalar kernels that exceed 64 registers. A one-block
// minimum on the other widths increases register allocation there.
template<>
__global__ void __launch_bounds__(128,8) mih5_project<true,16,false>(Plan p) {
    mih5_project_group<true,16,false>(p,int(blockIdx.y));
}

template<bool Down,int Tile,bool Reuse>
__device__ __forceinline__ void compact_project_body(Plan p) {
    // On Tile16 down, reload the immutable count at the grid-stride check.
    // Carrying it across the projection costs a spill at eight resident blocks.
    for (int g=int(blockIdx.y);;g+=int(gridDim.y)) {
        const int active=Down && Tile==16 ? *static_cast<const volatile int32_t*>(p.count) : *p.count;
        if (g>=compact::active(active,p.capacity)) break;
        if (compact::span(p.start[g],p.start[g+1],p.capacity,p.tokens))
            mih5_project_group<Down,Tile,Reuse>(p,g);
    }
}

template<bool Down,int Tile,bool Reuse=false>
__global__ void mih5_compact_project(Plan p) {
    compact_project_body<Down,Tile,Reuse>(p);
}

// CUDA 12.9 otherwise uses 80/72 registers for these two sm_120 entries.
template<>
__global__ void __launch_bounds__(128,8) mih5_compact_project<false,16,false>(Plan p) {
    compact_project_body<false,16,false>(p);
}

template<>
__global__ void __launch_bounds__(128,8) mih5_compact_project<false,16,true>(Plan p) {
    compact_project_body<false,16,true>(p);
}

template<>
__global__ void __launch_bounds__(128,8) mih5_compact_project<true,16,false>(Plan p) {
    compact_project_body<true,16,false>(p);
}

__device__ __forceinline__ void mih5_gate_group(Plan p,int g) {
    int lo,hi;
    fmt::Expert rec;
    if (!p.range(g,1,lo,hi,rec)) return;
    const unsigned j=blockIdx.x*threads+threadIdx.x;
    for (int h=lo;h<hi;++h) {
        float* gu=p.gu+size_t(h)*1024;
        gu[j]=fmt::swiglu(gu[j],gu[j+512]);
    }
}

__global__ void mih5_gate(Plan p) {
    mih5_gate_group(p,int(blockIdx.y));
}

__global__ void mih5_compact_gate(Plan p) {
    const int groups=compact::active(*p.count,p.capacity);
    for (int g=int(blockIdx.y);g<groups;g+=int(gridDim.y)) {
        if (compact::span(p.start[g],p.start[g+1],p.capacity,p.tokens))
            mih5_gate_group(p,g);
    }
}

template<int Tile,bool Reuse=false,bool Compact=false>
int run(Plan p,cudaStream_t stream) {
    const unsigned hits=unsigned(p.capacity);
    const unsigned tiles=p.count ? hits : (hits+Tile-1)/Tile;
    const dim3 prep(32/warps,Compact ? compact::workers(32/warps,hits) : hits);
    const dim3 gu(1024/warps,Compact ? compact::workers(1024/warps,hits) : tiles);
    const dim3 gate(512/threads,Compact ? compact::workers(512/threads,hits) : hits);
    const dim3 down(2048/warps,Compact ? compact::workers(2048/warps,hits) : tiles);
    if constexpr (Reuse) {
        p.owner=reinterpret_cast<int32_t*>(p.gu+size_t(hits)*1024);
        mih5_wide_map<<<1,256,0,stream>>>(p);
        if (const auto rc=cudaGetLastError(); rc!=cudaSuccess) return int(rc);
    }
    if constexpr (Compact) mih5_compact_prepare<false,Reuse><<<prep,threads,0,stream>>>(p);
    else mih5_prepare<false,Reuse><<<prep,threads,0,stream>>>(p);
    if (const auto rc=cudaGetLastError(); rc!=cudaSuccess) return int(rc);
    if constexpr (Compact) mih5_compact_project<false,Tile,Reuse><<<gu,threads,0,stream>>>(p);
    else mih5_project<false,Tile,Reuse><<<gu,threads,0,stream>>>(p);
    if (const auto rc=cudaGetLastError(); rc!=cudaSuccess) return int(rc);
    if constexpr (Compact) mih5_compact_gate<<<gate,threads,0,stream>>>(p);
    else mih5_gate<<<gate,threads,0,stream>>>(p);
    if (const auto rc=cudaGetLastError(); rc!=cudaSuccess) return int(rc);
    if constexpr (Compact) mih5_compact_prepare<true><<<prep,threads,0,stream>>>(p);
    else mih5_prepare<true><<<prep,threads,0,stream>>>(p);
    if (const auto rc=cudaGetLastError(); rc!=cudaSuccess) return int(rc);
    if constexpr (Compact) mih5_compact_project<true,Tile><<<down,threads,0,stream>>>(p);
    else mih5_project<true,Tile><<<down,threads,0,stream>>>(p);
    return int(cudaGetLastError());
}

template<bool Compact=false>
int dispatch(Plan p,void* scratch,void* stream,bool owner=false,int tile=8) {
    if (!p.layer.base || (p.layer.clusters!=8 && p.layer.clusters!=16) ||
        !p.tok || !p.x || !p.out || !scratch || (uintptr_t(scratch)&3u)) return -1;
    p.rot=static_cast<float*>(scratch);
    p.z=p.rot+p.capacity*2048;
    p.gu=p.z+p.capacity*32;
    const int max_hits=p.count ? p.tokens : p.capacity;
    auto cs=static_cast<cudaStream_t>(stream);
    if (tile!=8 && tile!=16) return -1;
    if (p.count && wide_tile(max_hits,tile,Compact)) {
        if (owner) return tile==16 ? run<16,true,Compact>(p,cs) : run<8,true,Compact>(p,cs);
        if (tile==16) return run<16,false,Compact>(p,cs);
    }
    if (max_hits==1) return run<1,false,Compact>(p,cs);
    if (max_hits<=4) return run<4,false,Compact>(p,cs);
    return run<8,false,Compact>(p,cs);
}
} // namespace

int grouped(LayerView layer,const unsigned long long* ptr,const int32_t* start,
            const int32_t* count,const int32_t* dst,const int32_t* tok,
            int64_t cap,int64_t tokens,const float* x,void* scratch,float* out,void* stream,bool owner,int tile,bool bounded) {
    if (!ptr || !start || !count || !dst || tokens<1 || tokens>cap || cap>65535) return -1;
    Plan p{layer,ptr,start,count,dst,tok,x,nullptr,nullptr,nullptr,out,int(cap),int(tokens),-1};
    if (bounded) {
        if (tokens>32 || cap>compact::max_groups) return -1;
        return dispatch<true>(p,scratch,stream,owner,tile);
    }
    return dispatch(p,scratch,stream,owner,tile);
}

int prefill(LayerView layer,int expert,int64_t hits,const int32_t* tok,
            int64_t tokens,const float* x,void* scratch,size_t bytes,float* out,void* stream) {
    if (unsigned(expert)>=fmt::experts || hits<1 || hits>INT32_MAX ||
        tokens<1 || tokens>INT32_MAX || !tok || !out || bytes<scratch_bytes(1)) return -1;
    const size_t fit=bytes/scratch_bytes(1);
    const int limit=fit<256 ? int(fit) : 256;
    for (int64_t off=0;off<hits;) {
        const int n=hits-off<limit ? int(hits-off) : limit;
        Plan p{layer,nullptr,nullptr,nullptr,nullptr,tok+off,x,nullptr,nullptr,nullptr,
               out+size_t(off)*2048,n,int(tokens),expert};
        const int rc=dispatch(p,scratch,stream);
        if (rc) return rc;
        off+=n;
    }
    return 0;
}
} // namespace haro::kernels::mih5

#include "mih5_v2.cuh"
#include "mih5_v3.cuh"

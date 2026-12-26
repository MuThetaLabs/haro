// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "haro/kernels/wave2.hpp"
#include "haro/artifact/mih5.hpp"

namespace haro::kernels::w2 {
namespace {
__global__ void histogram(Route p) {
    __shared__ unsigned bins[256];
    int lane=threadIdx.x, d=blockIdx.x*128+lane;
    bins[lane]=bins[lane+128]=0;
    __syncthreads();
    if (d<8*p.t) {
        const int id=p.ids[d];
        bool ok=unsigned(id)<256 && isfinite(p.weights[d]);
        for (int prev=d&~7;prev<d;++prev) if (id==p.ids[prev]) ok=false;
        if (ok) atomicAdd(bins+id,1u);
        else atomicOr(p.ctrl,1u);
    }
    __syncthreads();
    for(int j=lane;j<256;j+=128) p.chunks[256*blockIdx.x+j]=bins[j];
}
__global__ void prefixes(Route p) {
    __shared__ unsigned hits[256],used[256];
    const int e=threadIdx.x;
    unsigned total=0;
    for (int i=0;i<(p.t+15)/16;++i) {
        auto& cell=p.chunks[i*256+e];
        unsigned n=cell; cell=total; total+=n;
    }
    p.count[e]=hits[e]=total;
    used[e]=total!=0;
    __syncthreads();
    for (int gap=1;gap<256;gap*=2) {
        unsigned n=e>=gap?hits[e-gap]:0, b=e>=gap?used[e-gap]:0;
        __syncthreads();
        hits[e]+=n; used[e]+=b;
        __syncthreads();
    }
    const unsigned first=hits[e]-total;
    p.base[e]=first;
    if(total) {
        const int group=used[e]-1;
        p.compact[group]=e; p.start[group]=int(first);
        p.ptr[group]=uintptr_t(p.routes.pool+8*e);
    }
    if(e==255) {
        p.ctrl[16]=used[e]; p.base[256]=hits[e]; p.start[used[e]]=int(hits[e]);
        if (hits[e]!=unsigned(8*p.t)) atomicOr(p.ctrl,2u);
    }
}
__global__ void scatter(Route p) {
    __shared__ unsigned earlier[4][256];
    const int id=threadIdx.x, warp=id/32, lane=id%32, d=blockIdx.x*128+id;
    if (p.ctrl[0] || p.ctrl[3]) return;
    for (int j=id;j<1024;j+=128) earlier[j>>8][j&255]=0;
    __syncthreads();
    const unsigned mask=__ballot_sync(0xffffffff,d<p.t*8);
    int e=0,rank=0;
    if (d<p.t*8) {
        e=p.ids[d];
#if __CUDA_ARCH__ >= 700
        const unsigned same=__match_any_sync(mask,e);
        rank=__popc(same&((1u<<lane)-1));
        if (!rank) earlier[warp][e]=__popc(same);
#else
        for (int i=d-lane;i<d;++i) rank+=(p.ids[i]==e);
        atomicAdd(&earlier[warp][e],1u);
#endif
    }
    __syncthreads();
    if (d<p.t*8) {
        for(int i=0;i<warp;++i) rank+=earlier[i][e];
        const unsigned j=p.base[e]+p.chunks[blockIdx.x*256+e]+rank;
        // Histogram and prefixes already proved j < 8*T. Reject a changed plan.
        if (j>=unsigned(p.t*8)) atomicOr(p.ctrl+17,1u);
        else { p.dst[j]=d; p.tok[j]=d/8; }
    }
}
__global__ void validate(Route p) {
    unsigned* w=p.work;
    const unsigned tid=threadIdx.x,hits=8*p.t,g=p.ctrl[16];
    auto* f=p.routes.flight;
    const unsigned gen=f->nonce*41+p.routes.layer;
    for(unsigned i=tid;i<137;i+=blockDim.x) w[i]=0;
    __syncthreads();
    if(!tid) {
        *p.header={0,gen,1,hits};
        if (p.ctrl[0] || p.ctrl[3] || p.ctrl[17] || !g || g>256 || g>hits ||
            f->next!=gen || !f->nonce || f->nonce>wave2::max_nonce || p.start[0] ||
            p.start[g]!=int(hits) || p.base[256]!=hits) w[136]=1;
    }
    __syncthreads();
    // Do not allow a later atomicOr to change which threads reach a barrier.
    const bool bad=__syncthreads_or(w[136]!=0);
    if (!bad) for (unsigned a=tid;a<g;a+=128) {
        const unsigned e=p.compact[a],lo=p.start[a],hi=p.start[a+1];
        bool ok=e<256 && lo<hi && hi<=hits && hi-lo<=unsigned(p.t) &&
            (!a || unsigned(p.compact[a-1])<e) && lo==p.base[e] && hi==p.base[e+1];
        if(ok) {
            const auto* rec=::haro::mih5::directory_entry(p.layer.base,int(e),p.layer.clusters,p.routes.bytes);
            const auto* pool=reinterpret_cast<const ::haro::mih5::Expert*>(p.routes.pool+8*e);
            unsigned bit=1u<<(e&31);
            ok=rec && uintptr_t(pool)==p.ptr[a] && !pool->reserved && rec->tier==pool->tier &&
                rec->gu_cluster==pool->gu_cluster && rec->down_cluster==pool->down_cluster &&
                rec->rel_offset==pool->rel_offset && !(atomicOr(w+128+e/32,bit)&bit);
        }
        for (unsigned j=lo;ok && j<hi;++j) {
            const unsigned d=p.dst[j],bit=1u<<(d&31);
            ok=d<hits && (j==lo || unsigned(p.dst[j-1])<d) && unsigned(p.tok[j])==d/8 &&
                unsigned(p.ids[d])==e && !(atomicOr(w+d/32,bit)&bit);
        }
        if (!ok) atomicOr(w+136,1u);
        w[137+a]=ok?(hi-lo+15)/16:0;
    }
    __syncthreads();
    if (!tid) {
        unsigned seen=0,groups=0,n8=0,n16=0;
        for (int j=0;j<128;++j) seen+=__popc(w[j]);
        for (int j=128;j<136;++j) groups+=__popc(w[j]);
        if (!w[136] && seen==hits && groups==g) {
            for(unsigned a=0;a<g;++a) {
                unsigned n=w[137+a]; w[137+a]=n8+n16;
                if ((p.start[a+1]-p.start[a]-1)%16<8) {++n8;--n;}
                n16+=n;
            }
        }
        if (!n8 && !n16) atomicOr(p.ctrl,4u);
        else {
            *p.header={n8+n16,gen,0,hits};
            f->tc8+=n8; f->tc16+=n16; f->segments+=n8+n16;
            f->padded+=8*n8+16*n16-hits; f->hits+=hits;
            f->mask|=(n8?1u:0u)|(n16?2u:0u); f->next=gen+1;
        }
    }
    __syncthreads();
    if (!p.header->status) for (unsigned a=tid;a<g;a+=128) {
        int j=int(w[137+a]);
        for(int lo=p.start[a];lo<p.start[a+1];lo+=16)
            p.segments[j++]={p.compact[a],lo,min(16,p.start[a+1]-lo),0};
    }
}
__global__ void finite_guard(const float* input,int n,unsigned* ctrl) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
        if(!isfinite(input[i])) atomicOr(ctrl+3,8u);
}
__global__ void journal(Tree tree,const float* prior,const float* rows,float* out,int row,bool inclusive) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    int at=inclusive?row:tree.node[row].parent;
    int j=8;
    while (at!=wave2::root_id && j>=0) {
        out[col*9+j--]=rows[at*8192+col];
        at=tree.node[at].parent;
    }
    for(int i=0;i<=j;++i) out[col*9+i]=prior[col*9+8-j+i];
}
__global__ void packed_kv(uint16_t* out,const float* k,const float* v,unsigned* ctrl) {
    const int t=blockIdx.x,j=threadIdx.x;
    for(int i=j;i<1024;i+=256) {
        float f=i<512?k[t*512+i]:v[t*512+i-512];
        uint16_t h=__half_as_ushort(__float2half_rn(f));
        if ((h&0x7c00u)==0x7c00u) atomicOr(ctrl+3,8u);
        out[t*1024+i]=h;
    }
}
// Gather a contiguous slice of the chronological chain ending at leaf.
// Prefix positions are supplied by the leased cache, never by scratch indices.
__global__ void path_kv(Tree t,int leaf,int first,const uint16_t* kv,const float* idx,
                        float* key,float* value,float* raw) {
    const int j=blockIdx.x,d=first+j;
    __shared__ int source;
    if (!threadIdx.x) {
        int k=leaf;
        while(t.node[k].depth>d) k=t.node[k].parent;
        source=t.binding[k].root==t.binding[leaf].root &&
            t.node[k].tin<=t.node[leaf].tin && t.node[leaf].tin<t.node[k].tout ? k:-1;
    }
    __syncthreads();
    if(source<0) return;
    for(int col=threadIdx.x;col<512;col+=128) {
        key[j*512+col]=__half2float(__ushort_as_half(kv[source*1024+col]));
        value[j*512+col]=__half2float(__ushort_as_half(kv[source*1024+512+col]));
    }
    raw[128*j+threadIdx.x]=idx[128*source+threadIdx.x];
}
}
void plan_w2(Route p,void* stream) {
    auto cs=static_cast<cudaStream_t>(stream);
    const int n=(p.t+15)/16;
    histogram<<<n,128,0,cs>>>(p);
    prefixes<<<1,256,0,cs>>>(p);
    scatter<<<n,128,0,cs>>>(p);
    validate<<<1,128,0,cs>>>(p);
}
void check_finite_w2(const float* x,int n,uint32_t* err,void* stream) {
    finite_guard<<<min(1024,(n+255)/256),256,0,static_cast<cudaStream_t>(stream)>>>(x,n,err);
}
void journal_w2(Tree t,const float* prior,const float* rows,float* out,int row,bool incl,void* stream) {
    journal<<<32,256,0,static_cast<cudaStream_t>(stream)>>>(t,prior,rows,out,row,incl);
}
void packed_kv_w2(uint16_t* out,const float* k,const float* v,int n,uint32_t* err,void* stream) {
    packed_kv<<<n,256,0,static_cast<cudaStream_t>(stream)>>>(out,k,v,err);
}
void path_kv_w2(Tree t,int leaf,int first,int count,const uint16_t* kv,const float* idx,
                float* k,float* v,float* raw,void* stream) {
    path_kv<<<count,128,0,static_cast<cudaStream_t>(stream)>>>(t,leaf,first,kv,idx,k,v,raw);
}

// The physical table maps an unpublished, contiguous Q4 append area.
// Never narrow a Q4 source through FP16 before the target quantizer.
__global__ void identity(int* table,int n) {
    int i=blockIdx.x*256+threadIdx.x; if (i<n) table[i]=i;
}
__global__ void append_private(Tree t,int last,int first,int pos,const uint32_t* src,
                               uint32_t* k,uint32_t* v,const float* idx,float* raw) {
    const int j=blockIdx.x, d=first+j;
    __shared__ int owner;
    if (!threadIdx.x) {
        int n=last;
        while(t.node[n].depth>d) n=t.node[n].parent;
        owner=t.binding[n].root==t.binding[last].root && t.node[n].tin<=t.node[last].tin &&
              t.node[last].tin<t.node[n].tout ? n:-1;
    }
    __syncthreads();
    if(owner<0) return;
    int i=threadIdx.x;
    if(i<128) raw[j*128+i]=idx[owner*128+i];
    if(i<144) {
        int p=pos+d;
        (i<72?k:v)[((p/4*2+(i%72)/36)*4+p%4)*36+i%36]=
            src[((i<72?0:t.cap)+owner)*72+i%72];
    }
}
__global__ void exchange_words(const Patch* swaps,int n) {
    for (int i=blockIdx.x;i<n;i+=gridDim.x) {
        const Patch a=swaps[i];
        for (unsigned j=threadIdx.x;j<a.words;j+=blockDim.x) {
            unsigned old=a.live[j]; a.live[j]=a.shadow[j]; a.shadow[j]=old;
        }
    }
}
__global__ void selected_taps(Tree t,int n,int nt,const float* x,const float* y,float* dst) {
    int j=blockIdx.x, layer=blockIdx.y;
    const int row=t.node[j].path;
    const float* src=(layer<2 ? x+2048*layer*t.cap : y+2048*(layer-2)*t.cap)+2048*row;
    for(int col=threadIdx.x;col<2048;col+=256) dst[(j*nt+layer)*2048+col]=src[col];
}
void linear_w2(int* table,int n,void* stream) {
    identity<<<(n+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(table,n);
}
void append_q4_w2(Tree t,int last,int first,int n,int pos,const uint16_t* src,
                  uint8_t* k,uint8_t* v,const float* idx,float* raw,void* stream) {
    append_private<<<n,160,0,static_cast<cudaStream_t>(stream)>>>(t,last,first,pos,
        reinterpret_cast<const uint32_t*>(src),reinterpret_cast<uint32_t*>(k),
        reinterpret_cast<uint32_t*>(v),idx,raw);
}
// One block appends both Q4 planes for one token. A resident page has
// four consecutive positions per head. Each packed head is 36 words.
__global__ void single_q4(Tree tree,const uint32_t* src) {
    const int t=blockIdx.x,j=threadIdx.x;
    if(j>=144) return;
    const int p=tree.binding[t].pos;
    const int b=j%72;
    const uint64_t off=tree.ordinal*tree.kv_stride;
    auto* plane=j<72 ? tree.single[t].keys : tree.single[t].values;
    const auto dest=((uint64_t(p/4)*2+b/36)*4+p%4)*36+b%36;
    reinterpret_cast<uint32_t*>(plane+off)[dest]=src[((j<72?0:tree.cap)+t)*72+b];
}
void store_q4_w2(Tree tree,const uint8_t* src,void* stream) {
    single_q4<<<tree.t,160,0,static_cast<cudaStream_t>(stream)>>>(tree,reinterpret_cast<const uint32_t*>(src));
}
void exchange_w2(const Patch* list,int n,void* stream) {
    exchange_words<<<min(n,8192),256,0,static_cast<cudaStream_t>(stream)>>>(list,n);
}
void taps_w2(Tree t,int n,int nt,const float* x,const float* y,float* out,void* stream) {
    selected_taps<<<dim3(n,nt),256,0,static_cast<cudaStream_t>(stream)>>>(t,n,nt,x,y,out);
}
} // namespace haro::kernels::w2

// SPDX-License-Identifier: Apache-2.0
// Included after the native state codecs and GDN output normalization.
#include "haro/kernels/wave2.hpp"
namespace haro::kernels::w2 {
namespace {
__global__ void forest_conv(Tree tree,Entries entry,const float* raw,const float* w,float* out) {
    __shared__ float part[4];
    const int t=blockIdx.y, c=blockIdx.x*128+threadIdx.x;
    if(tree.single) {
        float* hist=tree.single[t].state+(tree.ordinal+1)*tree.layer_words-24576;
        gdn_conv_l2_body(blockIdx.x,0,hist,raw+8192*t,w,out+8192*t,8192,32,1.e-6f,0,true);
        return;
    }
    const auto* history=entry.history[tree.binding[t].root];
    int src=tree.node[t].parent;
    float win[3];
#pragma unroll
    for (int j=2;j>=0;--j) {
        win[j]=src>=65535 ? history[c*3+2-(src-65535)] : raw[src*8192+c];
        src=src>=65535 ? src+1 : int(tree.node[src].parent);
    }
    const float sum=win[0]*w[c*4]+win[1]*w[c*4+1]+win[2]*w[c*4+2]+raw[t*8192+c]*w[c*4+3];
    float y=sum/(1.f+__expf(-sum));
    if (blockIdx.x<32) {
        float sq=y*y;
        for(int o=16;o;o>>=1) sq+=__shfl_xor_sync(0xffffffffu,sq,o);
        if (!(threadIdx.x&31)) part[threadIdx.x>>5]=sq;
        __syncthreads();
        y*=rsqrtf((part[0]+part[1]+part[2]+part[3])+1.e-6f);
    }
    out[t*8192+c]=y;
}

// Frames are private to their column stripe. Only the owning thread ever
// reads its saved scalar. Roots reload their own immutable boundary.
template<int Format>
__global__ void __launch_bounds__(128,8) forest_dfs(Tree tree,Entries entry,const float* h,
    const float* gate,const float* beta,float* y,float* log,float* stack,uint32_t* ctrl) {
    __shared__ float key[128],query[128],red[4][32];
    int head=blockIdx.x,lc=threadIdx.x,rg=threadIdx.y,tid=rg*32+lc;
    int col=blockIdx.y*32+lc,row=rg*32,base=row*4096+head*128+col;
    float a[32];
    #pragma unroll 1
    for(int j=0;j<tree.n_events;++j) {
        const unsigned event=tree.events[j];
        const int t=event&65535,frame=(event>>16)&255,op=event>>24;
        if(op) {
            float* b=stack+frame*524288+base;
            if (op==wave2::save) {
                #pragma unroll
                for(int r=0;r<32;++r) b[4096*r]=a[r];
            } else {
                #pragma unroll
                for(int r=0;r<32;++r) a[r]=b[4096*r];
            }
            continue;
        }
        if(tree.node[t].parent==wave2::root_id) {
            auto* st=entry.state[tree.binding[t].root];
            const float sc=Format==2 ? gdn_q8_load_scale(st,32,head,col):0.f;
            #pragma unroll
            for (int r=0;r<32;++r) a[r]=gdn_state_load<Format,true>(st,base+r*4096,sc);
        }
        const auto* in=h+t*8192;
        __syncthreads();
        key[tid]=in[2048+(head%16)*128+tid]; query[tid]=in[(head%16)*128+tid];
        const float decay=__expf(gate[t*32+head]);
        __syncthreads();
        float z=0.f;
        #pragma unroll
        for(int r=0;r<32;++r) z=fmaf(a[r],key[row+r],z);
        red[rg][lc]=z;
        __syncthreads();
        const float ksum=red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc];
        const float u=(in[4096+head*128+col]-decay*ksum)*beta[t*32+head];
        float o=0.f;
        #pragma unroll
        for(int r=0;r<32;++r) {
            a[r]=fmaf(decay,a[r],key[row+r]*u);
            o=fmaf(a[r],query[row+r],o);
        }
        __syncthreads();
        red[rg][lc]=o;
        if(!blockIdx.y) {
            log[t*4096+head*128+tid]=key[tid];
            if(!tid) log[tree.cap*8192+t*32+head]=decay;
        }
        __syncthreads();
        if(!rg) {
            int j0=t*4096+head*128+col;
            float val=(red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc])*rsqrtf(128.f);
            log[tree.cap*4096+j0]=u; y[j0]=val;
            if(!isfinite(u)||!isfinite(val)) atomicOr(ctrl+3,8u);
        }
    }
}
// Each CTA owns a disjoint column strip of exactly one persistent slot.
// No replay or shadow. Each group owns one column across all four warps.
__global__ void __launch_bounds__(128,8) single_gdn(Tree tree,const float* h,const float* gate,
    const float* beta,float* y,uint32_t* ctrl) {
    __shared__ float key[128],query[128],red[4][32],state[32][128];
    const int t=blockIdx.z,head=blockIdx.x,lc=threadIdx.x,rg=threadIdx.y,tid=rg*32+lc;
    const int col=blockIdx.y*32+lc,row=rg*32,base=row*4096+head*128+col;
    float* st=tree.single[t].state+tree.ordinal*tree.layer_words;
    const float* in=h+t*8192;
    key[tid]=in[2048+(head%16)*128+tid];
    query[tid]=in[(head%16)*128+tid];
    const float sc=gdn_q8_load_scale(st,32,head,col);
    const float decay=__expf(gate[t*32+head]);
    __syncthreads();
    float z=0.f;
    #pragma unroll 4
    for(int r=0;r<32;++r) {
        const float a=gdn_state_load<2,false>(st,base+r*4096,sc);
        state[r][tid]=a;
        z=fmaf(a,key[row+r],z);
    }
    red[rg][lc]=z;
    __syncthreads();
    const float ksum=red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc];
    const float u=(in[4096+head*128+col]-decay*ksum)*beta[t*32+head];
    float o=0.f;
    bool bad=false;
    #pragma unroll 4
    for(int r=0;r<32;++r) {
        const float v=fmaf(decay,state[r][tid],key[row+r]*u);
        state[r][tid]=v;
        o=fmaf(v,query[row+r],o);
        bad |= !isfinite(v) || fabsf(v)>65504.f*127.f;
    }
    if (bad) atomicOr(ctrl+3,8u);
    __syncthreads();
    red[rg][lc]=o;
    __syncthreads();
    if(!rg) {
        const int j=t*4096+head*128+col;
        float val=(red[0][lc]+red[1][lc]+red[2][lc]+red[3][lc])*rsqrtf(128.f);
        y[j]=val;
        if(!isfinite(u)||!isfinite(val)) atomicOr(ctrl+3,8u);
    }
    float col_state[32];
    #pragma unroll
    for(int r=0;r<32;++r) col_state[r]=state[r][tid];
    gdn_state_store_q8_col<32>(st,32,head,col,rg,lc,base,4096,red,col_state);
}
// Rebuild the chosen state directly into an unpublished, codec-matched bank.
template<int Format>
__global__ void __launch_bounds__(128,8) forest_replay(Tree tree,const float* log,const float* st,
    float* dst,int first,int n,uint32_t* ctrl) {
    __shared__ float red[4][32];
    const int head=blockIdx.x,rg=threadIdx.y,lc=threadIdx.x,col=blockIdx.y*32+lc;
    const int base=rg*32*4096+head*128+col;
    const float sc=Format==2?gdn_q8_load_scale(st,32,head,col):0.f;
    float a[32];
    #pragma unroll
    for(int r=0;r<32;++r) a[r]=gdn_state_load<Format,true>(st,base+r*4096,sc);
    #pragma unroll 1
    for(int j=0;j<n;++j) {
        const int t=tree.node[first+j].path;
        const float u=log[(tree.cap+t)*4096+head*128+col],d=log[tree.cap*8192+32*t+head];
        #pragma unroll
        for(int r=0;r<32;++r) a[r]=fmaf(d,a[r],log[t*4096+head*128+rg*32+r]*u);
    }
    bool bad=false;
    #pragma unroll
    for(int r=0;r<32;++r) bad|=!isfinite(a[r]) || (Format==2 && fabsf(a[r])>65504.f*127.f);
    if (bad) atomicOr(ctrl+3,8u);
    if constexpr(Format==2) gdn_state_store_q8_col<32>(dst,32,head,col,rg,lc,base,4096,red,a);
    else {
        #pragma unroll
        for (int r=0;r<32;++r) gdn_state_store<Format>(dst,base+r*4096,a[r]);
    }
}
__global__ void forest_conv_end(Tree tree,const float* raw,const float* history,float* dst,int first,int n) {
    int c=blockIdx.x*256+threadIdx.x;
    for(int j=0;j<3;++j) {
        int t=n+j-3;
        dst[c*3+j]=t<0 ? history[c*3+t+3] : raw[tree.node[first+t].path*8192+c];
    }
}
}
void dfs_w2(Tree t,Entries e,const float* raw,const float* w,float* h,const float* g,const float* b,
            const float* z,const float* norm,float* y,float* log,float* stack,uint32_t* ctrl,void* stream) {
    auto cs=static_cast<cudaStream_t>(stream);
    forest_conv<<<dim3(64,t.t),128,0,cs>>>(t,e,raw,w,h);
    const dim3 grid(32,4),block(32,4);
    if(t.single) {
        single_gdn<<<dim3(32,4,t.t),block,0,cs>>>(t,h,g,b,y,ctrl);
    } else switch(gdn_state_fmt()) {
    case 2: forest_dfs<2><<<grid,block,0,cs>>>(t,e,h,g,b,y,log,stack,ctrl);break;
    case 1: forest_dfs<1><<<grid,block,0,cs>>>(t,e,h,g,b,y,log,stack,ctrl);break;
    default:forest_dfs<0><<<grid,block,0,cs>>>(t,e,h,g,b,y,log,stack,ctrl);
    }
    gdn_out_norm_kernel<false><<<dim3(32,t.t),dim3(128,4),0,cs>>>(z,norm,1.e-6f,y,32,t.t,nullptr,0,nullptr);
}
void restore_w2(Tree t,const float* log,const float* raw,const float* st,float* dst,int first,int n,
                uint32_t* ctrl,void* stream) {
    const dim3 grid(32,4),block(32,4); auto cs=static_cast<cudaStream_t>(stream);
    const int fmt=gdn_state_fmt(),skip=fmt==2?133120:fmt==1?262144:524288;
    switch(fmt) {
    case 2: forest_replay<2><<<grid,block,0,cs>>>(t,log,st,dst,first,n,ctrl);break;
    case 1: forest_replay<1><<<grid,block,0,cs>>>(t,log,st,dst,first,n,ctrl);break;
    default:forest_replay<0><<<grid,block,0,cs>>>(t,log,st,dst,first,n,ctrl);
    }
    forest_conv_end<<<32,256,0,cs>>>(t,raw,st+skip,dst+skip,first,n);
}
} // namespace haro::kernels::w2

// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/mih7.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
namespace haro::kernels::mih7 {
namespace {
struct Job {U expert,first,count;};
struct Plan {
    U valid,sparse,fast,v4_gu,v4_down,rs_gu,rs_down;
    U order[4096];
    Job jobs[4096];
    Role role[768];
};
static_assert(sizeof(Plan)<=plan_bytes);
struct Args {
    Plan* p;
    const float* x;
    float *rot,*gu,*act,*parts;
    U* err;
};
inline Args args(const Request& r){
    auto* rot=reinterpret_cast<float*>(static_cast<uint8_t*>(r.arena)+plan_bytes);
    return {static_cast<Plan*>(r.arena),r.input,rot,rot+2048*r.n,rot+10240*r.n,rot+14336*r.n,r.latch};
}
__device__ __forceinline__ float finite7(float x,U* err){
    if(!isfinite(x)){atomicOr(err+3,8u);return 0.f;}
    return x;
}
__device__ __forceinline__ float xor7(float x,U d){
    float y=__shfl_xor_sync(0xffffffffu,x,d);
    return threadIdx.x&d?y-x:x+y;
}
__device__ __forceinline__ float restore(float x){
    #pragma unroll
    for(U d=1;d<16;d*=2)x=xor7(x,d);
    return __fmul_rn(x,0.25f);
}
__device__ __forceinline__ float rotate(float x,float* store) {
    U t=threadIdx.x;
    U mask=t<32?0xe46a0359u:t<64?0x42f85949u:t<96?0xa4c63bbbu:0x49f250a9u;
    if((mask>>(t&31))&1)x=-x;
    #pragma unroll
    for(U d=1;d<=16;d*=2)x=xor7(x,d);
    store[t]=x;__syncthreads();
    float y=store[t^32];x=t&32?y-x:x+y;
    store[128+t]=x;__syncthreads();
    y=store[128+(t^64)];
    return __fmul_rn(t&64?y-x:x+y,0.08838834764831844f);
}
// The extra blocks can rotate tokens independently of the counting CTA.
__global__ __launch_bounds__(128,8) void mih7_plan(Args a,View v,const int* ids,const float* w,U n,bool fast) {
    __shared__ U counts[256],off[256],bad,gu_tf,dn_tf,gu_rs,dn_rs;
    const U t=threadIdx.x;
    if(blockIdx.x) {
        __shared__ float tmp[256];
        U index=(blockIdx.x-1)*128+t;
        float x=finite7(a.x[index],a.err);
        a.rot[index]=finite7(rotate(x,tmp),a.err);
        return;
    }
    if(!t){a.p->valid=0;a.p->v4_gu=0;a.p->v4_down=0;a.p->rs_gu=0;a.p->rs_down=0;bad=0;gu_tf=0;dn_tf=0;gu_rs=0;dn_rs=0;}
    counts[t]=counts[t+128]=0;
    __syncthreads();
    for(U j=t;j<8*n;j+=128){
        const U e=ids[j];
        if(e>=256 || !isfinite(w[j]))atomicOr(&bad,1u);
        else atomicAdd(counts+e,1u);
        for(U i=j&~7u;i<j;i++)if(ids[i]==ids[j])atomicOr(&bad,1u);
    }
    __syncthreads();
    for(U j=t;j<768;j+=128)if(counts[j/3]){
        const auto q=v.roles[j];
        const bool down=(j%3)==2;
        if(q.id!=v.layer*768+j || q.generation!=v.generation || !q.data ||
           (uintptr_t(q.data)&255) || q.k<1 || q.k>8 || q.flags>=16 ||
           ((q.flags&4u) && (q.flags&2u)) || ((q.flags&8u) && !(q.flags&1u)) ||
           q.bytes!=role_stride(q.k,down,q.flags) || !q.stamp)
            atomicOr(&bad,2u);
        const U tf=(q.flags&8u)?2u:1u,rs=(q.flags&4u)?2u:1u;
        atomicOr(down?&dn_tf:&gu_tf,tf);
        atomicOr(down?&dn_rs:&gu_rs,rs);
        if(q.slot!=cold) {
            if(!v.owners || q.slot>=v.slots)atomicOr(&bad,4u);
            else {
                auto o=v.owners[q.slot];
                if(o.id!=q.id || o.k!=q.k || o.stamp!=q.stamp || o.reserved)atomicOr(&bad,4u);
            }
        }
        a.p->role[j]=q;
    }
    __syncthreads();
    if(gu_tf==3u || dn_tf==3u || gu_rs==3u || dn_rs==3u){if(!t)atomicOr(&bad,2u);}
    __syncthreads();
    if(bad){if(!t)atomicOr(a.err,bad);return;}
    if(!t) {
        U ns=0,nf=0,s=0;
        for(U e=0;e<256;++e) {
            off[e]=s;
            const U size=counts[e],step=fast && size>=3 ? 8:2;
            for(U j=0;j<size;j+=step){
                // Grow the two disjoint lists inward. Each end is stable by expert.
                const U dst=step==2?ns++:4095-nf++;
                a.p->jobs[dst]={e,s+j,min(step,size-j)};
            }
            s+=size;
        }
        a.p->sparse=ns;a.p->fast=nf;
        a.p->v4_gu=(gu_tf==2u)?1u:0u;
        a.p->v4_down=(dn_tf==2u)?1u:0u;
        a.p->rs_gu=(gu_rs==2u)?1u:0u;
        a.p->rs_down=(dn_rs==2u)?1u:0u;
        if(s!=8*n || ns+nf>s)atomicOr(a.err,1u);
        else a.p->valid=1;
    }
    __syncthreads();
    for(U e=t;e<256;e+=128)if(counts[e]){
        U dst=off[e];
        for(U j=0;j<8*n;j++)if(U(ids[j])==e)a.p->order[dst++]=j;
    }
}
__device__ __forceinline__ U pair7(U v,U k){
    U x=(v*0x9e3779b1u+0x7f4a7c15u)<<(22-k);
    U z=((x<<16)|(x>>16))*0x2c1b3c6du+0x9e3779b9u,w=z*0x297a2d39u+0x7f4a7c15u;
    z=(z&0x8fff8fffu)^0x3b603b60u;w=(w&0x8fff8fffu)^0x3b603b60u;
    U r;asm("add.rn.f16x2 %0,%1,%2;":"=r"(r):"r"(z),"r"(w));
    return r;
}
__device__ __forceinline__ float low7(U x){return __half2float(__ushort_as_half((unsigned short)x));}
__device__ __forceinline__ U fragment7(const U* p,U s,U k){
    U t=s*k,i=t>>5,j=(i+1==2*k)?0:i+1;
    return pair7(__funnelshift_r(p[i],p[j],t&31),k);
}
struct Work {
    const U* codes;
    const unsigned short* scale;
    const float* in;
    float* out;
    const U* index;
    U row,groups,k,count,inPitch,outPitch,offset;
};
__device__ __forceinline__ U hit(const Work& j,U c){return j.index?j.index[c]:c;}
__device__ __forceinline__ const float* input(const Work& j,U c){
    U z=hit(j,c);
    return j.in+(j.inPitch==0?(z>>3)*2048:z*j.inPitch);
}
__device__ __forceinline__ float* output(const Work& j,U c){
    return j.out+hit(j,c)*j.outPitch+j.offset+j.row;
}
__device__ __forceinline__ float scale7(const Work& j,U b,U* err){
    U h=j.scale[b];
    if(h==0 || h>=0x7c00u){atomicOr(err,8u);return 0;}
    return low7(h);
}
__device__ __forceinline__ float dot4(U a,U b,float m,float4 x){
    float z=__fmaf_rn(__fmul_rn(low7(a),m),x.x,0.f);
    z=__fmaf_rn(__fmul_rn(low7(a>>16),m),x.y,z);
    z=__fmaf_rn(__fmul_rn(low7(b),m),x.z,z);
    return __fmaf_rn(__fmul_rn(low7(b>>16),m),x.w,z);
}
__device__ __forceinline__ float dot4_unit(U a,U b,float4 x){
    float z=__fmaf_rn(low7(a),x.x,0.f);
    z=__fmaf_rn(low7(a>>16),x.y,z);
    z=__fmaf_rn(low7(b),x.z,z);
    return __fmaf_rn(low7(b>>16),x.w,z);
}
template<bool RowScale>
__device__ __forceinline__ void sparse7(Work j,U* err){
    U l=threadIdx.x&31,w=threadIdx.x/32,bit=2*l*j.k,ix=bit>>5;
    U step=2*j.k,base=(j.row+w)*j.groups;
    auto x=reinterpret_cast<const float4*>(input(j,0));
    auto y=j.count==2?reinterpret_cast<const float4*>(input(j,1)):x;
    float s=0,t=0;
    #pragma unroll 1
    for(U b=0;b<j.groups;++b){
        U word=l<step?j.codes[(base+b)*step+l]:0;
        U lo=__shfl_sync(~0u,word,ix),hi=__shfl_sync(~0u,word,ix+1==step?0:ix+1);
        U f=__funnelshift_r(lo,hi,bit&31),a=pair7(f,j.k),d=pair7(f>>j.k,j.k);
        float u,v;
        if constexpr(RowScale){
            u=dot4_unit(a,d,x[b*32+l]);
            v=j.count==2?dot4_unit(a,d,y[b*32+l]):0;
        }else{
            float m=scale7(j,base+b,err);
            u=dot4(a,d,m,x[b*32+l]);
            v=j.count==2?dot4(a,d,m,y[b*32+l]):0;
        }
        #pragma unroll
        for(int i=16;i;i>>=1){
            u=__fadd_rn(u,__shfl_down_sync(~0u,u,i));
            v=__fadd_rn(v,__shfl_down_sync(~0u,v,i));
        }
        s=__fadd_rn(s,u);t=__fadd_rn(t,v);
    }
    if(!l){
        if constexpr(RowScale){
            const float rm=scale7(j,j.row+w,err);
            s=__fmul_rn(s,rm);
            t=__fmul_rn(t,rm);
        }
        output(j,0)[w]=finite7(s,err);
        if(j.count==2)output(j,1)[w]=finite7(t,err);
    }
}
struct alignas(16) Panel {
    U codes[4][16][16];
    unsigned short scale[4][16];
    U x[4][8][64];
    float d[4][4][32];
};
static_assert(sizeof(Panel)==14464);
template<bool RowScale>
__device__ __forceinline__ void fast7(Work j,U* err){
    __shared__ Panel p;
    U l=threadIdx.x&31,w=threadIdx.x/32,g=l/4;
    U r=g+8*(w/2),col=2*(l&3)+(w&1);
    if constexpr(RowScale){
        if(!w && l<16){
            const U h=j.scale[j.row+l];
            if(!h || h>=0x7c00u)atomicOr(err,8u);
            p.scale[0][l]=(!h || h>=0x7c00u)?0u:static_cast<unsigned short>(h);
        }
    }
    float sum=0;
    #pragma unroll 1
    for(U b=0;b<j.groups;b+=4){
        const U block=j.row*j.groups+b+w;
        // No vector reads past an odd-width role or the final K panel.
        #pragma unroll 1
        for(U i=l;i<16*2*j.k;i+=32){
            U row=i/(2*j.k),part=i%(2*j.k);
            p.codes[w][row][part]=b+w<j.groups?j.codes[(block+row*j.groups)*2*j.k+part]:0;
        }
        if constexpr(!RowScale){
            if(l<16){
                const U h=b+w<j.groups?j.scale[block+l*j.groups]:0x3c00;
                if(!h || h>=0x7c00u)atomicOr(err,8u);
                p.scale[w][l]=static_cast<unsigned short>(h);
            }
        }
        #pragma unroll 1
        for(U c=0;c<8;++c){
            float4 x{};
            if(c<j.count && b+w<j.groups)
                x=reinterpret_cast<const float4*>(input(j,c))[(b+w)*32+l];
            U u,v;
            asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(u):"f"(x.y),"f"(x.x));
            asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(v):"f"(x.w),"f"(x.z));
            if((u&0x7c00)==0x7c00 || (v&0x7c00)==0x7c00 ||
               (u&0x7c000000)==0x7c000000 || (v&0x7c000000)==0x7c000000){
                atomicOr(err+3,8u);u=v=0;
            }
            p.x[w][c][2*l]=u;p.x[w][c][2*l+1]=v;
        }
        __syncwarp();
        float4 f{};
        #pragma unroll 1
        for(U t=l&3;t<64;t+=8) {
            const U* a=p.codes[w][g];const U* d=p.codes[w][g+8];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                :"+f"(f.x),"+f"(f.y),"+f"(f.z),"+f"(f.w)
                :"r"(fragment7(a,t,j.k)),"r"(fragment7(d,t,j.k)),
                 "r"(fragment7(a,t+4,j.k)),"r"(fragment7(d,t+4,j.k)),
                 "r"(p.x[w][g][t]),"r"(p.x[w][g][t+4]));
        }
        p.d[w][0][l]=f.x;p.d[w][1][l]=f.y;p.d[w][2][l]=f.z;p.d[w][3][l]=f.w;
        __syncthreads();
        #pragma unroll 1
        for(U src=0;src<4 && b+src<j.groups;src++){
            if constexpr(RowScale)sum=__fadd_rn(p.d[src][w][l],sum);
            else sum=__fmaf_rn(p.d[src][w][l],low7(p.scale[src][r]),sum);
        }
        __syncthreads();
    }
    if(col<j.count){
        if constexpr(RowScale)sum=__fmul_rn(sum,low7(p.scale[0][r]));
        output(j,col)[r]=finite7(sum,err);
    }
}
template<U TileBlks>
__device__ __forceinline__ float fwht_inv_scale(){
    if constexpr(TileBlks==2)return 0.7071067811865476f;
    else if constexpr(TileBlks==4)return 0.5f;
    else if constexpr(TileBlks==8)return 0.3535533905932738f;
    else if constexpr(TileBlks==16)return 0.25f;
    else if constexpr(TileBlks==32)return 0.1767766952966369f;
    else if constexpr(TileBlks==64)return 0.125f;
    else return rsqrtf(float(TileBlks));
}
template<U TileBlks>
__device__ __forceinline__ void outer_fwht_reg(float* base,U* err){
    float v[TileBlks];
    const U t=threadIdx.x;
    #pragma unroll
    for(U i=0;i<TileBlks;++i)v[i]=base[i*128+t];
    #pragma unroll
    for(U s=1;s<TileBlks;s<<=1){
        #pragma unroll
        for(U i=0;i<TileBlks;++i)if(!(i&s)){
            float a=v[i],b=v[i+s];
            v[i]=__fadd_rn(a,b);
            v[i+s]=__fsub_rn(a,b);
        }
    }
    const float inv=fwht_inv_scale<TileBlks>();
    #pragma unroll
    for(U i=0;i<TileBlks;++i)base[i*128+t]=finite7(__fmul_rn(v[i],inv),err);
}
template<U TileBlks,U Outer>
__device__ __forceinline__ void outer_fwht_2pass(float* base,U* err){
    const U t=threadIdx.x;
    #pragma unroll 1
    for(U g=0;g<Outer;++g){
        float v[8];
        #pragma unroll
        for(U i=0;i<8;++i)v[i]=base[(g*8+i)*128+t];
        #pragma unroll
        for(U s=1;s<8;s<<=1){
            #pragma unroll
            for(U i=0;i<8;++i)if(!(i&s)){
                float a=v[i],b=v[i+s];
                v[i]=__fadd_rn(a,b);
                v[i+s]=__fsub_rn(a,b);
            }
        }
        #pragma unroll
        for(U i=0;i<8;++i)base[(g*8+i)*128+t]=v[i];
    }
    const float inv=fwht_inv_scale<TileBlks>();
    #pragma unroll 1
    for(U b=0;b<8;++b){
        float v[Outer];
        #pragma unroll
        for(U j=0;j<Outer;++j)v[j]=base[(j*8+b)*128+t];
        #pragma unroll
        for(U s=1;s<Outer;s<<=1){
            #pragma unroll
            for(U j=0;j<Outer;++j)if(!(j&s)){
                float a=v[j],c=v[j+s];
                v[j]=__fadd_rn(a,c);
                v[j+s]=__fsub_rn(a,c);
            }
        }
        #pragma unroll
        for(U j=0;j<Outer;++j)base[(j*8+b)*128+t]=finite7(__fmul_rn(v[j],inv),err);
    }
}
template<bool Down,U TileBlks>
__global__ __launch_bounds__(128,8) void mih7_outer_fwht_plan(Args a){
    if(!a.p->valid || !(Down?a.p->v4_down:a.p->v4_gu))return;
    float* base=(Down?a.act:a.rot)+blockIdx.x*(TileBlks*128);
    outer_fwht_reg<TileBlks>(base,a.err);
}
template<U TileBlks>
__global__ __launch_bounds__(128,8) void mih7_outer_fwht(float* buf,U cols,U* err){
    const U n_blk=cols/128,n_tiles=n_blk/TileBlks;
    const U row=blockIdx.x/n_tiles,tid=blockIdx.x%n_tiles;
    float* base=buf+(row*n_blk+tid*TileBlks)*128;
    if constexpr(TileBlks<=16)outer_fwht_reg<TileBlks>(base,err);
    else if constexpr(TileBlks==32)outer_fwht_2pass<32,4>(base,err);
    else outer_fwht_2pass<64,8>(base,err);
}
__global__ __launch_bounds__(128,8) void mih7_outer_fwht_gen(float* buf,U cols,U tile_blks,U* err){
    const U n_blk=cols/128,n_tiles=n_blk/tile_blks;
    const U row=blockIdx.x/n_tiles,tid=blockIdx.x%n_tiles,t=threadIdx.x;
    float* base=buf+(row*n_blk+tid*tile_blks)*128;
    for(U s=1;s<tile_blks;s<<=1){
        for(U i=0;i<tile_blks;++i)if(!(i&s)){
            float a=base[i*128+t],b=base[(i+s)*128+t];
            base[i*128+t]=__fadd_rn(a,b);
            base[(i+s)*128+t]=__fsub_rn(a,b);
        }
    }
    const float inv=rsqrtf(float(tile_blks));
    for(U i=0;i<tile_blks;++i)base[i*128+t]=finite7(__fmul_rn(base[i*128+t],inv),err);
}
template<bool Down,bool Mixed,bool RowScale>
__global__ __launch_bounds__(128,8) void mih7_grid(Args a){
    if(!a.p->valid || ((Down?a.p->rs_down:a.p->rs_gu)!=RowScale))return;
    constexpr U L=Down?512:256;
    const U ns=a.p->sparse*L,total=ns+(Mixed?a.p->fast*L/4:0);
    for(U it=blockIdx.x;it<total;it+=gridDim.x) {
        const bool fast=Mixed && it>=ns;
        U i=fast?it-ns:it;
        U size=fast?L/4:L;
        const Job j=a.p->jobs[fast?4095-i/size:i/size];
        U y=(fast?16:4)*(i%size),r=Down?2:y/512;
        auto m=a.p->role[3*j.expert+r];
        Work d{reinterpret_cast<const U*>(m.data),
               reinterpret_cast<const unsigned short*>(m.data+65536*m.k),
               Down?a.act:(m.flags&1?a.rot:a.x),Down?a.parts:a.gu,a.p->order+j.first,
               Down?y:y%512,Down?4u:16u,m.k,j.count,Down?512u:0u,Down?2048u:1024u,Down?0u:r*512};
        if(fast)fast7<RowScale>(d,a.err);
        else sparse7<RowScale>(d,a.err);
    }
}
__global__ __launch_bounds__(128,8) void mih7_activate(Args a,const int* ids){
    if(!a.p->valid)return;
    __shared__ float tmp[256];
    U h=blockIdx.x/4,t=128*(blockIdx.x%4)+threadIdx.x;
    auto m=a.p->role+3*ids[h];
    float g=a.gu[h*1024+t],u=a.gu[h*1024+512+t];
    if(m[0].flags&2)g=restore(g);
    if(m[1].flags&2)u=restore(u);
    float z=finite7((g/(1.f+expf(-g)))*u,a.err);
    if(m[2].flags&1)z=rotate(z,tmp);
    a.act[h*512+t]=finite7(z,a.err);
}
__global__ __launch_bounds__(128,8) void mih7_fold(Args a,const int* ids,const float* weights,
                             const float* shared,const float* gates,float* out){
    U t=blockIdx.x/16,r=128*(blockIdx.x%16)+threadIdx.x;
    if(!a.p->valid){out[t*2048+r]=0;return;}
    float sum=0;
    #pragma unroll 1
    for(U i=t*8;i<t*8+8;i++){
        float v=a.parts[i*2048+r];
        if(a.p->role[3*ids[i]+2].flags&2)v=restore(v);
        sum=__fmaf_rn(weights[i],v,sum);
    }
    const float gate=gates?1.f/(1.f+expf(-gates[t])):1.f;
    out[t*2048+r]=finite7(__fmaf_rn(gate,shared[t*2048+r],sum),a.err);
}
__global__ __launch_bounds__(128,8) void mih7_rotate(const float* x,float* y,U* err){
    __shared__ float tmp[256];
    const U i=blockIdx.x*128+threadIdx.x;
    y[i]=finite7(rotate(x[i],tmp),err);
}
__global__ __launch_bounds__(128,8) void mih7_inverse(float* y,U* err,U count){
    U i=blockIdx.x*128+threadIdx.x;
    const float z=restore(i<count?y[i]:0.f);
    if(i<count)y[i]=finite7(z,err);
}
template<bool Fast,bool RowScale>
__global__ __launch_bounds__(128,8) void mih7_matrix(Matrix m,const float* x,float* y,U n,U* err){
    constexpr U hits=Fast?8:2,step=Fast?16:4;
    U span=m.rows/step;
    for(U i=blockIdx.x;i<((n+hits-1)/hits)*span;i+=gridDim.x){
        U j=i/span*hits;
        Work w{reinterpret_cast<const U*>(m.data),
               reinterpret_cast<const unsigned short*>(m.data+size_t(m.rows)*(m.cols/128)*8*m.k),
               x+j*m.cols,y+j*m.rows,nullptr,(i%span)*step,m.cols/128,m.k,min(hits,n-j),
               m.cols,m.rows,0};
        if constexpr(Fast)fast7<RowScale>(w,err);
        else sparse7<RowScale>(w,err);
    }
}
bool apart(const void* x,size_t nx,const void* y,size_t ny){
    uintptr_t a=uintptr_t(x),b=uintptr_t(y);
    return a && b && nx<=UINTPTR_MAX-a && ny<=UINTPTR_MAX-b && (a<b?b-a>=nx:a-b>=ny);
}
bool valid(const Request& r){
    if(!r.arena || !r.latch || !r.ids || !r.weights || !r.input || !r.view.roles ||
       !r.view.generation || r.view.layer>=40 || !r.sms || r.sms>65535 || r.n>512 ||
       r.capacity<required(r.n) || ((uintptr_t(r.arena)|uintptr_t(r.input))&15))return false;
    const void* p[]={r.arena,r.input,r.weights,r.ids,r.latch,r.view.roles};
    size_t z[]={required(r.n),8192*r.n,32*r.n,32*r.n,64,768*sizeof(Role)};
    for(int i=0;i<6;i++)for(int j=0;j<i;j++)if(!apart(p[i],z[i],p[j],z[j]))return false;
    return true;
}
}
int project(const Request& r,CUstream_st* s){
    if(!r.n)return 0;
    if(!valid(r))return -1;
    auto a=args(r);
    mih7_plan<<<1+16*r.n,128,0,s>>>(a,r.view,r.ids,r.weights,r.n,r.approx);
    mih7_outer_fwht_plan<false,16><<<r.n,128,0,s>>>(a);
    bool fast=r.approx && r.n>=3;
    if(fast){
        mih7_grid<false,true,false><<<grid(r.sms),128,0,s>>>(a);
        mih7_grid<false,true,true><<<grid(r.sms),128,0,s>>>(a);
    }else{
        mih7_grid<false,false,false><<<grid(r.sms),128,0,s>>>(a);
        mih7_grid<false,false,true><<<grid(r.sms),128,0,s>>>(a);
    }
    mih7_activate<<<r.n*32,128,0,s>>>(a,r.ids);
    mih7_outer_fwht_plan<true,4><<<8*r.n,128,0,s>>>(a);
    if(fast){
        mih7_grid<true,true,false><<<grid(r.sms),128,0,s>>>(a);
        mih7_grid<true,true,true><<<grid(r.sms),128,0,s>>>(a);
    }else{
        mih7_grid<true,false,false><<<grid(r.sms),128,0,s>>>(a);
        mih7_grid<true,false,true><<<grid(r.sms),128,0,s>>>(a);
    }
    return int(cudaPeekAtLastError());
}
int combine(const Request& r,const float* shared,const float* gate,float* out,CUstream_st* s){
    if(!r.n)return 0;
    if(!valid(r) || !out || !shared || !apart(r.arena,required(r.n),out,8192*r.n) ||
       !apart(r.arena,required(r.n),shared,8192*r.n) ||
       (out!=shared && !apart(shared,8192*r.n,out,8192*r.n)) ||
       !apart(r.ids,32*r.n,out,8192*r.n) || !apart(r.weights,32*r.n,out,8192*r.n) ||
       !apart(r.latch,64,out,8192*r.n) || (gate && !apart(gate,4*r.n,out,8192*r.n)))return -1;
    mih7_fold<<<r.n*16,128,0,s>>>(args(r),r.ids,r.weights,shared,gate,out);
    return int(cudaPeekAtLastError());
}
int dense(Matrix m,const float* input,float* result,U n,bool approx,U sms,void* arena,
          size_t capacity,U* latch,CUstream_st* s){
    if(!n)return 0;
    const bool row_scale=(m.flags&4u)!=0;
    const bool tile_fwht=(m.flags&8u)!=0;
    if(!sms || sms>65535 || n>512 || !m.data || m.k<1 || m.k>8 || m.flags>=16 ||
       (row_scale && (m.flags&2u)) || (tile_fwht && !(m.flags&1u)) ||
       !m.cols || m.cols%128 || !m.rows || m.rows%16 || m.rows>262144 || m.cols>28672 ||
       !latch || ((uintptr_t(m.data)|uintptr_t(input)|uintptr_t(result)|uintptr_t(arena))&15))return -1;
    const size_t expected_bytes=row_scale
        ?(size_t(m.rows)*(m.cols/128)*8*m.k+size_t(m.rows)*2)
        :(size_t(m.rows)*(m.cols/128)*(8*m.k+2));
    if(m.bytes!=expected_bytes)return -1;
    const size_t xi=4ull*n*m.cols,yo=4ull*n*m.rows;
    if(!apart(input,xi,result,yo) || !apart(m.data,m.bytes,result,yo) || !apart(latch,64,result,yo))return -1;
    if(m.flags&1){
        if(capacity<xi || !apart(arena,xi,input,xi) || !apart(arena,xi,result,yo) ||
           !apart(arena,xi,m.data,m.bytes) || !apart(arena,xi,latch,64))return -1;
        auto* rotated=static_cast<float*>(arena);
        mih7_rotate<<<n*(m.cols/128),128,0,s>>>(input,rotated,latch);
        if(tile_fwht){
            const U n_blk=m.cols/128,tile_blks=n_blk&(~n_blk+1u);
            if(tile_blks>1){
                const U n_tiles=n_blk/tile_blks,total_tiles=n*n_tiles;
                switch(tile_blks){
                    case 2:  mih7_outer_fwht<2> <<<total_tiles,128,0,s>>>(rotated,m.cols,latch);break;
                    case 4:  mih7_outer_fwht<4> <<<total_tiles,128,0,s>>>(rotated,m.cols,latch);break;
                    case 8:  mih7_outer_fwht<8> <<<total_tiles,128,0,s>>>(rotated,m.cols,latch);break;
                    case 16: mih7_outer_fwht<16><<<total_tiles,128,0,s>>>(rotated,m.cols,latch);break;
                    case 32: mih7_outer_fwht<32><<<total_tiles,128,0,s>>>(rotated,m.cols,latch);break;
                    case 64: mih7_outer_fwht<64><<<total_tiles,128,0,s>>>(rotated,m.cols,latch);break;
                    default: mih7_outer_fwht_gen<<<total_tiles,128,0,s>>>(rotated,m.cols,tile_blks,latch);break;
                }
            }
        }
        input=rotated;
    }
    if(approx && n>=3){
        if(row_scale)mih7_matrix<true,true><<<grid(sms),128,0,s>>>(m,input,result,n,latch);
        else mih7_matrix<true,false><<<grid(sms),128,0,s>>>(m,input,result,n,latch);
    }else{
        if(row_scale)mih7_matrix<false,true><<<grid(sms),128,0,s>>>(m,input,result,n,latch);
        else mih7_matrix<false,false><<<grid(sms),128,0,s>>>(m,input,result,n,latch);
    }
    if(m.flags&2)mih7_inverse<<<(n*m.rows+127)/128,128,0,s>>>(result,latch,n*m.rows);
    return int(cudaPeekAtLastError());
}
#include "mih7_ordinary.cuh"
}

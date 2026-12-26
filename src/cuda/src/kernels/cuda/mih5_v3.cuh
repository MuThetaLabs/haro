// SPDX-License-Identifier: Apache-2.0
// Included once, after mih5_v2.cuh. No additional format or repacking.
#pragma once
#include "haro/kernels/mih5_v3.hpp"
#include "haro/kernels/mih5_v42.hpp"

namespace haro::kernels::mih5::v3 {
namespace {
namespace pack = ::haro::mih5;
using word=uint32_t;
#define M5_INLINE __device__ __forceinline__
struct Job {
    v2::Decode p;
    const int32_t *src,*inverse;
    int mode;
    word* trace;
    float* factors; // GU[n], Down[8*n]. Null preserves the v4.1 schedule.
    M5_INLINE int token(int h) const { return src ? src[h]&65535 : p.r.tok[h]; }
    M5_INLINE int dst(int h) const { return src ? h : p.r.dst[h]; }
    M5_INLINE int expert(int h) const { return src ? src[h]>>16 : p.r.ids[p.r.dst[h]]; }
    M5_INLINE float* gu_rank(int h,int c) const {
        return p.z+32*(src ? (p.r.tok ? p.r.tok[h] : h) : token(h)*p.layer.clusters+c);
    }
    template<bool D> M5_INLINE const word* operand(int h) const {
        return reinterpret_cast<const word*>(D ? p.down+288*h : p.rot+1024*token(h));
    }
    // The first hit still names the immutable directory entry. Reload
    // the byte here instead of carrying a cluster across the entire K loop.
    M5_INLINE int late_cluster(int h) const {
        if (src) return 0; // prefill indexes rank by owner hit
        return reinterpret_cast<const volatile pack::Expert*>(p.layer.base)[expert(h)].gu_cluster;
    }
    M5_INLINE const pack::Expert& record(int e) const {
        return reinterpret_cast<const pack::Expert*>(p.layer.base)[e];
    }
    // One device writes this flight. The host only snapshots it after both
    // streams retire. A structural fault wins even if a numeric CAS won first.
    template<bool Narrow=false> M5_INLINE void fault(word why,word index,bool down,float x,word detail=0) const {
        if (src) {
            if (why==v42::owner) atomicOr(&p.hdr->status,1u);
            else if (!atomicCAS(&p.hdr->status,0u,4u|(why<<4)|(word(down)<<9)|(index<<10))) {
                if constexpr (Narrow) if (p.r.error) {
                    p.r.error[0]=detail;
                    p.r.error[1]=__float_as_uint(x);
                }
            }
        } else {
            auto* e=p.r.error;
            if (why==v42::owner) atomicOr(e,16u);
            else atomicOr(e+3,8u);
            if (!atomicCAS(e+12,0u,why)) {
                e[13]=2*p.r.layer+word(down); e[14]=index;
                e[15]=__float_as_uint(x)&0x7fffffffu;
                if constexpr (Narrow) atomicOr(e+2,(detail<<16)|((__float_as_uint(x)>>31)<<15));
            }
            __threadfence_system();
        }
    }
    M5_INLINE float finite(float x,word why,int index,bool down) const {
        if ((__float_as_uint(x)&0x7f800000u)==0x7f800000u) { fault(why,index,down,x); return 0.f; }
        return x;
    }
    M5_INLINE float scale(uint16_t h,int row,bool down) const {
        return fmaxf(1.e-8f,finite(fp(h),v42::scale,row,down));
    }
    template<bool D> M5_INLINE float finish(float rank,float res,int h) const {
        rank=finite(rank,v42::rank,h,D);
        res=finite(res,v42::residual,h,D);
        if (factors) {
            // This load follows the last separately rounded rank addition.
            const float s=static_cast<volatile float*>(factors)[D ? p.hits/8+h : token(h)];
            if (s!=1.f) res=finite(__fmul_rn(res,s),v42::restore,h,D);
        }
        return finite(__fadd_rn(rank,res),v42::final_sum,h,D);
    }
    M5_INLINE static word maximum(word bits,word* tmp) {
        const int lane=threadIdx.x&31;
        #pragma unroll
        for (int k=16;k;k>>=1) bits=max(bits,__shfl_xor_sync(full,bits,k));
        if (!lane) tmp[threadIdx.x/32]=bits;
        __syncthreads();
        if (threadIdx.x<32) {
            bits=lane<4 ? tmp[lane] : 0;
            bits=max(bits,__shfl_xor_sync(full,bits,2));
            bits=max(bits,__shfl_xor_sync(full,bits,1));
            // Publish separately from the four warp slots.
            if (!lane) tmp[4]=bits;
        }
        __syncthreads();
        return tmp[4];
    }
    // A finite small operand may round to a half subnormal or signed zero.
    // Explicit RN keeps the shift well defined even for a tiny FP32 input.
    M5_INLINE static float shift(float x,word e) {
        return __fmul_rn(x,__uint_as_float((127u-e)<<23));
    }
    template<int N> M5_INLINE void rotate(const float* x,float* buf,float* dest,int id,bool source_bad) const {
        constexpr bool down=N==512;
        const int lane=threadIdx.x&31, warp=threadIdx.x/32;
        auto* out=reinterpret_cast<word*>(dest);
        float* y=buf+warp*64;
        word* tmp=reinterpret_cast<word*>(buf+256);
        word pre=0,post=0,why=0;
        // Don't keep the per-thread input predicate live across six shuffles,
        // the second rotation and the packing loop. This slot is dead at rank32.
        volatile word* failed_row=tmp+5;
        if (factors) {
            const int bad=__syncthreads_or(source_bad);
            if (!threadIdx.x) *failed_row=bad;
        }
        if (factors) {
            word peak=0;
            #pragma unroll 1
            for (int i=threadIdx.x;i<N;i+=128)
                peak=max(peak,__float_as_uint(x[i])&0x7fffffffu);
            peak=maximum(peak,tmp);
            if (peak>0x45800000u) { // 4096
                pre=(peak>>23)>245 ? (peak>>23)-245 : 0;
                word top=0;
                #pragma unroll 1
                for (int j=warp;j<N/64;j+=4) {
                    const float a=x[64*j+lane], b=x[64*j+lane+32];
                    y[lane]=pre ? shift(a,pre) : a;
                    y[lane+32]=pre ? shift(b,pre) : b;
                    __syncwarp();
                    rotate64(y,y,lane);
                    __syncwarp();
                    top=max(top,max(__float_as_uint(y[lane])&0x7fffffffu,__float_as_uint(y[lane+32])&0x7fffffffu));
                    __syncwarp();
                }
                top=maximum(top,tmp);
                const word ceil_exp=(top>>23)+word((top&0x7fffffu)!=0);
                post=ceil_exp>142 ? ceil_exp-142 : 0;
            }
        }
        #pragma unroll 1
        for (int j=warp;j<N/64;j+=4) {
            if (pre) {
                y[lane]=shift(x[64*j+lane],pre);
                y[lane+32]=shift(x[64*j+lane+32],pre);
                __syncwarp();
                rotate64(y,y,lane);
            } else rotate64(x+64*j,y,lane);
            __syncwarp();
            word packed=0;
            #pragma unroll 1
            for (int u=0;u<2;++u) {
                const float original=y[2*lane+u];
                const float z=post ? shift(original,post) : original;
                const word mag=__float_as_uint(z)&0x7fffffffu;
                if (mag>0x477fe000u) { // strict finite half range, before rounding
                    why=mag>=0x7f800000u ? v42::rotation : v42::narrow;
                    fault<true>(why,id,down,original,(pre<<12)|(post<<5)|word(lane));
                } else packed|=word(__half_as_ushort(__float2half_rn(z)))<<(16*u);
            }
            out[32*j+lane]=packed;
            __syncwarp();
        }
        if (factors) {
            const bool failed=__syncthreads_or(why) || *failed_row;
            if (failed) for (int i=threadIdx.x;i<N/2;i+=128) out[i]=0;
            if (!threadIdx.x) factors[down ? p.hits/8+id : id]=
                failed ? 1.f : __uint_as_float((127u+pre+post)<<23);
        }
    }
};
template<bool Fast> M5_INLINE void prepare_body(Job j,float* sm) {
    const int d=int(blockIdx.x);
    if (d==j.p.hits) {
        v2::build_plan<true>(j.p,reinterpret_cast<word*>(sm),j.mode);
        __syncthreads();
        if (!threadIdx.x && (j.trace || j.p.r.flight) && !j.p.hdr->status) {
            word used=0,n8=0,n16=0,hits=0;
            for (word s=0;s<j.p.hdr->count;++s) {
                const auto seg=j.p.segments[s];
                used|=seg.arrivals ? 2u : 1u;
                hits+=seg.count;
                if (seg.count>8) ++n16; else ++n8;
            }
            if (j.trace) atomicOr(j.trace,used);
            if (auto* f=j.p.r.flight) {
                f->tc8+=n8; f->tc16+=n16; f->segments+=n8+n16;
                f->mask|=(n8 ? 1u : 0u)|(n16 ? 2u : 0u);
                f->hits+=hits; f->padded+=8*n8+16*n16-hits;
                f->next=j.p.generation()+1;
            }
            __threadfence_system();
        }
        return;
    }
    const auto l=j.p.layer;
    const int t=j.src ? j.token(d) : d/8;
    const int id=j.src ? j.expert(d) : j.p.r.ids[d];
    const auto* r=j.src ? &j.record(id) : pack::directory_entry(l.base,id,l.clusters,j.p.r.bytes);
    if (!r) return; // decode plan reports a malformed route
    if (!j.src) for (int i=t*8;i<d;++i) {
        const auto* prev=pack::directory_entry(l.base,j.p.r.ids[i],l.clusters,j.p.r.bytes);
        if (!prev || prev->gu_cluster==r->gu_cluster) return;
    }
    if constexpr (Fast) if (j.src) {
        // Host already checked the permutation. Elect by original slot, not sorted hit.
        if (!threadIdx.x) {
            int owner=-1;
            for (int slot=0;slot<8;++slot) {
                int h=j.inverse[t*8+slot];
                if (unsigned(h)>=unsigned(j.p.hits) || j.token(h)!=t ||
                    unsigned(j.expert(h))>=256 || j.record(j.expert(h)).gu_cluster>=l.clusters) {
                    j.fault(v42::owner,d,false,0.f); owner=d; break;
                }
                if (owner<0 && j.record(j.expert(h)).gu_cluster==r->gu_cluster) owner=h;
            }
            if (owner<0) { j.fault(v42::owner,d,false,0.f); owner=d; }
            const_cast<int32_t*>(j.p.r.tok)[d]=owner;
            if (owner==d) atomicAdd(&j.p.hdr->generation,1u);
            sm[0]=float(owner);
        }
        __syncthreads();
        const bool other=int(sm[0])!=d;
        __syncthreads();
        if (other) return;
    }
    bool invalid=false;
    #pragma unroll 1
    for (int a=threadIdx.x;a<2048;a+=128) {
        const float f=j.p.x[t*2048+a];
        invalid|=(__float_as_uint(f)&0x7fffffff)>=0x7f800000;
        sm[a]=j.finite(f,v42::input,t,false);
    }
    __syncthreads();
    if (j.src ? j.inverse[t*8]==d : !(d&7)) j.rotate<2048>(sm,sm+2048,j.p.rot+t*1024,t,invalid);
    __syncthreads();
    float* z=j.p.z+32*(j.src ? d : t*l.clusters+r->gu_cluster);
    const float* inv=reinterpret_cast<const float*>(l.base+pack::inv_offset);
    if constexpr (Fast) {
        for (int a=threadIdx.x;a<2048;a+=128) sm[a]=__fmul_rn(sm[a],inv[a]);
        __syncthreads();
    }
    v2::rank32<false,Fast>(l,r->gu_cluster,sm,inv,z,reinterpret_cast<word*>(sm+2048),false);
}
__global__ void __launch_bounds__(128,8) mih5_v3_prepare(Job j) {
    __shared__ __align__(16) float sm[2048+512];
    prepare_body<false>(j,sm);
}
template<bool Fast> M5_INLINE void activate_body(Job j,float* sm) {
    if (!j.src && !j.p.ready()) return;
    const int h=blockIdx.x;
    const float* gu=j.p.out+j.dst(h)*2048;
    bool invalid=false;
    #pragma unroll 1
    for (int r=threadIdx.x;r<512;r+=128) {
        const float f=pack::swiglu(gu[r],gu[r+512]);
        invalid|=(__float_as_uint(f)&0x7fffffff)>=0x7f800000;
        sm[r]=j.finite(f,v42::swiglu,h,true);
    }
    __syncthreads();
    float* out=j.p.down+h*288;
    j.rotate<512>(sm,sm+512,out,h,invalid);
    __syncthreads();
    v2::rank32<true,Fast>(j.p.layer,j.record(j.expert(h)).down_cluster,sm,nullptr,
                     out+256,reinterpret_cast<word*>(sm+512),false);
}

#if defined(__CUDACC__) && !defined(__clang__)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define M5_LIMIT(n) __maxnreg__(n)
#define M5_V3_ACT_LIMIT 28
#else
#define M5_LIMIT(n) __maxnreg__(n)
#define M5_V3_ACT_LIMIT 25
#endif
#else
#define M5_LIMIT(n) __launch_bounds__(128,8)
#endif
__global__ void M5_LIMIT(M5_V3_ACT_LIMIT) mih5_v3_activate(Job j) {
    __shared__ __align__(16) float sm[512+512];
    activate_body<false>(j,sm);
}

// The stride doubles down the tree. Leaves are visited in 5-bit reverse
// order. This is the lane-zero result of sum32 with separate RN products.
template<int Stride=1>
M5_INLINE float rank_tree(const volatile float* c,const volatile float* z,unsigned row,unsigned bit=0) {
    if constexpr (Stride==32) {
        // Keep the XOR beside the load. Hoisting all 32 addresses at once
        // extends their lives across both halves of the reduction.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        unsigned at;
        asm volatile("xor.b32 %0, %1, %2;" : "=r"(at) : "r"(row), "r"(bit));
        return __fmul_rn(c[at],z[bit]);
#else
        return __fmul_rn(c[bit^row],z[bit]);
#endif
    }
    else {
        const float left=rank_tree<2*Stride>(c,z,row,bit);
        const float right=rank_tree<2*Stride>(c,z,row,bit+Stride);
        return __fadd_rn(left,right);
    }
}

// Input planes for one warp are [uint4 index][16 rows][4 components].
// Rotate the bit for pair j+8*k onto bit i of byte k, for all four k.
template<int B>
M5_INLINE word unpack4(const word* raw,int row,int sub,int j) {
    word z=0;
    #pragma unroll
    for (int i=0;i<B;++i) {
        const int ix=sub*B+i;
        const word x=raw[(ix>>2)*64+row*4+(ix&3)];
        word y;
        asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(y) : "r"(x),"r"((j-i)&31));
        asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(z) : "r"(y),"r"(z),"r"(0x01010101u<<i));
    }
    return z;
}
M5_INLINE word index8(word z,int k) {
    word i;
    asm("bfe.u32 %0, %1, %2, 8;" : "=r"(i) : "r"(z),"r"(k*8));
    return i;
}
struct Frag { float x,y,z,w; };
M5_INLINE void mma(Frag& c,word a0,word a1,word a2,word a3,word b0,word b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
M5_INLINE void scaled(Frag& s,Frag a,float lo,float hi) {
    s.x=__fmaf_rn(lo,a.x,s.x); s.y=__fmaf_rn(lo,a.y,s.y);
    s.z=__fmaf_rn(hi,a.z,s.z); s.w=__fmaf_rn(hi,a.w,s.w);
}
M5_INLINE void partial(float* out,int row,int hit,Frag c) {
    float* r=out+hit*68+row;
    r[0]=c.x; r[68]=c.y; r[8]=c.z; r[76]=c.w;
}

template<int B,int Tile,bool D>
M5_INLINE void tensor_residual(Job j,Segment seg,const uint8_t* f,int row,word* sm) {
    constexpr int n=D ? 512 : 2048;
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5, g=lane>>2,t=lane&3;
    const int r=row+16*warp;
    word* raw=sm+warp*320;
    word* panel=sm+1280;
    word* book=panel+Tile*128;
    if (threadIdx.x<(1u<<B))
        book[threadIdx.x]=reinterpret_cast<const word*>(j.p.layer.base+pack::book_offset(D,B))[threadIdx.x];
    const auto* planes=reinterpret_cast<const uint4*>(f+pack::planes(D));
    const auto* scale=reinterpret_cast<const uint16_t*>(f+pack::res_scale(D));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    volatile float* carry=reinterpret_cast<float*>(book+32)+threadIdx.x;
    Frag s1{};
    for (int o=0;o<4;++o) carry[o*128]=0.f;
#else
    Frag s0{},s1{};
#endif
    #pragma unroll 1
    for (int a=0;a<n/256;++a) {
        __syncthreads();
        #pragma unroll 1
        for (int i=lane;i<16*B;i+=32) {
            const int v=i>>4, rr=i&15;
            reinterpret_cast<uint4*>(raw)[i]=planes[((r+rr)*(n/256)+a)*B+v];
        }
        // [panel][k16][half8][hit][t]. Zero every missing column.
        #pragma unroll 1
        for (int i=threadIdx.x;i<Tile*32;i+=128) {
            // Eight adjacent uint4 writes cover all banks in one transaction.
            const int h=(i>>8)*8+(i&7), k=(i&255)>>3;
            uint4 values{};
            if (h<seg.count)
                values=reinterpret_cast<const uint4*>(j.operand<D>(seg.first+h))[a*32+k];
            reinterpret_cast<uint4*>(panel)[i]=values;
        }
        __syncthreads();
        #pragma unroll 1
        for (int u=0;u<2;++u) {
            Frag p0{},p1{};
            #pragma unroll 1
            for (int sub=2*u;sub<2*u+2;++sub) {
                const word i0=unpack4<B>(raw,g,sub,t), i1=unpack4<B>(raw,g+8,sub,t);
                const word i2=unpack4<B>(raw,g,sub,t+4), i3=unpack4<B>(raw,g+8,sub,t+4);
                #pragma unroll 1
                for (int k=0;k<4;++k) {
                    const word a0=book[index8(i0,k)], a1=book[index8(i1,k)];
                    const word a2=book[index8(i2,k)], a3=book[index8(i3,k)];
                    const word* b=panel+(4*sub+k)*64+lane;
                    mma(p0,a0,a1,a2,a3,b[0],b[32]);
                    if constexpr (Tile==16) mma(p1,a0,a1,a2,a3,b[1024],b[1056]);
                }
            }
            const int idx=(r+g)*(n/128)+2*a+u;
            const float lo=j.scale(scale[idx],r+g,D),hi=j.scale(scale[idx+8*(n/128)],r+g+8,D);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            carry[0]=__fmaf_rn(lo,p0.x,carry[0]); carry[128]=__fmaf_rn(lo,p0.y,carry[128]);
            carry[256]=__fmaf_rn(hi,p0.z,carry[256]); carry[384]=__fmaf_rn(hi,p0.w,carry[384]);
            if constexpr (Tile==16) scaled(s1,p1,lo,hi);
#else
            scaled(s0,p0,lo,hi);
            if constexpr (Tile==16) scaled(s1,p1,lo,hi);
#endif
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    Frag s0{carry[0],carry[128],carry[256],carry[384]};
#endif
    partial(reinterpret_cast<float*>(sm),16*warp+g,t*2,s0);
    if constexpr (Tile==16) partial(reinterpret_cast<float*>(sm),16*warp+g,8+t*2,s1);
}

template<int Tile,bool D>
M5_INLINE void tensor(Job j,Segment seg,pack::Expert rec,const uint8_t* f,int row,word* sm) {
    switch (rec.tier) {
    case 0: tensor_residual<2,Tile,D>(j,seg,f,row,sm); break;
    case 1: tensor_residual<3,Tile,D>(j,seg,f,row,sm); break;
    case 2: tensor_residual<4,Tile,D>(j,seg,f,row,sm); break;
    default:tensor_residual<5,Tile,D>(j,seg,f,row,sm); break;
    }
    __syncthreads();
    float* res=reinterpret_cast<float*>(sm);
    float* coeff=res+Tile*68;
    float* z=coeff+64*32;
    const int lane=threadIdx.x&31;
    const auto* sc=reinterpret_cast<const uint16_t*>(f+pack::coeff_scale(D));
    #pragma unroll 1
    for (int i=threadIdx.x;i<64*32;i+=128) {
        const int r=i/32;
        coeff[i^ (r&31)]=__fmul_rn(j.scale(sc[row+r],row+r,D),float(reinterpret_cast<const int8_t*>(f)[row*32+i]));
    }
    for (int i=threadIdx.x;i<seg.count*32;i+=128) {
        const int h=seg.first+i/32;
        z[i]=(D ? j.p.down+h*288+256 : j.gu_rank(h,j.late_cluster(seg.first)))[lane];
    }
    __syncthreads();
    #pragma unroll 1
    for (int i=threadIdx.x;i<seg.count*64;i+=128) {
        const int r=i&63,h=i/64;
        const float rank=rank_tree(coeff+r*32,z+h*32,lane);
        j.p.out[j.dst(seg.first+h)*2048+row+r]=j.finish<D>(rank,res[h*68+r],seg.first+h);
    }
}

template<int B>
M5_INLINE word thin_pair(const word* w,const word* book,int lane) {
    word z=0;
    #pragma unroll
    for (int i=0;i<B;++i) {
        word mask;
        asm("bfe.s32 %0, %1, %2, 1;" : "=r"(mask) : "r"(w[i]),"r"(lane));
        asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(z) : "r"(mask),"r"(z),"r"(1u<<i));
    }
    return book[z];
}
M5_INLINE float thin_dot(word a,word b,word x,word y) {
    word p;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(p) : "r"(a),"r"(x));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(b),"r"(y),"r"(p));
    return __fadd_rn(fp(uint16_t(p)),fp(uint16_t(p>>16)));
}
template<int B,bool D>
M5_INLINE void thin_rows(Job j,Segment seg,const uint8_t* f,int row,word* sm) {
    constexpr int n=D ? 512 : 2048;
    const int w=threadIdx.x>>5,lane=threadIdx.x&31;
    word* book=sm+n;
    word* raw=book+32+w*160;
    if (threadIdx.x<(1u<<B))
        book[threadIdx.x]=reinterpret_cast<const word*>(j.p.layer.base+pack::book_offset(D,B))[threadIdx.x];
    for (int a=threadIdx.x;a<seg.count*n/2;a+=128)
        sm[a]=j.operand<D>(seg.first+a/(n/2))[a%(n/2)];
    __syncthreads();
    #pragma unroll 1
    for (int r=row+w;r<row+32;r+=4) {
        v2::stage_words(reinterpret_cast<const word*>(f+pack::planes(D))+r*(n/64)*B,
                        raw,(n/64)*B,false);
        float s0=0,s1=0;
        #pragma unroll 1
        for (int u=0;u<n/128;++u) {
            const word a=thin_pair<B>(raw+(2*u)*B,book,lane);
            const word b=thin_pair<B>(raw+(2*u+1)*B,book,lane);
            const float sc=j.scale(reinterpret_cast<const uint16_t*>(f+pack::res_scale(D))[r*(n/128)+u],r,D);
            const auto* x=sm+u*64+lane;
            s0=__fmaf_rn(sc,thin_dot(a,b,x[0],x[32]),s0);
            if (seg.count==2) s1=__fmaf_rn(sc,thin_dot(a,b,x[n/2],x[n/2+32]),s1);
        }
        const float c=__fmul_rn(j.scale(reinterpret_cast<const uint16_t*>(f+pack::coeff_scale(D))[r],r,D),
                                float(reinterpret_cast<const int8_t*>(f)[r*32+lane]));
        for (int i=0;i<seg.count;++i) {
            const int h=seg.first+i;
            const float* z=D ? j.p.down+h*288+256 : j.gu_rank(h,j.record(seg.group).gu_cluster);
            const float y=__fadd_rn(sum32(__fmul_rn(c,z[lane])),sum32(i ? s1 : s0));
            if (!lane) j.p.out[j.dst(h)*2048+r]=j.finite(y,v42::final_sum,h,D);
        }
    }
}
template<bool D>
M5_INLINE void thin_job(Job j,Segment seg,pack::Expert rec,const uint8_t* f,int row,word* sm) {
    switch (rec.tier) {
    case 0: thin_rows<2,D>(j,seg,f,row,sm); break;
    case 1: thin_rows<3,D>(j,seg,f,row,sm); break;
    case 2: thin_rows<4,D>(j,seg,f,row,sm); break;
    default:thin_rows<5,D>(j,seg,f,row,sm); break;
    }
}

// Each CTA sees one segment, family and tier. Hybrid issues two 32-row
// thin subjobs in place of a 64-row tensor job. No mixed warp barriers.
template<int Mode,bool D>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ void M5_LIMIT((Mode==thin ? (D ? 47 : 48) : Mode==hybrid && D ? 63 : 64))
#else
__global__ void M5_LIMIT((Mode==thin ? 48 : Mode==tc16 ? (D ? 62 : 64) : Mode==hybrid ? 56 : 55))
#endif
mih5_v3_project(Job j) {
    if (!j.src && !j.p.ready()) return;
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int words=Mode==tc16 ? 3872 : Mode==thin ? 2720 : 2848;
#else
    constexpr int words=Mode==tc16 ? 3648 : Mode==thin ? 2720 : 2848;
#endif
    __shared__ __align__(16) word sm[words];
    constexpr int stride=Mode==thin ? 32 : 64;
    constexpr int jobs=(D ? 2048 : 1024)/stride;
    const unsigned total=jobs*j.p.hdr->count;
    #pragma unroll 1
    for (unsigned i=blockIdx.x;i<total;i+=gridDim.x) {
        const auto seg=j.p.segments[i/jobs];
        const auto rec=j.record(seg.group);
        const auto* f=j.p.layer.base+rec.rel_offset+pack::family_offset(D,rec.tier+2);
        const int row=(i%jobs)*stride;
        if constexpr (Mode==thin) thin_job<D>(j,seg,rec,f,row,sm);
        else if (Mode==hybrid && seg.arrivals) {
            thin_job<D>(j,seg,rec,f,row,sm);
            __syncthreads();
            thin_job<D>(j,seg,rec,f,row+32,sm);
        } else if (Mode==tc16 && seg.count>8) tensor<16,D>(j,seg,rec,f,row,sm);
        else tensor<8,D>(j,seg,rec,f,row,sm);
        __syncthreads();
    }
}
#include "mih5_v4.cuh"

template<int Mode>
int run(Job& j,cudaStream_t cs,int groups,int workers,int gu_workers=0) {
    constexpr int gu=Mode==thin ? 32 : 16;
    const int cap=gu_workers ? gu_workers : workers;
    const int bg=gu*groups<cap ? gu*groups : cap;
    const int bd=2*gu*groups<4*workers ? 2*gu*groups : 4*workers;
    mih5_v3_prepare<<<j.p.hits+int(!j.src),128,0,cs>>>(j);
    if (cudaPeekAtLastError()!=cudaSuccess) return -2;
    mih5_v3_project<Mode,false><<<bg,128,0,cs>>>(j);
    if (cudaPeekAtLastError()!=cudaSuccess) return -3;
    mih5_v3_activate<<<j.p.hits,128,0,cs>>>(j);
    if (cudaPeekAtLastError()!=cudaSuccess) return -4;
    mih5_v3_project<Mode,true><<<bd,128,0,cs>>>(j);
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -5;
}

__global__ void mih5_v3_probe(const word* words,int b,const float* c,const float* z,
                              word* ids,float* rank,bool grouped) {
    __shared__ __align__(16) word raw[128];
    __shared__ __align__(16) float packed[64+32];
    const int lane=threadIdx.x;
    if (lane<unsigned(b)) raw[(lane>>2)*64+(lane&3)]=words[lane];
    __syncthreads();
    if (lane<8) {
        word v=b==2 ? unpack4<2>(raw,0,0,lane) : b==3 ? unpack4<3>(raw,0,0,lane) :
               b==4 ? unpack4<4>(raw,0,0,lane) : unpack4<5>(raw,0,0,lane);
        if (grouped) {
            ids[lane]=byte4<0>(v); ids[lane+8]=byte4<1>(v);
            ids[lane+16]=byte4<2>(v); ids[lane+24]=byte4<3>(v);
        } else for (int k=0;k<4;++k) ids[k*8+lane]=index8(v,k);
    }
    if (grouped) {
        packed[(lane&7)*8+lane/8]=c[lane];
        packed[64+(lane&7)*4+lane/8]=z[lane];
        __syncwarp();
        if (!lane) rank[2]=rank_vector<1>(packed,packed+64);
    }
    float s=sum32(__fmul_rn(c[lane],z[lane]));
    if (!lane) { rank[0]=s; rank[1]=rank_tree(c,z,0); }
}
// Compare both rank accumulations before residual or activation rounding.
__global__ void __launch_bounds__(128,8) mih5_v4_basis_probe(LayerView layer,const float* x,float* dst) {
    __shared__ __align__(16) float sm[2048+512];
    auto* scratch=reinterpret_cast<word*>(sm+2048);
    const int c=int(blockIdx.x)/2;
    const auto* inv=reinterpret_cast<const float*>(layer.base+pack::inv_offset);
    dst+=64*blockIdx.x;
    for (int k=threadIdx.x;k<2048;k+=128) sm[k]=x[k];
    __syncthreads();
    if (blockIdx.x&1) {
        v2::rank32<true>(layer,c,sm,nullptr,dst,scratch,false);
        __syncthreads();
        v2::rank32<true,true>(layer,c,sm,nullptr,dst+32,scratch,false);
    } else {
        v2::rank32<false>(layer,c,sm,inv,dst,scratch,false);
        __syncthreads();
        for (int k=threadIdx.x;k<2048;k+=128) sm[k]=__fmul_rn(sm[k],inv[k]);
        __syncthreads();
        v2::rank32<false,true>(layer,c,sm,nullptr,dst+32,scratch,false);
    }
}
#undef M5_INLINE
} // namespace

int probe_basis(LayerView l,const float* x,float* dst,void* stream) {
    if (!options().approx || !l.base || !x || !dst || (l.clusters!=8 && l.clusters!=16)) return -1;
    mih5_v4_basis_probe<<<2*l.clusters,128,0,static_cast<cudaStream_t>(stream)>>>(l,x,dst);
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -2;
}

int probe(const word* w,int b,const float* c,const float* z,word* ids,float* rank,void* stream,bool grouped) {
    if (!options().approx || !w || !ids || !rank || !c || !z || b<2 || b>5) return -1;
    mih5_v3_probe<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(w,b,c,z,ids,rank,grouped);
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -2;
}

// The planner is external. Keep the 77 kernel instantiations and the narrow ABI.
int forest_panels(LayerView layer,Routes r,int tokens,int cap,const float* x,void* scratch,
                  size_t bytes,float* out,void* stream,int workers,int gu_workers) {
    if (!options().approx || tokens<1 || tokens>cap || cap>512 || !layer.base ||
        (layer.clusters!=8 && layer.clusters!=16) || !r.flight || !r.error ||
        workers<1 || workers>4096 || gu_workers<0 || gu_workers>4096 ||
        !scratch || (uintptr_t(scratch)&255u) || bytes<decode_bytes(cap,layer.clusters,true) ||
        !v2::disjoint(scratch,bytes,x,size_t(tokens)*8192) ||
        !v2::disjoint(scratch,bytes,out,size_t(tokens)*65536) ||
        !v2::disjoint(x,size_t(tokens)*8192,out,size_t(tokens)*65536)) return -1;
    auto* hdr=static_cast<Header*>(scratch);
    auto* seg=reinterpret_cast<Segment*>(hdr+1);
    float* rot=reinterpret_cast<float*>(seg+8*cap);
    float* z=rot+cap*1024;
    Job j{{layer,r,hdr,seg,x,rot,z,z+cap*layer.clusters*32,out,tokens*8,false},
          nullptr,nullptr,tc16,nullptr,nullptr};
    if (options().scaled) j.factors=j.p.down+288*8*cap;
    auto cs=static_cast<cudaStream_t>(stream);
    const auto& o=v4::options();
    const int slots=o.compact ? o.raw_slots : 0;
    if (o.fast_rank) mih5_v4_prepare<<<j.p.hits,128,0,cs>>>(j);
    else mih5_v3_prepare<<<j.p.hits,128,0,cs>>>(j);
    if (cudaPeekAtLastError()!=cudaSuccess ||
        family4<false>(j,cs,j.p.hits,workers,nullptr,gu_workers,slots)) return -2;
    if (o.fast_rank) mih5_v4_activate<<<j.p.hits,128,0,cs>>>(j);
    else mih5_v3_activate<<<j.p.hits,128,0,cs>>>(j);
    if (cudaPeekAtLastError()!=cudaSuccess ||
        family4<true>(j,cs,j.p.hits,workers,nullptr,gu_workers,slots)) return -3;
    return 0;
}

int decode(LayerView layer,Routes r,int tokens,const float* x,void* scratch,size_t bytes,
           float* out,void* stream,int workers,int mode,word* trace,int gu_workers,bool reference_layout,bool unscaled_control) {
    if (!options().approx || !layer.base || (layer.clusters!=8 && layer.clusters!=16) ||
        !r.ptr || !r.start || !r.count || !r.ids || !r.dst || !r.tok || !r.pool || !r.error ||
        (!r.step && !r.flight) || !r.bytes || r.layer>=40 || tokens<1 || tokens>v2::batch_rows ||
        (tokens>32 && (!r.flight || (mode!=tc8 && mode!=tc16))) ||
        (r.flight && (uintptr_t(r.flight)&15)) || gu_workers<0 || gu_workers>4096 ||
        workers<1 || workers>4096 ||
        bytes<decode_bytes(tokens,layer.clusters,options().scaled) ||
        !v2::disjoint(scratch,bytes,x,size_t(tokens)*8192) ||
        !v2::disjoint(scratch,bytes,out,size_t(tokens)*8*8192) ||
        !v2::disjoint(x,size_t(tokens)*8192,out,size_t(tokens)*8*8192)) return -1;
    if (options().scaled && (mode==thin || mode==hybrid)) mode=tc8;
    const int hits=tokens*8;
    auto* hdr=reinterpret_cast<Header*>((uintptr_t(scratch)+15)&~uintptr_t(15));
    auto* seg=reinterpret_cast<Segment*>(hdr+1);
    float* rot=reinterpret_cast<float*>(seg+hits);
    float* z=rot+tokens*1024;
    Job j{{layer,r,hdr,seg,x,rot,z,z+tokens*layer.clusters*32,out,hits,false},
          nullptr,nullptr,mode,trace,nullptr};
    if (options().scaled && !unscaled_control) j.factors=j.p.down+288*hits;
    auto cs=static_cast<cudaStream_t>(stream);
    if ((mode==tc8 || mode==tc16) && v4::options().project()) return run4(j,cs,hits,workers,nullptr,gu_workers,reference_layout);
    switch (mode) {
    case tc16: return run<tc16>(j,cs,hits,workers,gu_workers);
    case tc8: return run<tc8>(j,cs,hits,workers,gu_workers);
    case thin: return run<thin>(j,cs,hits,workers,gu_workers);
    case hybrid: return run<hybrid>(j,cs,hits,workers,gu_workers);
    default: return -1;
    }
}
int prefill(LayerView layer,const Stripe& host,void* dev,size_t bytes,
            const float* x,float* out,void* stream,int tile,bool reference_layout,bool unscaled_control) {
    const int hits=host.hits,n=hits/8;
    if (!options().approx || !layer.base || (layer.clusters!=8 && layer.clusters!=16) ||
        hits<8 || hits>16384 || (hits%8) || host.groups<1 || host.groups>hits ||
        (tile!=8 && tile!=16 && tile!=32) || (tile==8 && host.wide) ||
        (tile!=32 && host.bins[2]) || (tile==32 && !v4::options().tc32) ||
        host.bins[0]+host.bins[1]+host.bins[2]!=host.groups || (uintptr_t(dev)&15) ||
        bytes<stripe_bytes(n,v4::options().fast_rank,options().scaled) || !v2::disjoint(dev,bytes,x,n*8192) ||
        !v2::disjoint(dev,bytes,out,output_bytes(n)) ||
        !v2::disjoint(x,n*8192,out,output_bytes(n))) return -1;
    auto* hdr=static_cast<Header*>(dev);
    auto* src=reinterpret_cast<int32_t*>(hdr+1);
    auto* seg=reinterpret_cast<Segment*>(src+hits*2);
    float* rot=reinterpret_cast<float*>(seg+hits);
    float* z=rot+1024*n;
    Job j{{layer,{},hdr,seg,x,rot,z,z+32*hits,out,hits,false},src,src+hits,tile,nullptr,nullptr};
    // Optional trailer belongs to this prefill stripe only. Legacy callers
    // providing exactly stripe_bytes retain the original descriptor contract.
    if (bytes>=stripe_bytes(n,v4::options().fast_rank,options().scaled)+8)
        j.p.r.error=reinterpret_cast<word*>(static_cast<char*>(dev)+bytes-8);
    if (options().scaled && !unscaled_control) j.factors=j.p.down+288*hits+(v4::options().fast_rank ? hits : 0);
    auto cs=static_cast<cudaStream_t>(stream);
    if (tile==32 || v4::options().project())
        return run4(j,cs,host.groups,16*host.groups,tile==32 ? host.bins : nullptr,0,reference_layout);
    return host.wide ? run<tc16>(j,cs,host.groups,16*host.groups)
                     : run<tc8>(j,cs,host.groups,16*host.groups);
}
} // namespace haro::kernels::mih5::v3

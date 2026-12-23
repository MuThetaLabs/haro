// SPDX-License-Identifier: Apache-2.0
#include "haro/wire/packet_kernels.cuh"
#include "haro/wire/hpx_crc.cuh"
namespace haro::wire {
using U=U32;
using B=Byte;
constexpr U mask=0xffffffffu, limit=131072, vocab=248320;
#define FUSED __device__ __forceinline__
FUSED U load16(const B* p) {return U(p[0]) | U(p[1])<<8;}
FUSED U load32(const B* p) {return load16(p) | (load16(p+2)<<16);}
FUSED void store16(B* p,U v) {p[0]=B(v);p[1]=B(v>>8);}
FUSED U group_size(U b){return 4*b+2*(b!=16);}
FUSED bool valid(PageSpec p) {
    return p.epoch && p.advisory<=1 && ((p.bits==16 && p.groups==64) ||
            ((p.bits==3 || p.bits==4) && p.groups==2048));
}
FUSED U header_crc(const B* frame,U length) {
    U c=~0u;
    #pragma unroll 1
    for(U i=0;i<length+28;++i) {
        c ^= frame[i<28?i:i+4];
        #pragma unroll
        for(int bit=0;bit<8;++bit) c=(c>>1)^(0xedb88320u & (0u-(c&1u)));
    }
    return ~c;
}
FUSED U lane_code(const B* p,U b,U l) {
    if(b==16) return load16(p+l*2);
    if(b==4) return (p[2+(l&15)]>>(l>=16?4:0))&15;
    U x=0;
    #pragma unroll
    for(U i=0;i<3;++i) x|=((load32(p+2+4*i)>>l)&1u)<<i;
    return x;
}
FUSED U minimum(U x) {
    #pragma unroll
    for(U delta=16;delta;delta>>=1) x=min(x,__shfl_xor_sync(mask,x,delta));
    return x;
}
FUSED U mode_for(PageSpec p,U w) {
    if(p.advisory) return 2;
    const U bytes=32+p.groups*(4*w+(p.bits==16?2:3));
    return U(bytes<p.groups*group_size(p.bits));
}
FUSED U width_for(PageSpec p,U m,U span) {return m==2?p.bits-1:m?span:p.bits;}
FUSED U offset(PageSpec p,U m) {
    return p.groups*(2*(p.bits!=16)+(m==1)*(1+(p.bits==16)));
}
extern "C" __global__ void haro_span(const B* raw,PageSpec p,U* scratch) {
    const U g=(blockIdx.x*128+threadIdx.x)>>5,l=threadIdx.x&31;
    if(blockDim.x!=128 || !valid(p)) {if(!threadIdx.x) atomicOr(scratch+1,1u);return;}
    if(g>=p.groups) return;
    const B* t=raw+g*group_size(p.bits);
    const U x=lane_code(t,p.bits,l);
    const U bad=p.bits!=16 ? load16(t)>=0x7c00 : p.advisory && (x&0x7f80)==0x7f80;
    const U any=__ballot_sync(mask,bad),lo=minimum(x);
    U w=32-__clz(x-lo);
    #pragma unroll
    for(U d=16;d;d>>=1) w=max(w,__shfl_xor_sync(mask,w,d));
    if(!l) {
        atomicMax(scratch,w);
        if(any) atomicOr(scratch+1,1u);
    }
}
extern "C" __global__ void haro_pack_page(const B* raw,PageSpec p,const U* scratch,B* frame) {
    const U i=blockIdx.x*128+threadIdx.x,g=i>>5,l=i&31;
    if(blockDim.x!=128 || !valid(p) || scratch[1] || g>=p.groups) return;
    const U b=p.bits, n=p.groups, m=mode_for(p,scratch[0]),w=width_for(p,m,scratch[0]);
    const B* t=raw+g*group_size(b);
    B* body=frame+32;
    if(!m) {
        for(U j=l;j<group_size(b);j+=32) body[g*group_size(b)+j]=t[j];
        return;
    }
    U x=lane_code(t,b,l);
    if(!l && b!=16) store16(body+g*2,load16(t));
    if(m==1) {
        U lo=minimum(x);
        if(!l) {
            if(b==16) store16(body+g*2,lo);
            else body[2*n+g]=B(lo);
        }
        x-=lo;
    } else {
        U y=__shfl_xor_sync(mask,x,1), cell=b==16?128:1u<<b;
        U increment=(!(l&1) && (x&1) && (((x>>1)^y)&1) && (x&(cell-1))!=cell-1);
        x=(x>>1)+increment;
    }
    U plane=0;
    #pragma unroll 1
    for(U bit=0;bit<w;++bit) {
        U ballot=__ballot_sync(mask,(x>>bit)&1);
        if(l==bit) plane=ballot;
    }
    if(l<w) reinterpret_cast<U*>(body+offset(p,m))[g*w+l]=plane;
}
// The one-thread ABI is retained for older callers. Use a full warp or the batch entry.
FUSED U page_crc(const B* f,U length) {
    U c=hpx::lane_crc(reinterpret_cast<const U*>(f),7+(length>>2),threadIdx.x&31);
    #pragma unroll
    for(int d=16;d;d>>=1)c^=__shfl_xor_sync(mask,c,d);
    return ~c;
}
FUSED bool framed(const B* f,U size,PageSpec p) {
    if(!f || (reinterpret_cast<unsigned long long>(f)&3u) || size<32 || !valid(p))return false;
    const U* a=reinterpret_cast<const U*>(f);
    U m=f[5],w=f[6];
    return a[0]==0x31585048u && f[4]==p.bits && !f[7] && a[2]==p.owner && a[3]==p.epoch &&
       a[4]==p.page && a[5]==p.groups && w<=p.bits && m<=2 && (m==2)==bool(p.advisory) &&
       (m!=0 || w==p.bits) && (m!=2 || w+1==p.bits) && (m!=1 || mode_for(p,w)==1) &&
       a[6]==size-32 && a[6]==(m?offset(p,m)+p.groups*4*w:p.groups*group_size(p.bits));
}
extern "C" __global__ void haro_seal_page(B* frame,PageSpec p,const U* scratch) {
    if(blockIdx.x || threadIdx.x>=32)return;
    U* hdr=reinterpret_cast<U*>(frame);
    if(!valid(p) || scratch[1] || scratch[0]>p.bits){if(!threadIdx.x)hdr[0]=0;return;}
    const U m=mode_for(p,scratch[0]),w=width_for(p,m,scratch[0]);
    const U n=m?offset(p,m)+p.groups*w*4:p.groups*group_size(p.bits);
    if(!threadIdx.x){
        hdr[0]=0x31585048u;hdr[1]=p.bits|(m<<8)|(w<<16);
        hdr[2]=p.owner;hdr[3]=p.epoch;hdr[4]=p.page;hdr[5]=p.groups;hdr[6]=n;
    }
    if(blockDim.x<32){if(!threadIdx.x)hdr[7]=header_crc(frame,n);return;}
    __syncwarp(mask);
    const U c=page_crc(frame,n);
    if(!threadIdx.x)hdr[7]=c;
}
extern "C" __global__ void haro_check_page(const B* f,U size,PageSpec p,U* err) {
    if(blockIdx.x || threadIdx.x>=32)return;
    if(!framed(f,size,p)){if(!threadIdx.x)*err=1;return;}
    const U c=blockDim.x<32 ? (threadIdx.x?0:header_crc(f,size-32)) : page_crc(f,size-32);
    if(!threadIdx.x && c!=load32(f+28))*err=1;
}
extern "C" __global__ void haro_check_pages(const PageJob* jobs,U n,U* status){
    const U i=blockIdx.x*4+(threadIdx.x>>5);
    if(i>=n || blockDim.x!=128)return;
    const auto& j=jobs[i];
    const B* f=j.frame;
    U* e=status+3*i;
    bool ok=framed(f,j.size,j.spec);
    if(ok)ok=f[5]?(j.dst && j.float_count>=32*j.spec.groups):
                    (j.raw && j.raw_bytes>=group_size(j.spec.bits)*j.spec.groups);
    if(ok)ok=page_crc(f,j.size-32)==load32(f+28);
    if(!(threadIdx.x&31)){e[0]=U(!ok);e[1]=0;e[2]=0;}
}
FUSED void expand(const B* f,PageSpec p,U* err,float* dst,B* raw) {
    const U g=(blockIdx.x*128+threadIdx.x)>>5,l=threadIdx.x&31;
    if(blockDim.x!=128 || !valid(p)) {if(!threadIdx.x) atomicOr(err,1u);return;}
    // err[0] is immutable throughout this launch. err[1] accumulates bad
    // groups and err[2] the observed width for the final host publication gate.
    if(err[0] || g>=p.groups) return;
    const B* body=f+32;
    U b=p.bits,w=f[6],m=f[5];
    if(!m) {
        U base=g*group_size(b);
        if(!l && b!=16 && load16(body+base)>=0x7c00) atomicOr(err+1,1u);
        for(U j=l;j<group_size(b);j+=32) raw[base+j]=body[base+j];
        return;
    }
    const U scale=b==16?0:load16(body+2*g);
    const U* src=reinterpret_cast<const U*>(body+offset(p,m))+w*g;
    const U bits=l<w?src[l]:0;
    U code=0;
    #pragma unroll 1
    for(U i=0;i<w;++i) code|=((__shfl_sync(mask,bits,i)>>l)&1)<<i;
    U bad=scale>=0x7c00;
    if(m==1) {
        const U zero=__ballot_sync(mask,code==0);
        bad|=!zero;
        if(!l && w && src[w-1]) atomicMax(err+2,w);
        code=hpx::plane_value(code,0,m,b==16?load16(body+2*g):body[2*p.groups+g]);
        bad|=code>=(1u<<b);
    } else {
        const U mate=__shfl_xor_sync(mask,code,1);
        code=hpx::plane_value(code,mate&l,m,0);
        bad|=b==16 && (code&0x7f80)==0x7f80;
    }
    const U errors=__ballot_sync(mask,bad);
    if(!l && errors) atomicOr(err+1,1u);
    if(b==16) dst[g*32+l]=__uint_as_float(code<<16);
    else {
        const float d=scale<1024 ? __uint2float_rn(scale)*0x1p-24f : __uint_as_float((scale+112*1024)<<13);
        dst[g*32+l]=float(int(2*code)-int(b==3?7:16))*0.5f*d;
    }
}

extern "C" __global__ void haro_expand_page(const B* f,PageSpec p,U* err,float* dst,B* raw) {
    expand(f,p,err,dst,raw);
}
extern "C" __global__ void haro_expand_pages(const PageJob* jobs,U n,U* status) {
    const U i=blockIdx.y;
    if(i>=n)return;
    const auto& j=jobs[i];
    if(status[3*i])return;
    expand(j.frame,j.spec,status+3*i,j.dst,j.raw);
}
// The stream orders validation before expansion. Owner retains all input and
// scratch leases until completion and checks the three status words per page.
cudaError_t expand_batch(const PageJob* jobs,U n,U* status,cudaStream_t stream) {
    if(!jobs||!n||n>65535||!status)return cudaErrorInvalidValue;
    haro_check_pages<<<(n+3)/4,128,0,stream>>>(jobs,n,status);
    auto err=cudaGetLastError();
    if(err!=cudaSuccess)return err;
    haro_expand_pages<<<dim3(512,n),128,0,stream>>>(jobs,n,status);
    return cudaGetLastError();
}

FUSED bool shape(SlabSpec s) {
    return s.slots && s.slots<=32 && s.epoch && s.eos<vocab && s.k<=64 &&
        !(s.k&(s.k-1)) && (s.k?s.sequence<limit/s.k:s.sequence==0);
}
// One lane owns a slot. The guard reads only verified IDs. Any invalid lane
// prevents publication of the entire group, even if another slot reached EOS.
extern "C" __global__ void haro_guard_windows(const U* verified,const U* adds,U nwin,
        SlabSpec s,U* tape,U* lens,U* flags,U* start) {
    const U slot=threadIdx.x;
    if(blockIdx.x || slot>=32) return;
    if(!shape(s) || blockDim.x!=128 || !nwin || nwin>(s.k?s.k:limit)) {
        if(!slot) flags[0]=5;
        return;
    }
    if(slot>=s.slots) return;
    U n=lens[slot], why=flags[slot];
    start[slot]=n;
    if(why>3 || n>limit || (!why && n==limit) || (why && !n)) {flags[slot]=5;return;}
    U* ids=tape+slot*limit;
    #pragma unroll 1
    for(U j=0;j<nwin && !why;++j) {
        U row=j*s.slots+slot, count=adds[row];
        if(!count || count>8){why=5;break;}
        #pragma unroll 1
        for(U i=0;i<count && !why;++i) {
            U token=verified[row*8+i];
            if(token>=vocab || n>=limit){why=5;break;}
            ids[n++]=token;
            bool loop=n>=16;
            if(loop) {
                #pragma unroll 1
                for(U t=0;t<12;++t) loop &= ids[n-16+t]==ids[n-12+t];
            }
            why=token==s.eos?1:loop?2:n==limit?3:0;
        }
    }
    if(!why && (!s.k || nwin<s.k)) why=5;
    lens[slot]=n;
    flags[slot]=why;
}

extern "C" __global__ void haro_pack_slab(const U* tape,const U* lens,const U* flags,
                                         const U* start,SlabSpec s,U* slab) {
    U slot=blockIdx.x,i=threadIdx.x;
    if(!shape(s) || blockDim.x!=128 || gridDim.x!=s.slots) {
        if(!slot && !i) slab[0]=0;
        return;
    }
    const U capacity=s.k?s.k*8:limit, words=(18*capacity+31)/32;
    U* hdr=slab+slot*(8+words);
    U first=start[slot],end=lens[slot],n=end-first,why=flags[slot];
    if(why>3 || end>limit || end<first || n>capacity || (!n&&!why)) {
        if(!i) hdr[0]=0;
        return;
    }
    for(U j=i;j<words;j+=128) {
        const U t=j*32/18,shift=j*32%18;
        unsigned long long packed=0;
        #pragma unroll
        for(U z=0;z<3;++z) if(t+z<n)
            packed|=static_cast<unsigned long long>(tape[slot*limit+first+t+z])<<(18*z);
        hdr[8+j]=U(packed>>shift);
    }
    __syncthreads();
    if(!i) {
        hdr[0]=0x31524f48u;
        hdr[1]=18u|(slot<<8)|((n?why:4)<<16);
        hdr[2]=s.epoch;hdr[3]=s.sequence;hdr[4]=first;hdr[5]=n;
        hdr[6]=(18*n+7)/8;
        hdr[7]=header_crc(reinterpret_cast<B*>(hdr),hdr[6]);
    }
}
#undef FUSED
} // namespace haro::wire

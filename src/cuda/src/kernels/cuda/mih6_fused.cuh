// SPDX-License-Identifier: Apache-2.0
// Included after the original decoder so its packing and arithmetic are shared.
namespace {
namespace f6=::haro::ri556;
static_assert(sizeof(Plan)==459828 && extra_off==459832 && extra_off+sizeof(Extra)==480352);
static_assert(extra_off+sizeof(Extra)<=f6::header_offset && f6::job_offset+384*sizeof(f6::Job)<=plan_bytes);
struct Fold6 { const float *weights,*shared,*gates; float* out; };
__device__ __forceinline__ f6::Header* header6(Args a) {
    return reinterpret_cast<f6::Header*>(reinterpret_cast<uint8_t*>(a.plan)+f6::header_offset);
}
__device__ __forceinline__ f6::Job* jobs6(Args a) {
    return reinterpret_cast<f6::Job*>(header6(a)+1);
}
// The same warp owns the signed 128-vector before and after the butterfly.
__device__ __forceinline__ void butterfly556(Args a,const float* x,float* y,U id,U stage) {
    const U l=threadIdx.x&31;
    const U m=l<8?0xe46a0359u:l<16?0x42f85949u:l<24?0xa4c63bbbu:0x49f250a9u;
    float h[4];
    #pragma unroll
    for(int j=0;j<4;j++) {
        const float v=checked(x[4*l+j],a.latch,a.layer,id,stage);
        h[j]=(m>>(4*(l&7)+j))&1?-v:v;
    }
    __syncwarp();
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
            const float q=__shfl_xor_sync(~0u,v,d);
            v=l&d?q-v:v+q;
        }
        y[4*l+j]=checked(__fmul_rn(v,0.08838834764831844f),a.latch,a.layer,id,4);
    }
}
__device__ __forceinline__ f6::Tile* tile_table(Args a) {
    return reinterpret_cast<f6::Tile*>(reinterpret_cast<uint8_t*>(a.plan)+f6::tile_offset);
}
template<int Lo,bool Forest=false,bool Tile=false> __global__ __launch_bounds__(256,4) void mih6_ri556_plan(Args a,const R554_GRID ri554::Binding b,
        uint64_t generation,const int* ids,const float* input,U hits,bool approx,
        unsigned long long* traffic,float* final_out,U* trace) {
    static_assert(!(Tile && Forest));
    const U e=threadIdx.x;
    if(blockIdx.x) {
        const U t=(blockIdx.x-1)*8+e/32;
        butterfly556(a,input+128*t,a.input+128*t,t/16,2);
        // Even a rejected plan leaves no output from a previous replay.
        if(final_out)reinterpret_cast<float4*>(final_out)[t*32+(e&31)]=make_float4(0,0,0,0);
        return;
    }
    __shared__ U n[256],bad;
    auto* x=extra(a);
    auto* hd=Forest?reinterpret_cast<f6::Header*>(a.latch+64):header6(a);
    const U id=a.layer*256+e,epoch=b.map?b.map->epoch:0;
    n[e]=0;
    if(!e){bad=0;x->epoch=epoch;x->wave_count=0;}
    if(e<8)x->mask[e]=0;
    if(e<64)reinterpret_cast<U*>(hd)[e]=0;
    __syncthreads();
    if constexpr(Forest)if(!e)a.latch[16]=0;
    for(U h=e;h<hits;h+=256) {
        if constexpr(Forest)x->wave_hits[h]=0;
        const U j=ids[h];
        if(j>=256)atomicOr(&bad,1u);
        else atomicAdd(n+j,1u);
        for(U i=h&~7u;i<h;++i)if(ids[i]==ids[h])atomicOr(&bad,1u);
    }
    const auto d=a.directory[e];
    const auto bytes=a.length-28672;
    if(d.k<Lo || d.k>Lo+3 || d.flags || d.generator || d.cluster!=255 ||
       d.bytes!=49152u+196608u*d.k || (d.offset&255) || d.offset<167936 ||
       d.offset>bytes || d.bytes>bytes-d.offset)atomicOr(&bad,2u);
    const auto ptr=b.map?ri554::resolve6<Lo>(b,a.length,generation,id,d,epoch):
                        uint64_t(uintptr_t(a.file))+d.offset;
    if(!ptr || (ptr&255))atomicOr(&bad,16u);
    __syncthreads();
    if(bad) {
        if(!e)atomicOr(a.latch,bad);
        for(U j=e;j<1024*hits;j+=256)a.gu[j]=0;
        for(U j=e;j<2048*hits;j+=256)a.parts[j]=0;
        return;
    }
    x->resolved[e]=reinterpret_cast<const uint8_t*>(uintptr_t(ptr));
    x->demand[e]=n[e];x->covered[e]=0;
    // One writer per bin. No atomics to host memory or extra trace node.
    if(trace)trace[e]=n[e] | (U(d.k)<<(Forest?10:8));
    if(b.map && n[e]) {
        const bool cold=b.map->slot[id].id==ri554::cold;
        if(cold)atomicOr(x->mask+(e>>5),1u<<(e&31));
        if(traffic) {
            atomicAdd(traffic+unsigned(cold),(unsigned long long)n[e]);
            if(cold)atomicAdd(traffic+2,(unsigned long long)d.bytes);
        }
    }
    if(!e) {
        U q=0,cur=0,tiles=0;
        [[maybe_unused]] U packet=0,packet_hits=0;
        for(U k=Lo;k<=Lo+3;k++)for(U j=0;j<256;j++)if(n[j] && a.directory[j].k==k) {
            a.plan->offset[j]=cur;
            for(U left=n[j];left;) {
                const U take=min(left,(!approx || left<=2)?2u:(left<=8?8u:16u));
                if constexpr(Forest) {
                    if(packet_hits+take>48){++packet;packet_hits=0;}
                    // Bits 0..5 are the offset within this packet of whole jobs.
                    auto* table=reinterpret_cast<f6::Job*>(a.latch+1024);
                    table[q++]={j,cur,take,(packet<<6)|packet_hits};
                    packet_hits+=take;
                    if(take>8)++a.latch[17];
                } else if constexpr(Tile) {
                    // Each job owns a disjoint strip range. The parent hit count
                    // continues to select the arithmetic for both Q16 panels.
                    jobs6(a)[q++]={j,cur,take,tiles>>6};
                    tiles+=take<=2 ? 256u : take<=8 ? 64u : 128u;
                } else jobs6(a)[q++]={j,cur,take,tiles};
                if constexpr(Tile) {cur+=take;left-=take;}
                else {cur+=take;left-=take;tiles+=take<=2?256:16;}
            }
        }
        a.plan->offset[256]=cur;
        hd->jobs=q;hd->gu_tiles=tiles;hd->down_tiles=tiles*2;hd->valid=hits;
        if constexpr(Tile) {
            if(cur!=hits || q>hits || (tiles>>6)>4*hits || !q)bad=1;
        }
        if(final_out)atomicAdd(a.latch+5,hits/8);
    }
    __syncthreads();
    if constexpr(Tile) {
        if(bad) {
            if(!e)atomicOr(a.latch,1u);
            for(U j=e;j<1024*hits;j+=256)a.gu[j]=0;
            for(U j=e;j<2048*hits;j+=256)a.parts[j]=0;
            return;
        }
        for(U q=e;q<hd->jobs;q+=256) {
            const auto j=jobs6(a)[q];
            const U k=a.directory[j.expert].k;
            const U count=j.count<=2?4u:j.count<=8?1u:2u;
            for(U r=0;r<count;++r)
                tile_table(a)[j.prefix+r]={uint16_t(q),uint16_t(j.count<=2?0:8*r),
                                          uint16_t(j.count<=2?r:0),uint16_t(k)};
        }
    }
    if(n[e]) {
        U w=a.plan->offset[e];
        for(U h=0;h<hits;h++)if(U(ids[h])==e)a.plan->order[w++]=h;
    }
    if constexpr(Tile) {
        __syncthreads();
        if(!e)hd->bins[0]=hd->gu_tiles>>6;
    }
}
struct alignas(16) Control556 {
    U hit[16],last[16];
    U count,expert,k,first,limit,down,role,base,step,col,phase;
    const U* weights;
};
static_assert(sizeof(Control556)<=256);
template<int Q,int Hi=6> struct alignas(16) Local556 {
    union {Control556 c; uint8_t align[256];};
    float y[Q][512];
    union {uint4 sparse[4][Hi]; Panel<Hi,Q> dense[2];};
};
template<int Hi> struct alignas(16) Local556<2,Hi> {
    union {Control556 c; uint8_t align[256];};
    float y[2][512];
    uint4 sparse[4][Hi];
};
static_assert(sizeof(Local556<2>)==4736 && sizeof(Local556<8>)==27136 && sizeof(Local556<16>)==47616);
static_assert(sizeof(Local556<2,7>)==4800 && sizeof(Local556<8,7>)==28160 &&
              sizeof(Local556<16,7>)==48640 && sizeof(Local556<16,7>)<=48*1024);

// Fold each hit in slot order. The acquire of the eighth arrival sees all
// prior releases, including the other warps' stores before each CTA barrier.
template<int Q,int Hi> __device__ __forceinline__ void finish556(Args a,Fold6 f,Local556<Q,Hi>& s) {
    const U i=threadIdx.x;
    __syncthreads();
    if(i<s.c.count) {
        const U t=s.c.hit[i]>>3;
        U* slot=header6(a)->arrived+t;
#if defined(__NVCC__)
        cuda::atomic_ref<U,cuda::thread_scope_device> arrivals(*slot);
        const U old=arrivals.fetch_add(1,cuda::memory_order_acq_rel);
#else
        __threadfence();
        const U old=atomicAdd(slot,1u);
        __threadfence();
#endif
        if(old>=8)atomicOr(a.latch,32u);
        s.c.last[i]=old==7;
    }
    __syncthreads();
    #pragma unroll 1
    for(U p=0;p<s.c.count;++p)if(s.c.last[p]) {
        const U t=s.c.hit[p]>>3;
        #pragma unroll 1
        for(U r=i;r<2048;r+=128) {
            float sum=0;
            #pragma unroll 1
            for(U j=0;j<8;j++)sum=__fmaf_rn(f.weights[8*t+j],a.parts[(8*t+j)*2048+r],sum);
            const float gate=f.gates?1.f/(1.f+expf(-f.gates[t])):1.f;
            f.out[t*2048+r]=checked(__fmaf_rn(gate,f.shared[t*2048+r],sum),a.latch,a.layer,t,10);
        }
        __syncthreads();
        if(!i) {
            const U bit=1u<<(t&31);
            if((atomicOr(header6(a)->done+(t>>5),bit)&bit) || header6(a)->arrived[t]!=8)atomicOr(a.latch,32u);
            else atomicAdd(a.latch+4,1u);
        }
    }
}
template<int Q,bool Segment,int Hi> __device__ __forceinline__ float read556(
        Args a,Local556<Q,Hi>& s,U col,U j) {
    if constexpr(Segment)if(s.c.down)return s.y[col][j];
    return input(a,s.c.down,s.c.hit[col])[j];
}
template<int Q,bool Segment,int Hi> __device__ __forceinline__ void store556(
        Args a,Local556<Q,Hi>& s,U col,U j,float v) {
    const U h=s.c.hit[col];
    v=checked(v,a.latch,a.layer,h,8);
    if constexpr(Segment)if(!s.c.down) {
        auto& y=s.y[col][j&511];
        if(j<512)y=v;
        else y=checked((y/(1.0f+expf(-y)))*v,a.latch,a.layer,h,3);
        return;
    }
    output(a,s.c.down,h)[j]=v;
}

template<int K,int Q,bool Segment,int Hi>
__device__ __forceinline__ void sparse556(Args a,Local556<Q,Hi>& s,U first) {
    const U l=threadIdx.x&31,w=threadIdx.x>>5,r=first+w;
    const U groups=s.c.down?4:16,base=(s.c.down?r:r%512)*groups;
    const U* p=s.c.weights;
    float s0=0,s1=0;
    #pragma unroll 1
    for(U b=0;b<groups;b+=2) {
        if(l<K)s.sparse[w][l]=reinterpret_cast<const uint4*>(p+2*K*(base+b))[l];
        __syncwarp();
        #pragma unroll 1
        for(U j=0;j<2;j++) {
            const U word=l<2*K?reinterpret_cast<U*>(s.sparse[w])[2*K*j+l]:0;
            const U bit=2*l*K,ix=bit/32;
            const U u=__shfl_sync(~0u,word,ix),v=__shfl_sync(~0u,word,ix+1==2*K?0:ix+1);
            const U f=__funnelshift_r(u,v,bit&31);
            const U p0=pair<K>(f),p1=pair<K>(f>>K);
            const float m=scale<K>(p,base+b+j);
            float z0=0,z1=0;
            #pragma unroll 1
            for(U d=0;d<4;++d) {
                const U val=d<2?p0:p1;
                const float wt=__fmul_rn((d&1)?high(val):low(val),m);
                const U t=(b+j)*128+4*l+d;
                z0=__fmaf_rn(wt,read556<Q,Segment>(a,s,0,t),z0);
                if(s.c.count==2)z1=__fmaf_rn(wt,read556<Q,Segment>(a,s,1,t),z1);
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
        store556<Q,Segment>(a,s,0,r,s0);
        if(s.c.count==2)store556<Q,Segment>(a,s,1,r,s1);
    }
}
template<int K,int Q,bool Segment,int Hi>
__device__ __forceinline__ void stage556(Args a,Local556<Q,Hi>& s,U b,U col,bool async) {
    const U i=threadIdx.x,groups=s.c.down?4:16;
    const U* w=s.c.weights;
    auto& p=s.dense[b&1];
    #pragma unroll 1
    for(U t=i;t<64*K;t+=128) {
        const U r=t/K;
        const U* src=w+2*((s.c.base+r*groups+b)*K+t%K);
        U* dst=&p.codes[r][2*(t%K)];
#if __CUDA_ARCH__ >= 800
        if(async) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                "r"(U(__cvta_generic_to_shared(dst))),"l"(src):"memory");
        } else
#endif
        { dst[0]=src[0];dst[1]=src[1]; }
    }
#if __CUDA_ARCH__ >= 800
    if(async)asm volatile("cp.async.commit_group;":::"memory");
#endif
    if(i<64)p.scales[i]=reinterpret_cast<const __half*>(w+16384*K)[s.c.base+i*groups+b];
    #pragma unroll 1
    for(U t=i;t<8*64;t+=128) {
        const U h=col+t/64,j=t%64;
        U word=0;
        if(h<s.c.count) {
            const float x=read556<Q,Segment>(a,s,h,128*b+2*j);
            const float y=read556<Q,Segment>(a,s,h,128*b+2*j+1);
            asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(word):"f"(y),"f"(x));
            if((word&0x7c00u)==0x7c00u || (word&0x7c000000u)==0x7c000000u) {
                checked((word&0x7c00u)==0x7c00u?low(word):high(word),a.latch,a.layer,s.c.hit[h],5);
                word=0;
            }
        }
        p.x[t/64][j]=word;
    }
}
template<int K,int Q,bool Segment,int Hi>
__device__ __forceinline__ void dense556(Args a,Local556<Q,Hi>& s,U first,bool async) {
    const U l=threadIdx.x%32,g=l/4,r=16*(threadIdx.x/32)+g;
    // Two subpanels run in the same order as the independent Q16 accumulators.
    #pragma unroll 1
    for(U col=0;col<s.c.count;col+=8) {
        float4 sum={};
        const U blocks=s.c.down?4:16;
        stage556<K,Q,Segment>(a,s,0,col,async);
        #pragma unroll 1
        for(U b=0;b<blocks;b++) {
#if __CUDA_ARCH__ >= 800
            if(async)asm volatile("cp.async.wait_group 0;":::"memory");
#endif
            __syncthreads();
            if(b+1<blocks)stage556<K,Q,Segment>(a,s,b+1,col,async);
            const auto& p=s.dense[b&1];
            float4 d={};
            #pragma unroll 1
            for(U j=l%4;j<64;j+=8) {
                const U a0=fragment<K>(p.codes[r],j),a1=fragment<K>(p.codes[r+8],j);
                const U a2=fragment<K>(p.codes[r],j+4),a3=fragment<K>(p.codes[r+8],j+4);
                mma(d,a0,a1,a2,a3,p.x[g][j],p.x[g][j+4]);
            }
            const float u=__half2float(p.scales[r]),v=__half2float(p.scales[r+8]);
            sum.x=__fmaf_rn(d.x,u,sum.x);sum.y=__fmaf_rn(d.y,u,sum.y);
            sum.z=__fmaf_rn(d.z,v,sum.z);sum.w=__fmaf_rn(d.w,v,sum.w);
        }
        #pragma unroll 1
        for(U t=0;t<2;t++) {
            const U h=col+2*(l%4)+t;
            if(h<s.c.count) {
                store556<Q,Segment>(a,s,h,first+r,t?sum.y:sum.x);
                store556<Q,Segment>(a,s,h,first+r+8,t?sum.w:sum.z);
            }
        }
        __syncthreads();
    }
}
template<int K,int Q,bool Segment,int Hi>
__device__ __forceinline__ void tile556(Args a,Local556<Q,Hi>& s,U row,bool async) {
    if constexpr(Q>2) {
        if(s.c.count>2) {dense556<K,Q,Segment>(a,s,row,async);return;}
    }
    sparse556<K,Q,Segment>(a,s,row);
}
template<int Q,bool Segment,int Hi,bool Forest=false>
__global__ __launch_bounds__(128,8) void mih6_ri556_work(Args a,Fold6 fold,bool down,bool async) {
    __shared__ Local556<Q,Hi> s;
    const auto* hd=Forest?reinterpret_cast<f6::Header*>(a.latch+64):header6(a);
    const U n=hd->jobs;
    if(!n)return;
    const U end=Segment?n:(down?hd->down_tiles:hd->gu_tiles);
    #pragma unroll 1
    for(U ord=blockIdx.x;ord<end;ord+=gridDim.x) {
        if(!threadIdx.x) {
            U lo=0,hi=n;
            if(Segment){lo=ord;}
            else {while(lo+1<hi) {
                const U mid=(lo+hi)/2;
                if(jobs6(a)[mid].prefix<=(ord>>unsigned(down)))lo=mid;else hi=mid;
            }}
            const f6::Job j=Forest?reinterpret_cast<const f6::Job*>(a.latch+1024)[lo]:jobs6(a)[lo];
            if constexpr(Forest)if((j.prefix&63u)+j.count>48)atomicOr(a.latch,64u);
            const bool ok=j.expert<256 && j.count && j.count<=Q && j.first<=hd->valid && j.count<=hd->valid-j.first;
            const U k=ok?a.directory[j.expert].k:0;
            s.c.k=k;s.c.count=(k>=Hi-3 && k<=Hi)?j.count:0;
            s.c.expert=j.expert;s.c.col=j.first;
            // Keep mapped cold reads synchronous even with HARO_MIH6_ASYNC.
            // The mask and address come from the same pinned epoch.
            s.c.phase=async && ok && !(extra(a)->mask[j.expert>>5]&(1u<<(j.expert&31)));
            s.c.step=j.count<=2?4:64;
            s.c.first=Segment?0:(ord-(j.prefix<<unsigned(down)))*s.c.step;
            s.c.limit=Segment?3072:s.c.first+s.c.step;
        }
        __syncthreads();
        if(!s.c.count){if(!threadIdx.x)atomicOr(a.latch,32u);return;}
        if(threadIdx.x<s.c.count)s.c.hit[threadIdx.x]=a.plan->order[s.c.col+threadIdx.x];
        __syncthreads();
        // GU visits 128 gate rows, the matching 128 up rows, then the
        // in-place transform. The final 2048 rows read the completed Y.
        #pragma unroll 1
        for(U t=s.c.first;t<s.c.limit;t+=s.c.step) {
            if(!threadIdx.x) {
                const bool d=Segment?t>=1024:down;
                const U row=Segment?(d?t-1024:(t>>8)*128+(t&127)+((t&128)<<2)):t;
                s.c.down=d;s.c.role=row;
                s.c.weights=reinterpret_cast<const U*>(extra(a)->resolved[s.c.expert]+
                    (d?2u:row>>9)*(65536*s.c.k+16384));
                s.c.base=(d?row:row%512)*(d?4:16);
            }
            __syncthreads();
            switch(s.c.k) {
                case 3:if constexpr(Hi==6)tile556<3,Q,Segment>(a,s,s.c.role,s.c.phase!=0);break;
                case 7:if constexpr(Hi==7)tile556<7,Q,Segment>(a,s,s.c.role,s.c.phase!=0);break;
                case 4:tile556<4,Q,Segment>(a,s,s.c.role,s.c.phase!=0);break;
                case 5:tile556<5,Q,Segment>(a,s,s.c.role,s.c.phase!=0);break;
                case 6:tile556<6,Q,Segment>(a,s,s.c.role,s.c.phase!=0);break;
            }
            __syncthreads();
            if constexpr(Segment)if(t<1024 && ((t+s.c.step)&255)==0) {
                #pragma unroll 1
                for(U i=threadIdx.x/32;i<s.c.count;i+=4) {
                    auto* y=s.y[i]+(t>>8)*128;
                    butterfly556(a,y,y,s.c.hit[i],3);
                }
                __syncthreads();
            }
        }
        if constexpr(Forest) {
            __syncthreads();
            if(threadIdx.x<s.c.count)atomicAdd(extra(a)->wave_hits+s.c.hit[threadIdx.x],1u);
            if(!threadIdx.x)atomicAdd(a.latch+16,1u);
        } else if constexpr(Segment)if(fold.out)finish556(a,fold,s);
        __syncthreads();
    }
}
template<int Q,int Hi> void project_jobs556(Args a,const Partial& r,Fold6 fold,bool segment,cudaStream_t s) {
    if(segment)mih6_ri556_work<Q,true,Hi><<<8*r.rows,128,0,s>>>(a,fold,false,r.opt.async);
    else {
        const U tiles=min(4096u,8*r.rows*256);
        mih6_ri556_work<Q,false,Hi><<<tiles,128,0,s>>>(a,fold,false,r.opt.async);
        mih6_rotate<<<r.rows*8,128,0,s>>>(a,nullptr,true,r.rows*32);
        mih6_ri556_work<Q,false,Hi><<<tiles,128,0,s>>>(a,fold,true,r.opt.async);
    }
}
template<int Lo> int launch556(const Partial& r,ri556::Mode mode,const float* weights,
        const float* sh,const float* gates,float* out,void* join,CUstream_st* s,U* trace) {
    const auto& v=r.view;
    const bool last=mode==ri556::Mode::last;
    const auto a=args6(r);
    mih6_ri556_plan<Lo><<<1+2*r.rows,256,0,s>>>(a,r.binding,v.generation,r.ids,r.input,8*r.rows,
                                         r.opt.approx,r.counters,last?out:nullptr,trace);
    if(r.gather)gather6<Lo>(r,a,s);
    if(last && join && cudaStreamWaitEvent(s,static_cast<cudaEvent_t>(join),0)!=cudaSuccess)return -1;
    Fold6 fold{weights,sh,gates,last?out:nullptr};
    const bool seg=mode!=ri556::Mode::dispatch;
    if(!r.opt.approx || r.rows<=2)project_jobs556<2,Lo+3>(a,r,fold,seg,s);
    else if(r.rows<=8)project_jobs556<8,Lo+3>(a,r,fold,seg,s);
    else project_jobs556<16,Lo+3>(a,r,fold,seg,s);
    return int(cudaPeekAtLastError());
}
#include "mih6_tile.cuh"
} // namespace

int project556(const Partial& r,ri556::Mode mode,const float* weights,const float* sh,const float* gates,
               float* out,void* join,CUstream_st* s,uint32_t* trace,unsigned sms,bool paired) {
    const auto& v=r.view;
    const bool partial=r.binding.map!=nullptr;
    if((v.lo!=3 && v.lo!=4) || mode<ri556::Mode::dispatch || mode>ri556::Mode::tile || !v.file || (uintptr_t(v.file)&255) ||
       !v.generation || v.layer>=40 || v.bytes<::haro::mih6::payload+28672 || !r.rows || r.rows>48 ||
       !r.input || !r.ids || !r.work || (uintptr_t(r.work)&15) || r.capacity<scratch(r.rows) ||
       !r.latch || !r.parts || !weights || !sh || !out || (partial && !valid6(r)) ||
       (r.gather && (!partial || r.rows!=1 || (uintptr_t(r.gather)&255))))return -1;
    const uintptr_t ptr[]={uintptr_t(r.input),uintptr_t(r.work),uintptr_t(sh),uintptr_t(r.parts),uintptr_t(out)};
    const size_t bytes[]={8192*r.rows,scratch(r.rows),8192*r.rows,65536*r.rows,8192*r.rows};
    for(int i=0;i<5;i++)for(int j=0;j<i;j++)
        if(ptr[i]<ptr[j]?ptr[j]-ptr[i]<bytes[i]:ptr[i]-ptr[j]<bytes[j])return -1;
    if(mode==ri556::Mode::tile) {
        const auto grid=ri556::grid(sms);
        if(!grid || (uintptr_t(r.parts)&15))return -1;
        if(v.lo==4)return tile_launch<4>(r,s,trace,grid,paired);
        return tile_launch<3>(r,s,trace,grid,paired);
    }
    if(v.lo==4)return launch556<4>(r,mode,weights,sh,gates,out,join,s,trace);
    return launch556<3>(r,mode,weights,sh,gates,out,join,s,trace);
}

namespace {
// The preceding grid has retired. Validate exact global destinations, not
// just an aggregate count. Each owner has its own ordered 40-layer receipt.
__global__ __launch_bounds__(128,8) void mih6_forest_stamp(Args a,U rows,U capacity) {
    U i=blockIdx.x, count=(rows+47)/48, begin=i*(rows/count)+min(i,rows%count);
    U active=rows/count+U(i<rows%count);
    auto* status=a.latch+1024+32*capacity+1024*i;
    const auto* h=reinterpret_cast<const f6::Header*>(a.latch+64);
    for(U j=threadIdx.x;j<8*active;j+=128)
        if(extra(a)->wave_hits[8*begin+j]!=1)atomicOr(status,1u);
    if(threadIdx.x==0) {
        if(!status[4] || status[5]!=a.layer || h->valid!=8*rows || !h->jobs ||
           a.latch[16]!=h->jobs || a.latch[0])status[1]=1;
        status[2]|=a.latch[3];
        status[5]=a.layer+1;
        status[6]+=8*active;
        status[7]=status[4];
        status[8]=begin;
        status[9]=active;
        status[10]=active>=32?~0u:(1u<<active)-1;
        status[11]=active<=32?0:(1u<<(active-32))-1;
    }
}
template<int Lo> void run_forest6(const Partial& r,cudaStream_t s) {
    const Args a=args6(r);
    mih6_ri556_plan<Lo,true><<<1+2*r.rows,256,0,s>>>(a,r.binding,r.view.generation,r.ids,
        r.input,8*r.rows,r.opt.approx,nullptr,nullptr,a.latch+128);
    // One CTA per whole job. Q16 uses one HMMA panel for 3..8 hits,
    // two panels above eight and the unchanged sparse loop for one or two.
    mih6_ri556_work<16,true,Lo+3,true><<<8*r.rows,128,0,s>>>(a,{},false,r.opt.async);
}
} // namespace
int project556_forest(const Partial& r,unsigned cap,CUstream_st* stream) {
    if(!cap || cap>512 || !r.rows || r.rows>cap || !r.view.file || (uintptr_t(r.view.file)&255) ||
       !r.view.generation || r.view.layer>=40 || (r.view.lo!=3 && r.view.lo!=4) ||
       r.view.bytes<::haro::mih6::payload+28672 || !r.input || !r.ids || !r.work || !r.parts ||
       r.binding.map || r.gather || (uintptr_t(r.work)&255) ||
       r.capacity<scratch(cap)+128*cap+4096*(1+(cap+47)/48) ||
       uintptr_t(r.latch)!=uintptr_t(r.work)+scratch(cap))return -1;
    if(r.view.lo==4)run_forest6<4>(r,stream);else run_forest6<3>(r,stream);
    mih6_forest_stamp<<<(r.rows+47)/48,128,0,stream>>>(args6(r),r.rows,cap);
    return int(cudaPeekAtLastError());
}

namespace {
// Separate the large recurrent planes from small per-layer index fields.
__global__ __launch_bounds__(256,4) void mih6_forest_copy(const ImageCopy* list) {
    const auto r=list[blockIdx.y];
    for(unsigned j=blockIdx.x*256+threadIdx.x;j<r.words;j+=gridDim.x*256)r.dst[j]=r.src[j];
}
}
int copy556_forest(const ImageCopy* p,unsigned large,unsigned total,CUstream_st* s) {
    if(!p || !large || large>512 || total<=large || total>512*48)return -1;
    mih6_forest_copy<<<dim3(256,large),256,0,s>>>(p);
    mih6_forest_copy<<<dim3(1,total-large),256,0,s>>>(p+large);
    return int(cudaPeekAtLastError());
}

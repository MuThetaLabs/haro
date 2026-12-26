// SPDX-License-Identifier: Apache-2.0
// Included in the MIH6 decoder's private namespace. One descriptor owns a
// quarter of the sparse rows or up to eight columns of a dense parent job.
template<int K,bool Down,bool Two,bool Paired>
__device__ __forceinline__ void tile_sparse(Args a,const U* weights,U first,U row) {
    constexpr U groups=Down?4:16, step=Paired?2:1;
    const U lane=threadIdx.x&31, r=row+threadIdx.x/32;
    const U h0=a.plan->order[first],h1=Two?a.plan->order[first+1]:h0;
    const auto* x0=reinterpret_cast<const float4*>(input(a,Down,h0));
    const auto* x1=reinterpret_cast<const float4*>(input(a,Down,h1));
    const U base=(Down?r:(r&511))*groups;
    const U bit=2*K*lane,ix=bit>>5,nx=(ix+1==2*K)?0:ix+1;
    float sum0=0;
    [[maybe_unused]] float sum1=0;
    #pragma unroll 1
    for(U b=0;b<groups;b+=step) {
        // A single panel can start at an odd 8-byte boundary. Each active
        // lane loads one aligned word. No load crosses either panel's end.
        const U word=lane<step*2*K?weights[(base+b)*2*K+lane]:0;
        #pragma unroll
        for(U j=0;j<step;++j) {
            const U lo=__shfl_sync(~0u,word,2*K*j+ix);
            const U hi=__shfl_sync(~0u,word,2*K*j+nx);
            const U bits=__funnelshift_r(lo,hi,bit&31);
            const U a0=pair<K>(bits),a1=pair<K>(bits>>K);
            const float m=scale<K>(weights,base+b+j);
            const U at=(b+j)*32+lane;
            const float4 x=x0[at];
            [[maybe_unused]] const float4 y=Two?x1[at]:float4{};
            const float w0=__fmul_rn(low(a0),m),w1=__fmul_rn(high(a0),m);
            const float w2=__fmul_rn(low(a1),m),w3=__fmul_rn(high(a1),m);
            float z0=__fmaf_rn(w0,x.x,0.f);
            z0=__fmaf_rn(w1,x.y,z0);
            z0=__fmaf_rn(w2,x.z,z0);
            z0=__fmaf_rn(w3,x.w,z0);
            [[maybe_unused]] float z1=0;
            if constexpr(Two) {
                z1=__fmaf_rn(w0,y.x,0.f);
                z1=__fmaf_rn(w1,y.y,z1);
                z1=__fmaf_rn(w2,y.z,z1);
                z1=__fmaf_rn(w3,y.w,z1);
            }
            #pragma unroll
            for(int d=16;d;d/=2) {
                z0=__fadd_rn(z0,__shfl_down_sync(~0u,z0,d));
                if constexpr(Two)z1=__fadd_rn(z1,__shfl_down_sync(~0u,z1,d));
            }
            sum0=__fadd_rn(sum0,z0);
            if constexpr(Two)sum1=__fadd_rn(sum1,z1);
        }
    }
    if(!lane) {
        output(a,Down,h0)[r]=checked(sum0,a.latch,a.layer,h0,8);
        if constexpr(Two)output(a,Down,h1)[r]=checked(sum1,a.latch,a.layer,h1,8);
    }
}

template<int Hi> struct alignas(16) TilePanel {
    U codes[4][16][2*Hi];
    __half scales[4][16];
    U x[4][8][64];
    float d[4][4][32];
};
static_assert(sizeof(TilePanel<6>)==f6::tile_bytes(6) && sizeof(TilePanel<7>)==f6::tile_bytes(7));

template<int Hi>
__device__ __forceinline__ TilePanel<Hi>& tile_panel() {
    __shared__ TilePanel<Hi> store;
    return store;
}

// Each warp produces one complete H128 fragment. At the barrier ownership
// transposes from source warp to component. Never reassociate the scale FMAs.
template<int K,int Hi,bool Down>
__device__ __forceinline__ void tile_dense(Args a,TilePanel<Hi>& p,const U* weights,
                                           U first,U cols,U row,bool async) {
    const U w=threadIdx.x/32,l=threadIdx.x&31,g=l/4;
    constexpr U groups=Down?4:16;
    const U base=(Down?row:(row&511))*groups;
    const U outrow=g+8*(w/2),outcol=2*(l&3)+(w&1);
    float sum=0;
    #pragma unroll 1
    for(U b=0;b<groups;b+=4) {
        const U block=base+b+w;
        #pragma unroll 1
        for(U i=l;i<16*K;i+=32) {
            const U r=i/K,part=i%K;
            const U* src=weights+2*((block+r*groups)*K+part);
            U* dst=p.codes[w][r]+2*part;
#if __CUDA_ARCH__ >= 800
            if(async) {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                    "r"(U(__cvta_generic_to_shared(dst))),"l"(src):"memory");
            } else
#endif
            {dst[0]=src[0];dst[1]=src[1];}
        }
#if __CUDA_ARCH__ >= 800
        if(async)asm volatile("cp.async.commit_group;":::"memory");
#endif
        if(l<16)p.scales[w][l]=reinterpret_cast<const __half*>(weights+16384*K)[block+l*groups];
        #pragma unroll 1
        for(U col=0;col<8;++col) {
            float4 x{};
            if(col<cols) {
                const U h=a.plan->order[first+col];
                x=reinterpret_cast<const float4*>(input(a,Down,h))[32*(b+w)+l];
            }
            U u,v;
            asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(u):"f"(x.y),"f"(x.x));
            asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(v):"f"(x.w),"f"(x.z));
            if((u&0x7c00u)==0x7c00u || (u&0x7c000000u)==0x7c000000u ||
               (v&0x7c00u)==0x7c00u || (v&0x7c000000u)==0x7c000000u) {
                U bad=((u&0x7c00u)==0x7c00u || (u&0x7c000000u)==0x7c000000u)?u:v;
                checked((bad&0x7c00u)==0x7c00u?low(bad):high(bad),a.latch,a.layer,a.plan->order[first+col],5);
                u=v=0;
            }
            p.x[w][col][2*l]=u;
            p.x[w][col][2*l+1]=v;
        }
#if __CUDA_ARCH__ >= 800
        if(async)asm volatile("cp.async.wait_group 0;":::"memory");
#endif
        __syncwarp();
        float4 part{};
        #pragma unroll 1
        for(U j=l&3;j<64;j+=8) {
            const auto* a0=p.codes[w][g];
            const auto* a1=p.codes[w][g+8];
            mma(part,fragment<K>(a0,j),fragment<K>(a1,j),fragment<K>(a0,j+4),
                fragment<K>(a1,j+4),p.x[w][g][j],p.x[w][g][j+4]);
        }
        p.d[w][0][l]=part.x;p.d[w][1][l]=part.y;
        p.d[w][2][l]=part.z;p.d[w][3][l]=part.w;
        __syncthreads();
        #pragma unroll
        for(U src=0;src<4;src++)
            sum=__fmaf_rn(p.d[src][w][l],__half2float(p.scales[src][outrow]),sum);
        __syncthreads();
    }
    if(outcol<cols) {
        const U h=a.plan->order[first+outcol];
        output(a,Down,h)[row+outrow]=checked(sum,a.latch,a.layer,h,8);
    }
}

template<int K,int Hi,bool Down,bool Paired>
__device__ __forceinline__ void tile_job(Args a,f6::Job j,U col,U part,U x,bool async) {
    constexpr U L=Down?128:64;
    if(j.count<=2) {
        const U row=4*(part*L+x);
        const U* weights=role<K,true>(a,j.expert,Down,row);
        if(j.count==1)tile_sparse<K,Down,false,Paired>(a,weights,j.first,row);
        else tile_sparse<K,Down,true,Paired>(a,weights,j.first,row);
    } else if constexpr(Hi>0) {
        auto& panel=tile_panel<Hi>();
        const U row=16*x;
        const U* weights=role<K,true>(a,j.expert,Down,row);
        const bool hot=!(extra(a)->mask[j.expert>>5]&(1u<<(j.expert&31)));
        tile_dense<K,Hi,Down>(a,panel,weights,j.first+col,min(8u,j.count-col),row,async && hot);
    } else if(!threadIdx.x)atomicOr(a.latch,32u);
}

template<int Hi,bool Down,bool Paired=false>
__global__ __launch_bounds__(128,8) void mih6_tile_project(Args a,bool async) {
    constexpr U L=Down?128:64;
    const auto* hd=header6(a);
    const U count=hd->bins[0];
    for(U i=blockIdx.x;i<count*L;i+=gridDim.x) {
        // One aligned 8-byte descriptor per warp, uniform across the CTA.
        uint2 words{};
        if(!(threadIdx.x&31))words=reinterpret_cast<const uint2*>(tile_table(a))[i/L];
        const U lo=__shfl_sync(~0u,words.x,0),hi=__shfl_sync(~0u,words.y,0);
        const U q=lo&65535u,col=lo>>16,part=hi&65535u,k=hi>>16;
        const auto j=jobs6(a)[q];
        const U x=i%L;
        switch(k) {
        case 3:if constexpr(Hi!=7)tile_job<3,Hi,Down,Paired>(a,j,col,part,x,async);break;
        case 4:tile_job<4,Hi,Down,Paired>(a,j,col,part,x,async);break;
        case 5:tile_job<5,Hi,Down,Paired>(a,j,col,part,x,async);break;
        case 6:tile_job<6,Hi,Down,Paired>(a,j,col,part,x,async);break;
        case 7:if constexpr(Hi!=6)tile_job<7,Hi,Down,Paired>(a,j,col,part,x,async);break;
        default:if(!threadIdx.x)atomicOr(a.latch,32u);
        }
    }
}

template<int Hi,bool Paired=false>
void tile_passes(Args a,const Partial& r,cudaStream_t s,U grid) {
    mih6_tile_project<Hi,false,Paired><<<grid,128,0,s>>>(a,r.opt.async);
    mih6_rotate<<<r.rows*8,128,0,s>>>(a,nullptr,true,r.rows*32);
    mih6_tile_project<Hi,true,Paired><<<grid,128,0,s>>>(a,r.opt.async);
}
template<int Lo>
int tile_launch(const Partial& r,cudaStream_t s,U* trace,U grid,bool paired) {
    const Args a=args6(r);
    mih6_ri556_plan<Lo,false,true><<<1+2*r.rows,256,0,s>>>(a,r.binding,r.view.generation,
                    r.ids,r.input,8*r.rows,r.opt.approx,r.counters,nullptr,trace);
    if(r.gather)gather6<Lo>(r,a,s);
    if(!r.opt.approx || r.rows<=2) {
        if(paired)tile_passes<0,true>(a,r,s,grid);
        else tile_passes<0>(a,r,s,grid);
    } else tile_passes<Lo+3>(a,r,s,grid);
    return int(cudaPeekAtLastError());
}

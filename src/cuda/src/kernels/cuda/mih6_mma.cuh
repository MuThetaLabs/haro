// Included inside the MIH6 decoder. Keep the weight codes in shared memory
// until a warp needs one 16x16 fragment. No expanded matrix in global memory.
template<int K,int Q> struct Panel {
    U codes[64][2*K];
    U x[Q][64];
    __half scales[64];
};
static_assert(2*sizeof(Panel<6,16>)==14592 && 2*sizeof(Panel<7,16>)==15616);

template<int K,int Q>
__device__ __forceinline__ void stage(Panel<K,Q>& p,const U* w,U base,U blocks,
                                      U b,const Args& a,Segment seg,bool down,bool async) {
    U i=threadIdx.x;
    for(U t=i;t<64*K;t+=128) {
        U r=t/K,k=t%K;
        const U* src=w+2*((base+r*blocks+b)*K+k);
        U* dst=&p.codes[r][2*k];
#if __CUDA_ARCH__ >= 800
        if(async) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::
                "r"(U(__cvta_generic_to_shared(dst))),"l"(src):"memory");
        } else
#endif
        {
            dst[0]=src[0];dst[1]=src[1];
        }
    }
#if __CUDA_ARCH__ >= 800
    if(async)asm volatile("cp.async.commit_group;":::"memory");
#endif
    if(i<64)p.scales[i]=reinterpret_cast<const __half*>(w+16384*K)[base+i*blocks+b];
    #pragma unroll 1
    for(U t=i;t<Q*64;t+=128) {
        U col=t/64,j=t%64,word=0;
        if(col<seg.count) {
            const U h=a.plan->order[seg.first+col];
            const auto* f=input(a,down,h)+128*b+2*j;
            asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(word):"f"(f[1]),"f"(f[0]));
        }
        p.x[col][j]=word;
    }
}
template<int K> __device__ __forceinline__ U fragment(const U* p,U step) {
    U t=step*K,i=t>>5,j=i+1==2*K?0:i+1;
    return pair<K>(__funnelshift_r(p[i],p[j],t&31));
}
__device__ __forceinline__ void mma(float4& d,U a,U b,U c,U e,U x,U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        :"+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w):"r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
}
template<int K,int Q,bool Partial=false>
__global__ __launch_bounds__(128,8) void mih6_dense(Args a,bool down,bool async) {
    __shared__ Panel<K,Q> panel[2];
    constexpr int bin=3*((K-3)&3)+(Q==8?1:2);
    const U l=threadIdx.x%32,g=l/4,r=16*(threadIdx.x/32)+g;
    const U first=blockIdx.x*64,blocks=down?4:16,base=(down?first:first%512)*blocks;
    for(U q=blockIdx.y;q<a.plan->counts[bin];q+=gridDim.y) {
        auto seg=a.plan->queue[bin][q];
        const U* w=role<K,Partial>(a,seg.expert,down,first);
        float4 sum[Q/8]={};
        stage(panel[0],w,base,blocks,0,a,seg,down,async);
        #pragma unroll 1
        for(U b=0;b<blocks;b++) {
#if __CUDA_ARCH__ >= 800
            if(async)asm volatile("cp.async.wait_group 0;":::"memory");
#endif
            __syncthreads();
            if(b+1<blocks) stage(panel[1-(b&1)],w,base,blocks,b+1,a,seg,down,async);
            const auto& p=panel[b&1];
            float4 d[Q/8]={};
            #pragma unroll 1
            for(U j=l%4;j<64;j+=8) {
                const U a0=fragment<K>(p.codes[r],j),a1=fragment<K>(p.codes[r+8],j);
                const U a2=fragment<K>(p.codes[r],j+4),a3=fragment<K>(p.codes[r+8],j+4);
                #pragma unroll
                for(int i=0;i<Q/8;i++)
                    mma(d[i],a0,a1,a2,a3,p.x[g+8*i][j],p.x[g+8*i][j+4]);
            }
            const float u=__half2float(p.scales[r]),v=__half2float(p.scales[r+8]);
            #pragma unroll
            for(int i=0;i<Q/8;i++) {
                sum[i].x=__fmaf_rn(d[i].x,u,sum[i].x);sum[i].y=__fmaf_rn(d[i].y,u,sum[i].y);
                sum[i].z=__fmaf_rn(d[i].z,v,sum[i].z);sum[i].w=__fmaf_rn(d[i].w,v,sum[i].w);
            }
        }
        #pragma unroll
        for(int i=0;i<Q/8;i++) {
            #pragma unroll
            for(int t=0;t<2;t++) {
                U col=8*i+2*(l%4)+t;
                if(col<seg.count) {
                    U h=a.plan->order[seg.first+col];
                    float* y=output(a,down,h)+first+r;
                    y[0]=checked(t?sum[i].y:sum[i].x,a.latch,a.layer,h,8);
                    y[8]=checked(t?sum[i].w:sum[i].z,a.latch,a.layer,h,8);
                }
            }
        }
        __syncthreads();
    }
}

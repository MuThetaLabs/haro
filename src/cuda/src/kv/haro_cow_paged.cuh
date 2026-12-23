// SPDX-License-Identifier: Apache-2.0
// Included inside haro::kernels after the native format loaders. HD=256.
// One CTA per (64 candidate positions, KV head, group of four rows).
// An equal selector below the authorized boundary is fetched only once.
// Divergent selections and final partial tiles use each row's own page table.
namespace {
__device__ __forceinline__ uint32_t r7_pair(float a, float b) {
    return __half_as_ushort(__float2half_rn(a)) | (uint32_t(__half_as_ushort(__float2half_rn(b))) << 16);
}
template<int Mode>
__global__ __launch_bounds__(256,1)
void cow_paged_qk(const float* q, QsaCowPrefixGroup group, const int32_t* ids,
                  const int32_t* step, int cap, int page, int nk, long long stride,
                  float* scratch, unsigned long long* calls) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int B = 4;
    __shared__ float prob[B][G][64];
    __shared__ __align__(16) __half tile[16][HD+8];
    __shared__ long long row[B][64], meta[B][64];
    __shared__ int common[64];
    const int t=threadIdx.x, warp=t>>5, lane=t&31, chunk=blockIdx.x, kh=blockIdx.y;
    const int first=B*blockIdx.z, count=min(B,group.n_q-first);
    const int slot=kh*gridDim.x+chunk;
    const size_t mass=size_t(gridDim.x)*nk*G;
    const int h=lane>>2, j=(lane&3)*2;
    if (t<64) {
        const int col=chunk*64+t;
        int leader=-1;
        bool same=count>1;
        for(int b=0;b<count;++b) {
            const int idx=first+b;
            const int cell=col<cap && col<step[idx*kStepCount+kStepWidth] ? ids[size_t(idx)*cap+col] : -1;
            if (b==0) leader=cell;
            const auto& pool=group.tail[idx];
            const auto& lim = group.bounds[idx];
            const bool ok = cell>=0 && cell<lim.max_cells && cell/page<lim.n_pages;
            const int raw = ok ? pool.page_table[cell/page] : -1;
            const long long pg = raw>=0 && raw<lim.num_slots ? raw : -1;
            const int sealed=pool.tqt_sealed_end ? *pool.tqt_sealed_end : INT_MAX;
            same = same && pg>=0 && cell==leader && cell<group.shared_end && cell<sealed;
            row[b][t]=pg<0 ? -1 : (pg*nk+kh)*page+cell%page;
            long long sb=cell<0 ? -1 : (static_cast<long long>(cell>>kSealBlockShift)*nk+kh);
            if constexpr(Mode==5 || Mode==6) {
                if (cell>=0 && pool.stage_k && cell<kTqtSinkRows) sb=(kTqtStageRows+cell)*nk+kh;
                else if (pool.stage_k && cell>=sealed) sb=(cell&(kTqtStageRows-1))*nk+kh;
                else sb=-(sb+1);
            }
            meta[b][t]=sb;
        }
        common[t]=same;
    }
    if (!t && !blockIdx.x && !blockIdx.y && !blockIdx.z) atomicAdd_system(calls,1ULL);
    __syncthreads();
    // Use a single K tile for equal selectors. Refill just the private
    // columns when the next query takes its turn.
    for(int tile0=0;tile0<64;tile0+=16) {
        for(int b=0;b<count;++b) {
            const auto& pool=group.tail[first+b];
            for(int n=warp;n<16;n+=8) {
                const int c=tile0+n;
                if (!b || !common[c]) {
                    float x[8]={};
                    if (row[b][c]>=0) load8<Mode>(pool,false,row[b][c],lane*8,x,meta[b][c]);
                    #pragma unroll
                    for(int d=0;d<8;++d) tile[n][lane*8+d]=__float2half_rn(x[d]);
                }
            }
            __syncthreads();
            // Each warp owns two k16 dot fragments (Q rows by 8 selected keys).
            if (warp<2) {
                const float* x=q+(size_t(first+b)*nk+kh)*G*HD;
                float a=0,b1=0,c=0,d=0;
                #pragma unroll 4
                for(int k=0;k<HD;k+=16) {
                    const int f=k+j;
                    const auto* y=tile[8*warp+h]+f;
                    uint32_t a0=0,a1=0,a2=0,a3=0;
                    if (h<G) {
                        a0=r7_pair(x[h*HD+f],x[h*HD+f+1]);
                        a2=r7_pair(x[h*HD+f+8],x[h*HD+f+9]);
                    }
                    if (h+8<G) {
                        a1=r7_pair(x[(h+8)*HD+f],x[(h+8)*HD+f+1]);
                        a3=r7_pair(x[(h+8)*HD+f+8],x[(h+8)*HD+f+9]);
                    }
                    const uint32_t k0=__half_as_ushort(y[0])|(uint32_t(__half_as_ushort(y[1]))<<16);
                    const uint32_t k1=__half_as_ushort(y[8])|(uint32_t(__half_as_ushort(y[9]))<<16);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(a),"+f"(b1),"+f"(c),"+f"(d)
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(k0),"r"(k1));
                }
                const int u=tile0+8*warp+j;
                if (h<G) {prob[b][h][u]=a;prob[b][h][u+1]=b1;}
                if (h+8<G) {prob[b][h+8][u]=c;prob[b][h+8][u+1]=d;}
            }
            __syncthreads();
        }
    }
    for(int r=warp;r<count*G;r+=8) {
        const int b=r/G, head=r%G;
        float* p=prob[b][head];
        float mx=-FLT_MAX;
        for(int i=lane;i<64;i+=32) if(row[b][i]>=0) mx=fmaxf(mx,p[i]*0.0625f);
        for(int off=16;off;off>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,off));
        float sum=0;
        for(int i=lane;i<64;i+=32) {
            p[i]=row[b][i]<0 ? 0.f : expf(p[i]*0.0625f-mx);
            sum+=p[i];
        }
        for(int off=16;off;off>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,off);
        if (!lane) {
            auto* dst=scratch+(first+b)*stride+mass*HD+slot*G+head;
            dst[0]=mx;dst[mass]=sum;
        }
    }
    __syncthreads();
    float accum[B][G]={};
    for(int c=0;c<64;++c) {
        float v=0;
        #pragma unroll
        for(int b=0;b<B;++b) if(b<count) {
            if (!b || !common[c])
                v=row[b][c]<0 ? 0.f : load1_v_cow<Mode>(group.tail[first+b],row[b][c],meta[b][c],t);
            #pragma unroll
            for(int head=0;head<G;++head) accum[b][head]=fmaf(prob[b][head][c],v,accum[b][head]);
        }
    }
    #pragma unroll
    for(int b=0;b<B;++b) if(b<count) {
        #pragma unroll
        for(int head=0;head<G;++head)
            scratch[(first+b)*stride+size_t(slot*G+head)*HD+t]=accum[b][head];
    }
#endif
}
} // namespace
bool cow_paged256(const float* q, const QsaCowPrefixGroup& grp, const int32_t* ids,
        const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
        float* out, void* stream, unsigned long long* calls) {
    if (s.page_size!=4 || s.n_head_kv!=2 || (G!=8 && G!=12)) return false;
    if(!calls || !q || !steps || !ids || !out || !scratch || grp.n_q<2 || grp.n_q>kQsaCowMaxGroup ||
       s.head_dim!=HD || s.n_head!=G*s.n_head_kv || s.n_head_kv<=0 || s.page_size<=0 ||
       grp.shared_end<64 || cap<=0 || cap>INT_MAX-64) return false;
    const int mode=attn_kv_mode(grp.tail[0]);
    for (int i=0; i<grp.n_q; ++i) {
        const auto& b = grp.bounds[i];
        if (!grp.tail[i].page_table || attn_kv_mode(grp.tail[i])!=mode ||
            b.max_cells<=0 || b.num_slots<=0 || (b.max_cells-1)/4>=b.n_pages) return false;
    }
    const int chunks=int((cap+63)/64);
    const long long stride=qsa_decode_attn_scratch_floats(cap,s);
    const dim3 grid(chunks,unsigned(s.n_head_kv),unsigned(grp.n_q+3)/4);
    auto st=static_cast<cudaStream_t>(stream);
#define R7F_PAGED(M) cow_paged_qk<M><<<grid,256,0,st>>>(q,grp,ids,steps,int(cap),int(s.page_size),int(s.n_head_kv),stride,scratch,calls)
    switch(mode) {
        case 0: R7F_PAGED(0); break;
        case 2: R7F_PAGED(2); break;
        case 5: R7F_PAGED(5); break;
        case 6: R7F_PAGED(6); break;
        default: return false;
    }
#undef R7F_PAGED
    const auto mass=size_t(chunks)*s.n_head;
    launch_merge(attn_merge_v2(),scratch,scratch+mass*HD,scratch+mass*(HD+1),
                 chunks,steps,out,stride,unsigned(s.n_head),unsigned(grp.n_q),st);
    // Leave launch errors to the verifier. Do not enqueue a second writer.
    return true;
}

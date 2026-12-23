#include "haro/kernels/qsa_radix_topk_cuda.cuh"
#include <cuda_runtime.h>
namespace haro::phase102::qsa {
namespace {
__device__ __forceinline__ float head_dot(float4 k,float4 q) {
    float v=__fmul_rn(k.x,q.x);
    v=__fmaf_rn(k.y,q.y,v);
    v=__fmaf_rn(k.z,q.z,v);
    v=__fmaf_rn(k.w,q.w,v);
    #pragma unroll
    for(int bit=16;bit>0;bit>>=1)
        v=__fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,bit));
    return v;
}
// Preserve chronological order across warps. The scratch array is shared
// by successive scans, so all readers must finish before the next write.
__device__ __forceinline__ U32 before(U32 value,U32* totals) {
    const U32 warp=threadIdx.x/32,lane=threadIdx.x%32;
    U32 v=value;
    #pragma unroll
    for(U32 delta=1;delta<32;delta*=2) {
        const auto x=__shfl_up_sync(0xffffffffu,v,delta);
        if(lane>=delta) v+=x;
    }
    if(lane==31) totals[warp]=v;
    __syncthreads();
    U32 earlier=v-value;
    #pragma unroll
    for(U32 i=0;i<7;++i) if(i<warp) earlier+=totals[i];
    __syncthreads();
    return earlier;
}
}
extern "C" __global__ void __launch_bounds__(256)
h102_flat(U32* map,mem::Arena a,U32* error) {
    const U32 r=blockIdx.x*lanes+threadIdx.x;
    if(r>=a.rows) return;
    const U64 addr=r<a.shared_count?U64(a.shared_base)+r:U64(a.private_base)+(r-a.shared_count);
    if(addr>=a.physical_rows) atomicOr(error,1u);
    else map[r]=U32(addr);
}
extern "C" __global__ void __launch_bounds__(256)
h102_scores(const float4* pool,const float4* tail,const float4* heads,
            const U32* map,Shape s,U32* scores,Control* ctrl) {
    const U32 row=8u*blockIdx.x+threadIdx.x/32, lane=threadIdx.x%32;
    const U32 q=blockIdx.y,n=ctrl->lengths[q],end=n/4;
    if(n==0 || n>s.cells || end<s.arena.shared_count || width(n)>s.cap) {
        if(!row && !lane) atomicOr(ctrl->status+q,2u);
        return;
    }
    if(row>end) return;
    float4 k;
    if(row==end) k=tail[32*q+lane];
    else {
        const U32 address=map[row];
        if(address>=s.arena.physical_rows) {
            if(!lane) atomicOr(ctrl->status+q,4u);
            return;
        }
        k=pool[U64(address)*32+lane];
    }
    float score=0.f;
    #pragma unroll
    for(U32 h=0;h<4;++h) {
        float d=head_dot(k,heads[(q*4+h)*32+lane]);
        // Diagnose each head before rectification can hide an infinity or NaN.
        if(!lane && (__float_as_uint(d)&0x7f800000u)==0x7f800000u) atomicOr(ctrl->status+q,8u);
        score=__fadd_rn(score,d>0.f?d:0.f);
    }
    if(!lane) {
        if(row==end && (n&3u)) score=__fadd_rn(score,1.e9f);
        const U32 bits=__float_as_uint(score);
        if((bits&0x7fffffffu)>=0x7f800000u) atomicOr(ctrl->status+q,8u);
        scores[U64(q)*s.arena.rows+row]=bits;
    }
}
extern "C" __global__ void __launch_bounds__(256)
h102_radix(const U32* scores,Shape s,U32* out,Control* ctrl) {
    __shared__ U32 bins[256],sums[8],chosen,left,bad;
    const U32 q=blockIdx.x,t=threadIdx.x,n=ctrl->lengths[q],k=width(n);
    if(t==0) {
        bad=ctrl->status[q];chosen=0;left=k;
        if(!n || n>s.cells || n/4<s.arena.shared_count || k>s.cap) bad|=16u;
    }
    __syncthreads();
    if(bad) {if(!t) ctrl->status[q]=bad;return;}
    // Finish sampling the entry guard before any lane updates it.
    __syncthreads();
    auto row=scores+U64(q)*s.arena.rows;
    for(U32 i=t;i<=n/4;i+=lanes) if(!key(row[i])) atomicOr(&bad,32u);
    __syncthreads();
    if(bad) {if(!t) ctrl->status[q]=bad;return;}
    auto ids=out+U64(q)*s.cap;
    if(k==n) {
        for(U32 i=t;i<n;i+=lanes) ids[i]=i;
        return;
    }
    const U32 count=(n+3)/4;
    U32 mask=0;
    #pragma unroll 1
    for(int bit=24;bit>=0;bit-=8) {
        const U32 prefix=chosen,quota_left=left;
        bins[t]=0;
        __syncthreads();
        for(U32 i=t;i<count;i+=lanes) {
            const U32 code=key(row[i]);
            if((code&mask)==prefix) atomicAdd(bins+((code>>bit)&255u),weight(n,i));
        }
        __syncthreads();
        const U32 digit=255-t;
        const U32 mass=bins[digit];
        const U32 prior=before(mass,sums);
        if(prior<quota_left && prior+mass>=quota_left) {
            chosen=prefix|(digit<<bit);
            left=quota_left-prior;
        }
        mask|=255u<<bit;
        __syncthreads();
    }
    const U32 begin=cut(count,t),end=cut(count,t+1),th=chosen;
    U32 higher=0,equal=0;
    for(U32 i=begin;i<end;++i) {
        const auto value=key(row[i]);
        if(value==th) equal+=weight(n,i);
        if(value>th) higher+=weight(n,i);
    }
    const auto preceding=before(equal,sums);
    U32 allowance=left>preceding?min(equal,left-preceding):0;
    U32 p=before(higher+allowance,sums);
    for(U32 i=begin;i<end;++i) {
        U32 value=key(row[i]);
        if(value<th) continue;
        U32 keep=weight(n,i);
        if(value==th) {keep=min(allowance,keep);allowance-=keep;}
        if(p+keep>k) {atomicOr(ctrl->status+q,64u);return;}
        for(U32 j=0;j<keep;++j) ids[p++]=4*i+j;
    }
    if(t==255 && p!=k) atomicOr(ctrl->status+q,64u);
}

namespace {
void check(cudaError_t x) {if(x!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(x));}
}
void MappedBatch::install(const Shape& s,const Buffers& b,const Words& lengths,cudaStream_t stream) {
    require(stream && !stream_,"map install requires fresh binding");
    preflight(s,b,lengths);
    check(cudaMemsetAsync(b.control->status,0,sizeof(U32),stream));
    h102_flat<<<(s.arena.rows+255)/256,256,0,stream>>>(b.map.data,s.arena,b.control->status);
    check(cudaGetLastError());
    U32 bad=1;
    check(cudaMemcpyAsync(&bad,b.control->status,sizeof(U32),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    require(bad==0,"map failed");
    // Reset once, after installation. A failed replay remains sticky through
    // all later graph nodes until the caller discards this binding.
    check(cudaMemsetAsync(b.control->status,0,sizeof(b.control->status),stream));
    shape_=s;buffers_=b;stream_=stream;
}
// The producer and selector run on one stream. Do not clear producer errors.
void launch_radix1024(const RadixLayout&, U32, cudaStream_t);
namespace {
RadixLayout layout(const Shape& s,const Buffers& b) {
    return {s.arena.rows,s.cap,quota,{b.scores.data,b.scores.words},
            {b.control->lengths,32},b.output,{b.control->status,32}};
}
}
void MappedBatch::install1024(const Shape& s,const Buffers& b,const Words& lengths,
                             DeviceLimits limits,cudaStream_t stream) {
    preflight(s,b,lengths);
    check_radix(layout(s,b),lengths,{},limits);
    install(s,b,lengths,stream);
    radix1024_=true;
}
void MappedBatch::enqueue(cudaStream_t stream) const {
    require(stream && stream==stream_,"map absent or foreign stream");
    const auto& b=buffers_;
    auto f4=[](const float* p){return reinterpret_cast<const float4*>(p);};
    dim3 grid((shape_.arena.rows+7)/8,shape_.queries);
    h102_scores<<<grid,256,0,stream>>>(f4(b.pool.data),f4(b.dead.data),f4(b.query.data),
        b.map.data,shape_,b.scores.data,b.control);
    check(cudaGetLastError());
    if(radix1024_) {
        launch_radix1024(layout(shape_,b),shape_.queries,stream);
        return;
    }
    h102_radix<<<shape_.queries,256,0,stream>>>(b.scores.data,shape_,b.output.data,b.control);
    check(cudaGetLastError());
}
void MappedBatch::finish(const Words& expected,cudaStream_t stream) const {
    require(stream && stream==stream_,"finish on foreign stream");
    Control c{};
    check(cudaMemcpyAsync(&c,buffers_.control,sizeof c,cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    check_status(shape_,expected,c);
}
} // namespace haro::phase102::qsa

#include "haro/draft/harotap1_cuda.cuh"
#include <cuda_runtime.h>
#include <cstring>
#include <limits>

namespace haro::draft::tap1 {
namespace {
__device__ __forceinline__ U32 load_word(const Byte* p) {
    return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
}
template<unsigned Bits>
__device__ __forceinline__ void convert(const Byte* packed,float* dest) {
    // One block covers 256 channels. Only the actual row count is launched.
    const U32 row=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
    const U32 at=row*sites+i;
    if constexpr(Bits==8) {
        const Byte* p=packed+row*10260;
        const float scale=__uint_as_float(load_word(p+4*(i/width)));
        const int code=p[20+i];
        dest[at]=__fmul_rn(float(code>127?code-256:code),scale);
    } else if constexpr(Bits==16) {
        dest[at]=__uint_as_float((unsigned(packed[2*at])<<16)|(unsigned(packed[2*at+1])<<24));
    } else dest[at]=__uint_as_float(load_word(packed+4*at));
}
bool disjoint(const void* a,std::size_t n,const void* b,std::size_t m) {
    const auto i=reinterpret_cast<std::uintptr_t>(a),j=reinterpret_cast<std::uintptr_t>(b);
    const auto limit=std::numeric_limits<std::uintptr_t>::max();
    return a && b && n<=limit-i && m<=limit-j && (i+n<=j || j+m<=i);
}
}
extern "C" __global__ void haro_tap1_i8(const Byte* p,float* out) {convert<8>(p,out);}
extern "C" __global__ void haro_tap1_bf16(const Byte* p,float* out) {convert<16>(p,out);}
extern "C" __global__ void haro_tap1_fp32(const Byte* p,float* out) {convert<32>(p,out);}

CudaTransfer::CudaTransfer(ConversionSlot a,ConversionSlot b,float* dst,std::size_t length)
    :slots_{a,b},landing_(dst),words_(length) {}
bool CudaTransfer::begin(const Ticket& t,U64 gen,U32 count) {
    if(started_ || count>window || words_!=std::size_t(count)*sites || !gen ||
       gen==t.snapshot_gen || !landing_ || reinterpret_cast<std::uintptr_t>(landing_)%alignof(float))
        return false;
    const auto& a=slots_[0]; const auto& b=slots_[1];
    if(!a.stream || !b.stream || a.stream==b.stream || !a.done || !b.done || a.done==b.done ||
       !disjoint(a.pinned,a.capacity,b.pinned,b.capacity) ||
       !disjoint(a.device,a.capacity,b.device,b.capacity)) return false;
    for(auto slot:slots_) {
        if(!disjoint(slot.device,slot.capacity,landing_,words_*sizeof(float))) return false;
        for(auto host:slots_) if(!disjoint(host.pinned,host.capacity,slot.device,slot.capacity) ||
           !disjoint(host.pinned,host.capacity,landing_,words_*sizeof(float))) return false;
    }
    ticket_=t;generation_=gen;rows_=count;started_=true;
    return true;
}
bool CudaTransfer::submit(const Descriptor& d,const Byte* p) {
    if(!started_ || sealed_ || !p || !(d.source==ticket_) || d.private_gen!=generation_ ||
       d.slot>1 || d.serial%2!=d.slot || busy_[d.slot] || submitted_>=rows_ ||
       d.first!=submitted_ || d.serial!=submitted_/chunk_rows ||
       d.rows!=((rows_-submitted_<chunk_rows)?rows_-submitted_:chunk_rows)) return false;
    if(layout(ticket_,d.encoding).row_stride!=d.stride) return false;
    const std::size_t bytes=d.rows*d.stride;
    auto& s=slots_[d.slot];
    if(bytes>s.capacity) return false;
    std::memcpy(s.pinned,p,bytes);
    busy_[d.slot]=true;drained_=false;
    if(cudaMemcpyAsync(s.device,s.pinned,bytes,cudaMemcpyHostToDevice,s.stream)!=cudaSuccess) return false;
    const dim3 grid(sites/256,d.rows);
    auto* dst=landing_+d.first*sites;
    switch(d.encoding) {
    case Encoding::sint8: haro_tap1_i8<<<grid,256,0,s.stream>>>(s.device,dst);break;
    case Encoding::bf16: haro_tap1_bf16<<<grid,256,0,s.stream>>>(s.device,dst);break;
    case Encoding::fp32: haro_tap1_fp32<<<grid,256,0,s.stream>>>(s.device,dst);break;
    default:return false;
    }
    if(cudaPeekAtLastError()!=cudaSuccess || cudaEventRecord(s.done,s.stream)!=cudaSuccess) return false;
    expected_[d.slot]=d;submitted_+=d.rows;
    return true;
}
Completion CudaTransfer::wait(U32 slot) {
    if(slot>1 || !busy_[slot] || cudaEventSynchronize(slots_[slot].done)!=cudaSuccess) return {};
    busy_[slot]=false;
    finished_+=expected_[slot].rows;
    return {expected_[slot],true};
}
bool CudaTransfer::seal_private() {
    if(!started_ || sealed_ || busy_[0] || busy_[1] || submitted_!=rows_ || finished_!=rows_) return false;
    sealed_=true;drained_=true;
    return true;
}
void CudaTransfer::abort_and_drain() noexcept {
    bool clean=true;
    for(unsigned i=0;i<2;++i) if(busy_[i]) {
        if(cudaStreamSynchronize(slots_[i].stream)!=cudaSuccess) clean=false;
        else busy_[i]=false;
    }
    sealed_=true;drained_=clean;
}
} // namespace haro::draft::tap1

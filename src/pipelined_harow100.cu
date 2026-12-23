// SPDX-License-Identifier: Apache-2.0
#include "haro/kv/pipelined_harow100.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace haro::kv::p110 {
// No FP conversions. The persistent image includes all ring offsets and GDN.
// 16-byte copies are exact since all HAROW100 extents are 256-byte aligned.
__global__ void scatter_initial_110(uint4* __restrict__ dst,
                                    const uint4* __restrict__ src,U32 words) {
    const U32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<words) dst[i]=src[i];
}
namespace {
void checked(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void require(bool ok) { if(!ok) throw std::logic_error("pipeline ownership or layout"); }
struct Event {
    cudaEvent_t event=nullptr;
    Event() {checked(cudaEventCreate(&event));}
    Event(const Event&)=delete;
    ~Event() {cudaEventDestroy(event);}
    void mark(cudaStream_t s) const {checked(cudaEventRecord(event,s));}
    void after(cudaStream_t s) const {checked(cudaStreamWaitEvent(s,event,0));}
    void wait() const {checked(cudaEventSynchronize(event));}
    float elapsed(const Event& origin) const {
        float ms=0;
        checked(cudaEventElapsedTime(&ms,origin.event,event));
        return ms;
    }
};
struct Stream {
    cudaStream_t value=nullptr;
    Stream() {checked(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}
    ~Stream() {cudaStreamDestroy(value);}
    Stream(const Stream&)=delete;
    void sync() const {checked(cudaStreamSynchronize(value));}
};
struct Memory {
    Byte* device=nullptr;
    void* pin=nullptr;
    Byte* host=nullptr;
    Memory()=default;
    Memory(const Memory&)=delete;
    ~Memory() {
        if(pin) cudaFreeHost(pin);
        if(device) cudaFree(device);
    }
    void allocate(U64 n,bool stage) {
        checked(cudaMalloc(reinterpret_cast<void**>(&device),n));
        if(stage) {
            checked(cudaHostAlloc(&pin,n+4095,cudaHostAllocDefault));
            auto p=reinterpret_cast<std::uintptr_t>(pin);
            host=reinterpret_cast<Byte*>((p+4095u)&~std::uintptr_t(4095));
        }
    }
};
struct Mark {
    Event dma_start,dma_end,use_start,use_end;
    bool began=false,ended=false;
};
class CudaQueue final : public Queue {
    Stream dma_, ordered_;
    Event origin_;
    Memory image_,slot_[2];
    std::array<Mark,64> marks_;
    U64 size_, next_=0;
    U64 drained_=0;
public:
    explicit CudaQueue(U64 n):size_(n) {
        require(n && n<=125164288 && !(n%256));
        image_.allocate(n,false);
        for(auto& s:slot_) s.allocate(capacity,true);
        origin_.mark(dma_.value);
        origin_.after(ordered_.value);
    }
    ~CudaQueue() override {cancel_and_drain();}
    Byte* acquire(const Job& j) override {
        require(j.index==next_ && j.slot==j.index%2 && j.epoch==j.index/2 &&
                next_<marks_.size() && j.disk<=capacity && j.payload<=j.disk);
        if(next_>=2) marks_[next_-2].dma_end.wait();
        return slot_[j.slot].host;
    }
    void copy(const Job& j) override {
        require(j.index==next_ && j.slot==next_%2 && next_<marks_.size());
        auto& s=slot_[j.slot];
        auto& e=marks_[next_];
        if(next_>=2) {
            auto& previous=marks_[next_-2];
            require(previous.ended || (!previous.began && next_-2<drained_));
            if(previous.ended) previous.use_end.after(dma_.value);
        }
        e.dma_start.mark(dma_.value);
        checked(cudaMemcpyAsync(s.device,s.host,j.payload,cudaMemcpyHostToDevice,dma_.value));
        e.dma_end.mark(dma_.value);
        ++next_;
    }
    const Byte* begin(const Job& j) override {
        require(j.index<next_ && j.slot==j.index%2 && next_-j.index<=2);
        auto& e=marks_[j.index];
        require(!e.began);
        e.dma_end.after(ordered_.value);
        e.use_start.mark(ordered_.value);
        e.began=true;
        return slot_[j.slot].device;
    }
    void scatter(const Job& j,const Byte* src) override {
        require(j.kind==Kind::initial && j.initial_offset<=size_ &&
                j.payload<=size_-j.initial_offset && j.payload && !(j.payload%16));
        U32 words=j.payload/16;
        scatter_initial_110<<<(words+255)/256,256,0,ordered_.value>>>(
            reinterpret_cast<uint4*>(image_.device+j.initial_offset),
            reinterpret_cast<const uint4*>(src),words);
        checked(cudaGetLastError());
    }
    void end(const Job& j) override {
        auto& e=marks_.at(j.index);
        require(e.began && !e.ended);
        e.use_end.mark(ordered_.value);
        e.ended=true;
    }
    const Byte* image() const override {return image_.device;}
    void* stream() const override {return ordered_.value;}
    void ordered_ready() override {ordered_.sync();}
    void drain() override {
        dma_.sync(); ordered_.sync();
        drained_=next_;
    }
    void cancel_and_drain() noexcept override {
        cudaStreamSynchronize(dma_.value);
        cudaStreamSynchronize(ordered_.value);
    }
    std::vector<Timing> timings() const override {
        std::vector<Timing> out;
        for(U64 i=0;i<next_;++i) {
            const auto& e=marks_[i];
            out.push_back({i,e.dma_start.elapsed(origin_),e.dma_end.elapsed(origin_),
                e.began ? e.use_start.elapsed(origin_) : -1.f,
                e.ended ? e.use_end.elapsed(origin_) : -1.f});
        }
        return out;
    }
};
} // namespace
std::unique_ptr<Queue> make_cuda_queue(U64 n) {return std::make_unique<CudaQueue>(n);}
} // namespace haro::kv::p110

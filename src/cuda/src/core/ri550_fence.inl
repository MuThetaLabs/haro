// SPDX-License-Identifier: Apache-2.0
// Included once by the CUDA runtime. Host tests supply an ordered stream simulator.
namespace haro::ri550 {
void Fence::drain() noexcept {
    std::lock_guard<std::mutex> lock(gate);
    if (enabled && (std::getenv("HARO_PREFILL_TIMING") || std::getenv("HARO_V095_TRACE")))
        std::fprintf(stderr,"haro ri550: published_layers=%llu promotion_waits=%llu "
                     "reader_waits=%llu promotion_host_wait_ns=%llu\n",
                     (unsigned long long)promotions,(unsigned long long)promotion_waits,
                     (unsigned long long)reader_waits,(unsigned long long)host_wait_ns);
    promotions=promotion_waits=reader_waits=host_wait_ns=0;
    enabled=false;
    for (auto* p : {tail,published}) {
        if (!p) continue;
        auto ev=static_cast<cudaEvent_t>(p);
        if (cudaEventSynchronize(ev)!=cudaSuccess)
            std::fprintf(stderr,"haro ri550: stream error draining hotpin\n");
        cudaEventDestroy(ev);
    }
    if (pinned) cudaFreeHost(pinned);
    pinned=nullptr;
    tail=published=nullptr;
    epoch=0;
    broken=false;
    device=-1;
}

Submission::~Submission() {
    if (!f_) return;
    // Includes failed launches after partial upload. Do not expose the table
    // again, even when the old expert ID returns to the same slot.
    f_->broken=true;
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(cs_));
}

bool Submission::begin(Fence& f,void* cs,bool writer) {
    if (f_) return false;
    lock_=std::unique_lock<std::mutex>(f.gate);
    cs_=cs;
    f_=&f;
    writer_=writer;
    changed_=false;
    published_layers_=0;
    int device=-1;
    if (!f.enabled || f.broken || !f.epoch || cudaGetDevice(&device)!=cudaSuccess || device!=f.device)
        return false;
    // The preceding submission may be a reader or a writer. The mutex stays
    // held through publication of the next event, not just address lookup.
    if (f.tail) ++(writer ? f.promotion_waits : f.reader_waits);
    return !f.tail || cudaStreamWaitEvent(static_cast<cudaStream_t>(cs),
                                          static_cast<cudaEvent_t>(f.tail),0)==cudaSuccess;
}

bool Submission::publish(unsigned long long* table,int layer,const uint64_t* row) {
    if (!f_ || !writer_ || !table || !row || unsigned(layer)>=layers) return false;
    const uint64_t bit=uint64_t(1)<<layer;
    if (published_layers_ & bit) return false; // no alias of an in-flight pinned source
    published_layers_|=bit;
    if (!changed_) {
        // The CPU mirror can change again before a copy has completed.
        // Retain an immutable, pinned DMA source until its writer retires.
        if (f_->published) {
            auto prev=static_cast<cudaEvent_t>(f_->published);
            const auto start=std::chrono::steady_clock::now();
            if (cudaEventSynchronize(prev)!=cudaSuccess || cudaEventDestroy(prev)!=cudaSuccess) return false;
            f_->host_wait_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-start).count();
            f_->published=nullptr;
        }
        if (!f_->pinned && cudaHostAlloc(reinterpret_cast<void**>(&f_->pinned),
                    layers*experts*sizeof(uint64_t),cudaHostAllocDefault)!=cudaSuccess) return false;
        changed_=true;
    }
    ++f_->promotions;
    const size_t offset=size_t(layer)*experts;
    auto* src=f_->pinned+offset;
    std::memcpy(src,row,experts*sizeof(uint64_t));
    return cudaMemcpyAsync(table+offset,src,experts*sizeof(uint64_t),cudaMemcpyHostToDevice,
                           static_cast<cudaStream_t>(cs_))==cudaSuccess;
}

bool Submission::finish() {
    if (!f_) return true;
    if (f_->broken) return false;
    const auto cs=static_cast<cudaStream_t>(cs_);
    auto record=[&](void*& dst) {
        cudaEvent_t ev=nullptr;
        if (cudaEventCreateWithFlags(&ev,cudaEventDisableTiming)!=cudaSuccess) return false;
        if (cudaEventRecord(ev,cs)!=cudaSuccess) {
            cudaEventDestroy(ev);
            return false;
        }
        // No event is re-recorded. CUDA retains the old record for all
        // enqueued waits until completion, even after its handle is released.
        void* prev=dst;
        dst=ev;
        return !prev || cudaEventDestroy(static_cast<cudaEvent_t>(prev))==cudaSuccess;
    };
    if (changed_ && (f_->epoch==UINT64_MAX || !record(f_->published))) return false;
    if (!record(f_->tail)) return false;
    if (changed_) ++f_->epoch;
    f_=nullptr;
    lock_.unlock();
    return true;
}
} // namespace haro::ri550

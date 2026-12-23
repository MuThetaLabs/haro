#pragma once
#include "haro/kernels/qsa_radix1024.hpp"
#include <cuda_runtime_api.h>

namespace haro::phase102::qsa {
// Standalone reference for validated score planes. The status and length
// readback must finish before the caller may consume any output.
void select_checked(const RadixLayout&, const Words& lengths, const Words& identity_pages,
                    DeviceLimits, cudaStream_t);
// Bind once outside graph capture. The caller owns the device spans and the
// pinned length array until completion. Serialize all work on the same stream.
class MappedBatch {
public:
    MappedBatch()=default;
    MappedBatch(const MappedBatch&)=delete;
    MappedBatch& operator=(const MappedBatch&)=delete;
    void install(const Shape&,const Buffers&,const Words& lengths,cudaStream_t);
    // The original install() selects the 256-thread control.
    void install1024(const Shape&, const Buffers&, const Words& lengths, DeviceLimits, cudaStream_t);
    // Upload or produce control->lengths in stream order before enqueue.
    // A graph may capture this method with the installed fixed geometry.
    void enqueue(cudaStream_t) const;
    // Join the stream and reject a whole batch on any failed status.
    void finish(const Words& expected,cudaStream_t) const;
private:
    bool radix1024_=false;
    Shape shape_{};
    Buffers buffers_{};
    cudaStream_t stream_=nullptr;
};
} // namespace haro::phase102::qsa

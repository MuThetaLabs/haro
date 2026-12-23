#pragma once
#include "haro/draft/harotap1.hpp"
#include <cuda_runtime_api.h>

namespace haro::draft::tap1 {
// The engine leases disjoint pinned/device reservations, streams and events.
// Keep all leases quarantined if drained() is false after a submission failure.
struct ConversionSlot {
    Byte* pinned;
    Byte* device;
    std::size_t capacity;
    cudaStream_t stream;
    cudaEvent_t done;
};
class CudaTransfer final : public Transfer {
public:
    CudaTransfer(ConversionSlot a,ConversionSlot b,float* private_landing,std::size_t words);
    CudaTransfer(const CudaTransfer&)=delete;
    CudaTransfer& operator=(const CudaTransfer&)=delete;
    bool begin(const Ticket&,U64,U32) override;
    bool submit(const Descriptor&,const Byte*) override;
    Completion wait(U32) override;
    bool seal_private() override;
    void abort_and_drain() noexcept override;
    bool drained() const noexcept {return drained_;}
private:
    ConversionSlot slots_[2];
    float* landing_;
    std::size_t words_;
    Descriptor expected_[2]{};
    Ticket ticket_{};
    U64 generation_=0;
    U32 rows_=0,submitted_=0,finished_=0;
    bool busy_[2]{},started_=false,sealed_=false,drained_=true;
};
} // namespace haro::draft::tap1

#include "haro/kv/harow100_cuda.cuh"

namespace haro::kv::w100 {
// The host verifies counts, slot uniqueness, complete DMA events and tickets.
// This gather performs no floating point arithmetic on the quantized words.
__global__ void gather_page_words(const unsigned* arrival,const unsigned* slots,
                                  unsigned* ordered,unsigned count) {
    const unsigned i=blockIdx.x;
    if(i>=count || count>48) return;
    const unsigned src=slots[i];
    if(src>=count) return;  // rejected by the host prior to launch
    constexpr unsigned stride=36864/sizeof(unsigned);
    for(unsigned j=threadIdx.x;j<stride;j+=blockDim.x)
        ordered[i*stride+j]=arrival[src*stride+j];
}
// One plane/head of 512 BF16 rows. Caller supplies first=(end-64)%capacity.
// No allocations, conversion, scoring or attention reduction changes.
__global__ void scatter_recent_words(const unsigned* recent,unsigned* ring,
                                     unsigned first,unsigned capacity) {
    const unsigned i=blockIdx.x;
    if(i>=512 || first>=capacity || capacity<512) return;
    const unsigned slot=i>=capacity-first ? i-(capacity-first) : first+i;
    for(unsigned j=threadIdx.x;j<128;j+=blockDim.x)
        ring[static_cast<unsigned long long>(slot)*128+j]=recent[i*128+j];
}
} // namespace haro::kv::w100

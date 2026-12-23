// SPDX-License-Identifier: Apache-2.0
// Optional byte-copy fallback for a mapped pinned source. Dispatch only for
// validated requests. The scheduler must also wait for the completion event
// and reject any failed descriptor before submitting dependent work.
#include <cuda_runtime.h>
#include <stdint.h>
struct HaroTransfer111 {
    uint64_t session, epoch, pack;
    uint32_t layer, expert, slot, rate;
};
extern "C" __global__ void haro_prefetch_111(
        const uint4* __restrict__ layer_source, uint4* __restrict__ bank,
        const HaroTransfer111* __restrict__ transfers, unsigned* failure,
        uint64_t session, uint64_t epoch, uint64_t pack,
        unsigned layer, unsigned count, unsigned capacity) {
    constexpr unsigned words=1253376/sizeof(uint4);
    const unsigned r=blockIdx.y;
    if(r>=count)return;
    if(count>capacity || capacity>64 || gridDim.y!=count || gridDim.z!=1 ||
       blockDim.y!=1 || blockDim.z!=1 || layer>=50){
        atomicExch(failure,1u);return;
    }
    const auto op=transfers[r];
    if(op.session!=session || op.epoch!=epoch || op.pack!=pack || op.layer!=layer ||
       op.rate!=4 || op.expert>=512 || op.slot>=capacity){
        atomicExch(failure,1u);return;
    }
    for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<words;j+=blockDim.x*gridDim.x)
        bank[op.slot*words+j]=layer_source[op.expert*words+j];
}

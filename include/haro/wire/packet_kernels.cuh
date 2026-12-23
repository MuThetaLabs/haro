// SPDX-License-Identifier: Apache-2.0
#pragma once
// Private device buffers. Launch in order on a producer stream. No CUDA
// context is created by including this file or by building the offline target.
#if defined(__CUDACC__)
#include <cuda_runtime_api.h>
#endif
namespace haro::wire {
using U32 = unsigned;
using Byte = unsigned char;
struct PageSpec { U32 bits, groups, owner, epoch, page, advisory; };
struct PageJob {
    const Byte* frame;
    U32 size;
    PageSpec spec;
    float* dst;
    U32 float_count;
    Byte* raw;
    U32 raw_bytes;
};
struct SlabSpec { U32 slots, k, epoch, sequence, eos; };
static_assert(sizeof(U32)==4);
#if defined(__CUDACC__)
// Device descriptors must remain immutable through stream completion.
cudaError_t expand_batch(const PageJob*,U32,U32*,cudaStream_t);
extern "C" {
__global__ void haro_check_pages(const PageJob*,U32,U32*);
__global__ void haro_expand_pages(const PageJob*,U32,U32*);
// One warp per group. Scratch holds two zero-initialized words (width,error).
__global__ void haro_span(const Byte*, PageSpec, U32*);
__global__ void haro_pack_page(const Byte*, PageSpec, const U32*, Byte*);
__global__ void haro_seal_page(Byte*, PageSpec, const U32*);
// Reset error to zero before validation. Never expose a sink on nonzero error.
__global__ void haro_check_page(const Byte*, U32, PageSpec, U32*);
__global__ void haro_expand_page(const Byte*, PageSpec, U32*, float*, Byte*);
// One 128-thread block. Each verified input group has n windows, C rows
// per window and eight reserved positions per row. The bound is K or 131072.
__global__ void haro_guard_windows(const U32*, const U32*, U32, SlabSpec,
                                   U32*, U32*, U32*, U32*);
// One 128-thread block per slot. A single contiguous copy covers all rows.
__global__ void haro_pack_slab(const U32*, const U32*, const U32*, const U32*, SlabSpec, U32*);
}
#endif
} // namespace haro::wire

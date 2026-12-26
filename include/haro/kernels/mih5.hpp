// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

namespace haro::kernels::mih5 {

// The caller owns the slab, plan and workspace throughout graph replay.
// A layer points to its 256 validated Expert records. In a grouped plan,
// ptr[g] points to a copy of one such record at fixed stride 8.
struct LayerView {
    const uint8_t* base;
    unsigned clusters;
};

constexpr size_t scratch_bytes(size_t hits) noexcept {
    // Per sorted hit: normalized rotation, rank projection and GU/SwiGLU.
    return hits*(2048+32+1024)*sizeof(float);
}

// One representative per sorted GU hit. All other scratch offsets stay fixed.
constexpr size_t wide_scratch_bytes(size_t hits) noexcept {
    return scratch_bytes(hits)+hits*sizeof(int32_t);
}
constexpr int wide_tile(int n,int requested=16,bool bounded=false) noexcept {
    return n<(bounded ? 8 : 16) || n>32 || (requested!=8 && requested!=16) ? 0 : requested;
}

// ptr, start, count, dst and tok reside on the device. A sorted entry j in
// [start[g],start[g+1]) consumes x[tok[j]] and writes out[dst[j]].
int grouped(LayerView layer,const unsigned long long* ptr,const int32_t* start,
            const int32_t* count,const int32_t* dst,const int32_t* tok,
            int64_t capacity,int64_t tokens,const float* x,void* scratch,
            float* out,void* stream, bool owner=false,int tile=8,bool bounded=false);

// Host-planned, one expert at a time. Sorted output, no scatter. Reuse a
// caller-owned slab in bounded slices even for very long prompts.
int prefill(LayerView layer,int expert,int64_t hits,const int32_t* tok,
            int64_t tokens,const float* x,void* scratch,size_t bytes,
            float* out,void* stream);
} // namespace haro::kernels::mih5

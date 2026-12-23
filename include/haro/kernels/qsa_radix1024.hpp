// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/qsa_radix_topk.hpp"

namespace haro::phase102::qsa {
struct DeviceLimits {
    U32 sm, threads_per_block, warp_width, shared_per_block;
};

struct RadixLayout {
    U32 stride, pitch, k;
    View<const U32> scores, lengths;
    View<U32> output, status;
};

// Validate a known device before capture. Never reinterpret a Splat page map
// as a flat cell array. Nonidentity maps stay on the original page selector.
void check_device(DeviceLimits limits);
void check_radix(const RadixLayout&, const Words& lengths, const Words& page_map,
                 DeviceLimits limits);
} // namespace haro::phase102::qsa

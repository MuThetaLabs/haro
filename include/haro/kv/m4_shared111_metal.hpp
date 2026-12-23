// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(__APPLE__) && defined(__OBJC__) && defined(__cplusplus)
#import <Metal/Metal.h>
#include "haro/kv/m4_shared111.hpp"
#include <stdexcept>

namespace haro::kv::shared111 {
// Compile in the backend's Objective-C++ translation unit with ARC.
// The region retains the Metal object. The deallocator retains only storage.
inline id<MTLBuffer> bind_shared(Region& r,id<MTLDevice> device){
    if(r.bound() || !device || !device.hasUnifiedMemory)
        throw std::invalid_argument("shared allocation required");
    auto owner=r.owner();
    id<MTLBuffer> b=[device newBufferWithBytesNoCopy:r.data()
                       length:static_cast<NSUInteger>(r.size())
                       options:MTLResourceStorageModeShared
                       deallocator:^(void*,NSUInteger){ (void)owner; }];
    if(!b)throw std::runtime_error("Metal mapping failed");
    std::shared_ptr<void> guard((__bridge_retained void*)b,
        [](void* ref){ (void)(__bridge_transfer id<MTLBuffer>)ref; });
    r.bind(guard,b.contents,b.length,b.storageMode==MTLStorageModeShared,false);
    return b;
}
} // namespace haro::kv::shared111
#endif

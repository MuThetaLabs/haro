// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/ri550.hpp"
#include "haro/kernels/mih6.hpp"
#include <cuda_runtime.h>
#include <memory>

namespace haro::core {
// A reader lease spans all kernel submissions that could dereference one
// ownership epoch. Directory memory is owned by the parent MihRuntime.
struct Runtime6 {
    using U=uint32_t;
    using W=uint64_t;
    struct Snapshot {ri554::Entry removed,added,owner; U epoch;};
    struct Flight {Snapshot* host=nullptr;cudaEvent_t done=nullptr;bool pending=false;};
    std::unique_ptr<::haro::mih6::Reader> reader;
    const uint8_t* host=nullptr;
    const uint8_t* directory=nullptr;
    bool registered=false,dma=false,adaptive=false,ahead=false;
    W reserve=0,limit=0,promote_limit=0;
    ri554::Pool pool;
    std::unique_ptr<ri554::Pool> shadow;
    W shadow_bytes=0,policy_bytes=0;
    uint8_t* gather=nullptr;
    ri554::Binding binding{};
    ri554::Map* map=nullptr;
    ri550::Fence fence;
    cudaStream_t copy=nullptr,writer=nullptr;
    Flight ring[3]{};
    void* stripe=nullptr;
    ri554::Mask* mask=nullptr;
    cudaEvent_t ready[2]{},down[2]{},masked=nullptr;
    unsigned long long* counters=nullptr;
    W moves=0,migrated=0,skipped=0,staged=0,demands=0,waves=0;
    W next_stripe=0,incarnation=0,wasted=0,prefetched=0,useful=0;
    U predicted[40]{},guess=ri554::cold,guess_k=0;
    U losses=0,recent=ri554::cold,displaced=ri554::cold;
    W watch=0;
    uint8_t* hint=nullptr;
    ri554::Tag hint_tag{};
    cudaEvent_t hint_used=nullptr,hint_ready=nullptr;
    bool journal() const {return adaptive || ahead;}
    U policy() const {return 4u|U(dma)*8u|U(adaptive)*16u|U(ahead)*32u|(gather?64u:0u);}
    bool init(std::unique_ptr<::haro::mih6::Reader>,const uint8_t*,W,W,W,
              const std::vector<U>&,bool,bool,bool,std::string&);
    ~Runtime6();
    bool room() const;
    bool begin(ri550::Submission&,cudaStream_t,bool write=false);
    bool commit(const int32_t*,int,const ri554::Journal&);
    kernels::mih6::View view6(U layer) const;
    W resolve6(U id) const;
    bool project_staged6(const kernels::mih6::Partial&,const kernels::mih6::Bank*,
                         cudaStream_t,bool last_stripe);
};
} // namespace haro::core

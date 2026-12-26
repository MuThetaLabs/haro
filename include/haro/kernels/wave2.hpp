// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/wave2_layout.hpp"
#include "haro/kernels/mih5_v2.hpp"

namespace haro::kernels::mih5::v3 {
// This entry consumes an already validated global plan. No narrow plan CTA.
int forest_panels(LayerView,v2::Routes,int,int,const float*,void*,size_t,float*,void*,int,int);
}
namespace haro::kernels::w2 {
using wave2::Node;
using wave2::Binding;
struct Slot {
    float* state;
    uint8_t *keys,*values;
};
static_assert(sizeof(Slot)==24);
struct Tree {
    const Node* node;
    const Binding* binding;
    const uint32_t* events;
    int t,n_events,cap;
    // Single-token flights index persistent roots directly, never Entries[32].
    const Slot* single=nullptr;
    int layer_words=0, ordinal=0;
    uint64_t kv_stride=0;
};
struct Entries {
    const float* state[32];
    const float* history[32];
};
struct Route {
    int t,cap;
    uint32_t *ctrl,*chunks,*count,*base,*work;
    int32_t *ids,*dst,*tok,*compact,*start;
    unsigned long long* ptr;
    float* weights;
    mih5::v2::Header* header;
    mih5::v2::Segment* segments;
    mih5::LayerView layer;
    mih5::v2::Routes routes;
};
struct Patch { uint32_t *live,*shadow; uint32_t words; };
void linear_w2(int*,int,void*);
void append_q4_w2(Tree,int,int,int,int,const uint16_t*,uint8_t*,uint8_t*,const float*,float*,void*);
void store_q4_w2(Tree,const uint8_t*,void*);
void exchange_w2(const Patch*,int,void*);
void taps_w2(Tree,int,int,const float*,const float*,float*,void*);
void plan_w2(Route,void*);
void check_finite_w2(const float*,int,uint32_t*,void*);
void journal_w2(Tree,const float*,const float*,float*,int,bool,void*);
void packed_kv_w2(uint16_t*,const float*,const float*,int,uint32_t*,void*);
void path_kv_w2(Tree,int,int,int,const uint16_t*,const float*,float*,float*,float*,void*);
void dfs_w2(Tree,Entries,const float*,const float*,float*,const float*,const float*,const float*,
            const float*,float*,float*,float*,uint32_t*,void*);
void restore_w2(Tree,const float*,const float*,const float*,float*,int,int,uint32_t*,void*);
}

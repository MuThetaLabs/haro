// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/mih5.hpp"
#include <cstdlib>
#include <cstring>

namespace haro::kernels::mih5::v2 {
struct Options {
    bool decode, prefill, canonical, four, t8, scalar;
};
// Freeze dispatch before capture. Changing a schedule requires a new process.
inline const Options& options() {
    static const Options o=[] {
        auto on=[](const char* key) {
#if defined(_MSC_VER)
            char v[2]{};
            size_t n=0;
            return ::getenv_s(&n,v,sizeof v,key)==0 && n==2 && v[0]=='1';
#else
            const char* v=std::getenv(key);
            return v && std::strcmp(v,"1")==0;
#endif
        };
        bool both=on("HARO_MIH5_V2"), pf=both || on("HARO_MIH5_V2_PREFILL");
        return Options{both || on("HARO_MIH5_V2_DECODE"), pf,
            pf || on("HARO_MIH5_CANONICAL_COMBINE"),on("HARO_MIH5_V2_4LAUNCH"),
            on("HARO_MIH5_V2_PF_T8"),on("HARO_MIH5_V2_SCALAR")};
    }();
    return o;
}

struct alignas(16) Header { uint32_t count, generation, status, capacity; };
struct alignas(16) Segment { int32_t group, first, count; uint32_t arrivals; };
static_assert(sizeof(Header)==16 && sizeof(Segment)==16);
inline constexpr int stripe_max=192, hits_max=8*stripe_max;
inline constexpr size_t down_bytes=544*sizeof(float);
constexpr size_t decode_bytes(unsigned tokens,unsigned clusters) {
    return (8192+128*clusters)*size_t(tokens)+8*tokens*(down_bytes+sizeof(Segment))+sizeof(Header)+15;
}
static_assert(decode_bytes(1,16)<=scratch_bytes(8) && decode_bytes(32,16)<=scratch_bytes(256));

inline bool disjoint(const void* a,size_t na,const void* b,size_t nb) {
    const auto x=uintptr_t(a), y=uintptr_t(b);
    if (!x || !y || na>UINTPTR_MAX-x || nb>UINTPTR_MAX-y) return false;
    return x+na<=y || y+nb<=x;
}

// The same ordered hits back both grids and the inverse slot permutation.
// 'group' is the expert ID in host-planned stripes and the group index in decode.
struct alignas(16) Stripe {
    int32_t hits, pairs, octets, reserved;
    int32_t src[hits_max], slot[hits_max];
    Segment pair[hits_max], octet[hits_max];
    size_t upload_bytes() const {
        return octets ? offsetof(Stripe,octet)+sizeof(Segment)*octets
                      : offsetof(Stripe,pair)+sizeof(Segment)*pairs;
    }
};
constexpr size_t stripe_bytes(unsigned n) {
    return sizeof(Stripe)+down_bytes*8*n;
}
static_assert(stripe_bytes(stripe_max)<=4194304);
inline int stripe_rows(int64_t remaining,int64_t hit_capacity,size_t bytes) {
    if (remaining<=0 || hit_capacity<8 || bytes<stripe_bytes(1)) return 0;
    int n=remaining<stripe_max ? int(remaining) : stripe_max;
    if (hit_capacity/8<n) n=int(hit_capacity/8);
    while (stripe_bytes(n)>bytes) --n;
    return n;
}

inline bool make_stripe(Stripe& s,const int32_t* ids,int64_t tokens,bool t8) {
    if (!ids || tokens<1 || tokens>stripe_max) return false;
    s.hits=int(tokens)*8;
    s.pairs=s.octets=s.reserved=0;
    int cnt[256]{}, cur[256];
    for (int h=0;h<s.hits;++h) {
        const int e=ids[h];
        if (unsigned(e)>=256) return false;
        for (int i=h&~7;i<h;++i) if (ids[i]==e) return false;
        ++cnt[e];
    }
    int off=0;
    for (int e=0;e<256;++e) {
        cur[e]=off;
        const int end=off+cnt[e];
        for (int j=off;j<end;j+=2)
            s.pair[s.pairs++]={e,j,end-j<2 ? end-j : 2,0};
        if (t8) for (int j=off;j<end;j+=8)
            s.octet[s.octets++]={e,j,end-j<8 ? end-j : 8,0};
        off=end;
    }
    for (int h=0;h<s.hits;++h) {
        int j=cur[ids[h]]++;
        s.src[j]=h/8;
        s.slot[h]=j;
    }
    return true;
}

// A single synchronous verifier owns this mapped descriptor while in flight.
// No field is shared with retained proposals or the ordinary v3 trace.
struct alignas(16) Flight {
    uint32_t nonce, next, mask, segments;
    uint32_t tc8,tc16,padded,hits;
};
static_assert(sizeof(Flight)==32);
inline constexpr int batch_rows=64;
struct PlanLayout {
    static constexpr int used=8*batch_rows/32, invalid=used+256/32, offsets=invalid+1;
#if defined(__CUDACC__) || defined(__CUDA__)
    __host__ __device__
#endif
    static constexpr bool valid(int hits,int groups) {
        return hits>=8 && hits<=8*batch_rows && hits%8==0 &&
               groups>=1 && groups<=256 && groups<=hits;
    }
};
static_assert(PlanLayout::used==16 && PlanLayout::invalid==24 && PlanLayout::offsets+256==281);
constexpr uint32_t max_nonce=(UINT32_MAX-40u)/41u;
inline bool completed(const Flight& f,uint32_t nonce,int rows,int tile,uint32_t error) {
    return !error && nonce && nonce<=max_nonce && f.nonce==nonce && f.next==nonce*41u+40u &&
        rows>=1 && rows<=batch_rows && (tile==8 || tile==16) && f.hits==unsigned(40*8*rows) &&
        f.segments && f.segments<=f.hits && uint64_t(f.tc8)+f.tc16==f.segments && (tile==16 || !f.tc16) &&
        f.mask==((f.tc8 ? 1u : 0u)|(f.tc16 ? 2u : 0u)) && uint64_t(f.padded)+f.hits==8ull*f.tc8+16ull*f.tc16;
}
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
constexpr int segment_width(int mode,int hits) {
    return mode==16 ? 16 : (mode==8 || (mode==10 && hits>2)) ? 8 : 2;
}
struct Routes {
    const unsigned long long* ptr;
    const int32_t *start,*count,*dst,*tok,*ids;
    const uint8_t* pool;
    uint64_t bytes;
    uint32_t* error;
    const int32_t* step;
    uint32_t layer;
    Flight* flight=nullptr;
};
int decode(LayerView,Routes,int tokens,const float* x,void* scratch,size_t bytes,
           float* out,void* stream,int workers);
int prefill_grouped(LayerView,const Stripe& host,const Stripe* device,const float* x,
                    float* down,size_t bytes,float* out,void* stream);
} // namespace haro::kernels::mih5::v2

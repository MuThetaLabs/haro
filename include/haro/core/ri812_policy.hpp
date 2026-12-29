#pragma once
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <mutex>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <array>
#include <string>
#include <cstring>

namespace haro::w9 {
enum Path : int { Share, Fuse, Split, Down, Pool, Head, Wide, Draft, Suffix, Paths };
struct Options {
    int share=0,fuse=0,ns=0,down=0,slots=0,lm=0,wide=0,draft=0,suffix=0;
    unsigned seen=0;
    std::array<int,Paths> values() const {return {share,fuse,ns,down,slots,lm,wide,draft,suffix};}
    bool any() const {for(int x:values()) if(x) return true; return false;}
};
struct Policy: Options {
    int dev=-1,sm=0,max_x=0;
    uint64_t generation=0;
    uintptr_t stream_key=0;
};
extern Policy owner;
inline const Policy& policy() { return owner; }
constexpr uint64_t mib=1048576;
inline uint64_t plus(uint64_t a,uint64_t b) {
    if (b>UINT64_MAX-a) throw std::overflow_error("W9 byte total");
    return a+b;
}
// HW_INVARIANT: int32 index and eight-way power-of-two set mask.
inline bool shape(int n) { return n>=8 && !(n&(n-1)); }
inline uint64_t cost(int n) {return 147524ull*(unsigned(n)/8)+114700ull;}
struct Quote {
    uint64_t floor=0, outside=0, pending=0, paid=0, split=0;
    bool done=false;
    uint64_t reserve() const {
        return plus(plus(outside,floor),plus(64*mib,plus(pending,split)));
    }
    uint64_t remaining() const {
        return done ? 0 : plus(cost(policy().slots),64+64*mib);
    }
};
extern Quote quote;
void witness(Path path,int width,void* stream,bool eligible=true);
struct Drain { ~Drain(); };
inline int reject(const char* why) {
    std::fprintf(stderr,"RI812_TOTAL reject=1 reason=%s\n",why);
    return 2;
}
struct HeadSite {
    const void* w; const void* x; float* y; int n; void* stream;
};
extern thread_local HeadSite site;
struct Scope {
    HeadSite prior;
    explicit Scope(HeadSite now):prior(site) {site=now;}
    ~Scope(){site=prior;}
};
}
namespace haro::kernels {
bool resources812(bool narrow,bool wide);
bool splatResources812();
bool trial812(int type,const void* w,const void* x,float* y,int k,int out,int n,void* stream);
#define HARO_W9_SLOT_DECLARED 1
// HW_INVARIANT: DFlash2 MultiBatch slot table (24 x 128 bytes) fits the 4096 B by-value ABI.
struct alignas(16) Slot812 {
    const float *q,*kring,*vring,*kblk,*vblk;
    const int32_t *anchor;
    float* part;
    int8_t* xq;
    float* xd;
    const int64_t* tag;
    const int32_t* epoch;
    const void* owner;
    int ring,window,heads,kv,rows,causal,half_ring,order;
};
struct Table812 { Slot812 slot[24]; };
static_assert(sizeof(Slot812)==128 && sizeof(Table812)==3072,"HW_INVARIANT: slot descriptor");
bool df2_slots812(const Table812&,int,void*);
bool df2_resources812();
}

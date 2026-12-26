// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/ri548.hpp"
#include "haro/core/ri556.hpp"
#include "haro/artifact/mih6.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace haro::w3 {
enum class Codec : unsigned { legacy, resident6, df2, forest };
inline bool flag(const char* name) {
    const char* s=std::getenv(name);
    return s && !std::strcmp(s,"1");
}
inline bool splat() { static const bool x=flag("HARO_RI556_W3_SPLAT");return x; }
inline bool batch() { static const bool x=flag("HARO_RI556_W3_BATCH");return x; }
inline bool df2() { static const bool x=flag("HARO_RI549_DF2_BATCH_MIH6");return x; }
enum class Kv { reject, dense, pages };
constexpr Kv decide(int64_t n,int mode,bool fits,int coda,bool forest) {
    if(n<1 || n>4194304 || unsigned(mode)>2 || unsigned(coda)>2)return Kv::reject;
    const bool pages=mode==1 || (mode==2 && (n>262144 || !fits));
    return pages ? (forest || !coda ? Kv::reject:Kv::pages) : (fits && coda!=1?Kv::dense:Kv::reject);
}
constexpr bool placement(bool direct,bool mapped,bool leased,bool active,int policy) {
    return direct ? !mapped && !active && policy==2 : mapped && leased && active && policy!=0;
}
constexpr uint64_t host_bytes(int64_t n,unsigned roots) {
    if(n<1 || n>4194304 || !roots || roots>49)return 0;
    constexpr uint64_t grain=2ull<<20;
    return ((((uint64_t(n)+63)/64)*4*9216+grain-1)/grain)*grain*10*roots;
}
// The mapped trace has a version-2 directory width in bits 8..15.
// One group starts at each local first row. Every other entry stays zero.
inline bool covered(const uint32_t* trace,int pitch,int n,unsigned lo) {
    if(!trace || pitch<1 || pitch>48 || n<1 || n>pitch || (lo!=3 && lo!=4))return false;
    for(int l=0;l<40;++l) {
        int first=0;
        for(int r=0;r<pitch;++r) {
            auto* bins=trace+256*(l*pitch+r);
            if(r<first || r>=n) {
                if(bins[0])return false;
                continue;
            }
            unsigned count=0;
            for(int e=0;e<256;++e) {
                const unsigned k=bins[e]>>8;
                if(k<lo || k>=lo+4 || (bins[e]&255)>unsigned(n-r))return false;
                count+=bins[e]&255;
            }
            if(!count || count%8 || count>unsigned(n-r)*8)return false;
            first+=int(count/8);
        }
        if(first!=n)return false;
    }
    return true;
}
constexpr int ready(int64_t end,int64_t cold,int recent) {
    return end>=cold && end-cold>=recent ? int((end-cold-recent)/64):0;
}
struct RestoreRun {bool sink; int offset,count;};
constexpr RestoreRun rejected_run(int64_t p,int64_t limit,int sink,int ring) {
    if(p<0 || p>=limit || sink<0 || ring<=0)return {false,0,0};
    const bool first=p<sink;
    const int offset=first?int(p):int((p-sink)%ring);
    return {first,offset,int(std::min<int64_t>(limit-p,(first?sink:ring)-offset))};
}
constexpr int width(int c) {return c<1 || c>48?0:std::min(8,std::max(2,48/c));}
// The previous fused head can be narrower than the current sweep after EOS.
constexpr int valid_drafts(int active,int requested,int produced) {
    return std::max(0,std::min({width(active)-1,requested,produced}));
}
constexpr int windows(int c) {return width(c)?(c+48/width(c)-1)/(48/width(c)):0;}
constexpr int group(int c,int window) {
    const int n=windows(c);
    return !n || window<0 || window>=n?0:c/n+(window<c%n);
}
struct Span {uintptr_t ptr; size_t bytes;};
inline bool disjoint(Span x,Span y) {
    if(!x.ptr || !y.ptr || !x.bytes || !y.bytes || x.bytes>UINTPTR_MAX-x.ptr || y.bytes>UINTPTR_MAX-y.ptr)return false;
    return x.ptr+x.bytes<=y.ptr || y.ptr+y.bytes<=x.ptr;
}
constexpr unsigned owners(unsigned n) {return (n+47)/48;}
constexpr unsigned cut(unsigned n,unsigned j) {
    return !n?0:(n/owners(n))*j+std::min(j,n%owners(n));
}
constexpr uint64_t extra(unsigned b) {return 524288ull+40960ull*b+128ull*b+4096ull*(owners(b)+1);}
constexpr uint64_t shadow=ri548::state_bytes+10*8192*4+10*(1536+512+256+1024);
static_assert(shadow==19284480);
// Singleton indexers can modify only the closing block and its spare.
constexpr uint64_t image_bytes(int) {return shadow;}
constexpr unsigned pool_start(unsigned position) {return position/4;}
constexpr uint32_t ticket(uint32_t nonce,unsigned j) {return nonce*16+j+1;}
constexpr bool complete(const uint32_t* s,uint32_t nonce,unsigned n,unsigned j) {
    const auto first=cut(n,j),a=cut(n,j+1)-first;
    return n && n<=512 && j<owners(n) && nonce && s && !s[0] && !s[1] && !s[2] && !s[3] &&
        s[4]==ticket(nonce,j) && s[5]==40 && s[6]==320*a && s[7]==s[4] &&
        s[8]==first && s[9]==a && s[10]==ri556::mask(a) && s[11]==ri556::mask(a>32?a-32:0);
}
inline ri548::Budget protected_budget(int c,uint64_t slot,uint64_t free,uint64_t total,int n) {
    auto z=ri548::budget(c,slot,free,total);
    if(!z.valid || n<1 || n>4194304){z.valid=false;return z;}
    // Two-row append overlay. Include the per-region 256-byte padding.
    const uint64_t each=image_bytes(n);
    wave2::u64 bytes=0,tmp=0;
    z.valid=wave2::product(each,c,bytes) && wave2::align(bytes,ri548::grain,tmp) &&
        wave2::add(z.required,tmp,z.required) && wave2::align(extra(wave2::bucket(c)),ri548::grain,tmp) &&
        wave2::add(z.required,tmp,z.required);
    return z;
}
inline int max_slots(uint64_t slot,uint64_t free,uint64_t total,int n) {
    int a=31,b=512;
    while(a<b){int c=(a+b+1)/2;if(protected_budget(c,slot,free,total,n).fits())a=c;else b=c-1;}
    return a==31?0:a;
}
} // namespace haro::w3

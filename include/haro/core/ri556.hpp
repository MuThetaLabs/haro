// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/ri554.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace haro::ri556 {
enum class Mode : unsigned { baseline, dispatch, segment, last, tile };
inline Mode parse(const char* s) {
    if(s && !std::strcmp(s,"dispatch"))return Mode::dispatch;
    if(s && !std::strcmp(s,"segment"))return Mode::segment;
    if(s && !std::strcmp(s,"last"))return Mode::last;
    if(s && !std::strcmp(s,"tile"))return Mode::tile;
    return Mode::baseline;
}
inline Mode fusion() {
    static const Mode mode=parse(std::getenv("HARO_RI556_FUSION"));
    return mode;
}
inline bool async_commit() {
    static const bool v=[] {const char* s=std::getenv("HARO_RI556_ASYNC_COMMIT");return s && !std::strcmp(s,"1");}();
    return v;
}
constexpr unsigned max_rows=48;
constexpr uint32_t mask(unsigned n) {return n>=32 ? UINT32_MAX : (uint32_t(1)<<n)-1;}
constexpr unsigned width(unsigned n,bool approx) {return !approx || n<=2?2:n<=8?8:16;}
constexpr unsigned shared(unsigned q) {return q==2?4736u:q==8?27136u:47616u;}
struct Job {uint32_t expert, first, count, prefix;};
struct Header {
    uint32_t arrived[max_rows], done[2], jobs, valid, gu_tiles, down_tiles, bins[10];
};
constexpr unsigned header_offset=480512, job_offset=header_offset+sizeof(Header);
static_assert(sizeof(Header)==256 && sizeof(Job)==16 && job_offset+384*sizeof(Job)==486912);
// Version 3 separates mode 4 from the old ticket bit at 18. The low byte
// carries the arithmetic, copy and RI-554 mapping policy. Freeze variants at init.
constexpr uint32_t schedule(Mode mode,bool ticket,unsigned sm,unsigned options,bool paired=false,bool tree=false) {
    return (3u<<24)|(unsigned(tree)<<22)|(unsigned(paired)<<21)|(unsigned(ticket)<<20)|
           (unsigned(mode)<<16)|(sm<<8)|options;
}
inline bool tile_pair() {
    static const bool on=[] {auto p=std::getenv("HARO_RI556_TILE_PAIR");return p && !std::strcmp(p,"1");}();
    return on;
}
inline bool tile_tree() {
    static const bool on=[] {auto p=std::getenv("HARO_RI556_TILE_TREE");return !p || !std::strcmp(p,"1");}();
    return on;
}
constexpr bool tile_admit(unsigned n,bool tree,bool ticket,bool allow_tree) {
    return n>0 && n<=max_rows && (!tree || (ticket && allow_tree));
}
struct alignas(8) Tile {uint16_t job,col0,part,k;};
constexpr unsigned tile_offset=job_offset+384*sizeof(Job),max_tiles=4*8*max_rows;
static_assert(sizeof(Tile)==8 && alignof(Tile)==8 && tile_offset==486912 &&
              tile_offset+max_tiles*sizeof(Tile)==499200 && 499200<=524288-8);
constexpr unsigned strips(unsigned n) {return n<=2 ? 4 : (n+7)/8;}
constexpr unsigned grid(unsigned sms) {return sms>0 && sms<=65535 ? 8*sms : 0;}
constexpr unsigned tile_bytes(unsigned hi) {return hi ? 10368+512*hi : 0;}
static_assert(schedule(Mode::tile,false,86,1)!=schedule(Mode::baseline,true,86,1));
struct Key {
    uint64_t generation=0,epoch=0,scratch=0,bank=0;
    uint32_t mode=0;
    bool operator==(const Key& b) const {
        return generation==b.generation && epoch==b.epoch && scratch==b.scratch && bank==b.bank && mode==b.mode;
    }
};
enum class Phase { free,reserved,running,joined,valid,publishing,published,discard,quarantine };
enum class Fault { none,numeric,invalid,device };
enum class Route { solo,batch,deferred,pipeline,tree };
struct Flight6 {
    Phase phase=Phase::free;
    Fault fault=Fault::none;
    Key key{};
    std::thread::id owner{};
    uint64_t nonce=0;
    int count=0,base=0;
    Route route=Route::solo;
    bool self=false;
    int slot[max_rows]{};
    int32_t tokens[max_rows]{};
    int64_t pos[max_rows]{};
    ri554::Journal accepted{};
    bool batch() const {return route==Route::batch || route==Route::deferred;}
    bool idle() const {return phase==Phase::free;}
    bool mine() const {return owner==std::this_thread::get_id();}
    bool fail(Fault reason) {
        if(fault<reason)fault=reason;
        phase=fault==Fault::device ? Phase::quarantine : Phase::discard;
        return false;
    }
    bool reserve(Key k,int n,Route r,bool keep,int hbase,const int* rows,const int32_t* tok,
                 const int64_t* positions,int64_t start,int bound) {
        if(!idle() || nonce==UINT64_MAX || !k.generation || !k.scratch || !k.bank ||
           n<1 || n>int(max_rows) || !tok || hbase<0 || bound<1)return false;
        key=k;count=n;route=r;self=keep;base=hbase;accepted={};fault=Fault::none;
        if(batch() && (!rows || !positions))return false;
        if(self && ((!batch() && n!=1) || r==Route::deferred || r==Route::tree))return false;
        if(start<0 || start>INT32_MAX-n)return false;
        for(int t=0;t<n;++t) {
            slot[t]=batch()?rows[t]:0;tokens[t]=tok[t];pos[t]=batch()?positions[t]:start+t;
            if(slot[t]<0 || slot[t]>=bound || pos[t]<0 || pos[t]>INT32_MAX)return false;
            if(t && slot[t]==slot[t-1]) {
                if(self || pos[t]!=pos[t-1]+1)return false;
            } else for(int q=0;q<t;++q)if(slot[q]==slot[t])return false;
        }
        ++nonce;owner=std::this_thread::get_id();phase=Phase::reserved;return true;
    }
    bool start() {
        if(phase!=Phase::reserved || !mine())return false;
        phase=Phase::running;return true;
    }
    bool join(uint64_t id,Key k,bool events,bool structural,bool numeric) {
        if(!events)return fail(Fault::device);
        if(phase!=Phase::running || !mine() || nonce!=id || !(key==k) || structural)return fail(Fault::invalid);
        phase=Phase::joined;
        if(numeric)return fail(Fault::numeric);
        return true;
    }
    bool validate(bool ready,bool finite) {
        if(phase!=Phase::joined || !mine() || !ready)return fail(Fault::invalid);
        if(!finite)return fail(Fault::numeric);
        phase=Phase::valid;return true;
    }
    bool publish(uint64_t id,Key k,const ri554::Journal& j) {
        if(phase!=Phase::valid || !mine() || nonce!=id || !(key==k) ||
           j.rows<1 || j.rows>count || (self && j.rows!=count))return fail(Fault::invalid);
        int prev=-1;
        for(int t=0;t<j.rows;++t) {
            const int u=j.indices[t];
            if(u<=prev || u>=count || (!t && u!=0) ||
               (route!=Route::tree && u>prev+1 && slot[u]==slot[u-1]))return fail(Fault::invalid);
            prev=u;
        }
        for(int t=0,z=0;t<count;t++)if(!t || slot[t]!=slot[t-1]) {
            while(z<j.rows && j.indices[z]<t)++z;
            if(z==j.rows || j.indices[z]!=t)return fail(Fault::invalid);
        }
        accepted=j;phase=Phase::publishing;return true;
    }
    bool retire(bool success) {
        if(!success)return fail(Fault::device);
        if(phase!=Phase::publishing || !mine())return false;
        phase=Phase::published;return true;
    }
    bool release() {
        if(!mine() || (phase!=Phase::published && phase!=Phase::discard))return false;
        phase=Phase::free;return true;
    }
};
} // namespace haro::ri556

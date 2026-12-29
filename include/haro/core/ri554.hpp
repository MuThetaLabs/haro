// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/artifact/mih6.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace haro::ri554 {
using u32=uint32_t;
using u64=uint64_t;
constexpr u32 cold=~0u, N=mih6::count, E=256, L=40, slots=8;
constexpr u64 Mi=1ull<<20, quantum=2*Mi;
constexpr u32 bank_bytes[2]={4u<<20,2u<<20};
constexpr int max_records=9, max_waves=(E+2)/3;
constexpr u64 gather_bytes=8ull*mih6::expert_bytes(6);
constexpr u64 gather_size(u32 lo) {return 8ull*mih6::expert_bytes(lo+3);}
static_assert(gather_bytes==9830400 && gather_size(4)==11403264);
// Two k7 experts fit bank 0 and one fits bank 1. A fourth needs a new wave.
static_assert(max_waves==86 && 2*mih6::expert_bytes(7)<=bank_bytes[0] &&
              mih6::expert_bytes(7)<=bank_bytes[1]);
constexpr u32 bytes(u32 k) { return mih6::expert_bytes(k); }
inline bool charge(u64& available,u64 cost) {
    if(cost>available) return false;
    available-=cost;return true;
}
inline bool admit(u64 free,u64 outstanding,u64 reserve,u64& budget) {
    budget=0;
    if(!charge(free,reserve) || !charge(free,outstanding))return false;
    budget=free/quantum*quantum;
    return true;
}
inline bool apart(u64 a,u64 na,u64 b,u64 nb) {
    return a && b && na && nb && na<=UINT64_MAX-a && nb<=UINT64_MAX-b &&
           (a+na<=b || b+nb<=a);
}
struct Extent {u64 offset;u32 first,count;};
struct Entry {u32 id,stamp;};
struct Map {
    u64 generation;
    u32 epoch,reserved;
    Entry slot[N],owner[N];
};
struct Binding {
    const Map* map;
    const uint8_t* alias;
    uint8_t* slab;
    u64 size,generation;
    Extent pools[4];
};
struct Record {u32 e,k,region,offset;};
struct Wave {
    u32 size=0;
    Record records[max_records]{};
    u32 used[2]{};
    bool add(u32 e,u32 k) {
        if(e>=E || k<3 || k>7 || size>=max_records)return false;
        for(u32 r=0;r<2;++r) if(used[r]<=bank_bytes[r] && bytes(k)<=bank_bytes[r]-used[r]) {
            records[size++]={e,k,r,used[r]};
            used[r]+=bytes(k);return true;
        }
        return false;
    }
};
struct Mask {
    u32 bits[8]{};
    bool has(u32 e) const {return e<E && (bits[e/32]&(1u<<(e%32)));}
    bool set(u32 e) {
        if(e>=E || has(e))return false;
        bits[e/32]|=1u<<(e%32);return true;
    }
};
struct Waves {
    Wave list[max_waves]{};
    u32 n=0;
    bool build(const mih6::Expert* rec,const Mask& demands,u32 lo=3) {
        n=0;
        if(lo!=3 && lo!=4)return false;
        for(u32 k=lo+3;k>=lo;--k) for(u32 e=0;e<E;++e) {
            if(!demands.has(e))continue;
            if(rec[e].k<lo || rec[e].k>lo+3 || rec[e].bytes!=bytes(rec[e].k))return false;
            if(rec[e].k!=k)continue;
            u32 j=0;
            while(j<n && !list[j].add(e,k))++j;
            if(j==n) {
                if(n==max_waves)return false;
                list[n]=Wave{};
                if(!list[n++].add(e,k))return false;
            }
        }
        return true;
    }
};
// The same span, reverse-owner and ABA checks run in the CPU and device planners.
// Slots are global indices. Only a slot's class determines its byte stride.
#if defined(__CUDACC__) || defined(__CUDA__)
#define R554_HD __host__ __device__ __forceinline__
#else
#define R554_HD inline
#endif
template<int Lo=3> R554_HD u64 resolve6(const Binding& b,u64 length,u64 generation,u32 id,
                      const mih6::Expert& d,u32 epoch) {
    const auto* m=b.map;
    if(!m || id>=N || !generation || generation!=b.generation || generation!=m->generation ||
       !epoch || epoch!=m->epoch || d.k<Lo || d.k>Lo+3 || d.flags || d.generator || d.cluster!=255 ||
       d.bytes!=49152u+196608u*d.k || d.offset<167936 || (d.offset&255u) ||
       length<167936+28672 || d.offset>length-28672 || d.bytes>length-28672-d.offset)return 0;
    const auto f=m->slot[id];
    if(!f.stamp || f.stamp>epoch)return 0;
    u64 p;
    if(f.id==cold) {
        p=u64(uintptr_t(b.alias));
        if(!p || length>UINT64_MAX-p)return 0;
        p+=d.offset;
    } else {
        const auto& a=b.pools[d.k-Lo];
        if(f.id>=N || f.id<a.first || f.id-a.first>=a.count || a.first>N || a.count>N-a.first ||
           m->owner[f.id].id!=id || m->owner[f.id].stamp!=f.stamp ||
           a.offset>b.size || u64(a.count)*d.bytes>b.size-a.offset)return 0;
        p=u64(uintptr_t(b.slab));
        if(!p || b.size>UINT64_MAX-p)return 0;
        p+=a.offset+u64(f.id-a.first)*d.bytes;
    }
    return (p&255u) ? 0 : p;
}
#undef R554_HD
struct Change {
    u32 incoming=cold,victim=cold,slot=cold,epoch=0;
    u64 generation=0;
};
struct Tag {
    u64 generation=0, stripe=0, incarnation=0;
    u32 epoch=0,layer=0;
    bool matches(const Tag& o) const {
        return generation && epoch && stripe && incarnation && generation==o.generation &&
               stripe==o.stripe && epoch==o.epoch && layer==o.layer && incarnation==o.incarnation;
    }
};
struct Journal {
    int rows=0;
    int indices[48]{};
    bool linear(int n,int keep,const int* path=nullptr) {
        rows=0;
        if(n<1 || n>48 || keep<1 || keep>n)return false;
        for(int j=0;j<keep;j++) {
            const int r=path?path[j]:j;
            if(r<0 || r>=n || (j && r<=indices[j-1]))return false;
            indices[j]=r;
        }
        rows=keep;return true;
    }
    bool batch(int n,const int* ids,const int* keep,int bound) {
        rows=0;
        if(!ids || !keep || n<1 || n>48 || bound<1)return false;
        int w=0;
        for(int t=0;t<n;) {
            const int first=t,s=ids[t++];
            if(s<0 || s>=bound)return false;
            for(int i=0;i<first;++i)if(ids[i]==s)return false;
            while(t<n && ids[t]==s)++t;
            if(keep[s]<1 || keep[s]>t-first)return false;
            for(int j=0;j<keep[s];++j)indices[w++]=first+j;
        }
        rows=w;return true;
    }
};
struct Pool {
    Map map{};
    Extent extent[4]{};
    u32 width[N]{},prev[N]{},next[N]{},first[4]{},last[4]{},free_head[4]{};
    double heat[N]{};
    u64 last_seen[N]{},time=0,used=0,unused=0;
    u32 count=0,stranded_classes=0,lo=3;
    bool broken=false;
    void detach(u32 id) {
        const auto k=width[id]-lo;
        if(prev[id]!=cold)next[prev[id]]=next[id];else first[k]=next[id];
        if(next[id]!=cold)prev[next[id]]=prev[id];else last[k]=prev[id];
    }
    void touch(u32 id) {
        const auto k=width[id]-lo;
        next[id]=first[k];prev[id]=cold;
        if(next[id]!=cold)prev[next[id]]=id;else last[k]=id;
        first[k]=id;
    }
    // Intrusive free lists use the vacant owner's id field. Empty pools
    // retain no spare record. Replacing the tail takes constant time.
    u32 take(u32 k) {
        const u32 slot=free_head[k];
        if(slot!=cold)free_head[k]=map.owner[slot].id;
        return slot;
    }
    bool init(const mih6::Expert* records,u64 cap,u64 generation,const std::vector<u32>& ranking,
              bool reserve_class=true,u32 lower=3) {
        if(lower!=3 && lower!=4)return false;
        if(!records || !generation || map.generation || ranking.size()!=N)return false;
        lo=lower;
        std::vector<unsigned char> chosen(N,0),seen(N,0);
        u32 active[4]{};
        for(auto id:ranking) {
            if(id>=N || seen[id]++)return false;
            u32 k=records[id].k;
            if(k<lo || k>lo+3 || records[id].bytes!=bytes(k))return false;
            width[id]=k;active[k-lo]++;
            map.slot[id]={cold,1};
        }
        auto pin=[&](u32 id) {
            const auto k=width[id];
            if(chosen[id] || bytes(k)>cap-used)return;
            chosen[id]=1;used+=bytes(k);++extent[k-lo].count;
        };
        u64 min_sum=0;
        for(int k=0;k<4;++k)if(active[k])min_sum+=bytes(lo+k);
        if(reserve_class && cap>=min_sum)for(auto id:ranking)if(!extent[width[id]-lo].count)pin(id);
        for(auto id:ranking)pin(id);
        u64 off=0;
        for(int k=0;k<4;++k) {
            auto& a=extent[k];
            a.first=count;a.offset=off;
            first[k]=last[k]=free_head[k]=cold;
            if(active[k] && !a.count)++stranded_classes;
            for(u32 j=a.count;j>0;--j) {
                map.owner[count+j-1]={free_head[k],0};free_head[k]=count+j-1;
            }
            off+=u64(a.count)*bytes(k+lo);count+=a.count;
        }
        for(auto it=ranking.rbegin();it!=ranking.rend();++it) if(chosen[*it]) {
            const auto id=*it,slot=take(width[id]-lo);
            if(slot==cold)return false;
            map.slot[id]={slot,1};map.owner[slot]={id,1};touch(id);
        }
        map.generation=generation;map.epoch=1;unused=cap-used;
        return off==used && used<=cap;
    }
    double score(u32 id) const {
        const u64 age=time-last_seen[id];
        return age>512 ? 0. : heat[id]*std::pow(.875,double(age));
    }
    // First validate every kept row. Invalid and rejected windows are inert.
    bool observe(const int32_t* ids,int pitch,const Journal& j,Change& out,u64 budget) {
        out={};
        if(broken || !ids || time==UINT64_MAX || j.rows<1 || j.rows>48 || pitch<1 || pitch>48)return false;
        for(int x=0;x<j.rows;++x) {
            if(unsigned(j.indices[x])>=unsigned(pitch) || (x && j.indices[x]<=j.indices[x-1]))return false;
            for(u32 l=0;l<L;++l) {
                const auto* row=ids+(l*pitch+j.indices[x])*slots;
                for(u32 t=0;t<slots;++t) {
                    if(u32(row[t])>=E)return false;
                    for(u32 i=0;i<t;i++)if(row[t]==row[i])return false;
                }
            }
        }
        ++time;
        double best=.5;
        for(int x=0;x<j.rows;++x) for(u32 l=0;l<L;++l)for(u32 t=0;t<slots;++t) {
            const u32 id=l*E+ids[(l*pitch+j.indices[x])*slots+t];
            heat[id]=score(id)+1.;last_seen[id]=time;
            if(map.slot[id].id!=cold) {detach(id);touch(id);}
        }
        for(int x=0;x<j.rows;++x) for(u32 l=0;l<L;++l)for(u32 t=0;t<slots;++t) {
            const u32 id=l*E+ids[(l*pitch+j.indices[x])*slots+t];
            const auto k=width[id],victim=last[k-lo];
            if(map.slot[id].id!=cold || victim==cold || bytes(k)>budget || time-last_seen[victim]<3)continue;
            const double gain=heat[id]-score(victim);
            if(gain>best) {
                best=gain;out={id,victim,map.slot[victim].id,map.epoch,map.generation};
            }
        }
        return true;
    }
    bool valid(const Change& x) const {
        return !broken && x.generation && x.generation==map.generation && x.epoch==map.epoch &&
               x.epoch<UINT32_MAX && x.incoming<N && x.victim<N && x.slot<count &&
               map.slot[x.incoming].id==cold && width[x.victim]==width[x.incoming] &&
               map.slot[x.victim].id==x.slot && map.owner[x.slot].id==x.victim &&
               map.slot[x.victim].stamp==map.owner[x.slot].stamp;
    }
    template<class Submit> bool transact(const Change& x,Submit submit) {
        if(!valid(x))return false;
        if(!submit() || !publish(x)){broken=true;return false;}
        return true;
    }
    // Independent, byte-equivalent shadow policy. Never used to resolve a
    // device address. Advance in accepted token order, with the same class caps.
    bool shadow_access(u32 id,u64& cold_bytes) {
        if(id>=N || broken)return false;
        if(map.slot[id].id!=cold) {detach(id);touch(id);return true;}
        const auto k=width[id],victim=last[k-lo];
        cold_bytes+=bytes(k);
        if(victim==cold)return true;
        return publish({id,victim,map.slot[victim].id,map.epoch,map.generation});
    }
    bool publish(const Change& x) {
        if(!valid(x))return false;
        const auto k=width[x.victim]-lo;
        detach(x.victim);
        map.owner[x.slot]={free_head[k],0};free_head[k]=x.slot;
        const u32 s=take(k);
        if(s!=x.slot){broken=true;return false;}
        ++map.epoch;
        map.slot[x.victim]={cold,map.epoch};
        map.owner[s]={x.incoming,map.epoch};map.slot[x.incoming]={s,map.epoch};
        touch(x.incoming);
        return true;
    }
};
inline bool should_force_cow_host_only(bool partial6, bool splat_kv_on, bool vram_pages_explicit) {
    return partial6 && splat_kv_on && !vram_pages_explicit;
}
inline int64_t cow_reserve_floor_mib(bool ri554_on, int64_t existing_reserve_mib, int64_t ri554_keep_free_mib) {
    if (!ri554_on) return existing_reserve_mib;
    constexpr int64_t kMarginMib = 256;
    const int64_t safe_keep = ri554_keep_free_mib > 0 ? ri554_keep_free_mib : 1536;
    const int64_t floor_mib = safe_keep <= (INT64_MAX - kMarginMib) ? (safe_keep + kMarginMib) : INT64_MAX;
    return existing_reserve_mib > floor_mib ? existing_reserve_mib : floor_mib;
}
inline int set_process_env(const char* name, const char* value, bool overwrite = true) {
    if (!name || !*name || !value) return -1;
    if (!overwrite && std::getenv(name) != nullptr) return 0;
#if defined(_WIN32)
    return _putenv_s(name, value);
#else
    return ::setenv(name, value, overwrite ? 1 : 0);
#endif
}
} // namespace haro::ri554

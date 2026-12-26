// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <vector>

namespace haro::wave2 {
using u16=uint16_t;
using u32=uint32_t;
using u64=uint64_t;
constexpr int max_rows=512, max_roots=32, vocab=248320, band=4096;
// Singleton batches have one root per row and no speculative children.
constexpr u32 single_rows=1u;
constexpr u16 root_id=0xffff;
constexpr u64 MiB=1ull<<20, stack_bytes=20*MiB, cap86=(116ull<<30)/5, cap120=92ull<<30;
constexpr u32 max_nonce=(UINT32_MAX-40u)/41u;
constexpr int bucket(int t) {
    return t<=0 || t>512 ? 0 : t<=64 ? 64 : t<=96 ? 96 : t<=128 ? 128 : t<=256 ? 256 : 512;
}
constexpr bool physical(int p) { return p==32 || p==48 || p==64; }
struct Options { int rows=0, tile=0; };
inline Options options() {
    static const Options o=[] {
        auto read=[](const char* name,int d) {
            const char* s=std::getenv(name);
            if (!s) return d;
            int n=0;
            if (!*s) return -1;
            for (;*s;++s) {
                if (*s<'0'||*s>'9'||n>512) return -1;
                n=n*10+(*s-'0');
            }
            return n;
        };
        if (read("HARO_RI510_W2",0)!=1) return Options{};
        int t=read("HARO_RI510_W2_LOGICAL_T",64),p=read("HARO_RI510_W2_PHYSICAL_P",32);
        return t>0 && bucket(t)==t && physical(p) ? Options{t,p} : Options{};
    }();
    return o;
}
constexpr bool add(u64 a,u64 b,u64& c) {
    if (b>UINT64_MAX-a) return false;
    c=a+b; return true;
}
constexpr bool product(u64 a,u64 b,u64& c) {
    if (b && a>UINT64_MAX/b) return false;
    c=a*b; return true;
}
constexpr bool align(u64 x,u64 grain,u64& out) {
    if (!grain || (grain&(grain-1)) || !add(x,grain-1,out)) return false;
    out&=~(grain-1); return true;
}
struct Span {
    u64 off=0,bytes=0;
    constexpr bool fits(u64 limit) const { return bytes && off<=limit && bytes<=limit-off; }
    template<class T> T* view(void* base,u64 limit) const {
        return base && fits(limit) && !(off%alignof(T)) ?
            reinterpret_cast<T*>(static_cast<uint8_t*>(base)+off) : nullptr;
    }
};
enum Bank { meta, log_bank, conv, kv, idx, scale_plan, hit_out, route, lane, gdn_tmp, qsa_tmp,
            head_tmp, tap, prefix_state, commit_state, qsa_tile, proposals, banks };
enum Route { ctrl, roots, binding, events, ids, weights, dst, tok, chunks, count, base,
             compact, start, ptr, work, gate, surprise, best_v, best_i, cand_v, cand_i, tables };
struct Layout {
    Span a[banks]{}, r[tables]{};
    u64 bytes=0,route_bytes=0;
    int cap=0;
    constexpr explicit Layout(int c,bool singles=false) {
        if (c<=0 || bucket(c)!=c) return;
        const u64 n=c;
        u64 sizes[]={64+16*n,30*32*257*4*n,30*8192*4*n,20480*n,5120*n,31+15524*n,
            65536*n,1152*n+4352,131072*n,65536*n,65536*n,16384*n,20480*n,60*MiB,60*MiB,
            16*48*36864,8192*n};
        if(singles) {
            // No path replay. Each layer reuses the same input and KV tiles.
            sizes[log_bank]=sizes[tap]=sizes[prefix_state]=sizes[commit_state]=256;
            sizes[conv]=32768*n; sizes[kv]=2048*n; sizes[idx]=512*n;
            sizes[qsa_tile]=8192*n; sizes[proposals]=512*n;
        }
        const u64 inner[]={256,4096,16*n,12*n,32*n,32*n,32*n,32*n,1024*((n+15)/16),
            1024,1028,1024,1028,2048,393*4,4*n,40*n,4*n,4*n,4*n,4*n};
        for (int j=0;j<banks;++j) {
            a[j]={bytes,sizes[j]};
            if (!add(bytes,sizes[j],bytes) || !align(bytes,256,bytes)) return;
        }
        for (int j=0;j<tables;++j) {
            r[j]={route_bytes,inner[j]};
            if (!add(route_bytes,inner[j],route_bytes) || !align(route_bytes,256,route_bytes)) return;
        }
        if (route_bytes<=a[route].bytes) cap=c;
    }
};
static_assert(Layout(512).bytes==1375238912 && Layout(512).route_bytes==156160 &&
              Layout(512).r[work].off==123648 && Layout(256).bytes==764692224);
inline bool admit(const Layout& l,u64 limit,u64 live,u64 free,u64 reserve,u64 growth,
                  u64 granule,u64& arena,u64& stack) {
    u64 need=0;
    return l.cap && live<=limit && align(l.bytes,granule,arena) && align(stack_bytes,granule,stack)
        && add(arena,stack,need) && add(need,growth,need) && add(need,reserve,need)
        && need<=free && need<=limit-live;
}

struct alignas(16) Node {
    int32_t token;
    u16 parent,depth,tin,tout,order,path;
};
struct alignas(16) Binding { u16 root,slot; u32 pos; u64 epoch; };
struct alignas(16) Header {
    u32 abi,flags,rows,capacity,root_count,event_count,tile,panel;
    u64 arena,model,nonce,reserved;
};
struct alignas(16) RootLease {
    u64 epoch,tenant,model,kv,adapter,tokenizer;
    u32 slot,pos,limit,allowance;
    int32_t prev[2];
    u16 node,first,keep,reserved;
    u64 revision[6];
};
static_assert(sizeof(Node)==16 && sizeof(Binding)==16 && sizeof(Header)==64 && sizeof(RootLease)==128);
inline bool same(const RootLease& a,const RootLease& b) {
    return !std::memcmp(&a,&b,sizeof a);
}
enum Op : u32 { visit=0, save=1, restore=2 };
struct Forest {
    Header h{};
    Node node[max_rows]{};
    Binding bind[max_rows]{};
    RootLease lease[max_rows]{};
    bool single() const {return h.flags==single_rows;}
    u32 code[3*max_rows]{};
    int peak=0;
    int parent(int j) const { return node[j].parent==root_id ? -1 : int(node[j].parent); }
    bool visible(int i,int j) const {
        return unsigned(i)<h.rows && unsigned(j)<h.rows && bind[j].root==bind[i].root &&
               node[j].tin<=node[i].tin && node[i].tin<node[j].tout;
    }
    // Only token and parent are supplied by the proposer. Rebuild all derived fields.
    bool build(int t,int p,int nr,u64 generation,u64 nonce) {
        if (h.flags>single_rows || !bucket(t) || !physical(p) || nr<1 ||
            (single() ? nr!=t : nr>max_roots) || nr>t || !generation ||
            !nonce || nonce>max_nonce || !lease[0].model) return false;
        h={2,h.flags,u32(t),u32(bucket(t)),u32(nr),0,u32(p),16,generation,lease[0].model,nonce,0};
        int size[max_rows]{},heavy[max_rows],child[max_rows],next[max_rows],nroot=0;
        std::fill_n(heavy,t,-1); std::fill_n(child,t,-1); peak=0;
        for (int r=0;r<nr;++r) {
            const auto& l=lease[r];
            if (single() && (l.slot>=max_rows || l.allowance!=1 || l.node!=r || node[r].parent!=root_id)) return false;
            if (!l.epoch || l.epoch==UINT64_MAX || l.slot>=root_id || l.model!=h.model ||
                l.pos>=l.limit || l.limit>INT32_MAX || !l.allowance || l.reserved) return false;
            for(int a=0;a<r;++a) if (l.slot==lease[a].slot) return false;
        }
        for (int i=0;i<t;++i) {
            Node& n=node[i]; int up=parent(i);
            if (unsigned(n.token)>=vocab || up>=i) return false;
            if (up<0) {
                if (nroot>=nr || lease[nroot].node!=i) return false;
                bind[i].root=u16(nroot++); n.depth=0;
            } else {
                for(int j=0;j<i;++j) if (node[j].parent==up && node[j].token==n.token) return false;
                bind[i].root=bind[up].root; n.depth=u16(node[up].depth+1);
            }
            const auto& l=lease[bind[i].root];
            if (n.depth>=l.limit-l.pos) return false;
            bind[i].pos=l.pos+n.depth; bind[i].epoch=l.epoch; bind[i].slot=u16(l.slot);
            n.path=root_id;
        }
        if (nroot!=nr) return false;
        for(int i=t-1;i>=0;--i) {
            ++size[i]; int up=parent(i);
            if (up<0) continue;
            next[i]=child[up]; child[up]=i; size[up]+=size[i];
            if (heavy[up]<0 || size[i]>=size[heavy[up]]) heavy[up]=i;
        }
        int clock=0;
        // Recurse on light edges only. Unwind heavy-chain intervals together.
        auto walk=[&](auto&& again,int start_node,int f)->bool {
            if (f>9) return false;
            peak=std::max(peak,f);
            int end=start_node;
            for (int i=start_node;i>=0;i=heavy[i]) {
                end=i; node[i].tin=u16(clock); node[clock++].order=u16(i);
                code[h.event_count++]=u32(i)|(u32(f)<<16);
                for (int j=child[i];j>=0;j=next[j]) if (j!=heavy[i]) {
                    if (2*size[j]>=size[i] || f>=9) return false;
                    code[h.event_count++]=u32(i)|(u32(f)<<16)|(save<<24);
                    if (!again(again,j,f+1)) return false;
                    code[h.event_count++]=u32(i)|(u32(f)<<16)|(restore<<24);
                }
            }
            for(;;end=parent(end)) {
                node[end].tout=u16(clock);
                if(end==start_node) break;
            }
            return true;
        };
        for(int r=0;r<nr;++r) if(!walk(walk,lease[r].node,0)) return false;
        return clock==t && h.event_count<=3*h.rows-2*h.root_count;
    }
    void history(int row,int32_t* out) const {
        int p=parent(row);
        const auto& l=lease[bind[row].root];
        out[1]=p<0?l.prev[1]:node[p].token;
        out[0]=p<0?l.prev[0]:parent(p)<0?l.prev[1]:node[parent(p)].token;
    }
    template<class Stop> bool winners(const int32_t* pick,Stop stop) {
        int at=0;
        for (unsigned r=0;r<h.root_count;++r) {
            auto& l=lease[r]; l.first=u16(at); l.keep=0;
            int row=l.node;
            while (row>=0 && l.keep<l.allowance) {
                if (at>=int(h.rows) || bind[row].root!=r || unsigned(pick[row])>=vocab) return false;
                node[at++].path=u16(row); ++l.keep;
                if (stop(pick[row]) || single()) break;
                int child=-1;
                for (int j=row+1;j<int(h.rows);++j)
                    if (parent(j)==row && node[j].token==pick[row]) {child=j;break;}
                row=child;
            }
            if (!l.keep || l.keep>l.limit-l.pos) return false;
        }
        return true;
    }
};
struct Result {
    int32_t pick[max_rows]{};
    u64 nonce=0,epoch=0;
    double band_ms=0;
    u32 hits=0,bins16=0;
};

inline bool valid_paths(const Forest& flight,const Result& expected,const Forest& f,const Result& actual) {
    const unsigned t=flight.h.rows;
    if (!bucket(int(t)) || !flight.h.root_count || flight.h.flags>single_rows ||
        (flight.single() ? flight.h.root_count!=t : flight.h.root_count>max_roots) ||
        std::memcmp(&flight.h,&f.h,sizeof(Header)) || expected.epoch!=actual.epoch ||
        actual.epoch!=flight.h.arena || expected.nonce!=actual.nonce || actual.nonce!=flight.h.nonce ||
        std::memcmp(expected.pick,actual.pick,4*t) || std::memcmp(flight.bind,f.bind,t*sizeof(Binding))) return false;
    for(unsigned j=0;j<t;++j) {
        Node n=f.node[j];n.path=root_id;
        if(std::memcmp(&n,&flight.node[j],sizeof n)) return false;
    }
    unsigned offset=0;
    for(unsigned r=0;r<flight.h.root_count;++r) {
        auto l=f.lease[r];auto orig=flight.lease[r];
        orig.first=l.first; orig.keep=l.keep;
        if(!same(l,orig) || l.first!=offset || !l.keep || l.keep>l.allowance ||
           l.keep>t-offset || l.keep>l.limit-l.pos) return false;
        int p=-1;
        for(unsigned j=0;j<l.keep;++j) {
            int row=f.node[offset++].path;
            if (unsigned(row)>=t || f.bind[row].root!=r || f.parent(row)!=p ||
                (j && (expected.pick[p]!=f.node[row].token ||
                       expected.pick[p]==248046 || expected.pick[p]==248044))) return false;
            p=row;
        }
    }
    return true;
}
inline bool complete(u32 nonce,int t,const u32* ctrl_words) {
    const auto* f=ctrl_words+4;
    return nonce && nonce<=max_nonce && bucket(t) && !ctrl_words[0] && !ctrl_words[3] &&
        f[0]==nonce && f[1]==41*nonce+40 && f[7]==u32(t)*320 && f[3] && f[3]<=f[7] &&
        u64(f[4])+f[5]==f[3] && f[2]==((f[4]?1u:0u)|(f[5]?2u:0u)) &&
        u64(f[7])+f[6]==8ull*f[4]+16ull*f[5];
}
inline bool merge(float x,int id,float& best,int& which) {
    if (!std::isfinite(x) || unsigned(id)>=vocab) return false;
    if (which<0 || x>best || (x==best && id<which)) { best=x; which=id; }
    return true;
}
// Request-local Jacobi tail. The current hard draft takes priority over the
// previous window's guesses. A guessed EOS prunes only its descendants.
struct Seeder {
    std::vector<int> tail;
    template<class Stop>
    int propose(Forest& f,int n,const int* seed,int nseed,const std::vector<int>& prefix,
                int alternate,Stop stop,int offset=0) const {
        if (offset<0 || !bucket(n) || offset>max_rows-n) return 0;
        if (!seed || nseed<1 || prefix.size()>INT32_MAX) return 0;
        int t=0;
        auto push=[&](int id,int up) {
            if (t>=n || unsigned(id)>=vocab || (up>=0 && stop(id))) return false;
            f.node[offset+t++]={id,up<0?root_id:u16(offset+up),0,0,0,0,root_id}; return true;
        };
        int prior=int(prefix.size()), stride=std::min(16,prior);
        // Continue the most recent exact suffix or repeat the last patch.
        if (prior>=8) for(int i=prior-stride-1;i>=std::max(0,prior-4096);--i) {
            if (std::equal(prefix.end()-stride,prefix.end(),prefix.begin()+i)) {
                stride=prior-i-stride; break;
            }
        }
        auto guess=[&](int j) {
            if (j<int(tail.size())) return tail[j];
            return stride ? prefix[prior-stride+(j-1)%stride] : seed[0];
        };
        const bool fork=unsigned(alternate)<vocab && nseed>=2 && seed[1]!=alternate && !stop(alternate);
        const int main=fork ? std::max(2,3*n/4) : n;
        for(int j=0;j<main;++j) if (!push(j<nseed?seed[j]:guess(j),t-1)) break;
        if (fork && t>=1 && t<n && push(alternate,0))
            for(int j=2;t<n;++j) if (!push(guess(j),t-1)) break;
        return t;
    }
    void learn(const Forest& f,const Result& r) {
        tail.clear();
        const auto& l=f.lease[0];
        // Recycle only the continuation of the accepted branch.
        int row=f.node[l.first+l.keep-1].path;
        while(++row<int(f.h.rows) && f.parent(row)==row-1) {
            if(tail.empty()) tail.push_back(0);
            tail.push_back(r.pick[row]);
        }
    }
};
} // namespace haro::wave2

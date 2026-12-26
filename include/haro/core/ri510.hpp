// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/haro_vxdf.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace haro::ri510 {
using Tree=vxdf::VxdfTreeSpec;
constexpr int limit=tree::wave;
enum class Mode { off, p1, p2 };
struct Policy {
    bool fork=false, clamp=false, adaptive=false, patch=false;
    bool w11=false, fuzzy=false, oracle=false, snapshot=false;
    int tips=1,hops=0,solo=0;
    float row_us=300,tree_us=750,rate=186.30f,hop_us=2000;
    int depth=16, span=16, sweeps=1, mix=0;
    float entropy=0.f, lambda=.5f, temp=1.f;
    Mode coarse=Mode::off;
    bool refine() const { return coarse!=Mode::off || mix!=0; }
    bool active() const { return w11 || fork || clamp || adaptive || patch || refine(); }
};
inline const Policy& policy() {
    static const Policy frozen=[] {
        Policy p;
        auto num=[](const char* key,float lo,float hi,float fallback) {
            const char* s=std::getenv(key);
            if (!s || !*s) return fallback;
            char* end=nullptr;
            const float x=std::strtof(s,&end);
            return !*end && std::isfinite(x) && x>=lo && x<=hi ? x : fallback;
        };
        auto on=[](const char* key) {
            const char* s=std::getenv(key);
            return s && !std::strcmp(s,"1");
        };
        p.fork=on("HARO_RI510_CONT_FORK");
        if ((p.w11=on("HARO_RI510_W11"))) {
            p.fuzzy=on("HARO_RI510_W11_FUZZY");
            p.oracle=on("HARO_RI510_W11_ORACLE");
            p.snapshot=num("HARO_RI510_W11_SNAPSHOT",0,1,1)==1;
            p.hops=int(num("HARO_RI510_W11_HOPS",0,3,0));
            p.tips=int(num("HARO_RI510_W11_TIPS",1,2,1));
            p.row_us=num("HARO_RI510_W11_ROW_US",0,100000,300);
            p.tree_us=num("HARO_RI510_W11_TREE_US",0,100000,750);
        p.hop_us=num("HARO_RI510_W11_HOP_US",0,100000,2000);
            p.rate=num("HARO_RI510_W11_BASE_TPS",1,100000,186.30f);
            const float tile=num("HARO_RI510_W11_SOLO_TILE",0,16,8);
            p.solo=tile==16 ? 16 : tile==8 ? 8 : 0;
        }
        p.clamp=on("HARO_RI510_EOS_CLAMP");
        p.adaptive=on("HARO_RI510_ADAPTIVE_T");
        p.patch=on("HARO_RI510_PATCH_SEED") || p.fuzzy;
        p.depth=int(num("HARO_RI510_BRANCH_DEPTH",4,p.w11 ? 47 : 16,16));
        p.entropy=num("HARO_RI510_FORK_MIN_ENTROPY",0,1e6f,0);
        p.span=int(num("HARO_RI510_PATCH_LEN",8,48,16));
        p.sweeps=int(num("HARO_RI510_COARSE_M",1,3,1));
        p.lambda=num("HARO_RI510_COARSE_LAMBDA",1.e-8f,1,.5f);
        p.temp=num("HARO_RI510_TOKEN_SPLAT_TEMP",1.e-8f,1e6f,1);
        const float m=num("HARO_RI510_TOKEN_SPLAT_M",0,8,0);
        if (m==2 || m==4 || m==8) p.mix=int(m);
        if (const char* mode=std::getenv("HARO_RI510_COARSE_MODE")) {
            if (!std::strcmp(mode,"p1")) p.coarse=Mode::p1;
            if (!std::strcmp(mode,"p2")) p.coarse=Mode::p2;
        }
        return p;
    }();
    return frozen;
}
// The CLI defaults include both model stops. An explicitly supplied set
// replaces the defaults for all arms, including empty/one-ID controls.
inline bool request_stop(const std::vector<int64_t>& stops,int32_t id) {
    return std::find(stops.begin(),stops.end(),int64_t(id))!=stops.end();
}
inline bool solo_shape(int rows,int mt,int kt,int tile,bool approximate,bool resident,bool dense,bool exclusive) {
    return approximate && resident && dense && exclusive && (tile==8 || tile==16) &&
           rows>=33 && rows<=limit && rows<=mt && rows<=kt;
}
inline bool terminal(int32_t t) { return t==248046 || t==248044; }
inline int horizon(int capacity,int lexical,int seal,int64_t remaining,int64_t room,bool adaptive,int hazard) {
    int n=int(std::max<int64_t>(0,std::min<int64_t>({limit,capacity,lexical,seal>0 ? seal : limit,remaining,room})));
    if (!adaptive || n==0) return n;
    if (hazard>0) n=std::min(n,hazard);
    if (n==capacity && hazard<=0) return n;
    for (int q : {48,24,16,8,4,1}) if (n>=q) return q;
    return 1;
}
// Physical budget includes the anchor. Larger shapes can use several
// independent forks, each limited by the configured continuation depth.
inline int primary(int t) {
    return t<4 ? t : t>=48 ? 27 : t>=32 ? 19 : t>=24 ? 15 :
           t>=16 ? 11 : t>=12 ? 9 : t>=8 ? 5 : t-1;
}
struct Mix {
    int32_t id[8]{};
    float weight[8]{};
    bool make(const int32_t* ids,const float* scores,int m,float temp,int vocab) {
        if ((m!=2 && m!=4 && m!=8) || !ids || !scores || !(temp>0) || !std::isfinite(temp)) return false;
        float mx=scores[0], total=0;
        for(int j=0;j<m;++j) {
            if(ids[j]<0 || ids[j]>=vocab || !std::isfinite(scores[j])) return false;
            for(int a=0;a<j;++a) if(ids[a]==ids[j]) return false;
            mx=std::max(mx,scores[j]);
        }
        for(int j=0;j<m;++j) {
            id[j]=ids[j];
            total+=(weight[j]=std::exp((scores[j]-mx)/temp));
        }
        for(int j=0;j<m;++j) weight[j]/=total;
        return total>0 && std::isfinite(total);
    }
    void hard(int32_t token) {
        for(int j=0;j<8;++j) { id[j]=token; weight[j]=float(j==0); }
    }
};

// Four recent occurrences per bucket. Only offsets into this request's
// immutable, already consumed prompt enter the index. Confirm all eight IDs.
class Patches {
    struct Bucket { int32_t end[4]{}; };
    std::vector<Bucket> slots,half;
    static unsigned four(const int32_t* a) {
        unsigned v=0;
        for(int j=0;j<4;++j) v=(v^unsigned(a[j]))*16777619u;
        return (v^(v>>16))&8191u;
    }
    int sealed=0;
    static unsigned key(const int32_t* a) {
        unsigned h=2166136261u;
        for(int j=0;j<8;++j) h=(h^unsigned(a[j]))*16777619u;
        return (h^(h>>16))&16383;
    }
public:
    void reset(const std::vector<int32_t>& history,int end,bool fuzzy=false) {
        sealed=std::max(0,std::min(end,int(history.size())));
        slots.assign(16384,Bucket{});
        half.assign(fuzzy ? 16384 : 0,Bucket{});
        for(int j=8;j<sealed;++j) {
            if (terminal(history[j-1])) continue;
            if(fuzzy) for(int side=0;side<2;++side) {
                auto& bin=half[8192*side+four(history.data()+j-8+4*side)].end;
                for(int r=3;r;--r) bin[r]=bin[r-1];
                bin[0]=j;
            }
            auto& a=slots[key(history.data()+j-8)].end;
            for(int p=3;p;--p) a[p]=a[p-1];
            a[0]=j;
        }
    }
    // At most eight offsets. Confirm both the key and the continuation
    // against the sealed prompt, including the request's special IDs.
    template<class Stop>
    int fuzzy_match(const std::vector<int32_t>& h,const int32_t* path,int n,
                    int32_t* out,int ask,int exclude,Stop stop) const {
        if(half.empty() || n<1 || n>limit || !path || !out || ask<=0 ||
           h.size()+n<8 || sealed>int(h.size())) return 0;
        int32_t q[8]; int seen[8],used=0,best=-1,dist=2;
        for(int j=0;j<8;++j) {
            const int r=n+j-8;
            q[j]=r<0 ? h[h.size()-size_t(-r)] : path[r];
            if(stop(q[j]) || terminal(q[j])) return 0;
        }
        for(int s=0;s<2;++s) for(int e:half[s*8192+four(q+4*s)].end) {
            if(e<8 || e>=sealed || h[e]==exclude || h[e-1]!=q[7] || h[e-2]!=q[6] ||
               std::find(seen,seen+used,e)!=seen+used) continue;
            seen[used++]=e;
            int d=0;
            for(int r=0;r<8 && d<2;++r) {
                const int id=h[e-8+r];
                if(stop(id) || terminal(id)) {d=2;break;}
                d+=q[r]!=id;
            }
            if(d<=1 && (d<dist || (d==dist && e>best))) {dist=d;best=e;}
        }
        if(best<0) return 0;
        int got=0;
        while(got<std::min(ask,limit) && best+got<sealed) {
            const int y=h[best+got];
            if(y<0 || terminal(y) || stop(y)) break;
            out[got++]=y;
        }
        return got;
    }
    int match(const std::vector<int32_t>& history,const int32_t* path,int n,
              int32_t* dst,int ask,int exclude=-1) const {
        if(slots.empty() || sealed>int(history.size()) || n<1 || n>limit ||
           int(history.size())+n<8 || !path || !dst || ask<1) return 0;
        int32_t tail[8];
        for(int j=0;j<8;++j) {
            const int r=n+j-8;
            tail[j]=r<0 ? history[history.size()-size_t(-r)] : path[r];
            if (terminal(tail[j])) return 0;
        }
        for(int end:slots[key(tail)].end) {
            if(end<8 || end>=sealed || history[end]==exclude ||
               !std::equal(tail,tail+8,history.data()+end-8)) continue;
            int count=0;
            while(count<std::min(ask,limit) && end+count<sealed) {
                const int val=history[end+count];
                if(val<0) break;
                dst[count++]=val;
                if(terminal(val)) break;
            }
            if (count) return count;
        }
        return 0;
    }
};

inline bool add(Tree& t,int parent,int id,int vocab,vxdf::NodeOrigin origin) {
    const int j=t.n_nodes;
    if (j<0 || j>=limit || (j ? parent<0 || parent>=j : parent!=-1) || id<0 || id>=vocab) return false;
    for (int l=1;l<j;++l) if (t.parent[l]==parent && t.token_id[l]==id) return false;
    t.parent[j]=int8_t(parent);
    t.token_id[j]=id;
    t.origin[j]=origin;
    t.engram_bucket[j]=-1;
    t.depth[j]=uint8_t(j ? t.depth[parent]+1 : 0);
    t.ancestor_mask[j]=(j ? t.ancestor_mask[parent] : 0) | (uint64_t{1}<<j);
    ++t.n_nodes;
    return true;
}
inline bool validate(const Tree& t,int cap,int anchor,int vocab) {
    if (t.n_nodes>cap || t.n_nodes>limit || t.n_nodes<1 || t.token_id[0]!=anchor) return false;
    int32_t m[tree::words]{};
    for(int j=0;j<t.n_nodes;++j) {
        if (t.token_id[j]>=vocab) return false;
        m[j]=t.parent[j];
    }
    if (!tree::schedule(m,t.n_nodes,t.spine_len,0,t.token_id)) return false;
    for(int j=0;j<t.n_nodes;++j)
        if(t.depth[j]!=m[tree::depths+j] || t.ancestor_mask[j]!=tree::ancestors(m,j)) return false;
    return true;
}
// A verified stop may cut a multi-step side path before its proposed leaf.
// Recompute both commit arguments from the last retained physical row.
inline bool clip(const Tree& t,const int* path,int keep,int& spine,int& leaf) {
    if (!path || t.n_nodes>limit || t.spine_len<1 || t.spine_len>t.n_nodes || keep<1 || keep>t.n_nodes || keep>limit || path[0]!=0) return false;
    int main=0;
    for(int j=0;j<keep;++j) {
        const int row=path[j];
        if (row<j || row>=t.n_nodes || t.parent[row]!=(j ? path[j-1] : -1)) return false;
        if (row<t.spine_len) { if (row!=j || main!=j) return false; ++main; }
    }
    spine=main;
    leaf=main==keep ? -1 : path[keep-1];
    return main>0;
}
inline bool history(int32_t* h,int width,const Tree& t,int row) {
    if (!h || width<1 || row<t.spine_len || row>=t.n_nodes || t.parent[row]<0 || t.parent[row]>=row) return false;
    auto* dst=h+size_t(row)*width;
    std::copy_n(h+size_t(t.parent[row])*width+1,width-1,dst);
    dst[width-1]=t.token_id[row];
    return true;
}
// Check the whole candidate sweep before updating even one token.
inline bool sweep(int32_t* tape,const int32_t* next,int n,int vocab,int& previous) {
    if (n<1 || n>limit) return false;
    int changed=0;
    for(int j=0;j<n;++j) {
        if(next[j]<0 || next[j]>=vocab) return false;
        if(j+1<n) changed+=next[j]!=tape[j+1];
    }
    if (changed>previous) return false;
    previous=changed;
    std::copy_n(next,n-1,tape+1);
    return true;
}
struct Plan {
    int cap=0, n=1, stop=0, copied=0, branches=0, mixed=0;
    int32_t ids[limit]{}, alt[limit]{};
    float entropy[limit]{};
    Mix soft[limit]{};
    explicit Plan(int capacity,int root) : cap(capacity) {
        ids[0]=root; std::fill_n(alt,limit,-1);
    }
    template<class Stop> int clamp(int32_t* x,int length,Stop eos) {
        for(int j=1;j<length;++j) if(eos(x[j])) { stop=j;return j; }
        return length;
    }
    // extend() receives the actual ancestor tape ending at the alternative.
    // A hop may decline without creating a fictitious continuation.
    template<class Extend,class Stop>
    bool build(Tree& t,const Policy& p,int vocab,const Patches& index,
               const std::vector<int32_t>& sealed,Extend extend,Stop eos) {
        if (cap<1 || cap>limit || n<1 || n>cap) return false;
        t=Tree{}; t.n_nodes=0; t.continuing=p.fork;
        if(p.clamp) n=clamp(ids,n,eos);
        for(int j=0;j<n;++j)
            if(!add(t,j-1,ids[j],vocab,j ? vxdf::NodeOrigin::Lookahead : vxdf::NodeOrigin::Anchor)) return false;
        t.spine_len=n;
        bool used[limit]{};
        while(p.fork && t.n_nodes<cap) {
            int best=-1;
            int32_t tmp[limit]{},path[limit]{};
            int count=0;
            for(int j=0;j<n && j<n-1+(stop!=0);++j) {
                if(used[j] || !std::isfinite(entropy[j]) || entropy[j]<p.entropy ||
                   (best>=0 && entropy[j]<=entropy[best])) continue;
                int32_t probe[limit];
                const int next=j+1<n ? ids[j+1] : -1;
                int got=p.patch ? index.match(sealed,ids,j+1,probe,p.span,next) : 0;
                if(!got && alt[j]>=0 && alt[j]!=next && alt[j]<vocab) { probe[0]=alt[j]; got=1; }
                if (!got || (p.clamp && eos(probe[0]))) continue;
                best=j; count=got; std::copy_n(probe,got,tmp);
            }
            if(best<0) break;
            used[best]=true;
            const int budget=std::min(cap-t.n_nodes,p.depth);
            std::copy_n(ids,best+1,path);
            int len=best+1;
            for(int j=0;j<std::min(budget,count) && len<limit;++j) {
                if(tmp[j]<0 || tmp[j]>=vocab || (p.clamp && eos(tmp[j]))) break;
                path[len++]=tmp[j];
            }
            if (len==best+1) continue;
            if(len<best+1+budget && !eos(path[len-1]) && len==best+1+count &&
               !extend(path,len,best+1+budget)) return false;
            if(len>best+1+budget || len<=best+1) return false;
            int parent=best;
            for(int j=best+1;j<len;++j) {
                if(p.clamp && eos(path[j])) break;
                if(!add(t,parent,path[j],vocab,vxdf::NodeOrigin::Lookahead)) return false;
                parent=t.n_nodes-1;
            }
            ++branches;
        }
        return validate(t,cap,ids[0],vocab);
    }
};
} // namespace haro::ri510

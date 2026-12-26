// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/ri510.hpp"

namespace haro::ri510::w11 {
struct Tips {
    struct Lane {
        int32_t path[limit]{};
        int n=0,row=-1,added=0;
        bool valid() const { return row>=0; }
    } lane[2];
    int count=0;
    int offered=0, rejected=0, staged=0, branches=0;
    uint64_t patch_mask=0;
    int calls=0,returned=0,used=0,declined=0;
    // Round-robin allocation prevents a full first lane from starving
    // the second. A later hop can only consume this lane's own ancestors.
    template<class Stop> void append(Tree& t,int cap,int vocab,int depth,int i,int token,Stop stop) {
        auto& a=lane[i];
        if(!a.valid()) return;
        if(a.n>=limit || a.added>=depth || t.n_nodes>=cap || stop(token) ||
           !add(t,a.row,token,vocab,vxdf::NodeOrigin::Lookahead)) {
            a.row=-1; return;
        }
        a.path[a.n++]=token; a.row=t.n_nodes-1; ++a.added; ++used;
    }
    double wait_ms=0.;
    int accepted(const int* rows,int keep) const {
        int total=0;
        for(int j=1;j<keep;++j) total+=int((patch_mask>>(rows ? rows[j] : j))&1);
        return total;
    }
};
inline float probability(float x) {
    return std::isfinite(x) && x>=0.f && x<=1.f ? x : 0.f;
}
inline float margin(const Policy& p,float reach,float chance,int count,bool tree_cost) {
    const float us=count*p.row_us+(tree_cost ? p.tree_us : 0.f);
    return probability(reach)*probability(chance)*count-p.rate*us/1.e6f;
}
inline int child(const Tree& t,int parent,int id) {
    for(int i=parent+1;i<t.n_nodes;++i)
        if(t.parent[i]==parent && t.token_id[i]==id) return i;
    return -1;
}
// The complete stock tree is a read-only prefix of every accepted plan.
// Neural scores cease to be meaningful at the first divergent input.
template<class Stop>
inline void offer(Tree& t,int cap,int vocab,const Policy& p,const Patches& idx,
                  const std::vector<int32_t>& consumed,const int32_t* neural,int scored,
                  const float* prob,const int32_t* alt,const float* prob2,const float* entropy,
                  Stop stop,Tips& stats) {
    if(t.n_nodes>=cap || cap>limit || t.spine_len<1 || t.spine_len>t.n_nodes) return;
    struct Pick {int parent=-1,n=0; float score=0; bool copy=false; int32_t ids[limit];};
    Pick top[2]{};
    float reach=1;
    bool synced=true;
    float tip_reach=0.f;
    for(int j=0;j<t.spine_len && reach>0;++j) {
        if(stop(t.token_id[j])) break;
        const int next=j+1<t.spine_len ? t.token_id[j+1] : -1;
        const bool have=synced && j<scored;
        const int spare=std::min(p.depth,cap-t.n_nodes);
        auto consider=[&](const int32_t* ids,int n,float chance,bool copy) {
            int good=0;
            while(good<n && ids[good]>=0 && ids[good]<vocab && !stop(ids[good])) ++good;
            if(!good || child(t,j,ids[0])>=0) return;
            stats.offered+=good;
            const float score=margin(p,reach,chance,good,!t.has_branches() && next>=0);
            if(!(score>0)) { stats.rejected+=good; return; }
            // Keep at most one proposal for a particular (parent,token).
            int at=p.tips-1;
            for(int i=0;i<p.tips;++i)
                if(top[i].parent==j && top[i].ids[0]==ids[0]) at=i;
            if(score<=top[at].score) return;
            auto& c=top[at];
            c.parent=j; c.n=good; c.score=score; c.copy=copy;
            std::copy_n(ids,good,c.ids);
            if(at==1 && c.score>top[0].score) std::swap(top[0],top[1]);
        };
        if(next<0 && synced && p.hops && j>=3) tip_reach=reach;
        if(have && next<0 && p.hops && j>0)
            consider(neural+j,1,prob[j],false);
        if(have && next==neural[j] && std::isfinite(entropy[j]) && entropy[j]>=p.entropy)
            consider(alt+j,1,prob2[j],false);
        if(p.patch) {
            int32_t ids[limit];
            const int ask=std::min(p.span,spare);
            const int n=p.fuzzy ? idx.fuzzy_match(consumed,t.token_id,j+1,ids,ask,next,stop) :
                        idx.match(consumed,t.token_id,j+1,ids,ask,next);
            bool clean=true;
            for(int d=0;d<8 && d<=j;++d) clean=clean && !terminal(t.token_id[j-d]);
            for(int d=j+1;d<8 && size_t(d-j)<=consumed.size();++d) {
                const int y=consumed[consumed.size()-(d-j)];
                clean=clean && !stop(y) && !terminal(y);
            }
            if(n && clean) {
                float chance=next<0 ? 1.f : 0.f;
                if(have) chance=ids[0]==alt[j] ? prob2[j] : ids[0]==neural[j] ? prob[j] :
                    std::max(0.f,1.f-probability(prob[j])-probability(prob2[j]));
                consider(ids,n,chance,true);
            }
        }
        if(!have || next!=neural[j]) synced=false;
        reach*=have && synced ? probability(prob[j]) : 0.f;
    }
    for(int a=0;a<p.tips && t.n_nodes<cap;++a) {
        auto& q=top[a]; if(q.parent<0) break;
        int par=q.parent;
        auto& lane=stats.lane[stats.count];
        lane.n=par+1;
        std::copy_n(t.token_id,lane.n,lane.path);
        for(int z=0;z<q.n && t.n_nodes<cap;++z) {
            const int dest=t.n_nodes;
            if(!add(t,par,q.ids[z],vocab,vxdf::NodeOrigin::Lookahead)) break;
            if(q.copy) { stats.patch_mask|=uint64_t(1)<<dest; ++stats.staged; }
            if(!z && par<t.spine_len-1) ++stats.branches;
            par=dest;
            lane.path[lane.n++]=q.ids[z]; lane.row=dest; ++lane.added;
        }
        if(lane.valid()) ++stats.count;
    }
    if(stats.count) t.continuing=true;
    // At the end of a full block there is no eighth probability. Allow a
    // private hop from the existing tip without reading a nonexistent row.
    // Budget one expected new token and charge for every physical row.
    if(tip_reach>0.f && stats.count<p.tips && t.n_nodes<cap) {
        const int root=t.spine_len-1;
        bool has_child=false;
        for(int j=t.spine_len;j<t.n_nodes;++j) has_child|=t.parent[j]==root;
        const int take=std::min({12,p.depth,cap-t.n_nodes});
        if(!has_child && take>0 && tip_reach>p.rate*(p.hop_us+take*p.row_us)/1.e6f) {
            auto& lane=stats.lane[stats.count++];
            lane.n=t.spine_len; lane.row=root;
            std::copy_n(t.token_id,t.spine_len,lane.path);
        }
    }
}
// Do not pay tree verification for a pure extension of a linear tape.
inline void linearize(Tree& t) {
    for(int j=t.spine_len;j<t.n_nodes;++j) if(t.parent[j]!=j-1) return;
    t.spine_len=t.n_nodes;
    t.continuing=false;
}
// Keep the first disagreement only. Every later coarse score depends on a
// different tape. The caller discards that tape before target verification.
template<class Stop>
inline bool coarse_child(Tree& t,const Plan& proposal,int cap,int vocab,Stop stop) {
    const int n=std::min(proposal.n,t.spine_len);
    for(int j=1;j<n && t.n_nodes<cap;++j) {
        const int y=proposal.ids[j];
        if(stop(y)) break;
        if(y!=t.token_id[j]) {
            if(!add(t,j-1,y,vocab,vxdf::NodeOrigin::Lookahead)) return false;
            t.continuing=true; return true;
        }
    }
    return false;
}
} // namespace haro::ri510::w11

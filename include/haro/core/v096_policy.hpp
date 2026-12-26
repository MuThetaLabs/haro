// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/haro_vxdf.hpp"
#include "haro/core/v095_policy.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
#include <mutex>
#include <string>

namespace haro::v096 {
using tree::kMaxTreeNodes;
using vxdf::VxdfTreeSpec;

inline int budget_limit(const char* text) {
    if (!text || !*text) return 12;
    for (int k : {8,10,12,16}) if (std::to_string(k)==text) return k;
    return -1;
}

struct Policy {
    bool adaptive=false;
    int budget=12, offered=0;
    bool hops=false, wide=false, graft=false, pipe=false, fused=false;
    int cap=0, ext=8, min_n=3;
    bool extended() const { return adaptive || hops || wide || graft || fused || cap>16; }
    int neural() const { return wide ? 16 : 8; }
};
inline const Policy& policy() {
    static const Policy value=[] {
        Policy p;
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
        p.hops=v095::enabled("HARO_DF2_2HOP");
        p.wide=!p.hops && v095::enabled("HARO_DF2_WIDE_BLOCK");
        p.graft=v095::enabled("HARO_DF2_NGRAM_GRAFT");
        p.pipe=v095::enabled("HARO_DF2_ASYNC_PIPE");
        p.fused=v095::enabled("HARO_V096_FUSED_TREE_MK");
        p.adaptive=v095::enabled("HARO_DF2_ADAPTIVE_BUDGET");
        p.cap=v095::integer("HARO_DF2_TREE_MAX_NODES",8,kMaxTreeNodes,0);
        if (p.extended() && !p.cap) p.cap=p.graft || p.hops ? 24 : 16;
        p.offered=p.cap;
        if (p.adaptive) {
            p.budget=budget_limit(std::getenv("HARO_DF2_BUDGET_CAP"));
            p.cap=std::min(p.cap,p.budget);
        }
        p.ext=v095::integer("HARO_DF2_NGRAM_MAX_EXT",1,16,8);
        p.min_n=v095::integer("HARO_DF2_NGRAM_MIN_N",1,16,3);
#endif
        return p;
    }();
    return value;
}

// Bounded, direct-mapped prefix index. Store end offsets into the request's
// committed history. Compare IDs after hashing. Collisions can only miss.
// The second index contains exactly one rejected suffix, never a live prefix.
class Graft {
    static constexpr size_t slots=32768;
    std::vector<int32_t> last;
    std::array<int32_t,64> prior{};
    std::array<int32_t,kMaxTreeNodes> rejected{};
    int n=3, r=0;
    size_t indexed=0;
    unsigned key(const int32_t* p) const {
        unsigned x=2166136261u;
        for (int j=0;j<n;++j) x=(x^unsigned(p[j]))*16777619u;
        return x^(x>>16);
    }
public:
    void reset(int minimum) {
        n=std::clamp(minimum,1,16);
        indexed=0;
        last.assign(slots,-1);
        recycle(nullptr,0);
    }
    void index(const std::vector<int32_t>& history) {
        if (last.empty() || history.size()<indexed) reset(n);
        // Scan the initial prompt once. Only new continuations enter on later windows.
        const size_t begin=std::max(indexed,size_t(n));
        for (size_t j=begin;j<history.size();++j)
            last[key(history.data()+j-n)%slots]=int32_t(j);
        indexed=history.size();
    }
    void recycle(const int32_t* tail,int len) {
        prior.fill(-1);
        r=tail ? std::clamp(len,0,kMaxTreeNodes) : 0;
        if (r) std::copy_n(tail,r,rejected.data());
        for (int j=n;j<r;++j) prior[key(rejected.data()+j-n)%prior.size()]=j;
    }
    int find(const std::vector<int32_t>& history,const int32_t* chain,int len,
             int32_t* ids,int limit) const {
        if (limit<=0 || !ids || !chain || len<1 || len>kMaxTreeNodes ||
            history.size()+len<size_t(n) || last.empty()) return 0;
        int32_t match[16];
        const int h=std::max(n-len,0);
        if (h) std::copy_n(history.end()-h,h,match);
        std::copy_n(chain+len-(n-h),n-h,match+h);
        const unsigned hash=key(match);
        auto extend=[&](const int32_t* seq,int end,int j) {
            if (j<n || j>=end || !std::equal(match,match+n,seq+j-n)) return 0;
            const int out=std::min({limit,16,end-j});
            std::copy_n(seq+j,out,ids);
            return out;
        };
        const int got=extend(history.data(),int(history.size()),last[hash%slots]);
        return got ? got : extend(rejected.data(),r,prior[hash%prior.size()]);
    }
};

// Bounds apply to physical rows (including leaves), not just emitted tokens.
// A truncated spine-first prefix never retains the child of a discarded row.
inline int window_cap(int capacity,int lexical,int seal,int64_t room,int64_t remaining) {
    int64_t n=std::min<int64_t>(capacity,std::min(room,remaining));
    n=std::min<int64_t>(n,lexical);
    if (seal>0) n=std::min<int64_t>(n,seal);
    return int(std::clamp<int64_t>(n,0,kMaxTreeNodes));
}
inline bool restrict_tree(VxdfTreeSpec& t,int cap,int anchor,int64_t vocab) {
    if (cap<1 || cap>kMaxTreeNodes || t.n_nodes<1 || t.n_nodes>kMaxTreeNodes ||
        t.spine_len<1 || t.spine_len>t.n_nodes || t.token_id[0]!=anchor) return false;
    t.n_nodes=std::min(t.n_nodes,cap);
    t.spine_len=std::min(t.spine_len,t.n_nodes);
    for (int i=0;i<t.n_nodes;++i) {
        if (t.token_id[i]<0 || t.token_id[i]>=vocab) return false;
        const int p=t.parent[i];
        if (i<t.spine_len ? p!=i-1 : (p<0 || p>=t.spine_len-1)) return false;
    }
    return true;
}

// The greedy walk compacts the output IDs. The logits stay in physical order.
// Capture them before tap/leaf promotion or any other head consumer.
template<class Copy>
bool snapshot_path(const vxdf::ToptVerifyResult& walk,int rows,size_t vocab,
                   std::vector<float>& out,Copy copy) {
    const int n=walk.n_emitted;
    if (n<1 || n>rows || rows>tree::wave || n!=walk.n_accepted+1 ||
        !vocab || vocab>out.max_size()/size_t(n)) return false;
    out.resize(size_t(n)*vocab);
    for (int j=0;j<n;++j) {
        const int t=walk.path_nodes[j];
        if (t<0 || t>=rows || (j==0 ? t!=0 : t<=walk.path_nodes[j-1]) ||
            !copy(t,out.data()+size_t(j)*vocab)) return false;
    }
    return true;
}

struct SideRows {
    int32_t ids[15]{}, second[15]{};
    float prob[15]{}, prob2[15]{}, entropy[15]{};
};
struct Ticket {
    int64_t start=-1, position=-1;
    int anchor=-1;
    uint64_t epoch=0;
    bool active() const { return start>=0; }
    bool begin(int64_t prefix,int64_t pos,int id,uint64_t generation,int rows,int64_t context,
               bool continuing=false) {
        if (active() || prefix<0 || id<0 || pos<=prefix ||
            pos-prefix>(continuing ? tree::wave-1 : kMaxTreeNodes) ||
            rows<1 || rows>15 || pos>INT32_MAX-16 || pos+rows>=context) return false;
        *this={prefix,pos,id,generation};
        return true;
    }
    bool matches(int64_t prefix,int64_t pos,int id,uint64_t generation) const {
        return active() && start==prefix && position==pos && id==anchor && epoch==generation;
    }
    // A declined result still owns its buffers until the completion fence.
    bool usable(int64_t prefix,int64_t pos,int id,uint64_t generation,bool ready) const {
        return ready && matches(prefix,pos,id,generation);
    }
    void abort() { *this={}; }
    bool take(int64_t prefix,int64_t pos,int id,uint64_t generation) {
        const bool ok=matches(prefix,pos,id,generation);
        abort();
        return ok;
    }
};

// One owner per physical drafter. Keep the ticket alive between enqueue and
// collection. A writer must hold the guard until its last enqueue. Nested
// calls (draft -> context -> wait) use the same guard on the host thread.
struct SideLease {
    using Guard=std::unique_lock<std::recursive_mutex>;
    mutable std::recursive_mutex mu;
    Ticket ticket{};
    bool poisoned=false;
    Guard lock() const { return Guard(mu); }
    bool idle(std::string& err) const {
        if (poisoned) err="DFlash2 ring invalid after failed update or fence";
        else if (ticket.active()) err="DFlash2 side graph owns the ring";
        else return true;
        return false;
    }
    void finish_abort(bool joined) {
        poisoned|=!joined;
        ticket.abort();
    }
    // A failed partial write can change device tags before the host learns
    // how many rows succeeded. Do not permit another reader on that ring.
    struct Update {
        SideLease& lease;
        bool complete=false;
        ~Update() { if (!complete) lease.poisoned=true; }
        bool done() { complete=true; return true; }
    };
};

// Pack a strict spine followed by terminal alternatives. Never invent a
// second-best child for a recycled or copied row without model scores.
inline VxdfTreeSpec pack(const int32_t* ids,int len,int cap,int scored,
                         const float* prob,const int32_t* alt,const float* prob2,float gap) {
    VxdfTreeSpec out{};
    out.n_nodes=out.spine_len=0;
    if (!ids || len<1 || cap<len || cap>kMaxTreeNodes) return out;
    auto append=[&](int parent,int32_t tok,vxdf::NodeOrigin origin) {
        const int t=out.n_nodes++;
        out.token_id[t]=tok;
        out.parent[t]=int8_t(parent);
        out.depth[t]=uint8_t(parent+1);
        out.ancestor_mask[t]=(1u<<t) | (parent<0 ? 0u : out.ancestor_mask[parent]);
        out.origin[t]=origin;
        out.engram_bucket[t]=-1;
    };
    append(-1,ids[0],vxdf::NodeOrigin::Anchor);
    for (int j=1;j<len;++j) append(j-1,ids[j],j<=scored ? vxdf::NodeOrigin::NeuralDraft : vxdf::NodeOrigin::CopyPtr);
    out.spine_len=len;
    if (!prob || !alt || !prob2) return out;
    uint32_t used=0;
    while (out.n_nodes<cap) {
        int best=-1;
        float margin=gap;
        for (int j=0;j<std::min(scored,len-1);++j) {
            if ((used&(1u<<j))==0 && v095::forkable(ids[j+1],alt[j],prob[j],prob2[j],margin)) {
                margin=prob[j]-prob2[j];
                best=j;
            }
        }
        if (best<0) break;
        append(best,alt[best],vxdf::NodeOrigin::NeuralDraft);
        used|=1u<<best;
    }
    return out;
}

// Select a reachable bonus. Prefer the continuation of the entire spine.
// Otherwise guess a mismatch, excluding every child the target can follow.
inline int predict(const VxdfTreeSpec& tree,int after,int n,const float* p,
                   const int32_t* second,const float* q,int& token) {
    if (after>=0) { token=after; return tree.spine_len; }
    int pos=0;
    float reach=1.f, best=0.f;
    for (int j=0;j<std::min(n,tree.spine_len-1);++j) {
        const float score=reach*q[j];
        bool child=false;
        for (int t=j+1;t<tree.n_nodes;++t)
            if (tree.parent[t]==j && tree.token_id[t]==second[j]) child=true;
        if (!child && second[j]>=0 && score>best) {
            pos=j+1; token=second[j]; best=score;
        }
        reach*=p[j];
    }
    return pos;
}

// Per request. Initialize with a single reference round. Charge the time
// of all completed target windows, including primary draft and commit.
// The marginal time is a prior from the two existing graft/short profiles.
// Probabilities are predictors only. The target still decides every ID.
struct RowBudget {
    double commits=4.,elapsed=14.5;
    static constexpr double row_ms=1.20;
    int64_t trimmed=0,late=0;
    int64_t copy_matches=0,copy_trials=0;
    int first_copy=0,end_copy=0;
    double rate() const { return commits/elapsed; }
    bool earns(double gain,double ms=row_ms) const {
        return gain>0. && gain<=1. && ms>0. && gain*elapsed>ms*commits;
    }
    double copy_prob() const { return (copy_matches+1.)/(copy_trials+2.); }
    void observe(int accepted,int accepted_spine,double ms) {
        if (ms>0 && std::isfinite(ms) && accepted>=0) {
            commits+=1+accepted;
            elapsed+=ms;
        }
        // A speculative row has a label only if its parent was reached.
        for (int j=first_copy;j<end_copy && j<=accepted_spine+1;++j) {
            ++copy_trials;
            copy_matches+=j<=accepted_spine;
        }
        first_copy=end_copy=0;
    }
    static double reach(const float* p,int depth) {
        double r=1.;
        for (int j=0;j<depth;++j) {
            if (!(p[j]>0.f && p[j]<=1.f)) return 0.;
            r*=p[j];
        }
        return r;
    }
    // Upper bound before the second pass. Even a certain next token
    // cannot justify waiting beyond this incremental cost.
    double slack_ms(double prefix) const {
        return std::max(0.,prefix/rate()-row_ms);
    }
    VxdfTreeSpec select(const int32_t* ids,int len,int primary,int limit,int scored,
                        const float* p,const int32_t* alt,const float* second,float gap,
                        double hop_wait) {
        first_copy=end_copy=0;
        if (!ids || !p || !alt || !second || primary<1 || primary>len || len>kMaxTreeNodes ||
            primary>limit || limit>kMaxTreeNodes || scored<primary-1 || scored>=len) return {};
        // Only the next contiguous successor competes with terminal siblings.
        // Compare expected incremental commits per ms, including prefix reach.
        double reach_at[kMaxTreeNodes]={1.};
        uint32_t available=0;
        int offered=len;
        for (int j=0;j<len-1;++j) {
            const double q=j<scored ? p[j] : copy_prob();
            reach_at[j+1]=q>0. && q<=1. ? reach_at[j]*q : 0.;
            if (j<scored && v095::forkable(ids[j+1],alt[j],p[j],second[j],gap)) {
                available|=1u<<j;
                ++offered;
            }
        }
        int parents[kMaxTreeNodes],leaves=0,spine=primary;
        while (spine+leaves<limit) {
            int best=-1;
            double best_rate=rate();
            if (spine<len) {
                const double cost=row_ms+((spine==primary && spine<=scored) ? hop_wait : 0.);
                if (earns(reach_at[spine],cost)) {
                    best=spine;
                    best_rate=reach_at[spine]/cost;
                }
            }
            for (int j=0;j<spine-1;++j) if (available&(1u<<j)) {
                const double gain=reach_at[j]*second[j];
                if (earns(gain) && gain/row_ms>best_rate) {
                    best_rate=gain/row_ms;
                    best=j;
                }
            }
            if (best<0) break;
            if (best==spine) ++spine;
            else { parents[leaves++]=best; available&=~(1u<<best); }
        }
        VxdfTreeSpec out=pack(ids,spine,spine,scored,nullptr,nullptr,nullptr,0);
        for (int i=0;i<leaves;++i) {
            const int j=parents[i], t=out.n_nodes++;
            out.token_id[t]=alt[j];
            out.parent[t]=int8_t(j);
            out.depth[t]=uint8_t(j+1);
            out.ancestor_mask[t]=out.ancestor_mask[j]|(1u<<t);
            out.origin[t]=vxdf::NodeOrigin::NeuralDraft;
            out.engram_bucket[t]=-1;
        }
        first_copy=scored+1;
        end_copy=spine;
        trimmed+=offered-out.n_nodes;
        return out;
    }
};

struct Stats {
    RowBudget budget;
    int64_t verified_rows=0;
    tree::ProjectionCounts counts;
    int64_t hits=0, misses=0, grafts=0, copied=0, hop=0, fused=0, width=0, windows=0, mih=0, peak_tile=0, host_tree=0;
    void report() const {
        if (!v095::tracing() || !windows) return;
        std::fprintf(stderr,"[haro-v095-trace] path=ri531 windows=%lld async_hits=%lld async_misses=%lld "
            "ngram_graft_hits=%lld ngram_graft_toks=%lld df2_2hop_toks=%lld tree_fused_mk=%lld max_T=%lld mih5_wide_tile=%lld peak_tile=%lld tree_host_windows=%lld owner_maps=%lld gu_tile8=%lld gu_tile16=%lld "
            "budget_trimmed_rows=%lld late_hops_skipped=%lld mean_rows_verified=%.4f "
            "q8_tc_n16_hits=%lld q8_dp4a_n16_fallbacks=%lld compact_mih5=%lld compact_mih1=%lld\n",
            (long long)windows,(long long)hits,(long long)misses,(long long)grafts,
            (long long)copied,(long long)hop,(long long)fused,(long long)width,(long long)mih,(long long)peak_tile,(long long)host_tree,
            (long long)counts.maps,(long long)counts.gu8,(long long)counts.gu16,
            (long long)budget.trimmed,(long long)budget.late,double(verified_rows)/windows,
            (long long)counts.tc16,(long long)counts.dp16,(long long)counts.compact5,(long long)counts.compact1);
    }
};
} // namespace haro::v096

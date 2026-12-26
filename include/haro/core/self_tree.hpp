// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/haro_vxdf.hpp"
#include "haro/core/v095_policy.hpp"
#include "haro/core/tree_layout.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>

namespace haro::self_tree {
using vxdf::VxdfTreeSpec;
using vxdf::NodeOrigin;
using tree::kMaxTreeNodes;
constexpr int max_steps=8;

// Both endpoints are skipped. In particular 8..27 retains layers 0..7,28..39.
struct Config {
    bool ngram=false, skip=false, parallel=false, linear=false;
    bool adaptive=true, retain=true; // consulted only by the corresponding opt-in proposer
    int cap=24, steps=4, first=8, last=27, n=3;
    bool graph(const VxdfTreeSpec& t,bool fused) const {
        return !linear && (t.has_branches() || (fused && t.n_nodes>1 && !(adaptive && ngram)));
    }
    bool active() const { return ngram || skip; }
    bool keep(int l) const { return l>=0 && l<40 && (l<first || l>last); }
    int layers() const { return 39-last+first; }
    bool valid(int compiled) const {
        return (!parallel || skip) && cap>=2 && cap<=kMaxTreeNodes && cap<=compiled &&
            n>=1 && n<=16 && steps>=1 && steps<=max_steps &&
            first>0 && first<=last && last<39;
    }
};
inline bool parse_interval(const char* raw,int& first,int& last) {
    if (!raw) return true;
    const char* p=raw;
    auto layer=[&](int& dst) {
        if (*p<'0' || *p>'9') return false;
        dst=*p++-'0';
        if (*p>='0' && *p<='9') dst=10*dst+(*p++-'0');
        return true;
    };
    int a,b;
    if (!layer(a) || *p++!='.' || *p++!='.' || !layer(b) || *p ||
        a<1 || a>b || b>=39) return false;
    first=a; last=b;
    return true;
}
inline Config config() {
    Config c;
    c.ngram=v095::enabled("HARO_SELF_NGRAM_TREE");
    c.skip=v095::enabled("HARO_SELF_SKIP_DRAFT");
    c.parallel=v095::enabled("HARO_SELF_SKIP_PARALLEL");
    c.linear=v095::enabled("HARO_SELF_TREE_LINEAR");
    if (!c.active()) return c;
    auto toggle=[](const char* key,bool& flag) {
        const char* s=std::getenv(key);
        if (!s) return true;
        if (std::strcmp(s,"0") && std::strcmp(s,"1")) return false;
        flag=*s=='1';
        return true;
    };
    if ((c.ngram && !toggle("HARO_SELF_ADAPTIVE_T",c.adaptive)) ||
        (c.skip && !toggle("HARO_SELF_SKIP_RETAIN_TRUNK",c.retain))) { c.cap=-1; return c; }
    auto number=[](const char* name,int lo,int hi,int def) {
        if (!std::getenv(name)) return def;
        return v095::integer(name,lo,hi,-1);
    };
    c.cap=number("HARO_SELF_TREE_MAX_NODES",2,kMaxTreeNodes,24);
    if (c.ngram) c.n=number("HARO_SELF_NGRAM_MIN_N",1,16,3);
    if (c.skip) {
        c.steps=number("HARO_SELF_SKIP_STEPS",1,max_steps,4);
        if (!parse_interval(std::getenv("HARO_SELF_SKIP_LAYERS"),c.first,c.last)) c.first=-1;
    }
    return c;
}

// Only scratch proposals may prune the target's routing. The server has
// already resolved both the top-p command line option and its environment.
inline bool full_routing(bool top_p) {
    return !top_p && !v095::enabled("HARO_PREFILL_COMPACT_ROUTE");
}
inline bool stage_b_flags() {
    return v095::enabled("HARO_DF2_2HOP") || v095::enabled("HARO_DF2_WIDE_BLOCK") ||
        v095::enabled("HARO_DF2_NGRAM_GRAFT") || v095::enabled("HARO_DF2_ASYNC_PIPE") ||
        v095::enabled("HARO_DF2_ASYNC_GUESS") || v095::enabled("HARO_DRAFT_SELF_TOPK");
}
template<class Options>
bool isolated(const Options& o,bool stacked) {
    return !stacked && o.serve && o.batch==0 && o.pipeline_windows<=0 && o.layer_split.empty() &&
        o.draft.empty() && o.draft_model.empty() && o.draft_vxdf.empty() &&
        !o.draft_auto && o.mtp.empty() && o.lookup_chain==0;
}

// Accepted inputs consist of a spine prefix and at most one terminal leaf.
// If EOS or the output limit truncates that prefix, never promote the leaf.
// The final emitted prediction is the next anchor and has no state row yet.
inline bool clip_commit(const VxdfTreeSpec& t,int keep,int& spine,int& leaf) {
    if (t.n_nodes<1 || t.n_nodes>kMaxTreeNodes || t.spine_len<1 || t.spine_len>t.n_nodes ||
        spine<1 || spine>t.spine_len || keep<1 || keep>spine+int(leaf>=0) || leaf < -1) return false;
    if (leaf>=0 && (leaf<t.spine_len || leaf>=t.n_nodes || t.parent[leaf]!=spine-1)) return false;
    if (keep<=spine) { spine=keep; leaf=-1; }
    return true;
}

struct Counters {
    tree::ProjectionCounts counts;
    int64_t windows=0, tree_windows=0, proposed=0, accepted=0, skip_rows=0, skip_passes=0;
    int64_t copies=0, recycled=0, lookahead=0, leaves=0, leaf_hits=0;
    int64_t fused=0, host=0, wide=0;
    int64_t linear_windows=0, parallel8=0, rejected_plans=0, singletons=0;
    int64_t misses=0, matches=0, throttled=0, retained_calls=0, retained_rows=0;
    double ewma_acc=1.;
    int peak=0, tile=0;
    bool cold() const { return ewma_acc<0.25; }
    void record(const VxdfTreeSpec& t,int a,bool leaf,bool graph,const tree::GraphWork& w) {
        counts.add(w);
        const int m=w.tile();
        ++windows;
        proposed+=t.n_nodes-1;
        accepted+=a;
        // Weight each completed target window once, including a one-row miss.
        ewma_acc+=(double(a)-ewma_acc)*0.25;
        leaves+=t.n_nodes-t.spine_len;
        leaf_hits+=leaf;
        peak=std::max(peak,t.n_nodes);
        tree_windows+=t.has_branches() || graph;
        linear_windows+=!graph && t.n_nodes>1;
        singletons+=t.n_nodes==1;
        fused+=graph && w.fused;
        host+=graph && !w.resident;
        wide+=m!=0;
        tile=std::max(tile,m);
    }
    void report(const Config& c,bool df2,bool mtp,bool requested,bool external) const {
        if (!v095::tracing()) return;
        std::fprintf(stderr,"[haro-v095-trace] path=ri531a stage=A df2=%d mtp=%d windows=%lld "
            "tree_windows=%lld proposed=%lld accepted=%lld ngram_graft_toks=%lld recycled=%lld lookahead=%lld "
            "skip_rows=%lld skip_passes=%lld kept_layers=%d parallel=%d leaves=%lld leaf_hits=%lld "
            "tree_fused_mk=%lld tree_host_windows=%lld mih5_wide_tile=%lld peak_tile=%d max_T=%d owner_maps=%lld gu_tile8=%lld gu_tile16=%lld "
            "req_df2=%d draft_on=%d linear_windows=%lld parallel8=%lld rejected_plans=%lld singletons=%lld "
            "adaptive=%d suffix_misses=%lld suffix_hits=%lld throttled=%lld ewma_acc=%.6f "
            "retain_trunk=%d retained_calls=%lld retained_rows=%lld\n",
            int(df2),int(mtp),(long long)windows,(long long)tree_windows,(long long)proposed,(long long)accepted,
            (long long)copies,(long long)recycled,(long long)lookahead,(long long)skip_rows,(long long)skip_passes,
            c.skip ? c.layers() : 0,int(c.parallel),(long long)leaves,(long long)leaf_hits,
            (long long)fused,(long long)host,(long long)wide,tile,peak,
            (long long)counts.maps,(long long)counts.gu8,(long long)counts.gu16,
            int(requested),int(external),(long long)linear_windows,(long long)parallel8,
            (long long)rejected_plans,(long long)singletons,int(c.ngram && c.adaptive),
            (long long)misses,(long long)matches,(long long)throttled,ewma_acc,
            int(c.skip && c.retain),(long long)retained_calls,(long long)retained_rows);
    }
};

// A pair of continuation offsets per bucket. The sequence stays in the
// committed request buffer. A collision can evict a suggestion but cannot
// forge a prefix, because lookup compares the actual preceding token IDs.
struct Bucket { int32_t recent=-1, other=-1; };
struct Choices {
    int id[2]={-1,-1};
    bool add(int v) {
        if (v<0 || v==id[0]) return false;
        const bool first=id[0]<0;
        if (first) id[0]=v;
        else if (id[1]<0) id[1]=v;
        return first;
    }
};
// A block call takes independent guesses in a single causal sweep. For the
// serial control, replay the tentative inputs from the immutable root and
// project only the newest row. No kernel advances a persistent draft cursor.
struct ProposalInputs {
    int32_t ids[max_steps]{};
    int rows=0;
    template<class Execute>
    bool issue(const Config& c,const int32_t* in,int n,int32_t* out,Counters& stats,Execute exec) {
        if (!in || !out || n<1 || n>max_steps || (!c.parallel && n!=1)) return false;
        if (!c.retain) return exec(in,n,out,false,false);
        if ((c.parallel && rows) || rows>max_steps-n) return false;
        std::copy_n(in,n,ids+rows);
        rows+=n;
        if (!exec(ids,rows,out,true,!c.parallel)) return false;
        ++stats.retained_calls;
        stats.retained_rows+=rows;
        return true;
    }
};
struct Pending {
    int64_t at=-1;
    int32_t anchor=-1;
    int count=0;
    int32_t rejected[kMaxTreeNodes]{}, shifted[kMaxTreeNodes]{};
    bool matches(int64_t pos,int x) const { return at==pos && anchor==x && count>0; }
};
class Request {
    static constexpr unsigned slots=32768;
    std::vector<Bucket> table;
    size_t seen=0;
    Pending prior{};
    int n=3;
    unsigned key(const int32_t* p) const {
        uint32_t h=2166136261u;
        for (int i=0;i<n;++i) h=(h^uint32_t(p[i]))*16777619u;
        return (h^(h>>16))&(slots-1);
    }
    void index(const std::vector<int32_t>& ids) {
        if (ids.size()<seen) reset(n);
        if (table.empty()) table.resize(slots);
        for (size_t j=std::max(seen,size_t(n));j<ids.size();++j) {
            auto& b=table[key(ids.data()+j-n)];
            if (b.recent>=0 && ids[b.recent]!=ids[j]) b.other=b.recent;
            b.recent=int32_t(j);
        }
        seen=ids.size();
    }
    Choices choices(const std::vector<int32_t>& history,const int32_t* path,int len,
                    bool valid,int& recycled) const {
        Choices c;
        recycled=-1;
        const int left=std::max(0,n-len);
        if (history.size()<size_t(left)) return c;
        int32_t match[16];
        if (left) std::copy_n(history.end()-left,left,match);
        std::copy_n(path+len-(n-left),n-left,match+left);
        const auto b=table[key(match)];
        for (int j : {b.recent,b.other})
            if (j>=n && size_t(j)<history.size() && std::equal(match,match+n,history.data()+j-n))
                c.add(history[j]);
        if (valid) {
            for (int j=n;j<prior.count;++j) {
                if (std::equal(match,match+n,prior.rejected+j-n)) {
                    recycled=prior.rejected[j];
                    break;
                }
            }
        }
        return c;
    }
public:
    Counters stats{};
    void reset(int minimum) {
        n=std::clamp(minimum,1,16);
        seen=0;
        table.clear();
        prior={};
        stats={};
    }
    // The previous rejected rows are disposable proposal data. Reuse them
    // only on the very next committed position and with its actual bonus ID.
    void committed(const VxdfTreeSpec& t,int first_rejected,int64_t at,int bonus,
                   const int32_t* predictions) {
        prior={};
        if (!predictions || first_rejected<1 || first_rejected>=t.spine_len ||
            t.spine_len>kMaxTreeNodes || at<0 || bonus<0) return;
        prior.at=at;
        prior.anchor=bonus;
        prior.count=t.spine_len-first_rejected;
        std::copy_n(t.token_id+first_rejected,prior.count,prior.rejected);
        std::copy_n(predictions+first_rejected,prior.count,prior.shifted);
    }
    // One parallel sweep is a Jacobi proposal, never an assertion that
    // the inputs beyond row zero are correct. No synthetic mask ID is used.
    template<class Project>
    bool propose(const Config& c,const std::vector<int32_t>& history,int64_t pos,
                 int anchor,int budget,int vocab,Project project,VxdfTreeSpec& t) {
        t={};
        if (anchor<0 || anchor>=vocab || pos<0 || budget<1 || budget>c.cap ||
            !c.valid(kMaxTreeNodes) || c.n!=n || size_t(pos)!=history.size()) return false;
        if (c.ngram) index(history);
        const bool adaptive=c.ngram && c.adaptive;
        const bool cold=adaptive && stats.cold();
        const bool live=!cold && prior.matches(pos,anchor);
        // An exact match always wakes the suffix path, even from a cold EWMA.
        // Only the optional neural proposals and unverified tail guesses cool down.
        const int count=c.skip && !cold ? std::min(budget-1,c.steps) : 0;
        // A checked device plan may decline the whole block. Never keep
        // earlier serial suggestions or recycle any failed block in that case.
        auto anchor_only=[&](bool bad=true) {
            stats.rejected_plans+=bad;
            prior={};
            t.n_nodes=t.spine_len=1;
            t.token_id[0]=anchor;
            t.parent[0]=-1;
            t.ancestor_mask[0]=1;
            t.origin[0]=NodeOrigin::Anchor;
            t.engram_bucket[0]=-1;
            return true;
        };
        if (adaptive) {
            int unused=-1;
            if (cold) ++stats.throttled;
            if (choices(history,&anchor,1,false,unused).id[0]<0) {
                ++stats.misses;
                return anchor_only(false);
            }
            ++stats.matches;
        }
        int32_t seed[max_steps]{};
        if (count && c.parallel) {
            int32_t input[max_steps]={anchor};
            for (int i=1;i<count;++i) {
                int recycled=-1;
                Choices options;
                if (c.ngram) options=choices(history,input,i,live,recycled);
                const int guess=live && i<=prior.count ? prior.shifted[i-1] : -1;
                const int recent=history.size()>=size_t(i) ? history[history.size()-i] : anchor;
                input[i]=options.id[0]>=0 ? options.id[0] : guess>=0 && guess<vocab ? guess : recent;
            }
            if (!project(input,count,seed)) return false;
            if (seed[0]==-1) return anchor_only();
            stats.parallel8+=count==max_steps;
            ++stats.skip_passes;
        } else {
            int32_t x=anchor;
            for (int j=0;j<count;++j) {
                if (!project(&x,1,seed+j)) return false;
                if (seed[j]==-1) return anchor_only();
                if (seed[j]<0 || seed[j]>=vocab) return false;
                x=seed[j];
                ++stats.skip_passes;
            }
        }
        stats.skip_rows+=count;
        for (int j=0;j<count;++j) if (seed[j]<0 || seed[j]>=vocab) return false;
        t.n_nodes=0;
        auto append=[&](int parent,int token,NodeOrigin origin) {
            int j=t.n_nodes++;
            t.token_id[j]=token;
            t.parent[j]=int8_t(parent);
            t.depth[j]=uint8_t(parent+1);
            t.ancestor_mask[j]=(1u<<j)|(parent<0 ? 0u : t.ancestor_mask[parent]);
            t.origin[j]=origin;
            t.engram_bucket[j]=-1;
        };
        append(-1,anchor,NodeOrigin::Anchor);
        int32_t alt[kMaxTreeNodes];
        int parents[kMaxTreeNodes], nalt=0;
        while (t.n_nodes+nalt<budget) {
            const int j=t.n_nodes-1;
            Choices picks;
            int rec=-1;
            bool used_rec=false, used_shift=false;
            if (j<count) picks.add(seed[j]);
            if (c.ngram) {
                const auto found=choices(history,t.token_id,j+1,live,rec);
                picks.add(found.id[0]);
                picks.add(found.id[1]);
                // No branch may come solely from a rejected path. Only the
                // opt-out control may turn an unverified tail into more rows.
                if (!adaptive) {
                    used_rec=picks.add(rec);
                    if (live && j<prior.count) used_shift=picks.add(prior.shifted[j]);
                }
            }
            const int token=picks.id[0];
            if (token<0 || token>=vocab) break;
            NodeOrigin origin=NodeOrigin::SelfSkip;
            if (j>=count) {
                if (used_rec) { ++stats.recycled; origin=NodeOrigin::Lookahead; }
                else if (used_shift) {
                    ++stats.lookahead; origin=NodeOrigin::Lookahead;
                } else { ++stats.copies; origin=NodeOrigin::CopyPtr; }
            }
            append(j,token,origin);
            if (!c.linear && picks.id[1]>=0 && picks.id[1]<vocab && nalt<budget/3 &&
                std::max(count+1,t.n_nodes)+nalt<budget) {
                parents[nalt]=j;
                alt[nalt++]=picks.id[1];
            }
        }
        t.spine_len=t.n_nodes;
        for (int j=0;j<nalt;++j) append(parents[j],alt[j],NodeOrigin::Lookahead);
        prior={};
        return true;
    }
};
} // namespace haro::self_tree

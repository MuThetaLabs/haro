// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <functional>
#include <set>
#include <string>
#include <cstring>
#include <vector>
namespace haro::v095 {
// RI708: immutable after CLI parsing. -1 inherits the original v095 policy.
inline bool enabled(const char* key);
// W10 has no automatic promotions. Zero is the incumbent for every option.
struct Pf10 {
    enum Bit : unsigned { HC10=1, Out10=2, Oct10=4, Gu10=8, Own10=16 };
    unsigned bits=0,seen=0;
    int sm=0,dev=-1;
    int64_t ceiling=0;
    uint64_t generation=0;
    bool hc() const {return (bits&HC10)!=0;}
    bool out() const {return (bits&Out10)!=0;}
    bool oct() const {return (bits&Oct10)!=0;}
    bool gu() const {return (bits&Gu10)!=0;}
    bool owns() const {return (bits&Own10)!=0;}
    bool stages() const {return (bits&15u)!=0;}
    int parse(const char* arg,const char* value) {
        const char* const keys[]={"--pf10-hc","--pf10-out","--pf10-8q","--pf10-gu","--coda-owns-pending"};
        for (unsigned k=0;k<sizeof(keys)/sizeof(keys[0]);++k) if (std::strcmp(arg,keys[k])==0) {
            if (generation || (seen&(1u<<k)) || !value ||
                (value[0]!='0' && value[0]!='1') || value[1]) return -1;
            seen|=1u<<k;
            if (*value=='1') bits|=1u<<k;
            return 1;
        }
        return 0;
    }
};
// The only mutable owner is the startup thread. Graphs and workers read a
// process-lifetime snapshot. A different plan requires a new process.
inline Pf10& pending815() { static Pf10 opt; return opt; }
inline const Pf10& pf10() {return pending815();}
inline int reject815(const char* why) {
    std::fprintf(stderr,"RI815_TOTAL requested=%u veto=1 reason=%s\n",pf10().bits,why);
    return 2;
}
enum Stage815 : int { Hc815, Out815, Oct815, Gu815, Count815 };
struct Work815 {
    unsigned long long selected=0,eligible=0,executed=0,fallback=0,veto=0,units=0;
};
struct Stats815 {
    Work815 work[Count815]{};
    bool in_request=false, hc_site=false;
    double exposed=0,expand=0,wait=0,projection=0;
    unsigned long long sampled=0;
    void note(Stage815 s,bool eligible,bool launched,uint64_t units,bool veto=false) {
        if (!in_request) return;
        auto& w=work[s]; ++w.selected; w.eligible+=eligible; w.executed+=launched;
        w.fallback+=!launched; w.veto+=veto;
        if (launched) w.units+=units;
    }
    void emit(int64_t n) const {
        const char* const name[Count815]={"hc","ssm_out","8q","gu128"};
        for (int i=0;i<Count815;++i) if (pf10().bits&(1u<<i)) {
            const auto& w=work[i];
            std::fprintf(stderr,"RI815_TOTAL stage=%s tokens=%lld selected=%llu eligible=%llu executed=%llu fallback=%llu veto=%llu units=%llu status=%s\n",
                name[i],(long long)n,w.selected,w.eligible,w.executed,w.fallback,w.veto,w.units,
                w.executed?"DISPATCHED":"NOT_EXERCISED");
        }
        if (pf10().out()) std::fprintf(stderr,
            "RI815_Q8 baseline=%llu expansion_ms=%.9f exposed_wait_ms=%.9f baseline_projection_ms=%.9f\n",
            sampled,expand,wait,projection);
    }
};
inline Stats815& stats815() {static thread_local Stats815 t;return t;}
struct Request815 {
    Stats815* p=nullptr;
    int64_t n=0;
    explicit Request815(int64_t tokens):n(tokens) {
        if (pf10().stages() && !stats815().in_request) {
            p=&stats815(); *p=Stats815{}; p->in_request=true;
        }
    }
    ~Request815() {if(p) {p->in_request=false; p->emit(n);}}
};
} // namespace haro::v095
namespace haro::prefill {
bool ri810_output815(const uint16_t*,const void*,float*,int64_t,int64_t,int64_t,int64_t,void*);
}
namespace haro::v095 {
struct Ri708Policy {
    int phase=0, shared=0, q8=-1, approx=-1, wy=-1;
    bool routed_trace=false;
    bool kh_warp=false, conv_fuse=false;
    int conv_mode=-1;   // inherited platform policy, unless explicitly selected
    bool hmma723=false; // opt-in permits rounded Q and P in approximate prefill only
    bool quad734=false, pipe734=false, sync734=false, tail734=false, rn734=false;
    bool any734() const { return quad734 || pipe734 || sync734 || rn734 || tail734; }
    bool qkvz728=false, di728=false, upmix742=false;
    int ss740=-1; // -1 inherits the stock ScaleShift selection
    int v3740=-1, splits740=0; // diagnostic overrides, inherit native routing when absent
    int pair=0;
    int64_t pair_chunk=0;
    bool pair_plan=false;
    bool tail_split=false;
    bool v42_control=false;
    bool pair_on() const { return pair==1; }
    bool protected_prefill() const { return hmma723 || tail_split || v42_control || pair_plan || pair_on(); }
    bool active() const { return qkvz728 || di728 || upmix742 || kh_warp || conv_fuse || conv_mode>=0 || routed_trace || phase || shared || q8==1 || wy==1 || protected_prefill(); }
    bool requires_chunk_major() const { return active(); }
};
inline Ri708Policy& ri708() { static Ri708Policy opt; return opt; }
struct Ri708Trace {
    long long packs=0, consumers=0, bytes=0, avoided=0, declined=0;
    long long direct=0, hc=0, ordered=0, control=0;
    long long cublas=0, projected=0, mmq=0, cached=0, side=0, sliced=0, dequant=0, other=0;
    void print() const {
        std::fprintf(stderr,"RI708_DISPATCH packs=%lld consumers=%lld pack_bytes=%lld saved_pack_bytes=%lld "
            "declined=%lld q8_direct=%lld hc_direct=%lld wy_ordered=%lld wy_control=%lld "
            "cublas_fp16=%lld cublas_dense=%lld mmq=%lld cached=%lld side=%lld sliced=%lld dequant=%lld other=%lld\n",
            packs,consumers,bytes,avoided,declined,direct,hc,ordered,control,cublas,projected,mmq,cached,side,sliced,dequant,other);
    }
};
inline Ri708Trace& ri708_trace() { static thread_local Ri708Trace trace; return trace; }
inline bool enabled(const char* key) {
    const char* x=std::getenv(key);
    return x && std::strcmp(x,"1")==0;
}
inline bool tracing() {
    static const bool on=enabled("HARO_V095_TRACE");
    return on;
}
inline void trace(const char* path, int64_t rows, int64_t detail) {
    if (!tracing()) return;
    // Only the first host dispatch of each path. CUDA graph capture records a
    // launch site, not the number of subsequent device executions.
    static std::mutex lock;
    static std::set<std::string, std::less<>> seen;
    std::lock_guard<std::mutex> hold(lock);
    if (seen.find(path)!=seen.end()) return;
    seen.emplace(path);
    std::fprintf(stderr,"[haro-v095-trace] path=%s rows=%lld detail=%lld\n",
                 path,(long long)rows,(long long)detail);
    std::fflush(stderr);
}
inline int integer(const char* key, int lo, int hi, int def) {
    const char* v=std::getenv(key);
    if (!v || !*v) return def;
    char* end=nullptr;
    const long x=std::strtol(v,&end,10);
    return !*end && lo<=x && x<=hi ? int(x) : def;
}
inline double fraction(const char* key, double def) {
    const char* v=std::getenv(key);
    if (!v || !*v) return def;
    char* end=nullptr;
    double x=std::strtod(v,&end);
    return !*end && x>=0 && x<=1 ? x : def;
}
inline bool compact_on() {
    static const bool on=enabled("HARO_PREFILL_COMPACT_ROUTE");
    return on;
}
inline bool q8_requested() {
    static const bool on=enabled("HARO_V095_Q8_IMMA");
    return ri708().q8<0 ? on : ri708().q8!=0;
}
inline bool mih_requested() {
    static const bool on=enabled("HARO_V095_MIH_IMMA");
    return on;
}
// Only the separately opted-in arms may replace FP activations or change
// summation order. Callers of these two gates bypass native fusion.
inline bool q8_on() {
    static const bool approx=enabled("HARO_V095_Q8_APPROX");
    return q8_requested() && (ri708().approx<0 ? approx : ri708().approx!=0);
}
inline bool mih_on() {
    static const bool on=mih_requested() && enabled("HARO_V095_MIH_APPROX");
    return on;
}
inline bool q8_exact_shape(int m, int n, int k, int packed_n, int packed_k) {
    return m>=4 && m<=8 && n>=512 && n%16==0 && n==packed_n &&
           (k==2048 || k==4096) && k==packed_k;
}
template<class C, class S>
inline bool kv6_layout(int d, int ff, uint64_t pitch, const C& code, const S& scale) {
    if (d!=2048 || ff!=512 || pitch!=1228800) return false;
    for (int j=0;j<3;++j)
        if (code[j]!=409600u*j || scale[j]!=409600u*j+393216u) return false;
    return true;
}
// Sorted top-8, as emitted by route_kernel. Reserve the suffix of this routing group.
// A zero retained mass or invalid row always keeps the entire row.
inline int compact(float* w,int rows,int keep,double tail,uint8_t* widths=nullptr) {
    if (widths) std::fill_n(widths,rows,uint8_t(8));
    if (keep<1 || keep>=8 || !(tail>=0 && tail<=1)) return rows*8;
    const int cut=rows-int(std::ceil(rows*tail));
    int total=rows*8;
    for (int t=0;t<cut;++t) {
        float* a=w+t*8;
        float mass=0, whole=0;
        bool valid=true;
        for (int j=0;j<8;++j) {
            valid &= std::isfinite(a[j]) && a[j]>=0 && (!j || a[j]<=a[j-1]);
            if (j<keep) mass+=a[j];
            whole+=a[j];
        }
        if (!valid || !(mass>0) || !std::isfinite(whole)) continue;
        const float scale=whole/mass;
        for (int j=0;j<keep;++j) a[j]*=scale;
        for (int j=keep;j<8;++j) a[j]=0;
        if (widths) widths[t]=uint8_t(keep);
        total-=8-keep;
    }
    return total;
}
inline int compact(float* w,int rows,uint8_t* widths) {
    static const int keep=integer("HARO_PREFILL_COMPACT_K",1,8,2);
    static const double tail=fraction("HARO_PREFILL_COMPACT_TAIL_FRAC",.33);
    const int result=compact(w,rows,keep,tail,widths);
    trace("compact",rows,result);
    return result;
}

inline bool tc_first_n16() {
    static const bool on=enabled("HARO_Q8_TC_FIRST_N16");
    return on;
}
inline bool compact_mih5() {
    static const bool on=enabled("HARO_MIH5_COMPACT_GROUPS");
    return on;
}
inline bool compact_mih1() {
    static const bool on=enabled("HARO_MIH1_COMPACT_GROUPS");
    return on;
}
constexpr bool tc16_shape(int t,int in,int out) {
    return t>=9 && t<=16 && in>0 && in%32==0 && out>=1024;
}
inline int wide_mih5_tile() {
    static const int value=[] {
        const char* p=std::getenv("HARO_MIH5_TREE_TILE");
        if (!p || !std::strcmp(p,"16")) return 16;
        return !std::strcmp(p,"8") ? 8 : -1;
    }();
    return value;
}
inline int wide_mih5_owner() {
    static const int value=[] {
        const char* p=std::getenv("HARO_MIH5_GU_OWNER");
        if (!p || !std::strcmp(p,"1")) return 1;
        return !std::strcmp(p,"0") ? 0 : -1;
    }();
    return value;
}
inline bool wide_mih5() {
    static const bool on=enabled("HARO_MIH5_WIDE_TREE");
    return on;
}
inline int tree_limit() {
    static const int cap=integer("HARO_DF2_TREE_MAX_NODES",8,16,0);
    return cap;
}
// The tree graph always uses one group. Its metadata must not replace
// the same-width linear graph's split plan during capture or replay.
inline int plan_groups(int linear, bool tree) {
    return tree || linear<=0 ? 1 : linear;
}
struct DraftMap {
    // Scalar planes are spaced by 16 words. The two top-k planes carry
    // 15 rows of 16 entries, including the optional wide linear proposal.
    static constexpr int stride=16, topk=16, rows=stride-1;
    static constexpr int prob=stride, second=2*stride, prob2=3*stride;
    static constexpr int entropy=4*stride, lse=5*stride, ids=6*stride;
    static constexpr int logits=ids+rows*topk, words=logits+rows*topk;
};
inline bool interleave_head(int type, int n) {
    return type==14 && n>=2 && n<=8; // wider indexed calls interleave each chunk internally
}
struct WindowLimits { int verify, draft; };
inline WindowLimits tree_windows(int requested,int neural,int draft_cap,int nodes) {
    const int draft=std::min(8,neural>0 ? std::min(neural,requested) : requested);
    const int spine=draft_cap>0 ? std::min(draft_cap,draft) : draft;
    const int linear=draft_cap>0 ? std::min(draft_cap,requested) : requested;
    return {std::max(linear,std::min(nodes,16)),spine};
}
// A leaf follows the history at its parent, never the preceding physical row.
inline bool leaf_history(int32_t* hist,int h,int spine,int leaf,int parent,int32_t id) {
    if (!hist || h<1 || spine<1 || leaf<spine || leaf>=32 || parent<0 || parent>=spine) return false;
    const auto* src=hist+size_t(parent)*h;
    auto* out=hist+size_t(leaf)*h;
    std::copy_n(src+1,h-1,out);
    out[h-1]=id;
    return true;
}
// The verifier already copies 32 metadata words. Bytes 76..83 encode a
// visit order: after each spine update, score its leaves without mutating it.
inline bool tree_order(const int32_t* parents,int nodes,int spine,int32_t* order) {
    if (!parents || !order || spine<1 || spine>nodes || nodes>16) return false;
    uint32_t words[2]={};
    int n=0;
    auto emit=[&](int t) { words[n/8]|=uint32_t(t)<<(4*(n%8)); ++n; };
    for (int t=0;t<spine;++t) {
        if (parents[t]!=t-1) return false;
        emit(t);
        for (int j=spine;j<nodes;++j) if (parents[j]==t) emit(j);
    }
    if (n!=nodes) return false;
    std::memcpy(order,words,sizeof(words));
    return true;
}
inline float tree_gap() {
    static const float gap=float(fraction("HARO_DF2_TREE_GAP",.35));
    return gap;
}
inline bool forkable(int a,int b,float p,float q,float gap) {
    return a>=0 && b>=0 && a!=b && p>=0 && p<=1 && q>0 && q<=1 && p-q<gap;
}
inline bool fallback(bool missing, float confidence,float limit) {
    return missing || !std::isfinite(confidence) || confidence<=0 || confidence>1 || confidence<limit;
}
inline int head_width(int hot, int base, int vocab) {
    return hot>0 && hot<base ? hot : (base>0 ? base : vocab);
}
// Input IDs select embeddings. Only *output* validity/confidence can request
// a second draft head. Target verification never reads the proposal table.
inline bool draft_retry(int id, int vocab, float p, float limit) {
    return fallback(id<0 || id>=vocab,p,limit);
}
struct Shortlist {
    std::vector<int32_t> base, recent, rows;
    std::vector<uint8_t> used;
    int cap=0;
    template<class Id>
    void refresh(const Id* ids,size_t count,bool fresh) {
        if (!cap) return;
        if (fresh) recent.clear();
        const size_t budget=size_t(cap)/4;
        for (auto id:rows) used[id]=0;
        rows.clear();
        auto take=[&](int32_t id) {
            if (id>=0 && size_t(id)<used.size() && !used[id] && rows.size()<size_t(cap)) {
                used[id]=1;
                rows.push_back(id);
            }
        };
        const int fixed=cap-int(budget);
        for (int j=0;j<fixed;++j) take(base[j]);
        for (size_t j=count;j && rows.size()<size_t(cap);) {
            --j;
            if (ids[j]>=0 && uint64_t(ids[j])<used.size()) take(int32_t(ids[j]));
        }
        for (auto it=recent.rbegin();it!=recent.rend() && rows.size()<size_t(cap);++it) take(*it);
        recent.assign(rows.rbegin(),rows.rend()-fixed);
        for (auto id:base) { if (rows.size()==size_t(cap)) break; take(id); }
        std::sort(rows.begin(),rows.end());
    }
    bool has(int id) const { return id>=0 && size_t(id)<used.size() && used[id]; }
};
inline bool same_pages(const void* ticket,const void* live,uint64_t old_gen,uint64_t live_gen,
                       int64_t old_pos,int64_t pos,int64_t old_len,int64_t len,int old_heads,int heads) {
    return live && ticket==live && old_gen==live_gen && pos>=0 && pos==old_pos &&
           len>0 && len==old_len && heads>0 && heads==old_heads;
}
struct SelfPlan {
    int start, end;
    bool valid() const { return start>0 && start<=end && end<40 && start+end==40; }
    bool take(int l) const { return valid() && l>=0 && l<40 && (l<start || l>=end); }
};
inline SelfPlan self_plan() {
    if (!enabled("HARO_DRAFT_SELF_TOPK")) return {0,0};
    return {integer("HARO_DRAFT_SKIP_START",1,20,8),integer("HARO_DRAFT_SKIP_END",20,39,32)};
}
struct Guess {
    int64_t pos=-1;
    int anchor=-1;
    uint64_t epoch=0;
    bool matches(int64_t p,int token,uint64_t generation) const {
        return pos>=0 && p==pos && token>=0 && token==anchor && generation==epoch;
    }
};
} // namespace haro::v095

// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace haro::tree {
// One normalised proposal row and exactly one selected expert per group.
// Align the device address array to two 32-bit words.
struct SelfPlanLayout {
    int rows, starts, dst, tok, ptr;
    constexpr explicit SelfPlanLayout(int n)
        : rows(n), starts(1), dst(n+2), tok(2*n+2), ptr((3*n+3)&~1) {}
    constexpr int words_used() const { return ptr+2*rows; }
    // A sticky device status word follows all pointers, outside the plan.
    constexpr int storage_words() const { return words_used()+1; }
};
static_assert(SelfPlanLayout(1).ptr==6 && SelfPlanLayout(8).words_used()==42);
// Stage A uses the verifier's normal attention kernels on a single ordered
// stream. Before an append, save exactly the rows it can overwrite. Restore
// them after the last read and before reusing the expert scratch. No host
// or remapping KV pools are allowed in the full-index variant.
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIPCC__)
#define HARO_CACHE_HD __host__ __device__
#else
#define HARO_CACHE_HD
#endif
struct DraftCache {
    // K and V each have two heads of 256 scalars. The largest record is
    // a complete FP16 Splat cell and its FP32 surprise score.
    static constexpr int stride=513;
    uint32_t *k=nullptr, *v=nullptr, *sink_k=nullptr, *sink_v=nullptr, *surprise=nullptr;
    const int32_t* pages=nullptr;
    int page_size=0, sink=0, ring=0;
    uint32_t *tail=nullptr, *dead=nullptr, *pool=nullptr, *cursor=nullptr;
    int dim=0;
    int words(int n) const { return n*stride+(ring ? 0 : (5+(n+3)/4)*dim+1); }
    // Full indexer: R=4. The append writes the raw tail, dead row, cursor,
    // every completed block, and the spare immediately following it.
    HARO_CACHE_HD int index_words(int pos,int n) const {
        return (4+(pos+n)/4-pos/4+1)*dim+1;
    }
    HARO_CACHE_HD uint32_t* index_word(int pos,int i) const {
        if (!i) return cursor;
        --i;
        if (i<3*dim) return tail+i;
        if (i<4*dim) return dead+(i-3*dim);
        return pool+int64_t(pos/4)*dim+(i-4*dim);
    }
    HARO_CACHE_HD uint32_t* cell_word(int pos,int i) const {
        if (ring) {
            const bool in_sink=pos<sink;
            const int row=in_sink ? pos : (pos-sink)%ring;
            if (i==512) return !in_sink && surprise ? surprise+row : nullptr;
            uint32_t* plane=i<256 ? (in_sink ? sink_k : k) : (in_sink ? sink_v : v);
            return plane+int64_t(row)*256+(i&255);
        }
        // Q4_0 is 8 blocks of 18 bytes per head, 36 words.
        if (i>=144) return nullptr;
        const int page=pages[pos/page_size];
        if (page<0) return nullptr;
        const int h=(i%72)/36;
        return (i<72 ? k : v)+((int64_t(page)*2+h)*page_size+pos%page_size)*36+i%36;
    }
    template<bool Restore>
    HARO_CACHE_HD void transfer(uint32_t* journal,int pos,int n,int row,int lane,int step) const {
        const bool index=row==n;
        if (index && ring) return;
        const int count=index ? index_words(pos,n) : (ring ? stride : 144);
        for (int j=lane;j<count;j+=step) {
            uint32_t* live=index ? index_word(pos,j) : cell_word(pos+row,j);
            if (!live) continue;
            auto& saved=journal[row*stride+j];
            if constexpr (Restore) *live=saved;
            else saved=*live;
        }
    }
};
#undef HARO_CACHE_HD

inline constexpr int kMaxTreeNodes = 32;
// Keep legacy builder policies at 32. The physical verifier admits 48.
inline constexpr int wave = 48, spine = wave, position = spine+1, count = spine+2;
inline constexpr int order = spine+3, general=order+wave/4;
inline constexpr int depths=general+1, masks=depths+wave, euler=masks+2*wave, words=euler+wave;
static_assert(words==256);
// Wave 1.1 alone appends this table. A side chain has at most 47
// nodes, so byte 47 holds the last visible spine ancestor. Bit 1
// selects the table. Bits 8..13 encode cached fork+1. Bit 0 is deep.
constexpr int table_words=wave*wave/4;
static_assert(table_words*4==2304);
struct ForkStats { int saves=0, restores=0, rewinds=0; };
inline ForkStats index_sides(int32_t* meta,bool snapshot) {
    ForkStats stats;
    if (!(meta[general]&1)) return stats;
    const int len=meta[spine],n=meta[count];
    auto* table=reinterpret_cast<unsigned char*>(meta+words);
    for(int j=0;j<wave*wave;++j) table[j]=0;
    int cost[wave]{},cache=-1;
    for(int j=len;j<n;++j) {
        const int p=meta[j];
        auto* dst=table+wave*j;
        int last=p;
        if(p>=len) {
            const auto* src=table+wave*p;
            last=src[wave-1];
            for(int d=0;d<meta[depths+p]-last;++d) dst[d]=src[d];
        }
        dst[meta[depths+j]-last-1]=static_cast<unsigned char>(j);
        dst[wave-1]=static_cast<unsigned char>(last);
        if(p!=j-1) {
            ++stats.rewinds;
            cost[p]+=meta[depths+p]+1;
            if(snapshot && (cache<0 || cost[cache]<cost[p])) cache=p;
        }
    }
    if(cache>=0) {
        stats.saves=1;
        for(int j=len;j<n;++j) if(meta[j]==cache && j!=cache+1) ++stats.restores;
        stats.rewinds-=stats.restores;
    }
    meta[general]=3|((cache+1)<<8);
    return stats;
}

#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIPCC__)
#define HARO_PATH_HD __host__ __device__
#else
#define HARO_PATH_HD
#endif
// Keep the entering residual fixed across layer-local proposal iterations.
HARO_PATH_HD inline float wave_delta(float x,float z,float next,bool repeat) {
    return (repeat ? x+(next-z) : next)-z;
}
HARO_PATH_HD inline bool wave_grew(float norm,float previous) { return norm>previous; }
HARO_PATH_HD inline uint64_t ancestors(const int32_t* meta,int t) {
    return uint32_t(meta[masks+2*t]) | (uint64_t(uint32_t(meta[masks+2*t+1]))<<32);
}
HARO_PATH_HD inline bool visible(const int32_t* meta,int t,int j) {
    return j>=0 && j<=t && (ancestors(meta,t)&(uint64_t{1}<<j))!=0;
}
// The kth set bit of the inclusive path names physical row k in logical order.
HARO_PATH_HD inline int physical(const int32_t* meta,int t,int k) {
    if (k<0 || k>meta[depths+t]) return -1;
    while (meta[depths+t]>k) t=meta[t];
    return t;
}
inline int grandparent(const int32_t* meta,int t) {
    return meta[t]<0 ? -1 : meta[meta[t]];
}
// The sink has no surprise channel. A promoted sink row starts with zero in
// the ring, and a move into the sink must never index the ring negatively.
HARO_PATH_HD inline void carry_surprise(float* tags,int64_t src,int64_t dst,int sink,int cap) {
    if (tags && dst>=sink && cap>0)
        tags[(dst-sink)%cap]=src<sink ? 0.f : tags[(src-sink)%cap];
}
inline void ple_pair(const int32_t* meta,int t,const int32_t* tokens,
                     const int32_t* prefix,int32_t* prev) {
    const int p=meta[t];
    if (p<0) { prev[0]=prefix[0]; prev[1]=prefix[1]; return; }
    const int gp=grandparent(meta,t);
    prev[0]=gp<0 ? prefix[1] : tokens[gp];
    prev[1]=tokens[p];
}
inline bool winner(const int32_t* meta,int n,int kept,int leaf,int* rows,int& length) {
    if (!meta || !rows || n<2 || n>wave || meta[count]!=n ||
        kept<1 || kept>meta[spine] || leaf<meta[spine] || leaf>=n) return false;
    length=meta[depths+leaf]+1;
    if (length<=kept || length>n) return false;
    for (int j=length-1;j>=0;--j) {
        if (leaf<j || leaf>=n || (j<kept ? leaf!=j : leaf<meta[spine])) return false;
        rows[j]=leaf;
        leaf=meta[leaf];
    }
    return leaf==-1;
}

// Count only work in the graph variant actually submitted for a window.
struct GraphWork {
    int width=0;
    bool fused=false, resident=false;
    int gu8=0, gu16=0, maps=0;
    int tc16=0, dp16=0, compact5=0, compact1=0;
    int tile() const { return gu16 ? 16 : gu8 ? 8 : 0; }
};
// Host-side selection is recorded at graph construction. The request adds
// this immutable plan once per successful replay, including hot captures.
inline thread_local GraphWork* recording=nullptr;
struct WorkScope {
    GraphWork* previous;
    explicit WorkScope(GraphWork* current) : previous(recording) { recording=current; }
    ~WorkScope() { recording=previous; }
    WorkScope(const WorkScope&)=delete;
    WorkScope& operator=(const WorkScope&)=delete;
};
struct ProjectionCounts {
    int64_t gu8=0,gu16=0,maps=0;
    int64_t tc16=0,dp16=0,compact5=0,compact1=0;
    void add(const GraphWork& w) {
        gu8+=w.gu8; gu16+=w.gu16; maps+=w.maps;
        tc16+=w.tc16; dp16+=w.dp16; compact5+=w.compact5; compact1+=w.compact1;
    }
};

// Query and scratch arrays start at the local tile. Parents and physical
// KV cells always refer to the entire tree, including the second tile.
HARO_PATH_HD inline int side_at(const int32_t* meta,int t,int j) {
    return reinterpret_cast<const unsigned char*>(meta+words)[wave*t+j];
}
struct SplatTile {
    const int32_t* meta;
    int first;
    HARO_PATH_HD constexpr SplatTile(const int32_t* p, int r0=0) : meta(p), first(r0) {}
    struct Span {
        bool branch;
        int end, self;
        const int32_t* map;
        int node, extra;
        HARO_PATH_HD constexpr int at(int j) const {
            if (extra<=1) return self;
            if (map[general]&2) return self-node+side_at(map,node,j);
            int t=node;
            for(int k=extra-1;k>j;--k) t=map[t];
            return self-node+t;
        }
    };
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIPCC__)
    __host__ __device__
#endif
    constexpr Span span(int local, int physical_pos) const {
        const int t=first+local;
        if (!meta || t<meta[spine]) return {false,physical_pos,physical_pos,meta,t,0};
        int p=meta[t], extra=1;
        if(p>=meta[spine] && (meta[general]&2)) {
            p=side_at(meta,t,wave-1);
            extra=meta[depths+t]-p;
        } else while (p>=meta[spine]) { p=meta[p]; ++extra; }
        return {true,meta[position]+p,meta[position]+t,meta,t,extra};
    }
};

#undef HARO_PATH_HD

// With IDs supplied, admit arbitrary topological input. Pack Euler entry and
// exclusive exit in the low and high bytes independently of execution order.
inline bool schedule(int32_t* meta,int n,int len,int32_t pos,const int32_t* ids=nullptr) {
    if (!meta || n<1 || n>(ids ? wave : kMaxTreeNodes) || len<1 || len>n ||
        pos<0 || pos>INT32_MAX-n) return false;
    for (int j=n;j<words;++j) meta[j]=0;
    meta[spine]=len; meta[position]=pos; meta[count]=n;
    for (int t=0;t<n;++t) {
        const int p=meta[t];
        if (t<len ? p!=t-1 : p<0 || p>=(ids ? t : len-1)) return false;
        if (ids) {
            if (ids[t]<0) return false;
            for (int j=1;j<t;++j) if (meta[j]==p && ids[j]==ids[t]) return false;
        }
        if (p>=len-1 && t>=len) meta[general]=1;
        meta[depths+t]=t ? meta[depths+p]+1 : 0;
        const uint64_t a=(t ? ancestors(meta,p) : 0) | (uint64_t{1}<<t);
        meta[masks+2*t]=int32_t(a);
        meta[masks+2*t+1]=int32_t(a>>32);
    }
    int j=0;
    auto visit=[&](auto&& dfs,int t)->void {
        const int tin=j;
        meta[order+j/4]|=t<<(8*(j%4)); ++j;
        // Legacy rank-log visits direct leaves before mutating the spine.
        for(int h=len;h<n;++h) if(meta[h]==t) dfs(dfs,h);
        if(t+1<len) dfs(dfs,t+1);
        meta[euler+t]=tin|(j<<8);
    };
    visit(visit,0);
    return j==n;
}
} // namespace haro::tree

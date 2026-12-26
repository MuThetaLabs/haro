// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/batch_rows.hpp"
#include <cstdlib>
#include <cstring>

namespace haro::ri549 {
constexpr int limit=48;
inline bool enabled() {
    static const bool on=[] {
        const char* p=std::getenv("HARO_RI549_DF2_BATCH_MIH5");
        return p && !std::strcmp(p,"1");
    }();
    return on;
}
inline bool grouped() {
    static const bool on=[] {
        const char* p=std::getenv("HARO_RI549_GROUP_COMMIT");
        return !p || !std::strcmp(p,"1");
    }();
    return on;
}
// An absent batch tile opts into TC8 only inside the DFlash2 verifier.
// An explicit zero, misspelling or missing arithmetic permission fails closed.
constexpr int tile(bool approx,bool scale,int requested,bool present) {
    return !approx || !scale ? 0 : !present ? 8 :
           (requested==8 || requested==16) ? requested : 0;
}
constexpr const char* reason(bool resident,bool sync,bool dense,bool device,bool stable) {
    return !resident ? "residency" : !sync ? "sync" : !dense ? "route" :
           !device ? "device" : !stable ? "scratch" : "shape";
}
inline int end(const int* rows,int n,int first) {
    int t=first+1;
    while(t<n && rows[t]==rows[first]) ++t;
    return t;
}
// rows[t] indexes a session. The physical row t, never the slot ID,
// indexes tokens, taps and the routed products at destinations 8*t+[0,8).
struct Window {
    int size=0, groups=0, longest=0;
    int32_t ids[limit]{};
    const char* bind(const int* rows,int n,const int32_t* tokens,const int64_t* pos,
                     int slots,int pitch,int64_t vocab) {
        size=groups=longest=0;
        if(!rows || !tokens || !pos || n<1 || n>limit || n>pitch) return "invalid physical window";
        for(int t=0;t<n;++t) {
            if(pos[t]<0 || pos[t]>=INT32_MAX) return "position outside device range";
            if(tokens[t]<0 || tokens[t]>=vocab) return "token outside vocabulary";
        }
        if(const char* why=core::batch_rows_error(rows,n,pos,slots,pitch,0,false,0)) return why;
        for(int t=0;t<n;) {
            const int first=t;
            t=end(rows,n,first);
            ++groups;
            if(t-first>longest) longest=t-first;
        }
        std::memcpy(ids,tokens,n*sizeof(*tokens));
        size=n;
        return nullptr;
    }
    // Called after the verified ticket has matched slot, position and epoch.
    // Validate the entire vector before touching any mapped keep word.
    bool accepts(const int* rows,int n,const int32_t* tokens,const int* keep,int slots) const {
        if(!keep || !rows || !tokens || n!=size || n<1 || n>limit ||
           std::memcmp(ids,tokens,n*sizeof(*tokens))) return false;
        for(int t=0;t<n;) {
            const int first=t,b=rows[t];
            t=end(rows,n,first);
            if(b<0 || b>=slots || keep[b]<1 || keep[b]>t-first) return false;
        }
        return true;
    }
};
// A fused drafter may borrow only a complete, accepted prefix of its own
// physical slot run. The copy into the draft scratch finishes before reuse.
inline const float* tap_span(const float* base,int stride,const int* rows,int size,
                             int slot,int first,int count,int kept) {
    if (!base || !rows || stride<=0 || size<1 || size>limit || first<0 || first>=size ||
        count<1 || count!=kept || count>size-first || rows[first]!=slot ||
        (first && rows[first-1]==slot) || rows[first+count-1]!=slot) return nullptr;
    return base+size_t(first)*stride;
}
// The indexer reads -1 for every rejected position. PLE selects the final
// accepted input, while SealKV sees accepted 64-token boundaries only.
inline bool prefix(int32_t* dst,int pitch,const int64_t* pos,int count) {
    dst[0]=count;
    dst[1]=count-1;
    bool seal=false;
    for(int j=0;j<pitch;++j) {
        const int32_t p=j<count ? int32_t(pos[j]) : -1;
        dst[2+j]=p;
        seal |= p>=0 && (p&63)==63;
    }
    return seal;
}
} // namespace haro::ri549

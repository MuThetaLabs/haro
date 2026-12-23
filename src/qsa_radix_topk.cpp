#include "haro/kernels/qsa_radix_topk.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <limits>

namespace haro::phase102::qsa {
namespace {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
float as_float(U32 w) {float x;std::memcpy(&x,&w,4);return x;}
U32 as_word(float f) {U32 x;std::memcpy(&x,&f,4);return x;}
void valid(const Words& w,U32 n) {
    require(n && n<=max_cells && w.size()==n/4+1,"score extent");
    for(auto v:w) require(key(v)!=0,"nonfinite score or sentinel");
}
void dimensions(const Shape& s,const Words& lengths) {
    require(s.cells && s.cells<=max_cells && s.arena.rows==s.cells/4+2 &&
            s.queries && s.queries<=s.verifier && s.verifier<=32 &&
            lengths.size()==s.queries,"launch geometry");
    for(U32 n:lengths) {
        require(n && n<=s.cells && s.cap>=width(n),"length or output capacity");
        mem::check_arena(s.arena,n);
    }
}
}
Words select_cpu(const Words& scores,U32 n) {
    valid(scores,n);
    const U32 k=width(n),count=(n+3)/4;
    Words result(k);
    if(k==n) {
        std::iota(result.begin(),result.end(),0u);
        return result;
    }
    U32 threshold=0,mask=0,budget=k;
    for(int bit=24;bit>=0;bit-=8) {
        std::array<U32,256> bins{};
        for(U32 i=0;i<count;++i) {
            U32 code=key(scores[i]);
            if((code&mask)==threshold) bins[(code>>bit)&255u]+=weight(n,i);
        }
        int bucket=255;
        while(bucket>=0 && budget>bins[bucket]) budget-=bins[bucket--];
        require(bucket>=0 && budget,"histogram");
        threshold|=U32(bucket)<<bit;
        mask|=255u<<bit;
    }
    // Count each CUDA lane's chronological interval, then apply its
    // exclusive offsets. Only the earliest equal keys consume tie credit.
    std::array<U32,lanes> higher{},equal{},allowed{},start{};
    for(U32 t=0;t<lanes;++t) for(U32 i=cut(count,t);i<cut(count,t+1);++i) {
        auto v=key(scores[i]);
        if(v>threshold) higher[t]+=weight(n,i);
        if(v==threshold) equal[t]+=weight(n,i);
    }
    U32 nout=0;
    for(U32 t=0;t<lanes;++t) {
        start[t]=nout;
        allowed[t]=std::min(budget,equal[t]);
        budget-=allowed[t];nout+=higher[t]+allowed[t];
    }
    require(nout==k && !budget,"radix quota");
    for(U32 t=0;t<lanes;++t) {
        U32 p=start[t];
        for(U32 i=cut(count,t);i<cut(count,t+1);++i) {
            const auto code=key(scores[i]);
            U32 take=code<threshold?0:weight(n,i);
            if(code==threshold) {take=std::min(take,allowed[t]);allowed[t]-=take;}
            require(p+take<=k,"scatter overflow");
            for(U32 j=0;j<take;++j) result[p++]=4*i+j;
        }
        require(p==(t+1==lanes?k:start[t+1]),"scatter underfill");
    }
    return result;
}
Words numeric_reference(const Words& words,U32 n) {
    valid(words,n);
    Words blocks((n+3)/4);
    std::iota(blocks.begin(),blocks.end(),0u);
    auto earlier=[&](U32 x,U32 y) {
        const float a=as_float(words[x]),b=as_float(words[y]);
        return a==b?x<y:a>b;
    };
    const auto keep=std::min<std::size_t>(blocks.size(),1+(quota+3)/4);
    std::partial_sort(blocks.begin(),blocks.begin()+keep,blocks.end(),earlier);
    Words out;
    for(auto i:blocks) {
        for(U32 j=4*i;j<std::min(4*i+4,n) && out.size()<width(n);++j) out.push_back(j);
        if(out.size()==width(n)) break;
    }
    std::sort(out.begin(),out.end());
    return out;
}
Words splat_page_control(const Words& w,const Words& pages,U32 limit) {
    require(w.size()==pages.size() && !w.empty() && w.size()<=max_cells && limit,"invalid page panel");
    Words order(w.size()),out;
    for(auto x:w) require(key(x),"nonfinite page");
    std::iota(order.begin(),order.end(),0u);
    std::stable_sort(order.begin(),order.end(),[&](U32 a,U32 b){return key(w[a])>key(w[b]);});
    for(auto j:order) {
        if(std::find(out.begin(),out.end(),pages[j])==out.end()) out.push_back(pages[j]);
        if(out.size()==limit) break;
    }
    std::sort(out.begin(),out.end());
    return out;
}
void check_ids(const Words& chosen,const Words& expected,U32 n) {
    require(n && n<=max_cells && chosen.size()==width(n) && chosen==expected,"selection mismatch");
    for(std::size_t i=0;i<chosen.size();++i)
        require(chosen[i]<n && (!i || chosen[i-1]<chosen[i]),"invalid ID order");
}
Words score_cpu(const std::vector<float>& pool,const std::vector<float>& dead,
                const std::vector<float>& query,const Words& map,U32 n) {
    require(n && n<=max_cells && dead.size()==128 && query.size()==512 && pool.size()%128==0 &&
            map.size()>=n/4,"key or query layout");
    Words scores(n/4+1);
    for(U32 i=0;i<=n/4;++i) {
        const float* k=dead.data();
        if(i<n/4) {
            require(map[i]<pool.size()/128,"key address");
            k=pool.data()+128ull*map[i];
        }
        float total=0;
        for(U32 head=0;head<4;++head) {
            float lanes32[32]{};
            for(U32 l=0;l<32;++l) {
                const U32 off=4*l;
                const auto* q=query.data()+128*head;
                float d=k[off]*q[off];
                for(U32 j=1;j<4;++j) d=std::fma(k[off+j],q[off+j],d);
                lanes32[l]=d;
            }
            for(U32 step=16;step;step/=2)
                for(U32 l=0;l<step;++l) lanes32[l]+=lanes32[l^step];
            require(std::isfinite(lanes32[0]),"invalid head dot");
            if(lanes32[0]>0.f) total+=lanes32[0];
        }
        if(i==n/4 && (n&3)) total+=1.e9f;
        require(std::isfinite(total),"score overflow");
        scores[i]=as_word(total);
    }
    return scores;
}
void preflight(const Shape& s,const Buffers& v,const Words& lengths) {
    dimensions(s,lengths);
    auto a=s.arena;
    std::array<mem::Span,7> required{};
    std::size_t used=0;
    auto bind=[&](const void* p,U64 have,U64 requested) {
        const U64 addr=reinterpret_cast<std::uintptr_t>(p),size=mul(requested,4);
        require(p && !(addr%16) && have>=requested,"allocation size or alignment");
        (void)add(addr,size);
        for(std::size_t i=0;i<used;++i)
            require(!intersects(addr,size,required[i].address,required[i].bytes),"overlapping bindings");
        required[used++]={addr,size};
    };
    bind(v.pool.data,v.pool.words,mul(a.physical_rows,128));
    bind(v.dead.data,v.dead.words,mul(s.queries,128));
    bind(v.query.data,v.query.words,mul(s.queries,512));
    bind(v.map.data,v.map.words,a.rows);
    bind(v.scores.data,v.scores.words,mul(s.queries,a.rows));
    bind(v.output.data,v.output.words,mul(s.queries,s.cap));
    bind(v.control,64,64);
}
void check_status(const Shape& s,const Words& expected,const Control& observed) {
    dimensions(s,expected);
    for(U32 i=0;i<s.queries;++i)
        require(observed.lengths[i]==expected[i] && !observed.status[i],"uncommittable QSA batch");
}
} // namespace haro::phase102::qsa

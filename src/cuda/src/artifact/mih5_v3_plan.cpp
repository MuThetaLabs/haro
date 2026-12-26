// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5_v3_fit.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace haro::mih5::v3 {
using fit::check;
namespace {
// Each signed sum is bounded by 10240 * 2^55. No 64-bit sum or float
// comparison is used for DP, objective verification or price selection.
#if defined(__SIZEOF_INT128__)
using Wide=__int128;
std::string decimal(Wide x) {
    std::string out;
    do { out.push_back(char('0'+int(x%10))); x/=10; } while(x);
    return {out.rbegin(),out.rend()};
}
#else
struct Wide {
    uint64_t lo;
    int64_t hi;
    Wide(int64_t x=0):lo(uint64_t(x)),hi(x<0?-1:0) {}
    friend Wide operator+(Wide a,Wide b) {
        a.lo+=b.lo; a.hi+=b.hi+int(a.lo<b.lo); return a;
    }
    friend Wide operator-(Wide a,Wide b) {
        a.hi-=b.hi+int(a.lo<b.lo); a.lo-=b.lo; return a;
    }
    friend bool operator<(Wide a,Wide b) {
        return a.hi!=b.hi?a.hi<b.hi:a.lo<b.lo;
    }
    friend bool operator==(Wide a,Wide b) { return a.hi==b.hi && a.lo==b.lo; }
};
std::string decimal(Wide x) {
    check(x.hi>=0,"negative objective");
    uint32_t a[]={uint32_t(uint64_t(x.hi)>>32),uint32_t(x.hi),uint32_t(x.lo>>32),uint32_t(x.lo)};
    std::string s;
    do {
        uint64_t carry=0;
        for(auto& v:a) { carry=(carry<<32)+v; v=uint32_t(carry/10); carry%=10; }
        s.push_back(char('0'+carry));
    } while(a[0]|a[1]|a[2]|a[3]);
    return {s.rbegin(),s.rend()};
}
#endif
Wide total(const std::vector<Item>& items,const Solution& sol) {
    Wide sum=0;
    for(size_t i=0;i<items.size();++i) sum=sum+items[i].cost[sol.width[i]-2];
    return sum;
}
uint64_t traffic(const std::vector<Row>& rows,const Solution& p) {
    uint64_t bytes=0;
    for(size_t i=0;i<rows.size();++i) bytes+=uint64_t(rows[i].hits)*expert_bytes(p.width[i]);
    return bytes;
}
Solution fixed(const std::vector<Row>& rows,const Profile& profile) {
    Solution result;
    result.price=-1;
    for(unsigned l=0;l<layers;++l) {
        fit::Costs c;
        fit::Locks locks;
        std::vector<unsigned> ids;
        for(unsigned e=0;e<experts;++e) {
            const auto& row=rows[l*experts+e];
            c[e]=row.original;
            locks[e]=row.reasons!=0;
            if(!locks[e]) ids.push_back(e);
        }
        fit::IDs tier;
        if(profile.units!=profiles[2].units) tier=fit::assign_layer_v2(c,locks,profile.lock);
        else {
            const unsigned low=128+(l>=31);
            check(ids.size()>=low,"infeasible fixed Lite allocation");
            std::sort(ids.begin(),ids.end(),[&](unsigned e,unsigned f) {
                auto a=c[e][0]-c[e][1],b=c[f][0]-c[f][1];
                return a!=b?a>b:e<f;
            });
            tier.fill(1);
            for(size_t i=ids.size()-low;i<ids.size();++i) tier[ids[i]]=0;
        }
        for(auto t:tier) { result.width.push_back(t+2); result.units+=t+2; }
    }
    check(result.units==profile.units,"fixed comparator length");
    result.fixed_traffic=result.traffic=traffic(rows,result);
    return result;
}
} // namespace

int64_t weight_q12(int64_t cost,unsigned q) {
    check(cost>=0 && cost<(int64_t(1)<<52) && q>=2048 && q<=8192,"invalid Q12 input");
    const int64_t tail=(cost%4096)*q,base=(cost/4096)*q+tail/4096;
    return base+int(tail%4096>2048 || (tail%4096==2048 && (base&1)));
}

Solution solve(const std::vector<Item>& rows,unsigned budget) {
    check(!rows.empty() && rows.size()<=count,"invalid allocation extent");
    struct Step { int64_t gain; unsigned row,b; };
    std::vector<Step> steps;
    std::vector<unsigned> hard;
    Solution result;
    Wide initial=0;
    for(unsigned i=0;i<rows.size();++i) {
        const auto& r=rows[i];
        check(r.lo>=2 && r.lo<=r.hi && r.hi<=5,"empty bit interval");
        for(auto v:r.cost) check(v>=0 && v<(int64_t(1)<<55),"invalid priced cost");
        result.width.push_back(r.lo);
        result.units+=r.lo;
        initial=initial+r.cost[r.lo-2];
        bool concave=true;
        auto gain=[&](unsigned j){return r.cost[j-2]-r.cost[j-1];};
        for(unsigned j=r.lo+1;j<r.hi;++j) if(gain(j)>gain(j-1)) concave=false;
        if(!concave) hard.push_back(i);
        else for(unsigned j=r.lo;j<r.hi && gain(j)>0;++j) steps.push_back({gain(j),i,j+1});
    }
    check(result.units<=budget,"infeasible byte budget");
    const unsigned room=std::min(budget-result.units,unsigned(rows.size()*3));
    std::sort(steps.begin(),steps.end(),[](const Step& a,const Step& b) {
        if(a.gain!=b.gain) return a.gain>b.gain;
        return a.row!=b.row?a.row<b.row:a.b<b.b;
    });
    std::vector<Wide> prefix(steps.size()+1);
    for(size_t i=0;i<steps.size();++i) prefix[i+1]=prefix[i]+steps[i].gain;

    // Each row supplies a contiguous interval. Reachable DP states are
    // exactly 0..extent. Keep only two score rows and one byte per choice.
    std::vector<Wide> prev(1),next;
    std::vector<std::vector<uint8_t>> take;
    for(auto id:hard) {
        const auto& r=rows[id];
        const unsigned width=r.hi-r.lo,last=unsigned(prev.size()-1);
        const unsigned extent=std::min(room,last+width);
        next.resize(extent+1);
        auto& choice=take.emplace_back(extent+1);
        for(unsigned k=0;k<=extent;++k) {
            const unsigned first=k>last?k-last:0;
            for(unsigned j=first;j<=std::min(k,width);++j) {
                const Wide score=prev[k-j]+(r.cost[r.lo-2]-r.cost[r.lo+j-2]);
                if(j==first || next[k]<score) { next[k]=score; choice[k]=uint8_t(j); }
            }
        }
        prev.swap(next);
    }
    Wide best=0;
    unsigned units=0,selected=0;
    for(unsigned k=0;k<prev.size();++k) {
        const unsigned n=std::min(room-k,unsigned(steps.size()));
        const Wide score=prev[k]+prefix[n];
        if(best<score || (best==score && k+n<units)) {best=score; units=k+n; selected=k;}
    }
    for(unsigned i=0;i<units-selected;++i) {
        const auto& s=steps[i];
        check(++result.width[s.row]==s.b,"non-prefix allocation");
    }
    for(size_t i=hard.size();i--;) {
        auto j=take[i][selected]; result.width[hard[i]]+=j; selected-=j;
    }
    result.units+=units;
    const Wide objective=total(rows,result);
    check(!selected && result.units<=budget &&
          std::accumulate(result.width.begin(),result.width.end(),0u)==result.units &&
          objective==initial-best,"allocation reconstruction");
    for(size_t i=0;i<rows.size();++i)
        check(result.width[i]>=rows[i].lo && result.width[i]<=rows[i].hi,"allocation bound");
    result.ticks=decimal(objective);
    return result;
}

Solution allocate(const std::vector<Row>& rows,const Profile& profile,const Config& config) {
    check(rows.size()==count && config.minimum>=2 && config.minimum<=5 &&
          config.traffic_pct<=1000,"invalid allocation input");
    std::array<double,layers> energy{};
    for(unsigned i=0;i<count;++i) {
        const auto& r=rows[i];
        check(r.hits<=fit::N && r.pilot_hits<=r.hits && std::isfinite(r.energy) &&
              r.energy>=0 && (r.reasons || r.pilot_hits),"invalid exposure");
        for(unsigned j=0;j<4;++j)
            check(r.accepted[j]>=0 && r.accepted[j]<=r.original[j] && r.original[j]<(int64_t(1)<<52),
                  "invalid candidate cost");
        energy[i/experts]+=r.energy;
    }
    const double mean=std::accumulate(energy.begin(),energy.end(),0.)/layers;
    check(!config.energy || (mean>0 && std::isfinite(mean)),"invalid layer energy");
    std::vector<Item> items(count);
    for(unsigned i=0;i<count;++i) {
        const unsigned l=i/experts;
        auto& it=items[i];
        it.lo=uint8_t(config.minimum);
        if(config.edge && (l<2 || l>=layers-2)) it.lo=std::max(it.lo,uint8_t(profile.lock));
        if(rows[i].reasons) {
            it.hi=uint8_t(profile.lock);
            it.lo=std::max(it.lo,it.hi);
        }
        check(it.lo<=it.hi,"conflicting exposure and layer floors");
        const double x=config.energy?4096*std::clamp(energy[l]/mean,.5,2.):4096.;
        const unsigned q=unsigned(x)+unsigned(x-unsigned(x)>.5 || (x-unsigned(x)==.5 && (unsigned(x)&1)));
        for(unsigned b=0;b<4;++b) it.cost[b]=weight_q12(rows[i].accepted[b],q);
    }

    Solution best;
    Wide best_cost=0;
    uint64_t reference=0;
    auto consider=[&](Solution p) {
        for(unsigned i=0;i<count;++i)
            if(p.width[i]<items[i].lo || p.width[i]>items[i].hi) return;
        p.traffic=traffic(rows,p);
        if(config.traffic_pct && 100*p.traffic>config.traffic_pct*reference) return;
        const Wide loss=total(items,p);
        if(best.width.empty() || loss<best_cost || (loss==best_cost && p.units<best.units)) {
            p.ticks=decimal(loss);
            p.fixed_traffic=reference;
            best=std::move(p); best_cost=loss;
        }
    };
    if(!config.global || config.traffic_pct) {
        auto p=fixed(rows,profile);
        reference=p.traffic;
        consider(std::move(p));
    }
    if(config.global) {
        auto priced=items;
        for(int price:{0,5000,10000,20000,40000,80000,160000,320000}) {
            for(unsigned i=0;i<count;++i) for(int j=0;j<4;++j)
                priced[i].cost[j]=items[i].cost[j]+int64_t(price)*rows[i].hits*j;
            auto p=solve(priced,profile.units);
            p.price=price;
            consider(std::move(p));
            if(!config.traffic_pct) break;
        }
    }
    check(!best.width.empty(),"no feasible traffic plan");
    return best;
}

Layout layout(const Solution& p,const Profile& profile) {
    check(p.width.size()==count && p.units<=profile.units,"invalid profile plan");
    Layout out;
    out.offsets[0]=payload_offset;
    for(unsigned l=0;l<layers;++l) {
        uint64_t n=first_expert(8);
        for(unsigned e=0;e<experts;++e) {
            const unsigned b=p.width[l*experts+e];
            check(b>=2 && b<=5,"invalid width");
            out.tiers[l][e]=uint8_t(b-2);
            n+=expert_bytes(b);
        }
        check(!(n%128) && n<=UINT32_MAX && n<=profile.bytes && out.offsets[l]<=profile.bytes-n,
              "layer or file extent overflow");
        out.offsets[l+1]=out.offsets[l]+n;
    }
    check(out.offsets.back()==file_bytes(8,p.units),"plan width mismatch");
    return out;
}

void rollback(fit::Candidates& p,const fit::Candidates& base,const fit::Measured& seed,
              const fit::Measured& measured,Row* rows) {
    check(seed.lock==measured.lock,"exposure changed during refinement");
    for(unsigned j=0;j<4;++j) {
        auto& slab=p[j];
        const auto& old=base[j];
        const auto bytes=expert_bytes(j+2);
        check(slab.size()==first_expert(8)+size_t(bytes)*experts && old.size()==slab.size() &&
              !std::memcmp(old.data(),slab.data(),first_expert(8)),"candidate prefix changed");
        for(unsigned e=0;e<experts;++e) {
            const auto cost=measured.costs[e][j];
            check(cost>=0 && cost<(int64_t(1)<<52),"invalid rounded cost");
            if(seed.lock[e] || cost>=seed.costs[e][j]) {
                const size_t pos=first_expert(8)+size_t(e)*bytes;
                std::memcpy(slab.data()+pos,old.data()+pos,bytes);
                rows[e].reverted|=uint8_t(1u<<j);
                rows[e].accepted[j]=seed.costs[e][j];
            } else rows[e].accepted[j]=cost;
        }
    }
}
} // namespace haro::mih5::v3

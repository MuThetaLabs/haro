// SPDX-License-Identifier: Apache-2.0
#include "haro/draft/expert_prefetch111.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <stdexcept>

namespace haro::draft::p111 {
namespace {
constexpr U M=1ULL<<20,G=1024*M;
void check(bool ok,const char* reason){if(!ok) throw std::invalid_argument(reason);}
U trunk(U l){return 4ULL*248320*3072+6144+6144*l*12930;}
U attention(U n){return 433*n+396864;}
U ns(U bytes,U rate){return haro111::divup(bytes*1000000000,rate);}
bool fits(U needed,U extra,U limit){return needed<=limit && extra<=limit-needed;}
bool finite(I word){return (word&0x7f800000u)!=0x7f800000u;}
Window price_time(Shape s,std::vector<Layer> rows,U fee){
    check(fee<=1000000000000ULL && rows.size()==s.layers,"fee or row count");
    U link=s.sm==86?23250000000ULL:12400000000ULL;
    U device=s.sm==86?936000000000ULL:576000000000ULL;
    U scan=trunk(s.layers)-248320ULL*3072*2+6144;
    Window out;
    out.fee=fee;
    U now=0,line=0,plain=ns(draft_bytes,device),service=0;
    haro111::Clock reference;
    for(I i=0;i<s.layers;++i){
        auto& r=rows[i];
        r.layer=i; r.bank=i%(s.lead+1); r.q=ns(record_bytes,link); r.arrival=now;
        check(r.h<=r.m && (i>=s.lead || !(r.h+r.w)),"invalid prediction");
        U payload=scan*(i+1)/s.layers-scan*i/s.layers+attention(s.context)+r.unique*record_bytes;
        r.plain_compute=ns(payload,device);
        r.compute=ns(payload,device-link);
        U t=std::max(now,r.ready),repair=(r.m-r.h)*r.q,predict=0;
        if(repair){
            r.repair_start=std::max(t,line);
            r.repair_end=t=line=r.repair_start+repair;
        }
        out.stall+=t-now;
        I j=i+s.lead;
        if(j<s.layers){
            auto& next=rows[j];
            predict=(next.h+next.w)*r.q;
            if(predict){
                r.issue=std::max(t,line);
                check(j<=s.lead || r.issue>=rows[i-1].retired,"busy bank");
                next.ready=r.finish=line=r.issue+predict;
            }
        }
        r.start=t;
        r.retired=now=t+r.compute;
        check(reference.step(s.lead,repair,r.compute,predict) && reference.now==now &&
              reference.link==line,"reference clock mismatch");
        r.bytes=(r.m+r.w)*record_bytes;
        out.bytes+=r.bytes; out.useful+=r.h*r.q; out.waste+=r.w*r.q;
        out.contention+=r.compute-r.plain_compute;
        service+=(r.m+r.w)*r.q;
        plain+=r.plain_compute+r.m*r.q;
    }
    check(now>=line && service>=out.stall,"undrained model");
    out.hidden=service-out.stall;
    out.planned_ns=now+fee+ns(draft_bytes,device);
    out.demand_ns=plain;
    check(out.planned_ns+out.hidden==plain+out.waste+out.contention+fee,"time ledger");
    out.layers=std::move(rows);
    return out;
}
void completed(IO& io,I bank,const std::vector<Copy>& expected){
    if(expected.empty())return;
    auto done=io.wait(bank);
    check(done.size()==expected.size(),"incomplete transfer");
    std::bitset<64> seen;
    for(auto& got:done){
        check(got.bank==bank && got.slot<64 && got.bytes==record_bytes &&
              !seen[got.slot],"stale, duplicate or short transfer");
        seen.set(got.slot);
        auto pos=std::find_if(expected.begin(),expected.end(),
            [&](const Copy& c){return c.slot==got.slot && c.key==got.key;});
        check(pos!=expected.end(),"stale key");
    }
}
}
Ledger price(Shape s){
    check((s.sm==86||s.sm==89) && (s.layers==49||s.layers==50) &&
          s.rate4<=s.layers && s.k>=1 && s.k<=8 && s.lead>=1 && s.lead<=2 &&
          (s.context==65536||s.context==131072||s.context==262144) &&
          s.slots<=512,"geometry");
    U l=s.layers,m=s.rate4,slot=(l-m)*958464+m*record_bytes;
    U header=64*l+((m>0&&m<l)?1280:512);
    U fixed=trunk(l)+893142496+l*attention(s.context)+2*G+256*M+header;
    U pin=std::max(256*M,(s.lead+1)*8*(s.k+1)*record_bytes);
    U directory=l*512*32;
    U added=haro111::divup(draft_bytes,4096)*4096+10485760+directory+pin-256*M;
    U cap=s.sm==86?116*G/5:29*G/2;
    return {slot,fixed,added,512*slot+header+10*G+pin+directory,pin,fixed+added+s.slots*slot,
            cap,std::min<U>(512,haro111::sat(cap,fixed+added)/slot)};
}
Ledger admit(Shape s,Budget b){
    auto l=price(s);
    check(s.k<=7 && s.layers==s.rate4 && b.streams==1 && !b.f16_downconv,"unsupported profile");
    check(s.slots>=8 && s.slots<=(s.sm==86?128u:(b.separate_highwater?34u:32u)),"hot slots");
    check(fits(l.device,b.actual_device_extra,std::min(l.cap,b.device)) &&
          fits(l.host,b.actual_host_extra,std::min(48*G,b.host)) && l.pinned<=b.pin,"memory limit");
    return l;
}
bool operator==(Key a,Key b) noexcept{
    return a.tag.session==b.tag.session && a.tag.epoch==b.tag.epoch &&
        a.tag.pack==b.tag.pack && a.layer==b.layer && a.expert==b.expert && a.rate==b.rate;
}
bool Window::wins()const{
    return demand_ns>planned_ns && hidden>waste+contention+fee;
}
bool wins_paired(U a,I ca,U b,I cb){
    check(a && b && a<=UINT64_MAX/9 && b<=UINT64_MAX/9 && ca && cb && ca<=9 && cb<=9,"paired work");
    return cb*a>ca*b;
}
I needed_for_120(U t){
    check(t && t<=UINT64_MAX/120,"interval");
    auto n=haro111::divup(120*t,1000000000);
    check(n<=UINT32_MAX,"commit overflow");return I(n);
}
Window shift_two(Shape s,I good,U fee){
    (void)price(s);
    I n=8+2*s.k;
    check(s.rate4==s.layers && s.slots>=8 && s.slots<=price(s).max_slots && good<=n,"shift");
    std::vector<Layer> rows(s.layers);
    for(I i=0;i<s.layers;++i){
        auto& r=rows[i];
        r.requests=(s.k+1)*8; r.unique=r.m=n;
        if(i>=s.lead){r.h=good;r.w=n-good;}
    }
    return price_time(s,std::move(rows),fee);
}

Window run(Shape s,Budget b,Identity id,Hot hot,Policy policy,IO& io,U fee){
    admit(s,b);
    check(id.session && id.epoch && id.pack && hot.size()==s.layers,"identity");
    check(policy==Policy::predict || policy==Policy::shadow || policy==Policy::demand,"policy");
    check(fee<=1000000000000ULL && (policy!=Policy::demand||fee==0),"predictor fee");
    std::vector<std::array<int,512>> fixed(s.layers);
    for(I i=0;i<s.layers;++i){
        auto& tab=fixed[i]; tab.fill(-1);
        check(hot[i].size()==s.slots,"hot count");
        for(I j=0;j<s.slots;++j){
            I e=hot[i][j]; check(e<512 && tab[e]<0,"invalid hot set");tab[e]=int(j);
        }
    }
    std::array<std::vector<Copy>,3> banks;
    std::vector<Layer> rows(s.layers);
    const I capacity=8*(s.k+1);
    struct Fence { IO& io; ~Fence(){io.drain();} } fence{io};
    auto valid=[&]{check(io.live(id),"cancelled or stale window");};
    for(I i=0;i<s.layers;++i){
        valid();
        I index=i%(s.lead+1);
        auto& staged=banks[index];
        completed(io,index,staged);
        valid();
        auto route=io.target(i);
        check(route.size()==capacity,"route count");
        std::bitset<512> selected,lane;
        Ids cold;
        auto& r=rows[i]; r.requests=capacity;
        for(I j=0;j<capacity;++j){
            if(j%8==0)lane.reset();
            auto e=route[j].expert;
            check(e<512 && finite(route[j].gate_word) && !lane[e],"bad target");
            lane.set(e);
            if(!selected[e]){
                ++r.unique;selected.set(e);
                if(fixed[i][e]<0)cold.push_back(e);else ++r.hot;
            }
        }
        r.m=I(cold.size());
        std::array<int,512> slot; slot.fill(-1);
        std::bitset<64> pinned;
        for(auto& c:staged){
            I e=c.key.expert;
            if(selected[e]){pinned.set(c.slot);slot[e]=int(c.slot);++r.h;}
            else ++r.w;
        }
        staged.clear();
        I cursor=0;
        for(I e:cold)if(slot[e]<0){
            while(cursor<capacity && pinned[cursor])++cursor;
            check(cursor<capacity,"bank overflow");
            slot[e]=int(cursor);
            staged.push_back({{id,i,e,4},index,cursor++,record_bytes});
        }
        valid();
        if(!staged.empty()){io.submit(staged); completed(io,index,staged);valid();}
        staged.clear();
        I j=i+s.lead;
        if(j<s.layers && policy!=Policy::demand){
            auto prediction=io.predict(i,j,capacity);
            check(prediction.size()<=capacity,"predictor capacity");
            auto& next=banks[j%(s.lead+1)];
            check(next.empty(),"bank reuse");
            std::bitset<512> unique;
            for(I e:prediction){
                check(e<512 && fixed[j][e]<0 && !unique[e],"invalid prediction");
                unique.set(e);
                if(policy==Policy::predict)
                    next.push_back({{id,j,e,4},j%(s.lead+1),I(next.size()),record_bytes});
            }
            rows[j].shadow=I(prediction.size());
            valid();if(!next.empty())io.submit(next);
        }
        std::vector<Resolved> resolved;
        resolved.reserve(capacity);
        for(auto x:route){
            int h=fixed[i][x.expert],pos=h<0?slot[x.expert]:h;
            check(pos>=0,"unresolved route");
            resolved.push_back({x,h>=0,I(pos)});
        }
        valid();io.compute(id,i,index,resolved);valid();
    }
    auto out=price_time(s,std::move(rows),fee);
    if(policy!=Policy::predict){
        // The blocking control does not pay bandwidth contention.
        U now=0;
        for(auto& r:out.layers){
            r.arrival=now;
            r.repair_start=r.m?now:0;
            r.repair_end=r.m?now+r.m*r.q:0;
            r.start=now+r.m*r.q;
            r.compute=r.plain_compute;
            r.retired=now=r.start+r.compute;
        }
        out.planned_ns=out.demand_ns+fee;
        out.contention=0;
    }
    return out;
}
} // namespace haro::draft::p111

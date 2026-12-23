// SPDX-License-Identifier: Apache-2.0
#include "haro/mih/progressive_paging.hpp"
#include <cstdio>
#include <stdexcept>
#include <memory>
#include <limits>
using namespace haro::progressive;
static unsigned errors=0;
void ok(bool v){if(!v)throw std::runtime_error("contract");}
template<class F>void reject(F f){
    try{f();}catch(const std::invalid_argument&){++errors;return;}
    throw std::runtime_error("missing rejection");
}
bool repaired(const Key& k,void* dst){
    static_cast<std::vector<Key>*>(dst)->push_back(k);return true;
}
int main(){
    for(bool wide:{false,true}){
        auto h=header(wide);U n=wide?20635979776ull:16609447936ull;
        auto l=open(h,n);
        ok(l.offsets==std::array<U,5>{4096,503320576,8556384256ull,12582916096ull,n});
        for(unsigned i=0;i<h.size();i++){
            h[i]^=1;reject([&]{open(h,n);});h[i]^=1;
        }
        reject([&]{open(h,n-1);});reject([&]{slices(wide,1,~U(0),4,n);});
        reject([&]{slices(wide,0,1,8,n-1);});
        auto ss=slices(wide,blocks-1,1,8,n);
        ok(ss[3].offset+ss[3].bytes==n);
        for(W x=0;x<16;++x)for(W y=0;y<4;++y)for(W z=0;z<(wide?16u:4u);++z){
            auto a=join(x,y,z,wide);
            ok(split(a[0],a[1],a[2],wide)==std::array<W,3>{x,y,z});
            reject([&]{split(a[0]^1,a[1],a[2],wide);});
        }
    }
    ok(ordinal(39,255,2,8191)==blocks-1);
    reject([]{ordinal(40,0,0,0);});
    Native x{Bytes(32),1},y{Bytes(48),1},z{Bytes(64),2};
    reject([&]{encode(x,y,z,false);});z.scale=1;
    auto p=encode(x,y,z,false);p.second.clear();
    ok(decode(p,6,false).scale==1);
    reject([&]{decode(p,8,false);});p.scale=0x7c00;
    reject([&]{decode(p,4,false);});
    ok(traffic10000(8,20,100,false)==3177185280000ull);
    ok(midpoint(~W(0),~W(0))==~W(0)&&latent(7,1,8,8000,1000).converged);
    reject([]{latent(0,1,8,0,1);});
    Context id{5,9,3,30};
    Observation o{id,{0.2,0.2495},0.8,true,true,false,false,false,false,false};
    ok(route(id,o).layers==28);o.image=true;ok(route(id,o).rate==8);
    o.image=false;o.confidence=std::numeric_limits<double>::quiet_NaN();
    reject([&]{route(id,o);});
    State base{id,1,false,{},Bytes(4),Bytes(4)};
    for(auto& a:base.layer)a.resize(8);
    State exact=base;++exact.context.prefix;exact.token=2;
    for(unsigned i=0;i<40;++i){
        State current=base,draft=exact;draft.layer[i][7]=2;
        Branch b(current,draft);reject([&]{b.publish(current);});
        ok(!b.verify(current,exact)&&current==base);
        b.publish(current);ok(current==exact);
        reject([&]{b.publish(current);});
    }
    Branch good(base,exact);ok(good.verify(base,exact));
    auto changed=base;++changed.rng[0];reject([&]{good.publish(changed);});
    good.discard();reject([&]{good.publish(base);});
    auto s=std::make_unique<Workspace>();
    std::vector<H> w(weights);std::vector<float> taps(5*2048,1);
    TapView view{id,taps.data(),2048,true};
    // Exactly one feature, nonzero shared projection and a winning page.
    w[0]=0x3f80;w[weights-1024*65+65]=0x3f80;w[weights-1024*65+259*65]=0x3f80;
    auto r=predict(*s,id,view,w.data(),weights,3,0,0,Kind::page);
    ok(s->mean[2048]==0&&rank(*s,r,Kind::page,65527,1)[0]==259);
    ok(rank(*s,r,Kind::expert,512,22)[21]==21);
    auto hints=std::array<std::vector<W>,8>{};
    for(W i=0;i<8;++i)for(W j=0;j<8;++j)hints[i].push_back(i*2+j);
    Mask held{};ok(cold_union(hints,held,22).size()==22);
    held[0]=true;ok(cold_union(hints,held,22).front()==1);
    view.ready=false;reject([&]{predict(*s,id,view,w.data(),weights,3,1,0,Kind::page);});
    reject([&]{rank(*s,r,Kind::page,65528,1);});
    r.high[0]=std::numeric_limits<float>::infinity();
    reject([&]{rank(*s,r,Kind::page,5,1);});
    float f[]={1,2,2};ok(token(f,3)==1);
    Throttle t(Kind::page);ok(t.close(10,1,3,1,true,true)==2);
    ok(t.close(10,1,3,1,true,false)==0);
    for(int i=0;i<7;++i)ok(t.close(1,0,1,0,true,true)==0);
    ok(t.close(1,0,1,0,true,true)==1);
    Key a{id,Kind::page,3,0,7,6},c{id,Kind::child,3,0,0,6},b=a;b.id=2;
    Bank bank(id);reject([&]{bank.reserve({a,a},1);});
    bank.reserve({a},1);bank.submit(1,7);
    ok(!bank.pinned_free());reject([&]{bank.drain(1,6,true);});
    bank.complete(1,7);ok(bank.pinned_free());
    std::vector<Key> fetched;
    auto st=bank.resolve(1,{b,a,c},repaired,&fetched);
    ok(st.hits==1&&st.repairs==2&&fetched==std::vector<Key>{c,b});
    ok(bank.read(1,id)==std::vector<Key>{b,a,c});
    reject([&]{bank.read(2,id);});reject([&]{bank.drain(1,7,false);});
    bank.drain(1,7,true);reject([&]{bank.reserve({a},1);});
    bank.reserve({b},2);bank.submit(2,8);bank.complete(2,8);
    reject([&]{bank.resolve(2,{a},nullptr,nullptr);});reject([&]{bank.read(2,id);});
    ok(errors>=9500);
    std::printf("PASS rejected=%u\n",errors);
}

// SPDX-License-Identifier: Apache-2.0
#include "haro/mih/progressive_paging.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
namespace haro::progressive {
namespace {
void need(bool ok){if(!ok)throw std::invalid_argument("progressive contract");}
bool valid(const Context& c){return c.owner && c.generation && c.revision;}
void scale(H h){need(h>0 && h<=0x7bff);}
unsigned index(unsigned k){need(k==4||k==6||k==8);return k/2;}
unsigned get(const Bytes& a,unsigned i,unsigned k){
    const unsigned j=i*k;
    unsigned v=a[j/8];if(j%8+k>8)v|=unsigned(a[j/8+1])<<8;
    return (v>>(j%8))&((1u<<k)-1);
}
void set(Bytes& a,unsigned i,unsigned k,unsigned v){
    unsigned j=i*k;v<<=j%8;
    a[j/8]|=Byte(v);if(j%8+k>8)a[j/8+1]|=Byte(v>>8);
}
unsigned milli(double v){need(std::isfinite(v)&&v>=0&&v<=1);return unsigned(std::floor(v*1000+0.5));}
float finite(float x){need(std::isfinite(x));return x;}
float unpack(H word){
    W v=W(word)<<16;float x;
    std::memcpy(&x,&v,4);return finite(x);
}
void state(const State& x){
    need(valid(x.context)&&!x.logits.empty()&&x.logits.size()%4==0&&!x.rng.empty());
    for(auto& a:x.layer)need(!a.empty());
    for(size_t i=0;i<x.logits.size();i+=4){float f;std::memcpy(&f,x.logits.data()+i,4);finite(f);}
}
unsigned bound(Kind k){
    switch(k){case Kind::child:return 128;case Kind::page:return 48;case Kind::expert:return 22;}
    throw std::invalid_argument("kind");
}
void address(unsigned layer,unsigned h,Kind k){
    need(k==Kind::expert ? layer<50 && h==0 :
        (k==Kind::child||k==Kind::page)&&layer<40&&layer%4==3&&h<2);
}
void keys(const Context& ctx,bool expert,const std::vector<Key>& list){
    need(list.size()<=(expert?22u:176u));
    unsigned counts[3]{};
    for(auto i=list.begin();i!=list.end();++i){
        need(i->context==ctx && (i->kind==Kind::expert)==expert && i->tier<=8);
        address(i->layer,i->head,i->kind);
        need(i->layer==list.front().layer && i->head==list.front().head);
        need(i->id<(expert?512u:i->kind==Kind::page?65527u:4096u));
        need(++counts[unsigned(i->kind)]<=bound(i->kind));
        need(std::find(list.begin(),i,*i)==i);
    }
}
}
Layout layout(bool wide){
    Layout a{wide,{4096}};
    constexpr U step[]={2,32,16,16};
    static_assert(blocks<std::numeric_limits<U>::max()/128,"offset overflow");
    for(unsigned i=0;i<4;++i)a.offsets[i+1]=(a.offsets[i]+blocks*(step[i]+(i==3&&wide?16:0))+4095)&~U(4095);
    return a;
}
Header header(bool wide){
    Header h{};std::memcpy(h.data(),"MIHP1",5);
    unsigned n=8;
    auto emit=[&](U x,unsigned k){for(unsigned i=0;i<k;i++)h[n++]=Byte(x>>(8*i));};
    for(W x:{1u,W(wide),128u,64u,40u,256u,2048u,512u})emit(x,4);
    emit(blocks,8);
    for(auto x:layout(wide).offsets)emit(x,8);
    return h;
}
Layout open(const Header& h,U bytes){
    bool wide=h[12]==1;
    const auto l=layout(wide);
    need(h==header(wide)&&bytes==l.offsets[4]);return l;
}
U ordinal(unsigned l,unsigned e,unsigned r,unsigned b){
    need(l<40&&e<256&&r<3&&b<8192);return (((U(l)*256+e)*3+r)*8192+b);
}
std::array<Span,4> slices(bool wide,U first,U count,unsigned k,U resident_bytes){
    const auto l=layout(wide);unsigned n=index(k);
    need(count&&first<blocks&&count<=blocks-first&&resident_bytes>=l.offsets[n]&&resident_bytes<=l.offsets.back());
    std::array<Span,4> s{};
    for(unsigned i=0;i<n;++i){
        auto width=(l.offsets[i+1]-l.offsets[i])/blocks;
        s[i]={l.offsets[i]+width*first,width*count};
    }
    return s;
}
std::array<unsigned,3> split(unsigned x,unsigned y,unsigned z,bool wide){
    need(x<16&&y<64&&z<256&&(y&15)==x&&(wide?(z&15)==x:(z&63)==y));
    return {x,y>>4,wide?((16+(z>>4)-(y>>4))&15):z>>6};
}
std::array<unsigned,3> join(unsigned a,unsigned b,unsigned c,bool wide){
    need(a<16&&b<4&&c<(wide?16u:4u));return {a,a+16*b,a+16*(wide?((b+c)&15):b+4*c)};
}
Planes encode(const Native& x,const Native& y,const Native& z,bool wide){
    scale(x.scale);need(x.scale==y.scale&&y.scale==z.scale);
    need(x.packed.size()==32&&y.packed.size()==48&&z.packed.size()==64);
    unsigned k=wide?4:2;
    Planes out{x.scale,x.packed,Bytes(16),Bytes(8*k)};
    for(unsigned i=0;i<64;++i){
        auto d=split(get(x.packed,i,4),get(y.packed,i,6),get(z.packed,i,8),wide);
        set(out.first,i,2,d[1]);set(out.second,i,k,d[2]);
    }
    return out;
}
Native decode(const Planes& p,unsigned rate,bool wide){
    scale(p.scale);index(rate);unsigned k=wide?4:2;
    need(p.base.size()==32&&(rate<6||p.first.size()==16)&&(rate<8||p.second.size()==8*k));
    Native n{Bytes(8*rate),p.scale};
    for(unsigned i=0;i<64;++i){
        auto d=join(get(p.base,i,4),rate<6?0:get(p.first,i,2),rate<8?0:get(p.second,i,k),wide);
        set(n.packed,i,rate,d[index(rate)-2]);
    }
    return n;
}
U traffic10000(U e,U u,U f,bool wide){
    need((e==2||e==4||e==8)&&u<=100&&f<=100);
    return e*983040*(340000+u*(1600+f*(wide?32:16)));
}
U resident(U prefix,unsigned rate,bool wide){
    need(prefix<=4194304);
    return 3877872064ull-135*2097152+135*prefix+layout(wide).offsets[index(rate)]+2984448+head_bytes;
}
Choice policy(unsigned s,unsigned c,bool protect){
    need(c<=1000&&s<=1000);
    auto u=std::max(s,1000-c);
    return protect||u>=600?Choice{8,8,40}:u>=250?Choice{6,4,28}:Choice{4,2,16};
}
bool Context::operator==(const Context& a)const noexcept{
    return owner==a.owner&&generation==a.generation&&revision==a.revision&&prefix==a.prefix;
}
Choice route(const Context& c,const Observation& x){
    if(!valid(c)||!(c==x.source)||!x.ready||!x.reserved||x.logic||x.number||x.protected_token||x.image||x.uncertain)
        return {8,8,40};
    return policy(std::max(milli(x.salience[0]),milli(x.salience[1])),milli(x.confidence),false);
}
W midpoint(W a,W b)noexcept{return (a&b)+((a^b)>>1);}
Iteration latent(W x,W b,unsigned steps,U budget,U fee){
    need(steps<=8&&fee&&steps<=budget/fee);
    for(W i=0;i<steps;++i){auto y=midpoint(x,b);if(y==x)return {x,i+1,true};x=y;}
    return {x,steps,false};
}
bool State::operator==(const State& s)const{
    return context==s.context&&token==s.token&&eos==s.eos&&layer==s.layer&&logits==s.logits&&rng==s.rng;
}
Branch::Branch(const State& base,State proposal):base_(base),private_(std::move(proposal)){
    state(base);need(!base.eos&&base.context.prefix<~U(0));
}
bool Branch::verify(const State& current,const State& exact){
    need(pending_);pending_=false;
    need(current==base_);state(exact);auto next=base_.context;++next.prefix;
    need(next==exact.context&&exact.logits.size()==base_.logits.size()&&exact.rng.size()==base_.rng.size());
    verified_=true;
    if(private_==exact)return true;
    // No partial state escapes. Restore the entire independently replayed target.
    verified_=false;private_=exact;verified_=true;return false;
}
void Branch::publish(State& current){
    need(verified_ && current==base_);verified_=false;current=std::move(private_);
}
void Branch::discard()noexcept{pending_=false;verified_=false;}
Scores predict(Workspace& s,const Context& c,TapView t,const H* b,U count,unsigned l,unsigned h,unsigned head,Kind kind){
    need(valid(c)&&t.context==c&&t.ready&&t.values&&(t.width==2048||t.width==3072)&&b&&count==weights&&h<8);
    address(l,head,kind);
    std::fill_n(s.mean,3072,0.f);
    for(unsigned i=0;i<5;++i)
        for(unsigned j=0;j<t.width;++j)s.mean[j]+=finite(t.values[i*t.width+j]);
    for(unsigned j=0;j<t.width;++j)s.mean[j]=finite(s.mean[j]/5.f);
    constexpr unsigned bias=3072*64, emb=bias+64, out=emb+63*64;
    for(unsigned j=0;j<64;++j){
        float x=0;
        for(unsigned i=0;i<3072;++i)x+=s.mean[i]*unpack(b[3072*j+i]);
        x+=unpack(b[bias+j]);
        for(unsigned i:{l,50+h,58+head,60+unsigned(kind)})x+=unpack(b[emb+64*i+j]);
        s.hidden[j]=std::max(0.f,finite(x));
    }
    Scores r{};
    for(unsigned j=0;j<1024;++j){
        auto row=b+out+65*j;float x=0;
        for(unsigned i=0;i<64;++i)x+=s.hidden[i]*unpack(row[i]);
        (j<256?r.high[j]:j<512?r.low[j-256]:r.expert[j-512])=finite(x+unpack(row[64]));
    }
    return r;
}
std::vector<W> rank(Workspace& s,const Scores& z,Kind k,unsigned n,unsigned top){
    need(n&&n<=(k==Kind::child?4096u:k==Kind::expert?512u:65527u)&&top<=n&&top<=bound(k));
    for(W i=0;i<n;++i){
        s.index[i]=i;s.score[i]=finite(k==Kind::expert?z.expert[i]:z.high[i>>8]+z.low[i&255]);
    }
    std::partial_sort(s.index,s.index+top,s.index+n,[&](W a,W b){
        return s.score[a]==s.score[b]?a<b:s.score[a]>s.score[b];
    });
    return {s.index,s.index+top};
}
W token(const float* logits,W count){
    need(logits&&count);W j=0;
    for(W i=0;i<count;++i)if(finite(logits[i])>logits[j])j=i;
    return j;
}
std::vector<W> cold_union(const std::array<std::vector<W>,8>& predicted,const Mask& held,unsigned quota){
    need(quota<=22);auto seen=held;std::vector<W> result;
    for(auto& row:predicted){
        need(row.size()<=8);
        for(auto i:row){need(i<512);if(!seen[i]&&result.size()<quota)result.push_back(i);seen[i]=true;}
    }
    return result;
}
unsigned aimd(unsigned n,unsigned cap,U useful,U waste,U lead,U fee,bool net,bool safe){
    need(n<=cap&&cap>0);
    if(!safe)return 0;
    return useful>fee&&lead>fee&&lead-fee>waste&&net?n+unsigned(n<cap):n/2;
}
Throttle::Throttle(Kind k):cap_(bound(k)){}
unsigned Throttle::close(U useful,U waste,U lead,U fee,bool net,bool safe){
    if(!safe){quota_=0;wait_=8;return 0;}
    if(!quota_){if(wait_&&!--wait_)quota_=1;return quota_;}
    quota_=aimd(quota_,cap_,useful,waste,lead,fee,net,true);
    if(!quota_)wait_=8;
    return quota_;
}
bool Key::operator==(const Key& x)const noexcept{
    return context==x.context&&kind==x.kind&&layer==x.layer&&head==x.head&&id==x.id&&tier==x.tier;
}
Bank::Bank(Context ctx,bool expert):ctx_(ctx),expert_(expert){need(valid(ctx));}
void Bank::reserve(const std::vector<Key>& list,U ticket){
    need(phase_==Phase::free&&ticket>issued_);keys(ctx_,expert_,list);
    keys_=list;issued_=ticket;phase_=Phase::reserved;
}
void Bank::submit(U t,U f){
    need(phase_==Phase::reserved&&t==issued_&&f>fence_);fence_=f;phase_=Phase::dma;
}
void Bank::complete(U t,U f){
    need(phase_==Phase::dma&&t==issued_&&f>=fence_);phase_=Phase::ready;
}
bool Bank::pinned_free()const noexcept{return phase_!=Phase::reserved&&phase_!=Phase::dma;}
Counters Bank::resolve(U t,const std::vector<Key>& exact,Repair fetch,void* data){
    need(phase_==Phase::ready&&t==issued_);phase_=Phase::failed;
    keys(ctx_,expert_,exact);
    Counters stats{};
    for(auto kind:{Kind::child,Kind::page,Kind::expert})for(const auto& key:exact){
        if(key.kind!=kind)continue;
        if(std::find(keys_.begin(),keys_.end(),key)!=keys_.end())++stats.hits;
        else {need(fetch&&fetch(key,data));++stats.repairs;}
    }
    stats.discarded=unsigned(keys_.size())-stats.hits;
    keys_=exact;phase_=Phase::reading;
    return stats;
}
const std::vector<Key>& Bank::read(U t,const Context& c)const{
    need(phase_==Phase::reading&&c==ctx_&&t==issued_);return keys_;
}
void Bank::drain(U t,U f,bool done){
    need(t==issued_&&phase_!=Phase::free&&f>=fence_&&done);
    keys_.clear();phase_=Phase::free;
}
}

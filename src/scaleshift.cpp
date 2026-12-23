// SPDX-License-Identifier: Apache-2.0
#include "haro/attention/scaleshift.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
namespace haro::p117 {
namespace {
void need(bool ok) { if(!ok) throw std::invalid_argument("invalid attention or feedback transaction"); }
bool bound(float x,float cap){return std::isfinite(x)&&std::fabs(x)<=cap;}
float half(const unsigned char* p){
    const U bits=p[0]|(U(p[1])<<8), e=(bits>>10)&31, m=bits&1023;
    need(e!=31);
    const float mag=std::ldexp(float(m+(e?1024:0)),e?int(e)-25:-24);
    return (bits>>15)?-mag:mag;
}
float scalar(std::uint16_t b){
    float dst;
    const U raw=U(b)<<16;
    std::memcpy(&dst,&raw,4);
    return dst;
}
U stride(Format f){
    need(f==Format::q4||f==Format::splat_q3||f==Format::paired_nv);
    return f==Format::splat_q3?112:144;
}
struct Lane { float s; float x[8]; U col[8]; };
Lane load(const Plane& a,U r,U lane){
    auto f=a.id.format;
    auto b=a.data+Z(r)*stride(f);
    Lane v{};
    if(f==Format::paired_nv){
        const auto* p=b+9*(lane/2);
        need(p[0]<=126);
        const U e=p[0]>>3,m=p[0]&7;
        v.s=std::ldexp(float(m+(e?8:0)),e?int(e)-10:-9)*a.global;
        constexpr float levels[]={0,.5f,1,1.5f,2,3,4,6};
        for(U j=0;j<8;++j){
            U x=(p[1+4*(lane%2)+j/2]>>(4*(j%2)))&15;
            v.x[j]=(x&8)?-levels[x&7]:levels[x&7];
            v.col[j]=lane*8+j;
        }
    }else{
        const auto* p=b+(lane/4)*(f==Format::q4?18:14);
        v.s=half(p);
        for(U j=0;j<8;++j){
            if(f==Format::q4){
                U index=4*(lane%4)+j%4;
                v.x[j]=float(int((p[2+index]>>(4*(j/4)))&15)-8);
                v.col[j]=32*(lane/4)+index+16*(j/4);
            }else{
                U x=0;
                for(U bit=0;bit<3;++bit)x|=((p[2+4*bit+lane%4]>>j)&1u)<<bit;
                v.x[j]=float(x)-3.5f;
                v.col[j]=lane*8+j;
            }
        }
    }
    return v;
}
float mean(const Head* p,U r,U col){return p?p[r][col]:0.f;}
bool valid_mode(Mode m){return m==Mode::off||m==Mode::full||m==Mode::decode||m==Mode::window;}
bool finite_taps(const Frame& f){
    for(const auto& tap:f.taps)for(auto b:tap)if(!bound(scalar(b),64))return false;
    return true;
}
void validate(const Config& c){
    need(c.owner&&c.epoch&&valid_mode(c.mode)&&c.gain64>=-8&&c.gain64<=8);
    need(c.pairs.size()<=4 && (c.mode==Mode::off || !c.pairs.empty()));
    Z seen=0;
    for(const auto& p:c.pairs){
        need(p.deep<40&&p.shallow<p.deep&&p.shallow>0);
        const Z bit=Z{1}<<p.shallow;
        need(!(seen&bit));
        seen|=bit;
    }
}
}
bool Binding::same(const Binding& b) const {
    return owner==b.owner&&epoch==b.epoch&&slot==b.slot&&layer==b.layer&&head==b.head&&format==b.format;
}
bool in_range(float x){return x>=-24.f&&x<=48.f;}
void certify(const Row& r,const Binding& b){
    need(r.id.same(b)&&b.owner&&b.epoch&&b.layer<40&&b.head<16);
    need(r.count&&r.count<=max_rows&&r.bias&&r.biases==r.count);
    need(r.means==((r.mean_k||r.mean_v)?r.count:0));
    for(auto x:r.query)need(bound(x,256));
    for(auto* a:{&r.k,&r.v}){
        need(a->id.same(b)&&a->data&&a->bytes==Z(r.count)*stride(b.format));
        if(b.format==Format::paired_nv)need(a->global>=0x1p-60f&&a->global<=128);
        else need(a->global==1 && !(reinterpret_cast<std::uintptr_t>(a->data)&1));
        const auto m=a==&r.k?r.mean_k:r.mean_v;
        for(U i=0;i<r.count;++i){
            need(bound(r.bias[i],0x1p20f));
            for(U lane=0;lane<32;++lane){
                const auto block=load(*a,i,lane);
                for(U j=0;j<8;++j){
                    const float mu=mean(m,i,block.col[j]);
                    need(bound(mu,0x1p20f)&&bound(block.x[j]*block.s+mu,0x1p20f));
                }
            }
        }
    }
}
Attention::Attention(Binding b):owner_(b){}
Z Attention::begin(const Row& r,U span,bool strict){
    need(!row_&&span&&span<=max_rows&&serial_<std::numeric_limits<Z>::max());
    certify(r,owner_);
    span_=span;row_=&r;strict_=strict;
    return ++serial_;
}
Part Attention::make(U first,U end) const{
    const Row& r=*row_;
    Part p{};
    p.first=first;p.end=end;p.ticket=serial_;p.epoch=owner_.epoch;
    for(U i=first;i<end;++i){
        float dots[32]{};
        for(U lane=0;lane<32;++lane){
            auto k=load(r.k,i,lane);
            float dot=0,m=0;
            for(U j=0;j<8;++j){
                const auto col=k.col[j];
                dot=std::fma(r.query[col],k.x[j],dot);
                if(r.mean_k)m=std::fma(r.query[col],r.mean_k[i][col],m);
            }
            dots[lane]=dot*k.s+m;
        }
        for(U step=16;step;step/=2)for(U j=0;j<step;++j)dots[j]+=dots[j+step];
        const float score=std::fma(dots[0],0.0625f,r.bias[i])*1.4426950408889634f;
        if(!in_range(score)){
            p.status=Status::replay;p.fenced=true;return p;
        }
        // The exponent shift is an exact power of two. No scale code is rounded to a new weight.
        const float weight=std::exp2(score-16.f);
        p.mass+=weight;
        for(U lane=0;lane<32;++lane){
            auto vv=load(r.v,i,lane);
            for(U j=0;j<8;++j){
                auto col=vv.col[j];
                p.sum[col]=std::fma(weight*vv.s,vv.x[j],p.sum[col]);
                if(r.mean_v)p.sum[col]=std::fma(weight,r.mean_v[i][col],p.sum[col]);
            }
        }
    }
    p.status=Status::complete;p.fenced=true;return p;
}
std::vector<Part> Attention::compute() const {
    need(row_!=nullptr);
    std::vector<Part> out;
    if(!strict_)for(U i=0;i<row_->count;i+=span_)out.push_back(make(i,std::min(i+span_,row_->count)));
    return out;
}
Output Attention::replay(const Reference& original,bool strict) const{
    Output o{};
    Head full{};
    if(!original||!original(*row_,full))return o;
    for(auto v:full)if(!bound(v,0x1p24f))return o;
    o.status=strict?Status::complete:Status::replay;o.online=true;o.value=full;return o;
}
void Attention::cancel(Z t){need(row_&&t==serial_);row_=nullptr;}
Output Attention::finish(Z t,const std::vector<Part>& parts,const Reference& original){
    need(row_&&t==serial_);
    struct Done { const Row*& slot; ~Done(){slot=nullptr;} } done{row_};
    if(strict_)return parts.empty()?replay(original,true):Output{};
    Output out{};
    U i=0;
    float mass=0;
    bool retry=false;
    Head value{};
    for(const auto& p:parts){
        if(!p.fenced||p.ticket!=t||p.epoch!=owner_.epoch||p.origin!=16||p.first!=i||
           p.end!=std::min(i+span_,row_->count)||p.end<=i)return {};
        i=p.end;
        if(p.status==Status::replay){retry=true;continue;}
        if(p.status!=Status::complete||!std::isfinite(p.mass))return {};
        retry|=p.mass<0x1p-41f||p.mass>0x1p58f;
        mass+=p.mass;
        for(U j=0;j<256;++j){
            if(!std::isfinite(p.sum[j]))return {};
            retry|=std::fabs(p.sum[j])>0x1p77f;
            value[j]+=p.sum[j];
        }
    }
    if(i!=row_->count)return {};
    if(retry||!(mass>=0x1p-41f&&mass<=0x1p58f))return replay(original,false);
    for(auto& x:value){x/=mass;if(!bound(x,0x1p24f))return replay(original,false);}
    out.value=value;out.status=Status::complete;return out;
}
bool Handles::valid()const{return kv&&gdn&&splat&&sampler&&draft;}
U horizon(Mode m,Z t){
    need(valid_mode(m));
    return m==Mode::window?U(8-t%8):m==Mode::off?8u:1u;
}
bool eligible(Mode m,bool prefill,Z t){
    need(valid_mode(m));
    return t&&(m==Mode::full||(!prefill&&(m==Mode::decode||(m==Mode::window&&t%8==0))));
}
float add(float x,float deep,int gain64){
    need(bound(x,64)&&gain64>=-8&&gain64<=8);
    if(!gain64||!bound(deep,64))return x;
    float y=std::fma(float(gain64)/64.f,deep,x);
    need(bound(y,72));
    return y;
}
Feedback::Feedback(Config c,Handles seed){
    validate(c);need(seed.valid());
    state_.config=std::move(c);state_.frame.state=seed;
    state_.frame.taps.resize(state_.config.pairs.size());
}
Z Feedback::tap_bytes()const{return state_.frame.taps.size()*sizeof(Tap);}
Snapshot Feedback::snapshot()const{need(!width_);return state_;}
void Feedback::restore(const Snapshot& s){
    need(!width_);
    auto& a=state_.config;auto& b=s.config;
    validate(b);
    need(a.owner==b.owner&&a.epoch==b.epoch&&a.mode==b.mode&&a.gain64==b.gain64&&a.pairs.size()==b.pairs.size());
    for(U i=0;i<a.pairs.size();++i)need(a.pairs[i].deep==b.pairs[i].deep&&a.pairs[i].shallow==b.pairs[i].shallow);
    need(s.frame.state.valid()&&s.frame.taps.size()==b.pairs.size()&&finite_taps(s.frame));
    need(s.absolute>=s.logical&&(!s.prompt||(!s.logical&&!s.ended)));
    Snapshot copy=s;state_=std::move(copy);
}
void Feedback::end_prompt(){
    need(!width_&&state_.prompt);
    state_.prompt=false;
    if(state_.config.mode!=Mode::full)for(auto& x:state_.frame.taps)x.fill(0);
}
Batch Feedback::begin(U n){
    need(!width_&&!state_.ended&&n&&serial_<std::numeric_limits<Z>::max());
    const auto& c=state_.config;
    width_=std::min(n,state_.prompt&&c.mode!=Mode::full?8u:horizon(c.mode,state_.logical));
    if(state_.absolute>std::numeric_limits<Z>::max()-width_){width_=0;need(false);}
    applied_=0;disable_=state_.poisoned;
    return {c.epoch,++serial_,width_};
}
void Feedback::check(Batch b)const{
    need(width_&&width_==b.width&&b.epoch==state_.config.epoch&&b.ticket==serial_);
}
void Feedback::inject(Batch b,U row,std::vector<Residual>& x){
    check(b);
    const auto& c=state_.config;
    need(row<width_&&x.size()==c.pairs.size()&&row==applied_);
    for(auto& lane:x)for(float q:lane)if(!bound(q,64)){width_=0;need(false);}
    Z t=(c.mode==Mode::full?state_.absolute:state_.logical)+row;
    if(!disable_&&c.gain64&&eligible(c.mode,state_.prompt,t)){
        need(!row);
        if(!finite_taps(state_.frame))disable_=true;
        else for(U i=0;i<x.size();++i)
            for(U j=0;j<2048;++j)x[i][j]=add(x[i][j],scalar(state_.frame.taps[i][j]),c.gain64);
    }
    ++applied_;
}
Commit Feedback::finish(Batch b,const std::vector<U>& draft,const std::vector<Candidate>& rows,U eos){
    check(b);
    need(applied_==width_&&rows.size()==width_&&draft.size()==width_);
    Commit result{};
    bool poison=disable_;
    for(U i=0;i<width_;++i){
        const auto& c=rows[i];
        need(c.after.state.valid()&&c.after.taps.size()==state_.config.pairs.size());
        poison|=!finite_taps(c.after);
        result.tokens[result.count++]=c.target;
        result.eos=!state_.prompt&&c.target==eos;
        if(result.eos||(!state_.prompt&&draft[i]!=c.target))break;
    }
    Frame next=rows[result.count-1].after;
    if(poison)for(auto& t:next.taps)t.fill(0);
    state_.frame=std::move(next);state_.poisoned=poison;state_.ended=result.eos;
    state_.absolute+=result.count;
    if(!state_.prompt)state_.logical+=result.count;
    width_=applied_=0;
    return result;
}
void Feedback::cancel(Batch b){check(b);width_=applied_=0;}
} // namespace haro::p117

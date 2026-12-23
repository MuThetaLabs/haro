// SPDX-License-Identifier: Apache-2.0
#include "haro/memory/memory_swarm.hpp"
#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace haro::memory {
namespace {
void check(bool ok) { if(!ok) throw std::invalid_argument("memory guard"); }
void layout(const Page& p) {
    check(p.source && p.source<=65535 && p.ordinal<65536 && p.version==1 &&
        p.layout==1 && p.mass==64 && !(p.reserved[0]|p.reserved[1]|p.reserved[2]));
}
Word get16(const Bytes& b,std::size_t n) {return b.at(n)|(Word(b.at(n+1))<<8);}
Word get32(const Bytes& b,std::size_t n) {return get16(b,n)|(get16(b,n+2)<<16);}
void set(Bytes& b,Word i,Word x) {
    for(Word k=0;k<4;++k) b.at(i*4+k)=Byte(x>>(k*8));
}
Word crc(const Bytes& b) {
    Word x=~0u;
    for(std::size_t i=0;i<b.size();++i) {
        x^=i>=124 && i<128?0:b[i];
        for(int k=0;k<8;++k)x=(x>>1)^((x&1)?0xedb88320u:0u);
    }
    return ~x;
}
void scale(Word z) {check(z && z<=0x7bff);}
// Exact sum of squared BF16 dyadics in units of 2^-266, including subnormals.
struct Energy {
    Word w[10]{};
    void add(Word raw) {
        Word v=raw&32767;check(v<=0x4100);
        Word e=v>>7,m=(v&127)+(e?128:0),shift=e?2*(e-1):0;
        std::uint64_t x=std::uint64_t(m*m)<<(shift%32);
        for(Word i=shift/32;x;++i) {
            check(i<10);x+=w[i];w[i]=Word(x);x>>=32;
        }
    }
    void validate(Word width) const {
        Word low=0;
        for(int j=0;j<8;++j)low|=w[j];
        check(!w[9] && (low||w[8]) && (w[8]<width*1024 || (w[8]==width*1024 && !low)));
    }
};
bool route_ok(const Route& a,Word d,const Witness& allow) {
    for(int j=0;j<10;++j)check(a[j]);
    check(a[2]!=a[3] && a[4]<UINT32_MAX && a[9]<UINT32_MAX);
    const bool local=a[10]==1 && a[11]==1 && a[12]==41 && a[13]==41 && !a[14] && !a[15];
    const bool cross=a[10]==1 && a[11]==2 && a[12]==41 && a[13]==52 && a[14]==3 && a[15]==17;
    check((local||cross) && allow && allow(a,d));
    return cross;
}
Bytes header(Word p,const Route& a) {
    check(p>=1 && p<=3);
    Word g=8u<<p,h=g/8,r=g/16,d=16*g;
    Bytes b(128);
    set(b,0,0x31424c48);set(b,1,1);set(b,2,128);set(b,3,Word(frame_size(g,h,r,d)));set(b,4,p);
    for(Word i=0;i<16;++i)set(b,5+i,a[i]);
    const Word fields[]={g,h,r,d,128,128+32*g,128+34*g,128+34*g+448*h,1,0,0};
    for(Word i=0;i<11;++i)set(b,21+i,fields[i]);
    return b;
}
std::vector<std::uint16_t> validate(Word profile,const Route& a,const Bytes& b,const Witness& allow) {
    auto hdr=header(profile,a);
    check(b.size()==get32(hdr,12) && std::equal(hdr.begin(),hdr.begin()+124,b.begin()));
    check(get32(b,124)==crc(b));
    Word g=get32(b,84),h=get32(b,88),r=get32(b,92),d=get32(b,96);
    const bool cross=route_ok(a,d,allow);
    for(Word j=0;j<g;++j)scale(get16(b,get32(b,104)+2*j));
    std::uint64_t last=0;
    Word seen[8]{};
    for(Word i=0;i<h;++i) {
        Word start=get32(b,108)+448*i;
        Word id=get32(b,start),layer=get32(b,start+4);
        check(id<65536 && layer%4==3 && layer<40 && get32(b,start+8)<2 && get32(b,start+12)==64);
        for(Word j=0;j<i;++j)check(seen[j]!=id);
        seen[i]=id;
        for(Word j=0;j<24;++j)scale(get16(b,start+16+18*j));
        Page rec{};Query q{};
        rec.source=1;rec.ordinal=id;
        for(Word j=0;j<16;++j) {
            q[j]=std::int8_t(int(j)-8);
            rec.mean[j]=std::int8_t((b.at(start+18+j)&15)-8);
            rec.variance[j]=Byte(b.at(start+162+j)&15);
        }
        auto rank=key(q,rec);
        check(last<rank);last=rank;
    }
    std::vector<std::uint16_t> latent;
    Word off=get32(b,112);
    for(Word i=0;i<r;++i) {
        Energy sum{};
        for(Word j=0;j<d;j+=2) {
            auto x=get16(b,off),y=get16(b,off+2);off+=4;
            sum.add(x);sum.add(y);
            latent.push_back(std::uint16_t(cross?(y^32768):x));
            latent.push_back(std::uint16_t(cross?x:y));
        }
        sum.validate(d);
    }
    check(off==b.size());
    return latent;
}
bool same(Lease x,Lease y) {
    return x.tenant==y.tenant && x.session==y.session && x.epoch==y.epoch && x.bank==y.bank;
}
}
Page moments(Word source,Word ordinal,const std::array<Query,64>& keys) {
    Page p{};p.source=source;p.ordinal=ordinal;layout(p);
    for(Word j=0;j<16;++j) {
        int sum=0,sq=0;
        for(const auto& x:keys) {check(x[j]>=-127);sum+=x[j];sq+=x[j]*x[j];}
        p.mean[j]=std::int8_t((sum-(sum<0?63:0))/64);
        p.variance[j]=Byte((64*sq-sum*sum)/262144);
    }
    return p;
}
std::uint64_t key(const Query& q,const Page& p) {
    layout(p);
    int dot=0,var=0;
    for(Word i=0;i<16;++i){
        check(q[i]>=-127 && p.mean[i]>=-127);
        dot+=q[i]*p.mean[i];var+=q[i]*q[i]*p.variance[i];
    }
    const int score=1048576+dot+std::min(24576,var/512);
    return (std::uint64_t(2097152-score)<<32)|(p.source<<16)|p.ordinal;
}
std::vector<Word> select(const Query& q,const std::vector<Page>& pages) {
    check(!pages.empty() && pages.size()<=6552700);
    std::vector<std::uint64_t> keys;
    for(const auto& p:pages) keys.push_back(key(q,p));
    std::vector<Word> ids;
    for(auto k:keys)ids.push_back(Word(k));
    std::sort(ids.begin(),ids.end());
    check(std::adjacent_find(ids.begin(),ids.end())==ids.end());
    auto n=(keys.size()*3+499)/500;
    std::partial_sort(keys.begin(),keys.begin()+n,keys.end());
    ids.resize(n);
    for(std::size_t i=0;i<n;++i) ids[i]=Word(keys[i]);
    std::sort(ids.begin(),ids.end());
    return ids;
}
bool Causal::operator==(const Causal& t) const {
    return entry==t.entry && gdn==t.gdn && convolution==t.convolution && values==t.values &&
           history==t.history && summaries==t.summaries && selectors==t.selectors && logits==t.logits;
}
bool reusable(const Cache& x,const Cache& y,const Rotation& rotate) {
    if(!x.owner || !x.generation || x.owner!=y.owner || x.generation!=y.generation ||
       x.position!=y.position || x.tape.empty() || x.tape!=y.tape || x.pre_rope.empty() ||
       x.pre_rope!=y.pre_rope || x.rotated!=y.rotated || !(x.state==y.state) || !rotate) return false;
    if(x.state.entry.empty() || x.state.gdn.empty() || x.state.convolution.empty() ||
       x.state.values.empty() || x.state.logits.empty() || x.state.history.empty() ||
       x.state.summaries.empty() || x.state.selectors.empty() || x.rotated.size()!=x.pre_rope.size()) return false;
    for(const auto* field:{&x.pre_rope,&x.rotated,&x.state.gdn,&x.state.convolution,&x.state.logits})
        for(Word value:*field) if((value&0x7f800000u)==0x7f800000u)return false;
    return rotate(x.pre_rope,x.position)==y.rotated;
}
Restored restore(std::uint64_t owner,std::uint64_t generation,std::uint64_t first,
                 const Causal& root,const std::vector<Words>& ordered,
                 const std::vector<const Cache*>& candidates,const Rotation& rotate,const Repair& replay) {
    check(owner && generation && first<=4194304 && !ordered.empty() && replay && rotate);
    check(ordered.size()==candidates.size() && ordered.size()<=(4194304-first)/64);
    Restored result{root,0,0};
    for(std::size_t i=0;i<ordered.size();++i) {
        check(ordered[i].size()==64);
        const auto pos=first+64*i;
        const auto ref=replay(result.terminal,ordered[i],pos);
        check(ref.owner==owner && ref.generation==generation && ref.position==pos &&
              ref.tape==ordered[i] && reusable(ref,ref,rotate));
        const Cache* hit=candidates[i];
        if(hit && reusable(*hit,ref,rotate)) {
            result.terminal=hit->state;++result.hits;
        } else {
            result.terminal=ref.state;++result.replayed;
        }
    }
    return result;
}
std::size_t frame_size(Word g,Word h,Word r,Word d) {
    check((g==16 || g==32 || g==64) && h==g/8 && r==g/16 && d==16*g);
    return 128+34*g+448*h+2*r*d;
}
Bytes encode(Word p,const Route& route,const Bytes& data,const Witness& allow) {
    auto b=header(p,route);check(data.size()==get32(b,12)-128);
    b.insert(b.end(),data.begin(),data.end());set(b,31,crc(b));
    validate(p,route,b,allow);return b;
}
std::vector<std::uint16_t> Inbox::receive(Word p,const Route& route,const Bytes& frame,
                                          const Bytes& sealed,const Witness& allow) {
    check(route[9]==next_ && frame==sealed);
    auto out=validate(p,route,frame,allow);++next_;return out;
}
bool Tip::operator==(const Tip& other) const {
    return ids==other.ids && state==other.state && position==other.position &&
           rng==other.rng && adapter==other.adapter;
}
Window::Window(Lease owner,const Tip& base,Word count):owner_(owner) {
    check(owner.tenant && owner.session && owner.bank && owner.epoch && owner.epoch<UINT32_MAX &&
          !owner.path && count && count<=32 && base.position<=4194304);
    base_=std::make_shared<const Tip>(base);
    paths_.assign(count,Branch{base_,{},false});
}
Window::Branch& Window::get(Lease k) {
    check(!closed_ && same(k,owner_) && k.path>0 && k.path<=paths_.size());
    return paths_[k.path-1];
}
Tip Window::read(Lease k) {return *get(k).tip;}
void Window::stage(Lease k,const Tip& next) {
    auto& branch=get(k);
    check(branch.tip==base_ && next.position>base_->position && next.position<=4194304);
    Word n=next.position-base_->position;
    check(n<=131072 && next.ids.size()==base_->ids.size()+n &&
          std::equal(base_->ids.begin(),base_->ids.end(),next.ids.begin()));
    branch.tip=std::make_shared<const Tip>(next);
    const auto full=n/64;
    branch.charge={368640ull*full+256,4096ull*full+65863680+11819520,full+1};
}
void Window::drain(Lease k) {
    auto& branch=get(k);check(!branch.done);branch.done=true;
}
Charge Window::charges() const {
    Charge result{};
    for(const auto& b:paths_) {
        result.local+=b.charge.local;result.host+=b.charge.host;result.entries+=b.charge.entries;
    }
    return result;
}
Charge Window::resolve(Lease winner,Lease& live,Tip& parent,const std::function<Tip(const Tip&,Word)>& target) {
    auto current=[&]{return !closed_ && same(winner,owner_) && same(live,owner_) && !live.path && parent==*base_;};
    check(current());
    for(const auto& b:paths_)check(b.done);
    auto released=charges();
    if(winner.path) {
        const auto w=get(winner);check(w.tip!=base_ && target);
        auto ref=target(*base_,w.tip->position-base_->position);
        check(current() && ref==*w.tip);
        parent=std::move(ref);
        released.entries-=w.charge.entries;released.local-=w.charge.local;released.host-=w.charge.host;
    }
    ++live.epoch;paths_.clear();base_.reset();closed_=true;
    return released;
}
bool can_flip(Word epoch,Word pins,bool capture,bool doctor,Word witness,bool owner,Word lag,
              std::size_t bytes) {
    return epoch && epoch<UINT32_MAX && !pins && !capture && doctor && witness>=512 &&
           owner && !lag && bytes && bytes<=16000000;
}
}

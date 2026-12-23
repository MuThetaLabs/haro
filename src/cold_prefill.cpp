// SPDX-License-Identifier: Apache-2.0
#include "haro/prefill/cold_prefill.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace haro::cold {
namespace {
void check(bool ok) { if(!ok) throw std::invalid_argument("cold prefill guard"); }
void owner(Ticket t) { check(t.request && t.branch && t.epoch && t.epoch<UINT32_MAX && t.slot<32); }
std::size_t pad(std::size_t n) { return (n+255)&~std::size_t(255); }
std::size_t common(const Tape& a,const Tape& b) {
    return std::size_t(std::mismatch(a.begin(),a.end(),b.begin(),b.end()).first-a.begin());
}
void valid(const Tape& a) { for(Id t:a) check(t<248320); }
void finite(const State& s) {
    for(const auto* x:{&s.gdn,&s.halo,&s.logits})
        for(Id v:*x) check((v & 0x7f800000u)!=0x7f800000u);
}
void bound(std::size_t pos,const Tape& ids) {
    check(pos<=4194304 && ids.size()<=4194304-pos);
    valid(ids);
}
}
bool Ticket::operator==(const Ticket& x) const {
    return request==x.request && branch==x.branch && slot==x.slot && epoch==x.epoch;
}
unsigned utf8_step(unsigned state,unsigned b) {
    if(!state) {
        if(b<128) return 0;
        if(b<194 || b>244) return 8;
        if(b<224) return 1;
        if(b==224) return 4;
        if(b==237) return 5;
        if(b<240) return 2;
        if(b==240) return 6;
        if(b==244) return 7;
        return 3;
    }
    if(b<128 || b>191) return 8;
    switch(state) {
        case 1: case 2: case 3: return state-1;
        case 4: return b>=160?1:8;
        case 5: return b<=159?1:8;
        case 6: return b>=144?2:8;
        case 7: return b<=143?2:8;
        default: return 8;
    }
}
Stream::Stream(Ticket t,std::size_t block):owner_(t),block_(block) {
    owner(t);check(block && block<=4096);
}
void Stream::abort() noexcept { closed_=true; raw_.clear(); ids_.clear(); previous_.clear(); owner_.epoch=0; }
const Tape& Stream::committed() const {check(closed_ && owner_.epoch);return ids_;}
Repair Stream::ingest(Ticket t,const std::string& bytes,bool final,const Render& render,const Replay& replay) {
    check(!closed_ && owner_==t);
    try {
        check(bytes.size()<=268435456-raw_.size());
        raw_+=bytes;
        unsigned state=0;
        std::size_t last=0;
        for(std::size_t i=0;i<raw_.size();++i) {
            state=utf8_step(state,static_cast<unsigned char>(raw_[i]));
            check(state!=8);
            if(!state) last=i+1;
        }
        check(!final || state==0);
        auto next=render(raw_.substr(0,last));
        bound(0,next);
        const auto kept=common(ids_,next)/block_*block_;
        const auto end=final?next.size():next.size()/block_*block_;
        Repair r{raw_.size()-last,previous_.size()-common(previous_,next),ids_.size()-kept,
                 next.size()-end,kept};
        Tape committed(next.begin(),next.begin()+end);
        replay(kept,Tape(committed.begin()+kept,committed.end()));
        ids_.swap(committed);previous_.swap(next);closed_=final;
        return r;
    } catch(...) {abort();throw;}
}

Pool::Pool(Ticket t,Id n,Id width):owner_(t),count_(n),width_(width) {
    owner(t);check(n && n<=1024 && width && width<=128);
    arena_.resize((768+pad(n*32)+pad(4*n*(width+4))+pad((n+7)/8))/4);
    arena_[0]=n; arena_[1]=width; arena_[2]=t.slot; arena_[3]=Id(t.epoch);
}
Descriptor Pool::row(Id i) const {
    Descriptor d{};
    std::memcpy(&d,arena_.data()+64+8*i,sizeof d);
    return d;
}
void Pool::store(Descriptor d) { std::memcpy(arena_.data()+64+8*d.record,&d,sizeof d); }
bool Pool::busy(Id i) const {
    return (arena_[arena_.size()-128-pad((count_+7)/8)/4+i/32]>>(i%32))&1u;
}
void Pool::mark(Id i,bool yes) {
    auto& x=arena_[arena_.size()-128-pad((count_+7)/8)/4+i/32];
    const Id mask=1u<<(i%32);
    x=yes?(x|mask):(x&~mask);
}
void Pool::propose(Ticket t,Id i,Id rank,const Tape& anchor,const Tape& suffix) {
    check(owner_==t && i<count_ && !busy(i) && anchor.size()==4 && !suffix.empty() && suffix.size()<=width_);
    valid(anchor);valid(suffix);
    const Id a=64+Id(pad(32*count_)/4)+i*(width_+4);
    std::copy(anchor.begin(),anchor.end(),arena_.begin()+a);
    std::copy(suffix.begin(),suffix.end(),arena_.begin()+a+4);
    store({t.slot,Id(t.epoch),i,a,a+4,Id(suffix.size()),rank,1});
    mark(i,true);
}
Tape Pool::verify(Ticket t,const Tape& history,Id remaining,Id eos,const Target& target,
                  const std::function<Choice(const Tape&, const Node&)>& tiled) {
    check(owner_==t && remaining && remaining<=131072 && history.size()>=4 && history.back()!=eos);
    bound(0,history);
    std::vector<Descriptor> matches;
    for(Id i=0;i<count_;++i) if(busy(i)) {
        auto d=row(i);
        check(d.record==i && d.epoch==t.epoch && d.slot==t.slot && d.flags==1);
        if(std::equal(history.end()-4,history.end(),arena_.begin()+d.anchor)) matches.push_back(d);
    }
    std::sort(matches.begin(),matches.end(),[](auto a,auto b){
        return std::tie(a.rank,a.record)<std::tie(b.rank,b.record);
    });
    Node nodes[8]={{0,history.back(),0,1}};
    Id used=1;
    auto child=[&](Id from,Id token){
        for(Id k=1;k<used;++k) if(nodes[k].parent==from && nodes[k].token==token) return k;
        return 0u;
    };
    for(Id depth=1;depth<8 && depth<=remaining && used<8;++depth) {
        for(auto d:matches) {
            if(used==8) break;
            if(d.remaining<depth) continue;
            Id parent=0;
            for(Id j=0;j+1<depth;++j) parent=child(parent,arena_[d.payload+j]);
            if(nodes[parent].depth+1!=depth || nodes[parent].token==eos) continue;
            Id token=arena_[d.payload+depth-1];
            if(!child(parent,token)) {
                nodes[used]={parent,token,depth,nodes[parent].ancestors|(1u<<used)};
                ++used;
            }
        }
    }
    Tape prefix=history,out;
    Id cursor=0;
    while(out.size()<remaining) {
        check(prefix.size()<4194304);
        const auto ref=target(prefix);
        check(!ref.logit_words.empty() && ref.id<248320);
        for(Id z:ref.logit_words) check((z&0x7f800000u)!=0x7f800000u);
        if(tiled) {
            auto draft=tiled(prefix,nodes[cursor]);
            check(draft.id==ref.id && draft.logit_words==ref.logit_words);
        }
        out.push_back(ref.id);prefix.push_back(ref.id);
        cursor=child(cursor,ref.id);
        if(!cursor || ref.id==eos) break;
    }
    for(auto d:matches) {
        if(d.remaining>out.size() && prefix.back()!=eos &&
           std::equal(out.begin(),out.end(),arena_.begin()+d.payload)) {
            std::copy(prefix.end()-4,prefix.end(),arena_.begin()+d.anchor);
            d.payload+=Id(out.size());d.remaining-=Id(out.size());store(d);
        } else mark(d.record,false);
    }
    return out;
}

Scan ordered_scan(std::size_t n,const std::vector<Leaf>& leaves,const Tape& identity,
                  const Compose& compose) {
    check(n && n<=4194304 && n==leaves.size() && !identity.empty() && compose);
    std::size_t width=1;
    while(width<n) width*=2;
    std::vector<Tape> tree(2*width);
    for(const auto& leaf:leaves) {
        check(leaf.ordinal<n && tree[width+leaf.ordinal].empty() && leaf.summary.size()==identity.size());
        tree[width+leaf.ordinal]=leaf.summary;
    }
    for(std::size_t i=n;i<width;++i)tree[width+i]=identity;
    auto append=[&](const Tape& a,const Tape& b){
        auto c=compose(a,b);
        check(c.size()==identity.size());return c;
    };
    for(std::size_t i=width-1;i>0;--i)tree[i]=append(tree[2*i],tree[2*i+1]);
    Scan result{{},tree[1],0};
    std::vector<Tape> incoming(2*width);
    incoming[1]=identity;
    for(std::size_t i=1;i<width;++i) {
        incoming[2*i]=incoming[i];
        incoming[2*i+1]=append(incoming[i],tree[2*i]);
    }
    Tape serial=identity;
    for(std::size_t i=0;i<n;++i) {
        if(incoming[width+i]!=serial)++result.repaired;
        result.prefixes.push_back(serial);
        serial=append(serial,tree[width+i]);
    }
    if(result.total!=serial)++result.repaired;
    result.total=std::move(serial);
    return result;
}

bool State::operator==(const State& x) const {
    return gdn==x.gdn && halo==x.halo && kv==x.kv && routing==x.routing &&
           history==x.history && logits==x.logits;
}
std::vector<Fragment> independent(const std::vector<Tape>& docs,const State& seed,const Step& run) {
    finite(seed);std::vector<Fragment> parts;
    std::size_t pos=0;
    for(const auto& ids:docs) {
        bound(pos,ids);
        auto local=run(seed,ids,pos);
        finite(local);
        parts.push_back({parts.size(),pos,ids,seed,std::move(local)});
        pos+=ids.size();
    }
    return parts;
}
Join reconcile(const std::vector<Tape>& docs,std::vector<Fragment> parts,const State& seed,const Step& run) {
    check(parts.size()==docs.size());finite(seed);
    std::sort(parts.begin(),parts.end(),[](const auto&a,const auto&b){return a.ordinal<b.ordinal;});
    Join out{seed,0,0};
    std::size_t pos=0;
    for(std::size_t i=0;i<parts.size();++i) {
        const auto& part=parts[i];
        bound(pos,docs[i]);check(part.ordinal==i && part.position==pos && part.ids==docs[i]);
        // Full ordered witness includes every preceding attention edge, halo and GDN word.
        auto ref=run(out.state,docs[i],pos);finite(ref);
        if(!(part.entry==out.state && part.exit==ref)) ++out.replayed;
        out.state=std::move(ref);out.cross_edges+=pos*docs[i].size();
        pos+=docs[i].size();
    }
    return out;
}
std::vector<State> jacobi(const std::vector<Tape>& docs,const State& seed,unsigned sweeps,const Step& run) {
    check(sweeps<=8);finite(seed);
    std::vector<State> a(docs.size()+1),b(docs.size()+1);
    a[0]=b[0]=seed;
    for(unsigned j=0;j<sweeps;++j) {
        std::size_t pos=0;
        for(std::size_t i=0;i<docs.size();++i) {
            bound(pos,docs[i]);b[i+1]=run(a[i],docs[i],pos);finite(b[i+1]);pos+=docs[i].size();
        }
        a.swap(b);
    }
    return a;
}
Join verify_boundaries(const std::vector<Tape>& docs,const std::vector<State>& guesses,
                       const State& seed,const Step& run) {
    check(guesses.size()==docs.size()+1 && guesses[0]==seed);
    std::vector<Fragment> parts;
    std::size_t pos=0;
    for(std::size_t i=0;i<docs.size();++i) {
        bound(pos,docs[i]);finite(guesses[i+1]);
        parts.push_back({i,pos,docs[i],guesses[i],guesses[i+1]});pos+=docs[i].size();
    }
    return reconcile(docs,std::move(parts),seed,run);
}
}

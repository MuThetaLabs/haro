// SPDX-License-Identifier: Apache-2.0
#include "haro/wire/host_pipeline.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace haro::wire {
namespace {
using U=U32;
constexpr U HPX1=0x31585048,HOR1=0x31524f48;
void require(bool test,const char* message) {
    if(!test) throw std::invalid_argument(message);
}
U get(const Byte* p,U bytes=4) {
    U x=0;
    for(U i=0;i<bytes;++i) x|=U(p[i])<<(i*8);
    return x;
}
void put(Byte* p,U x,U bytes=4) {
    for(U i=0;i<bytes;++i) p[i]=Byte(x>>(8*i));
}
U crc(const Bytes& bytes) {
    U c=~0u;
    for(size_t j=0;j<bytes.size();++j) {
        if(j>=28 && j<32) continue;
        c^=bytes[j];
        for(U i=0;i<8;++i) c=(c>>1)^(0xedb88320u & (0u-(c&1)));
    }
    return ~c;
}
void seal(Bytes& bytes,U magic,U a,U b,U c,U owner,U epoch,U index,U n) {
    const std::array<U,7> fields{magic,a|(b<<8)|(c<<16),owner,epoch,index,n,U(bytes.size()-32)};
    for(size_t i=0;i<fields.size();++i) put(bytes.data()+4*i,fields[i]);
    put(bytes.data()+28,crc(bytes));
}
const Byte* checked(const Bytes& f,U magic) {
    const Byte* a=f.data();
    require(f.size()>=32 && !a[7] && get(a)==magic && get(a+24)==f.size()-32 &&
            get(a+28)==crc(f),"bad framing or CRC");
    return a;
}
void valid(PageSpec p) {
    require(p.epoch && p.advisory<=1 && ((p.bits==16 && p.groups==64) ||
            ((p.bits==3 || p.bits==4) && p.groups==2048)),"page geometry");
}
U bits_used(U x) {
    U n=0;
    while(x) {++n;x>>=1;}
    return n;
}
using Group=std::array<U,32>;
Group lanes(const Byte* a,U b) {
    Group q{};
    require(b==16 || get(a,2)<0x7c00,"invalid half scale");
    for(U j=0;j<32;++j) {
        if(b==16) q[j]=get(a+2*j,2);
        else if(b==4) q[j]=(a[2+(j&15)]>>(j<16?0:4))&15;
        else for(U i=0;i<3;++i) q[j]|=((get(a+2+i*4)>>j)&1)<<i;
    }
    return q;
}
void planes(Byte* dst,const Group& q,U width) {
    for(U i=0;i<width;++i) {
        U word=0;
        for(U j=0;j<32;++j) word|=((q[j]>>i)&1)<<j;
        put(dst+i*4,word);
    }
}
U side(PageSpec p,U mode) {
    return p.groups*(2*(p.bits!=16)+(mode==1)*(1+(p.bits==16)));
}
U extent(PageSpec p) { return U(group_bytes(p.bits))*p.groups; }
} // namespace

Bytes pack_page(const Bytes& raw,PageSpec p) {
    valid(p);
    require(raw.size()==extent(p),"raw extent");
    const U b=p.bits, unit=U(group_bytes(b));
    U width=0;
    for(U g=0;g<p.groups;++g) {
        auto q=lanes(raw.data()+g*unit,b);
        const auto mm=std::minmax_element(q.begin(),q.end());
        width=std::max(width,bits_used(*mm.second-*mm.first));
    }
    U mode=p.advisory?2:1;
    if(p.advisory) width=b-1;
    else if(frame_bytes(b,1,width,p.groups)>=raw.size()) {mode=0;width=b;}
    Bytes out(size_t(frame_bytes(b,mode,width,p.groups)));
    Byte* body=out.data()+32;
    if(!mode) std::copy(raw.begin(),raw.end(),body);
    else for(U g=0;g<p.groups;++g) {
        const Byte* a=raw.data()+unit*g;
        auto q=lanes(a,b);
        if(b!=16) put(body+2*g,get(a,2),2);
        if(mode==1) {
            const U base=*std::min_element(q.begin(),q.end());
            if(b==16) put(body+2*g,base,2);
            else body[2*p.groups+g]=Byte(base);
            for(auto& x:q) x-=base;
        } else {
            for(U j=0;j<32;j+=2) {
                U& x=q[j]; U& y=q[j+1];
                if(b==16) require((x&0x7f80)!=0x7f80 && (y&0x7f80)!=0x7f80,"nonfinite advisory");
                x=U(trellis_first(b==16?128:1u<<b,x,y));
                y>>=1;
            }
        }
        planes(body+side(p,mode)+4*g*width,q,width);
    }
    seal(out,HPX1,b,mode,width,p.owner,p.epoch,p.page,p.groups);
    return out;
}
Bytes unpack_page(const Bytes& f,PageSpec p) {
    valid(p);
    require(f.size()<=32+extent(p),"oversize page");
    const Byte* a=checked(f,HPX1);
    const U b=p.bits,m=a[5],w=a[6],unit=U(group_bytes(b));
    require(a[4]==b && get(a+8)==p.owner && get(a+12)==p.epoch && get(a+16)==p.page &&
            get(a+20)==p.groups,"page identity");
    require(m<=2 && w<=b && (m==2)==bool(p.advisory) && f.size()==frame_bytes(b,m,w,p.groups) &&
            (m==0?w==b:m==1?f.size()<extent(p):w+1==b),"page layout");
    const Byte* body=a+32;
    if(!m) {
        for(U g=0;g<p.groups;++g) (void)lanes(body+g*unit,b);
        return Bytes(f.begin()+32,f.end());
    }
    Bytes raw(extent(p));
    U seen=0;
    for(U g=0;g<p.groups;++g) {
        Byte* dst=raw.data()+g*unit;
        if(b!=16) {
            U scale=get(body+2*g,2);
            require(scale<0x7c00,"bad scale");
            put(dst,scale,2);
        }
        Group q{};
        for(U i=0;i<w;++i) {
            U word=get(body+side(p,m)+4*(g*w+i));
            for(U j=0;j<32;++j) q[j]|=((word>>j)&1)<<i;
        }
        if(m==1) {
            require(*std::min_element(q.begin(),q.end())==0,"noncanonical minimum");
            seen=std::max(seen,bits_used(*std::max_element(q.begin(),q.end())));
            U base=b==16?get(body+2*g,2):body[2*p.groups+g];
            for(auto& x:q) {x+=base;require(x<(1u<<b),"delta overflow");}
        } else {
            for(U j=0;j<32;j+=2) {
                q[j+1]=2*q[j+1]+(q[j]&1);
                q[j]*=2;
                if(b==16) require((q[j]&0x7f80)!=0x7f80 && (q[j+1]&0x7f80)!=0x7f80,"bad advisory");
            }
        }
        if(b==16) for(U j=0;j<32;++j) put(dst+2*j,q[j],2);
        else if(b==4) for(U j=0;j<16;++j) dst[j+2]=Byte(q[j]|(q[j+16]<<4));
        else planes(dst+2,q,3);
    }
    require(m==2 || seen==w,"noncanonical width");
    return raw;
}
Bytes expansion(const Bytes& raw,PageSpec p) {
    valid(p);
    require(raw.size()==extent(p),"expansion extent");
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    Bytes out(p.groups*128);
    for(U g=0;g<p.groups;++g) {
        const Byte* a=raw.data()+g*group_bytes(p.bits);
        Group q=lanes(a,p.bits);
        U s=p.bits==16?0:get(a,2),fp=(s+112*1024)<<13;
        float scale;
        std::memcpy(&scale,&fp,4);
        if(s<1024) scale=float(s)*0x1p-24f;
        for(U j=0;j<32;++j) {
            U word=q[j]<<16;
            if(p.bits!=16) {
                float value=float(int(2*q[j])-(p.bits==3?7:16))*0.5f*scale;
                std::memcpy(&word,&value,4);
            }
            put(out.data()+128*g+4*j,word);
        }
    }
    return out;
}

PageFlight::PageFlight(const Bytes& raw,PageSpec p,U64 gen)
    :plan_(p),generation_(gen),raw_(raw),source_(pack_page(raw,p)) {
    require(gen!=0,"zero event generation");
    auto local=unpack_page(source_,p);
    require(p.advisory || local==raw_,"sender mismatch");
}
const Bytes& PageFlight::source() const {
    require(step_==Step::pinned,"source already released");
    return source_;
}
void PageFlight::dma_complete(U64 gen,const Bytes& received) {
    require(gen==generation_ && step_==Step::pinned && received==source_,"stale or corrupt copy");
    auto verified=unpack_page(received,plan_);
    require(plan_.advisory || verified==raw_,"receiver mismatch");
    decoded_=std::move(verified);
    step_=Step::ready;
}
const Bytes& PageFlight::wait_ready(U64 gen,bool authoritative) {
    require(gen==generation_ && step_==Step::ready && !(authoritative && plan_.advisory),"consumer fence");
    step_=Step::consuming;
    return decoded_;
}
void PageFlight::done(U64 gen) {
    require(gen==generation_ && step_==Step::consuming,"reader still active");
    step_=Step::released;
    Bytes().swap(decoded_);Bytes().swap(source_);Bytes().swap(raw_);
}

namespace {
void valid_client(Ticket t,U codec,U reason,size_t n) {
    require((codec==18 || codec==7) && t.slot<32 && t.epoch && t.sequence<token_limit &&
            t.start<=token_limit && n<=token_limit-t.start,"invalid ticket");
    require(reason<=finished && (reason==finished)==!n &&
            (t.start+n!=token_limit || reason!=active) &&
            (reason!=capped || t.start+n==token_limit),"invalid reason");
}
U guard(const Ids& ids,U target_eos) {
    const bool loop=ids.size()>=16 && std::equal(ids.end()-16,ids.end()-4,ids.end()-12);
    return stop_reason(ids.size(),ids.back()==target_eos,loop);
}
}
Bytes encode_ids(const Ids& ids,U codec) {
    require((codec==18 || codec==7) && ids.size()<=token_limit,"unsupported codec or count");
    Bytes data;
    data.reserve(ids.size()*3);
    U accumulator=0,shift=0;
    for(U x:ids) {
        require(x<vocabulary,"invalid token");
        if(codec==18) {
            accumulator|=x<<shift;
            shift+=18;
            while(shift>=8) {data.push_back(Byte(accumulator));accumulator>>=8;shift-=8;}
        } else {
            do {
                Byte low=Byte(x&127);x>>=7;
                data.push_back(Byte(low|(x?128:0)));
            } while(x);
        }
    }
    if(shift) data.push_back(Byte(accumulator));
    return data;
}
Bytes frame(const Output& out,Ticket t,U codec) {
    valid_client(t,codec,out.reason,out.ids.size());
    Bytes packet(32);
    auto body=encode_ids(out.ids,codec);
    packet.insert(packet.end(),body.begin(),body.end());
    seal(packet,HOR1,codec,t.slot,out.reason,t.epoch,t.sequence,t.start,U(out.ids.size()));
    return packet;
}
Output parse(const Bytes& packet,Ticket t,U codec) {
    require(packet.size()<=32+token_limit*3,"HOR1 extent");
    const Byte* a=checked(packet,HOR1);
    const U n=get(a+20);
    valid_client(t,codec,a[6],n);
    require(a[4]==codec && a[5]==t.slot && get(a+8)==t.epoch &&
            get(a+12)==t.sequence && get(a+16)==t.start,"wrong slot or cursor");
    Output out{a[6],{}};
    out.ids.reserve(n);
    size_t pos=32;
    U accumulator=0,used=0;
    for(U j=0;j<n;++j) {
        U x=0;
        if(codec==18) {
            while(used<18) {
                require(pos<packet.size(),"truncated ID");
                accumulator|=U(a[pos++])<<used;
                used+=8;
            }
            x=accumulator&0x3ffff;
            accumulator>>=18;used-=18;
        } else {
            for(U shift=0;;shift+=7) {
                require(pos<packet.size() && shift<=14,"truncated or overlong varint");
                U y=a[pos++];
                x|=(y&127)<<shift;
                if(!(y&128)) {require(!shift || y!=0,"noncanonical varint");break;}
            }
        }
        require(x<vocabulary,"out-of-vocabulary ID");
        out.ids.push_back(x);
    }
    require(pos==packet.size() && !accumulator,"tail padding");
    return out;
}

Client::Client(U64 owner,SlabSpec p):owner_(owner),plan_(p) {
    require(owner && p.epoch && !p.sequence && p.eos<vocabulary && schedule(p.slots,p.k,0,0,31),
            "invalid client plan");
    starts_.resize(p.slots);terminal_.resize(p.slots);tails_.resize(p.slots);
}
bool Client::drained() const noexcept {
    return std::all_of(terminal_.begin(),terminal_.end(),[](U x){return x!=0;});
}
std::vector<Bytes> Client::receive(U64 owner,U epoch,U seq,U events,const Bytes& bytes,U codec) {
    require(owner==owner_ && epoch==plan_.epoch && seq==plan_.sequence && !drained() &&
            schedule(plan_.slots,plan_.k,seq,seq,events),"out-of-order or unfenced client read");
    const size_t span=size_t(stride(plan_.k));
    require(bytes.size()==span*plan_.slots,"incomplete readback");
    auto positions=starts_,stops=terminal_;
    auto tails=tails_;
    std::vector<Bytes> outputs;
    for(U i=0;i<plan_.slots;++i) {
        const Byte* a=bytes.data()+span*i;
        const U length=get(a+24);
        require(length<=span-32 && std::all_of(a+32+length,a+span,[](Byte x){return !x;}),"nonzero padding");
        Ticket t{i,epoch,seq,positions[i]};
        auto group=parse(Bytes(a,a+32+length),t,18);
        require(bool(stops[i])==(group.reason==finished),"unexpected tombstone");
        if(!stops[i]) {
            require(group.ids.size()<=(plan_.k?8*plan_.k:token_limit) &&
                    (group.reason!=active || (plan_.k && group.ids.size()>=plan_.k)), "window bounds");
            auto& tail=tails[i];
            for(U id:group.ids) {
                require(!stops[i],"untrimmed tail");
                ++positions[i];tail.push_back(id);
                stops[i]=stop_reason(positions[i],id==plan_.eos,guard(tail,plan_.eos)==repeated);
                if(tail.size()==16) tail.erase(tail.begin());
            }
            require(stops[i]==group.reason,"false stop");
        }
        outputs.push_back(frame(group,t,codec));
    }
    starts_.swap(positions);terminal_.swap(stops);tails_.swap(tails);++plan_.sequence;
    return outputs;
}
OutputRing::OutputRing(U64 owner,SlabSpec p):owner_(owner),plan_(p),client_(owner,p) {
    tape_.resize(p.slots); starts_.resize(p.slots); reasons_.resize(p.slots);
    for(U j=0;j<(p.k?2u:1u);++j) slabs_[j].resize(size_t(p.slots*stride(p.k)));
}
bool OutputRing::push(const Window& batch) {
    require(!poison_ && !terminal_group_ && schedule(plan_.slots,plan_.k,queued_,ack_,31),"backpressure or ended");
    poison_=true;
    require(batch.size()==plan_.slots && windows_<token_limit,"window shape");
    bool all=true;
    for(U i=0;i<plan_.slots;++i) {
        const auto& ids=batch[i];
        if(reasons_[i]) { require(ids.empty(),"completed producer");continue; }
        require(!ids.empty() && ids.size()<=8,"stalled or excess producer");
        auto& tape=tape_[i];
        for(U x:ids) {
            require(x<vocabulary && tape.size()<token_limit,"token limit");
            tape.push_back(x);
            reasons_[i]=guard(tape,plan_.eos);
            if(reasons_[i]) break;
        }
        all=all && reasons_[i]!=active;
    }
    ++windows_;
    if(!all && (!plan_.k || windows_%plan_.k)) {poison_=false;return false;}
    auto& dst=slabs_[queued_&1];
    std::fill(dst.begin(),dst.end(),Byte(0));
    for(U i=0;i<plan_.slots;++i) {
        const auto& ids=tape_[i];
        U n=U(ids.size())-starts_[i];
        auto f=frame({n?reasons_[i]:finished,Ids(ids.begin()+starts_[i],ids.end())},
                     {i,plan_.epoch,queued_,starts_[i]},18);
        require(f.size()<=stride(plan_.k),"slab overrun");
        std::copy(f.begin(),f.end(),dst.data()+i*stride(plan_.k));
        starts_[i]=U(ids.size());
    }
    ++queued_;
    terminal_group_=all;
    poison_=false;
    return true;
}
const Bytes& OutputRing::slab(U seq) const {
    require(!poison_ && seq>=ack_ && seq<queued_,"unavailable slab");
    return slabs_[seq&1];
}
std::vector<Bytes> OutputRing::receive(U64 owner,U epoch,U seq,U events,const Bytes& bytes,U codec) {
    require(owner==owner_ && epoch==plan_.epoch && seq==ack_ && schedule(plan_.slots,plan_.k,seq,ack_,events),
            "binding, sequence or copy event");
    require(bytes==slab(seq),"readback differs from producer");
    auto outputs=client_.receive(owner,epoch,seq,events,bytes,codec);
    ++ack_;
    return outputs;
}
bool OutputRing::drained() const noexcept {return terminal_group_ && !poison_ && ack_==queued_;}


U token_count(U w,U h) {
    require(w && h && w<=4096 && h<=4096 && !(w%64) && !(h%64),"unsupported image grid");
    return w*h/1024;
}
U64 safe_bytes(U gib) {
    require(gib==12 || gib==16 || gib==24,"unknown device envelope");
    return (gib==12?118ull:gib==16?145ull:232ull)*(1ull<<30)/10;
}
bool fits(U64 live,U64 workspace,U64 t,U64 slots,U64 k,U64 cap) {
    if(!t || t>16384 || t%4 || !schedule(slots,k,0,0,31)) return false;
    for(U64 term:{live,workspace,vision_weights,pair_bytes(t),ring_bytes(slots,k),guard_bytes(slots)}) {
        if(term>cap) return false;
        cap-=term;
    }
    return true;
}
bool State::operator==(const State& x) const {
    return attention==x.attention && recurrent==x.recurrent && slots==x.slots &&
           taps==x.taps && output==x.output;
}
Stage::Stage(U w,U h,U first):width(w),height(h),tokens(0) {
    require(w && h && w<=4096 && h<=4096 && !(w%32) && !(h%32),"invalid stage");
    tokens=w*h/1024;
    require(first<=std::numeric_limits<U>::max()-tokens,"position overflow");
    rgb.resize(size_t(aligned(3072ull*tokens)));
    taps.resize(size_t(aligned(12288ull*tokens)/2));
    features.resize(size_t(aligned(4096ull*tokens)/2));
    positions.resize(size_t(aligned(4ull*tokens)/4));
    dirty.resize(size_t(aligned((tokens+7ull)/8)));
    for(U i=0;i<tokens;++i) {
        positions[i]=first+i;
        dirty[i/8]|=Byte(1u<<(i&7));
    }
}
namespace {
ImageTicket admit(ImageTicket key,const Bytes& rgb,const State& st,Admission budget) {
    const U tokens=token_count(key.width,key.height);
    require(key.owner && key.epoch && key.encoder && key.projector && key.preprocessing &&
            key.first<=std::numeric_limits<U>::max()-tokens && rgb.size()==3072ull*tokens,
            "missing image identity or source");
    require(!st.attention.empty() && !st.recurrent.empty() && !st.slots.empty() && !st.taps.empty(),
            "missing pre-image checkpoint");
    require(fits(budget.live,budget.workspace,tokens,budget.slots,budget.k,safe_bytes(budget.device_gib)),
            "joint budget exceeded");
    return key;
}
}
Pyramid::Pyramid(ImageTicket key,const Bytes& rgb,const State& st,Admission budget)
    :key_(admit(key,rgb,st,budget)),parent_(st),full_(key.width,key.height,key.first),
     low_(key.width/2,key.height/2,key.first) {
    // Keep the original reference RGB8 bytes. Use a 2x2 box only for private work.
    std::copy(rgb.begin(),rgb.end(),full_.rgb.begin());
    U line=3*key.width;
    for(U y=0;y<low_.height;++y) for(U x=0;x<low_.width;++x) for(U c=0;c<3;++c) {
        U a=2*y*line+6*x+c;
        low_.rgb[3*(y*low_.width+x)+c]=Byte((U(rgb[a])+rgb[a+3]+rgb[a+line]+rgb[a+line+3]+2)/4);
    }
}
void Pyramid::bind(const ImageTicket& t) const {
    require(!closed_ && key_.owner==t.owner && key_.epoch==t.epoch && key_.encoder==t.encoder &&
            key_.projector==t.projector && key_.preprocessing==t.preprocessing && key_.first==t.first &&
            key_.width==t.width && key_.height==t.height,"stale image or preprocessing");
}
const Stage& Pyramid::preview(U64 gen) {
    require(!closed_ && !ready_ && !retired_ && gen && gen!=key_.epoch && (!preview_epoch_ || preview_epoch_==gen) &&
            readers_<std::numeric_limits<U>::max(),"preview ticket");
    preview_epoch_=gen;++readers_;
    return low_;
}
void Pyramid::drain(U64 gen) {
    require(!closed_ && gen==preview_epoch_ && readers_,"stale preview reader");
    if(!--readers_) {
        retired_=true;
        std::fill(low_.taps.begin(),low_.taps.end(),std::uint16_t(0));
        std::fill(low_.features.begin(),low_.features.end(),std::uint16_t(0));
    }
}
const Stage& Pyramid::full(const ImageTicket& t) const {bind(t);return full_;}
namespace {
BF16Target view(Stage& s) {
    return {s.taps.data(),s.features.data(),6144ull*s.tokens,2048ull*s.tokens};
}
}
void Pyramid::warm(U64 gen,const Prefill& backend) {
    const auto& stage=preview(gen);
    try {
        const auto speculative=backend(key_,stage,view(low_),parent_,gen);
        require(speculative.epoch==gen && !speculative.f16_downconv,"preview precision or epoch");
        // Nothing from the dependent suffix is published.
    } catch(...) {drain(gen);throw;}
    drain(gen);
}
void Pyramid::replay_full(const ImageTicket& t,const Prefill& backend) {
    bind(t);
    require(!ready_ && !running_,"duplicate replay");
    running_=true;
    try {
        auto exact=backend(key_,full_,view(full_),parent_,t.epoch);
        require(full_barrier(exact.barriers) && !exact.f16_downconv && exact.epoch==t.epoch,
                "missing full BF16 replay barrier");
        full_state_=std::move(exact.state);
        ready_=true;
    } catch(...) {running_=false;throw;}
    running_=false;
}
State Pyramid::commit(const ImageTicket& t,const State& direct) {
    bind(t);
    require(!readers_ && !running_ && ready_,"no drained full replay");
    require(!direct.attention.empty() && !direct.recurrent.empty() && !direct.slots.empty() &&
            !direct.taps.empty() && full_state_==direct,"incomplete or divergent suffix");
    closed_=true;
    return std::move(full_state_);
}
void Pyramid::cancel() {
    require(!closed_ && !running_ && !readers_,"pending readers or retired");
    closed_=true;
}
} // namespace haro::wire

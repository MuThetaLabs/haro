#include "haro/audio/mih_audio_v1.hpp"
#include "haro/detail/phase99_math.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace haro::audio {
namespace {
using namespace phase99;
using Row=std::array<i64,128>;
constexpr std::uint64_t sequence_end=std::uint64_t{1}<<32;
constexpr i64 largest_scale=32*unit;
static_assert(silence_word==silence && sizeof(Frame)==512);
void require(bool ok,const char* why) {if(!ok) throw std::invalid_argument(why);}
Count padded(Count n) {return (n+15u)&~15u;}
void write16(Byte* p,Count v) {p[0]=static_cast<Byte>(v);p[1]=static_cast<Byte>(v>>8);}
void write32(Byte* p,Count v) {write16(p,v);write16(p+2,v>>16);}
bool width(Count b) {return b==2 || b==3 || b==4 || b==10;}
i64 magnitude(i64 x) {return x<0?-x:x;}
bool scale_ok(Word w,Count b) {
    const unsigned exponent=w>>7;
    if(exponent<101 || exponent>132) return false;
    if(exponent<108 && ((128u+(w&127u))&((1u<<(108-exponent))-1))) return false;
    const i64 a=grid(w);
    return a>0 && a<=largest_scale && (b==10 || a%16==0);
}
Word choose_scale(i64 peak,Count b) {
    const i64 divisor=b==10?511:(1<<b)-2;
    const i64 quantum=b==10?1:16;
    const i64 min_value=std::max<i64>(quantum,
        ((peak+divisor*quantum-1)/(divisor*quantum))*quantum);
    if(min_value>largest_scale) return 0;
    // The first representable positive word at or above the grid ceiling.
    int power=0;
    for(i64 n=min_value;n>1;n>>=1) ++power;
    const int drop=std::max(0,power-7);
    const i64 mant=((min_value+(i64{1}<<drop)-1)>>drop)<<std::max(0,7-power);
    const auto w=static_cast<Word>(128*(power+100)+mant);
    return scale_ok(w,b) && grid(w)>=min_value?w:0;
}
void butterfly(i64* v) {
    for(unsigned stride=1;stride<16;stride*=2)
        for(unsigned i=0;i<16;++i) if(!(i&stride)) {
            const i64 a=v[i],b=v[i+stride];
            v[i]=a+b;v[i+stride]=a-b;
        }
}
// Portable exact 128-bit accumulator. For admitted frames, |error| < 2^36
// and 16 squared terms are below 2^76. All limb products fit unsigned 64.
using Limb=std::uint64_t;
struct Cost {
    Limb hi=0,lo=0;
    bool better(const Cost& b) const {return hi!=b.hi?hi<b.hi:lo<b.lo;}
    Cost plus_square(i64 delta) const {
        const Limb x=static_cast<Limb>(magnitude(delta));
        require(x<(Limb{1}<<36) && hi<(Limb{1}<<12),"path cost bounds");
        const Limb a=x&0xffffffffu,b=x>>32,cross=2*a*b;
        const Limb part=a*a, low=part+(cross<<32);
        return {hi+b*b+(cross>>32)+(low<part)+(lo+low<lo),lo+low};
    }
};
struct Edge {unsigned from,symbol;};
void trellis(const i64* input,Count bits,i64 scale,Count* dst) {
    const unsigned q=1u<<bits;
    Cost costs[2]{};
    Edge edges[16][2]{};
    for(unsigned j=0;j<16;++j) {
        Cost next[2]{};
        bool found[2]{};
        // Ascending predecessor then symbol, replace only on strict improvement.
        for(unsigned prev=j?0:1;prev<2;++prev) for(unsigned i=0;i<q;++i) {
            const unsigned end=i&1;
            const auto cost=costs[prev].plus_square(input[j]-(2*i64(i)-q+1+prev)*scale);
            if(!found[end] || cost.better(next[end])) {
                next[end]=cost; edges[j][end]={prev,i}; found[end]=true;
            }
        }
        costs[0]=next[0]; costs[1]=next[1];
    }
    unsigned state=costs[1].better(costs[0])?1:0;
    for(unsigned j=16;j-- >0;) {
        const Edge e=edges[j][state]; dst[j]=e.symbol; state=e.from;
    }
    require(state==1,"trellis origin");
}
void recover(const Byte* row,Count bits,i64 scale,Row& pred,Mel* output) {
    for(unsigned group=0;group<128;group+=16) {
        i64 block[16]{};
        unsigned state=1;
        for(unsigned i=0;i<16;++i) {
            const auto z=symbol(row,bits,group+i);
            block[i]=bits==10?(i64(z)-512)*scale:(2*i64(z)-(i64{1}<<bits)+1+state)*scale;
            state=z&1;
        }
        if(bits!=10) butterfly(block);
        for(unsigned i=0;i<16;++i) {
            const unsigned k=group+i;
            const i64 d=bits==10?block[i]:sign_at(i)*(block[i]/16);
            const Word w=qword(pred[k]+d);
            pred[k]=grid(w);
            if(output) (*output)[k]=w;
        }
    }
}
bool source_grid(const Frame& frame,Row& values) {
    for(unsigned j=0;j<128;++j) {
        const double v=frame[j];
        if(!std::isfinite(v) || v < -2.0 || v > 2.0) return false;
        const double q=v*static_cast<double>(unit);
        if(q!=std::trunc(q)) return false;
        values[j]=static_cast<i64>(q);
    }
    return true;
}
Encoded original(const std::vector<Frame>& input,Count seq) {
    Encoded output;output.seq=seq;
    output.raw.resize(input.size());
    std::memcpy(output.raw.data(),input.data(),input.size()*sizeof(Frame));
    return output;
}
}
PacketInfo inspect(const Byte* p,std::size_t len,std::uint64_t expected) {
    require(p && len>=48 && len<=max_record && len%16==0,"record extent");
    require(!std::memcmp(p,"MHA1",4) && p[4]==1 && p[7]==1,"MHA1 header");
    const Count bits=p[6],seq=read32(p+8),t=read16(p+12),n=read16(p+14);
    require(width(bits) && p[5]==(bits==10?2:1),"unsupported codec");
    require(expected<sequence_end && seq==expected,"packet gap or wrap");
    require(t>=1 && t<=32 && n<=t,"frame counts");
    require(read16(p+16)==16 && read16(p+18)==silence_word,"bitmap or silence");
    const Count scales=padded(n*2),start=48+scales,d=n*bits*16;
    require(read32(p+20)==scales && read32(p+24)==d && read32(p+28)==len &&
            len==start+padded(d),"packet sizes");
    const Count mask=read32(p+32);
    require(t==32 || (mask>>t)==0,"bitmap high bits");
    Count count=0;
    for(Count x=mask;x;x&=x-1) ++count;
    require(count==n,"bitmap count");
    for(Count j=36;j<48;++j) require(!p[j],"bitmap padding");
    for(Count j=48+2*n;j<start;++j) require(!p[j],"scale padding");
    for(Count j=start+d;j<len;++j) require(!p[j],"payload padding");
    for(Count j=0;j<n;++j) {
        require(scale_ok(read16(p+48+2*j),bits),"invalid scale");
        if(bits==10) for(Count i=0;i<128;++i)
            require(symbol(p+start+160*j,10,i)!=0,"reserved 10-bit code");
    }
    return {seq,t,n,bits,mask,start,d,static_cast<Count>(len)};
}
Encoded Encoder::encode(const std::vector<Frame>& input,Count bits) {
    const Count skips=input.size()>=32?0xffffffffu:(1u<<input.size())-1u;
    return encode(input,bits,skips,false);
}
Encoded Encoder::encode(const std::vector<Frame>& input,Count bits,Count proposed,bool require_fp32) {
    require(next_<sequence_end,"sequence exhausted");
    require(width(bits) && !input.empty() && input.size()<=32,"encoder arguments");
    const Count t=static_cast<Count>(input.size()), seq=static_cast<Count>(next_);
    require(t==32 || (proposed>>t)==0,"VAD extent");
    auto fallback=[&]() {auto raw=original(input,seq);++next_;return raw;};
    if(require_fp32) return fallback();
    Count mask=0,n=0;
    Row values{};
    for(Count j=0;j<t;++j) {
        if(!source_grid(input[j],values)) return fallback();
        const bool quiet=std::all_of(values.begin(),values.end(),[](i64 v){return v==grid(silence);});
        if(!quiet || !(proposed&(1u<<j))) {mask|=1u<<j; ++n;}
    }
    Encoded out; out.seq=seq;
    Byte* p=out.packet.data();
    const Count s=padded(n*2),d=n*bits*16;
    out.bytes=48+s+padded(d);
    std::memcpy(p,"MHA1",4); p[4]=1;p[5]=bits==10?2:1;p[6]=static_cast<Byte>(bits);p[7]=1;
    write32(p+8,seq);write16(p+12,t);write16(p+14,n);
    write16(p+16,16);write16(p+18,silence_word);
    write32(p+20,s);write32(p+24,d);write32(p+28,out.bytes);write32(p+32,mask);
    Row pred{}; pred.fill(grid(silence));
    Count rank=0;
    for(Count j=0;j<t;++j) {
        if(!(mask&(1u<<j))) {pred.fill(grid(silence));continue;}
        if(!source_grid(input[j],values)) return fallback();
        for(unsigned i=0;i<128;++i) values[i]-=pred[i];
        if(bits!=10) {
            for(unsigned i=0;i<128;++i) values[i]*=sign_at(i);
            for(unsigned start=0;start<128;start+=16) butterfly(values.data()+start);
        }
        i64 peak=0;
        for(i64 v:values) peak=std::max(peak,magnitude(v));
        const Word sw=choose_scale(peak,bits);
        if(!sw) return fallback();
        write16(p+48+2*rank,sw);
        const i64 a=grid(sw);
        std::array<Count,128> codes{};
        if(bits==10) {
            for(unsigned i=0;i<128;++i) {
                const auto x=values[i],q=(2*magnitude(x)+a)/(2*a);
                codes[i]=static_cast<Count>(512+(x<0?-q:q));
                require(codes[i]>0 && codes[i]<1024,"code bounds");
            }
        } else for(unsigned i=0;i<128;i+=16)
            trellis(values.data()+i,bits,a,codes.data()+i);
        Byte* row=p+48+s+16*bits*rank;
        for(unsigned i=0;i<128;++i) {
            const Count bit=i*bits,pos=bit/8,shift=bit%8,z=codes[i]<<shift;
            row[pos]|=static_cast<Byte>(z);
            if(shift+bits>8) row[pos+1]=static_cast<Byte>(z>>8);
        }
        recover(row,bits,a,pred,nullptr);
        ++rank;
    }
    inspect(p,out.bytes,next_); ++next_;return out;
}

namespace {
// For a fixed predecessor and successor, symbols are spaced four scale
// units apart. The nearest one dominates every other edge to that state.
// At a midpoint keep the smaller symbol, then the first predecessor.
void nearest_four(const i64* input,i64 scale,Count* dst) {
    Cost costs[2]{};
    Edge edges[16][2]{};
    for(unsigned j=0;j<16;++j) {
        Cost next[2]{};
        for(unsigned prev=j?0:1;prev<2;++prev) {
            for(unsigned end=0;end<2;++end) {
                const i64 x=input[j]+(15-i64(prev)-2*i64(end))*scale;
                const i64 q=std::clamp<i64>((x+2*scale-1)/(4*scale),0,7);
                const auto cost=costs[prev].plus_square(x-4*q*scale);
                if(!prev || !j || cost.better(next[end])) {
                    next[end]=cost;
                    edges[j][end]={prev,static_cast<unsigned>(2*q+end)};
                }
            }
        }
        costs[0]=next[0]; costs[1]=next[1];
    }
    unsigned state=costs[1].better(costs[0])?1:0;
    for(unsigned j=16;j-- >0;) {
        const auto e=edges[j][state];
        dst[j]=e.symbol; state=e.from;
    }
}

struct Trial {
    Row decoded{};
    std::array<Byte,160> payload{};
    Word scale=0;
    Limb error=0;
    i64 peak=0;
};

// Compare the actual BF16 reconstruction. A single frame has at most
// 128 * (4 * 2^26)^2 = 2^63 squared error in Q26 units.
void measure(Trial& r,const Row& input,const Row& pred,Count bits) {
    r.decoded=pred;
    recover(r.payload.data(),bits,grid(r.scale),r.decoded,nullptr);
    for(unsigned i=0;i<128;++i) {
        const i64 e=magnitude(input[i]-r.decoded[i]);
        r.error+=static_cast<Limb>(e*e);
        r.peak=std::max(r.peak,e);
    }
}
Cost sum_error(const Trial& a,const Trial& b) {
    const Limb low=a.error+b.error;
    return {low<a.error?1u:0u,low};
}
struct Options {Trial baseline,best;};

Options search_row(const Row& input,const Row& pred,Count bits) {
    const bool four=bits==4;
    Row diff{};
    for(unsigned i=0;i<128;++i)
        diff[i]=(input[i]-pred[i])*(four?sign_at(i):1);
    if(four) for(unsigned j=0;j<128;j+=16) butterfly(diff.data()+j);
    i64 peak=0;
    for(const auto x:diff) peak=std::max(peak,magnitude(x));
    const Word base=choose_scale(peak,bits);
    require(base!=0,"scale search baseline");
    const i64 denom=four?48:128;
    Options options{};
    Word last=0;
    for(unsigned step=0;step<=(four?48u:80u);++step) {
        Word sw=base;
        if(step) {
            const i64 num=grid(base)*((four?20:120)+i64(step));
            const i64 ceiling=(num+denom-1)/denom;
            // Reuse the original aligned, upward-rounded BF16 scale grid.
            sw=choose_scale(ceiling*(four?14:511),bits);
            if(!sw || sw==last || sw==base) continue;
        }
        last=sw;
        Trial candidate{};
        candidate.scale=sw;
        const i64 scale=grid(sw);
        std::array<Count,128> codes{};
        if(four) {
            for(unsigned j=0;j<128;j+=16)
                nearest_four(diff.data()+j,scale,codes.data()+j);
        } else {
            for(unsigned j=0;j<128;++j) {
                const i64 delta=diff[j];
                const i64 q=std::min<i64>(511,(2*magnitude(delta)+scale)/(2*scale));
                codes[j]=static_cast<Count>(512+(delta<0?-q:q));
            }
        }
        for(unsigned j=0;j<128;++j) {
            const Count bit=j*bits,shift=bit%8,z=codes[j]<<shift;
            candidate.payload[bit/8]|=static_cast<Byte>(z);
            if(shift+bits>8) candidate.payload[bit/8+1]=static_cast<Byte>(z>>8);
        }
        measure(candidate,input,pred,bits);
        if(!step) options.baseline=candidate;
        if(!step || candidate.error<options.best.error) options.best=candidate;
    }
    return options;
}
void refine(Encoded& out,const std::vector<Frame>& input,Count bits) {
    if(out.fallback() || input.size()!=2 || (bits!=4 && bits!=10)) return;
    const auto meta=inspect(out.packet.data(),out.bytes,out.seq);
    if(meta.active!=2) return;
    Row x{},y{},pred{};
    require(source_grid(input[0],x) && source_grid(input[1],y),"scale search grid");
    pred.fill(grid(silence));
    const auto first=search_row(x,pred,bits);
    const auto second=search_row(y,first.baseline.decoded,bits);
    const auto after=search_row(y,first.best.decoded,bits);
    const Trial* left=&first.baseline;
    const Trial* right=&second.baseline;
    const Count extent=16*bits;
    Byte* packet=out.packet.data();
    Byte* payload=packet+meta.payload_offset;
    // Independent baseline encoding protects the search against tie-rule drift.
    for(const auto* original:{left,right}) {
        const Count i=original==left?0u:1u;
        require(original->scale==read16(packet+48+2*i) &&
                !std::memcmp(payload+i*extent,original->payload.data(),extent),
                "scale search baseline mismatch");
    }
    const i64 limit=std::max(left->peak,right->peak);
    if(second.best.peak<=limit && second.best.error<right->error) right=&second.best;
    if(std::max(first.best.peak,after.best.peak)<=limit &&
       sum_error(first.best,after.best).better(sum_error(*left,*right))) {
        left=&first.best;
        right=&after.best;
    }
    write16(packet+48,left->scale);
    write16(packet+50,right->scale);
    std::memcpy(payload,left->payload.data(),extent);
    std::memcpy(payload+extent,right->payload.data(),extent);
    inspect(packet,out.bytes,out.seq);
}
} // namespace

Encoded Encoder::encode_search(const std::vector<Frame>& input,Count bits) {
    const Count skips=input.size()>=32?0xffffffffu:(1u<<input.size())-1u;
    return encode_search(input,bits,skips,false);
}
Encoded Encoder::encode_search(const std::vector<Frame>& input,Count bits,Count proposed,bool require_fp32) {
    require(next_<sequence_end,"sequence exhausted");
    Encoder transaction(static_cast<Count>(next_));
    auto out=transaction.encode(input,bits,proposed,require_fp32);
    refine(out,input,bits);
    next_=transaction.next();
    return out;
}

std::vector<Mel> Decoder::decode(const Byte* p,std::size_t len) {
    const auto meta=inspect(p,len,next_);
    std::vector<Mel> result(meta.frames);
    Row pred{};pred.fill(grid(silence));
    Count rank=0;
    for(Count i=0;i<meta.frames;++i) {
        if(!(meta.mask&(1u<<i))) {
            pred.fill(grid(silence));result[i].fill(silence_word);
        } else {
            recover(p+meta.payload_offset+rank*meta.bits*16,meta.bits,
                    grid(read16(p+48+rank*2)),pred,&result[i]);
            ++rank;
        }
    }
    ++next_;return result;
}
std::vector<Frame> Decoder::accept_raw(const Encoded& x) {
    require(next_<sequence_end && x.seq==next_ && x.bytes==0 &&
            !x.raw.empty() && x.raw.size()<=32,"raw fallback envelope");
    std::vector<Frame> out(x.raw.size());
    std::memcpy(out.data(),x.raw.data(),x.raw.size()*sizeof(Frame));
    ++next_;return out;
}
ConvInterval convolution_interval(Count total,Count start,Count frames,Count shift) {
    require(total>0 && total<=0x7ffffffdu && shift<=1 && frames>=1 && frames<=32 &&
            start<total && frames<=total-start,"convolution geometry");
    const Count finish=start+frames;
    // Interior output belongs to the packet with row 2*u+1-shift.
    const Count first=(start+shift)/2;
    const Count last=(finish+shift+(finish==total?1:0))/2;
    return {first,last-first};
}
} // namespace haro::audio

#include "haro/draft/harotap1.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>

namespace haro::draft::tap1 {
namespace {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
constexpr U64 max64=std::numeric_limits<U64>::max();
void require(bool b,const char* why) {if(!b) throw std::runtime_error(why);}
void nearest() {
    require(std::fegetround()==FE_TONEAREST,"FP32 rounding mode");
}
U64 sum(U64 a,U64 b) {require(b<=max64-a,"offset wrap");return a+b;}
U64 product(U64 a,U64 b) {require(!a || b<=max64/a,"size wrap");return a*b;}
void store32(Byte* p,U32 x) {
    for(unsigned j=0;j<4;++j) p[j]=static_cast<Byte>(x>>(8*j));
}
void store64(Byte* p,U64 x) {store32(p,static_cast<U32>(x));store32(p+4,static_cast<U32>(x>>32));}
U32 read32(const Byte* p) {return U32(p[0])|(U32(p[1])<<8)|(U32(p[2])<<16)|(U32(p[3])<<24);}
U32 word(float v) {U32 x;std::memcpy(&x,&v,4);return x;}
float fp(U32 x) {float v;std::memcpy(&v,&x,4);return v;}
void scale_ok(float s) {
    require(std::isfinite(s) && s>0 && double(s)<=double(std::numeric_limits<float>::max())/127.0,
            "invalid INT8 scale");
}
int round_int(float x) {
    const float a=std::fabs(x);
    if(a>=127.f) return x<0?-127:127;
    const int m=static_cast<int>(a);
    const float rem=a-static_cast<float>(m);
    const int q=m+(rem>0.5f || (rem==0.5f && (m&1)));
    return x<0?-q:q;
}
void encode_row(Encoding enc,const float* x,Byte* dst) {
    if(enc==Encoding::sint8) {
        for(U32 tap=0;tap<taps;++tap) {
            const auto* v=x+tap*width;
            float peak=0;
            for(U32 j=0;j<width;++j) {
                require(std::isfinite(v[j]),"nonfinite input");
                peak=std::max(peak,std::fabs(v[j]));
            }
            const float scale=peak==0?1.f:peak/127.f;
            scale_ok(scale);
            store32(dst+4*tap,word(scale));
            for(U32 j=0;j<width;++j)
                dst[20+tap*width+j]=static_cast<Byte>(round_int(v[j]/scale));
        }
    } else {
        for(U32 j=0;j<sites;++j) {
            require(std::isfinite(x[j]),"nonfinite input");
            const auto bits=word(x[j]);
            if(enc==Encoding::fp32) store32(dst+4*j,bits);
            else {
                const auto hi=(bits+0x7fffu+((bits>>16)&1))>>16;
                require((hi&0x7f80)!=0x7f80,"BF16 overflow");
                dst[2*j]=static_cast<Byte>(hi);dst[2*j+1]=static_cast<Byte>(hi>>8);
            }
        }
    }
}
void decode_row(Encoding enc,const Byte* src,float* dst) {
    if(enc==Encoding::sint8) {
        for(U32 t=0;t<taps;++t) {
            const auto scale=fp(read32(src+4*t));
            scale_ok(scale);
            for(U32 j=0;j<width;++j) {
                const U32 i=t*width+j;
                const int b=src[20+i];
                require(b!=128,"reserved INT8");
                if(dst) dst[i]=static_cast<float>(b>127?b-256:b)*scale;
            }
        }
    } else for(U32 i=0;i<sites;++i) {
        const U32 w=enc==Encoding::fp32?read32(src+4*i):
            (U32(src[2*i])<<16)|(U32(src[2*i+1])<<24);
        require((w&0x7f800000u)!=0x7f800000u,"nonfinite body");
        if(dst) dst[i]=fp(w);
    }
}
Bytes blank(const Ticket& t,const Layout& l) {
    Bytes buf(static_cast<std::size_t>(l.file_bytes),0);
    const auto h=header(t,l.encoding);
    std::copy(h.begin(),h.end(),buf.begin());
    return buf;
}
bool same(const Descriptor& a,const Descriptor& b) {
    return a.source==b.source && a.private_gen==b.private_gen && a.encoding==b.encoding &&
           a.serial==b.serial && a.slot==b.slot && a.first==b.first && a.rows==b.rows &&
           a.stride==b.stride;
}
}
bool operator==(const Ticket& a,const Ticket& b) noexcept {
    return a.owner==b.owner && a.snapshot_gen==b.snapshot_gen && a.model_rev==b.model_rev &&
           a.pending_anchor_pos==b.pending_anchor_pos && a.tap_layer_ids==b.tap_layer_ids &&
           a.pending_anchor_id==b.pending_anchor_id && a.sampler_pos==b.sampler_pos &&
           a.adapter_rev==b.adapter_rev && a.layout_gen==b.layout_gen;
}
Layout layout(const Ticket& t,Encoding e) {
    require(t.owner && t.snapshot_gen && t.model_rev && t.layout_gen &&
            t.snapshot_gen<max64 && t.layout_gen<max64,"missing or exhausted owner identity");
    require(t.pending_anchor_id<vocabulary,"anchor id");
    for(unsigned i=0;i<taps;++i) {
        const auto layer=t.tap_layer_ids[i];
        require(layer<40,"tap layer");
        for(unsigned j=0;j<i;++j) require(layer!=t.tap_layer_ids[j],"duplicate tap");
    }
    // Check capacity for anchor, seven proposals and the pending boundary.
    (void)sum(t.pending_anchor_pos,9);
    (void)sum(t.sampler_pos,8);
    U32 stride=0;
    switch(e) {
    case Encoding::sint8: stride=10260;break;
    case Encoding::bf16: stride=20480;break;
    case Encoding::fp32: stride=40960;break;
    default: throw std::runtime_error("unknown encoding");
    }
    const auto n=static_cast<U32>(std::min<U64>(t.pending_anchor_pos,window));
    const auto body=product(n,stride);
    const auto padded=sum(sum(256,body),255)&~U64(255);
    require(padded<=std::numeric_limits<std::size_t>::max(),"file too large");
    return {t.pending_anchor_pos-n,body,padded,n,stride,e};
}
Header header(const Ticket& t,Encoding e) {
    const auto l=layout(t,e);
    Header h{};
    Byte* p=h.data();
    std::memcpy(p,"HAROTAP1",8);
    store32(p+8,1);store32(p+12,static_cast<U32>(e));
    store64(p+16,t.owner);store64(p+24,t.snapshot_gen);store64(p+32,t.model_rev);
    store64(p+40,l.first);store64(p+48,t.pending_anchor_pos);
    store32(p+56,l.count);store32(p+60,taps);store32(p+64,width);
    store32(p+68,l.row_stride);store64(p+72,l.body_bytes);
    for(U32 i=0;i<taps;++i) store32(p+80+4*i,t.tap_layer_ids[i]);
    store32(p+100,t.pending_anchor_id);store64(p+104,t.sampler_pos);
    store64(p+112,t.adapter_rev);store64(p+120,t.layout_gen);
    return h;
}
Sidecar::Sidecar(Ticket t,Layout l,Bytes data):ticket_(t),layout_(l),data_(std::move(data)) {}
Sidecar Sidecar::pack(const Ticket& t,Encoding e,const float* x,std::size_t length) {
    nearest();
    const auto l=layout(t,e);
    require(length==product(l.count,sites) && (x || !length),"tap extent");
    auto buf=blank(t,l);
    for(U32 j=0;j<l.count;++j) encode_row(e,x+j*sites,buf.data()+256+j*l.row_stride);
    return {t,l,std::move(buf)};
}
Sidecar Sidecar::pack_ring(const Ticket& t,Encoding e,const Ring& r) {
    nearest();
    const auto l=layout(t,e);
    require(r.slot_count==ring_rows && r.length==ring_rows*sites && r.words && r.absolute_ids,"tap ring");
    auto buf=blank(t,l);
    for(U32 i=0;i<l.count;++i) {
        const U64 pos=l.first+i;
        const U32 slot=static_cast<U32>(pos%ring_rows);
        require(r.absolute_ids[slot]==pos,"recycled tap slot");
        encode_row(e,r.words+slot*sites,buf.data()+256+i*l.row_stride);
    }
    return {t,l,std::move(buf)};
}
Sidecar Sidecar::parse(const Ticket& t,Encoding e,Bytes bytes,bool trusted) {
    require(trusted,"untrusted sidecar");
    const auto l=layout(t,e);
    const auto h=header(t,e);
    // Never use untrusted geometry for addressing or allocation.
    require(bytes.size()==l.file_bytes && std::equal(h.begin(),h.end(),bytes.begin()),"header or extent");
    for(U32 i=0;i<l.count;++i) decode_row(e,bytes.data()+256+i*l.row_stride,nullptr);
    for(U64 i=256+l.body_bytes;i<l.file_bytes;++i) require(bytes[i]==0,"nonzero file padding");
    return {t,l,std::move(bytes)};
}
Sidecar Sidecar::read(const Ticket& t,Encoding e,std::istream& in,bool trusted) {
    require(trusted,"untrusted stream");
    auto bytes=blank(t,layout(t,e));
    require(bool(in.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()))),
            "short read");
    require(in.peek()==std::char_traits<char>::eof() && !in.bad(),"trailing bytes or I/O failure");
    return parse(t,e,std::move(bytes),trusted);
}
void Sidecar::write(std::ostream& out) const {
    require(data_.size()==layout_.file_bytes,"invalidated sidecar");
    require(bool(out.write(reinterpret_cast<const char*>(data_.data()),
                          static_cast<std::streamsize>(data_.size()))),"write failed");
}
std::vector<float> Sidecar::unpack(const Ticket& t) const {
    nearest();
    require(t==ticket_ && data_.size()==layout_.file_bytes,"stale owner or sidecar");
    std::vector<float> fp32(layout_.count*sites);
    for(U32 i=0;i<layout_.count;++i)
        decode_row(layout_.encoding,data_.data()+256+i*layout_.row_stride,fp32.data()+i*sites);
    return fp32;
}
void Sidecar::upload(const Ticket& t,U64 gen,Transfer& backend) const {
    require(t==ticket_ && data_.size()==layout_.file_bytes && gen && gen<max64 &&
            gen!=t.snapshot_gen && gen!=t.snapshot_gen+1,"invalid private generation");
    Descriptor active[2]{};
    bool occupied[2]{};
    auto wait=[&](U32 slot) {
        if(!occupied[slot]) return;
        const auto event=backend.wait(slot);
        require(event.complete && same(event.transfer,active[slot]),"wrong or incomplete transfer");
        occupied[slot]=false;
    };
    try {
        require(backend.begin(t,gen,layout_.count),"private allocation");
        for(U32 i=0,k=0;i<layout_.count;i+=chunk_rows,++k) {
            const U32 slot=k%2;
            wait(slot);
            active[slot]={t,gen,layout_.encoding,k,slot,i,std::min(chunk_rows,layout_.count-i),layout_.row_stride};
            require(backend.submit(active[slot],data_.data()+256+i*layout_.row_stride),"copy failed");
            occupied[slot]=true;
        }
        wait(0);wait(1);
        require(backend.seal_private(),"private conversion failure");
    } catch(...) {
        backend.abort_and_drain();throw;
    }
}
} // namespace haro::draft::tap1

// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/mih5_v2.hpp"
#include <vector>


namespace haro::kernels::mih5::v4 {
// All offsets count 32-bit words. The wide producer consumes two K128s
// before releasing one raw K256. The B panel always has two slots.
template<int Q> struct Panels {
    static_assert(Q==8 || Q==16 || Q==32,"supported hit widths");
    static constexpr int rows=Q==32 ? 32 : 64, span=Q==32 ? 128 : 256;
    static constexpr int raw=rows*20, slots=Q==32 ? 1 : 2;
    static constexpr int b=slots*raw, stride=Q*(span/2);
    static constexpr int a=b+2*stride, book=a+(Q==32 ? 2048 : 0);
    static constexpr int words=book+32;
    static_assert(words<=28*256,"per-block shared memory budget");
};
// K256 raw weights stay uint4 aligned even for three and five planes.
// K128 activations ping-pong until the residual yields to the rank epilogue.
template<int Q,int Slots> struct Compact {
    static_assert((Q==8 && (Slots==1 || Slots==2)) || (Q==16 && Slots==1));
    static constexpr int rows=64, raw=1280, slots=Slots, span=128;
    static constexpr int b=slots*raw, stride=64*Q, book=b+2*stride;
    static constexpr int stage=book+32, epilogue=68*Q+32*65+32*Q+Q;
    static constexpr int words=stage>epilogue ? stage : epilogue;
    static_assert(words*4<=15872 && (stride%4)==0);
};
static_assert(Compact<8,2>::words*4==14464 && Compact<8,1>::words*4==11552 &&
              Compact<16,1>::words*4==14784);
constexpr int gu_cap(int sms,int ordinary,int per_sm) {
    return per_sm ? sms*per_sm : ordinary;
}
struct Options {
    int requested, batch;
    bool fast_k16, fast_rank, tc32, async;
    bool compact=false;
    int raw_slots=2, workers_per_sm=0;
    bool scale=false;
    constexpr unsigned key() const {
        return unsigned(batch/8) | (unsigned(fast_k16)<<2) | (unsigned(fast_rank)<<3)
             | (unsigned(tc32)<<4) | (unsigned(async)<<5)
             | (unsigned(compact)<<6) | (unsigned(raw_slots==1)<<7)
             | (unsigned(workers_per_sm)<<8) | (unsigned(scale)<<12);
    }
    constexpr bool project() const { return fast_k16 || fast_rank || async || compact; }
};
inline const Options& options() {
    static const Options opt=[] {
        auto eq=[](const char* k,const char* value) {
#if defined(_MSC_VER)
            char buf[8]{};
            size_t n=0;
            return ::getenv_s(&n,buf,sizeof buf,k)==0 && n && !std::strcmp(buf,value);
#else
            const char* v=std::getenv(k);
            return v && !std::strcmp(v,value);
#endif
        };
        const bool gate=eq("HARO_MIH5_V3_APPROX","1");
        const auto* batch="HARO_MIH5_V4_BATCH";
        const int request=eq(batch,"8") ? 8 : eq(batch,"16") ? 16 : 0;
        const auto* workers="HARO_MIH5_V4_WORKERS_PER_SM";
        const int count=!gate ? 0 : eq(workers,"3") ? 3 : eq(workers,"4") ? 4 :
                        eq(workers,"5") ? 5 : eq(workers,"6") ? 6 : eq(workers,"8") ? 8 : 0;
        return Options{request,gate ? request : 0,gate && eq("HARO_MIH5_V4_FAST_K16","1"),
            gate && eq("HARO_MIH5_V4_FAST_RANK","1"),
            gate && (eq("HARO_MIH5_V4_PF_TC32","1") || eq("HARO_MIH5_V3_PF_TILE","32")),
            gate && eq("HARO_MIH5_V4_ASYNC","1"),
                       gate && eq("HARO_MIH5_V4_COMPACT_SMEM","1"),
                       gate && eq("HARO_MIH5_V4_RAW_SLOTS","1") ? 1 : 2,count,gate && eq("HARO_MIH5_V42_SCALE","1")};
    }();
    return opt;
}
// S counts physical verifier rows. Slot count is never a proxy for S.
constexpr bool eligible(int mode,int rows,int pitch,bool resident,bool sync,bool dense,
                        bool solo_device,bool stable) {
    return (mode==8 || mode==16) && rows>=1 && rows<=v2::batch_rows && rows<=pitch &&
           resident && sync && dense && solo_device && stable;
}
constexpr int bin(int n) { return n<=8 ? 0 : n<=16 ? 1 : 2; }
} // namespace haro::kernels::mih5::v4

namespace haro::kernels::mih5::v3 {
using v2::Header;
using v2::Segment;
using v2::Routes;
enum Schedule : int { exact=0, thin=2, tc8=8, hybrid=10, tc16=16 };

struct Options {
    bool approx, mma, half2, pf;
    int stripe,tile;
    bool scaled=false;
    constexpr int decode() const {
        if (approx && half2 && scaled) return tc8;
        return approx ? (mma ? (half2 ? hybrid : tc8) : (half2 ? thin : exact)) : exact;
    }
    constexpr bool prefill() const { return approx && pf; }
    constexpr unsigned key() const {
        return unsigned(decode()) | (prefill() ? 32u | (unsigned(tile)<<6) | (unsigned(stripe)<<11) : 0u);
    }
};
inline const Options& options() {
    static const Options o=[] {
        auto eq=[](const char* k,const char* value) {
#if defined(_MSC_VER)
            char buf[8]{};
            size_t n=0;
            return ::getenv_s(&n,buf,sizeof buf,k)==0 && n && !std::strcmp(buf,value);
#else
            const char* v=std::getenv(k);
            return v && !std::strcmp(v,value);
#endif
        };
        const char* s="HARO_MIH5_V3_PF_STRIPE";
        return Options{eq("HARO_MIH5_V3_APPROX","1"),eq("HARO_MIH5_V3_MMA_DECODE","1"),
            eq("HARO_MIH5_V3_THIN_H2","1"),eq("HARO_MIH5_V3_MMA_PREFILL","1") || v4::options().tc32,
            eq(s,"2048") ? 2048 : eq(s,"192") ? 192 : 1024,
            v4::options().tc32 ? 32 : eq("HARO_MIH5_V3_PF_TILE","8") ? 8 : 16,v4::options().scale};
    }();
    return o;
}
inline bool plan_decode() { return options().mma || options().half2 || v2::options().decode; }
inline bool canonical() { return options().pf || v2::options().canonical; }

constexpr size_t stripe_bytes(size_t n,bool owners=false,bool scaled=false) {
    return 16+n*8*(24+128+1152+4*owners)+(4096+36*scaled)*n;
}
constexpr size_t output_bytes(size_t n) { return n*8*8192; }
constexpr size_t decode_bytes(size_t n,unsigned k,bool scaled=false) {
    return 31+n*8*(16+1152)+n*(4096+128*k+36*scaled);
}
static_assert(decode_bytes(1,16)<=scratch_bytes(8) && decode_bytes(v2::batch_rows,16)<=scratch_bytes(8*v2::batch_rows));
static_assert(decode_bytes(64,16,true)==993567 && decode_bytes(64,16,true)<=scratch_bytes(512));
static_assert(stripe_bytes(2048,true,true)==29892624);
constexpr int admit(int request,int64_t tokens,int64_t hits,size_t available,bool owners=false,bool scaled=false) {
    for (int n : {2048,1024,192})
        if (n<=request && tokens>=n && hits>=8*n && stripe_bytes(n,owners,scaled)<=available) return n;
    // A small engine arena may hold fewer than 192 rows even for a full prompt.
    if (tokens<1 || hits<8) return 0;
    const int max_tail=int(tokens<192 ? tokens : 192);
    const int tail=int(hits/8<max_tail ? hits/8 : max_tail);
    return stripe_bytes(tail,owners,scaled)<=available ? tail : 0;
}

// A packed, independently sized upload. Low 16 bits of src hold stripe-local
// token ID. Bits 16..23 hold the expert, so activation never searches segments.
struct Stripe {
    std::vector<int32_t> blob;
    int hits=0,groups=0,wide=0;
    int bins[3]{}, padded=0;
    int32_t* src() { return blob.data()+4; }
    int32_t* slot() { return src()+hits; }
    Segment segment(int j) const {
        Segment s{};
        std::memcpy(&s,blob.data()+4+2*hits+4*j,sizeof s);
        return s;
    }
    size_t upload_bytes() const { return 16+8*size_t(hits)+16*size_t(groups); }
    bool build(const int32_t* ids,int64_t tokens,int tile) {
        hits=groups=wide=padded=0;
        bins[0]=bins[1]=bins[2]=0;
        if (!ids || tokens<1 || tokens>2048 || (tile!=8 && tile!=16 && tile!=32)) return false;
        int count[256]{},next[256];
        for (int h=0;h<tokens*8;++h) {
            const int e=ids[h];
            if (unsigned(e)>=256) return false;
            for (int j=h&~7;j<h;++j) if (ids[j]==e) return false;
            ++count[e];
        }
        hits=int(tokens)*8;
        blob.resize(4+6*hits);
        int end=0;
        for (int e=0;e<256;++e) {
            next[e]=end;
            end+=count[e];
            for (int a=next[e];a<end;a+=tile) {
                const int valid=end-a<tile ? end-a : tile;
                wide+=valid>8;
                ++bins[v4::bin(valid)];
                padded+=(8<<v4::bin(valid))-valid;
                const Segment s{e,a,valid,0};
                std::memcpy(blob.data()+4+2*hits+4*groups,&s,sizeof s);
                ++groups;
            }
        }
        for (int h=0;h<hits;++h) {
            const int j=next[ids[h]]++;
            src()[j]=(ids[h]<<16)|(h/8);
            slot()[h]=j;
        }
        // Reorder descriptors only. Hit arrays stay in stable expert order.
        if (tile==32) {
            std::vector<Segment> ordered(groups);
            int at[3]={0,bins[0],bins[0]+bins[1]};
            for (int j=0;j<groups;++j) {
                const auto seg=segment(j);
                ordered[at[v4::bin(seg.count)]++]=seg;
            }
            std::memcpy(blob.data()+4+2*hits,ordered.data(),groups*sizeof(Segment));
        }
        // Same four words as Header. No global arrival counter.
        const Header header{unsigned(groups),0,0,unsigned(hits)};
        std::memcpy(blob.data(),&header,sizeof header);
        return true;
    }
};
inline const int32_t* inverse(const void* dev,int hits) {
    return reinterpret_cast<const int32_t*>(static_cast<const Header*>(dev)+1)+hits;
}
int decode(LayerView,Routes,int,const float*,void*,size_t,float*,void*,int,int,uint32_t* trace=nullptr,
           int gu_workers=0,bool reference_layout=false,bool unscaled_control=false);
int prefill(LayerView,const Stripe&,void*,size_t,const float*,float*,void*,int,bool reference_layout=false,bool unscaled_control=false);
// Isolated device probe for the offline checker. Contiguous rows of 64 codes.
int probe_basis(LayerView,const float* x,float* result,void* stream);
int probe(const uint32_t* words,int bits,const float* c,const float* z,uint32_t* ids,
          float* result,void* stream,bool grouped=false);
} // namespace haro::kernels::mih5::v3

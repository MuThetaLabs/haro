// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/mih5_v3.hpp"
#include "mih5_v3_reference.hpp"
#include <cstdio>
#include <algorithm>
#include <string>
#include <utility>

namespace {
using namespace haro::kernels::mih5;
namespace m=haro::mih5;
void check(bool x) { if (!x) throw std::runtime_error("MIH5 v4 invariant"); }
uint32_t rnd() {
    static uint32_t state=312431u;
    return state=1664525u*state+1013904223u;
}
void batch(int n) {
    constexpr int pitch=64;
    const uint32_t nonce=v2::max_nonce;
    for (int tile:{8,16}) {
        check(v4::eligible(tile,n,pitch,true,true,true,true,true));
        for (int mask=0;mask<31;++mask)
            check(!v4::eligible(tile,n,pitch,mask&1,mask&2,mask&4,mask&8,mask&16));
        for (int invalid:{0,65}) check(!v4::eligible(tile,invalid,pitch,true,true,true,true,true));
        check(!v4::eligible(tile,n,n-1,true,true,true,true,true));
        for (int period:{1,3,32}) {
            std::vector<int32_t> ids(8*n);
            v2::Flight f{nonce,nonce*41u,0,0,0,0,0,0};
            for (unsigned layer=0;layer<40;++layer) {
                check(f.next==nonce*41u+layer);
                for (int d=0;d<8*n;++d) ids[d]=(8*((d/8)%period)+5*(d%8)+layer)%256;
                v3::Stripe stripe;
                check(stripe.build(ids.data(),n,tile));
                int plan[4+3*pitch*8+1];
                std::fill_n(plan,4+3*pitch*8+1,-1);
                plan[4]=0;
                int *start=plan+4,*dst=start+8*pitch+1,*tok=dst+8*pitch;
                std::vector<int> scattered(8*n,-1);
                for (int d=0;d<8*n;++d) {
                    dst[stripe.slot()[d]]=d;
                    tok[stripe.slot()[d]]=d/8;
                }
                int groups=0, at=0;
                for (int a=0;a<8*n;) {
                    int b=a+1;
                    while (b<8*n && ids[dst[b]]==ids[dst[a]]) ++b;
                    start[++groups]=b;
                    const int width=v2::segment_width(tile,b-a);
                    for (int h=a;h<b;h+=width) {
                        const int count=std::min(width,b-h);
                        const auto seg=stripe.segment(at++);
                        check(seg.first==h && seg.count==count && seg.group==ids[dst[h]]);
                        ++f.segments;
                        if (count>8) { f.mask|=2; ++f.tc16; }
                        else { f.mask|=1; ++f.tc8; }
                        f.hits+=count; f.padded+=(count>8 ? 16 : 8)-count;
                        for (int i=h;i<h+count;++i)
                            scattered[dst[i]]=tok[i]*256+seg.group;
                    }
                    a=b;
                }
                check(at==stripe.groups && start[groups]==8*n);
                if (n<pitch) check(dst[8*n]==-1 && tok[8*n]==-1);
                for (int d=0;d<8*n;++d) check(scattered[d]==(d/8)*256+ids[d]);
                check(!v2::completed(f,nonce,n,tile,0));
                ++f.next;
            }
            check(v2::completed(f,nonce,n,tile,0));
            check(!v2::completed(f,nonce-1,n,tile,0) && !v2::completed(f,nonce,n,tile,8));
            check(!v2::completed(f,0,n,tile,0) && !v2::completed(f,nonce+1,n,tile,0));
            auto bad=f; --bad.next; check(!v2::completed(bad,nonce,n,tile,0));
            bad=f; ++bad.padded; check(!v2::completed(bad,nonce,n,tile,0));
            bad=f; --bad.hits; check(!v2::completed(bad,nonce,n,tile,0));
            if (f.tc16) check(!v2::completed(f,nonce,n,8,0));
        }
    }
}

// Replay the shared bitmap with a separate hit permutation and expert ID list.
// Moving "used" back to word eight must reproduce the S=33 collision.
bool bitmap(int n,int groups,int used,int fault=0) {
    using L=v2::PlanLayout;
    if (!L::valid(8*n,groups)) return false;
    uint32_t work[L::offsets+256];
    std::fill_n(work,L::offsets+256,~0u);
    std::fill_n(work,L::offsets,0u);
    auto mark=[&](int off,int bit) {
        uint32_t& w=work[off+bit/32];
        const uint32_t mask=1u<<(bit%32);
        const bool fresh=!(w&mask);
        w|=mask;
        return fresh;
    };
    for (int g=0;g<groups;++g) {
        const int e=(fault==1 && g==1) ? 0 : g;
        if (!mark(used,e)) return false;
        for (int d=g;d<8*n;d+=groups) {
            const int dest=(fault==2 && d==8*n-1) ? 0 : d;
            const int tok=(fault==3 && d==0) ? 1 : d/8;
            if (tok!=dest/8 || !mark(0,dest)) return false;
        }
        work[L::offsets+g]=g;
    }
    return work[L::invalid]==0 && work[L::offsets+groups-1]==unsigned(groups-1);
}
void sweep() {
    using L=v2::PlanLayout;
    static_assert(L::used==16 && L::invalid==24 && L::offsets==25);
    for (int hits:{-8,0,7,9,511,513,520}) check(!L::valid(hits,1));
    for (int groups:{-1,0,257,512}) check(!L::valid(512,groups));
    check(!L::valid(8,9) && L::valid(512,256));
    check(bitmap(32,8,8) && !bitmap(33,8,8) && bitmap(33,8,L::used));
    for (int n=1;n<=64;++n) {
        batch(n);
        for (int groups:{8,std::min(8*n,256)}) {
            check(bitmap(n,groups,L::used));
            for (int fault:{1,2,3}) check(!bitmap(n,groups,L::used,fault));
        }
        check(v4::eligible(16,n,48,true,true,true,true,true)==(n<=48));
        for (int pitch=n;pitch<=64;++pitch) {
            const int hits=8*n, capacity=8*pitch;
            check(v4::eligible(8,n,pitch,true,true,true,true,true));
            check(!v4::eligible(8,n,pitch,true,true,false,true,true)); // sparse or wrong top-k
            // Match the device plan pitch. Only the first hits entries
            // within each field may change, including the final sentinel.
            std::vector<int> pl(8*capacity+40,-1);
            const int ptr=6+3*capacity;
            int* start=pl.data()+4;
            int* dst=start+1+capacity;
            int* tok=dst+capacity;
            std::fill_n(start,std::min(256,hits)+1,0);
            for (int d=0;d<hits;++d) {
                dst[d]=(d+1)%hits;
                tok[d]=dst[d]/8;
            }
            check(pl[ptr-1]==-1 && pl[ptr]==-1);
            for (int d=hits;d<capacity;++d) check(dst[d]==-1 && tok[d]==-1);
            for (int k:{8,16}) check(v3::decode_bytes(n,k)<=scratch_bytes(capacity));
        }
    }
    int buf[32]{};
    check(v2::disjoint(buf,64,buf+16,64) && !v2::disjoint(buf,64,buf+15,64));
    for (int w:{0,3,4,5,6,8}) check(v4::gu_cap(188,564,w)==(w ? 188*w : 564));
    // Model the host's claim after all 40 layer generations complete.
    const v2::Flight done{9,9*41+40,1,960,960,0,0,7680};
    int state=2;
    auto claim=[&](unsigned epoch,unsigned nonce,unsigned status) {
        if (epoch!=7 || state!=2 || !v2::completed(done,nonce,24,8,status)) return false;
        state=3;
        return true;
    };
    check(!claim(8,9,0) && !claim(7,8,0) && !claim(7,9,2));
    check(claim(7,9,0) && !claim(7,9,0));
}
template<int Q,int Slots> void compact() {
    using L=v4::Compact<Q,Slots>;
    static_assert(L::b==1280*Slots && L::stride==64*Q && L::book==L::b+128*Q);
    static_assert(L::stage==L::book+32 && L::epilogue==2080+101*Q);
    static_assert(L::words*4==(Q==16 ? 14784 : Slots==2 ? 14464 : 11552));
    // Track every raw uint4, every 32-bit pair in an LDSM panel, inactive
    // lanes, and the book while the next K128 transfer is in flight.
    for (int n:{512,2048}) for (int bits=2;bits<=5;++bits) for (int live=1;live<=Q;++live) {
        std::vector<int> sm(L::words,-1);
        std::fill_n(sm.data()+L::book,32,-2);
        auto raw=[&](int tile) {
            for (int i=0;i<64*bits;++i) {
                int r=i%64;
                int base=(tile%Slots)*L::raw+(r/16)*320+64*(i/64)+4*(r%16);
                for (int j=0;j<4;++j) sm[base+j]=tile*2048+r*20+4*(i/64)+j;
            }
        };
        auto operand=[&](int u) {
            int* panel=sm.data()+L::b+(u%2)*L::stride;
            for (int i=0;i<16*Q;++i) {
                const int h=(i%(2*Q))/16*8+(i&7);
                for (int j=0;j<4;++j)
                    panel[4*i+j]=h<live ? 1+h*1024+64*u+8*(i/(2*Q))+4*((i>>3)&1)+j : 0;
            }
        };
        raw(0); operand(0);
        for (int u=0;u<n/128;++u) {
            bool next=u+1<n/128;
            if (next) operand(u+1);
            if (Slots==2 && next && (u&1)) raw((u+1)/2);
            for (int half=0;half<2;++half) {
                for (int r=0;r<64;++r) for (int plane=0;plane<bits;++plane) {
                    int idx=(u%2*2+half)*bits+plane;
                    int at=((u/2)%Slots)*L::raw+320*(r/16)+64*(idx/4)+4*(r%16)+idx%4;
                    check(sm[at]==(u/2)*2048+20*r+idx);
                }
                for (int k=0;k<4;++k) for (int f=0;f<Q/4;++f) for (int lane=0;lane<32;++lane) {
                    int h=8*(f/2)+lane/4;
                    int at=L::b+(u%2)*L::stride+half*32*Q+8*Q*k+4*(8*f+lane/4)+lane%4;
                    check(sm[at]==(h<live ? 1+1024*h+64*u+32*half+8*k+4*(f%2)+lane%4 : 0));
                }
            }
            if (Slots==1 && next && (u&1)) raw((u+1)/2);
            for (int i=0;i<32;++i) check(sm[L::book+i]==-2);
        }
    }
}
void stripe(int n) {
    check(v3::stripe_bytes(n,true)==v3::stripe_bytes(n)+size_t(n)*32);
    for (int period:{1,2,7,31,256}) {
        v3::Stripe plan;
        std::vector<int32_t> ids(8*n);
        for (int d=0;d<8*n;++d) ids[d]=((d/8)%period+5*(d%8))%256;
        check(plan.build(ids.data(),n,32));
        int bins[3]{},pad=0,last=-1;
        std::vector<int> seen(n*8);
        for (int i=0;i<plan.groups;++i) {
            const auto seg=plan.segment(i);
            check(seg.count>0 && seg.count<=32 && seg.first>=0 && seg.first+seg.count<=8*n);
            int bin=v4::bin(seg.count);
            check(bin>=last);
            ++bins[bin]; last=bin; pad+=(8<<bin)-seg.count;
            for (int a=seg.first;a<seg.first+seg.count;++a) {
                check(!seen[a]++ && (plan.src()[a]>>16)==seg.group);
                if (a>seg.first) check(plan.src()[a]>plan.src()[a-1]);
            }
        }
        check(pad==plan.padded && bins[1]+bins[2]==plan.wide);
        for (int i=0;i<3;++i) check(bins[i]==plan.bins[i]);
        for (int d=0;d<8*n;++d) {
            const int h=plan.slot()[d], t=d/8;
            check(seen[h]==1 && plan.src()[h]==((ids[d]<<16)|t));
            for (int k:{8,16}) {
                auto cluster=[&](int e){ return ((e*7+11)/3)%k; };
                int first=8*t;
                while (cluster(ids[first])!=cluster(ids[d])) ++first;
                int owner=-1;
                for (int slot=0;slot<8;++slot) {
                    int other=plan.slot()[8*t+slot];
                    if (owner<0 && cluster(plan.src()[other]>>16)==cluster(plan.src()[h]>>16))
                        owner=other;
                }
                check(owner==plan.slot()[first] && first<=d);
            }
        }
        ids[1]=ids[0]; check(!plan.build(ids.data(),n,32));
        ids[1]=256; check(!plan.build(ids.data(),n,32));
    }
    check(v3::admit(2048,2048,8*2048,v3::stripe_bytes(2048,true)-1,true)==1024);
    check(v3::admit(1024,1024,8192,v3::stripe_bytes(1024,true)-1,true)==192);
}

// Model the address-provider lanes independently of the consumer lanes.
// Each word labels an adjacent pair of half operands.
template<int q> void panel_layout() {
    using L=v4::Panels<q>;
    constexpr int span=L::span;
    check(L::words==(q==32 ? 6816 : 2592+256*q));
    check(L::b==(q==32 ? 640 : 2560));
    check(L::a==L::b+q*span && L::book+32==L::words);
    check(L::book-L::a==(q==32 ? 2048 : 0));
    for (int live=1;live<=q;++live) {
        std::vector<int> ring(L::words,-1);
        int uses[2]={-2,-2};
        for (int step=0;step<2048/span;++step) {
            const int tile=step/(256/span);
            int* raw=ring.data()+(tile%L::slots)*L::raw;
            if (q!=32 || !(step&1)) std::fill_n(raw,L::raw,tile);
            int* dst=ring.data()+L::b+(step&1)*L::stride;
            check(dst>=raw+L::raw && dst+q*span/2<=ring.data()+L::a);
            check(uses[step&1]<step-1);
            uses[step&1]=step;
            for (int i=0;i<q*span/8;++i) {
                int h=(i%(2*q))/16*8+(i&7), half=(i>>3)&1;
                for (int t=0;t<4;++t)
                    dst[4*i+t]=h<live ? h*1024+step*span/2+(i/(2*q))*8+4*half+t : -1;
            }
            for (int i=0;i<L::raw;++i) check(raw[i]==tile);
            for (int i=L::a;i<L::words;++i) check(ring[i]==-1);
            for (int k=0;k<span/16;++k) for (int w=0;w<(q==32 ? 2 : 1);++w)
                for (int lane=0;lane<32;++lane) for (int f=0;f<(q==8 ? 2 : 4);++f) {
                    int addrLane=8*f+lane/4;
                    int h=w*16+8*(f/2)+lane/4;
                    int addr=k*q*8+128*w+4*addrLane+lane%4;
                    check(ring[L::b+(step&1)*L::stride+addr]==(h<live ? h*1024+step*span/2+8*k+(f%2)*4+lane%4 : -1));
                }
        }
    }
}

// Replay the first TC32 panel handoff with half-NaN poison in untouched
// words. Check both the live B reads and A while the next B copy runs.
void tc32_handoff() {
    using L=v4::Panels<32>;
    constexpr uint32_t poison=0x7e007e00u, one=0x3c003c00u, two=0x40004000u;
    auto replay=[&](int producer,int consumer) {
        std::vector<uint32_t> sm(L::words,poison);
        std::fill_n(sm.data(),L::raw,0u);
        std::fill_n(sm.data()+producer,L::stride,one);
        std::fill_n(sm.data()+L::a,2048,one);
        std::fill_n(sm.data()+producer+L::stride,L::stride,two);
        int holes=0,clobbered=0;
        for (int i=0;i<L::stride;++i) {
            holes+=sm[consumer+i]==poison;
            clobbered+=sm[L::a+i]!=one;
        }
        return std::make_pair(holes,clobbered);
    };
    check(L::stride==2048 && L::a==4736 && L::raw==640 && L::words==6816);
    check(replay(2*L::raw,L::raw)==std::make_pair(640,640));
    check(replay(L::b,L::raw)==std::make_pair(0,0));
}

void panel(int q) {
    if (q==8) panel_layout<8>();
    else if (q==16) panel_layout<16>();
    else { check(q==32); tc32_handoff(); panel_layout<32>(); }
}

void shared_a(int b) {
    uint32_t raw[32][4][5]{};
    for (auto& row:raw) for (auto& block:row) for (auto& x:block) x=rnd();
    int a[2048],written[2048]{},read[2048]{};
    for (int w=0;w<4;++w) for (int lane=0;lane<32;++lane) for (int f=0;f<4;++f) {
        int r=16*(w/2)+lane/4+(f%2)*8,j=lane%4+4*(f/2);
        uint32_t z=0;
        for (int i=0;i<b;++i) {
            const uint32_t x=raw[r][w%2][i];
            const unsigned s=(j-i)&31;
            z=m::mux_e4((x>>s)|(x<<((32-s)&31)),z,0x01010101u<<i);
        }
        for (int k=0;k<4;++k) {
            const unsigned perm=0x4440u|k;
            const int addr=w*512+k*128+32*f+lane;
            check(!written[addr]++);
            a[addr]=(z>>(8*(perm&7)))&255;
        }
    }
    for (int w=0;w<4;++w) for (int k=0;k<8;++k) for (int lane=0;lane<32;++lane)
        for (int f=0;f<4;++f) {
            const int r=(w/2)*16+lane/4+8*(f%2), j=8*k+(f/2)*4+lane%4;
            const int addr=(w/2)*1024+k*128+4*(8*f+lane/4)+lane%4;
            ++read[addr];
            check(a[addr]==int(m::unpack(raw[r][j/32],b,j%32)));
        }
    for (int i=0;i<2048;++i) check(written[i]==1 && read[i]==2);
}
void rank() {
    for (int R:{32,64}) {
        std::vector<float> c((4*R+4)*8);
        for (int pass=0;pass<1024;++pass) {
            float a[32],b[32],z[32];
            const int row=pass%R;
            for (int k=0;k<32;++k) {
                a[k]=(int(rnd()>>10)-2097152)/18291.f;
                b[k]=(int(rnd()>>10)-2097152)/37731.f;
                c[(k%8)*(4*R+4)+row*4+k/8]=a[k];
                z[4*(k%8)+k/8]=b[k];
            }
            float p[8]; int i=0;
            for (int g:{0,4,2,6,1,5,3,7}) {
                auto mul=[&](int d){ return c[g*(4*R+4)+row*4+d]*z[4*g+d]; };
                p[i++]=(mul(0)+mul(2))+(mul(1)+mul(3));
            }
            const float value=((p[0]+p[1])+(p[2]+p[3]))+((p[4]+p[5])+(p[6]+p[7]));
            const float ref=mih5_test::tree(a,b);
            check(!std::memcmp(&value,&ref,4));
        }
    }
}
} // namespace
int main(int argc,char** argv) {
    try {
        if (argc!=2) return 2;
        std::string name=argv[1];
        auto n=[&](size_t i){ return std::stoi(name.substr(i)); };
        if (name=="rank") rank();
        else if (name=="sweep") sweep();
        else if (name=="compact8r1") compact<8,1>();
        else if (name=="compact8r2") compact<8,2>();
        else if (name=="compact16r1") compact<16,1>();
        else if (name.find("env")==0) {
            check(int(v4::options().key())==n(3));
            check(v3::options().prefill()==v4::options().tc32);
            if (v4::options().tc32) check(v3::options().tile==32);
        } else if (name.find("batch")==0) batch(n(5));
        else if (name.find("stripe")==0) stripe(n(6));
        else if (name.find("panel")==0) panel(n(5));
        else if (name.find("shared")==0) shared_a(n(6));
        else return 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr,"%s\n",ex.what());
        return 1;
    }
    return 0;
}

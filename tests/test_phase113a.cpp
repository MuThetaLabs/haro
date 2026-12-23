// SPDX-License-Identifier: Apache-2.0
#include "haro/wire/host_pipeline.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace haro::wire;
using U=U32;
namespace {
U negatives=0;
void check(bool ok) { if(!ok) throw std::runtime_error("host check failed"); }
template<class F> void reject(F f) {
    try { f(); } catch(const std::invalid_argument&) {++negatives;return;}
    throw std::runtime_error("fault admitted");
}
void repair(Bytes& data) {
    U crc=~0u;
    for(size_t i=0;i<data.size();++i) {
        if(i>=28 && i<32) continue;
        crc^=data[i];
        for(int j=0;j<8;++j) crc=(crc>>1)^((crc&1)?0xedb88320u:0);
    }
    crc=~crc;
    for(U j=0;j<4;++j) data[28+j]=Byte(crc>>(8*j));
}
void pages() {
    for(U b:{3u,4u,16u}) {
        PageSpec p{b,b==16?64u:2048u,7,2,1,0};
        Bytes raw(size_t(p.groups*group_bytes(b)));
        auto flat=pack_page(raw,p);
        check(flat[5]==1 && !flat[6] && unpack_page(flat,p)==raw);
        for(size_t j=0;j<32;++j) {
            Bytes bad=flat;bad[j]^=1;
            reject([&]{unpack_page(bad,p);});
        }
        for(U j:{4u,5u,6u,7u,8u,12u,16u,20u,24u}) {
            auto bad=flat;bad[j]^=1;repair(bad);reject([&]{unpack_page(bad,p);});
        }
        flat.pop_back();reject([&]{unpack_page(flat,p);});
        if(b==16) raw[1]=0x50;
        else raw[2]=1;
        auto narrow=pack_page(raw,p);
        check(narrow[5]==1 && narrow[6] && unpack_page(narrow,p)==raw);
        auto bad=narrow;
        U offset=32+(b==16?2:3)*p.groups;
        for(U i=0;i<4;++i) bad[offset+i]=255;
        repair(bad);reject([&]{unpack_page(bad,p);});
        bad=narrow;std::fill(bad.begin()+offset,bad.end(),Byte(0));repair(bad);
        reject([&]{unpack_page(bad,p);});
        auto qa=p;qa.advisory=1;
        PageFlight advisory(raw,qa,11);
        advisory.dma_complete(11,advisory.source());
        reject([&]{advisory.wait_ready(11,true);});
        check(advisory.wait_ready(11,false).size()==raw.size());advisory.done(11);
        if(b==16) { raw[1]=255;raw[0]=255;reject([&]{pack_page(raw,qa);}); }
        else {
            raw[1]=124;reject([&]{pack_page(raw,p);});raw[1]=0;
            if(b==4) raw[2]=15;
            else raw[6]=raw[10]=1;
        }
        auto fallback=pack_page(raw,p);
        check(fallback[5]==0 && fallback.size()==raw.size()+32 && unpack_page(fallback,p)==raw);
        PageFlight flight(raw,p,25);
        reject([&]{flight.wait_ready(25,true);});
        reject([&]{flight.dma_complete(24,fallback);});
        bad=fallback;bad.back()^=1;repair(bad);
        reject([&]{flight.dma_complete(25,bad);});
        flight.dma_complete(25,fallback);
        reject([&]{flight.dma_complete(25,fallback);});
        reject([&]{flight.done(25);});
        check(flight.wait_ready(25,true)==raw);
        reject([&]{flight.done(26);});flight.done(25);
        reject([&]{flight.source();});
    }
}
void chunks() {
    constexpr U end=vocabulary-1;
    for(U c=1;c<=32;++c) for(U k:{1u,2u,4u,8u,16u,32u,64u,0u}) {
        OutputRing ring(1,{c,k,9,0,end});
        U seq=0;
        for(U n=0;n<9;++n) {
            Window window(c,Ids{n});
            if(c>1) window[0]=n?Ids{}:Ids{1,end,3};
            if(n==8) window.back()={end,4};
            for(U i=1;i+1<c && n==8;++i) window[i]={end};
            bool ready=ring.push(window);
            check(ready==(n==8 || (k && (n+1)%k==0)));
            if(!ready) continue;
            const auto& payload=ring.slab(seq);
            check(payload.size()==c*stride(k));
            auto frames=ring.receive(1,9,seq,31,payload,7);
            auto x=parse(frames.back(),{c-1,9,seq,seq*k},7);
            check(x.reason==(n==8?eos:active));
            if(c>1) check(parse(frames[0],{0,9,seq,seq?2u:0u},7).ids==(seq?Ids{}:Ids{1,end}));
            ++seq;
        }
        check(ring.drained());reject([&]{ring.push(Window(c,{1}));});
    }
    SlabSpec s{2,1,3,0,end};
    OutputRing ring(1,s);
    check(ring.push({{1},{2}}));check(ring.push({{3},{4}}));
    reject([&]{ring.push({{5},{6}});});
    auto slab=ring.slab(0);
    for(U ev=0;ev<31;++ev) reject([&]{ring.receive(1,3,0,ev,slab,18);});
    reject([&]{ring.receive(2,3,0,31,slab,18);});
    reject([&]{ring.receive(1,4,0,31,slab,18);});
    reject([&]{ring.receive(1,3,1,31,slab,18);});
    Client reader(1,s);
    auto bad=slab;bad.back()=1;reject([&]{reader.receive(1,3,0,31,bad,18);});
    for(auto rec:{Output{eos,{5}},Output{active,{end,1}},Output{finished,{}}}) {
        bad=slab;auto altered=frame(rec,{1,3,0,0},18);
        std::fill(bad.begin()+stride(1),bad.end(),Byte(0));
        std::copy(altered.begin(),altered.end(),bad.data()+stride(1));
        reject([&]{reader.receive(1,3,0,31,bad,18);});
    }
    check(reader.receive(1,3,0,31,slab,7)==ring.receive(1,3,0,31,slab,7));
    reject([&]{reader.receive(1,3,0,31,slab,18);});
    check(ring.push({{end},{end}}));
    OutputRing stall(1,s);reject([&]{stall.push({{1},{}});});reject([&]{stall.push({{1},{2}});});
    OutputRing loop(1,{1,1,5,0,end});
    for(U j=0;j<4;++j) {
        check(loop.push({{0,1,2,3}}));
        auto records=loop.receive(1,5,j,31,loop.slab(j),18);
        check(records[0][6]==(j==3?repeated:active));
    }
    check(loop.drained());
    OutputRing bulk(1,{1,0,4,0,end});
    for(U t=0;t<token_limit;t+=8) {
        Ids ids;
        for(U j=0;j<8;++j) ids.push_back(t+j);
        check(bulk.push({ids})==(t+8==token_limit));
    }
    auto out=bulk.receive(1,4,0,31,bulk.slab(0),18);
    check(out[0][6]==capped && bulk.drained());
    auto x=frame({active,{1}},{1,2,3,4},7);
    x[32]|=128;x.push_back(0);x[24]=2;repair(x);
    reject([&]{parse(x,{1,2,3,4},7);});
    x=frame({active,{1}},{1,2,3,4},18);x.back()|=4;repair(x);
    reject([&]{parse(x,{1,2,3,4},18);});
    reject([&]{encode_ids({vocabulary},18);});
}
void pyramid() {
    U t=token_count(1920,1088);
    check(t==2040 && pair_bytes(t)==49623552);
    check(!fits(~U64(0),12,t,32,0,safe_bytes(24)));
    const ImageTicket ticket{7,1,3,4,5,100,64,64};
    Admission budget{4,4,12,30000,10000};
    Bytes image(12288);
    image[0]=252;
    State initial{{1},{2},{3},{4},{}};
    Pyramid test(ticket,image,initial,budget);
    image[0]=0;image[3]=252;
    Pyramid other(ticket,image,initial,budget);
    check(test.preview(2).rgb==other.preview(2).rgb && test.full(ticket).rgb!=other.full(ticket).rgb);
    other.drain(2);other.cancel();
    check(test.full(ticket).positions[3]==103 && test.parent()==initial);
    Replay full{{{2},{3},{4},{5},{10,11}},255,0,1};
    const State reference=full.state;
    // A private warm invocation changes every component. No suffix can
    // escape, including the token that would have triggered a tool call.
    Pyramid serial(ticket,image,initial,budget);
    serial.warm(9,[](const ImageTicket&,const Stage& s,BF16Target target,State parent,U64 gen){
        check(s.tokens==1 && target.tap_words==6144 && target.feature_words==2048);
        target.taps[0]=0x3f80;target.features[0]=0xbf80;
        parent={{31},{37},{41},{51},{67}};
        return Replay{std::move(parent),0,0,gen};
    });
    check(serial.parent()==initial);
    reject([&]{serial.commit(ticket,reference);});
    auto native=[&](const ImageTicket& t0,const Stage& s,BF16Target target,State parent,U64 gen){
        check(parent==initial && gen==ticket.epoch && t0.projector==ticket.projector);
        check(s.tokens==4 && s.rgb[0]==252 && s.rgb[3]==0 && target.tap_words==24576);
        check(s.positions[0]==ticket.first && s.positions[3]==ticket.first+3 && s.dirty[0]==15);
        target.taps[0]=0x3f80;target.features[target.feature_words-1]=0x3f80;
        return full;
    };
    auto bad=ticket;bad.projector=3;reject([&]{test.replay_full(bad,native);});
    for(U i=0;i<255;++i) {full.barriers=i;reject([&]{test.replay_full(ticket,native);});}
    full.barriers=255;full.f16_downconv=1;
    reject([&]{test.replay_full(ticket,native);});full.f16_downconv=0;
    full.epoch=2;reject([&]{test.replay_full(ticket,native);});full.epoch=1;
    test.replay_full(ticket,native);
    reject([&]{test.replay_full(ticket,native);});
    reject([&]{test.commit(ticket,reference);});
    reject([&]{test.drain(1);});reject([&]{test.cancel();});test.drain(2);
    reject([&]{test.commit(bad,reference);});
    auto wrong=reference;wrong.taps[0]^=2;reject([&]{test.commit(ticket,wrong);});
    wrong=reference;wrong.output[0]^=1;reject([&]{test.commit(ticket,wrong);});
    check(test.commit(ticket,reference)==reference);
    reject([&]{test.commit(ticket,reference);});
}
}
int main() {
    pages();chunks();pyramid();
    std::cout<<"HPX1 HOR1 BF16 | 256 slot/group combinations | rejected "<<negatives<<" faults\n";
    return 0;
}

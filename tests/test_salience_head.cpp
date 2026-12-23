#include "haro/draft/salience_head.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace haro::v12::salience;
namespace {
void check(bool ok) { if (!ok) throw std::runtime_error("salience invariant"); }
template<class F> void reject(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    check(false);
}
}
int main() {
    const auto inf = std::numeric_limits<float>::infinity();
    check(encode(12.f)==0x4100 && encode(-16.f)==0xc100 && encode(-0.f)==0x8000);
    check(encode(1.f+1.f/256)==0x3f80 && encode(1.f+3.f/256)==0x3f82);
    reject([&]{encode(inf);});
    Features x{};
    Parameters p{};
    unsigned char bytes[612]{};
    bytes[1]=0x40;
    p=load(bytes,sizeof bytes);
    x[0]=encode(2.f);
    p[256]=encode(-1.f);
    p[272]=encode(2.f);
    p[288]=encode(5.f);
    p[304]=encode(-1.f);
    p[305]=encode(-1.f);
    check(score(x,p)==13.f);
    p[288]=encode(-5.f);
    check(score(x,p)==-3.f);
    x[0]=encode(-2.f);
    check(score(x,p)==-2.f);
    for (std::size_t i=0;i<p.size();++i) {
        p[i]=0x7fc1;
        reject([&]{score(x,p);});
        p[i]=0;
    }
    reject([&]{load(bytes,611);});
    bytes[611]=0x7f;
    reject([&]{load(bytes,612);});
    Binding b{{256,768,1},{1024,2097152,1},{2098176,262144,1},1,65536,true};
    preflight(b);
    auto y=b;
    y.scores.address-=256; reject([&]{preflight(y);});
    y=b; y.request_epoch=2; reject([&]{preflight(y);});
    y=b; y.validated_finite_and_clipped=false; reject([&]{preflight(y);});
    y=b; y.positions++; reject([&]{preflight(y);});
    y=b; y.features.bytes--; reject([&]{preflight(y);});
    y=b; y.features.address=UINTPTR_MAX-255; reject([&]{preflight(y);});
    std::vector<float> scores(11,1.f);
    scores[7]=2.f;
    std::vector<std::uint8_t> mask(11);
    mask[2]=mask[9]=1;
    auto a=select(scores,mask,4,true);
    check(!a.use_baseline && a.raw==std::vector<unsigned>({7,0}) &&
          a.schedule==std::vector<unsigned>({0,2,7,9}));
    a=select(scores,mask,3,true);
    check(a.use_baseline && a.raw.size()==2 && a.schedule.empty());
    check(select(scores,mask,4,false).use_baseline);
    scores[8]=inf;
    check(select(scores,mask,4,true).use_baseline);
    std::cout<<"Salience 306 BF16 words, 612 bytes, checked binding and protected union\n";
}

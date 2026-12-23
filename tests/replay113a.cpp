// SPDX-License-Identifier: Apache-2.0
#include "haro/wire/host_pipeline.hpp"
#include <fstream>
#include <stdexcept>
using namespace haro::wire;
namespace {
U64 packed(U64 x,U32 codec) {
    auto bytes=encode_ids({U32(x)},codec);
    U64 value=0;
    for(size_t i=0;i<bytes.size();++i) value|=U64(bytes[i])<<(i*8);
    return value;
}
U64 eval(U64 op,U64 a,U64 b,U64 c,U64 d,U64 e,U64 f) {
    switch(op) {
    case 0:return (a>>b)&1;
    case 1:return a|(b<<4);
    case 2:return 2*trellis_first(a,b,c);
    case 3:return (c&~1ull)+(trellis_first(a,b,c)&1);
    case 4:return frame_bytes(a,b,c,d);
    case 5:return 160553728ull-480*36864+a*480;
    case 6:return fixed_bytes(a);
    case 7:return packed(a,7);
    case 8:return ring_bytes(a,b);
    case 9:return groups_for(a,b);
    case 10:return stop_reason(a,b!=0,c!=0);
    case 11:return full_barrier(U32(a));
    case 12:return pair_bytes(a);
    case 13:return fits(a,b,c,d,e,f);
    case 14:return a*stride(b)*groups_for(c,b);
    case 15:return frame_bytes(a,1,b,c)<c*group_bytes(a);
    case 16:return schedule(a,b,c,d,e);
    case 17:return id_word(a,b,c,d);
    case 18:return a==1 && b==1 && c==1 && d==1;
    case 19:return stride(b)*a+c;
    case 20:return a<<16;
    case 21:
        try {return packed(a,18);} catch(const std::invalid_argument&) {return 1ull<<18;}
    case 22:return b<=a && a-b<(1ull<<c)?b+((a-b)&((1ull<<c)-1)):65536;
    default:throw std::invalid_argument("unknown replay row");
    }
}
}
int main() {
    std::ifstream in("fixtures113A.txt",std::ios::binary);
    std::ofstream out("msvc.tsv",std::ios::binary);
    U64 i=0,op,a,b,c,d,e,f;
    while(in>>op>>a>>b>>c>>d>>e>>f)
        out<<i++<<'\t'<<op<<'\t'<<eval(op,a,b,c,d,e,f)<<'\n';
    out.close();
    return !in.eof() || !out || i!=49656;
}

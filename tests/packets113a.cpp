// SPDX-License-Identifier: Apache-2.0
#include "haro/wire/host_pipeline.hpp"
#include <fstream>
#include <stdexcept>
using namespace haro::wire;
namespace {
U32 integer(std::ifstream& in) {
    U32 x=0;
    for(U32 i=0;i<4;++i) x|=U32(in.get())<<(8*i);
    return x;
}
void emit(std::ofstream& out,const Bytes& bytes) {
    out.write(reinterpret_cast<const char*>(bytes.data()),std::streamsize(bytes.size()));
}
}
int main() {
    std::ifstream in("packets.in",std::ios::binary);
    std::ofstream out("packets.out",std::ios::binary);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    while(in.peek()!=std::char_traits<char>::eof()) {
        U32 bits=integer(in),mode=integer(in);
        if(bits==0) {
            Ticket t{integer(in),integer(in),integer(in),integer(in)};
            Output record{integer(in),{}};
            U32 size=integer(in);
            if(size>token_limit) return 2;
            for(U32 j=0;j<size;++j) record.ids.push_back(integer(in));
            auto bytes=frame(record,t,mode);
            auto parsed=parse(bytes,t,mode);
            if(record.ids!=parsed.ids || record.reason!=parsed.reason) return 3;
            emit(out,bytes);
        } else {
            if(bits!=3 && bits!=4 && bits!=16) return 1;
            PageSpec p{bits,bits==16?64u:2048u,4,1,1,U32(mode==2)};
            Bytes source(size_t(p.groups*group_bytes(bits)));
            in.read(reinterpret_cast<char*>(source.data()),std::streamsize(source.size()));
            auto bytes=pack_page(source,p);
            if(bytes[5]!=mode) return 4;
            auto decoded=unpack_page(bytes,p);
            emit(out,bytes);emit(out,decoded);emit(out,mode?expansion(decoded,p):decoded);
        }
    }
    out.close();
    return !out;
}

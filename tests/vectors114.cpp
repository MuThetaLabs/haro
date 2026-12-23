// SPDX-License-Identifier: Apache-2.0
#include "haro/mih/progressive_paging.hpp"
#include "../src/progressive_probes.cu"
#include <fstream>
#include <cstring>
using namespace haro::progressive;
template<unsigned K,bool Wide>
void check(const Planes& p,const Native& expected){
    W114 b[8]{},a[4]{},c[8]{},out[16]{};
    std::memcpy(b,p.base.data(),32);std::memcpy(a,p.first.data(),16);
    std::memcpy(c,p.second.data(),p.second.size());
    for(unsigned i=0;i<4;++i)expand114<K,Wide>(b,a,c,out,i);
    if(std::memcmp(out,expected.packed.data(),8*K))throw 1;
}
int main(){
    std::ifstream in("native.in",std::ios::binary);
    std::ofstream out("planes.out",std::ios::binary);
    auto get=[&](size_t size){
        Native r{Bytes(size),0};
        char h[2]{};
        in.read(h,2);in.read(reinterpret_cast<char*>(r.packed.data()),std::streamsize(size));
        if(!in)throw 2;
        r.scale=H(Byte(h[0])+(W(Byte(h[1]))<<8));return r;
    };
    for(bool wide:{false,true}){
        auto h=header(wide);out.write(reinterpret_cast<char*>(h.data()),4096);
        for(unsigned i=0;i<1024;++i){
            auto x=get(32),y=get(48),z=get(64);auto p=encode(x,y,z,wide);
            check<4,false>(p,x);check<6,false>(p,y);
            if(wide)check<8,true>(p,z);else check<8,false>(p,z);
            out.put(char(p.scale&255));out.put(char(p.scale>>8));
            for(auto a:{&p.base,&p.first,&p.second})
                out.write(reinterpret_cast<const char*>(a->data()),std::streamsize(a->size()));
            for(unsigned k:{4u,6u,8u}){
                auto d=decode(p,k,wide);
                if(d.scale!=x.scale||d.packed!=(k==4?x:k==6?y:z).packed)return 1;
            }
        }
    }
    out.flush();return out&&in.peek()==std::char_traits<char>::eof()?0:1;
}

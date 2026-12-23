// SPDX-License-Identifier: Apache-2.0
#include "haro/wire/host_pipeline.hpp"
#include "haro/wire/hpx_crc.cuh"
#include <iostream>
#include <cstring>
#include <stdexcept>
using namespace haro::wire;
using U=U32;
static void check(bool v){if(!v)throw std::runtime_error("wire mismatch");}
static U parallel(const std::vector<U>& f){
    U c=~0u;
    for(U l=0;l<32;++l)c^=hpx::lane_crc(f.data(),U(f.size()-1),l);
    return c;
}
static U scalar(const std::vector<U>& f){
    U c=~0u;
    for(U i=0;i<f.size();++i)if(i!=7){
        c^=f[i];
        for(int j=0;j<32;++j)c=(c>>1)^((c&1)?0xedb88320u:0u);
    }
    return ~c;
}
static U fixture(U b,U m,U w,U expected){
    const U groups=b==16?64u:2048u, stride=b==16?64u:2+4*b;
    PageSpec p{b,groups,17,1,93,U(m==2)};
    Bytes raw(stride*groups);
    for(U g=0;g<groups;++g){
        auto a=raw.data()+stride*g;
        if(b!=16)a[1]=60;
        for(U l=0;l<32;++l){
            U mask=(1u<<w)-1;
            U x=(l==0?0:l==1?mask:(g*31+l*7)&mask);
            if(b==16){x=0x3000+(x&4095);std::memcpy(a+2*l,&x,2);}
            else if(b==4)a[2+(l&15)]|=Byte(x<<(4*(l/16)));
            else for(U i=0;i<3;++i)a[2+4*i+l/8]|=Byte(((x>>i)&1)<<(l%8));
        }
    }
    auto packet=pack_page(raw,p);
    check(packet.size()==expected && packet[5]==m && packet[6]==w);
    auto unpacked=unpack_page(packet,p);
    if(m!=2)check(unpacked==raw);
    std::vector<U> words(packet.size()/4);
    std::memcpy(words.data(),packet.data(),packet.size());
    check(parallel(words)==words[7] && scalar(words)==words[7]);
    for(U pos:{0u,6u,8u,U(words.size()-1)}) {
        words[pos]^=1u<<31;
        check(parallel(words)!=words[7] && parallel(words)==scalar(words));
        words[pos]^=1u<<31;
    }
    if(!m){check(std::memcmp(raw.data(),packet.data()+32,raw.size())==0);return 0;}
    const auto decoded=expansion(unpacked,p);
    const U plane=8+groups*(2*(b!=16)+(m==1)*(1+(b==16)))/4;
    for(U g=0;g<groups;++g)for(U l=0;l<32;++l){
        auto value=[&](U lane){
            U c=0;
            for(U i=0;i<w;++i)c|=((words[plane+g*w+i]>>lane)&1u)<<i;
            return c;
        };
        U base=0;
        if(m==1)base=b==16?(words[8+g/2]>>(16*(g%2)))&65535:packet[32+2*groups+g];
        U code=hpx::plane_value(value(l),value(l^1)&l,m,base);
        U word=code<<16;
        if(b!=16){
            const float f=float(int(2*code)-(b==3?7:16))*0.5f;
            std::memcpy(&word,&f,4);
        }
        check(std::memcmp(&word,decoded.data()+4*(g*32+l),4)==0);
    }
    return groups*32;
}
int main(){
    for(U size=8;size<=512;++size){
        std::vector<U> f(size);
        for(U i=0;i<size;++i)f[i]=i*0x9e3779b9u+size;
        check(parallel(f)==scalar(f));
    }
    U count=0;
    const U cases[][4]={{4,1,0,6176},{4,1,1,14368},{4,1,2,22560},{4,1,3,30752},
      {4,0,4,36896},{4,2,3,28704},{3,1,2,22560},{3,0,3,28704},
      {16,1,6,1696},{16,1,12,3232},{16,2,15,3872}};
    for(auto& c:cases)count+=fixture(c[0],c[1],c[2],c[3]);
    check(count==399360);
    std::cout<<"HPX1 host replay 11 frames, 399360 words, 505 CRC lengths, 44 mutations\n";
}

// SPDX-License-Identifier: Apache-2.0
#include "haro/kv/haro_pipeline110.hpp"
#include <fstream>
#include <iostream>
#include <cstring>
#include <vector>
using namespace haro110;
constexpr U Mi=1048576;
U up(U a,U b){return a/b+U(a%b!=0);}
U calc(U op,U a,U b,U c,U d,U e,U f){
    auto p=[&](U r){return low(a,256*up(8768+407*up(a,4096),256))+4096*r;};
    U s=64*up(161*up(a,4096)+512,64);
    U l=op<=3?b:(op<=6?d:c);
    U q=l==2?10:9,x=p(l==3);
    U z=l?x*(340*q+8)+210*q*s+(10-q)*2560*a:3400*a;
    U cpu=l?x*8+66*s+(l==3?24*Mi:0):0;
    if(op==0)return p(b);
    if(op==1)return s;
    if(op==2)return z;
    if(op==3)return cpu;
    if(op<=6){
        U add=(b-4)*1920*Mi+144*Mi+e;
        U live=z+(a>262144?(a-262144)*280:0);
        U met=high(11734204416ULL,live+(c?10987716608ULL:10543382528ULL))+add;
        U pr=high(14309834752ULL,live+cpu+(c?13807124480ULL:13181124608ULL))+add+64*Mi;
        return op==4?met:(op==5?pr:U(met<12124*Mi&&pr<14336*Mi));
    }
    if(op<=9){
        U bytes=(8*b+2)*7864320+131727360+1152+2067370496+z;
        if(op==7)return bytes;
        if(op==8)return 120000000000000ULL/bytes;
        return up((bytes+203079360)*1000000,3000000000ULL);
    }
    switch(op){
    case 10:return up(a,64);
    case 11:return 4096*up(a,4096);
    case 12:return up(130*a,1024);
    case 13:return up(130*a,4096);
    case 14:return high(a,high(b,c))+d;
    case 15:return high(a,b)+c;
    case 16:return a<=b&&c<=d&&e<=f;
    case 17:return a==b&&c==d&&e==f;
    case 18:return a<=b&&c==0&&d<12124*Mi&&e<14336*Mi&&f==0;
    case 19:return 40*a<=b*c;
    case 20:return up(a*1000000000ULL,b);
    case 21:return a/2+(a%2?b:0);
    case 22:return a==b&&c==d&&e==f;
    case 23:return a&&a<=32&&b==3+4*c&&c<10&&d<=256&&e<=48&&!f;
    default:return 0;
    }
}
std::uint32_t bits(float v){std::uint32_t x;std::memcpy(&x,&v,sizeof x);return x;}
int witness(){
    // Complete 48 page reads in a nontrivial permutation. Each word is a test payload.
    int same=0,bad=0,rejected=0;
    for(U l=3;l<40;l+=4){
        for(U j=0;j<512;++j){
            float ordered[48]{},stage[48]{},arrival[48]{};
            for(U i=0;i<48;++i){
                const U z=(j*151+i*257+l*71)%9857;
                ordered[i]=float(int(z)-5000)/float(1+i*i);
            }
            for(U i=0;i<48;++i){
                U k=(i*17+l)%48;
                Ticket a{12,5,l,0,k,2000+k,36864,36864},b=a;
                if(!match(a,b))return 1;
                stage[k]=arrival[i]=ordered[k];
                b.generation--; if(!match(a,b))++rejected;
            }
            auto fold=[](const float *a){float x=0;for(int i=0;i<48;++i)x+=a[i];return bits(x);};
            same+=fold(ordered)==fold(stage);bad+=fold(ordered)!=fold(arrival);
        }
    }
    std::cout<<same<<" "<<bad<<" "<<rejected<<"\n";
    return same!=5120||!bad||rejected!=245760;
}
int main(){
    std::ifstream in("fixtures110.txt");
    std::ofstream out("msvc.tsv",std::ios::binary);
    U n=0,i,a,b,c,d,e,f;
    while(in>>i>>a>>b>>c>>d>>e>>f)out<<n++<<'\t'<<i<<'\t'<<calc(i,a,b,c,d,e,f)<<'\n';
    if(!in.eof()||!out||!n)return 2;
    std::ifstream v("events110.txt");
    std::ofstream g("msvc_events.txt",std::ios::binary);
    Schedule q{};
    U id=0,j,r,h,t,m;
    Event want{},z{};
    while(v>>i>>j>>r>>h>>t>>m>>want.rs>>want.re>>want.hs>>want.he>>want.cs>>want.ce){
        if(i==id+1&&q.next){q=Schedule{};++id;}
        if(i!=id||j!=q.next||m>1||!q.append(r,h,t,m==1,z))return 3;
        if(z.rs!=want.rs||z.re!=want.re||z.hs!=want.hs||z.he!=want.he||z.cs!=want.cs||z.ce!=want.ce)return 4;
        g<<i<<' '<<j<<' '<<r<<' '<<h<<' '<<t<<' '<<m<<' '<<z.rs<<' '<<z.re<<' '<<z.hs<<' '<<z.he<<' '<<z.cs<<' '<<z.ce<<'\n';
    }
    if(!v.eof()||!g||!q.next||q.append(1000000000001ULL,0,0,false,z))return 5;
    return witness();
}

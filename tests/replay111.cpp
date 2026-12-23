// SPDX-License-Identifier: Apache-2.0
#include "haro/draft/haro_prefetch111.hpp"
#include <fstream>
#include <iostream>
using namespace haro111;
constexpr U slots(U l,U m){return 958464*l+294912*m;}
constexpr U fixed(U l,U m,U n){
    U trunk=4ULL*248320*3072+6144+6144*l*12930;
    return trunk+893142496+l*(433*n+396864)+2415919104+64*l+(m&&m<l?1280:512);
}
constexpr U premium(U l,U d,U k){
    return 49580ULL*4096+10485760+l*16384+sat((k+1)*(d+1)*10027008,268435456);
}
U calc(U op,U a,U b,U c,U d,U e,U f){
    switch(op){
    case 0:return slots(a,b);
    case 1:return fixed(a,b,c);
    case 2:return premium(a,b,c);
    case 3:return fixed(a,b,c)+premium(a,d,e)+slots(a,b)*f;
    case 4:return lo(512,sat(f==86?24910810316ULL:15569256448ULL,fixed(a,b,c)+premium(a,d,e))/slots(a,b));
    case 5:return a+d+f+sat(b+c,e);
    case 6:return b>f&&e>c+f;
    case 7:return d>a+b+c;
    case 8:return a*40<=b*1000000000ULL;
    case 9:return divup(a*120,1000000000ULL);
    case 10:return divup(a*65,2048);
    case 11:return divup(a*1000000000ULL,b);
    case 12:return a==b&&c==d&&e==f;
    case 13:return a<=b&&c<=d&&e<=f;
    case 14:return hi(a,b)+c;
    case 15:return a<=72&&b<=a&&c<=b&&d+c<=72&&!e&&!f;
    case 16:return offset(a);
    case 17:return available(a,b);
    case 18:return live(a,b,c,d,e,f);
    case 19:return retire(a,b,c,d);
    case 20:return (a+1)*72;
    case 21:return 125165568+8192*((a*2+b)*4096+c);
    case 22:return 796254208+36864*(a*65527+b);
    case 23:return a==4095?3024:6912;
    case 24:return expert(a,b,c);
    case 25:return expert(a,b,c)+262144+2*d;
    case 26:return a==8556383232ULL&&b==11&&c==4&&d==835584&&e==3072&&f==0;
    case 27:return a+c<12712935424ULL&&b+c<15032385536ULL;
    case 28:return sat(divup(a,16384)+divup(b,16384),1048576);
    case 29:return divup(a,16384)*16384+7798784;
    case 30:return a*1000000000000ULL/b;
    default:return sat(a,b)*c;
    }
}
int main(){
    std::ifstream in("fixtures111.txt");
    std::ofstream out("msvc.tsv",std::ios::binary);
    U op,a,b,c,d,e,f,n=0;
    while(in>>op>>a>>b>>c>>d>>e>>f)
        out<<n++<<'\t'<<op<<'\t'<<calc(op,a,b,c,d,e,f)<<'\n';
    if(!in.eof()||!out||!n)return 1;
    std::ifstream tasks("tasks111.txt");
    std::ofstream events("msvc_events.txt",std::ios::binary);
    U id=0,j,i,r,p;
    Clock s{};
    while(tasks>>j>>i>>d>>r>>c>>p){
        if(id!=j){
            if(s.pos!=0&&s.pos!=50)return 2;
            id=j;s=Clock{};
        }
        if(i!=s.pos||!s.step(d,r,c,p))return 3;
        events<<j<<' '<<i<<' '<<s.now<<' '<<s.link<<' '<<s.ready[i+1]<<' '<<s.ready[i+2]<<'\n';
    }
    if(s.pos!=50||!tasks.eof()||!events)return 4;
    std::cout<<n<<" scalar cases, schedule replay done\n";
    return 0;
}

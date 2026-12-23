// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include "haro/mih/progressive_paging.hpp"
namespace m=haro::progressive;
#include <algorithm>
using U=unsigned long long;
using std::min;
using std::max;
static U up(U a,U b){return a/b+(a%b!=0);}
static U busRate(U sm){return sm==86?23250000000ull:sm==89?12400000000ull:24000000000ull;}
static U memory(U sm){return sm==86?936000000000ull:576000000000ull;}
static U ns(U b,U r){return up(b*1000000000ull,r);}
static U step(U sm,U i,bool reserve){
 constexpr U trunk=2ull*(248320ull*3072+3072+50ull*3072*12930)+6144;
 U n=sm==86?262144:131072;
 U load=(i+1)*trunk/50-i*trunk/50+433*n+396864+22*1253376;
 return ns(load,memory(sm)-(reserve?busRate(sm):0));
}
static U expert(U sm,U lead,U num,U hit){
 U bus=0,time=0,ready[50]={},q=ns(1253376,busRate(sm));
 for(U i=0;i<50;++i){
  U count=22-(i<lead?0:hit);
  time=max(time,ready[i]);
  if(count)bus=time=max(time,bus)+count*q;
  if(num&&i+lead<50)bus=ready[i+lead]=max(time,bus)+num*q;
  time+=step(sm,i,true);
 }
 return time+ns(203079360,memory(sm));
}
static U joint(U sm,U quota,U quality,U ne,U he,bool raw=false){
 U rate=busRate(sm),q=ns(1253376,rate);
 U clock=0,media=0,bus=0,pin[2]{},use[2]{},ex=0;
 auto transfer=[&](U i,U db,U hb,U dep){
  U s=i&1;
  media=max(max(media,dep),pin[s])+up(db,7);
  bus=pin[s]=max(max(bus,use[s]),media)+ns(hb,rate);
  clock=max(clock,bus);
 };
 for(U i=0;i<15;i++){
  U off=i<<23;
  transfer(i,min(8388608ull,125165568-off),min(8388608ull,125164288-off),0);
  use[i&1]=clock;
 }
 U nc=128*quota/100,np=48*quota/100,mc=128-nc*quality/100,mp=48-np*quality/100;
 if(raw){nc=128;np=48;mc=128-quota;mp=48-quality;}
 for(U g=0;g<10;g++){
  U idx=g+15;
  if(np||nc)transfer(idx,nc*16384+np*36864,nc*13824+np*36864,0);
  if(mc)transfer(idx,mc*16384,mc*13824,clock);
  clock+=50000;
  if(mp)transfer(idx,mp*36864,mp*36864,clock);
  clock+=200000;use[idx&1]=clock;
  if(sm)for(U i=5*g;i<5*g+5;++i){
   clock=max(clock,ex);
   U miss=22-(i?he:0);
   if(miss)bus=clock=max(bus,clock)+miss*q;
   if(i<49&&ne)bus=ex=max(clock,bus)+ne*q;
   clock+=step(sm,i,quota!=0);
  }
 }
 return clock+(sm?ns(203079360,memory(sm)):0);
}
static U replay(U op,U a,U b,U c,U d,U e,U f){
 switch(op){
 case 0:return m::join(unsigned(b),unsigned(c),unsigned(d),a!=0)[2];
 case 1:return m::split(unsigned(b),unsigned(c),unsigned(d),a!=0)[2];
 case 2:return m::join(unsigned(b),unsigned(c),0,a!=0)[1];
 case 3:try{m::split(unsigned(a),unsigned(b),unsigned(c),d!=0);return 1;}catch(...){return 0;}
 case 4:return m::traffic10000(a,b,c,d!=0);
 case 5:return up(m::traffic10000(a,b,c,d!=0),10000*e);
 case 6:return a==m::blocks?m::layout(d!=0).offsets[2+b+c]:4096+a*(34+16*(b+c+d));
 case 7:{auto k=m::policy(unsigned(b),unsigned(c),false);return !a?k.rate:a==1?k.experts:k.layers;}
 case 8:return m::policy(unsigned(a),unsigned(b),c!=0).rate;
 case 9:return m::midpoint(unsigned(a),unsigned(b));
 case 10:return a<=8&&a*b<=c&&d==0;
 case 11:return a==b&&c==d&&e==1?f:0;
 case 12:return max(a,max(b,c))+d;
 case 13:return a>d&&b+d<c;
 case 14:return m::aimd(unsigned(a),unsigned(b),c,d,e,f,true,true);
 case 15:return 3+4*a;
 case 16:return 163831808+163840*(a-b)+368640*(c-d);
 case 17:return 160553728+138240*(a-b)+368640*(c-d)+(1100+49*(e-f))*1253376;
 case 18:return ns(a,busRate(b));
 case 19:return expert(a,b,c,d);
 case 20:return joint(a,b,c,d,e);
 case 21:return (a&255)+256*(a>>8);
 case 22:return a*34+b*50+c*(66+16*d);
 case 23:return a+b+c<d;
 case 24:return 3877872064ull+135*a-135*2097152+b+4569600;
 case 25:return c*a+c*b;
 case 26:return a<=b&&c<=d&&e<=f;
 case 27:return joint(0,a,b,0,0,true);
 default:return ~0ull;
 }
}
int main(){
 FILE* r=fopen("fixtures114.txt","rb"),*w=fopen("msvc.tsv","wb");
 if(!r||!w)return 1;
 U i=0,k,a,b,c,d,e,f;
 while(fscanf(r,"%llu%llu%llu%llu%llu%llu%llu",&k,&a,&b,&c,&d,&e,&f)==7){
  if(fprintf(w,"%llu\t%llu\t%llu\n",i++,k,replay(k,a,b,c,d,e,f))<0)return 2;
 }
 if(!feof(r)||i<20000)return 3;
 fclose(r);return fclose(w)!=0;
}

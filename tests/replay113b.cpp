#include "haro/prefill/cold_prefill.hpp"
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
using U=unsigned long long;
static U pad(U n){return (n+255)&~255ull;}
static U minhit(U n,U bonus,U d,U miss,U extra,U idle){
 U t=0,k=n+1;
 while(t<k){
  U m=t+(k-t)/2;
  if(m*bonus*d>n*miss+m*extra+idle)k=m;else t=m+1;
 }
 return t;
}
static U replay(U op,U a,U b,U c,U d,U e,U f){
 switch(op){
 case 0:return haro::cold::utf8_step(unsigned(a),unsigned(b));
 case 1:return a-a%b;
 case 2:return a!=d?0:b!=e?1:c!=f?2:3;
 case 3:case 4:{
   U work=a+b;
   for(U i=1;i<=c;++i){U t=(i+1)*a;work=(work<t?t:work)+b;}
   return op==3?work:(c+1)*(a+b)-work;
 }
 case 5:return a*b+(a+b)*c;
 case 6:return a*256*2*16*10;
 case 7:return 4096+a*c-b*d;
 case 8:return a*d+b*c;
 case 9:return e*(a*c)+c*b+d;
 case 10:return a*(7*4096ull+128)*128*128*32+b*2*128*128*128*32;
 case 11:return a*2*5000+(a*33554432+92)/93;
 case 12:return pad(a*32)+pad(4*a*(4+b))+pad((a+7)/8)+768;
 case 13:return minhit(a,b,c,d,e,f);
 case 14:return a==d&&b==e&&f==U(a<b);
 case 15:return a<b&&b*c<=b*d+a*c&&b*d<=(b-a)*e;
 case 16:return b==a?b:a;
 case 17:{U x=e>=f?c:d;for(U j=0;j<(e<f?e:f);++j)x=a*x+b;return x;}
 case 18:return a==1&&b==1&&c==1&&d==1&&e==1&&f==1;
 case 19:return c<=8&&a<b&&b<c;
 case 20:return a*3*524288;
 case 21:return (1+a+b)<<22;
 case 22:return b>=a&&d>=c&&f>=e;
 case 23:return c+a*b+d;
 case 24:return !(a^b)&&!(c^d)&&!(e^f);
 case 25:return a*b+c*d;
 case 26:return a&&a<=b&&b<=8&&c+a<=131072;
 default:return ~0ull;
 }
}
int main(){
 FILE* r=fopen("fixtures113B.txt","rb"),*w=fopen("msvc.tsv","wb");
 if(!r||!w)return 1;
 U i=0,k,a,b,c,d,e,f;
 while(fscanf(r,"%llu%llu%llu%llu%llu%llu%llu",&k,&a,&b,&c,&d,&e,&f)==7){
  if(fprintf(w,"%llu\t%llu\t%llu\n",i++,k,replay(k,a,b,c,d,e,f))<0)return 2;
 }
 if(!feof(r)||i<20000)return 3;
 fclose(r);return fclose(w)!=0;
}

// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include "haro/memory/memory_swarm.hpp"
#include <algorithm>
using U=unsigned long long;
U up(U n,U q){return n/q+(n%q!=0);}
U sub(U a,U b){return a<b?0:a-b;}
U cost(U a,U b,U c,U d,U e){
 U k=up(3*a,500),p=k*c*368640;
 return (e?up(p,e):0)+up(p,d)+up(64*a*c,300)+up(b*(256+32*k),d);
}
U replay(U op,U a,U b,U c,U d,U e,U f){
 switch(op){
 case 0:return sub(a,576)/64;
 case 1:return up(3*a,500);
 case 2:return a*368640;
 case 3:return cost(a,b,c,d,e);
 case 4:return a+b<c;
 case 5:return a&&a<=65535&&b>=65536&&b<=4194304&&b%64==0&&c*64+576==b&&d==368640*c&&e==1&&f==1;
 case 6:return (2097152-a)*4294967296ull+65536*b+c;
 case 7:return 790512+a+std::min(24576ull,b/512);
 case 8:return b==d&&a==e&&!f;
 case 9:return e==1||(a==1&&b==1&&c==1&&d==1);
 case 10:return !a&&!b&&!c;
 case 11:return a*b+c;
 case 12:return sub(a,1)*368640*b;
 case 13:return a<32?a:2*a;
 case 14:return a<32?a+32:2*a+1;
 case 15:return a==1&&c==41&&((b==1&&d==41&&e==0&&f==0)||(b==2&&d==52&&e==3&&f==17));
 case 16:return a==1&&b==1&&d>0&&d==e&&e<=c;
 case 17:return 128+34*a+448*b+2*c*d;
 case 18:return (a==16||a==32||a==64)&&b*8==a&&16*c==a&&d==16*a;
 case 19:return a+(b<<4);
 case 20:return a&15;
 case 21:return a>>4;
 case 22:return a==b&&a<c?a+1:0;
 case 23:return a==b&&c==1&&!d&&!e&&!f;
 case 24:return a&&a<4294967295ull&&!b&&!c&&d==1&&e>=512&&!f;
 case 25:return b==131072&&a+b+64*c<=d;
 case 26:return up(a,b);
 case 27:return b*b+a*a;
 case 28:return sub(a,c);
 case 29:return sub(b,d);
 case 30:return 128+34*a+448*b;
 case 31:return 128+32*a+2*b;
 case 32:return a&&a<=64&&!b&&!c&&!d&&!e&&!f;
 case 33:return c*(a*e+b)+d;
 case 34:return a&&a==b&&a==c&&a==d&&!e&&!f;
 case 35:return ((2097152-a)*4294967296ull+b)&0xffffffffull;
 default:return ~0ull;
 }
}
int main(){
 FILE* r=fopen("fixtures115.txt","rb"),*w=fopen("msvc.tsv","wb");
 if(!r||!w)return 1;
 U i=0,k,a,b,c,d,e,f;
 while(fscanf(r,"%llu%llu%llu%llu%llu%llu%llu",&k,&a,&b,&c,&d,&e,&f)==7){
  if(fprintf(w,"%llu\t%llu\t%llu\n",i++,k,replay(k,a,b,c,d,e,f))<0)return 2;
 }
 if(!feof(r)||i<20000)return 3;
 fclose(r);return fclose(w)!=0;
}

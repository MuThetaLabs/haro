// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <algorithm>
using Z=unsigned long long;
using I=long long;
static Z sq(Z a){return a*a;}
static Z replay(Z op,Z a,Z b,Z c,Z d,Z e,Z f){
 switch(op){
 case 0:return sq(a)+sq(b)==sq(c)&&c!=0;
 case 1:return sq(a*c+b*d)+sq(a*d>=b*c?a*d-b*c:b*c-a*d);
 case 2:return a*b+c*d==e*f;
 case 3:return (a*a+b*b)*c*c;
 case 4:return sq(a+b)+c*c==a*a+c*c;
 case 5:return a*b*c;
 case 6:return a&&a%8==0;
 case 7:return b&&a%8+b<=8&&c<=b;
 case 8:return a!=b&&a!=c&&b!=c;
 case 9:return a==1&&b==1&&c==1&&d==1&&e==1&&f==1;
 case 10:return a*a+b*b<=c*c;
 case 11:return sq(a*c+b*d)<=(a*a+b*b)*(c*c+d*d);
 case 12:return a+b*c;
 case 13:return std::min(a,b+c*d);
 case 14:return b+c<=a;
 case 15:return b<=a&&c<=a&&b*d+c*e<=a*(d+e);
 case 16:case 17:return a>0&&b*4096<=c*(b+a)&&c<=4096&&(op==16||(d<e&&f==0));
 case 18:return a*((1ULL<<(24-std::min(24ULL,b/4096)))+16);
 case 19:{if(a>98304)return 0;Z u=1ULL<<(24-(a+4095)/4096);return u>16?u-16:0;}
 case 20:{I w=12102203LL*(I(a)-2097152);return Z((w>0?w+8388607:w)/8388608+4000001);}
 case 21:return a*2*b;
 case 22:return a*d>4*b*c*e;
 case 23:return 2*(a*b+c)<d;
 case 24:return ((a+511)/512)*b*c*d;
 case 25:return (a|b|c|d|e)==0&&f;
 case 26:return a*b<=c*(a+d);
 case 27:return b<=a&&c<=d&&c*(a+d)<=d*(b+c);
 case 28:return a&&a<=512&&b<=8192&&c&&c<=4194304;
 case 29:return a<=b&&b<c;
 case 30:return a==b&&b==c&&d==e&&!f;
 case 31:return a<=8&&b<=64&&c<=64&&!d;
 case 32:{
   I x=(I(a)-2047)*(I(c%16)-8)+(I(b)-2047)*(I(c/16)-8)+I(d*e);
   if(x< -2097152||x>2097152)return 0;
   return std::min(f,replay(20,Z(x+2097152),0,0,0,0,0));
 }
 case 33:{
   Z z=c*replay(19,a,0,0,0,0,0),w=replay(18,d,b,0,0,0,0);
   if(!z||e>4096||4096*w>e*(z+w))return 0;
   return f*(z+w)>4*w?2:1;
 }
 case 34:{
   if(!c||a*a+b*b!=c*c)return 0;
   I x=I(d)-1024,y=I(e)-1024;
   I u=I(a)*x-I(b)*y,v=I(b)*x+I(a)*y;
   return Z(I(a)*u+I(b)*v+I(c*c)*1024);
 }
 case 35:return replay(18,d,std::max(a,b),0,0,0,0)+replay(18,e,std::max(a,c),0,0,0,0);
 default:return 0;
 }
}
int main(){
 FILE* r=fopen("fixtures119.txt","rb"),*w=fopen("msvc.tsv","wb");
 if(!r||!w)return 1;
 Z i=0,k,a,b,c,d,e,f;
 while(fscanf(r,"%llu%llu%llu%llu%llu%llu%llu",&k,&a,&b,&c,&d,&e,&f)==7){
  if(fprintf(w,"%llu\t%llu\t%llu\n",i++,k,replay(k,a,b,c,d,e,f))<0)return 2;
 }
 if(!feof(r)||i<20000)return 3;
 fclose(r);return fclose(w)!=0;
}

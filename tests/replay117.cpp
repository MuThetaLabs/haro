// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
using Z=unsigned long long;
using I=long long;
I fp(Z x){const int lut[]={0,1,2,3,4,6,8,12};return (x&8?-1:1)*lut[x&7];}
I code(Z kind,Z x){return kind==9?I(x)-8:kind==10?2*I(x)-7:fp(x);}
I leak(I a,I d,Z ok){a-=16;d-=128;return ok&&a>=-8&&a<=8&&d>=-64&&d<=64?a*d:0;}
bool safe(Z x,Z u=1){I y=I(x)-256;return u&&y>=-24*I(u)&&y<=48*I(u);}
Z replay(Z op,Z a,Z b,Z c,Z d,Z e,Z f){
 switch(op){
 case 0:return Z(code(9,a)+8);
 case 1:return Z(code(10,a)+7);
 case 2:return Z(fp(a)+12);
 case 3:return a>=127?999999:a<8?a:((8+(a&7))<<((a>>3)-1));
 case 4:return (a&~3ull)*8+((a&3)<<2)+(b&3)+((b&4)<<2);
 case 5:return (a&~31ull)+((a&12)<<1)+((a&16)>>2)+(a&3);
 case 6:return (a<<3)+b;
 case 7:return ((a>>b)&1)+(((c>>b)&1)<<1)+(((d>>b)&1)<<2);
 case 8:return (a>>(4*b))&15;
 case 9:case 10:case 11:return Z(1000000+I(c)*(I(a)*code(op,b)+I(e)*code(op,f))+I(a)*I(d));
 case 12:return safe(a,b);
 case 13:return !(a&&b)?2:!(safe(c)&&safe(d)&&safe(e));
 case 14:return !a||a>(1ull<<22)?2:b>c;
 case 15:return b<<a;
 case 16:return a*(b*c+d*e);
 case 17:return c&&(a==1||(!b&&(a==2||(a==3&&!(c&7)))));
 case 18:return 8-(a&7);
 case 19:return b&&(a&7)+b<=8&&c<=b;
 case 20:return Z(512+leak(I(a),I(b),c));
 case 21:return Z(512+64*I(a)+leak(I(b),I(c),d));
 case 22:return (a*b)<<11;
 case 23:return a<=4&&b==2;
 case 24:return 1ull<<a;
 case 25:return !(a|b|c|d|e)&&f&&f<=64;
 case 26:{Z q=a/b,r=a%b;return b*(q+(2*r>b||(2*r==b&&(q&1))));}
 case 27:return a?(a-1)>>3:0;
 case 28:return (a+7)>>3;
 case 29:return a&&a<b&&b<40;
 case 30:return a==0?b:a==1?c:999999;
 case 31:return a==b&&c==1&&d>e&&!f;
 default:return ~0ull;
 }
}
int main(){
 FILE* r=fopen("fixtures117.txt","rb"),*w=fopen("msvc.tsv","wb");
 if(!r||!w)return 1;
 Z i=0,k,a,b,c,d,e,f;
 while(fscanf(r,"%llu%llu%llu%llu%llu%llu%llu",&k,&a,&b,&c,&d,&e,&f)==7){
  if(fprintf(w,"%llu\t%llu\t%llu\n",i++,k,replay(k,a,b,c,d,e,f))<0)return 2;
 }
 if(!feof(r)||i!=42205)return 3;
 fclose(r);return fclose(w)!=0;
}

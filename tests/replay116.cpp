// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include "../src/skill_sleep_probes.cu"
using Z=unsigned long long;
Z sub(Z a,Z b){return a>b?a-b:0;}
Z price(Z n,Z l){return 93995008+167936*n+372736*l;}
Z replay(Z op,Z a,Z b,Z c,Z d,Z e,Z f){
 In116 v{U(a),U(b),U(c),0,{}};
 switch(op){
 case 0:return stepJson(U(a),U(b));
 case 1:return stepBracket(U(a),U(b));
 case 2:return schemaEval(v);
 case 3:return arithmeticEval(v);
 case 4:return stepCheck(U(a),U(b));
 case 5:return a>=512&&!b&&c>0&&c<=32&&!d&&e&&e<5000&&e<=f;
 case 6:return a==1&&b==1&&c==1&&d==1&&e==1&&f>=512;
 case 7:return a+(!c&&!d&&!e&&a<4294967295ull&&(b==1?f==1:f!=1&&a<4294967294ull));
 case 8:return a+c*d<b*d;
 case 9:return a==1||b==1||c==1;
 case 10:return price(a,b);
 case 11:return sub(a,price(b,0))/372736;
 case 12:return b<=4*c&&price(a,b)<=d;
 case 13:return (a+c)*(a*b*b+c*d*d)-(a*b+c*d)*(a*b+c*d);
 case 14:return a*b+d*e;
 case 15:return a*c+d*f;
 case 16:return a==f&&b==a+1&&b<4294967296ull&&c==1&&d==1&&e==1;
 case 17:return !(a||b||c||d);
 case 18:return a==1&&b==1&&!c&&!d;
 case 19:return 676*a+26*b+c;
 case 20:return a/676*10000+a/26%26*100+a%26;
 case 21:return a*4+3;
 case 22:return a*80+16+b;
 case 23:return a>0&&a<=32&&!(b||c||d||e||f);
 case 24:return sub(a,b)*c;
 case 25:return sub(a,576)/64;
 case 26:return a/64<=c&&c<=sub(b,1)/64;
 case 27:return b<=c?0:a/(b-c)+1;
 case 28:return 2*sub(a,1)+1;
 case 29:return 358611584+372736*a+167936*b;
 case 30:return 16*(a+1)+34;
 case 31:return a<=16000000&&!b&&c==1&&!d&&!e&&f==1;
 default:return ~0ull;
 }
}
int main(){
 FILE* r=fopen("fixtures116.txt","rb"),*w=fopen("msvc.tsv","wb");
 if(!r||!w)return 1;
 Z i=0,k,a,b,c,d,e,f;
 while(fscanf(r,"%llu%llu%llu%llu%llu%llu%llu",&k,&a,&b,&c,&d,&e,&f)==7){
  if(fprintf(w,"%llu\t%llu\t%llu\n",i++,k,replay(k,a,b,c,d,e,f))<0)return 2;
 }
 if(!feof(r)||i!=51251)return 3;
 fclose(r);return fclose(w)!=0;
}

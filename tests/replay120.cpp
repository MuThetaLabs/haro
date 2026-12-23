// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
using U=unsigned;
int halfunit(U x) {
 U v=(x&0x8fffU)^0x3b60U;
 int s=int((1024+(v&1023))<<((v>>10)&3));
 return v&32768 ? -s : s;
}
int nearest(int x) {
 int n=std::abs(x),step=1;
 while(n>=2048*step) step*=2;
 int t=n/step,rem=n%step;
 if(rem*2>step||(rem*2==step&&(t&1))) ++t;
 return x<0?-t*step:t*step;
}
void emit(int x){std::printf("\t%d",x);}
void c2(U k,U v) {
 U state=(v*0x9e3779b1U+0x7f4a7c15U)<<(22-k);
 U first=((state<<16)|(state>>16))*0x2c1b3c6dU+0x9e3779b9U;
 U next=first*0x297a2d39U+0x7f4a7c15U;
 emit(nearest(halfunit(first)+halfunit(next)));
 emit(nearest(halfunit(first>>16)+halfunit(next>>16)));
}
int coeff(U a,U j) {
 int v[128];
 for(U i=0;i<128;i++)v[i]=int((a*(i+1)+i*i)%31)-15;
 for(int d=1;d<128;d*=2)for(int i=0;i<128;i++)if(!(i&d)){
  int l=v[i],r=v[i+d];v[i]=l+r;v[i+d]=l-r;
 }
 return v[j];
}
int main(){
 auto in=std::fopen("fixtures120.txt","rb");
 if(!in||!std::freopen("msvc.tsv","wb",stdout))return 1;
 U op,a,b,c,d,e,f,index=0;
 while(std::fscanf(in,"%u %u %u %u %u %u %u",&op,&a,&b,&c,&d,&e,&f)==7){
  std::printf("%u\t%u",index++,op);
  if(op==0){
   U j=(a+7)/8,x=j*128*(8*b+2),y=128*(8*b+2)+32768*(1+j);
   U sh=20*a+384*j,sc=256*a;
   emit(x);emit(y);emit(sh);emit(sc);emit(x<y&&sh<2944&&sc<16512);
   emit(x+sh+sc+896*a+128*j*d);emit(y+2944+16512+896*128+128*d);
  }else if(op==1){
   U r=U(((uint64_t(c)<<32)|b)>>d);c2(a,r);c2(a,r>>a);
  }else if(op==2){
   int l=coeff(a,b),r=coeff(c,b);emit(l);emit(r);emit(l*r);
  }else if(op==3){
   U n=c*c+d*d,prod=a*c+b*d;
   int p=int(a*n)-int(c*prod),q=int(b*n)-int(d*prod);
   if(!n)n=1;
   emit(p);emit(q);emit(int(4*n*e)+p);emit(int(4*n*f)+q);emit(8*n);
  }else if(op==4){
   U t=c,u=c;
   for(U j=0;j<b;j++){
    t=(31*t+7+((a+j)>0&&(a+j)%8==0?19:0))%65521;
    u=(31*u+7+(j==0&&a>0&&a%8==0?19:0))%65521;
   }
   emit(t);emit(u);emit(b>0&&b<=8-a%8);
  }else if(op==5){emit(a<=64000&&b<=32&&!c&&!d&&e==1&&f<5000);emit(61984);}
  else if(op==6)emit(a==b&&a==128&&c>0&&c%128==0&&d>0&&d<=8&&e<=31743&&!f);
  else emit(e>0&&a*a+c*c==e*e&&b*b+d*d==e*e&&a*b==c*d);
  std::putchar('\n');
 }
 return std::ferror(in)||std::fflush(stdout);
}

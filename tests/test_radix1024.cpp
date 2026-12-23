// SPDX-License-Identifier: Apache-2.0
// Compare per-warp replay with both host selectors in this tree.
#include "haro/kernels/qsa_radix1024.hpp"
#include <array>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <stdexcept>
using U=std::uint32_t;
using V=std::vector<U>;
namespace orig=haro::phase102::qsa;
void check(bool p){if(!p)throw std::runtime_error("mismatch");}
static U key(U x){if((x&0x7fffffffU)>=0x7f800000u)return 0;
 return x==0x80000000u?x:((x>>31)?~x:x^0x80000000u);}
static U rounds=0,checks=0;
static V replay(const V& words,U n,U k){
 bool page=k!=2051;U size=page?n/64:(n+3)/4;
 check(words.size()==(page?size:n/4+1));
 V codes;
 codes.reserve(words.size());
 for(auto x:words){if(!key(x))return {};codes.push_back(key(x));}
 auto mass=[&](U i){return page?1u:std::min(4u,n-4*i);};
 U left=k,pref=0,mask=0;
 for(int sh=24;sh>=0;sh-=8){
  U hist[32][256]={};
  for(U base=0;base<size;base+=32){
   U w=(base>>5)&31;
   U counts[256]={},pending[32]={},taken[32]={},all=0;
   for(U i=base;i<std::min(size,base+32);++i){
    if((codes[i]&mask)!=pref)continue;
    U d=(codes[i]>>sh)&255;
    if(!counts[d]){pending[d&31]|=1u<<(d>>5);all|=1u<<(d&31);}
    counts[d]+=mass(i);
   }
   // Simulate bank waves. The lane order inside a bank is irrelevant to distinct integer counters.
   U it=0;
   while(all){
    U live=all;
    for(U b=0;b<32&&live;++b)if(live&(1u<<b)){
     U v=pending[b];U j=0;
     while((v&(1u<<j))==0)++j;
     U d=b+j*32;check(!taken[b]);taken[b]=1;
     hist[w][d]+=counts[d];pending[b]&=pending[b]-1;
     if(!pending[b])all&=~(1u<<b);
     live&=~(1u<<b);++checks;
    }
    std::fill_n(taken,32,0u);++it;
   }
   rounds=std::max(rounds,it);check(it<=8);
  }
  bool found=false;
  for(int d=255;d>=0;--d){
   U m=0;for(auto& row:hist)m+=row[d];
   if(left<=m){pref|=U(d)<<sh;found=true;break;}
   left-=m;
  }
  check(found);mask|=255u<<sh;
 }
 U eq[32]={},hi[32]={};
 for(U w=0;w<32;++w)for(U i=size*w/32;i<size*(w+1)/32;++i){
  if(codes[i]==pref)eq[w]+=mass(i);
  if(codes[i]>pref)hi[w]+=mass(i);
 }
 V out(k,0xffffffffu);U rank=0;
 for(U w=0;w<32;++w){
  U q=std::min(left,eq[w]),p=rank;
  left-=q;rank+=hi[w]+q;
  for(U block=size*w/32;block<size*(w+1)/32;block+=32){
   U cum=0,total=0;
   for(U i=block;i<std::min(block+32,size*(w+1)/32);++i){
    U prev=cum;cum+=codes[i]==pref?mass(i):0;
    U take=codes[i]>pref?mass(i):std::min(q,cum)-std::min(q,prev);
    for(U j=0;j<take;++j){
     check(p+total<k&&out[p+total]==0xffffffffu);
     out[p+total++]=page?i:4*i+j;
    }
   }
   p+=total;q-=std::min(q,cum);
  }
  check(p==rank&&!q);
 }
 check(rank==k&&!left);
 return out;
}
static U mix(U& state){state^=state<<13;state^=state>>17;state^=state<<5;return state;}

// Extra boundary and host binding checks. Device pointers are never dereferenced.
static void constraints() {
 using namespace haro::phase102::qsa;
 auto dev=DeviceLimits{120,1024,32,33932};
 V lens{65536},map(1024);
 std::iota(map.begin(),map.end(),0u);
 auto ptr=[](std::uintptr_t i){return reinterpret_cast<U*>(i);};
 RadixLayout b{16385,2051,2051,{ptr(256),16385},{ptr(100000),1},
               {ptr(110000),2051},{ptr(120000),1}};
 check_radix(b,lens,{},dev);
 auto reject=[&](auto f){
    try { f(); } catch (const std::runtime_error&) { return; }
    check(false);
 };
 for (U bad : {0x7fc00000u,0x7f800000u,0xff800000u}) {
    for (auto j : {0u,123u,16383u,16384u}) {
        V x(16385); x[j]=bad;
        reject([&]{ (void)select_cpu(x,65536); });
        check(replay(x,65536,2051).empty());
    }
 }
 reject([&]{check_device({120,1024,32,33931});});
 reject([&]{check_device({89,512,32,49152});});
 reject([&]{check_device({86,1024,64,49152});});
 reject([&]{check_radix(b,V(17,65536),{},dev);});
 reject([&]{check_radix(b,{65535},{},dev);});
 auto a=b; a.status.data=a.output.data;
 reject([&]{check_radix(a,lens,{},dev);});
 a=b; a.stride-=1;
 reject([&]{check_radix(a,lens,{},dev);});
 a=b; a.output.words-=1;
 reject([&]{check_radix(a,lens,{},dev);});
 b.k=128;
 check_radix(b,lens,map,dev);
 reject([&]{check_radix(b,{65537},map,dev);});
 map[11]=10;
 reject([&]{check_radix(b,lens,map,dev);});
}

int main(){
 constraints();
 U cases=0,ids=0,invalid=0;
 for(U base=65536;base<=4194304;base*=2)for(U k:{48u,128u,2051u})for(U q=0;q<16;++q){
  U n=base;
  if(k==2051&&q>=12)n=base==4194304?base-(q-12):base+(q-12);
  V w(k==2051?n/4+1:n/64);U seed=q*179+17;
  for(U i=0;i<w.size();++i){
   U x=mix(seed);
   switch(q){
   case 0:w[i]=0x3f800000;break;
   case 1:w[i]=(x&1)<<31;break;
   case 2:w[i]=0x40000000+(x&7);break;
   case 3:w[i]=0x3f800000+(i%8)*32;break;
   case 4:w[i]=(i%2)?0xff7fffff:0x7f7fffff;break;
   case 5:w[i]=0x80000001+i%32;break;
   case 6:w[i]=i;break;
   case 7:w[i]=U(w.size())-i;break;
   default:w[i]=(x&0x7fffffffu)>=0x7f800000u?0:x;
   }
  }
  if(q>=13&&k==2051)w.back()=0x7f7fffffu;
  V actual=replay(w,n,k),reference;
  if(k==2051){reference=orig::numeric_reference(w,n);check(reference==orig::select_cpu(w,n));}
  else{V seq(w.size());std::iota(seq.begin(),seq.end(),0u);reference=orig::splat_page_control(w,seq,k);}
  check(actual==reference);++cases;ids+=k;
  if(q==0)for(U bad:{0xff800000u,0x7f800000u,0xffc00001u,0x7f800001u})
   for(auto j:{size_t(0),w.size()/2,w.size()-1}){
    auto old=w[j];w[j]=bad;check(replay(w,n,k).empty()&&orig::key(bad)==0);w[j]=old;++invalid;
   }
 }
 // Identity-page fast path must not be applied to nonidentity or repeated IDs.
 check(orig::splat_page_control({0,0,0},{9,9,1},2)==V({1,9}));
 check(orig::splat_page_control({0,0},{9,1},1)==V({9}));
 check(cases==336 && ids==249424 && invalid==252 && rounds==8 && checks==23132935);
 std::printf("%u %u %u %u %u\n",cases,ids,invalid,rounds,checks);
}
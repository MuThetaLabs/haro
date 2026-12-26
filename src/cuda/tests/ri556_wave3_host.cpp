// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri556_wave3.hpp"
#include "haro/core/ri549.hpp"
#include "haro/kernels/window_limits.hpp"
#include <array>
#include <vector>
#include <stdexcept>
using namespace haro;
static_assert(kernels::kWindowMaxT==48 && sizeof(mih6::Expert)==16);
#define CHECK(v) do { if(!(v)) {std::fprintf(stderr,"failed %d %s\n",__LINE__,#v); std::exit(1);} } while(0)

static void ring() {
    constexpr int sink=12, cap=129;
    for(int base:{0,9,63,64,65,134,269,4194200})for(int keep=1;keep<=48;++keep) {
        std::array<int,cap+sink> live{}, image{}, expected{};
        auto address=[=](int p){return p<sink?p:sink+(p-sink)%cap;};
        for(int i=0;i<cap+sink;++i)live[i]=-1-i;
        expected=image=live;
        for(int j=0;j<48;++j) {
            image[address(base+j)]=base+j;
            if(j<keep)expected[address(base+j)]=base+j;
        }
        for(int p=base+keep;p<base+48;) {
            auto run=w3::rejected_run(p,base+48,sink,cap);
            const int start=(run.sink?0:sink)+run.offset;
            CHECK(run.count>0 && start==address(p) && start+run.count<=cap+sink);
            std::copy_n(live.begin()+start,run.count,image.begin()+start);
            p+=run.count;
        }
        CHECK(image==expected);
        CHECK(w3::ready(base+keep,base,0)==0);
    }
    for(int p:{63,64,65,127,128})CHECK(w3::ready(64+256+p,64,256)==p/64);
}
static void receipts() {
    for(unsigned n=1;n<=512;++n) {
        unsigned at=0;
        for(unsigned j=0;j<w3::owners(n);++j) {
            const unsigned rows=w3::cut(n,j+1)-w3::cut(n,j);
            CHECK(at==w3::cut(n,j) && rows>0 && rows<=48);
            uint32_t s[12]={0,0,0,0,16*17+j+1,40,rows*320,16*17+j+1,at,rows,
                            ri556::mask(rows),ri556::mask(rows>32?rows-32:0)};
            CHECK(w3::complete(s,17,n,j) && !w3::complete(s,18,n,j));
            for(auto& x:s){x^=1; CHECK(!w3::complete(s,17,n,j)); x^=1;}
            at+=rows;
        }
        CHECK(at==n);
    }
}
static void batch(int c,int fault=0) {
    int32_t ids[48]{};
    int slots[48]{},keep[48]{},visits[48]{};
    int64_t pos[48]{};
    const int w=w3::width(c);
    for (int prev=1;prev<=48;prev++) for (int left=0;left<=7;left++) {
        const int ready=w3::width(prev)-1;
        const int count=w3::valid_drafts(c,left,ready);
        CHECK(count==std::min({w-1,ready,left}));
    }
    CHECK(w3::valid_drafts(2,7,1)==1 && w3::valid_drafts(0,7,7)==0);
    int root=0;
    CHECK(w==std::min(8,std::max(2,48/c)) && w3::windows(c)==(c>24?2:1));
    for(int k=0;k<w3::windows(c);++k) {
        const int a=w3::group(c,k), n=a*w;
        CHECK(n<=48 && n>0);
        for(int j=0;j<a;++j) {
            int b=(root++ + 3)%c;
            visits[b]++;
            keep[b]=1+b%w;
            for(int l=0;l<w;++l) {
                int t=j*w+l;
                pos[t]=61+l;slots[t]=b;ids[t]=100*b+l;
            }
        }
        ri549::Window r;
        CHECK(!r.bind(slots,n,ids,pos,c,48,248320));
        CHECK(r.groups==a && r.accepts(slots,n,ids,keep,c));
        ri556::Key key{11,17,19,23,2};
        ri556::Flight6 fl;
        CHECK(!fl.reserve(key,n,ri556::Route::batch,true,0,slots,ids,pos,0,c));
        CHECK(fl.reserve(key,n,ri556::Route::batch,false,0,slots,ids,pos,0,c) && fl.start());
        ri554::Journal accepted;
        CHECK(accepted.batch(n,slots,keep,c));
        if(fault) {
            auto bad=key;
            if(fault==1)++bad.epoch;
            CHECK(!fl.join(fl.nonce+(fault==2),bad,true,false,fault==3));
            CHECK(!fl.publish(fl.nonce,key,accepted) && !fl.accepted.rows);
            continue;
        }
        CHECK(fl.join(fl.nonce,key,true,false,false) && fl.validate(true,true));
        ids[1]++;CHECK(!r.accepts(slots,n,ids,keep,c));ids[1]--;
        auto b=slots[0];int saved=keep[b];keep[b]=w+1;
        CHECK(!r.accepts(slots,n,ids,keep,c));keep[b]=saved;
        CHECK(fl.publish(fl.nonce,key,accepted));
        int t=0;
        for(int j=0;j<n;j+=w) {
            int count=keep[slots[j]];
            int32_t accepted_pos[50]{};
            CHECK(ri549::prefix(accepted_pos,w,pos+j,count)==(count>=3));
            for(int q=0;q<w;++q) {
                CHECK(accepted_pos[q+2]==(q<count?61+q:-1));
                if(q<count)CHECK(fl.accepted.indices[t++]==j+q);
            }
        }
        CHECK(t==fl.accepted.rows && fl.retire(true) && fl.release());
    }
    for(int i=0;i<c;++i)CHECK(visits[i]==1);
}
static void jobs(unsigned k,bool edge) {
    CHECK(mih6::expert_bytes(k)==49152u*(4*k+1));
    std::array<std::vector<int>,256> hits;
    std::array<int,4096> written{};
    int dst=0;
    for(int round=0;round<17;++round)for(int e=0;e<(round<9?256:224);++e)hits[e].push_back(dst++);
    if(edge) {
        hits[0]={8*46,8*47,8*48};
        CHECK(ri556::width(unsigned(hits[0].size()),true)==8 && ri556::width(2,true)==2);
        return;
    }
    CHECK(dst==4096);
    unsigned q16=0,q2=0,packet=0;
    for(auto& list:hits) {
        unsigned left=unsigned(list.size()),i=0;
        CHECK(((left|(k<<10))>>10)==k);
        while(left) {
            unsigned q=ri556::width(left,true),take=std::min(q,left);
            if(packet+take>48)packet=0;
            packet+=take;CHECK(packet<=48);
            q16+=q==16;q2+=q==2;
            for(unsigned u=0;u<take;++u,++i) {
                CHECK(!i || list[i-1]<list[i]);
                CHECK(++written[list[i]]==1);
            }
            left-=take;
        }
    }
    CHECK(q16==256 && q2==224);
    for(int n:written)CHECK(n==1);
    for(unsigned n:{256u,512u})CHECK(((n|(k<<10))&1023)==n);
}
int main(int argc,char** argv) {
    using namespace w3;
    CHECK(argc==2);const std::string arg=argv[1];
    if(arg=="auto") {
        for(int n:{65536,131072,262144,262145,524288,1048576,4194304}) {
            CHECK(decide(n,2,true,2,false)==(n<=262144?Kv::dense:Kv::pages));
            CHECK(decide(n,0,true,0,false)==Kv::dense && decide(n,1,true,2,false)==Kv::pages);
            CHECK(decide(n,2,false,2,false)==Kv::pages && decide(n,2,false,2,true)==Kv::reject);
            CHECK(decide(n,1,true,0,false)==Kv::reject && decide(n,0,false,0,false)==Kv::reject);
        }
    } else if(arg=="placement") {
        for(int m=0;m<16;++m) {
            CHECK(placement(m&1,m&2,m&4,m&8,2)==(m==1 || m==5 || m==14));
            CHECK(!placement(m&1,m&2,m&4,m&8,0));
        }
    } else if(arg=="wrap")ring();
    else if(arg=="lease") {
        CHECK(disjoint({1,200},{201,9}) && !disjoint({2,200},{201,9}));
        CHECK(!disjoint({UINTPTR_MAX-1,256},{3,8}) && !disjoint({1,256},{0,24}));
    } else if(arg=="capacity") {
        constexpr uint64_t Gi=1ull<<30,slot=ri548::compact_bytes(4096);
        // Same calibrated free space as the 24 GiB Balanced example.
        const auto free=24*Gi-5048543354ull-7650451456ull-slot;
        CHECK(max_slots(slot,free,24*Gi,4096)==174);
        CHECK(protected_budget(174,slot,free,24*Gi,4096).fits());
        CHECK(!protected_budget(175,slot,free,24*Gi,4096).fits());
        CHECK(slot==48167936 && extra(512)==21610496);
        for(int c:{32,64,128,256,512}) {
            auto x=protected_budget(c,slot,96*Gi,96*Gi,4096);
            CHECK(x.fits() && x.required>ri548::budget(c,slot,96*Gi,96*Gi).required);
            CHECK(!protected_budget(c,slot,x.required-1,96*Gi,4096).fits());
        }
        CHECK(!protected_budget(64,UINT64_MAX,96*Gi,96*Gi,4096).fits());
    } else if(arg=="pooled") {
        std::vector<int> base(4096/4+2,-1),dense(base);
        for(unsigned pos=0;pos<4096;++pos) {
            unsigned first=pool_start(pos);
            int pair[2]={base[first],base[first+1]};
            if(!pos || (pos%4)==3) {
                pair[0]=int(pos);
                dense[pos/4]=int(pos);
                if(pos)pair[1]=dense[pos/4+1]=0;
            }
            for(unsigned block=0;block<=(pos+1)/4;++block)
                CHECK((block<first?base[block]:pair[block-first])==dense[block]);
            CHECK(pos%4!=3 || base[first]!=int(pos));
            std::copy_n(pair,2,base.begin()+first);
            CHECK(base==dense);
        }
    } else if(arg=="coverage") {
        for(unsigned lo:{3u,4u})for(int n:{1,16,32,48}) {
            std::vector<uint32_t> trace(40*48*256);
            for(int l=0;l<40;++l)for(int r=0;r<n;r+=7)for(int j=0;j<256;++j)
                trace[(l*48+r)*256+j]=((lo+j%4)<<8)+(j<8?std::min(7,n-r):0);
            CHECK(covered(trace.data(),48,n,lo));
            auto& word=trace[39*48*256];
            word--;CHECK(!covered(trace.data(),48,n,lo));
            word=0;CHECK(!covered(trace.data(),48,n,lo));
        }
    } else if(arg=="host_memory") {
        CHECK(host_bytes(4194304,2)==45ull<<30);
        CHECK(host_bytes(65536,1)==360ull<<20);
        CHECK(host_bytes(4194305,1)==0 && host_bytes(1,50)==0);
    } else if(arg=="tickets")receipts();
    else if(arg=="prefix")for(int n=2;n<=48;++n)batch(n);
    else if(arg=="stale")for(int i=1;i<=3;++i)batch(48,i);
    else if(arg=="boundary")jobs(3,true);
    else if(arg=="stress")jobs(7,false);
    else if(arg[0]=='k')jobs(arg[1]-'0',false);
    else batch(std::stoi(arg));
}

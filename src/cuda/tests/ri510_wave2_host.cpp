// SPDX-License-Identifier: Apache-2.0
#include "haro/core/wave2_layout.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <numeric>
#include <utility>
namespace w=haro::wave2;
#define CHECK(x) do { if(!(x)) throw std::runtime_error(#x " at "+std::to_string(__LINE__)); }while(0)
static constexpr int tiles[]={32,48,64};
static constexpr int sizes[]={64,96,128,256,512};
static void lease(w::Forest& f,int r,int i) {
    auto& l=f.lease[r];
    l={};l.slot=2*r;l.pos=1024+31*r;l.limit=262144;l.allowance=512;
    l.epoch=r+100;l.tenant=r+300;l.kv=r+200;l.model=4;l.node=uint16_t(i);
    l.prev[0]=10000+2*r;l.prev[1]=10001+2*r;
}
static w::Forest make(int n,int p,int shape) {
    w::Forest f{};
    int nr=shape==3?32:1;
    for(int j=0;j<n;++j) {
        int up=j-1;
        if(shape==1 && j>=p && j%p==0) up=j/2-1;
        if(shape==2) up=j==0?-1:(j-1)/2;
        if(shape==3) up=j<nr?-1:j-nr;
        if(up<0) lease(f,j,j);
        f.node[j].parent=uint16_t(up);f.node[j].token=j;
    }
    CHECK(f.build(n,p,nr,37,13));
    return f;
}
static void view(const w::Forest& f) {
    int n=f.h.rows;
    std::vector<int> mark(n);
    for(int row=0;row<n;++row) {
        const auto& node=f.node[row];auto& b=f.bind[row];const auto& l=f.lease[b.root];
        CHECK(b.slot==l.slot && b.epoch==l.epoch && b.pos==l.pos+node.depth);
        CHECK(node.tin<node.tout && node.tout<=n && f.node[node.tin].order==row);
        std::fill(mark.begin(),mark.end(),0);
        int d=0;
        for(int j=row;j>=0;j=f.parent(j)) {mark[j]=1;++d;}
        CHECK(d==1+node.depth);
        for(int i=0;i<n;++i) CHECK(f.visible(row,i)==bool(mark[i]));
        int32_t prev[2];f.history(row,prev);
        int u=f.parent(row);
        CHECK(prev[1]==(u<0?l.prev[1]:u));
        CHECK(prev[0]==(u<0?l.prev[0]:(f.parent(u)<0?l.prev[1]:f.parent(u))));
    }
}
static void dfs(const w::Forest& f) {
    // Each node's uncompressed scalar state is the oracle. Test the same
    // event format against a bounded stack and replay the accepted rank log.
    std::array<float,512> full{},decay{},log{};
    std::array<float,9> saved{};
    float state=0;int top=0,peak=0,n=0;
    for(unsigned i=0;i<f.h.rows;++i) {
        int up=f.parent(i);
        float prev=up<0?float(f.bind[i].root+1):full[up];
        float key=float(i%7+1)/8, alpha=i%19 ? .9375f : 0.f;
        float u=(float(i%23)-alpha*prev*key)*.125f;
        log[i]=key*u;decay[i]=alpha;full[i]=std::fma(alpha,prev,log[i]);
    }
    for(unsigned i=0;i<f.h.event_count;++i) {
        auto e=f.code[i];int frame=(e>>16)&255,t=e&65535;
        switch(e>>24) {
            case w::visit:
                CHECK(top==frame);
                if(f.parent(t)<0) {CHECK(!top);state=float(f.bind[t].root+1);}
                CHECK(f.node[t].tin==n++);
                state=std::fma(decay[t],state,log[t]);CHECK(state==full[t]);break;
            case w::save:
                CHECK(frame==top && top<9);saved[top++]=state;peak=std::max(peak,top);break;
            case w::restore:
                CHECK(top>0 && frame==top-1);state=saved[--top];CHECK(state==full[t]);break;
            default:CHECK(false);
        }
    }
    CHECK(!top && n==int(f.h.rows) && peak==f.peak && peak<=9);
    CHECK(f.h.event_count<=3*f.h.rows-2*f.h.root_count);
    for(int i=0;i<n;++i) {
        float y=float(f.bind[i].root+1);
        for(int j=0;j<n;++j) if(f.visible(i,j)) y=std::fma(decay[j],y,log[j]);
        CHECK(full[i]==y);
    }
}
static void memory() {
    constexpr size_t payload[]={306782208,383100416,459418880,764692224,1375238912};
    for(int j=0;j<5;++j) {
        w::Layout l(sizes[j]); CHECK(l.bytes==payload[j] && l.cap==sizes[j]);
        for(int i=0;i<w::banks;++i) {
            CHECK(l.a[i].fits(l.bytes) && !(l.a[i].off%256));
            if(i) CHECK(l.a[i].off>=l.a[i-1].off+l.a[i-1].bytes);
        }
        for(int i=0;i<w::tables;++i) CHECK(l.r[i].fits(l.a[w::route].bytes) && !(l.r[i].off%256));
        CHECK(l.r[w::work].bytes==393*4);
        CHECK(l.a[w::scale_plan].bytes==15524ull*sizes[j]+31);
        for(auto ceiling:{w::cap86,w::cap120}) {
            w::u64 a=0,b=0;
            auto n=l.bytes+w::stack_bytes;
            CHECK(w::admit(l,ceiling,ceiling-n,n,0,0,256,a,b));
            CHECK(!w::admit(l,ceiling,ceiling-n+1,n,0,0,256,a,b));
            CHECK(!w::admit(l,ceiling,ceiling-n,n-1,0,0,256,a,b));
            CHECK(!w::admit(l,ceiling,0,n,1,0,256,a,b));
            CHECK(!w::admit(l,ceiling,0,n,0,UINT64_MAX,256,a,b));
        }
    }
    w::u64 x=0;
    CHECK(!w::product(UINT64_MAX,2,x) && !w::align(UINT64_MAX-5,256,x));
    CHECK(!w::add(UINT64_MAX,1,x) && !w::align(7,3,x));
    CHECK(!w::Layout(511).cap && !w::Layout(0).cap && !w::bucket(-1) && !w::bucket(513));
    CHECK(w::cap86==24910810316ull && w::cap120==98784247808ull);
}
static void routes(int n,int scenario) {
    int H=8*n,ch=(H+127)/128;
    std::vector<int> ids(H),dst(H,-1),ref(H),hist(ch*256);
    int base[257]{},g=0,eight=0,sixteen=0;
    for(int d=0;d<H;++d) {
        ids[d]=scenario==0?d%8:scenario==1?d%256:((d/8)*73+7*(d%8))%256;
        ++hist[(d/128)*256+ids[d]];ref[d]=d;
    }
    for(int e=0;e<256;++e) {
        int count=0;
        for(int j=0;j<ch;++j) {
            int& cell=hist[j*256+e];int a=cell;cell=count;count+=a;
        }
        base[e+1]=base[e]+count;g+=count!=0;
        for(int t=0;t<count;t+=16) (count-t<=8?eight:sixteen)++;
    }
    CHECK(base[256]==H && g==(scenario==0?8:scenario==1?std::min(H,256):g));
    for(int d=0;d<H;++d) {
        int e=ids[d],j=base[e]+hist[d/128*256+e];
        for(int x=d/128*128;x<d;++x) j+=ids[x]==e;
        CHECK(j<base[e+1] && dst[j]==-1);dst[j]=d;
    }
    std::stable_sort(ref.begin(),ref.end(),[&](int x,int y){return ids[x]<ids[y];});
    CHECK(dst==ref);
    uint32_t bitmap[393];
    std::fill_n(bitmap,393,~0u);
    for(int lane=0;lane<128;++lane) for(int j=lane;j<137;j+=128) bitmap[j]=0;
    for(int d:dst) {
        uint32_t bit=1u<<(d&31);CHECK(!(bitmap[d>>5]&bit));bitmap[d>>5]|=bit;
        bitmap[128+(ids[d]>>5)]|=1u<<(ids[d]&31);
    }
    CHECK(!bitmap[136]);
    if(n==512 && scenario==1) {
        CHECK(g==256 && H==4096 && ch==32 && sixteen==256 && !eight);
        for(int i=0;i<136;++i) CHECK(bitmap[i]==~0u);
    }
    const uint32_t q=77;
    uint32_t words[64]{};
    words[4]=q;words[5]=41*q+40;words[6]=(eight?1:0)|(sixteen?2:0);
    words[7]=40*(eight+sixteen);words[8]=40*eight;words[9]=40*sixteen;
    words[10]=40*(eight*8+16*sixteen-H);words[11]=40*H;
    CHECK(w::complete(q,n,words));
    for(int j:{0,3,4,5,6,7,8,9,10,11}) {
        words[j]^=1;CHECK(!w::complete(q,n,words));words[j]^=1;
    }
}
static void paths(int shape) {
    auto f=make(512,48,shape);auto original=f;
    w::Result a{};a.nonce=13;a.epoch=37;
    std::fill_n(a.pick,512,125);
    for(int j=511;j>0;--j) if(f.parent(j)>=0) a.pick[f.parent(j)]=j;
    auto stop=[](int t){return t==248046 || t==248044;};
    CHECK(f.winners(a.pick,stop));CHECK(w::valid_paths(original,a,f,a));
    if(shape==0) CHECK(f.lease[0].keep==512);
    for(int j=0;j<int(f.h.root_count);++j) {
        auto l=f.lease[j];
        if(shape==3) CHECK(l.keep==16 && l.first==16*j);
        for(int h=0;h<l.keep;++h) {
            int t=f.node[l.first+h].path;
            CHECK(f.bind[t].root==j && f.bind[t].pos==l.pos+h);
        }
    }
    auto bad=f;bad.lease[0].epoch++;CHECK(!w::valid_paths(original,a,bad,a));
    bad=f;bad.node[1].path=65535;CHECK(!w::valid_paths(original,a,bad,a));
    bad=f;bad.h.arena++;CHECK(!w::valid_paths(original,a,bad,a));
    bad=f;bad.lease[0].first=1;CHECK(!w::valid_paths(original,a,bad,a));
    bad=f;bad.lease[0].kv++;CHECK(!w::valid_paths(original,a,bad,a));
    auto b=a;++b.nonce;CHECK(!w::valid_paths(original,a,f,b));
    b=a;b.pick[0]^=1;CHECK(!w::valid_paths(original,a,f,b));
    if(shape==0) for(int h=0;h<512;++h) {
        b=a;b.pick[h]=(h&1)?248046:248044;
        auto trial=original;CHECK(trial.winners(b.pick,stop));
        CHECK(trial.lease[0].keep==h+1 && w::valid_paths(original,b,trial,b));
        if(h<511) CHECK(!w::valid_paths(original,b,f,b));
    }
}
static void head(int n) {
    for(int t=0;t<n;++t) {
        int answer=-1,ref=-1;float best=-INFINITY,target=-INFINITY;
        const int peak=(t*4903+248319)%w::vocab;
        int count=0;
        for(int l=0;l<w::vocab;l+=w::band) {
            int k=-1;float tile=-INFINITY;
            int end=std::min(w::vocab,l+w::band);
            for(int j=l;j<end;++j) {
                float y=(j==peak || (t%2 && j==4095))?2.f:float((j+t)%127)/128;
                if(y>target) {ref=j;target=y;}
                CHECK(w::merge(y,j,tile,k));
            }
            CHECK(w::merge(tile,k,best,answer));++count;
        }
        CHECK(count==61 && target==best && answer==ref);
        CHECK(!w::merge(NAN,2,best,answer) && !w::merge(INFINITY,1,best,answer));
    }
}
static void reject() {
    auto f=make(64,32,0);
    auto fails=[&](w::Forest q){return !q.build(64,32,1,2,3);};
    auto a=f;a.node[2].parent=2;CHECK(fails(a));
    a=f;a.node[2].token=w::vocab;CHECK(fails(a));
    a=f;a.node[17].parent=0;a.node[17].token=1;CHECK(fails(a));
    a=f;a.lease[0].limit=1024+63;CHECK(fails(a));
    a=f;a.lease[0].epoch=0;CHECK(fails(a));
    a=f;a.node[1].parent=w::root_id;CHECK(fails(a));
    a=make(512,64,3);a.lease[31].slot=a.lease[0].slot;CHECK(!a.build(512,64,32,1,1));
    CHECK(!f.build(64,16,1,1,1) && !f.build(64,32,1,1,w::max_nonce+1));
}
static void seed() {
    w::Seeder s;w::Forest f{};lease(f,0,0);
    int ids[]={21,22,23,248044,100};
    auto stop=[](int t){return t==248044 || t==248046;};
    int n=s.propose(f,512,ids,5,{1,2,3},-1,stop);
    CHECK(n==3 && f.build(n,48,1,1,1));
    w::Result p{};p.pick[0]=22;p.pick[1]=23;p.pick[2]=77;
    CHECK(f.winners(p.pick,stop) && f.lease[0].keep==3 && p.pick[2]==77);
    n=s.propose(f,512,ids,3,{1,2,3},77,stop);
    CHECK(n==512 && f.build(n,64,1,1,2) && f.parent(384)==0);
    p.pick[0]=77;p.pick[384]=3;
    CHECK(f.winners(p.pick,stop) && f.node[1].path==384);
    CHECK(!f.visible(384,383) && f.visible(384,0));
    for(int r=0;r<32;++r) {
        lease(f,r,16*r);int anchor=70+r;
        CHECK(s.propose(f,16,&anchor,1,{anchor},-1,stop,16*r)==16);
        for(int j=0;j<16;++j) p.pick[16*r+j]=anchor;
    }
    CHECK(!s.propose(f,16,ids,1,{},-1,stop,497));
    CHECK(f.build(512,48,32,2,3) && f.winners(p.pick,stop));
    for(int r=0;r<32;++r) {
        CHECK(f.lease[r].first==r*16 && f.lease[r].keep==16);
        CHECK(f.parent(r*16)==-1 && f.parent(r*16+15)==r*16+14);
        CHECK(!f.visible(r*16+15,16*((r+1)%32)));
    }
}
int main(int argc,char** argv) {
    try {
        CHECK(argc==2);std::string arg=argv[1];
        if(arg=="arena") memory();
        else if(arg=="reject") reject();
        else if(arg=="seed") seed();
        else if(arg=="rollback") for(int j=0;j<4;++j) paths(j);
        else if(arg=="head") head(512);
        else if(arg=="routes") for(int n:{1,7,17,33,64,96,128,255,256,511,512})
            for(int scenario=0;scenario<3;++scenario) routes(n,scenario);
        else if(arg=="forest") for(int p:tiles) {auto f=make(512,p,3);view(f);dfs(f);}
        else {
            const int n=std::stoi(arg);CHECK(n>0 && w::bucket(n)==n);
            for(int p:tiles) for(int j=0;j<3;++j) {
                auto f=make(n,p,j);view(f);dfs(f);
                if(!j) CHECK(!f.peak && f.node[n-1].depth==n-1);
            }
        }
        std::printf("Wave 2 %s PASS\n",argv[1]);return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}

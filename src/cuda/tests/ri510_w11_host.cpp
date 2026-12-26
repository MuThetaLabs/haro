// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri510_w11.hpp"
#include "haro/kernels/mih5_v3.hpp"
#include "haro/artifact/mih5.hpp"
#include <cstdio>
#include <stdexcept>
#include <limits>
#include <string>

namespace {
using namespace haro;
using namespace ri510;
namespace gpu=haro::kernels::mih5;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
constexpr int vocab=248320;
Tree spine(int n) {
    Tree t{}; t.n_nodes=0; t.spine_len=n;
    for(int i=0;i<n;++i) CHECK(add(t,i-1,100+i,vocab,vxdf::NodeOrigin::Lookahead));
    return t;
}
void append(Tree& t,int p,int token) {
    CHECK(add(t,p,token,vocab,vxdf::NodeOrigin::Lookahead));
    t.continuing=true;
}
void stop_sets() {
    for(int id:{248044,248046}) {
        CHECK(request_stop({248044,248046},id));
        CHECK(!request_stop({},id) && !request_stop({123},id));
        CHECK(request_stop({id,id},id) && !request_stop({496090-id},id));
    }
    CHECK(request_stop({123},123) && !request_stop({248046,248044},123));
}
void surprise() {
    float tag[]={-9,1,2,3,4,-11};
    tree::carry_surprise(tag+1,9,7,4,4);
    CHECK(tag[4]==2);
    tree::carry_surprise(tag+1,7,8,4,4);
    CHECK(tag[1]==2);
    tree::carry_surprise(tag+1,2,10,4,4);
    CHECK(tag[3]==0);
    tree::carry_surprise(tag+1,4,3,4,4);
    tree::carry_surprise(nullptr,4,5,4,4);
    CHECK(tag[0]==-9 && tag[5]==-11);
}
using Meta=std::array<int32_t,tree::words+tree::table_words>;
Meta schedule(const Tree& t) {
    Meta m{};
    std::copy_n(t.parent,t.n_nodes,m.begin());
    CHECK(tree::schedule(m.data(),t.n_nodes,t.spine_len,65532,t.token_id));
    return m;
}
void depths() {
    for(int d=1;d<=16;++d) for(int fork=0;fork<8;++fork) {
        auto t=spine(8);
        int32_t pred[limit]{};
        for(int i=0;i<7;++i) pred[i]=101+i;
        int p=fork;
        for(int i=0;i<d;++i) {
            pred[p]=200+i;
            append(t,p,pred[p]);
            p=t.n_nodes-1;
        }
        pred[p]=248044;
        auto m=schedule(t);
        const int32_t hist[2]={71,82};
        int32_t prev[2]{};
        for(int i=0;i<t.n_nodes;++i) {
            tree::ple_pair(m.data(),i,t.token_id,hist,prev);
            int a=t.parent[i], b=a<0 ? -1 : t.parent[a];
            CHECK(prev[1]==(a<0 ? 82 : t.token_id[a]));
            CHECK(prev[0]==(a<0 ? 71 : b<0 ? 82 : t.token_id[b]));
        }
        auto result=vxdf::verify_vxdf_tree_greedy(t,pred);
        CHECK(result.n_emitted==fork+1+d && result.tokens[result.n_emitted-1]==248044);
        int rows[limit],main,leaf;
        std::copy_n(result.path_nodes,result.n_emitted,rows);
        for(int keep=1;keep<=result.n_emitted;++keep) {
            CHECK(clip(t,rows,keep,main,leaf));
            CHECK(main==std::min(fork+1,keep) && leaf==(keep==main ? -1 : rows[keep-1]));
            if(leaf>=0) {
                int out[limit],n=0;
                CHECK(tree::winner(m.data(),t.n_nodes,main,leaf,out,n));
                CHECK(keep==n && std::equal(out,out+keep,rows));
            }
        }
        rows[1]=0; CHECK(!clip(t,rows,result.n_emitted,main,leaf));
    }
}
void indexed() {
    for(int shape=0;shape<4;++shape) {
        auto t=spine(shape ? 8 : 1);
        while(t.n_nodes<48) {
            const int j=t.n_nodes;
            int p=shape==0 ? j-1 : shape==1 ? (j==8 ? 3 : j-1) :
                  shape==2 ? (j==8 ? 3 : j==9 ? 4 : j-2) : (j%4 ? j-1 : 1);
            append(t,p,200+j);
        }
        auto m=schedule(t), slow=m;
        const auto a=tree::index_sides(m.data(),true);
        auto ref=slow;
        const auto b=tree::index_sides(ref.data(),false);
        CHECK(!b.restores && a.rewinds+a.restores==b.rewinds && a.saves<=1);
        if(shape==1) CHECK(a.restores==1 && a.rewinds==0);
        if(shape==2) CHECK(a.restores && a.rewinds);
        int saved=(m[tree::general]>>8)-1;
        float states[48],snapshot=0.f,live=.25f;
        auto step=[](float x,int i){return std::fma(i%7 ? .9375f : 0.f,x,float(i)+.25f);};
        for(int j=0;j<48;++j) {
            const int p=t.parent[j];
            states[j]=step(p<0 ? .25f : states[p],j);
            if(p!=j-1) {
                if(p==saved) live=snapshot;
                else {
                    live=.25f;
                    for(int x=0;x<j;++x) if(tree::visible(m.data(),j,x)) live=step(live,x);
                }
            }
            live=step(live,j); if(j==saved) snapshot=live;
            CHECK(live==states[j]);
            const auto x=tree::SplatTile(m.data(),j&~15).span(j%16,65532+j);
            const auto y=tree::SplatTile(slow.data(),j&~15).span(j%16,65532+j);
            CHECK(x.extra==y.extra && x.end==y.end);
            for(int z=0;z<x.extra;++z) CHECK(x.at(z)==y.at(z));
        }
    }
}
void protect(bool two) {
    auto t=spine(8);
    Policy p; p.tips=two?2:1; p.depth=47;
    int32_t neural[8],alt[8]; float pr[8],p2[8],ent[8];
    for(int j=0;j<8;++j) {neural[j]=101+j; alt[j]=500+j; pr[j]=.6f; p2[j]=.4f; ent[j]=1;}
    auto run=[&](int cap) {
        w11::Tips stats;
        w11::offer(t,cap,vocab,p,Patches{},{},neural,7,pr,alt,p2,ent,terminal,stats);
        return stats;
    };
    CHECK(!run(8).count && t.n_nodes==8);
    p.row_us=30000;
    CHECK(run(48).rejected==7 && t.n_nodes==8);
    p.row_us=300;
    auto stats=run(48);
    CHECK(stats.count==p.tips && t.n_nodes==8+p.tips && !stats.calls);
    for(int i=0;i<12;++i) for(int a=0;a<p.tips;++a)
        stats.append(t,48,vocab,p.depth,a,1000+100*a+i,terminal);
    CHECK(stats.used==12*p.tips && validate(t,48,100,vocab));
    for(int j=0;j<p.tips;++j) {
        auto& lane=stats.lane[j];
        CHECK(lane.path[lane.n-1]==1011+100*j && lane.added==13);
        CHECK(lane.path[lane.n-13]==500+j);
        stats.append(t,48,vocab,p.depth,j,248044,terminal);
        CHECK(!lane.valid());
    }
    Plan private_pass(48,100); private_pass.n=8;
    std::copy_n(t.token_id,8,private_pass.ids); private_pass.ids[3]=99; private_pass.ids[4]=98;
    int before=t.n_nodes;
    CHECK(w11::coarse_child(t,private_pass,48,vocab,terminal));
    CHECK(t.n_nodes==before+1 && t.parent[before]==2 && t.token_id[before]==99);
    for(int i=0;i<8;++i) CHECK(t.token_id[i]==100+i && t.parent[i]==i-1);
}
void patch(bool fuzzy) {
    auto t=spine(8);
    std::vector<int32_t> old={100,101,102,103,104,105,106,107,88,89,90,248044,91};
    if(fuzzy) old[1]=98;
    Patches idx; idx.reset(old,int(old.size()),true);
    Policy p; p.patch=true; p.fuzzy=fuzzy;
    int32_t ids[8],alt[8]{}; float one[8],zero[8]{};
    for(int a=0;a<8;++a) { ids[a]=101+a; one[a]=1; }
    w11::Tips stats;
    w11::offer(t,48,vocab,p,idx,old,ids,7,one,alt,zero,zero,terminal,stats);
    CHECK(t.n_nodes==11 && t.spine_len==8 && t.token_id[10]==90);
    int rows[11]; for(int i=0;i<11;++i) rows[i]=i;
    CHECK(stats.staged==3 && stats.accepted(rows,10)==2 && stats.accepted(rows,11)==3);
    int32_t out[16];
    CHECK(!idx.fuzzy_match(old,t.token_id,8,out,16,88,terminal));
    old[6]=0;
    CHECK(!idx.fuzzy_match(old,t.token_id,8,out,16,-1,terminal));
    old[6]=106; idx.reset(old,8,true);
    CHECK(!idx.fuzzy_match(old,t.token_id,8,out,16,-1,terminal));
}
void full_tip() {
    auto t=spine(8);
    Policy p; p.hops=2; p.depth=24; p.row_us=0;
    int32_t ids[7],alt[7]{}; float one[7],zero[7]{};
    for(int i=0;i<7;++i) {ids[i]=101+i;one[i]=1;}
    w11::Tips tips;
    w11::offer(t,48,vocab,p,Patches{},{},ids,7,one,alt,zero,zero,terminal,tips);
    CHECK(tips.count==1 && tips.lane[0].n==8 && t.n_nodes==8);
    for(int hop=0;hop<2;++hop) {
        int prior=t.n_nodes;
        for(int j=0;j<12;++j) tips.append(t,48,vocab,p.depth,0,100+prior+j,terminal);
        CHECK(t.n_nodes==20+12*hop && tips.lane[0].row==t.n_nodes-1);
    }
    w11::linearize(t);
    CHECK(t.spine_len==32 && !t.continuing && validate(t,48,100,vocab));
    for(int i=0;i<32;++i) CHECK(t.token_id[i]==100+i);
    tips.append(t,48,vocab,p.depth,0,450,terminal);
    CHECK(!tips.lane[0].valid() && t.n_nodes==32);
    append(t,4,207); w11::linearize(t);
    CHECK(t.spine_len==32 && t.has_branches());
}
void flights(int tile) {
    constexpr unsigned id=113;
    for (int n=1;n<=64;++n) {
        CHECK(solo_shape(n,48,48,tile,true,true,true,true)==(n>=33 && n<=48));
        if(n<33 || n>48) continue;
        for(int mask=0;mask<15;++mask) CHECK(!solo_shape(n,48,48,tile,mask&1,mask&2,mask&4,mask&8));
        CHECK(!solo_shape(n,n-1,48,tile,true,true,true,true));
        CHECK(!solo_shape(n,48,n-1,tile,true,true,true,true));
        CHECK(!solo_shape(n,48,48,0,true,true,true,true));
        CHECK(gpu::v3::decode_bytes(n,16,true)<=gpu::scratch_bytes(n*8));
        gpu::v2::Flight f{id,41*id};
        for(int layer=0;layer<40;++layer) {
            CHECK(!gpu::v2::completed(f,id,n,tile,0));
            ++f.next;
            for(int e=0;e<8;++e) for(int j=0;j<n;j+=tile) {
                int count=std::min(n-j,tile);
                if(count>8){++f.tc16; f.mask|=2;}else{++f.tc8; f.mask|=1;}
                ++f.segments; f.hits+=count; f.padded+=(count>8 ? 16 : 8)-count;
            }
        }
        CHECK(gpu::v2::completed(f,id,n,tile,0));
        CHECK(!gpu::v2::completed(f,id+1,n,tile,0));
        CHECK(!gpu::v2::completed(f,id,n,tile,1));
        if(n==48) CHECK(f.hits==15360 && gpu::v3::decode_bytes(48,16,true)==745183);
        ++f.padded; CHECK(!gpu::v2::completed(f,id,n,tile,0));
    }
}
void tiny() {
    using namespace haro::mih5;
    constexpr uint32_t status=534628;
    static_assert((status>>10)==522 && ((status>>4)&31)==6 && !(status&512));
    CHECK(to_half(0x1p-15f)==0x200 && to_half(0x1p-24f)==1);
    CHECK(to_half(0x1p-25f)==0 && to_half(-0x1p-25f)==0x8000);
    for(int e=0;e<=107;++e) {
        for(float z:{0x1p-15f,-0x1p-24f,0x1p-25f,-0x1p-35f}) {
            float original=std::ldexp(z,e), a=original*std::ldexp(1.f,-e);
            CHECK(to_half(a)==to_half(z));
            CHECK(std::abs(a)<0x1p-14f && std::isfinite(a));
        }
    }
    for(float x:{0.f,1.e-30f,65504.f,65505.f,std::numeric_limits<float>::infinity(),
                 std::numeric_limits<float>::quiet_NaN()}) {
        uint32_t bits; std::memcpy(&bits,&x,sizeof x);
        CHECK(((bits&0x7fffffffu)>0x477fe000u)==(!std::isfinite(x)||std::abs(x)>65504.f));
    }
}
} // namespace
int main(int argc,char** argv) {
    try {
        if(argc!=2) return 2;
        std::string name(argv[1]);
        if(name=="stop") stop_sets();
        else if(name=="surprise") surprise();
        else if(name=="deep") depths();
        else if(name=="table") indexed();
        else if(name=="spine" || name=="tips") protect(name=="tips");
        else if(name=="patch" || name=="fuzzy") patch(name=="fuzzy");
        else if(name=="tc8" || name=="tc16") flights(name=="tc8"?8:16);
        else if(name=="tiny") tiny();
        else if(name=="full_tip") full_tip();
        else return 2;
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what()); return 1;
    }
}

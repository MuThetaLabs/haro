// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri510.hpp"
#include "haro/core/v096_policy.hpp"
#include "haro/core/serve_stop_bound.hpp"
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace haro;
using namespace ri510;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)
constexpr int vocab=248320;
using Meta=std::array<int32_t,tree::words>;
Meta schedule(const Tree& t, int base=63) {
    Meta m{};
    std::copy_n(t.parent,t.n_nodes,m.begin());
    CHECK(tree::schedule(m.data(),t.n_nodes,t.spine_len,base,t.token_id));
    for(int j=0;j<t.n_nodes;++j) {
        int d=t.depth[j];
        uint64_t path=0;
        for(int v=j;v>=0;v=t.parent[v]) {
            CHECK(tree::physical(m.data(),j,d--)==v);
            path |= uint64_t{1}<<v;
        }
        CHECK(d==-1 && path==tree::ancestors(m.data(),j) && path==t.ancestor_mask[j]);
        for(int k=0;k<t.n_nodes;++k) {
            const int e=m[tree::euler+k], tin=m[tree::euler+j]&255;
            CHECK(tree::visible(m.data(),j,k)==((e&255)<=tin && tin<(e>>8)));
        }
        const auto s=tree::SplatTile(m.data(),j&~15).span(j%16,base+j);
        int a=j;
        for(int k=s.extra-1;k>=0;--k) { CHECK(s.at(k)==base+a); a=t.parent[a]; }
        CHECK(s.end==base+a && a<t.spine_len && s.branch==(j>=t.spine_len));
    }
    return m;
}
Tree diamond() {
    Tree t{}; t.n_nodes=0; t.spine_len=2; t.continuing=true;
    for(int p:{-1,0,0,2}) CHECK(add(t,p,11+t.n_nodes,vocab,vxdf::NodeOrigin::Lookahead));
    return t;
}
void causal() {
    Tree t=diamond();
    auto m=schedule(t);
    int path[]={0,2,3}, spine=0, leaf=-1;
    CHECK(clip(t,path,2,spine,leaf) && spine==1 && leaf==2);
    CHECK(clip(t,path,3,spine,leaf) && spine==1 && leaf==3);
    CHECK(clip(t,path,1,spine,leaf) && spine==1 && leaf==-1);
    path[1]=1;
    CHECK(!clip(t,path,3,spine,leaf) && !clip(t,path,0,spine,leaf));
    v096::Ticket flight;
    CHECK(!flight.begin(64,101,77,5,8,150));
    CHECK(flight.begin(64,101,77,5,8,150,true));
    CHECK(!flight.take(64,101,77,6));
    CHECK(!flight.begin(64,112,77,5,8,150,true));
    CHECK(tree::ancestors(m.data(),3)==13 && !tree::visible(m.data(),3,1));
    CHECK(tree::grandparent(m.data(),3)==0 && m[tree::depths+3]==2);
    int32_t h[12]={8,9,11,9,11,12};
    CHECK(history(h,3,t,2) && history(h,3,t,3));
    CHECK(h[9]==11 && h[10]==13 && h[11]==14);
    // Long alternating comb with parents in the other 16-row tile.
    for(int j=4;j<48;++j) CHECK(add(t,j-2,11+j,vocab,vxdf::NodeOrigin::Lookahead));
    for(int base:{0,3,63,65535,1048500}) schedule(t,base);
    CHECK(validate(t,48,11,vocab));
    CHECK(!validate(t,47,11,vocab));
    t.parent[22]=22; CHECK(!validate(t,48,11,vocab));
    t=diamond(); t.token_id[2]=t.token_id[1]; CHECK(!validate(t,4,11,vocab));
    t=diamond(); t.ancestor_mask[3]|=2; CHECK(!validate(t,4,11,vocab));
    t=diamond(); t.depth[3]++; CHECK(!validate(t,4,11,vocab));
}
int next_id(int token) { return (token*31+7)%100003; }
bool extend(int32_t* path,int& n,int end) {
    CHECK(n>=2 && end<=limit);
    while(n<end) { path[n]=next_id(path[n-1]); ++n; }
    return true;
}
Tree forked(int width,int root,int split) {
    Policy p; p.fork=true; p.entropy=.4f;
    Plan plan(width,root);
    plan.n=primary(width);
    for(int j=1;j<plan.n;++j) {
        const int id=next_id(plan.ids[j-1]);
        plan.ids[j]=(j==split+1 ? id+1 : id);
        plan.alt[j-1]=(j==split+1 ? id : id+2);
        plan.entropy[j-1]=(j==split+1 ? 2.f : .5f);
    }
    Tree t;
    CHECK(plan.build(t,p,vocab,Patches{}, {},extend,terminal));
    CHECK(t.n_nodes==width && t.spine_len==primary(width));
    CHECK(t.parent[t.spine_len]==split);
    return t;
}
void forks(int width) {
    const int sizes[][3]={{8,4,3},{12,8,3},{16,10,5},{24,14,9},{32,18,13},{48,26,21}};
    for(const auto& a:sizes) if (a[0]==width) {
        for(int split:{0,a[1]/2,a[1]-1}) {
            Tree t=forked(width,57,split);
            CHECK(t.spine_len==1+a[1] && width-t.spine_len==a[2]);
            auto m=schedule(t);
            int32_t preds[limit];
            for(int j=0;j<width;++j) preds[j]=next_id(t.token_id[j]);
            auto r=vxdf::verify_vxdf_tree_greedy(t,preds);
            const int side=std::min(a[2],16);
            CHECK(r.n_emitted==split+side+1 && r.spine_keep==split+1);
            int selected[limit],spine=0,last=-1;
            std::copy_n(r.path_nodes,r.n_emitted,selected);
            for(int z=1;z<=side;++z) {
                CHECK(clip(t,selected,r.spine_keep+z,spine,last) &&
                      spine==r.spine_keep && last==r.path_nodes[r.spine_keep+z-1]);
                int path[limit],keep=-1;
                const int leaf=r.path_nodes[split+z];
                CHECK(tree::winner(m.data(),width,r.spine_keep,leaf,path,keep));
                CHECK(keep==r.spine_keep+z);
                CHECK(!tree::winner(m.data(),width,r.spine_keep+1,leaf,path,keep));
                int kv[limit],conv[limit],gdn[limit];
                for(int j=0;j<width;++j) {
                    kv[j]=t.token_id[j];
                    conv[j]=kv[j]+(j?kv[t.parent[j]]:0);
                    gdn[j]=conv[j]+(j?gdn[t.parent[j]]:0);
                }
                CHECK(tree::winner(m.data(),width,r.spine_keep,leaf,path,keep));
                int sum=0;
                for(int j=0;j<keep;++j) {
                    CHECK(path[j]==r.path_nodes[j] && path[j]>=j);
                    kv[j]=kv[path[j]]; conv[j]=conv[path[j]]; gdn[j]=gdn[path[j]];
                    CHECK(j==0 || kv[j]==next_id(kv[j-1]));
                    CHECK(conv[j]==kv[j]+(j?kv[j-1]:0));
                    sum+=conv[j]; CHECK(gdn[j]==sum);
                }
            }
        }
    }
}
void stops() {
    for(int n=1;n<=limit;++n) for(int j=0;j<n;++j) for(int eos:{248044,248046}) {
        int32_t pred[limit]{}; pred[j]=eos;
        CHECK(core::serve_stop_bound(n,n,pred,terminal)==j+1);
        CHECK(core::serve_stop_bound(n,1,pred,terminal)==1);
        Policy p; p.clamp=true; Plan plan(n,9); plan.n=n;
        if (j+1<n) plan.ids[j+1]=eos;
        Tree t; CHECK(plan.build(t,p,vocab,Patches{}, {},extend,terminal));
        CHECK(t.n_nodes==j+1);
        pred[j]=42; // The exact head disagrees with the provisional stop.
        auto r=vxdf::verify_vxdf_tree_greedy(t,pred);
        CHECK(r.n_emitted==j+1 && r.tokens[j]==42 && !terminal(r.tokens[j]));
    }
    Plan plan(8,10); plan.n=4; plan.ids[1]=248046; plan.alt[0]=11;
    Policy p; p.fork=p.clamp=true;
    Tree t; CHECK(plan.build(t,p,vocab,Patches{}, {},extend,terminal));
    CHECK(t.spine_len==1 && t.n_nodes==8 && t.token_id[1]==11);
    schedule(t);
}
void adaptive() {
    for (int n=0;n<=48;++n) {
        const int expected=n>=48?48:n>=24?24:n>=16?16:n>=8?8:n>=4?4:n>0?1:0;
        CHECK(horizon(48,48,0,n,90,true,0)==expected);
        if(n) CHECK(horizon(48,48,0,90,90,true,n)==expected);
        CHECK(horizon(48,48,0,n,90,false,0)==n);
    }
    CHECK(horizon(48,31,7,48,99,false,0)==7);
    CHECK(horizon(48,31,7,48,1,true,0)==1);
}
void patch_test() {
    Patches p;
    std::vector<int32_t> h;
    for(int i=0;i<60;++i) h.push_back(100+i);
    int32_t out[48]{}, path[8]={100,101,102,103,104,105,106,107};
    for(int n=8;n<=48;++n) {
        p.reset(h,8+n);
        CHECK(p.match(h,path,8,out,n)==n && out[0]==108 && out[n-1]==107+n);
        CHECK(p.match(h,path,8,out,48)==n);
        CHECK(p.match(h,path,8,out,n,108)==0);
    }
    p.reset(h,24);
    h[24]=66; CHECK(p.match(h,path,8,out,48)==16 && out[15]==123);
    p.reset({},0); CHECK(!p.match(h,path,8,out,16));
    h.insert(h.end(),path,path+8); h.push_back(805); h.push_back(806);
    p.reset(h,int(h.size()));
    CHECK(p.match(h,path,8,out,16)==2 && out[0]==805);
    CHECK(p.match(h,path,8,out,16,805)==16 && out[0]==108);
    h[8]=248044;
    CHECK(p.match(h,path,8,out,16,805)==1);
}
void splat() {
    Mix m{};
    int32_t ids[8]={1,2,3,4,5,6,7,8};
    float score[8]={1000,999,998,997,996,995,994,993};
    for (int n:{2,4,8}) {
        CHECK(m.make(ids,score,n,1,vocab));
        double mass=0,norm2=0;
        for(int j=0;j<n;++j) { mass+=m.weight[j]; norm2+=m.weight[j]*m.weight[j]; }
        CHECK(std::abs(mass-1)<1.e-6 && norm2>0 && norm2<=1 && std::isfinite(norm2));
    }
    CHECK(!m.make(ids,score,4,0,vocab));
    ids[2]=1; CHECK(!m.make(ids,score,4,1,vocab));
    score[1]=std::numeric_limits<float>::infinity();
    CHECK(!m.make(ids,score,4,1,vocab));
    m.hard(8); CHECK(m.id[3]==8 && m.weight[0]==1 && m.weight[3]==0);
}
void refine() {
    float x=1,z=x,prev=0;
    for(int j=0;j<3;++j) {
        const float d=tree::wave_delta(x,z,z+2,j!=0);
        CHECK(j==0 || !tree::wave_grew(std::abs(d),prev));
        prev=std::abs(d); z=std::fma(.5f,d,z);
    }
    CHECK(z==2.75f && tree::wave_grew(4,prev));
    CHECK(!std::isfinite(tree::wave_delta(x,z,std::numeric_limits<float>::infinity(),true)));
    int32_t tape[4]={1,2,3,4},next[4]={2,3,9,1}; int prev_n=4;
    CHECK(sweep(tape,next,4,vocab,prev_n) && tape[0]==1 && tape[3]==9 && prev_n==1);
    next[0]=0; next[1]=7;
    CHECK(!sweep(tape,next,4,vocab,prev_n) && tape[1]==2 && tape[2]==3);
    next[0]=-1; CHECK(!sweep(tape,next,4,vocab,prev_n));
}
void parity() {
    // The discrete oracle depends on incoming state. Proposals deliberately
    // disagree. Check emitted IDs, next anchor and the exact committed tape.
    for(int width:{8,12,16,24,32,48}) for(int mode=0;mode<3;++mode)
    for(int mix:{0,2,4,8}) for(int flags=0;flags<16;++flags) {
        Policy p; p.fork=flags&1; p.patch=flags&2; p.clamp=flags&4; p.adaptive=flags&8;
        p.coarse=Mode(mode); p.mix=mix;
        int pos=0,anchor=11,gold=11;
        Patches index;
        std::vector<int32_t> h;
        for(int j=0,r=11;j<56;++j,r=next_id(r)) h.push_back(r);
        if(p.patch) index.reset(h,56);
        while (pos<512) {
            int cap=horizon(width,width,0,512-pos,1000,p.adaptive,0);
            Plan plan(cap,anchor);
            int n=p.fork ? primary(cap) : cap;
            int32_t proposal[limit]{};
            if(p.patch && pos==0) n=std::min(n,1+index.match(h,h.data(),8,proposal,16));
            for(int j=1;j<n;++j) {
                int id=next_id(plan.ids[j-1]);
                plan.alt[j-1]=id;
                plan.ids[j]=p.patch && !pos ? proposal[j-1] : id+int(j==(mix+mode)%4+1);
            }
            plan.n=n;
            if(mode && n>1) {
                int prev=n;
                for(int j=0;j<n;++j) proposal[j]=next_id(plan.ids[j]);
                CHECK(sweep(plan.ids,proposal,n,vocab,prev));
            }
            Tree t; CHECK(plan.build(t,p,vocab,index,h,extend,terminal));
            int32_t out[limit]{};
            for(int j=0;j<t.n_nodes;++j) out[j]=next_id(t.token_id[j]);
            auto r=vxdf::verify_vxdf_tree_greedy(t,out);
            CHECK(r.n_emitted>0 && r.n_emitted<=512-pos);
            for(int j=0;j<r.n_emitted;++j) {
                CHECK(t.token_id[r.path_nodes[j]]==gold);
                gold=next_id(gold); CHECK(r.tokens[j]==gold); ++pos;
            }
            anchor=r.tokens[r.n_emitted-1];
        }
        CHECK(pos==512 && gold==anchor);
    }
}
}
int main(int argc,char** argv) {
    try {
        std::string name=argc==2?argv[1]:"";
        if(name=="causal") causal();
        else if(name=="stop") stops();
        else if(name=="adaptive") adaptive();
        else if(name=="patch") patch_test();
        else if(name=="splat") splat();
        else if(name=="refine") refine();
        else if(name=="parity") parity();
        else if(name.find("fork")==0) forks(std::stoi(name.substr(4)));
        else return 2;
        std::printf("PASS %s\n",name.c_str()); return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"RI510 check failed: %s\n",e.what()); return 1;
    }
}

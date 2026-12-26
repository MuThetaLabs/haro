// SPDX-License-Identifier: Apache-2.0
#include "haro/core/v096_policy.hpp"
#include "haro/core/continuation_contract.hpp"
#include "haro/kernels/mih5.hpp"
#include "haro/artifact/mih5_pack.hpp"
#include "haro/kernels/compact_groups.hpp"
#include <cstring>
#include <stdexcept>

namespace {
using namespace haro;
namespace policy=v096;
namespace gpu=kernels::mih5;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

void splat_tiles() {
    int32_t meta[tree::words]{};
    static constexpr int p=65536;
    for (int len : {15,16,17,23,31}) {
        for (int j=0;j<32;++j) meta[j]=j<len ? j-1 : (j-len)%(len-1);
        CHECK(tree::schedule(meta,32,len,p));
        for (int j=0;j<32;++j) {
            const tree::SplatTile tile(meta,j&~15);
            const auto a=tile.span(j%16,p+j);
            CHECK(a.branch==(j>=len) && a.self==p+j);
            CHECK(a.end==p+(j<len ? j : meta[j]));
            const auto plain=tree::SplatTile(nullptr,j&~15).span(j%16,p+j);
            CHECK(!plain.branch && plain.end==p+j && plain.self==p+j);
        }
    }
    for (int j=0;j<32;++j) meta[j]=j<16 ? j-1 : 0;
    CHECK(tree::schedule(meta,32,16,0));
    const tree::SplatTile tile(meta,16);
    const auto a=tile.span(0,16);
    // Uniform scores with unit value at self and zeros elsewhere.
    CHECK(a.branch && 1.f/(a.end+2)==.5f && 1.f/(a.self+1)!=.5f);
    meta[16]=9;
    CHECK(tree::schedule(meta,32,16,256));
    CHECK(tile.span(0,272).end==265 && tile.span(0,272).self==272);
}

void hard_caps() {
    int32_t ids[32];
    for (int j=0;j<32;++j) ids[j]=100+j;
    auto raw=policy::pack(ids,16,32,0,nullptr,nullptr,nullptr,0.f);
    raw.n_nodes=32;
    for (int j=16;j<32;++j) { raw.parent[j]=(j-16)%15; raw.token_id[j]=200+j; }
    for (int r=0;r<64;++r) for (int lex=0;lex<=32;++lex)
    for (int bound : {1,8,15,16,24,32}) {
        auto t=raw;
        int cap=policy::window_cap(32,lex,64-r,bound,31);
        CHECK(cap==std::min({lex,64-r,bound,31}));
        CHECK(policy::restrict_tree(t,cap,100,256)==(cap>0));
        if (cap) {
            CHECK(t.n_nodes==cap && t.spine_len==std::min(16,cap));
            CHECK(r+t.n_nodes<=64 && t.n_nodes<=lex);
            for (int j=1;j<t.n_nodes;++j) CHECK(t.parent[j]<j && t.parent[j]<t.spine_len);
        }
    }
    CHECK(policy::window_cap(48,48,0,512,512)==32 && !policy::window_cap(16,4,0,16,-1));
    CHECK(!policy::restrict_tree(raw,32,99,256));
    raw.parent[31]=16;
    CHECK(!policy::restrict_tree(raw,32,100,256));
    raw.parent[31]=1;
    raw.token_id[31]=256;
    CHECK(!policy::restrict_tree(raw,32,100,256));
}

void logit_rows() {
    int32_t ids[9]={0,1,2,3,4,5,6,7,8}, next[10]={1,10,3,4,5,6,7,8,9,11};
    auto t=policy::pack(ids,9,10,0,nullptr,nullptr,nullptr,0.f);
    t.n_nodes=10; t.parent[9]=1; t.token_id[9]=10; t.depth[9]=2;
    auto walk=vxdf::verify_vxdf_tree_greedy(t,next);
    CHECK(walk.n_emitted==3 && walk.path_nodes[2]==9 && walk.tokens[2]==11);
    std::vector<float> snap;
    float scores[10][12]{};
    for (int j=0;j<10;++j) scores[j][next[j]]=float(1+j);
    auto read=[&](int row,float* dst) { std::copy_n(scores[row],12,dst); return true; };
    CHECK(policy::snapshot_path(walk,10,12,snap,read));
    scores[9][11]=0;
    CHECK(snap.size()==36 && snap[1]==1 && snap[12+10]==2 && snap[24+11]==10 && snap[24+3]==0);
    CHECK(!policy::snapshot_path(walk,9,12,snap,read));
    CHECK(!policy::snapshot_path(walk,10,12,snap,[](int,float*){return false;}));
    walk.path_nodes[2]=1;
    CHECK(!policy::snapshot_path(walk,10,12,snap,read));
}

void leases() {
    policy::SideLease ring;
    std::string err;
    auto hold=ring.lock();
    CHECK(ring.idle(err));
    CHECK(ring.ticket.begin(128,135,5,81,8,256));
    CHECK(!ring.idle(err));
    {
        auto nested=ring.lock();
        CHECK(!ring.idle(err) && !ring.ticket.begin(128,135,5,81,8,256));
    }
    // Same position, different epoch must discard the completed bank.
    CHECK(!ring.ticket.take(128,135,5,82) && ring.idle(err));
    CHECK(ring.ticket.begin(128,135,5,82,8,256));
    ring.finish_abort(true);
    CHECK(ring.idle(err) && !ring.ticket.take(128,135,5,82));
    {
        policy::SideLease::Update write{ring};
        CHECK(write.done());
    }
    CHECK(ring.idle(err));
    CHECK(ring.ticket.begin(128,135,5,83,8,256));
    ring.finish_abort(false);
    CHECK(!ring.idle(err));
    ring.finish_abort(true);
    CHECK(!ring.idle(err));
    policy::SideLease partial;
    { policy::SideLease::Update failed{partial}; }
    CHECK(!partial.idle(err));
}

void replay() {
    // Equal window widths can select different captured residency plans.
    const tree::GraphWork reuse{24,true,true,40,0,40}, plain{24,true,false,0,40,0};
    tree::ProjectionCounts dispatched;
    for (const auto& plan : {reuse,plain,reuse}) dispatched.add(plan);
    CHECK(dispatched.gu8==80 && dispatched.gu16==40 && dispatched.maps==80);
    CHECK(reuse.tile()==8 && plain.tile()==16 && tree::GraphWork{}.tile()==0);
}

void branches(int n) {
    int32_t x[32],second[32],parent[tree::words]{},picks[32]{};
    float p[32],q[32];
    const int len=n/2+1;
    for (int j=0;j<n;++j) { x[j]=100+j; second[j]=500+j; p[j]=.51f; q[j]=.47f; }
    auto t=policy::pack(x,len,n,len-1,p,second,q,.35f);
    CHECK(t.n_nodes==n && t.spine_len==len);
    for (int j=0;j<n;++j) {
        parent[j]=t.parent[j];
        CHECK(continuation::ancestry(j,len,parent[j],t.depth[j],t.ancestor_mask[j]));
        CHECK(!continuation::ancestry(j,len,parent[j],t.depth[j],t.ancestor_mask[j]^1u));
        picks[j]=j<len-1 ? x[j+1] : 999+j;
    }
    CHECK(tree::schedule(parent,n,len,500));
    uint32_t visits=0;
    int spine=-1;
    float state=3.f, clone[32]{};
    for (int i=0;i<n;++i) {
        const int j=(parent[tree::order+i/4]>>(8*(i%4)))&255;
        CHECK(j<n && !(visits&(1u<<j)) && parent[j]==spine);
        visits|=1u<<j;
        const float prev=j==0 ? 3.f : clone[parent[j]];
        CHECK(prev==state);
        clone[j]=prev*(j==4 ? 0.f : .5f)+float(t.token_id[j]);
        if (j<len) { spine=j; state=clone[j]; }
    }
    CHECK(visits==(UINT32_MAX>>(32-n)));
    auto full=vxdf::verify_vxdf_tree_greedy(t,picks);
    CHECK(full.spine_keep==len && full.n_emitted==len && full.tokens[len-1]==999+len-1);
    for (int j=len;j<n;++j) {
        const int f=parent[j], old=picks[f];
        picks[f]=t.token_id[j];
        const auto a=vxdf::verify_vxdf_tree_greedy(t,picks);
        CHECK(a.accepted_leaf==j && a.spine_keep==f+1 && a.n_emitted==f+2);
        CHECK(a.tokens[f+1]==999+j && a.path_nodes[f+1]==j);
        CHECK(continuation::leaf_commit(j,n,len,a.spine_keep,parent));
        CHECK(!continuation::leaf_commit(j,n,len,a.spine_keep+1,parent));
        for (int h=0;h<a.n_emitted;++h) CHECK(a.tokens[h]==picks[int(a.path_nodes[h])]);
        picks[f]=old;
    }
    parent[n-1]=n-1;
    CHECK(!tree::schedule(parent,n,len,100));
    CHECK(!tree::schedule(parent,33,len,100));
    auto linear=policy::pack(x,n,n,0,nullptr,nullptr,nullptr,0.f);
    CHECK(linear.ancestor_mask[n-1]==(UINT32_MAX>>(32-n)));
    CHECK(continuation::ancestry(n-1,n,n-2,n-1,linear.ancestor_mask[n-1]));
}

void grafts() {
    policy::Graft index;
    std::vector<int32_t> h{2,3,4,5,6,2,3,4,77,88,99};
    index.reset(3); index.index(h);
    int32_t out[32]{}, seq[]={1,2,3,4};
    CHECK(index.find(h,seq,4,out,2)==2 && out[0]==77 && out[1]==88);
    CHECK(index.find(h,seq,4,out,0)==0);
    h.insert(h.end(),{2,3,4,111}); index.index(h);
    CHECK(index.find(h,seq,4,out,8)==1 && out[0]==111);
    index.reset(3);
    std::vector<int32_t> empty;
    CHECK(index.find(empty,seq,4,out,8)==0);
    int32_t tail[32]{2,3,4,42,41,40};
    index.recycle(tail,32);
    CHECK(index.find(empty,seq,4,out,32)==16 && out[0]==42);
    index.recycle(nullptr,0);
    CHECK(index.find(empty,seq,4,out,16)==0);
    h={2,3,4,9,11,2,3}; index.index(h);
    CHECK(index.find(h,seq+3,1,out,1)==1 && out[0]==9);
    h.assign(70000,12); index.reset(3); index.index(h);
    CHECK(index.find(h,seq,4,out,16)==0);
    h[0]=2; h[1]=3; h[2]=4; h[3]=17;
    index.reset(3); index.index(h);
    CHECK(index.find(h,seq,4,out,1)==1 && out[0]==17);
}

void positions() {
    policy::Ticket t;
    CHECK(t.begin(12,19,61,7,8,28)); // 12..19 and another eight, ending at 27
    CHECK(t.take(12,19,61,7));
    CHECK(!t.begin(12,19,61,7,8,27));
    CHECK(!t.begin(12,19,61,7,9,28)); // optional bonus needs one more row
    CHECK(t.begin(12,19,61,7,9,29) && t.take(12,19,61,7));
    CHECK(!t.begin(12,12,61,7,8,99));
    CHECK(!t.begin(12,19,61,7,16,99));
    CHECK(!t.begin(12,45,61,7,7,99));
    CHECK(!t.begin(INT32_MAX-21,INT32_MAX-14,61,7,7,INT32_MAX));
    CHECK(t.begin(12,44,61,7,15,60));
}

void pipeline() {
    policy::Ticket t;
    for (int bad=0;bad<5;++bad) {
        CHECK(t.begin(21,25,87,8,7,100));
        CHECK(!t.begin(21,25,87,8,7,100));
        if (bad==4) t.abort();
        CHECK(!t.take(21+(bad==0),25+(bad==1),87+(bad==2),8+(bad==3)));
        CHECK(!t.active() && !t.take(21,25,87,8));
    }
    int x[]={2,3,4}, b[]={7,8};
    float p[]={.52f,.54f}, q[]={.47f,.45f};
    auto tr=policy::pack(x,3,4,2,p,b,q,.35f);
    int token=-1;
    CHECK(policy::predict(tr,-1,2,p,b,q,token)==2 && token==8);
    CHECK(policy::predict(tr,9,2,p,b,q,token)==3 && token==9);
    CHECK(t.begin(21,24,9,8,7,100) && t.take(21,24,9,8));
    CHECK(!t.take(21,24,9,8));
}

// Same per-token basis for GU, distinct coefficients and residuals per hit.
// Exercise full 2048 input width, rank 32, all four plane counts, short
// groups, a partial last tile, reversed destinations and both cluster counts.
void wide(int tokens) {
    constexpr int N=2048, H=8;
    for (int tile : {8,16}) for (bool reuse : {false,true}) {
        CHECK(gpu::wide_tile(tokens,tile)==tile && !gpu::wide_tile(tokens,24));
        CHECK(!gpu::wide_tile(15) && !gpu::wide_tile(33));
        CHECK(gpu::wide_scratch_bytes(tokens*H)==size_t(tokens)*H*(12416+4));
        float worst=0.f;
        for (int K : {8,16}) {
            std::vector<float> x(tokens*N), rot(tokens*N), z(tokens*H*32), inv(N);
            for (int j=0;j<N;++j) inv[j]=(1+j%7)*.125f;
            for (int j=0;j<tokens*N;++j) x[j]=((j*17%127)-63)/128.f;
            rot=x;
            for (int j=0;j<tokens*N;j+=64) mih5::fwht64(&rot[j]);
            std::vector<int> start{0}, tok, cluster, owner, first(32*16,INT32_MAX);
            for (int e=0;e<H;++e) {
                const int c=K-1-e/2;
                for (int r=0;r<tokens-e;++r) {
                    const int t=(r+e*5)%tokens, h=int(tok.size());
                    first[t*16+c]=std::min(first[t*16+c],h);
                    tok.push_back(t); cluster.push_back(c);
                }
                start.push_back(int(tok.size()));
            }
            int work=0;
            auto basis=[&](int h,float* dest) {
                for (int r=0;r<32;++r) {
                    float a=0.f;
                    for (int j=0;j<N;++j)
                        a+=((r*13+j*17+cluster[h]*7)%23-11)/1024.f*(x[tok[h]*N+j]*inv[j]);
                    dest[r]=a;
                }
            };
            for (int h=0;h<int(tok.size());++h) {
                const int u=reuse ? first[tok[h]*16+cluster[h]] : h;
                owner.push_back(u);
                CHECK(u>=0 && u<=h);
                if (h==u) { ++work; basis(h,&z[h*32]); }
            }
            if (reuse) { CHECK(work<int(tok.size()) && work==std::count_if(first.begin(),first.end(),[](int h){return h!=INT32_MAX;})); }
            else { CHECK(work==int(tok.size())); }
            std::vector<float> result(tok.size()), control(tok.size());
            for (int e=0;e<H;++e) {
                const int b=2+e%4;
                uint32_t planes[32][5]{};
                for (int t=0;t<32;++t) for (int bit=0;bit<b;++bit)
                    planes[t][bit]=0xe501af61u*(1+bit*3+t*7+e);
                auto project=[&](int h,const float* a) {
                    float y=0.f;
                    for (int r=0;r<32;++r) y+=a[r]*float(r+e-12)/128.f;
                    for (int t=0;t<32;++t) for (int j=0;j<32;++j) {
                        const float c=float(mih5::unpack(planes[t],b,j))/256.f;
                        const float* u=&rot[tok[h]*N+t*64+2*j];
                        y+=u[0]*c+u[1]*(.0625f-c);
                    }
                    return y;
                };
                for (int h=start[e];h<start[e+1];++h) {
                    float uncached[32];
                    basis(h,uncached);
                    control[tok.size()-1-h]=project(h,uncached);
                }
                for (int lo=start[e];lo<start[e+1];lo+=tile)
                    for (int j=lo;j<std::min(lo+tile,start[e+1]);++j)
                        result[tok.size()-1-j]=project(j,&z[owner[j]*32]);
            }
            for (size_t h=0;h<result.size();++h) {
                const float diff=std::fabs(result[h]-control[h]);
                CHECK(diff<1.e-6f);
                worst=std::max(worst,diff);
            }
            std::printf("T=%d tile=%d owner=%d K=%d basis projections=%d/%zu max_abs_err=%g\n",tokens,tile,int(reuse),K,work,tok.size(),double(worst));
        }
    }
}

void budget() {
    CHECK(policy::budget_limit(nullptr)==12 && policy::budget_limit("")==12);
    for (const char* s : {"0","7","9","13","24","10x"," 10","-1","012"})
        CHECK(policy::budget_limit(s)==-1);
    int32_t id[32], alt[31];
    float p[31], q[31]{};
    for (int j=0;j<32;++j) id[j]=100+j;
    for (int j=0;j<31;++j) { p[j]=1.f; alt[j]=1000+j; }
    for (int cap : {8,10,12,16}) {
        CHECK(policy::budget_limit(std::to_string(cap).c_str())==cap);
        policy::RowBudget b;
        auto t=b.select(id,16,8,cap,15,p,alt,q,.35f,0.);
        CHECK(t.n_nodes==cap && t.spine_len==cap && b.trimmed==16-cap);
        for (int j=0;j<cap;++j) CHECK(t.token_id[j]==id[j] && t.parent[j]==j-1);
    }
    policy::RowBudget b;
    CHECK(b.select(id,16,8,16,15,p,alt,q,.35f,5.).n_nodes==8);
    p[0]=.1f;
    CHECK(b.select(id,16,8,16,15,p,alt,q,.35f,0.).n_nodes==8);
    CHECK(b.slack_ms(b.reach(p,7))==0.);
    p[0]=.55f; q[0]=.45f;
    p[1]=.52f; q[1]=.48f;
    auto t=b.select(id,8,8,12,7,p,alt,q,.35f,0.);
    CHECK(t.n_nodes==9 && t.spine_len==8 && t.parent[8]==0 && t.token_id[8]==alt[0]);
    CHECK(t.ancestor_mask[8]==257 && t.depth[8]==1);
    CHECK(policy::restrict_tree(t,12,100,2048));
    p[0]=p[1]=1.f; q[0]=q[1]=0.f;
    auto copy=b.select(id,16,8,12,7,p,alt,q,.35f,0.);
    CHECK(copy.n_nodes==9 && copy.origin[8]==vxdf::NodeOrigin::CopyPtr);
    b.observe(8,8,2.);
    CHECK(b.copy_matches==1 && b.copy_trials==1 && b.commits==13. && b.elapsed==16.5);
    CHECK(b.select(id,16,8,12,7,p,alt,q,.35f,0.).n_nodes==8);
    b.observe(0,0,1.);
    CHECK(b.copy_trials==1);
    b.commits=1.; b.elapsed=4.;
    CHECK(!b.earns(.25,1.) && b.earns(.251,1.));
}

void late_hop() {
    policy::SideLease l;
    std::string err;
    auto hold=l.lock();
    auto& t=l.ticket;
    CHECK(t.begin(128,135,7,9,8,1024));
    CHECK(!t.usable(128,135,7,9,false));
    CHECK(!t.usable(128,135,7,10,true));
    CHECK(!t.usable(129,135,7,9,true));
    CHECK(!t.usable(128,136,7,9,true));
    CHECK(!t.usable(128,135,8,9,true));
    CHECK(!l.idle(err) && !t.begin(128,135,7,10,8,1024));
    l.finish_abort(true);
    CHECK(l.idle(err) && !t.usable(128,135,7,9,true));
    CHECK(t.begin(128,135,7,10,8,1024));
    CHECK(t.usable(128,135,7,10,true) && t.take(128,135,7,10));
    CHECK(l.idle(err) && !t.take(128,135,7,10));
}

void tc_first() {
    for (int n=1;n<=48;++n) {
        CHECK(v095::tc16_shape(n,2048,1024)==(n>=9 && n<=16));
        CHECK(!v095::tc16_shape(n,2048,512));
        CHECK(!v095::tc16_shape(n,2047,4096));
    }
    tree::GraphWork plan{};
    tree::ProjectionCounts total{};
    {
        tree::WorkScope s(&plan);
        tree::recording->tc16+=2;
        { tree::WorkScope proposal(nullptr); CHECK(!tree::recording); }
        ++tree::recording->dp16;
        ++tree::recording->compact1;
        ++tree::recording->compact5;
    }
    CHECK(!tree::recording && total.tc16==0);
    for (int i=0;i<7;++i) total.add(plan);
    CHECK(total.tc16==14 && total.dp16==7 && total.compact5==7 && total.compact1==7);
}

namespace groups=kernels::compact;

// One pass per x tile. Check natural and overprovisioned directories.
template<class Emit>
void stride(int width,int cap,int tokens,const std::vector<int>& offsets,Emit emit) {
    const int count=int(offsets.size())-1;
    const int y=groups::workers(width,cap);
    CHECK(y>0 && width*y<=groups::blocks && groups::active(count,cap)==count);
    std::vector<int> visits(count);
    for (int lane=0;lane<y;++lane) {
        for (int g=lane;g<groups::active(count,cap);g+=y) {
            CHECK(groups::span(offsets[g],offsets[g+1],cap,tokens));
            CHECK(++visits[g]==1);
            emit(g);
        }
    }
    CHECK(std::count(visits.begin(),visits.end(),1)==count);
}

void compact_plans(bool mode5) {
    CHECK(groups::active(-1,256)==0 && groups::active(257,300)==0 && groups::active(9,8)==0);
    CHECK(!groups::span(-1,1,8,4) && !groups::span(0,5,8,4) && !groups::span(7,9,8,4));
    CHECK(!groups::resident_window(33,264) && !groups::resident_window(32,255));
    int cases=0;
    for (int n : {1,8,12,16,24,32}) for (int count : {0,1,256,8,37}) {
        CHECK(groups::resident_window(n,8*n));
        const int cap=std::max(8*n,count);
        std::vector<int> off{0},tok,exp;
        for (int e=0;e<count;++e) {
            const int hits=count==1 || count==8 ? n : (cap/count+int(e<cap%count));
            for (int j=0;j<hits;++j) {
                tok.push_back((e+j)%n);
                exp.push_back(e);
            }
            off.push_back(int(tok.size()));
        }
        CHECK(off.back()<=cap);
        if (!mode5) {
            std::vector<int> hits(cap,-1);
            stride(32,cap,n,off,[&](int e) {
                int reads=0;
                for (int a=off[e];a<off[e+1];a+=8) {
                    ++reads;
                    for (int j=a;j<std::min(a+8,off[e+1]);++j) hits[j]=e;
                }
                CHECK(reads==groups::gu_loads(off[e+1]-off[e]));
            });
            CHECK(std::equal(exp.begin(),exp.end(),hits.begin()));
            stride(1,cap,n,off,[&](int e) { CHECK(hits[off[e]]==e); });
            ++cases;
            continue;
        }
        for (int tile : {8,16}) for (bool reuse : {false,true}) for (int K : {8,16}) {
            CHECK(gpu::wide_tile(n,tile,true)==(n>=8 ? tile : 0));
            std::vector<float> z(cap*32),gu(cap),expected(cap,-1.f),actual(cap,-1.f);
            std::vector<int> owner(cap,-1),first(32*16,cap);
            for (int h=0;h<off.back();++h) {
                int& f=first[16*tok[h]+(exp[h]/2)%K];
                f=std::min(f,h);
                owner[h]=reuse ? f : h;
            }
            auto basis=[&](int h,int r) { return ((exp[h]/2)%K+tok[h]*7-r)*.03125f; };
            auto dot=[&](int h,const float* v) {
                float acc=0;
                for (int r=0;r<32;++r) acc+=(v ? v[r] : basis(h,r))*((exp[h]*5+r)%71-29);
                uint32_t a[5]={0xf1,0x380b,0xded8a02f,0x98451231,0xe7d38e2};
                return acc+float(mih5::unpack(a,2+exp[h]%4,tok[h]))*.0625f;
            };
            for (int h=0;h<off.back();++h) expected[cap-1-h]=dot(h,nullptr)*(1+exp[h]%7);
            stride(8,cap,n,off,[&](int e) {
                for (int h=off[e];h<off[e+1];++h) if (owner[h]==h)
                    for (int r=0;r<32;++r) z[32*h+r]=basis(h,r);
            });
            stride(256,cap,n,off,[&](int e) {
                for (int lo=off[e];lo<off[e+1];lo+=tile)
                    for (int h=lo;h<std::min(lo+tile,off[e+1]);++h)
                        gu[h]=dot(h,&z[owner[h]*32]);
            });
            stride(4,cap,n,off,[&](int e) {
                for (int h=off[e];h<off[e+1];++h) gu[h]*=1+e%7;
            });
            stride(512,cap,n,off,[&](int e) {
                for (int h=off[e];h<off[e+1];++h) actual[cap-1-h]=gu[h];
            });
            CHECK(std::memcmp(actual.data(),expected.data(),cap*sizeof(float))==0);
            ++cases;
        }
    }
    std::printf("compact MIH%d plans=%d\n",mode5 ? 5 : 1,cases);
}
} // namespace

int main(int argc,char** argv) try {
    CHECK(argc==2);
    const std::string name=argv[1];
    if (name=="tree24") branches(24);
    else if (name=="tree32") branches(32);
    else if (name=="splat_tiles") splat_tiles();
    else if (name=="hard_caps") hard_caps();
    else if (name=="logit_rows") logit_rows();
    else if (name=="side_lease") leases();
    else if (name=="graph_replay") replay();
    else if (name=="graft") grafts();
    else if (name=="hops") positions();
    else if (name=="pipe") pipeline();
    else if (name=="wide16") wide(16);
    else if (name=="wide24") wide(24);
    else if (name=="wide32") wide(32);
    else if (name=="budget") budget();
    else if (name=="late_hop") late_hop();
    else if (name=="tc_first") tc_first();
    else if (name=="compact1") compact_plans(false);
    else if (name=="compact5") compact_plans(true);
    else CHECK(false);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"v096: %s\n",e.what());
    return 1;
}

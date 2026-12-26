// SPDX-License-Identifier: Apache-2.0
#include "haro/core/self_tree.hpp"
#include "haro/core/continuation_contract.hpp"
#include "haro/artifact/mih5.hpp"
#include "haro/core/serve_stop_bound.hpp"
#include <array>
#include <stdexcept>
#include <string>

namespace {
using namespace haro;
using namespace haro::self_tree;
#define CHECK(x) do {if (!(x)) throw std::runtime_error(#x);} while (0)
using Seq=std::vector<int32_t>;
constexpr int voc=2000;
static auto never=[](const int32_t*,int,int32_t*)->bool { throw std::runtime_error("unexpected neural draft"); };
static auto step=[](const int32_t* x,int n,int32_t* out) {
    for (int j=0;j<n;++j) out[j]=x[j]+1;
    return true;
};
struct Options {
    bool serve=true, draft_auto=false;
    int batch=0,pipeline_windows=0,lookup_chain=0;
    std::string layer_split,draft,draft_model,draft_vxdf,mtp;
};

void isolation() {
    Options o;
    CHECK(isolated(o,false) && !isolated(o,true));
    for (std::string* s : {&o.draft,&o.draft_model,&o.draft_vxdf,&o.mtp,&o.layer_split}) {
        *s="requested";
        CHECK(!isolated(o,false));
        s->clear();
    }
    o.batch=2; CHECK(!isolated(o,false));
    o={}; o.pipeline_windows=2; CHECK(!isolated(o,false));
    o={}; o.draft_auto=true; CHECK(!isolated(o,false));
    o={}; o.serve=false; CHECK(!isolated(o,false));
    Config c;
    CHECK(!c.active() && !c.parallel);
    c.parallel=true; CHECK(!c.valid(48));
    c.skip=true; CHECK(c.valid(48) && !c.valid(16));
    c.cap=33; CHECK(!c.valid(48));
    c.cap=32; c.steps=9; CHECK(!c.valid(48));
}
void environment() {
    // CTest gives this test its own process. Never depend on the caller's settings.
    const auto set=[](const char* key,const char* value) {
#ifdef _WIN32
        CHECK(_putenv_s(key,value)==0);
#else
        CHECK(setenv(key,value,1)==0);
#endif
    };
    const char* stacked[]={"HARO_DF2_2HOP","HARO_DF2_WIDE_BLOCK","HARO_DF2_NGRAM_GRAFT",
                           "HARO_DF2_ASYNC_PIPE","HARO_DF2_ASYNC_GUESS","HARO_DRAFT_SELF_TOPK"};
    for (auto key:stacked) set(key,"0");
    for (auto key:{"HARO_SELF_ADAPTIVE_T","HARO_SELF_SKIP_RETAIN_TRUNK"}) set(key,"1");
    set("HARO_PREFILL_COMPACT_ROUTE","1");
    CHECK(!full_routing(false) && !full_routing(true));
    set("HARO_PREFILL_COMPACT_ROUTE","0");
    CHECK(full_routing(false) && !full_routing(true));
    for (auto key:{"HARO_SELF_TREE_LINEAR","HARO_SELF_NGRAM_TREE","HARO_SELF_SKIP_DRAFT","HARO_SELF_SKIP_PARALLEL"}) set(key,"0");
    CHECK(!config().active() && !stage_b_flags());
    set("HARO_SELF_TREE_MAX_NODES","24");
    set("HARO_SELF_NGRAM_TREE","1");
    set("HARO_SELF_NGRAM_MIN_N","3");
    CHECK(config().ngram && !config().skip && config().valid(48));
    set("HARO_SELF_SKIP_DRAFT","1");
    set("HARO_SELF_SKIP_LAYERS","8..27");
    set("HARO_SELF_SKIP_STEPS","4");
    set("HARO_SELF_SKIP_PARALLEL","1");
    auto cfg=config();
    set("HARO_SELF_TREE_LINEAR","1");
    set("HARO_SELF_SKIP_STEPS","8");
    CHECK(config().linear && config().parallel && config().steps==8);
    set("HARO_SELF_TREE_LINEAR","0");
    set("HARO_SELF_SKIP_STEPS","4");
    CHECK(cfg.retain && cfg.adaptive);
    for (auto key:{"HARO_SELF_ADAPTIVE_T","HARO_SELF_SKIP_RETAIN_TRUNK"}) {
        set(key,"bogus"); CHECK(!config().valid(48));
        set(key,"0");
    }
    CHECK(!config().retain && !config().adaptive && config().valid(48));
    for (auto key:{"HARO_SELF_ADAPTIVE_T","HARO_SELF_SKIP_RETAIN_TRUNK"}) set(key,"1");
    CHECK(cfg.valid(48) && cfg.skip && cfg.parallel && cfg.cap==24 && cfg.layers()==20 && cfg.steps==4);
    Options o;
    for (auto key:stacked) {
        set(key,"1");
        CHECK(!isolated(o,stage_b_flags()));
        set(key,"0");
        CHECK(isolated(o,stage_b_flags()));
    }
    set("HARO_SELF_TREE_MAX_NODES","33");
    CHECK(!config().valid(48));
    set("HARO_SELF_TREE_MAX_NODES","16");
    set("HARO_SELF_SKIP_LAYERS","27..8");
    CHECK(!config().valid(48));
}
void interval() {
    Config c;
    CHECK(parse_interval("8..27",c.first,c.last));
    int layers=0;
    for (int i=0;i<40;++i) layers+=c.keep(i);
    CHECK(c.keep(7) && !c.keep(8) && !c.keep(27) && c.keep(28));
    CHECK(layers==20 && c.layers()==layers && layers*16==40*8);
    for (auto p:{"","8","8.27","8...27"," 8..27","8..27x","8..7","-1..28","0..27","3..39","9..400"})
        CHECK(!parse_interval(p,c.first,c.last));
    CHECK(c.first==8 && c.last==27);
    CHECK(parse_interval("10..29",c.first,c.last) && c.layers()==20);
}
void layout() {
    for (int n=1;n<=max_steps;++n) {
        tree::SelfPlanLayout x(n);
        CHECK(x.starts==1 && x.dst==x.starts+n+1 && x.tok==x.dst+n && x.ptr>=x.tok+n);
        CHECK(!(x.ptr&1) && x.words_used()==x.ptr+2*n && x.words_used()<=42);
        for (uint64_t stride:{8ull,1228800ull}) {
            constexpr uint64_t base=0x100000000ull;
            uint32_t plan[42]{};
            plan[0]=n;
            plan[x.starts+n]=n;
            for (int t=0;t<n;++t) {
                plan[x.starts+t]=plan[x.dst+t]=plan[x.tok+t]=uint32_t(t);
                const uint64_t p=base+(t%2 ? 0 : 255)*stride;
                plan[x.ptr+t*2]=uint32_t(p);
                plan[x.ptr+t*2+1]=uint32_t(p>>32);
            }
            for (int t=0;t<n;++t) {
                CHECK(plan[x.starts+t+1]-plan[x.starts+t]==1 && plan[x.dst+t]==plan[x.tok+t]);
                const auto p=uint64_t(plan[x.ptr+2*t])+(uint64_t(plan[x.ptr+2*t+1])<<32);
                CHECK(p>=base && p<base+stride*256 && (p-base)/stride==(t%2 ? 0u : 255u));
            }
        }
    }
}
void check_tree(const VxdfTreeSpec& t) {
    int32_t m[tree::words]{};
    for (int j=0;j<t.n_nodes;++j) {
        m[j]=t.parent[j];
        CHECK(continuation::ancestry(j,t.spine_len,m[j],t.depth[j],t.ancestor_mask[j]));
        CHECK(t.token_id[j]>=0 && t.token_id[j]<voc);
    }
    CHECK(tree::schedule(m,t.n_nodes,t.spine_len,77));
}
void suffix(int cap) {
    Config c; c.ngram=true; c.cap=cap;
    Seq h{1,2,3,8,1,2,3};
    for (int j=11;j<60;++j) h.push_back(j);
    h.resize(70000,100); h.push_back(1); h.push_back(2);
    Request r;
    VxdfTreeSpec t;
    CHECK(r.propose(c,h,h.size(),3,cap,voc,never,t));
    CHECK(t.n_nodes==cap && t.has_branches() && t.token_id[1]==11);
    check_tree(t);
    CHECK(t.token_id[t.spine_len]==8 && t.parent[t.spine_len]==0);
    int32_t y[32]{};
    y[0]=8; y[t.spine_len]=97;
    const auto leaf=vxdf::verify_vxdf_tree_greedy(t,y);
    CHECK(leaf.spine_keep==1 && leaf.accepted_leaf==t.spine_len && leaf.n_emitted==2);
    CHECK(leaf.tokens[0]==8 && leaf.tokens[1]==97);
    r.reset(3);
    h={1,2};
    CHECK(r.propose(c,h,2,3,cap,voc,never,t) && t.n_nodes==1);
    CHECK(!r.propose(c,h,3,3,cap,voc,never,t));
    CHECK(!r.propose(c,h,2,3,cap+1,voc,never,t));
}
void replay() {
    Config c; c.ngram=true; c.adaptive=false;
    VxdfTreeSpec prev,t; prev.spine_len=prev.n_nodes=6;
    int32_t rejected[]={9,8,7,42,44};
    std::copy_n(rejected,5,prev.token_id+1);
    int32_t y[]={7,77,78,79,80,81};
    Request r;
    Seq h{9,8};
    r.committed(prev,1,2,7,y);
    CHECK(r.propose(c,h,2,7,8,voc,never,t));
    // Both 9,8,7 -> 42 and 8,7,42 -> 44 are present in the rejected spine.
    CHECK(t.token_id[1]==42 && t.token_id[2]==44);
    CHECK(r.stats.recycled==2 && t.has_branches());
    CHECK(t.token_id[t.spine_len]==77 && t.parent[t.spine_len]==0);
    CHECK(r.propose(c,h,2,7,8,voc,never,t) && t.n_nodes==1);
    r.committed(prev,1,2,7,y);
    CHECK(r.propose(c,h,2,6,8,voc,never,t) && t.n_nodes==1);
    r.committed(prev,1,3,7,y);
    CHECK(r.propose(c,h,2,7,8,voc,never,t) && t.n_nodes==1);
    r.reset(3); r.committed(prev,1,2,6,y);
    CHECK(r.propose(c,h,2,6,8,voc,never,t) && t.token_id[1]==77 && r.stats.lookahead==5);
    r.committed(prev,1,2,7,y); r.reset(3);
    CHECK(r.propose(c,h,2,7,8,voc,never,t) && t.n_nodes==1);
}
void skip(bool parallel) {
    Config c; c.skip=true; c.parallel=parallel;
    Seq h{31,32,33};
    VxdfTreeSpec t;
    Request r;
    CHECK(r.propose(c,h,h.size(),50,24,voc,step,t));
    CHECK(t.n_nodes==5 && t.token_id[1]==51 && t.token_id[4]==(parallel ? 32 : 54));
    CHECK(r.stats.skip_rows==4 && r.stats.skip_passes==(parallel ? 1 : 4));
    CHECK(r.propose(c,h,h.size(),50,2,voc,step,t) && t.n_nodes==2);
    CHECK(r.propose(c,h,h.size(),50,1,voc,never,t) && t.n_nodes==1);
    auto bad=[](const int32_t*,int n,int32_t* out) { out[n-1]=voc; return true; };
    CHECK(!r.propose(c,h,h.size(),50,24,voc,bad,t));
    auto fail=[](const int32_t*,int,int32_t*) { return false; };
    CHECK(!r.propose(c,h,h.size(),50,24,voc,fail,t));
    c.ngram=true;
    h.clear(); for (int i=48;i<=93;++i) h.push_back(i);
    h.push_back(48); h.push_back(49);
    r.reset(3);
    CHECK(r.propose(c,h,h.size(),50,24,voc,step,t));
    check_tree(t);
    CHECK(t.n_nodes==24 && t.token_id[23]==73 && r.stats.copies==19);
}
void directory() {
    using namespace haro::mih5;
    alignas(128) Expert dir[experts]{};
    const auto base=reinterpret_cast<const uint8_t*>(dir);
    for (unsigned k : {8u,16u}) {
        uint32_t end=first_expert(k);
        for (unsigned j=0;j<experts;++j) {
            dir[j]={end,uint8_t(j%k),uint8_t((j+3)%k),uint8_t(j%4),0};
            end+=expert_bytes(dir[j].tier+2);
        }
        for (unsigned j=0;j<experts;++j) {
            auto p=mih5::directory_entry(base,j,k,end);
            CHECK(p==&dir[j] && reinterpret_cast<const uint8_t*>(p)==base+j*8);
            CHECK(p->rel_offset+expert_bytes(p->tier+2)==(j==255 ? end : dir[j+1].rel_offset));
        }
        CHECK(!mih5::directory_entry(base,256,k,end) && !mih5::directory_entry(base,~0u,k,end));
        CHECK(!mih5::directory_entry(base+1,0,k,end) && !mih5::directory_entry(base,0,4,end));
        CHECK(!mih5::directory_entry(base,255,k,end-128));
        CHECK(!mih5::directory_entry(nullptr,0,k,end));
        const auto valid=dir[255];
        auto reject=[&] {
            CHECK(!mih5::directory_entry(base,255,k,end));
            dir[255]=valid;
        };
        dir[255].tier=4; reject();
        dir[255].gu_cluster=uint8_t(k); reject();
        dir[255].down_cluster=uint8_t(k); reject();
        dir[255].reserved=1; reject();
        dir[255].rel_offset=first_expert(k)-128; reject();
        dir[255].rel_offset+=1; reject();
        dir[255].rel_offset=UINT32_MAX-127; reject();
    }
}

void one_pass() {
    Config c; c.skip=c.parallel=true; c.steps=8;
    Request req;
    Seq h{12,13,14,15,16,17,18,19};
    VxdfTreeSpec t;
    int calls=0;
    auto block=[&](const int32_t* input,int rows,int32_t* out) {
        ++calls;
        CHECK(rows==8 && input[0]==20);
        for (int j=1;j<rows;++j) CHECK(input[j]==20-j);
        return step(input,rows,out);
    };
    CHECK(req.propose(c,h,h.size(),20,24,voc,block,t));
    CHECK(calls==1 && t.spine_len==9 && t.n_nodes==9);
    CHECK(req.stats.parallel8==1 && req.stats.skip_passes==1 && req.stats.skip_rows==8);
    check_tree(t);
    auto bad=[](const int32_t*,int n,int32_t* out){std::fill_n(out,n,-1);return true;};
    CHECK(req.propose(c,h,h.size(),20,24,voc,bad,t));
    CHECK(req.stats.rejected_plans==1 && t.n_nodes==1 && t.token_id[0]==20);
    check_tree(t);
    c.parallel=false;
    calls=0;
    auto partial=[&](const int32_t*,int n,int32_t* out){CHECK(n==1); out[0]=++calls<3 ? 21 : -1;return true;};
    CHECK(req.propose(c,h,h.size(),20,24,voc,partial,t) && calls==3);
    CHECK(t.n_nodes==1 && req.stats.rejected_plans==2);
}

void linear_only() {
    Config c; c.ngram=true; c.linear=true;
    Seq h{1,2,3,8,1,2,3};
    for (int j=11;j<60;++j) h.push_back(j);
    h.push_back(1); h.push_back(2);
    for (int width : {16,24}) {
        Request req;
        VxdfTreeSpec t;
        CHECK(req.propose(c,h,h.size(),3,width,voc,never,t));
        CHECK(t.spine_len==width && t.n_nodes==width && !t.has_branches());
        for (int j=1;j<width;++j) CHECK(t.token_id[j]==10+j);
        CHECK(!req.stats.skip_rows && req.stats.copies==width-1);
        check_tree(t);
    }
}

// Synthetic integer state journal. No floating-point or device equivalence
// is implied. Every logical row changes every layer, including skipped layers.
struct State {
    using Word=uint32_t;
    std::array<std::array<Word,4>,30> gdn{}; // recurrent word and three conv taps
    std::array<std::array<Word,64>,10> qsa{}; // circular KV + index fingerprints
    std::array<Word,2> ple{};
    int cursor=0;
    bool operator==(const State& b) const {
        return cursor==b.cursor && gdn==b.gdn && qsa==b.qsa && ple==b.ple;
    }
    Word push(int id,const Config* kept=nullptr) {
        Word v=Word(id)+Word(cursor)*33u+ple[0]*7u+ple[1]*13u;
        int m=0;
        for (int l=0;l<40;++l) {
            if (kept && !kept->keep(l)) { m+=l%4!=3; continue; }
            v=v*65599u+Word(l+1);
            if (l%4==3) {
                auto& page=qsa[l/4];
                v+=page[(cursor+63)%64];
                page[cursor%64]=v;
            } else {
                auto& h=gdn[m++];
                v+=h[0]*5u+h[1]*3u+h[2]*7u+h[3]*11u;
                h={v,h[2],h[3],Word(id)};
            }
        }
        ple={ple[1],Word(id)};
        ++cursor;
        return v;
    }
};

void adaptive_miss() {
    Request r;
    Config c; c.ngram=true; c.skip=true;
    Seq h{1,2}; VxdfTreeSpec stale{},t;
    stale.n_nodes=stale.spine_len=24;
    int32_t predictions[32]{};
    for (int j=0;j<24;++j) predictions[j]=stale.token_id[j]=75+j;
    // Even a live proposal vector and a ready neural hook cannot pad a miss.
    for (int j=0;j<512;++j) {
        r.committed(stale,1,h.size(),j+3,predictions);
        CHECK(r.propose(c,h,h.size(),j+3,24,voc,never,t));
        CHECK(t.n_nodes==1 && !c.graph(t,true) && t.token_id[0]==j+3);
        r.stats.record(t,0,false,false,{});
        h.push_back(j+3);
    }
    CHECK(r.stats.cold() && r.stats.misses==512 && r.stats.singletons==512);
    CHECK(!r.stats.proposed && !r.stats.skip_rows && r.stats.throttled>0);
    h.push_back(1); h.push_back(2);
    CHECK(r.propose(c,h,h.size(),3,24,voc,never,t));
    CHECK(!c.graph(t,true) && t.spine_len==24 && r.stats.matches==1);
    r.stats.record(t,4,false,false,{});
    CHECK(!r.stats.cold());
    r.reset(3);
    CHECK(!r.stats.windows && !r.stats.cold() && !r.stats.misses);
}
void linear_first() {
    Config c; c.ngram=true;
    for (int len=1;len<=15;++len) {
        Seq h{1,2,3};
        for (int i=0;i<len;++i) h.push_back(10+i);
        h.push_back(1); h.push_back(2);
        // End the supported path by asking for exactly len successors.
        Request r; VxdfTreeSpec t;
        CHECK(r.propose(c,h,h.size(),3,len+1,voc,never,t));
        CHECK(t.spine_len==len+1 && t.n_nodes==len+1 && !c.graph(t,true));
        CHECK(!c.graph(t,false));
        c.adaptive=false; CHECK(c.graph(t,true)); c.adaptive=true;
    }
    Seq h{1,2,3,4,1,2,3,6,1,2};
    Request r; VxdfTreeSpec t;
    CHECK(r.propose(c,h,h.size(),3,24,voc,never,t));
    CHECK(c.graph(t,false) && t.has_branches());
    CHECK(t.parent[t.spine_len]==0 && t.token_id[t.spine_len]==4);
    c.linear=true;
    CHECK(r.propose(c,h,h.size(),3,24,voc,never,t));
    CHECK(!c.graph(t,true) && !t.has_branches());
}

// Mutate rows using the native append layouts independently of the journal.
// Test the same transfer code the GPU invokes, including inactive indexer rows.
void cache_restore() {
    using U=uint32_t;
    using Vec=std::vector<U>;
    int cases=0;
    for (bool splat : {false,true}) for (int rows=1;rows<=8;++rows)
    for (int base : {0,1,2,3,4,7,14,15,31,60,63,64,123,127}) {
        constexpr int sink=3, ring=16, ps=16, cells=160, dim=128;
        int32_t pages[cells/ps]{};
        for (int j=0;j<cells/ps;++j) pages[j]=cells/ps-1-j;
        Vec k(splat ? ring*256 : cells*72),v(k.size()),sk(sink*256),sv(sk.size()),surp(ring);
        Vec tail(3*dim),dead(dim),pool((cells/4+1)*dim),cursor(1);
        std::array<Vec*,9> live{&k,&v,&sk,&sv,&surp,&tail,&dead,&pool,&cursor};
        std::array<Vec,9> before;
        U pattern=0x79ac45u;
        for (int j=0;j<9;++j) {
            for (auto& word:*live[j]) word=pattern=pattern*1664525u+1013904223u;
            before[j]=*live[j];
        }
        tree::DraftCache a;
        a.k=k.data(); a.v=v.data();
        if (splat) {
            a.sink_k=sk.data(); a.sink_v=sv.data(); a.surprise=surp.data();
            a.sink=sink; a.ring=ring;
        } else {
            a.tail=tail.data(); a.dead=dead.data(); a.pool=pool.data();
            a.cursor=cursor.data(); a.dim=dim; a.page_size=ps; a.pages=pages;
        }
        Vec save(a.words(rows)+2,0xabcdefu);
        for (int row=0;row<=rows;++row) for (int i=0;i<128;++i)
            a.transfer<false>(save.data()+1,base,rows,row,i,128);
        for (int p=base;p<base+rows;++p) {
            if (splat) {
                const int slot=p<sink ? p : (p-sink)%ring;
                std::fill_n((p<sink ? sk : k).begin()+slot*256,256,1u);
                std::fill_n((p<sink ? sv : v).begin()+slot*256,256,2u);
                if (p>=sink) surp[slot]=0;
            } else {
                for (int h=0;h<2;++h) {
                    int at=((pages[p/ps]*2+h)*ps+p%ps)*36;
                    std::fill_n(k.begin()+at,36,3u); std::fill_n(v.begin()+at,36,4u);
                }
                if (p%4<3) std::fill_n(tail.begin()+(p%4)*dim,dim,5u);
                if (!p) { std::fill(dead.begin(),dead.end(),6u); std::fill_n(pool.begin(),dim,7u); }
                if (p%4==3) { std::fill_n(pool.begin()+p/4*dim,2*dim,8u); cursor[0]=p; }
            }
        }
        CHECK(k!=before[0] || sk!=before[2]);
        for (int row=0;row<=rows;++row) for (int i=0;i<128;++i)
            a.transfer<true>(save.data()+1,base,rows,row,i,128);
        for (int j=0;j<9;++j) CHECK(*live[j]==before[j]);
        CHECK(save.front()==0xabcdefu && save.back()==save.front());
        ++cases;
    }
    CHECK(cases==224);
    std::printf("KV restore: %d full-index and Splat cases\n",cases);
}

void retained() {
    for (int mode=3;mode<=8;++mode) {
        Config c; c.skip=true; c.parallel=mode>=4; c.steps=c.parallel ? mode : 4;
        Request r;
        State live;
        Seq history;
        for (int i=0;i<63;++i) { history.push_back(i%9); live.push(i%9); }
        State oracle=live;
        int anchor=3, emitted=0, hits=0, rejects=0;
        while (emitted<512) {
            const int budget=std::min(24,512-emitted), n=std::min(c.steps,budget-1);
            const auto calls=r.stats.retained_calls, rows=r.stats.retained_rows;
            const State prefix=live;
            ProposalInputs p;
            int pass=0;
            auto project=[&](const int32_t* in,int count,int32_t* out) {
                return p.issue(c,in,count,out,r.stats,
                    [&](const int32_t* ids,int width,int32_t* dst,bool retain,bool last) {
                        ++pass;
                        CHECK(retain && last!=c.parallel && ids[0]==anchor);
                        CHECK(width==(c.parallel ? n : pass));
                        State tmp=live;
                        for (int j=0;j<width;++j) {
                            const int next=tmp.push(ids[j],&c)%7;
                            if (!last || j+1==width) dst[last ? 0 : j]=next;
                            else CHECK(ids[j+1]==next);
                        }
                        for (int a=0;a<30;++a)
                            CHECK((tmp.gdn[a]==prefix.gdn[a])==(a>=6 && a<21));
                        for (int a=0;a<10;++a)
                            CHECK((tmp.qsa[a]==prefix.qsa[a])==(a>=2 && a<7));
                        CHECK(tmp.cursor==prefix.cursor+width && live==prefix);
                        return true;
                    });
            };
            VxdfTreeSpec t;
            CHECK(r.propose(c,history,history.size(),anchor,budget,voc,project,t));
            CHECK(live==prefix && t.n_nodes==n+1 && !t.has_branches());
            CHECK(r.stats.retained_calls-calls==(c.parallel ? int(n>0) : n));
            CHECK(r.stats.retained_rows-rows==(c.parallel ? n : n*(n+1)/2));
            State tmp=live;
            std::array<State,9> tape;
            int32_t y[32]{};
            for (int j=0;j<t.n_nodes;++j) {
                y[j]=tmp.push(t.token_id[j])%7;
                tape[j]=tmp;
            }
            const auto walk=vxdf::verify_vxdf_tree_greedy(t,y);
            CHECK(walk.n_emitted>0 && walk.n_emitted<=t.n_nodes);
            hits+=walk.n_emitted-1;
            rejects+=walk.n_emitted<t.n_nodes;
            for (int j=0;j<walk.n_emitted;++j) {
                CHECK(t.token_id[walk.path_nodes[j]]==anchor);
                const int next=oracle.push(anchor)%7;
                CHECK(next==walk.tokens[j]);
                history.push_back(anchor);
                anchor=next;
                ++emitted;
            }
            live=tape[walk.path_nodes[walk.n_emitted-1]];
            CHECK(live==oracle);
            r.committed(t,walk.n_emitted,history.size(),anchor,y);
        }
        CHECK(emitted==512 && hits>0 && rejects>0);
    }
    std::puts("retained state model: serial K=4 and parallel D=4..8 x 512 exact IDs");
}

void rollback() {
    Config c; c.parallel=c.skip=true; c.steps=8;
    Seq history(61,7);
    Request req;
    VxdfTreeSpec t;
    CHECK(req.propose(c,history,61,19,24,voc,step,t));
    CHECK(t.n_nodes==9 && t.spine_len==9);
    // One terminal alternative at each of the eight possible decisions.
    for (int j=0;j<8;++j) {
        const int leaf=t.n_nodes++;
        t.parent[leaf]=int8_t(j);
        t.token_id[leaf]=100+j;
        t.depth[leaf]=uint8_t(j+1);
        t.ancestor_mask[leaf]=t.ancestor_mask[j]|(1u<<leaf);
    }
    check_tree(t);
    int cases=0;
    for (int pos : {61,63,64,127}) {
        State base;
        for (int j=0;j<pos;++j) base.push(j%17);
        int32_t meta[tree::words]{};
        for (int j=0;j<t.n_nodes;++j) meta[j]=t.parent[j];
        CHECK(tree::schedule(meta,t.n_nodes,t.spine_len,pos));
        // Evaluate in the device visitation order. Siblings cannot advance
        // the running spine. Check every saved state against a serial path.
        std::vector<State> tape(t.n_nodes);
        State live=base;
        for (int n=0;n<t.n_nodes;++n) {
            const int j=(uint32_t(meta[tree::order+n/4])>>(8*(n%4)))&255;
            State row=live;
            row.push(t.token_id[j]);
            tape[j]=row;
            if (j<t.spine_len) live=row;
            State direct=base;
            for (int i=0;i<=j;++i) if (t.ancestor_mask[j]&(1u<<i)) direct.push(t.token_id[i]);
            CHECK(direct==row);
        }
        for (int accepted=0;accepted<=8;++accepted) for (int branch=0;branch<=int(accepted>0);++branch) {
            int32_t y[32]{};
            const int edges=accepted-branch;
            for (int j=0;j<edges;++j) y[j]=t.token_id[j+1];
            if (branch) y[edges]=t.token_id[9+edges];
            y[branch ? 9+edges : edges]=999;
            const auto walk=vxdf::verify_vxdf_tree_greedy(t,y);
            CHECK(walk.n_accepted==accepted && walk.n_emitted==accepted+1);
            CHECK((walk.accepted_leaf>=0)==bool(branch));
            for (int keep=0;keep<=accepted+1;++keep) {
                int sp=walk.spine_keep, lf=walk.accepted_leaf;
                if (!keep) {
                    CHECK(core::serve_skip_stopped_window(true,true,false,false,true));
                    CHECK(!clip_commit(t,0,sp,lf));
                    continue;
                }
                CHECK(core::serve_stop_bound(walk.n_emitted,keep,walk.tokens,[](int){return false;})==keep);
                CHECK(clip_commit(t,keep,sp,lf));
                CHECK(sp+int(lf>=0)==keep);
                CHECK((lf>=0)==(branch && keep==accepted+1));
                if (lf>=0) CHECK(continuation::leaf_commit(lf,t.n_nodes,t.spine_len,sp,meta));
                const int physical=lf<0 ? sp-1 : lf;
                State actual=tape[physical], serial=base;
                int anchor=t.token_id[0];
                for (int j=0;j<keep;++j) {
                    CHECK(anchor==t.token_id[walk.path_nodes[j]]);
                    serial.push(anchor);
                    anchor=walk.tokens[j];
                }
                CHECK(actual==serial && actual.cursor==pos+keep);
                // A new window first consumes the bonus. Verify resumed state.
                actual.push(y[physical]); serial.push(anchor);
                CHECK(actual==serial);
                ++cases;
            }
            if (branch) {
                int sp=walk.spine_keep, lf=walk.accepted_leaf;
                const int eos=core::serve_stop_bound(walk.n_emitted,32,walk.tokens,
                    [&](int id){return id==t.token_id[lf];});
                CHECK(eos==sp && clip_commit(t,eos,sp,lf) && lf==-1);
                sp=walk.spine_keep; lf=walk.accepted_leaf;
                CHECK(!clip_commit(t,walk.n_emitted+1,sp,lf));
            }
        }
    }
    CHECK(cases==356);
    std::printf("synthetic journal: %d prefix and resume cases, 30 GDN + 10 QSA layers\n",cases);
}

void parity() {
    // A synthetic, prefix-dependent target. Recompute each node from its
    // actual parent and compare committed output with a one-row oracle.
    for (int mode=0;mode<9;++mode) for (int cap : {16,24,32}) {
        Config c; c.cap=cap;
        c.ngram=mode==0 || (mode>=3 && mode!=6);
        c.skip=mode>0 && mode!=5;
        c.linear=mode==5 || mode==8;
        c.parallel=mode==2 || mode==4 || mode>=6;
        if (mode>=6) c.steps=8;
        Request r;
        Seq h;
        for (int i=0;i<77;++i) h.push_back(i%13);
        int anchor=12, emitted=0;
        auto target=[](int x,int pos) { return (x+1+(pos%41==13 ? 2 : 0))%13; };
        while (emitted<512) {
            VxdfTreeSpec t;
            int budget=std::min(512-emitted,cap);
            CHECK(r.propose(c,h,h.size(),anchor,budget,voc,step,t));
            check_tree(t);
            int32_t raw[32]{};
            for (int j=0;j<t.n_nodes;++j)
                raw[j]=target(t.token_id[j],int(h.size())+t.depth[j]);
            const auto result=vxdf::verify_vxdf_tree_greedy(t,raw);
            CHECK(result.n_emitted>=1 && result.n_emitted<=budget);
            for (int j=0;j<result.n_emitted;++j) {
                CHECK(t.token_id[result.path_nodes[j]]==anchor);
                int y=target(anchor,int(h.size()));
                CHECK(y==result.tokens[j]);
                h.push_back(anchor); anchor=y; ++emitted;
            }
            r.committed(t,result.accepted_leaf<0 ? result.n_emitted : result.spine_keep,h.size(),anchor,raw);
        }
        CHECK(emitted==512);
        if (mode>=6) CHECK(r.stats.parallel8>0 && !r.stats.rejected_plans);
    }
    std::puts("synthetic target: 27 arms x 512 exact IDs");
}
} // namespace
int main(int argc,char** argv) try {
    CHECK(argc==2);
    const std::string name=argv[1];
    if (name=="isolation") isolation();
    else if (name=="environment") environment();
    else if (name=="interval") interval();
    else if (name=="layout") layout();
    else if (name=="tree16") suffix(16);
    else if (name=="tree24") suffix(24);
    else if (name=="tree32") suffix(32);
    else if (name=="recycle") replay();
    else if (name=="serial") skip(false);
    else if (name=="parallel") skip(true);
    else if (name=="directory") directory();
    else if (name=="one_pass") one_pass();
    else if (name=="linear") linear_only();
    else if (name=="rollback") rollback();
    else if (name=="oracle") parity();
    else if (name=="adaptive") adaptive_miss();
    else if (name=="linear_first") linear_first();
    else if (name=="cache_restore") cache_restore();
    else if (name=="retained") retained();
    else CHECK(false);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"failed: %s\n",e.what());
    return 1;
}

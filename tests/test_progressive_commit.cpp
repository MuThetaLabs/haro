#include "haro/draft/progressive_commit.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace haro::draft::progressive;
namespace {
constexpr U64 base=65536, maximum=std::numeric_limits<U64>::max();
int positives=0,negatives=0;
#define TEST(c) do {if(!(c)) throw std::logic_error("failure on line "+std::to_string(__LINE__));} while(false)
template<class F> void rejects(F f) {
    try {f();}catch(const std::runtime_error&) {++negatives;return;}
    throw std::logic_error("bad transition accepted");
}
Admission admission(U32 b=1) {
    Admission a{};
    a.source={41,73,17,base,{0,3,12,24,39},42,base,91,2};
    a.request=141;a.private_gen=9001;a.start_ns=100;a.deadline_ns=900000;
    a.paths=b;a.logit_count=510;a.eos=509;a.output_limit=131072;a.protected_count=16;
    a.limits={16,16,32,32,16};
    a.opt_in=a.v5_validated=a.warm_committed=a.anchor_pending=true;
    a.suffix_prefilled=a.exact_taps=a.isolated=a.split_verified=true;
    return a;
}
LayerEvent event(const Admission& a,U32 j) {
    return {a.source.owner,a.request,a.source.snapshot_gen,3+4*j,j%2,1+j/2,true,true,true,
            {11+j,38+j},{11+j,38+j}};
}
State initial(U32 seed) {
    State s;
    s.id={41,141,73,base,0};s.masks=complete;
    for(U32 j=0;j<30;++j) {s.gdn[j]={17+j};s.conv[j]={11+j,19+j,23+j};}
    for(U32 j=0;j<10;++j) {s.kv[j]={31+j};s.kv_cursor[j]=base;s.splat[j]={41+j,3};}
    s.history={3,4};s.auxiliary={19,7};s.sampler_pos=base;s.rng={seed,0,0};
    for(U32 j=0;j<5;++j) s.taps[j]={j,0,0};
    for(U32 j=0;j<6;++j) s.journals[j]={j,42};
    return s;
}
Words draw(const State& s) {
    const auto i=static_cast<U32>(s.sampler_pos-base+1);
    return {s.rng[0],i,s.rng[0]?(s.rng[0]*991+17*i*i+233*i)%193:0};
}
Token token(const State& s) {
    const U32 i=static_cast<U32>(s.id.position-base);
    return (s.gdn[i%30][0]+s.kv[(3*i)%10][0]+s.history[0]+draw(s)[2])%509;
}
State step(State s,Token t,U32 branch,bool already_drawn=false) {
    if(!already_drawn) {s.rng=draw(s);++s.sampler_pos;}
    ++s.id.position;s.id.branch=branch;
    const U32 pos=static_cast<U32>(s.id.position);
    for(U32 j=0;j<30;++j) {
        s.gdn[j][0]=(s.gdn[j][0]*7+t+j)%65521;
        auto& v=s.conv[j];v[0]=v[1];v[1]=v[2];v[2]=s.gdn[j][0]+t;
    }
    for(U32 j=0;j<10;++j) {
        s.kv[j][0]=(s.kv[j][0]+3*t+j)%65521;
        ++s.kv_cursor[j];s.splat[j][0]=(s.splat[j][0]*11+t+j)%65521;
        s.splat[j][1]=pos%64;
    }
    s.history={s.history[1],t};s.auxiliary={s.auxiliary[1],pos+t};
    for(U32 j=0;j<5;++j) s.taps[j]={pos%2048,t,s.gdn[5*j][0]};
    for(U32 j=0;j<6;++j) s.journals[j]={pos,(s.journals[j][1]*7+t+3*j)%65521};
    return s;
}
State root(U32 seed) {return step(initial(seed),42,0,true);}
Words serial(State& s,U32 count) {
    Words out;
    for(U32 i=0;i<count;++i) {
        const auto t=token(s);out.push_back(t);s=step(s,t,0);
    }
    return out;
}
Decision decision(const State& s) {
    Decision d;d.mark=s;d.token=token(s);d.logits.assign(510,0.f);d.logits[d.token]=2.f;
    d.rng_after=draw(s);
    for(U32 i=0;i<10;++i) d.ordered_pages[i]={s.splat[i][0],s.splat[i][1],i};
    return d;
}
struct Engine final:Driver {
    U64 now=101;
    U32 seed,match;
    int drafts=0,passes=0,drains=0,published=0,replays=0;
    bool shadow=false,valid=true,fail_drain=false,fail_commit=false,overrun=false;
    Proposal draft{};
    Tree seen;
    Words batch;
    std::optional<Publication> receipt;
    std::function<void(std::vector<Decision>&)> corrupt;
    std::function<void(State&)> restore_fault,replay_fault;
    explicit Engine(U32 s=0,U32 a=7):seed(s),match(a) {
        auto st=root(seed);auto truth=serial(st,7);
        for(U32 j=0;j<7;++j) draft.primary[j]=j<a?truth[j]:(truth[j]+1)%509;
        for(U32 j=0;j<3;++j) draft.runner_up[j]=(draft.primary[6-j]+508)%509;
    }
    U64 now_ns() const noexcept override {return now;}
    bool current(const Admission&) const noexcept override {return valid;}
    Proposal private_forward(const Admission&) override {
        TEST(!drafts && !published && !drains);++drafts;now+=100;return draft;
    }
    std::vector<Decision> verify_once(const Tree& tree) override {
        TEST(drafts==1 && !passes && !published);++passes;now+=500;seen=tree;
        std::vector<Decision> out;
        for(U32 i=0;i<tree.rows.size();++i) {
            const auto n=tree.rows[i];
            State st=i?step(out.at(n.parent).mark,n.token,i):root(seed);
            out.push_back(decision(st));batch.push_back(out.back().token);
        }
        if(corrupt) corrupt(out);
        return out;
    }
    Decision reference(const Tree& tree,U32 k) override {
        // Independent path reconstruction using the visibility mask, not
        // the parent-state cache used in the one-pass batch above.
        auto s=root(seed);
        for(U32 i=1;i<=k;++i) if(tree.rows[k].ancestors&(1u<<i))
            s=step(s,tree.rows[i].token,i);
        return decision(s);
    }
    State restore(const State& s) override {
        auto out=s;if(restore_fault) restore_fault(out);return out;
    }
    State replay(const State& s,Token t,const Identity& id) override {
        TEST(token(s)==t);++replays;
        auto out=step(s,t,id.branch);
        if(replay_fault) replay_fault(out);
        return out;
    }
    bool drain_and_retire(U64 gen) noexcept override {
        ++drains;now+=overrun?1000000:17;
        return !fail_drain && gen==9001;
    }
    bool publish_atomic(const Admission& a,const Publication& p) override {
        TEST(!a.shadow_only && a.greedy && a.paths==1);
        return accept(a,p);
    }
    bool publish_shadow(const Admission& a,const Publication& p) override {
        TEST(a.shadow_only);shadow=true;
        return accept(a,p);
    }
    bool accept(const Admission& a,const Publication& p) {
        TEST(!published && passes==1 && drains==1 && valid && now<=a.deadline_ns);
        if(fail_commit) return false;
        receipt=p;++published;return true;
    }
};
void ready(Attempt& tx,const Admission& a,bool alternate=false) {
    tx.begin();
    if(!alternate) tx.draft_ready(a.source,a.private_gen);
    for(U32 i=0;i<10;++i) tx.target_ready(event(a,i));
    if(alternate) tx.draft_ready(a.source,a.private_gen);
}
void finish(Attempt& tx,Engine& e,U32 stop) {
    TEST(tx.phase()==Phase::checked && !e.published && !e.receipt);
    tx.publish();
    TEST(tx.phase()==Phase::closed && tx.drained() && e.published==1 && tx.elapsed_ns()==618);
    const auto& p=e.receipt.value();
    const auto pending=tx.take_pending();
    TEST(pending.shadow_only==e.shadow);
    const auto kept=static_cast<U32>(p.release.size()-1);
    TEST(pending.position==base+kept+1 && pending.generation==74 && pending.token==p.release.back());
    auto expected=root(e.seed);
    auto prefix=serial(expected,kept);
    TEST(std::equal(prefix.begin(),prefix.end(),p.release.begin()));
    TEST(token(expected)==pending.token);
    expected.rng=draw(expected);++expected.sampler_pos;expected.id.generation=74;
    TEST(identical(expected,p.state));
    State actual=step(p.state,pending.token,0,true);
    auto complete_stream=p.release;
    auto tail=serial(actual,stop-kept-1);
    complete_stream.insert(complete_stream.end(),tail.begin(),tail.end());
    auto s=root(e.seed);auto oracle=serial(s,stop);s.id.generation=74;
    TEST(complete_stream==oracle && identical(actual,s));
    ++positives;
}
template<class F> void array(std::size_t n,F value) {
    std::cout<<"[";
    for(U32 i=0;i<n;++i) std::cout<<(i?",":"")<<value(i);
    std::cout<<"]";
}
void run_branches(bool report) {
    U32 cases=0,rows=0;
    for(U32 seed=0;seed<16;++seed) for(U32 a=0;a<=7;++a)
        for(U32 b=1;b<=4;++b) for(U32 stop:{1,4,8}) {
            const auto cfg=admission(b);
            Engine e(seed,a);Attempt tx(cfg,e);ready(tx,cfg,(seed&1)!=0);
            tx.check({0},[stop](const Words& x){return x.size()==stop;});
            finish(tx,e,32);
            const auto& tree=e.seen;const auto& p=e.receipt.value();
            const U32 n=static_cast<U32>(tree.rows.size());
            TEST(n==8+b*(b-1)/2 && e.replays==static_cast<int>(p.release.size()-1));
            ++cases;rows+=n;
            if(!report) continue;
            std::cout<<"{\"seed\":"<<seed<<",\"base_match\":"<<a<<",\"B\":"<<b<<",\"virtual\":"<<8*b
                     <<",\"rows\":"<<n<<",\"width\":"<<tree.reserved_width<<",\"stop\":"<<stop
                     <<",\"matched\":"<<p.release.size()-1<<",\"diffs\":0,\"parent\":";
            array(n,[&](U32 i){return tree.rows[i].parent;});std::cout<<",\"ids\":";
            array(n,[&](U32 i){return tree.rows[i].token;});std::cout<<",\"depth\":";
            array(n,[&](U32 i){return tree.rows[i].depth;});std::cout<<",\"ancestry\":";
            array(n,[&](U32 i){return tree.rows[i].ancestors;});std::cout<<",\"selected\":"<<p.selected<<",\"output\":";
            array(p.release.size(),[&](U32 i){return p.release[i];}); std::cout<<"}\n";
        }
    TEST(cases==1536 && rows==16128);
}
void state_line(U32 seed,U32 a,U32 stop,U32 fallback,const Publication& p) {
    const auto& s=p.state;
    std::cout<<"["<<seed<<","<<a<<","<<stop<<","<<fallback<<","<<p.selected
             <<","<<p.restored_from<<","<<s.id.position<<","<<s.id.generation<<","<<s.id.branch
             <<","<<s.sampler_pos;
    auto words=[](const Words& v){for(auto x:v) std::cout<<","<<x;};
    for(const auto& v:s.gdn) words(v);
    for(const auto& v:s.conv) words(v);
    for(const auto& v:s.kv) words(v);
    for(auto cursor:s.kv_cursor) std::cout<<","<<cursor;
    for(const auto& v:s.splat) words(v);
    words(s.history);words(s.auxiliary);words(s.rng);
    for(const auto& v:s.taps) words(v);
    for(const auto& v:s.journals) words(v);
    words(p.release);std::cout<<"]\n";
}
void run_marks(bool report,bool states) {
    unsigned cases=0,marks=0,unguarded=0,stale=0;
    for(U32 seed=0;seed<16;++seed) for(U32 a=0;a<=7;++a)
        for(U32 stop:{1,2,4,7,8,32}) {
            const U32 limit=std::min(a+1,stop);
            auto before=root(seed);
            const auto oracle=serial(before,8);
            bool unverified=false,stale_mark=false;
            for(U32 k=0;k<limit;++k) {
                Engine e(seed,a);
                const auto cfg=admission();Attempt tx(cfg,e);
                ready(tx,cfg);
                Words checkpoints{0};
                if(k) checkpoints.push_back(k);
                if(limit<8) checkpoints.push_back(7);
                tx.check(checkpoints,[stop](const Words& x){return x.size()==stop;});
                finish(tx,e,stop);
                const auto& p=e.receipt.value();
                TEST(p.release.size()==limit && p.restored_from==k && e.replays==int(limit-k-1));
                if(states) state_line(seed,a,stop,k,p);
                unverified=e.batch!=oracle;
                State wrong=root(seed),good=wrong;
                for(auto x:e.draft.primary) wrong=step(wrong,x,0);
                serial(good,limit-1);
                stale_mark=!identical(wrong,good);
                ++marks;
            }
            ++cases;unguarded+=unverified;stale+=stale_mark;
            if(report) std::cout<<"{\"seed\":"<<seed<<",\"match\":"<<a<<",\"stop\":"<<stop
             <<",\"commit\":"<<limit<<",\"pending\":"<<oracle[limit-1]<<",\"marks\":"<<limit
             <<",\"unguarded_bad\":"<<int(unverified)<<",\"stale_detected\":"<<int(stale_mark)
             <<",\"diffs\":0}\n";
        }
    TEST(cases==768 && marks==2496 && unguarded==672 && stale==736);
}

void failures() {
    auto a=admission(4);
    const auto tree=build_tree(a.source,Engine().draft,4,a.limits);
    TEST(tree.rows.size()==14);
    for(U32 i=0;i<14;++i) {
        for(U32 j=0;j<14;++j) {
            auto bad=tree; bad.rows[i].ancestors^=1u<<j;
            rejects([&]{validate_tree(bad,a.source,a.limits);});
        }
        auto bad=tree;++bad.rows[i].absolute_position;
        rejects([&]{validate_tree(bad,a.source,a.limits);});
        bad=tree;bad.rows[i].parent=static_cast<int>(i);
        rejects([&]{validate_tree(bad,a.source,a.limits);});
    }
    {
        auto d=Engine().draft;
        d.runner_up[0].reset();d.runner_up[1]=d.primary[5];d.runner_up[2]=999999;
        auto reduced=build_tree(a.source,d,4,a.limits);
        TEST(reduced.paths==1 && reduced.reserved_width==8 && reduced.rows.size()==8);
        d.primary[4]=999999;
        rejects([&]{build_tree(a.source,d,1,a.limits);});
        ++positives;
    }
    for(auto field:{&Limits::runtime_cap,&Limits::vxdf_cap,&Limits::growth_cap,
                    &Limits::context_free,&Limits::remaining_cells}) {
        auto l=a.limits;l.*field=12;
        rejects([&]{validate_tree(tree,a.source,l);});
        TEST(build_tree(a.source,Engine().draft,3,l).reserved_width==12);
    }
    auto invalid=[](Admission c) {
        Engine e;Attempt tx(c,e);rejects([&]{tx.begin();});
        TEST(!e.drafts && !e.passes && !e.published);
    };
    for(auto flag:{&Admission::opt_in,&Admission::v5_validated,&Admission::warm_committed,
                   &Admission::anchor_pending,&Admission::exact_taps,&Admission::suffix_prefilled,
                   &Admission::isolated,&Admission::split_verified,&Admission::shadow_only}) {
        auto bad=a;bad.*flag=false;invalid(bad);
    }
    auto bad=a;bad.plain_mtp=true;invalid(bad);
    bad=a;bad.paths=5;invalid(bad);bad.paths=0;invalid(bad);
    bad=a;bad.logit_count=0;invalid(bad);
    bad=a;bad.logit_count=248321;invalid(bad);
    bad=a;bad.output_limit=131073;invalid(bad);
    bad=a;bad.protected_count=17;invalid(bad);
    bad=a;bad.private_gen=73;invalid(bad);bad.private_gen=74;invalid(bad);
    bad=a;bad.deadline_ns=100;invalid(bad);
    bad=a;bad.source.pending_anchor_pos=0;invalid(bad);
    bad=admission();bad.greedy=false;bad.shadow_only=false;invalid(bad);
    auto fault=[&](auto f) {
        Engine e;Attempt tx(a,e);tx.begin();
        rejects([&]{f(tx,e);});
        TEST(tx.phase()==Phase::closed && e.drains==1 && !e.published && !e.receipt);
        rejects([&]{(void)tx.take_pending();});
    };
    fault([](Attempt& tx,Engine&){tx.begin();});
    fault([](Attempt& tx,Engine&){tx.publish();});
    fault([](Attempt& tx,Engine&){tx.check({0});});
    fault([&](Attempt& tx,Engine&){tx.draft_ready(a.source,9002);});
    fault([&](Attempt& tx,Engine&){tx.draft_ready(a.source,9001);tx.draft_ready(a.source,9001);});
    fault([&](Attempt& tx,Engine&){auto t=a.source;++t.adapter_rev;tx.draft_ready(t,9001);});
    fault([&](Attempt& tx,Engine&){tx.target_ready(event(a,2));});
    fault([&](Attempt& tx,Engine&){tx.target_ready(event(a,1));tx.target_ready(event(a,1));});
    fault([&](Attempt& tx,Engine& e){e.valid=false;tx.target_ready(event(a,0));});
    fault([&](Attempt& tx,Engine& e){e.now=99;tx.draft_ready(a.source,9001);});
    for(U32 i=0;i<10;++i) for(U32 j=0;j<11;++j) {
        auto ev=event(a,i);
        switch(j) {
        case 0:++ev.owner;break;
        case 1:++ev.request;break;
        case 2:++ev.generation;break;
        case 3:++ev.layer;break;
        case 4:++ev.slot;break;
        case 5:++ev.slot_epoch;break;
        case 6:ev.ready=false;break;
        case 7:ev.exact=false;break;
        case 8:ev.all_readers_joined=false;break;
        case 9:ev.loaded_ids.pop_back();break;
        default:std::reverse(ev.loaded_ids.begin(),ev.loaded_ids.end());
        }
        fault([&](Attempt& tx,Engine&){
            for(U32 p=0;p<i;++p) tx.target_ready(event(a,p));
            tx.target_ready(ev);
        });
    }
    {
        auto z=a;z.logit_count=511;
        Engine e;Attempt tx(z,e);ready(tx,z);
        rejects([&]{tx.check({0});});
        TEST(e.drains==1 && !e.published);
    }
    auto denied=[&](auto f) {
        Engine e;Attempt tx(a,e);ready(tx,a);
        rejects([&]{f(tx,e);});
        TEST(tx.phase()==Phase::closed && e.drains==1 && !e.published && !e.receipt);
        rejects([&]{(void)tx.take_pending();});
    };
    for(auto marks:{Words{},Words{0,0},Words{999},Words{8,9,10}}) {
        denied([&](Attempt& tx,Engine&){tx.check(marks);});
    }
    auto drift=[&](std::function<void(State&)> edit) {
        denied([&](Attempt& tx,Engine& e){e.restore_fault=edit;tx.check({0});});
        denied([&](Attempt& tx,Engine& e){e.replay_fault=edit;tx.check({0});});
    };
    for(U32 i=0;i<30;++i) {
        drift([i](State& s){++s.gdn[i][0];});
        drift([i](State& s){s.conv[i].clear();});
    }
    for(U32 i=0;i<10;++i) {
        drift([i](State& s){++s.kv_cursor[i];});
        drift([i](State& s){s.kv[i].clear();});
        drift([i](State& s){++s.splat[i][1];});
    }
    for(U32 i=0;i<6;++i) drift([i](State& s){++s.journals[i][1];});
    for(U32 i=0;i<5;++i) drift([i](State& s){++s.taps[i][0];});
    drift([](State& s){++s.id.position;});
    drift([](State& s){++s.id.branch;});
    drift([](State& s){++s.id.owner;});
    drift([](State& s){++s.id.request;});
    drift([](State& s){++s.id.generation;});
    drift([](State& s){++s.sampler_pos;});
    drift([](State& s){s.history.clear();});
    drift([](State& s){++s.rng[1];});
    drift([](State& s){++s.auxiliary[0];});
    for(auto field:{&Masks::gdn,&Masks::kv,&Masks::aux,&Masks::journals})
        drift([field](State& s){s.masks.*field^=1;});

    auto corrupt=[&](std::function<void(std::vector<Decision>&)> f) {
        denied([&](Attempt& tx,Engine& e){e.corrupt=f;tx.check({0});});
    };
    corrupt([](auto& v){v.pop_back();});
    corrupt([](auto& v){v[0].logits[509]=-0.f;});
    corrupt([](auto& v){v[0].logits[1]=std::numeric_limits<float>::infinity();});
    corrupt([](auto& v){v[8].mark=v[7].mark;});
    corrupt([](auto& v){++v[13].token;});
    corrupt([](auto& v){++v[4].rng_after[1];});
    corrupt([](auto& v){++v[6].ordered_pages[9][0];});
    corrupt([](auto& v){v[0].mark.journals[5].clear();});
    denied([](Attempt& tx,Engine&){tx.check({0},[&](const Words&){tx.cancel();return true;});});
    denied([](Attempt& tx,Engine&){tx.check({0},[&](const Words&){tx.publish();return true;});});
    denied([](Attempt& tx,Engine& e){tx.check({0});e.valid=false;tx.publish();});
    denied([](Attempt& tx,Engine& e){tx.check({0});e.fail_drain=true;tx.publish();});
    denied([](Attempt& tx,Engine& e){tx.check({0});e.fail_commit=true;tx.publish();});
    denied([](Attempt& tx,Engine& e){tx.check({0});e.overrun=true;tx.publish();});
    denied([](Attempt& tx,Engine& e){e.now=899501;tx.check({0});});
    denied([](Attempt& tx,Engine&){tx.check({0});tx.check({0});});
    denied([](Attempt& tx,Engine&){tx.check({0});tx.cancel();tx.publish();});
    {
        Engine e;auto z=admission();z.output_limit=0;
        Attempt tx(z,e);tx.begin();
        TEST(!e.drafts && !e.published && tx.phase()==Phase::closed);
        rejects([&]{(void)tx.take_pending();});++positives;
    }
    for(U32 i=0;i<=7;++i) {
        Engine e;
        auto z=admission();z.shadow_only=false;
        auto st=root(0);const auto truth=serial(st,8);
        z.eos=truth[i];
        Attempt tx(z,e);ready(tx,z);
        rejects([&]{(void)tx.take_pending();});
        tx.check({0});finish(tx,e,i+1);
        const auto& p=e.receipt.value();
        TEST(p.eos && p.stopped && p.release.size()==i+1 && p.release.back()==z.eos);
        rejects([&]{tx.publish();});rejects([&]{(void)tx.take_pending();});
    }
    for(U32 i=1;i<=8;++i) {
        Engine e(9);auto z=admission(2);z.greedy=false;z.output_limit=i;
        Attempt tx(z,e);ready(tx,z);tx.check({0});finish(tx,e,i);
        TEST(e.receipt->stopped && !e.receipt->eos && e.receipt->release.size()==i);
    }
    TEST(overhead_bound(2,4,1,1,2,5)==13 && overhead_bound(0,0,11,2,1,0)==3);
    rejects([]{(void)overhead_bound(maximum,4,1,0,0,0);});
    TEST(negatives>=150);
}
} // namespace
int main(int argc,char** argv) try {
    const bool report=argc==2 && std::string(argv[1])=="--bridge";
    const bool states=argc==2 && std::string(argv[1])=="--states";
    TEST(report || states || argc==1);
    run_marks(report,states);
    if(states) return 0;
    run_branches(report);
    if(!report) {
        failures();
        std::cout<<"Progressive PASS positives="<<positives<<" negatives="<<negatives
                 <<" checkpoints=2496 trees=1536 rows=16128 residual_diffs=0\n";
    }
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}

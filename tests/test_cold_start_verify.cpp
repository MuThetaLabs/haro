#include "haro/draft/cold_start_verify.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
using namespace haro::draft;

namespace {
int positives=0,negatives=0;
#define ok(b) do {if(!(b)) throw std::logic_error("check at line "+std::to_string(__LINE__));} while(false)
template<class F> void reject(F fn) {
    try {fn();} catch(const std::runtime_error&) {++negatives; return;}
    throw std::logic_error("invalid transaction accepted");
}
Request request(Token n) {return {7,17,1048576,n,97,96,n+1,131072};}
struct Fixture {
    Request r;
    bool valid=true;
    int drains=0,batches=0,restores=0,processed=0;
    Token eos_at=99;
    Tokens x;
    Commit snapshot{};
    ColdStartVerify run;
    explicit Fixture(Token n,Token match,Token budget=131072,Token eos=99)
     :r(request(n)),eos_at(eos),
      run([&]{r.budget=budget;return r;}(),[&](const Request& q){return valid && q.epoch==r.epoch;},
          [&]{++drains;}) {
        for(Token i=0;i<n;++i) x.push_back(i<match?truth(i):88);
    }
    Token truth(Token i) const {return i==eos_at?r.eos:(5*i+9)%71;}
    Row make(Token i,const Tokens& inputs) const {
        // State words depend on all preceding inputs, never future draft rows.
        Token state=42;
        for(Token j=0;j<i;++j) state=state*17+inputs.at(j);
        Row y{r.owner,r.epoch,r.target_pos+i,std::vector<float>(r.vocab,0.f),{state,i,0x80000000u,42}};
        y.logits[truth(i)]=1.25f;
        return y;
    }
    Row reference(Token i) const {
        Tokens seq;
        for(Token j=0;j<i;++j) seq.push_back(truth(j));
        return make(i,seq);
    }
    std::vector<Row> batch(const Tokens& ids) {
        ok(ids==x && batches==0); ++batches;
        std::vector<Row> rows;
        for(Token i=1;i<=r.n_spec;++i) rows.push_back(make(i,ids));
        return rows;
    }
    void join(bool prefill_first=true) {
        if(prefill_first) run.prefill_complete(reference(0));
        run.scout_complete(r.owner,r.epoch,x);
        if(!prefill_first) run.prefill_complete(reference(0));
    }
    void verify(bool bypass=false,Token stop=100) {
        run.verify_once([&](const Tokens& ids){return batch(ids);},
            [&](Token i){
                ok(i<=eos_at && i<stop && i<r.budget);
                return reference(i);
            },[&](const Tokens& seq){return seq.size()==stop;},bypass);
    }
    Tokens commit() {
        return run.commit([&](const Commit& c){++restores;snapshot=c;return true;});
    }
};
void scenario(Token n,Token a,Token budget=131072,Token eos=99,Token stop=100,bool bypass=false,bool report=false) {
    Fixture f(n,a,budget,eos);f.join(a%2==0);
    f.verify(bypass,stop);
    ok(!f.restores && !f.processed);
    const auto out=f.commit();
    const Token used=std::min({a+1,budget,eos+1,stop});
    Tokens expected;
    for(Token i=0;i<used;++i) expected.push_back(f.truth(i));
    const auto& snap=f.snapshot;
    ok(out==expected && snap.release==expected && snap.accepted==a);
    ok(snap.bypass==(bypass && a==0) && f.batches==(snap.bypass?0:1));
    ok(snap.stream_pos==f.r.target_pos+used && snap.committed_inputs==used-1);
    ok(snap.state==f.reference(used-1).state && snap.pending==out.back());
    ok(snap.eos==(eos+1==used) && snap.stopped==(used==budget || used==stop || snap.eos));
    ok(std::count(out.begin(),out.end(),f.r.eos)==(snap.eos?1:0));
    f.run.process_pending([&](Token id,Position pos){
        ok(id==expected.back() && pos==f.r.target_pos+used-1); ++f.processed;
    });
    ok(f.processed==1 && f.restores==1 && f.drains==1);
    if(report) {
        std::cout<<"{\"N\":"<<n<<",\"A\":"<<a<<",\"target_pos\":"<<f.r.target_pos
          <<",\"stream_pos\":"<<snap.stream_pos<<",\"committed_state\":"<<snap.committed_inputs
          <<",\"correction\":"<<snap.pending<<",\"proposal\":[";
        for(Token i=0;i<n;++i) std::cout<<(i?",":"")<<f.x[i];
        std::cout<<"],\"batch\":[";
        for(Token i=0;i<=n;++i) std::cout<<(i?",":"")<<f.truth(i);
        std::cout<<"],\"release\":[";
        for(Token i=0;i<used;++i) std::cout<<(i?",":"")<<out[i];
        std::cout<<"]}\n";
    }
    ++positives;
}
void failures(Token n) {
    const auto check_request=[](Request r){
        reject([&]{ColdStartVerify v(r,[](auto&){return true;},[]{});});
    };
    for(Token width:{0,1,15,17,31,33,64,128,256}) {
        auto q=request(n);q.n_spec=width;check_request(q);
    }
    auto q=request(n);q.free_rows=n;check_request(q);
    q=request(n);q.budget=0;check_request(q);
    q=request(n);q.budget=131073;check_request(q);
    q=request(n);q.vocab=248321;check_request(q);
    q=request(n);q.eos=q.vocab;check_request(q);
    q=request(n);q.epoch=0;check_request(q);
    q=request(n);q.owner=0;check_request(q);
    q=request(n);q.target_pos=(Position{1}<<63)-n-1;check_request(q);
    q.target_pos=std::numeric_limits<Position>::max();check_request(q);
    const auto fail=[&](auto fn) {
        Fixture f(n,n);
        reject([&]{fn(f);});
        reject([&]{f.commit();});
        ok(!f.restores && !f.processed && f.drains==1);
    };
    fail([](Fixture& f){f.commit();});
    fail([](Fixture& f){f.join();f.commit();});
    fail([](Fixture& f){f.verify();});
    fail([](Fixture& f){f.run.prefill_complete(f.reference(0));f.verify();});
    fail([](Fixture& f){f.run.scout_complete(7,17,f.x);f.verify();});
    fail([](Fixture& f){f.join();f.run.prefill_complete(f.reference(0));});
    fail([](Fixture& f){f.join();f.run.scout_complete(7,17,f.x);});
    fail([](Fixture& f){f.x.pop_back();f.join();});
    fail([](Fixture& f){f.x.back()=97;f.join();});
    fail([](Fixture& f){f.run.scout_complete(4,17,f.x);});
    fail([](Fixture& f){f.run.scout_complete(7,18,f.x);});
    fail([](Fixture& f){f.run.prefill_complete(f.reference(1));});
    fail([](Fixture& f){f.join();f.verify();f.verify();});
    fail([](Fixture& f){f.join();f.valid=false;f.verify();});
    fail([](Fixture& f){f.join();f.verify();f.valid=false;f.commit();});
    fail([](Fixture& f){f.join();f.verify();f.run.cancel();f.commit();});
    fail([](Fixture& f){f.join();f.verify();f.run.commit([](auto&){return false;});});
    fail([](Fixture& f){f.join();f.verify();f.run.process_pending([&](auto,auto){++f.processed;});});
    fail([](Fixture& f){f.join();f.run.verify_once([&](const auto& p){f.commit();return f.batch(p);},
                                                    [&](Token j){return f.reference(j);});});
    fail([](Fixture& f){f.join();f.run.verify_once([&](const auto& p){f.run.cancel();return f.batch(p);},
                                                    [&](Token j){return f.reference(j);});});
    for(int fault=0;fault<13;++fault) fail([fault](Fixture& f) {
        f.join();
        f.run.verify_once([&](const Tokens& p){
            auto rows=f.batch(p); auto& y=rows[2];
            switch(fault) {
            case 0: ++y.epoch;break;
            case 1: ++y.owner;break;
            case 2: ++y.pos;break;
            case 3: y.logits.pop_back();break;
            case 4: y.logits[0]=std::numeric_limits<float>::infinity();break;
            case 5: y.logits[0]=std::numeric_limits<float>::quiet_NaN();break;
            case 6: y.logits[0]=-0.f;break;
            case 7: y.logits[0]=0.0001f;break;
            case 8: y.state[1]^=1;break;
            case 9: y.state.clear();break;
            case 10: rows.pop_back();break;
            case 11: y.logits[88]=99.f;break;
            case 12: y.state.pop_back();break;
            }
            return rows;
        },[&](Token j){return f.reference(j);});
    });
    Fixture f(n,0); f.join();f.verify();f.commit();
    f.run.process_pending([&](auto,auto){++f.processed;});
    reject([&]{f.run.process_pending([&](auto,auto){++f.processed;});});
    reject([&]{f.commit();});ok(f.restores==1 && f.processed==1 && f.drains==1);
}
}
int main(int argc,char** argv) try {
    const bool report=argc==2 && std::string(argv[1])=="--bridge";
    for(Token n:{16,32}) {
        for(Token a=0;a<=n;++a) {
            scenario(n,a,131072,99,100,false,report);
            if(report) continue;
            scenario(n,a,1); scenario(n,a,8); scenario(n,a,131072,a);
            scenario(n,a,131072,0); scenario(n,a,131072,99,3);
            scenario(n,a,131072,99,100,true);
            for(Token e=0;e<=n;++e) scenario(n,a,131072,e,100);
        }
        if(!report) failures(n);
    }
    if(!report) {
        const auto large=scout_positions(4194304,4194304-30);
        ok(large.size()==2304 && large.front()==4095 && large[256]==4194304-2048);
        ok(large.back()==4194303 && std::adjacent_find(large.begin(),large.end(),
           [](auto a,auto b){return a>=b;})==large.end()); ++positives;
        const auto long_query=scout_positions(7000,4100);
        ok(long_query.size()==2902 && long_query[0]==4095 && long_query[1]==4099 && long_query[2]==4100);
        ok(scout_positions(1,0)==std::vector<Position>{0}); ++positives;
        reject([]{scout_positions(0,0);});reject([]{scout_positions(10,11);});
        std::cout<<"COLD_VERIFY_OK positive="<<positives<<" negative="<<negatives
          <<" horizons=2 match_lengths=50 max_word_diff=0\n";
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 2;}

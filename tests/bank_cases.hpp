bool trace_owner=false;
namespace sw=haro::core::swap;
constexpr U64 M=1ull<<20;
const sw::Drain clean{0,0,0,0,0,0,0,0,true};
Envelope envelope() {
    return {86,24576*M,22528*M,4096*M,16000*M,1024*M,256*M,
            2048*M,64*M,128*M,1024*M,32768*M,8192*M,16384*M,
            250000,70000,83000,0,0,0,true,true,true,true,true};
}
struct Journal:sw::Hooks {
    U64 commits=0,restores=0,graphs=0,unloads=0,seen=0;
    bool ok=true;
    bool publish(const sw::Lease&,const sw::Overlay& out) noexcept override {
        if(!ok) return false;
        ++commits;seen+=out.visible_ids.size();return true;
    }
    bool restore(const sw::Lease&) noexcept override {++restores;return ok;}
    bool destroy_graphs(U64,U64) noexcept override {++graphs;return ok;}
    bool unload(U64) noexcept override {++unloads;return ok;}
};
sw::Table table(U64 module,unsigned configurations=1) {
    sw::Table t{};
    t.module=module;t.graph_set=module+4000;
    t.identity={11,12,86,14,15,16,17,18,19,20,21,22,23,24,25,26};
    for(unsigned i=0;i<configurations;++i) t.enabled.push_back({i+1,4,3,2,1});
    for(unsigned i=0;i<6;++i) {t.entry[i]=module*8+i;t.reachable[i]={i+5,i+12};}
    return t;
}
sw::Doctor doctor(const sw::Table& t,U64 e=1) {
    sw::Doctor d{};
    d.binding={e,1,t.module,4001,t.graph_set,11,12,86};
    d.envelope=envelope();
    for(unsigned i=0;i<6;++i) for(auto n:t.reachable[i])
        d.records.push_back({sw::Group(i),t.entry[i],n,64,0,0,0,0,0,2048,4096,true,true,true});
    return d;
}
sw::Pair frame(U64 pos) {
    sw::Frame a{1,{0,12,-3,0},{5,6,7},{8,3},{2},{40}};
    return {pos,a,a,true};
}
sw::Evidence witness(U64 range=0) {
    sw::Evidence e{12,13,14,26,250000,true,true,true,true,true,true,{},{},{}};
    e.a_ns.fill(100);e.b_ns.fill(99);
    for(U64 i=1;i<=512;++i) e.positions.push_back(frame(512*range+i));
    return e;
}
sw::Health health() {return {true,true,true,envelope(),99,{frame(51)}};}
const sw::Overlay overlay{{5,6,7},{1},{40}};
void ready(sw::Owner& o) {
    const auto b=table(2); const auto d=doctor(b,o.epoch());
    o.stage(b,d);
    o.witness(o.begin_shadow(1),witness());
    o.promote(d.binding,d.envelope,clean);
}
void bad_resources() {
    auto e=envelope();
    OK(admits(e));
    for(auto p:{&Envelope::power_mw,&Envelope::physical,&Envelope::usable_local,&Envelope::max_mc,
                &Envelope::other,&Envelope::vision,&Envelope::candidate,&Envelope::device,&Envelope::host,
                &Envelope::ram_available,&Envelope::disk_free,&Envelope::read_stage,&Envelope::reserve}) {
        auto x=e;x.*p=0;
        OK(!admits(x));++negatives;
    }
    for(auto p:{&Envelope::swap,&Envelope::spill,&Envelope::downcast,&Envelope::other,&Envelope::cache}) {
        auto x=e;x.*p=~U64(0);
        OK(!admits(x));++negatives;
    }
    for(auto p:{&Envelope::bf16,&Envelope::local_only,&Envelope::reserved,&Envelope::pinned,&Envelope::verified}) {
        auto x=e;x.*p=false;
        OK(!admits(x));++negatives;
    }
    const auto b=table(2);
    for(unsigned i=0;i<12;++i) for(unsigned j=0;j<14;++j) {
        Journal h;sw::Owner o(table(1),h);
        auto d=doctor(b);auto& s=d.records.at(i);
        switch(j) {
            case 0:s.registers=65;break;
            case 1:s.registers=0;break;
            case 2:s.spills=4;break;
            case 3:s.ldl=1;break;
            case 4:s.stl=1;break;
            case 5:s.local=8;break;
            case 6:s.stack=1;break;
            case 7:s.shared=4097;break;
            case 8:s.final_link=false;break;
            case 9:s.barriers_ok=false;break;
            case 10:s.races_clear=false;break;
            case 11:s.specialization=444;break;
            case 12:s.entry++;break;
            default:d.records.erase(d.records.begin()+i);break;
        }
        REJECT(o.stage(b,d));
        OK(!o.in_b() && o.epoch()==1 && !h.commits);
    }
    for(auto p:{&sw::Identity::device,&sw::Identity::arch,&sw::Identity::context,&sw::Identity::abi,
                &sw::Identity::schema,&sw::Identity::model,&sw::Identity::router,&sw::Identity::layout,
                &sw::Identity::arithmetic,&sw::Identity::precision,&sw::Identity::flags,&sw::Identity::dimensions,
                &sw::Identity::codecs,&sw::Identity::geometry,&sw::Identity::selector,&sw::Identity::clocks}) {
        Journal h;sw::Owner o(table(1),h);
        auto t=b;++(t.identity.*p);REJECT(o.stage(t,doctor(t)));
    }
}
void bad_witnesses() {
    const auto b=table(2);const auto d=doctor(b);
    for(unsigned j=0;j<24;++j) {
        Journal h;sw::Owner o(table(1),h);o.stage(b,d);
        auto s=o.begin_shadow(1);auto e=witness();
        auto& p=e.positions.front();
        switch(j) {
            case 0:e.positions.pop_back();break;
            case 1:e.positions[1].position=p.position;break;
            case 2:p.b.logits[0]=-0.0f;break;
            case 3:p.a.logits[2]=p.b.logits[2]=std::numeric_limits<float>::quiet_NaN();break;
            case 4:p.b.logits[1]+=0.125f;break;
            case 5:p.b.state[0]++;break;
            case 6:p.b.order[0]++;break;
            case 7:p.b.token=3;break;
            case 8:p.b.routes[0]++;break;
            case 9:p.finite_inputs=false;break;
            case 10:p.a.logits.clear();p.b.logits.clear();break;
            case 11:e.fresh=false;break;
            case 12:e.drained=false;break;
            case 13:e.isolated=false;break;
            case 14:e.clone_b=e.clone_a;break;
            case 15:e.power_mw++;break;
            case 16:e.b_ns[0]=0;break;
            case 17:std::fill_n(e.b_ns.begin(),7,101);break;
            case 18:e.warmed=false;break;
            case 19:e.consecutive=false;break;
            case 20:e.independent_timings=false;break;
            case 21:s.binding.graph_b++;break;
            case 22:s.binding.epoch++;break;
            default:p.b.tool_effects[0]++;break;
        }
        REJECT(o.witness(s,e));
        REJECT(o.promote(d.binding,d.envelope,clean));OK(!o.in_b());
    }
}
void boundaries() {
    Journal h;sw::Owner o(table(1,2),h);
    auto b=table(2,2);const auto d=doctor(b);
    const auto cap=o.begin_capture();
    REJECT(o.stage(b,d));REJECT(o.open(1,1));REJECT(o.end_capture(cap+1,true));
    REJECT(o.end_capture(cap,false));o.end_capture(cap,true);
    o.stage(b,d);REJECT(o.promote(d.binding,d.envelope,clean));
    sw::Timings a{};a.fill(90);std::fill_n(a.begin(),6,150);OK(sw::p95(a)==90);
    a[6]=150;OK(sw::p95(a)==150);
    for(U64 i:{1,2}) {
        auto s=o.begin_shadow(i);
        OK(o.shadow_table(s,false).module==1 && o.shadow_table(s,true).module==2);
        REJECT(o.open(4,1));REJECT(o.promote(d.binding,d.envelope,clean));
        OK(!o.destroy(2,o.epoch(),clean));
        o.witness(s,witness(i));REJECT(o.shadow_table(s,true));
        auto traces=o.timings(i);OK(traces.first[0]==100 && traces.second[127]==99);
        if(i==1) REJECT(o.promote(d.binding,d.envelope,clean));
    }
    for(auto p:{&sw::Drain::readers,&sw::Drain::events,&sw::Drain::transfers,&sw::Drain::graphs,
                &sw::Drain::callbacks,&sw::Drain::captures,&sw::Drain::shadows,&sw::Drain::commits}) {
        auto q=clean;q.*p=1;REJECT(o.promote(d.binding,d.envelope,q));
    }
    auto stale=d.binding;stale.epoch++;REJECT(o.promote(stale,d.envelope,clean));
    auto l=o.open(23,1);auto hold=o.retain(l,sw::Kind::dma);
    REJECT(o.promote(d.binding,d.envelope,clean));
    OK(o.end(l,true,health(),overlay)==sw::Outcome::commit);
    REJECT(o.promote(d.binding,d.envelope,clean));
    o.join(hold,true);o.promote(d.binding,d.envelope,clean);
    REJECT(o.begin_capture());REJECT(o.stage(b,d));
    for(U64 i=0;i<7;++i) {
        auto x=o.open(50+i,2);auto t=health();t.latency_ns=101;
        OK(o.end(x,true,t,overlay)==(i<6?sw::Outcome::commit:sw::Outcome::retry_a));
    }
    OK(o.epoch()==3 && !o.in_b() && h.commits==7 && h.restores==1);
    REJECT(o.open(57,2));REJECT(o.open(56,1));
    auto retry=o.open(56,2);
    OK(o.end(retry,true,health(),overlay)==sw::Outcome::commit && h.seen==8);
    OK(o.destroy(2,3,clean) && o.unload(2,3,clean));
    REJECT(o.stage(b,doctor(b,3)));
    sw::Owner old(table(1),h,last_id-1);
    REJECT(ready(old));OK(!old.in_b());
    sw::Owner exhausted(table(1),h,1,last_id);
    REJECT(exhausted.open(1,1));
    sw::Owner reserved(table(1),h,1,last_id-2);
    REJECT(ready(reserved));
    sw::Owner final_pair(table(1),h,1,last_id-3);
    ready(final_pair);
    auto last_b=final_pair.open(300,1);
    REJECT(final_pair.retain(last_b,sw::Kind::graph));
    auto early=health();early.positions[0].b.state[0]++;
    OK(final_pair.end(last_b,false,early,overlay)==sw::Outcome::pending);
    REJECT(final_pair.dispatch(last_b));
    OK(final_pair.end(last_b,true,health(),overlay)==sw::Outcome::retry_a);
    auto last_a=final_pair.open(300,1);
    OK(last_a.ticket==last_id && final_pair.end(last_a,true,health(),overlay)==sw::Outcome::commit);
    REJECT(final_pair.open(301,1));
    sw::Owner aonly(table(1),h);
    auto fail=aonly.open(1,1);auto bad=health();bad.observed=false;
    OK(aonly.end(fail,true,bad,overlay)==sw::Outcome::halted);
    REJECT(aonly.open(2,1));
}
void fail_stop() {
    for(unsigned i=0;i<13;i++) {
        Journal h;sw::Owner o(table(1),h);ready(o);
        const auto w=o.open(7,1);auto y=health();auto out=overlay;
        switch(i) {
            case 0:y.timely=false;break;
            case 1:y.observed=false;break;
            case 2:y.positions[0].b.token=0;break;
            case 3:y.positions[0].a.logits[0]=std::numeric_limits<float>::infinity();break;
            case 4:y.envelope.temperature_mc=99000;break;
            case 5:y.envelope.vision=0;break;
            case 6:out.visible_ids[0]++;break;
            case 7:out.state.clear();break;
            case 8:out.tool_effects.clear();break;
            case 9:y.context_ok=false;break;
            case 10:o.poison();break;
            case 11:h.ok=false;OK(o.alert(2,2,sw::Fault::watchdog));break;
            case 12:h.ok=false;break;
        }
        if(i<9) {
            OK(o.end(w,true,y,out)==sw::Outcome::retry_a && !o.in_b() && h.restores==1);
        } else {
            OK(o.end(w,true,y,out)==sw::Outcome::halted && o.halted() && !o.destroy(2,2,clean));
            REJECT(o.open(7,1));
        }
        OK(!h.commits);
    }
}
void cycles() {
    Journal h;sw::Owner o(table(1),h);
    auto e=witness();U64 blocked=0;
    for(U64 i=0;i<1024;++i) {
        auto b=table(i+2);
        const U64 aepoch=o.epoch(),module=b.module;
        auto d=doctor(b,aepoch);
        o.stage(b,d);
        for(U64 j=0;j<512;++j) e.positions[j].position=i*512+j+1;
        o.witness(o.begin_shadow(1),e);
        o.promote(d.binding,d.envelope,clean);
        b.entry.fill(0); // test that dispatch has no mutable alias
        OK(o.epoch()==aepoch+1 && o.in_b());
        auto l=o.open(2*i+1,1);
        auto& active=o.dispatch(l);
        for(unsigned g=0;g<6;++g) OK(active.entry[g]==module*8+g);
        std::vector<sw::Hold> held;
        for(auto k:{sw::Kind::reader,sw::Kind::event,sw::Kind::dma,sw::Kind::graph,sw::Kind::callback})
            held.push_back(o.retain(l,k));
        const auto before=blocked,before_restore=h.restores;
        OK(!o.unload(module,o.epoch(),clean));
        OK(o.end(l,true,health(),overlay)==sw::Outcome::commit);
        if(i%4==0) {
            OK(o.alert(o.epoch(),module,sw::Fault::thermal));
        } else {
            auto w=o.open(2*i+2,1);
            OK(o.end(l,true,health(),overlay)==sw::Outcome::stale);
            OK(o.alert(o.epoch(),module,sw::Fault(i%4)));
            REJECT(o.dispatch(w));REJECT(o.open(4000,1));
            OK(o.end(w,false,health(),overlay)==sw::Outcome::pending && o.in_b());
            OK(o.end(w,true,health(),overlay)==sw::Outcome::retry_a);
            auto x=o.open(w.request,w.config);
            OK(o.dispatch(x).module==1 && o.end(x,true,health(),overlay)==sw::Outcome::commit);
        }
        OK(!o.in_b() && o.epoch()==aepoch+2 && !o.alert(aepoch+1,module,sw::Fault::watchdog));
        for(auto p:held) {
            OK(!o.unload(module,o.epoch(),clean));
            OK(!o.destroy(module,o.epoch(),clean));
            auto stale=p;stale.lease.epoch++;
            REJECT(o.join(stale,true));REJECT(o.join(p,false));
            o.join(p,true);REJECT(o.join(p,true));
        }
        OK(!o.destroy(1,o.epoch(),clean) && !o.destroy(module,aepoch,clean));
        OK(o.destroy(module,o.epoch(),clean));
        for(auto member:{&sw::Drain::readers,&sw::Drain::events,&sw::Drain::transfers,
                         &sw::Drain::graphs,&sw::Drain::captures}) {
            auto dirty=clean;dirty.*member=1;
            OK(!o.unload(module,o.epoch(),dirty));++blocked;
        }
        auto dirty=clean;dirty.joined=false;
        OK(!o.unload(module,o.epoch(),dirty));++blocked;
        OK(!o.unload(1,o.epoch(),clean));
        if(trace_owner) std::cout<<"owner "<<module<<" "<<i%4<<" "<<l.epoch<<" "<<o.epoch()
                               <<" "<<blocked-before<<" "<<h.restores-before_restore<<"\n";
        OK(o.unload(module,o.epoch(),clean) && !o.unload(module,o.epoch(),clean));
    }
    OK(blocked==6144 && h.commits==1792 && h.restores==768 && h.graphs==1024 &&
       h.unloads==1024 && o.epoch()==2049 && !o.halted());
    std::cout<<"bank cycles="<<h.unloads<<" premature_unloads_blocked="<<blocked<<" idle="
             <<h.unloads-h.restores<<" busy="<<h.restores<<" final_epoch="<<o.epoch()<<"\n";
}
void bank_tests() {bad_resources();bad_witnesses();boundaries();fail_stop();cycles();}

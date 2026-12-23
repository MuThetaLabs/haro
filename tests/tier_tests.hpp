
namespace placement {
using namespace kv;
struct alignas(16) Unit {unsigned char data[16];};
using Disk=std::vector<Unit>;
Store backing(Place loc,U32 codec,U64 per,U32 seed=0) {
    CHECK(per%16==0);
    auto v=std::make_shared<Disk>(per*10/16);
    Store s{loc,codec,per,{},v,loc==Place::host};
    for(U32 j=0;j<10;++j) {
        auto* p=reinterpret_cast<unsigned char*>(v->data()+per*j/16);
        s.address[j]=reinterpret_cast<std::uintptr_t>(p);
        for(U64 off=0;off<per;++off) p[off]=static_cast<unsigned char>(off*13+j+seed);
    }
    return s;
}
Image fixture(U32 slot,U32 codec) {
    auto s=std::make_shared<State>();
    s->cursor=128;s->pending=51;s->tokens.resize(128);
    std::iota(s->tokens.begin(),s->tokens.end(),0u);
    s->history={3,7};s->sampler={377,slot};s->ple={1,2};s->taps={1,2,3,4,5};s->other={17};
    for(U32 j=0;j<30;++j) {s->gdn[j]={j,slot};s->convolution[j]={35+j,slot};}
    for(U32 j=0;j<10;++j)
        s->splat[j]={{2,0,128,2},{j,1},{j,2},{j,3},{j,4},{j,5},{j,6},{j,7},{j,8},{j,9},{64},128};
    for(U32 j=0;j<6;++j) s->journals[j]={j,slot};
    return {101+slot,7,128,backing(Place::device,codec,store_bytes(128,codec)/10,21+slot),s};
}
Sample sample(U64 serial,U64 used) {return {serial,used,24*GiB,true,true};}
Fence fence(U64 epoch,U64 nonce=0) {return {epoch,nonce,true,true,true,true,true};}
struct Copies final:MoveIO {
    int corrupt=-1,copies=0,aborted=0,fail=0;
    bool fail_abort=false,done=false,exposed=false;
    Quiescent drain(U64 id,U64 gen) override {
        return {id,gen+(fail==1),fail!=2,fail!=3,fail!=4,fail!=5,fail!=6,fail!=7,fail!=8,
                fail!=9,fail!=10,U32(fail==11)};
    }
    Store allocate_device(U32,U32 codec,U64 size) override {return backing(Place::device,codec,size);}
    bool copy(const Store& src,const Store& dst,U32 layer) override {
        CHECK(src.place!=dst.place && src.layer_bytes==dst.layer_bytes && int(layer)==copies);
        auto* d=reinterpret_cast<unsigned char*>(dst.address[layer]);
        std::memcpy(d,reinterpret_cast<const void*>(src.address[layer]),src.layer_bytes);
        if(int(layer)==corrupt) d[src.layer_bytes-1]^=1;
        ++copies;return fail!=12;
    }
    bool fence() override {done=true;return fail!=13;}
    bool read(const Store& src,U32 layer,U64 offset,void* dst,U32 bytes) override {
        CHECK(done && copies==10 && offset+bytes<=src.layer_bytes && bytes<=8192);
        std::memcpy(dst,reinterpret_cast<const void*>(src.address[layer]+offset),bytes);
        return fail!=14;
    }
    bool visible(const Image& next) override {
        CHECK(done && next.generation>=8);exposed=true;return fail!=15;
    }
    bool current(U64,U64) const noexcept override {return !(fail==16 && exposed);}
    bool abort_and_drain() noexcept override {++aborted;return !fail_abort;}
};
const auto both=parse_options({"--vision-vram","dynamic","--kv-tier","auto"});
const Profile board=profile(86,true);
const U64 cap=board.ceiling(board.physical);
void init(Controller& c,U32 slots,U32 codec) {
    const auto size=store_bytes(128,codec);
    for(U32 i=0;i<slots;++i) c.attach(i,fixture(i,codec),backing(Place::host,codec,size/10));
    CHECK(c.pinned_bytes()==size*slots);
}
void twin(const Image& actual,U32 slot,U32 codec,const State* original) {
    auto ref=fixture(slot,codec);
    CHECK(actual.state.get()==original && actual.session==101+slot && actual.cells==128);
    CHECK(actual.state->tokens==ref.state->tokens && actual.state->pending==ref.state->pending);
    CHECK(actual.state->gdn==ref.state->gdn && actual.state->convolution==ref.state->convolution);
    CHECK(actual.state->journals==ref.state->journals && actual.state->sampler==ref.state->sampler);
    CHECK(actual.state->taps==ref.state->taps && actual.state->ple==ref.state->ple);
    for(U32 j=0;j<10;++j) {
        CHECK(!std::memcmp(reinterpret_cast<const void*>(actual.pages.address[j]),
              reinterpret_cast<const void*>(ref.pages.address[j]),actual.pages.layer_bytes));
        auto& a=actual.state->splat[j];auto& b=ref.state->splat[j];
        CHECK(a.cursor==b.cursor && a.counts==b.counts && a.sink==b.sink && a.ring==b.ring &&
              a.hot_tail==b.hot_tail && a.partial_sums==b.partial_sums && a.spill==b.spill &&
              a.surprise==b.surprise && a.tree==b.tree && a.boundary==b.boundary &&
              a.scales==b.scales && a.offsets==b.offsets);
    }
}
void moves() {
    int good=0,bad=0;
    for(U32 codec:{4,3}) for(U32 count:{1,2,3}) for(U32 which=0;which<count;++which)
        for(int j=-1;j<10;++j) {
            Controller c(both,board,count,4*MiB,33);init(c,count,codec);
            const State* baseline[3]{};
            std::uintptr_t previous[3]{};
            for(U32 i=0;i<count;++i) {
                auto lease=c.acquire(i,101+i,7);
                baseline[i]=lease->state.get();previous[i]=lease->pages.address[0];
            }
            Copies io;io.corrupt=j;
            auto move=[&]{return c.poll(which,7,sample(1,cap-1024),2048,1024,io);};
            if(j==-1) {
                CHECK(move()==Action::host && !io.aborted && io.exposed);
                reject([&]{c.acquire(which,101+which,7);});
                ++good;++pass_count;
            } else {
                reject(move);CHECK(io.aborted==1 && !io.exposed && !c.quarantined());
                ++bad;
            }
            for(U32 i=0;i<count;++i) {
                bool moved=i==which && j==-1;
                auto lease=c.acquire(i,101+i,moved?8:7);
                CHECK((lease->pages.place==Place::host)==moved);
                CHECK((lease->pages.address[0]!=previous[i])==moved);
                twin(*lease,i,codec,baseline[i]);
            }
            if(j==-1) {
                Copies back;
                for(U32 z=0;z<8;++z)
                    CHECK(c.poll(which,8,sample(z+2,4*MiB),0,8192,back)==(z<7?Action::stay:Action::device));
                auto lease=c.acquire(which,101+which,9);
                CHECK(lease->pages.place==Place::device && back.copies==10);
                twin(*lease,which,codec,baseline[which]);
                ++pass_count;
            }
        }
    CHECK(good==12 && bad==120);
    // A failed return must retain the exact host copy, even across a second
    // attempt. A stale sample breaks the eight-observation streak.
    for(int j=0;j<10;++j) {
        Controller c(both,board,1,MiB,33);init(c,1,4);
        Copies out;
        CHECK(c.poll(0,7,sample(1,cap-8),16,8,out)==Action::host);
        const auto* state=c.acquire(0,101,8)->state.get();
        Copies back;back.corrupt=j;
        for(U64 k=2;k<=8;++k) CHECK(c.poll(0,8,sample(k,MiB),0,0,back)==Action::stay);
        CHECK(c.poll(0,8,sample(8,MiB),0,0,back)==Action::stop);
        for(U64 k=9;k<=15;++k) CHECK(c.poll(0,8,sample(k,MiB),0,0,back)==Action::stay);
        reject([&]{c.poll(0,8,sample(16,MiB),0,0,back);});
        CHECK(back.aborted==1 && !back.exposed);
        twin(*c.acquire(0,101,8),0,4,state);
        Copies retry;
        for(U64 k=17;k<=24;++k)
            CHECK(c.poll(0,8,sample(k,MiB),0,0,retry)==(k==24?Action::device:Action::stay));
        twin(*c.acquire(0,101,9),0,4,state);++pass_count;
    }
    for(int j=1;j<=16;++j) {
        Controller c(both,board,1,MiB,33);init(c,1,4);
        Copies io;io.fail=j;
        reject([&]{c.poll(0,7,sample(1,cap-10),20,0,io);});
        CHECK(io.aborted==1 && c.acquire(0,101,7)->pages.place==Place::device);
    }
    {
        Controller c(both,board,1,MiB,33);init(c,1,4);
        auto held=c.acquire(0,101,7);
        Copies io;
        CHECK(c.poll(0,7,sample(1,cap-10),20,0,io)==Action::pause && !io.copies);
        auto external=held->pages.allocation;
        held.reset();
        CHECK(c.poll(0,7,sample(2,cap-10),20,0,io)==Action::pause && !io.copies);
        external.reset();
        io.fail=13;io.fail_abort=true;
        reject([&]{c.poll(0,7,sample(3,cap-10),20,0,io);});
        CHECK(c.quarantined());reject([&]{c.acquire(0,101,7);});
    }
    for(int j=0;j<8;++j) {
        Controller c(both,board,1,MiB,33);auto x=fixture(0,4);
        auto y=backing(Place::host,4,x.pages.layer_bytes);
        if(j==0) y.mapped_pinned=false;
        if(j==1) y.codec=3;
        if(j==2) y.address[7]=y.address[0];
        if(j==3) y.address[6]=x.pages.address[0];
        if(j==4) x.pages.place=Place::host;
        if(j==5) --y.layer_bytes;
        if(j==6) x.state.reset();
        if(j==7) x.session=0;
        reject([&]{c.attach(0,x,y);});
    }
    reject([]{Controller c(both,board,1,64,33);init(c,1,4);});
    reject([]{Controller c({},board,1,MiB,33);init(c,1,4);});
}
void pressure() {
    int decisions=0,allowed=0;
    for(U32 sm:{75,86,89}) for(U32 bits=0;bits<1024;++bits) {
        ReturnGate history;
        const auto p=profile(sm,true);
        const U64 lim=p.ceiling(p.physical),bytes=store_bytes(262144,4);
        for(U32 j=0;j<10;++j) {
            const auto used=lim-bytes-512*MiB+U64(!(bits&(1u<<j)));
            const bool ok=history.observe(lim,used,bytes,true);
            CHECK(ok==(j>=7 && ((bits>>(j-7))&255)==255));++decisions;allowed+=ok;
        }
        CHECK(!history.observe(lim,0,bytes,false) && !history.count());
    }
    CHECK(decisions==30720 && allowed==36);++pass_count;
    CHECK(store_bytes(262144,4)==1509949440 && store_bytes(2097152,4)==12079595520ull);
    CHECK(profile(86,true,false,true).margin==1536*MiB);
    CHECK(profile(86,true,false,true,true,2).margin==1340*MiB);
    CHECK(profile(89,true,true).margin==4096*MiB);
    reject([]{profile(86,true,false,true,true);});
    reject([]{Controller c(both,profile(86,false),1,MiB,33);});
    reject([]{Controller c(both,profile(86,true,false,true,true,2),1,MiB,33);});
    reject([]{Controller c(both,profile(86,true,false,true,true,2),2,MiB,33);init(c,1,4);});
    reject([]{profile(89,true,false,true);});
    reject([]{profile(120,true);});
    reject([]{store_bytes(12,8);});
    reject([]{decide(8,3,4,3,8,true);});
    CHECK(decide(cap,cap-8,9,8,64,true)==Action::host);
    CHECK(decide(cap,cap-8,9,9,64,true)==Action::pause);
    CHECK(decide(cap,cap-8,~U64(0),0,64,true)==Action::pause);
    CHECK(decide(cap,cap,0,0,64,true)==Action::stay);
    CHECK(decide(cap,cap+1,0,0,64,true)==Action::stop);
    Controller c(both,board,1,MiB,33);init(c,1,4);Copies io;
    for(U32 i=1;i<=9;++i) {
        auto s=sample(i,MiB);
        switch(i) {
        case 1:s.complete=false;break;
        case 2:s.fresh=false;break;
        case 3:s.nonlocal=1;break;
        case 4:s.spill=1;break;
        case 5:s.swap=1;break;
        case 6:s.pressure=true;break;
        case 7:s.budget=MiB;break;
        case 8:s.used=0;break;
        case 9:s.serial=8;break;
        }
        CHECK(c.poll(0,7,s,0,0,io)==Action::stop);
    }
    CHECK(!io.copies);++pass_count;
}

void vision() {
    CHECK(!parse_options({}).auto_tier && both.dynamic_vision && both.auto_tier);
    reject([]{parse_options({"--kv-tier"});});
    reject([]{parse_options({"--vision-vram","fp16"});});
    reject([]{parse_options({"--kv-tier","auto","--kv-tier","auto"});});
    const Asset a{33,MiB,true,0,0,std::make_shared<int>(42)};
    const Words expected{0u,0x8000u,0x3f80u};
    for(U32 count=1;count<=3;++count) {
        Controller c(both,board,count,MiB,33);
        auto gen=c.begin_load(sample(1,MiB),2*MiB);
        CHECK(gen==1 && c.vision().reserved==2*MiB);
        reject([&]{c.start(1);});
        for(U32 i=0;i<8;++i) {
            auto b=a;auto out=expected;
            switch(i) {
            case 0:b.as_f16=1;break;
            case 1:b.f16_downconv=1;break;
            case 2:b.k_bf16=false;break;
            case 3:++b.identity;break;
            case 4:b.bytes=2*MiB+1;break;
            case 5:b.bytes=0;break;
            case 6:b.allocation.reset();break;
            case 7:out[1]^=1;break;
            }
            reject([&]{c.publish_load(gen,b,expected,out);});
            CHECK(c.vision().phase==Phase::loading);
        }
        c.publish_load(gen,a,expected,expected);
        std::vector<Ticket> tickets;
        for(U32 i=0;i<count;++i) tickets.push_back(c.start(i));
        CHECK(c.vision().leases==count && c.vision().reserved==MiB);
        reject([&]{c.start(0);});
        reject([&]{c.evict(gen,fence(gen),0,0);});
        c.begin_drain(gen);
        reject([&]{c.start(100);});
        for(auto it=tickets.rbegin();it!=tickets.rend();++it) {
            reject([&]{c.evict(gen,fence(gen),0,0);});
            auto ok=fence(gen,it->nonce);
            for(auto f:{&Fence::encoder,&Fence::upload,&Fence::projection,&Fence::readers,&Fence::graph}) {
                auto bad=ok;bad.*f=false;reject([&]{c.finish(*it,bad);});
            }
            auto stale=*it;++stale.nonce;
            reject([&]{c.finish(stale,fence(gen,stale.nonce));});
            c.finish(*it,ok);
            reject([&]{c.finish(*it,ok);});
        }
        auto incomplete=fence(gen);incomplete.graph=false;
        reject([&]{c.evict(gen,incomplete,0,0);});
        reject([&]{c.evict(gen,fence(gen),1,0);});
        reject([&]{c.evict(gen,fence(gen),0,1);});
        c.evict(gen,fence(gen),0,0);
        CHECK(c.vision().phase==Phase::absent && !c.vision().leases);
        auto next=c.begin_load(sample(2,MiB),2*MiB);
        CHECK(next==2);
        reject([&]{c.publish_load(gen,a,expected,expected);});
        auto f16=a;f16.f16_downconv=1;
        reject([&]{c.publish_load(next,f16,expected,expected);});
        c.publish_load(next,a,expected,expected);
        auto t=c.start(count);
        reject([&]{c.finish(tickets.front(),fence(gen,tickets.front().nonce));});
        c.finish(t,fence(next,t.nonce));
        reject([&]{c.start(count);});
        c.begin_drain(next);c.evict(next,fence(next),0,0);
        auto third=c.begin_load(sample(3,MiB),2*MiB);
        reject([&]{c.cancel_load(third,fence(next));});
        c.cancel_load(third,fence(third));
        ++pass_count;
    }
    Controller c(both,board,1,MiB,33);init(c,1,4);
    reject([&]{c.begin_load(sample(1,cap-MiB),MiB+1);});
    auto ver=c.begin_load(sample(2,cap-MiB),MiB);
    Copies io;
    CHECK(c.poll(0,7,sample(3,cap-MiB+1),0,0,io)==Action::stop);
    c.cancel_load(ver,fence(ver));
    CHECK(c.poll(0,7,sample(4,cap-MiB+1),0,0,io)==Action::stay);
}
} // namespace placement

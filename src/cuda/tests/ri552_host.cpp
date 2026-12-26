// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5_v3_fit.hpp"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <random>
#include <map>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#else
#include <unistd.h>
#endif

using namespace haro::mih5;
using namespace haro::mih5::v3;
#define REQUIRE(x) fit::check(bool(x),#x)
template<class T> void reject(T fn) {
    try { fn(); } catch(const std::runtime_error&) { return; }
    throw std::runtime_error("missing rejection");
}

void oracle() {
    std::mt19937 r(552);
    for(int round=0;round<200;++round) {
        std::vector<Item> v(1+r()%9);
        std::vector<int64_t> dp(5*v.size()+1,INT64_MAX); dp[0]=0;
        for(auto& row:v) {
            for(auto& c:row.cost) c=r()%50;
            row.lo=uint8_t(2+r()%4); row.hi=uint8_t(row.lo+r()%(6-row.lo));
            auto prev=dp;
            std::fill(dp.begin(),dp.end(),INT64_MAX);
            for(unsigned b=row.lo;b<=row.hi;++b) for(size_t n=b;n<dp.size();++n)
                if(prev[n-b]!=INT64_MAX) dp[n]=std::min(dp[n],prev[n-b]+row.cost[b-2]);
        }
        for(unsigned n=0;n<dp.size();++n) {
            const auto it=std::min_element(dp.begin(),dp.begin()+n+1);
            if(*it==INT64_MAX) {reject([&]{solve(v,n);}); continue;}
            const auto x=solve(v,n);
            REQUIRE(x.ticks==std::to_string(*it) && x.units==size_t(it-dp.begin()));
        }
    }
    REQUIRE(solve({Item{{10,8,0,1}}},3).ticks=="8");
    REQUIRE(solve({Item{{10,11,0,1}}},4).ticks=="0");
    REQUIRE(solve({Item{{10,10,10,10}}},5).units==2);
    REQUIRE(solve({Item{{10,9,8,7}},Item{{10,9,8,7}}},6).width[0]==4);
}
void wide() {
    REQUIRE(weight_q12(1,2048)==0 && weight_q12(3,2048)==2);
    const auto large=weight_q12((int64_t(1)<<52)-1,8192);
    REQUIRE(large==(int64_t(1)<<53)-2);
    std::vector<Item> rows(count,Item{{large,large,large,large}});
    REQUIRE(solve(rows,count*2).ticks=="92233720368547737600");
    for(auto& r:rows) r.cost[2]=1;
    auto s=solve(rows,count*4);
    REQUIRE(s.ticks=="10240" && s.units==40960);
    reject([]{weight_q12(int64_t(1)<<52,4096);});
}
void locks() {
    std::vector<Row> rows(count);
    for(auto& r:rows) {
        r.original=r.accepted=Ticks{100,80,70,65};
        r.hits=512; r.pilot_hits=48;
    }
    for(unsigned i=0;i<140;++i) rows[i].reasons=1;
    Config cfg; cfg.traffic_pct=0; cfg.edge=true;
    for(auto& profile:profiles) {
        auto x=allocate(rows,profile,cfg);
        for(unsigned i=0;i<140;++i) REQUIRE(x.width[i]==profile.lock);
        for(unsigned i=count-512;i<count;++i) REQUIRE(x.width[i]>=profile.lock);
        REQUIRE(x.units==profile.units);
    }
    cfg.global=false;
    reject([&]{allocate(rows,profiles[0],cfg);});
    cfg.global=true;cfg.minimum=5;
    reject([&]{allocate(rows,profiles[0],cfg);});
    cfg.minimum=2;
    for(auto& r:rows) r.reasons=2;
    reject([&]{allocate(rows,profiles[2],cfg);});
}
void replay(const char* file) {
    std::ifstream f(file);
    std::string line;
    REQUIRE(std::getline(f,line));
    std::vector<Row> rows(count);
    std::vector<unsigned> expected[2];
    unsigned locks=0;
    for(unsigned i=0;i<count;++i) {
        unsigned l,e,missing,lock,a,b;
        auto& r=rows[i];
        REQUIRE(f>>l>>e>>r.hits>>r.ess>>r.pilot_hits>>r.pilot_ess>>missing>>lock>>r.energy);
        REQUIRE(l==i/experts && e==i%experts);
        for(auto& t:r.original) REQUIRE(f>>t);
        REQUIRE(f>>a>>b); expected[0].push_back(a); expected[1].push_back(b);
        r.reasons=uint8_t((r.hits<128)|((r.ess<64)<<1)|((r.pilot_hits<8)<<2)|((r.pilot_ess<4)<<3));
        REQUIRE(bool(r.reasons)==bool(lock));
        locks+=lock; r.accepted=r.original;
    }
    REQUIRE(locks==79 && !(f>>line));
    const char* ticks[]={"4451324744729","8508812778189","12765555909165"};
    const char* baseline[]={"5047335037016","9690918074469","14531053713147"};
    const int prices[]={0,10000,20000};
    unsigned same=0;
    for(unsigned j=0;j<3;++j) {
        const auto& spec=profiles[j];
        Config cfg; cfg.global=false;cfg.traffic_pct=0;
        auto fixed=allocate(rows,spec,cfg);
        REQUIRE(fixed.ticks==baseline[j]);
        if(j<2) for(unsigned i=0;i<count;++i) same+=fixed.width[i]==expected[j][i];
        cfg.global=true;
        auto x=allocate(rows,spec,cfg);
        REQUIRE(x.ticks==ticks[j] && layout(x,spec).offsets.back()==spec.bytes);
        cfg.energy=true;
        auto y=allocate(rows,spec,cfg);
        const int changes[]={640,883,837};
        int changed=0;
        for(unsigned i=0;i<count;++i) changed+=x.width[i]!=y.width[i];
        REQUIRE(changed==changes[j]);
        cfg.energy=false;cfg.traffic_pct=105;
        auto g=allocate(rows,spec,cfg);
        std::printf("%s global=%s guarded=%s units=%u price=%d traffic=%.6f%%\n",spec.name,
                    x.ticks.c_str(),g.ticks.c_str(),g.units,g.price,100.*double(g.traffic)/g.fixed_traffic);
        REQUIRE(g.price==prices[j] && g.traffic*100<=105*g.fixed_traffic && g.units==spec.units);
    }
    REQUIRE(same==20480);
    std::printf("r7 fixed=%u/20480 locks=%u\n",same,locks);
}
void dense() {
    auto J=[](double x,double y,double z) {return x*x+y*y+z*z+1.8*(x*y+y*z+x*z);};
    const double old=J(1,1,1),bad=J(-1.8,-1.8,-1.8);
    REQUIRE(std::abs(bad/old-3.24)<1e-12 && !improve(old,bad));
    REQUIRE(improve(old,J(-1.8,1,1)) && !improve(old,old));
    REQUIRE(!continue_sweep(1.,.99995,20) && !continue_sweep(1.,.5,0) && continue_sweep(1.,.5,1));
    reject([]{improve(0,NAN);});
    reject([]{improve(INFINITY,0);});
    // Rounded scale on a correlated two-coordinate block. Old bits win ties.
    const float a=1.0003f,b=.7501f;
    auto loss=[&](uint16_t h) {
        double x=a-from_half(h),y=b-.75*from_half(h);
        return 2*x*x+x*y+y*y;
    };
    const uint16_t center=to_half((2.375f*a+1.25f*b)/3.3125f);
    REQUIRE(center==to_half(1.f) && loss(center)<loss(center+1) && loss(center)<loss(center-1));
}
void nonlinear() {
    fit::Candidates old,proposed;
    fit::Measured a,z;
    a.lock[3]=z.lock[3]=true;
    std::vector<Row> rows(experts);
    for(unsigned j=0;j<4;++j) {
        fit::IDs tier; tier.fill(uint8_t(j));
        old[j]=prepare_layer(8,tier.data());
        proposed[j]=old[j];
        for(unsigned e=0;e<4;++e) {
            const auto offset=first_expert(8)+e*expert_bytes(j+2);
            proposed[j][offset]=1;
            proposed[j][offset+family_offset(true,j+2)]=2;
            a.costs[e][j]=10;
            z.costs[e][j]=e==0 || e==3?9:9+e;
        }
    }
    rollback(proposed,old,a,z,rows.data());
    for(unsigned j=0;j<4;++j) for(unsigned e=0;e<4;++e) {
        const auto offset=first_expert(8)+e*expert_bytes(j+2);
        REQUIRE(proposed[j][offset]==(e?0:1));
        REQUIRE(proposed[j][offset+family_offset(true,j+2)]==(e?0:2));
        REQUIRE(rows[e].accepted[j]==(e?10:9));
    }
}

void wire(const Profile& spec) {
    Solution p; p.units=spec.units;
    for(unsigned i=0;i<count;++i) p.width.push_back(uint8_t(2+std::min(3u,
        spec.units-2*count>3*i?spec.units-2*count-3*i:0u)));
    const auto ext=layout(p,spec);
    REQUIRE(ext.offsets.back()==spec.bytes && ext.tiers.front()!=ext.tiers.back());
    Header h;h.k_clusters=8;h.calib_tokens=fit::N;h.total_bytes=spec.bytes;
    Layer d[layers]{};
#ifdef _WIN32
    const std::string file=std::string("ri552-")+spec.name+"-"+std::to_string(GetCurrentProcessId())+".bin";
    HANDLE out=CreateFileA(file.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    REQUIRE(out!=INVALID_HANDLE_VALUE);
    DWORD n=0;
    REQUIRE(DeviceIoControl(out,FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&n,nullptr));
    auto put=[&](uint64_t offset,const void* ptr,size_t size) {
        LARGE_INTEGER pos{}; pos.QuadPart=offset;
        REQUIRE(SetFilePointerEx(out,pos,nullptr,FILE_BEGIN));
        REQUIRE(WriteFile(out,ptr,DWORD(size),&n,nullptr) && n==size);
    };
#else
    FILE* out=std::tmpfile(); REQUIRE(out);
    const std::string file="/dev/fd/"+std::to_string(fileno(out));
    auto put=[&](uint64_t offset,const void* ptr,size_t size) {
        REQUIRE(fseeko(out,off_t(offset),SEEK_SET)==0 && fwrite(ptr,1,size,out)==size);
    };
#endif
    struct Prefix {std::vector<uint8_t> data; uint32_t crc;};
    std::map<fit::IDs,Prefix> unique;
    for(unsigned l=0;l<layers;++l) {
        auto& prefix=unique[ext.tiers[l]];
        const auto size=ext.offsets[l+1]-ext.offsets[l];
        if(prefix.data.empty()) {
            auto bytes=prepare_layer(8,ext.tiers[l].data());
            REQUIRE(bytes.size()==size);
            const float one=1;
            for(unsigned j=0;j<hidden;++j) std::memcpy(bytes.data()+inv_offset+4*j,&one,4);
            prefix.crc=crc32(bytes.data(),bytes.size());
            prefix.data.assign(bytes.begin(),bytes.begin()+basis_offset);
        }
        d[l]={ext.offsets[l],size,prefix.crc,l,{}};
        put(d[l].offset,prefix.data.data(),prefix.data.size());
    }
    h.directory_crc=crc32(d,sizeof d);h.header_crc=header_crc(h);
    put(0,&h,sizeof h);put(sizeof h,d,sizeof d);put(h.total_bytes-1,"\0",1);
#ifdef _WIN32
    CloseHandle(out);
    HANDLE temp=CreateFileA(file.c_str(),DELETE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                             nullptr,OPEN_EXISTING,FILE_FLAG_DELETE_ON_CLOSE,nullptr);
    REQUIRE(temp!=INVALID_HANDLE_VALUE);
#else
    REQUIRE(fflush(out)==0);
#endif
    Reader reader; std::string err;
    if(!reader.open(file,err)) throw std::runtime_error(err);
    for(unsigned l=0;l<layers;++l) {
        REQUIRE(reader.layer_bytes(l)==d[l].bytes);
        for(unsigned e=0;e<experts;++e) {
            Expert r;std::memcpy(&r,reader.layer(l)+sizeof(r)*e,sizeof r);
            REQUIRE(r.tier==ext.tiers[l][e] && reader.expert(l,e)==reader.layer(l)+r.rel_offset);
        }
    }
    reader.close();
#ifdef _WIN32
    CloseHandle(temp);
#else
    std::fclose(out);
#endif
    ++p.units;
    reject([&]{layout(p,spec);});
}
int main(int argc,char** argv) {
    try {
        REQUIRE(argc>=2);
        const std::string mode=argv[1];
        if(mode=="oracle") oracle();
        else if(mode=="wide") wide();
        else if(mode=="locks") locks();
        else if(mode=="dense") dense();
        else if(mode=="nonlinear") nonlinear();
        else if(mode=="r7" && argc==3) replay(argv[2]);
        else for(auto& p:profiles) { if(mode==p.name) {wire(p);return 0;} }
        if(mode!="oracle" && mode!="wide" && mode!="locks" && mode!="dense" &&
           mode!="nonlinear" && mode!="r7") return 2;
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}

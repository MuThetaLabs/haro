// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5_stats.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
using namespace haro::mih5;
using namespace haro::mih5::fit;
namespace {
template<class F> void reject(F f) {
    try { f(); } catch(const std::exception&) { return; }
    throw std::runtime_error("accepted invalid fixture");
}
void stream() {
    HeaderV2 h;
    constexpr unsigned D=5,A=3;
    double sum[D*D+clusters*A*A]{};
    long double ref[D*D+clusters*A*A]{};
    std::mt19937 r(547);
    for(unsigned i=0;i<experts;++i) h.down[i]=i%7;
    unsigned seen=0;
    for(unsigned d=0;d<domains;++d) {
        unsigned panel=0;
        for(unsigned start=0;start<domain_size(d);start+=997) {
            ++h.chunks;
            for(unsigned j=start;j<std::min(start+997,domain_size(d));++j) {
                const auto rnd=[&] {return float(int(r()%511)-255)/256.f;};
                float x[D],y[top*A],g[top]; int32_t ids[top];
                for(auto& v:x) v=rnd();
                for(auto& v:y) v=rnd();
                for(unsigned q=0;q<top;++q) { ids[q]=(seen+q*13)%experts; g[q]=(q+1)/36.f; }
                reference_update(sum,D,A,h,x,ids,g,y);
                for(unsigned i=0;i<D;++i) for(unsigned k=0;k<D;++k) ref[i*D+k]+=double(x[i])*x[k];
                for(unsigned q=0;q<top;++q) for(unsigned i=0;i<A;++i) for(unsigned k=0;k<A;++k)
                    ref[D*D+h.down[ids[q]]*A*A+i*A+k]+=double(y[q*A+i])*y[q*A+k]*g[q]*g[q];
                panel+=sampled(d,j); ++seen;
            }
        }
        check(panel==domain_size(d)/8,"sampling phase");
    }
    check(seen==N && h.rows==N && std::accumulate(h.hits,h.hits+experts,0u)==1048576,"N or hit total");
    float z[D*D+clusters*A*A]{};
    normalize_grams(sum,D,A,h,z);
    double worst=0,pool=std::accumulate(h.cw,h.cw+clusters,0.);
    for(unsigned j=0;j<D*D;++j) worst=std::max(worst,std::abs(double(ref[j])/N-z[j]));
    for(unsigned j=0;j<A*A;++j) {
        double avg=0;
        for(unsigned c=0;c<clusters;++c) avg+=double(ref[D*D+c*A*A+j])/pool;
        for(unsigned c=0;c<clusters;++c) {
            const unsigned idx=D*D+c*A*A+j;
            const double n=h.cw[c]>0?h.cw[c]*h.cw[c]/h.cv[c]:0;
            const double expect=(512*avg+(n?double(ref[idx])*n/h.cw[c]:0))/(512+n);
            worst=std::max(worst,std::abs(expect-z[idx]));
        }
    }
    std::printf("rows=%u hits=%u max_abs=%.12g\n",h.rows,h.rows*top,worst);
    check(worst<1.e-6 && h.cw[7]==0,"stream vs batch");
}
void bad_route() {
    HeaderV2 h; float g[top]; int32_t ids[top];
    for(unsigned i=0;i<top;++i) {ids[i]=i;g[i]=.125f;}
    add_route(h,ids,g);
    check(h.hits[8]==0 && h.w[8]==0 && h.w[7]==1./64 && h.v[7]==1./4096 &&
          h.cw[0]==.125 && ess(h.cw[0],h.cv[0])==8,"inactive expert or shared cluster mass");
    auto test=[&]{reject([&]{add_route(h,ids,g);});};
    ids[7]=6;test(); ids[7]=256;test(); ids[7]=-1;test();ids[7]=7;
    g[1]=0;test();g[1]=-.5f;test();g[1]=NAN;test();g[1]=INFINITY;test();
    check(h.rows==1,"accepted bad row");
}
void shrink() {
    HeaderV2 h; h.rows=10; h.cw[0]=512; h.cv[0]=512; h.cw[1]=128; h.cv[1]=128;
    double raw[9]={100,512*10.,128*60.}; float out[9]{};
    normalize_grams(raw,1,1,h,out);
    check(out[0]==10 && out[1]==15 && out[2]==28 && out[3]==20,"pooled shrinkage");
    raw[2]=NAN; reject([&]{normalize_grams(raw,1,1,h,out);});
    h.cw[0]=h.cw[1]=h.cv[0]=h.cv[1]=0;
    reject([&]{normalize_grams(raw,1,1,h,out);});
}
void locks() {
    check(!weak(128,64,64,8,4,4) && weak(127,64,64,8,4,4) && weak(128,63,63,8,4,4)
          && weak(128,64,64,7,4,4) && weak(128,64,64,8,3,3) && weak(4096,256,256,0,0,0),"floor");
    Locks frozen{}; Costs cost{};
    std::fill_n(frozen.begin(),129,true);
    reject([&]{assign_layer_v2(cost,frozen,3);});
    frozen[128]=false; auto t=assign_layer_v2(cost,frozen,3);
    for(unsigned j=0;j<128;++j) check(t[j]==1,"moved weak expert");
    cost[0][0]=int64_t(1)<<52; reject([&]{assign_layer_v2(cost,frozen,3);});
    cost[0][0]=-1; reject([&]{assign_layer_v2(cost,frozen,4);});
    check(ticks(std::ldexp(2.5,-40))==2 && ticks(std::ldexp(3.5,-40))==4,"nearest even");
    for(double x:{-1.,4096.,double(NAN),double(INFINITY)}) reject([&]{ticks(x);});
}
void solve(unsigned mid) {
    std::mt19937_64 rng(5472);
    for(unsigned locked:{0u,1u,32u,64u,127u,128u}) for(uint64_t bound:{1ull,9ull,1ull<<52}) {
        Costs c{}; Locks l{};
        std::fill_n(l.begin(),locked,true);
        std::shuffle(l.begin(),l.end(),rng);
        for(auto& a:c) for(auto& x:a) x=rng()%bound;
        auto t=assign_layer_v2(c,l,mid);
        check(t==assign_layer_v2(c,l,mid),"unstable allocation");
        unsigned count[4]{}; int64_t total=0;
        constexpr int64_t inf=int64_t(1)<<61;
        std::vector<int64_t> dp(65*65,inf); dp[0]=0;
        for(unsigned j=0;j<experts;++j) {
            check(t[j]<4 && (!l[j] || t[j]==mid-2),"bad tier");
            ++count[t[j]]; total+=c[j][t[j]];
            for(int a=64;a>=0;--a) for(int b=64;b>=0;--b) {
                const unsigned i=65*a+b;
                auto v=dp[i]+c[j][mid-2];
                if(!l[j] && a) v=std::min(v,dp[i-65]+c[j][mid-3]);
                if(!l[j] && b) v=std::min(v,dp[i-1]+c[j][mid-1]);
                dp[i]=std::min(inf,v);
            }
        }
        check(count[mid-3]==64 && count[mid-2]==128 && count[mid-1]==64 && total==dp.back(),"DP quota mismatch");
    }
}
void wire() {
    uint64_t all=0;
    for(unsigned j=2;j<=5;++j) {
        check(expert_bytes(j)==153600+j*196608,"expert geometry");
        all+=first_expert(8)+experts*expert_bytes(j);
    }
    check(all==867215360,"candidate memory");
    for(unsigned mid:{3u,4u}) {
        auto tiers=assign_layer_v2(Costs{},Locks{},mid);
        uint64_t bytes=first_expert(8);
        for(unsigned i=0;i<256;++i) {
            check(tiers[i]==(i<64?mid-1:i<128?mid-3:mid-2),"tie cut");
            bytes+=expert_bytes(2+tiers[i]);
        }
        check(bytes==(mid==4 ? 241969664u:191638016u) && payload_offset+40*bytes==
              (mid==4?9678789632ull:7665523712ull),"length");
    }
}
// Real v1 layer extents, including different down offsets for all four B.
void assembly() {
    Candidates candidates_by_b;
    for(unsigned j=0;j<4;++j) {
        IDs tier{}; tier.fill(uint8_t(j));
        auto& p=candidates_by_b[j];
        p=prepare_layer(clusters,tier.data());
        const float one=1;
        for(unsigned i=0;i<hidden;++i) std::memcpy(p.data()+inv_offset+i*4,&one,4);
        for(unsigned e=0;e<experts;++e) {
            Expert rec;
            std::memcpy(&rec,p.data()+e*sizeof rec,sizeof rec);
            rec.gu_cluster=uint8_t(e%8); rec.down_cluster=uint8_t(7-e%8);
            std::memcpy(p.data()+e*sizeof rec,&rec,sizeof rec);
            p[rec.rel_offset]=uint8_t(1+j);
            p[rec.rel_offset+family_offset(true,j+2)]=uint8_t(33+j);
            p[rec.rel_offset+expert_bytes(j+2)-1]=uint8_t(e);
        }
    }
    for(unsigned mid:{3u,4u}) {
        const auto tiers=assign_layer_v2(Costs{},Locks{},mid);
        const auto layer=assemble(candidates_by_b,tiers);
        check(layer.size()==(mid==4?241969664u:191638016u),"assembled length");
        size_t cursor=first_expert(clusters);
        for(unsigned e=0;e<experts;++e) {
            Expert rec;
            std::memcpy(&rec,layer.data()+e*sizeof rec,sizeof rec);
            const unsigned j=tiers[e];
            check(rec.rel_offset==cursor && rec.tier==j && rec.gu_cluster==e%8 &&
                  rec.down_cluster==7-e%8 && layer[cursor]==1+j &&
                  layer[cursor+family_offset(true,j+2)]==33+j &&
                  layer[cursor+expert_bytes(j+2)-1]==e,"expert body or directory was permuted");
            cursor+=expert_bytes(j+2);
        }
    }
    candidates_by_b[3][books_offset]^=1;
    reject([&]{assemble(candidates_by_b,IDs{});});
}
void pair_solve() {
    bool changed=false;
    // Interleaved experts, ragged runs and empty clusters.
    for(int c:{3,0,3,1,3,1,4}) {
        float diag=1+.25f*c,off=.75f+.25f*c;
        float a=.375f,z=.25f;
        float best=1.e9f,old=best,win[2]{},q[2]{}; int jnew=-1,jold=-1;
        for(int i=0;i<4;++i) {
            float x=(i&1)?.5f:0.f,y=(i&2)?.5f:0.f,e0,e1;
            pair_error(a,z,x,y,diag,off,.5f,e0,e1);
            float err=e0*e0+e1*e1,eu=(a-x)*(a-x)+(z-y)*(z-y);
            if(err<best) { best=err; win[0]=e0;win[1]=e1;q[0]=x;q[1]=y;jnew=i; }
            if(eu<old) {old=eu;jold=i;}
        }
        changed|=jold!=jnew;
        check(std::abs(win[0]*diag+q[0]-a)<1.e-6 && std::abs(win[0]*off+win[1]*.5+q[1]-z)<1.e-6,"triangular pair");
    }
    check(changed,"pair did not distinguish losses");
}
std::string unique_file() {
    return "ri547-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
}
void schema() {
    auto name=unique_file();
    auto uid=std::string(32,'a');
    reject([&]{run_id("z");}); reject([&]{run_id(std::string(32,'0'));});
    auto write=[&](int duplicate) {
        std::ofstream f(name,std::ios::binary);
        f<<"M5RUN2 "<<uid<<'\n'<<std::filesystem::canonical(".").generic_string()<<"\nrev tok teacher cuda BF16 BF16 disjoint-calibration\n";
        for(unsigned i=0;i<domains;++i)
            f<<i<<' '<<i<<' '<<domain_size(i)<<' '<<(i==10?8:0)<<" doc"<<(duplicate?0:i)<<" rev\n";
    };
    write(0); check(manifest(name,".",uid).docs.size()==11,"manifest acceptance");
    write(1); reject([&]{manifest(name,".",uid);});
}
void stats() {
    StatsV2 s;
    s.h.run=run_id(std::string(32,'1')); s.h.rows=N;s.h.chunks=N/chunk;
    for(unsigned j=0;j<domains;++j) {s.h.count[j]=domain_size(j);s.h.picked[j]=domain_size(j)/8;}
    for(unsigned i=0;i<experts;++i) {
        unsigned c=i%8; s.h.down[i]=uint8_t(c); s.h.hits[i]=4096;
        s.h.w[i]=64;s.h.v[i]=1;s.h.cw[c]+=64;s.h.cv[c]+=1;
    }
    s.gram.resize(values); s.gram[0]=1; s.gram.back()=2;
    auto path=unique_file();
    s.save(path);
    check(std::filesystem::file_size(path)==25182208,"sidecar size");
    auto uid=s.h.run; s.load(path,0,uid);check(s.gram.back()==2,"payload roundtrip");
    reject([&]{s.load(path,1,uid);});reject([&]{s.load(path,0,Run{});});
    std::fstream f(path,std::ios::binary|std::ios::out|std::ios::in);
    f.seekp(16384); f.put(1); f.close();
    reject([&]{s.load(path,0,uid);});
}
}
int main(int argc,char** argv) {
    try {
        if(argc!=2) return 2;
        std::string k=argv[1];
        if(k=="stream") stream(); else if(k=="routes") bad_route(); else if(k=="shrink") shrink();
        else if(k=="quota3") solve(3); else if(k=="quota4") solve(4); else if(k=="floor") locks();
        else if(k=="wire") wire(); else if(k=="pair") pair_solve(); else if(k=="manifest") schema();
        else if(k=="sidecar") stats(); else if(k=="assembly") assembly(); else return 2;
        return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
}

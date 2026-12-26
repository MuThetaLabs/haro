// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/artifact/mih5_pack.hpp"
#include <array>
#include <stdexcept>
#include <utility>

namespace haro::mih5::fit {
constexpr unsigned N=131072, pilot=16384, clusters=8, domains=11, top=8, chunk=1024;
constexpr size_t gu_size=size_t(hidden)*hidden, dn_size=size_t(inter)*inter;
constexpr size_t values=gu_size+clusters*dn_size;
constexpr size_t panel_size=size_t(pilot)*(hidden+2*top)*4;
constexpr unsigned domain_size(unsigned d) { return d==10 ? 8192:12288; }
constexpr bool sampled(unsigned d,unsigned j) { return ((j+3*d)&7u)==0; }
using Run=std::array<uint8_t,16>;
using IDs=std::array<uint8_t,experts>;
using Costs=std::array<std::array<int64_t,4>,experts>;
using Locks=std::array<bool,experts>;
using Candidates=std::array<std::vector<uint8_t>,4>;
static_assert(panel_size==135266304 && values*4==25165824);
static_assert(file_bytes(8,40960)==9678789632ull && file_bytes(8,30720)==7665523712ull);

inline void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
struct HeaderV2 {
    char magic[8]={'M','5','S','T','A','T','2',0};
    uint32_t version=2,layer=0,rows=0,chunks=0,width=hidden,E=experts,K=clusters,
             retained=pilot,payload=uint32_t(values*4),committed=0;
    Run run{};
    uint32_t count[domains]{},zero0=0,picked[domains]{},zero1=0;
    IDs down{};
    uint32_t hits[experts]{};
    double w[experts]{},v[experts]{},cw[clusters]{},cv[clusters]{};
    uint32_t body_crc=0,meta_crc=0;
    uint8_t reserved[16384-5672]{};
};
static_assert(sizeof(HeaderV2)==16384 && offsetof(HeaderV2,run)==48 &&
              offsetof(HeaderV2,down)==160 && offsetof(HeaderV2,hits)==416 &&
              offsetof(HeaderV2,w)==1440 && offsetof(HeaderV2,v)==3488 &&
              offsetof(HeaderV2,cw)==5536 && offsetof(HeaderV2,body_crc)==5664);
struct StatsV2 {
    HeaderV2 h;
    std::vector<float> gram;
    void save(const std::string& file);
    void load(const std::string& file,unsigned layer,const Run& run);
};
struct Panel {
    float x[pilot][hidden];
    int32_t ids[pilot][top];
    float gates[pilot][top];
};
static_assert(sizeof(Panel)==panel_size);
struct Mapping {
    Panel* data=nullptr;
    std::string identity;
    Mapping(int fd,bool reading);
    ~Mapping();
    Mapping(const Mapping&)=delete;
    Mapping& operator=(const Mapping&)=delete;
};
struct Document { unsigned domain,rows,visual; };
struct Manifest {
    Run id;
    std::string text;
    std::vector<Document> docs;
};
Run run_id(const std::string&);
Manifest manifest(const std::string& file,const std::string& source,const std::string& run);
std::string stats_file(const std::string& dir,unsigned l);
void publish(const std::string& temp,const std::string& final);
double ess(double w,double v);
bool weak(unsigned nh,double w,double v,unsigned np,double pw,double pv);
int64_t ticks(double cost);
IDs assign_layer_v2(const Costs& cost,const Locks& lock,unsigned mid);
void add_route(HeaderV2&,const int32_t*,const float*);
void route_check(const int32_t*,const float*);
void normalize_grams(const double*,unsigned width,unsigned inner,const HeaderV2&,float*);
void reference_update(double*,unsigned width,unsigned inner,HeaderV2&,const float* x,
                      const int32_t* ids,const float* gates,const float* activations);
std::vector<uint8_t> assemble(const Candidates&,const IDs&);

struct Measured {
    Costs costs{};
    Locks lock{};
    HeaderV2 sample;
    std::array<double,experts> energy{};
};
struct Observer {
    virtual ~Observer()=default;
    virtual void collect(unsigned l,unsigned d,unsigned n,const float* x,const float* logits,
                         const int32_t* ids,const float* gates,void* stream)=0;
    virtual StatsV2 finish(unsigned l)=0;
};
std::unique_ptr<Observer> make_observer(Source&,Panel*,Run);
void candidates(const StatsV2&,const uint16_t* gu,const uint16_t* dn,Candidates&);
Measured measure(const StatsV2&,const Panel&,const uint16_t* gu,const uint16_t* dn,const Candidates&);

bool enabled();
bool begin_run(std::string&);
bool begin_request(int64_t rows,int64_t visual,std::string&);
bool observe(int64_t l,int64_t pos,int64_t n,const float* x,const float* logits,
             const int32_t* ids,const float* gates,void* stream,std::string&);
bool end_request(std::string&);
bool finish_run(std::string&);
} // namespace haro::mih5::fit

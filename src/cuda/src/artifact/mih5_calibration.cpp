// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace haro::mih5 {
namespace {
void require(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
struct CalHeader {
    char magic[8]={'M','5','C','A','L',0,0,0};
    uint32_t version=1,layer=0,tokens=0,chunks=0;
    uint32_t width=hidden,n_experts=experts,crc=0,meta_crc=0;
    uint8_t reserved[24]{};
};
static_assert(sizeof(CalHeader)==64);
constexpr uint32_t max_tokens=1u<<20;
uint32_t body_crc(const Calibration& a) {
    auto c=crc32(a.H.data(),a.H.size()*4);
    c=crc32(a.p2.data(),a.p2.size()*8,c);
    c=crc32(a.x.data(),a.x.size()*4,c);
    return crc32(a.logits.data(),a.logits.size()*4,c);
}
void check(const Calibration& a) {
    require(a.tokens && a.tokens<=max_tokens && a.chunks && a.chunks<=a.tokens &&
            a.H.size()==hidden*hidden && a.x.size()==size_t(hidden)*a.tokens &&
            a.logits.size()==size_t(experts)*a.tokens && a.p2.size()==experts,"bad calibration dimensions");
    for(const auto* v:{&a.x,&a.logits,&a.H})
        for(float x:*v) require(std::isfinite(x),"nonfinite calibration value");
    for(unsigned i=0;i<hidden;++i) require(a.H[i*(hidden+1)]>=0,"negative second moment");
    for(double p:a.p2) require(p>=0 && p<=a.tokens,"bad probability energy");
}
} // namespace

void probabilities(const float* l,float* p) {
    const float maxv=*std::max_element(l,l+experts);
    float sum=0;
    for(unsigned e=0;e<experts;++e) sum+=p[e]=std::exp(l[e]-maxv);
    require(sum>0 && std::isfinite(sum),"invalid router logits");
    for(unsigned e=0;e<experts;++e) p[e]/=sum;
}
void Calibration::append(const float* input,const float* raw,uint32_t count,const float* xtx) {
    require(count && input && raw && count<=max_tokens-tokens,"bad calibration append");
    if(!tokens) { H.assign(hidden*hidden,0); p2.assign(experts,0); }
    if(xtx) {
        for(size_t j=0;j<H.size();++j) H[j]=(H[j]*tokens+xtx[j])/(tokens+count);
    } else {
        for(auto& h:H) h*=tokens;
        for(unsigned t=0;t<count;++t) {
            const float* row=input+size_t(t)*hidden;
            for(unsigned i=0;i<hidden;++i) {
                if(!row[i]) continue;
                for(unsigned j=0;j<hidden;++j) H[i*hidden+j]+=row[i]*row[j];
            }
        }
        for(auto& h:H) h/=(tokens+count);
    }
    float p[experts];
    for(unsigned t=0;t<count;++t) {
        probabilities(raw+size_t(t)*experts,p);
        for(unsigned e=0;e<experts;++e) p2[e]+=double(p[e])*p[e];
    }
    x.insert(x.end(),input,input+size_t(count)*hidden);
    logits.insert(logits.end(),raw,raw+size_t(count)*experts);
    tokens+=count; ++chunks; verified_crc=0;
}
std::string calib_path(const std::string& dir,unsigned layer) {
    require(layer<layers,"bad calibration layer");
    const auto index=std::to_string(layer+100).substr(1);
    return (std::filesystem::path(dir)/("layer_"+index+"_calib.bin")).string();
}
void Calibration::save(const std::string& path,unsigned layer) const {
    require(layer<layers,"bad calibration layer"); check(*this);
    CalHeader h;
    h.layer=layer; h.tokens=tokens; h.chunks=chunks;
    h.crc=body_crc(*this); h.meta_crc=crc32(&h,sizeof h);
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<const char*>(&h),sizeof h);
    auto put=[&](const auto& v){out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(v[0]));};
    put(H); put(p2); put(x); put(logits);
    out.close();
}
void Calibration::load(const std::string& path,unsigned layer) {
    std::ifstream in(path,std::ios::binary);
    if(!in) throw std::runtime_error("cannot open "+path);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    CalHeader h;
    in.read(reinterpret_cast<char*>(&h),sizeof h);
    auto got=h.meta_crc; h.meta_crc=0;
    require(got==crc32(&h,sizeof h) && std::memcmp(h.magic,CalHeader{}.magic,8)==0 &&
            h.version==1 && h.layer==layer && layer<layers && h.width==hidden && h.n_experts==experts &&
            h.tokens && h.tokens<=max_tokens && h.chunks && h.chunks<=h.tokens &&
            std::all_of(h.reserved,h.reserved+24,[](uint8_t v){return !v;}),"bad calibration header");
    const uint64_t bytes=sizeof h+4ull*hidden*hidden+8ull*experts+4ull*h.tokens*(hidden+experts);
    require(std::filesystem::file_size(path)==bytes,"calibration length mismatch");
    tokens=h.tokens; chunks=h.chunks;
    auto get=[&](auto& v,size_t n) {
        v.resize(n); in.read(reinterpret_cast<char*>(v.data()),n*sizeof(v[0]));
    };
    get(H,hidden*hidden); get(p2,experts); get(x,size_t(hidden)*tokens);
    get(logits,size_t(experts)*tokens);
    require(h.crc==body_crc(*this),"calibration CRC mismatch"); check(*this);
    verified_crc=got; // Covers layer, count, chunk count and the CRC of all four tensors.
}

void fwht64(float* x) {
    for(unsigned step=1;step<64;step*=2)
        for(unsigned j=0;j<64;++j) if(!(j&step)) {
            const float a=x[j],b=x[j+step];
            x[j]=a+b; x[j+step]=a-b;
        }
    for(unsigned j=0;j<64;++j) x[j]*=0.125f;
}
uint16_t to_half(float f) {
    uint32_t u;
    std::memcpy(&u,&f,4);
    unsigned a=u&0x7fffffff, sign=(u>>16)&0x8000;
    require(a<0x477ff000u,"nonfinite or overflowing binary16");
    if(a<0x33000000u) return uint16_t(sign);
    // Binary32 -> binary16 round to nearest, ties to even, including subnormals.
    unsigned exp=a>>23, shift=exp>=113 ? 13 : 126-exp;
    unsigned mant=(a&0x7fffff)|0x800000;
    unsigned v=(mant+((1u<<(shift-1))-1)+((mant>>shift)&1))>>shift;
    return uint16_t(sign | ((exp>=113 ? ((exp-113)<<10) : 0u)+v));
}
float from_half(uint16_t x) {
    const int e=(x>>10)&31;
    require(e!=31,"nonfinite binary16");
    const float v=std::ldexp(float((x&1023)+(e?1024:0)),e ? e-25 : -24);
    return (x&32768)?-v:v;
}

std::vector<Pair> lloyd(const std::vector<Pair>& samples,unsigned b) {
    require(b>=2 && b<=5 && !samples.empty(),"invalid Vec2 tier or samples");
    std::vector<Pair> cb;
    auto ring=[&](unsigned n,double radius,double offset=0.,bool alternate=false) {
        for(unsigned j=0;j<n;++j) {
            const double a=6.283185307179586*j/n+offset, r=(alternate && (j&1)) ? 0.85 : radius;
            cb.push_back({float(r*std::cos(a)),float(r*std::sin(a))});
        }
    };
    if(b==2) cb={{-.45f,-.45f},{-.45f,.45f},{.45f,-.45f},{.45f,.45f}};
    if(b==3) { cb.push_back({0,0}); ring(7,.52); }
    if(b==4) { ring(4,.24,.7853981633974483); ring(12,.62,0.,true); }
    if(b==5) { cb.push_back({0,0}); ring(7,.26); ring(12,.56,.13); ring(12,.86); }
    for(int iteration=0;iteration<6;++iteration) {
        unsigned count[32]{}; Pair sum[32]{};
        for(auto p:samples) {
            float best=1e30f; unsigned picked=0;
            for(unsigned j=0;j<cb.size();++j) {
                float dx=p.x-cb[j].x,dy=p.y-cb[j].y,dist=dx*dx+dy*dy;
                if(dist<best) { best=dist; picked=j; }
            }
            sum[picked].x+=p.x; sum[picked].y+=p.y; ++count[picked];
        }
        for(unsigned j=0;j<cb.size();++j)
            if(count[j]) cb[j]={sum[j].x/count[j],sum[j].y/count[j]};
    }
    for(auto& p:cb) p={from_half(to_half(p.x)),from_half(to_half(p.y))};
    return cb;
}
std::vector<uint8_t> assign_tiers(const std::vector<double>& score,unsigned mean_b_x2) {
    require(score.size()==layers*experts && (mean_b_x2==5 || mean_b_x2==6 || mean_b_x2==8),
            "unsupported allocation");
    for(double x:score) require(std::isfinite(x) && x>=0,"invalid expert energy");
    std::vector<unsigned> order(score.size());
    std::iota(order.begin(),order.end(),0u);
    std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return score[a]>score[b];});
    std::vector<uint8_t> result(score.size());
    for(size_t j=0;j<score.size();++j)
        result[order[j]]=uint8_t(mean_b_x2==5 ? (j<score.size()/2 ? 1:0) :
            (mean_b_x2==8 ? 1:0)+(j<score.size()/4 ? 2 : j<score.size()*3/4 ? 1:0));
    return result;
}
} // namespace haro::mih5

#include "haro/artifact/mih5_stats.hpp"
#include <set>
#include <sstream>
#if defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace haro::mih5::fit {
namespace fs=std::filesystem;
Run run_id(const std::string& s) {
    Run id{};
    check(s.size()==32,"run ID requires 32 hex digits");
    for(unsigned j=0;j<32;++j) {
        const char c=s[j];
        const unsigned q=c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:16;
        check(q<16,"invalid lowercase run ID");
        id[j/2]=uint8_t(id[j/2]*16+q);
    }
    check(id!=Run{},"zero run ID");
    return id;
}
Manifest manifest(const std::string& file,const std::string& source,const std::string& run) {
    Manifest m; m.id=run_id(run);
    std::ifstream in(file,std::ios::binary);
    check(bool(in) && fs::file_size(file)<(32ull<<20),"invalid calibration manifest");
    m.text.assign(std::istreambuf_iterator<char>(in),{});
    check(m.text.size()==fs::file_size(file) && !m.text.empty() && m.text.back()=='\n',"short manifest");
    std::istringstream lines(m.text);
    std::string line;
    check(bool(std::getline(lines,line)) && line=="M5RUN2 "+run,"missing manifest version/run ID");
    check(bool(std::getline(lines,line)) && line==fs::canonical(source).generic_string(),"BF16 root mismatch");
    check(bool(std::getline(lines,line)),"missing provenance");
    std::istringstream meta(line);
    std::string revision,tokenizer,teacher,tool,vision,projector,split,tail;
    auto known=[](const std::string& s) {return !s.empty() && s!="-" && s!="unknown" && s!="latest" && s!="main";};
    check(bool(meta>>revision>>tokenizer>>teacher>>tool>>vision>>projector>>split) && !(meta>>tail)
          && known(revision) && known(tokenizer) && known(teacher) && known(tool) &&
          vision=="BF16" && projector=="BF16" && split=="disjoint-calibration","invalid manifest provenance");
    unsigned count[domains]{},last=0;
    std::set<std::string> names;
    while(std::getline(lines,line)) {
        std::istringstream row(line);
        unsigned ord,d,n,v; std::string name,rev;
        check(bool(row>>ord>>d>>n>>v>>name>>rev) && !(row>>tail) && ord==m.docs.size() &&
              d>=last && d<domains && n>0 && n<=domain_size(d)-count[d] && v<=n &&
              (d==10 ? v>0 : v==0) && known(name) && names.insert(name).second && known(rev),
              "invalid calibration document or ordinal");
        last=d; count[d]+=n; m.docs.push_back({d,n,v});
    }
    for(unsigned d=0;d<domains;++d) check(count[d]==domain_size(d),"incomplete calibration domain");
    return m;
}
Mapping::Mapping(int fd,bool reading) {
#if defined(__linux__)
    struct stat st{};
    check(fd>=3 && !fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_nlink==0 &&
          st.st_size==off_t(layers*panel_size),"anonymous panel size mismatch");
    const int seals=fcntl(fd,F_GET_SEALS);
    const int need=F_SEAL_WRITE|F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL;
    check(reading ? (seals>=0 && (seals&need)==need) : seals==0,"bad panel seals");
    identity=std::to_string(st.st_dev)+" "+std::to_string(st.st_ino);
    void* p=mmap(nullptr,layers*panel_size,PROT_READ|(reading?0:PROT_WRITE),MAP_SHARED,fd,0);
    check(p!=MAP_FAILED,"cannot map fitting panel");
    data=static_cast<Panel*>(p);
#else
    (void)fd; (void)reading; throw std::runtime_error("MIH5 streaming requires a Linux memfd");
#endif
}
Mapping::~Mapping() {
#if defined(__linux__)
    if(data) munmap(data,layers*panel_size);
#endif
}
void publish(const std::string& tmp,const std::string& final) {
#if defined(__linux__)
    check(syscall(SYS_renameat2,AT_FDCWD,tmp.c_str(),AT_FDCWD,final.c_str(),RENAME_NOREPLACE)==0,
          "cannot publish generation exclusively");
#else
    (void)tmp; (void)final; throw std::runtime_error("MIH5 publication requires Linux");
#endif
}

double ess(double w,double v) {
    check(std::isfinite(w)&&std::isfinite(v)&&w>=0 && v>=0 && (w>0)==(v>0),"invalid weighted mass");
    return v>0 ? w*w/v : 0.;
}
bool weak(unsigned nh,double w,double v,unsigned np,double pw,double pv) {
    return nh<128 || ess(w,v)<64 || np<8 || ess(pw,pv)<4;
}
int64_t ticks(double cost) {
    check(std::isfinite(cost) && cost>=0 && cost<4096,"invalid candidate loss");
    const double x=std::ldexp(cost,40);
    int64_t q=int64_t(x); const double frac=x-double(q);
    q+=frac>.5 || (frac==.5 && (q&1));
    check(q<(int64_t(1)<<52),"candidate tick overflow");
    return q;
}
IDs assign_layer_v2(const Costs& cost,const Locks& lock,unsigned mid) {
    check(mid==3 || mid==4,"bad middle tier");
    IDs tier{}; tier.fill(uint8_t(mid-2));
    std::vector<unsigned> a;
    int64_t low[experts],high[experts];
    for(unsigned e=0;e<experts;++e) {
        const auto& r=cost[e];
        for(auto t:r) check(t>=0 && t<(int64_t(1)<<52),"invalid candidate ticks");
        low[e]=r[mid-2]-r[mid-3]; high[e]=r[mid-2]-r[mid-1];
        if(!lock[e]) a.push_back(e);
    }
    check(a.size()>=128,"too many weak experts for layer quotas");
    std::sort(a.begin(),a.end(),[&](unsigned i,unsigned j) {
        const auto u=low[i]-high[i],v=low[j]-high[j]; return u==v?i<j:u<v;
    });
    int64_t best=-(int64_t(1)<<61);
    for(size_t cut=64;cut+64<=a.size();++cut) {
        auto p=a;
        auto pick=[&](size_t l,size_t r,const int64_t* v) {
            std::partial_sort(p.begin()+l,p.begin()+l+64,p.begin()+r,[v](unsigned x,unsigned y){
                return v[x]==v[y]?x<y:v[x]>v[y];});
            int64_t s=0; for(size_t j=l;j<l+64;++j) s+=v[p[j]];
            return s;
        };
        const auto hg=pick(0,cut,high);
        const auto gain=hg+pick(cut,p.size(),low);
        if(gain<=best) continue;
        best=gain;
        tier.fill(uint8_t(mid-2));
        for(unsigned j=0;j<64;++j) {
            tier[p[j]]=uint8_t(mid-1); tier[p[j+cut]]=uint8_t(mid-3);
        }
    }
    return tier;
}
void route_check(const int32_t* ids,const float* g) {
    double sum=0;
    for(unsigned j=0;j<top;++j) {
        check(unsigned(ids[j])<experts && std::isfinite(g[j]) && g[j]>=0,"invalid served expert or gate");
        for(unsigned t=0;t<j;++t) check(ids[t]!=ids[j],"duplicate served expert");
        sum+=double(g[j]);
    }
    check(std::abs(sum-1.)<2.e-6,"unnormalized gates");
}
void add_route(HeaderV2& h,const int32_t* ids,const float* g) {
    route_check(ids,g);
    check(h.rows<N,"too many calibration rows");
    ++h.rows;
    for(unsigned j=0;j<top;++j) {
        const unsigned e=unsigned(ids[j]),c=h.down[e];
        check(c<clusters,"invalid down cluster");
        const double w=double(g[j])*double(g[j]);
        ++h.hits[e]; h.w[e]+=w; h.v[e]+=w*w;
        h.cw[c]+=w; h.cv[c]+=w*w;
    }
}
// The small host oracle uses the same row order as the CUDA observer.
void reference_update(double* sums,unsigned width,unsigned inner,HeaderV2& h,const float* x,
                      const int32_t* ids,const float* gates,const float* act) {
    check(width && inner && width<=hidden && inner<=inter,"invalid oracle dimensions");
    add_route(h,ids,gates);
    auto outer=[](double* dst,const float* v,unsigned n,double g) {
        for(unsigned i=0;i<n;++i) for(unsigned j=0;j<n;++j)
            dst[i*n+j]+=(g*v[i])*(g*v[j]);
    };
    outer(sums,x,width,1.);
    for(unsigned j=0;j<top;++j)
        outer(sums+width*width+h.down[ids[j]]*inner*inner,act+j*inner,inner,gates[j]);
}
void normalize_grams(const double* raw,unsigned w,unsigned a,const HeaderV2& h,float* out) {
    check(w && w<=hidden && a && a<=inter && h.rows,"invalid moment dimensions");
    const size_t off=w*w,size=a*a;
    double pool=0,rho[clusters];
    for(unsigned j=0;j<clusters;++j) {
        const double n=ess(h.cw[j],h.cv[j]); rho[j]=n/(n+512.); pool+=h.cw[j];
    }
    check(pool>0 && std::isfinite(pool),"missing down mass");
    auto put=[](float* p,size_t i,size_t j,double x) {
        check(std::isfinite(x) && std::abs(x)<=3.4028234663852886e38 && (i!=j || x>=0),"invalid moment");
        p[i]=p[j]=float(x);
    };
    for(unsigned i=0;i<w;++i) for(unsigned j=0;j<=i;++j)
        put(out,i*w+j,j*w+i,.5*(raw[i*w+j]+raw[j*w+i])/h.rows);
    for(unsigned i=0;i<a;++i) for(unsigned j=0;j<=i;++j) {
        double q[clusters],total=0;
        for(unsigned c=0;c<clusters;++c) {
            const double* p=raw+off+c*size;
            q[c]=.5*(p[i*a+j]+p[j*a+i]); total+=q[c];
        }
        for(unsigned c=0;c<clusters;++c)
            put(out+off+c*size,i*a+j,j*a+i,(1-rho[c])*(total/pool)+(h.cw[c]?rho[c]*q[c]/h.cw[c]:0));
    }
}
static void verify_stats(const StatsV2& s,unsigned l,const Run& run) {
    const HeaderV2& h=s.h;
    const uint32_t endian=1;
    check(*reinterpret_cast<const uint8_t*>(&endian)==1 && !std::memcmp(h.magic,"M5STAT2",8) &&
          h.version==2 && h.layer==l && l<layers && h.run==run && run!=Run{} && h.rows==N &&
          h.chunks>=N/chunk && h.chunks<=N && h.width==hidden && h.E==experts && h.K==clusters &&
          h.retained==pilot && h.payload==values*4 && h.committed==1 && !h.zero0 && !h.zero1 &&
          s.gram.size()==values,"stats shape or run mismatch");
    for(auto c:h.reserved) check(c==0,"nonzero reserved stats field");
    for(unsigned d=0;d<domains;++d)
        check(h.count[d]==domain_size(d) && h.picked[d]==domain_size(d)/8,"incomplete domain");
    double w[clusters]{},v[clusters]{},mass=0;
    uint64_t hits=0;
    for(unsigned e=0;e<experts;++e) {
        const unsigned c=h.down[e];
        check(c<clusters && h.hits[e]<=N && h.w[e]<=h.hits[e]*1.000005 &&
              h.v[e]<=h.w[e]*1.000005 && ess(h.w[e],h.v[e])<=h.hits[e]+1e-5,"invalid expert totals");
        hits+=h.hits[e]; w[c]+=h.w[e]; v[c]+=h.v[e]; mass+=h.w[e];
    }
    check(hits==N*top && mass>=N/8.-1 && mass<=N+1,"incomplete routed exposure");
    for(unsigned c=0;c<clusters;++c)
        check(std::abs(h.cw[c]-w[c])<1.e-9*(1+w[c]) &&
              std::abs(h.cv[c]-v[c])<1.e-9*(1+v[c]) && ess(h.cw[c],h.cv[c])>=0,"inconsistent cluster mass");
    for(unsigned c=0;c<=clusters;++c) {
        const unsigned n=c?inter:hidden; const float* p=s.gram.data()+(c?gu_size+(c-1)*dn_size:0);
        for(unsigned r=0;r<n;++r) {
            check(p[r*n+r]>=0,"negative moment diagonal");
            for(unsigned j=0;j<=r;++j)
                check(std::isfinite(p[r*n+j]) && p[r*n+j]==p[j*n+r],"invalid moment symmetry");
        }
    }
}
std::string stats_file(const std::string& dir,unsigned l) {
    return (fs::path(dir)/("layer_"+std::to_string(100+l).substr(1)+"_stats.bin")).string();
}
void StatsV2::save(const std::string& file) {
    h.committed=1;
    verify_stats(*this,h.layer,h.run);
    h.body_crc=crc32(gram.data(),h.payload);
    h.meta_crc=0; h.meta_crc=crc32(&h,sizeof h);
    check(!fs::exists(file),"stats file exists");
    std::ofstream os;
    os.exceptions(std::ios::badbit|std::ios::failbit);
    os.open(file,std::ios::binary);
    os.write(reinterpret_cast<const char*>(&h),sizeof h);
    os.write(reinterpret_cast<const char*>(gram.data()),h.payload); os.close();
}
void StatsV2::load(const std::string& file,unsigned l,const Run& run) {
    check(fs::file_size(file)==sizeof h+4*values,"stats length");
    std::ifstream in; in.exceptions(std::ios::badbit|std::ios::failbit);
    in.open(file,std::ios::binary); in.read(reinterpret_cast<char*>(&h),sizeof h);
    auto copy=h; copy.meta_crc=0;
    check(h.meta_crc==crc32(&copy,sizeof copy),"stats header CRC");
    gram.resize(values);
    in.read(reinterpret_cast<char*>(gram.data()),4*values);
    check(h.body_crc==crc32(gram.data(),4*values),"stats payload CRC");
    verify_stats(*this,l,run);
}
std::vector<uint8_t> assemble(const Candidates& packs,const IDs& tier) {
    auto out=prepare_layer(clusters,tier.data());
    const size_t shared=first_expert(clusters)-books_offset;
    for(unsigned b=2;b<=5;++b) {
        const auto& p=packs[b-2];
        check(p.size()==first_expert(clusters)+size_t(experts)*expert_bytes(b) &&
              std::memcmp(p.data()+books_offset,packs[0].data()+books_offset,shared)==0,"candidate book/basis mismatch");
    }
    std::memcpy(out.data()+books_offset,packs[0].data()+books_offset,shared);
    for(unsigned e=0;e<experts;++e) {
        const auto& p=packs[tier[e]];
        Expert src,dst;
        std::memcpy(&src,p.data()+e*sizeof src,sizeof src);
        std::memcpy(&dst,out.data()+e*sizeof dst,sizeof dst);
        check(src.tier==tier[e] && usable_entry(e,clusters,p.size(),src),"candidate body");
        dst.gu_cluster=src.gu_cluster; dst.down_cluster=src.down_cluster;
        std::memcpy(out.data()+e*sizeof dst,&dst,sizeof dst);
        std::memcpy(out.data()+dst.rel_offset,p.data()+src.rel_offset,expert_bytes(src.tier+2));
    }
    std::string error;
    if(!validate_layer(out.data(),out.size(),clusters,error)) throw std::runtime_error(error);
    return out;
}
} // namespace haro::mih5::fit

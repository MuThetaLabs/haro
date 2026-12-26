// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5_v3_fit.hpp"
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif
#include <chrono>
#include <cstdlib>
#include <set>
#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace haro::mih5 {
namespace fs=std::filesystem;
namespace {
unsigned number(const std::string& s) {
    unsigned n=0;
    auto r=std::from_chars(s.data(),s.data()+s.size(),n);
    if(r.ec!=std::errc{} || r.ptr!=s.data()+s.size() || !n) throw std::runtime_error("invalid number "+s);
    return n;
}
Options parse(int argc,char** argv) {
    Options o;
    bool profile=false,duplicate=false;
    std::set<std::string> seen;
    for(int i=1;i<argc;i+=2) {
        std::string arg=argv[i];
        if(i+1>=argc) throw std::runtime_error("missing value after "+arg);
        std::string val=argv[i+1];
        if(!seen.insert(arg).second) duplicate=true;
        if(arg=="--v2-both" && val=="1") o.v2_both=true;
        else if(arg=="--panel-fd") { const auto fd=number(val); fit::check(fd>=3 && fd<=0x7fffffff,"bad panel fd"); o.panel_fd=int(fd); }
        else if(arg=="--run-id") o.run_id=val;
        else if(arg=="--out-balanced") o.out_balanced=val;
        else if(arg=="--safetensors") o.input=val;
        else if(arg=="--calib") o.calib=val;
        else if(arg=="--out") o.output=val;
        else if(arg=="--expected-tokens") o.expected=number(val);
        else if(arg=="--k-clusters") o.k=number(val);
        else if(arg=="--hout-mode" && (val=="proxy" || val=="scaleinv"))
            o.mode=val=="proxy"?Hout::proxy:Hout::scaleinv;
        else if(arg=="--residual-bpw") {
            profile=true;
            if(val=="1.25") o.mean_b_x2=5;
            else if(val=="1.5") o.mean_b_x2=6;
            else if(val=="2" || val=="2.0") o.mean_b_x2=8;
            else throw std::runtime_error("unsupported residual budget");
        } else throw std::runtime_error("invalid option "+arg+" "+val);
    }
    if(o.v2_both) {
        fit::check(!duplicate && !profile && !o.out_balanced.empty() && o.panel_fd>=3 && o.k==8 &&
                   seen.count("--k-clusters") && o.expected==fit::N && o.mode==Hout::scaleinv,
                   "v2 requires K8, scaleinv, N=131072, paired outputs and a sealed panel");
        (void)fit::run_id(o.run_id);
    } else if(seen.count("--out-balanced") || seen.count("--run-id") || seen.count("--panel-fd"))
        throw std::runtime_error("use --v2-both 1 for streaming input");
    if(o.k==16 && !profile) o.mean_b_x2=8;
    if(o.input.empty() || o.calib.empty() || o.output.empty() || (o.k!=8 && o.k!=16))
        throw std::runtime_error("specify input, calibration, output and K=8 or 16");
    return o;
}
void validate(const std::string& path) {
    std::string error;
    if(!mih5_validate_file(path,error)) throw std::runtime_error(error);
}

using Clock=std::chrono::steady_clock;
struct Writer {
    std::string file;
    Header h{};
    std::array<Layer,layers> dir{};
    std::ofstream out;
    uint64_t pos=payload_offset;
    unsigned index=0;
    void put(const void* p,size_t n) { out.write(static_cast<const char*>(p),std::streamsize(n)); }
    void header() { out.seekp(0); put(&h,sizeof h); put(dir.data(),sizeof dir); }
    Writer(const fs::path& f,unsigned mid):file(f.string()) {
        h.k_clusters=8; h.hout_mode=Hout::scaleinv; h.calib_tokens=fit::N;
        h.total_bytes=file_bytes(8,uint64_t(layers)*experts*mid);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.open(f,std::ios::binary); header();
    }
    void append(const std::vector<uint8_t>& data) {
        fit::check(index<layers && pos<=h.total_bytes && data.size()==(h.total_bytes-payload_offset)/layers &&
                   data.size()<=h.total_bytes-pos,"unexpected tier quota length");
        dir[index]={pos,data.size(),crc32(data.data(),data.size()),index,{}};
        put(data.data(),data.size()); pos+=data.size(); ++index;
    }
    void finish() {
        fit::check(index==layers && pos==h.total_bytes,"incomplete dual pack");
        h.directory_crc=crc32(dir.data(),sizeof dir); h.header_crc=header_crc(h);
        header(); out.close();
    }
};
void pack_both(const Options& opt) {
    using namespace fit;
    const auto start=Clock::now();
    auto sec=[](Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); };
    const auto src=fs::absolute(opt.output).lexically_normal(), bal=fs::absolute(opt.out_balanced).lexically_normal();
    const auto dest=src.parent_path();
    check(dest==bal.parent_path() && src!=bal && !src.filename().empty() && !bal.filename().empty() &&
          src.extension()==".mih" && bal.extension()==".mih" && !fs::exists(dest),
          "choose distinct .mih names under one fresh output directory");
    const auto manifest_file=opt.calib+"/manifest.tsv";
    const auto plan=manifest(manifest_file,opt.input,opt.run_id);
    if(const char* original=std::getenv("HARO_MIH5_CALIB_MANIFEST"))
        check(manifest(original,opt.input,opt.run_id).text==plan.text,"calibration manifest changed");
    Mapping map(opt.panel_fd,true);
    std::ifstream binding(opt.calib+"/panel.id");
    std::string a;
    check(bool(std::getline(binding,a)) && a==map.identity && binding.peek()==EOF,"panel generation mismatch");
    std::array<uint32_t,layers> ids{};
    for(unsigned l=0;l<layers;++l) {
        StatsV2 s; s.load(stats_file(opt.calib,l),l,plan.id); ids[l]=s.h.meta_crc;
        const Panel& panel=map.data[l];
        HeaderV2 h; h.down=s.h.down;
        for(unsigned j=0;j<pilot;++j) {
            add_route(h,panel.ids[j],panel.gates[j]);
            for(float x:panel.x[j]) check(std::isfinite(x),"nonfinite pilot");
        }
        unsigned locks=0;
        for(unsigned j=0;j<experts;++j) {
            check(h.hits[j]<=s.h.hits[j] && h.w[j]<=s.h.w[j]+1.e-8 && h.v[j]<=s.h.v[j]+1.e-8,
                  "panel exceeds full support");
            locks+=weak(s.h.hits[j],s.h.w[j],s.h.v[j],h.hits[j],h.w[j],h.v[j]);
        }
        check(locks<=128,"infeasible exposure floor, recollect calibration");
    }
    Source source(opt.input);
    const fs::path tmp=dest.string()+".pending-"+opt.run_id;
    check(fs::create_directory(tmp),"output generation already exists");
    Writer pro(tmp/src.filename(),4),balanced(tmp/bal.filename(),3);
    std::ofstream log;
    log.exceptions(std::ios::badbit|std::ios::failbit);
    log.open(tmp/"routed_delta_v2.tsv"); log.precision(17);
    log<<"layer\texpert\thits\tess\tpilot_hits\tpilot_ess\tmissing\tlock\tenergy\tB2\tB3\tB4\tB5\tpro_B\tbalanced_B\n";
    for(unsigned l=0;l<layers;++l) {
        const auto t=Clock::now();
        StatsV2 s; s.load(stats_file(opt.calib,l),l,plan.id);
        check(s.h.meta_crc==ids[l],"sidecar changed");
        const auto gu=source.family(l,false),dn=source.family(l,true);
        const auto t1=Clock::now();
        Candidates p; candidates(s,gu.data(),dn.data(),p);
        const auto t2=Clock::now();
        const auto score=measure(s,map.data[l],gu.data(),dn.data(),p);
        const auto t3=Clock::now();
        const IDs high=assign_layer_v2(score.costs,score.lock,4),mid=assign_layer_v2(score.costs,score.lock,3);
        const auto t4=Clock::now();
        const auto& h=score.sample;
        unsigned locks=0;
        for(unsigned e=0;e<experts;++e) {
            locks+=score.lock[e];
            log<<l<<'\t'<<e<<'\t'<<s.h.hits[e]<<'\t'<<ess(s.h.w[e],s.h.v[e])<<'\t'<<h.hits[e]
               <<'\t'<<ess(h.w[e],h.v[e])<<'\t'<<(h.hits[e]==0)<<'\t'<<score.lock[e]<<'\t'<<score.energy[e];
            for(auto x:score.costs[e]) log<<'\t'<<x;
            log<<'\t'<<int(high[e]+2)<<'\t'<<int(mid[e]+2)<<'\n';
        }
        pro.append(assemble(p,high)); balanced.append(assemble(p,mid));
        std::fprintf(stderr,"routed_delta_v2 layer=%u locked=%u io_s=%.4f encode_s=%.4f score_s=%.4f cut_s=%.6f write_s=%.4f total_s=%.4f\n",
                     l,locks,sec(t)-sec(t1),sec(t1)-sec(t2),sec(t2)-sec(t3),sec(t3)-sec(t4),sec(t4),sec(t));
    }
    log.close(); pro.finish(); balanced.finish();
    const auto both=Clock::now();
    validate(pro.file); validate(balanced.file);
    publish(tmp.string(),dest.string());
    std::printf("routed_delta_v2 run=%s pro=%llu balanced=%llu validate_s=%.4f elapsed_s=%.4f\n",
        opt.run_id.c_str(),static_cast<unsigned long long>(pro.pos),static_cast<unsigned long long>(balanced.pos),
        sec(both),sec(start));
}

struct V3Options {
    Options input;
    v3::Config config;
    unsigned seconds=900,gib=88;
};
V3Options parse_v3(int argc,char** argv) {
    using fit::check;
    V3Options v;
    auto& o=v.input;
    auto& cfg=v.config;
    std::set<std::string> seen;
    for(int i=1;i<argc;i+=2) {
        const std::string arg=argv[i];
        check(i+1<argc && seen.insert(arg).second,"missing or duplicate v3 option");
        const std::string val=argv[i+1];
        auto natural=[&]{return val=="0"?0u:number(val);};
        if(arg=="--safetensors") o.input=val;
        else if(arg=="--calib") o.calib=val;
        else if(arg=="--out-dir") o.output=val;
        else if(arg=="--run-id") o.run_id=val;
        else if(arg=="--panel-fd") {
            const unsigned n=number(val);
            check(n>=3 && n<=INT32_MAX,"invalid panel fd");
            o.panel_fd=int(n);
        } else if(arg=="--k-clusters") o.k=number(val);
        else if(arg=="--expected-tokens") o.expected=number(val);
        else if(arg=="--hout-mode" && val=="scaleinv") o.mode=Hout::scaleinv;
        else if(arg=="--v3-all" && val=="1") continue;
        else if(arg=="--allocation" && (val=="fixed" || val=="global")) cfg.global=val=="global";
        else if(arg=="--layer-weight" && (val=="unit" || val=="energy-q12")) cfg.energy=val!="unit";
        else if(arg=="--subspace" && val=="frozen") continue;
        else if(arg=="--seed" && val=="0") continue;
        else if(arg=="--edge-floor" && (val=="0" || val=="1")) cfg.edge=val=="1";
        else if(arg=="--min-b") cfg.minimum=number(val);
        else if(arg=="--traffic-pct") cfg.traffic_pct=natural();
        else if(arg=="--gsq-sweeps") cfg.sweeps=natural();
        else if(arg=="--max-seconds") v.seconds=natural();
        else if(arg=="--max-device-gib") v.gib=natural();
        else throw std::runtime_error("unsupported v3 option or value for "+arg);
    }
    check(seen.count("--v3-all") && !o.input.empty() && !o.output.empty() && !o.calib.empty() &&
          o.k==8 && seen.count("--k-clusters") && o.expected==fit::N && o.mode==Hout::scaleinv &&
          o.panel_fd>=3 && cfg.sweeps<=2 && cfg.minimum>=2 && cfg.minimum<=5 &&
          cfg.traffic_pct<=1000 && v.gib<=88 && v.seconds<=900,"invalid v3 geometry or policy");
    (void)fit::run_id(o.run_id);
    return v;
}

void sync_path(const fs::path& f) {
#ifdef __linux__
    const int fd=::open(f.c_str(),O_RDONLY|O_CLOEXEC);
    fit::check(fd>=0,"cannot open for sync");
    const int rc=::fsync(fd),closed=::close(fd);
    fit::check(!rc && !closed,"cannot sync generation");
#else
    (void)f; // Mapping and publish reject non-Linux packing.
#endif
}

void write_profile(const fs::path& file,const v3::Layout& layout,
                   const std::vector<fit::Candidates>& slabs) {
    Header h{};
    h.k_clusters=8;h.hout_mode=Hout::scaleinv;h.calib_tokens=fit::N;
    h.total_bytes=layout.offsets.back();
    std::array<Layer,layers> dir{};
    std::ofstream f;
    f.exceptions(std::ios::failbit|std::ios::badbit);
    f.open(file,std::ios::binary);
    auto put=[&](const void* p,size_t n) {f.write(static_cast<const char*>(p),std::streamsize(n));};
    auto emit=[&]{f.seekp(0);put(&h,sizeof h);put(dir.data(),sizeof dir);};
    emit();
    for(unsigned l=0;l<layers;++l) {
        const auto data=fit::assemble(slabs[l],layout.tiers[l]);
        const auto start=layout.offsets[l];
        fit::check(uint64_t(f.tellp())==start && data.size()==layout.offsets[l+1]-start,"layer extent mismatch");
        // assemble validates every record, scale, tier, relative cursor and terminal offset.
        dir[l]={start,data.size(),crc32(data.data(),data.size()),l,{}};
        put(data.data(),data.size());
    }
    fit::check(uint64_t(f.tellp())==h.total_bytes,"incorrect terminal cursor");
    h.directory_crc=crc32(dir.data(),sizeof dir);
    h.header_crc=header_crc(h);
    emit(); f.close();
    fit::check(fs::file_size(file)==h.total_bytes,"incorrect file size");
    sync_path(file);
}

void pack_all(const V3Options& v) {
    using namespace fit;
    const auto start=Clock::now();
    auto elapsed=[&]{return std::chrono::duration<double>(Clock::now()-start).count();};
    auto gate=[&]{check(!v.seconds || elapsed()<=v.seconds,"v3 pack time exceeded");};
    const auto& o=v.input;
    const auto dest=fs::absolute(o.output).lexically_normal();
    check(!dest.filename().empty() && !fs::exists(dest) && fs::is_directory(dest.parent_path()),
          "select one fresh output directory under an existing private parent");
    const auto manifest_file=o.calib+"/manifest.tsv";
    const auto plan=manifest(manifest_file,o.input,o.run_id);
    if(const char* original=std::getenv("HARO_MIH5_CALIB_MANIFEST"))
        check(manifest(original,o.input,o.run_id).text==plan.text,"calibration manifest changed");
    Mapping map(o.panel_fd,true);
    std::ifstream binding(o.calib+"/panel.id");
    std::string id;
    check(bool(std::getline(binding,id)) && map.identity==id && binding.peek()==EOF,"panel generation mismatch");
    std::array<uint32_t,layers> ids{};
    std::vector<v3::Row> rows(v3::count);
    for(unsigned l=0;l<layers;++l) {
        StatsV2 s; s.load(stats_file(o.calib,l),l,plan.id); ids[l]=s.h.meta_crc;
        const Panel& panel=map.data[l];
        HeaderV2 h; h.down=s.h.down;
        for(unsigned t=0;t<pilot;++t) {
            add_route(h,panel.ids[t],panel.gates[t]);
            for(float x:panel.x[t]) check(std::isfinite(x),"nonfinite pilot");
        }
        for(unsigned e=0;e<experts;++e) {
            check(h.hits[e]<=s.h.hits[e] && h.w[e]<=s.h.w[e]+1.e-8 && h.v[e]<=s.h.v[e]+1.e-8,
                  "panel exceeds full support");
            auto& r=rows[l*experts+e];
            r.hits=s.h.hits[e];r.pilot_hits=h.hits[e];
            r.ess=ess(s.h.w[e],s.h.v[e]);r.pilot_ess=ess(h.w[e],h.v[e]);
            r.reasons=uint8_t((r.hits<128)|((r.ess<64)<<1)|((r.pilot_hits<8)<<2)|((r.pilot_ess<4)<<3));
        }
    }
    Source source(o.input);
    const fs::path tmp=dest.string()+".pending-"+o.run_id;
    check(fs::create_directory(tmp),"v3 generation already exists");
    fs::permissions(tmp,fs::perms::owner_all,fs::perm_options::replace);
    std::ofstream events;
    events.exceptions(std::ios::failbit|std::ios::badbit);
    events.open(tmp/"sweeps.tsv");events.precision(17);
    events<<"layer\tfamily\tB\tpass\trows\taccepted\tretained\tbefore\tafter\n";
    v3::device_budget(uint64_t(v.gib)<<30);
    std::vector<Candidates> slabs(layers);
    double ms[4]{};
    const auto fitting=elapsed();
    for(unsigned l=0;l<layers;++l) {
        gate();
        StatsV2 s;s.load(stats_file(o.calib,l),l,plan.id);
        check(s.h.meta_crc==ids[l],"calibration sidecar changed");
        const auto gu=source.family(l,false),dn=source.family(l,true);
        Candidates trial;
        Measured seed,final;
        v3::Refinement info;
        auto* layer=rows.data()+l*experts;
        v3::fit_layer(s,map.data[l],gu.data(),dn.data(),v.config.sweeps,slabs[l],trial,seed,final,info);
        for(unsigned e=0;e<experts;++e) {
            check(seed.lock[e]==bool(layer[e].reasons),"pilot exposure mismatch");
            layer[e].energy=seed.energy[e];
            layer[e].original=layer[e].accepted=seed.costs[e];
        }
        if(v.config.sweeps) {
            v3::rollback(trial,slabs[l],seed,final,layer);
            slabs[l].swap(trial);
        }
        for(unsigned j=0;j<4;++j) {
            ms[j]+=info.ms[j];
            for(unsigned d=0;d<2;++d) for(unsigned pass=0;pass<v.config.sweeps;++pass) {
                const auto& q=info.stats[d][j][pass];
                if(q.rows) events<<l<<'\t'<<d<<'\t'<<j+2<<'\t'<<pass+1<<'\t'<<q.rows<<'\t'<<q.changed
                                 <<'\t'<<q.rolled<<'\t'<<q.before<<'\t'<<q.after<<'\n';
            }
        }
        const double time=elapsed();
        std::fprintf(stderr,"v3 layer=%u seed_ms=%.3f score_ms=%.3f gsq_ms=%.3f recheck_ms=%.3f elapsed_s=%.3f peak=%llu\n",
            l,info.ms[0],info.ms[1],info.ms[2],info.ms[3],time,(unsigned long long)v3::device_peak());
        if(l==3) std::fprintf(stderr,"v3 four_layer_projected_fit_s=%.3f\n",(time-fitting)*10.);
    }
    events.close();
    const double solved_at=elapsed();
    std::array<v3::Solution,3> plans;
    std::array<v3::Layout,3> extents;
    std::array<fs::path,3> paths;
    for(unsigned j=0;j<3;++j) {
        const auto& profile=v3::profiles[j];
        plans[j]=v3::allocate(rows,profile,v.config);
        extents[j]=v3::layout(plans[j],profile);
        // An at-most optimum can leave slack. Never pad or mislabel an undersized pack.
        check(extents[j].offsets.back()==profile.bytes,"exact profile size not attained");
        paths[j]=tmp/(std::string("Mih50-v3-")+profile.name+".mih");
    }
    const double write_at=elapsed();
    for(unsigned j=0;j<3;++j) {gate();write_profile(paths[j],extents[j],slabs);}
    slabs.clear();
    const double validation=elapsed();
    std::array<Reader,3> readers;
    for(unsigned j=0;j<3;++j) {
        gate();
        std::string err;
        if(!readers[j].open(paths[j].string(),err)) throw std::runtime_error(err);
    }
    const double replay=elapsed();
    std::ofstream mixed;
    mixed.exceptions(std::ios::badbit|std::ios::failbit);
    mixed.open(tmp/"mixed_fit.tsv");mixed.precision(17);
    mixed<<"layer\tdomain\trows\tref_energy\tpro_sse\tbalanced_sse\tlite_sse\n";
    for(unsigned l=0;l<layers;++l) {
        gate();
        const auto gu=source.family(l,false),dn=source.family(l,true);
        const auto q=v3::mixed(map.data[l],gu.data(),dn.data(),readers,l);
        for(unsigned d=0;d<domains;++d) {
            mixed<<l<<'\t'<<d<<'\t'<<domain_size(d)/8;
            for(auto value:q[d]) mixed<<'\t'<<value;
            mixed<<'\n';
        }
    }
    mixed.close();
    for(auto& reader:readers) reader.close();
    std::ofstream log,report;
    log.exceptions(std::ios::badbit|std::ios::failbit);
    log.open(tmp/"routed_delta_v3.tsv"); log.precision(17);
    log<<"layer\texpert\thits\tess\tpilot_hits\tpilot_ess\tlock_mask\tenergy"
         "\tseed2\tseed3\tseed4\tseed5\taccepted2\taccepted3\taccepted4\taccepted5\trevert_mask";
    for(auto& p:v3::profiles) log<<'\t'<<p.name<<"_B\t"<<p.name<<"_price\t"<<p.name<<"_bytes";
    log<<'\n';
    for(unsigned i=0;i<rows.size();++i) {
        const auto& r=rows[i];
        log<<i/experts<<'\t'<<i%experts<<'\t'<<r.hits<<'\t'<<r.ess<<'\t'<<r.pilot_hits<<'\t'
           <<r.pilot_ess<<'\t'<<unsigned(r.reasons)<<'\t'<<r.energy;
        for(auto t:r.original) log<<'\t'<<t;
        for(auto t:r.accepted) log<<'\t'<<t;
        log<<'\t'<<unsigned(r.reverted);
        for(auto& p:plans) log<<'\t'<<unsigned(p.width[i])<<'\t'<<p.price<<'\t'<<expert_bytes(p.width[i]);
        log<<'\n';
    }
    log.close();
    report.exceptions(std::ios::badbit|std::ios::failbit);
    report.open(tmp/"fit.json");report.precision(17);
    report<<"{\"run\":\""<<o.run_id<<"\",\"sweeps\":"<<v.config.sweeps<<",\"global\":"<<v.config.global
          <<",\"energy_q12\":"<<v.config.energy<<",\"edge_floor\":"<<v.config.edge
          <<",\"min_b\":"<<v.config.minimum<<",\"traffic_pct\":"<<v.config.traffic_pct
          <<",\"allocator_peak\":"<<v3::device_peak()<<",\"device_stage_ms\":["
          <<ms[0]<<','<<ms[1]<<','<<ms[2]<<','<<ms[3]<<"],\"fit_s\":"<<solved_at-fitting
          <<",\"solve_s\":"<<write_at-solved_at<<",\"assemble_s\":"<<validation-write_at
          <<",\"validate_s\":"<<replay-validation<<",\"mixed_fit_and_log_s\":"<<elapsed()-replay<<",\"plans\":[";
    for(unsigned j=0;j<3;++j) {
        const auto& p=plans[j];
        report<<(j?",":"")<<"{\"units\":"<<p.units<<",\"bytes\":"<<extents[j].offsets.back()
              <<",\"ticks\":"<<p.ticks<<",\"price\":"<<p.price<<",\"traffic\":"<<p.traffic
              <<",\"fixed_traffic\":"<<p.fixed_traffic<<'}';
    }
    report<<"]}\n";report.close();
    for(const auto* name:{"fit.json","sweeps.tsv","routed_delta_v3.tsv","mixed_fit.tsv"}) sync_path(tmp/name);
    sync_path(tmp);
    gate();
    publish(tmp.string(),dest.string());
    sync_path(dest.parent_path());
    std::printf("routed_delta_v3 elapsed_s=%.4f\n",elapsed());
}

void pack(const Options& opt) {
    const std::string temp=opt.output+".partial";
    if(fs::exists(temp) || fs::exists(opt.output)) throw std::runtime_error("output already exists");
    Header hdr;
    hdr.k_clusters=opt.k; hdr.hout_mode=opt.mode;
    hdr.total_bytes=file_bytes(opt.k,uint64_t(layers)*experts*opt.mean_b_x2/2);
    Source source(opt.input);
    std::vector<double> scores(layers*experts);
    std::array<uint32_t,layers> capture_id{};
    for(unsigned l=0;l<layers;++l) {
        Calibration cal;
        cal.load(calib_path(opt.calib,l),l);
        if(!l) hdr.calib_tokens=cal.tokens;
        if(cal.tokens!=hdr.calib_tokens || (opt.expected && cal.tokens!=opt.expected))
            throw std::runtime_error("inconsistent calibration row count");
        capture_id[l]=cal.verified_crc;
        std::vector<uint16_t> gu;
        if(opt.mode==Hout::scaleinv) gu=source.family(l,false);
        auto dn=source.family(l,true);
        score_layer(cal,opt.mode,gu.data(),dn.data(),scores.data()+l*experts);
        std::fprintf(stderr,"MIH5 score %u/%u (%u tokens)\n",l+1,layers,cal.tokens);
    }
    const auto tiers=assign_tiers(scores,opt.mean_b_x2);
    Layer dir[layers]{};
    std::ofstream out(temp,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    auto write=[&](const void* src,size_t n){out.write(static_cast<const char*>(src),n);};
    write(&hdr,sizeof hdr); write(dir,sizeof dir);
    uint64_t pos=payload_offset;
    for(unsigned l=0;l<layers;++l) {
        Calibration cal;
        cal.load(calib_path(opt.calib,l),l);
        if(cal.tokens!=hdr.calib_tokens || cal.verified_crc!=capture_id[l])
            throw std::runtime_error("calibration changed between passes");
        auto bytes=prepare_layer(opt.k,tiers.data()+l*experts);
        for(bool down:{false,true}) {
            auto w=source.family(l,down);
            encode_family(cal,l,opt.k,down,w.data(),bytes);
        }
        std::string error;
        if(!validate_layer(bytes.data(),bytes.size(),opt.k,error)) throw std::runtime_error(error);
        dir[l]={pos,bytes.size(),crc32(bytes.data(),bytes.size()),l,{}};
        write(bytes.data(),bytes.size());
        pos+=bytes.size();
        std::fprintf(stderr,"MIH5 pack %u/%u (%zu bytes)\n",l+1,layers,bytes.size());
    }
    if(pos!=hdr.total_bytes) throw std::runtime_error("tier allocation length mismatch");
    hdr.directory_crc=crc32(dir,sizeof dir);
    hdr.header_crc=header_crc(hdr);
    out.seekp(0);
    write(&hdr,sizeof hdr); write(dir,sizeof dir);
    out.close();
    validate(temp);
    if(fs::exists(opt.output)) throw std::runtime_error("output appeared while packing");
    fs::rename(temp,opt.output);
    std::printf("MIH5 validated bytes=%llu K=%u tokens=%u\n",
                static_cast<unsigned long long>(pos),opt.k,hdr.calib_tokens);
}
} // namespace
} // namespace haro::mih5

int main(int argc,char** argv) {
    using namespace haro::mih5;
    try {
        bool v3_mode=false;
        for(int i=1;i<argc;i+=2) v3_mode|=std::string(argv[i])=="--v3-all";
        if(v3_mode) {
            pack_all(parse_v3(argc,argv));
        } else if(argc==2 && std::string(argv[1])=="--help") {
            std::puts("mih5-pack --safetensors DIR --calib DIR --out FILE [--k-clusters 8|16] "
                      "[--hout-mode proxy|scaleinv] [--residual-bpw 1.25|1.5|2.0] [--expected-tokens T]\n"
                      "mih5-pack --v2-both 1 --safetensors DIR --calib STATS --panel-fd FD --run-id HEX "
                      "--k-clusters 8 --expected-tokens 131072 --hout-mode scaleinv --out NEW/Pro.mih "
                      "--out-balanced NEW/Balanced.mih\n"
                      "mih5-pack --v3-all 1 --safetensors DIR --calib STATS --panel-fd FD --run-id HEX "
                      "--k-clusters 8 --expected-tokens 131072 --hout-mode scaleinv --out-dir NEW/packs "
                      "[--allocation fixed|global] [--gsq-sweeps 0|1|2]\nmih5-pack --validate FILE");
        } else if(argc==3 && std::string(argv[1])=="--validate") {
            validate(argv[2]); std::puts("MIH5 validated");
        } else {
            const auto opt=parse(argc,argv);
            if(opt.v2_both) pack_both(opt); else pack(opt);
        }
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"mih5-pack: %s\n",e.what());
        return 1;
    }
}

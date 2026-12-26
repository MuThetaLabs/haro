// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace haro::mih5 {
namespace {
struct Temp {
    cublasHandle_t blas=nullptr;
    float* gram=nullptr;
    ~Temp() {
        if(blas) cublasDestroy(blas);
        if(gram) cudaFree(gram);
    }
};
void ck(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void blas_check(cublasStatus_t rc) {
    if(rc!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("calibration cuBLAS failure");
}
} // namespace

// Dedicated offline, single-process calibration sessions only. A fresh directory
// prevents a partial or stale capture from joining the next model's observations.
bool capture(const char* dir,int64_t layer,int64_t count,int64_t width,int64_t n_expert,
             int64_t n_layer,const float* x,const float* logits,void* stream,std::string& err) {
    static std::mutex lock;
    static bool started=false,poisoned=false,seen[layers]{};
    std::lock_guard<std::mutex> guard(lock);
    try {
        if(poisoned || layer<0 || layer>=layers || count<=0 || count>(1<<20) ||
           width!=hidden || n_expert!=experts || n_layer!=layers || !x || !logits)
            throw std::runtime_error("invalid capture geometry or failed session");
        auto cs=static_cast<cudaStream_t>(stream);
        cudaStreamCaptureStatus status;
        ck(cudaStreamIsCapturing(cs,&status));
        if(status!=cudaStreamCaptureStatusNone) throw std::runtime_error("graph capture is unsupported");
        if(!started) {
            std::filesystem::create_directories(dir);
            for(unsigned l=0;l<layers;++l)
                if(std::filesystem::exists(calib_path(dir,l))) throw std::runtime_error("use a fresh capture directory");
            started=true;
        }
        const auto path=calib_path(dir,unsigned(layer));
        Calibration cal;
        if(seen[layer]) cal.load(path,unsigned(layer));
        std::vector<float> hx(count*hidden),hl(count*experts),xtx(hidden*hidden);
        Temp tmp;
        ck(cudaMalloc(reinterpret_cast<void**>(&tmp.gram),xtx.size()*sizeof(float)));
        blas_check(cublasCreate(&tmp.blas));
        blas_check(cublasSetStream(tmp.blas,cs));
        blas_check(cublasSetMathMode(tmp.blas,CUBLAS_PEDANTIC_MATH));
        const float one=1,zero=0;
        // Row-major [T,H] is column-major [H,T]. The result is symmetric.
        blas_check(cublasSgemm(tmp.blas,CUBLAS_OP_N,CUBLAS_OP_T,hidden,hidden,int(count),
                              &one,x,hidden,x,hidden,&zero,tmp.gram,hidden));
        ck(cudaMemcpyAsync(xtx.data(),tmp.gram,xtx.size()*sizeof(float),cudaMemcpyDeviceToHost,cs));
        ck(cudaMemcpyAsync(hx.data(),x,hx.size()*sizeof(float),cudaMemcpyDeviceToHost,cs));
        ck(cudaMemcpyAsync(hl.data(),logits,hl.size()*sizeof(float),cudaMemcpyDeviceToHost,cs));
        ck(cudaStreamSynchronize(cs));
        cal.append(hx.data(),hl.data(),uint32_t(count),xtx.data());
        cal.save(path,unsigned(layer));
        seen[layer]=true;
        return true;
    } catch(const std::exception& e) {
        poisoned=true;
        err=std::string("MIH5 capture: ")+e.what();
        return false;
    }
}
} // namespace haro::mih5

#include "haro/artifact/mih5_stats.hpp"
#include <charconv>
#include <fstream>
#include <cstdlib>
#include <chrono>
namespace haro::mih5::fit {
namespace {
struct Session {
    Manifest plan;
    std::unique_ptr<Mapping> map;
    std::unique_ptr<Observer> observer;
    std::string dir,temp;
    uint32_t next=0,cursor[layers]{};
    bool active=false,poisoned=false,done=false;
};
Session state;
std::string env(const char* name) {
    const auto* p=std::getenv(name);
    check(p && *p,"missing MIH5 calibration setting"); return p;
}
template<class F> bool protect(std::string& err,F action) {
    try {
        check(!state.poisoned && !state.done,"closed calibration");
        action(); return true;
    } catch(const std::exception& e) {
        state.poisoned=true;
        state.observer.reset(); state.map.reset();
        err=std::string("MIH5 calibration: ")+e.what(); return false;
    }
}
}
bool enabled() {
    static const bool v2=std::getenv("HARO_MIH5_CALIB_V2")!=nullptr;
    return v2;
}
bool begin_run(std::string& err) {
    return protect(err,[] {
        check(enabled() && !state.map && !std::getenv("HARO_MIH5_CALIB_DUMP"),"conflicting capture");
        for(const char* key:{"HARO_DBG_ROUTE_OVERRIDE","HARO_DBG_FEAT","HARO_LORA","HARO_NAN_INJECT",
                             "HARO_KVA_CAPTURE","HARO_KVA_REPLAY","HARO_MOE_ROUTE_OVERRIDE"})
            check(!std::getenv(key),"calibration route or input override");
        check(env("HARO_WINDOW_WARM")=="0" && env("HARO_PREFILL_CPU_SHARE")=="0" &&
              env("HARO_PREFILL_LAYER_MAJOR")=="0","disable warmup, CPU share and layer-major auto");
        const auto src=env("HARO_MIH5_CALIB_SOURCE"),run=env("HARO_MIH5_CALIB_RUN_ID");
        state.plan=manifest(env("HARO_MIH5_CALIB_MANIFEST"),src,run);
        const auto desc=env("HARO_MIH5_CALIB_PANEL_FD");
        int fd=-1;
        auto result=std::from_chars(desc.data(),desc.data()+desc.size(),fd);
        check(result.ec==std::errc{} && result.ptr==desc.data()+desc.size(),"invalid panel fd");
        state.map=std::make_unique<Mapping>(fd,false);
        state.dir=env("HARO_MIH5_CALIB_V2");
        state.temp=state.dir+".pending-"+run;
        check(!std::filesystem::exists(state.dir) && std::filesystem::create_directory(state.temp),
              "calibration requires fresh output");
        Source source(src);
        state.observer=make_observer(source,state.map->data,state.plan.id);
    });
}
bool begin_request(int64_t rows,int64_t visual,std::string& err) {
    return protect(err,[=] {
        check(state.observer && !state.active && state.next<state.plan.docs.size(),"extra request");
        const auto doc=state.plan.docs[state.next];
        check(rows==doc.rows && visual==doc.visual,"document length or vision span mismatch");
        for(auto& j:state.cursor) j=0;
        state.active=true;
    });
}
bool observe(int64_t l,int64_t pos,int64_t n,const float* x,const float* logits,
             const int32_t* ids,const float* gates,void* stream,std::string& err) {
    return protect(err,[=] {
        check(state.active && l>=0 && l<layers && n>0 && n<=chunk &&
              pos==state.cursor[l],"noncontiguous layer span");
        const auto doc=state.plan.docs[state.next];
        check(pos+n<=doc.rows,"request overflow");
        cudaStreamCaptureStatus status;
        ck(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream),&status));
        check(status==cudaStreamCaptureStatusNone,"calibration graph capture");
        state.observer->collect(unsigned(l),doc.domain,unsigned(n),x,logits,ids,gates,stream);
        state.cursor[l]+=uint32_t(n);
    });
}
bool end_request(std::string& err) {
    return protect(err,[] {
        check(state.active,"missing calibration request");
        for(auto j:state.cursor) check(j==state.plan.docs[state.next].rows,"incomplete layer");
        state.active=false; ++state.next;
    });
}
bool finish_run(std::string& err) {
    return protect(err,[] {
        check(state.observer && !state.active && state.next==state.plan.docs.size(),"incomplete calibration");
        for(unsigned l=0;l<layers;++l) {
            auto s=state.observer->finish(l);
            const auto file=stats_file(state.temp,l);
            s.save(file);
            s.load(file,l,state.plan.id);
            std::fprintf(stderr,"M5STAT2 layer=%u rows=%u chunks=%u",l,s.h.rows,s.h.chunks);
            for(unsigned c=0;c<clusters;++c)
                std::fprintf(stderr," c%u_W=%.17g c%u_ESS=%.17g",c,s.h.cw[c],c,ess(s.h.cw[c],s.h.cv[c]));
            std::fputc('\n',stderr);
        }
        std::ofstream os;
        os.exceptions(std::ios::badbit|std::ios::failbit);
        os.open(state.temp+"/manifest.tsv",std::ios::binary); os<<state.plan.text; os.close();
        os.open(state.temp+"/panel.id",std::ios::binary); os<<state.map->identity<<'\n'; os.close();
        state.observer.reset(); state.map.reset();
        publish(state.temp,state.dir);
        state.done=true;
    });
}
} // namespace haro::mih5::fit

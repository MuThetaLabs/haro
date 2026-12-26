// SPDX-License-Identifier: Apache-2.0
#include "haro/core/mih7_ordinary.hpp"
#include "haro/artifact/mih5.hpp"
#include <cuda_runtime.h>
#include <cstdio>
namespace haro::core {
using haro::mih7::U;
namespace oo=mih7::ordinary;
namespace ko=kernels::mih7;
namespace {
using namespace haro::mih7;
bool vector_fp32(const oo::Slot& a){
    return a.layout==oo::gamma || a.layout==oo::log_a || a.layout==oo::history ||
           a.layout==oo::heads || a.name.find("ssm_norm.weight")!=std::string::npos;
}
size_t allocated(const oo::Slot& a){
    if(a.projection)return size_t(data_bytes(a.spec));
    return size_t(a.spec.rows*a.spec.cols)*(vector_fp32(a)?4:2);
}
std::vector<uint8_t> vector_data(const oo::Slot& a,const uint8_t* src){
    const auto& s=a.spec;
    std::vector<uint8_t> data(allocated(a));
    for(U j=0;j<s.rows*s.cols;j++){
        U i=oo::source_row(a.layout,j/s.cols)*U(s.cols)+j%s.cols;
        if(a.layout==oo::log_a || a.layout==oo::heads)i=oo::head(j);
        U bits=0;
        if(s.fmt==2){std::memcpy(&bits,src+i*2,2);bits<<=16;}
        else std::memcpy(&bits,src+i*4,4);
        float x;std::memcpy(&x,&bits,4);
        oo::require(std::isfinite(x),"nonfinite ordinary vector");
        if(a.layout==oo::gamma)x+=1.f;
        if(a.layout==oo::log_a)x=-std::exp(x);
        if(vector_fp32(a)){
            oo::require(std::isfinite(x),"nonfinite ordinary conversion");
            std::memcpy(data.data()+4*j,&x,4);
        }else{
            uint16_t word=a.layout==oo::conv?mih5::to_half(x):uint16_t((bits+32767+((bits>>16)&1))>>16);
            U mask=a.layout==oo::conv?0x7c00:0x7f80;
            oo::require((word&mask)!=mask,"ordinary half overflow");
            std::memcpy(data.data()+2*j,&word,2);
        }
    }
    return data;
}
size_t aligned7(size_t n){return (n+255)&~size_t(255);}
}
Ordinary7::~Ordinary7(){if(slab_)cudaFree(slab_);}
bool Ordinary7::open(const char* manifest,bool approx,std::string& err){
    try{
        oo::require(!slab_ && manifest && *manifest && !path_.empty(),"expected MIH7 manifest and overlay");
        std::vector<bool> external;
        registry=mih7::read_manifest(manifest,&external);
        if(!image.open(path_,registry,err))return false;
        const auto& dir=image.directory();
        slots_=oo::slots(dir,external);
        identity=registry.revision+"-";
        for(size_t i=0;i<external.size();i+=4){
            unsigned bits=0;
            for(unsigned b=0;b<4 && i+b<external.size();b++)bits|=unsigned(external[i+b])<<b;
            identity+="0123456789abcdef"[bits];
        }
        int dev,sms;
        oo::require(cudaGetDevice(&dev)==cudaSuccess &&
                    cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev)==cudaSuccess &&
                    sms>0,"device geometry");
        // Each projector uses a 32-row stripe, regardless of total prompt
        // length. Reserve HC gate outputs, plus one uncaptured output mixer.
        constexpr size_t decoded=ko::work7+ko::stripe7*ko::stride7+8192+256;
        constexpr size_t workspace=(decoded+ko::work7)*sizeof(float)+256;
        size_t bytes=workspace;
        for(const auto& a:slots_){
            size_t need=aligned7(allocated(a));
            oo::require(need<=SIZE_MAX-bytes,"ordinary size overflow");bytes+=need;
        }
        oo::require(cudaMalloc(reinterpret_cast<void**>(&slab_),bytes)==cudaSuccess,"ordinary allocation");
        decode=reinterpret_cast<float*>(slab_);
        prompt=decode+decoded;fault=reinterpret_cast<unsigned*>(prompt+ko::work7);
        oo::require(cudaMemset(fault,0,64)==cudaSuccess,"ordinary latch");
        auto* dest=slab_+workspace;
        unsigned c2count=0;
        for(const auto& a:slots_){
            const auto& s=a.spec;
            const auto& source=dir.ordinary[a.ordinal];
            auto* p=image.data()+source.data.offset;
            std::vector<uint8_t> tmp;
            if(!a.projection)tmp=vector_data(a,p);
            else if(a.layout!=oo::same)tmp=oo::arrange(a,source,p);
            const size_t n=allocated(a);
            oo::require(tmp.empty() || tmp.size()==n,"ordinary reblock");
            oo::require(cudaMemcpy(dest,tmp.empty()?p:tmp.data(),n,cudaMemcpyHostToDevice)==cudaSuccess,
                        "ordinary upload");
            ko::Matrix mat{dest,n,U(s.rows),U(s.cols),s.k,s.flags};
            ko::Linear op{mat,s.fmt,U(sms),approx,a.layout==oo::columns && s.fmt>=6,
                          a.layout==oo::heads && bool(s.flags&2)};
            weights_.emplace(a.name,Projection7{op,this});
            c2count+=s.fmt==1;
            dest+=aligned7(n);
        }
        oo::require(dest==slab_+bytes && cudaStreamSynchronize(nullptr)==cudaSuccess,"ordinary publication");
        std::fprintf(stderr,"MIH7 ordinary inline=%zu C2=%u external=%zu bytes=%zu scratch=%zu mode=%s\n",
                     weights_.size(),c2count,size_t(std::count(external.begin(),external.end(),true)),
                     bytes-workspace,workspace,approx?"HMMA":"FP32");
        return true;
    }catch(const std::exception& e){err=e.what();return false;}
}
bool Ordinary7::attach(WeightTable& table,std::string& err)const{
    try{
        for(const auto& a:slots_){
            auto it=table.table_.find(a.name);
            if(it==table.table_.end()){err="missing native index shape for "+a.name;return false;}
            auto& w=it->second;
            if(w.data || w.native_data || w.hc_q8 || w.ordinary7){err="duplicate binding "+a.name;return false;}
            oo::check_shape(a,w.ne0,w.ne1,w.ne2);
        }
        for(const auto& a:slots_){
            auto& w=table.table_.at(a.name);
            auto* item=find(a.name);auto& mat=item->op.matrix;
            if(a.projection){
                w.ordinary7=item;
                // Keep native_data null. A packed MIH7 record must never
                // masquerade as a native GGML block in fused dispatch.
            }else{
                w.data=mat.data;w.resident=true;w.bytes=mat.bytes;
                w.kind=vector_fp32(a)?WeightKind::F32:
                   a.layout==oo::conv?WeightKind::F16InF32:WeightKind::Bf16InF32;
            }
        }
        return true;
    }catch(const std::exception& e){err=e.what();return false;}
}
bool Projection7::run(const float* x,float* y,unsigned n,unsigned* latch,void* stream)const{
    return !ko::apply(op,x,ko::f32,nullptr,0,y,0,n,owner->decode,latch,(cudaStream_t)stream);
}
bool Projection7::prompt(const void* x,ko::Input kind,const uint16_t* low,int64_t dx,
                         float* y,int64_t dy,int64_t n,void* stream,std::string& err)const{
    if(n<1 || n>INT32_MAX || dx<0 || dx>INT32_MAX || dy<0 || dy>INT32_MAX ||
       ko::apply(op,x,kind,low,unsigned(dx),y,unsigned(dy),unsigned(n),owner->prompt,
                 owner->fault,(cudaStream_t)stream)){
        err="MIH7 ordinary prompt projection failed";return false;
    }
    return true;
}
bool Ordinary7::finish(void* stream,std::string& err)const{
    unsigned status[16]={};
    auto cs=(cudaStream_t)stream;
    if(cudaMemcpyAsync(status,fault,64,cudaMemcpyDeviceToHost,cs)!=cudaSuccess ||
       cudaStreamSynchronize(cs)!=cudaSuccess){err="MIH7 ordinary stream failure";return false;}
    if(status[0] || status[3]){
        err="MIH7 ordinary invalid input or nonfinite result";
        return false;
    }
    return true;
}

// A partially external HC pair can read either the BF16 table or the
// unmodified Q8_0 copy. The mixer uses the same four-stream equations.
bool Ordinary7::hc(const WeightRef* norm,const WeightRef* down,const WeightRef* up,
        const WeightRef* inject,const float* r,float eps,float* xn,float* lo,float* inj,
        float* mixed,unsigned n,unsigned* latch,void* stream)const{
    auto cs=(cudaStream_t)stream;
    if(!norm || !norm->data || !down || !up || !r || !xn || !lo || !mixed || !latch)return false;
    auto apply=[&](const WeightRef* w,const float* x,float* y,unsigned count){
        if(w->ordinary7)return w->ordinary7->run(x,y,count,latch,stream);
        if(w->q8_scale || (!w->hc_q8 && (!w->data || w->kind!=WeightKind::Bf16InF32)))return false;
        const auto* data=static_cast<const uint8_t*>(w->hc_q8?w->hc_q8:w->data);
        ko::Matrix mat{data,w->hc_q8?size_t(w->elements)/32*34:size_t(w->elements)*2,
                       U(w->ne1),U(w->ne0),0,0};
        ko::Linear a{mat,w->hc_q8?4u:2u,weights_.begin()->second.op.sms,false,false,false};
        return !ko::apply(a,x,ko::f32,nullptr,0,y,0,count,decode,latch,cs);
    };
    auto* gated=decode+ko::work7;
    for(unsigned off=0;off<n;off+=ko::stripe7){
        unsigned count=(std::min)(ko::stripe7,n-off);
        float* x=xn+off*8192;
        float* b=lo+off*256;
        if(ko::normalize(r+off*8192,static_cast<const float*>(norm->data),eps,x,count,latch,cs) ||
           !apply(down,x,b,count) || (inject && (!inj || !apply(inject,x,inj+4*off,count))) ||
           ko::activate(b,nullptr,count,latch,cs) || !apply(up,b,gated,count) ||
           ko::mix(x,gated,mixed+off*2048,count,latch,cs))return false;
    }
    return true;
}
bool Ordinary7::final_mix(const WeightTable& wt,const float* r,float* mixed,float eps,void* stream,std::string& err)const{
    float* xn=decode+ko::work7+ko::stripe7*ko::stride7;
    if(!hc(wt.find("output_hc_norm.weight"),wt.find("output_hc_down.weight"),wt.find("output_hc_up.weight"),
           nullptr,r,eps,xn,xn+8192,nullptr,mixed,1,fault,stream)){
        err="MIH7 output mixer";return false;
    }
    return finish(stream,err);
}
}

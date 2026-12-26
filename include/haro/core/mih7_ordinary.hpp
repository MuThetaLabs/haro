// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/artifact/mih7_ordinary.hpp"
#include "haro/core/weights.hpp"
#include "haro/kernels/mih7.hpp"
#include <map>
namespace haro::core {
class Ordinary7;
struct Projection7 {
    kernels::mih7::Linear op{};
    const Ordinary7* owner=nullptr;
    bool run(const float* x,float* y,unsigned n,unsigned* fault,void* stream)const;
    bool prompt(const void* x,kernels::mih7::Input kind,const uint16_t* lo,int64_t ldx,
                float* y,int64_t ldy,int64_t n,void* stream,std::string& err)const;
};
// One full-image validation, one immutable packed slab. The decoder and
// prefill never share activation storage. No allocation during capture.
class Ordinary7 {
    std::vector<mih7::ordinary::Slot> slots_;
    std::map<std::string,Projection7> weights_;
    uint8_t* slab_=nullptr;
    const std::string path_;
public:
    explicit Ordinary7(const std::string& path):path_(path){}
    Ordinary7(const Ordinary7&)=delete;
    Ordinary7& operator=(const Ordinary7&)=delete;
    ~Ordinary7();
    mih7::Reader image;
    mih7::Manifest registry;
    float *decode=nullptr,*prompt=nullptr;
    unsigned* fault=nullptr;
    bool open(const char* manifest,bool approx,std::string& err);
    bool same_file(const std::string& path)const{return path==path_;}
    const Projection7* find(const std::string& name)const{
        auto it=weights_.find(name);return it==weights_.end()?nullptr:&it->second;
    }
    void exclude(std::set<std::string>& skip)const{
        for(const auto& a:slots_)skip.insert(a.name);
    }
    bool attach(WeightTable&,std::string& err)const;
    bool finish(void* stream,std::string& err)const;
    bool hc(const WeightRef* norm,const WeightRef* down,const WeightRef* up,const WeightRef* inject,
            const float* r,float eps,float* xn,float* lo,float* inj,float* mixed,
            unsigned n,unsigned* latch,void* stream)const;
    bool final_mix(const WeightTable&,const float* r,float* mixed,float eps,void* stream,std::string& err)const;
    std::string identity;
};
}

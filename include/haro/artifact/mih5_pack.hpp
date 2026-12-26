// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/artifact/mih5.hpp"
#include <memory>
namespace haro::mih5 {
class Source {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    explicit Source(const std::string& root);
    ~Source();
    void read(const std::string& name,unsigned batch,unsigned m,unsigned n,
              uint16_t* dst,unsigned stride);
    std::vector<uint16_t> family(unsigned l,bool down);
};

struct Options {
    std::string input,calib,output;
    bool v2_both=false;
    int panel_fd=-1;
    std::string run_id,out_balanced;
    Hout mode=Hout::proxy;
    unsigned k=8,mean_b_x2=6,expected=0;
};
std::vector<uint8_t> prepare_layer(unsigned k,const uint8_t* tiers);
void score_layer(const Calibration&,Hout,const uint16_t* gu,const uint16_t* dn,double* score);
void encode_family(const Calibration&,unsigned layer,unsigned k,bool down,
                   const uint16_t* weights,std::vector<uint8_t>& payload);
} // namespace haro::mih5

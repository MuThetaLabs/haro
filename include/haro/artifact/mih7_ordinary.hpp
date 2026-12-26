// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/artifact/mih7.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <set>
namespace haro::mih7::ordinary {
enum class Mode { disabled, routed, ordinary };
inline Mode mode(bool routed,bool ordinary){
    if(routed && ordinary)throw std::runtime_error("MIH7 ordinary and routed-only are mutually exclusive");
    return ordinary?Mode::ordinary:routed?Mode::routed:Mode::disabled;
}
inline void require(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
enum Layout { same, qkv, zhead, columns, heads, history, log_a, gamma, conv, query, key };
struct Slot {
    std::string name;
    U ordinal;
    Tensor spec;
    Layout layout;
    bool projection;
};
// Names follow the sorted native checkpoint registry. Query and key are
// independent engine tensors cut at a complete H16 group boundary.
inline std::vector<Slot> slots(const Directory& d,const std::vector<bool>& external){
    auto expected=shapes(1);
    require(d.model.id==1 && d.ordinary.size()==expected.size() && external.size()==expected.size(),
            "ordinary serving requires the complete profile 1 registry");
    std::vector<Slot> out;
    std::set<std::string> names;
    U j=0;
    auto take=[&](U l,const char* suffix,Layout layout=same,bool projection=true){
        const auto& a=d.ordinary.at(j);auto s=a.spec;
        auto e=expected[j];
        require(l==s.layer && e.layer==l && s.rows==e.rows && s.cols==e.cols && s.role==e.role &&
                a.data.bytes==data_bytes(s),"ordinary registry or extent mismatch");
        if(!external[j]){
            if(s.fmt==1)require(projection && s.k>=4,"ordinary C2 requires k4..8 on a projection or lookup");
            if(!projection)require((s.fmt==2 || s.fmt==3) && !s.flags,"small tensor must be BF16 or FP32");
            auto add=[&](const char* part,Layout p,Tensor spec){
                std::string name=(l==global?std::string{}:"blk."+std::to_string(l)+".")+part;
                require(names.insert(name).second,"duplicate ordinary name");
                out.push_back({name,j,spec,p,projection});
            };
            if(layout==query){
                s.rows=512;add("indexer.q_proj.weight",query,s);
                s.rows=128;add("indexer.k_proj.weight",key,s);
            }else add(suffix,layout,s);
        }
        ++j;
    };
    take(global,"output.weight");take(global,"token_embd.weight");
    take(global,"output_hc_norm.weight",gamma,false);
    take(global,"output_hc_down.weight");take(global,"output_hc_up.weight");
    while(j<expected.size()){
        U l=expected[j].layer;
        take(l,"hc_attn_inject.weight",same,false);
        take(l,"hc_attn_norm.weight",gamma,false);
        take(l,"hc_attn_down.weight");take(l,"hc_attn_up.weight");
        if(l%4!=3){
            take(l,"ssm_a",log_a,false);
            take(l,"ssm_conv1d.weight",history,false);
            take(l,"ssm_dt.bias",heads,false);
            take(l,"ssm_alpha.weight",heads);take(l,"ssm_beta.weight",heads);
            take(l,"attn_qkv.weight",qkv);take(l,"attn_gate.weight",zhead);
            take(l,"ssm_norm.weight",same,false);take(l,"ssm_out.weight",columns);
        }
        take(l,"ffn_gate_inp.weight");
        take(l,"ffn_down_shexp.weight");take(l,"ffn_gate_shexp.weight");take(l,"ffn_up_shexp.weight");
        take(l,"ffn_gate_inp_shexp.weight",same,false);
        take(l,"hc_ffn_inject.weight",same,false);
        take(l,"hc_ffn_norm.weight",gamma,false);
        take(l,"hc_ffn_down.weight");take(l,"hc_ffn_up.weight");
        if(l==1){
            take(l,"ple_conv1d.weight",conv,false);take(l,"ple_key.weight");
            take(l,"ple_norm_conv.weight",gamma,false);take(l,"ple_norm_key.weight",gamma,false);
            take(l,"ple_norm_query.weight",gamma,false);take(l,"ple_value.weight");
        }
        if(l%4==3){
            take(l,"indexer.q_proj.weight",query);
            take(l,"indexer.k_norm.weight",gamma,false);take(l,"indexer.q_norm.weight",gamma,false);
            take(l,"attn_k_norm.weight",gamma,false);take(l,"attn_k.weight");
            take(l,"attn_output.weight");take(l,"attn_q_norm.weight",gamma,false);
            take(l,"attn_q.weight");take(l,"attn_v.weight");
        }
    }
    require(!out.empty(),"all tensors external, use routed-only");
    return out;
}
// GGUF head h reads native head [h%16, h/16]. Each 128-coordinate
// block remains intact and commutes with both transforms. Scalar gates
// permute across H16 groups, so those rows must move AFTER inverse H16.
constexpr U head(U h){return (h%16)*2+h/16;}
constexpr U vector_row(U r){return head(r/128)*128+r%128;}
constexpr U source_row(Layout l,U r){
    return l==key?r+512:l==zhead?vector_row(r):
           (l==qkv || l==history) && r>=4096?4096+vector_row(r-4096):
           l==heads?head(r):r;
}
inline void check_shape(const Slot& slot,int64_t cols,int64_t rows,int64_t planes){
    const auto& a=slot.spec;
    require(cols>0 && rows>=0 && planes<=1 && planes>=0 && W(cols)==a.cols &&
            W(rows?rows:1)==a.rows,"MIH7 native index geometry mismatch");
}
// Materialize at most one host tensor. No reconstructed weight matrix or
// second device copy. Codes and FP16 scales undergo the same permutation.
inline std::vector<uint8_t> arrange(const Slot& slot,const Matrix& src,const uint8_t* p){
    const auto& s=slot.spec;
    require(p && src.data.bytes==data_bytes(src.spec) && src.spec.cols==s.cols &&
            s.fmt==src.spec.fmt && s.flags==src.spec.flags && s.k==src.spec.k &&
            s.rows+(slot.layout==key?512:0)<=src.spec.rows,"MIH7 invalid ordinary slice");
    std::vector<uint8_t> data(data_bytes(s));
    const bool c2=s.fmt==1;
    W blocks=slot.layout==columns?s.cols/128:1;
    W unit=c2?s.cols/128*8*s.k/blocks:data.size()/s.rows/blocks;
    W scale=2*(s.cols/128)/blocks;
    // GGML K-quants have 256-value blocks. Keep those bytes native
    // and permute the activation instead of splitting quantization groups.
    bool act=slot.layout==columns && s.fmt>=6;
    if(act){std::memcpy(data.data(),p,data.size());return data;}
    for(U row=0;row<s.rows;row++){
        U r=slot.layout==heads && (s.flags&2)?row:source_row(slot.layout,row);
        for(U b=0;b<blocks;b++){
            W from=r*blocks+(blocks==1?b:head(b)),to=row*blocks+b;
            std::memcpy(data.data()+to*unit,p+from*unit,unit);
            if(c2)std::memcpy(data.data()+s.rows*blocks*unit+to*scale,
                              p+src.spec.rows*blocks*unit+from*scale,scale);
        }
    }
    return data;
}
}

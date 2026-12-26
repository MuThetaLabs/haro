// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5_pack.hpp"
#include "haro/core/haro_safetensors_bf16.hpp"
#include <filesystem>
#include <stdexcept>
#include <unordered_map>

namespace haro::mih5 {
namespace fs=std::filesystem;
using Map=std::unordered_map<std::string,bf16ref::TensorView>;
namespace {
struct Shard {
    bf16ref::MappedShard file;
    Map tensors;
    explicit Shard(const fs::path& path) {
        try {
            if(!bf16ref::mmap_open_readonly(path.string(),file) ||
               file.data_start<10 || file.data_start>file.file_bytes || file.data_start-8>(128ull<<20) ||
               !bf16ref::parse_safetensors_header_json(reinterpret_cast<const char*>(file.base+8),
                  size_t(file.data_start-8),path.string(),tensors) || tensors.empty())
                throw std::runtime_error("bad safetensors shard "+path.string());
        } catch(...) { bf16ref::mmap_close(file); throw; }
    }
    ~Shard() { bf16ref::mmap_close(file); }
};
} // namespace
struct Source::Impl {
    fs::path root;
    std::unordered_map<std::string,std::string> index;
    std::unordered_map<std::string,std::unique_ptr<Shard>> maps;
    Shard& map(const std::string& file) {
        auto& obj=maps[file];
        if(!obj) {
            const fs::path leaf(file);
            if(leaf.empty() || leaf.has_parent_path() || leaf.has_root_path() ||
               leaf.extension()!=".safetensors" || file.find_first_of("/\\:")!=std::string::npos ||
               fs::canonical(root/leaf).parent_path()!=root)
                throw std::runtime_error("invalid shard path");
            obj=std::make_unique<Shard>(root/leaf);
        }
        return *obj;
    }
    std::string resolve(const std::string& suffix) const {
        std::string result;
        for(const char* root_name:{"model.language_model.layers.","model.layers.","language_model.model.layers.",
                                   "language_model.layers.","layers."}) {
            for(const char* tail:{"",".weight"}) {
                auto key=root_name+suffix+tail;
                if(index.count(key)) {
                    if(!result.empty()) throw std::runtime_error("ambiguous tensor "+suffix);
                    result=key;
                }
            }
        }
        return result;
    }
};
Source::Source(const std::string& root):p(new Impl) {
    p->root=fs::canonical(root);
    auto idx=p->root/"model.safetensors.index.json";
    if(fs::exists(idx)) {
        if(!bf16ref::load_index_weight_map(idx.string(),p->index)) throw std::runtime_error("bad shard index");
    } else {
        for(const auto& item:p->map("model.safetensors").tensors)
            p->index.emplace(item.first,"model.safetensors");
    }
}
Source::~Source()=default;

void Source::read(const std::string& name,unsigned batch,unsigned m,unsigned n,uint16_t* dst,unsigned stride) {
    if(!p->index.count(name) || !dst || !batch || !m || !n || batch>experts ||
       m>hidden || n>hidden || stride<m*n) throw std::runtime_error("missing/invalid tensor "+name);
    auto& shard=p->map(p->index.at(name));
    const auto& t=shard.tensors.at(name);
    const size_t dim=batch==1 ? 0:1;
    if(t.dtype!=bf16ref::TensorDType::BF16 || t.placement!=bf16ref::Placement::GpuDecoder ||
       t.shape.size()!=2+dim || (dim && t.shape[0]!=batch) ||
       !((t.shape[dim]==m && t.shape[dim+1]==n) || (t.shape[dim]==n && t.shape[dim+1]==m)) ||
       t.nbytes()!=uint64_t(batch)*m*n*2 || (t.data_begin&1) ||
       t.data_end>shard.file.file_bytes-shard.file.data_start)
        throw std::runtime_error("bad BF16 dtype, dimensions or byte range for "+name);
    const auto* raw=shard.file.base+shard.file.data_start+t.data_begin;
    for(unsigned e=0;e<batch;++e,raw+=size_t(m)*n*2) {
        auto* out=dst+size_t(e)*stride;
        if(t.shape[dim]==m) std::memcpy(out,raw,size_t(m)*n*2);
        else for(unsigned j=0;j<m;++j) for(unsigned k=0;k<n;++k)
            std::memcpy(out+j*n+k,raw+2*(k*m+j),2);
        for(size_t j=0;j<size_t(m)*n;++j)
            if((out[j]&0x7f80)==0x7f80) throw std::runtime_error("nonfinite BF16 expert in "+name);
    }
}
std::vector<uint16_t> Source::family(unsigned l,bool down) {
    if(l>=layers) throw std::runtime_error("layer out of range");
    p->maps.clear();
    const auto prefix=std::to_string(l)+".mlp.experts.";
    const unsigned m=rows(down), n=cols(down), stride=m*n;
    std::vector<uint16_t> out(size_t(experts)*stride);
    auto fused=p->resolve(prefix+(down?"down_proj":"gate_up_proj"));
    if(!fused.empty()) {
        read(fused,experts,m,n,out.data(),stride);
        return out;
    }
    for(unsigned side=0;side<(down?1u:2u);++side) {
        const char* part=down?"down_proj":side?"up_proj":"gate_proj";
        auto stacked=p->resolve(prefix+part);
        auto* dest=out.data()+side*inter*n;
        if(!stacked.empty()) read(stacked,experts,down?m:inter,n,dest,stride);
        else for(unsigned e=0;e<experts;++e)
            read(p->resolve(prefix+std::to_string(e)+"."+part),1,down?m:inter,n,dest+size_t(e)*stride,stride);
    }
    return out;
}

std::vector<uint8_t> prepare_layer(unsigned k,const uint8_t* tiers) {
    if((k!=8 && k!=16) || !tiers) throw std::runtime_error("invalid layout");
    Expert rec[experts]{};
    uint32_t pos=first_expert(k);
    for(unsigned e=0;e<experts;++e) {
        if(tiers[e]>3) throw std::runtime_error("bad residual tier");
        rec[e].tier=tiers[e]; rec[e].rel_offset=pos;
        pos+=expert_bytes(2+tiers[e]);
    }
    std::vector<uint8_t> out(pos);
    std::memcpy(out.data(),rec,sizeof rec);
    return out;
}
} // namespace haro::mih5

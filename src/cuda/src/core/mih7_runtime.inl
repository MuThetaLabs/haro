// SPDX-License-Identifier: Apache-2.0
// Included inside haro::core. A mapping generation is immutable while captured
// graphs exist. Decode and prefill have independent arenas and share no writes.
namespace k7=haro::kernels::mih7;
struct Runtime7 {
    haro::mih7::Reader image;
    const uint8_t* registered=nullptr;
    k7::Role* table=nullptr;
    k7::Owner* owners=nullptr;
    void* verify=nullptr;
    unsigned slots=0,sms=0;
    bool approx=false;
    cudaEvent_t ready=nullptr;
    ~Runtime7(){
        if(ready)cudaEventDestroy(ready);
        if(registered)cudaHostUnregister(const_cast<uint8_t*>(registered));
    }
};
k7::Request MihRuntime::request7(unsigned layer,unsigned n,const float* x,const int* ids,
           const float* gates,unsigned* fault,void* temp)const {
    const auto& rt=*seven_;
    return {{layer<40?rt.table+layer*768:nullptr,rt.owners,mih6_generation_,layer,rt.slots},
        x,ids,gates,temp?temp:rt.verify,temp?k7::lease_bytes:k7::required(48),fault,n,rt.sms,rt.approx};
}
bool MihRuntime::open_mih7(const std::string& path,uint32_t tier,int64_t keep,
          const ModelGeometry& g,std::string& err,const std::vector<std::pair<int32_t,int32_t>>* order){
    const auto start=std::chrono::steady_clock::now();
    auto fail=[&](std::string why){err="MIH7: "+why;close();return false;};
    try {
        const char* spec=std::getenv("HARO_MIH7_MANIFEST");
        auto mode=haro::mih7::ordinary::mode(umf_v2::env_flag_on("HARO_MIH7_ROUTED_ONLY"),
                                             umf_v2::env_flag_on("HARO_MIH7_ORDINARY"));
        if(!spec || mode==haro::mih7::ordinary::Mode::disabled ||
           (mode==haro::mih7::ordinary::Mode::ordinary)!=bool(ordinary7_) ||
           (ordinary7_ && !ordinary7_->same_file(path)))
            return fail("set HARO_MIH7_MANIFEST and select one MIH7 serving mode");
        auto manifest=ordinary7_?ordinary7_->registry:haro::mih7::read_manifest(spec);
        if(manifest.id!=1 || g.n_layers!=40 || g.n_expert!=256 || g.n_embd!=2048 ||
           g.n_ff!=512 || g.n_expert_used!=8 || tier || req_5trit_ || !pin_experts_.empty())
            return fail("expected Qwen4 native 40-layer top-8 base overlay");
        hotpin_cfg_.apply_env_fallback();umf_cfg_.apply_env_fallback();
        lookahead_cfg_.apply_env_fallback();heat_cfg_.apply_env_fallback();
        const bool pin=umf_v2::env_flag_on("HARO_RI554");
        if(pin!=hotpin_cfg_.enabled || umf_cfg_.enabled || lookahead_cfg_.enabled || heat_cfg_.enabled ||
           wg_cfg_.enabled() || bvh_cull_cfg_.enabled || power_router_cfg_.enabled || graph_cond_cfg_.enabled ||
           mih6_generation_==UINT64_MAX || umf_v2::env_flag_on("HARO_MIH_5TRIT"))
            return fail("requires static residency or paired RI554 hotpin without auxiliary routing");
        int device;cudaDeviceProp gpu{};
        if(cudaGetDevice(&device)!=cudaSuccess || cudaGetDeviceProperties(&gpu,device)!=cudaSuccess || gpu.major<8)
            return fail("SM80+ required");
        seven_=new Runtime7;
        auto& rt=*seven_;rt.sms=unsigned(gpu.multiProcessorCount);
        rt.approx=umf_v2::env_flag_on("HARO_MIH7_APPROX");
        std::string detail;
        if(!ordinary7_ && !rt.image.open(path,manifest,detail))return fail(detail);
        const auto& image=ordinary7_?ordinary7_->image:rt.image;
        const auto& d=image.directory();
        constexpr size_t count=30720, idx=10240*sizeof(int32_t);
        constexpr size_t meta=count*(sizeof(k7::Role)+sizeof(k7::Owner));
        constexpr size_t fixed=meta+k7::required(48);
        static_assert(fixed%256==0);
        const uint64_t free=uint64_t(mih_device_free_bytes());
        if(keep<=0)keep=1024;
        if(uint64_t(keep)>free>>20)return fail("reserve");
        uint64_t budget=free-(uint64_t(keep)<<20);
        if(budget<k7::lease_bytes+256)return fail("no prefill workspace");
        budget-=k7::lease_bytes+256;
        if(budget<due6_ || budget-due6_<fixed+idx)return fail("no descriptor headroom");
        budget-=due6_+fixed+idx;
        if(!pin && d.length-d.routed>budget)return fail("routed payload exceeds resident budget");
        std::vector<std::pair<int32_t,int32_t>> profile;
        if(pin && !hotpin_cfg_.profile_path.empty()){
            int64_t slots=0;
            if(!read_expert_profile(hotpin_cfg_.profile_path,40,256,profile,slots,detail))return fail(detail);
            order=&profile;
        }
        std::vector<unsigned> widths,reuse(count,1);
        for(auto& a:d.roles)widths.push_back(a.spec.k);
        if(order){
            unsigned rank=unsigned(order->size());
            for(auto [l,e]:*order){
                if(unsigned(l)>=40 || unsigned(e)>=256)return fail("invalid hotpin profile");
                for(int r=0;r<3;r++)reuse[l*768+3*e+r]=rank+1;
                --rank;
            }
        }
        hot7::Pool pool(widths,reuse,budget,d.version==4);
        rt.slots=unsigned(pool.slots.size());
        uint8_t* alias=nullptr;
        if(rt.slots<count){
            const auto* host=image.data()+d.routed;
            if(!pin || !gpu.canMapHostMemory ||
               cudaHostRegister(const_cast<uint8_t*>(host),size_t(d.length-d.routed),
                                cudaHostRegisterMapped|cudaHostRegisterReadOnly)!=cudaSuccess)
                return fail("cannot pin immutable routed region");
            rt.registered=host;
            if(cudaHostGetDevicePointer(reinterpret_cast<void**>(&alias),const_cast<uint8_t*>(host),0)!=cudaSuccess)
                return fail("mapped cold role address unavailable");
        }
        if(cudaMalloc(reinterpret_cast<void**>(&contiguous_base_vram_),fixed+pool.size)!=cudaSuccess ||
           cudaMalloc(reinterpret_cast<void**>(&d_res_),idx)!=cudaSuccess)return fail("arena allocation");
        auto* base=contiguous_base_vram_;
        rt.table=reinterpret_cast<k7::Role*>(base);
        rt.owners=reinterpret_cast<k7::Owner*>(rt.table+count);
        rt.verify=base+meta;
        std::vector<k7::Role> roles(count);
        std::vector<k7::Owner> owners(rt.slots);
        for(unsigned j=0;j<count;j++){
            const auto& a=d.roles[j];unsigned slot=pool.index[j];
            const uint8_t* data;
            if(slot!=k7::cold){
                auto* dst=base+fixed+pool.slots[slot].offset;
                if(cudaMemcpy(dst,image.data()+a.data.offset,a.data.bytes,cudaMemcpyHostToDevice)!=cudaSuccess)
                    return fail("role upload");
                data=dst;owners[slot]={j,1,a.spec.k,0};
            }else data=alias+(a.data.offset-d.routed);
            roles[j]={data,mih6_generation_+1,unsigned(a.data.bytes),j,slot,1,a.spec.k,a.spec.flags};
        }
        host_res_.resize(10240);std::iota(host_res_.begin(),host_res_.end(),0);
        if(cudaMemcpy(base,roles.data(),count*sizeof(k7::Role),cudaMemcpyHostToDevice)!=cudaSuccess ||
           (rt.slots && cudaMemcpy(rt.owners,owners.data(),rt.slots*sizeof(k7::Owner),cudaMemcpyHostToDevice)!=cudaSuccess) ||
           cudaMemcpy(d_res_,host_res_.data(),idx,cudaMemcpyHostToDevice)!=cudaSuccess ||
           cudaEventCreateWithFlags(&rt.ready,cudaEventDisableTiming)!=cudaSuccess ||
           cudaEventRecord(rt.ready,nullptr)!=cudaSuccess || cudaEventSynchronize(rt.ready)!=cudaSuccess)
            return fail("descriptor publication");
        base_layer_dev_.resize(40);layer_disp_.resize(40);layer_disp_base_.resize(40);
        for(int l=0;l<40;l++){
            auto* dst=base+768*l*sizeof(k7::Role);base_layer_dev_[l]=dst;
            kernels::mih::MihLayerDispatch a{};
            a.d_model=2048;a.d_ff=512;a.n_experts=256;a.base_resident=true;
            a.base_layer_dev=dst;a.base_expert_bytes=k7::descriptor_bytes;
            layer_disp_[l]=layer_disp_base_[l]=a;
        }
        const auto after=uint64_t(mih_device_free_bytes());
        if(after<k7::lease_bytes+256+due6_+(uint64_t(keep)<<20))return fail("crossed reserve");
        unbound_cfg_.apply_env_fallback();unbound_gate_.init(unbound_cfg_);
        kernels::haro_r103_fused_res_rmsnorm_set(fused_res_rmsnorm_req_);
        stats_.free_vram_before_bytes=free;stats_.free_vram_after_bytes=after;
        stats_.n_layers=40;stats_.n_experts=256;stats_.base_vram_layers=alias?0:40;
        stats_.base_vram_bytes=fixed+pool.size;
        stats_.load_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        cache_base_dev_=base;active_base_expert_bytes_=k7::descriptor_bytes;
        ++mih6_generation_;active_=true;
        std::fprintf(stderr,"MIH7 v%u routed overlay %s hot_roles=%u/30720 mode=%s\n",
            d.version,manifest.revision.c_str(),rt.slots,rt.approx?"HMMA":"FP32");
        return true;
    } catch(const std::exception& e){return fail(e.what());}
}

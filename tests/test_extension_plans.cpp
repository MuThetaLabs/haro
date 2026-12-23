// SPDX-License-Identifier: Apache-2.0
#include "haro/core/startup_guard.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
using namespace haro::v12;
namespace {
void check(bool x){if(!x)throw std::runtime_error("plan verification");}
constexpr Mask caps=all_features|pipeline_capability|prefetch_capability|shared_capability|lean_capability|pcie_capability|ring_capability|pyramid_capability|mihp1_capability|adaptive_capability|joint_capability|cold_prefill_capability|memory_swarm_capability|skill_compiler_capability|sleep_memory_capability|scaleshift_kv_capability|recirculation_capability|platonic_refine_capability|penumbra_splat_capability|mih_basis_prefill_capability|ortho_carryover_capability|frozen_organ_capability;
void reject(const std::string& s,Mask m=caps){
    try{(void)detail::validate_startup(s,m);}catch(const std::invalid_argument&){return;}
    throw std::runtime_error("invalid plan accepted");
}
void mutation(std::string s,const std::string& from,const std::string& to){
    auto i=s.find(from);check(i!=s.npos);s.replace(i,from.size(),to);reject(s);
}
}
int main(int argc,char** argv){
    for(auto mask:{cold_prefill_capability,memory_swarm_capability,skill_compiler_capability,sleep_memory_capability,scaleshift_kv_capability,recirculation_capability,platonic_refine_capability,penumbra_splat_capability,mih_basis_prefill_capability,ortho_carryover_capability,frozen_organ_capability}) {
        std::string path=mask==cold_prefill_capability?"COLD113B":mask==memory_swarm_capability?"MEMORY115":
                         mask==skill_compiler_capability?"SKILL116":mask==sleep_memory_capability?"SLEEP116":
                         mask==scaleshift_kv_capability?"SCALE117":mask==recirculation_capability?"TAP117":
                         mask==platonic_refine_capability?"PLATONIC119":mask==penumbra_splat_capability?"PENUMBRA119":
                         mask==mih_basis_prefill_capability?"BASIS120":mask==ortho_carryover_capability?"CARRY120":"ORGAN120";
        const auto profile=R"({"format":")"+path+R"(","owner":1,"epoch":2,"revision":1,"prefix":262144,"max_tokens":131072,"bf16":true,"private":true,"replay":true,"fenced":true,"f16_downconv":0,"swap":0,"driver_paging":0})";
        check(detail::validate_startup(profile,caps).transport==mask);
        reject(profile,caps^mask);
        mutation(profile,"131072","131071");
        mutation(profile,"262144","4096");
        mutation(profile,"true","false");
        mutation(profile,"epoch\":2","epoch\":4294967295");
    }
    const std::string prog=R"({"format":"PROGRESSIVE114","owner":7,"epoch":9,"revision":1,"slots":1,"prefix":262144,"max_tokens":131072,"rate":6,"sm":86,"extra":0,"host_available":34359738368,"host_extra":4096,"f16_downconv":0,"swap":0,"driver_paging":0,"codec":true,"adaptive":true,"paging":true,"wide":false,"private":true,"bf16":true,"fenced":true,"replay":true})";
    auto approved=detail::validate_startup(prog,caps);
    check(approved.transport==(mihp1_capability|adaptive_capability|joint_capability)&&approved.pin==7733248);
    for(auto cap:{mihp1_capability,adaptive_capability,joint_capability})reject(prog,caps^cap);
    mutation(prog,"\"replay\":true","\"replay\":false");
    mutation(prog,"34359738368","100000");
    mutation(prog,"\"sm\":86","\"sm\":75");
    mutation(prog,"\"swap\":0","\"swap\":1");
    mutation(prog,"\"slots\":1","\"slots\":2");
    const std::string wirePlan=R"({"format":"WIRE113A","owner":1,"epoch":9,"slots":3,"k":8,"eos":248319,"context":262144,"prefix":120000,"max_tokens":131072,"width":1920,"height":1088,"device_gib":12,"live":1000000,"workspace":2097152,"pin_limit":500000,"f16_downconv":0,"pages":true,"ring":true,"pyramid":true,"exact":true,"fenced":true,"bf16":true,"private":true})";
    auto wire=detail::validate_startup(wirePlan,caps);
    check(wire.transport==(pcie_capability|ring_capability|pyramid_capability) &&
          wire.slots==3 && wire.stage==49623552 && wire.peak<=wire.cap && wire.pin<=500000);
    for(auto cap:{pcie_capability,ring_capability,pyramid_capability}) reject(wirePlan,caps^cap);
    mutation(wirePlan,"\"slots\":3","\"slots\":33");
    mutation(wirePlan,"\"k\":8","\"k\":3");
    mutation(wirePlan,"\"epoch\":9","\"epoch\":0");
    mutation(wirePlan,"\"private\":true","\"private\":false");
    mutation(wirePlan,"\"f16_downconv\":0","\"f16_downconv\":1");
    mutation(wirePlan,"\"exact\":true","\"exact\":false");
    mutation(wirePlan,"500000","4096");
    mutation(wirePlan,"120000","131071");
    mutation(wirePlan,"1000000","12000000000");
    mutation(wirePlan,"1920","1921");
    mutation(wirePlan,"248319","248320");

    const std::string proof=R"({"format":"LEAN112","schema":"NAT64","prefix":262144,"max_tokens":131072,"device_undo":89565696,"host_undo":545024,"sequential":true,"private":true,"f16_downconv":0})";
    const auto admitted=detail::validate_startup(proof,caps);
    check(admitted.transport==lean_capability && admitted.peak==89565696 && admitted.host==545024);
    reject(proof,all_features);
    mutation(proof,"131072","4096");
    mutation(proof,"89565696","88275456");
    mutation(proof,"545024","545023");
    mutation(proof,"\"private\":true","\"private\":false");
    mutation(proof,"\"sequential\":true","\"sequential\":false");
    mutation(proof,"\"f16_downconv\":0","\"f16_downconv\":1");
    mutation(proof,"NAT64","NAT65");
    mutation(proof,"\"schema\":","\"schema\":\"NAT64\",\"schema\":");
    mutation(proof,"\"prefix\":262144","\"prefix\":262145");

    if(argc==2 && std::string(argv[1])=="--pipeline"){
        std::string line;
        while(std::getline(std::cin,line)){
            try{
                auto a=detail::validate_startup(line,caps);
                check(a.transport==pipeline_capability);
                std::cout<<"OK "<<a.peak<<" "<<a.pin<<"\n";
            }catch(const std::invalid_argument&){std::cout<<"REJECT\n";}
        }
        return 0;
    }
    const std::string host=R"({
        "format":"PREFETCH111","sm":86,"context":262144,"limit":131072,"layers":50,
        "rate4":50,"k":7,"lead":1,"hot":128,"streams":1,"f16_downconv":0,
        "device":25769803776,"host":51539607552,"pin":1073741824,
        "extra_device":0,"extra_host":0,"swap":0,"highwater":false,
        "validated_geometry":true,"fixed_hot":true,"causal":true,"fenced":true,"micro":false
    })";
    const std::string shared=R"({
        "format":"SHARED111","sm":4,"context":1048576,"limit":131072,"k":3,"slots":1,
        "restore":4194304,"pack_bytes":8556383232,"lanes":32,"top1_ppm":890000,"kl_ppm":210000,
        "extra":177073663,"metal":12085280768,"pressure":14855311872,"other":0,
        "base_swap":1,"swap":1,"gap_us":1000000,"f16_downconv":0,"metadata":true,
        "reader_exact":true,"lut":false,"staggered":true,"compact":true,"no_copy":true,"drained":true
    })";
    auto e=detail::validate_startup(host,caps), m=detail::validate_startup(shared,caps);
    check(e.transport==prefetch_capability && e.peak<=e.available && e.slots==1);
    check(m.transport==shared_capability && m.stage==132972544 && m.peak==m.cap && m.sm==4);
    reject(shared,all_features);reject(host,all_features);
    mutation(host,"\"hot\":128","\"hot\":129");
    mutation(host,"\"lead\":1","\"lead\":4294967297");
    mutation(host,"\"causal\":true","\"causal\":false");
    mutation(host,"131072","4096");
    mutation(host,"\"streams\":1","\"streams\":2");
    mutation(shared,"177073663","177073664");
    mutation(shared,"890000","889128");mutation(shared,"210000","239500");
    mutation(shared,"\"lut\":false","\"lut\":true");
    mutation(shared,"\"no_copy\":true","\"no_copy\":false");
    mutation(shared,"\"f16_downconv\":0","\"f16_downconv\":1");
    mutation(shared,"\"swap\":1","\"swap\":2");
    reject(R"({"format":"PIPELINE110","banks":2})");
    std::cout<<"EXCLUSIVE_PLAN_OK\n";
}

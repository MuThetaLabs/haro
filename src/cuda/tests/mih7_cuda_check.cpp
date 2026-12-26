// Run on a separate device validation host. No model or network access.
#include "haro/artifact/mih7.hpp"
#include "haro/kernels/mih7.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <memory>

namespace m=haro::mih7;
namespace d=haro::kernels::mih7;
namespace {
void check(cudaError_t rc) {if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));}
void require(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
struct Buffer {
    uint8_t* ptr=nullptr;
    explicit Buffer(size_t bytes) {check(cudaMalloc(reinterpret_cast<void**>(&ptr),bytes));}
    Buffer(const Buffer&)=delete;
    ~Buffer(){if(ptr)cudaFree(ptr);}
    template<class T> T* as(){return reinterpret_cast<T*>(ptr);}
    template<class T> void put(const std::vector<T>& v) {
        check(cudaMemcpy(ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
};
std::vector<uint8_t> matrix(unsigned k,unsigned rows,unsigned cols,bool row_scale=false){
    size_t blocks=size_t(rows)*cols/128;
    size_t n_sc=row_scale?size_t(rows):blocks;
    std::vector<uint8_t> a(blocks*8*k+n_sc*2);unsigned seed=17*k+(row_scale?777u:0u);
    for(size_t i=0;i<blocks*8*k;i++){seed=seed*1664525+1013904223;a[i]=uint8_t(seed>>24);}
    for(size_t i=0;i<n_sc;i++){a[blocks*8*k+2*i]=uint8_t(i);a[blocks*8*k+2*i+1]=0x20;}
    return a;
}
float compare(Buffer& buf,const std::vector<float>& want,float tol) {
    std::vector<float> y(want.size());float diff=0;
    check(cudaMemcpy(y.data(),buf.ptr,y.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<y.size();i++){
        require(std::isfinite(y[i]) && std::isfinite(want[i]),"nonfinite result");
        diff=std::max(diff,std::abs(y[i]-want[i]));
    }
    require(diff<tol,"projection parity");
    return diff;
}
void status(Buffer& latch,bool bad=false){
    unsigned h[16]={};check(cudaMemcpy(h,latch.ptr,sizeof h,cudaMemcpyDeviceToHost));
    require(((h[0]|h[3])!=0)==bad,"unexpected fault status");
    check(cudaMemset(latch.ptr,0,sizeof h));
}
void run(unsigned sms){
    Buffer temp(d::lease_bytes),latch(64),input(9*8192),out(9*8192);
    check(cudaMemset(latch.ptr,0,64));
    float peak=0,fast=0;
    std::vector<float> x(9*2048);
    for(int j=0;j<int(x.size());j++)x[j]=float(j*79%101-50)/256;
    for(unsigned k=1;k<=8;k++){
        auto a=matrix(k,32,640);Buffer mat(a.size());mat.put(a);
        for(unsigned f=0;f<4;f++)for(unsigned n:{1u,2u,9u}){
            d::Matrix w{mat.ptr,a.size(),32,640,k,f};
            input.put(x);std::vector<float> ref(32*n);
            for(unsigned t=0;t<n;t++)
                m::matvec(a.data(),a.size(),{0,0,32,640,1,k,f},x.data()+t*640,ref.data()+t*32);
            for(bool approx:{false,true}){
                require(!d::dense(w,input.as<float>(),out.as<float>(),n,approx,sms,temp.ptr,d::lease_bytes,latch.as<unsigned>(),nullptr),"matrix dispatch");
                status(latch);
                auto& max=approx?fast:peak;
                max=std::max(max,compare(out,ref,approx?5e-4f:3e-6f));
            }
            --w.bytes;
            require(d::dense(w,input.as<float>(),out.as<float>(),n,true,sms,temp.ptr,d::lease_bytes,latch.as<unsigned>(),nullptr)!=0,"truncated extent");
        }
    }
    std::vector<std::vector<uint8_t>> weights;
    std::vector<std::unique_ptr<Buffer>> store;
    for(unsigned k=1;k<=8;k++){
        weights.push_back(matrix(k,512,2048));
        store.emplace_back(new Buffer(weights.back().size()));store.back()->put(weights.back());
    }
    std::vector<d::Role> roles(768);
    std::vector<d::Owner> owners(768);
    for(unsigned j=0;j<768;j++){
        auto k=(j*5)%8+1;
        roles[j]={store[k-1]->ptr,77,d::stride(k),j,j%2?d::cold:j,1,k,(j+j/3/4)%4};
        owners[j]={j,1,k,0};
    }
    Buffer table(sizeof(d::Role)*768),owner(sizeof(d::Owner)*768),ids(9*32),gate(9*32),shared(9*8192),bias(9*4);
    table.put(roles);owner.put(owners);
    std::vector<float> sh(9*2048,0.001f),b(9,0.f);shared.put(sh);bias.put(b);
    for(unsigned scheme:{0u,1u,2u,3u}){
        unsigned n=scheme==0?1:scheme==1?2:9;
        std::vector<int> e(8*n);std::vector<float> gw(8*n),ref(n*2048,0.f);
        for(unsigned h=0;h<8*n;h++){
            e[h]=int(h%8+(scheme==1?8*(h/8):scheme==3 && h%8>=4?8*(h/8):0));
            gw[h]=float(1+h%8)/36;
            auto project=[&](unsigned r,const float* x0,float* y){
                auto role=roles[3*e[h]+r];
                auto& buf=weights[role.k-1];
                m::matvec(buf.data(),buf.size(),{0,r,r==2?2048u:512u,r==2?512u:2048u,1,role.k,role.flags},x0,y);
            };
            std::vector<float> v(2048),u(512),a(512);
            project(0,x.data()+(h/8)*2048,v.data());project(1,x.data()+(h/8)*2048,u.data());
            for(unsigned j=0;j<512;j++)a[j]=v[j]/(1.f+std::exp(-v[j]))*u[j];
            project(2,a.data(),v.data());
            for(unsigned j=0;j<2048;j++){
                float& z=ref[(h/8)*2048+j];
                z=std::fma(gw[h],v[j],z);
                if(h%8==7)z=std::fma(0.5f,sh[(h/8)*2048+j],z);
            }
        }
        ids.put(e);gate.put(gw);
        d::Request job{{table.as<d::Role>(),owner.as<d::Owner>(),77,0,768},input.as<float>(),
            ids.as<int>(),gate.as<float>(),temp.ptr,d::required(n),latch.as<unsigned>(),n,sms,false};
        auto launch=[&](){
            require(!d::project(job,nullptr) && !d::combine(job,shared.as<float>(),bias.as<float>(),out.as<float>(),nullptr),"MoE launch");
        };
        for(bool approx:{false,true}){
            job.approx=approx;launch();status(latch);
            auto& max=approx?fast:peak;
            max=std::max(max,compare(out,ref,approx?1e-4f:3e-6f));
        }
        --job.capacity;require(d::project(job,nullptr)!=0,"capacity");++job.capacity;
        job.view.generation++;launch();status(latch,true);job.view.generation--;
        owners[0].stamp++;owner.put(owners);launch();status(latch,true);
        owners[0].stamp--;owner.put(owners);
        gw.back()=INFINITY;gate.put(gw);launch();status(latch,true);
        gw.back()=1;gate.put(gw);e[1]=e[0];ids.put(e);launch();status(latch,true);
    }
    std::printf("MIH7_CUDA_OK_V3 max_fp32=%.9g max_hmma=%.9g\n",double(peak),double(fast));
    // MIH7v4 dense checks across pow2 (2048, 512) and non-pow2 (7168, 5120, 1536, 3584) widths
    float peak4=0,fast4=0;
    Buffer x4(9*7168*sizeof(float));
    std::vector<float> hx4(9*7168);
    for(size_t j=0;j<hx4.size();j++)hx4[j]=float(int(j*79%101)-50)/256.f;
    x4.put(hx4);
    for(unsigned cols:{2048u,512u,7168u,5120u,1536u,3584u}){
        unsigned k=4;
        auto a=matrix(k,32,cols,true);Buffer mat(a.size());mat.put(a);
        for(unsigned f:{m::flag_row_scale,m::flag_h128|m::flag_row_scale|m::flag_tile_fwht}){
            for(unsigned n:{1u,2u,9u}){
                d::Matrix w{mat.ptr,a.size(),32,cols,k,f};
                std::vector<float> ref(32*n);
                for(unsigned t=0;t<n;t++)
                    m::matvec(a.data(),a.size(),{0,0,32,cols,1,k,f},hx4.data()+t*cols,ref.data()+t*32);
                for(bool approx:{false,true}){
                    require(!d::dense(w,x4.as<float>(),out.as<float>(),n,approx,sms,temp.ptr,d::lease_bytes,latch.as<unsigned>(),nullptr),"v4 dense dispatch");
                    status(latch);
                    auto& max=approx?fast4:peak4;
                    max=std::max(max,compare(out,ref,approx?5e-4f:3e-6f));
                }
            }
        }
    }
    // MIH7v4 routed Qwen4 project+combine check (flags=13: H128 + RowScale + TileFWHT)
    std::vector<std::vector<uint8_t>> gu4,dn4;
    std::vector<std::unique_ptr<Buffer>> sgu4,sdn4;
    for(unsigned k=1;k<=8;k++){
        gu4.push_back(matrix(k,512,2048,true));
        sgu4.emplace_back(new Buffer(gu4.back().size()));sgu4.back()->put(gu4.back());
        dn4.push_back(matrix(k,2048,512,true));
        sdn4.emplace_back(new Buffer(dn4.back().size()));sdn4.back()->put(dn4.back());
    }
    const unsigned f4=m::flag_h128|m::flag_row_scale|m::flag_tile_fwht;
    for(unsigned j=0;j<768;j++){
        auto k=(j*5)%8+1;
        bool down=(j%3)==2;
        roles[j]={(down?sdn4[k-1]->ptr:sgu4[k-1]->ptr),88,d::role_stride(k,down,f4),j,j%2?d::cold:j,1,k,f4};
        owners[j]={j,1,k,0};
    }
    table.put(roles);owner.put(owners);
    for(unsigned scheme:{0u,1u,2u,3u}){
        unsigned n=scheme==0?1:scheme==1?2:9;
        std::vector<int> e(8*n);std::vector<float> gw(8*n),ref(n*2048,0.f);
        for(unsigned h=0;h<8*n;h++){
            e[h]=int(h%8+(scheme==1?8*(h/8):scheme==3 && h%8>=4?8*(h/8):0));
            gw[h]=float(1+h%8)/36;
            auto proj4=[&](unsigned r,const float* x0,float* y){
                auto role=roles[3*e[h]+r];
                auto& buf=(r==2?dn4:gu4)[role.k-1];
                m::matvec(buf.data(),buf.size(),{0,r,r==2?2048u:512u,r==2?512u:2048u,1,role.k,role.flags},x0,y);
            };
            std::vector<float> v(2048),u(512),a(512);
            proj4(0,x.data()+(h/8)*2048,v.data());proj4(1,x.data()+(h/8)*2048,u.data());
            for(unsigned j=0;j<512;j++)a[j]=v[j]/(1.f+std::exp(-v[j]))*u[j];
            proj4(2,a.data(),v.data());
            for(unsigned j=0;j<2048;j++){
                float& z=ref[(h/8)*2048+j];
                z=std::fma(gw[h],v[j],z);
                if(h%8==7)z=std::fma(0.5f,sh[(h/8)*2048+j],z);
            }
        }
        ids.put(e);gate.put(gw);
        d::Request job{{table.as<d::Role>(),owner.as<d::Owner>(),88,0,768},input.as<float>(),
            ids.as<int>(),gate.as<float>(),temp.ptr,d::required(n),latch.as<unsigned>(),n,sms,false};
        for(bool approx:{false,true}){
            job.approx=approx;
            require(!d::project(job,nullptr) && !d::combine(job,shared.as<float>(),bias.as<float>(),out.as<float>(),nullptr),"v4 MoE launch");
            status(latch);
            auto& max=approx?fast4:peak4;
            max=std::max(max,compare(out,ref,approx?1e-4f:3e-6f));
        }
    }
    std::printf("MIH7_CUDA_OK_V4 max_fp32=%.9g max_hmma=%.9g\n",double(peak4),double(fast4));
}
}
int main(){
    try{
        cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,0));require(p.major>=8,"SM80 required");
        run(unsigned(p.multiProcessorCount));return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"MIH7 check failed %s\n",e.what());return 1;}
}

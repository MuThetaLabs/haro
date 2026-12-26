// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih7.hpp"
#include "haro/artifact/mih5.hpp"
#include "haro/core/mih7_hotpin.hpp"
#include "haro/core/exact_logits.hpp"
#include <cmath>
#include <filesystem>
#include <sstream>
#include <chrono>
#include <fstream>
#include <iostream>
namespace {
using namespace haro::mih7;
namespace d=haro::kernels::mih7;
void check(bool v){if(!v)throw std::runtime_error("contract");}
template<class F> void reject(F op){try{op();}catch(const std::exception&){return;}throw std::runtime_error("accepted fault");}
void wire(U id){
    Manifest m{id,std::string(40,'a'),{},shapes(id)};
    if(id==1)m.ple.fill(1);
    std::vector<uint16_t> codes;
    if(id==1)for(U t=0;t<10240;t++)codes.push_back(policy(1+t%8,8-t%8,1+t%7,t%8,t/8%8));
    Directory d0;
    auto blob=encode_directory(m,codes,d0);
    auto run=[&]{return validate(blob.data(),blob.size(),d0.length,m,false);};
    auto view=run();check(view.model.tensors==m.tensors.size() && view.roles.size()==3*codes.size());
    check(view.payload==blob.size() && !(view.payload%65536) && view.length%256==0);
    W end=view.payload;
    for(auto list:{&view.ordinary,&view.roles})for(auto& mat:*list){
        check(mat.data.offset==end);
        end+=(data_bytes(mat.spec)+255)&~W(255);
    }
    check(end==view.length);
    U mo=4096+64*view.model.layers,eo=mo+64*view.model.tensors;
    std::vector<U> faults={0,4,8,12,16,20,24,28,32,36,40,44,48,56,64,72,80,88,96,104,112,128,
                          168,256,535,536,4095,4096,4112,mo,mo+4,mo+12,mo+16,mo+32,mo+44,mo+52,mo+63,U(blob.size()-1)};
    if(id==1)faults.insert(faults.end(),{eo,eo+8,eo+13,eo+14});
    for(U j:faults){blob.at(j)^=128;reject(run);blob[j]^=128;}
    reject([&]{validate(blob.data(),blob.size(),end+256,m,false);});
    reject([&]{validate(blob.data(),blob.size(),end,m);});
    m.tensors[0].rows++;reject(run);m.tensors[0].rows--;
    m.revision=std::string(40,'0');reject(run);
}
void codec(U k){
    // FNV over ordered packed u32 outputs from check_mih7_spec.py::oracle.
    constexpr W expected[]={0xdcd2fdcf46435201ull,0xbb6d6829cc1087cdull,0xef14bbbd0e4fad7dull,
        0x7f4a22976f8f5fadull,0x46ef51560d8b34e5ull,0xf30aa66eca521891ull,0xc516174f6a215901ull,0x960e5f0ac5058505ull};
    W z=14695981039346656037ull;
    for(U code=0;code<(1u<<(10+k));code++)z=(z^c2(code,k))*1099511628211ull;
    check(z==expected[k-1]);
    Tensor a{0,0,16,256,1,k,0};
    std::vector<uint8_t> p(data_bytes(a));U seed=112;
    for(U j=0;j<32*8*k;j++){seed=1664525*seed+1013904223;p[j]=uint8_t(seed>>24);}
    for(U j=0;j<32;j++)p[32*8*k+2*j+1]=0x20;
    for(U s=0;s<64;s++){
        U code=0;
        for(U i=0;i<k+10;i++){U b=(s*k+i)%(64*k);code|=((p[b/8]>>(b%8))&1u)<<i;}
        check(code==funnel(p.data(),k,s));
    }
    float w[4096],x[256],y[16],v[128];
    for(int i=0;i<256;i++)x[i]=(i%13-6)*0.125f;
    std::copy_n(x,128,v);h128(v);h128(v,true);
    for(int j=0;j<128;j++)check(std::abs(v[j]-x[j])<1e-6f);
    for(U f=0;f<4;f++){
        a.flags=f;decode(p.data(),p.size(),a,w);matvec(p.data(),p.size(),a,x,y);
        for(U row=0;row<16;row++){
            double r=0;for(U j=0;j<256;j++)r+=double(x[j])*w[256*row+j];
            check(std::abs(r-y[row])<1e-5);
        }
    }
}
void ledger(){
    using namespace haro::exact;
    auto run=[](std::string records){
        std::istringstream in("HAROLOG1 full_standard 2 0 0 0 3 4 1 0 "+records);
        Tape tape(in);tape.next();tape.next();tape.finish();
    };
    run("0 1 1 4 5 1 1");
    for(auto s:{"0 0 1 4 5 1 1","0 1 2 4 5 1 1","0 1 1 3 5 1 1","0 1 1 4 5 1 1 0","1 1 1 4 5 1 1","0 1 1 4 5 2 1",""})
        reject([&]{run(s);});
}
void sinktest(bool fault){
    using namespace haro::exact;
    std::string path="mih7-ledger-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".bin";
    std::vector<float> z(vocab,0.125f);
    {
        Sink sink(path.c_str(),10,1);
        if(fault){
            z.back()=INFINITY;
            reject([&]{sink.frame({0,0,0,1,2,0,1},z.data(),vocab);});
            reject([&]{sink.finish();});
        }else{
            for(U i=0;i<10;i++)sink.frame({i,i,0,1,2,i,1},z.data(),vocab);
            sink.finish();check(std::filesystem::file_size(path)==32+10ull*(28+4*vocab));
        }
        reject([&]{Sink duplicate(path.c_str(),1,1);});
    }
    std::filesystem::remove(path);
}
void exercise(const std::string& name){
    if(name.find("wire")==0)return wire(name.back()-'0');
    if(name[0]=='k')return codec(name.back()-'0');
    if(name=="pitch"){
        check(d::valid_pitch(16,false) && !d::valid_pitch(16,true));
        check(d::valid_pitch(3*sizeof(d::Role),true) && !d::valid_pitch(3*sizeof(d::Role),false));
        for(auto bad:{-1,0,8,40,80,119,121,256})check(!d::valid_pitch(bad,true));
        return;
    }
    if(name=="ledger")return ledger();
    if(name=="sink" || name=="fault")return sinktest(name=="fault");
    if(name=="bounds"){
        for(Tensor a:std::vector<Tensor>{{0,0,UINT64_MAX,128,1,8,3},{0,0,8,128,1,1,2},{0,0,16,128,1,9,0},
             {0,0,16,128,1,0,3},{0,0,16,257,6,0,1},{0,0,0,128,2,0,0},{0,0,16,128,9,1,0}})
            reject([&]{data_bytes(a);});
        for(U fmt=2;fmt<=9;fmt++)check(data_bytes({0,0,2,256,fmt,0,0})>0);
        reject([]{profile(99);});
    } else if(name=="scales"){
        uint8_t block[256]={};Tensor a{0,0,1,128,1,1,0};
        for(U s:{0u,0x8000u,0xbc00u,0x7c00u,0x7fffu}){block[8]=uint8_t(s);block[9]=uint8_t(s>>8);reject([&]{check_span(block,256,a);});}
        block[8]=1;block[9]=0;check_span(block,256,a);
        check(haro::mih5::from_half(1)==std::ldexp(1.f,-24));
        block[255]=1;reject([&]{check_span(block,256,a);});
    } else if(name=="hotpin"){
        std::vector<U> k{8,1,3,7,6,5,4,2,1},hits{10,1,1,1,1,1,1,1,1};
        haro::core::hot7::Pool pool(k,hits,UINT64_MAX);
        W pos=0;
        for(auto& slot:pool.slots){
            check(slot.offset==pos && !(pos%256));pos+=d::stride(slot.k);
            slot.readers=1;check(!slot.replace(999,slot.k));slot.readers=0;
            check(!slot.replace(999,slot.k+1) && slot.replace(999,slot.k) && !slot.replace(3,slot.k));
        }
        check(pos==pool.size && pool.slots.size()==9);
        haro::core::hot7::Pool part(k,hits,d::stride(8));check(part.index[0]!=d::cold && part.index[1]==d::cold);
    } else if(name=="wire_v4"){
        Manifest m{1,std::string(40,'c'),{},shapes(1),4};
        m.ple.fill(1);
        std::vector<uint16_t> codes;
        W total_scales=0;
        for(U t=0;t<10240;t++){
            codes.push_back(policy(1+t%8,8-t%8,1+t%7,0,t/8%8));
            total_scales+=((512+512+2048)*2);
        }
        check(total_scales==62914560ull);
        Directory d0;
        auto blob=encode_directory(m,codes,d0);
        check(d0.version==4 && blob[4]==4 && blob[5]==0 && blob[6]==0 && blob[7]==0);
        auto view=validate(blob.data(),blob.size(),d0.length,m,false);
        check(view.version==4 && view.roles.size()==30720);
        W scale_sum=0;
        for(U j=0;j<30720;j++){
            const auto& r=view.roles[j];
            const bool down=(j%3)==2;
            const U expected_f=((codes[j/3]>>(12+(j%3)))&1)?flag_row_scale:(flag_h128|flag_row_scale|flag_tile_fwht);
            check(r.spec.flags==expected_f);
            check(r.data.bytes==d::role_stride(r.spec.k,down,r.spec.flags));
            check(r.data.bytes%256==0);
            scale_sum+=r.data.bytes-8ull*r.spec.k*8192ull;
        }
        check(scale_sum==62914560ull);
        // Reject H16 on MIH7v4 and reject version mismatch
        auto bad_codes=codes;bad_codes[0]=policy(4,4,4,1,0);
        reject([&]{Directory db;encode_directory(m,bad_codes,db);});
        Manifest m3=m;m3.version=3;
        reject([&]{validate(blob.data(),blob.size(),d0.length,m3,false);});
        // Reject invalid flag combos in data_bytes
        reject([&]{data_bytes({0,0,16,256,1,4,flag_row_scale|flag_h16});});
        reject([&]{data_bytes({0,0,16,256,1,4,flag_row_scale|flag_tile_fwht});});
        // Verify manifest tag parsing for MIH7v4
        std::string mpath="mih7-v4-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".txt";
        {
            std::ofstream mf(mpath);
            mf<<"MIH7v4 "<<m.id<<" "<<m.revision<<"\n";
            for(auto v:m.ple)mf<<v<<" ";
            mf<<"\n";
            for(auto& t:m.tensors)mf<<t.layer<<" "<<t.role<<" "<<t.rows<<" "<<t.cols<<" "<<t.fmt<<" "<<t.k<<" "<<t.flags<<"\n";
        }
        auto parsed=read_manifest(mpath);
        check(parsed.version==4 && parsed.id==1 && parsed.tensors.size()==891);
        std::filesystem::remove(mpath);
    } else if(name=="codec_v4"){
        // Verify decode & matvec parity on MIH7v4 across pow2 and non-pow2 widths
        for(U cols:{2048u,512u,7168u,5120u,1536u,3584u,18944u,8192u,28672u}){
            std::vector<float> v(cols),orig(cols);
            for(U i=0;i<cols;i++)v[i]=orig[i]=float((int(i*17%97)-48))/64.f;
            tile_fwht_outer(v.data(),cols);
            tile_fwht_outer(v.data(),cols);
            double norm_err=0;
            for(U i=0;i<cols;i++)norm_err=std::max(norm_err,double(std::abs(v[i]-orig[i])));
            check(norm_err<1e-5);
            if(cols<=7168u){
                const U rows=16,k=4;
                const U flags=flag_h128|flag_row_scale|flag_tile_fwht;
                Tensor a{0,0,rows,cols,1,k,flags};
                const W nb=W(rows)*cols/128;
                const W exp_b=nb*8*k+rows*2;
                check(data_bytes(a)==exp_b);
                std::vector<uint8_t> p(size_t(exp_b),0);
                U seed=131+cols;
                for(W j=0;j<nb*8*k;j++){seed=1664525*seed+1013904223;p[j]=uint8_t(seed>>24);}
                for(U r=0;r<rows;r++){
                    const uint16_t sc=uint16_t(0x2800+(r*31));
                    p[nb*8*k+2*r]=uint8_t(sc);p[nb*8*k+2*r+1]=uint8_t(sc>>8);
                }
                std::vector<float> w(size_t(rows)*cols),x(cols),y(rows);
                for(U i=0;i<cols;i++)x[i]=float((int(i*23%73)-36))/128.f;
                decode(p.data(),p.size(),a,w.data());
                matvec(p.data(),p.size(),a,x.data(),y.data());
                for(U r=0;r<rows;r++){
                    double ref=0;
                    for(U c=0;c<cols;c++)ref+=double(x[c])*double(w[size_t(r)*cols+c]);
                    check(std::abs(ref-double(y[r]))<1e-4);
                }
                // Corrupt a row scale -> rejected
                p[nb*8*k]=0;p[nb*8*k+1]=0;
                reject([&]{check_span(p.data(),p.size(),a);});
            }
        }
        // Check bypassed v4 (flags=4)
        Tensor bp{0,0,16,512,1,3,flag_row_scale};
        std::vector<uint8_t> pb(size_t(data_bytes(bp)),0);
        for(U r=0;r<16;r++){pb[64*8*3+2*r]=0;pb[64*8*3+2*r+1]=0x3c;}
        std::vector<float> wb(16*512),xb(512,0.25f),yb(16);
        decode(pb.data(),pb.size(),bp,wb.data());
        matvec(pb.data(),pb.size(),bp,xb.data(),yb.data());
        for(U r=0;r<16;r++){
            double ref=0;for(U c=0;c<512;c++)ref+=double(xb[c])*double(wb[r*512+c]);
            check(std::abs(ref-double(yb[r]))<1e-5);
        }
    } else if(name=="hotpin_v4"){
        std::vector<U> k(30720,4),hits(30720,1);
        haro::core::hot7::Pool p3(k,hits,UINT64_MAX,false);
        haro::core::hot7::Pool p4(k,hits,UINT64_MAX,true);
        check(p3.size-p4.size==503316480ull-62914560ull);
        W pos=0;
        for(auto& slot:p4.slots){
            check(slot.offset==pos && !(pos%256));
            pos+=d::role_stride(slot.k,(slot.id%3)==2,4u);
        }
        check(pos==p4.size && p4.slots.size()==30720);
        haro::core::hot7::Pool tight(k,hits,d::stride_v4(4,false),true);
        check(tight.slots.size()==1 && tight.slots[0].id%3!=2u);
    } else if(name=="routes"){
        for(U n:{1,2,3,8,9,48,512}){
            check(d::required(n)<=d::lease_bytes && d::width(n,false)==2u && d::width(n,true)==(n>=3u?8u:2u));
            std::vector<U> counts(n*8);
            for(U e=0;e<8;e++)for(U j=0;j<n;j+=d::width(n,true))
                for(U s=j;s<std::min(n,j+d::width(n,true));s++)++counts[8*s+e];
            for(auto a:counts)check(a==1);
        }
        for(U p=0;p<32768;++p)check(policy(width(p,0),width(p,1),width(p,2),(p>>9)&7,(p>>12)&7)==p);
        check(d::grid(76)==608 && d::grid(82)==656 && d::grid(188)==1504);
    }else throw std::runtime_error("unknown case");
}
}
int main(int argc,char** argv){
    if(argc!=2)return 2;
    try{exercise(argv[1]);return 0;}catch(const std::exception& e){std::cerr<<argv[1]<<": "<<e.what()<<'\n';return 1;}
}

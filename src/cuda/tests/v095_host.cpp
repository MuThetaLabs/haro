// SPDX-License-Identifier: Apache-2.0
#include "haro/core/v095_policy.hpp"
#include "haro/core/v095_draft_pack.hpp"
#include "haro/core/continuation_contract.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
namespace pol = haro::v095;
namespace mih = haro::kernels::mih;
namespace tree = haro::continuation;
#define TEST(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
using V=std::array<double,3>;
using M=std::array<V,3>;
double dot(V a,V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
void near(double x,double y) { TEST(std::abs(x-y)<1.e-11); }
struct Token { V k,q,v; double a,b; };
Token step(int t,int reset) {
    return {{.26,-.39,.1*(t%4)},{.4,.2,-.5},{.6,.02*(t%13),-.2},
            (t==reset || t==reset+1) ? 0. : .93+.01*(t%7),.08*(t%11)};
}
void add(M& s,const Token& z,V u) {
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) s[i][j]=z.a*s[i][j]+u[i]*z.k[j];
}
V serial(M& s,const Token& z) {
    V u{};
    for(int i=0;i<3;++i) u[i]=z.b*(z.v[i]-z.a*dot(s[i],z.k));
    add(s,z,u);
    return u;
}
void wy() {
    // Solve the triangular system on chunks. Compare innovation norm, output and state.
    for (int reset:{-5,0,2,30,31,32,63,123,128}) {
        M ref{{{1,.2,3},{.2,2,-1},{1,.1,2}}}, got=ref;
        for (int base=0;base<131;base+=32) {
            const int n=std::min(32,131-base);
            Token z[32]{};
            V u[32]{};
            uint32_t resets=0;
            double prefix[32]{}, total=0;
            for(int t=0;t<n;++t) {
                z[t]=step(t+base,reset);
                if(z[t].a==0) resets|=1u<<t;
                else total+=std::log(z[t].a);
                prefix[t]=total;
            }
            auto decay=[&](int a,int b) {
                const unsigned mask=(~(a<0 ? 0u : (~0u>>(31-a))))&(~0u>>(31-b));
                return (mask&resets) ? 0. : std::exp(prefix[b]-(a<0?0.:prefix[a]));
            };
            for(int t=0;t<n;++t) {
                const auto v=serial(ref,z[t]);
                for(int i=0;i<3;++i) {
                    double x=decay(-1,t)*dot(got[i],z[t].k);
                    for(int j=0;j<t;++j) x+=decay(j,t)*u[j][i]*dot(z[j].k,z[t].k);
                    u[t][i]=z[t].b*(z[t].v[i]-x);
                    double o=decay(-1,t)*dot(got[i],z[t].q);
                    for(int j=0;j<=t;++j) o+=decay(j,t)*u[j][i]*dot(z[j].k,z[t].q);
                    near(o,dot(ref[i],z[t].q));
                }
                near(dot(v,v),dot(u[t],u[t]));
            }
            for(int i=0;i<3;++i) for(int k=0;k<3;++k) {
                got[i][k]*=decay(-1,n-1);
                for(int t=0;t<n;++t) got[i][k]+=decay(t,n-1)*u[t][i]*z[t].k[k];
                near(got[i][k],ref[i][k]);
            }
        }
    }
}
void q8() {
    for(int m:{4,8,15,16,17,63,64,65,128}) for(int n:{2,62,64,66,512}) {
        const int bm=m<64?16:64;
        std::vector<int> writes(m*n);
        for(int r=0;r<m;r+=bm) for(int c=0;c<n;c+=64)
        for(int w=0;w<bm/8;++w) for(int l=0;l<32;++l) for(int t=0;t<4;++t)
        for(int f=0;f<4;++f) {
            int row=r+w/2*16+l/4+(f/2)*8, col=c+(w%2)*32+t*8+2*(l&3)+(f&1);
            if(row>=m || col>=n) continue;
            TEST((col%8)==((l&3)*8+4*(f&1))/4);
            ++writes[row*n+col];
        }
        for(int x:writes) TEST(x==1);
    }
    // Mixed signs, independent per-block scales, odd number of 32-wide K blocks.
    for(int row=0;row<16;++row) for(int col=0;col<8;++col) {
        int direct=0,frag=0;
        auto term=[&](int k) {
            return ((k*7+row)%253-126)*((col+k*13)%255-127)*(1+k/32)*(1+row+col);
        };
        for(int k=0;k<96;++k) direct+=term(k);
        for(int kb=0;kb<3;++kb) for(int l=0;l<4;++l) for(int z=0;z<4;++z)
            frag+=term(kb*32+l*4+z)+term(kb*32+l*4+z+16);
        TEST(direct==frag);
    }
}
void kv6() {
    uint32_t w[12];
    for(unsigned j=0;j<12;++j) w[j]=0xb6452a37u*(j+13u);
    int part[4]{}, exact=0;
    for(int b=0;b<16;++b) for(int l=0;l<32;++l) {
        uint32_t v=0;
        for(int j=0;j<32;++j) {
            const int bit=(l*12+j)%384;
            v|=((w[bit/32]>>(bit%32))&1u)<<j;
        }
        TEST(v==mih::lane_bits<6>(w,l));
        float a[4];
        mih::lane_values_c2<6>(v,1.f,a);
        for(int h=0;h<2;++h) {
            const auto p=mih::c2_pair_r<6>(v>>(6*h),mih::kHMask,mih::kHXor);
            TEST(mih::h2f(p)==a[h*2] && mih::h2f(p>>16)==a[h*2+1]);
        }
        int i4=0;
        for(int j=0;j<4;++j) {
            const int t=(int(v>>(j*8)&255)-128)*((b+l+j)%251-125);
            i4+=t; exact+=t;
        }
        part[b%4]+=i4;
    }
    TEST(part[0]+part[1]+part[2]+part[3]==exact);
    TEST(2048*512/128*48==393216 && 393216+8192*2==409600 && 3*409600==1228800);
}
void shortlist() {
    pol::Shortlist a;
    a.cap=16; a.used.resize(120);
    for(int j=0;j<64;++j) a.base.push_back(j);
    int64_t ids[]={90,91,92,93,94,95,INT64_MAX};
    a.refresh(ids,7,true);
    TEST(a.rows.size()==16 && a.has(94) && !a.has(90) && a.has(11));
    auto b=a;
    a.refresh(ids,2,true);
    TEST(!a.has(94) && b.has(94) && !b.has(90) && a.has(90));
    TEST(std::adjacent_find(a.rows.begin(),a.rows.end())==a.rows.end());
    TEST(!a.has(-1) && !a.has(120));
    int32_t repeated[]={63,64,65,0,0,0,77,77,77,77};
    b.refresh(repeated,10,true);
    TEST(b.has(63) && b.has(65) && b.has(77) && !b.has(95));
    b.refresh(repeated,1,false);
    TEST(b.has(64) && b.has(63) && b.has(77));
    TEST(pol::fallback(!a.has(95),1,.2f) && pol::fallback(false,.1f,.2f));
    TEST(pol::fallback(false,NAN,0.f) && !pol::fallback(false,.3f,.2f));
    std::vector<int> logits(120,-9); logits[4]=5; logits[95]=9;
    auto full=std::max_element(logits.begin(),logits.end())-logits.begin();
    auto hot=*std::max_element(a.rows.begin(),a.rows.end(),[&](int x,int y){return logits[x]<logits[y];});
    TEST(full==95 && hot==4 && (pol::fallback(!a.has(95),1,.2f)?full:hot)==full);
}
void branches() {
    int32_t parent[16];
    M state[16]{},root{{{1,2,3},{.1,1,-1},{4,-1,.1}}};
    V log[16]{};
    for(int t=0;t<16;++t) {
        const int p=parent[t]=t<8?t-1:(15-t)%7;
        uint16_t mask=uint16_t(((1u<<(p+1))-1)|(1u<<t));
        TEST(tree::ancestry(t,8,p,p+1,mask));
        TEST(!tree::ancestry(t,8,p,p+1,mask^(1u<<t)));
        state[t]=p<0?root:state[p];
        const auto u=serial(state[t],step(t,3));
        M scratch=root;
        for(int j=0;j<=p;++j) add(scratch,step(j,3),log[j]);
        log[t]=serial(scratch,step(t,3));
        TEST(state[t]==scratch && log[t]==u);
        if(t>=8) {
            TEST(tree::leaf_commit(t,16,8,p+1,parent));
            TEST(!tree::leaf_commit(t,16,8,p+2,parent));
            add(scratch,step(17,3),u);
            TEST(state[t]!=scratch);
        }
    }
    TEST(!tree::ancestry(16,8,0,1,1) && !tree::ancestry(15,8,9,10,0));
    TEST(pol::forkable(1,2,.5f,.4f,.35f) && !pol::forkable(2,2,.5f,.4f,.35f));
    TEST(!pol::forkable(1,2,.8f,.1f,.35f));
}
void compact() {
    for(int n:{1,2,7,256}) for(int k=1;k<=8;++k) for(double f:{0.,.33,1.}) {
        std::vector<float> a(n*8);
        for(int j=0;j<n*8;++j) a[j]=float(8-j%8);
        const auto orig=a;
        const int tail=int(std::ceil(n*f));
        std::vector<uint8_t> width(n);
        TEST(pol::compact(a.data(),n,k,f,width.data())==tail*8+(n-tail)*k);
        for(int j=0;j<n;++j) {
            float sum=0;
            TEST(width[j]==(j>=n-tail ? 8:k));
            for(int r=0;r<8;++r) {
                const int q=j*8+r;
                if(j>=n-tail) TEST(a[q]==orig[q]);
                else TEST((r<k)==(a[q]>0));
                sum+=a[q];
            }
            TEST(std::abs(sum-36)<1.e-4f);
        }
    }
    float bad[8]={0,1,0,0,0,0,0,0};
    uint8_t width=0;
    TEST(pol::compact(bad,1,1,0.,&width)==8 && bad[1]==1 && width==8);
    float zero[8]{};
    TEST(pol::compact(zero,1,2,0.,&width)==8 && width==8);
}
void pages() {
    int x=0,y=0;
    auto take=[&](int* owner,int gen,int pos,int rows,int heads) {
        return pol::same_pages(&x,owner,7,gen,32768,pos,2048,rows,2,heads);
    };
    TEST(take(&x,7,32768,2048,2));
    TEST(!take(&x,8,32768,2048,2) && !take(&y,7,32768,2048,2));
    TEST(!take(&x,7,32769,2048,2) && !take(&x,7,32768,4096,2) && !take(&x,7,32768,2048,1));
}
void packed() {
    for(int m:{0,1,7,127,128}) {
        uint8_t b[34]{}, out[18]{};
        const uint16_t h=mih::f2h_rne(.25f);
        std::memcpy(b,&h,2);
        for(int j=0;j<32;++j) b[j+2]=uint8_t(j==0?-m:(j*9)%(m+1));
        TEST(pol::mlp_block(b,out));
        TEST(pol::mlp_block(b,b) && !std::memcmp(b,out,18));
        TEST((out[2]&15)==(m?0:8));
        for(int j=0;j<32;++j) {
            const int q=int((out[2+j%16]>>(4*(j/16)))&15)-8;
            const float v=.25f*(j==0?-m:(j*9)%(m+1));
            TEST(std::abs(q*(m/32.f)-v)<=m/32.f+1.e-6f);
        }
    }
    uint8_t b[34]={0,124};
    TEST(!pol::mlp_block(b,b));
}
void guess() {
    const pol::Guess g{503,42,2};
    TEST(g.matches(503,42,2) && !g.matches(503,41,2) && !g.matches(503,42,3));
    TEST(!g.matches(504,42,2) && !pol::Guess{}.matches(503,42,2));
    for(int hit:{0,1}) {
        int live=500;
        if(g.matches(live+3,42,1+hit)) TEST(live==500);
        live+=3;
        TEST(live==503);
    }
}
// Simulate the packed weight planes independently of the 34-byte source blocks.
void q8_inplace() {
    TEST(!pol::q8_exact_shape(8,512,2048,0,0));
    TEST(!pol::q8_exact_shape(8,512,2048,512,4096));
    TEST(!pol::q8_exact_shape(8,512,2048,528,2048));
    TEST(!pol::q8_exact_shape(9,512,2048,512,2048));
    TEST(!pol::q8_exact_shape(8,512,1024,512,1024));
    bool changed=false;
    for (int k : {2048,4096}) for (int m : {4,5,7,8}) {
        TEST(pol::q8_exact_shape(m,512,k,512,k));
        const int nb=k/32, blocks=16*nb;
        std::vector<int8_t> raw(blocks*34), packed(blocks*34);
        for (int z=0;z<blocks;++z) {
            uint16_t scale=uint16_t(0x2800+((z*197)%4608));
            std::memcpy(&raw[z*34],&scale,2);
            for(int i=0;i<32;++i) raw[z*34+2+i]=int8_t((97*z+i*61)%255-127);
            std::memcpy(&packed[z*32],&raw[z*34+2],32);
            std::memcpy(&packed[blocks*32+z*2],&raw[z*34],2);
        }
        auto scale=[](const int8_t* p) { uint16_t h; std::memcpy(&h,p,2); return mih::h2f(h); };
        auto xs=[](int t,int b) { return mih::h2f(uint16_t(0x2200+(541*t+13*b)%3072)); };
        auto x=[](int t,int b,int j) { return (17*t+7*b+j*89)%255-127; };
        auto fold=[](float* a,int width){
            for(int step=width/2;step;step/=2) for(int j=0;j<step;++j) a[j]+=a[j+step];
            return a[0];
        };
        for (int lane=0;lane<32;++lane) for (int f=0;f<4;++f) {
            const int row=lane/4+(f/2)*8, src=8*(lane&3)+4*(f&1);
            const int token=src/4;
            if(token>=m) continue;
            float ref[32]{}, partial[16]{}, merged[32]{};
            for(int c=0;c<2*nb;++c) {
                const int b=c/2, z=row*nb+b;
                int dot16=0;
                for(int i=c%2*16;i<c%2*16+16;++i)
                    dot16+=raw[34*z+2+i]*x(token,b,i);
                ref[c%32]=std::fma(float(dot16),scale(&raw[34*z])*xs(token,b),ref[c%32]);
            }
            for(int warp=0;warp<8;++warp) {
                float acc[2][2]{};
                for(int start=warp;start<nb;start+=16) for(int phase=0;phase<2;++phase) {
                    const int b=start+phase*8, z=row*nb+b;
                    const float sc=scale(&packed[blocks*32+z*2])*xs(src/4,b);
                    int sums[2]{};
                    for(int h=0;h<2;++h) {
                        for(int j=0;j<4;++j) for(int u=0;u<4;++u) {
                            int q=h*16+j*4+u;
                            sums[h]+=packed[z*32+q]*x(token,b,q);
                        }
                        acc[phase][h]=std::fma(float(sums[h]),sc,acc[phase][h]);
                    }
                    merged[b%32]=std::fma(float(sums[0]+sums[1]),sc,merged[b%32]);
                }
                for(int h=0;h<2;++h) partial[warp*2+h]=acc[0][h]+acc[1][h];
            }
            const float want=fold(ref,32);
            TEST(fold(partial,16)==want);
            changed |= fold(merged,32)!=want;
        }
    }
    TEST(changed);
}
void kv6_exact() {
    uint32_t code[3]={0,409600,819200}, sc[3]={393216,802816,1212416};
    TEST(pol::kv6_layout(2048,512,1228800,code,sc));
    TEST(!pol::kv6_layout(2048,512,1228799,code,sc));
    ++sc[2]; TEST(!pol::kv6_layout(2048,512,1228800,code,sc)); --sc[2];
    std::vector<uint32_t> slab(1228800/4);
    for(size_t j=0;j<slab.size();++j) slab[j]=0x6da41f3du*uint32_t(j+71);
    bool lossy=false;
    for(int role=0;role<3;++role) {
        int nb=role==2 ? 4:16, nr=8192/nb;
        for(int row : {0,7,8,nr-9,nr-1}) for(int cb=0;cb<nb;++cb) {
            const int ix=row*nb+cb;
            const auto* w=slab.data()+code[role]/4+ix*12;
            const uint16_t ds=uint16_t(0x3200+(ix*59)%1536);
            std::memcpy(reinterpret_cast<uint8_t*>(slab.data())+sc[role]+ix*2,&ds,2);
            TEST(code[role]+(ix+1)*48<=sc[role] && sc[role]+(ix+1)*2<=code[role]+409600);
            for(int t=0;t<4;++t) {
                uint32_t seg[4]={w[t*3],w[t*3+1],w[t*3+2],w[((t+1)&3)*3]};
                for(int j=0;j<16;++j) {
                    uint32_t oracle=0;
                    for(int b=0;b<32;++b) {
                        const int pos=(96*t+6*j+b)%384;
                        oracle|=((w[pos/32]>>(pos%32))&1u)<<b;
                    }
                    const auto bits=mih::tc_window<6>(seg,j);
                    TEST(bits==oracle);
                    const auto pair=mih::c2_pair_r<6>(bits,mih::kHMask,mih::kHXor);
                    float ref[4]; mih::lane_values_c2<6>(mih::lane_bits<6>(w,8*t+j/2),1.f,ref);
                    for(int h=0;h<2;++h) {
                        float a=mih::h2f(uint16_t(pair>>(16*h)));
                        TEST(a*mih::h2f(ds)==ref[(j&1)*2+h]*mih::h2f(ds));
                        lossy|=std::round(a*127.f)/127.f!=a;
                    }
                }
            }
        }
    }
    TEST(lossy);
    // Four groups of two K fragments per activation. Down uses the packed group stride.
    for(int cb=0;cb<4;++cb) for(int n=0;n<8;++n) for(int j=0;j<128;++j) {
        int lane=n*4+j/32;
        TEST(mih::xbf_index(cb,n,j)==size_t((cb*128+(j/8%4)*32+lane)*8+j%8));
    }
}
void draft_bounds() {
    using A=pol::DraftMap;
    std::array<int,A::words> seen{};
    for(int i=0;i<A::rows;++i) {
        for(int off:{0,A::prob,A::second,A::prob2,A::entropy,A::lse})
            TEST(++seen.at(off+i)==1);
        for(int j=0;j<A::topk;++j) for(int off:{A::ids,A::logits})
            TEST(++seen.at(off+i*A::topk+j)==1);
    }
    TEST(seen.back()==1 && A::words==576);
    for(int n=1;n<=15;++n) {
        TEST(pol::interleave_head(14,n)==(n>=2 && n<=8));
        TEST(!pol::interleave_head(8,n));
    }
    for(int plan:{0,1,2}) {
        TEST(pol::plan_groups(plan,true)==1);
        TEST(pol::plan_groups(plan,false)==(plan==2 ? 2 : 1));
    }
}
void short16() {
    constexpr int Vocab=248320, Base=98304, K=16384;
    pol::Shortlist a;
    a.cap=K; a.used.resize(Vocab);
    for(int j=0;j<Base;++j) a.base.push_back(j);
    std::vector<int> ids(6200);
    for(size_t j=0;j<ids.size();++j) ids[j]=int(120000+j);
    a.refresh(ids.data(),ids.size(),true);
    TEST(a.rows.size()==K && a.has(12287) && !a.has(12288));
    TEST(!a.has(122103) && a.has(122104) && a.has(126199));
    TEST(pol::head_width(int(a.rows.size()),Base,Vocab)==K);
    TEST(pol::head_width(0,Base,Vocab)==Base && pol::head_width(0,0,Vocab)==Vocab);
    TEST(!a.has(200000) && !pol::draft_retry(a.rows.back(),Vocab,.85f,.15f));
    TEST(pol::draft_retry(-1,Vocab,.85f,.15f) && pol::draft_retry(Vocab,Vocab,.85f,.15f));
    TEST(pol::draft_retry(42,Vocab,.14f,.15f) && pol::draft_retry(42,Vocab,NAN,.15f));
    auto b=a;
    int prompt[]={170000,170000,200000};
    b.refresh(prompt,3,true);
    TEST(b.has(170000) && !b.has(126199) && b.rows.size()==K && !a.has(170000));
    pol::trace("test_short16",K,Base);
    pol::trace("test_short16",K,Base);
}
void tree16() {
    for(int nodes:{10,12,16}) {
        const auto cap=pol::tree_windows(8,8,8,nodes);
        TEST(cap.verify==nodes && cap.draft==8);
        TEST(pol::tree_windows(nodes,8,4,nodes).draft==4);
        int32_t parent[16], words[2], hist[16*5]{};
        const M root{{{.1,.3,.7},{.8,1.1,-1},{2,-3,4}}};
        M clone[16], spine=root;
        for(int t=0;t<nodes;++t) {
            int p=parent[t]=t<8?t-1:(15-t)%7;
            clone[t]=p<0?root:clone[p];
            serial(clone[t],step(t,3));
            if (t<8) for(int j=0;j<5;++j) hist[t*5+j]=100*t+j;
            else {
                TEST(pol::leaf_history(hist,5,8,t,p,500+t));
                for(int j=0;j<4;++j) TEST(hist[5*t+j]==100*p+j+1);
                TEST(hist[5*t+4]==500+t);
            }
        }
        TEST(pol::tree_order(parent,nodes,8,words));
        int seen=0, last=-1;
        for(int j=0;j<nodes;++j) {
            const int t=(uint32_t(words[j/8])>>((j%8)*4))&15;
            TEST(t<nodes && !(seen&(1<<t)) && last==parent[t]);
            seen|=1<<t;
            M tmp=spine;
            serial(tmp,step(t,3));
            TEST(tmp==clone[t]);
            if(t<8) { spine=tmp; last=t; }
            else {
                TEST(spine==clone[last] && tree::leaf_commit(t,nodes,8,last+1,parent));
                M replay=root;
                for(int r=0;r<=last;++r) serial(replay,step(r,3));
                serial(replay,step(t,3));
                TEST(replay==clone[t]);
            }
        }
        TEST(spine==clone[7] && seen==(1<<nodes)-1);
        parent[8]=8;
        TEST(!pol::tree_order(parent,nodes,8,words));
        TEST(!pol::leaf_history(hist,5,8,8,8,0));
    }
}
void score_order() {
    for(int n:{1,7,8,9,127,128,129,2047,2048,2049,4099}) {
        std::vector<float> y(n), ref(n), score(n), expected(n);
        float state=1.75f, serial_state=state, slots[2]{};
        auto apply=[](float& s,int t,float& d2){
            const float a=(t%17==7 || t%17==8 || t==2048)?0.f:.973f;
            float u=(float(t%31)*.3f-a*(s*.45f))*.78f;
            d2=std::fma(u,u,0.f);
            s=std::fma(a,s,.45f*u);
            return s*.2f;
        };
        int barriers=0;
        for(int t=0;t<n;++t) ref[t]=apply(serial_state,t,expected[t]);
        for(int start=0;start<n;start+=2048) {
            const int end=std::min(start+2048,n);
            for(int base=start;base<end;base+=8) {
                int size=std::min(8,end-base);
                for(int i=0;i<size;++i) {
                    ++barriers;
                    if (i) y[base+i-1]=slots[(i-1)&1];
                    slots[i&1]=apply(state,base+i,score[base+i]);
                    if(i+1==size) { ++barriers; y[base+i]=slots[i&1]; }
                }
            }
        }
        TEST(y==ref && expected==score && state==serial_state);
        TEST(barriers==n+(n+7)/8);
    }
    // Even positive FP32 score terms can change under reassociation.
    volatile float unit=1.f, half_ulp=0x1p-24f;
    float l=(unit+half_ulp)+half_ulp, r=unit+(half_ulp+half_ulp);
    TEST(l!=r);
}
void self() {
    for(int start=1;start<=20;++start) {
        pol::SelfPlan p{start,40-start};
        int count=0;
        for(int j=0;j<40;++j) { TEST(p.take(j)==p.take(39-j)); count+=p.take(j); }
        TEST(count==2*start);
    }
    pol::SelfPlan bad{8,33};
    TEST(!bad.valid() && !bad.take(0));
}
}
int main(int argc,char** argv) {
    try {
        if(argc==2) {
            const std::string name=argv[1];
            struct Case { const char* name; void(*run)(); };
            const Case suite[]={{"wy",wy},{"q8",q8},{"kv6",kv6},{"shortlist",shortlist},{"branches",branches},
                                {"compact",compact},{"pages",pages},{"packed",packed},{"guess",guess},{"self",self},
                                {"q8_inplace",q8_inplace},{"kv6_exact",kv6_exact},{"short16",short16},{"draft_bounds",draft_bounds},
                                {"tree16",tree16},{"score_order",score_order}};
            for(const auto& t:suite) if(t.name==name) {t.run(); return 0;}
        }
        return 2;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}

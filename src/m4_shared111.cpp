// SPDX-License-Identifier: Apache-2.0
#include "haro/kv/m4_shared111.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <new>
#include <stdexcept>

namespace haro::kv::shared111 {
using namespace w100;
namespace {
constexpr U64 M=1048576;
void check(bool ok,const char* s){if(!ok)throw std::invalid_argument(s);}
U64 padded(U64 n){return haro111::divup(n,alignment)*alignment;}
U32 index(U32 layer){
    check(layer<40 && layer%4==3,"non-QSA index");
    return (layer/4)%2;
}
bool same(Batch a,Batch b){
    return a.session==b.session && a.generation==b.generation && a.layer==b.layer && a.raw==b.raw;
}
void ids(const Ids& a,U64 limit,U32 count){
    check(a.size()==count,"selection count");
    for(U32 i=0;i<count;++i)
        check(a[i]<limit && std::find(a.begin(),a.begin()+i,a[i])==a.begin()+i,"selection id");
}
enum State : U32 { idle, filling_child, child_ready, child_busy, select_page,
                   filling_raw, raw_ready, raw_busy };
}
Account account_1m_k3(const Ticket& t){
    check(t.scheme==Scheme::tree && (t.prefix==262144 || t.prefix==1048576 ||
          t.prefix==2097152 || t.prefix==4194304),"restore image");
    U64 arena=padded(layout(t).disk_initial)+2*bank_bytes+4*alignment;
    U64 metal=11885199360ULL+arena+ring_bytes,pressure=14722339328ULL+arena;
    return {arena,metal,pressure,std::min(12124*M-metal,14336*M-pressure)};
}
void check_sample(Account a,U64 extra,U64 metal,U64 pressure,U64 other,U64 before,
                  U64 after,U64 gap,U32 downconv){
    check(a.metal<12124*M && a.pressure<14336*M && extra<a.extra_exclusive &&
          extra<12124*M-a.metal && extra<14336*M-a.pressure &&
          metal<12124*M && pressure<14336*M && other<=2048*M && before==after &&
          gap<=1750000 && !downconv,"pressure or continuity");
}
void require_pack(PackEvidence e){
    check(e.bytes==8556383232ULL && e.top1>=0.89 && e.top1<=1 && e.kl>=0 && e.kl<=0.21 &&
          e.lanes==32 && e.metadata_ok && e.reader_exact && !e.lut,"pack not qualified");
}
U64 role_offset(U32 l,U32 e,U32 role){
    check(l<40 && e<256 && role<3,"expert role");
    return haro111::expert(l,e,role);
}
Region::Region(U64 bytes):size_(bytes){
    check(bytes && bytes<=132972544 && bytes%alignment==0,"arena length");
    storage_.reset(static_cast<Byte*>(::operator new(std::size_t(bytes),std::align_val_t(alignment))),
        [](Byte* p){::operator delete(p,std::align_val_t(alignment));});
}
void Region::bind(std::shared_ptr<void> handle,const void* contents,U64 n,bool shared,bool blit){
    check(handle && !bound() && shared && !blit && contents==data() && n==size_,"nonshared mapping");
    buffer_=std::move(handle);
}
Use::Use(Region& r):mem_(r){
    check(r.bound() && !r.in_use_,"mapping in use");
    r.in_use_=true;
}
Use::~Use(){mem_.in_use_=false;}
Ring::Ring(Region& m,U64 owner,U64 epoch,U64 next):
    claim_(m),mem_(m),owner_(owner),epoch_(epoch),lo_(next),hi_(next){
    check(owner && epoch && m.bound() && m.size()==ring_bytes,"ring binding");
}
Row Ring::issue(U64 key){
    check(key<table_rows && haro111::available(lo_,hi_),"ring full or invalid key");
    auto t=hi_++;
    auto* s=::new(static_cast<void*>(mem_.data()+haro111::offset(t))) Slot{};
    s->ticket=t;s->key=key;s->state=2;
    return {owner_,epoch_,t,key};
}
Slot& Ring::checked(Row id,U32 state){
    check(id.owner==owner_ && id.epoch==epoch_ && id.ticket>=lo_ && id.ticket<hi_,"stale row");
    auto* s=std::launder(reinterpret_cast<Slot*>(mem_.data()+haro111::offset(id.ticket)));
    check(s->ticket==id.ticket && s->key==id.key && s->state==state,"row not live");
    return *s;
}
Byte* Ring::destination(Row r){auto& s=checked(r,2);s.state=4;return s.row;}
void Ring::publish(Row r,U64 n){
    auto& s=checked(r,4);
    if(n!=row_bytes){s.state=3;throw std::invalid_argument("short row");}
    std::atomic_thread_fence(std::memory_order_release);s.state=1;
}
void Ring::cancel(Row r){
    check(r.ticket>=lo_ && r.ticket<hi_,"stale cancellation");
    auto* s=std::launder(reinterpret_cast<Slot*>(mem_.data()+haro111::offset(r.ticket)));
    checked(r,s->state==4?4:2).state=3;
}
Ring::Read Ring::acquire(Row r){
    auto& s=checked(r,1);
    check(s.leases!=UINT32_MAX,"lease overflow");
    ++s.leases;
    std::atomic_thread_fence(std::memory_order_acquire);
    return Read(*this,r,s.row);
}
void Ring::drop(Row r){auto& s=checked(r,1);check(s.leases>0,"no reader");--s.leases;}
Ring::Read::~Read(){ring_.drop(row_);}
void Ring::retire(Row r){
    check(r.ticket==lo_ && lo_<hi_,"oldest only");
    auto* record=std::launder(reinterpret_cast<Slot*>(mem_.data()+haro111::offset(lo_)));
    auto& s=checked(r,record->state==3?3:1);
    check(!s.leases,"row still leased");s.state=0;++lo_;
}
void Ring::reset(U64 epoch){
    check(lo_==hi_ && epoch>epoch_,"epoch not drained");
    epoch_=epoch;lo_=hi_=0;
}
Image::Image(Region& mem,const Ticket& t,Source& src):
    claim_(mem),mem_(mem),ticket_(t),layout_(layout(t)),base_(padded(layout_.disk_initial)){
    check(mem.bound() && t.owner && t.epoch && mem.size()==account_1m_k3(t).arena,"restore binding");
    check(src.size()==layout_.disk_full &&
          src.read_at(0,mem.data(),std::size_t(layout_.disk_initial))==layout_.disk_initial,"initial read");
    Header h;
    std::memcpy(h.data(),mem.data(),h.size());validate(h,t,Medium::nvme,src.size());
    std::memset(mem.data()+layout_.initial,0,std::size_t(base_-layout_.initial));
    std::memset(mem.data()+base_+2*bank_bytes,0,4*alignment);
    for(U32 z=0;z<2;++z)
        ::new(static_cast<void*>(mem.data()+base_+2*bank_bytes+z*304*sizeof(Entry))) Entry[304]{};
    std::atomic_thread_fence(std::memory_order_release);
}
Entry* Image::entries(U32 layer){
    return std::launder(reinterpret_cast<Entry*>(mem_.data()+base_+2*bank_bytes+
                                                index(layer)*304*sizeof(Entry)));
}
Image::Bank& Image::checked(Batch id,U32 phase){
    auto& b=banks_[index(id.layer)];
    check(!failed_ && same(id,b.id) && b.phase==phase,"stale bank or invalid phase");
    return b;
}
Batch Image::children(U32 layer,const Roots& roots){
    U32 z=index(layer);
    check(!failed_ && layer==3+4*next_ && !banks_[z].phase,"busy or unordered bank");
    for(auto& r:roots)ids(r,layout_.u,128);
    Batch id{ticket_.owner,ticket_.epoch,layer};
    banks_[z]={id,filling_child,0};++next_;
    auto* a=entries(layer);
    for(U32 j=0;j<256;++j){
        U32 h=j/128,k=roots[h][j%128];
        a[j]={id.session,id.generation,layout_.child(Medium::nvme,layer,h,k),
            base_+z*bank_bytes+j*8192,layer,h,j,k,432*layout_.valid(k),8192,0,0};
    }
    return id;
}
View Image::descriptors(Batch id)const{
    auto& b=banks_[index(id.layer)];
    check(!failed_ && same(id,b.id) && b.phase,"descriptor lease");
    const Entry* a=std::launder(reinterpret_cast<const Entry*>(mem_.data()+base_+2*bank_bytes+
                                                              index(id.layer)*304*sizeof(Entry)));
    return {mem_.data(),a,b.phase>=filling_raw?304u:256u};
}
Byte* Image::destination(Batch id,U32 rank){
    checked(id,rank<256?filling_child:filling_raw);
    check(rank<304,"invalid rank");
    auto& a=entries(id.layer)[rank];
    check(a.state==0,"duplicate writer");a.state=1;
    return mem_.data()+a.destination;
}
void Image::fail(){failed_=true;}
void Image::filled(Batch id,U32 rank,U64 n){
    auto& b=checked(id,rank<256?filling_child:filling_raw);
    check(rank<304,"bad rank");
    auto& a=entries(id.layer)[rank];
    if(a.state!=1 || n!=a.span){fail();throw std::invalid_argument("completion error");}
    std::memset(mem_.data()+a.destination+a.valid,0,a.span-a.valid);
    a.state=2;
    if(++b.done==(rank<256?256u:48u)){
        std::atomic_thread_fence(std::memory_order_release);
        b.phase=rank<256?child_ready:raw_ready;
    }
}
View Image::submit(Batch id){
    auto& b=checked(id,banks_[index(id.layer)].phase);
    check(b.phase==child_ready || b.phase==raw_ready,"incomplete fill");
    std::atomic_thread_fence(std::memory_order_acquire);
    b.phase=b.phase==child_ready?child_busy:raw_busy;
    return descriptors(id);
}
void Image::complete(Batch id,bool success){
    auto& b=banks_[index(id.layer)];
    check(same(id,b.id) && (b.phase==child_busy || b.phase==raw_busy),"no reader");
    if(!success)fail();
    b.phase=(failed_ || b.phase==raw_busy)?idle:select_page;
}
Batch Image::pages(Batch id,const Ids& pages){
    auto& b=checked(id,select_page);
    ids(pages,layout_.p,48);
    auto* a=entries(id.layer);U32 z=index(id.layer);
    for(U32 j=0;j<48;++j)
        a[j+256]={id.session,id.generation,layout_.raw(Medium::nvme,id.layer,pages[j]),
            base_+z*bank_bytes+256*8192+j*36864,id.layer,2,j+256,pages[j],36864,36864,1,0};
    b.phase=filling_raw;b.done=0;b.id.raw=true;return b.id;
}
bool Image::drained()const{return banks_[0].phase==idle && banks_[1].phase==idle;}
void Image::abort_after_io_drain(){
    fail();
    for(auto& b:banks_)if(b.phase!=child_busy && b.phase!=raw_busy)b.phase=idle;
}
} // namespace haro::kv::shared111

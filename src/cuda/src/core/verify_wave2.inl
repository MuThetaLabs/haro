// SPDX-License-Identifier: Apache-2.0
// Included in verify.cpp. One synchronous owner per verifier. No narrow graph
// or fixed-width tree descriptor sees a logical wavefront extent.
#include "haro/core/ri548.hpp"
namespace haro::wave2 {
using namespace haro::kernels;
inline void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
inline void check_cuda(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
inline void copy(void* to,const void* from,size_t bytes,cudaStream_t stream) {
    if (bytes) check_cuda(cudaMemcpyAsync(to,from,bytes,cudaMemcpyDeviceToDevice,stream));
}
struct Wave2Arena {
    Layout l{0};
    uint8_t* work6=nullptr;
    cudaEvent_t owners6[11]{};
    uint32_t* parent6() const {return reinterpret_cast<uint32_t*>(work6+::haro::kernels::mih6::scratch(l.cap));}
    uint32_t* stamps6() const {return parent6()+1024+32*l.cap;}
    std::vector<::haro::kernels::mih6::ImageCopy> copies6;
    std::vector<uint32_t> receipts6;
    bool valid6=false;
    void reserve6() {
        if(!work6)check_cuda(cudaMalloc(reinterpret_cast<void**>(&work6),w3::extra(l.cap)));
        for(unsigned i=0;i<w3::owners(l.cap);++i)if(!owners6[i])
            check_cuda(cudaEventCreateWithFlags(&owners6[i],cudaEventDisableTiming));
    }
    uint8_t *mem=nullptr,*frames=nullptr;
    size_t total=0;
    int device=-1;
    int path_step[max_rows]{};
    uint64_t generation=0;
    uint32_t nonce=0;
    bool pending=false,broken=false;
    Forest flight{};
    Result result{};
    core::SessionState* slot[max_rows]{};
    w2::Slot root_state[max_rows]{};
    w2::Slot* directory() const {
        // 60 words of position metadata per row at most. Start at 64.
        return reinterpret_cast<w2::Slot*>(bank<uint32_t>(proposals)+64*l.cap);
    }
    cudaStream_t stream=nullptr;
    // Each executable covers only plan + panels. The topology, position,
    // sampler and sequence state are never baked into these graphs.
    cudaGraphExec_t pieces[40]{};
    std::vector<u64> key;
    std::vector<float> embeddings;
    std::vector<int32_t> steps,positions,tokens;
    std::mutex mutex;
    void drop_graphs() {
        for(auto& graph:pieces) if(graph) {cudaGraphExecDestroy(graph);graph=nullptr;}
        key.clear();
    }
    void release() {
        if (stream && (frames||mem)) cudaStreamSynchronize(stream);
        drop_graphs();
        for(auto& e:owners6)if(e){cudaEventDestroy(e);e=nullptr;}
        if(work6)cudaFree(work6);
        work6=nullptr;valid6=false;
        if(frames) cudaFree(frames);
        if(mem) cudaFree(mem);
        frames=mem=nullptr;total=0;pending=false;
    }
    ~Wave2Arena() {release();}
    void allocate(int gpu,cudaStream_t cs,int c,int nr,bool single=false) {
        static std::mutex allocation;
        std::lock_guard<std::mutex> lock(allocation);
        require(!broken && !pending && (!mem || (gpu==device && cs==stream)),"arena busy or stale");
        device=gpu;stream=cs;
        const size_t extra=size_t(nr-1)*63*MiB;
        Layout wanted(c,single);
        require(wanted.cap==c && c>0,"arena capacity");
        const bool reuse=mem && c==l.cap && l.bytes==wanted.bytes && total>=wanted.bytes+extra && nonce<max_nonce;
        if(!reuse && mem) release();
        size_t avail=0,all=0;
        check_cuda(cudaMemGetInfo(&avail,&all));
        const u64 limit=all>=92ull<<30 ? cap120 : cap86;
        const u64 reserve=256*MiB;
        u64 a=0,b=0;
        require(avail<=all && all-avail<=limit && reserve<=std::min<u64>(avail,limit-(all-avail)),"VRAM reserve");
        if (!reuse) {
            // cudaMalloc is fully backed. Charge rounding conservatively,
            // then check free memory again after allocation and graph capture.
            if(single) {
                require(nr==1 && align(wanted.bytes,2*MiB,a) &&
                        a<=std::min<u64>(avail,limit-(all-avail))-reserve,"RI548 VRAM admission");
            } else require(admit(wanted,limit,all-avail,avail,reserve,extra,2*MiB,a,b),"VRAM admission");
            total=size_t(a)+extra;
            if(cudaMalloc(reinterpret_cast<void**>(&mem),total)!=cudaSuccess) {
                cudaGetLastError();release();throw std::runtime_error("arena backing");
            }
            if(b && cudaMalloc(reinterpret_cast<void**>(&frames),b)!=cudaSuccess) {
                cudaGetLastError();release();throw std::runtime_error("DFS backing");
            }
            l=wanted;++generation;nonce=0;
        }
        ++nonce;
        recheck();
    }
    void recheck() const {
        size_t avail=0,all=0;
        check_cuda(cudaMemGetInfo(&avail,&all));
        const u64 limit=all>=(92ull<<30) ? cap120 : cap86;
        require(avail<=all && avail>=256*MiB && all-avail<=limit-256*MiB,"VRAM after allocation");
    }
    template<class T=float> T* bank(Bank id) const {return l.a[id].view<T>(mem,l.bytes);}
    template<class T=int32_t> T* table(Route id) const {return l.r[id].view<T>(bank(route),l.a[route].bytes);}
    w2::Tree tree() const {
        return {reinterpret_cast<Node*>(mem+64),table<Binding>(binding),table<u32>(events),
                int(flight.h.rows),int(flight.h.event_count),l.cap,
                flight.single()?directory():nullptr};
    }
    float* taps(int j) const {
        return j<2 ? bank(tap)+j*2048*l.cap : bank(lane)+(3*8192+(j-2)*2048)*l.cap;
    }
    void upload() {
        auto& h=flight.h;
        auto put=[&](void* dst,const void* x,size_t n){
            check_cuda(cudaMemcpyAsync(dst,x,n,cudaMemcpyHostToDevice,stream));
        };
        put(mem,&h,sizeof h); put(mem+64,flight.node,16*h.rows);
        put(table(binding),flight.bind,16*h.rows);
        if(flight.single()) {
            for(unsigned r=0;r<h.root_count;++r) {
                auto& q=slot[r]->qsa_states[0];
                root_state[r]={work6?root_state[r].state:slot[r]->gdn_state,q.k_q4,q.v_q4};
            }
            put(directory(),root_state,sizeof(w2::Slot)*h.root_count);
        } else put(table(roots),flight.lease,128*h.root_count);
        put(table(events),flight.code,4*h.event_count);
        u32 words[64]{};words[4]=nonce;words[5]=nonce*41;
        put(table(ctrl),words,sizeof words);
        check_cuda(cudaStreamSynchronize(stream));
    }
    template<class Launch>
    void panels(int layer,Launch launch) {
        static const bool record=v095::enabled("HARO_RI510_W2_GRAPH");
        if (!record) {require(launch(),"panel dispatch");return;}
        if (!pieces[layer]) {
            cudaGraph_t graph=nullptr;
            check_cuda(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            const bool ok=launch();
            auto rc=cudaStreamEndCapture(stream,&graph);
            if (rc!=cudaSuccess || !graph || !ok) {
                if (graph) cudaGraphDestroy(graph);
                throw std::runtime_error("panel graph capture");
            }
            rc=cudaGraphInstantiate(&pieces[layer],graph,nullptr,nullptr,0);
            cudaGraphDestroy(graph);
            check_cuda(rc);
        }
        check_cuda(cudaGraphLaunch(pieces[layer],stream));
    }
};
} // namespace haro::wave2
namespace haro::core {
namespace w=::haro::wave2;
void Verifier::release_forest() {
    if (!wave2_) return;
    int previous=-1;cudaGetDevice(&previous);
    if(device_>=0 && previous!=device_) cudaSetDevice(device_);
    delete wave2_; wave2_=nullptr; wave2_taps_=nullptr;
    if(previous>=0 && previous!=device_) cudaSetDevice(previous);
}
void Verifier::discard_forest() {
    if (wave2_) { std::lock_guard<std::mutex> lock(wave2_->mutex);wave2_->pending=false; }
    wave2_taps_=nullptr;
}
SessionState* Verifier::forest_slot(const w::Forest& f,int r) const {
    auto slot=f.lease[r].slot;
    if (!f.single() && f.h.root_count==1 && slot==0) return ss_;
    return slot<slots_.size() ? slots_[slot] : nullptr;
}
bool Verifier::transfer6(bool publish) {
    namespace mm=::haro::kernels::mih6;
    auto& a=*wave2_;
    const auto rows=a.flight.h.rows;
    auto& list=a.copies6;
    list.clear();
    if(!roots6_ || !rows || rows>512 || (publish && !a.valid6))return false;
    // The head scratch is dead before embedding and after the head fence.
    // Its first use is ordered after the complete snapshot on the same stream.
    for(int pass=0;pass<2;pass++)for(unsigned j=0;j<rows;++j) {
        const auto index=unsigned(a.flight.lease[j].slot)+1;
        if(index>=banks6_.size())return false;
        auto& bank=banks6_[index];
        if(bank.root!=a.slot[j] || bank.fields.front().live!=a.slot[j]->gdn_state)return false;
        for(unsigned u=0;u<bank.fields.size();u++)if((u!=0)==bool(pass)) {
            const auto& f=bank.fields[u];
            auto* live=static_cast<uint32_t*>(f.live);
            if(f.pooled)live+=size_t(w3::pool_start(a.flight.lease[j].pos))*128;
            auto* tmp=reinterpret_cast<uint32_t*>(bank.data+f.offset);
            if(!f.bytes || f.bytes%4 || f.bytes/4>UINT32_MAX)return false;
            list.push_back({publish?live:tmp,publish?tmp:live,unsigned(f.bytes/4)});
        }
    }
    auto* dev=a.bank<mm::ImageCopy>(w::head_tmp);
    const auto bytes=sizeof(mm::ImageCopy)*list.size();
    return bytes<=a.l.a[w::head_tmp].bytes &&
        cudaMemcpyAsync(dev,list.data(),bytes,cudaMemcpyHostToDevice,cs_)==cudaSuccess &&
        !mm::copy556_forest(dev,rows,unsigned(list.size()),cs_);
}
bool Verifier::reserve_singletons(const std::vector<SessionState*>& sessions,std::string& err) {
    try {
        const int n=int(sessions.size());
        const bool six=mih6_generation_!=0;
        if(six)w::require(codec6_==w3::Codec::forest && w3::batch() && ticket6_ && !partial6_ &&
            !splat6_ && !ri549_6_ && n>=32 && n<=512 && descriptors6_ && hits_.blob==16 &&
            fusion6_==unsigned(ri556::Mode::segment) && ar_live() && mih6_bound(err),"RI556 resident singleton contract");
        else w::require(ri548::enabled(n) && w::bucket(n) && mih_ && mih_->active() && mih_->is_mih5()
            && mih_->base_vram_ptr() && mih_->base_vram_ptr()==hits_.cache_base &&
            kernels::mih5::v3::options().approx && ar_live(),"RI548 needs resident MIH5 with V3_APPROX");
        w::require(slots_.empty() && g_ && ss_ && cs_ && haro_gdn_state_q8() &&
                   gdn_state_layer_u32(*g_)==ri548::state_words,"RI548 needs Q8-128");
        // The caller carved a single slab of disjoint, individually bound sessions.
        // No legacy per-slot commit buffers, graph captures or replay shadows.
        slots_=sessions;
        if(six) {
            stride6_=w3::image_bytes(int(ss_->max_cells));
            w::require(!roots6_ && stride6_ && size_t(n)<=SIZE_MAX/stride6_,"RI556 shadow overflow");
            w::check_cuda(cudaMalloc(reinterpret_cast<void**>(&roots6_),stride6_*n));
            for(auto* root:sessions)if(!root || root==ss_ || !init6(root,err))return false;
            w::require(banks6_.size()==size_t(n+1),"RI556 aliased owner");
        }
        slot_sp_.assign(n,sampling_);
        slot_bias_dev_.assign(n,nullptr);
        slot_tail_.assign(n,{});
        auto trial=std::make_unique<w::Forest>();
        ri548::begin(*trial,n);
        for(int r=0;r<n;++r) {
            slot_sp_[r].greedy=true;
            w::require(sessions[r] && sessions[r]->max_cells==ss_->max_cells &&
                       bind_forest(*trial,r,r,0,int(ss_->max_cells),1,1) &&
                       ri548::append(*trial,r,0,1),"RI548 invalid slot boundary");
        }
        if(!trial->build(n,32,n,1,1) || !supports_forest(*trial,err)) return false;
        if (!wave2_) wave2_=new w::Wave2Arena;
        w::check_cuda(cudaSetDevice(device_));
        wave2_->allocate(device_,cs_,w::bucket(n),1,true);
        if(six) {
            wave2_->reserve6();wave2_->recheck();
            std::fprintf(stderr,"RI556 MIH6 slots=%d shadow=%llu work=%llu arena=%llu\n",n,
                (unsigned long long)stride6_*n,(unsigned long long)w3::extra(w::bucket(n)),(unsigned long long)wave2_->total);
        }
        return true;
    } catch(const std::exception& ex) {err=ex.what();return false;}
}
bool Verifier::supports_forest(const w::Forest& f,std::string& why) const {
    using namespace haro::kernels;
    const bool six=mih6_generation_!=0;
    const auto o=f.single() ? w::Options{int(slots_.size()),32} : w::options();
    auto reject=[&](const char* s){why=s;return false;};
    if(!o.rows || f.h.rows<1 || f.h.rows>unsigned(o.rows) || f.h.tile!=unsigned(o.tile) ||
       f.h.root_count<1 || (f.single() ? (!ri548::enabled(o.rows) || f.h.root_count!=f.h.rows ||
       f.h.rows>w::max_rows || tap_on_) : f.h.root_count>w::max_roots) || !cs_ || !ss_ || !wt_ || !g_ ||
       next_ || lb_ || le_!=40 || fl_active_ || retain_rec_ || batch_rec_ || partb_state_ ||
       !ar_on() || !mih_ || !mih_->active() || mih_->engram_proj_active() ||
       (six ? (!f.single() || !roots6_ || !ticket6_ || !descriptors6_ || partial6_ || !flight6_.idle() ||
          !mih_->is_mih6() || mih_->mih6_generation()!=mih6_generation_ || !mih_->mih6_file() ||
          hits_.blob!=16 || !mih_->base_vram_ptr() || mih_->base_vram_ptr()!=hits_.cache_base) : (!mih_->is_mih5() ||
       !mih_->base_vram_ptr() || mih_->base_vram_ptr()!=hits_.cache_base || hits_.blob!=8 ||
       (mih_->mih5_clusters()!=8 && mih_->mih5_clusters()!=16) ||
       mih_->mih5_pool_epoch()!=mih5_pool_epoch_ || !::haro::kernels::mih5::v3::options().approx)) || max_t_<1)
        return reject("requires single-device all-resident MIH5, v3 approx and an idle verifier");
    const auto& m=*g_;
    if (m.n_layers!=40 || m.n_embd!=2048 || m.hc!=4 || m.n_expert!=256 || m.n_expert_used!=8 ||
        m.n_ff!=512 || m.n_ff_shexp!=512 || m.ssm_state_size!=128 || m.ssm_v_heads!=32 ||
        m.ssm_k_heads!=16 || m.ssm_conv_channels!=8192 || m.ssm_d_conv!=4 || m.ssm_value_dim!=4096 ||
        m.head_dim!=256 || m.idx_q_heads<1 || m.idx_q_heads>32 || m.n_head!=16 || m.n_head_kv!=2 || m.idx_key_dim!=128 || m.idx_block!=4 ||
        n_vocab_!=w::vocab || NG_HC_DIM!=8192 || NG_HIST!=9 || !native_embed() ||
        !head_ || !head_->loaded() || head_->type()!=14 || head_->row_bytes()!=1680 ||
        head_->is_split() || head_->fp8_active() || !native_qsa_enabled() || !native_rope_enabled())
        return reject("unsupported geometry, head or projection backend");
    if ((!f.single() && (hist_d_ || !logit_bias_host_.empty() || sampling_.logit_bias ||
        (!sampling_.greedy && sampling_.temperature>0.f))) || sbias_count_ || lora_rt_ || tap_file_ ||
        (tap_on_ && (tap_layers_.size()>5 || f.h.root_count>1)) ||
        (haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f))
        return reject("requires unmodified greedy top-eight target");
    if(f.single() && ss_->ple.ready() && ple_stage() &&
       ((!ss_->ple.w.key_bf16 && !ss_->ple.w.key_native_data) || !ss_->ple.w.value_bf16 ||
        !ple_native_postops_enabled())) return reject("RI548 requires batched PLE postops");
    int q=0;
    for(int l=0;l<40;++l) {
        auto& d=mih_->layer_dispatch(l);
        if (!d.base_resident || !d.base_layer_dev || (!six && !mih_->mih5_layer_bytes(l)) || cvec().covers(l))
            return reject("layer directory or control vector");
        q+=is_qsa_layer(m,l);
    }
    if(q!=10) return reject("layer count");
    for(unsigned r=0;r<f.h.root_count;++r) {
        const auto& lease=f.lease[r]; auto* s=forest_slot(f,r);
        if(f.single() || f.h.root_count>1) {
            if(lease.slot>=slot_sp_.size()) return reject("unbound batch slot");
            const auto& sampling=slot_sp_[lease.slot];
            if(!sampling.greedy || sampling.logit_bias) return reject("batch sampler");
        }
        if(!s || s->k!=8 || !s->gdn_state || s->gdn_ord0 || s->gdn_alloc!=30 ||
           s->qsa_ord0 || s->qsa_alloc!=10 || !s->qsa_states || lease.limit>s->max_cells || lease.model!=(six?mih6_generation_:mih5_pool_epoch_+1) ||
           lease.prev[0]!=s->ple_prev[0] || lease.prev[1]!=s->ple_prev[1] ||
           (ss_->ple.ready() && (!s->ple_hist || !ss_->ple.scratch)))
            return reject("slot capacity, history or generation");
        if(!f.single()) for(unsigned a=0;a<r;++a) {
            auto* other=forest_slot(f,a);
            if (other==s || other->gdn_state==s->gdn_state || (ss_->ple.ready() && s->ple_hist==other->ple_hist))
                return reject("aliased state");
        }
        unsigned live=f.single()?1:0;
        if(!f.single()) for(unsigned j=0;j<f.h.rows;++j) if(f.bind[j].root==r) live=std::max(live,1u+f.node[j].depth);
        for(int j=0;j<10;++j) {
            const auto& st=s->qsa_states[j]; const auto& hot=st.splat;
            tree::DraftCache view{};
            if (!draft_cache_view(st,shapes_of(m),view) || hot.enabled!=ss_->qsa_states[j].splat.enabled ||
                st.kv_rot!=ss_->qsa_states[j].kv_rot) return reject("requires Splat or resident Q4");
            if(!f.single()) for(unsigned a=0;a<r;++a) {
                const auto& b=forest_slot(f,a)->qsa_states[j];
                if(hot.enabled ? hot.hot_ring_k==b.splat.hot_ring_k || hot.hot_ring_v==b.splat.hot_ring_v ||
                    (hot.hot_sink_k && hot.hot_sink_k==b.splat.hot_sink_k) :
                    st.k_q4==b.k_q4 || st.v_q4==b.v_q4 || st.idx_tail==b.idx_tail || st.idx_pooled==b.idx_pooled)
                    return reject("aliased cache");
            }
            if(f.single()) {
                // Fixed byte pitch is checked against every actual layer pointer.
                const auto stride=ri548::q4_layer(int(s->max_cells));
                const auto& zero=s->qsa_states[0];
                if(hot.enabled || uintptr_t(st.k_q4)!=uintptr_t(zero.k_q4)+j*stride ||
                   uintptr_t(st.v_q4)!=uintptr_t(zero.v_q4)+j*stride)
                    return reject("RI548 requires compact resident Q4_0 slots");
            }
            if(hot.enabled) {
                const auto& c=hot.cfg;
                if(!hot.d_counts || hot.host_cold_end<c.sink_len ||
                int64_t(lease.pos)+live-hot.host_cold_end>c.hot_cap ||
                    (size_t(c.sink_len)+c.hot_cap)*2052>60*w::MiB) return reject("hot ring headroom");
            } else {
                const uint64_t end=uint64_t(lease.pos)+live;
                if (st.kv_elastic>=0 || st.n_slots<int64_t((end+3)/4) || st.max_cells<s->max_cells ||
                    st.idx_pooled_rows<int64_t(end/4+2) || ((end+3)&~3ull)*288>60*w::MiB ||
                    (end/4+2)*512+4096>16*48*36864 || shapes_of(m).page_size!=4)
                    return reject("Q4 private page or index bound");
            }
        }
    }
    return true;
}

bool Verifier::bind_forest(w::Forest& f,int r,int slot,int pos,int limit,int allowance,uint64_t epoch) const {
    if (r<0 || r>=(f.single()?w::max_rows:w::max_roots) || slot<0 || pos<0 || limit<=pos || allowance<1 || !epoch) return false;
    auto& l=f.lease[r];
    l.slot=slot;
    auto* st=forest_slot(f,r);
    if (!st) return false;
    l.pos=pos; l.limit=limit; l.allowance=allowance; l.epoch=epoch;
    l.prev[0]=st->ple_prev[0]; l.prev[1]=st->ple_prev[1];
    l.model=mih6_generation_?mih6_generation_:mih5_pool_epoch_+1; l.kv=uintptr_t(st->gdn_state);
    l.tenant=uintptr_t(st); l.tokenizer=uintptr_t(wt_);
    return true;
}
namespace {
using namespace haro::kernels;
struct PrivateIndex {
    int end;
    QsaIndexerBuffers b;
    PrivateIndex(float* base,const QsaState& st,int last,cudaStream_t cs):end(last) {
        b={base,base+384,base+1024,reinterpret_cast<int32_t*>(base+512)};
        w::copy(b.tail,st.idx_tail,384*4,cs);
        w::copy(b.dead,st.idx_dead,128*4,cs);
        w::copy(b.block_pos,st.idx_block_pos,4,cs);
        w::copy(b.pooled,st.idx_pooled,(last/4+2)*512,cs);
    }
    void append(float* raw,const int32_t* steps,int n,const WeightRef* norm,QsaShapes shape,cudaStream_t cs) {
        native_qsa_indexer_append_steps(raw,steps+kStepPos,kStepCount,n,0,
            static_cast<const float*>(norm->data),EPS,b,shape,end,rope_scaling(),cs);
    }
};
}
bool Verifier::run_forest(w::Forest& f,w::Result& result,std::string& err) {
    using namespace haro::kernels;
    namespace m5=::haro::kernels::mih5;
    using w::require; using w::check_cuda;
    using Clock=std::chrono::steady_clock;
    const int T=int(f.h.rows),P=int(f.h.tile),nr=int(f.h.root_count);
    const auto cs=cs_;
    if(!f.build(T,P,nr,1,1)) {err="invalid forest";return false;}
    if(!wait_commit(err)) {err="fatal forest retirement: "+err;return false;}
    if(!supports_forest(f,err)) return false;
    for(int r=0;r<nr;++r) {
        auto& l=f.lease[r];auto* st=forest_slot(f,r);
        if(l.kv!=uintptr_t(st->gdn_state)||l.tenant!=uintptr_t(st)||l.tokenizer!=uintptr_t(wt_)) {
            err="stale root binding";return false;
        }
    }
    if (!wave2_) wave2_=new(std::nothrow) w::Wave2Arena;
    if (!wave2_) {err="arena owner";return false;}
    auto& a=*wave2_;
    std::lock_guard<std::mutex> lock(a.mutex);
    if(a.pending || a.broken) {err="forest outstanding or failed";return false;}
    try {
        check_cuda(cudaSetDevice(device_));
        wave2_taps_=nullptr;
        const int C=w::bucket(f.single()?int(slots_.size()):T);
        a.allocate(device_,cs,C,f.single()?1:nr,f.single());
        f.h.capacity=C;
        f.h.arena=a.generation; f.h.nonce=a.nonce; a.flight=f;
        for(int j=0;j<nr;++j) a.slot[j]=forest_slot(f,j);
        int workers=mih5_workers_,gu=mih5_gu_workers_;
        if(!mih6_generation_ && !workers) {
            cudaDeviceProp d{};check_cuda(cudaGetDeviceProperties(&d,device_));
            workers=d.multiProcessorCount*(d.major>=12 ? 3:6);
            gu=m5::v4::gu_cap(d.multiProcessorCount,workers,m5::v4::options().workers_per_sm);
        }
        const auto* pool=mih_->base_vram_ptr();
        std::vector<w::u64> key={uintptr_t(pool),mih5_pool_epoch_,uintptr_t(cs),a.generation,
            unsigned(T),unsigned(P),unsigned(nr),f.h.flags,mih6_generation_?mih6_schedule_:m5::v4::options().key(),unsigned(workers),unsigned(gu)};
        for(int j=0;j<40;++j) key.push_back(uintptr_t(mih_->layer_dispatch(j).base_layer_dev));
        const bool six=mih6_generation_!=0;
        if(six) {
            a.valid6=false;a.reserve6();
            require(mih6_bound(err) && transfer6(false),"RI556 private snapshot");
            key.insert(key.end(),{mih6_generation_,uintptr_t(a.work6),uintptr_t(roots6_),unsigned(device_),unsigned(C)});
            for(int j=0;j<T;++j) {
                const auto& l=f.lease[j];
                key.insert(key.end(),{l.epoch,l.tenant,l.slot});
                a.root_state[j].state=private6(a.slot[j]->gdn_state);
            }
            a.receipts6.assign(1024*w3::owners(T),0);
            for(unsigned j=0;j<w3::owners(T);++j) {
                key.push_back(uintptr_t(a.owners6[j]));
                a.receipts6[1024*j+4]=w3::ticket(a.nonce,j);
            }
            check_cuda(cudaMemsetAsync(a.parent6(),0,4096,cs));
            check_cuda(cudaMemcpyAsync(a.stamps6(),a.receipts6.data(),4*a.receipts6.size(),cudaMemcpyHostToDevice,cs));
        }
        if(key!=a.key) {a.drop_graphs();a.key=std::move(key);}
        a.upload();
        const auto& g=*g_; const auto s=shapes_of(g);
        const int iq=int(g.idx_q_heads);
        const GrShapes gs{2048,4,g.hc_lr};
        const auto tr=a.tree();
        auto* ctl=a.table<uint32_t>(w::ctrl);
        auto* steps=a.bank<int32_t>(w::proposals);
        auto* linear=steps+4*C; auto* token=linear+4*C; auto* identity=token+C;
        auto* pos=identity+C; auto* kp=pos+C*16; auto* ip=kp+C*2;
        static_assert(kStepCount==4 && kStepPos==0);
        a.steps.assign(8*C,0); a.positions.resize(C*(18+iq));a.tokens.resize(T);
        int path_count=0;
        if(!f.single()) for(int r=0;r<nr;++r) {
            int depth=0;
            for(int j=0;j<T;++j) if(f.bind[j].root==r) depth=std::max(depth,int(f.node[j].depth));
            a.path_step[r]=path_count;
            for(int d=0;d<=depth;++d) qsa_step_fill(a.steps.data()+4*(C+path_count++),f.lease[r].pos+d,s);
        }
        require(path_count<=T,"depth sum");
        for(int j=0;j<T;++j) {
            int p=f.bind[j].pos;
            a.tokens[j]=f.node[j].token;
            qsa_step_fill(a.steps.data()+4*j,p,s);
            std::fill_n(a.positions.data()+j*16,16,p);
            std::fill_n(a.positions.data()+16*C+2*j,2,p);
            std::fill_n(a.positions.data()+18*C+iq*j,iq,p);
        }
        auto put=[&](void* d,const auto& vec){
            check_cuda(cudaMemcpyAsync(d,vec.data(),vec.size()*sizeof(vec[0]),cudaMemcpyHostToDevice,cs));
        };
        put(steps,a.steps);put(token,a.tokens);put(pos,a.positions);
        w2::linear_w2(identity,C,cs);
        float *R=a.bank(w::lane),*journal=R+8192*C,*mix=journal+8192*C;
        float *shared=mix+2048*C,*inj=shared+2048*C,*inj2=inj+4*C;
        float *ple=a.bank(w::qsa_tile);
        const bool use_ple=ss_->ple.ready() && ple_stage();
        if(use_ple) {
            a.embeddings.resize(2048*T);
            for(int j=0;j<T;++j) {
                int32_t prev[2];f.history(j,prev);
                uint32_t rows[PLE_N_HEADS];
                auto& x=ss_->ple;
                ngram_rows(&a.tokens[j],prev,1,x.consts,rows);
                require(x.table->gather_batch(rows,1,a.embeddings.data()+2048*j,err),"PLE input");
            }
            put(ple,a.embeddings);
        }
        // Only stateless native projections and attention use the verifier's
        // narrow scratch. A logical tile may need several native sublaunches.
        const int width=std::min({max_t_,kVerifyMaxT,kFusedGrWideT,P==64?32:P});
        auto each=[&](auto fn,int max_width=64) {
            if(f.single()) {
                if(six) {
                    for(unsigned j=0;j<w3::owners(T);++j) {
                        const int start=w3::cut(T,j),n=w3::cut(T,j+1)-start;
                        require(ri548::strips(n,std::min(width,max_width),[&](int u,int m){fn(start+u,m);}),"RI556 owner strips");
                    }
                } else require(ri548::strips(T,std::min(width,max_width),fn),"RI548 tile bounds");
                return;
            }
            for(int tile=0;tile<T;tile+=P)
                for(int j=tile;j<std::min(tile+P,T);) {
                    int n=std::min({width,max_width,T-j,tile+P-j});fn(j,n);j+=n;
                }
        };
        each([&](int i,int n){
            native_embed()->gather_dev(token+i,n,emb_,cs);
            broadcast_streams(emb_,R+i*8192,2048,4,n,cs);
        });
        auto mm=[&](const WeightRef* wt,const float* x,float* y,int in,int out,int n){
            require(wt && wt->native_data,"missing native projection");
            native_quantize_q8_1(x,xq_,in,n,cs);
            native_mmvq(wt->native_type,wt->native_data,xq_,y,in,out,n,cs);
        };
        auto mixer=[&](int i,int n,const WeightRef* norm,const WeightRef* down,const WeightRef* up,
                       const WeightRef* inject,bool apply) {
            require(norm && down && up,"hidden mixer");
            FusedGrArgs fa[kFusedGrWideT]{};
            for(int j=0;j<n;++j) {
                auto& q=fa[j];int t=i+j;
                q.R=q.R_out=R+8192*t;q.apply=apply;
                q.bo_prev=bo_+2048*j;q.inj_prev=inj+4*t;
                q.w_norm=(const float*)norm->data;q.w_down=(const uint16_t*)down->data;
                q.w_up=(const uint16_t*)up->data;
                q.q8_down=(const uint8_t*)down->hc_q8;q.q8_up=(const uint8_t*)up->hc_q8;
                if (inject) {
                    q.w_inject=(const uint16_t*)inject->data;
                    q.q8_inject=(const uint8_t*)inject->hc_q8;
                    q.s_down=down->q8_scale;q.s_up=up->q8_scale;
                    q.inject_out=(apply?inj2:inj)+4*t;
                }
                q.eps=EPS;q.lo=lo_+j*g.hc_lr;q.rs=rs_+j*4;q.mixed=mix+t*2048;
            }
            fused_gr_read_multi(fa,n,xn_,cs);
        };
        w2::Route r{};
        r.t=T;r.cap=C;r.ctrl=ctl;r.chunks=a.table<unsigned>(w::chunks);
        r.count=a.table<unsigned>(w::count);r.base=a.table<unsigned>(w::base);r.work=a.table<unsigned>(w::work);
        r.ids=a.table(w::ids);r.dst=a.table(w::dst);r.tok=a.table(w::tok);
        r.compact=a.table(w::compact);r.start=a.table(w::start);r.ptr=a.table<unsigned long long>(w::ptr);
        r.weights=a.table<float>(w::weights);
        r.header=a.bank<m5::v2::Header>(w::scale_plan);
        r.segments=reinterpret_cast<m5::v2::Segment*>(r.header+1);
        auto* parts=a.bank(w::hit_out);
        int gi=0,qi=0;
        for(int l=0;l<40;++l) {
            const LayerView v(*wt_,l);
            auto ref=[&](const char* name) {
                auto* p=v.get(name);require(p!=nullptr,name);return p;
            };
            auto fp=[&](const char* name){return (const float*)ref(name)->data;};
            if(l==1 && use_ple && f.single()) {
                const auto& pw=ss_->ple.w;
                each([&](int i,int n){
                    float* key=a.bank(w::gdn_tmp);
                    float* value=a.bank(w::qsa_tmp);
                    float* hist[kVerifyMaxT];
                    for(int r=0;r<n;++r) hist[r]=six?private6(a.slot[i+r]->ple_hist):a.slot[i+r]->ple_hist;
                    if(pw.key_bf16)
                        bf16_gemv_fp32_mmvf_multi(ple+i*2048,2048,pw.key_bf16,key,8192,2048,8192,n,cs);
                    else {
                        native_quantize_q8_1(ple+i*2048,xq_,2048,n,cs);
                        native_mmvq(pw.key_native_type,pw.key_native_data,xq_,key,2048,8192,n,cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple+i*2048,2048,pw.value_bf16,value,2048,2048,2048,n,cs);
                    native_ple_postops_slot_batch(key,R+i*8192,value,hist,pw,parts,parts+8192*C,
                                                   value+2048*C,n,nullptr,cs);
                });
            } else if(l==1 && use_ple) for(int j=0;j<T;++j) {
                auto& p=ss_->ple;
                w2::journal_w2(tr,a.slot[f.bind[j].root]->ple_hist,journal,hist_snap_,j,false,cs);
                PleOut po{};po.normalized=journal+8192*j;po.result=R+8192*j;
                ple_block(ple+j*2048,po.result,hist_snap_,p.w,po,p.scratch,cs);
            }
            const int tap=tap_on_?tap_slot_[l]:-1;
            each([&](int i,int n){
                mixer(i,n,ref("hc_attn_norm.weight"),ref("hc_attn_down.weight"),
                      ref("hc_attn_up.weight"),ref("hc_attn_inject.weight"),false);
            });
            if(tap>=0 && tap_block_input_) w::copy(a.taps(tap),mix,T*2048*4,cs);
            auto ffn=[&](int i,int n){
                mixer(i,n,ref("hc_ffn_norm.weight"),ref("hc_ffn_down.weight"),
                      ref("hc_ffn_up.weight"),ref("hc_ffn_inject.weight"),true);
            };
            if(!is_qsa_layer(g,l)) {
                auto* raw=a.bank(w::conv)+(f.single()?0:gi*8192*C);
                auto* log=f.single()?nullptr:a.bank(w::log_bank)+gi*8224*C;
                float *h=a.bank(w::gdn_tmp),*z=h+C*8192,*y=z+C*4096;
                float *gate=a.bank(w::qsa_tmp),*beta=gate+C*32;
                each([&](int i,int n){
                    auto* x=mix+i*2048;
                    mm(ref("attn_qkv.weight"),x,raw+i*8192,2048,8192,n);
                    mm(ref("attn_gate.weight"),x,z+i*4096,2048,4096,n);
                    gdn_ab_multi(x,(const uint16_t*)ref("ssm_alpha.weight")->data,
                        (const uint16_t*)ref("ssm_beta.weight")->data,fp("ssm_dt.bias"),fp("ssm_a"),
                        gate+32*i,beta+32*i,2048,32,n,cs);
                });
                w2::Entries e{};
                auto layer_tree=tr;
                layer_tree.layer_words=int(gdn_state_layer_u32(g));
                layer_tree.ordinal=gi;
                if(!f.single()) for(int j=0;j<nr;++j) {
                    e.state[j]=a.slot[j]->gdn_state+gi*gdn_state_layer_u32(g);
                    e.history[j]=e.state[j]+gdn_state_s_u32(g);
                }
                w2::dfs_w2(layer_tree,e,raw,fp("ssm_conv1d.weight"),h,gate,beta,z,fp("ssm_norm.weight"),
                    y,log,(float*)a.frames,ctl,cs);
                each([&](int i,int n){
                    mm(ref("ssm_out.weight"),y+i*4096,bo_,4096,2048,n);ffn(i,n);
                });
                ++gi;
            } else {
                const bool splat=a.slot[0]->qsa_states[qi].splat.enabled;
                const bool rotation=a.slot[0]->qsa_states[qi].kv_rot;
                float* q=a.bank(w::qsa_tmp);float* qcur=q+8192*C;float* attn=qcur+4096*C;
                float* qidx=a.bank(w::gdn_tmp);float* raw=qidx+iq*128*C;
                float* idx=a.bank(w::idx)+(f.single()?0:qi*128*C);
                auto* kv=a.bank<uint16_t>(w::kv)+(f.single()?0:qi*1024*C);
                auto* k=reinterpret_cast<uint8_t*>(kv);
                if(splat) check_cuda(cudaMemsetAsync(idx,0,512*T,cs));
                each([&](int i,int n) {
                    const auto* x=mix+2048*i;
                    mm(ref("attn_q.weight"),x,q+i*8192,2048,8192,n);
                    mm(ref("attn_k.weight"),x,kcur_,2048,512,n);
                    mm(ref("attn_v.weight"),x,vcur_,2048,512,n);
                    native_qsa_rms_norm_rope(q+i*8192,512,fp("attn_q_norm.weight"),qcur+i*4096,
                        n*16,256,int(s.n_rot),EPS,rope_scaling(),pos+16*i,cs);
                    native_qsa_rms_norm_rope(kcur_,256,fp("attn_k_norm.weight"),kcur_,
                        n*2,256,int(s.n_rot),EPS,rope_scaling(),kp+2*i,cs);
                    if(rotation) {
                        fwht256_inplace_cuda(qcur+4096*i,n*16,cs);
                        fwht256_inplace_cuda(kcur_,n*2,cs);
                        fwht256_inplace_cuda(vcur_,n*2,cs);
                    }
                    if(splat) w2::packed_kv_w2(kv+1024*i,kcur_,vcur_,n,ctl,cs);
                    else {
                        w2::check_finite_w2(kcur_,n*512,ctl,cs);
                        w2::check_finite_w2(vcur_,n*512,ctl,cs);
                        auto shape=s;shape.page_size=1;
                        kv_append_q4(k,k+288*C,identity,i,n,kcur_,vcur_,shape,cs);
                        bf16_gemv_fp32_mmvf_multi(x,2048,(const uint16_t*)ref("indexer.k_proj.weight")->data,
                            idx+i*128,128,2048,128,n,cs);
                        auto* iqrow=qidx+i*iq*128;
                        bf16_gemv_fp32_mmvf_multi(x,2048,(const uint16_t*)ref("indexer.q_proj.weight")->data,
                            iqrow,iq*128,2048,iq*128,n,cs);
                        native_qsa_rms_norm_rope(iqrow,128,fp("indexer.q_norm.weight"),iqrow,
                            n*iq,128,int(s.n_rot),EPS,rope_scaling(),ip+i*iq,cs);
                    }
                });
                // A maximal run has a single chronological prefix. Rebuild on
                // branch switches from immutable committed pages. Both routers
                // see only that path and consecutive absolute step records.
                if(f.single()) {
                    auto plane=tr;
                    plane.ordinal=qi;
                    plane.kv_stride=ri548::q4_layer(int(ss_->max_cells));
                    w2::store_q4_w2(plane,k,cs);
                    const float* gamma=fp("indexer.k_norm.weight");
                    each([&](int i,int n){
                        QsaIndexerAppendGroups group{};
                        QsaScoreRows sr{};
                        QsaAppendPair prefix{};
                        QsaAttnPoolsRows pr{};
                        group.ng=sr.n=pr.n=n;
                        for(int j=0;j<n;++j) {
                            const auto& st=a.slot[i+j]->qsa_states[qi];
                            auto& item=group.group[j];
                            item.buffers={private6(st.idx_tail),private6(st.idx_dead),private6(st.idx_pooled),private6(st.idx_block_pos)};
                            item.first=j; item.ntok=1; item.max_cells=int(st.max_cells);
                            sr.pooled[j]=st.idx_pooled;sr.dead[j]=private6(st.idx_dead);
                            if(six) {
                                prefix.pair[j]=item.buffers.pooled;
                                prefix.first[j]=w3::pool_start(f.lease[i+j].pos);
                            }
                            pr.p[j]=qsa_attn_pools(st);
                        }
                        auto* step=steps+i*kStepCount;
                        native_qsa_indexer_append_groups(idx+i*128,step+kStepPos,kStepCount,gamma,EPS,group,s,rope_scaling(),cs,six);
                        if(six)qsa_block_scores_pair(sr,prefix,qidx+i*iq*128,step,n,max_blocks_,s,scores_,cs);
                        else qsa_block_scores_rows(sr,qidx+i*iq*128,step,n,max_blocks_,s,scores_,cs);
                        qsa_block_topk(scores_,step,n,max_blocks_,cap_,s,sel_,cs);
                        qsa_decode_attn_batch_rows(qcur+i*4096,pr,sel_,step,cap_,s,attn_scratch_,attn+i*4096,n,cs);
                    },std::min<int>(8,kAttnRowsMax));
                } else for(int start=0;start<T;) {
                    int end=start+1;
                    while(end<T && f.parent(end)==end-1) ++end;
                    int root=f.bind[start].root;
                    const int prev=f.lease[root].pos,limit=int(f.bind[end-1].pos)+1;
                    auto* seq=linear+a.path_step[root]*4;
                    const auto& st=a.slot[root]->qsa_states[qi];
                    auto hot=st.splat;
                    auto pools=qsa_attn_pools(st);
                    auto* pk=a.bank<uint8_t>(w::prefix_state);
                    auto* pv=a.bank<uint8_t>(w::commit_state);
                    auto* ib=a.bank(w::qsa_tile);
                    if(splat) {
                        auto stage=[&](auto*& src,int n) {
                            if(!src||!n) return;
                            w::copy(pk,src,n,cs);src=reinterpret_cast<std::remove_reference_t<decltype(src)>>(pk);pk+=n;
                        };
                        stage(hot.hot_sink_k,hot.cfg.sink_len*1024);
                        stage(hot.hot_sink_v,hot.cfg.sink_len*1024);
                        stage(hot.hot_ring_k,hot.cfg.hot_cap*1024);
                        stage(hot.hot_ring_v,hot.cfg.hot_cap*1024);
                        stage(hot.hot_ring_surp,hot.cfg.hot_cap*4);
                    } else {
                        size_t bytes=((prev+3)&~3)*288ull;
                        w::copy(pk,st.k_q4,bytes,cs);w::copy(pv,st.v_q4,bytes,cs);
                        pools.k_q4=pk;pools.v_q4=pv;
                    }
                    std::optional<PrivateIndex> index;
                    if(!splat) index.emplace(ib,st,limit,cs);
                    int d=0;
                    for(int i=start;i<end;) {
                        int n=std::min({end-i,width,P-i%P,splat?16:8});
                        int last=i+n-1;
                        while(d<=f.node[last].depth) {
                            int m=std::min({width,16,int(f.node[last].depth)-d+1});
                            if(splat) {
                                w2::path_kv_w2(tr,last,d,m,kv,idx,kcur_,vcur_,raw,cs);
                                haro_splat_kv_append_steps_cuda(hot,kcur_,vcur_,seq+4*d,kStepCount,m,cs);
                            } else {
                                w2::append_q4_w2(tr,last,d,m,prev,kv,pk,pv,idx,raw,cs);
                                index->append(raw,seq+4*d,m,ref("indexer.k_norm.weight"),s,cs);
                            }
                            d+=m;
                        }
                        if(splat) {
                            require(haro_splat_kv_attn_forest_cuda(hot,qcur,steps,kStepCount,i,n,T,
                        s,attn_scratch_,attn,cs),"private Splat attention");
                        } else {
                            auto& ibuf=index->b;
                            qsa_block_scores(ibuf.pooled,ibuf.dead,qidx+i*iq*128,steps+4*i,n,max_blocks_,s,scores_,cs);
                            qsa_block_topk(scores_,steps+4*i,n,max_blocks_,cap_,s,sel_,cs);
                            qsa_decode_attn_batch(qcur+4096*i,pools,sel_,steps+4*i,cap_,s,attn_scratch_,attn+4096*i,n,cs);
                        }
                        i+=n;
                    }
                    start=end;
                }
                each([&](int i,int n){
                    if(rotation) fwht256_inplace_cuda(attn+i*4096,n*16,cs);
                    native_qsa_gate_apply(attn+i*4096,q+i*8192,attn32_,n*16,256,cs);
                    mm(ref("attn_output.weight"),attn32_,bo_,4096,2048,n);ffn(i,n);
                });
                ++qi;
            }
            each([&](int i,int n){
                auto* x=mix+2048*i;
                if(native_router_enabled() && native_router_topk_supported(256,8)) {
                    bf16_gemv_fp32_mmvf_multi(x,2048,(const uint16_t*)ref("ffn_gate_inp.weight")->data,
                        logits_,256,2048,256,n,cs);
                    native_router_topk(logits_,r.ids+8*i,r.weights+8*i,256,8,n,cs);
                } else {
                    require(moe_route_window(*wt_,g,l,8,ss_->moe,x,logits_,r.ids+8*i,r.weights+8*i,n,cs,err),"route");
                }
                NativeSharedWeights a0{};
                auto* gate=ref("ffn_gate_shexp.weight");
                auto* up=ref("ffn_up_shexp.weight");
                auto* down=ref("ffn_down_shexp.weight");
                a0.gate_type=gate->native_type;a0.gate_data=gate->native_data;
                a0.up_type=up->native_type;a0.up_data=up->native_data;
                a0.down_type=down->native_type;a0.down_data=down->native_data;
                a0.q8_1=xq_;
                if(!shared_expert_native_bf16_enabled()) f32_to_bf16_bulk(x,sh_bf16_,n*2048,cs);
                shared_expert_multi(n,x,sh_bf16_,a0,(const uint16_t*)ref("ffn_gate_inp_shexp.weight")->data,
                    sh_gate_,sh_up_,sh_g_,shared+i*2048,2048,512,cs,nullptr,0);
            });
            if(six) {
                namespace mm=::haro::kernels::mih6;
                const mm::View view{mih_->mih6_file(),mih_->mih6_bytes(),mih6_generation_,unsigned(l)};
                const mm::Partial job{view,{},mm::options(),unsigned(T),mix,r.ids,a.work6,
                    size_t(w3::extra(C)),parts,a.parent6(),nullptr};
                a.panels(l,[&]{return !mm::project556_forest(job,C,cs);});
                require(!mm::combine(l,T,parts,r.weights,shared,nullptr,mix,a.parent6(),cs),"RI556 ordered fold");
                each([&](int i,int n) {
                    gr_write_multi(R+8192*i,mix+2048*i,inj2+4*i,gs,R+8192*i,n,cs);
                });
            } else {
            r.layer={mih_->layer_dispatch(l).base_layer_dev,mih_->mih5_clusters()};
            r.routes={r.ptr,r.start,reinterpret_cast<int32_t*>(ctl+16),r.dst,r.tok,r.ids,pool+l*2048,
                mih_->mih5_layer_bytes(l),ctl,nullptr,unsigned(l),reinterpret_cast<m5::v2::Flight*>(ctl+4)};
            a.panels(l,[&] {
                w2::plan_w2(r,cs);
                return m5::v3::forest_panels(r.layer,r.routes,T,C,mix,r.header,a.l.a[w::scale_plan].bytes,
                                             parts,cs,workers,gu)==0;
            });
            each([&](int i,int n) {
                native_moe_combine_multi(parts+16384*i,r.weights+8*i,shared+2048*i,bo_,2048,8,n,cs);
                gr_write_multi(R+8192*i,bo_,inj2+4*i,gs,R+8192*i,n,cs);
            });
            }
            w2::check_finite_w2(R,T*8192,ctl,cs);
            if(tap>=0 && !tap_block_input_) for(int j=0;j<T;++j)
                hc_mean_streams(R+j*8192,a.taps(tap)+2048*j,2048,4,cs);
        }
        require(gi==30 && qi==10,"layer schedule");
        check_cuda(cudaStreamSynchronize(cs));a.recheck();
        const auto before=Clock::now();
        auto* best=a.table<float>(w::best_v);auto* pick=a.table(w::best_i);
        auto* cand=a.table<float>(w::cand_v);auto* ix=a.table(w::cand_i);
        auto* logits=a.bank(w::head_tmp);
        check_cuda(cudaMemsetAsync(a.bank(w::qsa_tmp),0,argmax_rows_scratch_bytes(kFusedGrMaxT),cs));
        each([&](int i,int n) {
            mixer(i,n,wt_->find("output_hc_norm.weight"),wt_->find("output_hc_down.weight"),
                  wt_->find("output_hc_up.weight"),nullptr,false);
            w2::check_finite_w2(mix+i*2048,n*2048,ctl,cs);
        native_quantize_q8_1(mix+i*2048,xq_,2048,n,cs);
            for(int j=0;j<w::vocab;j+=w::band) {
                int width=std::min(w::vocab-j,w::band);
                native_mmvq(head_->type(),(const uint8_t*)head_->weights()+j*1680ull,xq_,logits,2048,width,n,cs);
                w2::check_finite_w2(logits,n*width,ctl,cs);
                argmax_rows_val_idx(logits,n,width,j,a.bank(w::qsa_tmp),j?cand+i:best+i,j?ix+i:pick+i,cs);
                if(j) argmax_merge_inplace(best+i,pick+i,cand+i,ix+i,n,cs);
            }
        },kFusedGrMaxT);
        uint32_t parent[32]{};
        if(six) {
            check_cuda(cudaMemcpyAsync(parent,a.parent6(),sizeof parent,cudaMemcpyDeviceToHost,cs));
            for(unsigned j=0;j<w3::owners(T);++j) {
                check_cuda(cudaMemcpyAsync(a.receipts6.data()+j*1024,a.stamps6()+j*1024,4096,cudaMemcpyDeviceToHost,cs));
                check_cuda(cudaEventRecord(a.owners6[j],cs));
            }
        }
        uint32_t snapshot[64]{};
        check_cuda(cudaMemcpyAsync(snapshot,ctl,sizeof snapshot,cudaMemcpyDeviceToHost,cs));
        check_cuda(cudaMemcpyAsync(a.result.pick,pick,4*T,cudaMemcpyDeviceToHost,cs));
        check_cuda(cudaStreamSynchronize(cs));
        if(f.single()) require(!snapshot[3],"nonfinite forest output");
        if(six) {
            require(!parent[0] && !snapshot[0] && mih6_bound(err),"RI556 invalid global plan");
            require(!parent[3],"nonfinite forest output");
            snapshot[9]=parent[17];snapshot[11]=0;
            for(unsigned j=0;j<w3::owners(T);++j) {
                auto* x=a.receipts6.data()+1024*j;
                check_cuda(cudaEventSynchronize(a.owners6[j]));
                require(w3::complete(x,a.nonce,T,j),"RI556 stale or incomplete owner receipt");
                snapshot[11]+=x[6];
            }
            require(snapshot[11]==320u*T,"RI556 hit coverage");
        } else require(w::complete(a.nonce,T,snapshot),"incomplete, invalid or nonfinite MIH5 plan");
        for(int j=0;j<T;++j) require(unsigned(a.result.pick[j])<w::vocab,"head ID");
        a.result.band_ms=std::chrono::duration<double,std::milli>(Clock::now()-before).count();
        a.result.nonce=a.nonce;a.result.epoch=a.generation;a.result.hits=snapshot[11];a.result.bins16=snapshot[9];
        a.valid6=six;result=a.result;a.pending=true;
        return true;
    } catch (const std::exception& e) {
        err=e.what();a.pending=false;
        if(cudaStreamSynchronize(cs)!=cudaSuccess) {
            a.broken=true;err="fatal forest flight: "+err;
        } else {
            cudaGetLastError();
            a.release(); // Give the narrow retry its full allocation budget.
        }
        return false;
    }
}


bool Verifier::commit_paths(const w::Forest& f,const w::Result& result,const std::atomic<bool>* stop,std::string& err) {
    using namespace haro::kernels;
    using w::check_cuda;using w::require;
    if(!wave2_) {err="no forest";return false;}
    auto& a=*wave2_;
    std::lock_guard<std::mutex> lock(a.mutex);
    if(!a.pending || a.broken || !w::valid_paths(a.flight,a.result,f,result)) {
        err="unowned forest path";return false;
    }
    a.pending=false;
    const int C=a.l.cap;
    const auto cs=cs_;
    bool exchanged=false;
    try {
        auto fresh=[&](){
            if((stop && stop->load(std::memory_order_acquire)) || !supports_forest(f,err) ||
                a.generation!=f.h.arena || a.nonce!=f.h.nonce || a.stream!=cs || a.device!=device_) return false;
            for(unsigned j=0;j<f.h.root_count;++j) {
                const auto& lease=f.lease[j];auto* st=forest_slot(f,j);
                if(st!=a.slot[j] || lease.kv!=uintptr_t(st->gdn_state) || lease.tenant!=uintptr_t(st) ||
                    lease.tokenizer!=uintptr_t(wt_) || (mih6_generation_ &&
                     (lease.model!=mih6_generation_ || lease.prev[0]!=st->ple_prev[0] ||
                      lease.prev[1]!=st->ple_prev[1]))) return false;
            }
            return true;
        };
        require(fresh(),"cancelled or expired lease");
        if(f.single()) {
            std::lock_guard<std::recursive_mutex> publish(publication6_);
            if(mih6_generation_) {
                require(a.valid6 && fresh() && mih6_bound(err),"RI556 invalid publication");
                for(unsigned j=0;j<w3::owners(f.h.rows);++j)
                    require(w3::complete(a.receipts6.data()+1024*j,a.nonce,f.h.rows,j),"RI556 invalid stamp");
                exchanged=true;
                require(transfer6(true),"RI556 state install");
                check_cuda(cudaStreamSynchronize(cs));
                a.valid6=false;
            }
            // One permitted input per root. KV, recurrent, convolution and PLE
            // state were self-committed in the flight. It already synchronized
            // and validated all 40 layers, the nonce and every output token.
            for(unsigned r=0;r<f.h.rows;++r) {
                auto& st=*a.slot[r];
                st.ple_prev[0]=st.ple_prev[1];
                st.ple_prev[1]=f.node[r].token;
            }
            wave2_taps_=nullptr;nf_row_=-1;nf_mask_=0;
            outcome_=haro::kernels::mih5::v42::Result::ok;
            last_t_=0;tree_commit_ready_=false;
            return true;
        }
        check_cuda(cudaSetDevice(device_));
        const auto tr=a.tree(); const auto& g=*g_;
        const auto shape=shapes_of(g);
        const auto layer=gdn_state_layer_u32(g);
        require((layer==524288+24576 || layer==262144+24576 || layer==133120+24576) &&
                layer==gdn_state_s_u32(g)+24576,"state codec");
        auto* ctl=a.table<uint32_t>(w::ctrl);
        auto* seq=a.bank<int32_t>(w::proposals)+C*4;
        auto* tmp=a.bank<float>(w::commit_state)+3*w::MiB/4;
        auto* end_tmp=a.bank<float>(w::commit_state)+60*w::MiB/4;
        auto reserve=[&](size_t words){
            require(size_t(end_tmp-tmp)>=words,"unpublished state capacity");
            auto* p=tmp;tmp+=words;return p;
        };
        std::vector<w2::Patch> list;
        auto stage=[&](void* live,void* shadow,size_t bytes){
            require(live && shadow && !(bytes%4) && !((uintptr_t(live)|uintptr_t(shadow))&3),"unaligned state");
            for(size_t i=0;i<bytes;i+=65536)
                list.push_back({(uint32_t*)live+i/4,(uint32_t*)shadow+i/4,
                                uint32_t(std::min<size_t>(65536,bytes-i)/4)});
        };
        a.flight=f;
        check_cuda(cudaMemcpyAsync(a.mem+64,a.flight.node,f.h.rows*sizeof(w::Node),cudaMemcpyHostToDevice,cs));
        for(unsigned r=0;r<f.h.root_count;++r) {
            const auto& l=f.lease[r];auto& st=*a.slot[r];
            // Prefix and commit banks are retired here. The largest root
            // needs 60 MiB state plus 2.8125 MiB of convolution taps.
            auto* image=r ? (float*)(a.mem+a.l.bytes+(r-1)*63*w::MiB) : a.bank(w::prefix_state);
            require(uintptr_t(image)+30*layer*4<=uintptr_t(a.mem)+a.total,"shadow overflow");
            for(int j=0;j<30;++j)
                w2::restore_w2(tr,a.bank(w::log_bank)+j*8224*C,a.bank(w::conv)+j*8192*C,
                    st.gdn_state+layer*j,image+layer*j,l.first,l.keep,ctl,cs);
            stage(st.gdn_state,image,30*layer*4);
            if(ss_->ple.ready() && ple_stage()) {
                float* hist=reserve(9*8192);
                w2::journal_w2(tr,st.ple_hist,a.bank(w::lane)+8192*C,hist,f.node[l.first+l.keep-1].path,true,cs);
                stage(st.ple_hist,hist,9*8192*4);
            }
            int qi=0;
            for(int ll=0;ll<40;++ll) if(is_qsa_layer(g,ll)) {
                auto& q=st.qsa_states[qi];auto& hot=q.splat;
                auto* kv=a.bank<uint16_t>(w::kv)+qi*1024*C;
                auto* raw=a.bank(w::idx)+qi*128*C;
                auto* selected=a.bank(w::head_tmp);
                for(int j=0;j<l.keep;++j) {
                    int pos=l.pos+j,h=f.node[l.first+j].path;
                    if(hot.enabled) {
                        bool sink=pos<hot.cfg.sink_len;
                        int slot=sink?pos:(pos-hot.cfg.sink_len)%hot.cfg.hot_cap;
                        stage((sink?hot.hot_sink_k:hot.hot_ring_k)+512*slot,kv+1024*h,1024);
                        stage((sink?hot.hot_sink_v:hot.hot_ring_v)+512*slot,kv+1024*h+512,1024);
                        if(!sink && hot.hot_ring_surp)
                            stage(hot.hot_ring_surp+slot,a.table<float>(w::surprise)+qi*C+h,4);
                    } else {
                        // kv_mode=0 has an identity page map. Q4 bytes were
                        // quantized once, in the same head order as the reader.
                        for(int head=0;head<2;++head) {
                            int off=((pos/4*2+head)*4+pos%4)*144;
                            stage(q.k_q4+off,(uint8_t*)kv+h*288+head*144,144);
                            stage(q.v_q4+off,(uint8_t*)kv+(C+h)*288+head*144,144);
                        }
                        w::copy(selected+j*128,raw+h*128,512,cs);
                    }
                }
                if(!hot.enabled) {
                    int end=int(l.pos)+l.keep;
                    PrivateIndex index(a.bank(w::qsa_tile),q,end,cs);
                    auto* norm=LayerView(*wt_,ll).get("indexer.k_norm.weight");
                    require(norm!=nullptr,"index norm");
                    for(int j=0;j<l.keep;j+=8)
                        index.append(selected+j*128,seq+4*(a.path_step[r]+j),std::min(8,l.keep-j),norm,shape,cs);
                    auto retire=[&](void* dst,void* src,size_t words) {
                        auto* shadow=reserve(words);w::copy(shadow,src,words*4,cs);stage(dst,shadow,words*4);
                    };
                    retire(q.idx_tail,index.b.tail,384);
                    retire(q.idx_dead,index.b.dead,128);
                    retire(q.idx_block_pos,index.b.block_pos,1);
                    int first=l.pos/4;
                    retire(q.idx_pooled+first*128,index.b.pooled+first*128,(end/4+2-first)*128);
                }
                ++qi;
            }
        }
        auto* sorted=a.bank<w2::Patch>(w::gdn_tmp);
        require(list.size()*sizeof(w2::Patch)<=a.l.a[w::gdn_tmp].bytes,"publication descriptor capacity");
        // Detect any shared destination, including overlapping subranges.
        std::sort(list.begin(),list.end(),[](const auto& x,const auto& y){return uintptr_t(x.live)<uintptr_t(y.live);});
        for(size_t j=1;j<list.size();++j)
            require(uintptr_t(list[j].live)-uintptr_t(list[j-1].live)>=4ull*list[j-1].words,"aliased publication");
        auto* taps=tap_dev_;
        if(tap_on_ && !tap_layers_.empty()) {
            const int n=f.lease[0].keep;
            if(n>max_t_) taps=a.bank(w::qsa_tmp);
            w2::taps_w2(tr,n,int(tap_layers_.size()),a.taps(0),a.taps(2),taps,cs);
        }
        check_cuda(cudaMemsetAsync(a.table(w::surprise),0,40*C,cs));
        check_cuda(cudaMemcpyAsync(sorted,list.data(),list.size()*sizeof(w2::Patch),cudaMemcpyHostToDevice,cs));
        uint32_t done[64]{};
        check_cuda(cudaMemcpyAsync(done,ctl,sizeof done,cudaMemcpyDeviceToHost,cs));
        check_cuda(cudaStreamSynchronize(cs));
        require(w::complete(a.nonce,f.h.rows,done) && fresh(),"expired or nonfinite forest");
        // All independent roots publish under one exclusive lease. No
        // sampler, compressor or reader runs until the exchange completes.
        w2::exchange_w2(sorted,int(list.size()),cs);
        check_cuda(cudaPeekAtLastError());
        exchanged=true;
        check_cuda(cudaStreamSynchronize(cs));
        for(unsigned r=0;r<f.h.root_count;++r) {
            const auto& l=f.lease[r];auto& st=*a.slot[r];
            for(int q=0;q<10;++q) if(st.qsa_states[q].splat.enabled)
                haro_splat_kv_compress_ready_cuda(st.qsa_states[q].splat,l.pos+l.keep,cs);
        }
        check_cuda(cudaStreamSynchronize(cs));
        for(unsigned r=0;r<f.h.root_count;++r) {
            const auto& l=f.lease[r];auto& st=*a.slot[r];
            for(int j=0;j<l.keep;++j) {
                st.ple_prev[0]=st.ple_prev[1];
                st.ple_prev[1]=f.node[f.node[l.first+j].path].token;
            }
        }
        wave2_taps_=taps;nf_row_=-1;nf_mask_=0;outcome_=haro::kernels::mih5::v42::Result::ok;
        last_t_=0;tree_commit_ready_=false;
        return true;
    } catch(const std::exception& e) {
        err=e.what();
        if(cudaStreamSynchronize(cs)!=cudaSuccess || exchanged) {
            a.broken=true;err="fatal forest publication: "+err;
        }
        return false;
    }
}
} // namespace haro::core

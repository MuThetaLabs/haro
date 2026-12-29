// SPDX-License-Identifier: Apache-2.0
// Included inside haro::core. A graph can only reference stable bank pointers.
// The externally owned SessionState never points at temporary storage.
ri556::Key Verifier::key6() const {
    uint64_t epoch=1;
#if defined(HARO_MIH5_CUDA)
    if(partial6_)epoch=partial6_->pool.map.epoch;
#endif
    return {mih6_generation_,epoch,scratch6_,uintptr_t(banks6_.empty()?nullptr:banks6_[0].data),mih6_schedule_};
}
std::vector<uint64_t> Verifier::identity6(int rows,bool batch) const {
    if(!mih6_generation_)return {};
    return {uint64_t(rows),uint64_t(sm_count6_),uint64_t(codec6_),uint64_t(splat6_),uint64_t(tap_batch_),uint64_t(batch && batch_self6_),uint64_t(ticket6_),
        uint64_t(always_publish_),uint64_t(split_),uint64_t(dc_rows_),scratch6_,uintptr_t(tap_dev_),
        uintptr_t(ev_fork_),uintptr_t(ev_join_),uintptr_t(compute6_),uintptr_t(copy6_),
        uintptr_t(m_trace6_),uintptr_t(commit_done_),uintptr_t(cs_),uintptr_t(copy_),uintptr_t(h_nf_),
        uintptr_t(mixed_),uintptr_t(ids_),uintptr_t(parts_),uintptr_t(w_),uintptr_t(shared_),
        uintptr_t(bo_),uintptr_t(h_plan_err_),uintptr_t(banks6_.empty()?nullptr:banks6_[0].data)};
}
bool Verifier::self6(int n) const {
    return ticket6_ && n==1 && !always_publish_ && !retain_rec_ && !tree_rec_ &&
           !batch_rec_ && one_token_self_commit();
}
bool Verifier::fault6(std::string& err,const char* msg) {
    if(ticket6_) {
        flight6_.fail(ri556::Fault::device);
        released_.store(true);
        outcome_=haro::kernels::mih5::v42::Result::device;
        last_batch_=tree_commit_ready_=journal6_ready_=false;
    }
    err=msg;
    return false;
}
// The exclusive append suffix is invisible until the corresponding cursor
// is installed. Every mutable range has exactly one session/layer owner.
bool Verifier::lease6(const void* p,size_t n) {
    const w3::Span x{uintptr_t(p),n};
    if(!x.ptr || !n || n>UINTPTR_MAX-x.ptr)return false;
    auto it=ranges6_.lower_bound(x.ptr);
    if(it!=ranges6_.end() && !w3::disjoint(x,{it->first,it->second}))return false;
    if(it!=ranges6_.begin()) {
        const auto& prev=*std::prev(it);
        if(!w3::disjoint(x,{prev.first,prev.second}))return false;
    }
    ranges6_.emplace_hint(it,x.ptr,n);
    return true;
}
Verifier::Hot6& Verifier::overlay6(const Hot6& z) {
    if(!splat6_)return const_cast<Hot6&>(z);
    for(auto& o:hot6_)if(o.live==&z)return o.next;
    throw std::logic_error("RI556 unbound Splat owner");
}
// All layers must have writable CoW chunks before the first compression.
// New page payloads, leaf signatures and PIDs use exclusively leased append
// space beyond the live count. Mutable aggregates have bank-local images.
bool Verifier::seal6(std::string& err) {
    using namespace haro::kernels;
    auto& fl=flight6_;
    if(!splat6_)return true;
    if(coda_owner6_.load()!=this)return fault6(err,"RI556 Coda owner changed");
    for(int pass=0;pass<2;++pass)for(int i=0;i<fl.count;) {
        const int first=i++;
        while(i<fl.count && fl.slot[first]==fl.slot[i])++i;
        int keep=0;
        for(int j=0;j<fl.accepted.rows;++j)
            keep+=fl.accepted.indices[j]>=first && fl.accepted.indices[j]<i;
        if(!keep)return fault6(err,"RI556 missing accepted Splat rows");
        auto* root=fl.batch()?slots_[fl.slot[first]]:ss_;
        const int64_t end=fl.pos[first]+keep;
        for(int l=0;l<10;++l) {
            auto& z=root->qsa_states[l].splat;
            auto& image=overlay6(z);
            if(!pass) {
                if(z.page_generation!=image.page_generation || z.host_cold_end!=image.host_cold_end ||
                   z.pr_cow!=image.pr_cow || z.pr_host_k_dev!=image.pr_host_k_dev || z.pr_host_v_dev!=image.pr_host_v_dev ||
                   !haro_splat_prepare_append(image,end))return fault6(err,"RI556 expired or exhausted page lease");
                continue;
            }
            // Restore rejected positions in the private image, including wrap,
            // before copying the bank. A tree commit has already compacted its path.
            for(int64_t p=end;p<fl.pos[first]+(i-first);) {
                const auto run=w3::rejected_run(p,fl.pos[first]+(i-first),z.cfg.sink_len,z.cfg.hot_cap);
                const bool sink=run.sink;
                const int off=run.offset,count=run.count;
                auto restore=[&](void* d,void* s,int stride){
                    return cudaMemcpyAsync(static_cast<char*>(d)+off*stride,static_cast<char*>(s)+off*stride,
                             count*stride,cudaMemcpyDeviceToDevice,cs_)==cudaSuccess;
                };
                if(count<=0 || !restore(sink?image.hot_sink_k:image.hot_ring_k,sink?z.hot_sink_k:z.hot_ring_k,1024) ||
                   !restore(sink?image.hot_sink_v:image.hot_ring_v,sink?z.hot_sink_v:z.hot_ring_v,1024) ||
                   (!sink && z.hot_ring_surp && !restore(image.hot_ring_surp,z.hot_ring_surp,4)))
                    return fault6(err,"RI556 ring restoration failed");
                p+=count;
            }
            const int wanted=w3::ready(end,z.host_cold_end,z.cfg.recent_len);
            if(haro_splat_kv_compress_ready_cuda(image,end,cs_)!=wanted)
                return fault6(err,"RI556 incomplete private compression");
        }
    }
    return true;
}
bool Verifier::init6(SessionState* ss,std::string& err) {
    if(!ticket6_)return true;
    if(!ss || !ss->gdn_state || !ss->qsa_states || ss->gdn_ord0 || ss->qsa_ord0 ||
       ss->gdn_alloc!=30 || ss->qsa_alloc!=10 || !nan_guard_on() || !h_nf_ ||
       !m_nf_ || !last_stage() || lb_!=0 || next_ || max_t_>48 || !commit_done_) {
        err="RI556 async requires private fixed Q4_0, one device, a guarded head and at most 48 rows";return false;
    }
    for(const auto& b:banks6_)if(b.root==ss)return true;
    if(splat6_) {
        // The cache queues are device-global. Reserve their entire lifetime,
        // including capture, draining, diagnostics and failed requests.
        Verifier* idle=nullptr;
        if(!coda_owner6_.compare_exchange_strong(idle,this) && idle!=this) {
            err="RI556 Coda queues already reserved";return false;
        }
    }
    Bank6 b{ss};
    size_t total=0;
    const bool pair=roots6_ && ss!=ss_;
    auto add=[&](void* p,size_t bytes,bool pooled=false) {
        if(!p || !bytes || bytes>SIZE_MAX-255-total)return false;
        if(!lease6(p,bytes))return false;
        if(pooled)bytes=1024; // lease the full extent but copy just the mutable tail
        b.fields.push_back({p,total,bytes,pooled});total=(total+bytes+255)&~size_t(255);
        return true;
    };
    using namespace haro::kernels;
    const auto shape=shapes_of(*g_);
    if(!add(ss->gdn_state,4ull*gdn_state_layer_u32(*g_)*ss->gdn_alloc) ||
       (ss_->ple.ready() && ple_stage() && (!add(ss->ple_hist,4ull*NG_HIST*NG_HC_DIM) ||
        (ss==ss_ && ss->ple.hist!=ss->ple_hist && !add(ss->ple.hist,4ull*NG_HIST*NG_HC_DIM))))) {
        err="RI556 missing or shared recurrent state";return false;
    }
    // Q4_0 with an identity table and exclusive pools uses the uncommitted
    // append suffix as its private KV journal. Never admit rings or shared pages.
    for(int j=0;j<ss->qsa_alloc;++j) {
        auto& q=ss->qsa_states[j];
        if(q.splat.enabled!=splat6_ || (!splat6_ && (!q.page_table || !q.kv_q4 || !q.k_q4 || !q.v_q4 ||
           q.n_pages<=0 || q.n_slots!=q.n_pages || !lease6(q.k_q4,1152ull*q.n_pages) ||
           !lease6(q.v_q4,1152ull*q.n_pages) || !lease6(q.page_table,4ull*q.n_pages))) ||
           q.kv_mode || q.kv_elastic>=0 || q.host.present() || q.kv_tqt ||
           q.kv_hybrid || q.kv_sealkv_q3 || q.lsa_rank || q.idx_pooled_rows<2 ||
           !add(q.idx_tail,4ull*(shape.idx_block-1)*g_->idx_key_dim) ||
           !add(q.idx_dead,4ull*g_->idx_key_dim) ||
           !add(q.idx_block_pos,sizeof(int32_t)) ||
           q.idx_pooled_f16 || (q.idx_pooled_allocation && q.idx_pooled!=q.idx_pooled_allocation) ||
           (q.idx_pooled_allocation_bytes && size_t(q.idx_pooled_rows)>q.idx_pooled_allocation_bytes/(4*g_->idx_key_dim)) ||
           !add(q.idx_pooled,size_t(q.idx_pooled_rows)*g_->idx_key_dim*4,pair)) {
            err="RI556 cannot establish private Q4_0 append and indexer ownership";return false;
        }
        if(splat6_) {
            auto& z=q.splat;
            const auto ring=size_t(z.cfg.hot_cap),sink=size_t(z.cfg.sink_len);
            auto optional=[&](void* p,size_t n){return !p || add(p,n);};
            if(!z.cfg.page_router_host || z.pr_use_q3 || z.head_dim!=256 || z.n_head_kv!=2 ||
               z.cfg.hot_cap<z.cfg.recent_len+64+max_t_ || z.pr_max_pages<=0 ||
               !add(z.hot_ring_k,ring*1024) || !add(z.hot_ring_v,ring*1024) ||
               (sink && (!add(z.hot_sink_k,1024*sink) || !add(z.hot_sink_v,1024*sink))) ||
               !optional(z.hot_ring_surp,4*ring) || !add(z.d_counts,40) || !add(z.pr_sum_k,2048) ||
               !optional(z.pr_surp_stats,16) || !optional(z.pr_spill_pages,kSplatGdnSpillCap*4) ||
               !optional(z.pr_spill_vals,kSplatGdnSpillCap*4) || !optional(z.pr_tree_surp,4*z.pr_max_super) ||
               !optional(z.pr_lop3_super_surp,4*z.pr_max_super64)) {
                err="RI556 invalid Splat geometry or overlapping writable state";return false;
            }
            for(auto* p:{z.pr_tree_mu_k,z.pr_tree_var_k,z.pr_tree_min_k,z.pr_tree_max_k})
                if(!optional(p,288*z.pr_max_super)){err="RI556 shared tree";return false;}
            for(auto* p:{z.pr_lop3_super_or,z.pr_lop3_super_and,z.pr_lop3_super_sig,z.pr_lop3_super_or_m})
                if(!optional(p,64*z.pr_max_super64)){err="RI556 shared signature";return false;}
            for(auto* p:{z.pr_mu_k,z.pr_mu_v,z.pr_var_k})
                if(!lease6(p,288*z.pr_max_pages)){err="RI556 shared leaf";return false;}
            if(!lease6(z.pr_lop3_leaf_sig,64*z.pr_max_pages) ||
               (z.pr_cow && !lease6(z.pr_cow,1))) {err="RI556 missing LOP3 or aliased page map";return false;}
            hot6_.push_back({&z,z});
        } else for(const auto& other:banks6_) {
            const auto& z=other.root->qsa_states[j];
            if(z.k_q4==q.k_q4 || z.v_q4==q.v_q4 || z.page_table==q.page_table) {
                err="RI556 shared KV pool";return false;
            }
        }
    }
    if(!compute6_ && (cudaEventCreateWithFlags(&compute6_,cudaEventDisableTiming)!=cudaSuccess ||
                      cudaEventCreateWithFlags(&copy6_,cudaEventDisableTiming)!=cudaSuccess))return fault6(err,"RI556 events");
    if(roots6_ && ss!=ss_) {
        if(total>stride6_ || banks6_.empty() || banks6_.size()>slots_.size()) {
            err="RI556 shadow size exceeds admission";return false;
        }
        b.data=roots6_+stride6_*(banks6_.size()-1);
    } else if(cudaMalloc(reinterpret_cast<void**>(&b.data),total)!=cudaSuccess) {
        err="RI556 private successor allocation refused";return false;
    }
    for(const auto& r:b.fields)images6_.emplace(uintptr_t(r.live),b.data+r.offset);
    banks6_.push_back(std::move(b));
    if(splat6_)for(int j=0;j<10;++j) {
        auto& x=overlay6(ss->qsa_states[j].splat);
        x.private_flight=true;
        x.hot_ring_k=private6(x.hot_ring_k);
        x.hot_ring_v=private6(x.hot_ring_v);
        x.hot_sink_k=private6(x.hot_sink_k);
        x.hot_sink_v=private6(x.hot_sink_v);
        x.hot_ring_surp=private6(x.hot_ring_surp);
        x.d_counts=private6(x.d_counts);
        x.pr_sum_k=private6(x.pr_sum_k);
        x.pr_surp_stats=private6(x.pr_surp_stats);
        x.pr_spill_pages=private6(x.pr_spill_pages);
        x.pr_spill_vals=private6(x.pr_spill_vals);
        x.pr_tree_surp=private6(x.pr_tree_surp);
        x.pr_lop3_super_surp=private6(x.pr_lop3_super_surp);
        x.pr_tree_mu_k=private6(x.pr_tree_mu_k);
        x.pr_tree_var_k=private6(x.pr_tree_var_k);
        x.pr_tree_min_k=private6(x.pr_tree_min_k);
        x.pr_tree_max_k=private6(x.pr_tree_max_k);
        x.pr_lop3_super_or=private6(x.pr_lop3_super_or);
        x.pr_lop3_super_and=private6(x.pr_lop3_super_and);
        x.pr_lop3_super_sig=private6(x.pr_lop3_super_sig);
        x.pr_lop3_super_or_m=private6(x.pr_lop3_super_or_m);
    }
    return true;
}
bool Verifier::free6(std::string& err) {
    if(!ticket6_)return true;
    std::lock_guard<std::recursive_mutex> guard(publication6_);
    using namespace ri556;
    if(flight6_.phase==Phase::valid && flight6_.mine()) {
        // An abandoned proposal has no publication authority.
        if(prepared6_ && cudaEventSynchronize(commit_done_)!=cudaSuccess)
            return fault6(err,"RI556 abandoned private commit failed");
        prepared6_=0;
        flight6_.fail(Fault::invalid);flight6_.release();
        last_batch_=tree_commit_ready_=journal6_ready_=false;
    }
    if(!flight6_.idle() || b_running_ || fl_active_ || released_.load()) {
        err="RI556 bank busy or quarantined";return false;
    }
    return !commit_pending_ || wait_commit(err);
}
bool Verifier::copy_bank6(bool publish,std::string& err) {
    const auto& f=flight6_;
    for(int a=0;a<f.count;++a) {
        if(a && f.slot[a]==f.slot[a-1])continue;
        SessionState* live=f.batch()?slots_[f.slot[a]]:ss_;
        const auto it=std::find_if(banks6_.begin(),banks6_.end(),[&](const Bank6& b){return b.root==live;});
        if(it==banks6_.end() || live->gdn_state!=it->fields.front().live)return fault6(err,"RI556 stale bank");
        for(const auto& r:it->fields) {
            if(r.pooled)return fault6(err,"RI556 singleton overlay used outside forest");
            void* dst=it->data+r.offset;
            if(cudaMemcpyAsync(publish?r.live:dst,publish?dst:r.live,r.bytes,cudaMemcpyDeviceToDevice,cs_)!=cudaSuccess)
                return fault6(err,"RI556 shadow copy");
        }
    }
    return true;
}
bool Verifier::stage6(int n,ri556::Route route,std::string& err) {
    if(!ticket6_)return true;
    std::lock_guard<std::recursive_mutex> guard(publication6_);
    using namespace ri556;
    const bool batch=route==Route::batch || route==Route::deferred;
    if(splat6_) {
        if(route==Route::deferred || route==Route::pipeline || coda_owner6_.load()!=this ||
           !haro::kernels::haro_splat_pending_flight(false,cs_))return fault6(err,"RI556 invalid Coda owner");
        for(auto& o:hot6_) {
            auto& z=*o.live;
            o.next.host_cold_end=o.cold=z.host_cold_end;
            o.next.page_generation=o.generation=z.page_generation;
            o.next.pr_host_k_dev=z.pr_host_k_dev;o.next.pr_host_v_dev=z.pr_host_v_dev;
            o.next.pr_pages_vram=z.pr_pages_vram;
            if(z.pr_cow!=o.next.pr_cow || z.pr_shadow || !z.pr_host_k_dev || !z.pr_host_v_dev ||
               !o.generation || !z.enabled || (z.pr_cow && !haro::kernels::haro_splat_flight_leased(z)))return fault6(err,"RI556 stale Splat image");
        }
    }
    length6_=0;
    if(!flight6_.reserve(key6(),n,route,batch?batch_self6_:self6(n),batch?row_base_:0,
            last_rows_,last_tokens_,last_pos_b_,batch?0:last_pos0_,batch?int(slots_.size()):1)) {
        err="RI556 invalid ticket or row group";return false;
    }
    for(int a=0;a<n;++a) {
        auto* root=batch?slots_[flight6_.slot[a]]:ss_;
        bool valid=root && root->qsa_states && root->qsa_alloc==10;
        if(valid && (splat6_ || ri549_6_)) {
            cursor6_[a]={root,root->gdn_state,root->ple_hist,root->qsa_states,
                         root->ple_prev[0],root->ple_prev[1],flight6_.nonce};
        }
        for(int j=0;j<10 && valid;++j) {
            const auto& q=root->qsa_states[j];
            valid=flight6_.pos[a]<q.max_cells && q.splat.enabled==splat6_ && !q.kv_mode && (splat6_ || q.kv_q4) &&
                  private6(q.idx_tail)!=q.idx_tail && private6(q.idx_dead)!=q.idx_dead &&
                  private6(q.idx_block_pos)!=q.idx_block_pos && private6(q.idx_pooled)!=q.idx_pooled;
        }
        if(!valid || private6(root->gdn_state)==root->gdn_state || unsigned(last_tokens_[a])>=unsigned(n_vocab_)) {
            flight6_.fail(Fault::invalid);flight6_.release();err="RI556 invalid position or token";return false;
        }
    }
    replay6_=flight6_.nonce;
    std::memcpy(h_plan_err_+8,&replay6_,sizeof replay6_);
    journal6_ready_=last_batch_=tree_commit_ready_=false;
    std::memset(h_nf_,0,size_t(n)*haro::kernels::kNonfiniteBlocks*sizeof(uint32_t));
    std::fill_n(h_out_,n,-1);
    std::atomic_thread_fence(std::memory_order_seq_cst);haro_store_fence();
    return copy_bank6(false,err) && flight6_.start();
}
// Copy the immutable submission ticket through the unused final 8 B of
// the device plan only after the last producer. Mapped words 10..11 start
// at zero. A stale event or truncated stream cannot authorize publication.
cudaError_t Verifier::finish6() {
    if(!ticket6_)return cudaSuccess;
    auto* stamp=static_cast<unsigned char*>(static_cast<void*>(hit_scratch_))+524288-8;
    auto rc=cudaMemcpyAsync(stamp,h_plan_err_+8,8,cudaMemcpyHostToDevice,cs_);
    if(rc==cudaSuccess)rc=cudaMemcpyAsync(h_plan_err_+10,stamp,8,cudaMemcpyDeviceToHost,cs_);
    if(rc==cudaSuccess)rc=cudaEventRecord(compute6_,cs_);
    if(rc!=cudaSuccess){released_.store(true);flight6_.fail(ri556::Fault::device);}
    return rc;
}
bool Verifier::ready6(std::string& err) {
    if(!ticket6_)return true;
    std::lock_guard<std::recursive_mutex> guard(publication6_);
    if(released_.load() || (!flight6_.idle() && (!flight6_.mine() ||
       flight6_.phase!=ri556::Phase::valid))) {
        err="RI556 unpublished or quarantined verifier";return false;
    }
    return true;
}
bool Verifier::join6(int n,std::string& err) {
    if(!ticket6_)return true;
    using namespace ri556;
    auto& f=flight6_;
    if(cudaEventSynchronize(compute6_)!=cudaSuccess || cudaEventRecord(copy6_,copy_)!=cudaSuccess ||
       cudaEventSynchronize(copy6_)!=cudaSuccess)return fault6(err,"RI556 graph or copy event failed");
    std::atomic_thread_fence(std::memory_order_acquire);
    uint64_t completed=0;std::memcpy(&completed,h_plan_err_+10,sizeof completed);
    bool bad=completed!=replay6_ || !mih6_bound(err) || f.count!=n || h_plan_err_[1]!=0 || !nan_guard_on() || !h_nf_;
    for(int j=0;j<n && !bad;++j)bad=f.tokens[j]!=last_tokens_[j] ||
        (f.batch() ? f.slot[j]!=last_rows_[j] || f.pos[j]!=last_pos_b_[j] : f.pos[j]!=last_pos0_+j);
    if(ri549_6_ && f.batch()) {
        const unsigned lo=mih_->mih6_bytes()==::haro::mih6::ultra_bytes?4u:3u;
        bad=bad || !w3::covered(h_trace6_,max_t_,n,lo);
    }
    bad=bad || !current6();
    const bool plan=plan_complete(err);
    if(!f.join(replay6_,key6(),true,bad || (!plan && !numerical_discard()),!plan)) {
        if(f.fault==Fault::invalid) {
            outcome_=haro::kernels::mih5::v42::Result::invalid;err="RI556 stale ticket or invalid plan";
        }
        f.release();last_t_=0;return false;
    }
    note_nonfinite(n,f.batch()?last_pos_b_:nullptr);
    if(nonfinite_row()>=0)return check6(n,false,err);
    return true;
}
bool Verifier::check6(int n,bool rescan,std::string& err) {
    if(!ticket6_)return true;
    auto& f=flight6_;
    if(rescan) {
        if(!head_logits_)return fault6(err,"RI556 missing sampling logits");
        haro::kernels::logits_nonfinite_rows(head_logits_,n,int(n_vocab_),m_nf_,cs_);
        if(cudaStreamSynchronize(cs_)!=cudaSuccess)return fault6(err,"RI556 logit scan failed");
        for(int row=0;row<n;++row)for(int b=0;b<haro::kernels::kNonfiniteBlocks;++b)
            if(h_nf_[row*haro::kernels::kNonfiniteBlocks+b]){
                nf_row_=row; nf_mask_|=1ull<<row;nf_pos_=f.pos[row];
            }
    }
    bool ready=n==f.count && key6()==f.key && replay6_==f.nonce;
    if(nonfinite_row()<0)for(int j=0;j<n;++j)ready=ready && unsigned(h_out_[j])<unsigned(n_vocab_);
    if(!f.validate(ready,nonfinite_row()<0)) {
        outcome_=ready?haro::kernels::mih5::v42::Result::discard:haro::kernels::mih5::v42::Result::invalid;
        f.release();last_t_=0;err=ready?"RI556 nonfinite head":"RI556 missing head or stale nonce";return false;
    }
    return true;
}
bool Verifier::current6() const {
    if(!splat6_ && !ri549_6_)return true;
    const auto& fl=flight6_;
    for(int r=0;r<fl.count;++r) {
        const auto& z=cursor6_[r];
        if(fl.batch() && size_t(fl.slot[r])>=slots_.size())return false;
        const auto* x=fl.batch()?slots_[fl.slot[r]]:ss_;
        if(!x || x!=z.root || x->gdn_state!=z.state || x->ple_hist!=z.history ||
           x->qsa_states!=z.index || x->ple_prev[0]!=z.prev0 || x->ple_prev[1]!=z.prev1 ||
           !z.stamp || z.stamp!=fl.nonce || fl.nonce!=replay6_)return false;
    }
    for(const auto& o:hot6_)if(o.live->host_cold_end!=o.cold || o.live->page_generation!=o.generation ||
        o.live->pr_cow!=o.next.pr_cow || o.live->pr_host_k_dev!=o.next.pr_host_k_dev ||
        o.live->pr_host_v_dev!=o.next.pr_host_v_dev)return false;
    return true;
}
bool Verifier::begin_commit6(const ri554::Journal& j,std::string& err) {
    if(!ticket6_)return true;
    auto& f=flight6_;
    bool same=f.count==last_t_ && (!f.batch() || f.base==row_base_);
    for(int t=0;t<f.count && same;t++) {
        const int src=length6_ && t<length6_?path6_[t]:t;
        if(!length6_ || t<length6_)same=f.tokens[src]==last_tokens_[t];
        same=same && (f.batch() ? f.slot[t]==last_rows_[t] && f.pos[t]==last_pos_b_[t] : f.pos[t]==last_pos0_+t);
    }
    same=same && current6();
    if(!same || !mih6_bound(err) || !f.publish(replay6_,key6(),j)) {
        err="RI556 refused stale or unverified publication";return false;
    }
    return true;
}
bool Verifier::publish6(std::string& err) {
    if(!ticket6_)return true;
    using namespace ri556;
    auto& f=flight6_;
    if(splat6_ && (cudaStreamSynchronize(cs_)!=cudaSuccess || !seal6(err)))
        return fault6(err,"RI556 private page sealing failed");
    // One owner thread and one publication fence for the entire root set.
    // Never let a CUDA error escape as a retry against partially copied state.
    if(!f.mine() || f.phase!=Phase::publishing || !current6() || !(key6()==f.key) ||
       cudaEventRecord(commit_done_,cs_)!=cudaSuccess || cudaEventSynchronize(commit_done_)!=cudaSuccess ||
       !copy_bank6(true,err) ||
       (splat6_ && !haro::kernels::haro_splat_pending_flight(true,cs_)) || cudaEventRecord(commit_done_,cs_)!=cudaSuccess ||
       cudaEventSynchronize(commit_done_)!=cudaSuccess)return fault6(err,"RI556 publication failure, reload required");
    prepared6_=0;
    if(splat6_)for(auto& o:hot6_)o.live->host_cold_end=o.next.host_cold_end;
    if(!f.retire(true))return fault6(err,"RI556 missing successor");
    return f.release();
}

// Only on diagnostic replays after the producer and copy streams have retired.
// Each group starts at its local first row tb. Group launches are disjoint.
void Verifier::report6() const {
    if(!h_trace6_)return;
    const unsigned lo=mih_->mih6_bytes()==::haro::mih6::ultra_bytes?4u:3u;
    for(int l=0;l<40;++l)for(int tb=0;tb<max_t_;++tb) {
        const auto* trace=h_trace6_+256*(l*max_t_+tb);
        if(!trace[0])continue;
        const bool approx=(mih6_schedule_&1)!=0;
        unsigned hits[12]{},jobs[12]{},unique=0,all=0,segments=0,tiles=0,strips=0;
        for(int e=0;e<256;++e) {
            const unsigned k=trace[e]>>8;
            unsigned n=trace[e]&255;
            if(!n || k<lo || k>lo+3)continue;
            ++unique;all+=n;
            while(n) {
                const auto q=ri556::width(n,approx), count=std::min(n,q);
                const unsigned bin=(k-lo)*3+(q==2?0:q==8?1:2);
                hits[bin]+=count;++jobs[bin];++segments;n-=count;
                tiles+=q==2?256:16;
                strips+=ri556::strips(count);
            }
        }
        const bool dispatch=fusion6_==unsigned(ri556::Mode::dispatch);
        const bool tile=fusion6_==unsigned(ri556::Mode::tile);
        if(tile)tiles=strips*64;
        const unsigned cap=tile?ri556::grid(sm_count6_):std::min(4096u,all*256);
        const unsigned active=(dispatch || tile)?std::min(cap,tiles)+std::min(cap,2*tiles):segments;
        std::fprintf(stderr,"[ri556] mode=%u layer=%d tb=%d hits=%u unique=%u segments=%u active_ctas=%u empty_ctas=%u k_q_hits_jobs=",
                     fusion6_,l,tb,all,unique,segments,active,((dispatch || tile)?2*cap:all)-active);
        for(unsigned j=0;j<12;++j)if(jobs[j])
            std::fprintf(stderr,"%u/%u/%u/%u,",lo+j/3,j%3==0?2u:j%3==1?8u:16u,hits[j],jobs[j]);
        if(tile && cap) {
            std::fprintf(stderr," rows=%u tree=%d eligible_launches=2 grid=%u strips=%u gu_tiles=%u down_tiles=%u"
                         " gu_full=%u gu_tail=%u down_full=%u down_tail=%u h_e_k=",
                         all/8,int(tree_rec_),cap,strips,tiles,2*tiles,tiles/cap,tiles%cap,2*tiles/cap,2*tiles%cap);
            for(unsigned e=0;e<256;e++)if(trace[e]&255)
                std::fprintf(stderr,"%u/%u/%u,",e,trace[e]&255,trace[e]>>8);
        }
        std::fputc('\n',stderr);
    }
}

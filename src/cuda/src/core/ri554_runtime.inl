// SPDX-License-Identifier: Apache-2.0
// Included once in haro::core, after the CUDA and host loader definitions.
bool Runtime6::init(std::unique_ptr<::haro::mih6::Reader> image,const uint8_t* device_directory,
                    W generation,W budget,W keep,const std::vector<U>& order,
                    bool stage,bool heat,bool look,std::string& err) {
    namespace km=kernels::mih6;
    using namespace ri554;
    static_assert(sizeof(Map)+::haro::mih6::payload+N*4+48*40*8*4+128<2*Mi);
    reader=std::move(image);
    directory=device_directory;reserve=keep;limit=reader->directory().h.bytes;
    dma=stage;adaptive=heat;ahead=look;
    promote_limit=bytes(reader->directory().h.hi);
    if(const auto* e=std::getenv("HARO_RI554_PROMOTE_BYTES"))
        promote_limit=std::min<W>(promote_limit,std::strtoull(e,nullptr,10));
    auto fail=[&](const char* why){err=why;return false;};
    auto event=[](cudaEvent_t& e){return cudaEventCreateWithFlags(&e,cudaEventDisableTiming)==cudaSuccess;};
    const auto* rec=reader->directory().record;
    std::fill_n(predicted,L,cold);
    if(!pool.init(rec,budget,generation,order,true,reader->directory().h.lo))return fail("bad class placement");
    cudaDeviceProp prop{};
    if(cudaGetDevice(&fence.device)!=cudaSuccess || cudaGetDeviceProperties(&prop,fence.device)!=cudaSuccess ||
       prop.major<8 || !prop.canMapHostMemory || (dma && !prop.asyncEngineCount))
        return fail("partial MIH6 requires SM80+, mapped host memory and DMA support");
    // Register the validated, immutable mapping. A platform without read-only
    // registration gets one bounded pinned copy, never a pageable device alias.
    auto* data=const_cast<uint8_t*>(reader->data());
    if(cudaHostRegister(data,limit,cudaHostRegisterMapped|cudaHostRegisterReadOnly)==cudaSuccess) {
        registered=true;host=data;
    } else {
        (void)cudaGetLastError();
        void* pinned=nullptr;
        if(cudaHostAlloc(&pinned,limit,cudaHostAllocMapped)!=cudaSuccess)
            return fail("cannot pin validated MIH6 backing");
        host=static_cast<const uint8_t*>(std::memcpy(pinned,data,limit));
    }
    void* alias=nullptr;
    if(cudaHostGetDevicePointer(&alias,const_cast<uint8_t*>(host),0)!=cudaSuccess ||
       !alias || (uintptr_t(alias)&255))return fail("invalid mapped MIH6 alias");
    binding.alias=static_cast<const uint8_t*>(alias);
    binding.size=pool.used;binding.generation=generation;
    std::copy_n(pool.extent,4,binding.pools);
    if((pool.used && cudaMalloc(&binding.slab,pool.used)!=cudaSuccess) || (uintptr_t(binding.slab)&255) ||
       cudaMalloc(&map,sizeof(Map))!=cudaSuccess || cudaMalloc(&stripe,km::stripe(512))!=cudaSuccess ||
       cudaMalloc(&counters,3*sizeof(*counters))!=cudaSuccess ||
       cudaMemset(counters,0,3*sizeof(*counters))!=cudaSuccess ||
       cudaMemcpy(map,&pool.map,sizeof(Map),cudaMemcpyHostToDevice)!=cudaSuccess)
        return fail("class slab or metadata allocation failed");
    binding.map=map;
    for(U id=0;id<N;++id) {
        W dst=resolve6(id);
        if(!dst)return fail("invalid owner at upload");
        if(pool.map.slot[id].id!=cold &&
           cudaMemcpy(reinterpret_cast<void*>(uintptr_t(dst)),host+rec[id].offset,rec[id].bytes,
                      cudaMemcpyHostToDevice)!=cudaSuccess)return fail("class upload failed");
    }
    if(umf_v2::env_flag_on("HARO_RI554_GATHER1") &&
       cudaMalloc(&gather,ri554::gather_size(pool.lo))!=cudaSuccess)return fail("decode gather allocation failed");
    if(adaptive)shadow=std::make_unique<ri554::Pool>(pool);
    if(dma) {
        if(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking)!=cudaSuccess ||
           cudaHostAlloc(&mask,sizeof(*mask),cudaHostAllocDefault)!=cudaSuccess || !event(masked))
            return fail("staging setup failed");
        for(int j=0;j<2;++j)if(!event(ready[j]) || !event(down[j]))return fail("bank setup failed");
    }
    if(ahead && (cudaMalloc(&hint,bytes(pool.lo+3))!=cudaSuccess || !event(hint_used) || !event(hint_ready)))
        return fail("prediction buffer setup failed");
    if(journal()) {
        if(cudaStreamCreateWithFlags(&writer,cudaStreamNonBlocking)!=cudaSuccess)return fail("publication setup failed");
        if(adaptive)for(auto& f:ring)
            if(!event(f.done) || cudaHostAlloc(&f.host,sizeof(Snapshot),cudaHostAllocDefault)!=cudaSuccess)
                return fail("snapshot ring setup failed");
    }
    fence.epoch=1;fence.enabled=true;
    std::fprintf(stderr,"haro ri554: directory=%u/%u pinned=%u slab=%llu tail=%llu stranded_classes=%u "
        "k%u=%u k%u=%u k%u=%u k%u=%u registered=%d dma=%d heat=%d ahead=%d gather1=%d reserve=%llu\n",
        N,N,pool.count,(unsigned long long)pool.used,(unsigned long long)pool.unused,pool.stranded_classes,
        pool.lo,pool.extent[0].count,pool.lo+1,pool.extent[1].count,pool.lo+2,pool.extent[2].count,pool.lo+3,pool.extent[3].count,
        int(registered),int(dma),int(adaptive),int(ahead),int(gather!=nullptr),(unsigned long long)reserve);
    return true;
}
kernels::mih6::View Runtime6::view6(U layer) const {
    return {directory,limit,binding.generation,layer};
}
uint64_t Runtime6::resolve6(U id) const {
    if(id>=ri554::N || pool.broken)return 0;
    auto b=binding;b.map=&pool.map;
    return pool.lo==4 ? ri554::resolve6<4>(b,limit,b.generation,id,reader->directory().record[id],pool.map.epoch) :
                         ri554::resolve6<3>(b,limit,b.generation,id,reader->directory().record[id],pool.map.epoch);
}
bool Runtime6::room() const {
    return W(mih_device_free_bytes())>=reserve;
}
bool Runtime6::begin(ri550::Submission& s,cudaStream_t stream,bool write) {
    if(!s.begin(fence,stream,write) || pool.broken || s.epoch()!=pool.map.epoch)return false;
    for(auto& f:ring) if(f.pending) {
        auto result=cudaEventQuery(f.done);
        if(result==cudaSuccess)f.pending=false;
        else if(result!=cudaErrorNotReady){pool.broken=true;return false;}
    }
    return true;
}
Runtime6::~Runtime6() {
    fence.drain();
    if(copy)cudaStreamSynchronize(copy);
    if(writer)cudaStreamSynchronize(writer);
    for(auto& f:ring) {
        if(f.done)cudaEventDestroy(f.done);
        if(f.host)cudaFreeHost(f.host);
    }
    for(auto e:{down[0],down[1],ready[0],ready[1],masked,hint_ready,hint_used})if(e)cudaEventDestroy(e);
    if(copy)cudaStreamDestroy(copy);
    if(writer)cudaStreamDestroy(writer);
    if(mask)cudaFreeHost(mask);
    if(hint)cudaFree(hint);
    if(guess!=ri554::cold)wasted+=ri554::bytes(guess_k);
    unsigned long long log[3]{};
    if(counters) {
        const bool ok=cudaMemcpy(log,counters,sizeof log,cudaMemcpyDeviceToHost)==cudaSuccess;
        std::fprintf(stderr,"haro ri554: counters_valid=%d hot_hits=%llu cold_hits=%llu mapped_demand_bytes=%llu "
          "dma_records=%llu dma_bytes=%llu waves=%llu promotions=%llu promotion_bytes=%llu skipped=%llu "
          "prefetched=%llu useful=%llu wasted=%llu\n",int(ok),log[0],log[1],log[2],
          (unsigned long long)demands,(unsigned long long)staged,(unsigned long long)waves,
          (unsigned long long)moves,(unsigned long long)migrated,(unsigned long long)skipped,
          (unsigned long long)prefetched,(unsigned long long)useful,(unsigned long long)wasted);
        cudaFree(counters);
    }
    if(gather)cudaFree(gather);
    if(shadow)std::fprintf(stderr,"haro ri554: committed_cold_bytes=%llu shadow_lru_cold_bytes=%llu static_freeze=%d\n",
        (unsigned long long)policy_bytes,(unsigned long long)shadow_bytes,int(losses>=8));
    if(stripe)cudaFree(stripe);
    if(binding.slab)cudaFree(binding.slab);
    if(map)cudaFree(map);
    if(host) {
        if(registered)cudaHostUnregister(const_cast<uint8_t*>(host));
        else cudaFreeHost(const_cast<uint8_t*>(host));
    }
}

bool Runtime6::project_staged6(const kernels::mih6::Partial& r,const kernels::mih6::Bank* banks,
                               cudaStream_t cs,bool last_stripe) {
    namespace km=kernels::mih6;
    using namespace ri554;
    if(!dma)return km::project_partial(r,cs)==0;
    // Called with a reader lease. Both extents are borrowed only until the
    // final down consumer retires. A failure drains the independent DMA stream.
    const auto abort=[&](){pool.broken=true;(void)cudaStreamSynchronize(copy);return false;};
    if(!banks || next_stripe==UINT64_MAX)return abort();
    const U l=r.view.layer;
    const auto* rec=reader->directory().record+l*E;
    const Tag now{binding.generation,++next_stripe,incarnation,pool.map.epoch,l};
    for(int b=0;b<2;++b)if(cudaEventRecord(down[b],cs)!=cudaSuccess)return abort();
    if(km::start_stripe(r,mask,cs,masked) || cudaEventSynchronize(masked)!=cudaSuccess)return abort();
    Mask cold_ids=*mask;
    if(guess!=cold) {
        if(cudaStreamWaitEvent(cs,hint_ready,0)!=cudaSuccess)return abort();
        const bool hit=hint_tag.matches(now) && guess<E && cold_ids.has(guess) &&
            rec[guess].k==guess_k && pool.map.slot[l*E+guess].id==cold && resolve6(l*E+guess);
        if(hit) {
            Wave first{};
            if(!first.add(guess,guess_k) || km::run_wave(r,first,{{hint,nullptr},{bytes(pool.lo+3),0}},cs))return abort();
            cold_ids.bits[guess/32]&=~(1u<<(guess%32));useful+=bytes(guess_k);
        } else wasted+=bytes(guess_k);
        if(cudaEventRecord(hint_used,cs)!=cudaSuccess || cudaStreamWaitEvent(copy,hint_used,0)!=cudaSuccess)
            return abort();
        guess=cold;
    }
    Waves plan;
    if(!plan.build(rec,cold_ids,pool.lo))return abort();
    for(U j=0;j<plan.n;++j) {
        const auto& w=plan.list[j];const U b=j&1;
        if(cudaStreamWaitEvent(copy,down[b],0)!=cudaSuccess)return abort();
        for(U z=0;z<w.size;++z) {
            const auto item=w.records[z];
            const auto& d=rec[item.e];
            const U id=l*E+item.e,reg=item.region;
            if(pool.map.slot[id].id!=cold || !resolve6(id) || d.k!=item.k || reg>1 ||
               item.offset>banks[b].capacity[reg] || d.bytes>banks[b].capacity[reg]-item.offset ||
               cudaMemcpyAsync(banks[b].ptr[reg]+item.offset,host+d.offset,d.bytes,
                               cudaMemcpyHostToDevice,copy)!=cudaSuccess)return abort();
            ++demands;staged+=d.bytes;
        }
        if(cudaEventRecord(ready[b],copy)!=cudaSuccess || cudaStreamWaitEvent(cs,ready[b],0)!=cudaSuccess ||
           km::run_wave(r,w,banks[b],cs) || cudaEventRecord(down[b],cs)!=cudaSuccess)return abort();
        ++waves;
    }
    // A prediction owns a separate charged record. It can overlap the last
    // wave but cannot hold either DQ bank past this reader's completion.
    if(ahead && last_stripe && l+1<L && predicted[l+1]<E) {
        const auto e=predicted[l+1],id=(l+1)*E+e;
        if(pool.map.slot[id].id==cold) {
            const auto& d=rec[E+e];
            if(!resolve6(id) || next_stripe==UINT64_MAX || incarnation==UINT64_MAX ||
               cudaMemcpyAsync(hint,host+d.offset,d.bytes,cudaMemcpyHostToDevice,copy)!=cudaSuccess ||
               cudaEventRecord(hint_ready,copy)!=cudaSuccess)return abort();
            guess=e;guess_k=d.k;prefetched+=d.bytes;
            hint_tag={binding.generation,next_stripe+1,++incarnation,pool.map.epoch,l+1};
        }
    }
    if(km::check_stripe(r,cs) || (guess!=cold && cudaStreamWaitEvent(cs,hint_ready,0)!=cudaSuccess))return abort();
    return true;
}

bool Runtime6::commit(const int32_t* ids,int pitch,const ri554::Journal& accepted) {
    using namespace ri554;
    ri550::Submission write;
    if(!begin(write,writer,true))return false;
    Change x;
    if(!pool.observe(ids,pitch,accepted,x,adaptive && losses<8 ? promote_limit:0))return false;
    if(shadow)for(int j=0;j<accepted.rows;++j)for(U l=0;l<L;++l)for(U s=0;s<slots;++s) {
        const U id=l*E+ids[(l*pitch+accepted.indices[j])*slots+s];
        if(pool.map.slot[id].id==cold)policy_bytes+=bytes(pool.width[id]);
        if(!shadow->shadow_access(id,shadow_bytes))return false;
    }
    if(ahead)for(U l=0;l<L;++l) {
        predicted[l]=cold;
        const auto* row=ids+slots*(pitch*l+accepted.indices[accepted.rows-1]);
        for(U s=0;s<slots;++s)if(pool.map.slot[l*E+row[s]].id==cold){predicted[l]=row[s];break;}
    }
    if(recent!=cold && pool.time-watch>=3) {
        losses=(pool.last_seen[recent]<=watch || pool.last_seen[displaced]>watch)?losses+1:0;
        recent=cold;
    }
    if(losses>=8 || x.incoming==cold)return write.finish();
    Flight* cell=nullptr;
    for(auto& f:ring)if(!f.pending){cell=&f;break;}
    if(!cell){++skipped;return write.finish();}
    const W address=resolve6(x.victim);
    if(!address || !pool.valid(x) || !resolve6(x.incoming) || x.epoch!=write.epoch())return false;
    const auto& d=reader->directory().record[x.incoming];
    const U epoch=x.epoch+1;
    auto* snap=cell->host;
    *snap={{cold,epoch},{x.slot,epoch},{x.incoming,epoch},epoch};
    auto upload=[&](void* dst,const void* src,W n) {
        return cudaMemcpyAsync(dst,src,n,cudaMemcpyHostToDevice,writer)==cudaSuccess;
    };
    // The old owner ceases to be recoverable after this point. Poison
    // instead of rolling back just the metadata on any submission failure.
    if(!pool.transact(x,[&]{
        return upload(reinterpret_cast<void*>(uintptr_t(address)),host+d.offset,d.bytes) &&
            upload(map->slot+x.victim,&snap->removed,sizeof(Entry)) &&
            upload(map->slot+x.incoming,&snap->added,sizeof(Entry)) &&
            upload(map->owner+x.slot,&snap->owner,sizeof(Entry)) &&
            upload(&map->epoch,&snap->epoch,sizeof(U)) && cudaEventRecord(cell->done,writer)==cudaSuccess;
    }))return false;
    if(recent==cold){recent=x.incoming;displaced=x.victim;watch=pool.time;}
    cell->pending=true;
    fence.epoch=epoch;++moves;migrated+=d.bytes;
    if(!write.finish()) {pool.broken=true;return false;}
    return true;
}

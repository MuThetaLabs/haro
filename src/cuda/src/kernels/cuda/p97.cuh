// Graph-safe one-layer lookahead for the two independent Splat lanes.
// Predictions are page numbers only. Every window re-reads the current COW mapping.
struct P97View {
    uint8_t* data;
    int* map;
    int* prediction;
    unsigned long long* stats;
};
constexpr int P97_SLOTS = 128, P97_BUCKETS = 8192, P97_HEADS = 2;
static_assert(kSplatPrMaxSelPages == P97_SLOTS);
constexpr int P97_BYTES = 2 * 9216;
__global__ void haro_p97_prefetch(const uint8_t* K, const uint8_t* V, const int32_t* uid,
        int nchunks, int shift, const int32_t* count, int capacity, int bytes, P97View b) {
    int i=blockIdx.x, h=blockIdx.y, t=threadIdx.x;
    const int* last=b.prediction + (2*h+i/P97_SLOTS)*(P97_SLOTS+1);
    const int rank=i%P97_SLOTS;
    if (rank>=last[0]) return;
    int p=last[rank+1];
    if (p<0 || p>=capacity || p>=count[0]) return;
    size_t off=(size_t(h)*capacity+p)*bytes;
    bool host=false;
    #pragma unroll
    for (int v=0;v<2;++v) {
        size_t a=off+v*size_t(V-K);
        int lo=a>>shift, hi=(a+bytes-1)>>shift;
        if (lo<0 || hi>=nchunks || uid[lo]<=0 || uid[hi]<=0) return;
        host |= (uid[lo]|uid[hi])&1;
    }
    if (!host) return;
    // First and last queries often overlap. Only the CTA claiming this
    // bucket fetches the page. Gather checks the tag after the stream join.
    const int slot=h*2*P97_SLOTS+i;
    __shared__ int taken;
    if (!t) taken=atomicCAS(b.map+h*P97_BUCKETS+(p&(P97_BUCKETS-1)),0,((p+1)<<9)|slot);
    __syncthreads();
    if (taken) return;
    uint4* dst=(uint4*)(b.data+slot*P97_BYTES);
    for(int j=t;j<bytes/16;j+=256) {
        dst[j]=((const uint4*)(K+off))[j];
        dst[j+bytes/16]=((const uint4*)(V+off))[j];
    }
    if (!t && b.stats) atomicAdd(b.stats,1ull);
}
struct P97Pipe {
    cudaStream_t copy{};
    cudaEvent_t fork[2]{}, ready[2]{};
    P97View views[2][2]{};
    int* history{};
    unsigned long long* stats{};
};
static P97Pipe p97;
static void p97_check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void p97_init(int heads,int lanes) {
    const char* on=std::getenv("HARO_SPLAT_PREFETCH");
    if (p97.copy || heads!=2 || lanes!=2 || !on || on[0]!='1') return;
    p97_check(cudaStreamCreateWithFlags(&p97.copy,cudaStreamNonBlocking));
    const size_t hist=10*2*4*(P97_SLOTS+1)*sizeof(int);
    p97_check(cudaMalloc(&p97.history,hist));
    p97_check(cudaMemset(p97.history,0,hist));
    p97_check(cudaMalloc(&p97.stats,3*sizeof(unsigned long long)));
    p97_check(cudaMemset(p97.stats,0,3*sizeof(unsigned long long)));
    for(int b=0;b<2;b++) {
        p97_check(cudaEventCreateWithFlags(&p97.fork[b],cudaEventDisableTiming));
        p97_check(cudaEventCreateWithFlags(&p97.ready[b],cudaEventDisableTiming));
        for(auto& v:p97.views[b]) {
            p97_check(cudaMalloc(&v.data,4*P97_SLOTS*P97_BYTES));
            p97_check(cudaMalloc(&v.map,2*P97_BUCKETS*sizeof(int)));
            v.stats=p97.stats;
        }
    }
    p97_check(cudaDeviceSynchronize());
    std::fprintf(stderr,"[r85] p97 enabled, two buffers, two slots, nonblocking copy stream\n");
}
static P97View p97_view(int q,int slot) {
    if (!p97.copy || q<0 || q>=10 || slot<0 || slot>=2) return {};
    auto v=p97.views[q&1][slot];
    v.prediction=p97.history+(2*q+slot)*4*(P97_SLOTS+1);
    return v;
}
bool haro_p97_start(int q, const HaroSplatKvState& a,const HaroSplatKvState& b,void* stream) {
    if (!p97.copy || q<0 || q>=10) return false;
    for(auto st:{&a,&b})
        if(!st->enabled || !haro_cow::uid_dev(*st) || st->pr_max_pages>65536 || st->n_head_kv!=2) return false;
    int bank=q&1;
    p97_check(cudaEventRecord(p97.fork[bank],(cudaStream_t)stream));
    p97_check(cudaStreamWaitEvent(p97.copy,p97.fork[bank],0));
    for(int i=0;i<2;i++) {
        auto v=p97_view(q,i);
        const auto& st=i?b:a;
        p97_check(cudaMemsetAsync(v.map,0,2*P97_BUCKETS*sizeof(int),p97.copy));
        haro_p97_prefetch<<<dim3(2*P97_SLOTS,2),256,0,p97.copy>>>(st.pr_host_k_dev,st.pr_host_v_dev,
            haro_cow::uid_dev(st),haro_cow::uid_count(st),haro_cow::chunk_shift(),st.d_counts,
            st.pr_max_pages,st.pr_use_q3?7168:9216,v);
        splat_check("p97 lookahead");
    }
    p97_check(cudaEventRecord(p97.ready[bank],p97.copy));
    return true;
}
void haro_p97_join(int q,void* stream) {
    p97_check(cudaStreamWaitEvent((cudaStream_t)stream,p97.ready[q&1],0));
}
void haro_p97_report() {
    unsigned long long v[3]{};
    if (p97.stats && cudaMemcpy(v,p97.stats,sizeof v,cudaMemcpyDeviceToHost)==cudaSuccess)
        std::fprintf(stderr,"[r85] p97 fetched=%llu hits=%llu misses=%llu\n",v[0],v[1],v[2]);
}

// Host contracts and finite-array tests. Never link a GPU runtime.
#include "haro/core/continuation_contract.hpp"
#include "haro/core/serve_stop_bound.hpp"
#include "haro/core/haro_trunk_overlay.hpp"
#include "haro/core/haro_vxdf.hpp"
#include "haro/kernels/haro_splat_kv.hpp"
#include "haro/quant/dequant.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"
#include <cstddef>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

using haro::kernels::mih::MihLayerDispatch;
// The residency flag occupies padding. The prior tag and all payload fields retain their offsets.
static_assert(offsetof(MihLayerDispatch, is_5trit) == 8);
static_assert(offsetof(MihLayerDispatch, base_resident) == 9);
static_assert(offsetof(MihLayerDispatch, d_model) == 12);
static_assert(offsetof(MihLayerDispatch, base_expert_bytes) == 24);
static_assert(offsetof(MihLayerDispatch, base_layer_dev) == 112);

#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
namespace haro::kernels {
namespace {
constexpr uint32_t kSplatCkptMagic = 0x31534b48u;
#include "../src/kernels/cuda/hks1_layout.inl"
}
void checkpoint(int pages) {
    static_assert(sizeof(SplatCkptHead) == 72, "HKS1 header ABI");
    HaroSplatKvState st{};
    uint16_t ring = 0;
    uint8_t tree = 0;
    float sum = 0;
    int cold = 64 + pages*64;
    int32_t counts[4] = {pages, 0, cold, pages};
    st.enabled = st.cfg.page_router_host = st.cfg.splat_tree = true;
    st.cfg.gdn_spillover = false;
    st.max_cells = 32768;
    st.cfg.hot_cap = 9216;
    st.cfg.sink_len = 64;
    st.pr_max_pages = 512;
    st.pr_max_super = 32;
    st.d_counts = counts;
    st.pr_sum_k = &sum;
    st.hot_ring_k = st.hot_ring_v = &ring;
    st.host_cold_end = cold;
    st.pr_tree_mu_k = st.pr_tree_var_k = st.pr_tree_min_k = st.pr_tree_max_k = &tree;
    for (int live : {0, 1, 63, 64, 9215, 9216}) {
        SplatCkptLayout layout{};
        int tokens = cold + live;
        REQUIRE(splat_ckpt_layout(st, tokens, cold, pages, layout, nullptr));
        REQUIRE(layout.h.node == (pages%16 ? (pages-1)/16 : -1));
        std::vector<uint8_t> raw(layout.h.total);
        std::memcpy(raw.data(), &layout.h, sizeof layout.h);
        std::memcpy(raw.data()+layout.counts, counts, sizeof counts);
        auto read = [&](size_t bytes) {
            return splat_checkpoint_span(st, tokens, raw.data(), bytes, nullptr);
        };
        REQUIRE(read(raw.size()) == raw.size());
        REQUIRE(!read(raw.size()-1));
        for (auto at : {uint64_t(0), uint64_t(4), uint64_t(8), uint64_t(16), uint64_t(32),
                        uint64_t(48), uint64_t(56), uint64_t(60), uint64_t(64),
                        layout.counts, layout.counts+4, layout.counts+8, layout.counts+12}) {
            raw[at] ^= 1;
            REQUIRE(!read(raw.size()));
            raw[at] ^= 1;
        }
        int64_t done = 0;
        REQUIRE(splat_ring_runs(layout.h, [&](int64_t slot, int64_t at, int64_t n) {
            REQUIRE(slot == (cold-64+done)%9216 && at == done && slot+n <= 9216);
            done += n;
            return true;
        }));
        REQUIRE(done == live);
    }
}
}

void quant(int tag, int width, bool add) {
    using T = haro::core::HaroTrunkOverlay;
    const std::string path = "host_fixture_"+std::to_string(tag)+"_"+std::to_string(width)+
                             (add ? "_delta.fixture" : "_exact.fixture");
    const int rows = 3;
    const int n = rows * width;
    std::string header = "{\"__metadata__\":{\"kind\":\""+std::string(add ? "additive" : "exact")+
        "\"},\"model.layers.3.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[3,"+
        std::to_string(width)+"],\"data_offsets\":[0,"+std::to_string(2*n)+"]}}";
    while (header.size() % 8) header += " ";
    const uint64_t len = header.size();
    std::vector<uint16_t> input(n);
    for (int i = width; i < n; ++i)
        input[i] = T::f32_to_bf16_rne(i < 2*width ? float((i*7)%129-64)/64 : -0.5f);
    {
        std::ofstream out(path, std::ios::binary);
        out.write((const char*)&len,8).write(header.data(),len).write((const char*)input.data(),2*n);
        REQUIRE(out.good());
    }
    std::string err;
    T overlay;
    if (!overlay.load(path,err)) throw std::runtime_error(err);
    auto e = overlay.find_gguf("blk.3.attn_q.weight");
    REQUIRE(e && overlay.tensor_count()==1);
    const int stride = tag==8 ? 34*(width/32) : (tag==12 ? 144 : 210)*(width/256);
    std::vector<uint8_t> bytes(rows*stride+32,0xdb), base(rows*stride);
    auto p = bytes.data()+16;
    REQUIRE(!overlay.apply_native_quant_host(*e,base.data(),tag,p,width-1,rows,err));
    REQUIRE(!overlay.apply_native_quant_host(*e,base.data(),11,p,width,rows,err));
    REQUIRE(overlay.apply_native_quant_host(*e,base.data(),tag,p,width,rows,err));
    for (int j=0; j<16; ++j) REQUIRE(bytes[j]==0xdb && bytes[bytes.size()-1-j]==0xdb);
    std::vector<float> result(width);
    for (int row=0; row<rows; ++row) {
        REQUIRE(haro::quant::dequant_row(static_cast<haro::quant::Type>(tag),p+row*stride,result.data(),width));
        for (int i=0; i<width; ++i) {
            REQUIRE(std::isfinite(result[i]));
            REQUIRE(std::abs(result[i]-T::bf16_to_f32(input[row*width+i])) < (tag==8 ? .01f : tag==12 ? .20f : .06f));
        }
    }
    bool tab = false;
    T::LayoutPerm perm{};
    std::string name;
    for (const auto* bad : {"visual.encoder", "model.layers.0.mlp.gate.weight",
                            "model.layers.0.mlp.experts.0.gate_proj.weight", "mmproj.weight", "lm_head.weight"})
        REQUIRE(!T::map_trunk_name(bad,name,tab,perm));
}

void branches() {
    using namespace haro::vxdf;
    using namespace haro::continuation;
    int32_t a[15], b[15];
    float p[15], q[15];
    for(int i=0; i<15; ++i) { a[i]=20+i; b[i]=40+i; p[i]=.61f; q[i]=.39f; }
    for(int k=1; k<=16; ++k) {
        auto t = build_vxdf_tree(TreeMode::ModeTOpt, 1, k-1, a,p,b,q,nullptr,.55f,.2f,k);
        REQUIRE(t.n_nodes >= 1 && t.n_nodes<=k);
        int32_t parents[16]{}, picks[16]{};
        for (int i=0; i<t.n_nodes; ++i) {
            parents[i]=t.parent[i];
            REQUIRE(ancestry(i,t.spine_len,parents[i],t.depth[i],t.ancestor_mask[i]));
            REQUIRE(!ancestry(i,t.spine_len,parents[i],t.depth[i],t.ancestor_mask[i]^1));
            if(i<t.spine_len) continue;
            int kept = parents[i]+1;
            for(int s=1; s<kept; ++s) picks[s-1]=t.token_id[s];
            picks[kept-1]=t.token_id[i];
            picks[i]=87;
            auto got = verify_vxdf_tree_greedy(t,picks);
            REQUIRE(got.accepted_leaf==i && got.spine_keep==kept);
            REQUIRE(leaf_commit(i,t.n_nodes,t.spine_len,kept,parents));
            REQUIRE(!leaf_commit(i,t.n_nodes,t.spine_len,kept+1,parents));
        }
    }
    for(float x : {0.f,std::nextafter(0.f,1.f),.5f,std::nextafter(1.f,0.f),1.f,-1.f,2.f,NAN,INFINITY}) {
        p[0]=x;
        auto t = build_vxdf_tree(TreeMode::ModeT1,1,1,a,p,b,q,nullptr);
        if (!std::isfinite(x) || x<0 || x>1) REQUIRE(t.n_nodes==1);
        else REQUIRE(t.n_nodes>=2);
        for(int i=0;i<t.n_nodes;++i) REQUIRE(std::isfinite(t.cum_prob[i]));
    }
}
template<int N>
static void split_layout() {
    using Layout = haro::continuation::SplitLayout<N>;
    std::array<int, Layout::words> buffer;
    buffer.fill(-1);
    int changed = 0;
    for (int s = 0; s < N; ++s) {
        for (int k = 0; k < 258; ++k) {
            const int pos = k < 256 ? Layout::stride*s + k
                : Layout::stats + Layout::stats_stride*s + k - 256;
            REQUIRE(pos >= 0 && pos < N*258 && buffer[pos] == -1);
            buffer[pos] = s*258+k;
            changed += pos != buffer[pos];
        }
    }
    // Independent reader. An interleaved reader would mistake split one for stats.
    for (int s = 0; s < N; ++s) {
        for (int k = 0; k < 256; ++k)
            REQUIRE(buffer[s*(N == 32 ? 256 : 258) + k] == s*258+k);
        for (int b = 0; b != 2; ++b)
            REQUIRE(buffer[(N == 32 ? 8192 + 2*s : 258*s + 256) + b] == 258*s + 256+b);
    }
    REQUIRE(changed == (N == 32 ? 7998 : 0));
    if (N == 32) REQUIRE(sizeof(buffer) == 33024 && buffer[256] == 258);
}

static void ring() {
    using namespace haro::continuation;
    for (int cap : {1, 2, 3, 31, 64, 257, 9216}) {
        for (int start : {0, cap/2, cap-1}) {
            for (int length : {0, 1, cap-1, cap, cap+1, 3*cap}) {
                for (int d = 0; d < length; ++d)
                    REQUIRE(ring_slot(start+d, d, cap) == (start+d)%cap);
            }
        }
    }
}

static void clipping() {
    using namespace haro::core;
    const int32_t ids[] = {8, 9, 10, 11, 12};
    for (int end = 0; end <= 5; ++end) {
        for (int left = 1; left <= 6; ++left) {
            for (int hold : {-1, 1, 3, 5}) {
                const auto remaining = serve_hold_remaining(5, 17, 17+left, hold < 0 ? -1 : 17+hold, 99, ids);
                int visible = serve_stop_bound(5, remaining, ids, [=](int x) { return x == 8+end; });
                int expected = std::min({5, end+1, left, hold < 0 ? 5 : hold});
                REQUIRE(visible == expected);
                // Only the final input can be the accepted leaf.
                REQUIRE((visible == 5) == (left >= 5 && end >= 4 && (hold == -1 || hold >= 5)));
            }
        }
    }
    REQUIRE(serve_hold_remaining(5, 17, 22, 20, 9, ids) == 5);
    REQUIRE(serve_hold_remaining(5, 17, 22, 20, 11, ids) == 3);
}

static void dispatch() {
    using namespace haro::continuation;
    for (int t = 0; t <= 17; ++t) {
        REQUIRE(ab_rows(false, 2048, t) == (7 <= t && t <= 16));
        REQUIRE(!ab_rows(true, 2048, t) && !ab_rows(false, 1024, t));
        for (int tag : {4, 5, 6}) {
            const bool eligible = tag == 4 || tag == 6;
            REQUIRE(resident_shape(false,true,eligible,2048,512,0,t) ==
                    (tag != 5 && t > 0 && t <= 16));
            REQUIRE(!resident_shape(false,false,eligible,2048,512,0,t));
            REQUIRE(!resident_shape(false,true,eligible,2048,512,1,t));
            REQUIRE(!resident_shape(false,true,eligible,1024,512,0,t));
            REQUIRE(!resident_shape(false,true,eligible,2048,256,0,t));
            REQUIRE(!resident_shape(true,true,eligible,2048,512,0,t));
        }
    }
    REQUIRE(!tile21(-1) && !tile21(0) && tile21(1));
    REQUIRE(tile21(21503) && tile21(21504) && !tile21(21505));
}

static void reserve() {
    using namespace haro::continuation;
    constexpr auto gib = 1ull << 30;
    REQUIRE(reserve_device(8,6,24*gib) && reserve_device(8,6,23*gib));
    REQUIRE(!reserve_device(8,6,23*gib-1) && !reserve_device(8,6,24*gib+1));
    for (int cap : {75, 89, 90, 120})
        REQUIRE(!reserve_device(cap/10, cap%10, 24*gib));
    for (int request : {0,1279,1280,1281,1536,2048,3072}) {
        REQUIRE(reserve_floor(true,1280,request) == std::max(1280, request));
        REQUIRE(reserve_floor(true,1536,request) == std::max(1536, request));
        REQUIRE(reserve_floor(false,1280,request) == std::max(2048, request));
        REQUIRE(reserve_floor(false,1536,request) == std::max(2048, request));
    }
}

int main(int argc,char** argv) {
    try {
        REQUIRE(argc>=2);
        const std::string op = argv[1];
        if(op=="quant" && argc==5) quant(std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4])!=0);
        else if(op=="tree") branches();
        else if(op=="split8") split_layout<8>();
        else if(op=="split16") split_layout<16>();
        else if(op=="split32") split_layout<32>();
        else if(op=="ring") ring();
        else if(op=="dispatch") dispatch();
        else if(op=="clipping") clipping();
        else if(op=="reserve") reserve();
        else if(op=="checkpoint" && argc==3) haro::kernels::checkpoint(std::stoi(argv[2]));
        else return 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr,"%s\n",ex.what());
        return 1;
    }
    return 0;
}

#include "haro/core/ri812_policy.hpp"
#include "haro/kernels/haro_splat_kv.hpp"
#include "haro/core/v095_draft_pack.hpp"
// src/core/dflash2.cpp - see include/haro/core/dflash2.hpp.
#include "haro/core/dflash2.hpp"
#include "haro/core/wave2_layout.hpp"
#include "haro/core/ri510.hpp"
#include "haro/core/haro_vxdf.hpp"

#include "haro/core/native_head.hpp"
#include "haro/core/on_device.hpp"
#include "haro/core/weights.hpp"
#include "haro/kernels/dflash2.hpp"
#include "haro/kernels/elementwise.hpp"
#include "haro/kernels/native_mmvq.hpp"
#include "haro/kernels/native_qsa.hpp"
#include "haro/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <atomic>
#include <initializer_list>
#include <stdexcept>

#include <filesystem>

namespace haro::core {
static cudaError_t destroyD746(cudaGraphExec_t exec) {
    if (haro::kernels::keyed770()) haro::kernels::release746(exec);
    return cudaGraphExecDestroy(exec);
}
// An address or a draft width alone never authenticates a graph after a rebind.
static bool refresh785(cudaGraphExec_t& ex,std::string& err) {
    if (!ex || !(kernels::plan770().phase785() || kernels::plan770().trialKey800())) return true;
    const int rc=kernels::recapture770(ex);
    if (rc<0 || (rc && destroyD746(ex)!=cudaSuccess)) {
        err="RI785 unsafe draft graph retirement";return false;
    }
    if (rc) ex=nullptr;
    return true;
}
static cudaError_t replayD746(cudaGraphExec_t exec,cudaStream_t cs,const char* kind="DRAFT") {
    if (!haro::kernels::keyed770()) return cudaGraphLaunch(exec,cs);
    auto pick=(cudaGraphExec_t)haro::kernels::select746(exec,cs,kind);
    if (!pick) { haro::kernels::finish746(exec,cs,false); return cudaErrorInvalidResourceHandle; }
    const auto rc=cudaGraphLaunch(pick,cs);
    haro::kernels::finish746(exec,cs,rc==cudaSuccess);
    return rc;
}
static cudaError_t draftBind746(cudaGraphExec_t* exec,cudaGraph_t graph,unsigned long long flags) {
    const auto rc=cudaGraphInstantiate(exec,graph,flags);
    if (rc==cudaSuccess && haro::kernels::keyed770())
        haro::kernels::bind746(*exec,nullptr,flags,"draft");
    return rc;
}
int64_t Dflash2Drafter::reserve_mib(const std::string& path, int64_t fallback) noexcept {
    if (path.empty()) return fallback;
    try {
        std::error_code ec;
        const auto size = std::filesystem::file_size(std::filesystem::u8path(path), ec);
        if (ec || !size || size > 0x7fffffffffffffffULL) return fallback;
        return 64 + static_cast<int64_t>(size >> 20) + ((size & 0xfffffu) != 0);
    } catch (...) {
        return fallback;
    }
}
namespace {

using Clock = std::chrono::steady_clock;
using DraftMap = haro::v095::DraftMap;
static_assert(DraftMap::rows == Dflash2Drafter::kDrafts && DraftMap::topk == kernels::kDf2TopK);
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

constexpr int GGML_Q8_0 = 8;

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    prof_report();
    prof_free();
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    side_abort();
    for(auto& worker : tip_workers_) worker.reset();
    for (auto graph : side_graph_) if (graph) destroyD746(graph);
    if (side_stream_) cudaStreamDestroy(side_stream_);
    if (side_ready_) cudaEventDestroy(side_ready_);
    if (side_done_) cudaEventDestroy(side_done_);
    if (side_meta_) cudaFree(side_meta_);
    if (side_host_) cudaFreeHost(side_host_);
    for (cudaGraphExec_t& e : exec_)
        if (e) destroyD746(e);
    if (vxdf_fb_exec_) destroyD746(vxdf_fb_exec_);
    if (vxdf_t2_exec_) destroyD746(vxdf_t2_exec_);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    if (h_logq_) cudaFreeHost(h_logq_);
    if (h_logd_) cudaFreeHost(h_logd_);
    fr(hot_dev_);
    fr(rb_q_); fr(rb_d_); fr(rb_pos_);
    if (!blob_shared_) {
        fr(blob_);
        fr(d_vxdf_shortlist_);
        for (auto& kv : fp8_24_mats_) haro::kernels::r106::free_fp8_24_weight(kv.second);
        fp8_24_mats_.clear();
    }
    fr(landing_); if (dpend_) cudaFreeHost(dpend_); fr(tag_); fr(d_meta_);
    for (int l = 0; l < 8; ++l) { fr(kring_[l]); fr(vring_[l]); }
    if (!scratch_shared_) {
        fr(vxdf_lse_parts_);
        fr(xq_); fr(xil_); fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_); fr(rt_ctx_); fr(rope_inv_);
        fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(ao_); fr(o_);
        fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_); fr(logits_); fr(topval_); fr(hsel_); fr(toptok_); fr(topscratch_);
        fr(fp8_act_buf_); fr(fp8_act_scale_);
        fr(fp8_act_buf_ctx_); fr(fp8_act_scale_ctx_);
    }
    if (!dhead_shared_ && !blob_shared_) { fr(dvocab_); fr(dhead_); }
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (h_t2_meta_) cudaFreeHost(h_t2_meta_);
    if (h_tree2_meta_) cudaFreeHost(h_tree2_meta_);
    if (!stream_shared_) {
        if (cs_) cudaStreamDestroy(cs_);
        if (cs2_) cudaStreamDestroy(cs2_);
        if (ev_fork_) cudaEventDestroy(ev_fork_);
        if (ev_join_) cudaEventDestroy(ev_join_);
        for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_hs_) if (e) cudaEventDestroy(e);
    }
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
    free_ctx_batch();
    free_multi_batch();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;
    int32_t* pos = nullptr;
    float* rt = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    cudaEvent_t ev[2] = {};
};

void Dflash2Drafter::free_ctx_batch() {
    if (!ctx_batch_) return;
    auto* cb = ctx_batch_;
    ctx_batch_ = nullptr;
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(cb->pos); fr(cb->rt); fr(cb->xqc); fr(cb->xdc); fr(cb->fcy); fr(cb->kc); fr(cb->vc);
    for (int i = 0; i < 2; ++i) {
        if (cb->h_logq[i]) cudaFreeHost(cb->h_logq[i]);
        if (cb->h_logd[i]) cudaFreeHost(cb->h_logd[i]);
        if (cb->ev[i]) cudaEventDestroy(cb->ev[i]);
    }
    delete cb;
}

bool Dflash2Drafter::ensure_ctx_batch(std::string& err) {
    if (ctx_batch_) return true;
    auto* cb = new CtxBatch();
    constexpr int B = CtxBatch::kB;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess;
    };
    const size_t tap_n = std::max<size_t>(taps_.size(), 1) * (size_t) N_;
    bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
              dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
              dev(&cb->fcy, (size_t) B * N_) && dev(&cb->kc, (size_t) B * NKV_ * HD_) &&
              dev(&cb->vc, (size_t) B * NKV_ * HD_);
    for (int i = 0; ok && i < 2; ++i) {
        ok = cudaEventCreateWithFlags(&cb->ev[i], cudaEventDisableTiming) == cudaSuccess;
        if (ok && log_on_) {
            ok = cudaHostAlloc((void**) &cb->h_logq[i], (size_t) B * N_, cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &cb->h_logd[i], (size_t) B * (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        ctx_batch_ = cb;
        free_ctx_batch();
        (void) err;
        return false;
    }
    ctx_batch_ = cb;
    return true;
}

struct Dflash2Drafter::MultiBatch {
    static constexpr int kMaxSlots = 24;
    static constexpr int kBlkRows = 8;
    static constexpr int kMaxB = kMaxSlots * kBlkRows;   // 192 rows
    static constexpr int kMaxCtx = 192;
    static constexpr int kMaxHead = 48;                  // sum(n_drafts) <= 48 (W48 multi-slot batch drafting!)

    float* taps_all = nullptr;
    int32_t* pos_ctx = nullptr;
    int32_t* pos_blk = nullptr;
    int32_t* tok_blk = nullptr;
    int32_t* slot_meta = nullptr;       // [kMaxSlots * 4]: anchor_tok, anchor_pos, epoch, pad
    float* rt_ctx = nullptr;
    float* rt_blk = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    uint8_t* xqp = nullptr;
    float* xdp = nullptr;
    float* h = nullptr;
    float* xn = nullptr;
    float* dyn = nullptr;
    float* q = nullptr;
    float* qn = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kblk = nullptr;
    float* o = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* mlp = nullptr;
    float* fn = nullptr;
    float* fn_head = nullptr;
    uint8_t* xq_head = nullptr;
    uint8_t* xil_head = nullptr;
    float* logits_head = nullptr;
    float* lse_parts = nullptr;
    float* hsel_head = nullptr;
    uint32_t* topscratch = nullptr;
    float* topval = nullptr;
    int32_t* toptok = nullptr;
    int32_t* out_tok = nullptr;
    float* out_prob = nullptr;

    // Pinned host staging for 1-shot async upload & readback
    int32_t* h_int_stage = nullptr;     // pos_ctx[64] + pos_blk[64] + tok_blk[64] + slot_meta[32] = 224 int32
    int32_t* h_out_tok = nullptr;       // [kMaxHead]
    float* h_out_prob = nullptr;        // [kMaxHead]
    int8_t* h_logq = nullptr;           // [kMaxCtx * N]
    float* h_logd = nullptr;            // [kMaxCtx * (N/32)]

    // Captured CUDA graph cache for Part B (5-layer batched block pass + draft head + topk + selector + D2H readback)
    struct BlockGraphEntry {
        int n_slots = 0;
        std::vector<uintptr_t> binding812;
        const void* slots[kMaxSlots] = {};
        uint8_t ndrafts[kMaxSlots] = {};
        cudaGraphExec_t exec = nullptr;
        uint64_t lru = 0;
    };
    static constexpr int kMaxGraphs = 16;
    BlockGraphEntry graphs[kMaxGraphs];
    uint64_t graph_tick = 0;
};

void Dflash2Drafter::free_multi_batch() {
    if (!multi_batch_) return;
    auto* mb = multi_batch_;
    multi_batch_ = nullptr;
    for (int i = 0; i < MultiBatch::kMaxGraphs; ++i) {
        if (mb->graphs[i].exec) destroyD746(mb->graphs[i].exec);
    }
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(mb->taps_all); fr(mb->pos_ctx); fr(mb->pos_blk); fr(mb->tok_blk); fr(mb->slot_meta);
    fr(mb->rt_ctx); fr(mb->rt_blk); fr(mb->xqc); fr(mb->xdc); fr(mb->fcy); fr(mb->kc); fr(mb->vc);
    fr(mb->xqp); fr(mb->xdp); fr(mb->h); fr(mb->xn); fr(mb->dyn); fr(mb->q); fr(mb->qn);
    fr(mb->k); fr(mb->v); fr(mb->kblk); fr(mb->o); fr(mb->gate); fr(mb->up); fr(mb->mlp); fr(mb->fn);
    fr(mb->fn_head); fr(mb->xq_head); fr(mb->xil_head); fr(mb->logits_head); fr(mb->lse_parts); fr(mb->hsel_head);
    fr(mb->topscratch); fr(mb->topval); fr(mb->toptok); fr(mb->out_tok); fr(mb->out_prob);
    if (mb->h_int_stage) cudaFreeHost(mb->h_int_stage);
    if (mb->h_out_tok) cudaFreeHost(mb->h_out_tok);
    if (mb->h_out_prob) cudaFreeHost(mb->h_out_prob);
    if (mb->h_logq) cudaFreeHost(mb->h_logq);
    if (mb->h_logd) cudaFreeHost(mb->h_logd);
    delete mb;
}

bool Dflash2Drafter::ensure_multi_batch(std::string& err) {
    if (multi_batch_) return true;
    const OnDevice on_device(device_);
    auto* mb = new MultiBatch();
    constexpr int MB = MultiBatch::kMaxB;
    constexpr int MC = MultiBatch::kMaxCtx;
    constexpr int MH = MultiBatch::kMaxHead;
    const size_t tap_n = std::max<size_t>(taps_.size(), 1) * (size_t) N_;
    const size_t max_in = (size_t) std::max(I_, std::max(N_, NH_ * HD_));
    const size_t dyn_stride = (size_t) (4 * (N_ / group_));
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess;
    };
    bool ok = dev(&mb->taps_all, (size_t) MC * tap_n) &&
              dev(&mb->pos_ctx, MC) && dev(&mb->pos_blk, MB) && dev(&mb->tok_blk, MB) &&
              dev(&mb->slot_meta, MultiBatch::kMaxSlots * 4) &&
              dev(&mb->rt_ctx, (size_t) MC * 128) && dev(&mb->rt_blk, (size_t) MB * 128) &&
              dev(&mb->xqc, (size_t) MC * tap_n + 4096) && dev(&mb->xdc, (size_t) MC * (tap_n / 32) + 64) &&
              dev(&mb->fcy, (size_t) MC * N_) && dev(&mb->kc, (size_t) MC * NKV_ * HD_) &&
              dev(&mb->vc, (size_t) MC * NKV_ * HD_) &&
              dev(&mb->xqp, (size_t) MB * max_in + 4096) && dev(&mb->xdp, (size_t) MB * (max_in / 32) + 64) &&
              dev(&mb->h, (size_t) MB * N_) && dev(&mb->xn, (size_t) MB * N_) &&
              dev(&mb->dyn, (size_t) MB * dyn_stride) &&
              dev(&mb->q, (size_t) MB * NH_ * HD_) && dev(&mb->qn, (size_t) MB * NH_ * HD_) &&
              dev(&mb->k, (size_t) MB * NKV_ * HD_) && dev(&mb->v, (size_t) MB * NKV_ * HD_) &&
              dev(&mb->kblk, (size_t) MB * NKV_ * HD_) && dev(&mb->o, (size_t) MB * N_) &&
              dev(&mb->gate, (size_t) MB * I_) && dev(&mb->up, (size_t) MB * I_) &&
              dev(&mb->mlp, (size_t) MB * N_) && dev(&mb->fn, (size_t) MB * N_) &&
              dev(&mb->fn_head, (size_t) MH * N_) &&
              dev(&mb->xq_head, kernels::native_q8_1_bytes(N_, MH)) &&
              dev(&mb->xil_head, kernels::native_q8_1_il_bytes(N_, 8) + 4096) &&
              dev(&mb->logits_head, (size_t) MH * (size_t) ((vxdf_ && vxdf_shortlist_n_ > 0) ? (int64_t) vxdf_shortlist_n_ : n_dvocab_)) &&
              dev(&mb->lse_parts, (size_t) MH * 2 * kernels::kVxdfLseBlocks) &&
              dev(&mb->hsel_head, (size_t) MH * (size_t) rank_) &&
              dev(&mb->topscratch, (size_t) MH * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2) &&
              dev(&mb->topval, (size_t) MH * kernels::kDf2TopK) &&
              dev(&mb->toptok, (size_t) MH * kernels::kDf2TopK) &&
              dev(&mb->out_tok, MH) && dev(&mb->out_prob, MH) &&
              cudaHostAlloc((void**) &mb->h_int_stage, 1024 * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &mb->h_out_tok, MH * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &mb->h_out_prob, MH * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &mb->h_logq, (size_t) MC * (size_t) N_, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &mb->h_logd, (size_t) MC * (size_t) (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        multi_batch_ = mb;
        free_multi_batch();
        err = "vortex-d: multi-slot batch scratch does not fit in VRAM";
        return false;
    }
    multi_batch_ = mb;
    return true;
}

// HARO_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof {
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> name;
    std::vector<std::pair<std::string, double>> total;
    int64_t rounds = 0;
};

void Dflash2Drafter::prof_free() {
    delete prof_;
    prof_ = nullptr;
}

// HARO_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("HARO_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, cs_);
    prof_->ev.push_back(e);
    prof_->name.push_back(name);
}

void Dflash2Drafter::prof_collect() {
    if (!prof_ || prof_->ev.size() < 2) return;
    cudaStreamSynchronize(cs_);
    for (size_t i = 1; i < prof_->ev.size(); ++i) {
        float ms = 0;
        cudaEventElapsedTime(&ms, prof_->ev[i - 1], prof_->ev[i]);
        auto it = std::find_if(prof_->total.begin(), prof_->total.end(), [&](const auto& t) { return t.first == prof_->name[i]; });
        if (it == prof_->total.end()) prof_->total.emplace_back(prof_->name[i], ms); else it->second += ms;
    }
    for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);
    prof_->ev.clear();
    prof_->name.clear();
    ++prof_->rounds;
}

void Dflash2Drafter::prof_report() const {
    if (!prof_ || prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "haro vortex-d profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("vortex-d: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "vortex-d: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3) { err = "vortex-d: " + path + " is truncated"; return false; }

    // Native VXDF v5 (Vortex-D v0.5 / Eolo-v0.5) binary loader (256B header, 128B entries, 82 mixed tensors, 0B shared lm_head)
    if (std::memcmp(hdr, "VXDF", 4) == 0) {
        haro::vxdf::VxdfV5File vf;
        int64_t nf = 0;
        if (!haro::vxdf::parse_vxdf_v5_file(path, vf, err, /*scan_finite=*/true, &nf)) return false;
        const auto& vc = vf.cfg;
        vxdf_ = true;
        vxdf_cal_temp_ = vc.cal_temp;
        vxdf_gamma_branch_ = vc.gamma_branch;
        vxdf_ent_blend_ = vc.ent_blend;
        vxdf_file_bytes_ = vc.total_bytes;
        vxdf_nonfinite_ = nf;
        vxdf_block_sz_ = vc.block_size;

        N_ = vc.hidden_size;
        L_ = vc.num_layers;
        NH_ = vc.num_heads;
        NKV_ = vc.num_kv_heads;
        HD_ = vc.head_dim;
        I_ = vc.ffn_size;
        window_ = vc.sliding_window;
        theta_ = (float) vc.rope_theta;
        eps_ = (float) vc.rms_norm_eps;
        group_ = vc.conv_group_size;
        rank_ = 256;
        mask_token_ = vc.mask_token_id;
        vocab_ = vc.full_vocab_size;
        causal_ = false;
        taps_ = vc.taps_5;

        if (vf.tensors.empty() || HD_ != 128 || (N_ % 512) != 0 || (NH_ % 4) != 0 || NKV_ <= 0 ||
            (NH_ % (NKV_ * 4)) != 0 || NH_ > 32 || L_ > 8 || window_ + 16 > kRing) {
            err = "vxdf v5: unsupported shape (N=" + std::to_string(N_) + ", NH=" + std::to_string(NH_) +
                  ", NKV=" + std::to_string(NKV_) + ", HD=" + std::to_string(HD_) + ")";
            return false;
        }

        // Compute contiguous VRAM blob size (Q6_0 expands losslessly 26B -> 34B Q8_0 for df2_gemm).
        // Laptop r106: when --haro-df2-fp8-24 1 is active, skip allocating converted linear projections in blob_.
        const bool use_fp8_24 = haro::kernels::r106::df2_fp8_24_enabled();
        auto is_df2_fp8_24_target = [](const std::string& name, int64_t rows, int64_t cols, haro::vxdf::DType dt) -> bool {
            if (dt == haro::vxdf::DType::FP32) return false;
            if ((cols % 64) != 0 || (rows % 8) != 0) return false;
            return name.find("self_attn.q_proj.weight") != std::string::npos ||
                   name.find("self_attn.k_proj.weight") != std::string::npos ||
                   name.find("self_attn.v_proj.weight") != std::string::npos ||
                   name.find("self_attn.o_proj.weight") != std::string::npos ||
                   name.find("mlp.gate_proj.weight") != std::string::npos ||
                   name.find("mlp.up_proj.weight") != std::string::npos ||
                   name.find("mlp.down_proj.weight") != std::string::npos;
        };
        uint64_t total = 0;
        uint64_t max_src_bytes = 0;
        uint64_t max_gpu_bytes = 0;
        struct VxdfUploadPlan {
            uint64_t file_off;
            uint64_t src_bytes;
            haro::vxdf::DType src_dt;
            int64_t n_blocks;
            bool convert_fp8_24;
        };
        std::vector<VxdfUploadPlan> plans;
        plans.reserve(vf.tensors.size());
        tensors_.clear();
        tensors_.reserve(vf.tensors.size());
        fp8_24_mats_.clear();
        df2_fp8_24_active_ = false;

        for (const auto& te : vf.tensors) {
            Tensor t;
            t.name = te.name;
            t.rows = (te.ndim >= 1) ? (int64_t) te.shape[0] : 1;
            t.cols = 1;
            for (uint32_t d = 1; d < te.ndim; ++d) t.cols *= (int64_t) te.shape[d];
            int64_t nblk = 0;
            if (te.dtype == haro::vxdf::DType::Q8_0) {
                t.dtype = "q8_0";
                t.bytes = te.nbytes;
                nblk = (int64_t) (te.nbytes / 34u);
            } else if (te.dtype == haro::vxdf::DType::Q6_0) {
                t.dtype = "q8_0";  // lossless bit-exact Q6_0 -> Q8_0 (identical fp16 scale, q in [-32, 31])
                nblk = (int64_t) (te.nbytes / 26u);
                t.bytes = (uint64_t) nblk * 34ull;
            } else if (te.dtype == haro::vxdf::DType::Q4_0) {
                t.dtype = "q4_0";
                t.bytes = te.nbytes;
                nblk = (int64_t) (te.nbytes / 18u);
                q4_ = true;
            } else {
                t.dtype = "f32";
                t.bytes = te.nbytes;
            }
            const bool cvt = use_fp8_24 && (te.ndim == 2) && is_df2_fp8_24_target(te.name, t.rows, t.cols, te.dtype);
            if (!cvt && haro::v095::enabled("HARO_DF2_MLP_PACKED") && t.dtype=="q8_0" &&
            t.name.find(".mlp.")!=std::string::npos && te.ndim==2 &&
            t.rows%8==0 && t.cols%512==0 && nblk*32==t.rows*t.cols) {
            max_gpu_bytes=std::max<uint64_t>(max_gpu_bytes,t.bytes);
            t.dtype="q4_0";
            t.bytes=uint64_t(nblk)*18u;
                haro::v095::trace("draft_mlp_q4_pack",t.rows,int64_t(t.bytes));
            q4_=true;
        }
        if (cvt) {
                t.off = UINT64_MAX;
                t.dtype = "fp8_24";
            } else {
                total = (total + 63ull) & ~63ull;
                t.off = total;
                total += t.bytes;
            }
            max_src_bytes = std::max(max_src_bytes, te.nbytes);
            max_gpu_bytes = std::max(max_gpu_bytes, t.bytes);
            tensors_.push_back(t);
            plans.push_back(VxdfUploadPlan{te.offset, te.nbytes, te.dtype, nblk, cvt});
        }
        total = (total + 63ull) & ~63ull;

        if (cudaMalloc((void**) &blob_, total) != cudaSuccess) {
            err = "vxdf v5: weights do not fit in VRAM (" + std::to_string(total >> 20) + " MiB)";
            return false;
        }
        vram_ += total;

        std::vector<uint8_t> stage(max_src_bytes);
        std::vector<uint8_t> q8_conv(max_gpu_bytes);
        uint8_t* tmp = nullptr;
        if (cudaMalloc((void**) &tmp, max_gpu_bytes) != cudaSuccess) { err = "vxdf v5: upload scratch"; return false; }
        struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};

        uint64_t fp8_orig_sum = 0, fp8_pack_sum = 0;
        int fp8_cnt = 0;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const Tensor& t = tensors_[i];
            const VxdfUploadPlan& pl = plans[i];
#if defined(_WIN32)
            _fseeki64(f, (long long) pl.file_off, SEEK_SET);
#else
            fseeko(f, (off_t) pl.file_off, SEEK_SET);
#endif
            if (std::fread(stage.data(), 1, (size_t) pl.src_bytes, f) != (size_t) pl.src_bytes) {
                err = "vxdf v5: short read for tensor " + t.name;
                return false;
            }
            if (pl.convert_fp8_24) {
                const void* h_ptr = stage.data();
                int gtype = 8;
                if (pl.src_dt == haro::vxdf::DType::Q6_0) {
                    haro::vxdf::convert_q6_0_to_q8_0_exact(stage.data(), q8_conv.data(), pl.n_blocks);
                    h_ptr = q8_conv.data();
                    gtype = 8;
                } else if (pl.src_dt == haro::vxdf::DType::Q4_0) {
                    gtype = 2;
                } else {
                    gtype = 8;
                }
                haro::kernels::r106::Fp8_24Weight pw{};
                if (!haro::kernels::r106::pack_and_upload_fp8_24_ggml_host(
                        h_ptr, gtype, (int) t.rows, (int) t.cols, t.bytes, pw, err)) {
                    return false;
                }
                fp8_orig_sum += pw.orig_bytes;
                fp8_pack_sum += pw.packed_bytes;
                vram_ += pw.packed_bytes;
                fp8_24_mats_[t.name] = pw;
                ++fp8_cnt;
            } else if (t.dtype=="q4_0" && pl.src_dt!=haro::vxdf::DType::Q4_0) {
            if (pl.src_dt==haro::vxdf::DType::Q6_0)
                haro::vxdf::convert_q6_0_to_q8_0_exact(stage.data(),q8_conv.data(),pl.n_blocks);
            const uint8_t* src=pl.src_dt==haro::vxdf::DType::Q6_0 ? q8_conv.data() : stage.data();
            for (int64_t b=0;b<pl.n_blocks;++b) {
                if (!haro::v095::mlp_block(src+b*34,q8_conv.data()+b*18)) {
                    err="nonfinite draft MLP tile"; return false;
                }
            }
            if (cudaMemcpy(tmp,q8_conv.data(),size_t(t.bytes),cudaMemcpyHostToDevice)!=cudaSuccess) {
                err="draft MLP tile upload failed"; return false;
            }
            kernels::df2_q4_tile(tmp,blob_+t.off,blob_+t.off+uint64_t(t.rows)*t.cols/2,int(t.cols),pl.n_blocks,nullptr);
            if (cudaDeviceSynchronize()!=cudaSuccess) { err="draft MLP tile sync failed"; return false; }
        } else if (pl.src_dt == haro::vxdf::DType::Q8_0) {
                if (cudaMemcpy(tmp, stage.data(), (size_t) pl.src_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "vxdf v5: H2D failed (Q8_0)"; return false;
                }
                kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols,
                                     (int) t.cols, pl.n_blocks, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "vxdf v5: q8_tile failed"; return false; }
            } else if (pl.src_dt == haro::vxdf::DType::Q6_0) {
                haro::vxdf::convert_q6_0_to_q8_0_exact(stage.data(), q8_conv.data(), pl.n_blocks);
                if (cudaMemcpy(tmp, q8_conv.data(), (size_t) t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "vxdf v5: H2D failed (Q6_0->Q8_0)"; return false;
                }
                kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols,
                                     (int) t.cols, pl.n_blocks, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "vxdf v5: q6->q8_tile failed"; return false; }
            } else if (pl.src_dt == haro::vxdf::DType::Q4_0) {
                if (cudaMemcpy(tmp, stage.data(), (size_t) pl.src_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "vxdf v5: H2D failed (Q4_0)"; return false;
                }
                kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2,
                                     (int) t.cols, pl.n_blocks, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "vxdf v5: q4_tile failed"; return false; }
            } else {
                if (cudaMemcpy(blob_ + t.off, stage.data(), (size_t) pl.src_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "vxdf v5: H2D failed (FP32)"; return false;
                }
            }
        }
        if (fp8_cnt > 0) {
            df2_fp8_24_active_ = true;
            haro::kernels::r106::df2_fp8_24_note_conversion(fp8_orig_sum, fp8_pack_sum, L_);
            haro::kernels::r106::df2_fp8_24_set_active(true);
            std::fprintf(stderr,
                         "haro r107: Vortex-D FP8 e4m3+2:4 QMMA.SP ACTIVE (%d tensors, %d layers, orig=%.2f MiB -> packed=%.2f MiB, saved=%.2f MiB)\n",
                         fp8_cnt, L_, (double) fp8_orig_sum / 1048576.0, (double) fp8_pack_sum / 1048576.0,
                         ((double) fp8_orig_sum - (double) fp8_pack_sum) / 1048576.0);
        }
        std::fprintf(stderr,
                     "haro vxdf: loaded VXDF v%u %s (%zu tensors, %.3f MiB file -> %.2f MiB VRAM blob, nonfinite=%lld, "
                     "L=%d H=%d/%d ff=%d taps=%zu cal_temp=%.2f gamma=%.2f ent_blend=%.2f, 0B shared lm_head)\n",
                     vc.version, path.c_str(), tensors_.size(),
                     (double) vc.total_bytes / 1048576.0, (double) total / 1048576.0, (long long) nf,
                     L_, NH_, NKV_, I_, taps_.size(), vxdf_cal_temp_, vxdf_gamma_branch_, vxdf_ent_blend_);
        if (!make_streams(err)) return false;
        return alloc(err);
    }

    if (std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "vortex-d: " + path + " is not a DF2P v1 or VXDF v5 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "vortex-d: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "is_causal") causal_ = (std::atoi(c) != 0);
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    if (tensors_.empty() || HD_ != 128 || rank_ != 256 || (N_ % 512) != 0 || (NH_ % 4) != 0 || NKV_ <= 0 ||
        (NH_ % (NKV_ * 4)) != 0 || NH_ > 32 || L_ > 8 || window_ + 16 > kRing) {
        err = "vortex-d: unsupported pack shape (N=" + std::to_string(N_) + ", NH=" + std::to_string(NH_) +
              ", NKV=" + std::to_string(NKV_) + ", HD=" + std::to_string(HD_) + ")";
        return false;
    }
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) { err = "vortex-d: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "vortex-d: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "vortex-d: the pack is shorter than its index"; return false; }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "vortex-d: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "vortex-d: weight conversion failed"; return false; }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {   // the selector's Q4_0 rows stay in block order (read row by row)
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "vortex-d: weight upload failed"; return false; }
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> the tiled nibble plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "vortex-d: weight upload failed"; return false; }
            kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "vortex-d: weight conversion failed"; return false; }
            q4_ = true;
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "vortex-d: weight upload failed";
            return false;
        }
    }
    if (!make_streams(err)) return false;
    return alloc(err);
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA by default; on HIP only with HARO_DF2_PRIO=1, where the engine's other streams keep the default priority)
    int prio_lo = 0, prio_hi = 0;
#if defined(HARO_USE_HIP)
    static const bool hi_prio = [] { const char* e = std::getenv("HARO_DF2_PRIO"); return e && e[0] == '1'; }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&cs2_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    static const bool hi_prio = [] { const char* e = std::getenv("HARO_DF2_PRIO"); return !(e && e[0] == '0'); }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "vortex-d: stream";
        return false;
    }
    for (auto& e : ev_hs_) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "vortex-d: events";
        return false;
    }
    for (int l = 0; l < 8; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "vortex-d: events"; return false; }
    if (const char* e = std::getenv("HARO_DF2_PROFILE"); e && e[0] == '1') prof_ = new Prof();
    if (const char* e = std::getenv("HARO_DF2_TIMING"); e && e[0] == '1') {
        timing_ = true;
        cudaEventCreate(&ev_a_);
        cudaEventCreate(&ev_b_);
    }
    return true;
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = kRows;
    const size_t dyn_stride = (size_t) (4 * (N_ / group_));
    bool ok = dev(&d_meta_, 64) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) && dev(&xil_, kernels::native_q8_1_il_bytes(N_, kRows) + 4096) && dev(&xqp_, (size_t) 5 * N_ * kRows + 4096) && dev(&xdp_, (size_t) 5 * N_ / 32 * kRows + 64) && dev(&xqc_, (size_t) 5 * N_ * kRows + 4096) && dev(&xdc_, (size_t) 5 * N_ / 32 * kRows + 64) && dev(&rt_ctx_, 2 * B * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, B * NKV_ * HD_) && dev(&vc_, B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&xn_, B * N_) &&
              dev(&xc_, B * N_) && dev(&dyn_, B * dyn_stride) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&ao_, B * NH_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, (size_t) 2 * kernels::kDf2MaxChunks * 8 * 32 * 130) && dev(&fn_, B * N_) && dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * rank_) && dev(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2) &&
              dev(&vxdf_lse_parts_, (size_t) kRows * 2 * kernels::kVxdfLseBlocks);
    if (ok && df2_fp8_24_active_) {
        fp8_act_cap_rows_ = std::max<int>(kRows, 64);
        const size_t act_elems = static_cast<size_t>(fp8_act_cap_rows_) * static_cast<size_t>(std::max(N_, I_));
        ok = dev(&fp8_act_buf_, act_elems) &&
             dev(&fp8_act_scale_, static_cast<size_t>(fp8_act_cap_rows_)) &&
             dev(&fp8_act_buf_ctx_, act_elems) &&
             dev(&fp8_act_scale_ctx_, static_cast<size_t>(fp8_act_cap_rows_));
    }
    ok = ok && dev(&landing_, (size_t) kRows * std::max<size_t>(taps_.size(), 1) * (size_t) N_);
    kv_ring_fp16_ = kv_ring_fp16_env();
    const size_t ring_u32 = kv_ring_fp16_ ? ((size_t) kRing * NKV_ * HD_ / 2) : ((size_t) kRing * NKV_ * HD_);
    for (int l = 0; !tip_source_ && ok && l < L_; ++l) ok = dev(&kring_[l], ring_u32) && dev(&vring_[l], ring_u32);
    if (!ok) { err = "vortex-d: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(64 * 4, (void**) &hd, &dd)) { err = "vortex-d: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(DraftMap::words * sizeof(int32_t), &hd, &dd)) { err = "vortex-d: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + DraftMap::prob;        // ... and their probabilities at +16 ints
    if (!mapped(64 * 4, &hd, &dd)) { err = "vortex-d: mapped t2 meta"; return false; }
    h_t2_meta_ = (int32_t*) hd;
    d_t2_meta_ = (int32_t*) dd;
    if (!mapped(32 * 4, &hd, &dd)) { err = "vortex-d: mapped tree2 meta"; return false; }
    h_tree2_meta_ = (int32_t*) hd;
    d_tree2_meta_ = (int32_t*) dd;
    rt_blk_ = rt_ctx_ + B * 128;
    cudaMemset(rt_ctx_, 0, 2 * B * 128 * 4);
    kernels::df2_rope_inv(theta_, rope_inv_, nullptr);
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "vortex-d: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    cudaMemset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    if(!tip_source_) init_ring_log();
    cudaMemset(xqp_, 0, (size_t) 5 * N_ * kRows + 4096);
    cudaMemset(xdp_, 0, ((size_t) 5 * N_ / 32 * kRows + 64) * 4);
    cudaMemset(xqc_, 0, (size_t) 5 * N_ * kRows + 4096);
    cudaMemset(xdc_, 0, ((size_t) 5 * N_ / 32 * kRows + 64) * 4);
    const size_t ring_bytes = vv_ring_kv_bytes();
    for (int l = 0; !tip_source_ && l < L_; ++l) { cudaMemset(kring_[l], 0, ring_bytes); cudaMemset(vring_[l], 0, ring_bytes); }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::init_vxdf_shortlist(const std::string& vocab_file, int64_t head_rows, std::string& err) {
    if (implicit727_ && (!vxdf_ || head_rows!=248320 || !kernels::native_mmvq_indexed_supported(head_type_))) {
        cli_shortlist_k_=-1;
        return true;
    }
    if (!implicit727_ && cli_shortlist_k_>=0 && (!vxdf_ || !kernels::native_mmvq_indexed_supported(head_type_))) {
        err="--draft-shortlist-k requires a supported indexed VXDF head"; return false;
    }
    if (!vxdf_ || !kernels::native_mmvq_indexed_supported(head_type_) || d_vxdf_shortlist_ != nullptr) return true;
    // HW_INVARIANT: head_rows is the actual target head, not a tier cap.
    if (cli_shortlist_k_>=0 && (head_rows<=0 || cli_shortlist_k_>head_rows)) {
        err="--draft-shortlist-k exceeds bound head"; return false;
    }
    int sl_k = 24576;
    if (const char* e = std::getenv("HARO_VXDF_SHORTLIST_K"); cli_shortlist_k_<0 && e != nullptr && e[0] != '\0') {
        sl_k = std::atoi(e);
    }
    if (cli_shortlist_k_>=0) sl_k=cli_shortlist_k_;
    if (const char* e = std::getenv("HARO_VXDF_FALLBACK_PROB"); e != nullptr && e[0] != '\0') {
        vxdf_fallback_prob_ = std::strtof(e, nullptr);
    }
    if (sl_k <= 0 || head_rows <= sl_k) {
        vxdf_shortlist_n_ = 0;
        return true;
    }

    std::string vf_path = vocab_file;
    if (const char* e = std::getenv("HARO_VXDF_SHORTLIST_FILE"); cli_shortlist_k_<0 && e != nullptr && e[0] != '\0') {
        vf_path = e;
    }
    if (vf_path.empty() && head_rows == 248320) {
        static const char* kDefaultEnVocab = "data/draft_vocab_en.bin";
        if (std::FILE* probe = std::fopen(kDefaultEnVocab, "rb")) {
            std::fclose(probe);
            vf_path = kDefaultEnVocab;
        }
    }

    std::vector<int32_t> sl_ids;
    sl_ids.reserve((size_t) sl_k);
    std::vector<uint8_t> seen((size_t) head_rows, 0);
    if (!vf_path.empty()) {
        if (std::FILE* vf = std::fopen(vf_path.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long sz = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (sz >= 4 && sz % 4 == 0) {
                std::vector<int32_t> raw((size_t) sz / 4);
                if (std::fread(raw.data(), 4, raw.size(), vf) == raw.size()) {
                    for (int32_t id : raw) {
                        if (id >= 0 && (int64_t) id < head_rows && !seen[(size_t) id]) {
                            seen[(size_t) id] = 1;
                            sl_ids.push_back(id);
                            if ((int) sl_ids.size() >= sl_k) break;
                        }
                    }
                }
            }
            std::fclose(vf);
        }
    }
    for (int32_t id = 0; (int) sl_ids.size() < sl_k && (int64_t) id < head_rows; ++id) {
        if (!seen[(size_t) id]) {
            seen[(size_t) id] = 1;
            sl_ids.push_back(id);
        }
    }
    if (sl_ids.empty()) return true;
    // The old hot shortlist is an independent cap. The CLI controls both.
    const int cap = cli_shortlist_k_>=0 ? 0 :
        haro::v095::integer("HARO_DF2_SHORTLIST_K", 16, int(head_rows), 0);
    if (cap && cap < int(sl_ids.size()) && head_type_==14) {
        hot_.cap=cap;
        hot_.base=sl_ids; // retain frequency order before sorting rows for the indexed multiply
        hot_.used.resize(size_t(head_rows));
        hot_.refresh<int32_t>(nullptr,0,true);
        const size_t bytes=cap*sizeof(int32_t);
        if (cudaMalloc((void**)&hot_dev_,bytes)!=cudaSuccess ||
            cudaMemcpy(hot_dev_,hot_.rows.data(),bytes,cudaMemcpyHostToDevice)!=cudaSuccess) {
            err="draft shortlist allocation/upload failed"; return false;
        }
        vram_+=bytes;
    }
    std::sort(sl_ids.begin(), sl_ids.end());
    const size_t bytes = sl_ids.size() * sizeof(int32_t);
    if (cudaMalloc((void**) &d_vxdf_shortlist_, bytes) != cudaSuccess) {
        err = "vortex-d: vxdf shortlist index buffer";
        return false;
    }
    if (cudaMemcpy(d_vxdf_shortlist_,sl_ids.data(),bytes,cudaMemcpyHostToDevice)!=cudaSuccess) {
        cudaFree(d_vxdf_shortlist_); d_vxdf_shortlist_=nullptr;
        err="DFlash2 shortlist upload failed"; return false;
    }
    vram_ += bytes;
    vxdf_shortlist_n_ = (int) sl_ids.size();
    std::fprintf(stderr,
                 "haro vxdf: two-stage shortlist active (K=%d / %lld, base=%d, sorted=1, fallback_prob=%.2f, +%.2f MiB idx, 0 B extra lm_head, src=%s)\n",
                 vxdf_shortlist_n(), (long long) head_rows, vxdf_shortlist_n_, vxdf_fallback_prob_,
                 (double) bytes / 1048576.0, vf_path.empty() ? "bpe_prefix" : vf_path.c_str());
    return true;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
            dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
        } else {
            if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "vortex-d: draft vocabulary"; return false; }
            vram_ += vocab.size() * 4;
            cudaMemcpy(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        }
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "vortex-d: the head has too many rows for the top-k"; return false; }
    if (!logits_ && cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "vortex-d: the draft logits do not fit"; return false; }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    if (vxdf_ && d_vxdf_shortlist_ == nullptr && !init_vxdf_shortlist("", n_dvocab_, err)) return false;
    if (cli_shortlist_k_>=0 && (!implicit727_ || vxdf_)) {
        const int effective=vxdf_shortlist_n();
        const int want=cli_shortlist_k_==n_dvocab_ ? 0 : cli_shortlist_k_;
        if (!vxdf_ || n_dvocab_!=248320 || effective!=want) {
            err="RI698 DFlash2 shortlist unavailable on this head"; return false;
        }
        std::fprintf(stderr,"RI698_SHORTLIST requested=%d effective=%d vocab=%lld rows=%lld\n",
            cli_shortlist_k_,effective,(long long)n_dvocab_,(long long)(effective?effective:n_dvocab_));
    }
    bound_ = true;
    return true;
}

#ifndef HARO_DF2_NO_BIND   // the split engine (src/split) binds through bind_raw only: bind() copies head rows between cards with the peer API
bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "vortex-d: the drafter needs the native head (--native)"; return false; }
    if (head->fp8_active()) { err = "vortex-d: shared target head is FP8 e4m3 (incompatible with GGML block drafter)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "vortex-d: token_embd.weight is missing"; return false; }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    // HARO_DF2_HEAD=native: the drafter runs its head on the target's own resident head (every vocabulary row, no 213 MiB pruned copy, no vocabulary file read)
    // (a head on another card, a layer split's last stage, is not read in place: the pruned copy is gathered there and copied over, as before)
    const bool head_native = (vxdf_ || Dflash2Drafter::head_native()) && (head_device < 0 || head_device == device_);
    if (!vocab_file.empty() && !head_native) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    if (!vocab.empty() && shared_.rows != nullptr && !std::getenv("HARO_DF2_SHARE_HEAD_OFF") && shared_.type == head->type() &&
        shared_.n == (int64_t) vocab.size() && shared_.vocab_host != nullptr && *shared_.vocab_host == vocab && shared_.vocab_dev != nullptr) {
        // DF-05: the MTP drafter gathered these very rows (same vocabulary ids in the same order, the main head's own layout and type): use them
        dhead_ = const_cast<uint8_t*>(shared_.rows);
        dhead_shared_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head_device >= 0 && head_device != device_) {
        // the head is on another card: gather the subset's rows there, copy them over once
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        uint8_t* tmp = nullptr;
        int32_t* dv = nullptr;
        {
            const OnDevice on_head(head_device);
            if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
                if (dv) cudaFree(dv);
                err = "vortex-d: the draft vocabulary's head rows do not fit on the head's card";
                return false;
            }
            cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
            kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
            cudaDeviceSynchronize();
            cudaFree(dv);
        }
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            { const OnDevice on_head(head_device); cudaFree(tmp); }
            err = "vortex-d: the draft vocabulary's head rows do not fit";
            return false;
        }
        const cudaError_t pe = cudaMemcpyPeer(dhead_, device_, tmp, head_device, bytes);
        { const OnDevice on_head(head_device); cudaFree(tmp); }
        if (pe != cudaSuccess) { err = std::string("vortex-d: the head rows' copy to the drafter's card: ") + cudaGetErrorString(pe); return false; }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head->is_split()) {
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            err = "vortex-d: the draft vocabulary's head rows do not fit";
            return false;
        }
        if (!head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, dhead_, err)) {
            cudaFree(dhead_);
            dhead_ = nullptr;
            return false;
        }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty()) {
        int32_t* dv = nullptr;
        if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &dhead_, (size_t) ((int64_t) vocab.size() * row_bytes)) != cudaSuccess) {
            if (dv) cudaFree(dv);
            err = "vortex-d: the draft vocabulary's head rows do not fit";
            return false;
        }
        cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
        cudaDeviceSynchronize();
        cudaFree(dv);
        vram_ += (uint64_t) ((int64_t) vocab.size() * row_bytes);
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    }
    if (vxdf_) {
        head_type_ = head->type();
        if (!init_vxdf_shortlist(vocab_file, head_rows, err)) return false;
    }
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
    if (vxdf_) {
        std::fprintf(stderr,
                     "haro vxdf: Vortex-D %lld-token shared target lm_head (+0.0 MiB), drafter %.1f MiB of VRAM (mixed Q8_0/Q6_0/Q4_0 weights, fp16_tc=%d, xqp_f16=1, 0 selector codebooks)\n",
                     (long long) n_dvocab_, (double) vram_ / 1048576.0, use_vxdf_fp16_tc() ? 1 : 0);
        return true;
    }
    std::fprintf(stderr, "haro vortex-d: %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * row_bytes) / 1048576.0, dhead_shared_ ? ", the MTP drafter's copy, no second one" : "", (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    // the pack's selector codebooks as Q4_0 rows (tools/dflash2_pack.py --q4_0-selector; haro_control/drafting.py reads this text from the program to know it can use that pack)
    if (find("candidate_selector.predecessor_codebook").dtype == "q4_0")
        std::fprintf(stderr, "haro vortex-d: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n");
    return true;
}

#endif  // HARO_DF2_NO_BIND
void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    bool any_q4 = false, any_q8 = false;
    const haro::kernels::r106::Fp8_24Weight* fp8_hits[3] = {};
    float* fp8_outs[3] = {};
    int n_fp8 = 0;
    for (const char* name : names) {
        float* out_p = *o++;
        if (df2_fp8_24_active_) {
            auto it = fp8_24_mats_.find(name);
            if (it != fp8_24_mats_.end()) {
                fp8_hits[n_fp8] = &it->second;
                fp8_outs[n_fp8] = out_p;
                ++n_fp8;
                continue;
            }
        }
        const Tensor& t = find(name);
        if (t.off == UINT64_MAX) {
            throw std::runtime_error("vortex-d: unmapped fp8_24 tensor " + t.name);
        }
        const bool is_q4 = (t.dtype == "q4_0");
        if (is_q4 && haro::v095::tracing() && t.name.find(".mlp.") != std::string::npos)
            haro::v095::trace("draft_mlp_q4", ncols, t.rows);
        mats[n] = kernels::Df2Mat{blob_ + t.off, out_p, (int) t.rows, is_q4};
        if (n == 0) n_in = (int) t.cols;
        any_q4 = any_q4 || is_q4;
        any_q8 = any_q8 || !is_q4;
        ++n;
    }
    if (n_fp8 > 0) {
        uint8_t* act_buf = (cs == cs2_ && fp8_act_buf_ctx_) ? fp8_act_buf_ctx_ : fp8_act_buf_;
        float* act_scale = (cs == cs2_ && fp8_act_scale_ctx_) ? fp8_act_scale_ctx_ : fp8_act_scale_;
        const int cap = fp8_act_cap_rows_ > 0 ? fp8_act_cap_rows_ : kRows;
        if (!act_buf || !act_scale || cap <= 0) {
            throw std::runtime_error("vortex-d: fp8_24 activation scratch not allocated");
        }
        const int K = fp8_hits[0]->K;
        const size_t n_sc = static_cast<size_t>(K >> 5);
        for (int c0 = 0; c0 < ncols; c0 += cap) {
            const int nc = std::min(ncols - c0, cap);
            kernels::r106::quant_fp8_e4m3_rows_q8_0(
                xq + static_cast<size_t>(c0) * static_cast<size_t>(K),
                xd + static_cast<size_t>(c0) * n_sc,
                act_buf, act_scale, nc, K, cs);
            for (int i = 0; i < n_fp8; ++i) {
                kernels::r106::launch_fp8_24_gemm_f32out(
                    act_buf, act_scale, *fp8_hits[i],
                    fp8_outs[i] + static_cast<size_t>(c0) * static_cast<size_t>(fp8_hits[i]->N),
                    nc, cs);
                kernels::r106::df2_fp8_24_inc_calls(1);
            }
        }
    }
    if (n == 0) return;
    if (any_q4 && any_q8) {
        // Mixed-precision VXDF v5 layer (e.g. L2/L3 Q4_0 q_proj + Q8_0 k/v_proj): split by format so df2_gemm never mixes q4/q8!
        kernels::Df2Mat m4[3], m8[3];
        int n4 = 0, n8 = 0;
        for (int i = 0; i < n; ++i) {
            if (mats[i].q4) m4[n4++] = mats[i];
            else m8[n8++] = mats[i];
        }
        if (n4 > 0) kernels::df2_gemm(m4, n4, xq, xd, n_in, ncols, cs);
        if (n8 > 0) kernels::df2_gemm(m8, n8, xq, xd, n_in, ncols, cs);
        return;
    }
    kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs);
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err) {
    using namespace kernels;
    try {
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xq, xd);
            stamp("gemm:kp");
            df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 34, kv_ring_fp16_);
            stamp("df2_kv_ring");
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::use_vxdf_fp16_tc() const {
    if (!vxdf_ || !kernels::df2_gemm_fp16tc_supported()) return false;
    const char* e = std::getenv("HARO_VXDF_FP16_TC");
    return !(e != nullptr && e[0] == '0');
}

void Dflash2Drafter::gemm_f32(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const float* x) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    bool any_q4 = false, any_q8 = false;
    const haro::kernels::r106::Fp8_24Weight* fp8_hits[3] = {};
    float* fp8_outs[3] = {};
    int n_fp8 = 0;
    for (const char* name : names) {
        float* out_p = *o++;
        if (df2_fp8_24_active_) {
            auto it = fp8_24_mats_.find(name);
            if (it != fp8_24_mats_.end()) {
                fp8_hits[n_fp8] = &it->second;
                fp8_outs[n_fp8] = out_p;
                ++n_fp8;
                continue;
            }
        }
        const Tensor& t = find(name);
        if (t.off == UINT64_MAX) {
            throw std::runtime_error("vortex-d: unmapped fp8_24 tensor " + t.name);
        }
        const bool is_q4 = (t.dtype == "q4_0");
        if (is_q4 && haro::v095::tracing() && t.name.find(".mlp.") != std::string::npos)
            haro::v095::trace("draft_mlp_q4", ncols, t.rows);
        mats[n] = kernels::Df2Mat{blob_ + t.off, out_p, (int) t.rows, is_q4};
        if (n == 0) n_in = (int) t.cols;
        any_q4 = any_q4 || is_q4;
        any_q8 = any_q8 || !is_q4;
        ++n;
    }
    if (n_fp8 > 0) {
        uint8_t* act_buf = (cs == cs2_ && fp8_act_buf_ctx_) ? fp8_act_buf_ctx_ : fp8_act_buf_;
        float* act_scale = (cs == cs2_ && fp8_act_scale_ctx_) ? fp8_act_scale_ctx_ : fp8_act_scale_;
        const int cap = fp8_act_cap_rows_ > 0 ? fp8_act_cap_rows_ : kRows;
        if (!act_buf || !act_scale || cap <= 0) {
            throw std::runtime_error("vortex-d: fp8_24 activation scratch not allocated");
        }
        const int K = fp8_hits[0]->K;
        for (int c0 = 0; c0 < ncols; c0 += cap) {
            const int nc = std::min(ncols - c0, cap);
            kernels::r106::quant_fp8_e4m3_rows_f32(
                x + static_cast<size_t>(c0) * static_cast<size_t>(K),
                act_buf, act_scale, nc, K, cs);
            for (int i = 0; i < n_fp8; ++i) {
                kernels::r106::launch_fp8_24_gemm_f32out(
                    act_buf, act_scale, *fp8_hits[i],
                    fp8_outs[i] + static_cast<size_t>(c0) * static_cast<size_t>(fp8_hits[i]->N),
                    nc, cs);
                kernels::r106::df2_fp8_24_inc_calls(1);
            }
        }
    }
    if (n == 0) return;
    if (any_q4 && any_q8) {
        kernels::Df2Mat m4[3], m8[3];
        int n4 = 0, n8 = 0;
        for (int i = 0; i < n; ++i) {
            if (mats[i].q4) m4[n4++] = mats[i];
            else m8[n8++] = mats[i];
        }
        if (n4 > 0) kernels::df2_gemm_f32(m4, n4, x, n_in, ncols, cs);
        if (n8 > 0) kernels::df2_gemm_f32(m8, n8, x, n_in, ncols, cs);
        return;
    }
    kernels::df2_gemm_f32(mats, n, x, n_in, ncols, cs);
}

bool Dflash2Drafter::record_kv_f32(int n, cudaStream_t cs, const float* x, const int32_t* pos, std::string& err) {
    using namespace kernels;
    try {
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm_f32({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, x);
            stamp("gemm_f32:kp");
            df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 34, kv_ring_fp16_);
            stamp("df2_kv_ring");
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

void Dflash2Drafter::gemm_f16(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const void* x) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    bool any_q4 = false, any_q8 = false;
    const haro::kernels::r106::Fp8_24Weight* fp8_hits[3] = {};
    float* fp8_outs[3] = {};
    int n_fp8 = 0;
    for (const char* name : names) {
        float* out_p = *o++;
        if (df2_fp8_24_active_) {
            auto it = fp8_24_mats_.find(name);
            if (it != fp8_24_mats_.end()) {
                fp8_hits[n_fp8] = &it->second;
                fp8_outs[n_fp8] = out_p;
                ++n_fp8;
                continue;
            }
        }
        const Tensor& t = find(name);
        if (t.off == UINT64_MAX) {
            throw std::runtime_error("vortex-d: unmapped fp8_24 tensor " + t.name);
        }
        const bool is_q4 = (t.dtype == "q4_0");
        if (is_q4 && haro::v095::tracing() && t.name.find(".mlp.") != std::string::npos)
            haro::v095::trace("draft_mlp_q4", ncols, t.rows);
        mats[n] = kernels::Df2Mat{blob_ + t.off, out_p, (int) t.rows, is_q4};
        if (n == 0) n_in = (int) t.cols;
        any_q4 = any_q4 || is_q4;
        any_q8 = any_q8 || !is_q4;
        ++n;
    }
    if (n_fp8 > 0) {
        uint8_t* act_buf = (cs == cs2_ && fp8_act_buf_ctx_) ? fp8_act_buf_ctx_ : fp8_act_buf_;
        float* act_scale = (cs == cs2_ && fp8_act_scale_ctx_) ? fp8_act_scale_ctx_ : fp8_act_scale_;
        const int cap = fp8_act_cap_rows_ > 0 ? fp8_act_cap_rows_ : kRows;
        if (!act_buf || !act_scale || cap <= 0) {
            throw std::runtime_error("vortex-d: fp8_24 activation scratch not allocated");
        }
        const int K = fp8_hits[0]->K;
        const uint8_t* x_u8 = static_cast<const uint8_t*>(x);
        for (int c0 = 0; c0 < ncols; c0 += cap) {
            const int nc = std::min(ncols - c0, cap);
            kernels::r106::quant_fp8_e4m3_rows_f16(
                x_u8 + static_cast<size_t>(c0) * static_cast<size_t>(K) * 2u,
                act_buf, act_scale, nc, K, cs);
            for (int i = 0; i < n_fp8; ++i) {
                kernels::r106::launch_fp8_24_gemm_f32out(
                    act_buf, act_scale, *fp8_hits[i],
                    fp8_outs[i] + static_cast<size_t>(c0) * static_cast<size_t>(fp8_hits[i]->N),
                    nc, cs);
                kernels::r106::df2_fp8_24_inc_calls(1);
            }
        }
    }
    if (n == 0) return;
    if (any_q4 && any_q8) {
        kernels::Df2Mat m4[3], m8[3];
        int n4 = 0, n8 = 0;
        for (int i = 0; i < n; ++i) {
            if (mats[i].q4) m4[n4++] = mats[i];
            else m8[n8++] = mats[i];
        }
        if (n4 > 0) kernels::df2_gemm_f16(m4, n4, x, n_in, ncols, cs);
        if (n8 > 0) kernels::df2_gemm_f16(m8, n8, x, n_in, ncols, cs);
        return;
    }
    kernels::df2_gemm_f16(mats, n, x, n_in, ncols, cs);
}

bool Dflash2Drafter::record_kv_f16(int n, cudaStream_t cs, const void* x, const int32_t* pos, std::string& err) {
    using namespace kernels;
    try {
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm_f16({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, x);
            stamp("gemm_f16:kp");
            df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 34, kv_ring_fp16_);
            stamp("df2_kv_ring");
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    try {
        const int tap_n = (int) taps_.size() * N_;
        if (rope) df2_rope_table_inv(d_meta_ + 0, n, rope_inv_, rt_ctx_, cs);
        stamp("df2_rope_table");
        if (use_vxdf_fp16_tc()) {
            // Pre-stage __half into unused xqc_ (+0 B VRAM) for n<=8 (fits 5*N*16+4096 B), halving fc/kp activation L2 reads!
            if (n <= 8) {
                df2_f32_to_f16(taps, xqc_, n * tap_n, cs);
                stamp("df2_f32_to_f16:taps");
                gemm_f16({"fc.weight"}, {fcy_}, n, cs, xqc_);
                stamp("gemm_f16:fc");
            } else {
                gemm_f32({"fc.weight"}, {fcy_}, n, cs, taps);
                stamp("gemm_f32:fc");
            }
            if (log_on_) {
                df2_rms_quant(fcy_, f32("hidden_norm.weight"), hctx_, n, N_, eps_, xqc_, xdc_, cs);
                stamp("df2_rms_quant");
                cudaMemcpyAsync(h_logq_, xqc_, (size_t) n * N_, cudaMemcpyDeviceToHost, cs);
                cudaMemcpyAsync(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4, cudaMemcpyDeviceToHost, cs);
                // fcy_ is dead after rms_quant and private to context stream -> safely stage __half into fcy_ (+0 B)!
                df2_f32_to_f16(hctx_, fcy_, n * N_, cs);
                stamp("df2_f32_to_f16:hctx");
                if (!record_kv_f16(n, cs, fcy_, d_meta_ + 0, err)) return false;
            } else {
                df2_rms_f16(fcy_, f32("hidden_norm.weight"), nullptr, xqc_, n, N_, eps_, cs);
                stamp("df2_rms_f16");
                if (!record_kv_f16(n, cs, xqc_, d_meta_ + 0, err)) return false;
            }
            return true;
        }
        df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        stamp("df2_quant_rows");
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_);
        stamp("gemm:fc");
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs);
        stamp("df2_rms_quant");
        if (log_on_) {   // the ring log: these codes and scales are all the K/V of the five layers are made from (see begin_request)
            cudaMemcpyAsync(h_logq_, xqc_, (size_t) n * N_, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4, cudaMemcpyDeviceToHost, cs);
        }
        if (!record_kv(n, cs, xqc_, xdc_, d_meta_ + 0, err)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope, int side_rows) {
    using namespace kernels;
    try {
        const int rows_out = side_rows ? side_rows : ndraft_;
        const auto& sealed=tip_source_ ? *tip_source_ : *this;
        const int B = rows_out<=7 ? 8 : kRows;
        const auto* block_meta = side_rows ? side_meta_ : d_meta_;
        auto* result_ids = side_rows ? side_map_+64 : out_tok_;
        auto* result_p = side_rows ? reinterpret_cast<float*>(result_ids+DraftMap::prob) : out_prob_;
        const bool use_fork = !side_rows && fork_;
        const int dyn_stride = 4 * (N_ / group_);
        const int dyn_half = 2 * (N_ / group_);
        const bool fp16_tc = use_vxdf_fp16_tc();
        if (rope) df2_rope_table_inv(block_meta + 16, B, rope_inv_, rt_blk_, cs);
        stamp("df2_rope_table");
        embed_(block_meta + 40, B, h_, cs);
        if (vxdf_) df2_add_slot_embed(h_, f32("slot_embed"), B, vxdf_block_sz_, N_, cs);
        stamp("embed_");
        if (fp16_tc) {
            // Pre-stage __half activations directly into unused xqp_ (+0 B VRAM) -> zero smem staging, zero K-loop barriers!
            df2_rms_f16(h_, f32("layers.0.input_layernorm.weight"), xn_, xqp_, B, N_, eps_, cs);
            stamp("df2_rms_f16");
            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const float* base_a = f32(p + "attention_conv.base_kernel");
                const float* base_m = f32(p + "mlp_conv.base_kernel");
                const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
                const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
                const std::string op = p + "self_attn.o_proj.weight";
                if (!skip_part("tiny")) gemm_f16({akp.c_str()}, {dyn_}, B, cs, xqp_);
                stamp("gemm_f16:akp");
                if (!skip_part("small")) df2_conv_f16(xn_, dyn_, dyn_stride, base_a, xqp_, B, N_, group_, cs);
                stamp("df2_conv_f16");
                if (!skip_part("qkvo")) gemm_f16({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_);
                stamp("gemm_f16:qp");
                if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
                stamp("df2_norm_rope_qk");
                if (use_fork) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);
                static const int causal_env = [] { const char* e = std::getenv("HARO_DF2_CAUSAL"); return (e && e[0]) ? std::atoi(e) : -1; }();
                const bool use_causal = (causal_env >= 0) ? (causal_env != 0) : causal_;
                if (!skip_part("attn")) df2_attention_f16(qn_, sealed.kring_[l], sealed.vring_[l], kblk_, v_, block_meta + 33, kRing, window_, part_, xqp_, cs, sealed.tag_, block_meta + 34, NH_, NKV_, use_causal, B, kv_ring_fp16_);
                stamp("df2_attention_f16");
                if (!skip_part("qkvo")) gemm_f16({op.c_str()}, {o_}, B, cs, xqp_);
                stamp("gemm_f16:o_proj");
                if (!skip_part("small")) df2_conv_rms_f16(o_, dyn_ + dyn_half, dyn_stride, base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, xqp_, B, N_, group_, eps_, cs);
                stamp("df2_conv_rms_f16");
                if (!skip_part("tiny")) gemm_f16({mkp.c_str()}, {dyn_}, B, cs, xqp_);
                stamp("gemm_f16:mkp");
                if (!skip_part("small")) df2_conv_f16(xn_, dyn_, dyn_stride, base_m, xqp_, B, N_, group_, cs);
                stamp("df2_conv_f16");
                if (!skip_part("mlp")) gemm_f16({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_);
                stamp("gemm_f16:gp");
                if (!skip_part("small")) df2_swiglu_f16(gate_, up_, xqp_, B, I_, cs);
                stamp("df2_swiglu_f16");
                if (!skip_part("mlp")) gemm_f16({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_);
                stamp("gemm_f16:mlp.down_proj");
                const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
                if (!skip_part("small")) df2_conv_rms_f16(mlp_, dyn_ + dyn_half, dyn_stride, base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, l + 1 < L_ ? xqp_ : nullptr, B, N_, group_, eps_, cs);
                stamp("df2_conv_rms_f16");
            }
        } else {
        df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs);
        stamp("df2_rms_quant");
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            if (!skip_part("tiny")) gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:akp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, dyn_stride, base_a, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("qkvo")) gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            stamp("gemm:qp");
            if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
            stamp("df2_norm_rope_qk");
            if (use_fork) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
            static const int causal_env = [] { const char* e = std::getenv("HARO_DF2_CAUSAL"); return (e && e[0]) ? std::atoi(e) : -1; }();
            const bool use_causal = (causal_env >= 0) ? (causal_env != 0) : causal_;
            if (!skip_part("attn")) df2_attention(qn_, sealed.kring_[l], sealed.vring_[l], kblk_, v_, block_meta + 33, kRing, window_, part_, xqp_, xdp_, cs, sealed.tag_, block_meta + 34, NH_, NKV_, use_causal, B, kv_ring_fp16_);
            stamp("df2_attention");
            if (!skip_part("qkvo")) gemm({op.c_str()}, {o_}, B, cs, xqp_, xdp_);
            stamp("gemm:o_proj");
            if (!skip_part("small")) df2_conv_rms_quant(o_, dyn_ + dyn_half, dyn_stride, base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
            if (!skip_part("tiny")) gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:mkp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, dyn_stride, base_m, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("mlp")) gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            stamp("gemm:gp");
            if (!skip_part("small")) df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs);
            stamp("df2_swiglu_quant");
            if (!skip_part("mlp")) gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            stamp("gemm:mlp.down_proj");
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            if (!skip_part("small")) df2_conv_rms_quant(mlp_, dyn_ + dyn_half, dyn_stride, base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
        }
        }
        native_quantize_q8_1(fn_ + N_, xq_, N_, rows_out, cs);   // rows 1..7, the head's format
        if (vxdf_) {
            const bool use_sl = (vxdf_shortlist_n_ > 0 && d_vxdf_shortlist_ != nullptr);
            const int head_n = haro::v095::head_width(sealed.hot_dev_ ? sealed.hot_.cap : 0, use_sl ? vxdf_shortlist_n_ : 0, int(n_dvocab_));
            const int32_t* head_map = sealed.hot_dev_ ? sealed.hot_dev_ : (use_sl ? d_vxdf_shortlist_ : dvocab_);
            if (!skip_part("head")) {
                if (use_sl) {
                    if (haro::v095::interleave_head(head_type_, rows_out)) native_q8_1_interleave(xq_, xil_, N_, rows_out, cs);
                    native_mmvq_indexed(head_type_, head_w_, xq_, xil_, head_map, logits_, N_, head_n, rows_out, cs);
                if (sealed.hot_dev_) haro::v095::trace("df2_shortlist_q6",head_n,rows_out);
                } else {
                    static const bool il_on = [] { const char* e = std::getenv("HARO_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
                    if (il_on && native_mmvq_il_supported(head_type_, rows_out, (int) n_dvocab_)) {
                        native_q8_1_interleave(xq_, xil_, N_, rows_out, cs);
                        native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, rows_out, cs);
                    } else {
                        native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, rows_out, cs);
                    }
                }
            }
            stamp(use_sl ? "native_mmvq_shortlist" : "native_mmvq");
            df2_topk(logits_, head_n, head_map, rows_out, topscratch_, topval_, toptok_, cs);
            stamp("df2_topk");
            df2_vxdf_full_lse(logits_, head_n, rows_out, vxdf_cal_temp_, vxdf_lse_parts_, cs);
            stamp("df2_vxdf_full_lse");
            df2_vxdf_select(fn_ + N_, topval_, toptok_,
                            f32("entropy_fc1.weight"), f32("entropy_fc2.weight"), f32("entropy_fc2.bias"),
                            vxdf_cal_temp_, rows_out, N_,
                            result_ids, result_p,
                            result_ids + DraftMap::second, reinterpret_cast<float*>(result_ids + DraftMap::prob2), reinterpret_cast<float*>(result_ids + DraftMap::entropy),
                            cs, vxdf_lse_parts_,
                            reinterpret_cast<float*>(result_ids + DraftMap::lse), result_ids + DraftMap::ids, reinterpret_cast<float*>(result_ids + DraftMap::logits));
            stamp("df2_vxdf_select");
        } else {
        df2_quant_rows(fn_ + N_, N_, rows_out, xqp_, xdp_, cs);   // and the selector projection's
        const bool hs_fork = use_fork && cs2_ != nullptr && ev_hs_[0] != nullptr;   // the selector's projection beside the head, the top-k and their launches
        if (hs_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, rows_out, cs2_, xqp_, xdp_);
            cudaEventRecord(ev_hs_[1], cs2_);
        }
        if (!skip_part("head")) {
            // the verify window's head kernel (interleaved activations, rows a warp by the card's table): bitwise native_mmvq's output, so the drafts are the same
            static const bool il_on = [] { const char* e = std::getenv("HARO_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
            if (il_on && native_mmvq_il_supported(head_type_, rows_out, (int) n_dvocab_)) {
                native_q8_1_interleave(xq_, xil_, N_, rows_out, cs);
                native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, rows_out, cs);
            } else
                native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, rows_out, cs);
        }
        stamp("native_mmvq");
        df2_topk(logits_, (int) n_dvocab_, dvocab_, rows_out, topscratch_, topval_, toptok_, cs);
        stamp("df2_topk");
        if (hs_fork) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, rows_out, cs, xqp_, xdp_);
        stamp("gemm:candidate_selector.hidden_projection");
        df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off),
                   reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off), rank_, rows_out, block_meta + 32, result_ids,
                   result_p, cs, find("candidate_selector.predecessor_codebook").dtype == "q4_0");
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    if (exec_[n]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "vortex-d: begin capture"; return false; }
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 64, cs_);
    kernels::df2_rope_table_inv(d_meta_, 32, rope_inv_, rt_ctx_, cs_);   // 16 context rows + 16 block rows in one launch, before the branches split
    // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
    // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (HARO_DF2_FORK=1 / 0 overrides)
#if defined(HARO_USE_HIP)
    static const bool fork_default = false;
#else
    static const bool fork_default = true;
#endif
    static const bool fork_on = [] { const char* e = std::getenv("HARO_DF2_FORK"); return e && e[0] ? e[0] == '1' : fork_default; }();
    fork_ = fork_on && prof_ == nullptr && cs2_ != nullptr;
    if (fork_) {
        cudaEventRecord(ev_fork_, cs_);
        cudaStreamWaitEvent(cs2_, ev_fork_, 0);
    }
    bool ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false);
    if (fork_) cudaEventRecord(ev_join_, cs2_);
    if (ok) ok = record_block(cs_, err, false);
    if (fork_) cudaStreamWaitEvent(cs_, ev_join_, 0);
    fork_ = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || draftBind746(&exec_[n], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("vortex-d: capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    cudaGraphUpload(exec_[n], cs_);
    cudaStreamSynchronize(cs_);
    return true;
}

bool Dflash2Drafter::alloc_clone_private(const Dflash2Drafter& parent, std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    // Share transient per-step scratch buffers + FIFO streams from parent drafter (zero cross-slot race; 100% isolated private K/V ring + tags + history!)
    cs_ = parent.cs_;
    cs2_ = parent.cs2_;
    ev_fork_ = parent.ev_fork_;
    ev_join_ = parent.ev_join_;
    for (int i = 0; i < 8; ++i) ev_ctx_[i] = parent.ev_ctx_[i];
    for (int i = 0; i < 2; ++i) ev_hs_[i] = parent.ev_hs_[i];
    stream_shared_ = true;

    xq_ = parent.xq_; xil_ = parent.xil_; xqp_ = parent.xqp_; xdp_ = parent.xdp_;
    xqc_ = parent.xqc_; xdc_ = parent.xdc_; rt_ctx_ = parent.rt_ctx_; rt_blk_ = parent.rt_blk_;
    rope_inv_ = parent.rope_inv_; fcy_ = parent.fcy_; hctx_ = parent.hctx_; kc_ = parent.kc_; vc_ = parent.vc_;
    h_ = parent.h_; xn_ = parent.xn_; xc_ = parent.xc_; dyn_ = parent.dyn_; q_ = parent.q_; qn_ = parent.qn_;
    k_ = parent.k_; v_ = parent.v_; kblk_ = parent.kblk_; ao_ = parent.ao_; o_ = parent.o_;
    gate_ = parent.gate_; up_ = parent.up_; mlp_ = parent.mlp_; part_ = parent.part_; fn_ = parent.fn_;
    topval_ = parent.topval_; toptok_ = parent.toptok_; hsel_ = parent.hsel_; topscratch_ = parent.topscratch_;
    vxdf_lse_parts_ = parent.vxdf_lse_parts_;
    df2_fp8_24_active_ = parent.df2_fp8_24_active_;
    fp8_24_mats_ = parent.fp8_24_mats_;
    fp8_act_buf_ = parent.fp8_act_buf_;
    fp8_act_scale_ = parent.fp8_act_scale_;
    fp8_act_buf_ctx_ = parent.fp8_act_buf_ctx_;
    fp8_act_scale_ctx_ = parent.fp8_act_scale_ctx_;
    fp8_act_cap_rows_ = parent.fp8_act_cap_rows_;
    scratch_shared_ = true;

    bool ok = dev(&d_meta_, 64) &&
              dev(&landing_, (size_t) kRows * std::max<size_t>(taps_.size(), 1) * (size_t) N_);
    kv_ring_fp16_ = kv_ring_fp16_env();
    const size_t ring_u32 = kv_ring_fp16_ ? ((size_t) kRing * NKV_ * HD_ / 2) : ((size_t) kRing * NKV_ * HD_);
    for (int l = 0; ok && l < L_; ++l) ok = dev(&kring_[l], ring_u32) && dev(&vring_[l], ring_u32);
    if (!ok) { err = "vortex-d: the slot drafter's private ring does not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(64 * 4, (void**) &hd, &dd)) { err = "vortex-d: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(DraftMap::words * sizeof(int32_t), &hd, &dd)) { err = "vortex-d: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;
    out_prob_ = (float*) dd + DraftMap::prob;
    if (!mapped(64 * 4, &hd, &dd)) { err = "vortex-d: mapped t2 meta"; return false; }
    h_t2_meta_ = (int32_t*) hd;
    d_t2_meta_ = (int32_t*) dd;
    if (!mapped(32 * 4, &hd, &dd)) { err = "vortex-d: mapped tree2 meta"; return false; }
    h_tree2_meta_ = (int32_t*) hd;
    d_tree2_meta_ = (int32_t*) dd;
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "vortex-d: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    cudaMemset(tag_, 0xff, (size_t) kRing * 8);
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    const size_t ring_bytes = vv_ring_kv_bytes();
    for (int l = 0; l < L_; ++l) { cudaMemset(kring_[l], 0, ring_bytes); cudaMemset(vring_[l], 0, ring_bytes); }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err) {
    if (parent.blob_ == nullptr) { err = "vortex-d: the parent drafter has no pack loaded"; return false; }
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    group_ = parent.group_; rank_ = parent.rank_; mask_token_ = parent.mask_token_; theta_ = parent.theta_; eps_ = parent.eps_;
    causal_ = parent.causal_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; q4_ = parent.q4_; tensors_ = parent.tensors_;
    vxdf_ = parent.vxdf_; vxdf_cal_temp_ = parent.vxdf_cal_temp_; vxdf_gamma_branch_ = parent.vxdf_gamma_branch_;
    vxdf_ent_blend_ = parent.vxdf_ent_blend_; vxdf_file_bytes_ = parent.vxdf_file_bytes_;
    vxdf_nonfinite_ = parent.vxdf_nonfinite_; vxdf_block_sz_ = parent.vxdf_block_sz_;
    kv_ring_fp16_ = parent.kv_ring_fp16_;
    blob_ = parent.blob_; blob_shared_ = true;
    static const bool share_scratch = [] {
        const char* e = std::getenv("HARO_SLOT_SHARED_SCRATCH");
        return !(e != nullptr && e[0] == '0');
    }();
    if (!tip_source_ && share_scratch && parent.cs_ != nullptr && parent.part_ != nullptr) {
        return alloc_clone_private(parent, err);
    }
    return make_streams(err) && alloc(err);
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, std::string& err) {
    if (!parent.bound_ || !blob_shared_) { err = "vortex-d: the parent drafter is not bound"; return false; }
    const OnDevice on_device(device_);
    embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; dhead_shared_ = true;
    implicit727_=parent.implicit727_;
    cli_shortlist_k_=parent.cli_shortlist_k_;
    d_vxdf_shortlist_ = parent.d_vxdf_shortlist_; vxdf_shortlist_n_ = parent.vxdf_shortlist_n_;
    if (parent.hot_.cap) {
        hot_.base=parent.hot_.base;
        hot_.cap=parent.hot_.cap;
        hot_.used.resize(parent.hot_.used.size());
        hot_.refresh<int32_t>(nullptr,0,true);
        const size_t bytes=hot_.cap*sizeof(int32_t);
        if (cudaMalloc((void**)&hot_dev_,bytes)!=cudaSuccess ||
            cudaMemcpy(hot_dev_,hot_.rows.data(),bytes,cudaMemcpyHostToDevice)!=cudaSuccess) {
            err="private draft shortlist copy failed"; return false;
        }
        vram_+=bytes;
    }
    vxdf_fallback_prob_ = parent.vxdf_fallback_prob_;
    ndraft_ = parent.ndraft_;
    if (scratch_shared_ && parent.logits_ != nullptr) {
        // Share parent's transient logits_ buffer (+0 B VRAM per slot, serialized on shared FIFO cs_ stream!)
        logits_ = parent.logits_;
    } else {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "vortex-d: the slot drafter's draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    }
    bound_ = true;
    return true;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err) {
    if (&src==this) return vv_idle(err);
    std::scoped_lock ring_guards(lease_.mu,src.lease_.mu);
    if (!lease_.idle(err) || !src.lease_.idle(err)) return false;
    if (src.device_ != device_ || src.L_ != L_ || src.NKV_ != NKV_) { err = "vortex-d: the two drafters are not alike"; return false; }
    if (!src.vv_idle(err) || !vv_idle(err)) return false;
    const OnDevice on_device(device_);
    v096::SideLease::Update transfer{lease_};
    const size_t ring_bytes = vv_ring_kv_bytes();
    for (int l = 0; l < L_; ++l)
        if (cudaMemcpyAsync(kring_[l], src.kring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(vring_[l], src.vring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "vortex-d: ring copy"; return false; }
    if (cudaMemcpyAsync(tag_, src.tag_, (size_t) kRing * 8, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "vortex-d: tag copy"; return false; }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("vortex-d: state copy: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    copy_log_state_from(src);   // history, the log (shared copy-on-write), the tag shadow, the epoch, ring_hi_ and have_ctx_
    return transfer.done();
}

float* Dflash2Drafter::defer_rows(int64_t pos0, int n, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return nullptr;
    if (dpend_ == nullptr) {
        const OnDevice on_device(device_);
        if (cudaHostAlloc((void**) &dpend_, (size_t) kRing2048 * taps_.size() * (size_t) N_ * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            dpend_ = nullptr;
            err = "vortex-d: the deferred-rows buffer does not fit in pinned memory";
            return nullptr;
        }
    }
    if (!has_deferred() || pos0 != dpend_hi_) { dpend_lo_ = pos0; dpend_hi_ = pos0; }
    dpend_hi_ = pos0 + n;
    if (dpend_hi_ - dpend_lo_ > kRing2048) dpend_lo_ = dpend_hi_ - kRing2048;
    n_deferred_rows += n;
    return dpend_ + (size_t) (pos0 % kRing2048) * (size_t) (taps_.size() * (size_t) N_);
}

bool Dflash2Drafter::catch_up(int64_t upto, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!has_deferred()) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    const size_t row = taps_.size() * (size_t) N_;
    int64_t from = std::max<int64_t>(dpend_lo_, upto - 2047);
    upto = std::min<int64_t>(upto, dpend_hi_);
    int64_t replayed = 0;
    while (from < upto) {
        const int m = (int) std::min<int64_t>(kRows, upto - from);
        if (!context_wait(err)) return false;
        for (int i = 0; i < m; ++i)   // (the held run wraps at 2048 positions: row by row)
            if (cudaMemcpyAsync(landing_ + (size_t) i * row, dpend_ + (size_t) ((from + i) % kRing2048) * row, row * 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                err = "vortex-d: the deferred rows' upload";
                return false;
            }
        if (!context(landing_, m, from, err)) return false;   // (waits for the stream, so the next chunk may reuse the landing)
        from += m;
        replayed += m;
    }
    dpend_lo_ = std::max<int64_t>(upto, dpend_lo_);
    if (dpend_lo_ >= dpend_hi_) dpend_lo_ = dpend_hi_ = 0;
    ++n_catchups;
    n_catchup_rows += replayed;
    ms_catchup += ms_since(t0);
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    auto lease_guard=lease_.lock();
    n = std::max(1, std::min(n, (int) kDrafts));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    side_abort();
    if (lease_.poisoned || launched_ || guess_.pos>=0) return;
    if (cudaDeviceSynchronize()!=cudaSuccess) { lease_.poisoned=true; return; }
    for (auto& graph : side_graph_) if (graph) {
        destroyD746(graph);
        graph=nullptr;
    }
    for (auto& e : exec_)
        if (e) { destroyD746(e); e = nullptr; }
    if (vxdf_t2_exec_) { destroyD746(vxdf_t2_exec_); vxdf_t2_exec_ = nullptr; }
    if (vxdf_fb_exec_) { destroyD746(vxdf_fb_exec_); vxdf_fb_exec_ = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!bound_) { err = "vortex-d: not bound"; return false; }
    if (prof_ != nullptr) return true;   // the profile runs without graphs
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < kRows; ++i) { h_meta_[i] = i; h_meta_[16 + i] = kRows + i; }
    h_meta_[32] = 0; h_meta_[33] = kRows; h_meta_[34] = epoch_;
    h_meta_[40] = 0; for (int i = 1; i < kRows; ++i) h_meta_[40 + i] = mask_token_;
    const int cap_n = block_rows();
    for (int n = 1; n <= cap_n; ++n)
        if (!capture(n, taps, err)) return false;
    graph_taps_ = taps;
    ms_capture = ms_since(t0);
    return true;
}

// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
// The ring holds the last 2064 positions of the lineage it was filled for.  Resuming a prompt below the highest position written (a repeated or rewound
// prefix, a parked conversation brought back) leaves the part of the first draft's window [n - 2047, resume) either overwritten by the later positions
// (the slots are position % 2064) or never written for this lineage.  The drafts are then poor until the window refills, and the engine said nothing for the
// first kind.  The K/V rows are a function of the quantized hidden rows (codes and block scales after hidden_norm) alone, so those rows are logged as the
// updates make them (2.9 KB a position; the K/V is 40 KB and the taps 51 KB), per lineage, and a rebuild runs record_kv over them: the same kernels on the
// same bytes, so the rebuilt K/V rows are bitwise those of the original update.
bool Dflash2Drafter::Lineage::logged(int64_t pos) const {
    const size_t c = (size_t) (pos / kLogChunk);
    return pos >= 0 && c < chunks.size() && chunks[c] && chunks[c]->ok[(size_t) (pos % kLogChunk)] != 0;
}

uint64_t Dflash2Drafter::Lineage::bytes() const {
    uint64_t b = (uint64_t) hist.capacity() * 4;
    for (const auto& c : chunks)
        if (c) b += c->q.size() + c->d.size() * 4 + c->ok.size();
    return b;
}

Dflash2Drafter::LogChunk& Dflash2Drafter::Lineage::writable(size_t chunk, int N) {
    if (chunks.size() <= chunk) chunks.resize(chunk + 1);
    if (!chunks[chunk]) {
        auto c = std::make_shared<LogChunk>();
        c->q.assign((size_t) kLogChunk * (size_t) N, 0);
        c->d.assign((size_t) kLogChunk * (size_t) (N / 32), 0.0f);
        c->ok.assign((size_t) kLogChunk, 0);
        chunks[chunk] = std::move(c);
    } else if (chunks[chunk].use_count() > 1) {
        chunks[chunk] = std::make_shared<LogChunk>(*chunks[chunk]);   // copy on write: a stashed copy keeps the old rows
    }
    return *chunks[chunk];
}

void Dflash2Drafter::Lineage::truncate(int64_t keep, int N) {
    keep = std::max<int64_t>(0, keep);
    const size_t c0 = (size_t) (keep / kLogChunk);
    for (size_t c = c0 + 1; c < chunks.size(); ++c) chunks[c].reset();
    if (chunks.size() > c0 + 1) chunks.resize(c0 + 1);
    if (c0 < chunks.size() && chunks[c0]) {
        if (keep % kLogChunk == 0) {
            chunks[c0].reset();
        } else {
            LogChunk& ch = writable(c0, N);
            for (int i = (int) (keep % kLogChunk); i < kLogChunk; ++i) ch.ok[(size_t) i] = 0;
        }
    }
}

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const {
    uint64_t b = 0;
    for (const Lineage& l : stash_) b += l.bytes();
    return b;
}

// The log is OFF until this has allocated its pinned staging: a drafter that never ran alloc() (a --parallel slot's clone) keeps the old behaviour instead of
// copying into a null staging buffer. Callable again by a clone's allocation, on the drafter's device.
void Dflash2Drafter::init_ring_log() {
    const OnDevice on_device(device_);
    for (int64_t& t : slot_pos_) t = -1;
    const char* off = std::getenv("HARO_DF2_RING_LOG");
    if (off && off[0] == '0') { log_on_ = false; return; }
    if (const char* e = std::getenv("HARO_DF2_LOG_MIB"); e && e[0]) stash_budget_ = (uint64_t) std::max(0, std::atoi(e)) << 20;
    if (h_logq_ == nullptr && cudaHostAlloc((void**) &h_logq_, (size_t) kRows * N_, cudaHostAllocDefault) != cudaSuccess) h_logq_ = nullptr;
    if (h_logd_ == nullptr && cudaHostAlloc((void**) &h_logd_, (size_t) kRows * (N_ / 32) * 4, cudaHostAllocDefault) != cudaSuccess) h_logd_ = nullptr;
    log_on_ = h_logq_ != nullptr && h_logd_ != nullptr;
    if (!log_on_) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "haro vortex-d: the ring log's staging does not fit in pinned memory: the log is off\n");
    }
}

bool Dflash2Drafter::hot_upload(std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    const OnDevice on_device(device_);
    if (launched_ || hot_.rows.size()!=size_t(hot_.cap) || !hot_dev_ ||
        cudaMemcpyAsync(hot_dev_,hot_.rows.data(),sizeof(int32_t)*hot_.cap,cudaMemcpyHostToDevice,cs_)!=cudaSuccess ||
        cudaStreamSynchronize(cs_)!=cudaSuccess) {
        err="dynamic draft shortlist fence failed"; return false;
    }
    return true;
}

bool Dflash2Drafter::note_anchor(int32_t anchor,std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!hot_dev_) return true;
    hot_recent_[hot_updates_++]=anchor;
    if (hot_updates_<32) return true;
    hot_updates_=0;
    for (const int32_t id:hot_recent_) {
        if (hot_.has(id)) continue;
        hot_.refresh(hot_recent_,32,false);
        return hot_upload(err);
    }
    return true;
}

void Dflash2Drafter::reset() {
    auto lease_guard=lease_.lock();
    side_abort();
    std::string err;
    if (!context_wait(err)) return;
    hot_updates_=0;
    guess_={};
    have_ctx_ = 0;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
}

void Dflash2Drafter::copy_log_state_from(const Dflash2Drafter& src) {
    cur_.hist = src.cur_.hist;
    cur_.chunks = src.cur_.chunks;
    std::memcpy(slot_pos_, src.slot_pos_, sizeof(slot_pos_));
    epoch_ = src.epoch_;
    ring_hi_ = src.ring_hi_;
    have_ctx_ = src.have_ctx_;
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    stash_.push_back(std::move(l));
    ++ring_stats.stash_stores;
    uint64_t total = ring_stash_bytes();
    while (!stash_.empty() && total > stash_budget_) {
        total -= std::min(total, stash_.front().bytes());
        stash_.pop_front();
        ++ring_stats.stash_evictions;
    }
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0) return;
    const size_t n_sc = (size_t) (N_ / 32);
    for (int i = 0; i < pend_n_; ++i) {
        const int64_t pos = pend_pos0_ + i;
        LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
        const size_t r = (size_t) (pos % kLogChunk);
        std::memcpy(&ch.q[r * (size_t) N_], h_logq_ + (size_t) i * (size_t) N_, (size_t) N_);
        std::memcpy(&ch.d[r * n_sc], h_logd_ + (size_t) i * n_sc, n_sc * sizeof(float));
        ch.ok[r] = 1;
    }
    pend_pos0_ = -1;
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    *rebuilt = 0;
    *missing = 0;
    std::vector<int32_t> pos;
    for (int64_t p = lo; p < hi; ++p) {
        if (slot_pos_[(size_t) (p % kRing)] == (((int64_t) epoch_ << 32) | p)) continue;   // the ring already holds this row
        if (cur_.logged(p)) pos.push_back((int32_t) p);
        else {
            if (++*missing <= 8 && std::getenv("HARO_DF2_RING_STATS") != nullptr) std::fprintf(stderr, "haro dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t cap = (size_t) kRing;   // a window is at most 2048 rows
    const size_t n_sc = (size_t) (N_ / 32);
    if (rb_q_ == nullptr) {
        if (cudaMalloc((void**) &rb_q_, (cap + kRows) * (size_t) N_) != cudaSuccess || cudaMalloc((void**) &rb_d_, (cap + kRows) * n_sc * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &rb_pos_, (cap + kRows) * sizeof(int32_t)) != cudaSuccess) {
            if (rb_q_) cudaFree(rb_q_);
            if (rb_d_) cudaFree(rb_d_);
            rb_q_ = nullptr; rb_d_ = nullptr; rb_pos_ = nullptr;
            (void) cudaGetLastError();
            err = "vortex-d: the ring rebuild's scratch does not fit";
            return false;
        }
        cudaMemset(rb_q_, 0, (cap + kRows) * (size_t) N_);
        cudaMemset(rb_d_, 0, (cap + kRows) * n_sc * sizeof(float));
        rb_bytes_ = (cap + kRows) * ((size_t) N_ + n_sc * sizeof(float) + sizeof(int32_t));
        vram_ += rb_bytes_;
    }
    std::vector<int8_t> q(rows * (size_t) N_);
    std::vector<float> d(rows * n_sc);
    for (size_t i = 0; i < rows; ++i) {
        const int64_t p = pos[i];
        const LogChunk& ch = *cur_.chunks[(size_t) (p / kLogChunk)];
        const size_t r = (size_t) (p % kLogChunk);
        std::memcpy(&q[i * (size_t) N_], &ch.q[r * (size_t) N_], (size_t) N_);
        std::memcpy(&d[i * n_sc], &ch.d[r * n_sc], n_sc * sizeof(float));
    }
    h_meta_[34] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 64, cs_);
    cudaMemcpyAsync(rb_q_, q.data(), q.size(), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_d_, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_pos_, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    // (the host vectors die with this scope: wait for the copies)
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { lease_.poisoned=true; err = std::string("vortex-d: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    const bool was_fork = fork_;
    fork_ = false;
    bool ok = true;
    for (size_t r0 = 0; ok && r0 < rows; r0 += kRows) {
        const int m = (int) std::min<size_t>(kRows, rows - r0);
        try { kernels::df2_rope_table_inv(rb_pos_ + r0, m, rope_inv_, rt_ctx_, cs_); } catch (const std::exception& e) { err = e.what(); ok = false; break; }
        ok = record_kv(m, cs_, reinterpret_cast<const uint8_t*>(rb_q_) + r0 * (size_t) N_, rb_d_ + r0 * n_sc, rb_pos_ + r0, err);
    }
    fork_ = was_fork;
    if (!ok) return false;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { lease_.poisoned=true; err = std::string("vortex-d: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = ((int64_t) epoch_ << 32) | p;
    *rebuilt = (int64_t) rows;
    return true;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    auto lease_guard=lease_.lock();
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    std::string err;
    side_abort();
    if (!context_wait(err)) return false;
    const Clock::time_point t0 = Clock::now();
    auto lcp_of = [&](const std::vector<int32_t>& h) {
        int64_t l = 0;
        const int64_t lim = std::min<int64_t>((int64_t) h.size(), resume);
        while (l < lim && h[(size_t) l] == ids[l]) ++l;
        return l;
    };
    if (!log_on_) {   // the pre-log rule: a history that does not cover the resumed prefix starts the ring over
        const int64_t lcp = lcp_of(cur_.hist);
        const bool stale = ring_hi_ > lcp && lcp < resume;
        if (stale) { ++epoch_; ring_hi_ = 0; }
        if (cold) *cold = stale;
        cur_.hist.assign(ids, ids + resume);
        return true;
    }
    bool covered = lcp_of(cur_.hist) >= resume;
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (lcp_of(stash_[i].hist) < resume) continue;
            Lineage got = std::move(stash_[i]);
            stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if ((int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume, N_); }
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        if (!rebuild(lo, hi, &rebuilt, &missing, err)) {
            if (lease_.poisoned) return false;
            std::fprintf(stderr, "haro vortex-d: %s: the ring starts over for this request\n", err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    static const bool verbose = std::getenv("HARO_DF2_RING_STATS") != nullptr;
    if (verbose)
        std::fprintf(stderr, "haro dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    auto lease_guard=lease_.lock();
    if (lease_.ticket.active()) side_abort();
    if (lease_.poisoned) return;
    if (pos0 < 0) return;
    if ((int64_t) cur_.hist.size() > pos0) { cur_.hist.resize((size_t) pos0); if (log_on_) cur_.truncate(pos0, N_); }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    cur_.hist.insert(cur_.hist.end(), toks, toks + n);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!context_wait(err)) return false;
    v096::SideLease::Update update_ring{lease_};
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    static const bool batch_on = [] {
        const char* e = std::getenv("HARO_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    if (batch_on && n > kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr int B = CtxBatch::kB;
        h_meta_[34] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 64, cs_);

        bool slot_pend[2] = {false, false};
        int64_t slot_p0[2] = {-1, -1};
        int slot_cnt[2] = {0, 0};
        auto flush_slot = [&](int s) -> bool {
            if (!slot_pend[s]) return true;
            slot_pend[s] = false;
            if (cudaEventSynchronize(cb->ev[s]) != cudaSuccess) {
                err = std::string("vortex-d: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (log_on_) {
                const size_t n_sc = (size_t) (N_ / 32);
                for (int i = 0; i < slot_cnt[s]; ++i) {
                    const int64_t pos = slot_p0[s] + i;
                    LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
                    const size_t r = (size_t) (pos % kLogChunk);
                    std::memcpy(&ch.q[r * (size_t) N_], cb->h_logq[s] + (size_t) i * (size_t) N_, (size_t) N_);
                    std::memcpy(&ch.d[r * n_sc], cb->h_logd[s] + (size_t) i * n_sc, n_sc * sizeof(float));
                    ch.ok[r] = 1;
                }
            }
            return true;
        };

        try {
            int b_idx = 0;
            for (int64_t r0 = 0; r0 < n; r0 += B, ++b_idx) {
                const int m = (int) std::min<int64_t>(B, n - r0);
                const bool need_kv = (r0 + m) > (n - kRing);
                if (!log_on_ && !need_kv) continue;
                const int s = b_idx & 1;
                if (log_on_ && !flush_slot(s)) return false;

                kernels::df2_iota_pos(cb->pos, (int32_t) (pos0 + r0), m, cs_);
                kernels::df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, cb->xqc, cb->xdc, cs_);
                gemm({"fc.weight"}, {cb->fcy}, m, cs_, cb->xqc, cb->xdc);
                kernels::df2_rms_quant(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, cs_);
                if (log_on_) {
                    cudaMemcpyAsync(cb->h_logq[s], cb->xqc, (size_t) m * N_, cudaMemcpyDeviceToHost, cs_);
                    cudaMemcpyAsync(cb->h_logd[s], cb->xdc, (size_t) m * (N_ / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs_);
                    cudaEventRecord(cb->ev[s], cs_);
                    slot_pend[s] = true;
                    slot_p0[s] = pos0 + r0;
                    slot_cnt[s] = m;
                }
                if (need_kv) {
                    kernels::df2_rope_table_inv(cb->pos, m, rope_inv_, cb->rt, cs_);
                    for (int l = 0; l < L_; ++l) {
                        const std::string p = "layers." + std::to_string(l) + ".";
                        const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                        gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, cb->xqc, cb->xdc);
                        kernels::df2_kv_ring(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                             kring_[l], vring_[l], kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 34, kv_ring_fp16_);
                    }
                    for (int i = 0; i < m; ++i)
                        slot_pos_[(size_t) ((pos0 + r0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + r0 + i);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("vortex-d: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (log_on_ && (!flush_slot(0) || !flush_slot(1))) return false;
        have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return update_ring.done();
    }
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[34] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 64, cs_);
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("vortex-d: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        log_flush();
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return update_ring.done();
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (haro::w9::policy().suffix && (!taps || pos0<0 || n<1 || n>kRows || pos0>INT32_MAX-n)) {
        err="DFlash2: invalid committed context lease";return false;
    }
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (n < 1 || n > kRows) { err = "vortex-d: context_async rows out of range"; return false; }
    if (!context_wait(err)) return false;   // h_meta_ is read by the queued copy: the previous call must be done
    v096::SideLease::Update update_ring{lease_};
    const OnDevice on_device(device_);
    for (int i = 0; i < (int) n; ++i) h_meta_[i] = (int32_t) (pos0 + i);
    h_meta_[34] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 64, cs_);
    log_stage(pos0, (int) n);
    if (!record_context(taps, (int) n, cs_, err)) return false;
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return update_ring.done();
}

bool Dflash2Drafter::context_wait(std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!ctx_pending_) return true;
    ctx_pending_ = false;
    const OnDevice on_device(device_);
    if (haro::w9::policy().suffix) {
        const cudaError_t result=cudaStreamSynchronize(cs_);
        if (result!=cudaSuccess) { lease_.poisoned=true;err=cudaGetErrorString(result);return false; }
    } else if (cudaStreamSynchronize(cs_) != cudaSuccess) { lease_.poisoned=true; err = std::string("vortex-d: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    log_flush();
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    return draft_launch(taps, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

// The side graph only reads the committed ring. It never records context,
// publishes a tag, stages a log or installs an embedding in the shortlist.
// Its IO bank is disjoint from the primary bank. Scratch belongs to the
// drafter until side_collect/side_abort, never to the target verifier.
void Dflash2Drafter::side_abort() {
    auto lease_guard=lease_.lock();
    if (!lease_.ticket.active()) return;
    const OnDevice on_device(device_);
    lease_.finish_abort(cudaStreamSynchronize(side_stream_)==cudaSuccess);
}

bool Dflash2Drafter::side_launch(int64_t prefix,int64_t position,int anchor,int rows,
                                int64_t limit,bool& running,std::string& err,const int32_t* branch,int parents) {
    running=false;
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!vxdf_ || !bound_ || (blob_shared_ && !tip_source_) || scratch_shared_ || prof_ || launched_ ||
        guess_.pos>=0 || anchor>=n_dvocab_ || have_ctx_!=prefix || ctx_pending_ ||
        vxdf_block_sz_<1 || (rows!=8 && rows!=9 && rows!=ndraft_ && !(tip_source_ && rows==15))) return true;
    if (parents<0 || parents>=rows || (parents && (!branch || position-parents<prefix))) return true;
    for (int j=0;j<parents;++j) if (branch[j]<0 || branch[j]>=n_dvocab_) return true;
    v096::Ticket ticket;
    if (!ticket.begin(prefix,position,anchor,uint64_t(epoch_),rows,limit,parents>0)) return true;
    const OnDevice on_device(device_);
    auto fail=[&](const char* msg) {
        lease_.finish_abort(!side_stream_ || cudaStreamSynchronize(side_stream_)==cudaSuccess);
        err=msg;
        return false;
    };
    if (!side_stream_ &&
        (cudaStreamCreateWithFlags(&side_stream_,cudaStreamNonBlocking)!=cudaSuccess ||
         cudaEventCreateWithFlags(&side_ready_,cudaEventDisableTiming)!=cudaSuccess ||
         cudaEventCreateWithFlags(&side_done_,cudaEventDisableTiming)!=cudaSuccess ||
         cudaMalloc((void**)&side_meta_,64*sizeof(int32_t))!=cudaSuccess ||
         !mapped((64+DraftMap::words)*sizeof(int32_t),(void**)&side_host_,(void**)&side_map_)))
        return fail("DFlash2 side bank allocation");
    if (!side_ready_ || !side_done_ || !side_map_ || !side_meta_)
        return fail("DFlash2 incomplete side bank");
    auto& graph=side_graph_[rows];
    if ((kernels::plan770().phase785() || kernels::plan770().trialKey800())) kernels::draft785()={
        78001u,1u,uintptr_t(this),uintptr_t(device_),uintptr_t(cs_),uintptr_t(blob_),
        uintptr_t(landing_),uintptr_t(dpend_),uintptr_t(h_meta_),uintptr_t(d_meta_),
        uintptr_t(d_vxdf_shortlist_),uintptr_t(hot_dev_),uintptr_t(vxdf_shortlist_n()),
        uintptr_t(rows),uintptr_t(side_stream_),uintptr_t(side_map_),uintptr_t(side_meta_)};
    if (!refresh785(graph,err)) return fail("RI785 side graph retirement");
    if (!graph) {
        if (cudaStreamBeginCapture(side_stream_,cudaStreamCaptureModeThreadLocal)!=cudaSuccess)
            return fail("DFlash2 side capture");
        kernels::copy_i32_from_mapped(side_meta_,side_map_,64,side_stream_);
        const bool ok=record_block(side_stream_,err,true,rows);
        cudaGraph_t raw=nullptr;
        const auto rc=cudaStreamEndCapture(side_stream_,&raw);
        if (!ok || rc!=cudaSuccess || !raw || draftBind746(&graph,raw,0)!=cudaSuccess) {
            if (raw) cudaGraphDestroy(raw);
            return fail("DFlash2 side graph construction");
        }
        cudaGraphDestroy(raw);
    }
    // The block's rotary positions advance. Ring reads stop at prefix-1.
    for (int j=0;j<kRows;++j) {
        // Branch-only conditioning. The ring ends at the sealed prefix.
        // Outputs before the alternative (slot parents) are ignored.
        side_host_[16+j]=int32_t(position-parents+j);
        side_host_[40+j]=j<parents ? branch[j] : j==parents ? anchor : mask_token_;
    }
    side_host_[32]=anchor;
    side_host_[33]=int32_t(prefix);
    side_host_[34]=epoch_;
    std::fill_n(side_host_+64,DraftMap::words,-1);
    std::atomic_thread_fence(std::memory_order_release);
    if (cudaEventRecord(side_ready_,tip_source_ ? tip_source_->cs_ : cs_)!=cudaSuccess ||
        cudaStreamWaitEvent(side_stream_,side_ready_,0)!=cudaSuccess ||
        replayD746(graph,side_stream_)!=cudaSuccess ||
        cudaEventRecord(side_done_,side_stream_)!=cudaSuccess)
        return fail("DFlash2 side dispatch");
    lease_.ticket=ticket;
    side_rows_=rows;
    running=true;
    return true;
}

bool Dflash2Drafter::hop15(int64_t prefix,int64_t limit,BranchTip* tips,int count,std::string& err) {
    if (!tips || count<1 || count>2) { err="invalid branch count"; return false; }
    for(int i=0;i<count;++i) tips[i].valid=false;
    auto guard=lease_.lock();
    if(!lease_.idle(err)) return false;
    // No detached completion. The request lock and complete path are held
    // through the one join, even for two equal-depth tips with equal anchors.
    if (!bound_ || !vxdf_ || blob_shared_ || scratch_shared_ || prof_ || launched_ ||
        ctx_pending_ || guess_.pos>=0 || prefix!=have_ctx_ || df2_fp8_24_active_ ||
        vxdf_block_sz_<=0 || vxdf_block_sz_>16 || prefix<0 || prefix>INT32_MAX-64) return true;
    const auto& slots=find("slot_embed");
    if(slots.bytes<uint64_t(N_)*vxdf_block_sz_*sizeof(float)) return true;
    const OnDevice device(device_);
    const auto epoch=epoch_;
    BranchTip submitted[2];
    bool launched[2]{};
    auto drain=[&]() {
        for(auto& worker:tip_workers_) if(worker) {
            worker->side_abort();
            if(worker->lease_.poisoned) lease_.poisoned=true;
        }
        return false;
    };
    for(int i=0;i<count;++i) {
        auto& t=submitted[i]; t=tips[i];
        if(t.n<2 || t.n>=48 || prefix+t.n-1+15>=limit) continue;
        auto& worker=tip_workers_[i];
        if(!worker) {
            auto next=std::make_unique<Dflash2Drafter>();
            next->tip_source_=this;
            if(!next->clone_alloc(*this,err) || !next->clone_bind(*this,err)) return drain();
            worker=std::move(next);
        }
        worker->epoch_=epoch; worker->have_ctx_=prefix;
    }
    // Enqueue both forks before joining either. Capture is once per lane.
    for(int i=0;i<count;++i) {
        auto& t=submitted[i]; auto& worker=tip_workers_[i];
        if(!worker || t.n<2 || t.n>=48 || prefix+t.n-1+15>=limit) continue;
        const int past=std::min(3,t.n-1);
        if(!worker->side_launch(prefix,prefix+t.n-1,t.path[t.n-1],15,limit,
                  launched[i],err,t.path+t.n-1-past,past)) return drain();
    }
    for(int i=0;i<count;++i) if(launched[i] &&
        cudaStreamWaitEvent(cs_,tip_workers_[i]->side_done_,0)!=cudaSuccess) {
        err="branch join failed"; return drain();
    }
    if((launched[0] || launched[1]) && cudaStreamSynchronize(cs_)!=cudaSuccess) {
        err="branch stream failure"; return drain();
    }
    for(int i=0;i<count;++i) if(launched[i]) {
        const auto& t=submitted[i]; bool valid=false;
        if(!tip_workers_[i]->side_collect(prefix,prefix+t.n-1,t.path[t.n-1],
            tips[i].result,valid,err)) return drain();
        tips[i].valid=valid && epoch_==epoch && have_ctx_==prefix && t.n==tips[i].n &&
            std::equal(t.path,t.path+t.n,tips[i].path);
    }
    return true;
}

bool Dflash2Drafter::side_drain(std::string& err) {
    auto guard=lease_.lock();
    side_abort();
    return lease_.idle(err);
}

bool Dflash2Drafter::side_collect(int64_t prefix,int64_t pos,int anchor,
                                 v096::SideRows& out,bool& hit,std::string& err,bool* deferred,double slack_ms) {
    auto lease_guard=lease_.lock();
    const OnDevice on_device(device_);
    hit=false;
    if (!lease_.ticket.active()) { err="DFlash2 side bank idle"; return false; }
    if (deferred) {
        // Check identity before polling. A miss or expired ticket never
        // reads the mapped output. Its owner drains before any reuse.
        *deferred=true;
        const auto& ticket=lease_.ticket;
        if (prefix!=have_ctx_ || !ticket.matches(prefix,pos,anchor,uint64_t(epoch_))) return true;
        using Tick=std::chrono::steady_clock;
        const auto deadline=Tick::now()+std::chrono::duration<double,std::milli>(slack_ms);
        for (;;) {
            const auto status=cudaEventQuery(side_done_);
            if (status==cudaSuccess) break;
            if (status!=cudaErrorNotReady) {
                side_abort();
                lease_.poisoned=true;
                err="DFlash2 side poll failed";
                return false;
            }
            if (Tick::now()>=deadline) return true;
            std::this_thread::sleep_for(std::chrono::microseconds(32));
        }
        if (!ticket.usable(prefix,pos,anchor,uint64_t(epoch_),slack_ms<=0 || Tick::now()<deadline)) return true;
        *deferred=false;
    }
    if (cudaEventSynchronize(side_done_)!=cudaSuccess) {
        side_abort();
        lease_.poisoned=true;
        err="DFlash2 side event failed";
        return false;
    }
    if (!lease_.ticket.take(prefix,pos,anchor,uint64_t(epoch_)) || prefix!=have_ctx_) return true;
    const volatile int32_t* ids=side_host_+64;
    const volatile float* prob=reinterpret_cast<const volatile float*>(ids);
    v096::SideRows tmp{};
    for (int j=0;j<side_rows_;++j) {
        tmp.ids[j]=ids[j];
        tmp.prob[j]=prob[DraftMap::prob+j];
        tmp.second[j]=ids[DraftMap::second+j];
        tmp.prob2[j]=prob[DraftMap::prob2+j];
        tmp.entropy[j]=prob[DraftMap::entropy+j];
        if (v095::draft_retry(tmp.ids[j],int(n_dvocab_),tmp.prob[j],j ? 0.f : vxdf_fallback_prob_) ||
            tmp.second[j]<0 || tmp.second[j]>=n_dvocab_ || tmp.second[j]==tmp.ids[j] ||
            !std::isfinite(tmp.prob2[j]) || tmp.prob2[j]<0.f || tmp.prob2[j]>1.f ||
            !std::isfinite(tmp.entropy[j]) || tmp.entropy[j]<0.f) return true;
    }
    out=tmp;
    hit=true;
    return true;
}

// Speculate against the last complete context only. Never call record_context,
 // log_stage or draft_finish here. The target advances the real context separately.
bool Dflash2Drafter::guess_launch(int64_t prefix,int64_t position,int anchor,bool& running,std::string& err) {
    running=false;
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!vxdf_ || !bound_ || blob_shared_ || scratch_shared_ || prof_ || launched_ ||
        guess_.pos>=0 || anchor<0 || anchor>=n_dvocab_ || position<=prefix ||
        position>INT32_MAX-kRows || prefix<0 || have_ctx_!=prefix || ndraft_<1 ||
        (hot_dev_ && !hot_.has(anchor))) return true;
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    for (int j=0;j<kRows;++j) {
        h_meta_[16+j]=int32_t(position+j);
        h_meta_[40+j]=j ? mask_token_ : anchor;
    }
    h_meta_[32]=anchor;
    h_meta_[33]=int32_t(prefix);
    h_meta_[34]=epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_,m_meta_,64,cs_);
    const bool original=fork_;
    fork_=false;
    const bool ok=record_block(cs_,err);
    fork_=original;
    if (!ok) { cudaStreamSynchronize(cs_); return false; }
    haro::v095::trace("df2_guess_launch",ndraft_,position-prefix);
    guess_={position,anchor,uint64_t(epoch_)};
    running=true;
    return true;
}
bool Dflash2Drafter::guess_collect(int64_t pos,int anchor,int32_t* ids,float* probs,bool& hit,std::string& err) {
    hit=false;
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    const OnDevice on_device(device_);
    hit=guess_.matches(pos,anchor,uint64_t(epoch_));
    guess_={};
    if (cudaStreamSynchronize(cs_)!=cudaSuccess) { lease_.poisoned=true; err="draft guess completion failed"; return false; }
    if (!hit) { haro::v095::trace("guess",1,0); return true; }
    auto* it=reinterpret_cast<const volatile int32_t*>(h_out_);
    auto* pr=reinterpret_cast<const volatile float*>(h_out_);
    for (int j=0;j<kDrafts;++j) {
        ids[j]=j<ndraft_ ? it[j] : 0;
        probs[j]=j<ndraft_ ? pr[DraftMap::prob+j] : 0.f;
        if (j<ndraft_ && (ids[j]<0 || ids[j]>=n_dvocab_ ||
            haro::v095::fallback(false,probs[j],j ? 0.f : vxdf_fallback_prob_))) hit=false;
    }
    haro::v095::trace("guess",1,int(hit));
    return true;
}

bool Dflash2Drafter::draft_launch(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!bound_) { err = "vortex-d: not bound"; return false; }
    if (!context_wait(err)) return false;
    // Only committed target taps update the ring. Split >16 accepted rows
    // without rebinding the fixed tap address captured by ordinary graphs.
    const bool split_taps=n_new>kRows && ((n_new<=tree::kMaxTreeNodes && v096::policy().extended()) ||
        (n_new<=tree::wave && ri510::policy().active()) || (n_new<=512 && wave2::options().rows));
    v096::SideLease::Update update_ring{lease_};
    if (split_taps) {
        const int lead=n_new-kRows;
        if (!taps || !context(taps,lead,pos0,err)) return false;
        taps+=size_t(lead)*taps_.size()*N_;
        pos0+=lead;
        n_new=kRows;
    }
    if (n_new < 1 || n_new > kRows) { err = "vortex-d: draft rows out of range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const bool private_taps=split_taps || (wave2::options().rows && graph_taps_ && graph_taps_!=taps);
    if (!private_taps && graph_taps_ != nullptr && graph_taps_ != taps) { err = "vortex-d: the taps buffer moved after capture"; return false; }
    if ((kernels::plan770().phase785() || kernels::plan770().trialKey800())) kernels::draft785()={
        78001u,2u,uintptr_t(this),uintptr_t(device_),uintptr_t(cs_),uintptr_t(blob_),
        uintptr_t(landing_),uintptr_t(dpend_),uintptr_t(h_meta_),uintptr_t(d_meta_),
        uintptr_t(d_vxdf_shortlist_),uintptr_t(hot_dev_),uintptr_t(vxdf_shortlist_n()),
        uintptr_t(n_new),uintptr_t(taps)};
    if (!private_taps && !prof_ && !eager_only_ && !refresh785(exec_[n_new],err)) return false;
    if (!private_taps && !prof_ && !eager_only_ && !exec_[n_new]) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < kRows; ++i) { h_meta_[i] = (int32_t) (pos0 + i); h_meta_[16 + i] = (int32_t) (pos0 + n_new + i); }
        h_meta_[32] = anchor; h_meta_[33] = (int32_t) (pos0 + n_new); h_meta_[34] = epoch_;
        h_meta_[40] = anchor; for (int i = 1; i < kRows; ++i) h_meta_[40 + i] = mask_token_;
        if (!capture(n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
    // An absent anchor does not invalidate any predicted row.
    if (!note_anchor(anchor,err)) return false;
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < kRows; ++i) { h_meta_[i] = (int32_t) (pos0 + std::min(i, n_new - 1)); h_meta_[16 + i] = (int32_t) (s + i); }
    h_meta_[32] = anchor;
    h_meta_[33] = (int32_t) s;
    h_meta_[34] = epoch_;
    h_meta_[40] = anchor;
    for (int i = 1; i < kRows; ++i) h_meta_[40 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    log_stage(pos0, n_new);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (prof_) {   // the same round without its graph, an event after every stage
        cudaStreamSynchronize(cs_);
        for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);   // the stamps of context() calls are not a round
        prof_->ev.clear();
        prof_->name.clear();
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 64, cs_);
        stamp("start");
            if (kernels::policy746().profile) kernels::eager790(true);
        if (!record_context(taps, n_new, cs_, err) || !record_block(cs_, err)) return false;
        prof_collect();
    } else if (private_taps || eager_only_) {   // high-concurrency slot drafter runs eagerly on cs_ (0 graph memory)
            if (kernels::policy746().profile) kernels::eager790(true);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 64, cs_);
        if (!record_context(taps, n_new, cs_, err) || !record_block(cs_, err)) return false;
    } else
    if (replayD746(exec_[n_new], cs_) != cudaSuccess) { err = std::string("vortex-d draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    (void) cudaStreamQuery(cs_);
    launch_t0_ = t0;
    launch_n_ = n_new;
    launch_pos0_ = pos0;
    launched_ = true;
    return update_ring.done();
}

bool Dflash2Drafter::record_vxdf_fallback_head(cudaStream_t cs, std::string& err) {
    using namespace kernels;
    try {
        static const bool il_on = [] { const char* e = std::getenv("HARO_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
        if (il_on && native_mmvq_il_supported(head_type_, ndraft_, (int) n_dvocab_)) {
            native_q8_1_interleave(xq_, xil_, N_, ndraft_, cs);
            native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
        } else {
            native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
        }
        df2_topk(logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs);
        df2_vxdf_full_lse(logits_, (int) n_dvocab_, ndraft_, vxdf_cal_temp_, vxdf_lse_parts_, cs);
        df2_vxdf_select(fn_ + N_, topval_, toptok_,
                        f32("entropy_fc1.weight"), f32("entropy_fc2.weight"), f32("entropy_fc2.bias"),
                        vxdf_cal_temp_, ndraft_, N_,
                        out_tok_, out_prob_,
                        out_tok_ + DraftMap::second, reinterpret_cast<float*>(out_tok_ + DraftMap::prob2), reinterpret_cast<float*>(out_tok_ + DraftMap::entropy),
                        cs, vxdf_lse_parts_,
                        reinterpret_cast<float*>(out_tok_ + DraftMap::lse), out_tok_ + DraftMap::ids, reinterpret_cast<float*>(out_tok_ + DraftMap::logits));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    if (!launched_) { err = "vortex-d: draft_finish without draft_launch"; return false; }
    v096::SideLease::Update update_ring{lease_};
    launched_ = false;
    const OnDevice on_device(device_);
    const int n_new = launch_n_;
    const int64_t pos0 = launch_pos0_, s = pos0 + n_new;
    const Clock::time_point t0 = launch_t0_;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("vortex-d draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    // Retry uncertain proposals on the full draft head. Only the target can accept them.
    bool full_hot_fallback=false;
    if (vxdf_ && vxdf_shortlist_n_ > 0) {
        ++vxdf_shortlist_steps_;
        const float p0 = ((volatile float*) h_out_)[DraftMap::prob];
        if (hot_dev_ ? haro::v095::draft_retry(h_out_[0],int(n_dvocab_),p0,vxdf_fallback_prob_)
                     : (vxdf_fallback_prob_ > 0.0f && p0 < vxdf_fallback_prob_)) {
            ++vxdf_fallback_steps_;
            full_hot_fallback=hot_dev_!=nullptr;
            if (full_hot_fallback) haro::v095::trace("df2_retry_full",n_dvocab_,ndraft_);
            if (prof_ != nullptr || eager_only_) {
            if (kernels::policy746().profile) kernels::eager790(true);
                if (!record_vxdf_fallback_head(cs_, err)) return false;
            } else {
                if ((kernels::plan770().phase785() || kernels::plan770().trialKey800())) kernels::draft785()={
                    78001u,3u,uintptr_t(this),uintptr_t(device_),uintptr_t(cs_),uintptr_t(blob_),
                    uintptr_t(landing_),uintptr_t(dpend_),uintptr_t(h_meta_),uintptr_t(d_meta_),
                    uintptr_t(d_vxdf_shortlist_),uintptr_t(hot_dev_),uintptr_t(vxdf_shortlist_n()),
                    uintptr_t(launch_n_),uintptr_t(graph_taps_)};
                if (!refresh785(vxdf_fb_exec_,err)) return false;
                if (vxdf_fb_exec_ == nullptr) {
                    cudaGraph_t gr = nullptr;
                    cudaError_t ce = cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal);
                    bool ok = (ce == cudaSuccess) && record_vxdf_fallback_head(cs_, err);
                    cudaError_t ee = cudaStreamEndCapture(cs_, &gr);
                    if (ok && ee == cudaSuccess && gr != nullptr) {
                        ce = draftBind746(&vxdf_fb_exec_, gr, 0);
                        cudaGraphDestroy(gr);
                        if (ce == cudaSuccess && vxdf_fb_exec_ != nullptr) cudaGraphUpload(vxdf_fb_exec_, cs_);
                        else vxdf_fb_exec_ = nullptr;
                    } else if (gr != nullptr) {
                        cudaGraphDestroy(gr);
                    }
                    if (vxdf_fb_exec_ == nullptr) {
                        (void) cudaGetLastError();
                        if (!record_vxdf_fallback_head(cs_, err)) return false;
                    }
                }
                if (vxdf_fb_exec_ != nullptr && replayD746(vxdf_fb_exec_, cs_) != cudaSuccess) {
                    err = std::string("vortex-d vxdf fallback launch: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("vortex-d vxdf fallback sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    // Laptop r104 (RI-457): Vortex-D T=2 confidence-gated parallel remasking (default-OFF)
    if (!full_hot_fallback && vxdf_ && vortex_t2_enabled_ && d_t2_meta_ != nullptr && h_t2_meta_ != nullptr && ndraft_ > 0) {
        kernels::df2_vortex_t2_remask_lop3(
            out_tok_, out_prob_, mask_token_, ndraft_, vortex_t2_plock_,
            d_meta_ + 40, d_t2_meta_, d_t2_meta_ + 16, reinterpret_cast<float*>(d_t2_meta_ + 32), cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("vortex-d t2 remask sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const int n_locked = ((volatile int32_t*) h_t2_meta_)[1];
        const int n_remasked = ((volatile int32_t*) h_t2_meta_)[2];
        if (n_locked <= 0 || n_locked >= ndraft_) {
            ++vortex_t2_early_skips_;
            if (n_locked >= ndraft_) vortex_t2_locked_slots_total_ += static_cast<uint64_t>(ndraft_);
        } else {
            ++vortex_t2_pass2_runs_;
            haro::v095::trace("df2_remask",ndraft_,n_locked);
            vortex_t2_locked_slots_total_ += static_cast<uint64_t>(n_locked);
            vortex_t2_remasked_slots_total_ += static_cast<uint64_t>(n_remasked);
            const bool was_fork = fork_;
            fork_ = false;
            auto run_t2_pass2 = [&]() -> bool {
                if (!record_block(cs_, err, /*rope=*/false)) return false;
                kernels::df2_vortex_t2_merge_lop3(
                    d_t2_meta_, d_t2_meta_ + 16, reinterpret_cast<const float*>(d_t2_meta_ + 32),
                    out_tok_, out_prob_, ndraft_, cs_);
                return true;
            };
            bool t2_ok = true;
            if (prof_ != nullptr || eager_only_) {
            if (kernels::policy746().profile) kernels::eager790(true);
                t2_ok = run_t2_pass2();
            } else {
                if ((kernels::plan770().phase785() || kernels::plan770().trialKey800())) kernels::draft785()={
                    78001u,4u,uintptr_t(this),uintptr_t(device_),uintptr_t(cs_),uintptr_t(blob_),
                    uintptr_t(landing_),uintptr_t(dpend_),uintptr_t(h_meta_),uintptr_t(d_meta_),
                    uintptr_t(d_vxdf_shortlist_),uintptr_t(hot_dev_),uintptr_t(vxdf_shortlist_n()),
                    uintptr_t(launch_n_),uintptr_t(graph_taps_)};
                if (!refresh785(vxdf_t2_exec_,err)) return false;
                if (vxdf_t2_exec_ == nullptr) {
                    cudaGraph_t gr = nullptr;
                    cudaError_t ce = cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal);
                    bool ok = (ce == cudaSuccess) && run_t2_pass2();
                    cudaError_t ee = cudaStreamEndCapture(cs_, &gr);
                    if (ok && ee == cudaSuccess && gr != nullptr) {
                        ce = draftBind746(&vxdf_t2_exec_, gr, 0);
                        cudaGraphDestroy(gr);
                        if (ce == cudaSuccess && vxdf_t2_exec_ != nullptr) cudaGraphUpload(vxdf_t2_exec_, cs_);
                        else vxdf_t2_exec_ = nullptr;
                    } else if (gr != nullptr) {
                        cudaGraphDestroy(gr);
                    }
                    if (vxdf_t2_exec_ == nullptr) {
                        (void) cudaGetLastError();
                        t2_ok = run_t2_pass2();
                    }
                }
                if (t2_ok && vxdf_t2_exec_ != nullptr && replayD746(vxdf_t2_exec_, cs_) != cudaSuccess) {
                    err = std::string("vortex-d t2 pass2 launch: ") + cudaGetErrorString(cudaGetLastError());
                    t2_ok = false;
                }
            }
            fork_ = was_fork;
            if (!t2_ok) return false;
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("vortex-d t2 pass2 sync: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    // Laptop r105 (RI-457 Option B): Parallel Top-2 Branch Tree-16 GPU selector (strictly default-OFF)
    // The gap selector already has mapped top-k rows after draft_finish.
    // With p_fork=0 the legacy selector emitted no leaves but fenced the stream.
    if (!haro::v095::tree_limit() && vxdf_ && vortex_tree2_enabled_ && d_tree2_meta_ != nullptr && h_tree2_meta_ != nullptr && ndraft_ > 0) {
        kernels::df2_vortex_tree2_select_lop3(
            out_tok_, out_prob_,
            out_tok_ + DraftMap::second, reinterpret_cast<const float*>(out_tok_ + DraftMap::prob2),
            ndraft_, vortex_tree2_max_nodes_, vortex_tree2_pfork_,
            d_tree2_meta_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("vortex-d tree2 select sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    log_flush();
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[DraftMap::prob + i] : 0.0f;
    }
    if (timing_) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
    }
    if (df2_fp8_24_active_) {
        kernels::r106::df2_fp8_24_inc_calls(static_cast<uint64_t>(fp8_24_mats_.size()));
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n_new);
    ms_draft += ms_since(t0);
    ++rounds;
    return update_ring.done();
}

bool Dflash2Drafter::build_last_vxdf_tree2(int32_t anchor_tok, int max_nodes, haro::vxdf::VxdfTreeSpec& out) const {
    out = haro::vxdf::VxdfTreeSpec{};
    if (!vxdf_ || !vortex_tree2_enabled_ || h_tree2_meta_ == nullptr || h_out_ == nullptr) return false;
    const volatile int32_t* hm = (const volatile int32_t*) h_tree2_meta_;
    const volatile int32_t* hi = (const volatile int32_t*) h_out_;
    const volatile float* hf = (const volatile float*) h_out_;
    const bool gap_tree=haro::v095::tree_limit()!=0;
    const int spine_len=gap_tree ? std::min(8,int(ndraft_)+1) : std::max(1,std::min(8,(int)hm[3]));
    const int eff_max = std::max(4, std::min(haro::vxdf::kToptMaxNodes, max_nodes));
    const int clamped_spine = std::min(spine_len, eff_max);
    const int raw_leaves = gap_tree ? 0 : std::max(0, std::min(8, (int) hm[1]));
    const int n_leaves = std::min(raw_leaves, eff_max - clamped_spine);

    out.n_nodes = clamped_spine;
    out.spine_len = clamped_spine;
    out.token_id[0] = anchor_tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.ancestor_mask[0] = 1u;
    out.cum_prob[0] = 1.0f;
    out.origin[0] = haro::vxdf::NodeOrigin::Anchor;
    for (int i = 0; i < haro::vxdf::kToptMaxNodes; ++i) out.engram_bucket[i] = -1;

    for (int i = 0; i < clamped_spine - 1; ++i) {
        const int idx = i + 1;
        out.token_id[idx] = hi[i];
        out.parent[idx] = (int8_t) i;
        out.depth[idx] = (uint8_t) idx;
        out.ancestor_mask[idx] = (uint16_t) (out.ancestor_mask[i] | (1u << idx));
        const float p1 = std::clamp(static_cast<float>(hf[DraftMap::prob + i]), 1e-6f, 1.0f);
        out.cum_prob[idx] = out.cum_prob[i] * p1;
        out.origin[idx] = haro::vxdf::NodeOrigin::VortexD;
    }

    if (haro::v095::tree_limit()) {
        // Preserve the spine. Give scarce leaves to reachable low-margin decisions.
        // The original selector also supplies the top-16 IDs. Remasking may change rank 1.
        struct Alt { int slot, tok; float score; };
        Alt alts[14]{};
        int count=0;
        for (int s=0;s+1<clamped_spine;++s) {
            const int primary=out.token_id[s+1];
            const int second=hi[DraftMap::second+s];
            const float p1=hf[DraftMap::prob+s], p2=hf[DraftMap::prob2+s];
            if (!haro::v095::forkable(primary,second,p1,p2,haro::v095::tree_gap())) continue;
            if (second>=n_dvocab_) continue;
            alts[count++]={s,second,out.cum_prob[s]*p2};
            for (int r=0;r<kernels::kDf2TopK;++r) {
                const int idx=s*kernels::kDf2TopK+r;
                const int third=hi[DraftMap::ids+idx];
                if (third<0 || third>=n_dvocab_ || third==primary || third==second) continue;
                const float score=std::exp(hf[DraftMap::logits+idx]/vxdf_cal_temp_-hf[DraftMap::lse+s]);
                if (score>0 && score<=1) alts[count++]={s,third,out.cum_prob[s]*std::min(score,p2)};
                break;
            }
        }
        for (int j=0; j<count && out.n_nodes<eff_max; ++j) {
            int best=j;
            for (int r=j+1;r<count;++r) if (alts[r].score>alts[best].score) best=r;
            std::swap(alts[j],alts[best]);
            const int t=out.n_nodes++, s=alts[j].slot;
            out.token_id[t]=alts[j].tok;
            out.parent[t]=int8_t(s);
            out.depth[t]=uint8_t(s+1);
            out.ancestor_mask[t]=uint16_t(out.ancestor_mask[s]|(1u<<t));
            out.cum_prob[t]=alts[j].score;
            out.origin[t]=out.origin[1];
        }
        return true;
    }
    for (int k = 0; k < n_leaves; ++k) {
        const int slot = (int) hm[8 + k];
        const int32_t ltok = (int32_t) hm[16 + k];
        float lprob = 0.0f;
        const uint32_t lp_bits = (uint32_t) hm[24 + k];
        std::memcpy(&lprob, &lp_bits, sizeof(float));
        if (slot < 0 || slot >= clamped_spine - 1 || ltok < 0 || ltok == out.token_id[slot + 1]) continue;
        const int idx = out.n_nodes++;
        if (idx >= eff_max) { out.n_nodes = eff_max; break; }
        out.token_id[idx] = ltok;
        out.parent[idx] = (int8_t) slot;
        out.depth[idx] = (uint8_t) (slot + 1);
        out.ancestor_mask[idx] = (uint16_t) (((1u << (slot + 1)) - 1u) | (1u << idx));
        out.cum_prob[idx] = out.cum_prob[slot] * std::clamp(lprob, 1e-6f, 1.0f);
        out.origin[idx] = haro::vxdf::NodeOrigin::VortexD;
    }
    return true;
}

void Dflash2Drafter::last_vxdf_branches(int32_t* tok2, float* prob2, float* ent) const {
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = vxdf_ && i < ndraft_;
        if (tok2) tok2[i] = made ? ((const volatile int32_t*) h_out_)[DraftMap::second + i] : 0;
        if (prob2) prob2[i] = made ? ((const volatile float*) h_out_)[DraftMap::prob2 + i] : 0.0f;
        if (ent) ent[i] = made ? ((const volatile float*) h_out_)[DraftMap::entropy + i] : 0.0f;
    }
}

bool Dflash2Drafter::last_vxdf_topk(int32_t* toptok_out, float* topval_out, float* lse_out) const {
    if (!vxdf_ || h_out_ == nullptr) return false;
    const volatile int32_t* hi = (const volatile int32_t*) h_out_;
    const volatile float* hf = (const volatile float*) h_out_;
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        if (lse_out) lse_out[i] = made ? hf[DraftMap::lse + i] : 0.0f;
        for (int k = 0; k < kernels::kDf2TopK; ++k) {
            const int idx = i * kernels::kDf2TopK + k;
            if (toptok_out) toptok_out[idx] = made ? hi[DraftMap::ids + idx] : -1;
            if (topval_out) topval_out[idx] = made ? hf[DraftMap::logits + idx] : -1e30f;
        }
    }
    return true;
}

bool Dflash2Drafter::draft_slots_batched(BatchSlotItem* items, int n_slots, std::string& err) {
    using namespace kernels;
    if (!bound_) { err = "vortex-d: not bound"; return false; }
    if (!items || n_slots < 2 || n_slots > MultiBatch::kMaxSlots) {
        err = "vortex-d: draft_slots_batched n_slots out of range";
        return false;
    }
    v096::SideLease::Guard banks[MultiBatch::kMaxSlots+1];
    auto reserve=[&](int i,Dflash2Drafter* slot) {
        if (!slot) { err="DFlash2 missing slot"; return false; }
        banks[i]=v096::SideLease::Guard(slot->lease_.mu,std::try_to_lock);
        if (!banks[i]) { err="DFlash2 slot busy"; return false; }
        return slot->lease_.idle(err);
    };
    if (!reserve(0,this)) return false;
    for (int j=0;j<n_slots;++j) if (!reserve(j+1,items[j].slot)) return false;
    if (!ensure_multi_batch(err)) return false;

    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    auto* mb = multi_batch_;
    constexpr int kB = MultiBatch::kBlkRows;   // 8 rows/slot
    const int total_B = n_slots * kB;
    const size_t tap_n = taps_.size() * (size_t) N_;
    const int dyn_stride = 4 * (N_ / group_);
    const int dyn_half = 2 * (N_ / group_);

    int ctx_off[MultiBatch::kMaxSlots] = {};
    int head_off[MultiBatch::kMaxSlots] = {};
    int total_ctx = 0;
    int total_head = 0;
    bool any_log = false;

    int32_t* h_pos_ctx = mb->h_int_stage;
    int32_t* h_pos_blk = mb->h_int_stage + MultiBatch::kMaxCtx;
    int32_t* h_tok_blk = h_pos_blk + MultiBatch::kMaxB;
    int32_t* h_smeta = h_tok_blk + MultiBatch::kMaxB;

    for (int s = 0; s < n_slots; ++s) {
        BatchSlotItem& it = items[s];
        if (!it.slot || !it.taps_dev || it.n_new < 1 || it.n_new > kB || it.n_drafts < 1 || it.n_drafts >= kB) {
            err = "vortex-d: invalid BatchSlotItem";
            return false;
        }
        if (!it.slot->context_wait(err)) return false;
        if (hot_dev_ && (!it.slot->hot_dev_ || it.slot->hot_.cap!=hot_.cap ||
                         !it.slot->note_anchor(it.anchor,err))) {
            if (err.empty()) err="inconsistent batched draft shortlist";
            return false;
        }
        if (total_ctx + it.n_new > MultiBatch::kMaxCtx || total_head + it.n_drafts > MultiBatch::kMaxHead) {
            err = "vortex-d: batch exceeds MultiBatch capacity";
            return false;
        }
        ctx_off[s] = total_ctx;
        for (int i = 0; i < it.n_new; ++i) h_pos_ctx[total_ctx + i] = (int32_t) (it.pos0 + i);
        total_ctx += it.n_new;

        const int64_t anchor_pos = it.pos0 + it.n_new;
        for (int i = 0; i < kB; ++i) {
            h_pos_blk[s * kB + i] = (int32_t) (anchor_pos + i);
            h_tok_blk[s * kB + i] = (i == 0) ? it.anchor : mask_token_;
        }
        h_smeta[s * 4 + 0] = it.anchor;
        h_smeta[s * 4 + 1] = (int32_t) anchor_pos;
        h_smeta[s * 4 + 2] = it.slot->epoch_;
        h_smeta[s * 4 + 3] = 0;

        head_off[s] = total_head;
        total_head += it.n_drafts;
        any_log = any_log || it.slot->log_on_;
    }

    // The graph key includes slot addresses and proposal counts. Per-slot
    // maps cannot be pooled across requests. Scratch belongs to this stream.
    auto batch_indexed = [&](int s,bool retry) {
        const int off=head_off[s], n=items[s].n_drafts;
        const int nr=retry ? vxdf_shortlist_n_ : items[s].slot->vxdf_shortlist_n();
        const int32_t* map=retry ? d_vxdf_shortlist_ : items[s].slot->hot_dev_;
        const auto* x=mb->xq_head+size_t(off)*native_q8_1_bytes(N_,1);
        if (haro::v095::interleave_head(head_type_,n)) native_q8_1_interleave(x,mb->xil_head,N_,n,cs_);
        native_mmvq_indexed(head_type_,head_w_,x,mb->xil_head,map,mb->logits_head,N_,nr,n,cs_);
        haro::v095::trace(retry?"df2_batch_retry_base":"df2_batch_shortlist_q6",nr,n);
        df2_topk(mb->logits_head,nr,map,n,mb->topscratch,mb->topval,mb->toptok,cs_);
        df2_vxdf_full_lse(mb->logits_head,nr,n,vxdf_cal_temp_,mb->lse_parts,cs_);
        df2_vxdf_select(mb->fn_head+size_t(off)*N_,mb->topval,mb->toptok,
                        f32("entropy_fc1.weight"),f32("entropy_fc2.weight"),f32("entropy_fc2.bias"),
                        vxdf_cal_temp_,n,N_,mb->out_tok+off,mb->out_prob+off,nullptr,nullptr,nullptr,cs_,mb->lse_parts);
    };

    try {
        // 1. Async upload metadata & pack context taps from each slot's landing buffer
        cudaMemcpyAsync(mb->pos_ctx, h_pos_ctx, (size_t) total_ctx * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
        cudaMemcpyAsync(mb->pos_blk, h_pos_blk, (size_t) total_B * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
        cudaMemcpyAsync(mb->tok_blk, h_tok_blk, (size_t) total_B * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
        cudaMemcpyAsync(mb->slot_meta, h_smeta, (size_t) n_slots * 4 * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
        for (int s = 0; s < n_slots; ++s) {
            cudaMemcpyAsync(mb->taps_all + (size_t) ctx_off[s] * tap_n, items[s].taps_dev,
                            (size_t) items[s].n_new * tap_n * sizeof(float), cudaMemcpyDeviceToDevice, cs_);
        }

        // 2. Batched Context Update (ONE fc + ONE k_proj/v_proj per layer across ALL slots!)
        df2_rope_table_inv(mb->pos_ctx, total_ctx, rope_inv_, mb->rt_ctx, cs_);
        df2_quant_rows(mb->taps_all, (int) tap_n, total_ctx, mb->xqc, mb->xdc, cs_);
        gemm({"fc.weight"}, {mb->fcy}, total_ctx, cs_, mb->xqc, mb->xdc);
        df2_rms_quant(mb->fcy, f32("hidden_norm.weight"), nullptr, total_ctx, N_, eps_, mb->xqc, mb->xdc, cs_);
        if (any_log) {
            cudaMemcpyAsync(mb->h_logq, mb->xqc, (size_t) total_ctx * (size_t) N_, cudaMemcpyDeviceToHost, cs_);
            cudaMemcpyAsync(mb->h_logd, mb->xdc, (size_t) total_ctx * (size_t) (N_ / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs_);
        }
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {mb->kc, mb->vc}, total_ctx, cs_, mb->xqc, mb->xdc);
            const float* kn = f32(p + "self_attn.k_norm.weight");
            for (int s = 0; s < n_slots; ++s) {
                const int off = ctx_off[s];
                Dflash2Drafter* sl = items[s].slot;
                df2_kv_ring(mb->kc + (size_t) off * (size_t) NKV_ * (size_t) HD_,
                            mb->vc + (size_t) off * (size_t) NKV_ * (size_t) HD_,
                            kn, mb->pos_ctx + off, mb->rt_ctx + (size_t) off * 128u,
                            sl->kring_[l], sl->vring_[l], kRing, items[s].n_new, NKV_, eps_, cs_,
                            sl->tag_, mb->slot_meta + s * 4 + 2, sl->kv_ring_fp16_);
            }
        }

        // 3 & 4. Batched Block Forward Pass + Draft Head + Candidate Selector (CUDA-graph captured per slot layout!)
        if (kernels::policy746().profile) kernels::eager790(false);
        static const bool use_mb_graph = [] {
            const char* e = std::getenv("HARO_BATCH_DF2_GRAPH");
            return !(e != nullptr && e[0] == '0');
        }();
        static const int causal_env = [] { const char* e = std::getenv("HARO_DF2_CAUSAL"); return (e && e[0]) ? std::atoi(e) : -1; }();
        const bool use_causal = (causal_env >= 0) ? (causal_env != 0) : causal_;

        auto record_block_and_head = [&]() {
            df2_rope_table_inv(mb->pos_blk, total_B, rope_inv_, mb->rt_blk, cs_);
            embed_(mb->tok_blk, total_B, mb->h, cs_);
            if (vxdf_) df2_add_slot_embed(mb->h, f32("slot_embed"), total_B, vxdf_block_sz_, N_, cs_);
            df2_rms_quant(mb->h, f32("layers.0.input_layernorm.weight"), mb->xn, total_B, N_, eps_, mb->xqp, mb->xdp, cs_);

            for (int l = 0; l < L_; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                const float* base_a = f32(p + "attention_conv.base_kernel");
                const float* base_m = f32(p + "mlp_conv.base_kernel");
                const std::string akp = p + "attention_conv.kernel_projection.weight";
                const std::string mkp = p + "mlp_conv.kernel_projection.weight";
                const std::string qp = p + "self_attn.q_proj.weight";
                const std::string kp = p + "self_attn.k_proj.weight";
                const std::string vp = p + "self_attn.v_proj.weight";
                const std::string op = p + "self_attn.o_proj.weight";
                const std::string gp = p + "mlp.gate_proj.weight";
                const std::string up = p + "mlp.up_proj.weight";
                const std::string dp = p + "mlp.down_proj.weight";

                gemm({akp.c_str()}, {mb->dyn}, total_B, cs_, mb->xqp, mb->xdp);
                for (int s = 0; s < n_slots; ++s) {
                    df2_conv_quant(mb->xn + (size_t) s * kB * N_, mb->dyn + (size_t) s * kB * dyn_stride, dyn_stride,
                                   base_a, kB, N_, group_,
                                   mb->xqp + (size_t) s * kB * N_, mb->xdp + (size_t) s * kB * (N_ / 32), cs_);
                }
                gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {mb->q, mb->k, mb->v}, total_B, cs_, mb->xqp, mb->xdp);
                df2_norm_rope_qk(mb->q, mb->k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                 mb->rt_blk, mb->qn, mb->kblk, total_B, NH_, NKV_, eps_, cs_);
            bool ran812=false;
            if (haro::w9::policy().draft) {
                kernels::Table812 table812{};
                static_assert(MultiBatch::kMaxSlots==sizeof(table812.slot)/sizeof(table812.slot[0]),
                              "HW_INVARIANT: one bank of inline draft descriptors");
                bool same812=n_slots>=2 && n_slots<=MultiBatch::kMaxSlots && HD_==128 && kB==8;
                for (int i=0;i<n_slots && same812;++i) {
                    const auto* sl=items[i].slot;
                    same812=sl && sl->device_==device_ && sl->L_==L_ && sl->NH_==NH_ && sl->NKV_==NKV_ &&
                        sl->HD_==HD_ && sl->window_==window_ && sl->kv_ring_fp16_==kv_ring_fp16_;
                    if (!same812) break;
                    const size_t qbase=size_t(i)*kB*NH_*HD_,kbase=size_t(i)*kB*NKV_*HD_;
                    table812.slot[i]={mb->qn+qbase,sl->kring_[l],sl->vring_[l],mb->kblk+kbase,mb->v+kbase,
                        mb->slot_meta+i*4+1,sl->part_,reinterpret_cast<int8_t*>(mb->xqp+qbase),
                        mb->xdp+qbase/32,sl->tag_,mb->slot_meta+i*4+2,sl,
                        kRing,window_,NH_,NKV_,kB,int(use_causal),int(sl->kv_ring_fp16_),i};
                }
                ran812=same812 && kernels::df2_slots812(table812,n_slots,cs_);
                haro::w9::witness(haro::w9::Draft,n_slots,cs_,ran812);
            }
            if (!ran812) {
                for (int s = 0; s < n_slots; ++s) {
                    Dflash2Drafter* sl = items[s].slot;
                    df2_attention(mb->qn + (size_t) s * kB * NH_ * HD_, sl->kring_[l], sl->vring_[l],
                                  mb->kblk + (size_t) s * kB * NKV_ * HD_, mb->v + (size_t) s * kB * NKV_ * HD_,
                                  mb->slot_meta + s * 4 + 1, kRing, window_, sl->part_,
                                  mb->xqp + (size_t) s * kB * NH_ * HD_, mb->xdp + (size_t) s * kB * (NH_ * HD_ / 32),
                                  cs_, sl->tag_, mb->slot_meta + s * 4 + 2, NH_, NKV_, use_causal, kB, sl->kv_ring_fp16_);
                }
            }
                gemm({op.c_str()}, {mb->o}, total_B, cs_, mb->xqp, mb->xdp);
                const float* post_norm = f32(p + "post_attention_layernorm.weight");
                for (int s = 0; s < n_slots; ++s) {
                    df2_conv_rms_quant(mb->o + (size_t) s * kB * N_, mb->dyn + (size_t) s * kB * dyn_stride + dyn_half,
                                       dyn_stride, base_a + 2 * N_, mb->h + (size_t) s * kB * N_, post_norm,
                                       mb->xn + (size_t) s * kB * N_, kB, N_, group_, eps_,
                                       mb->xqp + (size_t) s * kB * N_, mb->xdp + (size_t) s * kB * (N_ / 32), cs_);
                }
                gemm({mkp.c_str()}, {mb->dyn}, total_B, cs_, mb->xqp, mb->xdp);
                for (int s = 0; s < n_slots; ++s) {
                    df2_conv_quant(mb->xn + (size_t) s * kB * N_, mb->dyn + (size_t) s * kB * dyn_stride, dyn_stride,
                                   base_m, kB, N_, group_,
                                   mb->xqp + (size_t) s * kB * N_, mb->xdp + (size_t) s * kB * (N_ / 32), cs_);
                }
                gemm({gp.c_str(), up.c_str()}, {mb->gate, mb->up}, total_B, cs_, mb->xqp, mb->xdp);
                df2_swiglu_quant(mb->gate, mb->up, total_B, I_, mb->xqp, mb->xdp, cs_);
                gemm({dp.c_str()}, {mb->mlp}, total_B, cs_, mb->xqp, mb->xdp);
                const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
                const float* ng = f32(next_gamma);
                float* dst_xn = (l + 1 < L_) ? mb->xn : mb->fn;
                for (int s = 0; s < n_slots; ++s) {
                    df2_conv_rms_quant(mb->mlp + (size_t) s * kB * N_, mb->dyn + (size_t) s * kB * dyn_stride + dyn_half,
                                       dyn_stride, base_m + 2 * N_, mb->h + (size_t) s * kB * N_, ng,
                                       dst_xn + (size_t) s * kB * N_, kB, N_, group_, eps_,
                                       mb->xqp + (size_t) s * kB * N_, mb->xdp + (size_t) s * kB * (N_ / 32), cs_);
                }
            }

            // 4. Batched Draft Head & Candidate Selector (ONLY total_head <= 16 rows -> 1x draft head weight read!)
            for (int s = 0; s < n_slots; ++s) {
                cudaMemcpyAsync(mb->fn_head + (size_t) head_off[s] * (size_t) N_,
                                mb->fn + (size_t) (s * kB + 1) * (size_t) N_,
                                (size_t) items[s].n_drafts * (size_t) N_ * sizeof(float),
                                cudaMemcpyDeviceToDevice, cs_);
            }
            native_quantize_q8_1(mb->fn_head, mb->xq_head, N_, total_head, cs_);
            if (hot_dev_) {
                for (int s=0;s<n_slots;++s) batch_indexed(s,false);
            } else if (vxdf_ && vxdf_shortlist_n_ > 0 && d_vxdf_shortlist_ != nullptr) {
                if (head_type_ == 14 && total_head > 1 && total_head <= 8) {
                    native_q8_1_interleave(mb->xq_head, mb->xil_head, N_, total_head, cs_);
                }
                native_mmvq_indexed(head_type_, head_w_, mb->xq_head, mb->xil_head, d_vxdf_shortlist_,
                                    mb->logits_head, N_, vxdf_shortlist_n_, total_head, cs_);
                df2_topk(mb->logits_head, vxdf_shortlist_n_, d_vxdf_shortlist_, total_head, mb->topscratch, mb->topval, mb->toptok, cs_);
                df2_vxdf_full_lse(mb->logits_head, vxdf_shortlist_n_, total_head, vxdf_cal_temp_, mb->lse_parts, cs_);
                df2_vxdf_select(mb->fn_head, mb->topval, mb->toptok,
                                f32("entropy_fc1.weight"), f32("entropy_fc2.weight"), f32("entropy_fc2.bias"),
                                vxdf_cal_temp_, total_head, N_,
                                mb->out_tok, mb->out_prob, nullptr, nullptr, nullptr, cs_, mb->lse_parts);
            } else {
                native_mmvq(head_type_, head_w_, mb->xq_head, mb->logits_head, N_, (int) n_dvocab_, total_head, cs_);
                df2_topk(mb->logits_head, (int) n_dvocab_, dvocab_, total_head, mb->topscratch, mb->topval, mb->toptok, cs_);
                if (vxdf_) {
                    df2_vxdf_full_lse(mb->logits_head, (int) n_dvocab_, total_head, vxdf_cal_temp_, mb->lse_parts, cs_);
                    df2_vxdf_select(mb->fn_head, mb->topval, mb->toptok,
                                    f32("entropy_fc1.weight"), f32("entropy_fc2.weight"), f32("entropy_fc2.bias"),
                                    vxdf_cal_temp_, total_head, N_,
                                    mb->out_tok, mb->out_prob, nullptr, nullptr, nullptr, cs_, mb->lse_parts);
                } else {
                    df2_quant_rows(mb->fn_head, N_, total_head, mb->xqp, mb->xdp, cs_);
                    gemm({"candidate_selector.hidden_projection.weight"}, {mb->hsel_head}, total_head, cs_, mb->xqp, mb->xdp);
                    const auto& pred_t = find("candidate_selector.predecessor_codebook");
                    const auto& succ_t = find("candidate_selector.successor_codebook");
                    const uint16_t* pred_cb = reinterpret_cast<const uint16_t*>(blob_ + pred_t.off);
                    const uint16_t* succ_cb = reinterpret_cast<const uint16_t*>(blob_ + succ_t.off);
                    const bool cb_q4 = (pred_t.dtype == "q4_0");
                    for (int s = 0; s < n_slots; ++s) {
                        const int hoff = head_off[s];
                        df2_select(mb->hsel_head + (size_t) hoff * (size_t) rank_,
                                   mb->topval + (size_t) hoff * kernels::kDf2TopK,
                                   mb->toptok + (size_t) hoff * kernels::kDf2TopK,
                                   pred_cb, succ_cb, rank_, items[s].n_drafts,
                                   mb->slot_meta + s * 4 + 0,
                                   mb->out_tok + hoff, mb->out_prob + hoff, cs_, cb_q4);
                    }
                }
            }
            cudaMemcpyAsync(mb->h_out_tok, mb->out_tok, (size_t) total_head * sizeof(int32_t), cudaMemcpyDeviceToHost, cs_);
            cudaMemcpyAsync(mb->h_out_prob, mb->out_prob, (size_t) total_head * sizeof(float), cudaMemcpyDeviceToHost, cs_);
        };

        if (use_mb_graph && prof_ == nullptr) {
        if ((kernels::plan770().phase785() || kernels::plan770().trialKey800())) {
            // Window tokens/positions and context row counts are uploaded through slot_meta.
            // Only the live binding/shape belongs in the graph identity.
            auto& desc=kernels::draft785();
            desc={78001u,5u,uintptr_t(this),uintptr_t(device_),uintptr_t(cs_),uintptr_t(mb),
                  uintptr_t(mb->slot_meta),uintptr_t(mb->taps_all),uintptr_t(mb->h_int_stage),
                  uintptr_t(blob_),uintptr_t(d_vxdf_shortlist_),uintptr_t(n_slots)};
            for (int j=0;j<n_slots;++j) {
                const auto& item=items[j];
                const auto* sl=item.slot;
                desc.insert(desc.end(),{uintptr_t(sl),uintptr_t(item.n_drafts),uintptr_t(item.taps_dev),
                    uintptr_t(sl->landing_),uintptr_t(sl->dpend_),uintptr_t(sl->d_vxdf_shortlist_),
                    uintptr_t(sl->hot_dev_),uintptr_t(sl->vxdf_shortlist_n()),uintptr_t(sl->tag_)});
            }
        }
            int hit = -1;
            int victim = 0;
            uint64_t best_lru = UINT64_MAX;
            for (int i = 0; i < MultiBatch::kMaxGraphs; ++i) {
                const auto& ge = mb->graphs[i];
                if (ge.exec != nullptr && ge.n_slots == n_slots) {
                    bool match = !haro::w9::policy().draft || ge.binding812==[&] {
                std::vector<uintptr_t> key{81201u,uintptr_t(haro::w9::policy().generation),
                    uintptr_t(haro::w9::policy().stream_key),uintptr_t(this),uintptr_t(device_),
                    uintptr_t(cs_),uintptr_t(blob_),uintptr_t(head_w_),uintptr_t(rope_inv_),uintptr_t(mb),
                    uintptr_t(mb->slot_meta),uintptr_t(mb->h_int_stage),uintptr_t(mb->qn),uintptr_t(mb->kblk),
                    uintptr_t(mb->v),uintptr_t(mb->xqp),uintptr_t(mb->xdp),uintptr_t(mb->tok_blk),
                    uintptr_t(mb->pos_blk),uintptr_t(mb->rt_blk),uintptr_t(mb->taps_all),uintptr_t(total_B),
                    uintptr_t(NH_),uintptr_t(NKV_),uintptr_t(HD_),uintptr_t(L_),uintptr_t(window_),
                    uintptr_t(kB),uintptr_t(kRing),uintptr_t(use_causal),uintptr_t(kv_ring_fp16_),
                    uintptr_t(n_slots),uintptr_t(use_mb_graph),uintptr_t(head_type_),uintptr_t(hot_dev_),
                    uintptr_t(d_vxdf_shortlist_),uintptr_t(vxdf_shortlist_n_)};
                for (int j=0;j<n_slots;++j) {
                    const auto* sl=items[j].slot;
                    key.insert(key.end(),{uintptr_t(sl),uintptr_t(j),uintptr_t(items[j].n_drafts),
                        uintptr_t(items[j].taps_dev),uintptr_t(sl->part_),uintptr_t(sl->tag_),
                        uintptr_t(sl->kv_ring_fp16_),uintptr_t(sl->hot_dev_),uintptr_t(sl->device_),
                        uintptr_t(sl->landing_),uintptr_t(sl->dpend_),uintptr_t(sl->vxdf_shortlist_n()),
                        uintptr_t(sl->d_vxdf_shortlist_),uintptr_t(sl->epoch_),uintptr_t(sl->window_),
                        uintptr_t(sl->L_),uintptr_t(sl->NH_),uintptr_t(sl->NKV_),uintptr_t(sl->HD_)});
                    for(int layer=0;layer<sl->L_;++layer) {
                        key.push_back(uintptr_t(sl->kring_[layer]));
                        key.push_back(uintptr_t(sl->vring_[layer]));
                    }
                }
                return key;
            }();
                    for (int s = 0; s < n_slots; ++s) {
                        if (ge.slots[s] != items[s].slot || ge.ndrafts[s] != (uint8_t) items[s].n_drafts) {
                            match = false;
                            break;
                        }
                    }
                    if (match && !refresh785(mb->graphs[i].exec,err)) return false;
                if (match && ge.exec) { hit = i; break; }
                }
                if (ge.exec == nullptr && best_lru != 0) {
                    victim = i;
                    best_lru = 0;
                } else if (ge.lru < best_lru) {
                    victim = i;
                    best_lru = ge.lru;
                }
            }
            if (hit < 0) {
                // Capture Part B once for this (n_slots, slots[], ndrafts[]) layout
                cudaStreamSynchronize(cs_);
                cudaGraph_t gr = nullptr;
                cudaError_t ce = cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    record_block_and_head();
                    ce = cudaStreamEndCapture(cs_, &gr);
                }
                cudaGraphExec_t ex = nullptr;
                if (ce == cudaSuccess && gr != nullptr) {
                    ce = draftBind746(&ex, gr, 0);
                    cudaGraphDestroy(gr);
                } else if (gr != nullptr) {
                    cudaGraphDestroy(gr);
                }
                if (ce == cudaSuccess && ex != nullptr) {
                    cudaGraphUpload(ex, cs_);
                    auto& dst_e = mb->graphs[victim];
                    if (dst_e.exec) destroyD746(dst_e.exec);
                    if (haro::w9::policy().draft) dst_e.binding812=[&] {
                std::vector<uintptr_t> key{81201u,uintptr_t(haro::w9::policy().generation),
                    uintptr_t(haro::w9::policy().stream_key),uintptr_t(this),uintptr_t(device_),
                    uintptr_t(cs_),uintptr_t(blob_),uintptr_t(head_w_),uintptr_t(rope_inv_),uintptr_t(mb),
                    uintptr_t(mb->slot_meta),uintptr_t(mb->h_int_stage),uintptr_t(mb->qn),uintptr_t(mb->kblk),
                    uintptr_t(mb->v),uintptr_t(mb->xqp),uintptr_t(mb->xdp),uintptr_t(mb->tok_blk),
                    uintptr_t(mb->pos_blk),uintptr_t(mb->rt_blk),uintptr_t(mb->taps_all),uintptr_t(total_B),
                    uintptr_t(NH_),uintptr_t(NKV_),uintptr_t(HD_),uintptr_t(L_),uintptr_t(window_),
                    uintptr_t(kB),uintptr_t(kRing),uintptr_t(use_causal),uintptr_t(kv_ring_fp16_),
                    uintptr_t(n_slots),uintptr_t(use_mb_graph),uintptr_t(head_type_),uintptr_t(hot_dev_),
                    uintptr_t(d_vxdf_shortlist_),uintptr_t(vxdf_shortlist_n_)};
                for (int j=0;j<n_slots;++j) {
                    const auto* sl=items[j].slot;
                    key.insert(key.end(),{uintptr_t(sl),uintptr_t(j),uintptr_t(items[j].n_drafts),
                        uintptr_t(items[j].taps_dev),uintptr_t(sl->part_),uintptr_t(sl->tag_),
                        uintptr_t(sl->kv_ring_fp16_),uintptr_t(sl->hot_dev_),uintptr_t(sl->device_),
                        uintptr_t(sl->landing_),uintptr_t(sl->dpend_),uintptr_t(sl->vxdf_shortlist_n()),
                        uintptr_t(sl->d_vxdf_shortlist_),uintptr_t(sl->epoch_),uintptr_t(sl->window_),
                        uintptr_t(sl->L_),uintptr_t(sl->NH_),uintptr_t(sl->NKV_),uintptr_t(sl->HD_)});
                    for(int layer=0;layer<sl->L_;++layer) {
                        key.push_back(uintptr_t(sl->kring_[layer]));
                        key.push_back(uintptr_t(sl->vring_[layer]));
                    }
                }
                return key;
            }();
                dst_e.n_slots = n_slots;
                    for (int s = 0; s < n_slots && s < MultiBatch::kMaxSlots; ++s) {
                        dst_e.slots[s] = items[s].slot;
                        dst_e.ndrafts[s] = (uint8_t) items[s].n_drafts;
                    }
                    dst_e.exec = ex;
                    hit = victim;
                } else {
                    (void) cudaGetLastError();
            if (kernels::policy746().profile) kernels::eager790(true);
                    record_block_and_head();
                }
            }
            if (hit >= 0) {
                mb->graphs[hit].lru = ++mb->graph_tick;
                if (replayD746(mb->graphs[hit].exec, cs_) != cudaSuccess) {
                    err = std::string("dflash2 batched graph launch: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
        } else {
            if (kernels::policy746().profile) kernels::eager790(true);
            record_block_and_head();
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2 batched draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    if (hot_dev_) {
        // The batched logits buffer is sized to the original shortlist.
        // A retry uses exactly that table, never a full-vocabulary write.
        bool again=false;
        try {
            for (int s=0;s<n_slots;++s) {
                const int j=head_off[s];
                ++vxdf_shortlist_steps_;
                if (!haro::v095::draft_retry(mb->h_out_tok[j],int(n_dvocab_),
                                             mb->h_out_prob[j],vxdf_fallback_prob_)) continue;
                ++vxdf_fallback_steps_;
                again=true;
            if (kernels::policy746().profile) kernels::eager790(true);
                batch_indexed(s,true);
            }
        } catch (const std::exception& e) {
            err=e.what();
            return false;
        }
        if (again && (cudaMemcpyAsync(mb->h_out_tok,mb->out_tok,total_head*sizeof(int32_t),
                                      cudaMemcpyDeviceToHost,cs_)!=cudaSuccess ||
                      cudaMemcpyAsync(mb->h_out_prob,mb->out_prob,total_head*sizeof(float),
                                      cudaMemcpyDeviceToHost,cs_)!=cudaSuccess ||
                      cudaStreamSynchronize(cs_)!=cudaSuccess)) {
            err="batched draft retry failed";
            return false;
        }
    }

    // 5. Commit ring shadow, ring log, and write drafts/probs back to each slot
    const size_t n_sc = (size_t) (N_ / 32);
    for (int s = 0; s < n_slots; ++s) {
        BatchSlotItem& it = items[s];
        Dflash2Drafter* sl = it.slot;
        const int coff = ctx_off[s];
        for (int i = 0; i < it.n_new; ++i) {
            const int64_t p = it.pos0 + i;
            sl->slot_pos_[(size_t) (p % kRing)] = ((int64_t) sl->epoch_ << 32) | p;
            if (sl->log_on_) {
                LogChunk& ch = sl->cur_.writable((size_t) (p / kLogChunk), N_);
                const size_t r = (size_t) (p % kLogChunk);
                std::memcpy(&ch.q[r * (size_t) N_], mb->h_logq + (size_t) (coff + i) * (size_t) N_, (size_t) N_);
                std::memcpy(&ch.d[r * n_sc], mb->h_logd + (size_t) (coff + i) * n_sc, n_sc * sizeof(float));
                ch.ok[r] = 1;
            }
        }
        sl->have_ctx_ = std::max<int64_t>(sl->have_ctx_, it.pos0 + it.n_new);
        sl->ring_hi_ = std::max<int64_t>(sl->ring_hi_, it.pos0 + it.n_new);
        const int hoff = head_off[s];
        for (int j = 0; j < it.n_drafts; ++j) {
            if (it.out_drafts) it.out_drafts[j] = mb->h_out_tok[hoff + j];
            if (it.out_probs) it.out_probs[j] = mb->h_out_prob[hoff + j];
        }
        ++sl->rounds;
    }
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "vortex-d: debug ring sync"; return false; }
    if (kv_ring_fp16_) {
        auto f16_to_f32 = [](uint16_t h) -> float {
            const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
            uint32_t e = (h >> 10) & 0x1fu, m = h & 0x03ffu;
            uint32_t bits = 0;
            if (e == 0) {
                if (m == 0) bits = s;
                else {
                    e = 113;
                    while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                    m &= 0x03ffu;
                    bits = s | (e << 23) | (m << 13);
                }
            } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
            else bits = s | ((e + 112) << 23) | (m << 13);
            float f;
            std::memcpy(&f, &bits, 4);
            return f;
        };
        std::vector<uint16_t> tmp(per);
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(tmp.data(), kring_[l], per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "vortex-d: debug ring copy"; return false; }
            for (size_t i = 0; i < per; ++i) kv[((size_t) l * 2) * per + i] = f16_to_f32(tmp[i]);
            if (cudaMemcpy(tmp.data(), vring_[l], per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "vortex-d: debug ring copy"; return false; }
            for (size_t i = 0; i < per; ++i) kv[((size_t) l * 2 + 1) * per + i] = f16_to_f32(tmp[i]);
        }
    } else {
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "vortex-d: debug ring copy"; return false; }
        }
    }
    if (cudaMemcpy(tags.data(), tag_, (size_t) kRing * 8, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "vortex-d: debug tag copy"; return false; }
    return true;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
    auto lease_guard=lease_.lock();
    if (!lease_.idle(err)) return false;
    rows.resize((size_t) kRows * (size_t) N_);
    if (cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "vortex-d: debug copy"; return false; }
    return true;
}

}  // namespace haro::core

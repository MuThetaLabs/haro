// Part B (D2): MoE expert kernel bandwidth bench on the real MIH overlay.
//
// Opens the .mih overlay exactly as the server does (MihRuntime, real per-layer dispatch descriptors and expert
// addresses), builds verify-window routing for T tokens with D distinct experts per layer (the measured D(T):
// 8 / 13.53 / 21.77 / 33.65 / 48.89 at T = 1 / 2 / 4 / 8 / 16), runs the 40-layer grouped expert pass as one CUDA graph
// and reports ms per pass and GB/s (bytes = distinct experts x (base + active residual expert bytes) per layer).
//
// --impl ref : the engine's current path (mih_expert_grouped_cuda)
// --impl v2  : the grouped/persistent path (mih_expert_grouped_v2_cuda)
// --check    : run both on the same inputs and compare every layer's output bit for bit (and report max |diff|).
// --stream   : also time a calibration pass that reads exactly the same expert bytes with plain 16-byte loads and no
//              decode (tests/core/haro_moe_bw_stream.cu): the practical read ceiling of these slabs under the power cap.
//
// Usage: haro-moe-bw-bench --mih PATH [--tier base|res2lm] [--t 1,2,4,8,16] [--reps 50] [--impl ref|v2|both]
//                          [--check] [--json OUT] [--seed N]
#include "haro/core/geometry.hpp"
#include "haro/core/mih_runtime.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <time.h>
#include <chrono>
#include <thread>

using haro::kernels::mih::MihLayerDispatch;

int haro_moe_bw_stream_read(const unsigned long long* d_seg_ptr, const uint32_t* d_seg_n16, int n_seg,
                            unsigned long long* d_sink, int blocks_per_seg, cudaStream_t s);

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(3);
    }
}

std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> v;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        if (q > p) v.push_back(std::atoi(s.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return v;
}

// distinct experts per layer measured in (HARO_ROUTE_STATS, B=1 Daily, prompts); wider T interpolated
double measured_d(int t) {
    switch (t) {
        case 1: return 8.0;
        case 2: return 13.53;
        case 4: return 21.77;
        case 8: return 33.65;
        case 16: return 48.89;
        default: return std::min(256.0, 8.0 * std::pow((double) t, 0.66));
    }
}

struct LayerRoute {
    std::vector<int32_t> grp_start;   // n_groups + 1
    std::vector<int32_t> ent_dst, ent_tok;
    std::vector<unsigned long long> grp_ptr;
    std::vector<int> exp_id;          // expert index of each group (stream calibration: residual slab address)
    int n_groups = 0;
};

// T tokens x 8 distinct experts each, D distinct in the union (D rounded per layer so the mean matches measured_d).
// Expert address exactly as the server builds it: base + slot_off[l*E+e] when the runtime publishes slot offsets,
// else base + (l*E+e) * blob (the 100%-resident identity residency table with a contiguous base slab).
LayerRoute make_route(std::mt19937& rng, int t, int d_target, int n_exp, int k, const uint8_t* base, const uint64_t* offs,
                      uint64_t blob, int64_t layer) {
    d_target = std::max(k, std::min(d_target, std::min(n_exp, t * k)));
    std::vector<int> all(n_exp);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<int> pool(all.begin(), all.begin() + d_target);
    // every expert of the pool is used at least once: token t's 8 experts walk the pool round-robin from a random start
    std::vector<std::vector<int>> tok_exp(t);
    int cursor = 0;
    for (int ti = 0; ti < t; ++ti) {
        std::vector<int> pick;
        // first take unused pool members in order, then random distinct ones
        while ((int) pick.size() < k && cursor < d_target) pick.push_back(pool[cursor++]);
        while ((int) pick.size() < k) {
            const int e = pool[rng() % d_target];
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        tok_exp[ti] = pick;
    }
    // CSR by expert, entries sorted by token (the verify plan's order: group by expert, tokens ascending)
    std::vector<int> experts(pool.begin(), pool.end());
    std::sort(experts.begin(), experts.end());
    LayerRoute r;
    int dst = 0;
    std::vector<int> ent_slot(t * k, -1);
    for (int e : experts) {
        std::vector<int> toks;
        for (int ti = 0; ti < t; ++ti)
            if (std::find(tok_exp[ti].begin(), tok_exp[ti].end(), e) != tok_exp[ti].end()) toks.push_back(ti);
        if (toks.empty()) continue;
        r.grp_start.push_back((int32_t) r.ent_tok.size());
        for (int ti : toks) {
            r.ent_tok.push_back(ti);
            r.ent_dst.push_back(dst++);
        }
        const size_t slot = (size_t) layer * n_exp + e;
        const uint64_t off = offs != nullptr ? offs[slot] : (uint64_t) slot * blob;
        r.grp_ptr.push_back((unsigned long long) (uintptr_t) (base + off));
        r.exp_id.push_back(e);
    }
    r.n_groups = (int) r.grp_ptr.size();
    r.grp_start.push_back((int32_t) r.ent_tok.size());
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mih_path, tier_s = "res2lm", json_out, impl = "both";
    std::vector<int> ts = {1, 2, 4, 8, 16};
    int reps = 50;
    bool check = false;
    bool stream = false;
    int stream_blocks = 32;   // blocks per slab for the --stream calibration
    unsigned seed = 4950;
    std::string trace_ctl;   // CUPTI tracer control file: removed at the end so the tracer flushes before exit
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--mih") mih_path = nx();
        else if (a == "--tier") tier_s = nx();
        else if (a == "--t") ts = parse_ints(nx());
        else if (a == "--reps") reps = std::atoi(nx().c_str());
        else if (a == "--impl") impl = nx();
        else if (a == "--check") check = true;
        else if (a == "--stream") stream = true;
        else if (a == "--stream-blocks") stream_blocks = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--json") json_out = nx();
        else if (a == "--seed") seed = (unsigned) std::atoi(nx().c_str());
        else if (a == "--trace-ctl") trace_ctl = nx();
    }
    if (mih_path.empty()) {
        std::fprintf(stderr, "usage: haro-moe-bw-bench --mih PATH [--tier base|res2lm] [--t 1,2,4,8,16] [--reps N] "
                             "[--impl ref|v2|both] [--check] [--stream [--stream-blocks N]] [--json OUT]\n");
        return 2;
    }
    uint32_t tier = haro::artifact::kMihTierBase;
    if (!haro::artifact::mih_parse_tier(tier_s, tier)) {
        std::fprintf(stderr, "bad --tier %s\n", tier_s.c_str());
        return 2;
    }

    // Qwen4-35B-A3B trunk shape (the MIH header is checked against it by open())
    haro::core::ModelGeometry g{};
    g.n_layers = 40;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_embd = 2048;
    g.n_ff = 512;

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    haro::core::MihRuntime rt;
    std::string err;
    if (!rt.open(mih_path, tier, 1024, g, err, false, nullptr, 1024)) {
        std::fprintf(stderr, "MIH open failed: %s\n", err.c_str());
        return 1;
    }
    const auto& st = rt.stats();
    std::printf("MIH placement: base VRAM layers %lld host layers %lld | res VRAM experts %lld host experts %lld "
                "(res VRAM %.1f MiB, host %.1f MiB) | slot offsets %s\n",
                (long long) st.base_vram_layers, (long long) st.base_host_layers, (long long) st.res_vram_experts,
                (long long) st.res_host_experts, st.res_vram_bytes / 1048576.0, st.res_host_bytes / 1048576.0,
                rt.slot_offsets() != nullptr ? "per-expert" : "contiguous (l*E+e)*blob");
    const int L = (int) g.n_layers, E = (int) g.n_expert, K = 8, N = (int) g.n_embd, FF = (int) g.n_ff;
    const MihLayerDispatch& d0 = rt.layer_dispatch(0);
    const double exp_bytes = (double) d0.base_expert_bytes + (d0.res_tier > 0 ? (double) d0.res_expert_bytes : 0.0);
    std::printf("gpu %s sm_%d%d, %d SMs | MIH %s tier=%s kv=%d res_tier=%d | base %llu B + res %llu B per expert\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, mih_path.c_str(), tier_s.c_str(), d0.kv,
                d0.res_tier, (unsigned long long) d0.base_expert_bytes,
                (unsigned long long) (d0.res_tier > 0 ? d0.res_expert_bytes : 0));

    const int max_t = *std::max_element(ts.begin(), ts.end());
    const size_t scr_b = haro::kernels::mih::mih_expert_grouped_v2_scratch_bytes(max_t, K, N, FF);   // ref uses a prefix
    void* d_scr = nullptr;
    float* d_x = nullptr;
    float *d_out_ref = nullptr, *d_out_v2 = nullptr;
    ck(cudaMalloc(&d_scr, scr_b), "scratch");
    ck(cudaMalloc(&d_x, (size_t) L * max_t * N * sizeof(float)), "x");
    ck(cudaMalloc(&d_out_ref, (size_t) L * max_t * K * N * sizeof(float)), "out_ref");
    ck(cudaMalloc(&d_out_v2, (size_t) L * max_t * K * N * sizeof(float)), "out_v2");
    {   // deterministic activations: the residual stream after an RMSNorm has unit-ish scale
        std::mt19937 xr(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx((size_t) L * max_t * N);
        for (auto& v : hx) v = nd(xr);
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "x up");
    }
    // per-layer routing buffers (device), one set per T
    unsigned long long* d_gp = nullptr;
    int32_t *d_gs = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    const int cap = max_t * K;
    ck(cudaMalloc(&d_gp, (size_t) L * cap * sizeof(unsigned long long)), "gp");
    ck(cudaMalloc(&d_gs, (size_t) L * (cap + 1) * sizeof(int32_t)), "gs");
    ck(cudaMalloc(&d_ng, (size_t) L * sizeof(int32_t)), "ng");
    ck(cudaMalloc(&d_dst, (size_t) L * cap * sizeof(int32_t)), "dst");
    ck(cudaMalloc(&d_tok, (size_t) L * cap * sizeof(int32_t)), "tok");

    cudaStream_t cs;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream");
    // --stream calibration: per-layer residual slab addresses (host mirror, device table, or the contiguous layer)
    unsigned long long* d_sink = nullptr;
    unsigned long long* d_seg_ptr = nullptr;
    uint32_t* d_seg_n16 = nullptr;
    std::vector<std::vector<unsigned long long>> res_addr(L);
    if (stream) {
        ck(cudaMalloc(&d_sink, sizeof(unsigned long long)), "sink");
        ck(cudaMemset(d_sink, 0, sizeof(unsigned long long)), "sink 0");
        ck(cudaMalloc(&d_seg_ptr, (size_t) L * 2 * cap * sizeof(unsigned long long)), "seg ptr");
        ck(cudaMalloc(&d_seg_n16, (size_t) L * 2 * cap * sizeof(uint32_t)), "seg n16");
        for (int l = 0; l < L; ++l) {
            const MihLayerDispatch& dl = rt.layer_dispatch(l);
            if (dl.res_tier == 0) continue;
            res_addr[l].resize(E);
            if (dl.res_expert_ptrs_host != nullptr) {
                for (int e = 0; e < E; ++e) res_addr[l][e] = (unsigned long long) (uintptr_t) dl.res_expert_ptrs_host[e];
            } else if (dl.res_expert_ptrs != nullptr) {
                std::vector<const uint8_t*> tmp(E);
                ck(cudaMemcpy(tmp.data(), dl.res_expert_ptrs, (size_t) E * sizeof(void*), cudaMemcpyDeviceToHost), "res ptrs");
                for (int e = 0; e < E; ++e) res_addr[l][e] = (unsigned long long) (uintptr_t) tmp[e];
            } else {
                for (int e = 0; e < E; ++e)
                    res_addr[l][e] = (unsigned long long) (uintptr_t) (dl.res_layer_dev + (size_t) e * dl.res_expert_bytes);
            }
        }
    }
    std::string js = "{\n  \"gpu\": \"" + std::string(prop.name) + "\",\n  \"tier\": \"" + tier_s + "\",\n  \"rows\": [\n";
    bool first_row = true;
    int rc_all = 0;

    for (int t : ts) {
        std::mt19937 rng(seed + 1000u * (unsigned) t);
        const double dm = measured_d(t);
        std::vector<LayerRoute> routes(L);
        double d_sum = 0.0;
        for (int l = 0; l < L; ++l) {
            // per-layer D: floor/ceil mix so the 40-layer mean equals the measured mean
            const int lo = (int) std::floor(dm);
            const double frac = dm - lo;
            const int d_l = ((double) ((l * 7919) % 1000) / 1000.0 < frac) ? lo + 1 : lo;
            routes[l] = make_route(rng, t, d_l, E, K, rt.base_vram_ptr(), rt.slot_offsets(), rt.base_expert_bytes(), l);
            d_sum += routes[l].n_groups;
            std::vector<int32_t> gs = routes[l].grp_start;
            gs.resize((size_t) cap + 1, gs.back());
            ck(cudaMemcpy(d_gp + (size_t) l * cap, routes[l].grp_ptr.data(), routes[l].grp_ptr.size() * 8, cudaMemcpyHostToDevice), "gp up");
            ck(cudaMemcpy(d_gs + (size_t) l * (cap + 1), gs.data(), gs.size() * 4, cudaMemcpyHostToDevice), "gs up");
            ck(cudaMemcpy(d_ng + l, &routes[l].n_groups, 4, cudaMemcpyHostToDevice), "ng up");
            ck(cudaMemcpy(d_dst + (size_t) l * cap, routes[l].ent_dst.data(), routes[l].ent_dst.size() * 4, cudaMemcpyHostToDevice), "dst up");
            ck(cudaMemcpy(d_tok + (size_t) l * cap, routes[l].ent_tok.data(), routes[l].ent_tok.size() * 4, cudaMemcpyHostToDevice), "tok up");
        }
        const double d_mean = d_sum / L;
        const double bytes_pass = d_sum * exp_bytes;
        std::vector<int> n_seg(L, 0);
        double stream_bytes = 0.0;
        if (stream) {
            for (int l = 0; l < L; ++l) {
                const MihLayerDispatch& dl = rt.layer_dispatch(l);
                std::vector<unsigned long long> sp;
                std::vector<uint32_t> sn;
                for (int gi = 0; gi < routes[l].n_groups; ++gi) {
                    sp.push_back(routes[l].grp_ptr[gi]);
                    sn.push_back((uint32_t) (dl.base_expert_bytes / 16u));
                    stream_bytes += (double) (dl.base_expert_bytes / 16u) * 16.0;
                    if (dl.res_tier > 0) {
                        sp.push_back(res_addr[l][routes[l].exp_id[gi]]);
                        sn.push_back((uint32_t) (dl.res_expert_bytes / 16u));
                        stream_bytes += (double) (dl.res_expert_bytes / 16u) * 16.0;
                    }
                }
                n_seg[l] = (int) sp.size();
                ck(cudaMemcpy(d_seg_ptr + (size_t) l * 2 * cap, sp.data(), sp.size() * 8, cudaMemcpyHostToDevice), "seg up");
                ck(cudaMemcpy(d_seg_n16 + (size_t) l * 2 * cap, sn.data(), sn.size() * 4, cudaMemcpyHostToDevice), "n16 up");
            }
        }
        auto run_stream_pass = [&]() -> int {
            int r = 0;
            for (int l = 0; l < L; ++l)
                r |= haro_moe_bw_stream_read(d_seg_ptr + (size_t) l * 2 * cap, d_seg_n16 + (size_t) l * 2 * cap, n_seg[l],
                                             d_sink, stream_blocks, cs);
            return r;
        };

        auto run_pass = [&](bool v2, float* out_base) -> int {
            int r = 0;
            for (int l = 0; l < L; ++l) {
                const MihLayerDispatch& disp = rt.layer_dispatch(l);
                const int64_t capg = (int64_t) t * K;   // the engine passes cap = n * K
                float* out = out_base + (size_t) l * max_t * K * N;
                const float* x = d_x + (size_t) l * max_t * N;
                if (v2)
                    r |= haro::kernels::mih::mih_expert_grouped_v2_cuda(disp, d_gp + (size_t) l * cap, d_gs + (size_t) l * (cap + 1),
                                                                          d_ng + l, d_dst + (size_t) l * cap, d_tok + (size_t) l * cap,
                                                                          capg, t, x, d_scr, out, cs);
                else
                    r |= haro::kernels::mih::mih_expert_grouped_cuda(disp, d_gp + (size_t) l * cap, d_gs + (size_t) l * (cap + 1),
                                                                       d_ng + l, d_dst + (size_t) l * cap, d_tok + (size_t) l * cap,
                                                                       capg, t, x, d_scr, out, cs);
            }
            return r;
        };
        // mode 0 ref, 1 v2, 2 stream calibration
        auto time_impl = [&](int mode, double& ms_out) -> bool {
            float* out = mode == 1 ? d_out_v2 : d_out_ref;
            auto pass = [&]() -> int { return mode == 2 ? run_stream_pass() : run_pass(mode == 1, out); };
            if (pass() != 0) return false;   // warm, outside capture
            ck(cudaStreamSynchronize(cs), "warm sync");
            cudaGraph_t gph;
            cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
            const int r = pass();
            ck(cudaStreamEndCapture(cs, &gph), "end capture");
            if (r != 0) return false;
            ck(cudaGraphInstantiate(&ge, gph, 0), "instantiate");
            for (int i = 0; i < 5; ++i) ck(cudaGraphLaunch(ge, cs), "graph warm");
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0, cs);
            for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(ge, cs), "graph launch");
            cudaEventRecord(e1, cs);
            ck(cudaEventSynchronize(e1), "event sync");
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            ms_out = ms / reps;
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(gph);
            return true;
        };

        double ms_ref = -1, ms_v2 = -1;
        bool ok_ref = true, ok_v2 = true;
        if (impl == "ref" || impl == "both") ok_ref = time_impl(0, ms_ref);
        if (impl == "v2" || impl == "both") ok_v2 = time_impl(1, ms_v2);
        double ms_stream = -1;
        if (stream && !time_impl(2, ms_stream)) ms_stream = -1;
        // bit-exact check: every layer's [n_entries, N] output block
        long long n_cmp = 0, n_diff = 0;
        double max_abs = 0.0, sum_a2 = 0.0, sum_d2 = 0.0, max_ref = 0.0;   // D2 v3: the error of a non-bit-exact v2
        if (check && ok_ref && ok_v2 && ms_ref > 0 && ms_v2 > 0) {
            for (int l = 0; l < L; ++l) {
                const size_t n = routes[l].ent_tok.size() * (size_t) N;
                std::vector<float> a(n), b(n);
                ck(cudaMemcpy(a.data(), d_out_ref + (size_t) l * max_t * K * N, n * 4, cudaMemcpyDeviceToHost), "cmp a");
                ck(cudaMemcpy(b.data(), d_out_v2 + (size_t) l * max_t * K * N, n * 4, cudaMemcpyDeviceToHost), "cmp b");
                for (size_t i = 0; i < n; ++i) {
                    uint32_t ua, ub;
                    std::memcpy(&ua, &a[i], 4);
                    std::memcpy(&ub, &b[i], 4);
                    ++n_cmp;
                    sum_a2 += (double) a[i] * (double) a[i];
                    max_ref = std::max(max_ref, (double) std::fabs(a[i]));
                    if (ua != ub) {
                        ++n_diff;
                        const double dd = (double) a[i] - (double) b[i];
                        sum_d2 += dd * dd;
                        max_abs = std::max(max_abs, std::fabs(dd));
                    }
                }
            }
        }
        auto gbps = [&](double ms) { return ms > 0 ? bytes_pass / (ms * 1e-3) / 1e9 : -1.0; };
        const double rel_rms = sum_a2 > 0.0 ? std::sqrt(sum_d2 / sum_a2) : 0.0;
        char errb[96];
        std::snprintf(errb, sizeof errb, " rel_rms=%.3e max|ref|=%.3e", rel_rms, max_ref);
        std::printf("T=%2d D=%.2f | ref %8.4f ms/pass %7.1f GB/s | v2 %8.4f ms/pass %7.1f GB/s | MiB/pass %.1f%s\n", t, d_mean,
                    ms_ref, gbps(ms_ref), ms_v2, gbps(ms_v2), bytes_pass / 1048576.0,
                    check ? (" | bit-exact " + std::to_string(n_cmp - n_diff) + "/" + std::to_string(n_cmp) +
                             (n_diff ? " max|d|=" + std::to_string(max_abs) + errb : std::string())).c_str() : "");
        if (stream)
            std::printf("T=%2d stream-read calibration: %8.4f ms/pass %7.1f GB/s (%.1f MiB, %d blocks/slab, no decode)\n", t,
                        ms_stream, ms_stream > 0 ? stream_bytes / (ms_stream * 1e-3) / 1e9 : -1.0, stream_bytes / 1048576.0,
                        stream_blocks);
        if (check && n_diff != 0) rc_all = 4;
        if (!ok_ref || !ok_v2) rc_all = 5;
        char buf[768];
        std::snprintf(buf, sizeof buf,
                      "%s    {\"T\": %d, \"distinct_mean\": %.3f, \"bytes_per_pass\": %.0f, \"ref_ms\": %.5f, \"ref_gbps\": %.2f, "
                      "\"v2_ms\": %.5f, \"v2_gbps\": %.2f, \"cmp_values\": %lld, \"cmp_diff\": %lld, \"max_abs_diff\": %.3e, "
                      "\"rel_rms_diff\": %.3e, \"max_abs_ref\": %.3e, \"stream_ms\": %.5f, \"stream_gbps\": %.2f}",
                      first_row ? "" : ",\n", t, d_mean, bytes_pass, ms_ref, gbps(ms_ref), ms_v2, gbps(ms_v2), n_cmp, n_diff, max_abs,
                      rel_rms, max_ref, ms_stream, ms_stream > 0 ? stream_bytes / (ms_stream * 1e-3) / 1e9 : -1.0);
        js += buf;
        first_row = false;
    }
    if (!trace_ctl.empty()) {
        ck(cudaDeviceSynchronize(), "trace sync");
        std::remove(trace_ctl.c_str());
        // 1.5 s: the tracer polls every 1 ms, then waits 200 ms and flushes (portable form of nanosleep)
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    }
    js += "\n  ]\n}\n";
    if (!json_out.empty()) {
        std::ofstream f(json_out, std::ios::trunc);
        f << js;
    }
    return rc_all;
}

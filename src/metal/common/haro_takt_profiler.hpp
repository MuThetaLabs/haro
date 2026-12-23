#pragma once

// : Opt-in Apple Metal Takt-Time Profiler (--profile-takt / HARO_TAKT_TRACE=1)
// Measures per-gear cycle time (ms/tok, % share, single active binding constraint) with zero overhead when OFF.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <string>
#include <vector>

class haro_takt_profiler {
public:
    static haro_takt_profiler & instance() {
        static haro_takt_profiler inst;
        return inst;
    }

    void configure_from_env() {
        const char * e = std::getenv("HARO_TAKT_TRACE");
        const bool en = (e != nullptr && std::atoi(e) != 0);
        enabled_.store(en, std::memory_order_release);
        if (const char * p = std::getenv("HARO_TAKT_TRACE_OUT"); p && p[0]) {
            std::lock_guard<std::mutex> lk(mtx_);
            out_path_ = p;
        }
    }

    void set_enabled(bool en, const std::string & out_path = "") {
        enabled_.store(en, std::memory_order_release);
        if (!out_path.empty()) {
            std::lock_guard<std::mutex> lk(mtx_);
            out_path_ = out_path;
        }
    }

    inline bool enabled() const {
        return enabled_.load(std::memory_order_relaxed);
    }

    void record_draft_zf(double ms, uint64_t n_draft_toks) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        draft_zf_ms_ += ms;
        draft_zf_steps_ += 1;
        draft_zf_toks_ += n_draft_toks;
    }

    void record_draft_neural(double ms, uint64_t n_draft_toks) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        draft_neural_ms_ += ms;
        draft_neural_steps_ += 1;
        draft_neural_toks_ += n_draft_toks;
    }

    void record_draft_total(double ms) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        draft_call_ms_ += ms;
        draft_calls_ += 1;
    }

    void record_target_process(double ms, bool is_decode, uint64_t n_tokens) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (is_decode) {
            verify_target_ms_ += ms;
            decode_steps_ += 1;
            verify_tokens_ += n_tokens;
        } else {
            prefill_target_ms_ += ms;
            prefill_tokens_ += n_tokens;
        }
    }

    void record_draft_inject(double ms, bool is_decode) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (is_decode) {
            draft_inject_ms_ += ms;
        } else {
            prefill_inject_ms_ += ms;
        }
    }

    void record_splat_compress(double ms) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        splat_compress_ms_ += ms;
        splat_chunks_ += 1;
    }

    void record_decode_request(uint64_t n_emitted, double eval_wall_ms, uint64_t prompt_toks) {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        emitted_tokens_ += n_emitted;
        eval_wall_ms_ += eval_wall_ms;
        last_prompt_tokens_ = prompt_toks;
        req_count_ += 1;
    }

    void flush_report() {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (flushed_) return;
        flushed_ = true;

        using splat_stats_fn = void (*)(uint64_t *, double *);
        if (auto fn = reinterpret_cast<splat_stats_fn>(dlsym(RTLD_DEFAULT, "haro_splat_kv_get_takt_stats"))) {
            uint64_t sc = 0;
            double sm = 0.0;
            fn(&sc, &sm);
            if (sc > splat_chunks_) splat_chunks_ = sc;
            if (sm > splat_compress_ms_) splat_compress_ms_ = sm;
        }

        const double toks = std::max<double>(1.0, (double) emitted_tokens_);
        const double draft_sub = draft_neural_ms_ + draft_zf_ms_;
        const double draft_overhead_ms = std::max<double>(0.0, draft_call_ms_ - draft_sub);
        const double known_decode_ms = verify_target_ms_ + draft_neural_ms_ + draft_zf_ms_ + draft_overhead_ms + draft_inject_ms_;
        const double total_decode_ms = std::max<double>(known_decode_ms, eval_wall_ms_);
        const double sampler_host_ms = std::max<double>(0.0, total_decode_ms - known_decode_ms);

        struct gear_t { const char * name; double ms; };
        const std::vector<gear_t> gears = {
            { "verify_target_metal", verify_target_ms_ },
            { "draft_neural_metal",  draft_neural_ms_ },
            { "draft_inject_metal",  draft_inject_ms_ },
            { "draft_zf_cpu",        draft_zf_ms_ + draft_overhead_ms },
            { "sampler_host_glue",   sampler_host_ms },
        };

        std::string bind_1 = "verify_target_metal";
        std::string bind_2 = "sampler_host_glue";
        double max1 = -1.0, max2 = -1.0;
        for (const auto & g : gears) {
            if (g.ms > max1) {
                max2 = max1; bind_2 = bind_1;
                max1 = g.ms; bind_1 = g.name;
            } else if (g.ms > max2) {
                max2 = g.ms; bind_2 = g.name;
            }
        }
        const double pct1 = (total_decode_ms > 0.0) ? (100.0 * max1 / total_decode_ms) : 0.0;
        const double pct2 = (total_decode_ms > 0.0) ? (100.0 * max2 / total_decode_ms) : 0.0;
        const double eff_tok_s = (total_decode_ms > 0.0) ? (1000.0 * (double) emitted_tokens_ / total_decode_ms) : 0.0;
        const double avg_tau = (decode_steps_ > 0) ? ((double) emitted_tokens_ / (double) decode_steps_) : 1.0;

        fprintf(stderr,
                "haro_takt [takt] decode_toks=%llu steps=%llu avg_tau=%.2f eff_tok_s=%.2f | "
                "verify=%.2fms/t (%.1f%%) draft_nn=%.2fms/t (%.1f%%) inject=%.2fms/t (%.1f%%) "
                "zf=%.3fms/t (%.1f%%) host=%.2fms/t (%.1f%%) | splat_prefill=%.1fms (%llu chunks) | "
                "binding=%s (%.1f%%) -> out='%s'\n",
                (unsigned long long) emitted_tokens_, (unsigned long long) decode_steps_,
                avg_tau, eff_tok_s,
                verify_target_ms_ / toks, 100.0 * verify_target_ms_ / std::max(1e-6, total_decode_ms),
                draft_neural_ms_ / toks,  100.0 * draft_neural_ms_  / std::max(1e-6, total_decode_ms),
                draft_inject_ms_ / toks,  100.0 * draft_inject_ms_  / std::max(1e-6, total_decode_ms),
                (draft_zf_ms_ + draft_overhead_ms) / toks, 100.0 * (draft_zf_ms_ + draft_overhead_ms) / std::max(1e-6, total_decode_ms),
                sampler_host_ms / toks,   100.0 * sampler_host_ms   / std::max(1e-6, total_decode_ms),
                splat_compress_ms_, (unsigned long long) splat_chunks_,
                bind_1.c_str(), pct1, out_path_.c_str());
        fflush(stderr);

        std::ofstream ofs(out_path_);
        if (ofs) {
            ofs << std::fixed << std::setprecision(4)
                << "{\n"
                << "  \"profiler\": \"Apple Metal Takt-Time Profiler\",\n"
                << "  \"requests\": " << req_count_ << ",\n"
                << "  \"last_prompt_tokens\": " << last_prompt_tokens_ << ",\n"
                << "  \"decode_tokens_emitted\": " << emitted_tokens_ << ",\n"
                << "  \"decode_steps\": " << decode_steps_ << ",\n"
                << "  \"verify_tokens_processed\": " << verify_tokens_ << ",\n"
                << "  \"avg_tau\": " << avg_tau << ",\n"
                << "  \"total_decode_ms\": " << total_decode_ms << ",\n"
                << "  \"takt_ms_per_tok\": " << (total_decode_ms / toks) << ",\n"
                << "  \"effective_decode_tok_s\": " << eff_tok_s << ",\n"
                << "  \"binding_constraint\": \"" << bind_1 << "\",\n"
                << "  \"binding_share_pct\": " << pct1 << ",\n"
                << "  \"second_constraint\": \"" << bind_2 << "\",\n"
                << "  \"second_share_pct\": " << pct2 << ",\n"
                << "  \"gears\": {\n";
            for (size_t i = 0; i < gears.size(); ++i) {
                const double pct = (total_decode_ms > 0.0) ? (100.0 * gears[i].ms / total_decode_ms) : 0.0;
                ofs << "    \"" << gears[i].name << "\": {"
                    << "\"total_ms\": " << gears[i].ms << ", "
                    << "\"ms_per_tok\": " << (gears[i].ms / toks) << ", "
                    << "\"share_pct\": " << pct << "}"
                    << (i + 1 < gears.size() ? "," : "") << "\n";
            }
            ofs << "  },\n"
                << "  \"prefill\": {\n"
                << "    \"prefill_tokens\": " << prefill_tokens_ << ",\n"
                << "    \"prefill_target_ms\": " << prefill_target_ms_ << ",\n"
                << "    \"prefill_inject_ms\": " << prefill_inject_ms_ << ",\n"
                << "    \"splat_compress_ms\": " << splat_compress_ms_ << ",\n"
                << "    \"splat_chunks\": " << splat_chunks_ << "\n"
                << "  },\n"
                << "  \"draft_breakdown\": {\n"
                << "    \"zf_steps\": " << draft_zf_steps_ << ",\n"
                << "    \"zf_draft_tokens\": " << draft_zf_toks_ << ",\n"
                << "    \"neural_steps\": " << draft_neural_steps_ << ",\n"
                << "    \"neural_draft_tokens\": " << draft_neural_toks_ << "\n"
                << "  }\n"
                << "}\n";
        }
    }

private:
    haro_takt_profiler() {
        configure_from_env();
    }
    ~haro_takt_profiler() {
        flush_report();
    }

    std::atomic<bool> enabled_{false};
    std::mutex        mtx_;
    std::string       out_path_ = "takt_trace.json";
    bool              flushed_  = false;

    double   draft_zf_ms_        = 0.0;
    double   draft_neural_ms_    = 0.0;
    double   draft_call_ms_      = 0.0;
    double   draft_inject_ms_    = 0.0;
    double   verify_target_ms_   = 0.0;
    double   prefill_target_ms_  = 0.0;
    double   prefill_inject_ms_  = 0.0;
    double   splat_compress_ms_  = 0.0;
    double   eval_wall_ms_       = 0.0;

    uint64_t draft_zf_steps_     = 0;
    uint64_t draft_zf_toks_      = 0;
    uint64_t draft_neural_steps_ = 0;
    uint64_t draft_neural_toks_  = 0;
    uint64_t draft_calls_        = 0;
    uint64_t decode_steps_       = 0;
    uint64_t verify_tokens_      = 0;
    uint64_t prefill_tokens_     = 0;
    uint64_t splat_chunks_       = 0;
    uint64_t emitted_tokens_     = 0;
    uint64_t last_prompt_tokens_ = 0;
    uint64_t req_count_          = 0;
};

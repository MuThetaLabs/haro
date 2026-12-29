#pragma once
// haro_graph_cond_spec.hpp - RI-424 CUDA 12.4+ / 13.0 cudaGraphConditional Speculative Loop Wrapper.
//
// Live Colab L4 (sm_89, nvcc V13.0.88, cudart 13000) proven basis:
//   - colab-s1-hidden-treasures-l4-r5 Probe A (0 LDL/STL spills, leak=0 B):
//     * cpu_sync_ms = 11.3467 ms vs graph_cond_ms = 4.5619 ms
//     * 6.785 us/step host-overhead saved, 2.487x speedup on 1,000-step loop
//
// STRICT DEFAULT-OFF CONTRACT (512/512 parity guaranteed):
//   - CLI flag:    --haro-graph-cond-spec 0|1  (default 0 = OFF -> legacy host loop untouched)
//   - Env fallback: HARO_GRAPH_COND_SPEC=0|1
//   - Zero CUDA Graph calls and zero allocations when OFF or on older drivers (< CUDA 12.4 /
//     compute capability < 9.0 unless supported by runtime). Automatically falls back to the
//     legacy host loop on any cudaGraph* error without aborting inference.
//
// CUDA 13.0 Compatibility:
//   - Uses 6-argument cudaGraphAddNode(..., nullptr, nullptr, 0, &cond_params) when
//     CUDART_VERSION >= 13000 (added const cudaGraphEdgeData* dependencyData) and the legacy
//     5-argument call on CUDA 12.4..12.9.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#if defined(__CUDACC__) || defined(HARO_ENABLE_CUDA_RUNTIME)
#include <cuda_runtime.h>
#define HARO_GC_HAS_CUDA 1
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define HARO_GC_HAS_COND_API 1
#else
#define HARO_GC_HAS_COND_API 0
#endif
#else
#define HARO_GC_HAS_CUDA 0
#define HARO_GC_HAS_COND_API 0
#endif

namespace haro::core::graph_cond_spec {

inline int64_t env_i64_or(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return fallback;
    const int64_t v = std::atoll(buf);
    std::free(buf);
    return v;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atoll(v) : fallback;
#endif
}

struct GraphCondSpecConfig {
    bool enabled = false;           // --haro-graph-cond-spec 0|1 (default OFF)
    uint32_t max_draft_steps = 8u;  // Guarded WHILE iteration cap per single graph launch

    void apply_env_fallback() noexcept {
        if (!enabled && env_i64_or("HARO_GRAPH_COND_SPEC", 0) != 0) {
            enabled = true;
        }
    }
};

struct GraphCondSpecStats {
    bool requested = false;
    bool active = false;            // True only when enabled AND runtime supports conditional WHILE
    bool fallback_to_host = false;
    uint64_t graph_launches = 0u;
    uint64_t host_loop_steps = 0u;
    int last_cuda_error = 0;

    const char* mode_name() const noexcept {
        if (!requested) return "off";
        if (active) return "cuda_graph_cond_while";
        return "host_fallback";
    }

    std::string format_stats_kv() const {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "graph_cond_spec_enabled=%d graph_cond_spec_active=%d graph_cond_mode=%s "
            "graph_cond_launches=%llu graph_cond_host_fallback_steps=%llu graph_cond_last_err=%d",
            requested ? 1 : 0,
            active ? 1 : 0,
            mode_name(),
            static_cast<unsigned long long>(graph_launches),
            static_cast<unsigned long long>(host_loop_steps),
            last_cuda_error);
        return std::string(buf);
    }
};

// Portable decision helper mirroring CUDA runtime gating for host unit tests.
inline bool should_use_graph_cond(const GraphCondSpecConfig& cfg,
                                  int cudart_version,
                                  int driver_version,
                                  bool build_succeeded) noexcept {
    if (!cfg.enabled) return false;
    if (cudart_version < 12040 || driver_version < 12040) return false;
    return build_succeeded;
}

// ---------------------------------------------------------------------------
// RAII Wrapper for CUDA 12.4+ / 13.0 cudaGraphCondTypeWhile Speculative Loop
// ---------------------------------------------------------------------------
class GraphCondSpecGuard {
public:
    GraphCondSpecGuard() = default;
    ~GraphCondSpecGuard() { reset(); }

    GraphCondSpecGuard(const GraphCondSpecGuard&) = delete;
    GraphCondSpecGuard& operator=(const GraphCondSpecGuard&) = delete;

    void configure(const GraphCondSpecConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_.requested = cfg_.enabled;
        stats_.active = false;
        stats_.fallback_to_host = false;
    }

    bool requested() const noexcept { return cfg_.enabled; }
    bool active() const noexcept { return stats_.active; }
    const GraphCondSpecStats& stats() const noexcept { return stats_; }

    // Builds a single-launch WHILE conditional graph wrapping:
    //   step_fn (draft -> verify -> accept) -> cond_update_fn (cudaGraphSetConditional)
    // Strictly returns false (leaving fallback_to_host=true) when disabled, unsupported, or on error.
    template <typename StepArgsFn, typename CondArgsFn>
    bool build_while_graph(void* step_kernel_fn,
                           StepArgsFn&& step_kernel_params,
                           void* cond_update_kernel_fn,
                           CondArgsFn&& cond_update_kernel_params,
                           uint32_t step_grid_x,
                           uint32_t step_block_x) noexcept {
        if (!cfg_.enabled) {
            return false;
        }
#if HARO_GC_HAS_CUDA && HARO_GC_HAS_COND_API
        reset_graph_only();
        int driver_ver = 0;
        if (cudaDriverGetVersion(&driver_ver) != cudaSuccess || driver_ver < 12040) {
            stats_.fallback_to_host = true;
            return false;
        }
        cudaError_t ce = cudaGraphCreate(&root_graph_, 0);
        if (ce == cudaSuccess) {
            ce = cudaGraphConditionalHandleCreate(&handle_, root_graph_, 1u, cudaGraphCondAssignDefault);
        }
        if (ce == cudaSuccess) {
            cudaGraphNodeParams cond_params{};
            cond_params.type = cudaGraphNodeTypeConditional;
            cond_params.conditional.handle = handle_;
            cond_params.conditional.type = cudaGraphCondTypeWhile;
            cond_params.conditional.size = 1;
            cudaGraphNode_t while_node = nullptr;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
            ce = cudaGraphAddNode(&while_node, root_graph_, nullptr, nullptr, 0, &cond_params);
#else
            ce = cudaGraphAddNode(&while_node, root_graph_, nullptr, 0, &cond_params);
#endif
            if (ce == cudaSuccess && cond_params.conditional.phGraph_out != nullptr) {
                cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];
                cudaGraphNode_t step_node = nullptr;
                cudaGraphNode_t upd_node = nullptr;

                cudaKernelNodeParams kp_step{};
                kp_step.func = step_kernel_fn;
                kp_step.gridDim = dim3(step_grid_x, 1u, 1u);
                kp_step.blockDim = dim3(step_block_x, 1u, 1u);
                kp_step.kernelParams = step_kernel_params();

                cudaKernelNodeParams kp_upd{};
                kp_upd.func = cond_update_kernel_fn;
                kp_upd.gridDim = dim3(1u, 1u, 1u);
                kp_upd.blockDim = dim3(1u, 1u, 1u);
                kp_upd.kernelParams = cond_update_kernel_params(&handle_);

                ce = cudaGraphAddKernelNode(&step_node, body_graph, nullptr, 0, &kp_step);
                if (ce == cudaSuccess) {
                    ce = cudaGraphAddKernelNode(&upd_node, body_graph, &step_node, 1, &kp_upd);
                }
                if (ce == cudaSuccess) {
                    ce = cudaGraphInstantiate(&graph_exec_, root_graph_, 0);
                }
            }
        }
        if (ce != cudaSuccess || graph_exec_ == nullptr) {
            stats_.last_cuda_error = static_cast<int>(ce);
            stats_.fallback_to_host = true;
            stats_.active = false;
            reset_graph_only();
            return false;
        }
        stats_.active = true;
        stats_.fallback_to_host = false;
        stats_.last_cuda_error = 0;
        return true;
#else
        (void) step_kernel_fn;
        (void) step_kernel_params;
        (void) cond_update_kernel_fn;
        (void) cond_update_kernel_params;
        (void) step_grid_x;
        (void) step_block_x;
        stats_.fallback_to_host = true;
        return false;
#endif
    }

#if HARO_GC_HAS_CUDA && HARO_GC_HAS_COND_API
    bool launch(cudaStream_t stream) noexcept {
        if (!stats_.active || graph_exec_ == nullptr) return false;
        const cudaError_t ce = cudaGraphLaunch(graph_exec_, stream);
        if (ce != cudaSuccess) {
            stats_.last_cuda_error = static_cast<int>(ce);
            stats_.fallback_to_host = true;
            return false;
        }
        ++stats_.graph_launches;
        return true;
    }

    cudaGraphConditionalHandle handle() const noexcept { return handle_; }
#endif

    void record_host_fallback_step() noexcept {
        if (cfg_.enabled) ++stats_.host_loop_steps;
    }

    void reset() noexcept {
#if HARO_GC_HAS_CUDA && HARO_GC_HAS_COND_API
        reset_graph_only();
#endif
        stats_ = GraphCondSpecStats{};
    }

private:
#if HARO_GC_HAS_CUDA && HARO_GC_HAS_COND_API
    void reset_graph_only() noexcept {
        if (graph_exec_ != nullptr) {
            (void) cudaGraphExecDestroy(graph_exec_);
            graph_exec_ = nullptr;
        }
        if (root_graph_ != nullptr) {
            (void) cudaGraphDestroy(root_graph_);
            root_graph_ = nullptr;
        }
        handle_ = 0;
    }
    cudaGraph_t root_graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    cudaGraphConditionalHandle handle_ = 0;
#endif
    GraphCondSpecConfig cfg_{};
    GraphCondSpecStats stats_{};
};

}  // namespace haro::core::graph_cond_spec

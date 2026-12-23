#include "haro-router-bias.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>

namespace {

std::mutex g_rb_mtx;
float      g_rb_table[HARO_ROUTER_MAX_LAYERS][HARO_ROUTER_MAX_EXPERTS] = {{0.0f}};
std::atomic<bool>     g_rb_active{false};
std::atomic<uint64_t> g_rb_topo_sig{0};
std::atomic<uint64_t> g_rb_gen{0};
std::atomic<int>      g_rb_nonzero{0};

std::atomic<bool>     g_hits_inited{false};
std::atomic<bool>     g_hits_enabled{false};
std::atomic<uint64_t> g_hits_table[HARO_ROUTER_MAX_LAYERS][HARO_ROUTER_MAX_EXPERTS];
std::atomic<uint64_t> g_hits_tokens_l0{0};

void ensure_hits_env_init() {
    bool expected = false;
    if (g_hits_inited.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        const char * env = std::getenv("HARO_EXPERT_HITS_DUMP");
        if (env && (env[0] == '1' || env[0] == 't' || env[0] == 'T' || env[0] == 'y' || env[0] == 'Y')) {
            g_hits_enabled.store(true, std::memory_order_release);
        }
    }
}

void recompute_state_locked() {
    uint64_t sig = 0;
    int nz = 0;
    for (int l = 0; l < HARO_ROUTER_MAX_LAYERS; ++l) {
        bool layer_nz = false;
        for (int e = 0; e < HARO_ROUTER_MAX_EXPERTS; ++e) {
            if (g_rb_table[l][e] != 0.0f) {
                layer_nz = true;
                ++nz;
            }
        }
        if (layer_nz) {
            sig |= (uint64_t(1) << l);
        }
    }
    g_rb_topo_sig.store(sig, std::memory_order_release);
    g_rb_nonzero.store(nz, std::memory_order_release);
    g_rb_active.store(sig != 0, std::memory_order_release);
    g_rb_gen.fetch_add(1, std::memory_order_acq_rel);
}

std::string trim_str(const std::string & s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void set_err(char * buf, size_t len, const std::string & msg) {
    if (buf && len > 0) {
        std::snprintf(buf, len, "%s", msg.c_str());
    }
}

} // namespace

extern "C" {

bool haro_router_bias_is_active(void) {
    return g_rb_active.load(std::memory_order_acquire);
}

bool haro_router_bias_layer_active(int layer) {
    if (layer < 0 || layer >= HARO_ROUTER_MAX_LAYERS) return false;
    return (g_rb_topo_sig.load(std::memory_order_acquire) & (uint64_t(1) << layer)) != 0;
}

uint64_t haro_router_bias_topology_sig(void) {
    return g_rb_topo_sig.load(std::memory_order_acquire);
}

uint64_t haro_router_bias_generation(void) {
    return g_rb_gen.load(std::memory_order_acquire);
}

int haro_router_bias_nonzero_count(void) {
    return g_rb_nonzero.load(std::memory_order_acquire);
}

void haro_router_bias_clear(void) {
    std::lock_guard<std::mutex> lk(g_rb_mtx);
    std::memset(g_rb_table, 0, sizeof(g_rb_table));
    recompute_state_locked();
}

void haro_router_bias_begin_update(bool clear_existing) {
    g_rb_mtx.lock();
    if (clear_existing) {
        std::memset(g_rb_table, 0, sizeof(g_rb_table));
    }
}

bool haro_router_bias_set_entry(int layer, int expert, float val) {
    if (layer < 0 || layer >= HARO_ROUTER_MAX_LAYERS) return false;
    if (expert < 0 || expert >= HARO_ROUTER_MAX_EXPERTS) return false;
    if (!std::isfinite(val)) return false;
    g_rb_table[layer][expert] = val;
    return true;
}

void haro_router_bias_commit_update(void) {
    recompute_state_locked();
    g_rb_mtx.unlock();
}

bool haro_router_bias_apply_spec(const char * spec, bool clear_existing, char * err_buf, size_t err_buf_len) {
    std::lock_guard<std::mutex> lk(g_rb_mtx);
    if (clear_existing) {
        std::memset(g_rb_table, 0, sizeof(g_rb_table));
    }
    std::string raw = spec ? trim_str(spec) : "";
    if (raw.empty() || raw == "clear" || raw == "off" || raw == "none" || raw == "0") {
        recompute_state_locked();
        return true;
    }

    // Format: "<layer>:<e1>,<e2>=<val>;<layer2>:<e3>=+0.30"
    // Bare expert id without '=' applies hard deactivation mask (-1e9f -> softmax 0.0, 0 NaN).
    constexpr float kHardMaskBias = -1.0e9f;
    std::stringstream ss_groups(raw);
    std::string group;
    while (std::getline(ss_groups, group, ';')) {
        group = trim_str(group);
        if (group.empty()) continue;
        size_t colon = group.find(':');
        if (colon == std::string::npos) {
            set_err(err_buf, err_buf_len, "Expected '<layer>:<experts>' in group: " + group);
            recompute_state_locked();
            return false;
        }
        std::string layer_s = trim_str(group.substr(0, colon));
        std::string rhs_s   = trim_str(group.substr(colon + 1));
        char * endp = nullptr;
        long layer = std::strtol(layer_s.c_str(), &endp, 10);
        if (endp == layer_s.c_str() || *endp != '\0' || layer < 0 || layer >= HARO_ROUTER_MAX_LAYERS) {
            set_err(err_buf, err_buf_len, "Invalid layer index: " + layer_s);
            recompute_state_locked();
            return false;
        }
        std::stringstream ss_items(rhs_s);
        std::string item;
        while (std::getline(ss_items, item, ',')) {
            item = trim_str(item);
            if (item.empty()) continue;
            float val = kHardMaskBias;
            std::string exp_s = item;
            size_t eq = item.find('=');
            if (eq != std::string::npos) {
                exp_s = trim_str(item.substr(0, eq));
                std::string val_s = trim_str(item.substr(eq + 1));
                char * vend = nullptr;
                val = std::strtof(val_s.c_str(), &vend);
                if (vend == val_s.c_str() || *vend != '\0' || !std::isfinite(val)) {
                    set_err(err_buf, err_buf_len, "Invalid bias float: " + val_s);
                    recompute_state_locked();
                    return false;
                }
            }
            char * eend = nullptr;
            long exp_id = std::strtol(exp_s.c_str(), &eend, 10);
            if (eend == exp_s.c_str() || *eend != '\0' || exp_id < 0 || exp_id >= HARO_ROUTER_MAX_EXPERTS) {
                set_err(err_buf, err_buf_len, "Invalid expert id: " + exp_s);
                recompute_state_locked();
                return false;
            }
            g_rb_table[layer][exp_id] = val;
        }
    }

    recompute_state_locked();
    return true;
}

void haro_router_bias_copy_layer(int layer, float * dst, int n_expert) {
    if (!dst || n_expert <= 0) return;
    if (layer < 0 || layer >= HARO_ROUTER_MAX_LAYERS) {
        std::memset(dst, 0, sizeof(float) * size_t(n_expert));
        return;
    }
    std::lock_guard<std::mutex> lk(g_rb_mtx);
    int n_copy = n_expert < HARO_ROUTER_MAX_EXPERTS ? n_expert : HARO_ROUTER_MAX_EXPERTS;
    std::memcpy(dst, g_rb_table[layer], sizeof(float) * size_t(n_copy));
    if (n_expert > n_copy) {
        std::memset(dst + n_copy, 0, sizeof(float) * size_t(n_expert - n_copy));
    }
}

int haro_router_bias_get_nonzero_entries(int * layers, int * experts, float * vals, int max_entries) {
    std::lock_guard<std::mutex> lk(g_rb_mtx);
    int written = 0;
    for (int l = 0; l < HARO_ROUTER_MAX_LAYERS && written < max_entries; ++l) {
        for (int e = 0; e < HARO_ROUTER_MAX_EXPERTS && written < max_entries; ++e) {
            if (g_rb_table[l][e] != 0.0f) {
                if (layers)  layers[written]  = l;
                if (experts) experts[written] = e;
                if (vals)    vals[written]    = g_rb_table[l][e];
                ++written;
            }
        }
    }
    return written;
}

bool haro_router_hits_is_enabled(void) {
    ensure_hits_env_init();
    return g_hits_enabled.load(std::memory_order_acquire);
}

void haro_router_hits_set_enabled(bool enabled) {
    ensure_hits_env_init();
    g_hits_enabled.store(enabled, std::memory_order_release);
}

void haro_router_hits_reset(void) {
    ensure_hits_env_init();
    for (int l = 0; l < HARO_ROUTER_MAX_LAYERS; ++l) {
        for (int e = 0; e < HARO_ROUTER_MAX_EXPERTS; ++e) {
            g_hits_table[l][e].store(0, std::memory_order_relaxed);
        }
    }
    g_hits_tokens_l0.store(0, std::memory_order_release);
}

void haro_router_hits_record(int layer, const int32_t * expert_ids, int count, int n_tokens) {
    if (!expert_ids || count <= 0 || layer < 0 || layer >= HARO_ROUTER_MAX_LAYERS) return;
    for (int i = 0; i < count; ++i) {
        int32_t eid = expert_ids[i];
        if (eid >= 0 && eid < HARO_ROUTER_MAX_EXPERTS) {
            g_hits_table[layer][eid].fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (layer == 0 && n_tokens > 0) {
        g_hits_tokens_l0.fetch_add(uint64_t(n_tokens), std::memory_order_relaxed);
    }
}

void haro_router_hits_snapshot(int n_layers, int n_experts, uint64_t * out_flat, uint64_t * out_tokens_layer0) {
    if (out_tokens_layer0) {
        *out_tokens_layer0 = g_hits_tokens_l0.load(std::memory_order_acquire);
    }
    if (!out_flat || n_layers <= 0 || n_experts <= 0) return;
    int nl = n_layers  < HARO_ROUTER_MAX_LAYERS  ? n_layers  : HARO_ROUTER_MAX_LAYERS;
    int ne = n_experts < HARO_ROUTER_MAX_EXPERTS ? n_experts : HARO_ROUTER_MAX_EXPERTS;
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < n_experts; ++e) {
            out_flat[size_t(l) * size_t(n_experts) + size_t(e)] =
                (l < nl && e < ne) ? g_hits_table[l][e].load(std::memory_order_relaxed) : 0;
        }
    }
}

} // extern "C"

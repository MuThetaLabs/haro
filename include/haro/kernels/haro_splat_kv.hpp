#pragma once

#include "haro/core/gdn_state_mode.hpp"
#include "haro/core/shadow_ram_frame.hpp"
#include "haro/kernels/qsa.hpp"
#include "haro/core/v095_policy.hpp"
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace haro::kernels {

// RI746. Startup-only policy. No environment lookups on replay.
enum class Origin746 : unsigned { Stock, VerifyDecode };
struct Policy746 { bool pair=false, profile=false; int arch=0; };
inline Policy746& policy746() { static Policy746 p; return p; }
// Host-only. The CLI freezes this plan once before allocating the first store.
void bindings800(std::vector<uintptr_t>& key);
struct Plan770 {
    // W7 launch policy is sealed once. Graph capacity itself isn't a kernel argument.
    bool quiet_control=false, dedup800=true, parallel800=false, trial800=false, fixed800=false, pair45=false;
    int pct800=0, mma800=0;
    bool quiet800() const { return quiet_control || route() || pair785() || overlap785(); }
    bool trialKey800() const { return quiet800() || ways782()==8 || pin() || parallel800 || trial800 || mma800; }
    std::vector<uintptr_t> descriptor800() const {
        std::vector<uintptr_t> key={80001u,uintptr_t(device),uintptr_t(arch),effective785,flags782,slots,
            uintptr_t(quiet800()),uintptr_t(quiet_control),uintptr_t(dedup800),uintptr_t(parallel800),
            uintptr_t(trial800),uintptr_t(fixed800),uintptr_t(pair45),uintptr_t(pct800),uintptr_t(mma800),
            bits(),uintptr_t(ways782()),uintptr_t(asked782),uintptr_t(explicit_off),uintptr_t(policy)};
        bindings800(key);
        return key;
    }
    static constexpr uint32_t schema785=78001;
    bool exact800=false;
    uint32_t requested785=0, seen785=0, effective785=0;
    uint64_t reserve785=0;
    bool managed800=false;
    uint64_t host800[6]{}; // h, m, s, transient, guard (VMAs), remaining non-payload liability (B)
    bool pair785() const { return (requested785&4u)!=0; }
    bool overlap785() const { return (requested785&65536u)!=0; }
    bool copy785() const { return (requested785&131072u)!=0; }
    bool phase785() const { return (requested785&196612u)!=0; }
    uint32_t mask=0, aux778=0; // C R P H K, then Z TC L DOWN FIT. Reserve P and L.
    // Keep W2's local path IDs intact. The versioned replay wire uses RI-777 order.
    uint32_t flags782=0;
    uint64_t asked782=8192;
    bool p2b() const { return flags782!=0; }
    int ways782() const { return (flags782&128u) ? 8 : 4; }
    unsigned coverage782() const { return flags782 & (256u|512u|1024u); }
    bool implicit782() const { return coverage782()==1024u; }
    int cap782() const { return implicit782()?0:coverage782()==512u?256:coverage782()==256u?128:-1; }
    int halo782() const { return flags782&4096u?4:flags782&2048u?2:0; }
    int extra782() const { return flags782&8192u?2:0; }
    uint32_t bits() const { return mask | (aux778<<5) | (flags782<<3) | (requested785&4u) | ((requested785&196608u)<<1); }
    uint32_t wire782() const {
        return (bits()&127u) | flags782 | (fit()?16384u:0u) | (down()?32768u:0u);
    }
    bool p2() const { return (bits() & ~9u)!=0; }
    bool route() const { return (mask&2u)!=0; }
    bool stripe() const { return (mask&16u)!=0; }
    bool z_side() const { return (aux778&1u)!=0; }
    bool tc_pair() const { return (aux778&2u)!=0; }
    bool down() const { return (aux778&8u)!=0; }
    bool fit() const { return (aux778&16u)!=0; }
    int device=-1, arch=0, policy=0;
    uint64_t slots=8192; // comparison point, --coda-pinned-slots overrides
    bool explicit_off=false;
    bool pin() const { return (mask&1u)!=0; }
    static constexpr int reasons800=9; // enum of instrumented bypass paths
    bool hc() const { return (mask&8u)!=0; }
};
using Plan780=Plan770;
// Host-only, serialized by the serve loop. Never reference prompt tokens in a captured graph.
inline std::vector<uintptr_t>& owners785() {
    static thread_local std::vector<uintptr_t> bindings;
    return bindings;
}
inline std::vector<uintptr_t>& draft785() {
    static thread_local std::vector<uintptr_t> bindings;
    return bindings;
}
inline const Plan770& plan770(const Plan770* freeze=nullptr) {
    static const Plan770 value=freeze ? *freeze : Plan770{};
    return value;
}
inline bool keyed770() { return plan770().managed800 || plan770().bits() || plan770().trialKey800() || policy746().profile || policy746().pair; }
void decision800(unsigned reason,int rows,int layer,int group);
void veto800(unsigned flags);
bool hostBudget800();
struct HaroSplatKvState;
uint64_t quote770(uint64_t stores,uint64_t pages,uint64_t free_b,uint64_t reserve,uint64_t due);
bool prepare770(const std::vector<HaroSplatKvState*>&,uint64_t reserve,uint64_t due);
bool failed770();
void shutdown770();
void disableLegacy770();
bool pinResources770(bool pin,bool trace);
void begin770(void*,bool,int,int,const int*,int);
void record770(std::initializer_list<uintptr_t>);
void watch770(const void*,size_t);
int recapture770(void*);
void count770(int,int,int);
struct Scope770 {
    bool prior;
    static bool& active() { static thread_local bool enabled=false; return enabled; }
    explicit Scope770(bool on):prior(active()) { active()=on; }
    ~Scope770() { active()=prior; }
};
// Native VERIFY only. Never infer O from its matrix dimensions.
enum class Role778 : unsigned { None, Ordinary, Output, Stack, Down };
struct At778 { Role778 role=Role778::None; int layer=-1; int group=-1; };
inline At778& where778() { static thread_local At778 at; return at; }
struct RoleScope778 {
    At778 prior;
    bool on;
    RoleScope778(bool use, Role778 role,int layer,int group):prior{},on(use) {
        if (on) { prior=where778(); where778()={role,layer,group}; }
    }
    ~RoleScope778() { if (on) where778()=prior; }
};
struct Reg778 {
    const void *w, *qs, *d;
    int ni,no;
};
bool match778(const Reg778&);
void packing778(Reg778);
void call778(unsigned bit,int n,int type,std::initializer_list<uintptr_t> desc);
bool resource778(const char*,const void*,int,size_t,int,int,size_t,bool,bool,const void*);
bool kResources778();
bool tcResources778();
bool routeResources778();
bool resources782(int64_t context,int k);
bool checkPools782();
namespace mih { bool downResources778(); }
int selftest746();
uint64_t stage_key746();
struct HaroSplatKvState;
bool drain782(const HaroSplatKvState&);
void guard746(const HaroSplatKvState&,const int32_t*,int,int,void*);
void mark746(void*,const char*,int,int,int,int=0,const int32_t* = nullptr,int=0);
void bind746(void*,void*,unsigned long long,const char*);
void release746(void*);
void* select746(void*,void*,const char*);
void finish746(void*,void*,bool);
void stop746();

void begin746(int rows,int slots,const int* owners);
struct Edge790 {
    void* device=nullptr;
    void* recorded=nullptr;
    unsigned long long ticket=0;
};
Edge790 take790();
int stamp790(Edge790,void*);
void round746(int slots,int rows,const int* owners=nullptr,bool eligible=true);
void calibrate746(int slots);
void boundary790(int slot,int reason);
void eager790(bool fallback);
unsigned long long stdout790(unsigned long long begin=0);
void haro_splat_kv_v2_set_enabled(bool on);
bool haro_splat_kv_v2_enabled();
void haro_splat_kv_set_topk_pages_override(int n);  // 0 = unset (use env/default 32), 4..128 = CLI override
int  haro_splat_kv_topk_pages_override();
void  haro_splat_kv_set_certified_tail_eps_override(float eps);  // 0.0 = off (byte-identical baseline), clamped [0, 0.25]
float haro_splat_kv_certified_tail_eps_override();

// HW_INVARIANT: one 64-token router page can leave 63 extra hot positions.
// Check the signed ring ABI before adding either padding term.
inline int ri718_ring_capacity(int other,int64_t width,int recent) {
    if (other<=0 || width<0 || width>INT32_MAX || recent<0)
        throw std::overflow_error("RI718 invalid hot-ring plan");
    const int64_t need=width+int64_t(recent)+63;
    const int64_t aligned=(need+63)/64*64;
    if (aligned>INT32_MAX) throw std::overflow_error("RI718 hot-ring extent");
    return other>aligned ? other : int(aligned);
}
/// Native C++/CUDA Splat-KV Configuration (brand-clean HARO_SPLAT_KV_* env knobs).
/// Compresses cold QSA context between [sink_len, seq_len - recent_len) online during streaming prefill:
///   - Top `sal_frac` tokens per chunk by global novelty-norm score `(1 - cos(k, mean_k)) * (||v|| / mean(||v||))`
///     (ZERO query peeking!) preserved verbatim as exact salient primitives (`var=0, log_w=0`).
///   - Remaining background tokens merged in contiguous temporal groups of size `ratio` into Gaussian splat
///     primitives `(mu_k, diag_var_k, mu_v, log_w)`, scored in closed-form analytic Gaussian MGF attention:
///       logit(q, m) = (q . mu_k) / sqrt(D) + clamp((q^2 . var_k) / (2*D), 0, 6.0) + log_w
struct HaroSplatKvConfig {
    int ratio = 16;          ///< HARO_SPLAT_KV_RATIO (default 16; supports 8 or 16)
    float sal_frac = 0.08f;  ///< HARO_SPLAT_KV_SAL_FRAC (default 0.08)
    int chunk_size = 4096;   ///< HARO_SPLAT_KV_CHUNK (cold compression chunk B, default 4096)
    int sink_len = 64;       ///< HARO_SPLAT_KV_SINK (exact FP16 sink window, default 64)
    int recent_len = 512;    ///< HARO_SPLAT_KV_RECENT (exact FP16 hot recent window, default 512)
    int hot_cap = 9216;      ///< Circular FP16 hot ring capacity (>= recent_len + chunk_size + max_prefill_chunk + 512)
    int place_ord = -1;      ///< (F6): the state's QSA layer ordinal (set by qsa_state_init): the deferred VRAM page
                             ///< placement goes layer by layer across sessions, so the slots of a --batch get equal shares
    bool use_mgf = true;     ///< HARO_SPLAT_KV_MGF=1 (default ON; =0 uniform mean splat ablation control)
    bool use_q4 = true;      ///< HARO_SPLAT_KV_Q4=1 (compact Q4_0/U4 cold store: 0.916 GiB/1M @ r=16; =0 FP16)
    bool prefill_uncap = false; // RI-692 screened path only
    int prefill_top_chunks = 6; ///< HARO_SPLAT_KV_PF_TOP_CHUNKS (interior-chunk prefill screening; tail last-256 tokens always exact/sparse-2048!)
    int dilate_radius = 0;   ///< HARO_SPLAT_KV_DILATE (optional 1D local max-pool radius on salience scores; 0 = exact per-token)
    int topk_splits = 0;     ///< HARO_SPLAT_KV_TOPK_SPLITS (legacy split-level pruning; 0 = off)
    int sparse_topk = 2048;  ///< HARO_SPLAT_KV_TOPK_ENTRIES (entry-level Top-K sparse QSA softmax, default 2048; 0 = dense)
    int sparse_min_entries = 2048; ///< HARO_SPLAT_KV_SPARSE_MIN (cold entries threshold to engage Top-K sparse QSA; default 2048)
    int router_pages = 0;    ///< HARO_SPLAT_ROUTER_PAGES (pure-VRAM chunk router Top-M chunks; 0 = full-store exact scan)
    bool use_vnovel = true;  ///< HARO_SPLAT_KV_VNOVEL=1 (RoPE-free, YaRN-invariant semantic V-novelty salience; =0 legacy K-novelty)
    bool page_router_host = false; ///< HARO_SPLAT_PAGE_ROUTER=1 (64x VRAM Splat index + PCIe-mapped pinned Host-RAM Q4_0 exact pages)
    int router_topk_pages = 32;    ///< HARO_SPLAT_ROUTER_TOPK_PAGES (default 32 pages -> up to 64 unique w/ +/-1 halo = 4,096 exact tok/head)
    bool router_halo = true;       ///< HARO_SPLAT_ROUTER_HALO=1 (expand top pages by +/-1 neighbor for boundary-straddling needles)
    float router_z = 2.0f;         ///< HARO_SPLAT_ROUTER_Z (scale-invariant z-sigma multiplier for Gaussian page router)
    bool router_bg_tail = false;   ///< HARO_SPLAT_ROUTER_BG_TAIL=0 (default OFF for clean sparse QSA entropy)
    bool splat_tree = false;       ///< HARO_SPLAT_TREE=1 (2-level Barnes-Hut O(log N) Hierarchical Splat-Tree)
    int tree_topk_super = 128;     ///< HARO_SPLAT_TREE_TOPK (Level-1 top super-splats kept per (row, h_kv); default 128 -> 2048 leaves)
    bool gdn_spillover = false;    ///< HARO_SPLAT_GDN_SPILLOVER=1 (GDN innovation surprise -> Splat-KV/Page-Router spillover)
    float gdn_weight = 0.08f;      ///< HARO_SPLAT_GDN_WEIGHT (admissible z-score prior weight in page/tree router; default 0.08)
    int gdn_spill_pages = 6;       ///< HARO_SPLAT_GDN_SPILL_PAGES (max high-surprise outlier spillover pages reserved; default 6)
    float gdn_spill_z = 2.0f;      ///< HARO_SPLAT_GDN_SPILL_Z (z-score threshold for guaranteed outlier spillover; default 2.0)
    bool pr_fair_head = false;     ///< HARO_SPLAT_PR_FAIR_HEAD=1 (: fair per-head round-robin + clean mu_k + hybrid + recency spillover)
    float recency_bias = 0.0f;     ///< HARO_SPLAT_RECENCY_BIAS (: subtle late-page tie-breaker for temporal overwrites, e.g. 0.03)
    int pr_q3_host = -1;           ///< HARO_SPLAT_PR_Q3 (-1=auto >4.5M, 0=Q4_0 144B/vec, 1=Q3_0 112B/vec for 8M+ Host RAM fit!)
    bool cold_nope = false;        ///< HARO_SPLAT_COLD_NOPE=1 (Arm B: exact RoPE on hot window, 192-dim native NoPE on cold Splat-Tree pages)
    bool splat_v2 = false;         ///< RI-582 v2_i4 Clamped Quadrupole (--splat-v2 off|on|0|1, default off, 0 new HARO_* env vars)
    float certified_tail_eps = 0.0f; ///< RI-612 --splat-certified-tail-eps [0.0..0.25] (default 0.0 = exact unmodified baseline)

    static HaroSplatKvConfig from_env() {
        HaroSplatKvConfig c;
        if (const char* v = std::getenv("HARO_SPLAT_KV_RATIO"); v && v[0]) {
            int r = std::atoi(v);
            c.ratio = (r >= 2 && r <= 64) ? r : 16;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_SAL_FRAC"); v && v[0]) {
            float f = (float) std::atof(v);
            if (f >= 0.0f && f <= 0.50f) c.sal_frac = f;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_CHUNK"); v && v[0]) {
            int b = std::atoi(v);
            if (b >= 256 && b <= 8192 && (b % 64) == 0) c.chunk_size = b;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_SINK"); v && v[0]) {
            int s = std::atoi(v);
            if (s >= 0 && s <= 256) c.sink_len = s;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_RECENT"); v && v[0]) {
            int r = std::atoi(v);
            if (r >= 64 && r <= 2048) c.recent_len = r;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_MGF"); v && v[0]) {
            c.use_mgf = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV4"); v && v[0]) {
            c.use_q4 = (std::atoi(v) != 0);
        } else if (const char* v = std::getenv("HARO_SPLAT_KV_Q4"); v && v[0]) {
            c.use_q4 = (std::atoi(v) != 0);
        }
        if (const char* u=std::getenv("HARO_RI692_PF_SCREEN")) c.prefill_uncap = (u[0]=='1');
        if (const char* v = std::getenv("HARO_SPLAT_KV_PF_TOP_CHUNKS"); v && v[0]) {
            int tc = std::atoi(v);
            // The legacy selector accepts the historical range. The streaming
            // selector only requires space for the two recent chunks.
            if (c.prefill_uncap ? tc>=2 : (tc>=4 && tc<=128)) c.prefill_top_chunks = tc;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_DILATE"); v && v[0]) {
            int dr = std::atoi(v);
            if (dr >= 0 && dr <= 16) c.dilate_radius = dr;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_TOPK_SPLITS"); v && v[0]) {
            int ts = std::atoi(v);
            if (ts >= 0 && ts <= 96) c.topk_splits = ts;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_TOPK_ENTRIES"); v && v[0]) {
            int sk = std::atoi(v);
            if (sk >= 0 && sk <= 3072) c.sparse_topk = sk;
        } else if (const char* v = std::getenv("HARO_SPLAT_KV_SPARSE_TOPK"); v && v[0]) {
            int sk = std::atoi(v);
            if (sk >= 0 && sk <= 3072) c.sparse_topk = sk;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_SPARSE_MIN"); v && v[0]) {
            int sm = std::atoi(v);
            if (sm >= 0) c.sparse_min_entries = sm;
        }
        if (const char* v = std::getenv("HARO_SPLAT_ROUTER_PAGES"); v && v[0]) {
            int rp = std::atoi(v);
            if (rp >= 0 && rp <= 128) c.router_pages = rp;
        }
        if (const char* v = std::getenv("HARO_SPLAT_KV_VNOVEL"); v && v[0]) {
            c.use_vnovel = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_PAGE_ROUTER"); v && v[0]) {
            c.page_router_host = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_ROUTER_TOPK_PAGES"); v && v[0]) {
            int tp = std::atoi(v);
            if (tp >= 4 && tp <= 128) c.router_topk_pages = tp;
        }
        if (const int ov = haro_splat_kv_topk_pages_override(); ov >= 4 && ov <= 128) {
            c.router_topk_pages = ov;
        }
        if (const char* v = std::getenv("HARO_SPLAT_CERTIFIED_TAIL_EPS"); v && v[0]) {
            float eps = (float) std::atof(v);
            if (eps >= 0.0f && eps <= 0.25f) c.certified_tail_eps = eps;
        }
        if (const float ov = haro_splat_kv_certified_tail_eps_override(); ov > 0.0f && ov <= 0.25f) {
            c.certified_tail_eps = ov;
        }
        if (const char* v = std::getenv("HARO_SPLAT_ROUTER_HALO"); v && v[0]) {
            c.router_halo = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_ROUTER_Z"); v && v[0]) {
            float z = (float) std::atof(v);
            if (z >= 0.0f && z <= 8.0f) c.router_z = z;
        }
        if (const char* v = std::getenv("HARO_SPLAT_ROUTER_BG_TAIL"); v && v[0]) {
            c.router_bg_tail = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_TREE"); v && v[0]) {
            c.splat_tree = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_TREE_TOPK"); v && v[0]) {
            int tk = std::atoi(v);
            if (tk >= 16 && tk <= 256) c.tree_topk_super = tk;
        }
        if (const char* v = std::getenv("HARO_SPLAT_GDN_SPILLOVER"); v && v[0]) {
            c.gdn_spillover = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_GDN_WEIGHT"); v && v[0]) {
            float gw = (float) std::atof(v);
            if (gw >= 0.0f && gw <= 2.0f) c.gdn_weight = gw;
        }
        if (const char* v = std::getenv("HARO_SPLAT_GDN_SPILL_PAGES"); v && v[0]) {
            int sp = std::atoi(v);
            if (sp >= 0 && sp <= 16) c.gdn_spill_pages = sp;
        }
        if (const char* v = std::getenv("HARO_SPLAT_GDN_SPILL_Z"); v && v[0]) {
            float sz = (float) std::atof(v);
            if (sz >= 0.5f && sz <= 8.0f) c.gdn_spill_z = sz;
        }
        if (const char* v = std::getenv("HARO_SPLAT_PR_FAIR_HEAD"); v && v[0]) {
            c.pr_fair_head = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("HARO_SPLAT_RECENCY_BIAS"); v && v[0]) {
            float rb = (float) std::atof(v);
            if (rb >= 0.0f && rb <= 1.0f) c.recency_bias = rb;
        }
        if (const char* v = std::getenv("HARO_SPLAT_PR_Q3"); v && v[0]) {
            if (std::strcmp(v, "auto") == 0) c.pr_q3_host = -1;
            else c.pr_q3_host = (std::atoi(v) != 0) ? 1 : 0;
        }
        if (const char* v = std::getenv("HARO_SPLAT_COLD_NOPE"); v && v[0]) {
            c.cold_nope = (std::atoi(v) != 0);
        }
        c.splat_v2 = haro_splat_kv_v2_enabled();
        if (c.page_router_host && (haro::core::haro_slot_state_mih() || haro::core::haro_slot_compact_hot_cap())) {
            // RI-351a (HARO_SLOT_STATE_MIH=1 or asym-pool compact slot under HARO_GDN_STATE_Q8=1):
            // in page_router_host mode, pages flush every 64 tokens (not chunk_size=4096).
            // Compact batch slots shrink to hot_cap=1024 (~61.5 MiB w/ Q8-128 GDN, -160 MiB/slot!).
            if (haro::core::haro_slot_compact_hot_cap()) {
                int target_hot = 1024;
                if (const char* hv = std::getenv("HARO_SLOT_HOT_CAP"); hv && hv[0]) {
                    const int req = std::atoi(hv);
                    if (req >= 256 && req <= 9216) target_hot = ((req + 63) / 64) * 64;
                }
                const int min_safe = ((c.recent_len + 128 + 63) / 64) * 64;
                c.hot_cap = target_hot > min_safe ? target_hot : min_safe;
            } else {
                const int need_s = c.recent_len + 2560;
                c.hot_cap = need_s > 3072 ? need_s : 3072;
            }
        } else {
            const int need_hot = c.recent_len + c.chunk_size + 4608;
            c.hot_cap = need_hot > 9216 ? need_hot : 9216;
        }
        // RI718. The byte planner, state allocator and slots share this config.
        // Sink storage is separate. Preserve any larger reservation.
        // A partially filled flush unit still occupies live positions.
        const int unit=c.page_router_host ? 64 : c.chunk_size;
        if (unit<64 || c.recent_len<0 || int64_t(c.recent_len)+unit-64>INT32_MAX)
            throw std::overflow_error("tar29 invalid flush geometry");
        c.hot_cap=ri718_ring_capacity(c.hot_cap,haro::v095::ri708().pair_chunk,c.recent_len+(unit-64));
        return c;
    }

    int sal_per_chunk() const {
        int n = (int) ((double) chunk_size * (double) sal_frac + 0.9999);
        if (n < 1 && sal_frac > 0.0f) n = 1;
        if (n > chunk_size) n = chunk_size;
        return n;
    }

    int splat_per_chunk() const {
        const int bg = chunk_size - sal_per_chunk();
        return bg > 0 ? (bg + ratio - 1) / ratio : 0;
    }
};

/// 4-bit block geometry for D=256: 8 blocks of 32 values x 18 B (2B FP16 scale + 16B nibbles) = 144 B/head.
/// Signed block_q4_0: val = (int(q) - 8) * d   (for mu_k, mu_v)
/// Unsigned block_u4_0: val = float(q) * d     (for non-negative diag_var_k >= 0)
inline constexpr int kSplatQ4BlockElems = 32;
inline constexpr int kSplatQ4BlockBytes = 18;
inline constexpr int kSplatQ3BlockBytes = 14;   // 2B FP16 scale + 12B bit-planar 3-bit = 14 B/32 elems -> 112 B/head, 7168 B/page!
inline constexpr int kSplatDecodeSplits = 96;
inline constexpr int kSplatPerSplitTopK = 32;
inline constexpr int kSplatMaxRoutedPages = 128;
inline constexpr int kSplatRouterPageTok = 64;
inline constexpr int kSplatPrMaxSelPages = 128;
inline constexpr int kSplatPrMaxBatch = 16;
inline constexpr int kSplatPrPerHeadTopK = 4;  // per split per GQA head (8 heads x 4 = 32 cands/split)
inline constexpr int kSplatTreeFanout = 16;    // : 16 leaf pages (1024 tok) per Level-1 super-splat
inline constexpr int kSplatTreeL1Splits = 32;  // 32 splits for Level-1 super-splat scoring
inline constexpr int kSplatTreeL1PerHeadTopK = 8;  // 32 * 8 = 256 cands per GQA head
inline constexpr int kSplatTreeMaxSelSuper = 256;  // max selected super-splats per (row, h_kv)
inline constexpr int kSplatDetSumPages = 8;      // D-E1-7 det-sum: pages per ordered commit sub-batch (16 KiB scratch @ 2x256)
inline constexpr int kSplatGdnSpillCap = 16;       // : 8 global + 8 late-half recency high-surprise spillover slots

#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t haro_splat_vec_bytes(int head_dim, bool use_q4) {
    return use_q4 ? (uint64_t) (head_dim / kSplatQ4BlockElems) * kSplatQ4BlockBytes
                  : (uint64_t) head_dim * sizeof(uint16_t);
}

/// Per-QSA-layer persistent VRAM state for Native C++/CUDA Splat-KV.
/// When `enabled == false` (default `--splat-kv off`), 0 bytes allocated and 0 launches run.
struct HaroSplatKvState {
    bool private_flight=false; // launch-time tag; no on-disk representation
    bool enabled = false;
    HaroSplatKvConfig cfg;
    int head_dim = 256;
    int n_head_kv = 2;
    int64_t max_cells = 0;
    int64_t max_chunks = 0;
    int64_t max_sal = 0;
    int64_t max_splat = 0;

    // Exact FP16 hot storage (never compressed while active; 100% speculative rollback-safe)
    uint16_t* hot_sink_k = nullptr;   ///< [sink_len, H_kv, D] FP16
    uint16_t* hot_sink_v = nullptr;   ///< [sink_len, H_kv, D] FP16
    uint16_t* hot_ring_k = nullptr;   ///< [hot_cap, H_kv, D] FP16
    uint16_t* hot_ring_v = nullptr;   ///< [hot_cap, H_kv, D] FP16

    // Compact Cold Splat-KV Store (Q4_0 / U4 when cfg.use_q4, else FP16)
    // Indexed [h_kv][entry_idx][vec_bytes]
    uint8_t* sal_k = nullptr;         ///< [H_kv, max_sal, vec_bytes]
    uint8_t* sal_v = nullptr;         ///< [H_kv, max_sal, vec_bytes]
    uint8_t* splat_k = nullptr;       ///< [H_kv, max_splat, vec_bytes]
    uint8_t* splat_v = nullptr;       ///< [H_kv, max_splat, vec_bytes]
    uint8_t* splat_var = nullptr;     ///< [H_kv, max_splat, vec_bytes] (non-negative diag_var_k)
    uint16_t* splat_logw = nullptr;   ///< [H_kv, max_splat] FP16 log(w_m)

    // Per-chunk coarse centroid + variance + admissible salient bounding box for Native CUDA Splat-Page-Router
    uint16_t* chunk_mu_k = nullptr;       ///< [max_chunks, H_kv, D] FP16
    uint16_t* chunk_var_k = nullptr;      ///< [max_chunks, H_kv, D] FP16 (chunk diagonal variance for chunk-MGF routing)
    uint16_t* chunk_sal_min_k = nullptr;  ///< [max_chunks, H_kv, D] FP16 (admissible lower bound over chunk's salient keys)
    uint16_t* chunk_sal_max_k = nullptr;  ///< [max_chunks, H_kv, D] FP16 (admissible upper bound over chunk's salient keys)

    // Device scalars (CUDA-graph fixed address!): [0]=n_sal, [1]=n_splat, [2]=cold_end, [3]=n_chunks
    int32_t* d_counts = nullptr;

    // Reusable per-layer GPU compression scratch (~128 KiB)
    float* comp_mean_k = nullptr;     ///< [H_kv, D] FP32
    float* comp_mean_v = nullptr;     ///< [H_kv, D] FP32 (RoPE-free semantic V centroid)
    float* comp_mean_vn = nullptr;    ///< [H_kv] FP32
    float* comp_scores = nullptr;     ///< [H_kv, chunk_size] FP32
    uint8_t* comp_flags = nullptr;    ///< [H_kv, chunk_size] (1 = salient, 0 = background)
    int32_t* comp_bg_idx = nullptr;   ///< [H_kv, chunk_size] compacted background token indices

    // Host-side mirror of cold_end for zero-sync online streaming trigger in prefill & commit
    mutable int64_t host_cold_end = 0;

    // Live Splat-Page-Router (64x VRAM Splat index + PCIe-mapped pinned Host-RAM exact Q4_0 pages)
    // Stable device addresses. Descriptor contents change during graph replay.
    uint64_t* pin_desc770=nullptr;
    uint64_t* pin_epoch770=nullptr;
    uint64_t pin_binding770=0;
    int64_t pr_max_pages = 0;
    uint8_t* pr_mu_k = nullptr;       ///< [H_kv, pr_max_pages, 144] Q4_0 in VRAM
    uint8_t* pr_mu_v = nullptr;       ///< [H_kv, pr_max_pages, 144] Q4_0 in VRAM (min_k)
    uint8_t* pr_var_k = nullptr;      ///< [H_kv, pr_max_pages, 144] Q4_0 in VRAM (max_k)
    float* pr_sum_k = nullptr;        ///< [H_kv, 256] FP32 running sum of page means -> exact global mean_k!
    float* pr_det_mu = nullptr;       ///< D-E1-7 det-sum: [kSplatDetSumPages, H_kv, 256] FP32 per-page means of one commit sub-batch
    void* pr_host_pinned = nullptr;   ///< Pinned Host-RAM [2, H_kv, pr_max_pages, 64, pr_host_vec_bytes] (cudaHostAllocMapped)
    uint8_t* pr_host_k_dev = nullptr; ///< Mapped GPU device pointer to Host-RAM K pages
    uint8_t* pr_host_v_dev = nullptr; ///< Mapped GPU device pointer to Host-RAM V pages
    bool pr_use_q3 = false;           ///< : true when Host-RAM pages use Q3_0 (112 B/vec = 7168 B/page, 33.6 GiB @ 8M!)
    uint64_t pr_host_page_bytes = 9216ull; ///< 9216 B/page (Q4_0) or 7168 B/page (Q3_0)
    void* pr_pages_vram = nullptr;    ///< (A12): the exact pages in VRAM instead (cudaMalloc, HARO_SPLAT_PAGES_VRAM); then
                                      ///< pr_host_pinned is null and pr_host_k_dev / pr_host_v_dev point into this block

    // 2-Level Barnes-Hut Hierarchical Splat-Tree (fanout=16 -> 45 MiB @ 4.00M across 10L!)
    int64_t pr_max_super = 0;
    uint8_t* pr_tree_mu_k = nullptr;  ///< [H_kv, pr_max_super, 144] Q4_0 mean of child leaf means
    uint8_t* pr_tree_var_k = nullptr; ///< [H_kv, pr_max_super, 144] U4_0 diag variance of child leaf means (MGF!)
    uint8_t* pr_tree_min_k = nullptr; ///< [H_kv, pr_max_super, 144] Q4_0 admissible componentwise min of child min_k
    uint8_t* pr_tree_max_k = nullptr; ///< [H_kv, pr_max_super, 144] Q4_0 admissible componentwise max of child max_k

    // GDN-to-Splat High-Surprise Spillover (zero query peeking, ~280 KB/layer @ 4.00M!)
    float* hot_ring_surp = nullptr;   ///< [hot_cap] FP32 per-token GDN innovation L2 norm ||delta_t||_2
    float* pr_page_surp = nullptr;    ///< [pr_max_pages] FP32 per-page top-4 mean GDN innovation surprise
    float* pr_tree_surp = nullptr;    ///< [pr_max_super] FP32 admissible max(child pr_page_surp) for Level-1 tree
    float* pr_surp_stats = nullptr;   ///< [4] FP32 running [sum, sum_sq, count, reserved]
    int32_t* pr_spill_pages = nullptr;///< [kSplatGdnSpillCap] top non-adjacent global high-surprise page IDs
    float* pr_spill_vals = nullptr;   ///< [kSplatGdnSpillCap] corresponding surprise scores
    // Host provenance only. A successful fork inherits immutable cold units,
    // never any entries compressed independently after that fork.
    uint64_t cow_origin = 0;
    int64_t cow_until = 0;
    uint64_t page_generation = 0;  ///< In-memory only. Changes on reset and page replacement.
    void* pr_shadow = nullptr;        ///< RI-352 (HARO_SHADOW_RAM_FRAME=1, default OFF): double-buffered VRAM shadow frame
    void* pr_cow = nullptr;           ///< VM r59 (HARO_SPLAT_COW_PAGES=1): CUDA VMM 2 MiB copy-on-write page store
    // VM r108/r109/r110/r111 RI-373 Fused LOP3.LUT KV Page Pre-Scorer + 2-bit bilinear + CoDA-sticky (8 fields):
    int64_t pr_max_super64 = 0;
    uint32_t* pr_lop3_leaf_sig = nullptr;       ///< [H_kv, pr_max_pages, 8] 256-bit sign signatures (0.5 B/tok)
    uint32_t* pr_lop3_leaf_mag = nullptr;       ///< [H_kv, pr_max_pages, 8] 256-bit magnitude-bit signatures
    uint32_t* pr_lop3_super_or = nullptr;       ///< [H_kv, pr_max_super64, 8]
    uint32_t* pr_lop3_super_and = nullptr;      ///< [H_kv, pr_max_super64, 8]
    uint32_t* pr_lop3_super_sig = nullptr;      ///< [H_kv, pr_max_super64, 8]
    uint32_t* pr_lop3_super_or_m = nullptr;     ///< [H_kv, pr_max_super64, 8]
    float* pr_lop3_super_surp = nullptr;        ///< [pr_max_super64] max GDN surprise
    uint8_t* pr_lop3_sticky_super_age = nullptr;///< [H_kv, kMaxSuper64Smem] sticky cooldown age
    // RI-582 v2_i4 Clamped Quadrupole SoA side-arrays (nullptr / 0 B when --splat-v2 off):
    uint8_t* pr_quad_u_i4 = nullptr;            ///< [H_kv, pr_max_pages, D/2] packed signed INT4 principal axis (128 B @ D=256)
    uint16_t* pr_quad_meta = nullptr;           ///< [H_kv, pr_max_pages, 4] FP16 {u_scale, r_para, r_perp, pad} (8 B)
    // RI-572 zero-DMA shadow hit-rate probe (nullptr / 0 B when --qsa-shadow-probe 0):
    int32_t* pr_shadow_prev_sel = nullptr;      ///< [kSplatPrMaxBatch, H_kv, kSplatPrMaxSelPages + 1]
    unsigned long long* pr_shadow_cnt = nullptr;///< [4]: total_cur, hits_prev, resident_cur, cold_hits_prev
};

// Host-side preflight. c is either the exact mirror or a private projection
// through all prior sub-chunks of this session. No ring or CoW write here.
inline bool ri716_fits(const HaroSplatKvState& st,int64_t c,int64_t p,int64_t n,int64_t room) {
    if (!st.enabled) return true;
    const int64_t width=haro::v095::ri708().pair_chunk;
    const int64_t unit=st.cfg.page_router_host ? 64 : st.cfg.chunk_size;
    if (p<0 || p>INT32_MAX || n<=0 || n>room || n>INT32_MAX-p ||
        p>st.max_cells || n>st.max_cells-p || (width>0 && n>width) ||
        unit<1 || st.cfg.recent_len<0 || n+st.cfg.recent_len+unit-1>st.cfg.hot_cap) return false;
    if (!st.cfg.page_router_host) return true;
    const int s=st.cfg.sink_len,R=st.cfg.hot_cap;
    if (p<0 || p>INT32_MAX || n<=0 || n>room || n>INT32_MAX-p ||
        p>st.max_cells || n>st.max_cells-p || uint64_t(n)>SIZE_MAX/16384u ||
        s<0 || s>256 || R<=0 || c<s || (c>p && c>s) || (c-s)%64 ||
        p+n-c>R || st.cfg.recent_len<0 || (c-s)/64>st.pr_max_pages) return false;
    const int64_t avail=p+n-c-st.cfg.recent_len;
    return avail<=0 || avail/64<=st.pr_max_pages-(c-s)/64;
}

struct Ri716Meter {
    enum Part { Interior, Odd, Tail, Wait, Gather, Append, Final, FinalOdd, Route, Retrieve, Indirect, Staged, Merge, Hot734, Commit734 };
    void* timer=nullptr;
    int version=0, min_ring=INT32_MAX;
    void (*edge)(void*,Part)=nullptr;
    unsigned long long pairs=0, odd_rows=0, shared_slabs=0, v4_fallbacks=0;
    unsigned long long interior_rows=0, tail_rows=0, staged=0, restaged=0, slot_reads=0;
    unsigned long long final_calls=0, final_rows=0, final_pairs=0, final_odd=0;
    unsigned long long ind_rows=0, stage_rows=0, head2_rows=0;
    struct Stage723 { int64_t layer,p0,append,rows; bool q3; };
    unsigned* fault723=nullptr;
    static constexpr size_t ticket734=2u*(1u+kSplatPrMaxSelPages);
    int32_t* trace723=nullptr;
    size_t room723=0;
    int64_t layer723=-1,append723=0;
    std::vector<Stage723> log723;
    unsigned long long calls723=0,q3calls723=0,rows723=0,odd723=0,declined723=0;
    unsigned long long quad734=0,pipe734=0,sync734=0,rn734=0,hot734=0;
    unsigned long long direct734=0,staged734=0,single734=0,declined734=0;
    unsigned long long tries740=0, singleBatch740=0, branch740=0, shape740=0, shadow740=0;
    unsigned long long backend740=0, guard740=0, splitSS740=0, legacy740=0, commits740=0;
    unsigned long long ns740[3]{}, ss740=0, v2740=0, v3740=0, tree740=0, lop740=0, pairs740=0;
    long long peak_live=0, peak_raw=0;
    void begin(Part x) { if (edge) edge(timer,x); }
};
/// Exact byte budget for one QSA layer's HaroSplatKvState at `max_cells`.
uint64_t haro_splat_kv_state_bytes(int64_t max_cells, const QsaShapes& s, const HaroSplatKvConfig& cfg);

/// Carves `base` (device memory) into `st` and initializes metadata. Returns bytes consumed.
uint64_t haro_splat_kv_state_init(int64_t max_cells, const QsaShapes& s, const HaroSplatKvConfig& cfg,
                                  void* base, HaroSplatKvState& st);

/// Releases any pinned Host-RAM allocations owned by `st` (safe no-op if none).
void haro_splat_kv_state_destroy(HaroSplatKvState& st);
/// VM r59 (HARO_SPLAT_COW_PAGES=1): page stores in CUDA virtual memory, 2 MiB chunks in VRAM above the after-overlay
/// reserve, else host-located; chunks shared copy-on-write across sessions on admission/restore.
bool haro_splat_kv_cow_on();
/// VM r59: stderr summary of CoW chunks in VRAM/host RAM, shared mappings, and peaks (no-op when off).
void haro_splat_kv_cow_report(const char* why);
/// (F6): HARO_SPLAT_VRAM_AFTER_OVERLAY (default 1; it acts only with HARO_SPLAT_PAGES_VRAM=1). States created before
/// this call keep their exact pages in mapped host RAM; this call, made once the model, the MIH overlay, the prompt
/// buffers and the --batch lanes are allocated and before any decode graph is captured, moves whole page stores
/// (one layer state's K and V planes) into VRAM, layer by layer across sessions, while the VRAM left stays above the
/// reserve (HARO_SPLAT_PAGES_VRAM_RESERVE_MIB, default and floor 2048 in this mode); the rest stay in host RAM. Prints
/// the placement. Returns the number of layer states placed in VRAM (0 when nothing was deferred). Later calls: no-op.
int haro_splat_kv_place_pages_vram();
/// (A12): the parallel page selection against the old one-thread kernel on `n_cases` random inputs (ties, duplicate
/// and out-of-range pages, -1e30 / NaN / +-0 scores, spillover on and off, halo on and off, the and (fair head)
/// selections, 1..16 rows). Prints a summary; returns the number of (row, KV head) lists that differ (0 = identical).
int haro_splat_kv_select_selftest(int n_cases, unsigned long long seed);
/// with HARO_SPLAT_SELECT_SHADOW=1 / HARO_SPLAT_ATTEND_SHADOW=1, the live shadow checks' counters on stderr (a device
/// sync first: call between requests). A no-op otherwise.
void haro_splat_kv_shadow_report();
/// (A12): the 8-tokens-in-flight attend against the old split kernel on `n_cases` random pages, queries and hot rings
/// (Q4 pages; the Q3 path is the old loop in both). Prints a summary; returns the number of differing words (0 = identical).
/// also v3 (HARO_SPLAT_ATTEND_V3) against v2 on the same cases, every other case with Q3_0 pages; the count
/// returned covers both comparisons.
int haro_splat_kv_attend_selftest(int n_cases, unsigned long long seed);
/// (A14a'): times the attend variants (8/16/32 splits x 8/16 tokens in flight, v3) at 64K-like shapes; prints a
/// line per shape; returns 0 (or -1 on a CUDA error).
int haro_splat_kv_attend_bench(int reps);
/// RI723 GPU layout, arithmetic, guard and differential tests.
int haro_splat_hmma_selftest(bool v2=false);
/// Probe the exact decoder images before session allocation or any prompt writes.
bool haro_splat_hmma_preflight(int& selector, bool& scale_shift, int& ns, int& v3);
/// : the interior prompt-read attention v2 (tokens in flight), v3 (tokens decoded once per block) and v4 (four
/// heads a warp; also with two, bench only) against's kernel (HARO_SPLAT_PF_INTERIOR=v1|v2|v3|v4) on `n_cases` random
/// cases, then (bench_reps > 0) all timed at the cold 64K read's launch shape. Prints a summary;
/// returns the number of output words that differ (0 = identical), -1 on a CUDA error.
int haro_splat_kv_pf_interior_selftest(int n_cases, unsigned long long seed, int bench_reps,bool test_tail=false);

/// Resets sequence counters (`n_sal=0, n_splat=0, cold_end=sink_len, n_chunks=0`).
void haro_splat_kv_reset_cuda(HaroSplatKvState& st, void* stream);
bool haro_splat_ri572_shadow_probe_enabled();
bool haro_splat_ri572_shadow_probe_snapshot(const HaroSplatKvState& st, unsigned long long (&out)[4]);

/// Appends `T` contiguous FP32 (K, V) rows `[T, H_kv, D]` starting at position `p0` into FP16 hot sink/ring.
/// Optional `gdn_delta_sq` (`[T]` FP32) carries squared GDN innovation norm ||delta_t||_2^2 for spillover.
void haro_splat_kv_append_batch_cuda(const HaroSplatKvState& st, const float* k_f32, const float* v_f32,
                                     int64_t p0, int64_t T, void* stream, const float* gdn_delta_sq = nullptr);

/// CUDA-graph safe decode/verify append for `n_tok` rows reading positions from `step_dev[t*step_stride + kStepPos]`.
void haro_splat_kv_append_steps_cuda(const HaroSplatKvState& st, const float* k_f32, const float* v_f32,
                                     const int32_t* step_dev, int step_stride, int n_tok, void* stream);

/// Copies one FP16 cell `src_pos -> dst_pos` inside hot sink/ring (for Vortex-D `commit_tree`).
void haro_splat_kv_copy_cell_cuda(const HaroSplatKvState& st, int64_t src_pos, int64_t dst_pos, void* stream);

/// Online GPU Cold-Chunk Compressor: compresses `[cold_pos0 .. cold_pos0 + chunk_size)` from `hot_ring`
/// into `sal_k/v` + `splat_k/v/var/logw` + `chunk_mu_k` and updates `d_counts` atomically on GPU.
void haro_splat_kv_compress_chunk_cuda(const HaroSplatKvState& st, int64_t cold_pos0, void* stream);

/// Host-driven zero-sync trigger: compresses all newly cold chunks while `(seq_len - host_cold_end) >= recent_len + chunk_size`.
int haro_splat_kv_compress_ready_cuda(HaroSplatKvState& st, int64_t seq_len, void* stream);

/// Required scratch floats for `haro_splat_kv_attn_decode_cuda` for `max_rows` verify rows.
uint64_t haro_splat_kv_decode_scratch_floats(int max_rows, const QsaShapes& s);

/// Split-K Online Softmax + Closed-Form Analytic Gaussian MGF Decode Attention (CUDA-graph safe!).
/// Computes FP32 `out[n_rows, H_q, D]` over 100% of cold salient + splat entries + exact FP16 hot_sink + hot_ring.
/// tree_meta points to the entire device tree (tree::words). Router tiles rebase physical rows.
void haro_splat_kv_attn_decode_cuda(const HaroSplatKvState& st, const float* q_f32,
                                    const int32_t* step_dev, int step_stride, int n_rows,
                                    const int32_t* tree_meta, const QsaShapes& s,
                                    float* scratch, float* out_f32, void* stream, Origin746 origin=Origin746::Stock);

// The caller gathers the Euler-visible ancestors into this private hot
// view, then supplies a consecutive run from the global row banks. The
// router's internal scratch starts at zero even when global_first > 63.
bool haro_splat_kv_attn_forest_cuda(const HaroSplatKvState& st, const float* q,
                                    const int32_t* steps, int stride, int global_first,
                                    int rows, int total, const QsaShapes& s,
                                    float* scratch, float* out, void* stream);

// (A12): the same decode on staging lane `lane` (0..kSplatPrLanes-1). Calls on different lanes may run at once on
// different streams (a --batch window's slot runs); lanes 1.. exist after haro_splat_kv_ensure_lanes (outside a graph
// capture), otherwise the call uses lane 0's staging.
inline constexpr int kSplatPrLanes = 4;
/// (F6): stages for lanes 1 .. n_lanes-1 only (n_lanes = the --batch slots, at most kSplatPrLanes): a --batch 2
/// needs one extra stage, not three. Returns the lanes usable (1 + the extra stages allocated).
int haro_splat_kv_ensure_lanes(int n_head_kv, int n_lanes = kSplatPrLanes);
bool resource785();
bool lanes785();
bool overlap785(const HaroSplatKvState& a,const HaroSplatKvState& b,const float* q,
                const int32_t* steps,int stride,int na,int nb,const QsaShapes& s,
                float* out,void* main_stream,void* route_stream,void* fork,void* join);
/// RI-560 opt-in 1M splat-guided copy drafting (default OFF, --splat-copy-draft 0|1, env HARO_SPLAT_COPY_DRAFT).
bool haro_splat_ri560_copy_draft_enabled();
bool haro_splat_ri560_copy_core_ids_d2h(const HaroSplatKvState& st, int32_t* host_dst36,
                                        int32_t* owner_out, uint64_t* gen_out, void* stream);
void haro_splat_kv_attn_decode_lane_cuda(const HaroSplatKvState& st, const float* q_f32,
                                         const int32_t* step_dev, int step_stride, int n_rows,
                                         const int32_t* tree_meta, const QsaShapes& s,
                                         float* scratch, float* out_f32, void* stream, int lane, Origin746 origin=Origin746::Stock);

/// VM r60/r61 b16 (HARO_CASCADE_QSA, default on when HARO_SPLAT_COW_PAGES=1): one Splat-KV slot run for the cascade pass.
struct HaroSplatKvCascRun {
    const HaroSplatKvState* st = nullptr;
    const float* q = nullptr;
    const int32_t* step = nullptr;
    int step_stride = 0;
    int n_rows = 0;
    float* out = nullptr;
};
bool haro_splat_kv_cascade_ensure(int n_head_kv, int64_t max_pages);
bool haro_splat_kv_cascade_on();
bool haro_splat_kv_cascade_window_on();
int haro_splat_kv_attn_decode_cascade_cuda(const HaroSplatKvCascRun* runs, int n_runs, int shared_end, const QsaShapes& s, void* stream);
void haro_splat_kv_cascade_tick();

/// VM r106/r107/r108 RI-358b CoDA 100%-Lossless Speculative Host-KV Verification (--host-kv-coda auto|on|off|0|1, default 0).
void haro_splat_flight_host_only();
bool haro_splat_flight_leased(const HaroSplatKvState&);
bool haro_splat_prepare_append(HaroSplatKvState&,int64_t);
bool haro_splat_pending_flight(bool publish,void* stream);
void haro_splat_kv_coda_set_enabled(bool on);
bool haro_splat_kv_coda_enabled();
bool haro_splat_kv_coda_cache_active() noexcept;
void haro_splat_kv_coda_prepare();
void haro_splat_kv_r7f_policy(bool solo, bool auto_coda);
void haro_splat_kv_coda_prepare_policy(int mode, int64_t max_context, int n_kv_layers);
void haro_splat_kv_coda_report();
bool haro_splat_kv_coda_snapshot(uint64_t* out_host_lookups, uint64_t* out_coda_hits, uint64_t* out_coda_commits,
                                 uint64_t* out_dedup_pages, double* out_hit_rate, double* out_pcie_ratio);

/// VM r109 RI-380B L2::evict_first Streaming Cache Hint for Cold Host-KV Gather (--l2-evict-first 0|1, default 0).
void haro_splat_kv_l2_evict_first_set_enabled(bool on);
bool haro_splat_kv_l2_evict_first_enabled();

/// RI-419-L2 streaming L2::evict_first hint for cold Host-RAM Splat-KV gather loops (--splat-evict-first 0|1, default 0).
void haro_splat_kv_ri419_evict_first_set_enabled(bool on) noexcept;
bool haro_splat_kv_ri419_evict_first_enabled() noexcept;

/// VM r108/r109/r110/r111 RI-373 Fused LOP3.LUT KV Page Pre-Scorer (must be called BEFORE session_bytes()).
void haro_splat_kv_lop3_scorer_set_enabled(bool on);
bool haro_splat_kv_lop3_scorer_enabled();
void haro_splat_kv_lop3_coda_sticky_set_enabled(bool on);
bool haro_splat_kv_lop3_coda_sticky_enabled();
void haro_splat_kv_lop3_2bit_bilinear_set_enabled(bool on);
bool haro_splat_kv_lop3_2bit_bilinear_enabled();
void haro_splat_kv_o1_tree_set_enabled(bool on);
bool haro_splat_kv_o1_tree_enabled();
void haro_splat_kv_lop3_scorer_report();
void haro_splat_kv_lop3_snapshot(uint64_t* out_calls, uint64_t* out_pages, uint64_t* out_rescored,
                                 double* out_prune_rate, double* out_o1_hops);

/// VM r97/r114 p97 1-layer lookahead Splat-KV prefetch (HARO_SPLAT_PREFETCH=1, default OFF).
bool haro_p97_start(int q, const HaroSplatKvState& a, const HaroSplatKvState& b, void* stream);
void haro_p97_join(int q, void* stream);
void haro_p97_decode(const HaroSplatKvState& st, const float* q_f32,
                     const int32_t* step_dev, int step_stride, int n_rows,
                     const int32_t* tree_meta, const QsaShapes& s,
                     float* scratch, float* out_f32, void* stream, int lane, int q, int slot);
void haro_p97_report();

// Cross-Stream Splat-KV Page Coalescing (HARO_CROSS_STREAM_COALESCE=1, default OFF, CUDA-graph safe, bit-exact).
inline constexpr int kSplatCoalesceMaxStreams = 32;
inline constexpr int kSplatCoalesceMaxRows = 32;

struct HaroCoalesceStats {
    unsigned long long passes = 0;
    unsigned long long requested_pages = 0;
    unsigned long long unique_pcie_fetches = 0;
    unsigned long long pcie_bytes_saved = 0;
    unsigned long long cross_gen_coalesced_pages = 0;
    unsigned long long private_pages_uncoalesced = 0;
    uint32_t vram_broadcast_fanout_max = 0;
    uint32_t pad = 0;
};

struct HaroSplatCoalesceRun {
    const HaroSplatKvState* st = nullptr;
    const float* q_f32 = nullptr;
    const int32_t* step_dev = nullptr;
    int step_stride = 0;
    int n_rows = 0;
    const int32_t* tree_meta = nullptr;
    float* scratch = nullptr;
    float* out_f32 = nullptr;
    uint32_t origin_gen = 0;
    int32_t cert_pages = 0;  // complete pages, excluding sink, clamped at capture
};

bool haro_cross_stream_coalesce_on() noexcept;
int haro_splat_kv_ensure_coalesce(int n_head_kv, int max_rows = kSplatCoalesceMaxRows);
void haro_splat_kv_attn_decode_coalesced_cuda(const HaroSplatCoalesceRun* runs, int n_runs,
                                              const int32_t* d_cow_shared_end,
                                              const QsaShapes& s, void* stream);
bool haro_splat_kv_coalesce_stats_snapshot(HaroCoalesceStats* out);
void haro_splat_kv_coalesce_stats_reset();

// Per-prefill owner. The staging buffers and event handles never enter a slot snapshot.
struct SplatPrefetch {
    void *storage=nullptr, *start=nullptr, *done=nullptr;
    const HaroSplatKvState* owner=nullptr;
    uint64_t generation=0;
    int64_t position=-1, rows=0;
    int stage_cap723=0;
    int heads=0;
};
void splat_prefetch_begin(SplatPrefetch&,const HaroSplatKvState&,int64_t,int64_t,void*,void*);
void splat_prefetch_destroy(SplatPrefetch&);

/// Streaming Prefill Analytic MGF Splat-Attention for `T` prompt queries `[T, H_q, D]` at positions `[p0 .. p0 + T)`.
/// When `is_tail_chunk` is true and `scratch != nullptr` and `cfg.sparse_topk > 0`, runs exact Entry-Level Top-K
/// Sparse QSA Splat-KV on the tail <=256 prompt tokens so GDN/QSA state entering decode matches Qwen4 sparse-2048 entropy!
void haro_splat_kv_prefill_attn_cuda(const HaroSplatKvState& st, const float* q_f32,
                                     int64_t p0, int64_t T, bool is_tail_chunk,
                                     const QsaShapes& s, float* out_f32, void* stream,
                                     float* scratch = nullptr, const int32_t* steps_dev = nullptr,
                                     int step_stride = 0, int max_scratch_rows = 0, SplatPrefetch* prefetch = nullptr,
                                     Ri716Meter* meter = nullptr);

/// (HARO_TAKT_TRACE=1): Reset & read accumulated GPU %globaltimer ms spent in `splat_pr_gather_pcie_kernel` (G4_dma_page_ms).
void haro_splat_kv_takt_dma_reset();
double haro_splat_kv_takt_dma_ms_take();

/// Concurrent Slot Copy: Deep-copy `src` HaroSplatKvState (hot sink/ring, d_counts, host_cold_end, and
/// active Splat-Page-Router VRAM+pinned-Host pages or pure-VRAM Splat-KV4 tables up to `upto` tokens) into `dst`.
bool haro_splat_kv_copy_state_cuda(const HaroSplatKvState& src, HaroSplatKvState& dst, int64_t upto, void* stream);

/// RI-352 (HARO_SHADOW_RAM_FRAME=1, default OFF): Pump double-buffered contiguous Shadow RAM Frame for Splat-KV pages
/// between decode steps using ShadowRamFrame<64> + Phase 121 r* solver + acquire/release epoch fencing.
void haro_splat_shadow_frame_pump(HaroSplatKvState& st, uint64_t gpu_epoch);
bool haro_splat_shadow_stats_snapshot(haro::core::ShadowRamMetrics* out);
void haro_splat_shadow_stats_reset();

/// (F1): a conversation checkpoint's Splat-KV running state at `tokens` (the page-router layout only). Positional
/// state stays in place, as for the other K/V formats: the sink, the exact pages, the page statistics and the router
/// tree of complete Level-1 nodes are written once for their positions. The blob holds what a later append changes:
/// the counters (pages, cold end), the hot ring's uncompressed tail [cold_end, tokens) and its surprise values, the
/// running page-mean sum, the spillover statistics and list, and the one Level-1 tree node a later page can still
/// rebuild. 0 bytes with `why` set when the state cannot be checkpointed. The caller has synchronized the device.
uint64_t haro_splat_kv_ckpt_bytes(const HaroSplatKvState& st, int64_t tokens, const char** why);
bool haro_splat_kv_ckpt_save(const HaroSplatKvState& st, int64_t tokens, uint8_t* out, uint64_t n, const char** why);
/// The blob's own length (its header) when it belongs to `st` at `tokens`, else 0 with `why` set.
uint64_t haro_splat_kv_ckpt_check(const HaroSplatKvState& st, int64_t tokens, const uint8_t* in, uint64_t n,
                                  const char** why);
bool haro_splat_kv_ckpt_restore(HaroSplatKvState& st, int64_t tokens, const uint8_t* in, uint64_t n, const char** why);

}  // namespace haro::kernels

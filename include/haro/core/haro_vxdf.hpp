#pragma once
// include/haro/core/haro_vxdf.hpp - Clean-room native VXDF v5 (Vortex-D v0.5 / Eolo-v0.5) C++ CUDA loader & T_OPT T=8 tree verifier.
// Matches vortexd_v5_vxdf.py verbatim (256B header, 128B entries, 82 mixed FP32/Q8_0/Q6_0/Q4_0 tensors, 0B shared lm_head).

#include "haro/core/tree_layout.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace haro::vxdf {

inline constexpr uint32_t kVxdfMagic       = 0x46445856u;  // "VXDF" little-endian
inline constexpr uint32_t kVxdfVersion5    = 5u;
inline constexpr uint32_t kVxdfHeaderBytes = 256u;
inline constexpr uint32_t kVxdfEntryBytes  = 128u;
inline constexpr uint64_t kVxdfAlign       = 64ull;
inline constexpr int      kToptMaxNodes    = 16;

inline constexpr uint32_t kFlagAnalyticalFp64Rope = 1u << 0;
inline constexpr uint32_t kFlagSharedFullLmHead   = 1u << 1;
inline constexpr uint32_t kFlagDynamicTreeOpt     = 1u << 2;
inline constexpr uint32_t kFlagQ8Blk32            = 1u << 3;
inline constexpr uint32_t kFlagMih1Calibrated     = 1u << 4;
inline constexpr uint32_t kFlagDflashConv2        = 1u << 5;
inline constexpr uint32_t kFlagQ4Blk32            = 1u << 6;
inline constexpr uint32_t kFlagNative5Tap         = 1u << 7;
inline constexpr uint32_t kFlagQ6Blk32            = 1u << 8;
inline constexpr uint32_t kFlagL0L4FfnQ8          = 1u << 9;

enum class DType : uint32_t {
    FP32 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    Q6_0 = 3,
};

struct VxdfV5Config {
    uint32_t version = 5;
    uint32_t header_bytes = kVxdfHeaderBytes;
    uint32_t flags = 0;
    int hidden_size = 2048;
    int num_layers = 5;
    int num_heads = 16;
    int num_kv_heads = 2;
    int head_dim = 128;
    int ffn_size = 6144;
    int sliding_window = 2048;
    int conv_taps = 2;
    int conv_group_size = 16;
    int block_size = 8;
    int full_vocab_size = 248320;
    int mask_token_id = 248077;
    double rope_theta = 10000000.0;
    double rms_norm_eps = 1e-6;
    float output_multiplier = 1.0f;
    float cal_temp = 1.05f;
    float gamma_branch = 0.55f;
    float ent_blend = 0.20f;
    std::vector<int> taps_5;
    std::string source_tag;
    uint64_t dir_off = 0;
    uint64_t dir_bytes = 0;
    uint64_t data_off = 0;
    uint64_t total_bytes = 0;
};

struct VxdfTensorEntry {
    std::string name;
    DType dtype = DType::FP32;
    uint32_t ndim = 0;
    uint32_t shape[4] = {0, 0, 0, 0};
    uint64_t offset = 0;   // absolute file offset (64B aligned)
    uint64_t nbytes = 0;
};

struct VxdfV5File {
    VxdfV5Config cfg;
    std::vector<VxdfTensorEntry> tensors;
    std::string path;

    const VxdfTensorEntry* find(const std::string& name) const;
};

/// Parse & validate a real VXDF v5 binary file (256B header, 128B entries, exact byte size & alignment).
/// If `scan_finite == true`, verifies every FP32 value and Q8_0/Q6_0/Q4_0 FP16 block scale is finite (0 NaN/Inf).
bool parse_vxdf_v5_file(const std::string& path, VxdfV5File& out, std::string& err,
                        bool scan_finite = true, int64_t* out_nonfinite = nullptr);

/// Lossless bit-exact conversion of VXDF v5 Q6_0 (26 B / 32 elems, q in [-32, 31], fp16 d)
/// into standard GGML Q8_0 blocks (34 B / 32 elems, int8 q in [-32, 31], identical fp16 d).
/// Mathematical identity: zero quantization error!
void convert_q6_0_to_q8_0_exact(const uint8_t* src_q6, uint8_t* dst_q8, int64_t n_blocks);

// ---- Vortex-D v0.5 Spine-Plus-Leaves T=8 Tree Spec (Mode L / Mode T1 / Mode T_OPT) ----

enum class TreeMode : int {
    ModeL    = 0,  // Linear 8-token chain [0..7] (7 drafts, 0 branches)
    ModeT1   = 1,  // 7-token spine [0..6] + 1 branch leaf at slot 0 (node 7, parent=0)
    ModeTOpt = 2,  // Best-first optimal T=8 spine-plus-leaves tree (depth 2..6 + 1..5 leaves)
};

enum class NodeOrigin : uint8_t {
    Anchor  = 0,
    VortexD = 1,
    CopyPtr = 2,
    Engram  = 3,
    SelfSkip = 4,
    Lookahead = 5,
};

struct VxdfTreeSpec {
    int n_nodes = 1;                             // 1..48
    int spine_len = 1;                           // 1..48 (nodes 0..spine_len-1 form the main chain)
    int32_t token_id[haro::tree::wave] = {};        // node 0 = anchor, 1..spine_len-1 = spine, spine_len..n_nodes-1 = leaves
    int8_t parent[haro::tree::wave] = {};           // parent[0] = -1, parent[t] = t-1 (spine), parent[branch] < branch
    uint8_t depth[haro::tree::wave] = {};           // depth[0] = 0, depth[t] = depth[parent[t]] + 1
    uint64_t ancestor_mask[haro::tree::wave] = {};  // bit j set iff j is ancestor of i or j == i
    float cum_prob[haro::tree::wave] = {};          // estimated path probability from root
    NodeOrigin origin[haro::tree::wave] = {};       // origin of each node (Anchor / VortexD / CopyPtr / Engram)
    int32_t engram_bucket[haro::tree::wave] = {};   // >=0 if origin==Engram (for online anti-loop cooldown feedback)
    bool continuing=false;
    bool has_branches() const noexcept { return n_nodes > spine_len; }
};

struct ToptVerifyResult {
    int n_accepted = 0;                          // draft tokens accepted (0..31)
    int n_emitted = 0;                           // n_accepted + 1 (includes bonus token)
    int spine_keep = 1;                          // number of spine nodes in accepted path (1..spine_len)
    int accepted_leaf = -1;                      // >= spine_len if a branch leaf was accepted, else -1
    int copy_accepted = 0;                       // accepted draft tokens originating from M2 CopyPtr
    int engram_accepted = 0;                     // accepted draft tokens originating from M1 Engram
    int32_t tokens[haro::tree::wave + 1] = {};      // exact greedy tokens [0..n_emitted-1]
    int8_t path_nodes[haro::tree::wave] = {};       // accepted tree node indices starting at 0
};

/// One immutable price request and one caller-owned observation. No change to tree layout.
struct ToptDecision738 {
    int budget=0, rows=0, spine=0, p_budget=0, p_rows=0;
    double scaled_ms=0;
};
struct ToptPrice738 {
    int kv;
    ToptDecision738* result;
};

/// Build a Mode L, Mode T1, or Mode T_OPT T=8 spine-plus-leaves tree from Vortex-D v0.5's 7-slot
/// calibrated top-1/top-2 predictions and entropy head scores (using gamma_branch=0.55, ent_blend=0.20).
VxdfTreeSpec build_vxdf_tree(TreeMode mode, int32_t anchor_tok, int n_drafts,
                             const int32_t* tok1, const float* prob1,
                             const int32_t* tok2, const float* prob2,
                             const float* ent_pred,
                             float gamma_branch = 0.55f, float ent_blend = 0.20f,
                             int max_nodes = kToptMaxNodes, const ToptPrice738* shadow=nullptr);

/// Exact 100% lossless greedy verification of a VxdfTreeSpec against target argmax[0..n_nodes-1].
ToptVerifyResult verify_vxdf_tree_greedy(const VxdfTreeSpec& tree, const int32_t* target_argmax);

/// Parse HARO_VXDF_MODE env var ("L" / "T1" / "T_OPT", default "T_OPT").
TreeMode env_vxdf_tree_mode();

/// Parse HARO_VXDF_TREE_MAX env var (default 8; supports 8, 12, 16; clamped to [1..kToptMaxNodes]).
int env_vxdf_tree_max();

/// Parse HARO_VXDF_COPY_PTR env var (0 = off [default], 1 = M2 Zero-VRAM Context Copy Pointer).
bool env_vxdf_copy_ptr();

/// Parse HARO_VXDF_ENGRAM env var (0 = off [default], 1 = M1 Anti-Loop Engram-Draft).
bool env_vxdf_engram();

/// Parse HARO_VXDF_ADAPTIVE_T16 env var (1 = cost-aware T=9..16 trigger [default ON when TREE_MAX > 8], 0 = aggressive).
bool env_vxdf_adaptive_t16();

/// Parse HARO_VXDF_NEURAL_T16 env var (1 = Vortex-D Turbo Arm2 pure neural T=16 T_OPT tree using same v0.6 weights, default 0).
bool env_vxdf_neural_t16();

}  // namespace haro::vxdf

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace haro::core {

class WeightTable;

/// Native Trunk Overlay (`--trunk-overlay <safetensors>`):
/// Loads a BF16 trunk-only safetensors pack (e.g. ThinkingCap-Qwen4 310-tensor exact trunk pack)
/// and applies it strictly to the 12 allowed trunk projection families (GDN/QSA/shared-expert
/// dense Q8_0 matrices + ssm_alpha/ssm_beta BF16 tensors) at load time with +0 B extra VRAM
/// and 0.00 ms/tok runtime overhead.
///
/// Automatically detects `__metadata__["kind"]`:
///   - "exact" (default when kind=="exact"): exact BF16 replacement weights (0.000e+00 BF16 error)
///   - "additive" / "delta": additive BF16 delta weights (W_new = W_base + dW)
/// Automatically applies exact HF->GGUF GDN 32-V-head regrouping `(16, 2) -> (2, 16)` on HF-named
/// `linear_attn.{in_proj_qkv(V), in_proj_z, out_proj, in_proj_a, in_proj_b}` tensors.
///
/// Safety invariant: STRICTLY REJECTS any MoE expert, router, Vision, embedding, or lm_head tensor!
class HaroTrunkOverlay {
public:
    enum class Mode {
        ExactReplace = 0,
        AdditiveDelta = 1,
    };

    enum class LayoutPerm {
        None = 0,            ///< Direct row-major match (QSA + shared_expert)
        GdnQkvVHeads = 1,    ///< [8192, N]: Q[0:2048] + K[2048:4096] direct, V[4096:8192] 32x128 rows (16,2)->(2,16)
        GdnRowVHeads = 2,    ///< [4096, N]: 32x128 rows (16,2)->(2,16) (attn_gate / in_proj_z)
        GdnColVHeads = 3,    ///< [M, 4096]: 32x128 cols (16,2)->(2,16) (ssm_out / out_proj)
        GdnRowVScalars = 4,  ///< [32, N]:   32 rows (16,2)->(2,16) (ssm_alpha / ssm_beta)
    };

    struct Entry {
        std::string hf_name;
        std::string gguf_name;
        int64_t rows = 0;   ///< PyTorch ne_out == GGUF ne1
        int64_t cols = 0;   ///< PyTorch ne_in  == GGUF ne0
        uint64_t data_off = 0;   ///< byte offset from start of file
        uint64_t data_bytes = 0; ///< rows * cols * 2 (BF16)
        bool is_bf16_table = false; ///< true for ssm_alpha / ssm_beta (WeightTable Bf16InF32)
        LayoutPerm perm = LayoutPerm::None;
    };

    HaroTrunkOverlay() = default;
    ~HaroTrunkOverlay();
    HaroTrunkOverlay(const HaroTrunkOverlay&) = delete;
    HaroTrunkOverlay& operator=(const HaroTrunkOverlay&) = delete;

    /// Memory-maps the safetensors file, validates header + strict trunk-only allowlist.
    bool load(const std::string& path, std::string& err);
    void close();

    bool active() const { return !entries_.empty(); }
    Mode mode() const { return mode_; }
    const char* mode_name() const { return mode_ == Mode::ExactReplace ? "exact_replace" : "additive_delta"; }
    const std::string& path() const { return path_; }
    size_t tensor_count() const { return entries_.size(); }
    const std::vector<Entry>& entries() const { return entries_; }

    /// Look up by canonical GGUF tensor name (e.g. "blk.0.attn_qkv.weight").
    const Entry* find_gguf(const std::string& gguf_name) const;

    /// Raw pointer to BF16 payload of `e` inside the read-only mmap.
    const uint16_t* bf16_data(const Entry& e) const;

    /// Materialize the GGUF-ordered BF16 buffer for `e` (applying `e.perm` if HF->GGUF GDN head perm needed).
    void materialize_gguf_bf16(const Entry& e, std::vector<uint16_t>& out) const;

    /// Apply overlay entry `e` to a host Q8_0 buffer [ne1][ne0/32 blocks] into `dst_q8_0`.
    /// - ExactReplace: quantizes GGUF-ordered BF16 target directly to Q8_0 (GGML RNE)
    /// - AdditiveDelta: dequantizes Q8_0 base -> adds GGUF-ordered BF16 delta -> requantizes Q8_0
    bool apply_q8_0_host(const Entry& e, const void* src_q8_0, void* dst_q8_0,
                         int64_t ne0, int64_t ne1, std::string& err) const;

    /// Apply overlay entry `e` in native GGUF quantization (`Q8_0`=8, `Q4_K`=12, `Q6_K`=14) at +0 B VRAM.
    bool apply_native_quant_host(const Entry& e, const void* src_gguf, int ggml_type, void* dst_buf,
                                 int64_t ne0, int64_t ne1, std::string& err) const;

    /// Apply all BF16-table entries (`ssm_alpha.weight`, `ssm_beta.weight`) directly in-place
    /// onto resident `WeightKind::Bf16InF32` device buffers in `table` (+0 B VRAM, 0.000e+00 err).
    bool apply_bf16_table(WeightTable& table, std::string& err, int* applied_out = nullptr,
                          double* ms_out = nullptr) const;

    /// Pure host helper: map HF or GGUF tensor name to canonical GGUF trunk name + perm rule.
    /// Returns false if tensor is NOT in the 12-family trunk allowlist (rejects MoE/Vision/Router/etc.).
    static bool map_trunk_name(const std::string& raw_name, std::string& gguf_out,
                               bool& is_bf16_table, LayoutPerm& perm_out);

    /// Pure host helper: exact BF16 <-> FP32 conversion (IEEE-754 RNE).
    static float bf16_to_f32(uint16_t b);
    static uint16_t f32_to_bf16_rne(float f);

    /// Pure host helper: exact IEEE-754 FP16 <-> FP32 conversion (GGML Q8_0 scale).
    static float fp16_to_f32(uint16_t h);
    static uint16_t f32_to_fp16_rne(float f);

    /// Pure host helper: in-place BF16 additive delta on host buffers.
    static void add_bf16_inplace_host(uint16_t* base, const uint16_t* delta, size_t n);

private:
    std::string path_;
    Mode mode_ = Mode::ExactReplace;
    int fd_ = -1;
    const uint8_t* map_ = nullptr;
    size_t file_size_ = 0;
    std::vector<Entry> entries_;
    std::unordered_map<std::string, size_t> by_gguf_;
};

}  // namespace haro::core

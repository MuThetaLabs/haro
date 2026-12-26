// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2.hpp - Pure C++17 FITQ 2.0 (container version 2) manifest reader, sharded
// safetensors mmap loader, integrity verifier, normative 15-code decoder, and CPU
// A8 reference forward path. Zero GPU dependencies; Windows + POSIX portable.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace haro::fitq2 {

constexpr uint32_t kFormatVersion = 2u;
constexpr uint32_t kAlignBytes = 256u;
constexpr uint32_t kShardAlignBytes = 16384u;
constexpr uint32_t kDefaultA8BlockSize = 128u;
constexpr uint32_t kNumCodes = 15u;

constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

enum class CodeId : uint8_t {
    fq0p5 = 0,
    fq0p75 = 1,
    fq1 = 2,
    fq1p25 = 3,
    fq1p5 = 4,
    fq1p75 = 5,
    fq2 = 6,
    fq2p5 = 7,
    fq3 = 8,
    fq3p5 = 9,
    fq4 = 10,
    fq4p5 = 11,
    fq5 = 12,
    fq5p5 = 13,
    fq6 = 14,
};

enum class CodeFamily : uint8_t {
    V16_LIN = 0,
    V16_TERN = 1,
    U4_V8 = 2,
    Q2 = 3,
    Q3 = 4,
    Q4 = 5,
};

enum class StorageKind : uint8_t {
    packed = 0,
    plain8 = 1,
    int8row = 2,
    packedrow = 3,
    exact = 4,
    signs = 5,
};

enum class ExactDtype : uint8_t {
    BOOL = 0,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    F8_E4M3,
    F8_E5M2,
};

struct CodeSpec {
    CodeId id;
    const char* name;
    CodeFamily family;
    uint32_t V;
    uint32_t L;
    uint32_t kS_c;
    uint32_t f_bits;
    uint32_t kS;
    uint32_t sc;
    uint32_t delta;
    uint32_t W;
    uint32_t W_c;
    uint32_t W_f;
    uint32_t q_max;
    double centre;
    bool signed_i8_xor;
    uint32_t default_unit_hex;
};

constexpr std::array<CodeSpec, kNumCodes> kCodeSpecs = {{
    {CodeId::fq0p5,  "fq0p5",  CodeFamily::V16_LIN,  16, 32,  8, 0,  8, 1, 0,  4,  4,  0,   3,   1.5, false, 0x3F40BFF2u},
    {CodeId::fq0p75, "fq0p75", CodeFamily::V16_TERN, 16, 32, 12, 0, 12, 1, 0,  6,  6,  0,   2,   1.0, false, 0x3FA43882u},
    {CodeId::fq1,    "fq1",    CodeFamily::U4_V8,     8, 32,  8, 0,  8, 1, 0,  8,  8,  0,  15,   7.5, false, 0x3E56958Au},
    {CodeId::fq1p25, "fq1p25", CodeFamily::Q2,        8, 32, 10, 0, 10, 1, 0, 10, 10,  0,  30,  15.0, false, 0x3E18AD25u},
    {CodeId::fq1p5,  "fq1p5",  CodeFamily::Q2,        8, 32, 12, 0, 12, 1, 0, 12, 12,  0,  30,  15.0, false, 0x3E19EED5u},
    {CodeId::fq1p75, "fq1p75", CodeFamily::Q2,        4, 32,  7, 0,  7, 1, 0, 14, 14,  0,  30,  15.0, false, 0x3E24ED9Bu},
    {CodeId::fq2,    "fq2",    CodeFamily::Q3,        4, 32,  8, 0,  8, 1, 0, 16, 16,  0,  45,  22.5, false, 0x3E004030u},
    {CodeId::fq2p5,  "fq2p5",  CodeFamily::Q3,        4, 32, 10, 0, 10, 1, 0, 20, 20,  0,  45,  22.5, false, 0x3E05617Au},
    {CodeId::fq3,    "fq3",    CodeFamily::Q2,        4, 32,  8, 1, 12, 1, 8, 24, 16,  8,  38,  19.0, false, 0x3E18A01Cu},
    {CodeId::fq3p5,  "fq3p5",  CodeFamily::Q2,        4, 24,  6, 2, 14, 1, 4, 28, 12, 16,  42,  21.0, false, 0x3E14F4B8u},
    {CodeId::fq4,    "fq4",    CodeFamily::Q3,        4, 32,  8, 2, 16, 1, 4, 32, 16, 16,  57,  28.5, false, 0x3DF62ACFu},
    {CodeId::fq4p5,  "fq4p5",  CodeFamily::Q3,        4, 32, 10, 2, 18, 1, 4, 36, 20, 16,  57,  28.5, false, 0x3DFCE181u},
    {CodeId::fq5,    "fq5",    CodeFamily::Q3,        4, 32,  8, 3, 20, 4, 7, 40, 16, 24, 229, 114.5, true,  0x3D073D59u},
    {CodeId::fq5p5,  "fq5p5",  CodeFamily::Q3,        4, 24,  6, 4, 22, 3, 4, 44, 12, 32, 195,  97.5, true,  0x3D1DDC2Bu},
    {CodeId::fq6,    "fq6",    CodeFamily::Q4,        4, 32,  8, 4, 24, 3, 4, 48, 16, 32, 240, 120.0, true,  0x3D116618u},
}};

inline const CodeSpec& code_spec(CodeId id) noexcept {
    return kCodeSpecs[static_cast<size_t>(id)];
}

bool parse_code_id(const std::string& name, CodeId& out) noexcept;
bool parse_storage_kind(const std::string& name, StorageKind& out) noexcept;
bool parse_exact_dtype(const std::string& name, ExactDtype& out) noexcept;
uint32_t exact_dtype_bytes(ExactDtype dt) noexcept;
const char* storage_kind_name(StorageKind k) noexcept;
const char* exact_dtype_name(ExactDtype dt) noexcept;

void ring_word_counts(uint32_t n_steps, const CodeSpec& spec, uint32_t& wc, uint32_t& wf);
uint32_t row_words(uint32_t d, const CodeSpec& spec);

// Compact SHA-256 helper (lowercase 64-char hex output).
struct Sha256Digest {
    uint8_t bytes[32];
};
Sha256Digest sha256_bytes(const void* data, size_t n);
std::string sha256_hex(const void* data, size_t n);
std::string f32_be_hex(float v);

struct NamesConfig {
    std::string embedding;
    std::string experts;
    std::string head;
    std::string layers;
};

struct ShardInfo {
    std::string file;
    uint64_t bytes = 0;
    uint64_t data_offset = 0;
    std::string sha256;
    std::string group;
};

struct SourceFileInfo {
    std::string name;
    uint64_t bytes = 0;
    std::string sha256;
};

struct PartSpan {
    uint64_t file_offset = 0;
    uint64_t bytes = 0;
    std::string st_name;
    std::string dtype;
    std::vector<uint64_t> shape;
};

struct TensorRecord {
    std::string name;
    StorageKind kind = StorageKind::exact;
    int64_t layer = 0;
    std::string role;
    std::vector<uint64_t> shape;
    uint32_t shard = 0;
    std::map<std::string, std::string> parts;

    // Kind-specific fields (FORMAT.md Section 1.3)
    CodeId code = CodeId::fq2;
    std::string effort;
    float unit = 0.0f;
    uint32_t rot_in = 1;
    uint32_t rot_out = 1;
    std::string sign_in;     // empty iff rot_in == 1 (JSON null)
    std::string tile_order;  // "input_major" for packed
    ExactDtype dtype = ExactDtype::F32;
    uint64_t n = 0;          // for signs
    uint64_t block = 0;      // for signs

    std::string expected_sha256;
    std::map<std::string, PartSpan> part_spans;
};

struct Manifest {
    std::string format;
    uint32_t version = 0;
    std::string tile_order;
    std::string snapshot;
    NamesConfig names;
    bool has_partial = false;
    bool partial_is_null = true;
    std::vector<int64_t> partial_layers;
    bool partial_ends = false;
    bool has_trim = false;
    bool a8_is_null = false;
    uint32_t a8_block_size = kDefaultA8BlockSize;
    std::vector<std::string> required_features;
    std::vector<ShardInfo> shards;
    std::map<std::string, SourceFileInfo> source_files;
    std::map<std::string, TensorRecord> tensors;
    std::string weights_sha256;
    std::string signature;
};

struct OpenOptions {
    bool verify_shard_sha256 = true;
    bool verify_tensor_sha256 = true;
    bool allow_partial = false;
    bool allow_trim = false;
    std::set<std::string> skip_shard_groups;
};

struct MappedShard {
    const uint8_t* base = nullptr;
    size_t size = 0;
#ifdef _WIN32
    void* file_handle = nullptr;
    void* map_handle = nullptr;
#endif
};

class Checkpoint {
    std::string dir_;
    Manifest manifest_;
    std::vector<MappedShard> shards_;
    bool shards_released_ = false;

public:
    Checkpoint() = default;
    Checkpoint(const Checkpoint&) = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;
    Checkpoint(Checkpoint&& other) noexcept;
    Checkpoint& operator=(Checkpoint&& other) noexcept;
    ~Checkpoint();

    void close() noexcept;
    // Unmaps & closes all mapped shard handles while preserving manifest metadata.
    // Returns total bytes released; idempotent. Subsequent part_data() calls return nullptr.
    uint64_t release_shards() noexcept;

    const std::string& dir() const noexcept { return dir_; }
    const Manifest& manifest() const noexcept { return manifest_; }

    bool has_tensor_loaded(const std::string& name) const noexcept;
    bool verify_tensor_sha256(const std::string& name, std::string& err) const;
    const uint8_t* part_data(const std::string& name, const std::string& part, uint64_t* bytes_out = nullptr) const;
    const TensorRecord& tensor(const std::string& name) const;

    // Decode any v2 tensor. For packed/plain8: fills q_u8 (if non-null), rot_f32 (if non-null), orig_f32 (if non-null).
    // For int8row/packedrow: fills q_u8 and values in rot_f32/orig_f32.
    // For exact: fills converted f32 in rot_f32/orig_f32 (and raw bytes accessible via part_data).
    // For signs: fills 0/1 uint8 bits in q_u8 and +1/-1 float32 in rot_f32/orig_f32.
    void decode_tensor(
        const std::string& name,
        std::vector<uint8_t>* q_u8,
        std::vector<float>* rot_f32,
        std::vector<float>* orig_f32) const;

    friend Checkpoint open_checkpoint(const std::string& dir, const OpenOptions& opts);
};

// Parses and validates fitq_manifest.json (structural rules, signature, and weights_sha256)
// WITHOUT opening or mmapping safetensors shards.
Manifest parse_manifest_file(const std::string& manifest_path, const OpenOptions& opts = {});

// Opens a FITQ 2.0 folder (or fitq_manifest.json path). Throws std::runtime_error on any rule violation.
Checkpoint open_checkpoint(const std::string& dir, const OpenOptions& opts = {});

// Computes the normative float-free v2 weights_sha256 preimage & digest (FORMAT.md Section 1.2).
std::string compute_weights_sha256_v2(const Manifest& m);

// Normative ring/tile/matrix CPU decoders (FORMAT.md Sections 1.3, 2, 3).
void check_ring_pad_bits(const uint32_t* words, size_t n_words, const CodeSpec& spec, uint32_t n_steps);

void decode_ring_u8(
    const uint32_t* words,
    size_t n_words,
    const CodeSpec& spec,
    uint32_t n_steps,
    uint8_t* q_out,
    bool check_pad_bits = true);

void decode_packed_tile_u8(const uint32_t* tile_words, const CodeSpec& spec, uint8_t* q_out_256);

void decode_packed_matrix_f32(
    const uint32_t* streams,
    const float* s_row,
    const uint32_t* in_signs,
    const uint32_t* out_signs,
    uint32_t rows,
    uint32_t cols,
    const CodeSpec& spec,
    float unit,
    uint32_t rot_in,
    uint32_t rot_out,
    uint8_t* q_out,
    float* rot_f32,
    float* orig_f32);

// FP32 normalized Sylvester Hadamard H_b / sqrt(b) along last axis (b power of 2 dividing cols).
void fwht_f32(float* x, size_t rows, size_t cols, size_t block);
void fwht_f64(double* x, size_t rows, size_t cols, size_t block);

// Normative FP32 ties-to-even block-b_a8 dynamic INT8 activation quantization (FORMAT.md Section 4).
void rotate_and_quantize_a8_cpu(
    const float* x,
    const uint32_t* in_signs,
    uint32_t m,
    uint32_t k,
    uint32_t rot_in,
    uint32_t b_a8,
    float* x_rot_out,
    int8_t* x_q_out,
    float* x_scale_out,
    int32_t* x_block_sum_out);

// Exact int32 dot_u8 (and optional dot_s8 for signed_i8_xor codes) + factored-centre epilogue + rot_out unrotation.
void forward_packed_a8_cpu(
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_block_sum,
    const uint8_t* q_u8,
    const float* s_row,
    const uint32_t* out_signs,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t rot_out,
    uint32_t b_a8,
    const CodeSpec& spec,
    float unit,
    int32_t* dot_u8_out,
    int32_t* dot_s8_out,
    float* y_rot_out,
    float* y_out);

} // namespace haro::fitq2

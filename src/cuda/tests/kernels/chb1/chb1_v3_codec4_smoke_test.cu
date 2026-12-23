// tests/kernels/chb1/chb1_v3_codec4_smoke_test.cu -: CHB1 v3 Codec 4 (TQT 4.125 bpw) smoke / parity test against Haro's
// vendored copies of gv-chb1-v3-tqt-haro-port-r2 (include/haro/kernels/chb1/, src/kernels/cuda/chb1/; every file byte-identical
// to the port's SHA256SUMS) and the port's encoder reference (tests/kernels/chb1/tqt_ref.hpp, TQT-CLAMP-1).  Needs no pack file.
//
//   chb1_v3_codec4_smoke_test [V2_DIR V3_DIR]        exit 0 all pass, 1 a check failed, 3 refused / no device
//
//   S1  role parity: a 128 x 128 role (128 blocks of random weights) encoded by tqt_ref, packed by tqt4_pack_role; the GPU role
//       decoder chb1_v3_tqt_unpack_role_cuda == the CPU twin tqt4_unpack_role_cpu byte for byte in FP32, BF16, FP16 and Q8_0;
//       d_err == 0.
//   S2  TQT-CLAMP-1 (0x7BFF): a 64 x 64 role whose blocks have RMS 7.5e4 .. 1e12 encodes to finite scales <= 0x7BFF (none 0); the
//       GPU decode == the CPU decode in all 4 layouts, and no output element is Inf / NaN.
//   S3  device error path: a corrupted role tag gives d_err = (1 << 8) | kTqt4ErrTag and leaves the output untouched.
//   S4  (only with V2_DIR V3_DIR, the packs of the port's scripts/run_cpu_tests.sh) every *.chb1 in both directories opens with
//       Chb1V3PackView; per layer, the v3 expert API == the CPU dispatcher chb1_v3_unpack_expert_cpu; on version-2 packs the
//       unmodified v2 kernel chb1_v2_decompress_expert_cuda == the v3 dispatcher byte for byte (v2 compatibility).
//   S5  information: FP32 decode time and Gweight/s of one 2048 x 512 role (median of 20).: the role is packed from synthetic
//       codes (splitmix64) and finite FP16 scales by tqt4_pack_role, not encoded by tqt_ref ('s encode of 8,192 blocks took about
//       12 min on the laptop CPU); S5 also checks that every timed decode returned true and that the decoded weights are finite.
// Refuses before any CUDA call when CHB1_FORBID_GPU=1 or the host name (COMPUTERNAME / HOSTNAME) is the production host.
#include "chb1_v3_cuda.hpp"
#include "chb1_v3_pack.hpp"
#include "tqt_ref.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

using namespace haro::channel_b_v3;
namespace v2n = haro::channel_b_v2;
namespace ref = chb1v3::tqt;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

#define CU(x)                                                                                             \
    do {                                                                                                  \
        const cudaError_t e_ = (x);                                                                       \
        if (e_ != cudaSuccess) {                                                                          \
            std::printf("CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

struct Role {
    uint32_t rows = 0, cols = 0;
    std::vector<uint8_t> bytes;
    std::vector<uint16_t> scales;
};

// Encode rows x cols weights (row-major, 128-weight blocks) with the port's reference encoder and pack one Codec 4 role.
Role encode_role(uint32_t rows, uint32_t cols, const std::vector<float>& w) {
    Role r;
    r.rows = rows;
    r.cols = cols;
    const size_t nb = (size_t) rows * cols / 128u;
    std::vector<uint8_t> codes(nb * 64u);
    r.scales.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
        const ref::EncodedBlock e = ref::encode_block(&w[128u * b], 3);
        std::memcpy(&codes[64u * b], e.B.data(), 64u);
        r.scales[b] = e.scale;
    }
    std::string err;
    if (!tqt4_pack_role(rows, cols, codes.data(), codes.size(), r.scales.data(), r.scales.size(), r.bytes, err)) {
        std::printf("tqt4_pack_role: %s\n", err.c_str());
        std::exit(1);
    }
    return r;
}

// a valid Codec 4 role without the encoder: any code byte decodes (the format has no invalid code), and every scale is a
// finite normal FP16 in [2^-8, 2^-7) (exponent 7, any mantissa), so the decoded weights stay finite.
Role synthetic_role(uint32_t rows, uint32_t cols, uint64_t seed) {
    Role r;
    r.rows = rows;
    r.cols = cols;
    const size_t nb = (size_t) rows * cols / 128u;
    std::vector<uint8_t> codes(nb * 64u);
    r.scales.resize(nb);
    uint64_t s = seed;
    auto next = [&s]() {   // splitmix64
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    for (size_t i = 0; i < codes.size(); i += 8) {
        const uint64_t v = next();
        std::memcpy(&codes[i], &v, 8);
    }
    for (size_t b = 0; b < nb; ++b) r.scales[b] = (uint16_t) ((7u << 10) | (uint32_t) (next() & 0x3FFu));
    std::string err;
    if (!tqt4_pack_role(rows, cols, codes.data(), codes.size(), r.scales.data(), r.scales.size(), r.bytes, err)) {
        std::printf("tqt4_pack_role: %s\n", err.c_str());
        std::exit(1);
    }
    return r;
}

struct Decoded {
    std::vector<float> f32;
    std::vector<uint16_t> bf16, fp16;
    std::vector<v2n::Chb1BlockQ8_0> q8;
    uint32_t derr = 0xFFFFFFFFu;
};

Decoded decode_cpu(const Role& r) {
    const size_t n = (size_t) r.rows * r.cols;
    Decoded d;
    d.f32.resize(n);
    d.bf16.resize(n);
    d.fp16.resize(n);
    d.q8.resize(n / 32u);
    std::string err;
    if (!tqt4_unpack_role_cpu(r.bytes.data(), r.bytes.size(), r.rows, r.cols, d.f32.data(), d.bf16.data(), d.fp16.data(), d.q8.data(),
                              err)) {
        std::printf("tqt4_unpack_role_cpu: %s\n", err.c_str());
        std::exit(1);
    }
    d.derr = 0u;
    return d;
}

// GPU decode of a role (copied to a 256-byte aligned device buffer); outputs pre-filled with the sentinel 0x7F.
Decoded decode_gpu(const std::vector<uint8_t>& bytes, uint32_t rows, uint32_t cols) {
    const size_t n = (size_t) rows * cols;
    uint8_t* d_role = nullptr;
    float* d_f = nullptr;
    uint16_t *d_b = nullptr, *d_h = nullptr;
    v2n::Chb1BlockQ8_0* d_q = nullptr;
    uint32_t* d_err = nullptr;
    CU(cudaMalloc(&d_role, bytes.size()));
    CU(cudaMemcpy(d_role, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    CU(cudaMalloc(&d_f, n * 4u));
    CU(cudaMalloc(&d_b, n * 2u));
    CU(cudaMalloc(&d_h, n * 2u));
    CU(cudaMalloc(&d_q, n / 32u * sizeof(v2n::Chb1BlockQ8_0)));
    CU(cudaMalloc(&d_err, 4u));
    CU(cudaMemset(d_f, 0x7F, n * 4u));
    CU(cudaMemset(d_b, 0x7F, n * 2u));
    CU(cudaMemset(d_h, 0x7F, n * 2u));
    CU(cudaMemset(d_q, 0x7F, n / 32u * sizeof(v2n::Chb1BlockQ8_0)));
    CU(cudaMemset(d_err, 0xFF, 4u));
    std::string err;
    const bool ok = chb1_v3_tqt_unpack_role_cuda(d_role, bytes.size(), rows, cols, d_f, d_b, d_h, d_q, d_err, nullptr, err);
    if (!ok) std::printf("chb1_v3_tqt_unpack_role_cuda: %s\n", err.c_str());
    CU(cudaDeviceSynchronize());
    Decoded d;
    d.f32.resize(n);
    d.bf16.resize(n);
    d.fp16.resize(n);
    d.q8.resize(n / 32u);
    CU(cudaMemcpy(d.f32.data(), d_f, n * 4u, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(d.bf16.data(), d_b, n * 2u, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(d.fp16.data(), d_h, n * 2u, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(d.q8.data(), d_q, n / 32u * sizeof(v2n::Chb1BlockQ8_0), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(&d.derr, d_err, 4u, cudaMemcpyDeviceToHost));
    CU(cudaFree(d_role));
    CU(cudaFree(d_f));
    CU(cudaFree(d_b));
    CU(cudaFree(d_h));
    CU(cudaFree(d_q));
    CU(cudaFree(d_err));
    if (!ok) d.derr = 0xFFFFFFFEu;
    return d;
}

size_t diff_bytes(const void* a, const void* b, size_t n) {
    const uint8_t* x = static_cast<const uint8_t*>(a);
    const uint8_t* y = static_cast<const uint8_t*>(b);
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += x[i] != y[i];
    return c;
}

bool same_decoded(const Decoded& g, const Decoded& c, const char* label) {
    const size_t df = diff_bytes(g.f32.data(), c.f32.data(), g.f32.size() * 4u);
    const size_t db = diff_bytes(g.bf16.data(), c.bf16.data(), g.bf16.size() * 2u);
    const size_t dh = diff_bytes(g.fp16.data(), c.fp16.data(), g.fp16.size() * 2u);
    const size_t dq = diff_bytes(g.q8.data(), c.q8.data(), g.q8.size() * sizeof(v2n::Chb1BlockQ8_0));
    std::printf("    %s: differing bytes FP32 %zu, BF16 %zu, FP16 %zu, Q8_0 %zu; d_err 0x%x\n", label, df, db, dh, dq, g.derr);
    return df == 0 && db == 0 && dh == 0 && dq == 0 && g.derr == 0u;
}

std::vector<uint8_t> read_all(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// S4: one pack; returns false on any mismatch.
bool pack_parity(const std::filesystem::path& path) {
    const auto buf = read_all(path);
    Chb1V3PackView pv;
    std::string err;
    if (!pv.open_and_validate(buf.data(), buf.size(), err)) {
        std::printf("    %s: refused by Chb1V3PackView (%s)\n", path.filename().string().c_str(), err.c_str());
        return false;   // the packs of V2_DIR / V3_DIR (not the neg/ subfolder) must all open
    }
    uint8_t* d_pack = nullptr;
    CU(cudaMalloc(&d_pack, buf.size()));
    CU(cudaMemcpy(d_pack, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    bool ok = true;
    for (uint32_t l = 0; l < pv.hdr.n_layers && ok; ++l) {
        const v2n::Chb1V2LayerMeta& lm = pv.layers[l];
        v2n::Chb1V2DeviceLayerMeta dm{};
        dm.codec_id = lm.codec_id;
        dm.roles_mask = lm.roles_mask;
        dm.decompressed_layout = pv.layer_layout(l);
        dm.n_embd = pv.hdr.n_embd;
        dm.n_ff = pv.hdr.n_ff;
        dm.meta_bytes = lm.meta_bytes;
        dm.d_meta = d_pack + lm.meta_off;
        const size_t slot = 3u * v2n::chb1_v2_role_runnable_bytes(pv.hdr.n_ff, pv.hdr.n_embd, dm.decompressed_layout);
        uint8_t *d_v3 = nullptr, *d_v2 = nullptr;
        CU(cudaMalloc(&d_v3, slot));
        CU(cudaMalloc(&d_v2, slot));
        std::vector<uint8_t> g3(slot), g2(slot), cpu(slot);
        for (uint32_t e = 0; e < pv.hdr.n_expert && ok; ++e) {
            const v2n::Chb1V2ExpertDesc& d = pv.expert_desc(l, e);
            const uint8_t* src = d_pack + pv.hdr.payload_off + d.payload_rel_off;
            CU(cudaMemset(d_v3, 0xCD, slot));
            ok = ok && chb1_v3_decompress_expert_cuda(src, d, dm, d_v3, nullptr, err);
            ok = ok && chb1_v3_unpack_expert_cpu(pv, l, e, cpu.data(), err);
            CU(cudaDeviceSynchronize());
            CU(cudaMemcpy(g3.data(), d_v3, slot, cudaMemcpyDeviceToHost));
            ok = ok && diff_bytes(g3.data(), cpu.data(), slot) == 0;
            if (ok && pv.hdr.version == 2u) {   // v2 compatibility: the unmodified v2 kernel gives the same bytes
                CU(cudaMemset(d_v2, 0xCD, slot));
                ok = v2n::chb1_v2_decompress_expert_cuda(src, d, dm, d_v2, nullptr, err);
                CU(cudaDeviceSynchronize());
                CU(cudaMemcpy(g2.data(), d_v2, slot, cudaMemcpyDeviceToHost));
                ok = ok && diff_bytes(g2.data(), g3.data(), slot) == 0;
            }
            if (!ok) std::printf("    %s layer %u expert %u: mismatch (%s)\n", path.filename().string().c_str(), l, e, err.c_str());
        }
        CU(cudaFree(d_v3));
        CU(cudaFree(d_v2));
    }
    CU(cudaFree(d_pack));
    std::printf("    %s: version %u, %u layers: %s\n", path.filename().string().c_str(), pv.hdr.version, pv.hdr.n_layers,
                ok ? "v3 expert API == CPU dispatcher" : "MISMATCH");
    return ok;
}

bool refused_host() {
    const char* forbid = std::getenv("CHB1_FORBID_GPU");
    if (forbid != nullptr && std::strcmp(forbid, "1") == 0) return true;
    for (const char* k : {"COMPUTERNAME", "HOSTNAME"}) {
        const char* h = std::getenv(k);
        if (h != nullptr && (std::strcmp(h, "forbidden-gpu-host") == 0 || std::strcmp(h, "FORBIDDEN-GPU-HOST") == 0)) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (refused_host()) {
        std::printf("chb1_v3_codec4_smoke_test: refused (CHB1_FORBID_GPU=1 or host the production host)\n");
        return 3;
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("SKIPPED: no CUDA device (this is not a pass)\n");
        return 3;
    }
    cudaDeviceProp prop{};
    CU(cudaGetDeviceProperties(&prop, 0));
    std::printf("chb1_v3_codec4_smoke_test: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    std::mt19937_64 rng(20261205);
    std::normal_distribution<double> nd(0.0, 1.0);

    std::printf("[S1 role parity 128 x 128]\n");
    {
        std::vector<float> w(128u * 128u);
        for (float& x : w) x = (float) (0.02 * nd(rng));
        const Role r = encode_role(128, 128, w);
        check(same_decoded(decode_gpu(r.bytes, r.rows, r.cols), decode_cpu(r), "GPU vs CPU"),
              "S1 GPU role decode == CPU twin in FP32 / BF16 / FP16 / Q8_0, d_err 0");
    }

    std::printf("[S2 TQT-CLAMP-1 64 x 64, RMS 7.5e4 .. 1e12]\n");
    {
        const double levels[] = {7.5e4, 8.5e4, 1.0e6, 1.0e12};
        std::vector<float> w(64u * 64u);
        for (int b = 0; b < 32; ++b) {
            double ss = 0.0;
            for (int i = 0; i < 128; ++i) {
                w[128 * b + i] = (float) nd(rng);
                ss += (double) w[128 * b + i] * w[128 * b + i];
            }
            const double f = levels[b % 4] / std::sqrt(ss / 128.0);
            for (int i = 0; i < 128; ++i) w[128 * b + i] = (float) (w[128 * b + i] * f);
        }
        const Role r = encode_role(64, 64, w);
        int bad_scale = 0, clamped = 0;
        for (uint16_t s : r.scales) {
            bad_scale += (s & 0x7C00u) == 0x7C00u || (s & 0x7FFFu) == 0u || (s & 0x7FFFu) > 0x7BFFu;
            clamped += (s & 0x7FFFu) == 0x7BFFu;
        }
        const Decoded g = decode_gpu(r.bytes, r.rows, r.cols);
        long nonfinite = 0;
        for (size_t i = 0; i < g.f32.size(); ++i) {
            nonfinite += !std::isfinite(g.f32[i]);
            nonfinite += ((g.bf16[i] >> 7) & 0xFFu) == 0xFFu;
            nonfinite += ((g.fp16[i] >> 10) & 0x1Fu) == 0x1Fu;
        }
        for (const auto& q : g.q8) nonfinite += ((q.d >> 10) & 0x1Fu) == 0x1Fu;
        std::printf("    scales: %d of 32 at 0x7BFF, %d non-finite / zero / above 0x7BFF; first four 0x%04x 0x%04x 0x%04x 0x%04x;"
                    " non-finite outputs %ld\n", clamped, bad_scale, r.scales[0], r.scales[1], r.scales[2], r.scales[3], nonfinite);
        check(bad_scale == 0 && clamped > 0, "S2 overflow blocks encode to finite scales <= 0x7BFF (TQT-CLAMP-1), none zeroed");
        check(same_decoded(g, decode_cpu(r), "GPU vs CPU") && nonfinite == 0, "S2 GPU decode == CPU decode, no Inf / NaN output");
    }

    std::printf("[S3 device error path]\n");
    {
        std::vector<float> w(64u * 64u);
        for (float& x : w) x = (float) (0.02 * nd(rng));
        Role r = encode_role(64, 64, w);
        std::memset(r.bytes.data(), 0, 4);   // the layout tag
        const Decoded g = decode_gpu(r.bytes, r.rows, r.cols);
        bool untouched = true;
        for (float x : g.f32) {
            uint32_t u;
            std::memcpy(&u, &x, 4);
            untouched = untouched && u == 0x7F7F7F7Fu;
        }
        std::printf("    d_err 0x%x (want 0x%x)\n", g.derr, (1u << 8) | kTqt4ErrTag);
        check(g.derr == ((1u << 8) | kTqt4ErrTag) && untouched, "S3 corrupted tag: d_err = (1 << 8) | kTqt4ErrTag, output untouched");
    }

    if (argc >= 3) {
        std::printf("[S4 pack parity: %s, %s]\n", argv[1], argv[2]);
        int n = 0, bad = 0;
        for (const char* dir : {argv[1], argv[2]}) {
            std::vector<std::filesystem::path> ps;
            for (const auto& e : std::filesystem::directory_iterator(dir))
                if (e.path().extension() == ".chb1") ps.push_back(e.path());
            std::sort(ps.begin(), ps.end());
            for (const auto& p : ps) {
                ++n;
                bad += pack_parity(p) ? 0 : 1;
            }
        }
        check(n > 0 && bad == 0, "S4 every pack: v3 expert API == CPU dispatcher; v2 packs: v2 kernel == v3 dispatcher");
    } else {
        std::printf("[S4 pack parity] not run: give V2_DIR V3_DIR (the port's scripts/run_cpu_tests.sh output) to run it\n");
    }

    std::printf("[S5 throughput, information]\n");
    {
        const uint32_t rows = 2048, cols = 512;
        const auto tp0 = std::chrono::steady_clock::now();
        const Role r = synthetic_role(rows, cols, 20261205u);
        const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        std::printf("    synthetic role: %zu blocks, %zu bytes, CPU prep %.2f ms\n", r.scales.size(), r.bytes.size(), prep_ms);
        uint8_t* d_role = nullptr;
        float* d_f = nullptr;
        CU(cudaMalloc(&d_role, r.bytes.size()));
        CU(cudaMemcpy(d_role, r.bytes.data(), r.bytes.size(), cudaMemcpyHostToDevice));
        CU(cudaMalloc(&d_f, (size_t) rows * cols * 4u));
        cudaEvent_t e0, e1;
        CU(cudaEventCreate(&e0));
        CU(cudaEventCreate(&e1));
        std::string err;
        std::vector<float> ms;
        int bad_launch = 0;
        for (int i = 0; i < 21; ++i) {
            CU(cudaEventRecord(e0));
            const bool ok = chb1_v3_tqt_unpack_role_cuda(d_role, r.bytes.size(), rows, cols, d_f, nullptr, nullptr, nullptr, nullptr,
                                                         nullptr, err);
            CU(cudaEventRecord(e1));
            CU(cudaEventSynchronize(e1));
            float t = 0.0f;
            CU(cudaEventElapsedTime(&t, e0, e1));
            if (ok && i > 0) ms.push_back(t);
            if (!ok) ++bad_launch;
        }
        std::vector<float> hf((size_t) rows * cols);
        CU(cudaMemcpy(hf.data(), d_f, hf.size() * 4u, cudaMemcpyDeviceToHost));
        size_t nonfinite = 0;
        for (const float x : hf) nonfinite += std::isfinite(x) ? 0u : 1u;
        check(bad_launch == 0 && nonfinite == 0, "S5 21 decodes returned true; every decoded weight finite");
        std::sort(ms.begin(), ms.end());
        const double med = ms.empty() ? 0.0 : ms[ms.size() / 2];
        std::printf("    FP32 decode of a %u x %u role: median %.2f us, %.1f Gweight/s (port r1 on the 3090: 6.1 us, 171.5)\n", rows, cols,
                    med * 1e3, med > 0.0 ? (double) rows * cols / (med * 1e-3) * 1e-9 : 0.0);
        CU(cudaFree(d_role));
        CU(cudaFree(d_f));
    }

    std::printf("%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}

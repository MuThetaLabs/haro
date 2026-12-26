# Provenance & Clean-Room Audit (`MuThetaLabs/haro`)

This document records the engineering lineage, third-party attributions, and clean-room release boundary for **`MuThetaLabs/haro`** (`Haro Engine: High-Density CUDA/Metal Inference Engine`).

## 1. Original Contributions in Haro

- **Native `MIH1` Runtime Loader (`CUDA` + `Apple Metal`):** Direct loading and zero-spill execution of `MuThetaLabs/mih` (`TQT-c2`) packs without GGUF conversion, preserving BF16 `visual.*` multimodal towers in resident VRAM.
- **Deferred-Commit `SealKV B=64` + `LSA-32 +-1` Boundary Halos:** Integrates `MuThetaLabs/mih` 41 KiB SMEM Viterbi KV encoding (`3,040 B/tok`) with a `+7.27 us` (`0 B` extra KV) block-boundary halo that recovers exact seam needles up to `3.00M` tokens (`100%` physical VRAM) on a single `24 GB` GPU (`250.00 W`), `1.25M` tokens on a `16 GB` laptop GPU (`80.00 W`), `512K` pure-Metal (`0` swaps) on `16 GB` Apple M4, and `250K` (`256K` safe max) on a `12 GB` RTX 2060 (`150.00 W`).
- **Native `VXDF v5` (`DFlash2 (VXDF v5 repack) + Haro Engine`) Tree-Diffusion Loader:** Clean-room C++ CUDA loader with Two-Stage `40,960` Indexed Shortlist + `248K` Shared Fallback (`0 B` extra `lm_head`, `0%` OOV, `1.17 ms/step`, `-363 MiB` VRAM vs `610 MiB` `DFlash2 Q8_0`), beating `DFlash2 K=8 (c50)` live on both `MIH1 Base` (`341.0` tok/s) and `Mih-4.1 Daily` (`211.7` tok/s, `+4.3%`) alongside **Native Vision (BF16)** (`0` recaptures).
- **Tiered KV Paging (`Ping-Pong Prefetch`) & Copy-on-Write (`CoW`) GraphRAG Branching:** Overlapping slot paging (`51.28x` TTFT speedup on RTX 3090; `14.57x` on Laptop RTX 4090) and shared immutable `26K` knowledge prefixes (`16.66x-291.4x` TTFT speedup, `0` CUDA-graph recaptures), while single-stream `3.00M` and `C=40` active serving run 100% in physical VRAM with zero paging.
- **Lock-Free Microsecond Control Hooks & Tier-0 Circuit Pinning:** Pre-softmax `[40][256]` router diagnostic hook (`13.4 us` CUDA, `0.015 ms` Metal, `+0.00%` zero-bias overhead), hot LoRA swap (`3.1 us` CUDA, `0.52 ms` Metal), and `--pin-experts-json` Tier-0 VRAM circuit pinning (`-20.3%` tight-VRAM wall time with zero logit distortion).
- **Zero-Swap Unified-Memory Apple Silicon Mode:** Eliminates OS page swap-outs (`667,160 -> 0` across `140` task runs on `16 GB` Mac Mini M4) via explicit KV/checkpoint budgeting (`--ctx-checkpoints 0`).

## 2. Upstream Heritage & License Compatibility

Haro is released under the **Apache License 2.0** (`LICENSE`), compatible with all credited upstream MIT and Apache-2.0 foundations:

| Upstream Project | License | Role in Haro Lineage |
| :--- | :--- | :--- |
| `MuThetaLabs/mih` (`tqt`) | Apache-2.0 | Zero-LUT `TQT-c2` / `TQT-KV4` kernels and `24/24` Lean 4 proofs (`0 sorry`) |
| `Strata` (`Niko1221` & contributors) | MIT | Historical CUDA MoE serving baseline from which Haro's CUDA backend evolved; all third-party MIT notices retained upon source import |
| `llama.cpp` / `ggml` | MIT | Apple Metal tensor & server backend foundation from which Haro's Metal backend evolved; MIT notice retained upon source import |
| `SealKV` (`arXiv:2612.02036`) | Research | 64-token open-block trellis KV sealing algorithm |
| `tqLLM`, `QTIP`, `StreamingLLM` | Apache-2.0 / Research | Trellis hash-mixing, computed-codebook quantization, and FP16 attention-sink concepts |
| `vLLM` | Apache-2.0 | PagedAttention block-table design inspiration |
| `RadixArk DFlash2` | Open weights | Parallel block-diffusion speculative drafter (`K=8/4`) evaluated with Haro |
| `Qwen3` / `Qwen4` | Apache-2.0 | Open-weight MoE and dense models evaluated on Haro |
| `NVIDIA RULER`, `MMMU`, `OCRBench` | Open benchmarks | Public long-context, multimodal, and OCR evaluation suites cited in Haro docs |

## 3. Clean-Room Release Gate (Mandatory Before Source Import)

Before C++/CUDA/Metal source files are staged into `haro-oss-r1` for human review and manual push:

1. **Private-Source Guard:** Permanently exclude any internal search, tuning, or evolution infrastructure. Only the clean serving runtime, tests, and benchmarks enter `MuThetaLabs/haro`.
2. **Canonical Naming Guard:** All new binaries (`haro`, `haro-server`), environment variables (`HARO_*`), API fields (`haro_prefix`), and docs use the `haro` namespace. Upstream `Strata` and `llama.cpp` credits live strictly in `NOTICE`, `PROVENANCE.md`, and third-party license headers.
3. **Confidentiality & Security Guard:** Verify `0` customer names, `0` credentials/tokens/emails, `0` private IPs/SSIDs/cloud project IDs, `0` local workstation paths, and `0` weight-hashing utilities.
4. **Sibling Repository Separation:** Keep `MuThetaLabs/mih` (codec + Lean proofs), `DFlash2 (VXDF v5 repack) + Haro Engine` (hybrid-state drafter), and `Plato-Gearbox / Cardan` (orthogonal representation alignment) in separate clean repositories.

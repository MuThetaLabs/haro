# Provenance and Clean-Room Audit (`MuThetaLabs/haro` v0.9.0)

This document records the engineering lineage, third-party attributions, and clean-room release boundary for **`MuThetaLabs/haro`** (`Haro Engine: High-Density CUDA/Metal Inference Engine`, release `0.9.0`).

## 1. Original Contributions in Haro Engine

- **Native `Mih-4.2` Runtime Loader (`CUDA` + `Apple Metal`):** Direct loading and zero-spill execution of `MuThetaLabs/mih` (`Mih42-Pro-24GB` and `Mih42-Balanced-16GB`) packs without GGUF conversion, keeping BF16 `visual.*` multimodal encoders resident in memory.
- **Splat-KV Paging and Copy-on-Write (`CoW`) Prefix Sharing:** Two-tier GPU/host virtual-memory paging (`2 MiB` chunks shared copy-on-write across sessions above an explicit VRAM reserve) with optional host-KV CoDA compression.
- **Speculative Verification Kernels for `DFlash2`:** `LOP3.LUT` acceptance masks, MoE expert-union coalescing, and monotone zero-entropy decoding executing against openly credited **`DFlash2`** (`df2`) drafter weights.
- **Zero-Swap Unified-Memory Apple Silicon Runtime:** Explicit RSS and KV budgeting enforcing `0` OS swap-outs on `16 GB` Apple M4 hardware.
- **Fail-Closed Hardware Guards and Audio Endpoint:** Power-limit, battery-state, thermal, and swap-out guards in `demo-kit/`. Audio endpoints return HTTP `503` cleanly with `0.0 MiB` VRAM delta until an audio companion shard is loaded.

## 2. Upstream Heritage and License Compatibility

Haro Engine is released under the **Apache License 2.0** (`LICENSE`), compatible with all credited upstream MIT and Apache-2.0 foundations:

| Upstream Project | License | Role in Haro Lineage |
| :--- | :--- | :--- |
| `MuThetaLabs/mih` (`tqt`) | Apache-2.0 | `Mih-4.2` (`LDLQ`) codec, `TQT-c2` / `TQT-KV4` kernels, and Lean formal proofs |
| `RadixArk DFlash2` | MIT / Open weights | Parallel block-diffusion speculative drafter weights (`df2`) evaluated with Haro Engine |
| `Strata` (`Niko1221` and contributors) | MIT | CUDA MoE serving baseline heritage; MIT notice retained in `LICENSES/` and `NOTICE` |
| `llama.cpp` / `ggml` | MIT | Apple Metal tensor and server runtime heritage; MIT notice retained |
| `vLLM` | Apache-2.0 | PagedAttention block-table design inspiration (Kwon et al., SOSP 2023) |
| `FlashAttention` | BSD-3-Clause / Research | IO-aware exact attention tiling and online softmax formulation |
| `Barnes-Hut` | Research | Hierarchical O(log N) summarization motivating `Splat-Tree` KV page indexing |
| `Lean 4` and `TensorLean` | Apache-2.0 | Formal theorem proving and PTX instruction modeling |
| `SealKV` (`arXiv:2612.02036`) | Research | 64-token open-block trellis KV sealing algorithm |
| `tqLLM`, `QTIP`, `StreamingLLM` | Apache-2.0 / Research | Trellis hash-mixing, computed-codebook quantization, and FP16 attention-sink concepts |
| `Qwen3` / `Qwen4` and `DeepSeek` | Apache-2.0 / MIT | Open-weight sparse MoE and MLA architectures |
| `RULER`, `LongBench v2`, `MMMU`, `OCRBench`, `BFCL v3`, `LiveCodeBench v6`, `MATH-500`, `AIME`, `GPQA Diamond` | Open benchmarks | Third-party public evaluation suites |

## 3. Clean-Room Release Checks

1. **Source-only repository:** No model weights, `.mih`, `.gguf`, `.vxdf`, `.safetensors`, or compiled binaries are committed to git.
2. **Confidentiality checks:** Zero customer names, zero credentials/tokens, zero private IPs or cloud project IDs, zero internal research IDs, and zero local workstation paths in public prose.
3. **Open drafter credit:** Drafter weights are credited to **`DFlash2`**. Speculative verification kernels, `Mih-4.2` runtime, Splat-KV paging, and Apple Metal runtime belong to **`Haro Engine`**.
4. **Bundled third-party assets:** KaTeX files retain their MIT license under `src/common/serve/web/vendor/katex`. Test chat templates under `src/common/tests/data/` contain template text only with no model weights.

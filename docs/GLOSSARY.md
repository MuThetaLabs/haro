# Haro Engine v1.0 Public Glossary

Plain-English definitions for the core codecs, memory systems, and verification terms used across `MuThetaLabs/haro` and its companion repositories.

---

## Codecs & Drafting

### `Mih` (`MIH1` / `TQT`)
Open-source, Apache-2.0 zero-LUT trellis quantization codec (`MuThetaLabs/mih`). `TQT` decodes routed Mixture-of-Experts weights directly in ALU registers without codebook lookup tables (avoiding L1/L2 cache-line thrashing on consumer GPUs and unified-memory Apple Silicon). `MIH1` is the progressive binary container layering optional Gaussian residual planes (`Mih-4.1 Daily`, `Mih-4.1 Pro`) over a single `2.125 bpw` base bitstream (`MIH1 Base`, `7.97 GiB` for `Qwen4-35B-A3B`) while keeping non-routed spines and vision towers in untouched BF16/FP16. All `24` decode and fused-GEMV theorems are machine-checked in Lean `4.36.0` with `0 sorry`.

### `DFlash2` (`VXDF v5` repack) + `Haro Engine` Verification
Compact parallel tree-diffusion speculative drafter container (`193.7 MiB`, `-363 MiB` smaller than uncompacted `DFlash2 Q8_0`) storing openly credited `DFlash2` drafter weights, paired with `Haro Engine` speculative-verification kernels (`LOP3.LUT`, MoE Expert-Union, `MZE`). It shares the target model's `248K` language-model head directly (`0 B` extra `lm_head`, `0%` out-of-vocabulary error) and accelerates greedy generation while preserving token parity.

---

## KV-Cache Compression & Multi-Million-Token Memory

### `SealKV` (Dao AI Lab, `arXiv:2612.02036`)
Online 64-token open-block trellis KV-cache compression algorithm introduced by Dao AI Lab (`Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balin`, `arXiv:2612.02036`). In Haro Engine, block sealing is deferred until speculative draft tokens commit (`HARO_SEALKV_BLOCK=64`), preventing rollback corruption during speculative verification and storing compressed KV at `3,040 B/tok` (`TQT-KV4`) up to `3.00M` pure-VRAM tokens on a `24 GB` GPU.

### `Splat-Page-Router`
Two-tier long-context KV architecture documented in Paper 5 v2 (`https://doi.org/10.5281/zenodo.25171220`). Instead of relying on query-blind lossy compression alone (which drops on random-UUID multi-key distractors), Haro keeps compact clustered 4-bit page summaries (`1.6%-2.3%` of KV size, zero diagonal variance bytes) in VRAM alongside an optional lightweight lexical index (`~88-89 KiB`), and fetches exact `Q4`/`Q3` KV pages from host RAM over PCIe Gen4 DMA on demand. On `250 W` RTX 3090, this runs live `4.00M`-token contexts at `147.9 tok/s` (`13.88 GiB` VRAM) and `8.00M`-token contexts (KV pages in host RAM) at `119.9 tok/s` (`14.4 GiB` VRAM, `43.7 GiB` host RAM, `0` swaps).

### `Tiered KV Paging` & `Ping-Pong Prefetch`
Asynchronous host-RAM and NVMe (`F_NOCACHE`) slot paging that lets warm long-context sessions (`64K-1M`) resume without re-prefilling (`HARO_PAGING_SLOTS=2`). `Ping-Pong Prefetch` overlaps PCIe transfer of the next session's KV pages with active GPU compute, cutting warm multi-session time-to-first-token (TTFT) to `0.24-0.34 s` on an `80 W` laptop GPU and `0.47 s` (`180x` faster) on a `250 W` RTX 3090.

### `CoW Prefix Branching`
Copy-on-Write shared-prefix serving (`"haro_prefix"` in `POST /v1/chat/completions`). A large shared prompt (such as a repository or knowledge pack) is prefilled once into an immutable KV slab, and concurrent requests fork off that slab with zero re-prefill (`0.122 ms` fork on `16 GB` Apple M4, `4.45 ms` on `80 W` Laptop RTX 4090).

---

## Multimodal, Apple Silicon & Verification Invariants

### `Native Vision (BF16)`
Haro's vision-first invariant: multimodal vision encoders and projectors (`visual.*` / `mmproj`, `+0.86 GiB`) stay resident in untouched BF16/FP16 alongside quantized MoE weights and speculative drafters with `0` steady CUDA-graph recaptures. Verified on full `MMMU` (`70.2%`, `632/900`) and full `OCRBench v1` (`872/1,000`) on a single `250 W` RTX 3090 (matching BF16 reference pending).

### `Bit-Exact Parity (512/512)`
Deterministic verification gate comparing `512` greedy (`temperature=0`, `seed=0`) output tokens produced by speculative decoding (`DFlash2` `VXDF v5` / wide Suffix-AIMD) or engine optimizations against plain greedy decoding of the exact same model pack. A `512/512` pass confirms `0` token divergence across all `512` generated tokens.

### `Zero-Swap Metal`
Unified-memory Apple Silicon execution mode (`16 GB` Apple M4) that disables implicit checkpoint hoarding (`--cache-ram 0 --ctx-checkpoints 0 --fit off`) and enforces zero-LUT ALU decoding (`HARO_MIH1_USE_LUT=0`). Verified via macOS `vm_stat | grep Pageouts` showing strictly `0` OS swap-outs across `2.00M` filled context and `C=12` concurrent Metal sessions.

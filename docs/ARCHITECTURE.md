# Haro Engine Architecture Reference (`MuThetaLabs/haro`)

**Product:** **Haro Engine: High-Density CUDA/Metal Inference Engine** (honoring Mexican astrophysicist Guillermo Haro).
**License:** Apache License 2.0 ([`../LICENSE`](../LICENSE)). Upstream credits and clean-room boundaries are in [`../NOTICE`](../NOTICE) and [`../PROVENANCE.md`](../PROVENANCE.md).
**Companion Codec (Public Live):** [`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih) (zero-LUT `MIH1` / `TQT-c2` / `TQT-KV4` kernels and `24/24` Lean `4.36.0` theorems, `0 sorry`).

---

## 1. Design Goal and Physical-VRAM-First Philosophy

Consumer GPUs (`12-24 GB` VRAM) and `16 GB` Apple Silicon unified-memory desktops stall under long contexts (`256K-3.00M` in VRAM, or up to `8.00M` with context pages in host RAM), high concurrency (`C=16..181`), or multimodal vision because conventional 3-to-4-bit GGUF weights + uncompressed FP16 KV caches exhaust physical VRAM and trigger PCIe eviction or OS swap thrashing.

**Haro Engine** prioritizes keeping active weights, KV caches, and **Native Vision (BF16)** towers **100% resident in physical VRAM with zero paging** (verified up to `3.00M` single-stream tokens and `C=181` concurrent sessions at `4K` context each on one `250.00 W` `24 GB` RTX 3090, `C=100` on one `150.00 W` `12 GB` RTX 2060, and `3.00M` filled live at `0` OS swap-outs on `16 GB` Apple M4). When multi-million-token prompts or multi-session archives exceed physical device memory, Haro activates **Splat-Page-Router** with a **two-level bounding-sphere Splat-Tree**, optional **Tiered KV Paging** (`Ping-Pong Prefetch`, scaling to `8.00M` filled live on one `250.00 W` RTX 3090 with context pages in host RAM), and zero-copy **Copy-on-Write (`CoW`)** prefix branching.

```mermaid
flowchart LR
  REQ["HTTP / OpenAI Request (max_tokens=131,072)"] --> SCHED["Haro Scheduler (Batch + Cost Pacer)"]
  SCHED --> VIS["Native Vision (BF16) mmproj Tower (Resident VRAM/Metal)"]
  SCHED --> DRAFT["Speculative Drafter (Batched DFlash2 K=8/4 + Opt-in PLD-Pool)"]
  DRAFT --> VERIFY["Multi-Slot Verifier (QSA 4.32x, GdnGroups 16, INT8 TC Q8_0 1.84x, MIH1 MoE)"]
  VERIFY --> KV["Deferred-Commit SealKV B=64 (TQT-KV4/5) + Warp-0 LSA-32 +-1 Halo"]
  KV --> COW["Immutable CoW Prefix Slabs (Shared-Prefix Batched Attention)"]
  KV --> PAGE["Optional Tiered KV Paging (Ping-Pong Prefetch: Host RAM / F_NOCACHE NVMe)"]
  HOOKS["Lock-Free Hooks (<18 us LoRA + [40][256] Router Mask + Expert Pinning)"] --> VERIFY
```

---

## 2. Native `MIH1` Zero-LUT Loader (CUDA `sm_75..sm_89` & Apple Metal)

- **Register-Decoded `TQT-c2` Base + Progressive Lloyd-Max Residuals (`RES1..RES4-LM`):** Decodes 2.125-bit routed MoE experts directly in ALU registers with zero shared-memory lookup tables (`0` bank conflicts, finite-scale clamp `scale <= 0x7BFF`).
- **Untouched BF16 Spine and Vision Tower:** Embeddings, language-model heads, attention/linear-recurrent projections (`QSA`/`GDN`), MoE routers, layer norms, shared experts, and `visual.*` (`mmproj-BF16`, `861.0 MiB`) stay in untouched BF16/FP16.
- **Measured Footprint & Speed:** All `10,240` routed experts of `Qwen4-35B-A3B` pack into `7.97 GiB` VRAM (`MIH1 Base`), eliminating GGUF expert-eviction cascades (`2.13x` faster CUDA kernel on Ada `sm_89`, `6.12x` faster cold boot at `15.79 s`, `2.52x` faster Apple Metal kernel at `155.5 tok/s`, `1.90x` faster Turing `sm_75` kernel on `12 GB` RTX 2060).

---

## 3. KV Compression, Boundary Halos, and Analytical RoPE

1. **Deferred-Commit `SealKV B=64` (`TQT-KV4` / `TQT-KV5`):**
   - Stores compressed KV caches at `3,040 B/tok` (`2.125 bpw` trellis payload + `0.25 bpw` block means, linear `+880 MiB / 250K` scaling on `Qwen4-35B-A3B`), cutting 40-layer compounding KL `1.72x` (`0.2315 -> 0.1349`) via `41 KiB` SMEM Viterbi encoding.
   - Open blocks (`< 64` tokens) seal strictly **after** speculative verification commits, guaranteeing `0`-byte rollback corruption across rejected draft tokens.
2. **Warp-0 Register-Only `LSA-32 +-1` Neighbor-Page Halo (`HARO_LSA_HALO=1`):**
   - Paged sparse attention scores 64-token page summaries, which can drop needles straddling `pos % 64 in {48, 50, 52}`.
   - `lsa_apply_halo_pm1_warp` injects `(p-1, p+1)` neighbor pages inside warp 0 via 5-stage 32-lane bitonic sort and `__ballot_sync` deduplication strictly inside the existing `k_keep` budget: **`0 B` extra KV VRAM**, **`+7.27 us`** (`+2.42%` of QSA attention), covering block-boundary tokens up to **`3.00M` (`3,000,022` tok)** in pure physical VRAM on one `24 GB` RTX 3090 (`538 MiB` free; clean `VRAM_OOM` at `3.25M`).
3. **Analytical FP64 RoPE & Automatic YaRN (`--yarn auto`):**
   - Computes rotary phases on the fly (`0 B` RoPE table, max error `<= 1.192e-7` across `0..2,097,152` positions) and selects matched YaRN factors automatically (`1x` at `256K`, `2x` at `512K`, `4x` at `1M`, `5x` at `1.25M`, `12x` at `3.00M`).
4. **Splat-Page-Router, Two-Level Bounding-Sphere Splat-Tree, GDN-to-Splat Spillover, & `v4` Interior Prefill:**
   - Maintains a compact VRAM Gaussian splat page index paired with a two-level bounding-sphere tree (`--splat-tree`) and causal GDN-to-Splat high-surprise spillover (`max(z_gdn, z_qsa_key)` + causal prefill rehearsal) across CUDA and Apple Metal (`3.00M` filled live at `0` swaps on `16 GB` Apple M4; `4.00M` on `80.000 W` Laptop RTX 4090; `8.00M` filled live on `250.00 W` RTX 3090 with `Q3_0` context pages in host RAM via `--ple-io direct`).
   - **Page-Copy Deduplication & Deterministic Reduction (`det-sum`):** Eliminates redundant page copies across speculative verify tokens (`+46%` to `+52%` decode at `97K`/`1M`/`4M` on `80 W` Laptop 4090, bit-exact) and locks deterministic reduction order (`det-sum`, default-on) alongside `HARO_SPEC_FIXED_SPLAT=1` so host-RAM and VRAM page runs emit identical token streams.
   - **Bit-Exact 4-Head Warp-Shared K/V Cold Prefill (`HARO_SPLAT_PF_INTERIOR=v4`):** Each warp carries 4 GQA heads so K/V tokens are fetched and converted once per 4 heads (`0 / 2.31B` differing words), accelerating cold prompt reads `1.20x` at `64K` (`23.08 -> 19.23 s`, `-16.9%` energy) and `1.23x` at `256K` (`90.77 -> 73.66 s`, `-18.9%` energy) on `250.00 W` RTX 3090.
   - **Opt-In Grouped MoE v2 & Blackwell `sm_120` Vector Path:** `HARO_MIH_GROUPED_V2=1` accelerates `B=1` MoE decode `1.18x` on RTX 3090; `HARO_R6_VECTOR_T9=1` and `HARO_R6_C0BW=1` drive `571.0` Base / `453.0` Daily repeat-stable speculative decode (`12/12` `512`-tok exact vs plain greedy, text-only) on `RTX PRO 6000 Blackwell 96 GB`.

---

## 4. Tiered KV Paging (`Ping-Pong Prefetch`) & Copy-on-Write (`CoW`) Prefixes

- **Tiered KV Paging with Ping-Pong Prefetch (`HARO_PAGING_SLOTS`):**
  - Overlaps asynchronous host-RAM DMA (CUDA) or `F_NOCACHE + APPLE_LZ4` NVMe transfers (Apple Metal) with active GPU decode across double/triple paging slots.
  - Verified on `250.00 W` RTX 3090: 32K session park in `50.8-66.5 ms`, restore in `16.1-16.9 ms`, **`51.28x` warm TTFT speedup** (`10,605 -> 206.8 ms`, `0` bleed). Verified on `80.00 W` `16 GB` Laptop RTX 4090: `14.57x` mean TTFT (`0` WDDM, `0` bleed).
- **Copy-on-Write (`CoW`) GraphRAG Prefix Branching (`haro_prefix`):**
  - Pre-bakes immutable long knowledge packs (e.g., `26K` tokens) once into a read-only CoW KV slab, then forks per-request suffixes in `0.11-4.68 ms` (`0` prefix duplication, `99.9%` KV reuse).
  - Verified on a 24-question knowledge-graph lookup set with `16.66x-18.85x` warm TTFT on `16 GB` Laptop RTX 4090 and `287.6x-291.4x` (`159.58 s -> 550.3 ms`) over async NVMe on `16 GB` Mac Mini M4 (`0` OS swap-outs).

---

## 5. Multi-Serve Scaling & CoW Shared-Prefix Queue

### 5.1 Multi-Serve Scaling (Verified on CUDA & Metal)

1. **Wide 16-Row Batched Multi-Slot `DFlash2 K=8/4` (`HARO_BATCH_WIDE_DF2=1`, `HARO_BATCH_DF2_FUSED=1`, `HARO_BATCH_FIXED_LAYOUT=1`):**
   - Reads drafter weights once across active slots with a 16-entry LRU CUDA-graph cache and canonical ascending fixed slot layout, eliminating batch graph recapture thrashing (`172/132/117 -> 12/15/34` captures at `C=4/8/12`).
2. **Fused `T=16` Verifier Kernels (CUDA `sm_86`, at `C=16`):**
   - Batched multi-slot QSA (`HARO_LSA_SLOTS_ATTN=1`): **`6.70 -> 1.55 ms` (`4.32x` faster)**.
   - Single-pass `sm_86` INT8 Tensor Core dense `Q8_0` (`HARO_Q8P_TC16=1`, `mma.m16n8k32`): **`12.87 -> ~7.00 ms` (`1.84x` faster)**.
   - `GdnGroups(16)` GDN recurrence: **`2.72 -> 1.65 ms` (`1.65x` faster)**; grouped `MIH1` MoE FFN: **`4.54 -> 3.97 ms` (`1.14x` faster)**.
   - Bulk async `gather_taps_host_async` + single wait removes serial per-slot sync stalls.
   - **Verified Throughput (`250.00 W` RTX 3090, `0` bleed):** `MIH1 Base` scales from `C=1` (`368.39`) across `C=4..40`, peaking at **`442.94 agg`** (`+20.5%` at `C=32`, `539.08` sum) and **`542.62` concurrent sum** (`432.64 agg` at `C=16`); `Mih-4.1 Daily` climbs monotonically from `236.20` (`C=1`) to **`283.08 agg` / `350.82` sum** (`+11.9%` at `C=12`).
3. **Lock-Free CPU Cross-Stream Shared Suffix Pool (`HARO_CROSS_STREAM_PLD=1`):**
   - `2.25 MiB` fixed CPU RAM (`262K` circular token ring + `262K` 4-gram hash table), **`0 B` GPU VRAM**, `100%` lossless greedy verification with `O(1)` `peek_match` drafter skip and 6-step per-slot cooldown.
   - **Platform Default Policy: ON by default on Apple Metal** (`B=1` edits `41.13 -> 67.63 tok/s` [`1.64x` bit-exact], `C=4` shared-repo `47.03 -> 61.02 sum` [`+29.7%`, `54.05` wall, `15.26/slot`, `0` swaps], `C=8` `51.57 sum` [`92.9%` x-hit]); **OPT-IN default OFF on high-bandwidth CUDA** (cuts `emit` `-35.6%..-36.9%` at `93.3-95.1%` acceptance, `+1.3%` net at `C=8`, `-4.5%` at `C=4` on 936 GB/s GDDR6X).

### 5.2 CoW Shared-Prefix Batched Attention & Prefix-Read Scheduler (Queued Roadmap)

Inspired by `TileKV` (Yonsei Univ., Kim & Cho; credited in [`../NOTICE`](../NOTICE)), scheduled next:
- **Cross-Request CoW Shared-Prefix Batched Attention (Queued):** Packs queries from all `C` active requests sharing an immutable `haro_prefix` CoW slab into a single shared-prefix attention tile pass so prefix KV blocks are read from VRAM **once per decode step** instead of `C` times, delivering a `C`-fold reduction in shared-prefix KV bandwidth (`100%` lossless).
- **Prefix-Read Cost Scheduler (Queued):** Accounts for incoming long-prefix prefill/CoW-restore cost against active decode slot TPOT budgets, pacing prefix admissions to cut `p95` TTFT spikes (such as `C=40` `10.9-11.7 s` `p95` TTFT) without stalling active streams.

---

## 6. Lock-Free `<18 us` Control Hooks, Pinning, and Native Vision (BF16)

- **Zero-Restart LoRA Hot-Swap (`POST /lora`):** Updates per-request adapter scales in **`3.1 us` (CUDA)** and **`0.45-0.52 ms` (Metal)** with `0` CUDA-graph recaptures and bit-exact neutral reset.
- **Lock-Free `[40][256]` Pre-Softmax Router Mask (`POST /router-bias`):** Applies diagnostic routing masks in **`13.4 us` (CUDA)** and **`0.015 ms` (Metal)** at `+0.00%` zero-bias overhead. Note: blind `+0.30` additive logit boosting failed placebo controls (`p=1.0`) and is never enabled by default.
- **Tier-0 Circuit VRAM Pinning (`--pin-experts-json`):** Pins verified load-bearing intersecting experts (`128` experts = `1.25%` capturing `9.26%` of hits) in tight VRAM at `0.0 MiB` overhead and zero logit distortion (`-20.3%` tight-VRAM wall on 3090; `+52.9%` relative VRAM expert hit `14.72% -> 22.50%`, `20/20` bit-exact on a 20-prompt coding set, `-3.58%` wall on `16 GB` Laptop 4090).
- **Native Vision (BF16) (`--vision`):** Keeps the `861.0 MiB` `mmproj-BF16` tower resident in untouched BF16 alongside text/code/GraphRAG/LoRA on one persistent server (on all 4 machines: `184-237 tok/s` on 3090 with `356 MiB` free and `0` recaptures; `25.3x` turn-2 TTFT on `16 GB` M4 at `0` swaps; `+19.7%` vs GGUF on `16 GB` Laptop 4090 due to `0` vs `849` evicted experts).

---

## 7. Enforced Hardware Safety Envelopes

| Champion Hardware | Enforced Power / Memory Envelope | Telemetry Guard | Output Token Cap |
| :--- | :--- | :--- | :---: |
| **RTX PRO 6000 Blackwell 96 GB (`sm_120`)** | `96 GB` GDDR7, 100% VRAM-resident, zero PCIe offload | `HARO_R6_VECTOR_T9=1`, `HARO_R6_C0BW=1`, `12/12` `512`-tok parity | `131,072` (`128K`) |
| **RTX 3090 24 GB (`sm_86`)** | `250.00 W` exact, `<= 78 C` (`C=181` VRAM sessions; `8.00M` context pages in host RAM) | `1 Hz` NVML + `journalctl` Xid audit (`0` breaches, `0` Xids) | `131,072` (`128K`) |
| **Laptop RTX 4090 16 GB (`sm_89`)** | `80.000 W` exact, kill if `< 79.995 W`, `0` WDDM | `1 Hz` NVML + WDDM monitor (`0` latches, `0` WDDM) | `131,072` (`128K`) |
| **16 GB Mac Mini M4 (`Metal`)** | `11.840 GiB` wired Metal working set (`3.00M` filled live), `--cache-ram 0 --ctx-checkpoints 0` | macOS `vm_stat` `swapouts_delta == 0` strictly enforced | `131,072` (`128K`) |
| **RTX 2060 12 GB (`sm_75`)** | `150.00 W` cap, `<= 83 C`, `<= 11.8 GiB` VRAM (`C=100` exact) | `1 Hz` NVML + exclusive single-workload lock | `131,072` (`128K`) |

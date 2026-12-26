# Haro Engine CLI, Environment, and HTTP API Reference (`MuThetaLabs/haro`)

**Binary:** `haro-server` (CUDA and Apple Metal) and `haro-vision` (companion **Native Vision (BF16)** encoder helper).
**Namespace Rule:** All executables, environment variables (`HARO_*`), and JSON extension fields (`haro_prefix`) use the canonical `haro` namespace.
**Output Budget Default:** `max_tokens` defaults to **`131,072` (`128K`)** on all `>= 256K` models (minimum `65,536` on `128K` models) so reasoning chains and multi-turn coding tool calls never truncate (`stop_reason: length`).

---

## 1. CLI Launch Reference (`haro-server`)

```bash
# High-density pure-VRAM CUDA serving (3.00M / C=40 / batched multi-serve / Native Vision BF16)
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_LSA_HALO=1 \
HARO_BATCH_WIDE_DF2=1 \
HARO_BATCH_DF2_FUSED=1 \
HARO_BATCH_FIXED_LAYOUT=1 \
HARO_Q8P_TC16=1 \
HARO_LSA_SLOTS_ATTN=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-35b-a3b-mih1-base.mih \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter /path/to/dflash2-k8-q4_0 \
  --draft-tap block-input \
  --draft-conf 0.50 \
  --ctx-size 1048576 \
  --yarn auto \
  --pin-experts-json /path/to/ri171_pin.json \
  --host 127.0.0.1 \
  --port 8080
```

```bash
# Zero-swap 16 GB Apple M4 Metal serving (PLD-Pool + Native Vision BF16)
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_DFLASH2_BATCH_INJECT=1 \
HARO_CROSS_STREAM_PLD=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/model.mih \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter /path/to/dflash2-k4 \
  --ctx-size 393216 \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --host 127.0.0.1 \
  --port 8080
```

### Core CLI Flags

| Flag | Description | Default / Notes |
| :--- | :--- | :--- |
| `--model <path>` | Native `MIH1` weight pack (`.mih`) or compatible model | Required |
| `--vision <path>` | Untouched BF16 multimodal projector (`mmproj-BF16`) for **Native Vision (BF16)** | Optional (resident VRAM/Metal) |
| `--drafter <path>` | Parallel block/tree speculative drafter (`DFlash2` `K=8/4` or `VXDF v5` repack) | Optional |
| `--draft-tap <mode>` | Hidden tap conditioning (`block-input` required for lossless `DFlash2 K=8`) | `block-input` |
| `--draft-conf <float>` | Dynamic speculative confidence threshold | `0.50` |
| `--ctx-size <int>` | Maximum per-slot or pooled context tokens | `131072` (`>= 128K` minimum) |
| `--yarn <mode>` | Analytical FP64 RoPE context scaling (`auto`, `1`, `2`, `4`, `5`, `12`) | `auto` (`0 B` RoPE table) |
| `--pin-experts-json <path>` | Tier-0 VRAM pinning map for load-bearing experts (`0.0 MiB` overhead) | Disabled |
| `--splat-page-router <on\|off>` | Enable Splat-Page-Router with VRAM Gaussian splat index + exact host/VRAM pages | `off` (opt-in for multi-M) |
| `--splat-tree <on\|off>` | Enable two-level bounding-sphere Splat-Tree pruning | `off` (pair with page router) |
| `--splat-salience <mode>` | Causal salience admission (`vnovel` or `max_gdn_qsa` hybrid GDN+QSA) | `vnovel` |
| `--ple-io <mode>` | Direct host-RAM page I/O (`direct`) for multi-million-token host-paged contexts (`8.00M` on 3090) | Default host paging |
| `--cache-ram 0 --ctx-checkpoints 0` | Mandatory zero-swap Apple Silicon unified-memory guard (`0` OS swap-outs) | Recommended on macOS |
| `--fit <mb>` | Optional CPU-layer spill headroom (`--fit 512` stretches `16 GB` M4 to `768K` at `0` swaps) | `off` (pure Metal) |

---

## 2. Canonical Environment Variables (`HARO_*`)

| Variable | Component | Values & Default | Status |
| :--- | :--- | :--- | :--- |
| `HARO_KV_FORMAT` | KV Codec | `tqt_kv4` (default), `tqt_kv5`, `q4_0`, `fp16` | Verified |
| `HARO_SEALKV_BLOCK` | SealKV | Deferred-commit block size (`64` default) | Verified |
| `HARO_LSA_HALO` | Attention | `1` (default) enables warp-0 `LSA-32 +-1` halo (`0 B` extra KV, `+7.27 us`) | Verified |
| `HARO_MAX_OUTPUT_TOKENS` | API Guard | `131072` (`128K` default on `>= 256K` models) | Verified |
| `HARO_PAGING_SLOTS` | Tiered KV Paging | Active **Ping-Pong Prefetch** paging slot count (`2` default; `0` = pure VRAM only) | Verified |
| `HARO_BATCH_WIDE_DF2` | Sched | `1` widens verify window to `16` rows for `C=4..40` multi-serve | Verified |
| `HARO_BATCH_DF2_FUSED` | Draft | `1` reads `DFlash2` weights once per multi-slot step (`16`-entry graph LRU) | Verified |
| `HARO_BATCH_FIXED_LAYOUT` | Graph | `1` uses fixed per-slot layout (`C >= 4`) to cut graph captures `172 -> 12` | Verified |
| `HARO_Q8P_TC16` | Kernel | `1` enables single-pass `sm_86` INT8 Tensor Core `Q8_0` (`1.84x` faster) | Verified |
| `HARO_LSA_SLOTS_ATTN` | Kernel | `1` batches multi-slot QSA attention (`4.32x` faster at `C=16`) | Verified |
| `HARO_DFLASH2_BATCH_INJECT` | Metal | `1` enables multi-slot batched Metal `DFlash2 K=4` (`14x-32x` graph reuse) | Verified |
| `HARO_CROSS_STREAM_PLD` | Pool | Lock-free `2.25 MiB` CPU / `0 B` GPU suffix pool (`1` default Metal, `0` opt-in CUDA) | Verified |
| `HARO_SPLAT_PF_INTERIOR` | Prefill | `v4` (default) 4-head warp-shared K/V cold prefill (`1.20x`/`1.23x`, `0 / 2.31B` diffs) | Verified |
| `HARO_SPEC_FIXED_SPLAT` | Parity | `1` (default with page router) fixed lookup-window cost table for host/VRAM text parity | Verified |
| `HARO_MIH_GROUPED_V2` | Kernel | `1` opt-in grouped MoE v2 `B=1` kernel (`1.18x` on RTX 3090) | Verified (opt-in) |
| `HARO_VXDF_KV_FP16` | Draft | `1` (default) halves `DFlash2` (`VXDF v5`) drafter KV ring to FP16 (`512/512` bit-exact) | Verified |
| `HARO_GDN_STATE_BF16` | Concurrency | `1` opt-in BF16 GDN recurrent state (FP32 register accum) for high-concurrency slots | Verified (opt-in) |
| `HARO_R6_VECTOR_T9` / `HARO_R6_C0BW` | Blackwell | `1` native `sm_120` vectorized path flags (`571.0`/`453.0 tok/s`, `12/12` `512`-tok exact) | Verified on `sm_120` |
| `HARO_COW_BATCHED_PREFIX` | KV | `1` enables cross-request CoW shared-prefix batched attention (`C`-fold read cut) | Queued |
| `HARO_PREFIX_COST_SCHED` | Sched | `1` paces long-prefix admissions against active TPOT budgets | Queued |

---

## 3. HTTP Endpoints

### 3.1 `GET /health`

Returns server readiness, active backend, model/vision residency, and current safety envelope.

```json
{
  "status": "ok",
  "engine": "haro-server",
  "backend": "cuda_sm86",
  "model_format": "MIH1",
  "kv_format": "tqt_kv4",
  "native_vision_bf16": true,
  "max_output_tokens_default": 131072,
  "vram_used_mib": 15784,
  "vram_free_mib": 8344,
  "os_swapouts_delta": 0
}
```

### 3.2 `POST /v1/chat/completions` (OpenAI-Compatible + Haro Extensions)

Supports streaming SSE (`"stream": true`), multimodal **Native Vision (BF16)** image parts, immutable `haro_prefix` CoW slab branching, and per-request zero-recapture adapter/router overrides.

```json
{
  "model": "qwen4-35b-a3b-mih1",
  "max_tokens": 131072,
  "temperature": 0.0,
  "haro_prefix": "kgbench_26k_v1",
  "lora_scales": { "hh_pi": 0.5 },
  "router_mask": "19:41=+0.3",
  "messages": [
    {
      "role": "user",
      "content": [
        { "type": "text", "text": "Summarize the throughput delta in this chart." },
        { "type": "image_url", "image_url": { "url": "data:image/png;base64,..." } }
      ]
    }
  ]
}
```

### 3.3 `POST /v1/prefix/bake` and `POST /v1/prefix/evict` (CoW & Tiered KV Paging)

Pre-bakes an immutable prompt/knowledge pack into a shared CoW KV slab (pinned in physical VRAM or parked in host RAM / `F_NOCACHE` NVMe via **Tiered KV Paging** with **Ping-Pong Prefetch**):

```json
// POST /v1/prefix/bake
{
  "haro_prefix": "kgbench_26k_v1",
  "text": "<26K knowledge corpus>",
  "tier": "vram_or_paged"
}
```

```json
// Response (200 OK)
{
  "haro_prefix": "kgbench_26k_v1",
  "tokens": 26082,
  "kv_bytes": 79289280,
  "bake_ms": 17840.2,
  "tier": "vram",
  "cow_ready": true
}
```

### 3.4 `POST /lora` (Zero-Recapture Hot LoRA Swap: `3.1 us` CUDA / `0.45 ms` Metal)

```json
{
  "scales": { "hh_pi": 1.0 }
}
```

Pass `{"scales": {}}` for bit-exact neutral reset with zero server restarts and `0` CUDA-graph recaptures.

### 3.5 `POST /router-bias` (Lock-Free `[40][256]` Diagnostic Router Hook: `13.4 us` CUDA / `0.015 ms` Metal)

```json
{
  "mode": "sparse",
  "entries": [
    { "layer": 19, "expert": 188, "bias": -3.0 },
    { "layer": 19, "expert": 41, "bias": -3.0 }
  ]
}
```

Disabled unless explicitly enabled for interpretability or ablation studies; zero-bias state adds `+0.00%` runtime overhead.

### 3.6 `GET /metrics` (Live Serving & Hygiene Telemetry)

Exports per-stream and aggregate decode `tok/s`, TTFT `p50`/`p95`, speculative acceptance (`DFlash2` and PLD-Pool hit/cross-stream counts), CUDA/Metal graph recapture count, **Tiered KV Paging** hit/restore latencies, **Native Vision (BF16)** turn counts, and enforced hardware envelope status.

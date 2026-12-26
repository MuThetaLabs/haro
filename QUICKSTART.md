# Haro Engine Quickstart (`MuThetaLabs/haro` v1.0.0)

> **v1.0 Quickstart:** Clean-room CLI reference for `haro` / `haro-server` (see also [`DEMO-GUIDE-v1.0.md`](DEMO-GUIDE-v1.0.md)). Native `MIH1` / `TQT` codec kernels and Lean 4 proofs are public under Apache-2.0 at [`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih).

---

## 1. High-Density CUDA Serving (RTX 3090 24 GB / Laptop RTX 4090 16 GB)

Launch `haro-server` with pure-VRAM `TQT-KV4` (`SealKV B=64`), `LSA-32 +-1` boundary halos, **SRPF** burst queue scheduling, **Native Vision (BF16)**, and full `128K` output token budget:

```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_LSA_HALO=1 \
HARO_BATCH_WIDE_DF2_T32=1 \
HARO_HC_Q8_WIDE=1 \
HARO_SINGLE_PASS_HEAD_W32=1 \
HARO_BATCH_KV_APPEND_SLOTS=1 \
HARO_PYSERVE_SRPF=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-35b-a3b-mih1-base.mih \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter /path/to/dflash2-k8-q4_0 \
  --draft-tap block-input \
  --draft-conf 0.50 \
  --ctx-size 1048576 \
  --yarn auto \
  --pin-experts-json /path/to/circuit_pin_128.json \
  --host 127.0.0.1 \
  --port 8080
```

### Optional Feature Toggles (CUDA)

| Goal | Flag / Env Var | Notes |
| :--- | :--- | :--- |
| **Native `DFlash2 (VXDF v5 repack) + Haro Engine` Drafter** | `--draft-vxdf /path/to/qwen4_dflash2_5l.vxdf` | Current deployed `v0.6` (`193.7 MiB`, `-363 MiB` VRAM vs `DFlash2 Q8_0`, `0%` OOV, `1.17 ms/step` beating `DFlash2 c50` live at `341.0` Base / `211.7` Daily on `250 W` 3090; `v0.8` `206.7 MiB` gate running) |
| **Shared-Repo Multi-Agent `PLD-Pool`** | `HARO_CROSS_STREAM_PLD=1` | `3.25 MiB` CPU RAM (`0 B` VRAM), lossless cross-stream suffix reuse (`468.6` steady at `C=8` on `80 W` Laptop 4090; keep `0` for solo `B=1`) |
| **Tiered KV Paging (`Ping-Pong Prefetch`)** | `HARO_PAGING_SLOTS=2` | Overlaps host-RAM session swap behind compute (`51.28x` warm `32K` TTFT, `16.1 ms` restore); set `0` for pure-VRAM only |
| **Shared-Prefix CoW Batched Attention** | `HARO_COW_SHARED_PREFIX_ATTN=1` | Opt-in 512-CTA pair kernel for heavy `8x64K` shared-prefix batches (`372.60` agg) |
| **SRPF Mixed-Burst Queue Scheduler** | `HARO_PYSERVE_SRPF=1` (default ON) | Shortest-Remaining-Uncached-Prefix-First with smooth `512 tok/s` aging and `30 s` starvation ceiling (`2.73x-3.23x` faster burst TTFT) |
| **Bit-Exact `v4` Cold Prefill** | `HARO_SPLAT_PF_INTERIOR=v4` | 4-head warp-shared K/V interior prefill (`1.20x-1.246x` across `64K-4M`, `67.65 J/1K` at `4M`) |
| **Fixed Speculative Cost Tables (Split)** | `HARO_SPEC_FIXED_TABLE` / `HARO_SPEC_FIXED_POLICY_TABLE` | `HARO_SPEC_FIXED_TABLE` configures the Splat page-router fixed verify-window table; `HARO_SPEC_FIXED_POLICY_TABLE` configures the draft-policy round-time table (gated by `HARO_SPEC_FIXED=1`) |

---

## 2. Zero-Swap 16 GB Apple M4 Metal Serving (`512K` Base or `256K` + `RES2-512`)

Run Native `MIH1` via zero-copy `mmap` at strictly `0` OS swap-outs (`71.8 tok/s` edit, `71.4 tok/s` `C=2` CoW, `3.55x` SRPF burst TTFT):

```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_KPOOL_RESERVE_CAP=256 \
HARO_MIH1_USE_LUT=0 \
HARO_MIH1_GROUPED_MIN_T=8 \
HARO_MIH1_MMA_MIN_T=16 \
HARO_DFLASH2_BATCH_INJECT=1 \
HARO_CROSS_STREAM_PLD=1 \
HARO_PYSERVE_SRPF=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-spine.gguf \
  --mih-overlay /path/to/qwen4-mih41-daily.mih \
  --mih-res-budget-mib 0 \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter /path/to/dflash2-k4 \
  --ctx-size 524288 \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --ngl 99 \
  --fit off \
  --host 127.0.0.1 \
  --port 8080
```

- **Dual-Mode Residual Switch (`--mih-res-budget-mib`):** Use `0` for `512K` pure-Metal context (`0` swaps), `256` (`303` experts) for full Native Vision (`BF16`) + LoRA + `C=2` CoW (`71.4 tok/s` sum), or `512` (`606` experts, `10.13 GiB` total Metal) for the `256K` coding/agent residual mode (`34.6 tok/s`, `0` swaps).
- **Why `HARO_MIH1_USE_LUT=0`:** Zero-LUT arithmetic dequant avoids random `64 KiB` LUT L1/L2 cache-line thrashing under real 40-layer `7.97 GiB` cold-DRAM streaming (`+21%..+38%` faster than LUT).
- **Why `--cache-ram 0 --ctx-checkpoints 0`:** Stops macOS from hoarding hidden state checkpoints past the `11.84 GiB` Metal working set, cutting OS swap-outs from `667,160` to `0`.
- **Hybrid Stretch Beyond `512K`:** Replace `--fit off` with `--fit 512` to stretch cleanly to `768K` at `0` OS swap-outs via CPU-layer spill.

---

## 3. Quick Verification (`curl`)

```bash
# 1. Health & memory envelope check
curl -s http://127.0.0.1:8080/health

# 2. Live streaming chat check (128K default output cap)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-mih1",
    "max_tokens": 131072,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "Reply with HARO_OK."}]
  }'

# 3. Pre-bake an immutable Copy-on-Write prefix for instant branching
curl -s http://127.0.0.1:8080/v1/prefix/bake \
  -H "Content-Type: application/json" \
  -d '{"haro_prefix": "repo_index_v1", "text": "<shared corpus>", "tier": "vram"}'
```

For full endpoint schemas (`/lora`, `/router-bias`, `/v1/prefix/evict`, `/metrics`), see [`docs/API.md`](docs/API.md).

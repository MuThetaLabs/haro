# Haro Engine v1.0 Quick Demo Guide

This guide gives you a copy-paste-ready **5-Minute Live Launch Demo Script** (Windows PowerShell + Linux bash) plus platform launch recipes for **Haro Engine v1.0** (`haro` / `haro-server`) on CUDA GPUs (`sm_75`, `sm_86`, `sm_89`, `sm_120`) and 16 GB Apple Silicon (`Metal`) with default `128K` output caps (`HARO_MAX_OUTPUT_TOKENS=131072`). For a 1-page pre-demo check, see [DEMO-PREFLIGHT-CARD.md](DEMO-PREFLIGHT-CARD.md).

---

## 0. 5-Minute Live Launch Demo Script (Windows PowerShell + Linux Bash)

Run all 5 live proofs against one persistent `haro-server` process (`max_tokens=131072`, `temperature=0.0`). Set model paths once:

**Windows PowerShell:**
```powershell
$MODEL  = ".\models\qwen4-35b-a3b-mih1-base.mih"
$VISION = ".\models\mmproj-bf16.gguf"
$DRAFT  = ".\models\qwen4_dflash2_5l.vxdf"
$URL    = "http://127.0.0.1:8080/v1/chat/completions"
```

**Linux Bash:**
```bash
export MODEL="./models/qwen4-35b-a3b-mih1-base.mih"
export VISION="./models/mmproj-bf16.gguf"
export DRAFT="./models/qwen4_dflash2_5l.vxdf"
export URL="http://127.0.0.1:8080/v1/chat/completions"
```

### Demo 1 (0:00 - 1:00): Cold Startup + Novel Coding (`236-241 tok/s`) & Edit Burst (`1,100-1,234 tok/s`)

Start `haro-server` with zero-LUT `Mih`, deferred-commit Dao AI Lab `SealKV` (`B=64`), `LSA-32 +-1` halos, `DFlash2 (VXDF v5)` (`VXDF`), and **Native Vision (BF16)**:

**Windows PowerShell:**
```powershell
$env:HARO_KV_FORMAT="tqt_kv4"; $env:HARO_SEALKV_BLOCK="64"; $env:HARO_LSA_HALO="1"
$env:HARO_SPLAT_PF_INTERIOR="v4"; $env:HARO_PYSERVE_SRPF="1"; $env:HARO_MAX_OUTPUT_TOKENS="131072"
haro-server --model $MODEL --vision $VISION --draft-vxdf $DRAFT --ctx-size 262144 --yarn auto --host 127.0.0.1 --port 8080
```

**Linux Bash:**
```bash
HARO_KV_FORMAT=tqt_kv4 HARO_SEALKV_BLOCK=64 HARO_LSA_HALO=1 \
HARO_SPLAT_PF_INTERIOR=v4 HARO_PYSERVE_SRPF=1 HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server --model "$MODEL" --vision "$VISION" --draft-vxdf "$DRAFT" --ctx-size 262144 --yarn auto --host 127.0.0.1 --port 8080
```

Send a novel coding prompt (`236-241 tok/s` range on `250 W` RTX 3090 / `80 W` Laptop RTX 4090) followed by a targeted refactor prompt (`1,100-1,234 tok/s` wide Suffix-AIMD edit burst):

**PowerShell (`curl.exe`) / Linux (`curl`):**
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 131072, "temperature": 0.0,
  "messages": [{"role": "user", "content": "Implement a lock-free ring buffer in C++20 with unit tests."}]
}'
```

### Demo 2 (1:00 - 2:00): Native Vision (BF16) Live OCR / Chart / UI Reasoning

Query the resident BF16 vision tower (`0` CUDA-graph recaptures) on any local PNG (`chart.png`) alongside the quantized MoE trunk:

**Windows PowerShell:**
```powershell
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes(".\samples\chart.png"))
$body = @{ model="qwen4-35b-a3b"; max_tokens=131072; temperature=0.0; messages=@(@{ role="user"; content=@(@{ type="text"; text="Extract all axis labels, values, and anomalies in JSON." }, @{ type="image_url"; image_url=@{ url="data:image/png;base64,$b64" } }) }) } | ConvertTo-Json -Depth 8
Invoke-RestMethod -Uri $URL -Method Post -ContentType "application/json" -Body $body
```

**Linux Bash:**
```bash
B64=$(base64 -w0 ./samples/chart.png)
curl -s "$URL" -H "Content-Type: application/json" -d "{
  \"model\":\"qwen4-35b-a3b\",\"max_tokens\":131072,\"temperature\":0.0,
  \"messages\":[{\"role\":\"user\",\"content\":[
    {\"type\":\"text\",\"text\":\"Extract all axis labels, values, and anomalies in JSON.\"},
    {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$B64\"}}
  ]}]
}"
```

### Demo 3 (2:00 - 3:00): Tiered KV Paging + Ping-Pong Prefetch (`0.24-0.34 s` Warm Resume; `4M @ 148 tok/s` on 3090)

Restart with `HARO_PAGING_SLOTS=2` (or `--splat-page-router on --splat-tree on --ple-io direct --ctx-size 4194304` on `250 W` RTX 3090 for live `4M @ 147.9 tok/s`):

**Windows PowerShell:**
```powershell
$env:HARO_PAGING_SLOTS="2"; $env:HARO_MAX_OUTPUT_TOKENS="131072"
haro-server --model $MODEL --draft-vxdf $DRAFT --ctx-size 262144 --yarn auto --host 127.0.0.1 --port 8080
```

**Linux Bash:**
```bash
HARO_KV_FORMAT=tqt_kv4 HARO_SPLAT_PF_INTERIOR=v4 HARO_SPEC_FIXED_SPLAT=1 HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server --model "$MODEL" --draft-vxdf "$DRAFT" --splat-page-router on --splat-tree on --ple-io direct --ctx-size 4194304 --yarn auto --host 127.0.0.1 --port 8080
```

Alternating two `64K-1M` sessions resumes warm turns in **`0.24-0.34 s` TTFT** on an `80 W` laptop GPU without re-prefilling.

### Demo 4 (3:00 - 4:00): Zero-Reprefill Copy-on-Write (`CoW`) Prefix Branching (`0.122-4.45 ms` Fork)

Pin a shared repo/document prefix once, then fork two independent questions off the exact same KV slab (`0.122 ms` fork on `16 GB` Apple M4, `4.45 ms` on `80 W` Laptop RTX 4090):

```bash
# Request A & B share the immutable "haro_prefix" slab with zero re-prefill
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen4-35b-a3b", "max_tokens": 131072, "temperature": 0.0,
  "haro_prefix": "repo-main-v1",
  "messages": [{"role": "user", "content": "Audit memory safety across the shared prefix."}]
}'
```

### Demo 5 (4:00 - 5:00): High-Density Multi-User Serving (`C=181` 3090 / `C=12` M4) + Exact `512/512` Parity Check

Launch multi-slot pure-VRAM serving (`C=181` at `4K`/slot, `0` bleed on `250 W` RTX 3090; `C=12` at `0` OS swap-outs on `16 GB` Apple M4) and verify bit-exact `512/512` token parity between plain greedy and speculative decoding:

**Windows PowerShell (Bit-Exact `512/512` Parity Check):**
```powershell
haro --model $MODEL --prompt "Explain radix sort stability in detail." --max-tokens 512 --temperature 0 --seed 0 > greedy.txt
haro --model $MODEL --draft-vxdf $DRAFT --prompt "Explain radix sort stability in detail." --max-tokens 512 --temperature 0 --seed 0 > spec.txt
if ((Get-FileHash greedy.txt).Hash -eq (Get-FileHash spec.txt).Hash) { "PARITY_512_512=EXACT_MATCH" } else { "PARITY_MISMATCH" }
```

**Linux Bash (Bit-Exact `512/512` Parity Check):**
```bash
haro --model "$MODEL" --prompt "Explain radix sort stability in detail." --max-tokens 512 --temperature 0 --seed 0 > greedy.txt
haro --model "$MODEL" --draft-vxdf "$DRAFT" --prompt "Explain radix sort stability in detail." --max-tokens 512 --temperature 0 --seed 0 > spec.txt
diff -q greedy.txt spec.txt && echo "PARITY_512_512=EXACT_MATCH"
```

---

## 1. Prerequisites

Install the companion Apache-2.0 `Mih` codec and pack verifier:

```bash
git clone --branch v0.2.0 https://github.com/MuThetaLabs/mih.git
pip install ./mih
```

Verify your binary is on `PATH`:

```bash
haro --version
# or:
haro-server --help
```

## 2. Standard CUDA Launch (RTX 3090 / Laptop RTX 4090 / Blackwell)

Runs pure-VRAM serving with deferred-commit `SealKV` (`B=64`), `LSA-32 +-1` boundary halos, bit-exact `v4` cold prefill, **Native Vision (BF16)**, and compact `DFlash2 (VXDF v5)` (`VXDF`) speculative drafting:

```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_LSA_HALO=1 \
HARO_SPLAT_PF_INTERIOR=v4 \
HARO_PYSERVE_SRPF=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-35b-a3b-mih1-base.mih \
  --vision /path/to/mmproj-bf16.gguf \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 262144 \
  --yarn auto \
  --host 127.0.0.1 \
  --port 8080
```

Optional CUDA flags:
- **Blackwell `sm_120` vectorized path:** add `HARO_R6_VECTOR_T9=1 HARO_R6_C0BW=1`.
- **Opt-in grouped MoE v2 (`B=1`):** add `HARO_MIH_GROUPED_V2=1`.
- **Edit-heavy `Haro Metal Turbo` (CUDA opt-in):** enable only for copy/refactor workloads; keep default off on novel first-exposure prompts.

## 3. Multi-Million-Token Context (`Splat-Page-Router` + Splat-Tree)

To serve `1M-4M` live tokens on a 16-24 GB GPU (or `8.00M` filled live with host-RAM context pages on a 24 GB GPU with 64 GB host RAM):

```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SPLAT_PF_INTERIOR=v4 \
HARO_SPEC_FIXED_SPLAT=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-35b-a3b-mih1-base.mih \
  --vision /path/to/mmproj-bf16.gguf \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --splat-page-router on \
  --splat-tree on \
  --ple-io direct \
  --ctx-size 4194304 \
  --yarn auto \
  --host 127.0.0.1 \
  --port 8080
```

## 4. Tiered KV Paging (`Ping-Pong Prefetch`) and Prefix CoW

Enable asynchronous host-RAM slot paging so warm multi-session `256K` prompts resume without re-prefilling:

```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_PAGING_SLOTS=2 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-35b-a3b-mih1-base.mih \
  --ctx-size 262144 \
  --yarn auto \
  --host 127.0.0.1 \
  --port 8080
```

Pass `"haro_prefix": "repo-main-v1"` in your `POST /v1/chat/completions` JSON body to branch concurrent requests off a shared immutable prefix via Copy-on-Write (`CoW`).

## 5. Apple Silicon Launch (`16 GB` Mac Mini M4, Strictly `0` OS Swap-Outs)

Disables implicit RAM checkpoint hoarding (`--cache-ram 0 --ctx-checkpoints 0`) and keeps ALU zero-LUT decoding enabled (`HARO_MIH1_USE_LUT=0`):

```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_MIH1_USE_LUT=0 \
HARO_PYSERVE_SRPF=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-spine.gguf \
  --mih-overlay /path/to/qwen4-mih41-daily.mih \
  --mih-res-budget-mib 0 \
  --vision /path/to/mmproj-bf16.gguf \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 524288 \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --ngl 99 \
  --fit off \
  --host 127.0.0.1 \
  --port 8080
```

To verify zero OS swap-outs on macOS, check `vm_stat | grep Pageouts` before and after your run.

## 6. Smoke Test and Live Telemetry Checks

### Text completion (`128K` output cap)

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 131072,
    "temperature": 0.0,
    "messages": [
      {"role": "user", "content": "Write a concise Python binary search with type hints."}
    ]
  }'
```

### Live Yamazumi Takt-Time profiling

Start the server with `HARO_TAKT_TRACE=1`, then query per-gear stage latencies:

```bash
curl -s http://127.0.0.1:8080/v1/takt
```

### Native Vision (BF16) request

Send an OpenAI-compatible `image_url` (base64 data URI) inside `messages[].content` to `POST /v1/chat/completions` when `--vision` is loaded. Repeat turns on the same image reuse the resident BF16 vision KV cache automatically.

## 7. Quick Environment Reference

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `HARO_MAX_OUTPUT_TOKENS` | Output token cap (`>= 256K` models) | `131072` |
| `HARO_KV_FORMAT` | KV format (`tqt_kv4` or `fp16`) | `tqt_kv4` |
| `HARO_SEALKV_BLOCK` | Deferred-commit SealKV block size | `64` |
| `HARO_LSA_HALO` | Enable `LSA-32 +-1` boundary halo | `1` |
| `HARO_SPLAT_PF_INTERIOR` | Bit-exact 4-head warp-shared K/V cold prefill | `v4` |
| `HARO_PAGING_SLOTS` | Tiered KV Paging (`Ping-Pong Prefetch`) slots | `2` |
| `HARO_MIH1_USE_LUT` | Force zero-LUT ALU decoding (`0` = zero-LUT) | `0` |
| `HARO_SPEC_FIXED_TABLE` | Fixed verify-window table for Splat page-router path | Unset |
| `HARO_SPEC_FIXED_POLICY_TABLE` | Fixed round-time table for draft policy (gated by `HARO_SPEC_FIXED=1`) | Unset |
| `HARO_TAKT_TRACE` | Expose `X-Haro-Takt-Trace` and `GET /v1/takt` | `0` |

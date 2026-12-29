**Haro Engine v1.2.1** is a focused maintenance and usability release on top of `v1.2.0`. It promotes verified zero-regression serving defaults directly into `--tier auto`, hardens OpenAI-compatible tool calling and health endpoints for automated agentic evaluation, and removes 17 unused legacy optional reader files to keep the runtime focused on native `MIH1` and `GGUF` serving with preserved BF16 Vision and native CUDA Audio (`HAP1`).

## What changed

### Zero-flag `--tier auto` defaults
Users no longer need long flag lists to match verified `v1.2.0` throughput and determinism envelopes on single-GPU serving:
- **Hoisted context preparation (`hc-prep-once`)** enabled automatically when unset.
- **Eight-way CoDA and pending-slot ownership (`coda-8way`, `coda-owns-pending`)** enabled automatically on `>= 128K` contexts when host CoDA is active, with a **safe pure-VRAM auto-downgrade at `64K`** so 24 GB GPUs do not abort when all KV pages fit inside VRAM. Explicit `--coda-8way 1` remains strictly fail-closed when no eligible pool exists.
- **Shared-chassis CPU offload knee (`cnd-cpu-threads=2`)** promoted as the default for partial-VRAM serving (overridable via `--cnd-cpu-threads`).
- **Deterministic KV scoring default (`lop3-coda-sticky=0`)** set automatically across tiers for exact KL parity.
- **Decode MMVQ dispatch thresholds (`q8-out-mmvq-max-t=16`, `q5k-in-mmvq-max-t=16`)** enabled automatically when unset.
- All experimental levers remain strictly opt-in (`0`) by default, and explicit CLI flags always override auto defaults.

### OpenAI-compatible serving & OpenEvals compatibility
- Added canonical `GET /health` HTTP `200` `{"status": "ok"}` response support for automated readiness polling.
- Normalized `<tool_call>` blocks into structured OpenAI `tool_calls` JSON responses with `finish_reason: "tool_calls"` and zero raw markup leakage.
- Enforced the `131,072` (`128K`) default `max_tokens` output limit when clients omit, zero, or pass `-1` for output caps so long reasoning and tool calls do not truncate.
- Verified on a local `262K` multi-turn terminal smoke test: `10/10` pass, `24/24` valid structured tool calls, `0.00%` truncations, `0.00%` repeat loops, and `0.96 s/task`.

### Leaner native runtime
- Removed `17` unused legacy optional reader files (`425,862` bytes) and their build references (`-1.45 MB` Windows binary size reduction).
- Runtime remains `100%` focused on native `MIH1` and `GGUF` inference, BF16 Vision (`visual.*`), and native CUDA Audio (`HAP1`).

## Hardware gate verification & SHA-256 checksums

### Linux `sm_86` (`RTX 3090 24 GB`, `250.00 W` cap)
- **Binary:** Linux release binary (`88,544,112` bytes, `0` register spills, `VISION=ON`, `AUDIO=ON`)
- **SHA-256:** `bfebcefbd6a694ca3c26fda5fe1af9c7a1ae2f51b9e88ed7d5f701e59b926f3c`
- **Pure `--tier auto` (`131,072` output token cap):** `64K` pure-VRAM auto-downgrade (`PASS`), `256K` (`5,623.0` pf / `135.08` dec tok/s, `5/5` retrieval, `21.68 GiB`), `1M` (`5,723.8` pf / `96.42` dec tok/s, `5/5` retrieval, `21.68 GiB`), `4/4` native BF16 Vision (`PASS` on both `Pro-24GB` and `Balanced-16GB`), and `10/10` local `262K` multi-turn terminal coding-agent smoke (`24/24` valid structured tool calls, `0.00%` truncations, `0.00%` repeat loops, `0.96 s/task`).

### Windows `sm_89` (`Laptop RTX 4090 16 GB`, `80.000 W` cap)
- **Binary:** Windows release binary (`76,902,912` bytes, `0` register spills, `VISION=ON`, `AUDIO=ON`)
- **SHA-256:** `2c94d14b012d982fe155fc7a87051a864fe64e261b81be6742bfd382800ff73b`
- **Pure `--tier auto` (`131,072` output token cap, `0` power breaches, `0 B` VRAM leak):** `64K` `4/4` BF16 Vision (`PASS`), `256K` (`3,695.8` pf / `131.91` dec tok/s, `5/5` retrieval, `100.0%` unique lines, `4/4` BF16 Vision `PASS`), `1M` (`3,670.2` pf / `130.81` dec tok/s, `5/5` retrieval, `91.5%` unique lines), `Balanced-16GB` (`119.41` tok/s, `2.001 tok/J`) and `Pro-12GB` (`118.98` tok/s, `2.155 tok/J`) at `64K` (`PASS`), and native CUDA Audio (`HAP1`) E2E (`PASS`).

## Credits
- `DFlash2` for speculative drafter weights; `Haro Engine` for the native runtime, CUDA/Metal verification kernels, and `LOP3.LUT` scoring pipeline; `Qwen` for base model families; `llama.cpp` and `Strata` for upstream heritage.

## Limits
- On `sm_89` `1M` context, decode is `-4.09%` versus approximate sticky scoring because `--tier auto` enforces the exact `KL 0.0` default (`lop3-coda-sticky=0`); users preferring approximate sticky scoring can pass `--lop3-coda-sticky 1`.
- Tool-calling verification covers a local `262K` multi-turn terminal suite (`10/10`); broader public agentic and vision benchmark suites are scheduled for bundled release milestones.

# Haro Engine v1.0 -- 1-Page Live Demo Preflight Card

Run these 5 checks before starting the [5-Minute Live Demo Script](DEMO-GUIDE-v1.0.md). Keep one compute workload per physical GPU and `HARO_MAX_OUTPUT_TOKENS=131072`.

## 1. Verify GPU Power Cap & Free VRAM (or macOS Zero-Swap)

```powershell
# Windows / Linux CUDA (Laptop RTX 4090: 80.00 W | Desktop RTX 3090: 250.00 W)
nvidia-smi --query-gpu=name,enforced.power.limit,temperature.gpu,memory.used,memory.free --format=csv
```

```bash
# macOS Apple Silicon (16 GB M4 -- record baseline Pageouts before launch)
vm_stat | grep Pageouts
```

## 2. Check Local Port `8080` Is Free

```powershell
# Windows PowerShell
Get-NetTCPConnection -LocalPort 8080 -ErrorAction SilentlyContinue | Select-Object LocalPort, State, OwningProcess
```

```bash
# Linux / macOS
ss -tlnp 2>/dev/null | grep :8080 || lsof -iTCP:8080 -sTCP:LISTEN || echo "PORT_8080_FREE"
```

## 3. Start `haro-server` (`128K` Output Cap + Native Vision BF16)

```powershell
# Windows PowerShell (CUDA)
$env:HARO_KV_FORMAT="tqt_kv4"; $env:HARO_SEALKV_BLOCK="64"; $env:HARO_LSA_HALO="1"
$env:HARO_SPLAT_PF_INTERIOR="v4"; $env:HARO_PYSERVE_SRPF="1"; $env:HARO_MAX_OUTPUT_TOKENS="131072"
haro-server --model .\models\qwen4-35b-a3b-mih1-base.mih --vision .\models\mmproj-bf16.gguf `
  --draft-vxdf .\models\qwen4_dflash2_5l.vxdf --ctx-size 262144 --yarn auto --host 127.0.0.1 --port 8080
```

```bash
# Linux Bash (CUDA)
HARO_KV_FORMAT=tqt_kv4 HARO_SEALKV_BLOCK=64 HARO_LSA_HALO=1 HARO_SPLAT_PF_INTERIOR=v4 HARO_PYSERVE_SRPF=1 \
HARO_MAX_OUTPUT_TOKENS=131072 haro-server --model ./models/qwen4-35b-a3b-mih1-base.mih \
  --vision ./models/mmproj-bf16.gguf --draft-vxdf ./models/qwen4_dflash2_5l.vxdf \
  --ctx-size 262144 --yarn auto --host 127.0.0.1 --port 8080
```

## 4. One-Line Health & Multimodal Readiness Check

```bash
curl -sf http://127.0.0.1:8080/health && curl -sf http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen4-35b-a3b","max_tokens":131072,"temperature":0.0,"messages":[{"role":"user","content":"Reply with OK."}]}'
```

Confirm `--vision` loaded in server startup logs (resident BF16 `mmproj`, `+0.86 GiB`) before running Demo 2 in [DEMO-GUIDE-v1.0.md](DEMO-GUIDE-v1.0.md).

## 5. Quick Recovery (Port or VRAM Conflict)

1. **Port `8080` already in use:** switch launch flag to `--port 8081` (or stop the conflicting PID shown in Step 2).
2. **Stale GPU process holding VRAM:** list active GPU PIDs with `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` and stop only the stale process before relaunching.
3. **Tight VRAM (`12-16 GB` GPU):** use `MIH1 Base` (`7.97 GiB`) with `HARO_KV_FORMAT=tqt_kv4` and `--ctx-size 131072` (or `262144`), or add `--splat-page-router on` for multi-million-token host-RAM paging.

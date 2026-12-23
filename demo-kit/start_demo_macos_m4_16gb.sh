#!/usr/bin/env bash
set -euo pipefail

# Haro v0.9 Omni Demo Kit (r3) - macOS Apple Silicon M4 16 GB (Metal runtime)
# License: Apache-2.0
# Drafter weights: DFlash2 (df2). Speculative-verification kernels and Metal runtime: Haro Engine.

DRY_RUN="0"
BIND_HOST="${HARO_BIND_HOST:-127.0.0.1}"
PORT="${HARO_PORT:-8080}"
MAX_TOKENS="${HARO_MAX_TOKENS:-131072}"
SEED="${HARO_SEED:-0}"
REPEAT="${HARO_REPEAT:-1}"
MAX_CONTEXT="${HARO_MAX_CONTEXT:-65536}"
SERVER_BIN="${HARO_MAC_BIN:-$HOME/inference/haro-metal/bin/haro-server}"
MIH_OVERLAY="${HARO_MAC_MIH:-$HOME/models/mih41/qwen4_mih41_daily_bf16.mih}"
DRAFTER_VXDF="${HARO_MAC_DRAFTER:-$HOME/models/drafters/qwen4_dflash2_5l.vxdf}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN="1"; shift ;;
    --bind) BIND_HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --max-context) MAX_CONTEXT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: start_demo_macos_m4_16gb.sh [--dry-run] [--bind IP] [--port PORT] [--max-tokens 131072] [--seed 0] [--repeat 1] [--max-context N]"
      exit 0
      ;;
    *) echo "[HARO_ABORT] Unknown option: $1" >&2; exit 1 ;;
  esac
done

# Strict release-policy parameter locks (reject overrides).
if [[ "${MAX_TOKENS}" != "131072" ]]; then
  echo "[HARO_ABORT] max_tokens=${MAX_TOKENS} rejected; release policy requires exact max_tokens=131072." >&2
  exit 1
fi
if [[ "${SEED}" != "0" ]]; then
  echo "[HARO_ABORT] seed=${SEED} rejected; release policy requires exact seed=0." >&2
  exit 1
fi
if [[ "${REPEAT}" != "1" ]]; then
  echo "[HARO_ABORT] repeat=${REPEAT} rejected; release policy requires exact repeat=1." >&2
  exit 1
fi

ENGINE_ARGS=(
  --mih-overlay "${MIH_OVERLAY}"
  --draft-fallback none
  --draft-vxdf "${DRAFTER_VXDF}"
  --max-context "${MAX_CONTEXT}"
  --vision
  --host "${BIND_HOST}"
  --port "${PORT}"
  --default-max-tokens "${MAX_TOKENS}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[HARO_DRY_RUN] Haro v0.9 Omni Demo Kit | macOS Apple M4 16 GB | engine=haro-metal | vision=BF16_ON | sw_d_guard=0 | drafter=DFlash2 | max_tokens=${MAX_TOKENS} | seed=${SEED} | repeat=${REPEAT} | url=http://${BIND_HOST}:${PORT}/#omni"
  echo "[HARO_DRY_RUN] bin=${SERVER_BIN}"
  echo "[HARO_DRY_RUN] args=${ENGINE_ARGS[*]}"
  exit 0
fi

# Fail-closed Swapouts guard: verify vm_stat Swapouts baseline == 0 AND delta == 0 (not just Pageouts).
read_swapouts() {
  vm_stat 2>/dev/null | awk '/Swapouts:/ {gsub("\\.","",$2); print $2}' | head -n 1
}

if ! command -v vm_stat >/dev/null 2>&1; then
  echo "[HARO_ABORT] vm_stat unavailable; cannot verify Swapouts baseline == 0 and delta == 0." >&2
  exit 2
fi
SWAP_OUTS_BASE="$(read_swapouts || true)"
if [[ -z "${SWAP_OUTS_BASE}" || ! "${SWAP_OUTS_BASE}" =~ ^[0-9]+$ ]]; then
  echo "[HARO_ABORT] vm_stat Swapouts reading missing or non-numeric: '${SWAP_OUTS_BASE}'." >&2
  exit 2
fi
SWAP_OUTS_NOW="$(read_swapouts || true)"
if [[ -z "${SWAP_OUTS_NOW}" || ! "${SWAP_OUTS_NOW}" =~ ^[0-9]+$ ]]; then
  echo "[HARO_ABORT] vm_stat Swapouts re-check missing or non-numeric: '${SWAP_OUTS_NOW}'." >&2
  exit 2
fi
SWAP_OUTS_DELTA="$((SWAP_OUTS_NOW - SWAP_OUTS_BASE))"
echo "[HARO_MAC_MEM] swapouts_baseline=${SWAP_OUTS_BASE} swapouts_now=${SWAP_OUTS_NOW} swapouts_delta=${SWAP_OUTS_DELTA} (required: baseline == 0 and delta == 0)"
if [[ "${SWAP_OUTS_BASE}" -ne 0 || "${SWAP_OUTS_DELTA}" -ne 0 ]]; then
  echo "[HARO_ABORT] Swapouts check failed (baseline=${SWAP_OUTS_BASE}, delta=${SWAP_OUTS_DELTA}); required baseline==0 and delta==0." >&2
  exit 2
fi
if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "[HARO_ABORT] Metal engine binary not executable: ${SERVER_BIN}" >&2
  exit 5
fi

export HARO_DEFAULT_MAX_TOKENS="${MAX_TOKENS}"
export HARO_SEED="${SEED}"
export HARO_REPEAT="${REPEAT}"
export HARO_SW_D_GUARD="0"

echo "[HARO] Launching Haro v0.9 Omni Demo Kit (Apple M4 16 GB, Metal runtime, Native BF16 Vision ON, sw_d=0, DFlash2 drafter)"
echo "[HARO] UI    : http://${BIND_HOST}:${PORT}/#omni"
echo "[HARO] API   : http://${BIND_HOST}:${PORT}/v1/chat/completions (max_tokens=${MAX_TOKENS}, seed=${SEED}, repeat=${REPEAT})"
echo "[HARO] Audio : Returns HTTP 503 cleanly (0.0 MiB leak) until an audio companion shard is loaded."

exec "${SERVER_BIN}" "${ENGINE_ARGS[@]}"

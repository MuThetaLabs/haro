#!/usr/bin/env bash
set -euo pipefail

# Haro v0.9 Omni Demo Kit (r3) - Linux RTX 3090 (sm_86, 250,000 mW exact)
# License: Apache-2.0
# Drafter weights: DFlash2 (df2). Runtime, verification, Splat-KV, and CoW kernels: Haro Engine.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DRY_RUN="0"
BIND_HOST="${HARO_BIND_HOST:-0.0.0.0}"
PORT="${HARO_PORT:-8080}"
MAX_TOKENS="${HARO_MAX_TOKENS:-131072}"
SEED="${HARO_SEED:-0}"
REPEAT="${HARO_REPEAT:-1}"
MAX_CONTEXT="${HARO_MAX_CONTEXT:-262144}"
SPLAT_RESERVE_MIB="${HARO_SPLAT_RESERVE_MIB:-512}"
COW_SHARED_ATTN="${HARO_COW_SHARED_ATTN:-0}"
SERVER_BIN="${HARO_LINUX_BIN:-${HARO_VM_BIN:-/home/mutheta/inference/build-haro-v13-r7f2-rc1-sm86/bin/haro-server}}"
MIH_OVERLAY="${HARO_MIH_KV6:-$HOME/models/mih42/qwen4_mih42_kv6_ldlq_24gb_bf16.mih}"
DRAFTER_VXDF="${HARO_DRAFTER_VXDF:-$HOME/models/drafters/qwen4_dflash2_5l.vxdf}"
PACK_DIR="${HARO_PACK_DIR:-$HOME/models/qwen4-pack/UD-IQ2_XXS/pack-trunk40}"
NATIVE_GGUF="${HARO_NATIVE_GGUF:-$HOME/models/qwen4-pack/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-trunk40.gguf}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN="1"; shift ;;
    --bind) BIND_HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --repeat) REPEAT="$2"; shift 2 ;;
    --max-context) MAX_CONTEXT="$2"; shift 2 ;;
    --splat-reserve-mib) SPLAT_RESERVE_MIB="$2"; shift 2 ;;
    --cow-shared-attn)
      if [[ $# -ge 2 && "$2" =~ ^[01]$ ]]; then
        COW_SHARED_ATTN="$2"; shift 2
      else
        COW_SHARED_ATTN="1"; shift
      fi
      ;;
    -h|--help)
      echo "Usage: start_demo_linux_sm86_250w.sh [--dry-run] [--bind IP] [--port PORT] [--max-tokens 131072] [--seed 0] [--repeat 1] [--max-context N] [--splat-reserve-mib N] [--cow-shared-attn [0|1]]"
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
if [[ ! "${SPLAT_RESERVE_MIB}" =~ ^[0-9]+$ ]]; then
  echo "[HARO_ABORT] splat-reserve-mib=${SPLAT_RESERVE_MIB} must be a non-negative integer." >&2
  exit 1
fi

ENGINE_ARGS=(
  --pack "${PACK_DIR}"
  --native "${NATIVE_GGUF}"
  --kv tqt_kv6
  --mih-overlay "${MIH_OVERLAY}"
  --mih-tier base
  --kv-grow
  --max-context "${MAX_CONTEXT}"
  --prompt-cache 8
  --haro-splat-vram-reserve-mib "${SPLAT_RESERVE_MIB}"
  --haro-cow-shared-attn "${COW_SHARED_ATTN}"
  --draft-fallback none
  --draft-vxdf "${DRAFTER_VXDF}"
  --spec 8
  --vision
  --host "${BIND_HOST}"
  --port "${PORT}"
  --default-max-tokens "${MAX_TOKENS}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[HARO_DRY_RUN] Haro v0.9 Omni Demo Kit | Linux sm_86 250,000 mW | overlay=kv6_ldlq | vision=BF16_ON | drafter=DFlash2 | max_tokens=${MAX_TOKENS} | seed=${SEED} | repeat=${REPEAT} | splat_reserve_mib=${SPLAT_RESERVE_MIB} | cow_shared_attn=${COW_SHARED_ATTN} | url=http://${BIND_HOST}:${PORT}/#omni"
  echo "[HARO_DRY_RUN] bin=${SERVER_BIN}"
  echo "[HARO_DRY_RUN] args=${ENGINE_ARGS[*]}"
  exit 0
fi

# Source Phase 208 exact finite-decimal / exact-milliwatt POSIX awk guard.
# shellcheck source=guard_linux.sh
. "${SCRIPT_DIR}/guard_linux.sh"

NVML_LINE="$(nvidia-smi --query-gpu=enforced.power.limit,temperature.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null || true)"
if [[ -z "${NVML_LINE}" ]]; then
  echo "[HARO_ABORT] nvidia-smi reading unavailable or empty." >&2
  exit 2
fi
# Reject multi-line / ambiguous output.
LINE_COUNT="$(printf '%s\n' "${NVML_LINE}" | wc -l | tr -d '[:space:]')"
if [[ "${LINE_COUNT}" != "1" ]]; then
  echo "[HARO_ABORT] Ambiguous nvidia-smi output (lines=${LINE_COUNT})." >&2
  exit 2
fi

# Split CSV delimiter ", " without trimming malformed field whitespace.
IFS=',' read -r LIMIT_RAW TEMP_RAW MEM_RAW <<< "${NVML_LINE}"
LIMIT_FIELD="${LIMIT_RAW}"
TEMP_FIELD="${TEMP_RAW# }"
MEM_FIELD="${MEM_RAW# }"

if ! LC_ALL=C HARO_MEM_IN="${MEM_FIELD}" awk 'BEGIN { exit (ENVIRON["HARO_MEM_IN"] ~ /^[0-9]+([.][0-9]+)?$/) ? 0 : 2 }' </dev/null; then
  echo "[HARO_ABORT] Invalid memory.used decimal field: '${MEM_FIELD}'." >&2
  exit 2
fi

if ! haro_check_linux "${SCRIPT_DIR}" "${LIMIT_FIELD}" "${TEMP_FIELD}"; then
  echo "[HARO_ABORT] Haro Linux guard rejected telemetry or missing seal (limit='${LIMIT_FIELD}', temp='${TEMP_FIELD}', required=250000 mW exact & 0<=temp<=83 C)." >&2
  exit 2
fi
echo "[HARO_NVML] enforced_limit=${LIMIT_FIELD}W (250000 mW exact) temp=${TEMP_FIELD}C mem_used=${MEM_FIELD}MiB"

ACTIVE_APPS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]')"
if [[ -n "${ACTIVE_APPS}" ]]; then
  echo "[HARO_ABORT] Competing GPU compute PID(s) active: ${ACTIVE_APPS}" >&2
  exit 4
fi
if [[ ! -x "${SERVER_BIN}" ]]; then
  echo "[HARO_ABORT] Engine binary not executable: ${SERVER_BIN}" >&2
  exit 5
fi

export HARO_DEFAULT_MAX_TOKENS="${MAX_TOKENS}"
export HARO_SEED="${SEED}"
export HARO_REPEAT="${REPEAT}"
export HARO_SPLAT_KV="1"
export HARO_GDN_STATE_Q8="1"
export HARO_KV_GROW_RESERVE_MIB="512"

echo "[HARO] Launching Haro v0.9 Omni Demo Kit (sm_86, 250,000 mW exact, kv6_ldlq, Native BF16 Vision ON, DFlash2 drafter)"
echo "[HARO] UI    : http://${BIND_HOST}:${PORT}/#omni"
echo "[HARO] API   : http://${BIND_HOST}:${PORT}/v1/chat/completions (max_tokens=${MAX_TOKENS}, seed=${SEED}, repeat=${REPEAT})"
echo "[HARO] Audio : Returns HTTP 503 cleanly (0.0 MiB leak) until an audio companion shard is loaded."

exec "${SERVER_BIN}" "${ENGINE_ARGS[@]}"

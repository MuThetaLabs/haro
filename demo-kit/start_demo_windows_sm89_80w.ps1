# Haro v0.9 Omni Demo Kit (r3) - Windows RTX 4090 Laptop (sm_89, 80,000 mW exact)
# License: Apache-2.0
# Drafter weights: DFlash2 (df2). Runtime, verification, Splat-KV, and CoW kernels: Haro Engine.
param(
    [switch]$DryRun,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8080,
    [int]$MaxTokens = 131072,
    [int]$Seed = 0,
    [int]$Repeat = 1,
    [int]$MaxContext = 131072,
    [int]$SplatReserveMib = 256,
    [ValidateSet(0, 1)]
    [int]$CowSharedAttn = 0,
    [string]$ServerExe = $(if ($env:HARO_WINDOWS_BIN) { $env:HARO_WINDOWS_BIN } else { "D:\experiments\builds\haro-v09-r7f2-rc1-sm89-80w\bin\haro-server.exe" }),
    [string]$MihOverlay = $(if ($env:HARO_MIH_KV5) { $env:HARO_MIH_KV5 } else { "D:\experiments\models\mih42\qwen4_mih42_kv5_ldlq_16gb_bf16.mih" }),
    [string]$DrafterVxdf = $(if ($env:HARO_DRAFTER_VXDF) { $env:HARO_DRAFTER_VXDF } else { "D:\experiments\models\drafters\qwen4_dflash2_5l.vxdf" }),
    [string]$PackDir = $(if ($env:HARO_PACK_DIR) { $env:HARO_PACK_DIR } else { "D:\experiments\models\qwen4-pack\UD-IQ2_XXS\pack-trunk40" }),
    [string]$NativeGguf = $(if ($env:HARO_NATIVE_GGUF) { $env:HARO_NATIVE_GGUF } else { "D:\experiments\models\qwen4-pack\UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-trunk40.gguf" })
)

$ErrorActionPreference = "Stop"

# Strict release-policy parameter locks (reject overrides).
if ($MaxTokens -ne 131072) {
    throw "[HARO_ABORT] max_tokens=$MaxTokens rejected; release policy requires exact max_tokens=131072."
}
if ($Seed -ne 0) {
    throw "[HARO_ABORT] seed=$Seed rejected; release policy requires exact seed=0."
}
if ($Repeat -ne 1) {
    throw "[HARO_ABORT] repeat=$Repeat rejected; release policy requires exact repeat=1."
}
if ($SplatReserveMib -lt 0) {
    throw "[HARO_ABORT] SplatReserveMib=$SplatReserveMib must be non-negative."
}

$EngineArgs = @(
    "--pack", $PackDir,
    "--native", $NativeGguf,
    "--kv", "tqt_kv4",
    "--mih-overlay", $MihOverlay,
    "--mih-tier", "base",
    "--kv-grow",
    "--max-context", "$MaxContext",
    "--prompt-cache", "8",
    "--host-kv-coda", "on",
    "--haro-splat-vram-reserve-mib", "$SplatReserveMib",
    "--haro-cow-shared-attn", "$CowSharedAttn",
    "--draft-fallback", "none",
    "--draft-vxdf", $DrafterVxdf,
    "--spec", "8",
    "--vision",
    "--host", $BindHost,
    "--port", "$Port",
    "--default-max-tokens", "$MaxTokens"
)

if ($DryRun) {
    Write-Host "[HARO_DRY_RUN] Haro v0.9 Omni Demo Kit | Windows sm_89 80,000 mW | overlay=kv5_ldlq | vision=BF16_ON | drafter=DFlash2 | max_tokens=$MaxTokens | seed=$Seed | repeat=$Repeat | splat_reserve_mib=$SplatReserveMib | cow_shared_attn=$CowSharedAttn | url=http://${BindHost}:${Port}/#omni"
    Write-Host "[HARO_DRY_RUN] exe=$ServerExe"
    Write-Host "[HARO_DRY_RUN] args=$($EngineArgs -join ' ')"
    exit 0
}

# Load Phase 208 exact finite-decimal / exact-milliwatt guard from the trusted kit root.
$KitRoot = $PSScriptRoot
. (Join-Path $KitRoot "PowerGuard.ps1")

# Single-device query: fail closed on missing/empty/partial/malformed readings (pass raw strings unmodified).
$nvmlRaw = @(& nvidia-smi --query-gpu=enforced.power.limit,temperature.gpu,memory.used --format=csv,noheader,nounits 2>$null)
if ($nvmlRaw.Count -ne 1 -or -not ($nvmlRaw[0] -is [string]) -or $nvmlRaw[0].Length -eq 0) {
    throw "[HARO_ABORT] nvidia-smi reading missing or ambiguous."
}
$fields = $nvmlRaw[0] -split ', ', -1
if ($fields.Length -ne 3) {
    throw "[HARO_ABORT] Incomplete nvidia-smi row: '$($nvmlRaw[0])'."
}
$limitField = $fields[0]
$tempField = $fields[1]
$memField = $fields[2]

if ($memField -cnotmatch '\A[0-9]+(?:\.[0-9]+)?\z') {
    throw "[HARO_ABORT] Invalid memory.used decimal field: '$memField'."
}

$bat = Get-CimInstance -ClassName Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1
$batStatus = if ($null -ne $bat) { $bat.BatteryStatus } else { $null }

# Fail-closed exact check: requires MANIFEST.sha256 + freeze_manifest.json + BatteryStatus==2 + 80,000 mW + 0<=temp<=83 C.
Assert-HaroStart $KitRoot $limitField $tempField $batStatus
Write-Host "[HARO_NVML] enforced_limit=${limitField}W (80000 mW exact) temp=${tempField}C mem_used=${memField}MiB BatteryStatus=$batStatus"

$active = (& nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>$null | Out-String).Trim()
if ($active) {
    throw "[HARO_ABORT] Competing GPU compute PID(s) active: $active"
}
if (-not (Test-Path $ServerExe)) {
    throw "[HARO_ABORT] Engine binary not found: $ServerExe"
}

Write-Host "[HARO] Launching Haro v0.9 Omni Demo Kit (sm_89, 80,000 mW exact, kv5_ldlq, Native BF16 Vision ON, DFlash2 drafter)"
Write-Host "[HARO] UI    : http://${BindHost}:${Port}/#omni"
Write-Host "[HARO] API   : http://${BindHost}:${Port}/v1/chat/completions (max_tokens=$MaxTokens, seed=$Seed, repeat=$Repeat)"
Write-Host "[HARO] Audio : Returns HTTP 503 cleanly (0.0 MiB leak) until an audio companion shard is loaded."

$env:HARO_DEFAULT_MAX_TOKENS = "$MaxTokens"
$env:HARO_SEED = "$Seed"
$env:HARO_REPEAT = "$Repeat"
$env:HARO_MIH_RES_KEEP_FREE_MIB = "1024"
$env:HARO_KV_GROW_RESERVE_MIB = "512"
$env:HARO_SPLAT_KV = "1"
$env:HARO_GDN_STATE_Q8 = "1"

& $ServerExe @EngineArgs
exit $LASTEXITCODE

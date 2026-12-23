# Clean-room build of the CUDA backend on Windows (MSVC + CUDA). CPU only: it compiles and never opens a GPU.
# Run from an "x64 Native Tools" prompt with nvcc, cmake and ninja on PATH.
param([string]$Build = "", [string]$Archs = "89-real;89-virtual", [int]$Jobs = 6)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Build) { $Build = Join-Path $Root "build\cuda-windows" }
$env:CUDA_VISIBLE_DEVICES = "-1"
cmake -S $Root -B $Build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHARO_BACKEND=cuda "-DCMAKE_CUDA_ARCHITECTURES=$Archs" `
  -DHARO_BUILD_TESTS=OFF -DHARO_BUILD_CONVERSATION_TESTS=ON -DHARO_CHB1_V3=ON -DHARO_WINDOW_MAX_T=32 `
  -DHARO_BUILD_VISION=ON
if ($LASTEXITCODE) { exit $LASTEXITCODE }
function Invoke-HaroBuild([string[]]$BuildArgs) {
  # BelowNormal priority. The handle is read before the wait: without it ExitCode is empty after the exit, and a
  # failed build would look like a success.
  $p = Start-Process -FilePath "cmake" -ArgumentList $BuildArgs -NoNewWindow -PassThru
  $null = $p.Handle
  $p.PriorityClass = "BelowNormal"
  $p.WaitForExit()
  $rc = $p.ExitCode
  if ($null -eq $rc) { Write-Host "cmake --build: exit code unreadable"; exit 1 }
  if ($rc -ne 0) { exit $rc }
}
Invoke-HaroBuild @("--build", $Build, "--target", "haro", "haro-vision", "--parallel", "$Jobs")
Invoke-HaroBuild @("--build", $Build, "--parallel", "$Jobs")
ctest --test-dir $Build -R "_host_test$|^window_limits_test$|^kv_grow_rules_test$|^suffix_drafter_test$" `
  --no-tests=error --output-on-failure
exit $LASTEXITCODE

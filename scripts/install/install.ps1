<#
.SYNOPSIS
    Create the mp4-rl Python virtual environment (Windows), with the simulation package mp4-sim.

.DESCRIPTION
      gpu mode  - training and evaluation on an NVIDIA GPU, plus everything in cpu mode.
                  torch is taken from the cu130 wheel index.
      cpu mode  - policy checks and export, the runner on a simulated board and the
                  tests in tests\cpu.

    The same steps as install.sh. Pins live in requirements\constraints.txt; mp4-rl
    itself is installed editable.

.PARAMETER Mode
    auto (default) | gpu | cpu.  auto picks gpu when nvidia-smi is on PATH.

.PARAMETER SimSource
    Where mp4-sim comes from: a folder (a mini_pupper_4_sim checkout) or a pip URL.
    Default: the environment variable MP4_SIM_SOURCE, else its v0.3.0 release on GitHub.

.PARAMETER VenvDir
    Venv location, relative to the repo root. Default: .venv

.PARAMETER Python
    Interpreter spec passed to `uv venv --python`. Default: 3.12

.PARAMETER DryRun
    Resolve only; pass --dry-run to uv and skip the checks.

.PARAMETER SkipVerify
    Do not run the post-install check.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\install\install.ps1
    powershell -ExecutionPolicy Bypass -File scripts\install\install.ps1 -Mode gpu -SimSource ..\mini_pupper_4_sim
#>
[CmdletBinding()]
param(
    [ValidateSet("auto", "gpu", "cpu")]
    [string]$Mode = "auto",
    [string]$SimSource = $env:MP4_SIM_SOURCE,
    [string]$VenvDir = ".venv",
    [string]$Python = "3.12",
    [switch]$DryRun,
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"

$Root     = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$ReqDir   = Join-Path $Root "requirements"
$VenvPath = Join-Path $Root $VenvDir
$Py       = Join-Path $VenvPath "Scripts\python.exe"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv not found. Install: powershell -c `"irm https://astral.sh/uv/install.ps1 | iex`""
}

if ($Mode -eq "auto") {
    $Mode = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { "gpu" } else { "cpu" }
    Write-Host "[mp4-rl] auto-detected mode: $Mode"
}
$TorchBackend = if ($Mode -eq "gpu") { "cu130" } else { "cpu" }

# a folder is installed from its files (not editable); anything else is a pip URL
if (-not $SimSource) {
    $SimSource = "git+https://github.com/mangdangroboticsclub/mini_pupper_4_sim.git@v0.3.0"
}
if (Test-Path -PathType Container $SimSource) {
    $SimUri  = ([System.Uri](Resolve-Path $SimSource).Path).AbsoluteUri
    $SimSpec = "mp4-sim @ $SimUri"
} else {
    $SimSpec = "mp4-sim @ $SimSource"
}

$env:PYTHONUTF8 = "1"
$env:WANDB_MODE = "disabled"   # mjlab pulls wandb in; keep it offline

Write-Host "[mp4-rl] root    : $Root"
Write-Host "[mp4-rl] venv    : $VenvPath"
Write-Host "[mp4-rl] mode    : $Mode  (torch backend: $TorchBackend)"
Write-Host "[mp4-rl] mp4-sim : $SimSpec"

& uv venv --python $Python --allow-existing $VenvPath
if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }

$UvArgs = @("--python", $Py, "-c", (Join-Path $ReqDir "constraints.txt"),
            "--torch-backend=$TorchBackend", "-r", (Join-Path $ReqDir "$Mode.txt"),
            $SimSpec, "-e", $Root)
if ($DryRun) { $UvArgs += "--dry-run" }

Write-Host "[mp4-rl] installing $Mode requirements ..."
& uv pip install @UvArgs
if ($LASTEXITCODE -ne 0) { throw "uv pip install failed" }

if ($DryRun) {
    Write-Host "[mp4-rl] dry run complete - nothing installed."
    exit 0
}

if ($Mode -eq "gpu") {
    # mujoco_warp prints a warning per heightfield overflow from its GPU kernel; remove the warning (the physics is unchanged)
    Write-Host "[mp4-rl] patching mujoco_warp ..."
    & $Py -m mp4_sim.envs.patch_warp
    if ($LASTEXITCODE -ne 0) { throw "[mp4-rl] patching mujoco_warp failed (see above)" }
}

if (-not $SkipVerify) {
    Write-Host "[mp4-rl] verifying ..."
    & $Py (Join-Path $PSScriptRoot "verify.py") $Mode
    if ($LASTEXITCODE -ne 0) { throw "[mp4-rl] verification failed (see above)" }
}

Write-Host ""
Write-Host "[mp4-rl] done. Activate with:"
Write-Host "    $VenvPath\Scripts\Activate.ps1"

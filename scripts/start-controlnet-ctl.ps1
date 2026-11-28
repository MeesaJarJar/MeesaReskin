<#
.SYNOPSIS
    Start the standalone depth-ControlNet service on port 7861.

.DESCRIPTION
    Runs `python -m spz_ctl.serve` with the Forge venv interpreter so torch,
    diffusers and the CUDA build match the local checkpoint.  Forge itself is
    not imported or started; the service only reads its weight files.

    The interpreter is resolved in this order: the -Python parameter, then
    $env:SPZ_FORGE_PYTHON, then $env:SPZ_FORGE_VENV (a venv directory or its
    python.exe), then the recorded default below.  Nothing else about the
    machine is assumed.

    Leave this window open (or run it in a background terminal).  Ctrl+C stops
    the service and frees the VRAM.

.PARAMETER Python
    Interpreter to run the service with.  Defaults to the Forge venv on this
    machine, or an SPZ_FORGE_* environment variable.

.PARAMETER Port
    HTTP port.  7861 by default because Forge normally owns 7860.

.PARAMETER BindAddress
    Bind address, loopback by default.

.PARAMETER Device
    torch device: cuda, cuda:0 or cpu.

.PARAMETER Dtype
    auto (fp16 on CUDA), fp16, fp32 or bf16.

.EXAMPLE
    .\scripts\start-controlnet-ctl.ps1

.EXAMPLE
    .\scripts\start-controlnet-ctl.ps1 -Port 7862 -Device cuda:0

.EXAMPLE
    $env:SPZ_FORGE_VENV = "E:\forks\stable-diffusion-webui-forge\webui\venv"
    .\scripts\start-controlnet-ctl.ps1
#>
[CmdletBinding()]
param(
    [int]$Port = 7861,
    [string]$BindAddress = "127.0.0.1",
    [string]$Device = "cuda",
    [ValidateSet("auto", "fp16", "fp32", "bf16")]
    [string]$Dtype = "auto",
    [string]$Python = "",
    [string]$Ckpt = "",
    [string]$ControlNet = "",
    [string]$ControlNetName = "",
    [ValidateSet("debug", "info", "warning", "error")]
    [string]$LogLevel = "info"
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

# Interpreter: -Python, then SPZ_FORGE_PYTHON, then SPZ_FORGE_VENV, then the
# recorded default.  The default is one machine's Forge install; it is a
# fallback for convenience, never a requirement.
$defaultPython = "D:\StableProjectorz\stable-diffusion-webui-forge\webui\venv\Scripts\python.exe"
$python = $Python
if (-not $python -and $env:SPZ_FORGE_PYTHON) {
    $python = $env:SPZ_FORGE_PYTHON
}
if (-not $python -and $env:SPZ_FORGE_VENV) {
    $python = Join-Path $env:SPZ_FORGE_VENV "Scripts\python.exe"
}
if (-not $python) {
    $python = $defaultPython
}

if (-not (Test-Path -LiteralPath $python)) {
    throw ("Python interpreter not found: $python`n" +
        "Set SPZ_FORGE_VENV to a venv directory, SPZ_FORGE_PYTHON to an " +
        "interpreter, or pass -Python <path>.")
}
if (-not (Test-Path -LiteralPath (Join-Path $repoRoot "spz_ctl\serve.py"))) {
    throw "spz_ctl package not found under $repoRoot"
}

$serverArgs = @(
    "-m", "spz_ctl.serve",
    "--host", $BindAddress,
    "--port", "$Port",
    "--device", $Device,
    "--dtype", $Dtype,
    "--log-level", $LogLevel
)
if ($Ckpt) { $serverArgs += @("--ckpt", $Ckpt) }
if ($ControlNet) { $serverArgs += @("--controlnet", $ControlNet) }
if ($ControlNetName) { $serverArgs += @("--controlnet-name", $ControlNetName) }

Write-Host "spz-ctl: $python -m spz_ctl.serve --port $Port" -ForegroundColor Cyan
Write-Host "repo:    $repoRoot"

Push-Location -LiteralPath $repoRoot
try {
    & $python @serverArgs
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode

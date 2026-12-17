# =============================================================================
# Haven Sovereign Full-Stack Launcher (Delegates to haven-server-cs/scripts/haven-stack.ps1)
# Unifies haven-cpp (11436) + haven-diffusion (1235) + haven-server-cs (18799)
# =============================================================================
[CmdletBinding()]
param(
    [switch]$Status,
    [switch]$Stop,
    [switch]$Restart,
    [switch]$BootstrapModels,
    [switch]$OpenBrowser
)

$unified = Join-Path $env:USERPROFILE "source\haven-server-cs\scripts\haven-stack.ps1"
if (Test-Path $unified) {
    & $unified @PSBoundParameters
    exit $LASTEXITCODE
}

Write-Host "[haven-cpp] Unified launcher not found at $unified — starting haven-server standalone on port 11436..." -ForegroundColor Yellow
$havenServer = Join-Path $PSScriptRoot "haven-server.exe"
if (-not (Test-Path $havenServer)) { $havenServer = Join-Path $PSScriptRoot "build\haven-server.exe" }
Start-Process -FilePath $havenServer -ArgumentList "--host 127.0.0.1 --port 11436" -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
Write-Host "✓ Haven C++ LLM & OpenAI API: http://127.0.0.1:11436" -ForegroundColor Green

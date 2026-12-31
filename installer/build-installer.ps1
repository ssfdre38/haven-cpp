#Requires -Version 5.1
<#
.SYNOPSIS
    Packages Haven C++ (haven-cpp) using BarrerPack:
      - Windows NativeAOT single-file installer (HavenCpp-Setup-v<Version>-win-x64.exe + .sha256)
      - Optional Linux Debian package (.deb + .sha256) & portable archive (.tar.gz + .sha256) when -LinuxStageDir is passed
#>
[CmdletBinding()]
param(
    [string]$Version = "2.0.0",
    [string]$BuildDir = "",
    [string]$LinuxStageDir = "",
    [string]$BarrerPackDir = $(if ($env:BARRERPACK_DIR) { $env:BARRERPACK_DIR } else { "C:\Users\admin\source\barrerpack" }),
    [string]$IconPath = "",
    [ValidateSet("fast", "balanced", "max")]
    [string]$Compression = "balanced",
    [switch]$SkipWin
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($BuildDir)) { $BuildDir = Join-Path $RepoRoot "build" }
$StageWin = Join-Path $RepoRoot "build\barrerpack-stage\win-x64"
$OutDir   = Join-Path $RepoRoot "build\dist"
$Manifest = Join-Path $PSScriptRoot "barrerpack.json"
$Helper   = Join-Path $BarrerPackDir "Invoke-BarrerPack.ps1"
$cleanVer = $Version -replace '^v', ''

if (-not (Test-Path $Helper)) { throw "BarrerPack helper not found at: $Helper" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Use repo icon or shared Haven Suite icon if present
if ([string]::IsNullOrWhiteSpace($IconPath)) {
    $candidates = @(
        (Join-Path $PSScriptRoot "haven-cpp.ico"),
        "C:\Users\admin\source\haven-server-cs\installer\haven-suite.ico"
    )
    $IconPath = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

$artifacts = @()

if (-not $SkipWin) {
    Write-Host "[haven-cpp] Staging Windows x64 payload..." -ForegroundColor Cyan
    if (Test-Path $StageWin) { Remove-Item $StageWin -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $StageWin, (Join-Path $StageWin "plugins"), (Join-Path $StageWin "wwwroot") | Out-Null

    $srvExe = Join-Path $BuildDir "haven-server.exe"
    if (-not (Test-Path $srvExe)) { throw "Missing $srvExe — build haven-cpp first." }
    Copy-Item $srvExe $StageWin -Force

    foreach ($extraExe in @("haven-cli.exe", "haven-bake.exe")) {
        $p = Join-Path $BuildDir $extraExe
        if (Test-Path $p) { Copy-Item $p $StageWin -Force }
    }

    # Stage modular Intelligence architecture/backend/capability DLLs (modules/{arch,backend,cap}/*.dll)
    $modulesSrc = Join-Path $BuildDir "modules"
    if (Test-Path $modulesSrc) {
        foreach ($sub in @("arch", "backend", "cap")) {
            $subSrc = Join-Path $modulesSrc $sub
            if (Test-Path $subSrc) {
                $subDst = Join-Path $StageWin "modules\$sub"
                New-Item -ItemType Directory -Force -Path $subDst | Out-Null
                Get-ChildItem -Path $subSrc -Filter "*.dll" -File | ForEach-Object {
                    Copy-Item $_.FullName $subDst -Force
                }
            }
        }
    }

    # Stage cold on-demand sovereign plugin DLLs
    $pluginsSrc = Join-Path $BuildDir "plugins"
    if (Test-Path $pluginsSrc) {
        Get-ChildItem -Path $pluginsSrc -Filter "*.dll" -File | ForEach-Object {
            Copy-Item $_.FullName (Join-Path $StageWin "plugins") -Force
        }
    }

    # Stage clean Featherlight Studio web UI (strictly excluding private vaults, uploads, and local configs)
    $wwwSrc = Join-Path $RepoRoot "wwwroot"
    $wwwDst = Join-Path $StageWin "wwwroot"
    if (Test-Path $wwwSrc) {
        foreach ($f in @("index.html", "gallery.html", "memories.html")) {
            $fp = Join-Path $wwwSrc $f
            if (Test-Path $fp) { Copy-Item $fp $wwwDst -Force }
        }
        $assetsSrc = Join-Path $wwwSrc "assets"
        if (Test-Path $assetsSrc) {
            Copy-Item $assetsSrc $wwwDst -Recurse -Force
        }
    }

    # Bundle LLVM-MinGW UCRT runtime DLLs so clean Windows PCs need zero runtime installs
    foreach ($dll in @("libc++.dll", "libunwind.dll", "libomp.dll")) {
        $srcDll = ($env:PATH -split ';') | ForEach-Object { if ($_) { Join-Path $_ $dll } } | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $srcDll) { throw "Required runtime DLL not found in PATH: $dll" }
        Copy-Item $srcDll $StageWin -Force
    }

    # Launcher, icon, and license documents
    Copy-Item (Join-Path $PSScriptRoot "Start_Haven_Cpp.bat") $StageWin -Force
    if ($IconPath -and (Test-Path $IconPath)) {
        Copy-Item $IconPath (Join-Path $StageWin "haven-cpp.ico") -Force
    }
    foreach ($doc in @("README.md", "LICENSE", "COMMERCIAL_LICENSE.md", "NOTICE")) {
        $dp = Join-Path $RepoRoot $doc
        if (Test-Path $dp) { Copy-Item $dp $StageWin -Force }
    }

    # Hard privacy & hygiene gate
    $forbidden = Get-ChildItem -Path $StageWin -Recurse -Force -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -match '\.(hmb|db|db-wal|db-shm|log|pdb)$' -or
        $_.Name -in @("discord_config.json", "models_config.json", "memories.json", "knowledge_graph.json") -or
        $_.FullName -match 'wwwroot\\uploads'
    }
    if ($forbidden) {
        throw "PRIVACY GATE FAILED — forbidden files in stage: $($forbidden.FullName -join ', ')"
    }

    $winSetup = Join-Path $OutDir "HavenCpp-Setup-v$cleanVer-win-x64.exe"
    $packArgs = @{
        Target            = "win"
        ManifestPath      = $Manifest
        InputDir          = $StageWin
        OutputPath        = $winSetup
        Version           = $cleanVer
        Compression       = $Compression
        InspectAfterBuild = $true
    }
    if ($IconPath -and (Test-Path $IconPath)) { $packArgs.IconPath = $IconPath }
    & $Helper @packArgs
    $artifacts += $winSetup
}

if (-not [string]::IsNullOrWhiteSpace($LinuxStageDir) -and (Test-Path $LinuxStageDir)) {
    $debOut = Join-Path $OutDir "haven-cpp_${cleanVer}_amd64.deb"
    $tarOut = Join-Path $OutDir "haven-cpp-v${cleanVer}-linux-x64.tar.gz"
    & $Helper -Target deb -ManifestPath $Manifest -InputDir $LinuxStageDir -OutputPath $debOut -Version $cleanVer -Arch amd64 -InspectAfterBuild
    & $Helper -Target targz -ManifestPath $Manifest -InputDir $LinuxStageDir -OutputPath $tarOut -Version $cleanVer -TarRoot "haven-cpp-$cleanVer"
    $artifacts += @($debOut, $tarOut)
}

if ($artifacts.Count -gt 0) {
    $sums = foreach ($a in $artifacts) {
        $h = (Get-FileHash -Path $a -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h  $(Split-Path -Leaf $a)"
    }
    Set-Content -Path (Join-Path $OutDir "SHA256SUMS.txt") -Value $sums -Encoding ASCII
}

Write-Host "[haven-cpp] BarrerPack build complete -> $OutDir" -ForegroundColor Green

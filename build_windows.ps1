<#
.SYNOPSIS
  Repeatable Windows build script for Elzaine AI v0.0.4 -> ElzaineAI-Setup-v0.0.4.exe
.DESCRIPTION
  1. Creates/uses a clean build venv (never ships venv/).
  2. Installs pinned requirements.txt + PyInstaller.
  3. Bundles optional llama.cpp binaries from .\tools\llama-cpp\ (if present).
  4. Compiles PyInstaller onedir bundle into .\dist\ElzaineAI\.
  5. Compiles .\package\ElzaineAI-Setup-v0.0.4.exe with Inno Setup (ISCC.exe).
  6. Prints SHA-256 hash ready for GitHub Releases.
#>

param(
    [string]$LlamaCppReleaseZip = "",
    [switch]$FetchLlamaCpp,
    [ValidateSet("cpu", "cuda", "vulkan")][string]$Backend = "cpu",
    [switch]$SkipVenv
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== Elzaine AI v0.0.4 — Windows Installer Build ===" -ForegroundColor Cyan

# 1. Optional venv setup
if (-not $SkipVenv) {
    if (-not (Test-Path ".build-venv")) {
        python -m venv .build-venv
    }
    & ".\.build-venv\Scripts\Activate.ps1"
}

python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller

# 2. Optional llama.cpp binary download into tools/llama-cpp/
$LlamaDir = Join-Path $Root "tools\llama-cpp"
New-Item -ItemType Directory -Force -Path $LlamaDir | Out-Null
if ($LlamaCppReleaseZip -ne "" -and (Test-Path $LlamaCppReleaseZip)) {
    Write-Host "[*] Extracting llama.cpp binaries from $LlamaCppReleaseZip..." -ForegroundColor Yellow
    Expand-Archive -Path $LlamaCppReleaseZip -DestinationPath $LlamaDir -Force
} elseif ($FetchLlamaCpp) {
    Write-Host "[*] Fetching official llama.cpp ($Backend) via tools\fetch_llama_cpp.py..." -ForegroundColor Cyan
    python tools\fetch_llama_cpp.py --backend $Backend
}
if (-not (Test-Path (Join-Path $LlamaDir "llama-server.exe"))) {
    Write-Warning "tools\llama-cpp\llama-server.exe not found. Re-run with -FetchLlamaCpp or run: python tools\fetch_llama_cpp.py --backend cpu"
}

# 3. Ensure optimized icon exists
if (-not (Test-Path "ui\logo.ico")) {
    throw "ui\logo.ico missing. Run asset optimizer first."
}

# 4. Run PyInstaller onedir build
Write-Host "[*] Building PyInstaller onedir bundle..." -ForegroundColor Cyan
pyinstaller --noconfirm ElzaineAI.spec

# 5. Build Inno Setup installer
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $Iscc) {
    Write-Warning "Inno Setup 6 (ISCC.exe) not found. Install from https://jrsoftware.org/isinfo.php (free), then run:"
    Write-Host "  ISCC.exe packaging\ElzaineAI.iss"
    exit 0
}

Write-Host "[*] Compiling ElzaineAI-Setup-v0.0.4.exe with Inno Setup..." -ForegroundColor Cyan
& $Iscc "packaging\ElzaineAI.iss"

$SetupExe = Join-Path $Root "package\ElzaineAI-Setup-v0.0.4.exe"
if (Test-Path $SetupExe) {
    $SizeMB = [math]::Round((Get-Item $SetupExe).Length / 1MB, 2)
    $Hash = (Get-FileHash $SetupExe -Algorithm SHA256).Hash
    Write-Host "`n[OK] Built: $SetupExe ($SizeMB MB)" -ForegroundColor Green
    Write-Host "[OK] SHA-256: $Hash" -ForegroundColor Green
    Write-Host "Upload to GitHub Releases tag v0.0.4 and point website download link to it." -ForegroundColor Gray
}

# setup-windows.ps1
# Path A setup for Magenta RealTime on Windows 11.
# Installs the JAX-backed Python package, sets MAGENTA_HOME,
# downloads the model + shared resources. Idempotent — safe to re-run.

$ErrorActionPreference = "Stop"

# --- Config (edit if you want a different location) -----------------------
$MagentaHome = Join-Path $env:USERPROFILE "Magenta"
$MagentaHome = Join-Path $MagentaHome "magenta-rt-v3"
$env:MAGENTA_HOME = $MagentaHome
[System.Environment]::SetEnvironmentVariable("MAGENTA_HOME", $MagentaHome, "User")

$VenvPath = Join-Path (Get-Location) ".venv"
$PythonVersion = "3.12"

# --- 1. Python check ------------------------------------------------------
Write-Host "==> Checking Python $PythonVersion..." -ForegroundColor Cyan
$py = $null
try {
  $ver = & py -$PythonVersion --version 2>$null
  if ($LASTEXITCODE -eq 0) { $py = "py -$PythonVersion" }
} catch {}
if (-not $py) {
  Write-Error "Python $PythonVersion not found. Install it from https://python.org/downloads/ (Windows installer, 64-bit). Tick 'Add Python to PATH' and 'py launcher'."
}
Write-Host "    found: $ver"

# --- 2. Venv --------------------------------------------------------------
if (-not (Test-Path $VenvPath)) {
  Write-Host "==> Creating venv at $VenvPath..." -ForegroundColor Cyan
  & py -$PythonVersion -m venv $VenvPath
}
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
$VenvPip    = Join-Path $VenvPath "Scripts\pip.exe"

Write-Host "==> Upgrading pip..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip --quiet

# --- 3. Install magenta-rt with JAX backend -------------------------------
Write-Host "==> Installing magenta-rt[jax]..." -ForegroundColor Cyan
& $VenvPip install --upgrade "magenta-rt[jax]"

# --- 4. Sanity: JAX + device ---------------------------------------------
Write-Host "==> JAX device check:" -ForegroundColor Cyan
& $VenvPython -c "import jax; print('    jax', jax.__version__, 'devices:', jax.devices())"

# --- 5. Download shared resources (MusicCoCa, SpectroStream) -------------
$resourcesDir = Join-Path $MagentaHome "resources"
if (-not (Test-Path (Join-Path $resourcesDir "musiccoca"))) {
  Write-Host "==> Downloading shared resources to $MagentaHome ..." -ForegroundColor Cyan
  & $VenvPip show magenta-rt | Out-Null
  $mrt = Join-Path $VenvPath "Scripts\mrt.exe"
  & $mrt models init --download-path $MagentaHome
} else {
  Write-Host "==> Shared resources already present, skipping." -ForegroundColor DarkGray
}

# --- 6. Download raw checkpoint for JAX (NOT the .mlxfn) -----------------
$ckptDir = Join-Path $MagentaHome "checkpoints"
$ckptFile = Join-Path $ckptDir "mrt2_base.safetensors"
if (-not (Test-Path $ckptFile)) {
  Write-Host "==> Downloading mrt2_base.safetensors ..." -ForegroundColor Cyan
  $mrt = Join-Path $VenvPath "Scripts\mrt.exe"
  & $mrt checkpoints download mrt2_base --download-path $MagentaHome
} else {
  Write-Host "==> Checkpoint already present, skipping." -ForegroundColor DarkGray
}

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "  MAGENTA_HOME = $MagentaHome"
Write-Host "  venv         = $VenvPath"
Write-Host ""
Write-Host "Quick test (4s of audio from text prompt):" -ForegroundColor Yellow
Write-Host "  & '$VenvPath\Scripts\python.exe' generate-windows.py --prompt 'ambient pads with sub bass'"

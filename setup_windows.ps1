param(
    [switch]$SkipInstall
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Get-Command py -ErrorAction SilentlyContinue
if (-not $python) {
    $python = Get-Command python -ErrorAction SilentlyContinue
}
if (-not $python) {
    throw 'Python was not found. Install Python 3.12 or newer and enable it in PATH.'
}

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    & $python.Source -3 -m venv .venv
}

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
& $venvPython -m pip install --upgrade pip --disable-pip-version-check
if (-not $SkipInstall) {
    & $venvPython -m pip install --disable-pip-version-check -r requirements.txt
}

$cache = Join-Path $root '.venv\matplotlib-cache'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = $cache

& $venvPython -c "import numpy, pandas, scipy, statsmodels, matplotlib; print('Environment OK'); print('Python:', __import__('sys').version.split()[0]); print('pandas:', pandas.__version__); print('statsmodels:', statsmodels.__version__)"
Write-Host "`nReady. Activate with: .\.venv\Scripts\Activate.ps1"

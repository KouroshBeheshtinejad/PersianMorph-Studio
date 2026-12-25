$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Error "Project virtual environment was not found at $VenvPython. Create it with: py -3.13 -m venv .venv"
    exit 1
}

$env:PYTHONPATH = Join-Path $ProjectRoot 'src'
Set-Location $ProjectRoot
& $VenvPython '.\scripts\export_site_data.py'
if ($LASTEXITCODE -ne 0) {
    Write-Error 'Could not prepare the offline application. Run scripts/prepare_data.py and check the reported validation errors.'
    exit $LASTEXITCODE
}

try {
    $existing = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2
    if ($existing.status -eq 'ok') {
        Write-Host 'PersianMorph Studio is already running: http://127.0.0.1:8000'
        Write-Host 'Stop the existing server from its original terminal with Ctrl+C.'
        exit 0
    }
} catch {
    # No healthy server is listening on the target loopback port.
}

Write-Host 'PersianMorph Studio: http://127.0.0.1:8000'
Write-Host 'Stop the local server with Ctrl+C.'
& $VenvPython -m uvicorn persianmorph.api.app:app --host 127.0.0.1 --port 8000
if ($LASTEXITCODE -ne 0) {
    Write-Error "Local server exited with code $LASTEXITCODE. Check that dependencies are installed and port 8000 is free."
    exit $LASTEXITCODE
}

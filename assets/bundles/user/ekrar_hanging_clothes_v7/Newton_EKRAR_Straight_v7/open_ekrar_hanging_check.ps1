$ErrorActionPreference = 'Stop'
# Prefer an activated Python environment, then the per-user Newton installation.
$clothPython = 'python.exe'
if (-not $env:VIRTUAL_ENV -and -not $env:CONDA_PREFIX -and $env:LOCALAPPDATA) {
    $newton = Join-Path $env:LOCALAPPDATA 'Newton\venv-3.13\Scripts\python.exe'
    if (Test-Path -LiteralPath $newton -PathType Leaf) { $clothPython = $newton }
}
if (-not (Get-Command $clothPython -CommandType Application -ErrorAction SilentlyContinue)) {
    throw 'Activate a Python environment with the dependencies in requirements.txt and try again.'
}
try {
    $clothResponse = Invoke-WebRequest -Uri 'http://127.0.0.1:8094/' -TimeoutSec 2 -UseBasicParsing
    if ($clothResponse.StatusCode -eq 200) { Write-Host 'A preview is already running: open http://localhost:8094. If it shows another scene, stop that process first.'; return }
} catch { }
Write-Host 'Open http://localhost:8094; press Ctrl+C to stop.'
& $clothPython -u (Join-Path $PSScriptRoot 'run_ekrar.py') --port 8094
exit $LASTEXITCODE

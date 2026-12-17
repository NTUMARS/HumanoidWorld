$ErrorActionPreference = 'Stop'
# Prefer an activated Python environment, then the per-user Newton installation.
$taskPython = 'python.exe'
if (-not $env:VIRTUAL_ENV -and -not $env:CONDA_PREFIX -and $env:LOCALAPPDATA) {
    $newton = Join-Path $env:LOCALAPPDATA 'Newton\venv-3.13\Scripts\python.exe'
    if (Test-Path -LiteralPath $newton -PathType Leaf) { $taskPython = $newton }
}
if (-not (Get-Command $taskPython -CommandType Application -ErrorAction SilentlyContinue)) {
    throw 'Activate a Python environment with the dependencies in requirements.txt and try again.'
}
Write-Host 'Open http://localhost:8093 in a browser; press Ctrl+C to stop.'
& $taskPython -u (Join-Path $PSScriptRoot 'run_deformable.py') --port 8093
exit $LASTEXITCODE

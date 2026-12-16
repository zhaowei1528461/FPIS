$ErrorActionPreference = 'Stop'
$serverScript = Join-Path $PSScriptRoot 'run_platform.py'
$localEnv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$condaDemo = 'D:\anaconda3\envs\tsingenv\python.exe'
$candidates = @($localEnv, $condaDemo, 'python')
foreach ($candidate in $candidates) {
    if (($candidate -ne 'python') -and -not (Test-Path -LiteralPath $candidate)) {
        continue
    }
    $hasBackend = 'import importlib.util as u; print(all(u.find_spec(n) for n in ("fastapi","uvicorn","websockets")))' | & $candidate -
    if ($hasBackend -eq 'True') {
        & $candidate -B $serverScript demo
        exit $LASTEXITCODE
    }
}
throw 'FastAPI, Uvicorn and websockets are required. See README.md for setup.'

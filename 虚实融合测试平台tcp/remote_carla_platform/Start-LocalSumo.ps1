param(
    [string]$Python = '',
    [ValidateSet('live', 'ros2', 'csv')][string]$Source,
    [int]$Port,
    [switch]$Gui
)
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path $PSScriptRoot 'local_sumo.py'
$dependencyPath = Join-Path $PSScriptRoot 'run/local-sumo-deps'
if (Test-Path -LiteralPath $dependencyPath) {
    $env:PYTHONPATH = if ($env:PYTHONPATH) { "$dependencyPath;$env:PYTHONPATH" } else { $dependencyPath }
}
$candidates = if ($Python) { @($Python) } else {
    @((Join-Path $PSScriptRoot '.venv/Scripts/python.exe'), 'D:/anaconda3/envs/tsingenv/python.exe', 'python')
}
foreach ($candidate in $candidates) {
    if (-not (Get-Command $candidate -ErrorAction SilentlyContinue)) { continue }
    $ready = 'import fastapi, uvicorn, pyproj, websockets; print("ready")' | & $candidate -B - 2>$null
    if ($ready -eq 'ready') {
        $arguments = @('-B', $scriptPath)
        if ($Gui) { $arguments += '--gui' }
        if ($Source) { $arguments += @('--source', $Source) }
        if ($Port) { $arguments += @('--port', "$Port") }
        & $candidate @arguments
        exit $LASTEXITCODE
    }
}
throw 'Install requirements-sumo.txt into the Python environment used by this launcher.'

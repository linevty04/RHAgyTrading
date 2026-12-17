# Starts the strictly read-only local Glance monitoring interface (http://127.0.0.1:8080)
# and the local read-only Python extension server (http://127.0.0.1:8765).
[CmdletBinding()]
param(
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$glanceDir = Join-Path $root 'glance'
$ciPython = Join-Path $root '.venv-ci\Scripts\python.exe'
$ctrlPython = Join-Path $root '.venv-control\Scripts\python.exe'
$legacyPython = 'C:\pinokio\api\stable-diffusion-webui-forge\app\venv\Scripts\python.exe'
if (Test-Path $ciPython) {
    $pythonExe = $ciPython
} elseif (Test-Path $ctrlPython) {
    $pythonExe = $ctrlPython
} elseif (Test-Path $legacyPython) {
    $pythonExe = $legacyPython
} else {
    $pythonExe = 'C:\ProgramData\anaconda3\python.exe'
}

# 1. Ensure Read-Only Telemetry Server (:8765) is running
$telemetryListening = netstat -ano | Select-String '127.0.0.1:8765\s+.*LISTENING'
if (-not $telemetryListening) {
    Start-Process -FilePath $pythonExe -ArgumentList @(
        (Join-Path $glanceDir 'campaign_telemetry_server.py')
    ) -WorkingDirectory $root -WindowStyle Hidden
    Start-Sleep -Milliseconds 800
}

# 2. Ensure Glance Server (:8080) is running
$glanceListening = netstat -ano | Select-String '127.0.0.1:8080\s+.*LISTENING'
if (-not $glanceListening) {
    Start-Process -FilePath (Join-Path $glanceDir 'glance.exe') -ArgumentList @(
        '-config', (Join-Path $glanceDir 'glance.yml')
    ) -WorkingDirectory $glanceDir -WindowStyle Hidden
    Start-Sleep -Milliseconds 800
}

Write-Host '=====================================================================' -ForegroundColor Cyan
Write-Host '  RH ••••XXXX GLANCE READ-ONLY CAMPAIGN MONITOR ACTIVE' -ForegroundColor Green
Write-Host '  Dashboard URL:       http://127.0.0.1:8080' -ForegroundColor Yellow
Write-Host '  Telemetry Extension: http://127.0.0.1:8765/health' -ForegroundColor Gray
Write-Host '=====================================================================' -ForegroundColor Cyan

if ($OpenBrowser) {
    Start-Process 'http://127.0.0.1:8080'
}

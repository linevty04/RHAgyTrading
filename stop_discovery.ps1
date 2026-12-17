# Stops only this project's independent discovery task and its owned workers.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$healthPath = Join-Path $root 'logs\discovery_scheduler_health.json'
$owned = @()
if (Test-Path $healthPath) {
    $health = Get-Content $healthPath -Raw | ConvertFrom-Json
    foreach ($entry in $health.workers.PSObject.Properties) {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($entry.Value)" -ErrorAction SilentlyContinue
        if ($null -eq $proc -or $proc.ParentProcessId -ne $health.scheduler_pid) { continue }
        $valid = $proc.CommandLine -like "*trading_control.discovery_cli $($entry.Name)*"
        if ($entry.Name -eq 'ollama') { $valid = $proc.CommandLine -like ('*'+(Join-Path $root 'tools\ollama\ollama.exe')+'*serve*') }
        if ($entry.Name -eq 'telemetry') { $valid = $proc.CommandLine -like ('*'+(Join-Path $root 'glance\campaign_telemetry_server.py')+'*') }
        if ($entry.Name -eq 'glance') { $valid = ($proc.CommandLine -like ('*'+(Join-Path $root 'glance\glance.exe')+'*')) -or ($proc.ExecutablePath -eq (Join-Path $root 'glance\glance.exe')) }
        if ($valid) { $owned += $proc }
    }
}
$task = Get-ScheduledTask -TaskName RHTradingDiscovery -ErrorAction SilentlyContinue
if ($null -ne $task) {
    Disable-ScheduledTask -TaskName RHTradingDiscovery | Out-Null
    Stop-ScheduledTask -TaskName RHTradingDiscovery
}
foreach ($proc in $owned) {
    $current = Get-CimInstance Win32_Process -Filter "ProcessId=$($proc.ProcessId)" -ErrorAction SilentlyContinue
    if ($null -ne $current -and $current.CreationDate -eq $proc.CreationDate) {
        & taskkill.exe /PID $proc.ProcessId /T /F | Out-Null
    }
}
Write-Output 'Independent discovery stopped. RHTradingControl and live settings were preserved.'

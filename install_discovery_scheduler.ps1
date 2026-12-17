$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + (Join-Path $root 'discovery_scheduler.ps1') + '"') -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId SYSTEM -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName RHTradingDiscovery -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'Independent news, broad equity and option discovery, OSINT, empirical GPU research and local LLM analysis.' -Force | Out-Null
Start-ScheduledTask -TaskName RHTradingDiscovery
Get-ScheduledTask -TaskName RHTradingDiscovery | Select-Object TaskName,State

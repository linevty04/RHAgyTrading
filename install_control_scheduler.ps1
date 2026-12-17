$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + (Join-Path $root 'auto_scheduler.ps1') + '"') -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
Register-ScheduledTask -TaskName 'RHTradingControl' -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'Persistent RH campaign supervisor: independent controller and observed-data research, configured shadow by default.' -Force | Out-Null
Start-ScheduledTask -TaskName 'RHTradingControl'
Get-ScheduledTask -TaskName 'RHTradingControl' | Select-Object TaskName, State

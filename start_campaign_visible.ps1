# Idempotent task startup followed by a visible, read-only status dashboard.
[CmdletBinding()]
param(
    [switch]$MonitorOnly,
    [ValidateRange(2, 300)][int]$RefreshSeconds = 5,
    [string]$Root = '',
    [switch]$NoMonitor,
    [switch]$LocalSandboxMode
)
$ErrorActionPreference = 'Stop'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$root = if ($Root) { [System.IO.Path]::GetFullPath($Root) } else { $PSScriptRoot }
Set-Location $root
$monitor = Join-Path $root 'monitor_campaign.ps1'
if (-not $NoMonitor -and -not (Test-Path $monitor)) { throw "Monitor missing: $monitor" }

if (-not $MonitorOnly) {
    $required = @(
        '.venv-control\Scripts\python.exe',
        'trading_control\config.json',
        'trading_control\discovery_config.json',
        'rh_credentials.json',
        'auto_scheduler.ps1',
        'discovery_scheduler.ps1'
    )
    if (-not $LocalSandboxMode) {
        $required += 'tools\ollama\ollama.exe'
    }
    foreach ($relative in $required) {
        if (-not (Test-Path (Join-Path $root $relative))) { throw "Required campaign file missing: $relative" }
    }
    $config = Get-Content (Join-Path $root 'trading_control\config.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($config.mode -ne 'live') {
        throw "Configured mode is '$($config.mode)'. This launcher preserves settings; use -MonitorOnly to inspect or review config.json before requesting live startup."
    }
    if (-not $LocalSandboxMode) {
        $ciPython = Join-Path $root '.venv-ci\Scripts\python.exe'
        $legacyGpuPython = 'C:\pinokio\api\stable-diffusion-webui-forge\app\venv\Scripts\python.exe'
        $gpuPython = if (Test-Path $ciPython) { $ciPython } else { $legacyGpuPython }
        if (-not (Test-Path $gpuPython)) { throw "Configured CUDA runtime missing: $gpuPython" }
    }

    $expected = [ordered]@{ RHTradingControl = 'auto_scheduler.ps1'; RHTradingDiscovery = 'discovery_scheduler.ps1' }
    $tasks = @{}
    if (-not $LocalSandboxMode) {
        # Validate both registrations before enabling or starting either task.
        foreach ($name in $expected.Keys) {
            $task = Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
            if ($null -eq $task) { throw "Scheduled task $name is missing. Follow the repair section in automated_startup_instructions.md." }
            $scriptPath = Join-Path $root $expected[$name]
            $validAction = @($task.Actions | Where-Object {
                $_.Execute -match '(?i)(^|[\\/])powershell(\.exe)?$' -and
                $_.Arguments.IndexOf($scriptPath, [StringComparison]::OrdinalIgnoreCase) -ge 0
            })
            if ($validAction.Count -ne 1 -or @($task.Actions).Count -ne 1) { throw "Unexpected action registered for $name; inspect it before startup." }
            if (@($task.Triggers | Where-Object { $_.CimClass.CimClassName -eq 'MSFT_TaskBootTrigger' }).Count -eq 0) {
                throw "Startup trigger missing on $name. Use the documented installer to repair it."
            }
            $tasks[$name] = $task
        }
        $needsChange = @($tasks.Values | Where-Object { -not $_.Settings.Enabled -or $_.State.ToString() -ne 'Running' }).Count -gt 0
        if ($needsChange) {
            $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
            $principal = New-Object Security.Principal.WindowsPrincipal($identity)
            if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
                throw 'Open an Administrator PowerShell window to enable/start the campaign tasks. The monitor alone does not require task changes.'
            }
        }
    }

    # Clear any stale graceful_stop.flag and write a fresh shared start generation BEFORE starting tasks.
    $logsDir = Join-Path $root 'logs'
    New-Item -ItemType Directory -Force $logsDir | Out-Null
    $stopFlagPath = Join-Path $logsDir 'graceful_stop.flag'
    $clearedFlag = $false
    if (Test-Path $stopFlagPath) {
        try {
            Remove-Item -LiteralPath $stopFlagPath -Force -ErrorAction Stop
        } catch {
            throw ("Cannot start campaign: failed to clear stale stop flag at {0}: {1}" -f $stopFlagPath, $_.Exception.Message)
        }
        if (Test-Path $stopFlagPath) {
            throw ("Cannot start campaign: stop flag still exists after removal attempt at {0}; supervisors would immediately exit." -f $stopFlagPath)
        }
        $clearedFlag = $true
        Write-Host "Cleared stale graceful-stop flag: $stopFlagPath"
    }

    $utcNow = (Get-Date).ToUniversalTime()
    $genId = 'start-' + $utcNow.ToString('yyyyMMddTHHmmssZ') + '-' + ([guid]::NewGuid().ToString('N').Substring(0, 8))
    $genIso = $utcNow.ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
    $genPath = Join-Path $logsDir 'system_generation.json'
    $genTmp = Join-Path $logsDir 'system_generation.json.tmp'
    $genPayload = @{
        generation_id = $genId
        action = 'start'
        started_at = $genIso
        updated_at = $genIso
        requested_by = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        launcher = 'start_campaign_visible.ps1'
        pid = $PID
        stop_flag_cleared = $true
        stale_stop_flag_was_present = $clearedFlag
        stop_flag_present = $false
    } | ConvertTo-Json -Depth 3
    try {
        [System.IO.File]::WriteAllText($genTmp, $genPayload, $utf8NoBom)
        Move-Item -Path $genTmp -Destination $genPath -Force -ErrorAction Stop
    } catch {
        throw ("Cannot start campaign: failed to record start generation at {0}: {1}" -f $genPath, $_.Exception.Message)
    }

    if (-not $LocalSandboxMode) {
        foreach ($name in $expected.Keys) {
            $task = $tasks[$name]
            if (-not $task.Settings.Enabled) { Enable-ScheduledTask -TaskName $name -TaskPath '\' | Out-Null }
            if ($task.State.ToString() -ne 'Running') {
                Start-ScheduledTask -TaskName $name -TaskPath '\'
                Write-Host "Start requested: $name (generation=$genId). Worker readiness will appear on the dashboard."
            } else {
                Write-Host "Already running: $name (generation=$genId). Reusing the existing supervisor."
            }
        }
    } else {
        Write-Host "Sandbox visible start prepared (generation=$genId, stop_flag_cleared=True)."
    }
}

if (-not $NoMonitor) {
    Write-Host 'Opening the status dashboard. Closing this window stops only the dashboard.'
    & $monitor -RefreshSeconds $RefreshSeconds
}

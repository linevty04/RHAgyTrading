# Persistent supervisor. Execution and research run in independent processes.
param([int]$IntervalMinutes = 15, [int]$CampaignDurationDays = 0)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv-control\Scripts\python.exe'
$logRoot = Join-Path $projectRoot 'logs'
$config = Get-Content (Join-Path $projectRoot 'trading_control\config.json') -Raw | ConvertFrom-Json
$env:OMP_NUM_THREADS = [string][Math]::Min(4, [int]$config.research_workers)
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS
$env:PYTHONDONTWRITEBYTECODE = '1'
$mutexSuffix = if ($env:RH_TRADING_MUTEX_SUFFIX) { '_' + $env:RH_TRADING_MUTEX_SUFFIX } else { '' }
$mutex = New-Object System.Threading.Mutex($false, ('Global\RHTradingControlScheduler' + $mutexSuffix))
try { $acquired = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $acquired = $true }
if (-not $acquired) { $mutex.Dispose(); exit 0 }
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$workers = @{}
$started = @{}
$rotateRequestedAt = @{}
$supervisorStartedAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')

$rotGraceSec = 45
if ($env:RH_ROTATE_GRACE_SECONDS -and ($env:RH_ROTATE_GRACE_SECONDS -match '^\d+$')) {
    $rotGraceSec = [Math]::Max(1, [int]$env:RH_ROTATE_GRACE_SECONDS)
}
$rotOrderDeferMaxSec = 120
if ($env:RH_ROTATE_ORDER_DEFER_SECONDS -and ($env:RH_ROTATE_ORDER_DEFER_SECONDS -match '^\d+$')) {
    $rotOrderDeferMaxSec = [Math]::Max($rotGraceSec, [int]$env:RH_ROTATE_ORDER_DEFER_SECONDS)
}
$drainSeconds = 35
if ($env:RH_DRAIN_SECONDS -and ($env:RH_DRAIN_SECONDS -match '^\d+$')) {
    $drainSeconds = [Math]::Max(1, [int]$env:RH_DRAIN_SECONDS)
}

function Read-ControlJsonSafe([string]$Path) {
    if (-not (Test-Path $Path)) { return $null }
    try {
        $raw = Get-Content -Path $Path -Raw -Encoding UTF8 -ErrorAction Stop
        if ($raw -and $raw.Trim().Length -gt 0) { return ($raw | ConvertFrom-Json) }
    } catch {}
    return $null
}

function Get-IsoAgeSec($Stamp) {
    if ($null -eq $Stamp -or '' -eq [string]$Stamp) { return $null }
    try {
        if ($Stamp -is [DateTimeOffset]) { $dto = $Stamp.ToUniversalTime() }
        elseif ($Stamp -is [DateTime]) {
            $u = if ($Stamp.Kind -eq [DateTimeKind]::Local) { $Stamp.ToUniversalTime() } else { [DateTime]::SpecifyKind($Stamp, [DateTimeKind]::Utc) }
            $dto = [DateTimeOffset]$u
        } else {
            $dto = [DateTimeOffset]::Parse([string]$Stamp, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::AssumeUniversal).ToUniversalTime()
        }
        return [Math]::Round(([DateTimeOffset]::UtcNow - $dto).TotalSeconds, 1)
    } catch { return $null }
}

function Get-SystemGenerationRecord([string]$LogsPath) {
    $g = Read-ControlJsonSafe (Join-Path $LogsPath 'system_generation.json')
    if ($null -ne $g -and $null -ne $g.PSObject.Properties['generation_id'] -and $g.generation_id) {
        return [string]$g.generation_id
    }
    return $null
}

function Get-ControlOrderBoundaryState([string]$LogsPath) {
    $inFlight = $false
    $phase = 'unknown'
    $phaseAge = $null
    $unresolved = 0
    $activePhases = @('broker_io', 'submitting_order', 'broker_submit', 'order_mutation', 'reconciling_orders', 'reviewing_order')

    $ifObj = Read-ControlJsonSafe (Join-Path $LogsPath 'control_in_flight.json')
    if ($null -ne $ifObj) {
        $tsRaw = $null
        foreach ($tk in @('updated_at', 'at', 'timestamp', 'started_at')) {
            $tp = $ifObj.PSObject.Properties[$tk]
            if ($null -ne $tp -and $tp.Value) { $tsRaw = $tp.Value; break }
        }
        $phaseAge = Get-IsoAgeSec $tsRaw
        if ($null -ne $ifObj.PSObject.Properties['phase'] -and $ifObj.phase) {
            $phase = [string]$ifObj.phase
        }
        $ifFlag = ($null -ne $ifObj.PSObject.Properties['in_flight_order'] -and [bool]$ifObj.in_flight_order)
        if ($ifFlag -and ($null -eq $phaseAge -or $phaseAge -lt 300)) {
            $inFlight = $true
        }
    }

    $chObj = Read-ControlJsonSafe (Join-Path $LogsPath 'control_health.json')
    if ($null -ne $chObj) {
        if ($null -ne $chObj.PSObject.Properties['unresolved_submissions'] -and $null -ne $chObj.unresolved_submissions) {
            try { $unresolved = [int]$chObj.unresolved_submissions } catch {}
        }
        if ($phase -eq 'unknown' -and $null -ne $chObj.PSObject.Properties['phase'] -and $chObj.phase) {
            $phase = [string]$chObj.phase
            $tsRaw = if ($null -ne $chObj.PSObject.Properties['observed_at']) { $chObj.observed_at } elseif ($null -ne $chObj.PSObject.Properties['at']) { $chObj.at } else { $null }
            if ($null -eq $phaseAge) { $phaseAge = Get-IsoAgeSec $tsRaw }
        }
        if ($null -ne $chObj.PSObject.Properties['in_flight_order'] -and [bool]$chObj.in_flight_order) {
            $inFlight = $true
        }
        if ($phase -in $activePhases -and ($null -eq $phaseAge -or $phaseAge -lt 120)) {
            $inFlight = $true
        }
    }

    return [pscustomobject]@{
        in_flight_order = $inFlight
        phase = $phase
        phase_age_sec = $phaseAge
        unresolved_submissions = $unresolved
    }
}

$stopGenId = $null
$currentGenId = $null
try {
    if (-not (Test-Path $pythonExe)) { throw "Dedicated runtime missing: $pythonExe" }
    Set-Location $projectRoot
    New-Item -ItemType Directory -Force $logRoot | Out-Null
    $PID | Set-Content (Join-Path $logRoot 'scheduler.lock')
    $currentGenId = Get-SystemGenerationRecord $logRoot
    Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Control scheduler started. PID=$PID generation_id=$currentGenId"
    $stopFlag = Join-Path $logRoot 'graceful_stop.flag'
    $gracefulStopRequested = $false
    while ($true) {
        if (Test-Path $stopFlag) {
            $gracefulStopRequested = $true
            $sfObj = Read-ControlJsonSafe $stopFlag
            if ($null -ne $sfObj -and $null -ne $sfObj.PSObject.Properties['generation_id']) { $stopGenId = [string]$sfObj.generation_id }
            Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Graceful stop flag detected (stop_generation_id=$stopGenId); stopping respawns and draining active workers."
            break
        }
        try {
            $schedLog = Join-Path $logRoot 'scheduler.log'
            $schedLogItem = Get-Item $schedLog -ErrorAction SilentlyContinue
            if ($null -ne $schedLogItem -and $schedLogItem.Length -gt 26214400) {
                Move-Item -Path $schedLog -Destination ($schedLog + '.1') -Force -ErrorAction SilentlyContinue
            }
            $currentGenId = Get-SystemGenerationRecord $logRoot
            foreach ($workerName in @('run','research')) {
                $worker = $workers[$workerName]
                $rotFlag = Join-Path $logRoot ("rotate_logs_control_" + $workerName + ".flag")
                if ($null -ne $worker -and -not $worker.HasExited) {
                    $oversizedLog = $null
                    $oversizedBytes = 0
                    foreach ($sfx in @('.out.log', '.err.log')) {
                        $lpath = Join-Path $logRoot ("control_" + $workerName + $sfx)
                        $litem = Get-Item $lpath -ErrorAction SilentlyContinue
                        if ($null -ne $litem -and $litem.Length -gt 52428800) {
                            $oversizedLog = $lpath
                            $oversizedBytes = [long]$litem.Length
                            break
                        }
                    }
                    if ($null -ne $oversizedLog) {
                        if (-not $rotateRequestedAt.ContainsKey($workerName)) {
                            $rotPayload = @{
                                requested_at = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
                                worker = ('control_' + $workerName)
                                pid = $worker.Id
                                reason = 'log_exceeded_50mb'
                                log_path = $oversizedLog
                                log_bytes = $oversizedBytes
                            } | ConvertTo-Json
                            [System.IO.File]::WriteAllText($rotFlag, $rotPayload, $utf8NoBom)
                            $rotateRequestedAt[$workerName] = Get-Date
                            Add-Content $schedLog "[$(Get-Date -Format o)] $workerName log exceeded 50 MB ($oversizedBytes bytes); requested cooperative rotation ($rotFlag) and waiting up to ${rotGraceSec}s for safe cycle boundary."
                        } else {
                            $rotElapsed = ((Get-Date) - $rotateRequestedAt[$workerName]).TotalSeconds
                            if ($rotElapsed -ge $rotGraceSec) {
                                $boundary = if ($workerName -eq 'run') { Get-ControlOrderBoundaryState $logRoot } else { [pscustomobject]@{ in_flight_order = $false; phase = 'research'; phase_age_sec = $null } }
                                if ($workerName -eq 'run' -and $boundary.in_flight_order -and $rotElapsed -lt $rotOrderDeferMaxSec) {
                                    Add-Content $schedLog "[$(Get-Date -Format o)] Deferring log-rotation recycle for control_run PID=$($worker.Id): in_flight_order=true phase=$($boundary.phase) elapsed=$([Math]::Round($rotElapsed,1))s/${rotOrderDeferMaxSec}s."
                                } else {
                                    Add-Content $schedLog "[$(Get-Date -Format o)] $workerName cooperative rotation grace elapsed ($([Math]::Round($rotElapsed,1))s; phase=$($boundary.phase); in_flight_order=$($boundary.in_flight_order)); recycling worker PID=$($worker.Id) for log rotation."
                                    & taskkill.exe /PID $worker.Id /T /F | Out-Null
                                    $worker.WaitForExit(5000) | Out-Null
                                }
                            }
                        }
                    }
                }
                if ($null -ne $worker -and -not $worker.HasExited) {
                    $budget = if ($workerName -eq 'run') { 180 } else { 7500 }
                    $healthName = if ($workerName -eq 'run') { 'control_health.json' } else { 'research_health.json' }
                    $heartbeat = Get-Item (Join-Path $logRoot $healthName) -ErrorAction SilentlyContinue
                    $sinceStart = ((Get-Date) - $started[$workerName]).TotalSeconds
                    $hbAge = if ($null -ne $heartbeat) { ((Get-Date) - $heartbeat.LastWriteTime).TotalSeconds } else { $sinceStart }
                    $stale = $null -eq $heartbeat -or $hbAge -gt $budget
                    if ($sinceStart -gt $budget -and $stale) {
                        $boundary = if ($workerName -eq 'run') { Get-ControlOrderBoundaryState $logRoot } else { [pscustomobject]@{ in_flight_order = $false; phase = 'research'; phase_age_sec = $null; unresolved_submissions = 0 } }
                        $boundedBrokerIo = (
                            $workerName -eq 'run' -and
                            ($boundary.in_flight_order -or $boundary.phase -in @('broker_io','submitting_order','broker_submit','order_mutation','reconciling_orders','reviewing_order')) -and
                            ($null -ne $boundary.phase_age_sec -and $boundary.phase_age_sec -lt 120) -and
                            $hbAge -lt ($budget + 120)
                        )
                        if ($boundedBrokerIo) {
                            Add-Content $schedLog "[$(Get-Date -Format o)] control_run heartbeat age=$([Math]::Round($hbAge,1))s > ${budget}s, but active bounded phase=$($boundary.phase) (in_flight_order=$($boundary.in_flight_order), phase_age=$($boundary.phase_age_sec)s); deferring watchdog kill."
                        } else {
                            Add-Content $schedLog "[$(Get-Date -Format o)] $workerName heartbeat stalled (reason=heartbeat_watchdog age=$([Math]::Round($hbAge,1))s budget=${budget}s phase=$($boundary.phase) in_flight_order=$($boundary.in_flight_order)); restarting worker PID=$($worker.Id)."
                            & taskkill.exe /PID $worker.Id /T /F | Out-Null
                            $worker.WaitForExit(5000) | Out-Null
                        }
                    }
                }
                if ($null -eq $worker -or $worker.HasExited) {
                    if ($null -ne $worker) {
                        $wasRot = $rotateRequestedAt.ContainsKey($workerName)
                        $exitReason = if ($wasRot) { 'cooperative_or_scheduled_log_rotation' } else { 'worker_exit' }
                        Add-Content $schedLog "[$(Get-Date -Format o)] $workerName exited with $($worker.ExitCode) (reason=$exitReason); restarting."
                    }
                    $rotateRequestedAt.Remove($workerName) | Out-Null
                    Remove-Item -Path $rotFlag -Force -ErrorAction SilentlyContinue
                    foreach ($sfx in @('.out.log', '.err.log')) {
                        $lpath = Join-Path $logRoot ("control_" + $workerName + $sfx)
                        $litem = Get-Item $lpath -ErrorAction SilentlyContinue
                        if ($null -ne $litem -and $litem.Length -gt 26214400) {
                            Move-Item -Path $lpath -Destination ($lpath + '.1') -Force -ErrorAction SilentlyContinue
                        }
                    }
                    $p = Start-Process -FilePath $pythonExe -ArgumentList @('-u','-m','trading_control.cli',$workerName) -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logRoot "control_$workerName.out.log") -RedirectStandardError (Join-Path $logRoot "control_$workerName.err.log")
                    $null = $p.Handle
                    $workers[$workerName] = $p
                    $started[$workerName] = Get-Date
                }
            }
            $healthPayload = @{
                timestamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
                status = 'running'
                generation_id = $currentGenId
                started_at = $supervisorStartedAt
                scheduler_pid = $PID
                controller_pid = $workers['run'].Id
                research_pid = $workers['research'].Id
            } | ConvertTo-Json
            $healthFile = Join-Path $logRoot 'scheduler_health.json'
            $tmpFile = Join-Path $logRoot 'scheduler_health.json.tmp'
            $written = $false
            for ($attempt = 1; $attempt -le 5; $attempt++) {
                try {
                    [System.IO.File]::WriteAllText($tmpFile, $healthPayload, $utf8NoBom)
                    Move-Item -Path $tmpFile -Destination $healthFile -Force -ErrorAction Stop
                    $written = $true
                    break
                } catch {
                    Start-Sleep -Milliseconds 100
                }
            }
            if (-not $written) {
                try {
                    [System.IO.File]::WriteAllText($healthFile, $healthPayload, $utf8NoBom)
                    Remove-Item -Path $tmpFile -Force -ErrorAction SilentlyContinue
                    $written = $true
                } catch {
                    Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Warning: Health JSON write deferred due to lock: $_"
                }
            }
        } catch {
            Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Supervisor loop error: $_"
        }
        for ($sl = 0; $sl -lt 10; $sl++) {
            if (Test-Path $stopFlag) {
                $gracefulStopRequested = $true
                $sfObj = Read-ControlJsonSafe $stopFlag
                if ($null -ne $sfObj -and $null -ne $sfObj.PSObject.Properties['generation_id']) { $stopGenId = [string]$sfObj.generation_id }
                break
            }
            Start-Sleep -Seconds 1
        }
        if ($gracefulStopRequested) {
            Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Graceful stop flag detected during sleep (stop_generation_id=$stopGenId); draining active workers."
            break
        }
    }
} finally {
    if ($gracefulStopRequested) {
        $drainDeadline = (Get-Date).AddSeconds($drainSeconds)
        while ((Get-Date) -lt $drainDeadline) {
            $anyAlive = $false
            foreach ($worker in $workers.Values) {
                if ($null -ne $worker -and -not $worker.HasExited) { $anyAlive = $true; break }
            }
            if (-not $anyAlive) { break }
            Start-Sleep -Milliseconds 500
        }
    }
    $forcedRoles = @()
    foreach ($wName in @($workers.Keys)) {
        $worker = $workers[$wName]
        if ($null -ne $worker -and -not $worker.HasExited) {
            $forcedRoles += $wName
            try {
                Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Drain deadline exceeded (${drainSeconds}s); force-terminating control:$wName PID=$($worker.Id)."
                & taskkill.exe /PID $worker.Id /T /F 2>$null | Out-Null
            } catch {}
        }
    }
    if ($gracefulStopRequested) {
        try {
            $stopStatus = if ($forcedRoles.Count -eq 0) { 'stopped_gracefully' } else { 'stopped_forced' }
            $stopHealth = @{
                timestamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
                status = $stopStatus
                forced_roles = @($forcedRoles)
                generation_id = $currentGenId
                stop_generation_id = $stopGenId
                scheduler_pid = $null
                controller_pid = $null
                research_pid = $null
            } | ConvertTo-Json -Depth 3
            [System.IO.File]::WriteAllText((Join-Path $logRoot 'scheduler_health.json'), $stopHealth, $utf8NoBom)
            if ($forcedRoles.Count -eq 0) {
                Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Control scheduler stopped gracefully. PID=$PID"
            } else {
                Add-Content (Join-Path $logRoot 'scheduler.log') "[$(Get-Date -Format o)] Control scheduler stopped_forced (forced_roles=$($forcedRoles -join ',')). PID=$PID"
            }
        } catch {}
    }
    Remove-Item (Join-Path $logRoot 'scheduler.lock') -ErrorAction SilentlyContinue
    try { $mutex.ReleaseMutex() } catch {}
    $mutex.Dispose()
}

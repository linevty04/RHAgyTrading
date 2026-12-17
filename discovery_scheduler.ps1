# Independent research supervisor. No broker execution process is launched here.
# Sole owner of ollama.exe, campaign_telemetry_server.py, and glance.exe.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$logs = Join-Path $root 'logs'
$python = Join-Path $root '.venv-control\Scripts\python.exe'
$ciPython = Join-Path $root '.venv-ci\Scripts\python.exe'
$legacyGpuPython = 'C:\pinokio\api\stable-diffusion-webui-forge\app\venv\Scripts\python.exe'
$gpuPython = if (Test-Path $ciPython) { $ciPython } elseif (Test-Path $legacyGpuPython) { $legacyGpuPython } else { $python }
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_MODELS = Join-Path $root 'models\ollama'
$env:OLLAMA_NUM_PARALLEL = '1'
$env:OLLAMA_MAX_LOADED_MODELS = '1'
$env:OLLAMA_KEEP_ALIVE = '30m'
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_DEBUG = '0'
$env:OLLAMA_LOG_LEVEL = 'ERROR'
$env:GIN_MODE = 'release'
$mutexSuffix = if ($env:RH_TRADING_MUTEX_SUFFIX) { '_' + $env:RH_TRADING_MUTEX_SUFFIX } else { '' }
$mutex = New-Object System.Threading.Mutex($false, ('Global\RHTradingDiscoveryScheduler' + $mutexSuffix))
try { $acquired = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $acquired = $true }
if (-not $acquired) { $mutex.Dispose(); exit 0 }
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$workers = @{}; $started = @{}; $rotateRequestedAt = @{}
$httpFailCounts = @{ ollama = 0; telemetry = 0; glance = 0 }
$serviceProbes = @{}
$supervisorStartedAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')

$rotGraceSec = 45
if ($env:RH_ROTATE_GRACE_SECONDS -and ($env:RH_ROTATE_GRACE_SECONDS -match '^\d+$')) {
    $rotGraceSec = [Math]::Max(1, [int]$env:RH_ROTATE_GRACE_SECONDS)
}
$drainSeconds = 35
if ($env:RH_DRAIN_SECONDS -and ($env:RH_DRAIN_SECONDS -match '^\d+$')) {
    $drainSeconds = [Math]::Max(1, [int]$env:RH_DRAIN_SECONDS)
}
$httpFailThreshold = 3
if ($env:RH_HTTP_PROBE_FAIL_THRESHOLD -and ($env:RH_HTTP_PROBE_FAIL_THRESHOLD -match '^\d+$')) {
    $httpFailThreshold = [Math]::Max(1, [int]$env:RH_HTTP_PROBE_FAIL_THRESHOLD)
}
$httpProbeGraceOverride = $null
if ($env:RH_HTTP_PROBE_GRACE_SECONDS -and ($env:RH_HTTP_PROBE_GRACE_SECONDS -match '^\d+$')) {
    $httpProbeGraceOverride = [int]$env:RH_HTTP_PROBE_GRACE_SECONDS
}

function Read-DiscJsonSafe([string]$Path) {
    if (-not (Test-Path $Path)) { return $null }
    try {
        $raw = Get-Content -Path $Path -Raw -Encoding UTF8 -ErrorAction Stop
        if ($raw -and $raw.Trim().Length -gt 0) { return ($raw | ConvertFrom-Json) }
    } catch {}
    return $null
}

function Get-DiscSystemGenerationId([string]$LogsPath) {
    $g = Read-DiscJsonSafe (Join-Path $LogsPath 'system_generation.json')
    if ($null -ne $g -and $null -ne $g.PSObject.Properties['generation_id'] -and $g.generation_id) {
        return [string]$g.generation_id
    }
    return $null
}

function Invoke-BoundedServiceProbe([string]$ServiceName) {
    $url = switch ($ServiceName) {
        'ollama'    { if ($env:RH_OLLAMA_PROBE_URL) { $env:RH_OLLAMA_PROBE_URL } else { 'http://127.0.0.1:11435/api/tags' } }
        'telemetry' { if ($env:RH_TELEMETRY_PROBE_URL) { $env:RH_TELEMETRY_PROBE_URL } else { 'http://127.0.0.1:8765/health' } }
        'glance'    { if ($env:RH_GLANCE_PROBE_URL) { $env:RH_GLANCE_PROBE_URL } else { 'http://127.0.0.1:8080/' } }
        default     { '' }
    }
    $checkedAt = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
    if (-not $url) {
        return @{ ok = $false; status_code = $null; detail = 'unknown_service'; checked_at = $checkedAt }
    }
    try {
        $req = [System.Net.HttpWebRequest]::Create($url)
        $req.Timeout = 3000
        $req.ReadWriteTimeout = 3000
        $req.Method = 'GET'
        $req.UserAgent = 'RHDiscoveryWatchdog/2.0'
        $resp = $req.GetResponse()
        try {
            $code = [int]$resp.StatusCode
            $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
            $buf = New-Object char[] 32768
            $readLen = $sr.Read($buf, 0, $buf.Length)
            $sr.Close()
            $body = if ($readLen -gt 0) { New-Object string($buf, 0, $readLen) } else { '' }
            if ($code -lt 200 -or $code -ge 400) {
                return @{ ok = $false; status_code = $code; detail = "http_$code"; checked_at = $checkedAt }
            }
            if ($ServiceName -eq 'ollama') {
                $obj = $body | ConvertFrom-Json
                $hasModels = ($null -ne $obj -and $null -ne $obj.PSObject.Properties['models'])
                return @{ ok = $hasModels; status_code = $code; detail = $(if ($hasModels) { 'ok' } else { 'missing_models_field' }); checked_at = $checkedAt }
            }
            if ($ServiceName -eq 'telemetry') {
                $obj = $body | ConvertFrom-Json
                $isOk = ($null -ne $obj -and $obj.status -eq 'ok' -and $null -ne $obj.PSObject.Properties['generation_id'] -and $obj.generation_id)
                $gid = if ($isOk) { [string]$obj.generation_id } else { $null }
                return @{ ok = $isOk; status_code = $code; generation_id = $gid; detail = $(if ($isOk) { 'ok' } else { 'invalid_telemetry_health' }); checked_at = $checkedAt }
            }
            if ($ServiceName -eq 'glance') {
                $lower = $body.ToLowerInvariant()
                $isGlance = (
                    $lower.Contains('agy quant') -or
                    $lower.Contains('autonomous campaign command center') -or
                    $lower.Contains('command-center') -or
                    $lower.Contains('page-column') -or
                    $lower.Contains('widget-content') -or
                    $lower.Contains('glance')
                )
                return @{ ok = $isGlance; status_code = $code; detail = $(if ($isGlance) { 'ok' } else { 'non_glance_http_identity' }); checked_at = $checkedAt }
            }
            return @{ ok = $true; status_code = $code; detail = 'ok'; checked_at = $checkedAt }
        } finally {
            $resp.Close()
        }
    } catch {
        return @{ ok = $false; status_code = $null; detail = ($_.Exception.Message -replace '[\r\n]+', ' '); checked_at = $checkedAt }
    }
}

$stopGenId = $null
$currentGenId = $null
try {
    New-Item -ItemType Directory -Force $logs | Out-Null
    Set-Location $root
    # Reap orphaned child workers left behind when Task Scheduler terminates a prior powershell.exe supervisor
    # Always verify process CommandLine/ExecutablePath before terminating to avoid Windows PID-reuse collisions.
    $ollamaExeNorm = (Join-Path $root 'tools\ollama\ollama.exe').ToLowerInvariant()
    $glanceExeNorm = (Join-Path $root 'glance\glance.exe').ToLowerInvariant()
    $telemScriptNorm = (Join-Path $root 'glance\campaign_telemetry_server.py').ToLowerInvariant()
    $priorHealth = Join-Path $logs 'discovery_scheduler_health.json'
    $priorPids = @{}
    if (Test-Path $priorHealth) {
        try {
            $priorObj = Get-Content $priorHealth -Raw | ConvertFrom-Json
            if ($null -ne $priorObj -and $priorObj.scheduler_pid -ne $PID -and $null -ne $priorObj.workers) {
                foreach ($pProp in $priorObj.workers.PSObject.Properties) {
                    $oldPid = [int]$pProp.Value
                    if ($oldPid -gt 0 -and $oldPid -ne $PID) { $priorPids[$oldPid] = $true }
                }
            }
        } catch {}
    }
    try {
        Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | ForEach-Object {
            $cPid = [int]$_.ProcessId
            if ($cPid -le 0 -or $cPid -eq $PID) { return }
            $ep = ("" + $_.ExecutablePath).ToLowerInvariant()
            $cl = ("" + $_.CommandLine).ToLowerInvariant()
            if (
                $ep -eq $ollamaExeNorm -or
                $ep -eq $glanceExeNorm -or
                $cl.Contains('trading_control.discovery_cli') -or
                $cl.Contains($telemScriptNorm)
            ) {
                try { & taskkill.exe /PID $cPid /T /F 2>$null | Out-Null } catch {}
            }
        }
        Start-Sleep -Seconds 1
    } catch {}
    $stopFlag = Join-Path $logs 'graceful_stop.flag'
    $gracefulStopRequested = $false
    $pythonWorkerRoles = @('news','discover','osint','options','quant','intelligence','ci_proto','telemetry')
    $currentGenId = Get-DiscSystemGenerationId $logs
    Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Discovery scheduler started. PID=$PID generation_id=$currentGenId"
    while ($true) {
        if (Test-Path $stopFlag) {
            $gracefulStopRequested = $true
            $sfObj = Read-DiscJsonSafe $stopFlag
            if ($null -ne $sfObj -and $null -ne $sfObj.PSObject.Properties['generation_id']) { $stopGenId = [string]$sfObj.generation_id }
            Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Graceful stop flag detected (stop_generation_id=$stopGenId); stopping respawns and draining workers."
            break
        }
        try {
            $discSchedLog = Join-Path $logs 'discovery_scheduler.log'
            $discSchedItem = Get-Item $discSchedLog -ErrorAction SilentlyContinue
            if ($null -ne $discSchedItem -and $discSchedItem.Length -gt 26214400) {
                Move-Item -Path $discSchedLog -Destination ($discSchedLog + '.1') -Force -ErrorAction SilentlyContinue
            }
            $currentGenId = Get-DiscSystemGenerationId $logs
            $cfg = Get-Content (Join-Path $root 'trading_control\discovery_config.json') -Raw | ConvertFrom-Json
            foreach ($name in @('ollama','telemetry','glance','news','discover','osint','options','quant','intelligence','ci_proto')) {
                $exe = $python
                $arguments = @('-u','-m','trading_control.discovery_cli',$name)
                if ($name -in @('quant','options')) { $exe = if (Test-Path $ciPython) { $ciPython } else { $gpuPython } }
                if ($name -eq 'ci_proto') { $exe = if (Test-Path $ciPython) { $ciPython } else { $gpuPython } }
                if ($name -eq 'ollama') {
                    $exe = Join-Path $root 'tools\ollama\ollama.exe'
                    $arguments = @('serve')
                }
                if ($name -eq 'telemetry') {
                    $exe = if (Test-Path $ciPython) { $ciPython } elseif (Test-Path $python) { $python } else { $gpuPython }
                    $arguments = @('-u', (Join-Path $root 'glance\campaign_telemetry_server.py'))
                }
                if ($name -eq 'glance') {
                    $exe = Join-Path $root 'glance\glance.exe'
                    $arguments = @('-config', (Join-Path $root 'glance\glance.yml'))
                }
                if (-not (Test-Path $exe)) {
                    if ($name -notin @('ollama','glance') -and (Test-Path $python)) {
                        Add-Content $discSchedLog "[$(Get-Date -Format o)] Warning: $name runtime missing ($exe); falling back to $python."
                        $exe = $python
                    } else {
                        Add-Content $discSchedLog "[$(Get-Date -Format o)] Warning: $name runtime missing ($exe); skipping launch until available."
                        continue
                    }
                }
                $worker = $workers[$name]
                $rotFlag = Join-Path $logs ("rotate_logs_" + $name + ".flag")
                if ($null -ne $worker -and -not $worker.HasExited) {
                    $oversizedLog = $null
                    $oversizedBytes = 0
                    foreach ($sfx in @('_worker.out.log', '_worker.err.log')) {
                        if ($name -eq 'ollama' -and $sfx -eq '_worker.err.log') { continue }
                        $lpath = Join-Path $logs ($name + $sfx)
                        $litem = Get-Item $lpath -ErrorAction SilentlyContinue
                        if ($null -ne $litem -and $litem.Length -gt 52428800) {
                            $oversizedLog = $lpath
                            $oversizedBytes = [long]$litem.Length
                            break
                        }
                    }
                    if ($null -ne $oversizedLog) {
                        if ($name -in $pythonWorkerRoles) {
                            if (-not $rotateRequestedAt.ContainsKey($name)) {
                                $rotPayload = @{
                                    requested_at = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
                                    worker = $name
                                    pid = $worker.Id
                                    reason = 'log_exceeded_50mb'
                                    log_path = $oversizedLog
                                    log_bytes = $oversizedBytes
                                } | ConvertTo-Json
                                [System.IO.File]::WriteAllText($rotFlag, $rotPayload, $utf8NoBom)
                                $rotateRequestedAt[$name] = Get-Date
                                Add-Content $discSchedLog "[$(Get-Date -Format o)] $name log exceeded 50 MB ($oversizedBytes bytes); requested cooperative rotation ($rotFlag) and waiting up to ${rotGraceSec}s."
                            } else {
                                $rotElapsed = ((Get-Date) - $rotateRequestedAt[$name]).TotalSeconds
                                if ($rotElapsed -ge $rotGraceSec) {
                                    try {
                                        Add-Content $discSchedLog "[$(Get-Date -Format o)] $name cooperative rotation grace elapsed ($([Math]::Round($rotElapsed,1))s); recycling worker PID=$($worker.Id) for rotation."
                                        & taskkill.exe /PID $worker.Id /T /F | Out-Null
                                        $worker.WaitForExit(3000) | Out-Null
                                    } catch {}
                                }
                            }
                        } else {
                            try {
                                Add-Content $discSchedLog "[$(Get-Date -Format o)] $name log exceeded 50 MB ($oversizedBytes bytes); recycling external service PID=$($worker.Id) for rotation."
                                & taskkill.exe /PID $worker.Id /T /F | Out-Null
                                $worker.WaitForExit(3000) | Out-Null
                            } catch {}
                        }
                    }
                }
                if ($null -ne $worker -and -not $worker.HasExited -and $name -in @('ollama','telemetry','glance')) {
                    $probeGrace = if ($null -ne $httpProbeGraceOverride) { $httpProbeGraceOverride } elseif ($name -eq 'ollama') { 60 } else { 30 }
                    $upSec = ((Get-Date) - $started[$name]).TotalSeconds
                    if ($upSec -ge $probeGrace) {
                        $probe = Invoke-BoundedServiceProbe $name
                        $serviceProbes[$name] = $probe
                        if ($probe.ok) {
                            $httpFailCounts[$name] = 0
                        } else {
                            $httpFailCounts[$name] = [int]$httpFailCounts[$name] + 1
                            Add-Content $discSchedLog "[$(Get-Date -Format o)] $name HTTP liveness probe failed ($($httpFailCounts[$name])/$httpFailThreshold): $($probe.detail)"
                            if ($httpFailCounts[$name] -ge $httpFailThreshold) {
                                Add-Content $discSchedLog "[$(Get-Date -Format o)] $name failed $httpFailThreshold consecutive HTTP liveness probes (reason=http_liveness_watchdog detail=$($probe.detail)); restarting owned process tree PID=$($worker.Id)."
                                & taskkill.exe /PID $worker.Id /T /F | Out-Null
                                $worker.WaitForExit(5000) | Out-Null
                                $httpFailCounts[$name] = 0
                            }
                        }
                    }
                }
                if ($null -ne $worker -and -not $worker.HasExited -and $name -notin @('ollama','telemetry','glance')) {
                    $interval = [int]$cfg.intervals.PSObject.Properties[$name].Value
                    $budget = [Math]::Max(600,3*$interval)
                    $heartbeat = Get-Item (Join-Path $logs ($name+'_health.json')) -ErrorAction SilentlyContinue
                    $hbAge = if ($null -ne $heartbeat) { ((Get-Date)-$heartbeat.LastWriteTime).TotalSeconds } else { ((Get-Date)-$started[$name]).TotalSeconds }
                    $stale = $null -eq $heartbeat -or $hbAge -gt $budget
                    if (((Get-Date)-$started[$name]).TotalSeconds -gt $budget -and $stale) {
                        $hJson = Read-DiscJsonSafe (Join-Path $logs ($name+'_health.json'))
                        $hStat = if ($null -ne $hJson -and $null -ne $hJson.PSObject.Properties['status']) { [string]$hJson.status } else { 'unknown' }
                        Add-Content $discSchedLog "[$(Get-Date -Format o)] $name stalled (reason=heartbeat_watchdog age=$([Math]::Round($hbAge,1))s budget=${budget}s last_status=$hStat); restarting owned process tree PID=$($worker.Id)."
                        & taskkill.exe /PID $worker.Id /T /F | Out-Null
                        $worker.WaitForExit(5000) | Out-Null
                    }
                }
                if ($null -eq $worker -or $worker.HasExited) {
                    if ($null -ne $worker) {
                        $wasRot = $rotateRequestedAt.ContainsKey($name)
                        $exitReason = if ($wasRot) { 'cooperative_or_scheduled_log_rotation' } else { 'worker_exit' }
                        Add-Content $discSchedLog "[$(Get-Date -Format o)] $name exit=$($worker.ExitCode) (reason=$exitReason); restarting."
                    }
                    $rotateRequestedAt.Remove($name) | Out-Null
                    Remove-Item -Path $rotFlag -Force -ErrorAction SilentlyContinue
                    if ($httpFailCounts.ContainsKey($name)) { $httpFailCounts[$name] = 0 }
                    foreach ($sfx in @('_worker.out.log', '_worker.err.log')) {
                        $lpath = Join-Path $logs ($name + $sfx)
                        $litem = Get-Item $lpath -ErrorAction SilentlyContinue
                        if ($null -ne $litem -and $litem.Length -gt 26214400) {
                            Move-Item -Path $lpath -Destination ($lpath + '.1') -Force -ErrorAction SilentlyContinue
                        }
                    }
                    $outLogTarget = Join-Path $logs ($name+'_worker.out.log')
                    $errLogTarget = if ($name -eq 'ollama') { 'NUL' } else { Join-Path $logs ($name+'_worker.err.log') }
                    $p = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $outLogTarget -RedirectStandardError $errLogTarget
                    $null = $p.Handle
                    $workers[$name] = $p
                    $started[$name] = Get-Date
                }
            }
            $pids = @{}
            foreach ($name in $workers.Keys) { $pids[$name] = $workers[$name].Id }
            $healthPayload = @{
                at = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
                status = 'running'
                generation_id = $currentGenId
                started_at = $supervisorStartedAt
                scheduler_pid = $PID
                workers = $pids
                service_probes = $serviceProbes
            } | ConvertTo-Json -Depth 4
            $healthFile = Join-Path $logs 'discovery_scheduler_health.json'
            $tmpFile = Join-Path $logs 'discovery_scheduler_health.json.tmp'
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
                    Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Warning: Health JSON write deferred due to lock: $_"
                }
            }
        } catch {
            Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Supervisor loop error: $_"
        }
        for ($sl = 0; $sl -lt 10; $sl++) {
            if (Test-Path $stopFlag) {
                $gracefulStopRequested = $true
                $sfObj = Read-DiscJsonSafe $stopFlag
                if ($null -ne $sfObj -and $null -ne $sfObj.PSObject.Properties['generation_id']) { $stopGenId = [string]$sfObj.generation_id }
                break
            }
            Start-Sleep -Seconds 1
        }
        if ($gracefulStopRequested) {
            Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Graceful stop flag detected during sleep (stop_generation_id=$stopGenId); draining workers."
            break
        }
    }
} finally {
    if ($gracefulStopRequested) {
        $drainDeadline = (Get-Date).AddSeconds($drainSeconds)
        while ((Get-Date) -lt $drainDeadline) {
            $anyPyAlive = $false
            foreach ($wName in @('news','discover','osint','options','quant','intelligence','ci_proto','telemetry')) {
                $wObj = $workers[$wName]
                if ($null -ne $wObj -and -not $wObj.HasExited) { $anyPyAlive = $true; break }
            }
            if (-not $anyPyAlive) { break }
            Start-Sleep -Milliseconds 500
        }
    }
    $forcedRoles = @()
    $terminatedExternal = @()
    foreach ($wName in @($workers.Keys)) {
        $worker = $workers[$wName]
        if ($null -ne $worker -and -not $worker.HasExited) {
            if ($wName -in @('ollama','glance')) {
                $terminatedExternal += $wName
                try { & taskkill.exe /PID $worker.Id /T /F 2>$null | Out-Null } catch {}
            } else {
                $forcedRoles += $wName
                try {
                    Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Drain deadline exceeded (${drainSeconds}s); force-terminating discovery:$wName PID=$($worker.Id)."
                    & taskkill.exe /PID $worker.Id /T /F 2>$null | Out-Null
                } catch {}
            }
        }
    }
    if ($gracefulStopRequested) {
        try {
            $stopStatus = if ($forcedRoles.Count -eq 0) { 'stopped_gracefully' } else { 'stopped_forced' }
            $stopHealth = @{
                at = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
                status = $stopStatus
                forced_roles = @($forcedRoles)
                terminated_external = @($terminatedExternal)
                generation_id = $currentGenId
                stop_generation_id = $stopGenId
                scheduler_pid = $null
                workers = @{}
            } | ConvertTo-Json -Depth 3
            [System.IO.File]::WriteAllText((Join-Path $logs 'discovery_scheduler_health.json'), $stopHealth, $utf8NoBom)
            if ($forcedRoles.Count -eq 0) {
                Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Discovery scheduler stopped gracefully. PID=$PID"
            } else {
                Add-Content (Join-Path $logs 'discovery_scheduler.log') "[$(Get-Date -Format o)] Discovery scheduler stopped_forced (forced_roles=$($forcedRoles -join ',')). PID=$PID"
            }
        } catch {}
    }
    try { $mutex.ReleaseMutex() } catch {}
    $mutex.Dispose()
}

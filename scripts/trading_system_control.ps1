<#
.SYNOPSIS
    Graceful Start, Stop, Restart, and Full-Stage Health Verification controller for the RH Trading System.
.DESCRIPTION
    Manages the full 2-supervisor / 12-stage trading stack (RHTradingControl + RHTradingDiscovery):
      - Control supervisor (auto_scheduler.ps1): control_run, control_research
      - Discovery supervisor (discovery_scheduler.ps1): ollama (:11435), telemetry (:8765), glance (:8080),
        news, discover, osint, options (GPU), quant (GPU), intelligence (LLM), ci_proto (Mamba-3 CUDA)
    Strictly preserves robinhood_mcp_server.py (IDE MCP server) and never touches quarantined Crypto accounts.
    100% compatible with both Windows PowerShell 5.1 and PowerShell 7+.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [ValidateSet('', 'Start', 'Stop', 'Restart', 'Status', 'CheckDb')]
    [string]$Action = '',

    [string]$Root = '',

    [int]$GracefulDrainSeconds = 40,

    [int]$StartupTimeoutSeconds = 180,

    [switch]$OpenGlance,

    [switch]$NoPause,

    [switch]$NoElevate,

    [switch]$LocalSandboxMode,

    [switch]$Json
)

$ErrorActionPreference = 'Stop'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
if (-not $Root) {
    $scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
    $Root = Split-Path -Parent $scriptDir
}
$Root = [System.IO.Path]::GetFullPath($Root)
$LogsDir = Join-Path $Root 'logs'
$DbDir = Join-Path $Root 'database'
$StopFlagPath = Join-Path $LogsDir 'graceful_stop.flag'
$GenerationPath = Join-Path $LogsDir 'system_generation.json'
$ControlTaskName = 'RHTradingControl'
$DiscoveryTaskName = 'RHTradingDiscovery'

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $pr = New-Object Security.Principal.WindowsPrincipal($id)
    return $pr.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Write-Banner([string]$Title, [string]$Color = 'Cyan') {
    Write-Host ''
    Write-Host '==========================================================================' -ForegroundColor $Color
    Write-Host ("  $Title") -ForegroundColor $Color
    Write-Host ("  Root: $Root | Time: " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')) -ForegroundColor Gray
    Write-Host '==========================================================================' -ForegroundColor $Color
}

function Read-JsonSafe([string]$Path) {
    if (-not (Test-Path $Path)) { return $null }
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        try {
            $raw = Get-Content -Path $Path -Raw -Encoding UTF8 -ErrorAction Stop
            if ($raw -and $raw.Trim().Length -gt 0) {
                return ($raw | ConvertFrom-Json)
            }
        } catch {}
        Start-Sleep -Milliseconds (40 * $attempt)
    }
    return $null
}

function Write-SystemGenerationRecord([string]$ActionKind, [string]$GenerationId, [bool]$StopFlagPresent) {
    New-Item -ItemType Directory -Force $LogsDir | Out-Null
    $nowIso = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
    $payload = @{
        generation_id = $GenerationId
        action = $ActionKind
        updated_at = $nowIso
        requested_by = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        launcher = 'trading_system_control.ps1'
        pid = $PID
        stop_flag_present = $StopFlagPresent
        stop_flag_cleared = (-not $StopFlagPresent)
    }
    if ($ActionKind -eq 'start') { $payload['started_at'] = $nowIso }
    if ($ActionKind -eq 'stop') { $payload['stopped_at'] = $nowIso }
    $tmpPath = $GenerationPath + '.tmp'
    [System.IO.File]::WriteAllText($tmpPath, ($payload | ConvertTo-Json -Depth 3), $utf8NoBom)
    Move-Item -Path $tmpPath -Destination $GenerationPath -Force -ErrorAction Stop
}

function Get-TimestampUtc($Record) {
    if ($null -eq $Record) { return $null }
    $raw = $null
    foreach ($k in @('at', 'observed_at', 'timestamp')) {
        $prop = $Record.PSObject.Properties[$k]
        if ($null -ne $prop -and $prop.Value) {
            $raw = $prop.Value
            break
        }
    }
    if ($null -eq $raw) { return $null }
    try {
        if ($raw -is [DateTimeOffset]) { return $raw.ToUniversalTime() }
        if ($raw -is [DateTime]) {
            if ($raw.Kind -eq [DateTimeKind]::Local) { return [DateTimeOffset]$raw.ToUniversalTime() }
            return [DateTimeOffset][DateTime]::SpecifyKind($raw, [DateTimeKind]::Utc)
        }
        return [DateTimeOffset]::Parse([string]$raw, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::AssumeUniversal).ToUniversalTime()
    } catch {
        return $null
    }
}

function Test-PidAlive($ProcessId) {
    if ($null -eq $ProcessId) { return $false }
    $pidInt = 0
    try { $pidInt = [int]$ProcessId } catch { return $false }
    if ($pidInt -le 0) { return $false }
    try {
        $null = Get-Process -Id $pidInt -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

function Get-ProcessStartUtc($ProcessId) {
    if ($null -eq $ProcessId) { return $null }
    try {
        $p = Get-Process -Id ([int]$ProcessId) -ErrorAction Stop
        return [DateTimeOffset]$p.StartTime.ToUniversalTime()
    } catch {
        return $null
    }
}

function Get-ListeningPidsOnPort([int]$Port) {
    $found = @()
    try {
        $lines = & netstat.exe -ano 2>$null
        $pattern = "127\.0\.0\.1:$Port\s+.*LISTENING\s+(\d+)"
        foreach ($ln in $lines) {
            if ($ln -match $pattern) {
                $pidVal = [int]$Matches[1]
                if ($pidVal -gt 0 -and $found -notcontains $pidVal) { $found += $pidVal }
            }
        }
    } catch {}
    return $found
}

function Test-ServiceHttpHealth([string]$ServiceName, [string]$Url, [int]$TimeoutSec = 3) {
    try {
        $req = [System.Net.HttpWebRequest]::Create($Url)
        $req.Timeout = $TimeoutSec * 1000
        $req.ReadWriteTimeout = $TimeoutSec * 1000
        $req.Method = 'GET'
        $req.UserAgent = 'RHSystemControl/2.0'
        $resp = $req.GetResponse()
        try {
            $code = [int]$resp.StatusCode
            $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
            $buf = New-Object char[] 32768
            $readLen = $sr.Read($buf, 0, $buf.Length)
            $sr.Close()
            $body = if ($readLen -gt 0) { New-Object string($buf, 0, $readLen) } else { '' }
            if ($code -lt 200 -or $code -ge 400) {
                return [pscustomobject]@{ Ok = $false; IdentityVerified = $false; Generation = $null; SystemGeneration = $null; Detail = "HTTP $code" }
            }
            if ($ServiceName -eq 'ollama') {
                $obj = $body | ConvertFrom-Json
                $ok = ($null -ne $obj -and $null -ne $obj.PSObject.Properties['models'])
                return [pscustomobject]@{ Ok = $ok; IdentityVerified = $ok; Generation = $null; SystemGeneration = $null; Detail = $(if ($ok) { 'HTTP 200 (ollama)' } else { 'Invalid ollama payload' }) }
            }
            if ($ServiceName -eq 'telemetry') {
                $obj = $body | ConvertFrom-Json
                $ok = ($null -ne $obj -and $obj.status -eq 'ok')
                $gid = if ($null -ne $obj -and $null -ne $obj.PSObject.Properties['generation_id'] -and $obj.generation_id) { [string]$obj.generation_id } else { $null }
                $sysGid = if ($null -ne $obj -and $null -ne $obj.PSObject.Properties['system_generation_id'] -and $obj.system_generation_id) { [string]$obj.system_generation_id } else { $null }
                return [pscustomobject]@{ Ok = $ok; IdentityVerified = $ok; Generation = $gid; SystemGeneration = $sysGid; Detail = $(if ($ok) { 'HTTP 200 (telemetry)' } else { 'Telemetry status not ok' }) }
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
                return [pscustomobject]@{ Ok = $isGlance; IdentityVerified = $isGlance; Generation = $null; SystemGeneration = $null; Detail = $(if ($isGlance) { 'HTTP 200 (glance)' } else { 'Non-Glance listener on port 8080' }) }
            }
            return [pscustomobject]@{ Ok = $true; IdentityVerified = $true; Generation = $null; SystemGeneration = $null; Detail = "HTTP $code" }
        } finally {
            $resp.Close()
        }
    } catch {
        return [pscustomobject]@{ Ok = $false; IdentityVerified = $false; Generation = $null; SystemGeneration = $null; Detail = 'Unreachable' }
    }
}

function Get-HttpJson([string]$Url, [int]$TimeoutSec = 4) {
    try {
        $req = [System.Net.HttpWebRequest]::Create($Url)
        $req.Timeout = $TimeoutSec * 1000
        $req.ReadWriteTimeout = $TimeoutSec * 1000
        $req.Method = 'GET'
        $resp = $req.GetResponse()
        try {
            $sr = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
            $txt = $sr.ReadToEnd()
            $sr.Close()
            return ($txt | ConvertFrom-Json)
        } finally {
            $resp.Close()
        }
    } catch {
        return $null
    }
}

function Get-IsEasternRegularHours {
    try {
        $tz = [System.TimeZoneInfo]::FindSystemTimeZoneById('Eastern Standard Time')
        $et = [System.TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $tz)
        if ($et.DayOfWeek -eq [DayOfWeek]::Saturday -or $et.DayOfWeek -eq [DayOfWeek]::Sunday) { return $false }
        $mins = $et.Hour * 60 + $et.Minute
        return ($mins -ge (9 * 60 + 30) -and $mins -lt (16 * 60))
    } catch {
        return $true
    }
}

function Get-RoleFreshnessThresholdSec([string]$Role, $Cfg, $DCfg) {
    if ($Role -in @('supervisor:control', 'supervisor:discovery')) { return 60 }
    if ($Role -eq 'control:run') {
        $poll = if ($null -ne $Cfg -and $null -ne $Cfg.PSObject.Properties['poll_seconds']) { [int]$Cfg.poll_seconds } else { 8 }
        return [Math]::Max(180, 3 * $poll)
    }
    if ($Role -eq 'control:research') { return 7500 }

    $isRth = Get-IsEasternRegularHours
    $ivMap = $null
    if ($null -ne $DCfg) {
        if (-not $isRth -and $null -ne $DCfg.PSObject.Properties['intervals_offhours'] -and $null -ne $DCfg.intervals_offhours) {
            $ivMap = $DCfg.intervals_offhours
        } elseif ($null -ne $DCfg.PSObject.Properties['intervals'] -and $null -ne $DCfg.intervals) {
            $ivMap = $DCfg.intervals
        }
    }
    $iv = 300
    if ($null -ne $ivMap -and $null -ne $ivMap.PSObject.Properties[$Role] -and $ivMap.PSObject.Properties[$Role].Value) {
        $iv = [int]$ivMap.PSObject.Properties[$Role].Value
    } elseif ($null -ne $DCfg -and $null -ne $DCfg.PSObject.Properties['intervals'] -and $null -ne $DCfg.intervals.PSObject.Properties[$Role]) {
        $iv = [int]$DCfg.intervals.PSObject.Properties[$Role].Value
    }
    return [Math]::Max(180, 3 * $iv)
}

function Get-HealthGenerationInfo($Obj) {
    $genId = $null
    $sysGen = $null
    if ($null -ne $Obj) {
        $gp = $Obj.PSObject.Properties['generation_id']
        if ($null -ne $gp -and $null -ne $gp.Value) {
            $s = ([string]$gp.Value).Trim()
            if ($s.Length -gt 0) { $genId = $s }
        }
        $sgp = $Obj.PSObject.Properties['system_generation_id']
        if ($null -ne $sgp -and $null -ne $sgp.Value) {
            $s2 = ([string]$sgp.Value).Trim()
            if ($s2.Length -gt 0) { $sysGen = $s2 }
        }
    }
    $internalMismatch = ([bool]$genId -and [bool]$sysGen -and ($genId -ne $sysGen))
    $reported = if ($genId) { $genId } else { $sysGen }
    return [pscustomobject]@{
        GenerationId = $genId
        SystemGenerationId = $sysGen
        Reported = $reported
        InternalMismatch = $internalMismatch
    }
}

function Test-GenerationMismatch($GenInfo, [string]$ExpectedPrimary = '', [string]$ExpectedSecondary = '') {
    if ($null -eq $GenInfo) { return $false }
    if ($GenInfo.InternalMismatch) { return $true }
    $exp1 = if ($ExpectedPrimary) { $ExpectedPrimary.Trim() } else { '' }
    $exp2 = if ($ExpectedSecondary) { $ExpectedSecondary.Trim() } else { '' }
    foreach ($rep in @($GenInfo.GenerationId, $GenInfo.SystemGenerationId)) {
        if (-not $rep) { continue }
        if ($exp1 -and $rep -ne $exp1) { return $true }
        if ($exp2 -and $rep -ne $exp2) { return $true }
    }
    return $false
}

function Format-GenerationMismatchDetail($GenInfo, [string]$ExpectedPrimary = '', [string]$ExpectedSecondary = '') {
    $exp1 = if ($ExpectedPrimary) { $ExpectedPrimary.Trim() } else { '' }
    $exp2 = if ($ExpectedSecondary) { $ExpectedSecondary.Trim() } else { '' }
    if ($null -ne $GenInfo -and $GenInfo.InternalMismatch) {
        return ("gen_mismatch(generation_id={0}!=system_generation_id={1})" -f $GenInfo.GenerationId, $GenInfo.SystemGenerationId)
    }
    $rep = if ($null -ne $GenInfo) { $GenInfo.Reported } else { '' }
    if ($exp1 -and $rep -and $rep -ne $exp1) {
        return ("gen_mismatch(got={0}!=exp={1})" -f $rep, $exp1)
    }
    if ($exp2 -and $rep -and $rep -ne $exp2) {
        return ("gen_mismatch(got={0}!=supervisor={1})" -f $rep, $exp2)
    }
    $targetExp = if ($exp1) { $exp1 } else { $exp2 }
    return ("gen_mismatch(got={0}!=exp={1})" -f $rep, $targetExp)
}

function Get-OptionalBoolProp($Obj, [string]$Name, [bool]$MissingDefault, [bool]$NullDefault = $false) {
    if ($null -eq $Obj) { return $MissingDefault }
    $prop = $Obj.PSObject.Properties[$Name]
    if ($null -eq $prop) { return $MissingDefault }
    if ($null -eq $prop.Value) { return $NullDefault }
    if ($prop.Value -is [bool]) { return [bool]$prop.Value }
    $s = ([string]$prop.Value).Trim().ToLowerInvariant()
    if ($s -in @('true', '1', 'yes')) { return $true }
    if ($s -in @('false', '0', 'no', '')) { return $false }
    return [bool]$prop.Value
}

function Resolve-WorkerStageState(
    [bool]$Alive,
    $ProcessId,
    [string]$HealthStatus,
    [Nullable[DateTimeOffset]]$HeartbeatTsUtc,
    [int]$ThresholdSec,
    [Nullable[DateTimeOffset]]$FreshSinceUtc,
    [string]$ReportedGenerationId = '',
    [string]$ExpectedGenerationId = '',
    [bool]$ForceGenerationMismatch = $false
) {
    $normStat = if ($HealthStatus) { $HealthStatus.Trim().ToLowerInvariant() } else { 'unknown' }
    # Strict readiness: 'partial' MUST NEVER resolve as ONLINE!
    $okStatuses = @('healthy', 'observed_data_collected', 'rth_watermark_current', 'ok', 'running')
    $badStatuses = @('degraded', 'failed', 'error', 'crashed', 'unhealthy', 'stopped_forced')
    $nowUtc = [DateTimeOffset]::UtcNow
    $ageSec = if ($null -ne $HeartbeatTsUtc) { [Math]::Round(($nowUtc - $HeartbeatTsUtc).TotalSeconds, 1) } else { $null }
    $repGen = if ($ReportedGenerationId) { $ReportedGenerationId.Trim() } else { '' }
    $expGen = if ($ExpectedGenerationId) { $ExpectedGenerationId.Trim() } else { '' }
    $genMismatch = $ForceGenerationMismatch -or ([bool]$repGen -and [bool]$expGen -and ($repGen -ne $expGen))

    if (-not $Alive) {
        return [pscustomobject]@{ Status = 'STOPPED'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $genMismatch }
    }

    $procStartUtc = Get-ProcessStartUtc $ProcessId
    $procAgeSec = if ($null -ne $procStartUtc) { ($nowUtc - $procStartUtc).TotalSeconds } else { 999999.0 }
    $warmGraceSec = [Math]::Min([Math]::Max(45, $ThresholdSec), 120)

    # During an explicit fresh-start wait window ($FreshSinceUtc provided)
    if ($null -ne $FreshSinceUtc) {
        if ($null -eq $HeartbeatTsUtc -or $HeartbeatTsUtc -lt $FreshSinceUtc) {
            # Process has not yet written a heartbeat for the new start generation
            if (($nowUtc - $FreshSinceUtc).TotalSeconds -le [Math]::Max($StartupTimeoutSeconds, $ThresholdSec)) {
                return [pscustomobject]@{ Status = 'WARMING'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $genMismatch }
            }
            return [pscustomobject]@{ Status = 'STALE'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $genMismatch }
        }
        if ($ageSec -lt -5 -or $ageSec -gt $ThresholdSec) {
            return [pscustomobject]@{ Status = 'STALE'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $genMismatch }
        }
        # Heartbeat IS post-start: enforce generation equality and NEVER mark partial/protection_only/failed/degraded/error/unknown as ONLINE!
        if ($genMismatch) {
            return [pscustomobject]@{ Status = 'STALE_GEN'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $true }
        }
        if ($normStat -eq 'partial') {
            return [pscustomobject]@{ Status = 'PARTIAL'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
        }
        if ($normStat -eq 'protection_only') {
            return [pscustomobject]@{ Status = 'PROTECTION_ONLY'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
        }
        if ($normStat -in $badStatuses -or $normStat -notin $okStatuses) {
            return [pscustomobject]@{ Status = 'DEGRADED'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
        }
        return [pscustomobject]@{ Status = 'ONLINE'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
    }

    # Ordinary Status call ($FreshSinceUtc is $null)
    if ($genMismatch) {
        return [pscustomobject]@{ Status = 'STALE_GEN'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $true }
    }
    $tsFresh = ($null -ne $HeartbeatTsUtc -and $ageSec -ge -5 -and $ageSec -le $ThresholdSec)
    if ($normStat -in $badStatuses) {
        return [pscustomobject]@{ Status = 'DEGRADED'; Fresh = $tsFresh; AgeSec = $ageSec; GenerationMismatch = $false }
    }
    if ($null -eq $HeartbeatTsUtc) {
        if ($procAgeSec -le $warmGraceSec) {
            return [pscustomobject]@{ Status = 'WARMING'; Fresh = $false; AgeSec = $null; GenerationMismatch = $false }
        }
        return [pscustomobject]@{ Status = 'STALE'; Fresh = $false; AgeSec = $null; GenerationMismatch = $false }
    }
    if ($ageSec -lt -5 -or $ageSec -gt $ThresholdSec) {
        return [pscustomobject]@{ Status = 'STALE'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $false }
    }
    if ($normStat -eq 'partial') {
        return [pscustomobject]@{ Status = 'PARTIAL'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
    }
    if ($normStat -eq 'protection_only') {
        return [pscustomobject]@{ Status = 'PROTECTION_ONLY'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
    }
    if ($normStat -notin $okStatuses) {
        if ($normStat -eq 'warming' -and $procAgeSec -le $warmGraceSec) {
            return [pscustomobject]@{ Status = 'WARMING'; Fresh = $false; AgeSec = $ageSec; GenerationMismatch = $false }
        }
        return [pscustomobject]@{ Status = 'DEGRADED'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
    }
    return [pscustomobject]@{ Status = 'ONLINE'; Fresh = $true; AgeSec = $ageSec; GenerationMismatch = $false }
}

function Get-ManagedTradingProcesses {
    $rootNorm = $Root.ToLowerInvariant()
    $ollamaNorm = (Join-Path $Root 'tools\ollama\ollama.exe').ToLowerInvariant()
    $glanceNorm = (Join-Path $Root 'glance\glance.exe').ToLowerInvariant()
    $telemNorm = (Join-Path $Root 'glance\campaign_telemetry_server.py').ToLowerInvariant()
    $autoSchedNorm = (Join-Path $Root 'auto_scheduler.ps1').ToLowerInvariant()
    $discSchedNorm = (Join-Path $Root 'discovery_scheduler.ps1').ToLowerInvariant()

    # Collect known PIDs from health files & scheduler.lock
    $knownPids = @{}
    $sh = Read-JsonSafe (Join-Path $LogsDir 'scheduler_health.json')
    if ($null -ne $sh) {
        foreach ($k in @('scheduler_pid', 'controller_pid', 'research_pid')) {
            $v = $sh.PSObject.Properties[$k]
            if ($null -ne $v -and $v.Value) { $knownPids[[int]$v.Value] = "control:$k" }
        }
    }
    $dh = Read-JsonSafe (Join-Path $LogsDir 'discovery_scheduler_health.json')
    if ($null -ne $dh) {
        if ($dh.scheduler_pid) { $knownPids[[int]$dh.scheduler_pid] = 'discovery:scheduler_pid' }
        if ($null -ne $dh.workers) {
            foreach ($wp in $dh.workers.PSObject.Properties) {
                if ($wp.Value) { $knownPids[[int]$wp.Value] = "discovery:$($wp.Name)" }
            }
        }
    }
    $lockFile = Join-Path $LogsDir 'scheduler.lock'
    if (Test-Path $lockFile) {
        $rawLockPid = (Get-Content $lockFile -Raw -ErrorAction SilentlyContinue)
        if ($rawLockPid -and $rawLockPid.Trim() -match '^\d+$') {
            $knownPids[[int]$rawLockPid.Trim()] = 'control:scheduler_lock'
        }
    }
    foreach ($portCheck in @(
        @{ Port = 8080; Tag = 'port:glance' },
        @{ Port = 8765; Tag = 'port:telemetry' },
        @{ Port = 11435; Tag = 'port:ollama' }
    )) {
        if (-not $LocalSandboxMode) {
            foreach ($lp in (Get-ListeningPidsOnPort $portCheck.Port)) {
                if (-not $knownPids.ContainsKey($lp)) { $knownPids[$lp] = $portCheck.Tag }
            }
        }
    }

    $matched = @{}
    $allCim = @()
    try { $allCim = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue } catch {}
    foreach ($p in $allCim) {
        $procId = [int]$p.ProcessId
        if ($procId -le 0 -or $procId -eq $PID) { continue }
        $cl = ('' + $p.CommandLine).ToLowerInvariant()
        $ep = ('' + $p.ExecutablePath).ToLowerInvariant()
        # NEVER touch robinhood_mcp_server.py or this control script
        if ($cl.Contains('robinhood_mcp_server.py')) { continue }
        if ($cl.Contains('trading_system_control.ps1')) { continue }

        $isMatch = $false
        $roleTag = 'unknown'
        if ($cl.Contains($autoSchedNorm)) { $isMatch = $true; $roleTag = 'supervisor:control' }
        elseif ($cl.Contains($discSchedNorm)) { $isMatch = $true; $roleTag = 'supervisor:discovery' }
        elseif ($ep -eq $ollamaNorm -or ($cl.Contains($ollamaNorm) -and $cl.Contains('serve'))) { $isMatch = $true; $roleTag = 'worker:ollama' }
        elseif ($ep -eq $glanceNorm -or $cl.Contains($glanceNorm)) { $isMatch = $true; $roleTag = 'worker:glance' }
        elseif ($cl.Contains($telemNorm)) { $isMatch = $true; $roleTag = 'worker:telemetry' }
        elseif ($cl.Contains('trading_control.cli') -and ($ep.Contains($rootNorm) -or $cl.Contains($rootNorm))) { $isMatch = $true; $roleTag = 'worker:control_cli' }
        elseif ($cl.Contains('trading_control.discovery_cli') -and ($ep.Contains($rootNorm) -or $cl.Contains($rootNorm))) { $isMatch = $true; $roleTag = 'worker:discovery_cli' }
        elseif ($knownPids.ContainsKey($procId)) {
            if ($p.Name -match '^(powershell|pwsh|python|pythonw|ollama|glance)') {
                $isMatch = $true
                $roleTag = $knownPids[$procId]
            }
        }
        if ($isMatch) {
            $matched[$procId] = [pscustomobject]@{
                ProcessId = $procId
                ParentProcessId = [int]$p.ParentProcessId
                Name = [string]$p.Name
                Role = $roleTag
                CommandLine = [string]$p.CommandLine
            }
        }
    }
    return @($matched.Values | Sort-Object Role, ProcessId)
}

function Invoke-SqliteGracefulCheckpointAndCheck {
    param(
        [switch]$RequireAllFive,
        [switch]$RequireAllSix
    )
    $pyExe = Join-Path $Root '.venv-control\Scripts\python.exe'
    if (-not (Test-Path $pyExe)) { $pyExe = Join-Path $Root '.venv-ci\Scripts\python.exe' }
    if (-not (Test-Path $pyExe)) {
        Write-Host '  [FAIL] Python runtime not found for SQLite WAL checkpoint & integrity check.' -ForegroundColor Red
        return $false
    }
    $requireAllFlag = if ($RequireAllSix -or $RequireAllFive -or (-not $LocalSandboxMode)) { '1' } else { '0' }
    $forceAllSixFlag = if ($RequireAllSix -or ($env:RH_CHECKDB_REQUIRE_ALL_SIX -eq '1')) { '1' } else { '0' }
    $timeoutMs = if ($env:RH_SQLITE_CKPT_TIMEOUT_MS -and ($env:RH_SQLITE_CKPT_TIMEOUT_MS -match '^\d+$')) { $env:RH_SQLITE_CKPT_TIMEOUT_MS } else { '15000' }
    $pyCode = @'
import sqlite3, sys
from contextlib import closing
from pathlib import Path

root = Path(sys.argv[1])
require_all = (sys.argv[2] == "1")
timeout_ms = max(200, int(sys.argv[3]))
force_all_six = (len(sys.argv) > 4 and sys.argv[4] == "1")
timeout_sec = max(0.5, timeout_ms / 1000.0)

campaign_dir_present = (root / "Options_Trading_Campaign").is_dir()
require_campaign_mirror = force_all_six or (require_all and campaign_dir_present)

all_dbs = (
    ("database/control.db", True),
    ("database/discovery.db", True),
    ("database/trading_memory.db", True),
    ("database/sediment_ledger.db", require_all),
    ("database/broker_requests.db", require_all),
    ("Options_Trading_Campaign/data_cache/sediment/sediment_ledger.db", require_campaign_mirror),
)

ok = True
for rel_path, is_required in all_dbs:
    p = root / Path(rel_path)
    if not p.exists():
        if is_required:
            print(f"  [SQLITE] {rel_path:<62} MISSING (required) -> FAIL")
            ok = False
        else:
            reason = "sandbox optional" if not require_all else "campaign dir absent; optional"
            print(f"  [SQLITE] {rel_path:<62} MISSING ({reason})")
        continue
    try:
        with closing(sqlite3.connect(str(p), timeout=timeout_sec)) as conn:
            conn.execute(f"PRAGMA busy_timeout={timeout_ms};")
            ckpt = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            qc_rows = conn.execute("PRAGMA quick_check;").fetchall()
            qc_ok = (len(qc_rows) == 1 and str(qc_rows[0][0]).lower() == "ok")
            qc_val = str(qc_rows[0][0]) if qc_rows else "err"
            fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
            fk_errors = len(fk_rows)
            fk_ok = (fk_errors == 0)
            fk_detail = ""
            if not fk_ok:
                first_tbl = str(fk_rows[0][0]) if fk_rows[0] else "unknown"
                fk_detail = f" (first_table={first_tbl})"
            if ckpt is None or len(ckpt) < 3:
                wal_ok = False
                wal_detail = f"invalid={ckpt}"
            else:
                busy, log_frames, ckpt_frames = int(ckpt[0]), int(ckpt[1]), int(ckpt[2])
                wal_ok = (busy == 0) and (ckpt_frames == log_frames)
                wal_detail = f"busy={busy},log={log_frames},checkpointed={ckpt_frames}"
            verdict = "OK" if (qc_ok and fk_ok and wal_ok) else "FAIL"
            print(
                f"  [SQLITE] {rel_path:<62} quick_check={qc_val} fk_errors={fk_errors}{fk_detail} wal_checkpoint=({wal_detail}) -> {verdict}"
            )
            if not (qc_ok and fk_ok and wal_ok):
                ok = False
    except Exception as exc:
        print(f"  [SQLITE] {rel_path:<62} ERROR: {exc}")
        ok = False

sys.exit(0 if ok else 1)
'@
    $out = $pyCode | & $pyExe - $Root $requireAllFlag $timeoutMs $forceAllSixFlag 2>&1
    $rc = $LASTEXITCODE
    foreach ($line in $out) {
        $sLine = [string]$line
        $clr = if ($sLine -match 'ERROR|FAIL|MISSING \(required\)') { 'Red' } elseif ($sLine -match 'MISSING') { 'Yellow' } else { 'DarkGreen' }
        Write-Host $sLine -ForegroundColor $clr
    }
    return ($rc -eq 0)
}

function Get-ScheduledTaskSafe([string]$Name) {
    if ($LocalSandboxMode) { return $null }
    try { return (Get-ScheduledTask -TaskName $Name -TaskPath '\' -ErrorAction Stop) }
    catch { return $null }
}

function Invoke-GracefulStop {
    Write-Banner 'GRACEFUL STOP - RH TRADING SYSTEM (ACCOUNT YOUR_RH_ACCOUNT_ID)' 'Yellow'
    New-Item -ItemType Directory -Force $LogsDir | Out-Null

    # 1. Write cooperative graceful-stop sentinel & shared stop generation FIRST so active cycles finish cleanly
    $utcNow = (Get-Date).ToUniversalTime()
    $stopGenId = 'stop-' + $utcNow.ToString('yyyyMMddTHHmmssZ') + '-' + ([guid]::NewGuid().ToString('N').Substring(0, 8))
    $flagPayload = @{
        generation_id = $stopGenId
        requested_at = $utcNow.ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00')
        action = $Action
        requested_by = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        pid = $PID
    } | ConvertTo-Json
    [System.IO.File]::WriteAllText($StopFlagPath, $flagPayload, $utf8NoBom)
    Write-SystemGenerationRecord -ActionKind 'stop' -GenerationId $stopGenId -StopFlagPresent $true
    Write-Host "[1/5] Wrote graceful-stop signal ($stopGenId): $StopFlagPath" -ForegroundColor Cyan

    # 2. Disable Scheduled Tasks immediately so Task Scheduler will NEVER auto-respawn while draining
    if (-not $LocalSandboxMode) {
        Write-Host '[2/5] Disabling scheduled tasks (preventing respawn during drain)...' -ForegroundColor Cyan
        foreach ($tName in @($ControlTaskName, $DiscoveryTaskName)) {
            $t = Get-ScheduledTaskSafe $tName
            if ($null -ne $t) {
                try {
                    if ($t.Settings.Enabled) { Disable-ScheduledTask -TaskName $tName -TaskPath '\' | Out-Null }
                    Write-Host ("  Disabled task: {0} (current state: {1})" -f $tName, $t.State) -ForegroundColor Gray
                } catch {
                    Write-Host ("  [WARN] Could not disable {0}: {1}" -f $tName, $_) -ForegroundColor Yellow
                }
            } else {
                Write-Host ("  [INFO] Scheduled task {0} not registered or unavailable." -f $tName) -ForegroundColor DarkGray
            }
        }
    } else {
        Write-Host '[2/5] LocalSandboxMode: skipping Windows Scheduled Tasks.' -ForegroundColor DarkGray
    }

    # 3. Wait gracefully for active cycles & Python workers + supervisors to drain cleanly
    Write-Host ("[3/5] Waiting up to {0}s for active cycles & workers to exit cleanly..." -f $GracefulDrainSeconds) -ForegroundColor Cyan
    $deadline = (Get-Date).AddSeconds($GracefulDrainSeconds)
    $lastCount = -1
    while ((Get-Date) -lt $deadline) {
        $alive = Get-ManagedTradingProcesses
        if ($alive.Count -eq 0) {
            Write-Host '  All managed supervisors and workers exited cleanly!' -ForegroundColor Green
            break
        }
        # Only non-flag-aware external binaries (ollama/glance) left -> exit drain loop early after supervisors exit
        $nonNativeLeft = @($alive | Where-Object { $_.Role -notmatch 'ollama|glance' })
        if ($nonNativeLeft.Count -eq 0) {
            Write-Host '  All supervisors and Python workers drained cleanly; stopping glance/ollama next...' -ForegroundColor Green
            break
        }
        if ($alive.Count -ne $lastCount) {
            $roles = ($alive | ForEach-Object { "$($_.Role)($($_.ProcessId))" }) -join ', '
            Write-Host ("  Draining ({0} remaining): {1}" -f $alive.Count, $roles) -ForegroundColor Gray
            $lastCount = $alive.Count
        }
        Start-Sleep -Seconds 1
    }

    # 4. Stop Scheduled Tasks & cleanly terminate any remaining owned process trees; track forced roles honestly!
    Write-Host '[4/5] Finalizing shutdown of tasks and remaining owned workers...' -ForegroundColor Cyan
    if (-not $LocalSandboxMode) {
        foreach ($tName in @($ControlTaskName, $DiscoveryTaskName)) {
            $t = Get-ScheduledTaskSafe $tName
            if ($null -ne $t -and $t.State.ToString() -eq 'Running') {
                try {
                    Stop-ScheduledTask -TaskName $tName -TaskPath '\' -ErrorAction SilentlyContinue
                    Write-Host "  Stopped scheduled task: $tName" -ForegroundColor Gray
                } catch {}
            }
        }
        Start-Sleep -Seconds 1
    }

    # Collect any supervisor-reported forced_roles BEFORE updating health files
    $forcedRoles = @()
    foreach ($hfCheck in @('scheduler_health.json', 'discovery_scheduler_health.json')) {
        $hfObj = Read-JsonSafe (Join-Path $LogsDir $hfCheck)
        if ($null -ne $hfObj) {
            if ($null -ne $hfObj.PSObject.Properties['forced_roles'] -and $hfObj.forced_roles) {
                foreach ($fr in @($hfObj.forced_roles)) {
                    if ($fr -and $forcedRoles -notcontains [string]$fr) { $forcedRoles += [string]$fr }
                }
            }
            if ($null -ne $hfObj.PSObject.Properties['status'] -and [string]$hfObj.status -eq 'stopped_forced' -and $forcedRoles.Count -eq 0) {
                $forcedRoles += $hfCheck
            }
        }
    }

    # Terminate supervisors FIRST so they cannot respawn anything, then remaining owned workers
    $remaining = Get-ManagedTradingProcesses
    $supervisorsLeft = @($remaining | Where-Object { $_.Role -like 'supervisor:*' })
    foreach ($sp in $supervisorsLeft) {
        Write-Host ("  Force-stopping supervisor {0} (PID {1})..." -f $sp.Role, $sp.ProcessId) -ForegroundColor Yellow
        if ($forcedRoles -notcontains $sp.Role) { $forcedRoles += $sp.Role }
        try { & taskkill.exe /PID $sp.ProcessId /T /F 2>$null | Out-Null } catch {}
    }
    if ($supervisorsLeft.Count -gt 0) { Start-Sleep -Seconds 1 }

    $remaining = Get-ManagedTradingProcesses
    foreach ($wp in $remaining) {
        Write-Host ("  Stopping worker {0} (PID {1}, {2})..." -f $wp.Role, $wp.ProcessId, $wp.Name) -ForegroundColor Gray
        if ($wp.Role -notmatch 'ollama|glance') {
            if ($forcedRoles -notcontains $wp.Role) { $forcedRoles += $wp.Role }
        }
        try { & taskkill.exe /PID $wp.ProcessId /T /F 2>$null | Out-Null } catch {}
    }
    if ($remaining.Count -gt 0) { Start-Sleep -Seconds 2 }

    # Final verification of zero live managed processes and closed local ports
    $stragglers = Get-ManagedTradingProcesses
    $portsOpen = @()
    if (-not $LocalSandboxMode) {
        foreach ($pt in @(8080, 8765, 11435)) {
            $lp = Get-ListeningPidsOnPort $pt
            if ($lp.Count -gt 0) { $portsOpen += ("{0}(PID:{1})" -f $pt, ($lp -join ',')) }
        }
    }

    # Write honest final stop status into supervisor health files
    $finalStopStatus = if ($forcedRoles.Count -eq 0) { 'stopped_gracefully' } else { 'stopped_forced' }
    foreach ($hfPair in @(
        @{ Path = (Join-Path $LogsDir 'scheduler_health.json'); Obj = @{ timestamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00'); status = $finalStopStatus; forced_roles = @($forcedRoles); stop_generation_id = $stopGenId; scheduler_pid = $null; controller_pid = $null; research_pid = $null } },
        @{ Path = (Join-Path $LogsDir 'discovery_scheduler_health.json'); Obj = @{ at = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00'); status = $finalStopStatus; forced_roles = @($forcedRoles); stop_generation_id = $stopGenId; scheduler_pid = $null; workers = @{} } }
    )) {
        try {
            [System.IO.File]::WriteAllText($hfPair.Path, ($hfPair.Obj | ConvertTo-Json -Depth 3), $utf8NoBom)
        } catch {}
    }
    Remove-Item (Join-Path $LogsDir 'scheduler.lock') -Force -ErrorAction SilentlyContinue

    # 5. Checkpoint SQLite WAL and verify DB integrity strictly
    Write-Host '[5/5] Checkpointing SQLite WAL & verifying database integrity...' -ForegroundColor Cyan
    $dbOk = Invoke-SqliteGracefulCheckpointAndCheck

    $stopOk = ($stragglers.Count -eq 0 -and $portsOpen.Count -eq 0 -and $dbOk -and $forcedRoles.Count -eq 0)
    Write-Host ''
    if ($stopOk) {
        Write-Host '  [OK] ALL 2 SUPERVISORS & 12 STAGES STOPPED GRACEFULLY | PORTS CLOSED | SQLITE CLEAN' -ForegroundColor Green
    } else {
        if ($forcedRoles.Count -gt 0) {
            Write-Host ("  [FAIL] Forced termination required (stopped_forced) for roles: " + ($forcedRoles -join ', ')) -ForegroundColor Red
        }
        if ($stragglers.Count -gt 0) {
            Write-Host ("  [FAIL] Straggler processes still alive: " + (($stragglers | ForEach-Object { "$($_.Role)($($_.ProcessId))" }) -join ', ')) -ForegroundColor Red
        }
        if ($portsOpen.Count -gt 0) {
            Write-Host ("  [FAIL] Ports still listening: " + ($portsOpen -join ', ')) -ForegroundColor Red
        }
        if (-not $dbOk) {
            Write-Host '  [FAIL] SQLite WAL checkpoint / integrity check failed or Python unavailable.' -ForegroundColor Red
        }
    }
    return $stopOk
}

function Get-SystemStatusReport([Nullable[DateTimeOffset]]$FreshSinceUtc = $null) {
    $sh = Read-JsonSafe (Join-Path $LogsDir 'scheduler_health.json')
    $dh = Read-JsonSafe (Join-Path $LogsDir 'discovery_scheduler_health.json')
    $genRec = Read-JsonSafe $GenerationPath
    $sysGenId = if ($null -ne $genRec -and $null -ne $genRec.PSObject.Properties['generation_id'] -and $genRec.generation_id) { ([string]$genRec.generation_id).Trim() } else { $null }
    if ($sysGenId -and $sysGenId.Length -eq 0) { $sysGenId = $null }
    $cfg = Read-JsonSafe (Join-Path $Root 'trading_control\config.json')
    $dcfg = Read-JsonSafe (Join-Path $Root 'trading_control\discovery_config.json')
    $stopFlagExists = Test-Path $StopFlagPath

    $ctrlSupGenInfo = Get-HealthGenerationInfo $sh
    $discSupGenInfo = Get-HealthGenerationInfo $dh
    $ctrlSupGen = $ctrlSupGenInfo.Reported
    $discSupGen = $discSupGenInfo.Reported
    $expectedCtrlGen = if ($sysGenId) { $sysGenId } else { $ctrlSupGen }
    $expectedDiscGen = if ($sysGenId) { $sysGenId } else { $discSupGen }

    $ctrlTask = Get-ScheduledTaskSafe $ControlTaskName
    $discTask = Get-ScheduledTaskSafe $DiscoveryTaskName

    $stages = @()

    # Supervisors
    foreach ($sup in @(
        @{ Stage = 'supervisor:control'; Obj = $sh; Task = $ctrlTask; GenInfo = $ctrlSupGenInfo },
        @{ Stage = 'supervisor:discovery'; Obj = $dh; Task = $discTask; GenInfo = $discSupGenInfo }
    )) {
        $sObj = $sup.Obj
        $sPid = if ($null -ne $sObj -and $null -ne $sObj.PSObject.Properties['scheduler_pid']) { $sObj.scheduler_pid } else { $null }
        $sTs = Get-TimestampUtc $sObj
        $sAlive = Test-PidAlive $sPid
        $sStatRaw = if ($null -ne $sObj -and $null -ne $sObj.PSObject.Properties['status'] -and $sObj.status) { [string]$sObj.status } elseif ($sAlive) { 'running' } else { 'stopped' }
        $sGenInfo = $sup.GenInfo
        $sReportedGen = $sGenInfo.Reported
        $sGenMismatch = Test-GenerationMismatch $sGenInfo $sysGenId ''
        $sGen = if ($sReportedGen) { $sReportedGen } else { $sysGenId }
        $sThresh = Get-RoleFreshnessThresholdSec $sup.Stage $cfg $dcfg
        $res = Resolve-WorkerStageState -Alive $sAlive -ProcessId $sPid -HealthStatus $sStatRaw -HeartbeatTsUtc $sTs -ThresholdSec $sThresh -FreshSinceUtc $FreshSinceUtc -ReportedGenerationId $sReportedGen -ExpectedGenerationId $sysGenId -ForceGenerationMismatch $sGenMismatch
        $sDetail = if ($null -ne $sup.Task) { "Task=$($sup.Task.State)/Enabled=$($sup.Task.Settings.Enabled)" } else { 'Task=local/n-a' }
        if ($res.GenerationMismatch) {
            $sDetail = "$sDetail $(Format-GenerationMismatchDetail $sGenInfo $sysGenId '')"
        }
        $stages += [pscustomobject]@{
            Stage = $sup.Stage
            PID = $sPid
            Alive = $sAlive
            Fresh = $res.Fresh
            Status = $res.Status
            HealthStatus = $sStatRaw
            Generation = $sGen
            ReportedGeneration = $sReportedGen
            ExpectedGeneration = $sysGenId
            GenerationMismatch = [bool]$res.GenerationMismatch
            AgeSec = $res.AgeSec
            ThresholdSec = $sThresh
            Detail = $sDetail
        }
    }

    # Infrastructure services
    $dWorkers = if ($null -ne $dh -and $null -ne $dh.workers) { $dh.workers } else { $null }
    foreach ($svc in @(
        @{ Name = 'ollama'; Port = 11435; Url = 'http://127.0.0.1:11435/api/tags' },
        @{ Name = 'telemetry'; Port = 8765; Url = 'http://127.0.0.1:8765/health' },
        @{ Name = 'glance'; Port = 8080; Url = 'http://127.0.0.1:8080/' }
    )) {
        $wPid = if ($null -ne $dWorkers -and $null -ne $dWorkers.PSObject.Properties[$svc.Name]) { $dWorkers.PSObject.Properties[$svc.Name].Value } else { $null }
        $alive = Test-PidAlive $wPid
        $svcReportedGen = $null
        $svcGenMismatch = $false
        if (-not $LocalSandboxMode) {
            $probe = Test-ServiceHttpHealth $svc.Name $svc.Url 3
            $httpOk = [bool]$probe.Ok
            $svcGen = if ($probe.Generation) { $probe.Generation } else { $expectedDiscGen }
            $svcDetail = if ($httpOk) { "$($probe.Detail) (:$($svc.Port))" } elseif ($alive) { "$($probe.Detail) (:$($svc.Port))" } else { "Offline (:$($svc.Port))" }
            $svcStatus = if (-not $alive) { 'STOPPED' } elseif ($httpOk) { 'ONLINE' } elseif ($null -ne $FreshSinceUtc) { 'WARMING' } else { 'DEGRADED' }
            if ($svc.Name -eq 'telemetry' -and $null -ne $probe.PSObject.Properties['SystemGeneration'] -and $probe.SystemGeneration) {
                $svcReportedGen = ([string]$probe.SystemGeneration).Trim()
                if (
                    ($expectedDiscGen -and $svcReportedGen -ne $expectedDiscGen) -or
                    ($discSupGen -and $svcReportedGen -ne $discSupGen)
                ) {
                    $svcGenMismatch = $true
                    if ($alive -and $httpOk) {
                        $svcStatus = 'STALE_GEN'
                        $httpOk = $false
                    }
                    $svcDetail = "$svcDetail gen_mismatch(got=$svcReportedGen!=exp=$expectedDiscGen)"
                }
            }
        } else {
            $httpOk = $alive
            $svcGen = $expectedDiscGen
            $svcDetail = if ($alive) { "Sandbox PID alive (:$($svc.Port))" } else { "Offline (:$($svc.Port))" }
            $svcStatus = if ($alive) { 'ONLINE' } else { 'STOPPED' }
        }
        $stages += [pscustomobject]@{
            Stage = "service:$($svc.Name)"
            PID = $wPid
            Alive = $alive
            Fresh = $httpOk
            Status = $svcStatus
            HealthStatus = if ($svcGenMismatch) { 'stale_generation' } elseif ($httpOk) { 'ok' } elseif ($alive) { 'unreachable' } else { 'stopped' }
            Generation = $svcGen
            ReportedGeneration = $svcReportedGen
            ExpectedGeneration = $expectedDiscGen
            GenerationMismatch = [bool]$svcGenMismatch
            AgeSec = 0.0
            ThresholdSec = 30
            Detail = $svcDetail
        }
    }

    # Readiness tracking for control:run
    $ctrlStageRef = $null
    $ctrlHealthObj = $null
    $ctrlHealthStatusNorm = 'unknown'
    $ctrlMode = if ($null -ne $cfg -and $null -ne $cfg.PSObject.Properties['mode'] -and $cfg.mode) { [string]$cfg.mode } else { 'unknown' }
    $exposureComplete = $false
    $ordersPaginationComplete = $false
    $positionsPaginationComplete = $false
    $optionValuationComplete = $false
    $configReloadFailed = $false
    $researchDegraded = $false
    $haltRaw = $null
    $hasHalt = $false
    $haltReasonList = @()
    $haltActive = $false
    $haltSummary = 'none'
    $reconcileIncompleteReason = $null
    $dataFailureReasons = @()
    $dataReadiness = $false
    $reportedProtectionReady = $true

    # Control workers (run, research)
    foreach ($cw in @(
        @{ Stage = 'control:run'; Health = 'control_health.json'; PidProp = 'controller_pid' },
        @{ Stage = 'control:research'; Health = 'research_health.json'; PidProp = 'research_pid' }
    )) {
        $wPid = if ($null -ne $sh -and $null -ne $sh.PSObject.Properties[$cw.PidProp]) { $sh.PSObject.Properties[$cw.PidProp].Value } else { $null }
        $alive = Test-PidAlive $wPid
        $hObj = Read-JsonSafe (Join-Path $LogsDir $cw.Health)
        $hTs = Get-TimestampUtc $hObj
        $hStat = if ($null -ne $hObj -and $null -ne $hObj.PSObject.Properties['status'] -and $hObj.status) { [string]$hObj.status } else { 'unknown' }
        $hGenInfo = Get-HealthGenerationInfo $hObj
        $hReportedGen = $hGenInfo.Reported
        $hGenMismatch = Test-GenerationMismatch $hGenInfo $expectedCtrlGen $ctrlSupGen
        $hGen = if ($hReportedGen) { $hReportedGen } else { $expectedCtrlGen }
        $threshSec = Get-RoleFreshnessThresholdSec $cw.Stage $cfg $dcfg
        $res = Resolve-WorkerStageState -Alive $alive -ProcessId $wPid -HealthStatus $hStat -HeartbeatTsUtc $hTs -ThresholdSec $threshSec -FreshSinceUtc $FreshSinceUtc -ReportedGenerationId $hReportedGen -ExpectedGenerationId $expectedCtrlGen -ForceGenerationMismatch $hGenMismatch

        $stageStatus = $res.Status
        $detail = "health=$hStat max_age=${threshSec}s"
        if ($cw.Stage -eq 'control:run') {
            $ctrlHealthObj = $hObj
            $ctrlHealthStatusNorm = if ($hStat) { $hStat.Trim().ToLowerInvariant() } else { 'unknown' }
            if ($null -eq $hObj) {
                $dataFailureReasons += 'control_health_missing'
                $detail = "health=missing max_age=${threshSec}s"
            } else {
                $eqVal = if ($null -ne $hObj.PSObject.Properties['equity']) { [string]$hObj.equity } else { '--' }
                $mVal = if ($null -ne $hObj.PSObject.Properties['mode'] -and $hObj.mode) { [string]$hObj.mode } else { $ctrlMode }
                $ctrlMode = $mVal

                $exposureComplete = Get-OptionalBoolProp $hObj 'exposure_complete' $true $false
                $ordersPaginationComplete = Get-OptionalBoolProp $hObj 'orders_pagination_complete' $true $false
                $positionsPaginationComplete = Get-OptionalBoolProp $hObj 'positions_pagination_complete' $true $false
                $optionValuationComplete = Get-OptionalBoolProp $hObj 'option_valuation_complete' $true $false
                $configReloadFailed = Get-OptionalBoolProp $hObj 'config_reload_failed' $false $false
                $researchDegraded = Get-OptionalBoolProp $hObj 'research_degraded' $false $false
                $reportedDataReady = Get-OptionalBoolProp $hObj 'data_ready' $true $false
                $reportedProtectionReady = Get-OptionalBoolProp $hObj 'protection_ready' $true $false
                if ($null -ne $hObj.PSObject.Properties['reconciliation_incomplete_reason'] -and $hObj.reconciliation_incomplete_reason) {
                    $reconcileIncompleteReason = ([string]$hObj.reconciliation_incomplete_reason).Trim()
                }

                $haltProp = $hObj.PSObject.Properties['halt']
                if ($null -ne $haltProp -and $null -ne $haltProp.Value) {
                    $hv = $haltProp.Value
                    if ($hv -is [bool]) {
                        if ($hv) { $hasHalt = $true; $haltRaw = $hv }
                    } elseif ($hv -is [string]) {
                        if ($hv.Trim().Length -gt 0) { $hasHalt = $true; $haltRaw = $hv.Trim() }
                    } elseif ($hv -is [System.Collections.IEnumerable]) {
                        $items = @($hv | Where-Object { $null -ne $_ -and ('' -ne ([string]$_).Trim()) })
                        if ($items.Count -gt 0) { $hasHalt = $true; $haltRaw = $hv }
                    } else {
                        $props = @($hv.PSObject.Properties)
                        if ($props.Count -gt 0) { $hasHalt = $true; $haltRaw = $hv }
                    }
                }
                $hrProp = $hObj.PSObject.Properties['halt_reasons']
                if ($null -ne $hrProp -and $null -ne $hrProp.Value) {
                    $hrv = $hrProp.Value
                    if ($hrv -is [string]) {
                        if ($hrv.Trim().Length -gt 0) { $haltReasonList += $hrv.Trim() }
                    } elseif ($hrv -is [System.Collections.IDictionary]) {
                        foreach ($k in $hrv.Keys) {
                            if ($null -ne $hrv[$k] -and $hrv[$k] -ne $false -and ('' -ne ([string]$hrv[$k]).Trim())) {
                                $haltReasonList += [string]$k
                            }
                        }
                    } elseif ($hrv -is [System.Collections.IEnumerable]) {
                        foreach ($item in $hrv) {
                            if ($null -ne $item -and ('' -ne ([string]$item).Trim())) {
                                $haltReasonList += ([string]$item).Trim()
                            }
                        }
                    } else {
                        foreach ($p in @($hrv.PSObject.Properties)) {
                            if ($null -ne $p.Value -and $p.Value -ne $false -and ('' -ne ([string]$p.Value).Trim())) {
                                $haltReasonList += [string]$p.Name
                            }
                        }
                    }
                }
                $haltActive = ($hasHalt -or $haltReasonList.Count -gt 0)
                if ($haltReasonList.Count -gt 0) {
                    $haltSummary = ($haltReasonList -join ',')
                } elseif ($haltRaw -is [string]) {
                    $haltSummary = $haltRaw
                } elseif ($null -ne $haltRaw -and $null -ne $haltRaw.PSObject.Properties['reason'] -and $haltRaw.reason) {
                    $haltSummary = [string]$haltRaw.reason
                } elseif ($hasHalt) {
                    $haltSummary = 'active'
                } else {
                    $haltSummary = 'none'
                }

                if (-not $exposureComplete) { $dataFailureReasons += 'exposure_incomplete' }
                if (-not $ordersPaginationComplete) { $dataFailureReasons += 'orders_pagination_incomplete' }
                if (-not $positionsPaginationComplete) { $dataFailureReasons += 'positions_pagination_incomplete' }
                if (-not $optionValuationComplete) { $dataFailureReasons += 'option_valuation_incomplete' }
                if ($configReloadFailed) { $dataFailureReasons += 'config_reload_failed' }
                if ((-not $reportedDataReady) -and ($dataFailureReasons.Count -eq 0)) { $dataFailureReasons += 'data_ready_false' }

                $haltVal = if ($haltActive) { "HALTED($haltSummary)" } else { 'none' }
                $detail = "health=$hStat mode=$mVal nav=`$$eqVal halt=$haltVal"
            }

            $ctrlAliveAndFresh = ($alive -and $res.Fresh -and (-not $res.GenerationMismatch))
            $dataReadiness = ($ctrlAliveAndFresh -and ($null -ne $hObj) -and ($dataFailureReasons.Count -eq 0))

            if ($stageStatus -in @('ONLINE', 'PARTIAL', 'PROTECTION_ONLY')) {
                if ($dataFailureReasons.Count -gt 0) {
                    $stageStatus = 'DEGRADED'
                } elseif ($haltActive -and $stageStatus -eq 'ONLINE') {
                    $stageStatus = 'PROTECTION_ONLY'
                } elseif ($researchDegraded -and $stageStatus -eq 'ONLINE') {
                    $stageStatus = 'DEGRADED'
                }
            }

            if ($dataFailureReasons.Count -gt 0) {
                $detail = "$detail data_incomplete=$($dataFailureReasons -join ',')"
            }
            if ($reconcileIncompleteReason) {
                $detail = "$detail reconcile_reason=$reconcileIncompleteReason"
            }
            if ($researchDegraded) {
                $detail = "$detail research_degraded=true"
            }
            if ($stageStatus -eq 'PROTECTION_ONLY') {
                $detail = "$detail readiness=protection_only"
            }
        }
        if ($res.GenerationMismatch) {
            $detail = "$detail $(Format-GenerationMismatchDetail $hGenInfo $expectedCtrlGen $ctrlSupGen)"
        }
        $stageObj = [pscustomobject]@{
            Stage = $cw.Stage
            PID = $wPid
            Alive = $alive
            Fresh = $res.Fresh
            Status = $stageStatus
            HealthStatus = $hStat
            Generation = $hGen
            ReportedGeneration = $hReportedGen
            ExpectedGeneration = $expectedCtrlGen
            GenerationMismatch = [bool]$res.GenerationMismatch
            AgeSec = $res.AgeSec
            ThresholdSec = $threshSec
            Detail = $detail
        }
        if ($cw.Stage -eq 'control:run') {
            $ctrlStageRef = $stageObj
        }
        $stages += $stageObj
    }

    # Discovery & GPU workers
    foreach ($dw in @('news', 'discover', 'osint', 'options', 'quant', 'intelligence', 'ci_proto')) {
        $wPid = if ($null -ne $dWorkers -and $null -ne $dWorkers.PSObject.Properties[$dw]) { $dWorkers.PSObject.Properties[$dw].Value } else { $null }
        $hObj = Read-JsonSafe (Join-Path $LogsDir ($dw + '_health.json'))
        if (-not $wPid -and $null -ne $hObj -and $null -ne $hObj.PSObject.Properties['pid']) { $wPid = $hObj.pid }
        $alive = Test-PidAlive $wPid
        $hTs = Get-TimestampUtc $hObj
        $hStat = if ($null -ne $hObj -and $null -ne $hObj.PSObject.Properties['status'] -and $hObj.status) { [string]$hObj.status } else { 'unknown' }
        $hGenInfo = Get-HealthGenerationInfo $hObj
        $hReportedGen = $hGenInfo.Reported
        $hGenMismatch = Test-GenerationMismatch $hGenInfo $expectedDiscGen $discSupGen
        $hGen = if ($hReportedGen) { $hReportedGen } else { $expectedDiscGen }
        $threshSec = Get-RoleFreshnessThresholdSec $dw $cfg $dcfg
        $res = Resolve-WorkerStageState -Alive $alive -ProcessId $wPid -HealthStatus $hStat -HeartbeatTsUtc $hTs -ThresholdSec $threshSec -FreshSinceUtc $FreshSinceUtc -ReportedGenerationId $hReportedGen -ExpectedGenerationId $expectedDiscGen -ForceGenerationMismatch $hGenMismatch

        $detail = "health=$hStat max_age=${threshSec}s"
        if ($dw -eq 'ci_proto' -and $null -ne $hObj) {
            $dev = if ($null -ne $hObj.PSObject.Properties['device']) { $hObj.device } else { '--' }
            $syms = if ($null -ne $hObj.PSObject.Properties['symbols_scored']) { $hObj.symbols_scored } else { '--' }
            $tpl = if ($null -ne $hObj.PSObject.Properties['active_template']) { $hObj.active_template } else { '--' }
            $detail = "health=$hStat $dev syms=$syms tpl=$tpl"
        } elseif ($dw -eq 'options' -and $null -ne $hObj) {
            $ce = if ($null -ne $hObj.PSObject.Properties['contracts_evaluated']) { $hObj.contracts_evaluated } else { '--' }
            $lq = if ($null -ne $hObj.PSObject.Properties['liquidity_qualified']) { $hObj.liquidity_qualified } else { '--' }
            $detail = "health=$hStat eval=$ce qual=$lq"
        } elseif ($dw -eq 'quant' -and $null -ne $hObj) {
            $dev = if ($null -ne $hObj.PSObject.Properties['device']) { $hObj.device } else { '--' }
            $as = if ($null -ne $hObj.PSObject.Properties['analyzed_symbols']) { $hObj.analyzed_symbols } else { '--' }
            $detail = "health=$hStat $dev syms=$as"
        } elseif ($dw -eq 'intelligence' -and $null -ne $hObj) {
            $mod = if ($null -ne $hObj.PSObject.Properties['model']) { $hObj.model } else { '--' }
            $detail = "health=$hStat model=$mod"
        }
        if ($res.GenerationMismatch) {
            $detail = "$detail $(Format-GenerationMismatchDetail $hGenInfo $expectedDiscGen $discSupGen)"
        }
        $stages += [pscustomobject]@{
            Stage = "worker:$dw"
            PID = $wPid
            Alive = $alive
            Fresh = $res.Fresh
            Status = $res.Status
            HealthStatus = $hStat
            Generation = $hGen
            ReportedGeneration = $hReportedGen
            ExpectedGeneration = $expectedDiscGen
            GenerationMismatch = [bool]$res.GenerationMismatch
            AgeSec = $res.AgeSec
            ThresholdSec = $threshSec
            Detail = $detail
        }
    }

    # Separate Process Liveness, Data/Reconciliation Readiness, Protection Readiness, and Entry Readiness
    $nonLiveStages = @($stages | Where-Object { (-not $_.Alive) -or (-not $_.Fresh) -or $_.GenerationMismatch })
    $processLiveness = ($stages.Count -gt 0 -and $nonLiveStages.Count -eq 0)

    $ctrlFatalStatuses = @('error', 'failed', 'crashed', 'unhealthy', 'stopped', 'stopped_forced', 'unknown')
    $protectionReadiness = (
        $null -ne $ctrlStageRef -and
        [bool]$ctrlStageRef.Alive -and
        [bool]$ctrlStageRef.Fresh -and
        (-not [bool]$ctrlStageRef.GenerationMismatch) -and
        [bool]$reportedProtectionReady -and
        ($ctrlHealthStatusNorm -notin $ctrlFatalStatuses)
    )

    $ctrlModeNorm = if ($ctrlMode) { $ctrlMode.Trim().ToLowerInvariant() } else { 'unknown' }
    $allStagesOnline = (@($stages | Where-Object { $_.Status -ne 'ONLINE' }).Count -eq 0)
    $entryReadiness = (
        $processLiveness -and
        $dataReadiness -and
        $allStagesOnline -and
        ($ctrlModeNorm -eq 'live') -and
        (-not $haltActive) -and
        (-not $researchDegraded) -and
        (-not $configReloadFailed)
    )

    $readinessBlockers = @()
    foreach ($st in $nonLiveStages) {
        $readinessBlockers += ("liveness:{0}={1}" -f $st.Stage, $st.Status)
    }
    foreach ($dr in $dataFailureReasons) {
        $readinessBlockers += ("data:{0}" -f $dr)
    }
    if ($ctrlModeNorm -ne 'live') {
        $readinessBlockers += ("mode:{0}" -f $ctrlModeNorm)
    }
    if ($haltActive) {
        $readinessBlockers += ("halt:{0}" -f $haltSummary)
    }
    if ($researchDegraded) {
        $readinessBlockers += 'research_degraded'
    }
    foreach ($st in @($stages | Where-Object { $_.Status -in @('PARTIAL', 'DEGRADED', 'PROTECTION_ONLY') -and $_.Alive -and $_.Fresh -and (-not $_.GenerationMismatch) })) {
        $tag = ("stage:{0}={1}" -f $st.Stage, $st.Status)
        if ($readinessBlockers -notcontains $tag) {
            $readinessBlockers += $tag
        }
    }

    $alphaSummary = if (-not $LocalSandboxMode) { Get-HttpJson 'http://127.0.0.1:8765/api/options-alpha-summary' 4 } else { $null }

    # Check *.err.log files for any non-empty error output (ignoring glance's benign startup banner)
    $errLogs = @()
    foreach ($ef in (Get-ChildItem -Path $LogsDir -Filter '*.err.log' -ErrorAction SilentlyContinue)) {
        if ($ef.Length -gt 0) {
            $lines = @(Get-Content $ef.FullName -ErrorAction SilentlyContinue | Where-Object { $_ -and $_ -notmatch 'Starting server on 127\.0\.0\.1:8080' })
            if ($lines.Count -gt 0) {
                $errLogs += [pscustomobject]@{ File = $ef.Name; Lines = $lines.Count; Last = $lines[-1] }
            }
        }
    }

    return [pscustomobject]@{
        GenerationId = $sysGenId
        StopFlagExists = $stopFlagExists
        ProcessLiveness = [bool]$processLiveness
        DataReadiness = [bool]$dataReadiness
        ProtectionReadiness = [bool]$protectionReadiness
        EntryReadiness = [bool]$entryReadiness
        ReadinessDetail = [pscustomobject]@{
            Mode = $ctrlMode
            ExposureComplete = [bool]$exposureComplete
            OrdersPaginationComplete = [bool]$ordersPaginationComplete
            PositionsPaginationComplete = [bool]$positionsPaginationComplete
            OptionValuationComplete = [bool]$optionValuationComplete
            ConfigReloadFailed = [bool]$configReloadFailed
            ResearchDegraded = [bool]$researchDegraded
            Halted = [bool]$haltActive
            Halt = $haltRaw
            HaltReasons = @($haltReasonList)
            ReconciliationIncompleteReason = $reconcileIncompleteReason
            DataFailureReasons = @($dataFailureReasons)
            Reasons = @($readinessBlockers)
        }
        Stages = $stages
        AlphaSummary = $alphaSummary
        ErrorLogs = $errLogs
        ConfigMode = if ($null -ne $cfg) { [string]$cfg.mode } else { 'unknown' }
    }
}

function Show-StatusReport($Report) {
    Write-Host ''
    if ($Report.GenerationId) {
        Write-Host ("  Generation        | {0} | StopFlag={1}" -f $Report.GenerationId, $Report.StopFlagExists) -ForegroundColor Gray
    }
    $plText = if ($Report.ProcessLiveness) { 'TRUE' } else { 'FALSE' }
    $drText = if ($Report.DataReadiness) { 'TRUE' } else { 'FALSE' }
    $prText = if ($Report.ProtectionReadiness) { 'TRUE' } else { 'FALSE' }
    $erText = if ($Report.EntryReadiness) { 'TRUE' } else { 'FALSE' }
    $readinessColor = if ($Report.EntryReadiness) { 'Green' } elseif ($Report.ProtectionReadiness) { 'Yellow' } else { 'Red' }
    Write-Host ("  Readiness         | ProcessLiveness={0} | DataReadiness={1} | ProtectionReadiness={2} | EntryReadiness={3}" -f $plText, $drText, $prText, $erText) -ForegroundColor $readinessColor
    if ($null -ne $Report.PSObject.Properties['ReadinessDetail'] -and $null -ne $Report.ReadinessDetail -and @($Report.ReadinessDetail.Reasons).Count -gt 0) {
        Write-Host ("  Readiness Blockers| " + (@($Report.ReadinessDetail.Reasons) -join ', ')) -ForegroundColor Yellow
    }
    $tableStr = ($Report.Stages | Select-Object Stage, Status, PID, AgeSec, ThresholdSec, HealthStatus, Detail | Format-Table -AutoSize | Out-String -Width 240).Trim()
    foreach ($line in ($tableStr -split "`r?`n")) {
        if ($line -match '\bDEGRADED\b|\bSTOPPED\b') { Write-Host $line -ForegroundColor Red }
        elseif ($line -match '\bSTALE_GEN\b|\bSTALE\b') { Write-Host $line -ForegroundColor DarkYellow }
        elseif ($line -match '\bPROTECTION_ONLY\b|\bWARMING\b|\bPARTIAL\b') { Write-Host $line -ForegroundColor Yellow }
        elseif ($line -match '\bONLINE\b') { Write-Host $line -ForegroundColor Green }
        else { Write-Host $line -ForegroundColor Cyan }
    }
    Write-Host ''
    if ($null -ne $Report.AlphaSummary) {
        $as = $Report.AlphaSummary
        $ci = $as.ci_proto
        $wse = $as.winning_side_engine
        $nav = if ($null -ne $as.barbell_treasury -and $null -ne $as.barbell_treasury.nav_usd) { $as.barbell_treasury.nav_usd } else { 'Unavailable' }
        $cash = if ($null -ne $as.barbell_treasury -and $null -ne $as.barbell_treasury.cash_usd) { $as.barbell_treasury.cash_usd } else { 'Unavailable' }
        $reg = if ($null -ne $wse -and $null -ne $wse.regime_posterior) { $wse.regime_posterior.regime } else { '--' }
        $tilt = if ($null -ne $wse -and $null -ne $wse.behavioral_tilt) { $wse.behavioral_tilt.mode } else { '--' }
        $ciIc = if ($null -ne $ci) { $ci.best_rank_ic } else { '--' }
        $ciHz = if ($null -ne $ci -and $null -ne $ci.active_rank_horizons) { @($ci.active_rank_horizons).Count } else { 0 }
        Write-Host ("  Account YOUR_RH_ACCOUNT_ID | Mode={0} | NAV=`${1} | Cash=`${2} | Regime={3} | Tilt={4}" -f $Report.ConfigMode, $nav, $cash, $reg, $tilt) -ForegroundColor White
        Write-Host ("  Mamba-3 CI Live   | Symbols={0} | BestRankIC={1} | ActiveHorizons={2} | Dashboard=http://127.0.0.1:8080" -f $ci.symbols_scored, $ciIc, $ciHz) -ForegroundColor Cyan
    }
    if ($Report.ErrorLogs.Count -gt 0) {
        Write-Host '  [WARN] Non-empty error logs detected:' -ForegroundColor Yellow
        foreach ($el in $Report.ErrorLogs) {
            Write-Host ("    - {0} ({1} lines): {2}" -f $el.File, $el.Lines, $el.Last) -ForegroundColor Yellow
        }
    } else {
        Write-Host '  Error Logs        | 0 errors across all logs\*.err.log' -ForegroundColor Green
    }
}

function Invoke-GracefulStart {
    Write-Banner 'START & FULL-STAGE RESUME - RH TRADING SYSTEM (ACCOUNT YOUR_RH_ACCOUNT_ID)' 'Green'

    # 1. Pre-flight verification
    Write-Host '[1/4] Running pre-flight checks...' -ForegroundColor Cyan
    $required = @(
        '.venv-control\Scripts\python.exe',
        '.venv-ci\Scripts\python.exe',
        'trading_control\config.json',
        'trading_control\discovery_config.json',
        'rh_credentials.json',
        'auto_scheduler.ps1',
        'discovery_scheduler.ps1'
    )
    if (-not $LocalSandboxMode) {
        $required += @('tools\ollama\ollama.exe', 'glance\glance.exe', 'glance\campaign_telemetry_server.py')
    }
    foreach ($rel in $required) {
        if (-not (Test-Path (Join-Path $Root $rel))) {
            throw "Required runtime file missing: $rel"
        }
    }
    $cfg = Read-JsonSafe (Join-Path $Root 'trading_control\config.json')
    if ($null -eq $cfg) { throw 'Cannot parse trading_control\config.json' }
    Write-Host ("  Pre-flight OK | Configured mode='{0}' | Account='{1}'" -f $cfg.mode, $cfg.account_number) -ForegroundColor Green

    # 2. Clear graceful-stop flag & record clean start generation + epoch
    $startEpochUtc = [DateTimeOffset]::UtcNow.AddSeconds(-1)
    $startGenId = 'start-' + [DateTimeOffset]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + ([guid]::NewGuid().ToString('N').Substring(0, 8))
    if (Test-Path $StopFlagPath) {
        Remove-Item $StopFlagPath -Force -ErrorAction Stop
        if (Test-Path $StopFlagPath) { throw "Failed to clear stop flag at $StopFlagPath" }
        Write-Host "[2/4] Cleared graceful-stop flag ($startGenId): $StopFlagPath" -ForegroundColor Cyan
    } else {
        Write-Host "[2/4] No graceful-stop flag present (ready to launch, generation=$startGenId)." -ForegroundColor Cyan
    }
    Write-SystemGenerationRecord -ActionKind 'start' -GenerationId $startGenId -StopFlagPresent $false

    # 3. Enable and start both Scheduled Tasks (idempotent)
    Write-Host '[3/4] Enabling and starting persistent supervisors...' -ForegroundColor Cyan
    if (-not $LocalSandboxMode) {
        foreach ($tName in @($ControlTaskName, $DiscoveryTaskName)) {
            $t = Get-ScheduledTaskSafe $tName
            if ($null -eq $t) {
                throw "Scheduled task '$tName' is missing! Run install_control_scheduler.ps1 / install_discovery_scheduler.ps1 as Administrator."
            }
            if (-not $t.Settings.Enabled) {
                Enable-ScheduledTask -TaskName $tName -TaskPath '\' | Out-Null
            }
            if ($t.State.ToString() -ne 'Running') {
                Start-ScheduledTask -TaskName $tName -TaskPath '\'
                Write-Host "  Started task: $tName" -ForegroundColor Green
            } else {
                Write-Host "  Already running: $tName (verifying full stage health)" -ForegroundColor Gray
            }
        }
    } else {
        # Local sandbox test mode: spawn supervisors directly in hidden background windows
        foreach ($sc in @('auto_scheduler.ps1', 'discovery_scheduler.ps1')) {
            $scPath = Join-Path $Root $sc
            Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', $scPath) -WorkingDirectory $Root -WindowStyle Hidden | Out-Null
            Write-Host "  Started sandbox supervisor: $sc" -ForegroundColor Green
        }
    }

    # 4. Poll until EVERY stage is online & resumed with fresh post-start heartbeats
    Write-Host ("[4/4] Verifying all 2 supervisors & 12 stages resume healthy (timeout {0}s)..." -f $StartupTimeoutSeconds) -ForegroundColor Cyan
    $deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
    $report = $null
    $lastSummary = ''
    while ((Get-Date) -lt $deadline) {
        $report = Get-SystemStatusReport -FreshSinceUtc $startEpochUtc
        $onlineCnt = @($report.Stages | Where-Object { $_.Status -eq 'ONLINE' }).Count
        $totalCnt = $report.Stages.Count
        $pending = @($report.Stages | Where-Object { $_.Status -ne 'ONLINE' } | ForEach-Object { "$($_.Stage)=$($_.Status)" })
        $summaryLine = "  Ready: $onlineCnt/$totalCnt" + $(if ($pending.Count -gt 0) { " | Waiting on: " + ($pending -join ', ') } else { ' | ALL STAGES ONLINE!' })
        if ($summaryLine -ne $lastSummary) {
            Write-Host $summaryLine -ForegroundColor $(if ($pending.Count -eq 0) { 'Green' } else { 'Gray' })
            $lastSummary = $summaryLine
        }
        $readinessOk = ([bool]$report.ProcessLiveness -and [bool]$report.DataReadiness)
        $alphaOk = $LocalSandboxMode -or ($null -ne $report.AlphaSummary -and $report.AlphaSummary.status -eq 'ok')
        if ($pending.Count -eq 0 -and $readinessOk -and $alphaOk) {
            break
        }
        Start-Sleep -Seconds 3
    }

    Show-StatusReport $report
    $allOnline = (@($report.Stages | Where-Object { $_.Status -ne 'ONLINE' }).Count -eq 0)
    $readinessReady = ([bool]$report.ProcessLiveness -and [bool]$report.DataReadiness)
    $alphaReady = $LocalSandboxMode -or ($null -ne $report.AlphaSummary -and $report.AlphaSummary.status -eq 'ok')
    $ok = ($allOnline -and $readinessReady -and $alphaReady)
    if ($ok) {
        Write-Host ''
        Write-Host '  [OK] ALL 2 SUPERVISORS & 12 STAGES ONLINE AND FULLY RESUMED!' -ForegroundColor Green
        if ($OpenGlance -and -not $LocalSandboxMode) {
            Start-Process 'http://127.0.0.1:8080'
        }
    } else {
        Write-Host ''
        Write-Host '  [WARN] One or more stages did not reach ONLINE/DataReadiness within the timeout. Check logs\*.log above.' -ForegroundColor Yellow
    }
    return $ok
}

# ==============================================================================
# MAIN ENTRYPOINT + SANCTIONED WINDOWS UAC ELEVATION FOR SYSTEM SCHEDULED TASKS
# ==============================================================================
if ($MyInvocation.InvocationName -ne '.') {
    if (-not $Action) {
        throw "Parameter -Action is required (Start, Stop, Restart, Status, CheckDb)."
    }
    $exitCode = 0
    try {
        $needsElevation = ($Action -in @('Start', 'Stop', 'Restart')) -and (-not $LocalSandboxMode) -and (-not $NoElevate)
        if ($needsElevation -and -not (Test-IsAdmin)) {
            Write-Host "Requesting Administrator elevation (UAC) to manage SYSTEM tasks ($ControlTaskName / $DiscoveryTaskName)..." -ForegroundColor Yellow
            $shellExe = (Get-Process -Id $PID).Path
            if (-not $shellExe) { $shellExe = 'powershell.exe' }
            $reArgs = @(
                '-NoProfile',
                '-ExecutionPolicy', 'Bypass',
                '-File', ('"' + $PSCommandPath + '"'),
                '-Action', $Action,
                '-Root', ('"' + $Root + '"'),
                '-GracefulDrainSeconds', $GracefulDrainSeconds,
                '-StartupTimeoutSeconds', $StartupTimeoutSeconds
            )
            if ($OpenGlance) { $reArgs += '-OpenGlance' }
            if ($NoPause) { $reArgs += '-NoPause' }
            $proc = Start-Process -FilePath $shellExe -ArgumentList $reArgs -Verb RunAs -WorkingDirectory $Root -PassThru -Wait
            exit $proc.ExitCode
        }

        if ($Action -eq 'Status') {
            $rep = Get-SystemStatusReport
            if ($Json) {
                $rep | ConvertTo-Json -Depth 6
            } else {
                Write-Banner 'STATUS - RH TRADING SYSTEM (ACCOUNT YOUR_RH_ACCOUNT_ID)' 'Cyan'
                Show-StatusReport $rep
            }
            $notOnline = @($rep.Stages | Where-Object { $_.Status -ne 'ONLINE' }).Count
            $exitCode = if ($notOnline -eq 0 -and [bool]$rep.ProcessLiveness -and [bool]$rep.DataReadiness) { 0 } else { 1 }
        } elseif ($Action -eq 'CheckDb') {
            $dbOk = Invoke-SqliteGracefulCheckpointAndCheck
            $exitCode = if ($dbOk) { 0 } else { 1 }
        } elseif ($Action -eq 'Stop') {
            $ok = Invoke-GracefulStop
            $exitCode = if ($ok) { 0 } else { 1 }
        } elseif ($Action -eq 'Start') {
            $ok = Invoke-GracefulStart
            $exitCode = if ($ok) { 0 } else { 1 }
        } elseif ($Action -eq 'Restart') {
            Write-Banner 'GRACEFUL RESTART - RH TRADING SYSTEM (ACCOUNT YOUR_RH_ACCOUNT_ID)' 'Magenta'
            $stopOk = Invoke-GracefulStop
            if (-not $stopOk) {
                Write-Host '  [ERROR] Graceful stop did not complete cleanly; aborting restart to protect live state.' -ForegroundColor Red
                $exitCode = 1
            } else {
                Start-Sleep -Seconds 2
                $startOk = Invoke-GracefulStart
                $exitCode = if ($startOk) { 0 } else { 1 }
            }
        }
    } catch {
        Write-Host ''
        Write-Host ("  [ERROR] " + $_.Exception.Message) -ForegroundColor Red
        $exitCode = 1
    }

    if (-not $NoPause) {
        Write-Host ''
        Write-Host 'Press Enter to close this window...' -ForegroundColor DarkGray
        try { $null = Read-Host } catch {}
    }
    exit $exitCode
}

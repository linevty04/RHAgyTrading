# Reads status files and Windows process/task state. No broker client or order calls.
[CmdletBinding()]
param(
    [ValidateRange(2, 300)][int]$RefreshSeconds = 5,
    [switch]$Once,
    [switch]$NoClear,
    [switch]$LaunchGlance
)
$root = $PSScriptRoot
if ($LaunchGlance -and (Test-Path (Join-Path $root 'start_glance_monitor.ps1'))) {
    & (Join-Path $root 'start_glance_monitor.ps1')
}
$logs = Join-Path $root 'logs'
$taskCacheAt = [DateTime]::MinValue
$taskRows = @()

function Read-CampaignJson([string]$Path) {
    try { return (Get-Content $Path -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop) }
    catch { $script:readIssues += ('Cannot read ' + [IO.Path]::GetFileName($Path)); return $null }
}

function Get-HeartbeatAge($Record) {
    if ($null -eq $Record) { return $null }
    $stamp = $Record.at
    if (-not $stamp) { $stamp = $Record.observed_at }
    if (-not $stamp) { $stamp = $Record.timestamp }
    if (-not $stamp) { return $null }
    try {
        if ($stamp -is [DateTimeOffset]) {
            $dto = $stamp.ToUniversalTime()
        } elseif ($stamp -is [DateTime]) {
            $utcDt = if ($stamp.Kind -eq [DateTimeKind]::Local) { $stamp.ToUniversalTime() } else { [DateTime]::SpecifyKind($stamp, [DateTimeKind]::Utc) }
            $dto = [DateTimeOffset]$utcDt
        } else {
            $dto = [DateTimeOffset]::Parse([string]$stamp, [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::AssumeUniversal)
        }
        return [Math]::Round(([DateTimeOffset]::UtcNow - $dto).TotalSeconds, 1)
    }
    catch { return $null }
}

function Get-ProcessLabel($ProcessId) {
    if (-not $ProcessId) { return 'unknown' }
    try { $null = Get-Process -Id ([int]$ProcessId) -ErrorAction Stop; return 'present' }
    catch { return 'absent' }
}

function Get-Prop($Obj, [string]$Name, $Default = $null) {
    if ($null -eq $Obj) { return $Default }
    if ($Obj -is [System.Collections.IDictionary]) {
        if ($Obj.Contains($Name)) { return $Obj[$Name] }
        return $Default
    }
    $prop = $Obj.PSObject.Properties[$Name]
    if ($null -ne $prop) { return $prop.Value }
    return $Default
}

function Show-Value($Value, [string]$Format = '') {
    if ($null -eq $Value -or '' -eq [string]$Value) { return '--' }
    if ($Format) {
        try { return ([double]$Value).ToString($Format) } catch { return [string]$Value }
    }
    return [string]$Value
}

while ($true) {
    $script:readIssues = @()
    $config = Read-CampaignJson (Join-Path $root 'trading_control\config.json')
    $discoveryConfig = Read-CampaignJson (Join-Path $root 'trading_control\discovery_config.json')
    $controlScheduler = Read-CampaignJson (Join-Path $logs 'scheduler_health.json')
    $discoveryScheduler = Read-CampaignJson (Join-Path $logs 'discovery_scheduler_health.json')
    $health = @{}
    foreach ($name in @('control','research','news','discover','osint','options','quant','intelligence','ci_proto')) {
        $health[$name] = Read-CampaignJson (Join-Path $logs ($name + '_health.json'))
    }
    if ($Once -or ((Get-Date) - $taskCacheAt).TotalSeconds -ge 30) {
        $taskRows = foreach ($name in @('RHTradingControl','RHTradingDiscovery')) {
            try {
                $task = Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction Stop
                [pscustomobject]@{Task=$name;State=$task.State.ToString();Enabled=$task.Settings.Enabled}
            } catch {
                [pscustomobject]@{Task=$name;State='unavailable';Enabled='unknown'}
            }
        }
        $taskCacheAt = Get-Date
    }
    if (-not $Once -and -not $NoClear) { try { Clear-Host } catch {} }
    try { $Host.UI.RawUI.WindowTitle = 'RH Campaign Monitor - ' + [string]$config.mode } catch {}
    Write-Host ('RH CAMPAIGN MONITOR   ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')) -ForegroundColor Cyan
    Write-Host ('Project: ' + $root + ' | Refresh: ' + $RefreshSeconds + 's | Task state refresh: 30s')
    Write-Host 'Glance Read-Only Web UI: http://127.0.0.1:8080 | Local Telemetry API: http://127.0.0.1:8765/health' -ForegroundColor Green
    Write-Host '24/7 supervision and analysis; orders follow the controller exchange-session and risk gates.'
    Write-Host 'Ctrl+C / close window: stop this read-only monitor; scheduled trading continues.'
    $ctrlH = $health['control']
    $discH = $health['discover']
    $resH = $health['research']
    $newsH = $health['news']
    $optH = $health['options']
    $quantH = $health['quant']
    $intelH = $health['intelligence']
    $ciH = $health['ci_proto']
    Write-Host ('Configured mode: ' + (Show-Value (Get-Prop $config 'mode')) + ' | Last controller mode: ' + (Show-Value (Get-Prop $ctrlH 'mode')))
    Write-Host ('Equity: $' + (Show-Value (Get-Prop $ctrlH 'equity') 'F2') + ' | Buying power: $' + (Show-Value (Get-Prop $ctrlH 'buying_power') 'F2') +
        ' | Equity positions: ' + (Show-Value (Get-Prop $ctrlH 'equity_positions')) + ' | Options positions: ' + (Show-Value (Get-Prop $ctrlH 'option_positions')))
    Write-Host ('Controller cycle: ' + (Show-Value (Get-Prop $ctrlH 'cycle_seconds')) + 's | Fresh quotes: ' + (Show-Value (Get-Prop $ctrlH 'fresh_quotes')) +
        ' | Unresolved submissions: ' + (Show-Value (Get-Prop $ctrlH 'unresolved_submissions')))
    $ctrlHalt = Get-Prop $ctrlH 'halt'
    if ($ctrlHalt) {
        Write-Host ('RISK HALT: ' + ($ctrlHalt | ConvertTo-Json -Compress -Depth 5)) -ForegroundColor Red
    } else { Write-Host 'Risk halt in last controller report: none (or report not yet available).' }
    Write-Host ('Tasks: ' + (($taskRows | ForEach-Object { $_.Task+'='+$_.State+', enabled='+$_.Enabled }) -join ' | '))
    $ctrlPid = Get-Prop $controlScheduler 'scheduler_pid'
    $discPid = Get-Prop $discoveryScheduler 'scheduler_pid'
    $supervisors = @(
        [pscustomobject]@{Supervisor='Control';PID=$ctrlPid;Process=(Get-ProcessLabel $ctrlPid);HeartbeatSeconds=(Get-HeartbeatAge $controlScheduler)},
        [pscustomobject]@{Supervisor='Discovery';PID=$discPid;Process=(Get-ProcessLabel $discPid);HeartbeatSeconds=(Get-HeartbeatAge $discoveryScheduler)}
    )
    Write-Host ('Supervisors: ' + (($supervisors | ForEach-Object { $_.Supervisor+' PID '+$_.PID+' '+$_.Process+', age '+$_.HeartbeatSeconds+'s' }) -join ' | '))
    foreach ($supervisor in $supervisors) {
        if ($null -eq $supervisor.HeartbeatSeconds -or $supervisor.HeartbeatSeconds -gt 30 -or $supervisor.HeartbeatSeconds -lt -5) {
            Write-Host ($supervisor.Supervisor+' supervisor heartbeat is missing, stale or from the future.') -ForegroundColor Yellow
        }
    }
    $discWorkers = Get-Prop $discoveryScheduler 'workers'
    $discIntervals = Get-Prop $discoveryConfig 'intervals'
    $rows = foreach ($name in @('control','research','news','discover','osint','options','quant','intelligence','ci_proto')) {
        $record = $health[$name]
        $age = Get-HeartbeatAge $record
        if ($name -eq 'control') { $workerPid=(Get-Prop $controlScheduler 'controller_pid'); $cadence=[int](Get-Prop $config 'poll_seconds' 8); $deadline=180 }
        elseif ($name -eq 'research') { $workerPid=(Get-Prop $controlScheduler 'research_pid'); $cadence=1800; $deadline=7500 }
        else {
            $workerPid=(Get-Prop $discWorkers $name)
            if (-not $workerPid) { $workerPid=(Get-Prop $record 'pid') }
            $cadence=[int](Get-Prop $discIntervals $name 600)
            $deadline=[Math]::Max(600,3*$cadence)
        }
        $process = Get-ProcessLabel $workerPid
        $repStatus = Get-Prop $record 'status'
        $reported = if ($repStatus) { [string]$repStatus } else { 'no report' }
        $status = $reported
        if ($null -eq $age) { $status='NO HEARTBEAT' }
        elseif ($age -lt -5) { $status='CLOCK MISMATCH ('+$reported+')' }
        elseif ($age -gt $deadline) { $status='STALE ('+$reported+')' }
        if ($process -eq 'absent') { $status='PROCESS ABSENT ('+$reported+')' }
        [pscustomobject]@{Worker=$name;Status=$status;PID=$workerPid;Process=$process;AgeSeconds=$age;CadenceSeconds=$cadence;WatchdogSeconds=$deadline}
    }
    Write-Host (($rows | Format-Table -AutoSize | Out-String -Width 180).Trim())
    Write-Host ('Discovery: ' + (Show-Value (Get-Prop $discH 'universe_symbols')) + ' symbols; ' + (Show-Value (Get-Prop $discH 'researched_symbols')) + ' with history. Research features: ' + (Show-Value (Get-Prop $resH 'symbols_with_features')))
    Write-Host ('News: ' + (Show-Value (Get-Prop $newsH 'new_articles')) + ' added last cycle; ' + (Show-Value (Get-Prop $newsH 'fresh_feeds')) + ' sources with fresh items; ' + (Show-Value (Get-Prop $newsH 'article_count')) + ' stored.')
    Write-Host ('HeadlineFeed available last cycle: ' + (Show-Value (Get-Prop $newsH 'headlinefeed_available')))
    $hfObj = Get-Prop $newsH 'headlinefeed'
    if (Get-Prop $hfObj 'status') { Write-Host ('HeadlineFeed: ' + ($hfObj | ConvertTo-Json -Compress -Depth 4)) -ForegroundColor Yellow }
    Write-Host ('Options last cycle: ' + (Show-Value (Get-Prop $optH 'contracts_evaluated')) + ' evaluated; ' + (Show-Value (Get-Prop $optH 'liquidity_qualified')) + ' liquidity-qualified; research only.')
    Write-Host ('Quant: ' + (Show-Value (Get-Prop $quantH 'device')) + '; ' + (Show-Value (Get-Prop $quantH 'analyzed_symbols')) + ' symbols. Local LLM: ' + (Show-Value (Get-Prop $intelH 'model')) + '; ' + (Show-Value (Get-Prop $intelH 'articles_analyzed')) + ' articles last cycle.')
    if ($ciH) {
        Write-Host ('CI-Proto (Mamba-3): ' + (Show-Value (Get-Prop $ciH 'device')) + ' (' + (Show-Value (Get-Prop $ciH 'backend')) + '); ' + (Show-Value (Get-Prop $ciH 'symbols_scored')) + ' symbols; template=' + (Show-Value (Get-Prop $ciH 'active_template')))
    }
    $rawProposals = Get-Prop $ctrlH 'proposals'
    $proposals = if ($null -ne $rawProposals) { @($rawProposals | Where-Object { $null -ne $_ }) } else { @() }
    if ($proposals.Count) { Write-Host ('Latest cycle proposals: ' + ($proposals | ConvertTo-Json -Compress -Depth 6)) }
    else { Write-Host 'Latest controller cycle: no proposals recorded. This is not a cumulative trade count.' }
    foreach ($name in $health.Keys) {
        $record=$health[$name]
        $recErr = Get-Prop $record 'error'
        if ($recErr) { Write-Host ($name+': '+[string]$recErr) -ForegroundColor Yellow }
        $recErrs = Get-Prop $record 'errors'
        if ($recErrs -and @($recErrs.PSObject.Properties).Count) {
            Write-Host ($name+' source errors: '+($recErrs | ConvertTo-Json -Compress -Depth 4)) -ForegroundColor Yellow
        }
    }
    if ($script:readIssues.Count) { Write-Host ($script:readIssues -join '; ') -ForegroundColor Yellow }
    Write-Host 'History and details: logs\control.log, logs\<worker>.log, trading_control.cli status.'
    if ($Once) { break }
    Start-Sleep -Seconds $RefreshSeconds
}

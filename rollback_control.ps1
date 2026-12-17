param(
    [switch]$RestoreLegacySources,
    [string]$Root = '',
    [string]$TaskName = 'RHTradingControl'
)
$ErrorActionPreference = 'Stop'
$root = if ($Root) { [System.IO.Path]::GetFullPath($Root) } else { $PSScriptRoot }
$backup = Join-Path $root '.upgrade\20261009-control-v1'
$validatedFiles = @()

function Get-FileSha256Hex([string]$FilePath) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $fs = [System.IO.File]::OpenRead($FilePath)
        try {
            $hashBytes = $sha.ComputeHash($fs)
            return ([System.BitConverter]::ToString($hashBytes).Replace('-', '').ToLowerInvariant())
        } finally {
            $fs.Dispose()
        }
    } finally {
        $sha.Dispose()
    }
}

# PHASE 1: Validate the ENTIRE manifest & all file hashes BEFORE disabling/stopping any task or process!
if ($RestoreLegacySources) {
    $manifestPath = Join-Path $backup 'installed_manifest.json'
    $originalRoot = Join-Path $backup 'original'
    if (-not (Test-Path $manifestPath)) {
        throw "Rollback aborted before touching service: manifest missing at $manifestPath"
    }
    if (-not (Test-Path $originalRoot)) {
        throw "Rollback aborted before touching service: backup original directory missing at $originalRoot"
    }
    $manifest = Get-Content $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($null -eq $manifest) {
        throw "Rollback aborted before touching service: failed to parse $manifestPath"
    }

    $files = @(Get-ChildItem $originalRoot -File -Recurse | Where-Object {
        $_.Extension -ne '.pyc' -and $_.DirectoryName -notmatch '(?i)(^|[\\/])__pycache__($|[\\/])'
    })
    if ($files.Count -eq 0) {
        throw "Rollback aborted before touching service: no original source files found under $originalRoot"
    }

    $mismatches = @()
    $missingTargets = @()
    $missingManifestKeys = @()
    $checkedKeys = @{}

    foreach ($file in $files) {
        $relative = $file.FullName.Substring($originalRoot.Length + 1)
        $key = $relative.Replace('\', '/')
        $checkedKeys[$key] = $true
        $target = Join-Path $root $relative
        $prop = $manifest.PSObject.Properties[$key]
        $expected = if ($null -ne $prop -and $prop.Value) { ([string]$prop.Value).Trim().ToLowerInvariant() } else { $null }
        if (-not $expected) {
            $missingManifestKeys += $key
            continue
        }
        if (-not (Test-Path $target)) {
            $missingTargets += $key
            continue
        }
        $actual = Get-FileSha256Hex $target
        if ($actual -ne $expected) {
            $mismatches += ("{0} (expected={1}, actual={2})" -f $key, $expected.Substring(0, [Math]::Min(12, $expected.Length)), $actual.Substring(0, [Math]::Min(12, $actual.Length)))
            continue
        }
        $validatedFiles += [pscustomobject]@{
            Source = $file.FullName
            Target = $target
            Relative = $relative
        }
    }

    # Also validate all remaining manifest entries (ensuring no manifest-tracked file changed or disappeared)
    foreach ($mProp in $manifest.PSObject.Properties) {
        $mKey = [string]$mProp.Name
        if ($checkedKeys.ContainsKey($mKey)) { continue }
        $mExpected = if ($mProp.Value) { ([string]$mProp.Value).Trim().ToLowerInvariant() } else { '' }
        $mTarget = Join-Path $root ($mKey.Replace('/', '\'))
        if (-not (Test-Path $mTarget)) {
            $missingTargets += $mKey
            continue
        }
        $mActual = Get-FileSha256Hex $mTarget
        if ($mActual -ne $mExpected) {
            $mismatches += ("{0} (expected={1}, actual={2})" -f $mKey, $mExpected.Substring(0, [Math]::Min(12, $mExpected.Length)), $mActual.Substring(0, [Math]::Min(12, $mActual.Length)))
        }
    }

    if ($missingManifestKeys.Count -gt 0 -or $missingTargets.Count -gt 0 -or $mismatches.Count -gt 0) {
        $details = @()
        if ($missingManifestKeys.Count -gt 0) { $details += ("Missing manifest keys ({0}): {1}" -f $missingManifestKeys.Count, ($missingManifestKeys -join ', ')) }
        if ($missingTargets.Count -gt 0) { $details += ("Missing target files ({0}): {1}" -f $missingTargets.Count, ($missingTargets -join ', ')) }
        if ($mismatches.Count -gt 0) { $details += ("Hash mismatches ({0}): {1}" -f $mismatches.Count, ($mismatches -join '; ')) }
        throw ("Rollback aborted BEFORE disabling/stopping service ($TaskName); later changes or missing files detected. " + ($details -join ' | '))
    }
}

# PHASE 2: Validation passed (or source restoration not requested) — safe to disable and stop service
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -ne $task) { Disable-ScheduledTask -TaskName $TaskName | Out-Null }
$healthFile = Join-Path $root 'logs\scheduler_health.json'
if (Test-Path $healthFile) {
    try {
        $health = Get-Content $healthFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($null -ne $health -and $health.scheduler_pid) {
            $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($health.scheduler_pid)" -ErrorAction SilentlyContinue
            if ($null -ne $process -and $process.CommandLine -like ('*' + (Join-Path $root 'auto_scheduler.ps1') + '*')) {
                & taskkill.exe /PID $health.scheduler_pid /T /F | Out-Null
            }
        }
    } catch {}
}
if ($null -ne $task) { Stop-ScheduledTask -TaskName $TaskName }

if ($RestoreLegacySources) {
    foreach ($vf in $validatedFiles) {
        $parentDir = Split-Path -Parent $vf.Target
        if ($parentDir -and -not (Test-Path $parentDir)) {
            New-Item -ItemType Directory -Force $parentDir | Out-Null
        }
        Copy-Item -LiteralPath $vf.Source -Destination $vf.Target -Force
    }
    Write-Output ("Original source files restored ({0} files). New databases and audit records retained." -f $validatedFiles.Count)
}
Write-Output 'Control scheduler stopped and disabled. No trading scheduler was restarted.'

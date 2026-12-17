<#
.SYNOPSIS
    Creates Desktop shortcuts for graceful Start, Stop, and Restart of the RH Trading System.
.DESCRIPTION
    Creates three Windows .lnk shortcuts on the user's Desktop pointing to
    scripts\trading_system_control.ps1 with standard Windows RunAs elevation (SLDF_RUNAS_USER)
    so clicking them smoothly manages the SYSTEM Scheduled Tasks (RHTradingControl & RHTradingDiscovery).
#>
[CmdletBinding()]
param(
    [string]$Root = '',
    [string]$DesktopPath = [Environment]::GetFolderPath('Desktop')
)

$ErrorActionPreference = 'Stop'
if (-not $Root) {
    $scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
    $Root = Split-Path -Parent $scriptDir
}
$Root = [System.IO.Path]::GetFullPath($Root)
$ControlScript = Join-Path $Root 'scripts\trading_system_control.ps1'
if (-not (Test-Path $ControlScript)) {
    throw "Control script missing: $ControlScript"
}

$pwsh7 = 'C:\Program Files\PowerShell\7\pwsh.exe'
$ps51 = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
$shellExe = if (Test-Path $pwsh7) { $pwsh7 } else { $ps51 }
$shell32 = Join-Path $env:WINDIR 'System32\shell32.dll'

$shortcuts = @(
    @{
        Name = 'Start Trading System.lnk'
        Action = 'Start'
        Description = 'Start RH Trading System (Account YOUR_RH_ACCOUNT_ID) and verify all 12 stages & 2 supervisors resume healthy.'
        Icon = "$shell32,137"
    },
    @{
        Name = 'Stop Trading System.lnk'
        Action = 'Stop'
        Description = 'Gracefully stop RH Trading System (Account YOUR_RH_ACCOUNT_ID), drain active cycles, and checkpoint SQLite WAL.'
        Icon = "$shell32,27"
    },
    @{
        Name = 'Restart Trading System.lnk'
        Action = 'Restart'
        Description = 'Gracefully stop and restart RH Trading System (Account YOUR_RH_ACCOUNT_ID) with full 12-stage health verification.'
        Icon = "$shell32,238"
    }
)

$wsh = New-Object -ComObject WScript.Shell
foreach ($sc in $shortcuts) {
    $lnkPath = Join-Path $DesktopPath $sc.Name
    $shortcut = $wsh.CreateShortcut($lnkPath)
    $shortcut.TargetPath = $shellExe
    $shortcut.Arguments = ('-NoProfile -ExecutionPolicy Bypass -File "{0}" -Action {1}' -f $ControlScript, $sc.Action)
    $shortcut.WorkingDirectory = $Root
    $shortcut.Description = $sc.Description
    $shortcut.IconLocation = $sc.Icon
    $shortcut.WindowStyle = 1
    $shortcut.Save()

    # Set official Microsoft Shell Link RunAsUser flag (bit 5 of byte 0x15) so double-clicking elevates cleanly once
    $bytes = [System.IO.File]::ReadAllBytes($lnkPath)
    $bytes[0x15] = $bytes[0x15] -bor 0x20
    [System.IO.File]::WriteAllBytes($lnkPath, $bytes)

    Write-Host ("Created: {0} -> {1} ({2}) [RunAs=True]" -f $lnkPath, $ControlScript, $sc.Action) -ForegroundColor Green
}

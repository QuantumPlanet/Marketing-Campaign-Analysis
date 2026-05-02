<#
.SYNOPSIS
    Kill all API services previously started by start_all.ps1.

.DESCRIPTION
    Reads PID files from dashboard/logs/pid_<port>.txt and stops
    each process. Also optionally stops streamlit if pid_streamlit.txt is present.
#>

$RepoRoot = (Get-Item -Path $PSScriptRoot).Parent.Parent.FullName
$LogDir   = Join-Path $RepoRoot "dashboard\logs"

$pidFiles = @("pid_8001.txt","pid_8002.txt","pid_8003.txt","pid_8004.txt","pid_streamlit.txt")

$stopped = 0
foreach ($pf in $pidFiles) {
    $path = Join-Path $LogDir $pf
    if (-not (Test-Path $path)) { continue }

    $raw = (Get-Content $path | Select-Object -First 1).Trim()
    if (-not $raw -or -not ($raw -match '^\d+$')) {
        Write-Warning "Invalid pid in $pf : $raw"
        Remove-Item $path -Force -ErrorAction SilentlyContinue
        continue
    }

    $targetPid = [int]$raw
    try {
        Stop-Process -Id $targetPid -Force -ErrorAction Stop
        Write-Host ("Stopped {0} (pid={1})" -f $pf, $targetPid) -ForegroundColor Green
        $stopped++
    } catch {
        Write-Warning ("Could not stop {0} (pid={1}): {2}" -f $pf, $targetPid, $_.Exception.Message)
    }
    Remove-Item $path -Force -ErrorAction SilentlyContinue
}

if ($stopped -eq 0) {
    Write-Host "No services were running." -ForegroundColor Yellow
} else {
    Write-Host ("`n{0} service(s) stopped." -f $stopped) -ForegroundColor Cyan
}

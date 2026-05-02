<#
.SYNOPSIS
    Start all 4 FastAPI services for the Marketing Campaign Analysis dashboard.

.DESCRIPTION
    Launches:
      8001  - Keyword Extraction
      8002  - Topic Classification
      8003  - Sentiment Analysis
      8004  - Aspect-Based Sentiment Analysis (wrapped by the dashboard package)

    Each service is launched in a hidden window via Start-Process; stdout/stderr
    are redirected to dashboard/logs/<port>_stdout.log and _stderr.log.
    PIDs are saved to dashboard/logs/pid_<port>.txt so stop_all.ps1 can shut
    them down cleanly.

    USAGE (from repo root "Marketing Campaign Analysis"):
      powershell -ExecutionPolicy Bypass -File dashboard\services\start_all.ps1

    Override the Python interpreter (default: arin7102 conda env):
      $env:DASHBOARD_PYTHON = "C:\path\to\python.exe"
#>

$ErrorActionPreference = "Stop"

$RepoRoot = (Get-Item -Path $PSScriptRoot).Parent.Parent.FullName
$LogDir   = Join-Path $RepoRoot "dashboard\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$PythonExe = if ($env:DASHBOARD_PYTHON) {
    $env:DASHBOARD_PYTHON
} else {
    "D:\Software\Anaconda\anaconda3\envs\arin7102\python.exe"
}

if (-not (Test-Path $PythonExe)) {
    Write-Error "Python interpreter not found: $PythonExe. Set `$env:DASHBOARD_PYTHON to override."
    exit 1
}

Write-Host "Python: $PythonExe"
Write-Host "Repo  : $RepoRoot"
Write-Host "Logs  : $LogDir`n"

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PYTHONUTF8           = "1"

$Services = @(
    @{
        Name       = "Keyword API"
        Port       = 8001
        WorkDir    = Join-Path $RepoRoot "keyword_extraction\keyword_api"
        Module     = "main:app"
        PythonPath = "$RepoRoot;$RepoRoot\keyword_extraction\keyword_api"
    },
    @{
        Name       = "Topic API"
        Port       = 8002
        WorkDir    = Join-Path $RepoRoot "topic_classification"
        Module     = "api.main:app"
        PythonPath = "$RepoRoot;$RepoRoot\topic_classification"
    },
    @{
        Name       = "Sentiment API"
        Port       = 8003
        WorkDir    = Join-Path $RepoRoot "sentiment_analysis"
        Module     = "api.main:app"
        PythonPath = "$RepoRoot;$RepoRoot\sentiment_analysis;$RepoRoot\sentiment_analysis\src"
    },
    @{
        Name       = "ABSA API"
        Port       = 8004
        WorkDir    = $RepoRoot
        Module     = "dashboard.services.absa_api:app"
        PythonPath = "$RepoRoot"
    }
)

Write-Host "=== Launching services ===" -ForegroundColor Cyan

foreach ($svc in $Services) {
    $logOut = Join-Path $LogDir "$($svc.Port)_stdout.log"
    $logErr = Join-Path $LogDir "$($svc.Port)_stderr.log"
    $pidFile = Join-Path $LogDir "pid_$($svc.Port).txt"

    if (Test-Path $logOut) { Remove-Item $logOut -Force }
    if (Test-Path $logErr) { Remove-Item $logErr -Force }

    $env:PYTHONPATH = $svc.PythonPath

    $proc = Start-Process -FilePath $PythonExe `
        -ArgumentList "-m","uvicorn",$svc.Module,"--host","127.0.0.1","--port",$svc.Port,"--log-level","info" `
        -WorkingDirectory $svc.WorkDir `
        -RedirectStandardOutput $logOut `
        -RedirectStandardError $logErr `
        -PassThru -WindowStyle Hidden

    $proc.Id | Out-File -FilePath $pidFile -Encoding ascii
    Write-Host ("  [+] {0}  port={1}  pid={2}" -f $svc.Name, $svc.Port, $proc.Id)
    Write-Host ("       stdout -> {0}" -f $logOut)
    Write-Host ("       stderr -> {0}" -f $logErr)
}

$TIMEOUT = 600
$POLL    = 4
$elapsed = 0
$healthy = @{}

Write-Host "`nWaiting for services (timeout=${TIMEOUT}s, first run may download models)..." -ForegroundColor Yellow

while ($elapsed -lt $TIMEOUT) {
    Start-Sleep -Seconds $POLL
    $elapsed += $POLL

    foreach ($svc in $Services) {
        if ($healthy.ContainsKey($svc.Port)) { continue }
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$($svc.Port)/health" `
                                   -Method GET -TimeoutSec 3 -ErrorAction Stop
            $healthy[$svc.Port] = $true
            Write-Host ("  [OK {0}s] {1}" -f $elapsed, $svc.Name) -ForegroundColor Green
        } catch {
            # still starting
        }
    }

    if ($healthy.Count -eq $Services.Count) { break }
}

if ($healthy.Count -eq $Services.Count) {
    Write-Host "`nAll $($Services.Count) services healthy." -ForegroundColor Cyan
    Write-Host "Launch the dashboard in another terminal:" -ForegroundColor White
    Write-Host "  streamlit run dashboard\dashboard\app.py" -ForegroundColor White
    exit 0
} else {
    $dead = $Services | Where-Object { -not $healthy.ContainsKey($_.Port) } | ForEach-Object { "$($_.Name) (:$($_.Port))" }
    Write-Warning ("Timeout. Not healthy: {0}" -f ($dead -join ', '))
    Write-Host "`nCheck logs in $LogDir (tail recent entries):" -ForegroundColor Yellow
    foreach ($svc in $Services) {
        if (-not $healthy.ContainsKey($svc.Port)) {
            Write-Host "  Get-Content '$LogDir\$($svc.Port)_stderr.log' -Tail 40"
        }
    }
    exit 1
}

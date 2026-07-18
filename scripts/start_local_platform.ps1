param(
    [switch]$Restart,
    [switch]$Stop,
    [switch]$Status,
    [switch]$Demo,
    [switch]$NoBrowser,
    [ValidateRange(1024, 65535)][int]$BackendPort = 8000,
    [ValidateRange(1024, 65535)][int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$frontendRoot = Join-Path $projectRoot "frontend"
$runtimeRoot = Join-Path $projectRoot "runtime"
$logRoot = Join-Path $runtimeRoot "logs"
$statePath = Join-Path $runtimeRoot "platform_processes.json"
$backendLog = Join-Path $logRoot "backend.log"
$backendErrorLog = Join-Path $logRoot "backend.error.log"
$frontendLog = Join-Path $logRoot "frontend.log"
$frontendErrorLog = Join-Path $logRoot "frontend.error.log"

New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

function Read-State {
    if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) { return $null }
    try { return Get-Content -Raw -Encoding UTF8 -LiteralPath $statePath | ConvertFrom-Json }
    catch { return $null }
}

function Get-ProcessInfo([int]$ProcessId) {
    return Get-CimInstance Win32_Process -Filter "ProcessId = $ProcessId" -ErrorAction SilentlyContinue
}

function Test-OwnedProcess($Entry, [string]$Role) {
    if ($null -eq $Entry -or -not $Entry.pid) { return $false }
    $process = Get-ProcessInfo ([int]$Entry.pid)
    if ($null -eq $process) { return $false }
    $command = [string]$process.CommandLine
    $rootMatch = $command.IndexOf($projectRoot, [StringComparison]::OrdinalIgnoreCase) -ge 0
    $roleMatch = if ($Role -eq "backend") { $command -match "backend\.app\.main:app" } else { $command -match "serve_frontend\.py" }
    if (-not $Entry.creation_date) { return $false }
    $creationMatch = ([DateTime]$process.CreationDate).ToUniversalTime().ToString("o") -eq [string]$Entry.creation_date
    # uvicorn's module command does not contain the working directory. The saved
    # PID + exact creation time + entrypoint is its ownership proof.
    return $creationMatch -and $roleMatch -and ($Role -eq "backend" -or $rootMatch)
}

function Test-ListeningPort([int]$Port) {
    return [bool](Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}

function Get-ListenerProcessId([int]$Port) {
    $listener = Get-NetTCPConnection -State Listen -LocalAddress 127.0.0.1 -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -eq $listener) { return $null }
    return [int]$listener.OwningProcess
}

function Wait-ForUrl([string]$Url, [int]$TimeoutSeconds = 40) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    do {
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3
            if ($response.StatusCode -ge 200 -and $response.StatusCode -lt 400) { return $true }
        } catch {}
        Start-Sleep -Milliseconds 500
    } while ((Get-Date) -lt $deadline)
    return $false
}

function Stop-OwnedPlatform {
    param([switch]$CleanDemo)
    $state = Read-State
    if ($null -eq $state) {
        Write-Host "未找到本项目的运行状态文件；不会结束任何未知进程。" -ForegroundColor Yellow
    } else {
        foreach ($role in @("frontend", "backend")) {
            $entry = $state.$role
            if (Test-OwnedProcess $entry $role) {
                Stop-Process -Id ([int]$entry.pid) -Force
                Write-Host ("已停止本项目{0}服务，PID {1}。" -f $role, $entry.pid) -ForegroundColor Green
            } elseif ($entry.pid) {
                Write-Host ("跳过PID {0}：进程不存在或无法确认属于本项目。" -f $entry.pid) -ForegroundColor Yellow
            }
        }
        Remove-Item -LiteralPath $statePath -Force -ErrorAction SilentlyContinue
    }
    if ($CleanDemo) {
        & $script:python (Join-Path $projectRoot "scripts\demo_session.py") clean --summary | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "演示数据清理失败，请查看上方错误。" }
    }
}

function Show-Status {
    $state = Read-State
    if ($null -eq $state) {
        Write-Host "平台状态：未由统一脚本启动。" -ForegroundColor Yellow
        return
    }
    $backendOwned = Test-OwnedProcess $state.backend "backend"
    $frontendOwned = Test-OwnedProcess $state.frontend "frontend"
    Write-Host "平台状态：后端=$backendOwned（PID $($state.backend.pid)），前端=$frontendOwned（PID $($state.frontend.pid)）"
    Write-Host "访问地址：http://127.0.0.1:$($state.frontend_port)/"
    Write-Host "健康接口：http://127.0.0.1:$($state.backend_port)/api/system/health"
    if ($state.demo) { & $script:python (Join-Path $projectRoot "scripts\demo_session.py") status --summary | Out-Host }
}

if (($Stop -and $Status) -or ($Stop -and $Restart) -or ($Status -and $Restart)) {
    Write-Host "-Stop、-Status、-Restart 不能同时使用。" -ForegroundColor Red
    exit 2
}
if ($BackendPort -eq $FrontendPort) {
    Write-Host "后端和前端端口不能相同。" -ForegroundColor Red
    exit 2
}

try { $script:python = (Get-Command python -ErrorAction Stop).Source }
catch {
    Write-Host "未找到Python。请先安装Python 3.10+并确保python在PATH中。" -ForegroundColor Red
    exit 1
}

if ($Stop) { Stop-OwnedPlatform -CleanDemo; exit 0 }
if ($Status) { Show-Status; exit 0 }
if ($Restart) { Stop-OwnedPlatform -CleanDemo }

$existing = Read-State
if ($null -ne $existing -and (Test-OwnedProcess $existing.backend "backend") -and (Test-OwnedProcess $existing.frontend "frontend")) {
    if ($Demo -and -not $existing.demo) {
        & $script:python (Join-Path $projectRoot "scripts\demo_session.py") start --summary | Out-Host
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $existing.demo = $true
        $existing | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 -LiteralPath $statePath
        Write-Host "已将当前平台切换为可清理的比赛演示会话。" -ForegroundColor Green
    }
    Write-Host "平台已在运行，不会重复启动。使用 -Restart 可安全重启。" -ForegroundColor Yellow
    Show-Status
    exit 0
}

Write-Host "正在执行启动前检查……" -ForegroundColor Cyan
& $script:python (Join-Path $projectRoot "scripts\preflight_check.py") --backend-port $BackendPort --frontend-port $FrontendPort
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-ListeningPort $BackendPort) {
    Write-Host "后端端口 $BackendPort 已被其他进程占用；未启动任何服务。" -ForegroundColor Red
    exit 1
}
if (Test-ListeningPort $FrontendPort) {
    Write-Host "前端端口 $FrontendPort 已被其他进程占用；未启动任何服务。" -ForegroundColor Red
    exit 1
}

if ($Demo) {
    Write-Host "正在建立隔离的比赛演示会话……" -ForegroundColor Cyan
    & $script:python (Join-Path $projectRoot "scripts\demo_session.py") start --summary | Out-Host
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$previousCors = $env:MATERIALINSPECT_CORS_ORIGINS
$env:MATERIALINSPECT_CORS_ORIGINS = "http://127.0.0.1:$FrontendPort,http://localhost:$FrontendPort"
try {
    $backend = Start-Process -FilePath $script:python `
        -ArgumentList @("-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort") `
        -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $backendLog -RedirectStandardError $backendErrorLog
} finally {
    $env:MATERIALINSPECT_CORS_ORIGINS = $previousCors
}

if (-not (Wait-ForUrl "http://127.0.0.1:$BackendPort/api/system/health" 60)) {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    Write-Host "后端未通过健康检查，已停止本次启动的进程。错误日志：$backendErrorLog" -ForegroundColor Red
    exit 1
}
$backendListenerPid = Get-ListenerProcessId $BackendPort
if (-not $backendListenerPid) { throw "后端已响应但未找到监听进程。" }
Write-Host "后端健康检查通过。" -ForegroundColor Green

$frontend = Start-Process -FilePath $script:python `
    -ArgumentList @((Join-Path $projectRoot "scripts\serve_frontend.py"), "--host", "127.0.0.1", "--port", "$FrontendPort", "--directory", $frontendRoot) `
    -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $frontendLog -RedirectStandardError $frontendErrorLog

if (-not (Wait-ForUrl "http://127.0.0.1:$FrontendPort/" 30)) {
    if (-not $frontend.HasExited) { Stop-Process -Id $frontend.Id -Force }
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    Write-Host "前端未就绪，已停止本次启动的全部项目进程。错误日志：$frontendErrorLog" -ForegroundColor Red
    exit 1
}
$frontendListenerPid = Get-ListenerProcessId $FrontendPort
if (-not $frontendListenerPid) { throw "前端已响应但未找到监听进程。" }

$state = [ordered]@{
    project_root = $projectRoot
    started_at = (Get-Date).ToString("s")
    backend_port = $BackendPort
    frontend_port = $FrontendPort
    demo = [bool]$Demo
    backend = [ordered]@{ pid = $backendListenerPid; role = "backend"; creation_date = ([DateTime](Get-ProcessInfo $backendListenerPid).CreationDate).ToUniversalTime().ToString("o") }
    frontend = [ordered]@{ pid = $frontendListenerPid; role = "frontend"; creation_date = ([DateTime](Get-ProcessInfo $frontendListenerPid).CreationDate).ToUniversalTime().ToString("o") }
}
$state | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 -LiteralPath $statePath

$apiBase = [Uri]::EscapeDataString("http://127.0.0.1:$BackendPort")
$route = if ($Demo) { "Demo" } else { "Dashboard" }
$browserUrl = "http://127.0.0.1:$FrontendPort/?api=$apiBase#/$route"
Write-Host "MaterialInspect平台已就绪。" -ForegroundColor Green
Write-Host "前端：http://127.0.0.1:$FrontendPort/"
Write-Host "后端：http://127.0.0.1:$BackendPort/"
Write-Host "日志：$logRoot"
if ($Demo) { Write-Host "演示结束请运行：.\scripts\start_local_platform.ps1 -Stop" -ForegroundColor Yellow }
if (-not $NoBrowser) { Start-Process $browserUrl }

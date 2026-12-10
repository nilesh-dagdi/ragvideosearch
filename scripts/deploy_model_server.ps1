# Deploy and (re)start the SceneSeek embedding model server on vaultstack.
# Copies deploy/model_server, launches uvicorn with ~/embed-venv, waits for
# /health to report both models loaded, then opens the SSH tunnel.
param(
    [string]$SshHost = "vaultstackai",
    [string]$SshUser = "nilesh",
    [int]$RemotePort = 11435,
    [int]$WaitSeconds = 900
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $root

$remote = "$SshUser@$SshHost"
$remoteDir = "~/sceneseek/model_server"

Write-Host "==> preparing remote directory" -ForegroundColor Cyan
& ssh -o BatchMode=yes $remote "mkdir -p $remoteDir && rm -f $remoteDir/*.py $remoteDir/*.txt $remoteDir/*.sh $remoteDir/*.md"
if ($LASTEXITCODE -ne 0) { throw "ssh prepare failed" }

Write-Host "==> copying model server files" -ForegroundColor Cyan
$files = Get-ChildItem -LiteralPath (Join-Path $root "deploy/model_server") -File
foreach ($file in $files) {
    & scp -q $file.FullName "${remote}:$remoteDir/"
    if ($LASTEXITCODE -ne 0) { throw "scp failed for $($file.Name)" }
}

$startScript = @'
set -e
cd ~/sceneseek/model_server
if [ -f server.pid ]; then kill "$(cat server.pid)" 2>/dev/null || true; fi
pkill -f "uvicorn server:app" 2>/dev/null || true
sleep 1
nohup ~/embed-venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port PORTNUM > server.log 2>&1 < /dev/null &
echo $! > server.pid
echo "started pid $(cat server.pid)"
'@
$startScript = $startScript.Replace("PORTNUM", "$RemotePort")
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($startScript))

Write-Host "==> starting model server" -ForegroundColor Cyan
& ssh -o BatchMode=yes $remote "echo $b64 | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw "remote start failed" }

Write-Host "==> waiting for models to load (first run downloads SigLIP ~1GB)" -ForegroundColor Cyan
$ready = $false
$errorStreak = 0
for ($elapsed = 0; $elapsed -lt $WaitSeconds; $elapsed += 5) {
    Start-Sleep -Seconds 5
    $raw = (& ssh -o BatchMode=yes $remote "curl -s -m 4 http://127.0.0.1:$RemotePort/health" 2>$null | Out-String).Trim()
    if ($raw) {
        try {
            $health = $raw | ConvertFrom-Json
            $sig = $health.models.siglip.loaded
            $bge = $health.models.bge.loaded
            if ($sig -and $bge) {
                Write-Host "models loaded (siglip_dim=$($health.models.siglip.dim), bge_dim=$($health.models.bge.dim), device=$($health.device))" -ForegroundColor Green
                $ready = $true
                break
            }
            if ($health.error) {
                $errorStreak++
                Write-Warning "model error: $($health.error)"
                if ($errorStreak -ge 3) {
                    Write-Warning "aborting after repeated load errors"
                    break
                }
            } else {
                $errorStreak = 0
            }
        } catch { }
    }
    if ($elapsed % 30 -eq 0) { Write-Host "   ...still loading ($elapsed s)" }
}

if (-not $ready) {
    Write-Warning "health not ready after $WaitSeconds s; showing log tail"
    & ssh -o BatchMode=yes $remote "tail -n 40 ~/sceneseek/model_server/server.log" 2>&1
    throw "model server did not become ready"
}

Write-Host "==> opening tunnel" -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "model_tunnel.ps1") -SshHost $SshHost -SshUser $SshUser

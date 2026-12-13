# Deploy and (re)start the SceneSeek ASR (transcription) server on vaultstack.
# Copies deploy/asr_server, ensures ~/asr-venv has the deps, launches uvicorn on
# 11436 with CUDA-12 libs on LD_LIBRARY_PATH, waits for the model to load, then
# opens/refreshes the SSH tunnel (which also forwards 11436).
param(
    [string]$SshHost = "vaultstackai",
    [string]$SshUser = "nilesh",
    [int]$RemotePort = 11436,
    [int]$WaitSeconds = 900
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $root

$remote = "$SshUser@$SshHost"
$remoteDir = "~/sceneseek/asr_server"
$venv = "~/asr-venv"

Write-Host "==> preparing remote directory" -ForegroundColor Cyan
& ssh -o BatchMode=yes $remote "mkdir -p $remoteDir && rm -f $remoteDir/*.py $remoteDir/*.txt $remoteDir/*.sh $remoteDir/*.md"
if ($LASTEXITCODE -ne 0) { throw "ssh prepare failed" }

Write-Host "==> copying ASR server files" -ForegroundColor Cyan
$files = Get-ChildItem -LiteralPath (Join-Path $root "deploy/asr_server") -File
foreach ($file in $files) {
    & scp -q $file.FullName "${remote}:$remoteDir/"
    if ($LASTEXITCODE -ne 0) { throw "scp failed for $($file.Name)" }
}

Write-Host "==> ensuring ~/asr-venv deps" -ForegroundColor Cyan
$installScript = @"
set -e
test -d $venv || python3 -m venv $venv
$venv/bin/python -c 'import uvicorn, fastapi, faster_whisper' 2>/dev/null && echo 'deps ok' || $venv/bin/pip install -q -r $remoteDir/requirements.txt
"@
$installB64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($installScript))
& ssh -o BatchMode=yes $remote "echo $installB64 | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw "asr-venv dependency install failed" }

$startScript = @"
set -e
cd ~/sceneseek/asr_server
if [ -f asr.pid ]; then kill "`$(cat asr.pid)" 2>/dev/null || true; fi
pkill -f "uvicorn server:app.*$RemotePort" 2>/dev/null || true
sleep 1
NVLIB=`$HOME/asr-venv/lib/python3.12/site-packages/nvidia
if [ -d "`$NVLIB" ]; then
  export LD_LIBRARY_PATH="`$(ls -d `$NVLIB/*/lib 2>/dev/null | paste -sd: -):`$LD_LIBRARY_PATH"
fi
nohup $venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port $RemotePort > asr.log 2>&1 < /dev/null &
echo `$! > asr.pid
echo "started pid `$(cat asr.pid)"
"@
$startB64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($startScript))

Write-Host "==> starting ASR server" -ForegroundColor Cyan
& ssh -o BatchMode=yes $remote "echo $startB64 | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw "remote start failed" }

Write-Host "==> waiting for ASR model to load (first run downloads large-v3 ~3GB)" -ForegroundColor Cyan
$ready = $false
for ($elapsed = 0; $elapsed -lt $WaitSeconds; $elapsed += 10) {
    Start-Sleep -Seconds 10
    $raw = (& ssh -o BatchMode=yes $remote "curl -s -m 5 http://127.0.0.1:$RemotePort/health" 2>$null | Out-String).Trim()
    if ($raw) {
        try {
            $health = $raw | ConvertFrom-Json
            if ($health.loaded -and $health.status -eq "ok") {
                Write-Host "ASR model ready ($($health.model) $($health.compute_type), $($health.device))" -ForegroundColor Green
                $ready = $true
                break
            }
            if ($health.error) { Write-Warning "asr error: $($health.error)" }
        } catch { }
    }
    if ($elapsed % 60 -eq 0) { Write-Host "   ...still loading ($elapsed s)" }
}

if (-not $ready) {
    Write-Warning "ASR health not ready after $WaitSeconds s; showing log tail"
    & ssh -o BatchMode=yes $remote "tail -n 40 ~/sceneseek/asr_server/asr.log" 2>&1
    throw "ASR server did not become ready"
}

Write-Host "==> refreshing tunnel" -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "model_tunnel.ps1") -SshHost $SshHost -SshUser $SshUser

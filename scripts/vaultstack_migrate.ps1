# rsync the laptop SceneSeek data (videos + sqlite + caches) to vaultstack, then
# optionally re-index every video on vaultstack (reuses the copied caches, so it
# is fast and also adds the speech index to videos that predate ASR).
param(
    [string]$SshHost = "vaultstackai",
    [string]$SshUser = "nilesh",
    [switch]$DataOnly,
    [switch]$SkipIndex
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $root
$remote = "$SshUser@$SshHost"
$dataDir = "/home/$SshUser/sceneseek/data"

Write-Host "==> ensuring remote data dirs" -ForegroundColor Cyan
& ssh -o BatchMode=yes $remote "mkdir -p $dataDir/videos $dataDir/cache $dataDir/tmp $dataDir/logs"

Write-Host "==> rsync videos + cache + db" -ForegroundColor Cyan
& ssh -o BatchMode=yes $remote "true"  # probe connection
& rsync -az --info=stats1 "data/videos/" "${remote}:$dataDir/videos/"
& rsync -az --info=stats1 "data/cache/" "${remote}:$dataDir/cache/"
& rsync -az "data/sceneseek.db" "${remote}:$dataDir/sceneseek.db"

if ($DataOnly) {
    Write-Host "==> data-only sync complete" -ForegroundColor Green
    return
}

if ($SkipIndex) {
    Write-Host "==> skipping reindex" -ForegroundColor Yellow
    return
}

Write-Host "==> re-indexing all videos on vaultstack" -ForegroundColor Cyan
$reindex = @'
set -e
cd ~/sceneseek/app
.venv/bin/python scripts/reindex_all.py
'@
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($reindex))
& ssh -o BatchMode=yes $remote "echo $b64 | base64 -d | bash"

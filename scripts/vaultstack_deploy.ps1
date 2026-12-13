# Push the SceneSeek repo to vaultstack as a bare git remote, clone into
# ~/sceneseek/app, install the app, and run scripts/vaultstack_setup.sh there.
# Run this from the laptop (PowerShell). Requires SSH access as $SshUser.
param(
    [string]$SshHost = "vaultstackai",
    [string]$SshUser = "nilesh",
    [int]$ApiPort = 8100,
    [switch]$SkipData
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $root
$remote = "$SshUser@$SshHost"
$repoDir = "~/sceneseek/repo.git"
$appDir = "~/sceneseek/app"
$bundle = Join-Path $env:TEMP "sceneseek.bundle"

Write-Host "==> creating git bundle" -ForegroundColor Cyan
git bundle create $bundle --all
if ($LASTEXITCODE -ne 0) { throw "git bundle failed" }

Write-Host "==> uploading bundle + initializing bare repo" -ForegroundColor Cyan
& scp -q $bundle "${remote}:sceneseek.bundle"
$init = "set -e; mkdir -p ~/sceneseek; if [ ! -d $repoDir ]; then git init --bare $repoDir; fi; git -C $repoDir fetch ~/sceneseek.bundle 'refs/heads/*:refs/heads/*'; if [ -d $appDir ]; then git -C $appDir pull --ff-only || true; else git clone $repoDir $appDir; fi"
& ssh -o BatchMode=yes $remote $init
if ($LASTEXITCODE -ne 0) { throw "remote git init/clone failed" }
Remove-Item -LiteralPath $bundle -ErrorAction SilentlyContinue

if (-not $SkipData) {
    Write-Host "==> migrating videos + db + cache" -ForegroundColor Cyan
    & (Join-Path $PSScriptRoot "vaultstack_migrate.ps1") -SshHost $SshHost -SshUser $SshUser -DataOnly
}

Write-Host "==> running vaultstack setup (venv + services :$ApiPort)" -ForegroundColor Cyan
$remoteCmd = "bash $appDir/scripts/vaultstack_setup.sh"
& ssh -o BatchMode=yes $remote "API_PORT=$ApiPort $remoteCmd"
if ($LASTEXITCODE -ne 0) { throw "vaultstack_setup.sh failed" }

Write-Host "==> done. Colleague access:" -ForegroundColor Green
Write-Host "   ssh -N -L $ApiPort:127.0.0.1:$ApiPort <user>@$SshHost   ->  http://localhost:$ApiPort"

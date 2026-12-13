# Open the SceneSeek app on your laptop via a tunnel to vaultstack.
# One command, then browse http://localhost:8100  (Ctrl+C to stop).
param(
    [string]$SshUser = $env:SCENESEEK_SSH_USER,
    [string]$SshHost = $(if ($env:SCENESEEK_SSH_HOST) { $env:SCENESEEK_SSH_HOST } else { "vaultstackai" }),
    [int]$Port = $(if ($env:SCENESEEK_API_PORT) { [int]$env:SCENESEEK_API_PORT } else { 8100 })
)

if (-not $SshUser) {
    Write-Error "Pass your vaultstack username: .\scripts\colleague_tunnel.ps1 -SshUser <you>"
    exit 2
}

$target = "$SshUser@$SshHost"

Write-Host "[1/3] ensuring services are running (ignored if not the owner) ..." -ForegroundColor Cyan
& ssh -o BatchMode=yes $target "systemctl --user start sceneseek-embed sceneseek-asr sceneseek-api" 2>$null | Out-Null

Write-Host "[2/3] waiting for http://localhost:$Port to be healthy ..." -ForegroundColor Cyan
for ($i = 0; $i -lt 20; $i++) {
    $h = (& ssh -o BatchMode=yes $target "curl -s -m 4 http://127.0.0.1:$Port/health" 2>$null | Out-String).Trim()
    if ($h -match '"status"') { break }
    Start-Sleep -Seconds 3
}
Write-Host "    health: $h" -ForegroundColor DarkGray

Write-Host "[3/3] tunnelling http://localhost:$Port -> $target (port $Port). Ctrl+C to stop." -ForegroundColor Green
& ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "${Port}:127.0.0.1:${Port}" $target

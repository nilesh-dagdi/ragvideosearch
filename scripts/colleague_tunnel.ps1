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
Write-Host "tunnelling http://localhost:$Port  ->  $target (port $Port)" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray
& ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "${Port}:127.0.0.1:${Port}" $target

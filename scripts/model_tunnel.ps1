# Open a persistent SSH local-forward to the vaultstack model host.
# Forwards 11434 (Ollama / Qwen2.5-VL) and 11435 (SigLIP + BGE-M3 server).
param(
    [string]$SshHost = "vaultstackai",
    [string]$SshUser = "nilesh",
    [int[]]$LocalPorts = @(11434, 11435, 11436),
    [int]$WaitSeconds = 45
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$dataDir = Join-Path $root "data"
New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
$pidFile = Join-Path $dataDir "tunnel.pid"

function Test-Endpoints {
    foreach ($port in @(11434, 11435)) {
        try {
            if ($port -eq 11434) {
                Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/tags" -TimeoutSec 2 | Out-Null
            } else {
                Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 2 | Out-Null
            }
        } catch {
            return $false
        }
    }
    return $true
}

foreach ($port in $LocalPorts) {
    $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($listener) {
        $owner = Get-Process -Id $listener.OwningProcess -ErrorAction SilentlyContinue
        if ($owner -and $owner.ProcessName -like "ollama*") {
            throw "Local Ollama is listening on 127.0.0.1:$port and would shadow the vaultstack tunnel. Stop it and disable autostart, then rerun."
        }
    }
}

if (Test-Endpoints) {
    Write-Host "tunnel already up" -ForegroundColor Green
    exit 0
}

$forwardArgs = @()
foreach ($port in $LocalPorts) {
    $forwardArgs += @("-L", "$port`:127.0.0.1:$port")
}
$sshArgs = @("-N", "-o", "ServerAliveInterval=30", "-o", "ExitOnForwardFailure=yes") + $forwardArgs + @("$SshUser@$SshHost")

Write-Host "starting: ssh $($sshArgs -join ' ')" -ForegroundColor Cyan
$proc = Start-Process -FilePath "ssh" -ArgumentList $sshArgs -WindowStyle Hidden -PassThru
Set-Content -LiteralPath $pidFile -Value $proc.Id

for ($i = 0; $i -lt $WaitSeconds; $i++) {
    Start-Sleep -Seconds 1
    if ($proc.HasExited) {
        Write-Error "ssh exited early (code $($proc.ExitCode)). Check SSH access to $SshUser@$SshHost."
    }
    if (Test-Endpoints) {
        Write-Host "tunnel ready (pid $($proc.Id))" -ForegroundColor Green
        exit 0
    }
}
Write-Warning "tunnel process started (pid $($proc.Id)) but endpoints not ready yet; is the model server running? Try: .\tasks.ps1 deploy"

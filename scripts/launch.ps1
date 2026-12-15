# Launch Qwen4-35B-A3B LookAtMyQuant 11.8GB with HTTP server (CUDA)
# Usage:
#   .\launch.ps1              # start server on port 8080 with web UI
#   .\launch.ps1 -Port 9000   # custom port
#   .\launch.ps1 -Chat        # interactive chat in terminal

param(
    [int]$Port = 8080,
    [switch]$Chat,
    [string]$RouterMode = 'stock',
    [int]$Context = 16384
)

$ErrorActionPreference = 'Continue'
$ModelDir = Join-Path $PSScriptRoot 'Qwen4-35B-A3B-LAMQ-11.8GB'
$Python   = 'C:\Users\34246\miniconda4\envs\qlora_env\python.exe'

if (-not (Test-Path $ModelDir)) { Write-Host "ERROR: model dir not found: $ModelDir" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Python))   { Write-Host "ERROR: python not found: $Python" -ForegroundColor Red; exit 1 }

Write-Host "=== Qwen4-35B-A3B (LAMQ 11.8GB) ===" -ForegroundColor Cyan
Write-Host "model : $ModelDir"
Write-Host "python: $Python"
Write-Host "device: cuda"
Write-Host "router: $RouterMode"
Write-Host ""

if ($Chat) {
    Write-Host "starting interactive chat (Ctrl+C to exit)..." -ForegroundColor Yellow
    & $Python -m runtime_cuda chat $ModelDir --device cuda --router-mode $RouterMode
} else {
    Write-Host "starting HTTP server on http://127.0.0.1:$Port  (web UI at /)" -ForegroundColor Green
    Write-Host "OpenAI-compatible endpoint: http://127.0.0.1:$Port/v1/chat/completions"
    Write-Host ""
    & $Python -m runtime_cuda serve $ModelDir --device cuda --router-mode $RouterMode --host 127.0.0.1 --port $Port --context $Context --ui
}

param(
    [string]$Src = $PSScriptRoot
)

$ErrorActionPreference = 'Continue'
$Dst = Join-Path $Src 'Qwen4-35B-A3B-LAMQ-11.8GB'

Write-Output "src: $Src"
Write-Output "dst: $Dst"

# Load expected file list
$flPath = Join-Path $Src 'filelist.json'
if (-not (Test-Path $flPath)) { Write-Output "ERROR: filelist.json not found at $flPath"; exit 1 }
$fl = Get-Content $flPath -Raw | ConvertFrom-Json
$expected = @{}
foreach ($f in $fl) { $expected[$f.Path] = $f.Size }
Write-Output "expected files: $($expected.Count)"

if (-not (Test-Path $Dst)) { New-Item -ItemType Directory -Path $Dst -Force | Out-Null }

# Move model files
$moved = 0
foreach ($name in $expected.Keys) {
    $srcPath = Join-Path $Src $name
    $dstPath = Join-Path $Dst $name
    if (Test-Path $srcPath) {
        $len = (Get-Item $srcPath).Length
        if ($len -eq $expected[$name]) {
            Move-Item $srcPath $dstPath -Force
            $moved++
        } else {
            Write-Output "SIZE MISMATCH: $name ($len vs $($expected[$name]))"
        }
    } else {
        Write-Output "MISSING: $name"
    }
}
Write-Output "moved: $moved / $($expected.Count)"

# Verify
$ok = 0; $bad = @()
foreach ($name in $expected.Keys) {
    $p = Join-Path $Dst $name
    if ((Test-Path $p) -and ((Get-Item $p).Length -eq $expected[$name])) { $ok++ }
    else { $bad += $name }
}
Write-Output "=== VERIFY: $ok / $($expected.Count) OK ==="
if ($bad.Count -gt 0) {
    foreach ($b in $bad) { Write-Output "  BAD: $b" }
} else {
    $totalSize = (Get-ChildItem $Dst -File | Measure-Object -Property Length -Sum).Sum
    Write-Output "model dir size: $([math]::Round($totalSize/1GB,2)) GB"
    Write-Output "ALL GOOD"
}

# Download Qwen4-35B-A3B LookAtMyQuant 5.3-17.5GB split tier.
# Reuses byte-identical files from the 11.8GB tier already on disk.
param(
    [int]$Threads = 8,
    [int]$Retries = 40,
    [string]$Src = $PSScriptRoot
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

$Repo    = 'shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-5.3-17.5GB'
$ApiUrl  = "https://modelscope.cn/api/v1/models/$Repo/repo/files?Recursive=true"
$UrlBase = "https://modelscope.cn/models/$Repo/resolve/master"
$Dest    = Join-Path $Src 'Qwen4-35B-A3B-LAMQ-5.3-17.5GB'
$Donor   = Join-Path $Src 'Qwen4-35B-A3B-LAMQ-11.8GB'
$LogFile = Join-Path $Src 'download_53.log'

# Files that are byte-identical between the two tiers (verified by size).
$Reusable = @(
    'ple_ngram.bin',
    'ple_ngram_index.bin',
    'embed_packed.safetensors',
    'tokenizer.json',
    'vocab.json',
    'merges.txt',
    'tokenizer_config.json',
    'chat_template.jinja',
    'config.json',
    'generation_config.json',
    'preprocessor_config.json',
    'processor_config.json',
    'configuration.json'
)

function Write-Log {
    param([string]$Msg)
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Msg
    Write-Output $line
    try { Add-Content -Path $LogFile -Value $line -Encoding utf8 -ErrorAction SilentlyContinue } catch {}
}

Write-Log "=== START $Repo (threads: $Threads) ==="
Write-Log "dest: $Dest"

if (-not (Test-Path $Dest)) { New-Item -ItemType Directory -Path $Dest -Force | Out-Null }

# ---- fetch file list ----
Write-Log "fetching file list..."
$files = $null
for ($i = 0; $i -lt 6; $i++) {
    try {
        $raw = & curl.exe -s --max-time 60 $ApiUrl 2>&1
        $json = $raw | ConvertFrom-Json
        $files = $json.Data.Files
        if ($files) { break }
    } catch {
        Write-Log "list fetch failed (try $($i+1))"
        Start-Sleep -Seconds 5
    }
}
if (-not $files) { Write-Log "cannot get file list, exit"; exit 1 }

$files = $files | Where-Object { $_.Type -ne 'tree' -and $_.Size -gt 0 }
$totalBytes = ($files | Measure-Object -Property Size -Sum).Sum
Write-Log "files: $($files.Count), total: $([math]::Round($totalBytes/1GB,2)) GB"

$files | Select-Object Path, Size | ConvertTo-Json -Depth 3 | Set-Content -Path (Join-Path $Dest 'filelist.json') -Encoding utf8

# ---- phase 1: copy reusable files from the 11.8GB tier ----
Write-Log "--- phase 1: reuse identical files from 11.8GB tier ---"
$copiedBytes = 0
foreach ($name in $Reusable) {
    $entry = $files | Where-Object { $_.Path -eq $name } | Select-Object -First 1
    if (-not $entry) { continue }
    $srcPath = Join-Path $Donor $name
    $dstPath = Join-Path $Dest $name
    if ((Test-Path $dstPath) -and ((Get-Item $dstPath).Length -eq $entry.Size)) {
        Write-Log "  skip (already there): $name"
        continue
    }
    if ((Test-Path $srcPath) -and ((Get-Item $srcPath).Length -eq $entry.Size)) {
        Copy-Item $srcPath $dstPath -Force
        $copiedBytes += $entry.Size
        Write-Log "  copied: $name ($([math]::Round($entry.Size/1MB,0)) MB)"
    } else {
        Write-Log "  no usable donor for: $name (will download)"
    }
}
Write-Log "phase 1 done, reused $([math]::Round($copiedBytes/1GB,2)) GB"

# ---- classify remaining ----
$pending = @()
foreach ($f in $files) {
    $dstPath = Join-Path $Dest $f.Path
    if ((Test-Path $dstPath) -and ((Get-Item $dstPath).Length -eq $f.Size)) { continue }
    $pending += $f
}
$pendBytes = ($pending | Measure-Object -Property Size -Sum).Sum
Write-Log "to download: $($pending.Count) files, $([math]::Round($pendBytes/1GB,2)) GB"

$smallFiles = @($pending | Where-Object { $_.Size -le 100MB } | Sort-Object Size)
$bigFiles   = @($pending | Where-Object { $_.Size -gt 100MB }  | Sort-Object Size -Descending)

# ---- phase 2: small files sequentially ----
Write-Log "--- phase 2: small files ($($smallFiles.Count)) ---"
foreach ($f in $smallFiles) {
    $localPath = Join-Path $Dest $f.Path
    $localDir  = Split-Path $localPath -Parent
    if (-not (Test-Path $localDir)) { New-Item -ItemType Directory -Path $localDir -Force | Out-Null }
    $url = "$UrlBase/$($f.Path)"
    for ($a = 1; $a -le 10; $a++) {
        & curl.exe -sL -C - --retry 5 --retry-delay 2 --retry-all-errors --connect-timeout 30 --max-time 600 -o "$localPath" "$url" 2>&1 | Out-Null
        if ((Test-Path $localPath) -and ((Get-Item $localPath).Length -eq $f.Size)) { break }
        Start-Sleep -Seconds ([math]::Min(3 * $a, 20))
    }
    if (-not ((Test-Path $localPath) -and ((Get-Item $localPath).Length -eq $f.Size))) {
        Write-Log "small file failed: $($f.Path)"
    }
}
Write-Log "phase 2 done"

# ---- phase 3: big files, balanced across threads ----
Write-Log "--- phase 3: big files ($($bigFiles.Count), $Threads threads) ---"

$groups = @()
for ($t = 0; $t -lt $Threads; $t++) { $groups += ,@() }
$loads = @(0) * $Threads
foreach ($f in $bigFiles) {
    $minIdx = 0
    for ($k = 1; $k -lt $Threads; $k++) { if ($loads[$k] -lt $loads[$minIdx]) { $minIdx = $k } }
    $groups[$minIdx] += $f
    $loads[$minIdx] += $f.Size
}
for ($t = 0; $t -lt $Threads; $t++) {
    if ($groups[$t].Count -gt 0) {
        Write-Log "worker $($t+1): $($groups[$t].Count) files, $([math]::Round($loads[$t]/1GB,2)) GB"
    }
}

$workerScript = {
    param($fileList, $UrlBase, $Dest, $Retries, $t, $LogFile)
    function WL($m) {
        $line = "[{0}] [W{1}] {2}" -f (Get-Date -Format 'HH:mm:ss'), $t, $m
        try { Add-Content -Path $LogFile -Value $line -Encoding utf8 -ErrorAction SilentlyContinue } catch {}
    }
    $done = 0; $fail = 0
    foreach ($f in $fileList) {
        $localPath = Join-Path $Dest $f.Path
        $localDir  = Split-Path $localPath -Parent
        if (-not (Test-Path $localDir)) { New-Item -ItemType Directory -Path $localDir -Force | Out-Null }
        if ((Test-Path $localPath) -and ((Get-Item $localPath).Length -eq $f.Size)) { $done++; continue }
        $url = "$UrlBase/$($f.Path)"
        WL "start $($f.Path) ($([math]::Round($f.Size/1MB,1)) MB)"
        $ok = $false
        for ($a = 1; $a -le $Retries; $a++) {
            & curl.exe -sL -C - --retry 5 --retry-delay 2 --retry-all-errors --connect-timeout 30 --max-time 10800 -o "$localPath" "$url" 2>&1 | Out-Null
            if ((Test-Path $localPath) -and ((Get-Item $localPath).Length -eq $f.Size)) { $ok = $true; break }
            Start-Sleep -Seconds ([math]::Min(4 * $a, 25))
        }
        if ($ok) { $done++; WL "done $($f.Path)" } else { $fail++; WL "FAILED $($f.Path)" }
    }
    return @{ Done = $done; Fail = $fail }
}

$jobs = @()
for ($t = 0; $t -lt $Threads; $t++) {
    if ($groups[$t].Count -eq 0) { continue }
    $jobs += Start-Job -Name "W$($t+1)" -ScriptBlock $workerScript -ArgumentList $groups[$t], $UrlBase, $Dest, $Retries, ($t+1), $LogFile
}

$lastPct = -1
while ($jobs | Where-Object { $_.State -eq 'Running' }) {
    Start-Sleep -Seconds 90
    $have = 0
    foreach ($f in $files) {
        $p = Join-Path $Dest $f.Path
        if (Test-Path $p) { $have += (Get-Item $p).Length }
    }
    $pct = [math]::Round($have / $totalBytes * 100, 1)
    if ($pct -ne $lastPct) {
        Write-Log "progress: $([math]::Round($have/1GB,2)) / $([math]::Round($totalBytes/1GB,2)) GB ($pct%)"
        $lastPct = $pct
    }
}

$jobs | Wait-Job | Receive-Job | Out-Null
$jobs | Remove-Job -Force -ErrorAction SilentlyContinue

# ---- summary ----
$done = 0; $miss = @()
foreach ($f in $files) {
    $p = Join-Path $Dest $f.Path
    if ((Test-Path $p) -and ((Get-Item $p).Length -eq $f.Size)) { $done++ }
    else { $miss += $f.Path }
}
Write-Log "=== DONE: $done / $($files.Count) ==="
if ($miss.Count -gt 0) {
    Write-Log "missing $($miss.Count) files:"
    foreach ($m in $miss) { Write-Log "  $m" }
} else {
    $sz = (Get-ChildItem $Dest -File | Measure-Object -Property Length -Sum).Sum
    Write-Log "ALL FILES OK, size $([math]::Round($sz/1GB,2)) GB"
}

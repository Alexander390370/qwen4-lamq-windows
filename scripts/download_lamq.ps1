# Qwen4-35B-A3B LookAtMyQuant 11.8GB multi-thread resumable downloader
# Source: ModelScope
param(
    [int]$Threads = 3,
    [int]$Retries = 40
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

$Repo    = 'shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB'
$ApiUrl  = "https://modelscope.cn/api/v1/models/$Repo/repo/files?Recursive=true"
$UrlBase = "https://modelscope.cn/models/$Repo/resolve/master"
$Dest    = $PSScriptRoot
$LogFile = Join-Path $Dest 'download.log'

function Write-Log {
    param([string]$Msg)
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Msg
    Write-Output $line
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

Write-Log "=== START $Repo (threads: $Threads) ==="
Write-Log "dest: $Dest"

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

$smallFiles = @($files | Where-Object { $_.Size -le 100MB } | Sort-Object Size)
$bigFiles   = @($files | Where-Object { $_.Size -gt 100MB }  | Sort-Object Size -Descending)

# ---- phase 1: small files ----
Write-Log "--- phase 1: small files ($($smallFiles.Count)) ---"
foreach ($f in $smallFiles) {
    $localPath = Join-Path $Dest $f.Path
    $localDir  = Split-Path $localPath -Parent
    if (-not (Test-Path $localDir)) { New-Item -ItemType Directory -Path $localDir -Force | Out-Null }
    if ((Test-Path $localPath) -and ((Get-Item $localPath).Length -eq $f.Size)) { continue }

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
Write-Log "phase 1 done"

# ---- phase 2: big files, balanced across threads ----
Write-Log "--- phase 2: big files ($($bigFiles.Count), $Threads threads) ---"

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
    Write-Log "worker $($t+1): $($groups[$t].Count) files, $([math]::Round($loads[$t]/1GB,2)) GB"
}

$workerScript = {
    param($fileList, $UrlBase, $Dest, $Retries, $t, $LogFile)
    function WL($m) {
        $line = "[{0}] [W{1}] {2}" -f (Get-Date -Format 'HH:mm:ss'), $t, $m
        Add-Content -Path $LogFile -Value $line -Encoding utf8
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

$jobResults = $jobs | Wait-Job | Receive-Job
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
    Write-Log "ALL FILES OK"
}

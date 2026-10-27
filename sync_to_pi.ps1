<#
.SYNOPSIS
    Sync ReflectAI project to Raspberry Pi over SSH.

.DESCRIPTION
    Smart, lightning-fast sync tool for ReflectAI:
    - Auto-detects reflectai.local or scans Wi-Fi to find your Raspberry Pi IP automatically.
    - Excludes .planning folder, .venv, git history, and caches.
    - Supports -RemainingOnly / -CodeOnly to transfer ONLY the remaining/updated files
      (voice engine fixes, dashboard, configs) without re-transferring the 200MB+ models already on the Pi.
    - Single-stream pipeline: connects in 1 step and extracts directly on the Pi.
    - Fully compatible with Windows PowerShell 5.1 and PowerShell 7.

.USAGE
    # 1. Sync ONLY remaining/updated files (skips .planning and skips models already on Pi):
    .\sync_to_pi.ps1 -RemainingOnly

    # 2. Sync to specific IP or host:
    .\sync_to_pi.ps1 -PiHost reflectai.local -RemainingOnly
    .\sync_to_pi.ps1 -PiHost 10.3.5.56 -RemainingOnly

    # 3. Dry run to preview exactly which files will be copied:
    .\sync_to_pi.ps1 -RemainingOnly -DryRun

    # 4. Sync EVERYTHING including 200MB+ AI models:
    .\sync_to_pi.ps1 -IncludeModels
#>

param(
    [string]$PiHost = "",
    [string]$PiUser = "reflectai",
    [string]$RemotePath = "/home/reflectai/ReflectAI",
    [switch]$RemainingOnly,
    [switch]$CodeOnly,
    [switch]$IncludeModels,
    [switch]$All,
    [switch]$IncludeLLM,
    [switch]$IncludeDb,
    [switch]$SetupKey,
    [switch]$PerFile,
    [switch]$DryRun
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ErrorActionPreference = "Continue"

# -- Color output helpers (ASCII-safe for all PowerShell versions) --
function Write-Step($msg) { Write-Host "  [>] $msg" -ForegroundColor Cyan }
function Write-OK($msg)   { Write-Host "  [OK] $msg" -ForegroundColor Green }
function Write-Skip($msg) { Write-Host "  [-] $msg" -ForegroundColor DarkGray }
function Write-Warn($msg) { Write-Host "  [!] $msg" -ForegroundColor Yellow }
function Write-Fail($msg) { Write-Host "  [X] $msg" -ForegroundColor Red }

Write-Host ""
Write-Host "  ============================================" -ForegroundColor Magenta
Write-Host "     ReflectAI -> Raspberry Pi Sync Tool      " -ForegroundColor Magenta
Write-Host "  ============================================" -ForegroundColor Magenta
Write-Host ""

if ($All) {
    $IncludeModels = $true
    $IncludeLLM = $true
    $IncludeDb = $true
}

# If neither -IncludeModels nor -All is passed, default to RemainingOnly mode
if (-not $IncludeModels -and -not $All) {
    $RemainingOnly = $true
}

# If user specified a different PiUser, adjust default RemotePath if it was untouched
if ($RemotePath -match "^/home/(pi|reflectai)/ReflectAI$") {
    $RemotePath = "/home/$PiUser/ReflectAI"
}

# -- Build Exclusion List (STRICTLY EXCLUDES .planning) --
$Excludes = @(
    ".planning*", "*planning*",
    ".venv*", "venv*", "*__pycache__*", "*.git*", "*.gemini*",
    "node_modules*", ".vscode*", ".idea*",
    "*.pyc", "*.pyo", "*.egg-info*",
    "*.exe", "*.dll",
    "logs*",
    "voice_engine/espeak-ng-data*",
    "reflectai_sync_bundle.tar.gz",
    "*.tar.gz", "*.zip", ".sync_manifest.txt"
)

# If syncing remaining files only, skip the heavy models that are already on the Pi
if ($RemainingOnly -or $CodeOnly) {
    $Excludes += "models*"
    $Excludes += "face_engine/models*"
    $Excludes += "voice_engine/model*"
    $Excludes += "voice_engine/*.onnx"
    $Excludes += "*.onnx"
    $Excludes += "*.gguf"
    $Excludes += "data/reflectai.db"
} else {
    if (-not $IncludeLLM) {
        $Excludes += "*.gguf"
    }
    if (-not $IncludeDb) {
        $Excludes += "data/reflectai.db"
    }
}

function Should-ExcludePath($relPath) {
    $normalized = $relPath.Replace("\", "/")
    foreach ($pat in $Excludes) {
        $p = $pat.Replace("*", ".*")
        if ($normalized -match "^$p" -or $normalized -match "/$p" -or $normalized -like "*$pat*") {
            return $true
        }
    }
    return $false
}

# -- Scan Local Project Files --
Write-Step "Scanning files to sync (excluding .planning)..."
$allLocalFiles = Get-ChildItem -Path $ProjectRoot -Recurse -File
$filesToSync = @()
$skippedCount = 0

foreach ($file in $allLocalFiles) {
    $rel = $file.FullName.Substring($ProjectRoot.Length + 1).Replace("\", "/")
    if (Should-ExcludePath $rel) {
        $skippedCount++
        continue
    }
    $filesToSync += [PSCustomObject]@{
        FullPath = $file.FullName
        RelativePath = $rel
        Size = $file.Length
    }
}

$totalBytes = ($filesToSync | Measure-Object -Property Size -Sum).Sum
$totalMB = [math]::Round($totalBytes / 1MB, 2)
$totalKB = [math]::Round($totalBytes / 1KB, 1)

if ($totalMB -ge 1.0) {
    Write-OK "Ready to sync $($filesToSync.Count) files ($totalMB MB total)."
} else {
    Write-OK "Ready to sync $($filesToSync.Count) files ($totalKB KB total)."
}

if ($RemainingOnly -or $CodeOnly) {
    Write-Step "Mode: REMAINING FILES ONLY (skipping .planning and skipping models already on Pi)."
} else {
    Write-Step "Mode: FULL SYNC (all code and AI models included, .planning excluded)."
}

if ($DryRun) {
    Write-Host ""
    Write-Warn "DRY RUN MODE - The following $($filesToSync.Count) files will be synced:"
    $filesToSync | ForEach-Object { Write-Host "    $($_.RelativePath)" -ForegroundColor Gray }
    Write-Host ""
    Write-OK "Dry run complete. Run without -DryRun to perform actual synchronization."
    exit 0
}

# -- Step 1: Automatic IP Resolution & Discovery --
function Find-RaspberryPiIP {
    # Check ARP neighbors for Raspberry Pi hardware MAC (instant)
    $arp = Get-NetNeighbor -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object {
        $_.LinkLayerAddress -match "^(dc-a6-32|b8-27-eb|e4-5f-01|28-cd-c1)"
    } | Select-Object -First 1
    if ($arp) {
        return $arp.IPAddress
    }

    # Check reflectai.local first
    if (Test-Connection -ComputerName "reflectai.local" -Count 1 -Quiet -ErrorAction SilentlyContinue) {
        return "reflectai.local"
    }

    # Check raspberrypi.local second
    if (Test-Connection -ComputerName "raspberrypi.local" -Count 1 -Quiet -ErrorAction SilentlyContinue) {
        return "raspberrypi.local"
    }

    # Scan subnet for active port 22
    $localIP = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object {
        $_.InterfaceAlias -match "Wi-Fi|Ethernet" -and $_.IPAddress -notlike "169.254*" -and $_.IPAddress -ne "127.0.0.1"
    } | Select-Object -First 1).IPAddress

    if (-not $localIP) { return $null }

    $octets = $localIP.Split(".")
    if ($octets.Length -ne 4) { return $null }
    $baseSubnet = "$($octets[0]).$($octets[1]).$($octets[2])"

    Write-Step "Auto-scanning Wi-Fi subnet ($baseSubnet.1-254) for Raspberry Pi..."

    $scannerCode = @'
using System;
using System.Net.Sockets;
using System.Threading.Tasks;
public class PiSubnetScannerV4 {
    public static string Scan(string baseIp, string myIp) {
        string found = "";
        object syncLock = new object();
        Parallel.For(1, 255, new ParallelOptions { MaxDegreeOfParallelism = 50 }, (i, state) => {
            string host = baseIp + "." + i;
            if (host == myIp) return;
            try {
                using (var c = new TcpClient()) {
                    var ar = c.BeginConnect(host, 22, null, null);
                    if (ar.AsyncWaitHandle.WaitOne(250, false)) {
                        c.EndConnect(ar);
                        lock (syncLock) {
                            if (string.IsNullOrEmpty(found)) {
                                found = host;
                                state.Stop();
                            }
                        }
                    }
                }
            } catch {}
        });
        return found;
    }
}
'@
    try {
        if (-not ([System.Management.Automation.PSTypeName]'PiSubnetScannerV4').Type) {
            Add-Type -TypeDefinition $scannerCode -Language CSharp -ErrorAction SilentlyContinue
        }
        return [PiSubnetScannerV4]::Scan($baseSubnet, $localIP)
    } catch {
        return $null
    }
}

if ([string]::IsNullOrWhiteSpace($PiHost)) {
    Write-Step "Locating Raspberry Pi on current network..."
    $detected = Find-RaspberryPiIP
    if ($detected) {
        Write-OK "Auto-detected Raspberry Pi at: $detected"
        $PiHost = $detected
    } else {
        Write-Warn "Could not auto-detect Pi on current network."
        $manual = Read-Host "  Enter Raspberry Pi IP address (e.g., 10.3.5.56)"
        if ([string]::IsNullOrWhiteSpace($manual)) {
            Write-Fail "Sync cancelled."
            exit 1
        }
        $PiHost = $manual.Trim()
    }
}

Write-OK "Target host: $PiHost (User: $PiUser, Destination: $RemotePath)"

# -- Handle -SetupKey: Configure Passwordless SSH in 1 step --
if ($SetupKey) {
    Write-Host ""
    Write-Step "Configuring passwordless SSH key for ${PiUser}@${PiHost}..."
    $pubKeyFile = "$env:USERPROFILE\.ssh\id_ed25519.pub"
    if (-not (Test-Path $pubKeyFile)) {
        cmd /c "ssh-keygen -t ed25519 -f %USERPROFILE%\.ssh\id_ed25519 -N """" -q"
    }
    $pubKey = (Get-Content $pubKeyFile -Raw).Trim()
    Write-Step "Enter password ONE TIME to authorize this laptop on the Raspberry Pi:"
    $installCmd = "ssh -o StrictHostKeyChecking=accept-new ${PiUser}@${PiHost} `"mkdir -p ~/.ssh && chmod 700 ~/.ssh && echo '$pubKey' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys`""
    cmd /c $installCmd
    if ($LASTEXITCODE -eq 0) {
        Write-OK "SSH Key installed successfully!"
        Write-OK "From now on, sync and SSH will connect INSTANTLY with ZERO password prompts."
    } else {
        Write-Fail "Failed to install SSH key. Verify your password and username (-PiUser)."
    }
    exit 0
}

# -- Step 2: Transfer Files in a Single Unified Stream --
$startTime = Get-Date

if (-not $PerFile -and (Get-Command tar.exe -ErrorAction SilentlyContinue)) {
    Write-Host ""
    Write-Step "Streaming files to Raspberry Pi in ONE unified connection..."
    Write-Host "  (If prompted, enter password once for ${PiUser}@${PiHost})" -ForegroundColor DarkGray
    Write-Host ""

    $bundleFile = "$ProjectRoot\reflectai_update.tar.gz"
    if (Test-Path $bundleFile) { Remove-Item -Force $bundleFile }

    $manifestFile = "$ProjectRoot\.sync_manifest.txt"
    $filesToSync | ForEach-Object { $_.RelativePath } | Set-Content -Path $manifestFile -Encoding ASCII

    Write-Step "Packaging $($filesToSync.Count) files into transfer bundle..."
    & tar.exe -czf $bundleFile -C $ProjectRoot -T $manifestFile

    # Fallback to python tarfile if needed
    if (-not (Test-Path $bundleFile) -or (Get-Item $bundleFile).Length -eq 0) {
        $pyBundle = "import tarfile, os; r=r'$ProjectRoot'; m=r'$manifestFile'; b=r'$bundleFile'`nwith open(m) as f: lines=[x.strip() for x in f if x.strip()]`nwith tarfile.open(b, 'w:gz') as tar:`n  for rel in lines: tar.add(os.path.join(r, rel), arcname=rel)"
        cmd /c "python -c `"$($pyBundle -replace "`r?`n", "; ")`"" 2>$null
    }

    Remove-Item -Force $manifestFile -ErrorAction SilentlyContinue

    if (-not (Test-Path $bundleFile) -or (Get-Item $bundleFile).Length -eq 0) {
        Write-Fail "Failed to create local update bundle."
        exit 1
    }

    $bundleKB = [math]::Round((Get-Item $bundleFile).Length / 1KB, 1)
    Write-OK "Bundle created successfully ($bundleKB KB)."

    Write-Step "Transferring bundle to Raspberry Pi ($PiHost)..."
    Write-Host "  (If prompted, enter password for ${PiUser}@${PiHost})" -ForegroundColor DarkGray
    
    & scp.exe -4 -o StrictHostKeyChecking=accept-new $bundleFile "${PiUser}@${PiHost}:/home/${PiUser}/reflectai_update.tar.gz"
    $scpExit = $LASTEXITCODE

    if ($scpExit -ne 0) {
        Remove-Item -Force $bundleFile -ErrorAction SilentlyContinue
        Write-Fail "SCP transfer failed (Exit code: $scpExit)."
        Write-Warn "If you saw 'Connection timed out':"
        Write-Host "    Check that your laptop and Pi are on the same Wi-Fi network." -ForegroundColor Yellow
        exit 1
    }

    Write-Step "Extracting files on Raspberry Pi..."
    $remoteExtractCmd = "mkdir -p '$RemotePath' && tar -xzf /home/${PiUser}/reflectai_update.tar.gz -C '$RemotePath' && rm -f /home/${PiUser}/reflectai_update.tar.gz && chmod +x '$RemotePath'/*.sh '$RemotePath'/systemd/*.sh 2>/dev/null || true"
    & ssh.exe -4 -o StrictHostKeyChecking=accept-new "${PiUser}@${PiHost}" $remoteExtractCmd
    $extractExit = $LASTEXITCODE

    Remove-Item -Force $bundleFile -ErrorAction SilentlyContinue

    if ($extractExit -ne 0) {
        Write-Fail "Extraction failed on Raspberry Pi (Exit code: $extractExit)."
        exit 1
    }

    Write-OK "All files extracted and updated successfully into $RemotePath!"
}

if ($PerFile) {
    Write-Step "Transferring files individually via scp..."
    $synced = 0
    $failed = 0
    $remoteDirs = @{}

    foreach ($file in $filesToSync) {
        $relDir = Split-Path -Parent "$RemotePath/$($file.RelativePath)"
        $relDir = $relDir.Replace("\", "/")
        if (-not $remoteDirs.ContainsKey($relDir)) {
            cmd /c "ssh -o StrictHostKeyChecking=accept-new ${PiUser}@${PiHost} mkdir -p '$relDir' 2>&1" | Out-Null
            $remoteDirs[$relDir] = $true
        }
        $dest = "$RemotePath/$($file.RelativePath)"
        cmd /c "scp -q -o StrictHostKeyChecking=accept-new `"$($file.FullPath)`" ${PiUser}@${PiHost}:`"$dest`" 2>&1" | Out-Null
        if ($LASTEXITCODE -eq 0) {
            $synced++
            $pct = [math]::Round(($synced / $filesToSync.Count) * 100)
            Write-Host "`r  [$pct%] ($synced/$($filesToSync.Count)) $($file.RelativePath)    " -NoNewline
        } else {
            $failed++
        }
    }
    Write-Host ""
    Write-OK "Individual transfer finished: $synced transferred, $failed failed."
}

$duration = [math]::Round(((Get-Date) - $startTime).TotalSeconds, 1)

# -- Summary --
Write-Host ""
Write-Host "  ============================================" -ForegroundColor Green
Write-Host "         Sync Completed Successfully!         " -ForegroundColor Green
Write-Host "  ============================================" -ForegroundColor Green
Write-Host "    Duration:      $duration seconds" -ForegroundColor White
Write-Host "    Files synced:  $($filesToSync.Count) remaining files ($totalKB KB)" -ForegroundColor White
Write-Host "    Excluded:      .planning/ and existing AI model folders" -ForegroundColor White
Write-Host "    Destination:   ${PiUser}@${PiHost}:${RemotePath}" -ForegroundColor White
Write-Host ""
Write-Host "  Next steps on Raspberry Pi:" -ForegroundColor Yellow
Write-Host "    1. Connect:          ssh ${PiUser}@${PiHost}" -ForegroundColor White
Write-Host "    2. Go to dir:        cd $RemotePath" -ForegroundColor White
Write-Host "    3. Setup (1st time): ./setup_pi.sh" -ForegroundColor White
Write-Host "    4. Run everything:   ./start_reflectai.sh" -ForegroundColor White
Write-Host "       (Unified runner: Dashboard + Face ID + ESP32 + Voice + Kiosk)" -ForegroundColor DarkGray
Write-Host ""

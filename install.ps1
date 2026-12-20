#requires -Version 5.1
<#
.SYNOPSIS
    One-command AirDrive installer for Windows 10/11 x64.

.DESCRIPTION
    Sets up the Python app environment, Pi sidecar runtime, loopback speech +
    model-proxy services, local speech model (optional), API key (optional),
    and a desktop shortcut. Safe to re-run.

.PARAMETER SttEngine
    Local speech model to install: cohere (2.1 GB), parakeet (631 MB, default),
    gigaam (244 MB, Russian + English), or mimo (cloud via OpenCode Go).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1 -SttEngine cohere -Launch
#>
[CmdletBinding()]
param(
    [ValidateSet("cohere", "parakeet", "gigaam", "mimo")]
    [string]$SttEngine = "",
    [switch]$SkipModels,
    [switch]$SkipNode,
    [switch]$SkipShortcut,
    [switch]$NoPrompt,
    [switch]$Force,
    [switch]$Launch
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

$RepoUrl = "https://github.com/lagzy/airdrive.git"
$ZipUrl = "https://github.com/lagzy/airdrive/archive/refs/heads/main.zip"
$NodeVersion = "22.19.0"

if (-not $SttEngine -and $env:AIRDRIVE_STT) { $SttEngine = $env:AIRDRIVE_STT.Trim().ToLower() }
if (-not $SttEngine) { $SttEngine = "parakeet" }
if ($SttEngine -notin @("cohere", "parakeet", "gigaam", "mimo")) {
    throw "Unsupported -SttEngine '$SttEngine'. Choose cohere, parakeet, gigaam, or mimo."
}

function Refresh-Path {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $current = $env:Path
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $parts = @()
    foreach ($block in @($machine, $user, $current)) {
        if (-not $block) { continue }
        foreach ($p in ($block -split ";")) {
            $entry = $p.Trim()
            if (-not $entry) { continue }
            if ($seen.Add($entry)) { $parts += $entry }
        }
    }
    $env:Path = $parts -join ";"
}

function Step([string]$Text) {
    Write-Host ""
    Write-Host "==> $Text" -ForegroundColor Cyan
}

function Fail([string]$Text) {
    throw $Text
}

function Invoke-External {
    param(
        [Parameter(Mandatory = $true)][string]$File,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$What
    )
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) {
        Fail "$What failed (exit code $LASTEXITCODE)."
    }
}

function Get-PortableNodeDir {
    if ($env:LOCALAPPDATA) { return (Join-Path $env:LOCALAPPDATA "Programs\nodejs") }
    return (Join-Path $HOME "AppData\Local\Programs\nodejs")
}

function Find-NodePath {
    $cmd = Get-Command node -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:ProgramFiles "nodejs\node.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "nodejs\node.exe"),
        (Join-Path (Get-PortableNodeDir) "node.exe")
    )
    foreach ($p in $candidates) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    return $null
}

function Test-NodeVersion([string]$NodePath) {
    if (-not $NodePath) { return $false }
    try {
        $raw = (& $NodePath -v 2>$null).Trim().TrimStart("v")
        $ver = [version]$raw
        return ($ver -ge [version]"22.19.0")
    } catch {
        return $false
    }
}

function Get-UserEnvValue([string]$Name) {
    return [Environment]::GetEnvironmentVariable($Name, "User")
}

function Add-UserPath([string]$Dir) {
    if (-not $Dir) { return }
    $trimmed = $Dir.TrimEnd('\')
    $current = Get-UserEnvValue "Path"
    $parts = @()
    if ($current) {
        $parts = @($current -split ';' | Where-Object { $_ -and ($_.Trim().TrimEnd('\') -ine $trimmed) })
    }
    $newPath = (($parts + $trimmed) -join ';')
    try { [Environment]::SetEnvironmentVariable("Path", $newPath, "User") } catch {}
    $inProcess = @($env:Path -split ';' | Where-Object { $_.Trim().TrimEnd('\') -ieq $trimmed })
    if ($inProcess.Count -eq 0) { $env:Path = "$trimmed;$env:Path" }
}

function Get-FreeSpaceMB([string]$Path) {
    try {
        $full = [System.IO.Path]::GetFullPath($Path)
        $root = [System.IO.Path]::GetPathRoot($full)
        $drive = New-Object System.IO.DriveInfo($root)
        return [int][math]::Floor($drive.AvailableFreeSpace / 1MB)
    } catch {
        return $null
    }
}

function Assert-DiskSpace([string]$Path, [int]$RequiredMB, [string]$What) {
    if ($env:AIRDRIVE_SKIP_DISK_CHECK -eq "1") { return }
    $free = Get-FreeSpaceMB $Path
    if ($null -eq $free) {
        Write-Host "Note: could not check free disk space for $Path." -ForegroundColor DarkYellow
        return
    }
    if ($free -lt $RequiredMB) {
        Fail "Not enough free disk space for $What at $Path ($free MB free, $RequiredMB MB required). Free up space and re-run install.ps1."
    }
    Write-Host "Disk space OK for ${What}: $free MB free at $Path"
}

function Install-StagedVenv {
    param(
        [Parameter(Mandatory = $true)][string]$Uv,
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [Parameter(Mandatory = $true)][string]$RequirementsFile,
        [Parameter(Mandatory = $true)][string]$What,
        [Parameter(Mandatory = $true)][string]$Smoke
    )
    $reqHash = (Get-FileHash -Path $RequirementsFile -Algorithm SHA256).Hash.ToLower()
    $marker = Join-Path $TargetDir ".airdrive-req-hash"
    $targetPy = Join-Path $TargetDir "Scripts\python.exe"
    if ((-not $Force) -and (Test-Path $targetPy) -and (Test-Path $marker)) {
        $existingHash = (Get-Content -Path $marker -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($existingHash -and ($existingHash.Trim().ToLower() -eq $reqHash)) {
            $existingOk = $false
            try {
                & $targetPy -c $Smoke *> $null
                $existingOk = ($LASTEXITCODE -eq 0)
            } catch {
                $existingOk = $false
            }
            if ($existingOk) {
                Write-Host "$What is up to date."
                return
            }
            Write-Host "$What failed import validation; rebuilding in a staging environment." -ForegroundColor DarkYellow
        }
    }
    $parent = Split-Path -Path $TargetDir -Parent
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    $leaf = Split-Path -Path $TargetDir -Leaf
    $id = [guid]::NewGuid().ToString("N")
    $staging = Join-Path $parent ("$leaf.staging-$id")
    $backup = Join-Path $parent ("$leaf.backup-$id")
    $swapped = $false
    try {
        Invoke-External -File $Uv -Arguments @("venv", "--python", "3.12", $staging) -What "$What (uv venv)"
        $stagingPy = Join-Path $staging "Scripts\python.exe"
        if (-not (Test-Path $stagingPy)) { Fail "$What did not produce a Python executable." }
        Invoke-External -File $Uv -Arguments @(
            "pip", "install", "--python", $stagingPy, "-r", $RequirementsFile
        ) -What "installing $What dependencies"
        $smokeOk = $false
        try {
            & $stagingPy -c $Smoke *> $null
            $smokeOk = ($LASTEXITCODE -eq 0)
        } catch {
            $smokeOk = $false
        }
        if (-not $smokeOk) {
            Fail "$What failed import validation ($Smoke). Existing environment was left unchanged."
        }
        [IO.File]::WriteAllText((Join-Path $staging ".airdrive-req-hash"), "$reqHash`n", (New-Object System.Text.UTF8Encoding($false)))
        if (Test-Path $TargetDir) {
            Move-Item -Path $TargetDir -Destination $backup -Force
        }
        Move-Item -Path $staging -Destination $TargetDir -Force
        $swapped = $true
        if (Test-Path $backup) { Remove-Item -Path $backup -Recurse -Force -ErrorAction SilentlyContinue }
    } catch {
        $err = $_
        if (-not $swapped) {
            if ((Test-Path $backup) -and (-not (Test-Path $TargetDir))) {
                try { Move-Item -Path $backup -Destination $TargetDir -Force } catch {}
            }
            if (Test-Path $staging) { Remove-Item -Path $staging -Recurse -Force -ErrorAction SilentlyContinue }
        }
        throw $err
    }
}

function Stop-AirDriveServices {
    param([string]$SvcDir, [string]$SvcPy)
    $server = Join-Path $SvcDir "server.py"
    $svcPattern = "*airdrive-services*server.py*"
    $localPattern = "*" + $SvcDir + "*server.py*"
    if ((Test-Path $server) -and $SvcPy -and (Test-Path $SvcPy)) {
        $supportsStop = $false
        try {
            $serverText = Get-Content -Path $server -Raw -ErrorAction SilentlyContinue
            if ($serverText -and ($serverText -match '--stop')) { $supportsStop = $true }
        } catch {}
        if ($supportsStop) {
            $proc = $null
            try {
                $psi = New-Object System.Diagnostics.ProcessStartInfo
                $psi.FileName = $SvcPy
                $psi.Arguments = '"' + $server + '" --stop'
                $psi.UseShellExecute = $false
                $psi.CreateNoWindow = $true
                $psi.RedirectStandardOutput = $true
                $psi.RedirectStandardError = $true
                $proc = [System.Diagnostics.Process]::Start($psi)
                if ($proc) {
                    $null = $proc.StandardOutput.ReadToEndAsync()
                    $null = $proc.StandardError.ReadToEndAsync()
                    if (-not $proc.WaitForExit(10000)) {
                        try { $proc.Kill() } catch {}
                    }
                }
            } catch {
            } finally {
                if ($proc) { try { $proc.Dispose() } catch {} }
            }
        }
    }
    $pidFile = Join-Path $SvcDir "server.pid"
    if (Test-Path $pidFile) {
        try {
            $pidText = (Get-Content -Path $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
            $pidValue = 0
            if ($pidText -and [int]::TryParse($pidText.Trim(), [ref]$pidValue) -and $pidValue -gt 0) {
                $verifiedPid = $false
                try {
                    $procInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $pidValue" -ErrorAction SilentlyContinue
                    if ($procInfo -and $procInfo.CommandLine) {
                        if (($procInfo.CommandLine -like $svcPattern) -or ($procInfo.CommandLine -like $localPattern)) {
                            $verifiedPid = $true
                        }
                    }
                } catch {}
                if ($verifiedPid) { Stop-Process -Id $pidValue -Force -ErrorAction SilentlyContinue }
            }
        } catch {}
        Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue
    }
    try {
        $procs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
            $_.CommandLine -and (($_.CommandLine -like $svcPattern) -or ($_.CommandLine -like $localPattern))
        })
        foreach ($p in $procs) {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        }
    } catch {}
    Start-Sleep -Milliseconds 300
}

function Install-PortableNode {
    param([string]$Version)
    $base = "https://nodejs.org/dist/v$Version"
    $fname = "node-v$Version-win-x64.zip"
    $dest = Get-PortableNodeDir
    $parent = Split-Path -Path $dest -Parent
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    $id = [guid]::NewGuid().ToString("N")
    $tmpRoot = Join-Path $env:TEMP "airdrive-node-$id"
    $zip = Join-Path $tmpRoot $fname
    $shasums = Join-Path $tmpRoot "SHASUMS256.txt"
    $staging = Join-Path $parent "nodejs.staging-$id"
    $newDir = Join-Path $parent "nodejs.new-$id"
    $backup = Join-Path $parent "nodejs.backup-$id"
    New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
    try {
        Write-Host "Downloading Node.js $Version..."
        Invoke-WebRequest -Uri "$base/$fname" -OutFile $zip -UseBasicParsing
        try {
            Invoke-WebRequest -Uri "$base/SHASUMS256.txt" -OutFile $shasums -UseBasicParsing
        } catch {
            Fail "Could not download Node.js SHASUMS256.txt to verify the download."
        }
        $expected = $null
        foreach ($line in (Get-Content -Path $shasums)) {
            $parts = $line -split '\s+', 2
            if ($parts.Count -eq 2 -and $parts[1].Trim() -eq $fname) {
                $expected = $parts[0].Trim().ToLower()
                break
            }
        }
        if (-not $expected) { Fail "Could not find $fname in Node.js SHASUMS256.txt." }
        $actual = (Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLower()
        if ($actual -ne $expected) {
            Fail "Node.js download checksum mismatch (expected $expected, got $actual)."
        }
        Write-Host "Node.js download checksum verified (SHA256)."
        New-Item -ItemType Directory -Force -Path $staging | Out-Null
        Expand-Archive -Path $zip -DestinationPath $staging -Force
        $src = Get-ChildItem -Path $staging -Directory | Select-Object -First 1
        if (-not $src) { Fail "Node.js archive was empty." }
        Move-Item -Path $src.FullName -Destination $newDir -Force
        if (Test-Path $dest) { Move-Item -Path $dest -Destination $backup -Force }
        try {
            Move-Item -Path $newDir -Destination $dest -Force
        } catch {
            if ((Test-Path $backup) -and (-not (Test-Path $dest))) {
                try { Move-Item -Path $backup -Destination $dest -Force } catch {}
            }
            throw
        }
        if (Test-Path $backup) { Remove-Item -Path $backup -Recurse -Force -ErrorAction SilentlyContinue }
    } finally {
        Remove-Item -Path $tmpRoot, $staging, $newDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# When run via `irm ... | iex` or from a downloaded copy outside the repo, fetch
# the repository and hand off to the checked-out installer.
$repo = $PSScriptRoot
$fromCheckout = $false
if ($repo) {
    if ((Test-Path (Join-Path $repo "requirements.txt")) -and (Test-Path (Join-Path $repo "airdrive\app.py"))) {
        $fromCheckout = $true
    }
}
if (-not $fromCheckout) {
    $dest = Join-Path $HOME "AirDrive"
    $destInstaller = Join-Path $dest "install.ps1"
    Refresh-Path
    if (-not (Test-Path $destInstaller)) {
        if (Test-Path $dest) {
            $existing = @(Get-ChildItem -Force $dest -ErrorAction SilentlyContinue)
            if ($existing.Count -gt 0) {
                Fail "Destination exists but is not an AirDrive checkout: $dest"
            }
        }
        Step "Fetching AirDrive into $dest"
        $git = Get-Command git -ErrorAction SilentlyContinue
        if ($git) {
            $parent = Split-Path $dest -Parent
            if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
            & $git.Source clone --depth 1 $RepoUrl $dest
            if ($LASTEXITCODE -ne 0) {
                if (Test-Path $dest) { Remove-Item $dest -Recurse -Force -ErrorAction SilentlyContinue }
                $git = $null
            }
        }
        if (-not (Test-Path $destInstaller)) {
            $tmpZip = Join-Path $env:TEMP ("airdrive-" + [guid]::NewGuid().ToString("N") + ".zip")
            $tmpDir = Join-Path $env:TEMP ("airdrive-" + [guid]::NewGuid().ToString("N"))
            Invoke-WebRequest -Uri $ZipUrl -OutFile $tmpZip -UseBasicParsing
            Expand-Archive -Path $tmpZip -DestinationPath $tmpDir -Force
            $src = Get-ChildItem -Path $tmpDir -Directory | Select-Object -First 1
            if (-not $src) { Fail "Downloaded AirDrive archive was empty." }
            New-Item -ItemType Directory -Force -Path $dest | Out-Null
            Copy-Item -Path (Join-Path $src.FullName "*") -Destination $dest -Recurse -Force
            Remove-Item $tmpZip, $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    } elseif ($env:AIRDRIVE_UPDATE -ne "0" -and (Test-Path (Join-Path $dest ".git"))) {
        $git = Get-Command git -ErrorAction SilentlyContinue
        if ($git) {
            & $git.Source -C $dest pull --ff-only 2>$null | Out-Null
        }
    }

    $argList = @("-SttEngine", $SttEngine)
    foreach ($name in @("SkipModels", "SkipNode", "SkipShortcut", "NoPrompt", "Force", "Launch")) {
        $value = Get-Variable -Name $name -ValueOnly -ErrorAction SilentlyContinue
        if ($value) { $argList += "-$name" }
    }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $destInstaller @argList
    exit $LASTEXITCODE
}

$banner = @"
  _    _      _ ____       _
 / \  (_)  __| |  _ \ _ __(_)_   _____
/ _ \ | | / _`` | | | | '__| \ \ / / _ \
/_/ \_\|_| \__,_|_| |_| |  | |\ V /  __/
                     \_\ |_| \_/ \___|  for Windows
"@
Write-Host $banner -ForegroundColor DarkGray
Write-Host "AirDrive installer" -ForegroundColor White
Write-Host "Project folder: $repo"
Write-Host "Speech engine:  $SttEngine"

if ($env:OS -ne "Windows_NT") {
    Fail "AirDrive runs on Windows 10/11 x64. This installer is Windows-only."
}

Refresh-Path

# ----------------------------------------------------------------- disk preflight
$svcDir = Join-Path $HOME "airdrive-services"
$modelsDir = Join-Path $svcDir "models"
$repoMB = 1600
$homeMB = 1200
$nodeNeedsDownload = (-not $SkipNode) -and (-not (Test-NodeVersion (Find-NodePath)))
if ($nodeNeedsDownload) { $homeMB += 400 }
if (-not $SkipModels -and $SttEngine -ne "mimo") {
    $modelTargets = @{
        cohere = "cohere-transcribe-2.0-int8"
        parakeet = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
        gigaam = "gigaam-v4-rnnt-int8"
    }
    $modelMB = 0
    switch ($SttEngine) {
        "cohere" { $modelMB = 2600 }
        "parakeet" { $modelMB = 900 }
        "gigaam" { $modelMB = 500 }
    }
    $targetDir = Join-Path $modelsDir $modelTargets[$SttEngine]
    if (Test-Path $targetDir) {
        $existingModel = @(Get-ChildItem -Path $targetDir -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($existingModel.Count -gt 0) { $modelMB = 0 }
    }
    $homeMB += $modelMB
}
$repoRoot = $null
$homeRoot = $null
try { $repoRoot = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($repo)).TrimEnd('\').ToLowerInvariant() } catch {}
try { $homeRoot = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($HOME)).TrimEnd('\').ToLowerInvariant() } catch {}
if ($repoRoot -and ($repoRoot -eq $homeRoot)) {
    Assert-DiskSpace $repo ($repoMB + $homeMB) "AirDrive app, services and speech models"
} else {
    Assert-DiskSpace $repo $repoMB "Python/Pi runtime on the app drive"
    Assert-DiskSpace $HOME $homeMB "services and speech models"
}

# ----------------------------------------------------------------- Python / uv
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (-not $uv) {
    Step "Installing uv (Python package manager)"
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        try {
            & winget.Source install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements | Out-Host
        } catch {
            Write-Host "winget install did not complete; trying the official uv installer..."
        }
        Refresh-Path
    }
    $uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
    if (-not $uv) {
        try {
            Invoke-RestMethod -Uri "https://astral.sh/uv/install.ps1" | Invoke-Expression
        } catch {
            Fail "Could not install uv automatically. Install it from https://docs.astral.sh/uv/ and rerun install.ps1."
        }
        Refresh-Path
        $uvLocal = Join-Path $HOME ".local\bin\uv.exe"
        if (Test-Path $uvLocal) {
            $env:Path = "$(Split-Path $uvLocal -Parent);$env:Path"
            $uv = $uvLocal
        }
    }
}
if (-not $uv) {
    $uvLocal = Join-Path $HOME ".local\bin\uv.exe"
    if (Test-Path $uvLocal) { $uv = $uvLocal } else { Fail "uv is not available on PATH. Install https://docs.astral.sh/uv/ and rerun." }
}
Write-Host "uv: $uv"

Step "Ensuring Python 3.12 (uv managed)"
Invoke-External -File $uv -Arguments @("python", "install", "3.12") -What "uv python install"

# ----------------------------------------------------------------- Node.js
$node = Find-NodePath
if (-not $SkipNode) {
    if (-not (Test-NodeVersion $node)) {
        Step "Installing Node.js LTS (needs 22.19+)"
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            try {
                & winget.Source install --id OpenJS.NodeJS.LTS -e --accept-source-agreements --accept-package-agreements | Out-Host
            } catch {
                Write-Host "winget install did not complete."
            }
            Refresh-Path
        }
        $node = Find-NodePath
        if (-not (Test-NodeVersion $node)) {
            $portableErr = $null
            try {
                Install-PortableNode -Version $NodeVersion
                Add-UserPath (Get-PortableNodeDir)
                Refresh-Path
            } catch {
                $portableErr = $_.Exception.Message
                Write-Host "Portable Node.js installation failed: $portableErr" -ForegroundColor DarkYellow
            }
            $node = Find-NodePath
        }
        if (-not (Test-NodeVersion $node)) {
            if ($portableErr) {
                Fail "Node.js 22.19 or newer is required for the Pi harness. Portable install failed: $portableErr"
            }
            Fail "Node.js 22.19 or newer is required for the Pi harness. Install it from https://nodejs.org/ and rerun install.ps1."
        }
    }
    Write-Host "Node.js: $(& $node -v)"
} else {
    Write-Host "Skipping Node.js setup (-SkipNode)."
}
if (-not $node) { $node = Find-NodePath }

# ----------------------------------------------------------------- app venv
if (-not (Test-Path (Join-Path $repo "requirements.txt"))) {
    Fail "requirements.txt was not found in $repo. Run install.ps1 from the repository root."
}

$venvDir = Join-Path $repo ".venv"
$venvPy = Join-Path $venvDir "Scripts\python.exe"

Step "Setting up the AirDrive Python environment"
Install-StagedVenv -Uv $uv -TargetDir $venvDir -RequirementsFile (Join-Path $repo "requirements.txt") -What "AirDrive Python environment" -Smoke "import PySide6, httpx, sounddevice, numpy"

# ----------------------------------------------------------------- Pi runtime
$piDir = Join-Path $repo "airdrive\pi_runtime"
$piMarker = Join-Path $piDir "node_modules\@earendil-works\pi-coding-agent\package.json"
if (-not (Test-Path $piDir)) { Fail "Pi runtime folder is missing: $piDir" }

Step "Setting up the Pi coding-agent sidecar"
if ($Force -or -not (Test-Path $piMarker)) {
    if (-not $node) { Fail "Node.js is required to install the Pi runtime." }
    $npm = Join-Path (Split-Path $node -Parent) "npm.cmd"
    if (-not (Test-Path $npm)) {
        $npmCmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
        if ($npmCmd) { $npm = $npmCmd.Source } else { Fail "npm was not found next to Node.js. Reinstall Node.js 22.19+." }
    }
    Push-Location $piDir
    try {
        if (Test-Path (Join-Path $piDir "package-lock.json")) {
            Invoke-External -File $npm -Arguments @("ci", "--ignore-scripts", "--no-audit", "--no-fund") -What "npm ci"
        } else {
            Invoke-External -File $npm -Arguments @("install", "--ignore-scripts", "--no-audit", "--no-fund") -What "npm install"
        }
    } finally {
        Pop-Location
    }
}
if (-not (Test-Path $piMarker)) { Fail "Pi runtime did not install correctly." }
Write-Host "Pi runtime ready."

# ----------------------------------------------------------------- services
$svcVenv = Join-Path $svcDir ".venv"
$svcPy = Join-Path $svcVenv "Scripts\python.exe"
Step "Setting up loopback speech and model-proxy services"
New-Item -ItemType Directory -Force -Path $svcDir, $modelsDir, (Join-Path $svcDir "hf-cache") | Out-Null
Stop-AirDriveServices -SvcDir $svcDir -SvcPy $svcPy
foreach ($name in @("server.py", "requirements.txt", "download_models.py")) {
    Copy-Item -Path (Join-Path $repo "services\$name") -Destination (Join-Path $svcDir $name) -Force
}
$sileroSrc = Join-Path $repo "services\silero_vad.onnx"
$sileroDst = Join-Path $modelsDir "silero_vad.onnx"
if ((Test-Path $sileroSrc) -and ((-not (Test-Path $sileroDst)) -or $Force)) {
    Copy-Item -Path $sileroSrc -Destination $sileroDst -Force
}

Install-StagedVenv -Uv $uv -TargetDir $svcVenv -RequirementsFile (Join-Path $svcDir "requirements.txt") -What "services environment" -Smoke "import httpx, onnxruntime, sherpa_onnx, numpy"

if (-not $SkipModels -and $SttEngine -ne "mimo") {
    Step "Preparing local speech model: $SttEngine"
    $env:HF_HOME = Join-Path $svcDir "hf-cache"
    Invoke-External -File $svcPy -Arguments @(
        (Join-Path $svcDir "download_models.py"), "--model", $SttEngine, "--models-dir", $modelsDir
    ) -What "downloading local speech model"
} elseif ($SttEngine -eq "mimo") {
    Write-Host "MiMo STT uses OpenCode Go through the loopback proxy (no local model download)."
} else {
    Write-Host "Skipping model download (-SkipModels). Install one later with:"
    Write-Host "  `"$svcPy`" `"$(Join-Path $svcDir 'download_models.py')`" --model $SttEngine"
}

# ----------------------------------------------------------------- config/settings
Step "Checking AirDrive configuration"
$cfgDir = Join-Path $HOME ".config\airdrive"
New-Item -ItemType Directory -Force -Path $cfgDir | Out-Null
$cfgToml = Join-Path $cfgDir "config.toml"
if (-not (Test-Path $cfgToml)) {
    Copy-Item -Path (Join-Path $repo "config\airdrive.toml") -Destination $cfgToml -Force
    Write-Host "Created $cfgToml"
} else {
    Write-Host "Keeping existing $cfgToml"
}
$settingsPath = Join-Path $cfgDir "airdrive.json"
if (-not (Test-Path $settingsPath)) {
    $initialSettings = [ordered]@{
        orb_x = $null
        orb_y = $null
        custom_instructions = ""
        action_speed = "fast"
        voice_mode = "voice"
        talk_mode = "auto"
        confirm_mode = "yolo"
        muted = $false
        mode = "drive"
        stt_model = $SttEngine
        planner_model = "muse-ember-1.1"
        reasoning_effort = "low"
    }
    $json = $initialSettings | ConvertTo-Json -Depth 4
    [IO.File]::WriteAllText($settingsPath, $json, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Created $settingsPath (stt_model=$SttEngine)"
} else {
    Write-Host "Keeping existing $settingsPath"
}

# ----------------------------------------------------------------- API key
Step "Checking OpenCode Go API key"
$keyNames = @("OPENCODE_GO_API_KEY", "OPENAI_COMPATIBLE_API_KEY", "TYPESAFE_API_KEY")
$hasKey = $false
foreach ($name in $keyNames) {
    if ((Get-UserEnvValue $name) -or [Environment]::GetEnvironmentVariable($name, "Process")) {
        $hasKey = $true
    }
}
if ($hasKey) {
    Write-Host "OpenCode Go key found in your environment."
} elseif ($NoPrompt) {
    Write-Host "No API key found. Set OPENCODE_GO_API_KEY in your User environment, then restart AirDrive."
} else {
    Write-Host "AirDrive uses an OpenCode Go key for planning and the loopback model proxy."
    Write-Host "Local fast commands still work without a key. Leave blank to skip for now."
    try {
        $sec = Read-Host "Paste OpenCode Go API key (hidden)" -AsSecureString
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
        try {
            $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
        if ($plain -and $plain.Trim()) {
            $value = $plain.Trim()
            foreach ($name in $keyNames) {
                [Environment]::SetEnvironmentVariable($name, $value, "User")
                Set-Item -Path "Env:$name" -Value $value
            }
            Write-Host "Saved key to your User environment (value not shown or logged)."
        } else {
            Write-Host "Skipped. Set OPENCODE_GO_API_KEY later, then restart AirDrive."
        }
        $plain = $null
        $value = $null
    } catch {
        Write-Host "Could not prompt for a key here. Set OPENCODE_GO_API_KEY in your User environment and restart AirDrive."
    }
}

# ----------------------------------------------------------------- shortcut
if (-not $SkipShortcut) {
    Step "Creating the AirDrive desktop shortcut"
    try {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo "make-shortcuts.ps1")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Shortcut was not created (exit code $LASTEXITCODE)." -ForegroundColor DarkYellow
        }
    } catch {
        Write-Host "Shortcut was not created: $($_.Exception.Message)" -ForegroundColor DarkYellow
    }
} else {
    Write-Host "Skipping desktop shortcut (-SkipShortcut)."
}

# ----------------------------------------------------------------- verify
Step "Verifying the installation"
$smoke = "import sys, PySide6, httpx, websockets, sounddevice, numpy, sherpa_onnx, mss, PIL, uiautomation, winrt.windows.media.ocr; from airdrive.app import load_settings"
Push-Location $repo
try {
    & $venvPy -c $smoke
    if ($LASTEXITCODE -ne 0) { Fail "AirDrive import smoke test failed." }
} finally {
    Pop-Location
}
Write-Host "App imports OK: $(& $venvPy --version)"
if ($node) {
    & $node --check (Join-Path $repo "airdrive\pi_runtime\bridge.mjs")
    if ($LASTEXITCODE -ne 0) { Fail "Pi bridge syntax check failed." }
}
if (-not (Test-Path (Join-Path $svcDir "models\silero_vad.onnx"))) {
    Write-Host "Note: silero_vad.onnx missing; voice falls back to energy-based VAD." -ForegroundColor DarkYellow
}
Write-Host ""
Write-Host "AirDrive is ready." -ForegroundColor Green
Write-Host "  App folder:    $repo"
Write-Host "  Services:      $svcDir"
Write-Host "  Models:        $modelsDir"
Write-Host "  Settings:      $cfgDir"
Write-Host ""
Write-Host "Launch from the desktop AirDrive shortcut, or run:"
Write-Host "  powershell -NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $repo 'start-airdrive.ps1')`""

if ($Launch) {
    Step "Launching AirDrive"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $repo "start-airdrive.ps1")
}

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

if (-not $SttEngine -and $env:AIRDRIVE_STT) { $SttEngine = $env:AIRDRIVE_STT.Trim().ToLower() }
if (-not $SttEngine) { $SttEngine = "parakeet" }
if ($SttEngine -notin @("cohere", "parakeet", "gigaam", "mimo")) {
    throw "Unsupported -SttEngine '$SttEngine'. Choose cohere, parakeet, gigaam, or mimo."
}

function Refresh-Path {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @()
    foreach ($p in @($machine, $user)) { if ($p) { $parts += $p } }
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

function Find-NodePath {
    $cmd = Get-Command node -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:ProgramFiles "nodejs\node.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "nodejs\node.exe")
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
if ($Force -and (Test-Path $venvDir)) {
    Remove-Item $venvDir -Recurse -Force
}
if (-not (Test-Path $venvPy)) {
    Invoke-External -File $uv -Arguments @("venv", "--python", "3.12", $venvDir) -What "uv venv"
}
Invoke-External -File $uv -Arguments @(
    "pip", "install", "--python", $venvPy, "-r", (Join-Path $repo "requirements.txt")
) -What "installing Python dependencies"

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
$svcDir = Join-Path $HOME "airdrive-services"
$modelsDir = Join-Path $svcDir "models"
Step "Setting up loopback speech and model-proxy services"
New-Item -ItemType Directory -Force -Path $svcDir, $modelsDir, (Join-Path $svcDir "hf-cache") | Out-Null
foreach ($name in @("server.py", "requirements.txt", "download_models.py")) {
    Copy-Item -Path (Join-Path $repo "services\$name") -Destination (Join-Path $svcDir $name) -Force
}
$sileroSrc = Join-Path $repo "services\silero_vad.onnx"
$sileroDst = Join-Path $modelsDir "silero_vad.onnx"
if ((Test-Path $sileroSrc) -and ((-not (Test-Path $sileroDst)) -or $Force)) {
    Copy-Item -Path $sileroSrc -Destination $sileroDst -Force
}

$svcVenv = Join-Path $svcDir ".venv"
$svcPy = Join-Path $svcVenv "Scripts\python.exe"
if ($Force -and (Test-Path $svcVenv)) {
    Remove-Item $svcVenv -Recurse -Force
}
if (-not (Test-Path $svcPy)) {
    Invoke-External -File $uv -Arguments @("venv", "--python", "3.12", $svcVenv) -What "services uv venv"
}
Invoke-External -File $uv -Arguments @(
    "pip", "install", "--python", $svcPy, "-r", (Join-Path $svcDir "requirements.txt")
) -What "installing service dependencies"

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

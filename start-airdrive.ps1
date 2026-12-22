# AirDrive for Windows launcher.
# Loads API keys from the user's registry environment (never logs them),
# then starts the AirDrive app windowless. Local services (on-device speech
# model + OpenCode Go proxy) are started by the app itself when needed.
$ErrorActionPreference = "SilentlyContinue"
$repo = $PSScriptRoot
foreach ($n in "OPENAI_COMPATIBLE_API_KEY", "TYPESAFE_API_KEY", "OPENCODE_GO_API_KEY") {
    if (-not [Environment]::GetEnvironmentVariable($n, "Process")) {
        $v = [Environment]::GetEnvironmentVariable($n, "User")
        if ($v) { Set-Item -Path "Env:$n" -Value $v }
    }
}
$env:PYTHONPATH = $repo
$env:PYTHONUTF8 = "1"
# Hybrid-GPU laptop: mss gives a consistent ~15 fps for game control while
# WinRT/DXGI stalls for hundreds of ms under browser game load.
$env:AIRDRIVE_CAPTURE_BACKEND = "mss"
$pyw = Join-Path $repo ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pyw)) {
    Write-Host "AirDrive: Python venv missing at $pyw"
    exit 1
}
$logs = Join-Path $HOME ".airdrive"
New-Item -ItemType Directory -Force -Path $logs | Out-Null
Start-Process -FilePath $pyw -ArgumentList "-m", "airdrive.app" -WorkingDirectory $repo -WindowStyle Hidden

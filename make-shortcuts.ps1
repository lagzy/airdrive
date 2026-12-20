# Create/update the AirDrive desktop shortcut.
$ErrorActionPreference = "SilentlyContinue"
$repo = $PSScriptRoot
$desk = [Environment]::GetFolderPath('Desktop')
if (-not $desk) {
    Write-Host "Desktop folder not found; shortcut was not created."
    exit 1
}
if (-not (Test-Path $desk)) {
    New-Item -ItemType Directory -Force -Path $desk | Out-Null
}
$ws = New-Object -ComObject WScript.Shell
$lnkPath = Join-Path $desk 'AirDrive.lnk'
Remove-Item $lnkPath -ErrorAction SilentlyContinue
$lnk = $ws.CreateShortcut($lnkPath)
$lnk.TargetPath = 'powershell.exe'
$lnk.Arguments = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + (Join-Path $repo 'start-airdrive.ps1') + '"'
$lnk.WorkingDirectory = $repo
$lnk.Description = 'AirDrive - voice-first computer use'
$icon = Join-Path $repo 'assets\airdrive.ico'
if (Test-Path $icon) { $lnk.IconLocation = $icon }
$lnk.Save()
if (-not (Test-Path $lnkPath)) {
    Write-Host ("Failed to create shortcut: " + $lnkPath)
    exit 1
}
Write-Host ("shortcut: " + $lnkPath)
Get-ChildItem $desk -Filter 'AirDrive*.lnk' | Select-Object -ExpandProperty Name

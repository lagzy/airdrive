from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SHELL_SCRIPTS = ("install.sh", "start-airdrive.sh", "make-shortcuts.sh")
PS_SCRIPTS = ("install.ps1", "start-airdrive.ps1", "make-shortcuts.ps1")


def test_shell_scripts_pass_bash_syntax_check():
    if sys.platform.startswith("win"):
        pytest.skip("Windows bash may be a WSL stub; syntax is checked on Linux CI")
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is not available")
    for name in SHELL_SCRIPTS:
        proc = subprocess.run(
            [bash, "-n", str(REPO / name)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"{name}: {proc.stderr}"


def test_install_help_runs_without_side_effects():
    bash = shutil.which("bash")
    if not bash or sys.platform.startswith("win"):
        pytest.skip("install.sh targets Linux")
    proc = subprocess.run(
        [bash, str(REPO / "install.sh"), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "--skip-models" in proc.stdout
    assert "--skip-shortcut" in proc.stdout


def test_make_shortcuts_creates_launcher_and_desktop_file(tmp_path):
    bash = shutil.which("bash")
    if not bash or sys.platform.startswith("win"):
        pytest.skip("make-shortcuts.sh targets Linux")
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("make-shortcuts.sh", "start-airdrive.sh"):
        shutil.copy2(REPO / name, repo / name)
    home = tmp_path / "home"
    (home / "Desktop").mkdir(parents=True)
    config = home / ".config"
    config.mkdir()
    (config / "user-dirs.dirs").write_text(
        'XDG_DESKTOP_DIR="$HOME/Desktop"\n', encoding="utf-8"
    )
    env = {
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(config),
        "XDG_DATA_HOME": str(home / ".local/share"),
        "PATH": "/usr/bin:/bin",
    }
    proc = subprocess.run(
        [bash, str(repo / "make-shortcuts.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    launcher = home / ".local/share/applications/airdrive.desktop"
    desktop = home / "Desktop/AirDrive.desktop"
    assert launcher.is_file()
    assert desktop.is_file()
    text = launcher.read_text(encoding="utf-8")
    assert "Name=AirDrive" in text
    assert str(repo / "start-airdrive.sh") in text
    assert desktop.read_text(encoding="utf-8") == text
    assert os.access(desktop, os.X_OK)


def test_powershell_scripts_parse_under_windows_powershell():
    if not sys.platform.startswith("win"):
        pytest.skip("Windows PowerShell is only available on Windows")
    exe = shutil.which("powershell") or shutil.which("powershell.exe")
    if not exe:
        pytest.skip("powershell.exe is not available")
    command = (
        "$tokens = $null; $errors = $null; "
        "[void][System.Management.Automation.Language.Parser]::ParseFile("
        "$env:AIRDRIVE_PS_FILE, [ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Output $_.Message }; exit 1 }"
    )
    for name in PS_SCRIPTS:
        env = dict(os.environ)
        env["AIRDRIVE_PS_FILE"] = str(REPO / name)
        proc = subprocess.run(
            [exe, "-NoProfile", "-Command", command],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{name}: {proc.stdout}\n{proc.stderr}"

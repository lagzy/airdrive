"""Safe local `open` actions for AirDrive on Windows.

Adapted from OpenSky's allow-listed app/folder launcher:
  * known folders resolve through Windows Known Folders (OneDrive-safe),
  * apps resolve from fixed standard install locations or exact Start Menu
    shortcuts by name (no PATH search, no shell, no arbitrary executables),
  * web links accept only HTTP/HTTPS and mailto drafts (via airdrive.open_links).

`AirDriveExecutor` calls :func:`open_target` for both local commands and
planner-emitted `open "Name"` lines.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from airdrive.core.open_links import SCHEME, link_error

__all__ = [
    "OpenTargetError",
    "LaunchSpec",
    "open_target",
    "foreground_app_name",
    "resolve_target",
]


class OpenTargetError(RuntimeError):
    """A plain-language reason the target could not be opened."""


@dataclass(frozen=True)
class LaunchSpec:
    kind: str  # app | folder | url | draft
    label: str
    target: str


# Windows Known Folder IDs (FOLDERID_*). Fall back to the home subfolder.
_KNOWN_FOLDERS: dict[str, tuple[str, str]] = {
    "desktop": ("Desktop", "B4BFCC3A-DB2C-424C-B029-7FE99A87C641"),
    "downloads": ("Downloads", "374DE290-123F-4565-9164-39C4925E467B"),
    "documents": ("Documents", "FDD39AD0-238F-46AF-ADB4-6C85480369C7"),
    "pictures": ("Pictures", "33E28130-4E1E-4676-835A-98395C3BC3BB"),
    "videos": ("Videos", "18989B1D-99B5-455B-841C-AB7C74E4DDFC"),
    "music": ("Music", "4BD8D571-6D19-48D3-BE97-422220080E43"),
}

_FOLDER_ALIASES = {
    "my desktop": "desktop",
    "my downloads": "downloads",
    "my documents": "documents",
    "my pictures": "pictures",
    "my videos": "videos",
    "my music": "music",
    "home": "home",
}

_OFFICE_ROOTS = (
    "Microsoft Office/root/Office16/",
    "Microsoft Office/Office16/",
)


@dataclass(frozen=True)
class _AppDef:
    label: str
    exes: tuple[tuple[str, str], ...] = ()  # (env-root token, relative path)
    shell: str = ""  # ShellExecute target (URI/alias) when no exe exists
    uwp: str = ""  # PackageFamily!AppId
    lnk_names: tuple[str, ...] = ()


# Every allowed Windows app. Names are matched after the alias table below.
_APPS: dict[str, _AppDef] = {
    "chrome": _AppDef(
        "Google Chrome",
        exes=(
            ("ProgramFiles", "Google/Chrome/Application/chrome.exe"),
            ("ProgramFiles(x86)", "Google/Chrome/Application/chrome.exe"),
            ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
        ),
        lnk_names=("Google Chrome", "Chrome"),
    ),
    "edge": _AppDef(
        "Microsoft Edge",
        exes=(
            ("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
            ("ProgramFiles", "Microsoft/Edge/Application/msedge.exe"),
            ("LOCALAPPDATA", "Microsoft/Edge/Application/msedge.exe"),
        ),
        lnk_names=("Microsoft Edge", "Edge"),
    ),
    "firefox": _AppDef(
        "Mozilla Firefox",
        exes=(
            ("ProgramFiles", "Mozilla Firefox/firefox.exe"),
            ("ProgramFiles(x86)", "Mozilla Firefox/firefox.exe"),
        ),
        lnk_names=("Mozilla Firefox", "Firefox"),
    ),
    "files": _AppDef(
        "File Explorer",
        shell="explorer.exe",
        lnk_names=("File Explorer",),
    ),
    "calculator": _AppDef(
        "Calculator",
        shell="calc.exe",
        uwp="Microsoft.WindowsCalculator_8wekyb3d8bbwe!App",
        lnk_names=("Calculator",),
    ),
    "notes": _AppDef("Notepad", shell="notepad.exe", lnk_names=("Notepad",)),
    "notepad": _AppDef("Notepad", shell="notepad.exe", lnk_names=("Notepad",)),
    "textedit": _AppDef("Notepad", shell="notepad.exe", lnk_names=("Notepad",)),
    "settings": _AppDef("Settings", shell="ms-settings:", lnk_names=("Settings",)),
    "camera": _AppDef(
        "Camera",
        shell="microsoft.windows.camera:",
        lnk_names=("Camera",),
    ),
    "spotify": _AppDef(
        "Spotify",
        exes=(
            ("APPDATA", "Spotify/Spotify.exe"),
            ("LOCALAPPDATA", "Microsoft/WindowsApps/Spotify.exe"),
        ),
        lnk_names=("Spotify",),
    ),
    "slack": _AppDef(
        "Slack",
        exes=(
            ("LOCALAPPDATA", "slack/slack.exe"),
            ("ProgramFiles", "Slack/slack.exe"),
        ),
        lnk_names=("Slack",),
    ),
    "word": _AppDef(
        "Microsoft Word",
        exes=tuple(("ProgramFiles", p + "WINWORD.EXE") for p in _OFFICE_ROOTS)
        + (("ProgramFiles(x86)", _OFFICE_ROOTS[0] + "WINWORD.EXE"),),
        lnk_names=("Word", "Microsoft Word"),
    ),
    "excel": _AppDef(
        "Microsoft Excel",
        exes=tuple(("ProgramFiles", p + "EXCEL.EXE") for p in _OFFICE_ROOTS)
        + (("ProgramFiles(x86)", _OFFICE_ROOTS[0] + "EXCEL.EXE"),),
        lnk_names=("Excel", "Microsoft Excel"),
    ),
    "vscode": _AppDef(
        "Visual Studio Code",
        exes=(
            ("ProgramFiles", "Microsoft VS Code/Code.exe"),
            ("LOCALAPPDATA", "Programs/Microsoft VS Code/Code.exe"),
        ),
        lnk_names=("Visual Studio Code", "VS Code"),
    ),
    "teams": _AppDef(
        "Microsoft Teams",
        exes=(
            ("LOCALAPPDATA", "Microsoft/WindowsApps/MSTeams.exe"),
            ("ProgramFiles", "WindowsApps/MSTeams.exe"),
        ),
        uwp="MSTeams_8wekyb3d8bbwe!MSTeams",
        lnk_names=("Microsoft Teams", "Teams"),
    ),
    "whatsapp": _AppDef(
        "WhatsApp",
        uwp="5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
        lnk_names=("WhatsApp",),
    ),
    "browser": _AppDef("Default browser", shell="https://www.google.com"),
    "mail": _AppDef("Mail", shell="mailto:"),
    "music": _AppDef(
        "Spotify",
        exes=(
            ("APPDATA", "Spotify/Spotify.exe"),
            ("LOCALAPPDATA", "Microsoft/WindowsApps/Spotify.exe"),
        ),
        lnk_names=("Spotify",),
    ),
}

_ALIASES = {
    "google chrome": "chrome",
    "ms edge": "edge",
    "microsoft edge": "edge",
    "mozilla firefox": "firefox",
    "finder": "files",
    "file explorer": "files",
    "explorer": "files",
    "system settings": "settings",
    "system preferences": "settings",
    "photo booth": "camera",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "microsoft word": "word",
    "microsoft excel": "excel",
    "microsoft teams": "teams",
    "windows calculator": "calculator",
    "safari": "browser",
    "web browser": "browser",
    "default browser": "browser",
    "google": "chrome",
    "edge browser": "edge",
    "office word": "word",
    "office excel": "excel",
    "notepad++": None,  # explicitly not aliased to Notepad
}


def _norm_name(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower()).removesuffix(".app")


def _normalize_stem(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


@lru_cache(maxsize=1)
def _start_menu_index() -> dict[str, tuple[str, ...]]:
    """Map normalized shortcut name -> matching .lnk paths (bounded, exact)."""
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    ]
    found: dict[str, list[str]] = {}
    count = 0
    for root in roots:
        try:
            if not root.is_dir():
                continue
            for path in root.rglob("*.lnk"):
                count += 1
                if count > 4000:
                    break
                try:
                    key = _normalize_stem(path.stem)
                    if key:
                        found.setdefault(key, []).append(str(path))
                except OSError:
                    continue
        except OSError:
            continue
        if count > 4000:
            break
    return {k: tuple(sorted(set(v))) for k, v in found.items()}


def _start_menu_match(names: Iterable[str]) -> str | None:
    index = _start_menu_index()
    for name in names:
        key = _normalize_stem(name)
        if not key:
            continue
        hits = index.get(key)
        if hits:
            return hits[0]
    return None


def _env_roots() -> dict[str, str]:
    e = os.environ
    return {
        "ProgramFiles": e.get("ProgramFiles", r"C:\Program Files"),
        "ProgramW6432": e.get("ProgramW6432", e.get("ProgramFiles", r"C:\Program Files")),
        "ProgramFiles(x86)": e.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        "LOCALAPPDATA": e.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")),
        "APPDATA": e.get("APPDATA", str(Path.home() / "AppData" / "Roaming")),
    }


def _existing_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _find_exe(defn: _AppDef) -> str | None:
    roots = _env_roots()
    for root_key, rel in defn.exes:
        root = roots.get(root_key)
        if not root:
            continue
        try:
            candidate = Path(root) / rel
            if _existing_file(candidate):
                return str(candidate)
        except OSError:
            continue
    lnk = _start_menu_match(defn.lnk_names) if defn.lnk_names else None
    return lnk


def _package_registered(family: str) -> bool:
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = kernel32.GetPackagesByPackageFamily
        fn.argtypes = [
            ctypes.c_wchar_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_uint32
        count = ctypes.c_uint32()
        buf_len = ctypes.c_uint32()
        res = fn(family, ctypes.byref(count), None, ctypes.byref(buf_len), None)
        return int(res) == 122 and count.value > 0  # ERROR_INSUFFICIENT_BUFFER
    except Exception:
        return False


def _known_folder_path(key: str) -> Path:
    name, guid_text = _KNOWN_FOLDERS[key]
    if sys.platform == "win32":
        try:
            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", ctypes.c_ulong),
                    ("Data2", ctypes.c_ushort),
                    ("Data3", ctypes.c_ushort),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            shell32 = ctypes.WinDLL("shell32")
            ole32 = ctypes.WinDLL("ole32")
            fn = shell32.SHGetKnownFolderPath
            fn.argtypes = [ctypes.POINTER(_GUID), ctypes.c_uint32, ctypes.c_void_p,
                           ctypes.POINTER(ctypes.c_void_p)]
            fn.restype = ctypes.c_long
            g = _GUID()
            raw = uuid.UUID(guid_text).bytes_le
            ctypes.memmove(ctypes.byref(g), raw, len(raw))
            ptr = ctypes.c_void_p()
            if fn(ctypes.byref(g), 0, None, ctypes.byref(ptr)) == 0 and ptr.value:
                try:
                    return Path(ctypes.wstring_at(ptr.value))
                finally:
                    ole32.CoTaskMemFree(ptr)
        except Exception:
            pass
    return Path.home() / name


def _spawn_detached(args: list[str]) -> None:
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        )
    subprocess.Popen(args, **kwargs)


def _shell_open(target: str) -> None:
    if sys.platform == "win32":
        os.startfile(target)  # noqa: S606 - allow-listed target, ShellExecute
    else:
        _spawn_detached(["xdg-open", target])


def _folder_target(name: str) -> tuple[str, Path] | None:
    key = _FOLDER_ALIASES.get(name, name)
    if key == "home":
        return "Home", Path.home()
    if key not in _KNOWN_FOLDERS:
        return None
    return _KNOWN_FOLDERS[key][0], _known_folder_path(key)


def resolve_target(text: str) -> LaunchSpec:
    """Resolve `text` to a safe launch action without actually launching it."""
    raw = str(text or "").strip()
    if not raw:
        raise OpenTargetError("Nothing to open.")
    if len(raw) > 500:
        raise OpenTargetError("That name is too long to open.")

    # Absolute / home-relative directory paths are allowed (folders only).
    path_like = bool(
        raw.startswith(("~", ".\\", "./", "/", "\\\\"))
        or re.match(r"^[A-Za-z]:[\\/]", raw)
    )
    if path_like:
        try:
            expanded = Path(os.path.expandvars(raw)).expanduser()
            if expanded.is_dir():
                return LaunchSpec("folder", expanded.name or str(expanded), str(expanded))
            if expanded.exists():
                raise OpenTargetError("Only folders, listed apps and web links can be opened.")
        except OSError:
            pass
        raise OpenTargetError(f'No folder was found at "{raw}".')

    # Explicit URL/mailto scheme (the AirDrive open_links rules).
    if SCHEME.match(raw):
        err = link_error(raw)
        if err:
            raise OpenTargetError(err)
        scheme = raw.partition(":")[0].lower()
        return LaunchSpec("draft" if scheme == "mailto" else "url", raw, raw)

    key = _norm_name(raw)
    # "Downloads folder", "the Desktop app" and similar natural forms.
    key = re.sub(r"^(?:the|my)\s+", "", key).strip()
    key = re.sub(r"\s+(?:app|application|folder)$", "", key).strip()
    folder = _folder_target(key)
    if folder is not None:
        label, path = folder
        if not path.is_dir():
            raise OpenTargetError(f'The {label} folder could not be found.')
        return LaunchSpec("folder", label, str(path))

    app_key = _ALIASES.get(key, key)
    if app_key is None:
        app_key = ""
    defn = _APPS.get(app_key)
    if defn is not None:
        hit = _find_exe(defn)
        if hit:
            return LaunchSpec("app", defn.label, hit)
        if defn.uwp:
            family = defn.uwp.partition("!")[0]
            if _package_registered(family):
                return LaunchSpec("app", defn.label, f"uwp:{defn.uwp}")
        if defn.shell:
            if defn.shell.startswith(("http://", "https://")):
                return LaunchSpec("url", defn.label, defn.shell)
            if defn.shell.endswith(":"):
                return LaunchSpec("app", defn.label, f"shell:{defn.shell}")
            return LaunchSpec("app", defn.label, defn.shell)
        raise OpenTargetError(
            f'{defn.label} was not found in a standard Windows installation. '
            "Install it, or open the app from the Start menu and try again."
        )

    # Exact Start Menu shortcut by name: safe fallback for other installed apps.
    lnk = _start_menu_match((raw, key))
    if lnk:
        return LaunchSpec("app", Path(lnk).stem, lnk)
    raise OpenTargetError(f'I could not find an app or folder named "{raw}".')


def open_target(text: str) -> LaunchSpec:
    """Launch an allow-listed app/folder or validated URL/draft."""
    spec = resolve_target(text)
    try:
        if spec.kind in ("folder", "url", "draft"):
            _shell_open(spec.target)
        elif spec.target.startswith("uwp:"):
            app_id = spec.target[4:]
            explorer = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "explorer.exe"
            _spawn_detached([str(explorer), f"shell:AppsFolder\\{app_id}"])
        elif spec.target.startswith("shell:"):
            _shell_open(spec.target[6:])
        elif spec.target.lower().endswith(".lnk"):
            _shell_open(spec.target)
        elif spec.target.lower() in {"explorer.exe", "calc.exe", "notepad.exe", "ms-settings:",
                                    "microsoft.windows.camera:"}:
            _shell_open(spec.target)
        else:
            _spawn_detached([spec.target])
    except FileNotFoundError:
        raise OpenTargetError(f'{spec.label} could not be started (not installed).') from None
    except OSError:
        raise OpenTargetError(f"{spec.label} could not be started.") from None
    return spec


def foreground_app_name() -> str | None:
    """Lowercase process name of the foreground window (no `.exe`), or None."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return None
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, 0, pid.value)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            kernel32.QueryFullProcessImageNameW.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_wchar_p,
                ctypes.POINTER(ctypes.c_ulong),
            ]
            buf = ctypes.create_unicode_buffer(1024)
            size = ctypes.c_ulong(len(buf))
            if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                return None
            name = os.path.basename(buf.value).lower()
            return name[:-4] if name.endswith(".exe") else name
        finally:
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle(handle)
    except Exception:
        return None

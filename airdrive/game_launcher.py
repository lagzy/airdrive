"""Instant local web-game launcher for AirDrive.

Turns a game name (English or Russian, any inflected form for the catalog
names) into a direct web URL and opens it visibly as fast as possible:

  * preferred: a persistent visible Chrome/Edge CDP session (the same
    isolated browser used by ``desktop_browser``) that can also click the
    page's Play/Играть button through the DOM instead of OCR/coordinates;
  * fallback: launch a visible Chrome/Edge window on the URL, or open it in
    the default browser, and return as soon as the browser window is in the
    foreground.

Unknown game names fall back to a Google search URL. No LLM is involved.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from typing import Any

from . import open_targets

__all__ = [
    "GameLaunchError",
    "GAME_CATALOG",
    "GAME_ALIASES",
    "PLAY_SECONDS",
    "PLAY_SECONDS_TARGET",
    "START_SECONDS",
    "canonical_game",
    "is_known_game",
    "game_url",
    "search_url",
    "controller_code",
    "open_game",
    "close_game_session",
]

PLAY_SECONDS = 90.0
PLAY_SECONDS_TARGET = 120.0
START_SECONDS = 8.0


class GameLaunchError(RuntimeError):
    """A plain-language reason the game page could not be opened."""


# Canonical name -> direct URL. Only a small curated catalog; anything else
# goes through a Google search URL.
GAME_CATALOG: dict[str, str] = {
    "snake": "https://www.google.com/fbx?fbx=snake_arcade",
    "2048": "https://play2048.co/",
    "tetris": "https://tetris.com/play-tetris",
    "pong": "https://www.ponggame.org/",
    "breakout": "https://www.crazygames.com/game/atari-breakout",
    "pacman": "https://www.google.com/logos/2010/pacman10-i.html",
    "chess": "https://www.chess.com/play/computer",
    "minesweeper": "https://minesweeper.online/",
    "tic tac toe": "https://playtictactoe.org/",
    "dino": "https://chromedino.com/",
    "flappy bird": "https://flappybird.io/",
}


def _clean(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).lower().replace("ё", "е")
    s = s.replace("\u2019", "'")
    # Keep letters/digits; hyphens and punctuation become separators so
    # "пак-ман", "snake_game" and "змейка!" normalize uniformly.
    s = re.sub(r"[^0-9a-zа-я+\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# Normalized phrase -> canonical catalog key (English + Russian inflections).
GAME_ALIASES: dict[str, str] = {
    # snake / змейка
    "snake": "snake",
    "snakes": "snake",
    "snake game": "snake",
    "google snake": "snake",
    "змейка": "snake",
    "змейку": "snake",
    "змейки": "snake",
    "змейке": "snake",
    "змейкой": "snake",
    "змейкою": "snake",
    "змея": "snake",
    "змею": "snake",
    "змеи": "snake",
    "змеей": "snake",
    "змей": "snake",
    # 2048
    "2048": "2048",
    "2048 game": "2048",
    "игра 2048": "2048",
    # tetris / тетрис
    "tetris": "tetris",
    "тетрис": "tetris",
    "тетриса": "tetris",
    "тетрису": "tetris",
    "тетрисом": "tetris",
    "тетрисе": "tetris",
    # pong / понг
    "pong": "pong",
    "понг": "pong",
    "понга": "pong",
    "понгу": "pong",
    # breakout / arkanoid / арканоид
    "breakout": "breakout",
    "arkanoid": "breakout",
    "арканоид": "breakout",
    "арканоида": "breakout",
    "арканоиду": "breakout",
    # pacman / пакман
    "pacman": "pacman",
    "pac man": "pacman",
    "пакман": "pacman",
    "пакмена": "pacman",
    "пакману": "pacman",
    # chess / шахматы
    "chess": "chess",
    "шахматы": "chess",
    "шахмат": "chess",
    "шахматам": "chess",
    # minesweeper / сапер
    "minesweeper": "minesweeper",
    "mine sweeper": "minesweeper",
    "сапер": "minesweeper",
    "сапера": "minesweeper",
    "минное поле": "minesweeper",
    # tic tac toe / крестики-нолики
    "tic tac toe": "tic tac toe",
    "tictactoe": "tic tac toe",
    "крестики нолики": "tic tac toe",
    "крестики ноликов": "tic tac toe",
    # dino
    "dino": "dino",
    "chrome dino": "dino",
    "динозаврик": "dino",
    "динозавр": "dino",
    "динозавра": "dino",
    # flappy bird
    "flappy bird": "flappy bird",
    "flappy": "flappy bird",
    "флаппи": "flappy bird",
    "флаппи берд": "flappy bird",
}

# Words stripped from the outside of a game name. Internal words ("of" in
# "call of duty") are left alone unless the whole phrase is a known alias.
# Connector/verb/browser words dropped wherever they appear in a game phrase,
# so compound requests such as "открой браузер и запусти игру змейка" and
# "open browser and start snake game" normalize to the game name. "of" stays
# excluded so unknown titles like "call of duty" keep their internal words.
_ANYWHERE_FILLERS = frozenset(
    {
        "and", "then", "browser", "web", "online", "game", "games",
        "start", "open", "launch", "play", "please", "in", "on", "google",
        "chrome",
        "и", "да", "браузер", "браузере", "браузера", "браузеру", "браузером",
        "в", "во", "на", "игра", "игру", "игры", "игре", "игрой", "игрушку",
        "играть", "онлайн", "гугл", "гугле", "пожалуйста", "давай",
        "открой", "открыть", "открывай", "запусти", "запустить", "запускай",
        "включи", "включай", "поиграй", "играй", "сыграй", "поиграем",
        "сыграем", "можно", "можешь", "эй", "аирдрайв", "airdrive",
    }
)

_LEAD_FILLERS = frozenset(
    {
        "the", "a", "an", "game", "games", "web", "online", "browser",
        "in", "on", "of", "play", "open", "launch", "start", "google",
        "chrome", "please", "let", "s", "lets", "to", "for", "me", "my",
        "в", "во", "на", "игра", "игру", "игры", "игре", "игрой", "игрушку",
        "браузере", "браузер", "онлайн", "гугле", "гугл", "пожалуйста",
        "давай", "открой", "открыть", "запусти", "запустить", "играй",
        "поиграй", "сыграй", "играть", "можно", "можешь", "эй", "аирдрайв",
    }
)
_TRAIL_FILLERS = frozenset(
    {
        "the", "a", "an", "game", "games", "web", "online", "browser",
        "in", "on", "of", "google", "chrome", "please",
        "игра", "игру", "игры", "игре", "игрой", "играть", "браузере",
        "браузер", "онлайн", "гугле", "пожалуйста", "в", "во", "на",
    }
)


def canonical_game(game: Any) -> str:
    """Normalize a game name to its catalog key, or a cleaned fallback name."""
    s = _clean(game)
    if not s:
        return ""
    if s in GAME_ALIASES:
        return GAME_ALIASES[s]
    if s in GAME_CATALOG:
        return s
    toks = [t for t in s.split() if t not in _ANYWHERE_FILLERS]
    if not toks:
        return ""
    name = " ".join(toks)
    if name in GAME_ALIASES:
        return GAME_ALIASES[name]
    if name in GAME_CATALOG:
        return name
    while toks and toks[0] in _LEAD_FILLERS:
        toks.pop(0)
    while toks and toks[-1] in _TRAIL_FILLERS:
        toks.pop()
    name = " ".join(toks)
    if name in GAME_ALIASES:
        return GAME_ALIASES[name]
    if name in GAME_CATALOG:
        return name
    return name


def is_known_game(game: Any) -> bool:
    return canonical_game(game) in GAME_CATALOG


def search_url(game: Any) -> str:
    from urllib.parse import quote_plus

    name = canonical_game(game)
    query = f"{name} game play online" if name else "play free online games"
    return "https://www.google.com/search?q=" + quote_plus(query)


def game_url(game: Any) -> str:
    """Direct URL for a catalog game, else a Google search URL fallback."""
    name = canonical_game(game)
    hit = GAME_CATALOG.get(name)
    if hit:
        return hit
    return search_url(name)


def controller_code(
    game: str,
    *,
    target_score: int | None = None,
    seconds: float | None = None,
    start_only: bool = False,
) -> str:
    """Controller source for ControllerAPI.play_game (AST-validated runner)."""
    name = canonical_game(game) or str(game or "").strip()
    if seconds is None:
        if start_only:
            seconds = START_SECONDS
        elif target_score is not None:
            seconds = PLAY_SECONDS_TARGET
        else:
            seconds = PLAY_SECONDS
    if start_only:
        # Keep polling until the page renders its Play/Start button (or the
        # game is already running), so a fast plain Chrome launch can defer
        # the click to this controller instead of waiting on a cold CDP open.
        wait_s = max(0.8, min(float(seconds), START_SECONDS))
        call_args = [f"game={name!r}", f"seconds={float(seconds)!r}", "start_only=True"]
        return (
            "def run(api):\n"
            f"    deadline = api.elapsed_s + {wait_s!r}\n"
            "    result = 'no play button'\n"
            "    while api.elapsed_s < deadline and not api.stop_requested:\n"
            f"        result = api.play_game({', '.join(call_args)})\n"
            "        if result in ('clicked play', 'already playing'):\n"
            "            return result\n"
            "        api.sleep(140)\n"
            "    return result\n"
        )
    args = [f"game={name!r}"]
    if target_score is not None:
        args.append(f"target_score={int(target_score)!r}")
    args.append(f"seconds={float(seconds)!r}")
    args.append("start_only=False")
    return f"def run(api):\n    return api.play_game({', '.join(args)})\n"


# ------------------------------------------------------------------ visible CDP session
_SESSION_LOCK = threading.RLock()
_SESSION: Any = None


def _get_session() -> Any:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            from .core.browser import BrowserSession

            _SESSION = BrowserSession(
                headless=False,
                launch_timeout=10.0,
                cdp_timeout=4.0,
                nav_timeout=8.0,
                action_timeout=4.0,
                close_timeout=2.0,
            )
        return _SESSION


def close_game_session() -> None:
    """Close the persistent visible game browser (engine teardown)."""
    global _SESSION
    with _SESSION_LOCK:
        sess = _SESSION
        _SESSION = None
    if sess is not None:
        try:
            sess.close()
        except Exception:
            pass


def _bring_to_front(sess: Any) -> None:
    """Ask Chrome/Edge to raise its page window via CDP (best-effort)."""
    try:
        lock = getattr(sess, "_lock", None)
        if lock is not None:
            with lock:
                conn = getattr(sess, "_page_conn", None)
                if conn is not None and not getattr(conn, "_closed", False):
                    conn.send("Page.bringToFront", {}, timeout=1.0)
        else:
            conn = getattr(sess, "_page_conn", None)
            if conn is not None and not getattr(conn, "_closed", False):
                conn.send("Page.bringToFront", {}, timeout=1.0)
    except Exception:
        pass


_PLAY_LABELS = frozenset(
    {
        "play",
        "play now",
        "play game",
        "start",
        "start game",
        "start playing",
        "играть",
        "играть сейчас",
        "начать",
        "начать игру",
        "игра",
        "старт",
    }
)
_PLAY_RE = re.compile(
    r"^(?:play|start|играть|начать|старт)(?:\s+(?:now|game|the game|игру|сейчас))?$"
)


def find_play_button(elements: Any) -> dict[str, Any] | None:
    """Pick the page's Play/Играть button from a browser DOM snapshot."""
    if not isinstance(elements, list):
        return None
    fallback: dict[str, Any] | None = None
    for el in elements:
        if not isinstance(el, dict) or el.get("disabled"):
            continue
        parts = [
            str(el.get(key) or "")
            for key in ("text", "value", "label", "aria_label", "title", "name")
        ]
        text = _clean(" ".join(parts))
        if not text:
            continue
        if text in _PLAY_LABELS or _PLAY_RE.fullmatch(text):
            if str(el.get("tag") or "").lower() in ("button", "a", "input"):
                return el
            if fallback is None:
                fallback = el
    return fallback


def _session_open(url: str, *, click_play: bool, reuse: bool) -> dict[str, Any]:
    with _SESSION_LOCK:
        sess = _get_session()
        reused = False
        snap: dict[str, Any] | None = None
        running = bool(getattr(sess, "running", False))
        if reuse and running:
            try:
                status = sess.status()
            except Exception:
                status = {}
            if str(status.get("url") or "") == url:
                reused = True
        if not reused:
            snap = sess.open(url, include_image=False)
        else:
            snap = None
        _bring_to_front(sess)
        _activate_browser_window()
        play_clicked = False
        title = str((snap or {}).get("title") or "")
        if click_play:
            if snap is None:
                try:
                    snap = sess.observe(include_image=False)
                except Exception:
                    snap = None
            button = find_play_button((snap or {}).get("elements"))
            deadline = time.monotonic() + 1.2
            while button is None and time.monotonic() < deadline:
                time.sleep(0.12)
                try:
                    snap = sess.observe(include_image=False)
                except Exception:
                    break
                title = str((snap or {}).get("title") or title)
                button = find_play_button((snap or {}).get("elements"))
            if button is not None:
                try:
                    sess.click(ref=str(button.get("ref")), include_image=False)
                    play_clicked = True
                except Exception:
                    play_clicked = False
        fg = open_targets.foreground_app_name()
        return {
            "ok": True,
            "backend": "cdp",
            "browser": "chrome",
            "play_clicked": play_clicked,
            "reused": reused,
            "foreground": _is_browser(fg),
            "title": title,
        }


# ------------------------------------------------------------------ plain launch fallback
_BROWSER_MARKERS = (
    "chrome",
    "chromium",
    "msedge",
    "edge",
    "firefox",
    "brave",
    "opera",
    "vivaldi",
    "browser",
)


def _is_browser(name: Any) -> bool:
    n = str(name or "").lower()
    return any(marker in n for marker in _BROWSER_MARKERS)


def _resolve_browser_exe() -> tuple[str, str] | None:
    for name in ("chrome", "edge"):
        try:
            spec = open_targets.resolve_target(name)
        except Exception:
            continue
        target = str(getattr(spec, "target", "") or "")
        if (
            getattr(spec, "kind", "") == "app"
            and target
            and not target.startswith(("uwp:", "shell:"))
            and not target.lower().endswith(".lnk")
        ):
            return name, target
    try:
        from .core.browser import find_browser_executable

        exe = find_browser_executable()
        if exe:
            return ("edge" if "edge" in exe.lower() else "chrome", exe)
    except Exception:
        pass
    return None


def _spawn_visible(args: list[str]) -> None:
    kwargs: dict[str, Any] = {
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
    elif sys.platform.startswith("linux"):
        kwargs["start_new_session"] = True
    subprocess.Popen(args, **kwargs)  # noqa: S603 - allow-listed local browser exe


def _activate_browser_window() -> bool:
    """Maximize and foreground the active Chrome/Edge/Firefox window on Windows.

    Chrome ignores ``--start-maximized`` when forwarding a URL to an already
    running instance (and can restore a half-screen window), and sending a tab
    to an existing window does not reliably raise it. This uses Win32 directly
    so the game page is full-screen and foreground for screenshots/input.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.DWORD),
        ]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        user32.IsIconic.argtypes = [wintypes.HWND]
        user32.IsIconic.restype = wintypes.BOOL
        user32.IsZoomed.argtypes = [wintypes.HWND]
        user32.IsZoomed.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.BringWindowToTop.argtypes = [wintypes.HWND]
        user32.BringWindowToTop.restype = wintypes.BOOL
        user32.GetWindowRect.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.RECT),
        ]
        user32.GetWindowRect.restype = wintypes.BOOL
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD, wintypes.BOOL, wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD,
            wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        hints = ("chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe")

        def exe_of(hwnd: Any) -> str:
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if not pid.value:
                return ""
            proc = kernel32.OpenProcess(0x1000, False, pid.value)
            if not proc:
                return ""
            try:
                buf = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(1024)
                if kernel32.QueryFullProcessImageNameW(proc, 0, buf, ctypes.byref(size)):
                    return buf.value.lower()
                return ""
            finally:
                kernel32.CloseHandle(proc)

        try:
            fg_hwnd = user32.GetForegroundWindow()
        except Exception:
            fg_hwnd = None
        found: list[tuple[int, int, Any]] = []
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL

        def callback(hwnd: Any, _lparam: Any) -> bool:
            try:
                if not user32.IsWindowVisible(hwnd):
                    return True
                if user32.GetWindowTextLengthW(hwnd) <= 0:
                    return True
                exe = exe_of(hwnd)
                if not any(exe.endswith(h) for h in hints):
                    return True
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                area = max(0, rect.right - rect.left) * max(0, rect.bottom - rect.top)
                found.append((1 if hwnd == fg_hwnd else 0, area, hwnd))
            except Exception:
                pass
            return True

        user32.EnumWindows(enum_proc(callback), 0)
        if not found:
            return False
        found.sort(reverse=True)
        hwnd = found[0][2]
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        if not user32.IsZoomed(hwnd):
            user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


def _wait_browser_foreground(before: Any, wait_s: float) -> tuple[bool, str]:
    started = time.monotonic()
    deadline = started + max(0.0, float(wait_s))
    latest = ""
    last_activate = -1e9
    while True:
        now = time.monotonic()
        try:
            fg = str(open_targets.foreground_app_name() or "")
        except Exception:
            fg = ""
        latest = fg
        if _is_browser(fg):
            if not before or str(before) != fg or now - started >= 0.12:
                _activate_browser_window()
                try:
                    fg2 = str(open_targets.foreground_app_name() or "")
                except Exception:
                    fg2 = ""
                return True, (fg2 if _is_browser(fg2) else fg)
        # Existing Chrome may receive the URL without taking foreground:
        # raise/maximize its window ourselves instead of waiting out wait_s.
        if now - last_activate >= 0.12:
            last_activate = now
            if _activate_browser_window():
                try:
                    fg2 = str(open_targets.foreground_app_name() or "")
                except Exception:
                    fg2 = ""
                if _is_browser(fg2):
                    return True, fg2
        if now >= deadline:
            return False, latest
        time.sleep(0.04)


def _visible_launch(url: str, *, wait_s: float) -> dict[str, Any]:
    try:
        before = open_targets.foreground_app_name()
    except Exception:
        before = ""
    resolved = _resolve_browser_exe()
    if resolved is not None:
        name, exe = resolved
        # No --new-window: with an existing Chrome this opens a tab in the
        # current window instead of restoring a stale half-screen geometry.
        _spawn_visible([exe, "--start-maximized", url])
        backend = "browser"
        browser = name
    else:
        try:
            open_targets.open_target(url)
        except Exception as exc:
            raise GameLaunchError(f"Could not open the browser: {exc}") from None
        backend = "default"
        browser = "default"
    foreground, fg_name = _wait_browser_foreground(before, wait_s)
    return {
        "ok": True,
        "backend": backend,
        "browser": browser,
        "play_clicked": False,
        "reused": False,
        "foreground": foreground,
        "foreground_app": fg_name,
        "title": "",
    }


def _session_matches(url: str) -> bool:
    """True when the persistent visible session already shows ``url``."""
    with _SESSION_LOCK:
        sess = _SESSION
        if sess is None or not bool(getattr(sess, "running", False)):
            return False
        try:
            return str(sess.status().get("url") or "") == url
        except Exception:
            return False


def open_game(
    game: Any,
    *,
    click_play: bool = False,
    reuse: bool = False,
    wait_s: float = 5.0,
    allow_session: bool = True,
    prefer_session: bool = True,
) -> dict[str, Any]:
    """Open (or reuse) the visible page for ``game`` as fast as possible.

    Tries the persistent visible CDP browser first (DOM click for Play when
    requested), then falls back to a visible Chrome/Edge window or the
    default browser. Raises :class:`GameLaunchError` only if every path fails.
    ``prefer_session=False`` skips a cold CDP launch and uses the fast plain
    browser launch unless the persistent session already shows this game
    (used by autopilot play, whose controller waits for the page itself).
    """
    canonical = canonical_game(game) or str(game or "").strip()
    if not canonical:
        raise GameLaunchError("No game was named.")
    url = game_url(canonical)
    errors: list[str] = []
    use_session = allow_session and (prefer_session or _session_matches(url))
    if use_session:
        try:
            result = _session_open(url, click_play=click_play, reuse=reuse or not prefer_session)
            result.update({"game": canonical, "url": url})
            return result
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    try:
        result = _visible_launch(url, wait_s=wait_s)
        result.update({"game": canonical, "url": url})
        if errors:
            result["session_error"] = errors[-1]
        return result
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        raise GameLaunchError(
            f"Could not open {canonical}: " + "; ".join(errors[-2:])
        ) from None

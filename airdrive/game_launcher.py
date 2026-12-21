"""Instant local web-game launcher for AirDrive.

Turns a game name (English or Russian, any inflected form for the catalog
names) into a direct web URL and opens it visibly as fast as possible:

  * primary: a persistent visible, maximized Chrome/Edge CDP session (the
    same isolated browser used by ``desktop_browser``) that can also click
    the page's Play/Играть button through the DOM instead of OCR/coordinates;
  * fallback: open the URL in the default browser through ``open_targets``
    and report foreground honestly.

Unknown game names fall back to a Google search URL. No LLM is involved.
"""
from __future__ import annotations

import re
import threading
import time
import unicodedata
from typing import Any

from . import open_targets

__all__ = [
    "GameLaunchError",
    "GAME_CATALOG",
    "GAME_ALIASES",
    "canonical_game",
    "is_known_game",
    "game_url",
    "search_url",
    "get_shared_session",
    "prewarm_session",
    "open_game",
    "close_game_session",
]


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
    "doom": "https://silentspacemarine.com/",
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
    # doom (browser Wasm shareware)
    "doom": "doom",
    "дум": "doom",
    "дума": "doom",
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


# ------------------------------------------------------------------ visible CDP session
_SESSION_LOCK = threading.RLock()
_SESSION: Any = None


def _new_session() -> Any:
    from .core.browser import BrowserSession

    return BrowserSession(
        headless=False,
        maximized=True,
        launch_timeout=10.0,
        cdp_timeout=4.0,
        nav_timeout=8.0,
        action_timeout=4.0,
        close_timeout=2.0,
    )


def _get_session() -> Any:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            _SESSION = _new_session()
        return _SESSION


def get_shared_session() -> Any:
    """Return the module-wide visible game browser session (lazily created)."""
    return _get_session()


def prewarm_session() -> bool:
    """Create and launch the shared visible game session if not running."""
    try:
        sess = get_shared_session()
        ensure = getattr(sess, "ensure_launched", None)
        if callable(ensure):
            ensure()
        else:
            open_fn = getattr(sess, "open", None)
            if callable(open_fn) and not bool(getattr(sess, "running", False)):
                open_fn(None)
        return bool(getattr(sess, "running", False))
    except Exception:
        return False


def _discard_session(expected: Any = None) -> None:
    """Close and forget the singleton session (used before a fresh retry)."""
    global _SESSION
    with _SESSION_LOCK:
        sess = _SESSION
        if expected is not None and sess is not expected:
            return
        _SESSION = None
    if sess is not None:
        try:
            sess.close()
        except Exception:
            pass


def close_game_session() -> None:
    """Close the persistent visible game browser (engine teardown)."""
    _discard_session()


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


def _focus_session(sess: Any) -> bool:
    """Bring the session's own browser window to the foreground (verified)."""
    ok = False
    method = getattr(sess, "bring_to_front", None)
    if callable(method):
        try:
            ok = bool(method())
        except Exception:
            ok = False
    _bring_to_front(sess)
    return ok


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
            ensure = getattr(sess, "ensure_launched", None)
            if callable(ensure):
                ensure()
            _focus_session(sess)
            snap = sess.open(url, include_image=False)
        else:
            snap = None
        foreground = _focus_session(sess)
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
        return {
            "ok": True,
            "backend": "cdp",
            "browser": "chrome",
            "play_clicked": play_clicked,
            "reused": reused,
            "foreground": foreground,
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


def _fallback_open(url: str, *, wait_s: float) -> dict[str, Any]:
    """Open the URL via the OS default browser and report foreground honestly."""
    try:
        open_targets.open_target(url)
    except Exception as exc:
        raise GameLaunchError(f"Could not open the browser: {exc}") from None
    deadline = time.monotonic() + max(0.0, float(wait_s))
    fg_name = ""
    foreground = False
    while True:
        try:
            fg_name = str(open_targets.foreground_app_name() or "")
        except Exception:
            fg_name = ""
        foreground = _is_browser(fg_name)
        if foreground or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return {
        "ok": True,
        "backend": "default",
        "browser": "default",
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
        for attempt in range(2):
            try:
                result = _session_open(
                    url,
                    click_play=click_play,
                    reuse=(reuse or not prefer_session) and attempt == 0,
                )
                result.update({"game": canonical, "url": url})
                return result
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                # Drop the failed session so the next attempt starts fresh and
                # a fallback never leaves a broken singleton behind.
                _discard_session()
                if attempt == 0:
                    # A failed session launch gets one clean retry with a fresh
                    # browser process before falling back to the OS browser.
                    continue
                break
    try:
        result = _fallback_open(url, wait_s=wait_s)
        result.update({"game": canonical, "url": url})
        if errors:
            result["session_error"] = errors[-1]
        return result
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        raise GameLaunchError(
            f"Could not open {canonical}: " + "; ".join(errors[-2:])
        ) from None

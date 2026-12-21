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
    "GAME_HINTS",
    "game_hints",
    "canonical_game",
    "is_known_game",
    "game_url",
    "search_url",
    "session_matches",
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


# Manual/control hints for a few catalog games where the bindings or UI flow
# differ from common defaults. These are manual facts (keys, buttons, goal
# screens) only — never routes, coordinates, colors or solvers. Unknown games
# get no hint and the agent discovers controls from the screen/menus.
GAME_HINTS: dict[str, str] = {
    "pacman": (
        "Controls/UI: click the game canvas once if arrow keys are ignored; steer with arrow keys "
        "(WASD is not player 1). Input is buffered: send the direction key on EVERY cell entry even if it matches "
        "the previous direction, and only turn at junctions/cell centres. 3 lives; eating a frightened ghost hides "
        "Pac-Man/that ghost for ~1s (freeze, not death); death shows an animation/black frame then READY; the red "
        "GAME OVER screen is frozen and keyboard cannot restart it — Doodle redirects to Google Search after game "
        "over, so navigate directly back to the Doodle URL (Ctrl+L, type URL, Enter, or desktop_browser navigate) "
        "and avoid searching. Level clear = maze flashes (alternate wall colors) then the next-level READY screen. "
        "Visual facts: black background; maze is a regular cell grid (58 cols x 17 rows incl. outer walls/tunnel); "
        "the blue maze-outline bbox maps to the grid: cell centers = bbox_min + ((col+0.5)*bbox_w/58, "
        "(row+0.5)*bbox_h/17), so no peak-hunting needed; "
        "walls are blue plus static colored letter walls red/green/yellow; dots and blinking power pellets are "
        "peach (pellets larger); Pac-Man is yellow (ignore the static yellow ring on wall cells); track ALL four "
        "ghosts red/pink/cyan/orange, frightened ghosts blue, flashing white/blue, eyes white+blue; HUD/READY/score "
        "text is pale lavender-white, GAME OVER is red. Fast loop: crop masks to the maze ROI and reduce them to the "
        "17x58 grid with api.mask_grid (one vectorized call per color) instead of full-frame components every frame; "
        "aim for >=15 fps and send a key on every cell transition. MANDATORY: call api.maze_step(player_cell, "
        "dot_cells, ghost_cells, wall_grid, power=pellet_cells) on cell entries for safe routing/ghost avoidance; do "
        "not hand-write per-frame BFS/ghost prediction, and use api.mask_grid for the color->grid reduction instead of "
        "Python per-cell loops (those run at ~2 fps and fail). mask_grid(..., threshold=0.0) returns fractions "
        "[row][col]; dots only cover a few pixels (~0.01-0.05 of a cell), so threshold them yourself (>0.01); a 0.1 "
        "threshold misses dots. Expected walkable cells ~320 (outer walls/tunnel included): if >400 raise the wall "
        "threshold/fix colors, if <200 lower it. maze_step points are (x,y)=(col,row); blocked is [row][col]; convert "
        "res['step'] - player_cell to ArrowRight/Left/Down/Up and press it on EVERY cell entry."
    ),
    "pong": (
        "Controls/UI: the black game canvas is the playfield inside the page — get it via "
        "pf=api.find_playfield(frame) (or largest dark region inside; never use page-wide/full-width regions). "
        "Click the '(1) ONE PLAYER' button on it to start (Enter/arrows may not start the menu — use "
        "api.click_text/OCR; never guess coordinates). After ONE PLAYER, choose MOUSE (or keyboard), then choose "
        "EASY if a difficulty/control menu appears via api.click_text/OCR; do not click repeatedly on the menu. "
        "Verified single-player facts: you control the RIGHT paddle (J) near the canvas right edge; the LEFT paddle "
        "is the AI near the left edge; scoreboard left = AI, right = you; score digits are at the top INSIDE the "
        "black canvas. Ignore page header/nav text and numbers such as 'Pong Game' / '30 Pong' / ads — never OCR "
        "score or winner from full-page/full-width regions. Mouse control uses api.move (NOT api.click) INSIDE the "
        "canvas at the right paddle's x/y (P pauses; Esc returns to menu). Ball = the SMALL MOVING blob: "
        "center-line dashes/score digits/paddles are static or tall — use two frames or api.diff/motion (or exclude "
        "the center column) to reject static dashes/glyphs, track by continuity/velocity, and never pick the "
        "largest square blob without checking motion. A match ends at 10 points: the WIN overlay appears on the "
        "RIGHT side for a player win, LEFT side for an AI win (left = AI; e.g. live 10-1 loss). Do not wait for "
        "score digits (stylized score OCR may be unreadable): check the canvas/center for a WIN/PLAY AGAIN overlay "
        "about every ~1s independent of score parsing; if an overlay appears decide immediately from its side/score "
        "or visible_text — call api.finish('Match won', success=True) only for a right/player win, and "
        "api.finish('Match lost', success=False) immediately for a left/AI win. If PLAY AGAIN appears after a loss, "
        "only replay if time remains; otherwise finish the loss immediately and report the real result. Never claim "
        "a win on a loss overlay. Track the ball and align your paddle each rally; do not keep moving/clicking after "
        "an overlay."
    ),
    "doom": (
        "Controls/UI: the launcher normally clicks the 'Play Solo' button automatically when the page opens — "
        "if the status says opened_play_clicked or the Doom menu/canvas is already showing, do NOT click Play Solo "
        "again. Wait ~0.8s for the canvas, then press Escape, wait ~150ms, Return (New Game), Return (Episode 1), "
        "and on the skill menu choose the EASIEST skill 'I'm Too Young To Die' (Up/Down/Return; if an 'ARE YOU SURE?' "
        "warning appears you picked a hard skill — press N and choose the easiest), then wait ~1s and verify the HUD "
        "bar appears. Click canvas center once if needed to focus; keyboard works without pointer lock. Verified keys: "
        "W/S or Up/Down move, A/D strafe, O/P turn left/right (~0.8s ~= 90 deg), mouse X also "
        "turns (keep mouse Y at 0 — Y moves forward/back), Shift run, Space or LMB fire (hold "
        ">=80ms), E use/open doors/exit switch/respawn, Tab automap, Esc menu. HUD bottom bar: "
        "red digits show ammo (left), health %, armor. Fire in short bursts only when a target/motion is in front; "
        "ammo is limited. Health 0% + red-tinted view = dead -> E respawns. Exit switch: gray wall panel with a red "
        "bar at top, green bar below and a vertical lever on the right; face it close and press E. Level cleared = "
        "beige intermission screen ('HANGAR FINISHED', HUD bar gone). During gameplay NEVER call full-frame OCR each "
        "loop (seconds per call): do 0.45-0.6s Shift+W bursts; after each burst compute api.diff(prev,cur,"
        "region=(350,150,900,430))['changed_fraction'] (center/upper ROI excludes HUD and weapon). If it is <0.10 for "
        "2 consecutive bursts you are blocked (moving frames are usually 0.15-0.8; weapon bob alone is 0.02-0.06): "
        "release keys, press 'e' 120ms (doors/switch/open), wait 500ms, hold 'p' 800ms (~90deg right), wait 150ms, "
        "continue. Use wall-following, NOT timer-based turns. Press 'e' at doors/blocked walls/switches; health 0% or "
        "uniform red death overlay = dead (brown/red walls are NOT death) -> press 'e' to respawn; fire 'space' 100ms "
        "when an enemy/red/green blob or high motion is in the center ROI (short bursts; conserve ammo); detect clear "
        "when the bottom red HUD strip disappears and screen turns bright/beige (small OCR crop can confirm 'FINISHED'); "
        "small cropped OCR only at milestones; aim for >=10-20 fps loop. Never pass ' ' or key= to api.press — use "
        "'space' positionally."
    ),
}


def game_hints(game: Any) -> str:
    """Return manual/control hints for a known catalog game, or ''."""
    key = canonical_game(game)
    return GAME_HINTS.get(key, "")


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
        "play solo",
        "play alone",
        "play single player",
        "solo",
        "single player",
        "single-player",
        "1 player",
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
    r"^(?:play|start|играть|начать|старт)(?:\s+(?:now|game|the game|solo|alone|"
    r"single(?:\s+player)?|1\s+player|игру|сейчас))?$"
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


def session_matches(url: str) -> bool:
    """Public check: the shared game browser is already open on ``url``."""
    return _session_matches(str(url or ""))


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

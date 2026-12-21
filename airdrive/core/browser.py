"""Isolated ephemeral browser control over the Chrome DevTools Protocol (CDP).

The browser tool launches a fresh local Chrome/Edge process with a throwaway
user-data-dir, drives it through ``websockets.sync.client`` + loopback HTTP,
and removes the profile and process when closed.  It is deliberately narrow:

* only ``http``/``https`` URLs and ``about:blank`` may be opened; local paths
  and ``file:``/``javascript:``/``chrome:``/``data:`` URLs are refused;
* downloads are denied, popups are closed, and file choosers are intercepted;
* the user's normal browser profile is never used or read;
* every operation has a strict timeout and errors never include the profile
  path or DevTools endpoint.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect as ws_connect

LAUNCH_TIMEOUT_S = 15.0
CDP_TIMEOUT_S = 5.0
ACTION_TIMEOUT_S = 4.0
NAV_TIMEOUT_S = 10.0
SCREENSHOT_TIMEOUT_S = 6.0
CLOSE_TIMEOUT_S = 5.0
VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 800
MAX_URL_CHARS = 2048
MAX_ELEMENTS = 60
MAX_TEXT_CHARS = 1400
MAX_IMAGE_BYTES = 16 * 1024 * 1024

_ABOUT_BLANK = "about:blank"
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class BrowserError(RuntimeError):
    """A model-visible browser failure with a safe (path-free) message."""


def validate_url(url: Any, *, allowed_blank: bool = True) -> str:
    """Validate and return a browser URL.

    Only ``http://`` and ``https://`` URLs are accepted, plus exactly
    ``about:blank`` when ``allowed_blank`` is true.  Local paths, relative
    URLs, embedded credentials, control characters and every other scheme
    (``file:``, ``javascript:``, ``chrome:``, ``data:``, ...) are rejected.
    """
    if not isinstance(url, str):
        raise BrowserError("URL must be a string.")
    text = url.strip()
    if not text:
        raise BrowserError("URL is required.")
    if len(text) > MAX_URL_CHARS:
        raise BrowserError(f"URL is too long ({MAX_URL_CHARS} characters max).")
    if _CONTROL_RE.search(text) or any(ch.isspace() for ch in text):
        raise BrowserError("URL must not contain whitespace or control characters.")
    lowered = text.lower()
    if lowered == _ABOUT_BLANK:
        if not allowed_blank:
            raise BrowserError("about:blank is not allowed here.")
        return _ABOUT_BLANK
    if lowered.startswith("about:") or lowered.startswith("javascript:") or lowered.startswith("data:"):
        raise BrowserError("Only http/https URLs and about:blank are allowed.")
    if "\\" in text:
        raise BrowserError("Only http/https URLs and about:blank are allowed.")
    try:
        parts = urlsplit(text)
    except ValueError:
        raise BrowserError("That is not a valid URL.") from None
    scheme = parts.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise BrowserError("Only http/https URLs and about:blank are allowed.")
    if not parts.netloc or not parts.hostname:
        raise BrowserError("URL needs a host name (for example https://example.com).")
    if parts.username is not None or parts.password is not None:
        raise BrowserError("URLs with embedded credentials are not allowed.")
    try:
        port = parts.port
    except ValueError:
        raise BrowserError("URL has an invalid port.") from None
    if port is not None and not (0 < port < 65536):
        raise BrowserError("URL has an invalid port.")
    if "@" in parts.netloc:
        raise BrowserError("URLs with embedded credentials are not allowed.")
    return text


def _browser_candidates() -> list[Path | str]:
    """Known Chrome/Edge executables in preference order (no shell lookup)."""
    override = str(os.environ.get("AIRDRIVE_BROWSER_EXE") or "").strip()
    out: list[Path | str] = []
    if override:
        out.append(Path(override))
    if sys.platform == "win32":
        roots = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        rels = [
            "Google/Chrome/Application/chrome.exe",
            "Microsoft/Edge/Application/msedge.exe",
        ]
        for rel in rels:
            for root in roots:
                if root:
                    out.append(Path(root) / rel)
    elif sys.platform == "darwin":
        out.extend(
            [
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                "/Applications/Chromium.app/Contents/MacOS/Chromium",
            ]
        )
    else:
        import shutil as _shutil

        for name in (
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
        ):
            hit = _shutil.which(name)
            if hit:
                out.append(hit)
    return out


def find_browser_executable() -> str | None:
    """Return a local Chrome/Edge/Chromium executable path, or None."""
    for cand in _browser_candidates():
        try:
            if isinstance(cand, Path):
                if cand.is_file():
                    return str(cand)
            else:
                if Path(cand).is_file():
                    return str(cand)
        except OSError:
            continue
    return None


def launch_args(
    executable: str,
    profile_dir: Path | str,
    *,
    headless: bool = False,
    extra_args: list[str] | None = None,
    maximized: bool = False,
) -> list[str]:
    """Build the isolated browser command line (used by tests)."""
    args = [
        str(executable),
        "--remote-debugging-port=0",
        f"--user-data-dir={Path(profile_dir)}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-extensions",
        "--disable-default-apps",
        "--disable-component-update",
        "--disable-translate",
        "--disable-features=Translate,TranslateUI,MediaRouter",
    ]
    if maximized and not headless:
        args.append("--start-maximized")
    else:
        args.append(f"--window-size={VIEWPORT_WIDTH},{VIEWPORT_HEIGHT}")
    if headless:
        args.append("--headless=new")
    if extra_args:
        args.extend(str(a) for a in extra_args if str(a).strip())
    args.append(_ABOUT_BLANK)
    return args


def choose_main_hwnd(candidates: Any, pid: int | None) -> int | None:
    """Pick the main visible top-level window hwnd belonging to ``pid``.

    ``candidates`` is an iterable of dicts with ``hwnd``, ``pid``,
    ``visible``, ``title_len`` and ``area`` keys. Only windows owned by
    ``pid`` are eligible; the largest titled visible window wins.
    """
    try:
        want = int(pid or 0)
    except (TypeError, ValueError):
        return None
    if want <= 0 or not candidates:
        return None
    best: tuple[int, int] | None = None
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        try:
            if int(cand.get("pid") or 0) != want:
                continue
            hwnd = int(cand.get("hwnd") or 0)
            if hwnd <= 0:
                continue
            if not cand.get("visible", True):
                continue
            if int(cand.get("title_len") or 0) <= 0:
                continue
            area = int(cand.get("area") or 0)
        except (TypeError, ValueError):
            continue
        key = (area, hwnd)
        if best is None or key > best:
            best = key
    return best[1] if best is not None else None


# ---------------------------------------------------------------------------
# CDP plumbing


class _CDPConnection:
    """One synchronous CDP websocket with strict per-command timeouts."""

    def __init__(self, url: str, *, timeout: float, on_event: Any, max_size: int = MAX_IMAGE_BYTES):
        # Disable websockets' client-side ping keepalive: an idle CDP socket
        # can be quiet for minutes while a controller runs, and a missed pong
        # makes the library fail the connection with a 1011 timeout traceback
        # from its background thread. A closed socket is detected lazily and
        # reconnected on the next open/bring_to_front instead.
        self._ws = ws_connect(
            url,
            proxy=None,
            open_timeout=timeout,
            close_timeout=min(1.0, timeout),
            max_size=max_size,
            ping_interval=None,
            ping_timeout=None,
        )
        self._timeout = timeout
        self._on_event = on_event
        self._id = 0
        self._events: list[tuple[str, dict[str, Any]]] = []
        self._closed = False
        self._ws_closed = False
        self._safe_url = "loopback CDP"

    def is_open(self) -> bool:
        """Whether the websocket still looks usable without touching it."""
        if self._closed:
            return False
        state = getattr(self._ws, "state", None)
        if state is not None:
            try:
                from websockets.protocol import State

                return state is State.OPEN
            except Exception:
                pass
        return True

    def _close_quietly(self) -> None:
        self._closed = True
        if self._ws_closed:
            return
        self._ws_closed = True
        ws = getattr(self, "_ws", None)
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def send(self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
        if self._closed:
            raise BrowserError("Browser connection is closed.")
        self._id += 1
        req_id = self._id
        wait = float(self._timeout if timeout is None else timeout)
        deadline = time.monotonic() + max(0.05, wait)
        try:
            payload = {"id": req_id, "method": method}
            if params:
                payload["params"] = params
            self._ws.send(json.dumps(payload))
        except (ConnectionClosed, WebSocketException, OSError):
            self._closed = True
            raise BrowserError("Browser connection closed.") from None
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BrowserError(f"Browser timed out during {method}.")
            try:
                raw = self._ws.recv(timeout=remaining)
            except TimeoutError:
                raise BrowserError(f"Browser timed out during {method}.") from None
            except (ConnectionClosed, WebSocketException, OSError):
                self._closed = True
                raise BrowserError("Browser connection closed.") from None
            try:
                msg = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8", "replace"))
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            if "id" in msg:
                if msg.get("id") != req_id:
                    continue
                err = msg.get("error")
                if isinstance(err, dict):
                    message = str(err.get("message") or "CDP error")
                    message = re.sub(r"ws://\S+", "ws://<loopback>", message)
                    message = re.sub(r"[A-Za-z]:\\[^\s\"']+", "<path>", message)
                    message = re.sub(r"/(?:Users|home|tmp|var|etc)/[^\s\"']+", "<path>", message)
                    message = message[:200]
                    raise BrowserError(f"Browser command failed: {message}")
                result = msg.get("result")
                return result if isinstance(result, dict) else {}
            method_name = msg.get("method")
            if isinstance(method_name, str):
                params_obj = msg.get("params")
                params_dict = params_obj if isinstance(params_obj, dict) else {}
                self._events.append((method_name, params_dict))
                if len(self._events) > 400:
                    del self._events[:200]
                try:
                    self._on_event(method_name, params_dict)
                except Exception:
                    pass

    def poll_events(self, timeout: float = 0.0) -> None:
        """Read currently available events without sending a command."""
        if self._closed:
            return
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            remaining = max(0.001, deadline - time.monotonic())
            try:
                raw = self._ws.recv(timeout=remaining)
            except TimeoutError:
                return
            except (ConnectionClosed, WebSocketException, OSError):
                self._closed = True
                return
            try:
                msg = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8", "replace"))
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            method_name = msg.get("method")
            if isinstance(method_name, str):
                params_obj = msg.get("params")
                params_dict = params_obj if isinstance(params_obj, dict) else {}
                self._events.append((method_name, params_dict))
                try:
                    self._on_event(method_name, params_dict)
                except Exception:
                    pass
            if time.monotonic() >= deadline:
                return

    def discard_events(self, method: str | None = None) -> None:
        if method is None:
            self._events.clear()
        else:
            self._events = [e for e in self._events if e[0] != method]

    def wait_event(self, methods: tuple[str, ...] | str, *, timeout: float, predicate: Any = None) -> dict[str, Any] | None:
        wanted = (methods,) if isinstance(methods, str) else tuple(methods)
        deadline = time.monotonic() + max(0.05, timeout)
        while True:
            for idx, (method_name, params) in enumerate(self._events):
                if method_name in wanted and (predicate is None or predicate(method_name, params)):
                    del self._events[idx]
                    return {"method": method_name, "params": params}
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                raw = self._ws.recv(timeout=remaining)
            except TimeoutError:
                return None
            except (ConnectionClosed, WebSocketException, OSError):
                self._closed = True
                raise BrowserError("Browser connection closed.") from None
            try:
                msg = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8", "replace"))
            except Exception:
                continue
            if not isinstance(msg, dict):
                continue
            method_name = msg.get("method")
            if isinstance(method_name, str):
                params_obj = msg.get("params")
                params_dict = params_obj if isinstance(params_obj, dict) else {}
                self._events.append((method_name, params_dict))
                try:
                    self._on_event(method_name, params_dict)
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Page snapshot / ref helpers (injected into Runtime.evaluate)

_JS_HELPERS = r"""
function __clean(v, n) {
  return String(v == null ? "" : v).replace(/\s+/g, " ").trim().slice(0, n);
}
function __cssEscape(v) {
  if (window.CSS && typeof window.CSS.escape === "function") return window.CSS.escape(String(v));
  return String(v).replace(/[^a-zA-Z0-9_-]/g, function (c) { return "\\" + c; });
}
function __uniqueSelector(el) {
  try {
    if (el.id) {
      var byId = "#" + __cssEscape(el.id);
      if (document.querySelectorAll(byId).length === 1) return byId;
    }
  } catch (e) {}
  var attrs = ["data-testid", "data-test-id", "data-cy", "name", "aria-label", "href"];
  for (var i = 0; i < attrs.length; i++) {
    var a = attrs[i];
    var v = el.getAttribute(a);
    if (v && v.length <= 120) {
      var escaped = v.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
      var sel = el.tagName.toLowerCase() + "[" + a + '="' + escaped + '"]';
      try {
        if (document.querySelectorAll(sel).length === 1) return sel;
      } catch (e) {}
    }
  }
  var parts = [];
  var node = el;
  while (node && node.nodeType === 1 && node !== document.documentElement) {
    var tag = node.tagName.toLowerCase();
    var idx = 1;
    var sib = node.previousElementSibling;
    while (sib) {
      if (sib.tagName === node.tagName) idx++;
      sib = sib.previousElementSibling;
    }
    parts.unshift(tag + ":nth-of-type(" + idx + ")");
    node = node.parentElement;
    if (node && node.nodeType === 1 && node.id) {
      try {
        var psel = "#" + __cssEscape(node.id);
        if (document.querySelectorAll(psel).length === 1) {
          parts.unshift(psel);
          break;
        }
      } catch (e) {}
    }
    if (node === document.documentElement) {
      parts.unshift("html");
      break;
    }
  }
  if (!parts.length) return "html";
  var full = parts.join(" > ");
  try {
    if (document.querySelectorAll(full).length === 1) return full;
  } catch (e) {}
  return full;
}
function __typeOf(el) {
  var tag = el.tagName.toLowerCase();
  if (tag === "input") return (el.getAttribute("type") || "text").toLowerCase();
  if (tag === "textarea") return "textarea";
  if (tag === "select") return "select";
  if (tag === "button") return "button";
  if (tag === "a") return "link";
  var role = el.getAttribute("role");
  if (role) return role.toLowerCase();
  if (el.isContentEditable) return "editable";
  return tag;
}
function __labelOf(el) {
  var text = __clean(el.innerText || el.textContent || "", 120);
  if (text) return text;
  return __clean(
    el.getAttribute("aria-label") || el.getAttribute("title") || el.getAttribute("placeholder") || el.getAttribute("name") || "",
    120
  );
}
function __valueOf(el) {
  var tag = el.tagName.toLowerCase();
  var t = __typeOf(el);
  if (t === "password") return "";
  if (t === "checkbox" || t === "radio") return el.checked ? "checked" : "unchecked";
  if (tag === "input" || tag === "textarea" || tag === "select") return __clean(el.value, 80);
  return "";
}
function __visibleRect(el) {
  var st = null;
  try { st = window.getComputedStyle(el); } catch (e) {}
  if (st && (st.display === "none" || st.visibility === "hidden" || st.visibility === "collapse")) return null;
  var r = el.getBoundingClientRect();
  var vw = window.innerWidth || 0;
  var vh = window.innerHeight || 0;
  var left = Math.max(0, r.left);
  var top = Math.max(0, r.top);
  var right = Math.min(vw, r.right);
  var bottom = Math.min(vh, r.bottom);
  if (right - left < 2 || bottom - top < 2) return null;
  var cx = Math.min(Math.max(r.left + r.width / 2, left + 1), right - 1);
  var cy = Math.min(Math.max(r.top + r.height / 2, top + 1), bottom - 1);
  return {
    x: Math.round(left * 10) / 10,
    y: Math.round(top * 10) / 10,
    w: Math.round((right - left) * 10) / 10,
    h: Math.round((bottom - top) * 10) / 10,
    cx: Math.round(cx * 10) / 10,
    cy: Math.round(cy * 10) / 10,
    vw: vw,
    vh: vh
  };
}
function __editable(el) {
  var tag = el.tagName.toLowerCase();
  if (el.disabled) return false;
  if (tag === "textarea") return !el.readOnly;
  if (tag === "input") {
    var t = (el.getAttribute("type") || "text").toLowerCase();
    var nonText = ["checkbox", "radio", "button", "submit", "reset", "file", "image", "range", "color", "hidden"];
    return nonText.indexOf(t) < 0 && !el.readOnly;
  }
  return Boolean(el.isContentEditable);
}
"""

_SNAPSHOT_JS = r"""
(function () {
  var token = __TOKEN__;
  try { window.__airdriveRefToken = token; } catch (e) {}
  __HELPERS__
  var selector = 'a[href], button, input:not([type="hidden"]), select, textarea, ' +
    '[role="button"], [role="link"], [role="textbox"], [role="searchbox"], [role="checkbox"], ' +
    '[role="radio"], [role="tab"], [role="menuitem"], [role="combobox"], ' +
    '[contenteditable=""], [contenteditable="true"], [onclick], [tabindex]:not([tabindex="-1"])';
  var nodes = [];
  try { nodes = Array.prototype.slice.call(document.querySelectorAll(selector)); } catch (e) { nodes = []; }
  var seen = new Set();
  var elements = [];
  for (var i = 0; i < nodes.length && elements.length < __MAX_ELEMENTS__; i++) {
    var el = nodes[i];
    if (!el || seen.has(el)) continue;
    seen.add(el);
    var box = __visibleRect(el);
    if (!box) continue;
    var sel = __uniqueSelector(el);
    var dup = false;
    for (var j = 0; j < elements.length; j++) {
      if (elements[j].selector === sel) { dup = true; break; }
    }
    if (dup) continue;
    elements.push({
      selector: sel,
      tag: el.tagName.toLowerCase(),
      type: __typeOf(el),
      text: __labelOf(el),
      value: __valueOf(el),
      disabled: Boolean(el.disabled || el.getAttribute("aria-disabled") === "true"),
      x: box.x,
      y: box.y,
      w: box.w,
      h: box.h,
      cx: box.cx,
      cy: box.cy
    });
  }
  var bodyText = "";
  try { bodyText = document.body ? String(document.body.innerText || "") : ""; } catch (e) {}
  return {
    token: token,
    title: __clean(document.title, 200),
    url: String(location.href),
    ready: String(document.readyState),
    viewport: { w: window.innerWidth || 0, h: window.innerHeight || 0 },
    text: __clean(bodyText, __MAX_TEXT__),
    elements: elements
  };
})()
"""

_VALIDATE_JS = r"""
(function () {
  var expected = __EXPECTED__;
  __HELPERS__
  if (window.__airdriveRefToken !== expected.token) {
    return { ok: false, stale: true, why: "page changed since observe" };
  }
  var list = null;
  try { list = document.querySelectorAll(expected.selector); } catch (e) {
    return { ok: false, stale: true, why: "selector could not be resolved" };
  }
  if (!list || list.length !== 1) {
    return { ok: false, stale: true, why: "element is no longer uniquely present" };
  }
  var el = list[0];
  if (el.tagName.toLowerCase() !== expected.tag || __typeOf(el) !== expected.type) {
    return { ok: false, stale: true, why: "element type changed" };
  }
  if (__labelOf(el) !== expected.text) {
    return { ok: false, stale: true, why: "element label changed" };
  }
  var box = __visibleRect(el);
  if (!box) {
    return { ok: false, stale: true, why: "element is not visible in the viewport" };
  }
  var disabled = Boolean(el.disabled || el.getAttribute("aria-disabled") === "true");
  return {
    ok: true,
    tag: el.tagName.toLowerCase(),
    type: __typeOf(el),
    text: __labelOf(el),
    disabled: disabled,
    editable: __editable(el),
    x: box.x,
    y: box.y,
    w: box.w,
    h: box.h,
    cx: box.cx,
    cy: box.cy,
    vw: box.vw,
    vh: box.vh
  };
})()
"""

_FOCUS_JS = r"""
(function () {
  var expected = __EXPECTED__;
  var el = null;
  try {
    var list = document.querySelectorAll(expected.selector);
    if (!list || list.length !== 1) return false;
    el = list[0];
  } catch (e) { return false; }
  if (document.activeElement !== el && !(el.contains(document.activeElement))) return false;
  try {
    if (typeof el.setSelectionRange === "function" && typeof el.value === "string") {
      el.setSelectionRange(el.value.length, el.value.length);
    } else if (el.isContentEditable) {
      var range = document.createRange();
      range.selectNodeContents(el);
      range.collapse(false);
      var sel = window.getSelection();
      if (sel) { sel.removeAllRanges(); sel.addRange(range); }
    }
  } catch (e) {}
  return true;
})()
"""


def _js_snapshot(token: str) -> str:
    expr = _SNAPSHOT_JS.replace("__TOKEN__", json.dumps(token, ensure_ascii=True))
    expr = expr.replace("__HELPERS__", _JS_HELPERS)
    expr = expr.replace("__MAX_ELEMENTS__", str(MAX_ELEMENTS))
    expr = expr.replace("__MAX_TEXT__", str(MAX_TEXT_CHARS))
    return expr


def _js_validate(record: dict[str, Any]) -> str:
    expected = {
        "token": record.get("token"),
        "selector": record.get("selector"),
        "tag": record.get("tag"),
        "type": record.get("type"),
        "text": record.get("text"),
    }
    expr = _VALIDATE_JS.replace("__EXPECTED__", json.dumps(expected, ensure_ascii=True))
    expr = expr.replace("__HELPERS__", _JS_HELPERS)
    return expr


def _js_focus(record: dict[str, Any]) -> str:
    expected = {"selector": record.get("selector")}
    expr = _FOCUS_JS.replace("__EXPECTED__", json.dumps(expected, ensure_ascii=True))
    return expr


# ---------------------------------------------------------------------------
# Browser session


class BrowserSession:
    """One isolated ephemeral browser session driven via CDP (thread-safe)."""

    def __init__(
        self,
        *,
        headless: bool = False,
        maximized: bool = False,
        executable: str | None = None,
        launch_timeout: float = LAUNCH_TIMEOUT_S,
        cdp_timeout: float = CDP_TIMEOUT_S,
        action_timeout: float = ACTION_TIMEOUT_S,
        nav_timeout: float = NAV_TIMEOUT_S,
        screenshot_timeout: float = SCREENSHOT_TIMEOUT_S,
        close_timeout: float = CLOSE_TIMEOUT_S,
        screenshot_quality: int = 72,
    ):
        self._headless = bool(headless)
        self._maximized = bool(maximized)
        self._executable = executable
        self._launch_timeout = max(1.0, float(launch_timeout))
        self._cdp_timeout = max(0.5, float(cdp_timeout))
        self._action_timeout = max(0.5, float(action_timeout))
        self._nav_timeout = max(1.0, float(nav_timeout))
        self._screenshot_timeout = max(1.0, float(screenshot_timeout))
        self._close_timeout = max(1.0, float(close_timeout))
        self._quality = max(20, min(95, int(screenshot_quality)))
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._profile_dir: Path | None = None
        self._browser_name = "browser"
        self._port = 0
        self._browser_path = ""
        self._browser_conn: _CDPConnection | None = None
        self._page_conn: _CDPConnection | None = None
        self._page_target_id = ""
        self._main_loader_id = ""
        self._closed = False
        self._generation = 0
        self._snapshot_seq = 0
        self._snapshot_token: str | None = None
        self._active_refs: dict[str, dict[str, Any]] = {}
        self._selector_refs: dict[str, str] = {}
        self._ref_seq = 0
        self._last_url = ""
        self._last_title = ""
        self._queue_close_targets: list[str] = []
        self._dialog_pending = False
        self._blocked_url: str | None = None
        self._blocked_navigation_count = 0
        self._popups_closed = 0
        self.closed_popups = 0  # public counter (tests/diagnostics; no secrets)

    # ---------------- lifecycle ----------------

    @staticmethod
    def _conn_open(conn: Any) -> bool:
        if conn is None:
            return False
        checker = getattr(conn, "is_open", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:
                return False
        return not bool(getattr(conn, "_closed", False))

    @property
    def running(self) -> bool:
        with self._lock:
            return bool(
                not self._closed
                and self._proc is not None
                and self._proc.poll() is None
                and self._conn_open(self._page_conn)
            )

    @property
    def pid(self) -> int | None:
        """OS process id of the launched browser, or None when not running."""
        with self._lock:
            proc = self._proc
            if proc is None:
                return None
            try:
                if proc.poll() is not None:
                    return None
                return int(proc.pid)
            except Exception:
                return None

    def ensure_launched(self) -> dict[str, Any]:
        """Launch the browser if needed and return its status (no navigation)."""
        with self._lock:
            self._closed = False
            self._ensure_alive_locked()
            return self.status()

    def bring_to_front(self) -> bool:
        """Maximize and foreground this session's own browser window.

        Targets only the launched browser PID and verifies that the window is
        the actual foreground window afterwards. If an idle CDP connection was
        closed while the browser process kept running, reconnect first so
        follow-up calls see a live session.
        """
        with self._lock:
            pid = self.pid
            if not pid:
                return False
            if not self._alive_locked():
                self._reconnect_locked()
            try:
                return bool(_win32_bring_to_front(int(pid)))
            except Exception:
                return False

    def open(self, url: str | None = None, *, include_image: bool = True) -> dict[str, Any]:
        """Launch the isolated browser if needed and optionally navigate."""
        target: str | None = None
        if url is not None:
            target = validate_url(url)
        with self._lock:
            self._closed = False
            self._ensure_alive_locked()
            try:
                if target is not None:
                    current = self._current_url_quick()
                    if target != _ABOUT_BLANK or current != _ABOUT_BLANK:
                        self._navigate_locked(target)
                self._enforce_locked()
                snap = self._observe_locked(include_image=include_image)
            except BrowserError as exc:
                if not self._is_closed_error(exc) or not self._reconnect_locked():
                    raise
                if target is not None:
                    current = self._current_url_quick()
                    if target != _ABOUT_BLANK or current != _ABOUT_BLANK:
                        self._navigate_locked(target)
                self._enforce_locked()
                snap = self._observe_locked(include_image=include_image)
            snap["summary"] = "Opened isolated browser" + (f" at {target}" if target else "")
            return snap

    def navigate(self, url: str, *, include_image: bool = True) -> dict[str, Any]:
        target = validate_url(url)
        with self._lock:
            self._require_running_locked()
            self._navigate_locked(target)
            self._enforce_locked()
            snap = self._observe_locked(include_image=include_image)
            snap["summary"] = f"Navigated to {target}"
            return snap

    def observe(self, *, include_image: bool = True) -> dict[str, Any]:
        with self._lock:
            self._require_running_locked()
            self._enforce_locked()
            snap = self._observe_locked(include_image=include_image)
            snap["summary"] = ""
            return snap

    def screenshot(self, *, include_image: bool = True) -> dict[str, Any]:
        with self._lock:
            self._require_running_locked()
            self._enforce_locked()
            snap = self._observe_locked(include_image=True)
            snap["summary"] = "Captured page screenshot"
            return snap

    def click(
        self,
        *,
        ref: str | None = None,
        x: Any = None,
        y: Any = None,
        include_image: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_running_locked()
            self._enforce_locked()
            if ref:
                rec, target = self._resolve_ref_locked(ref)
                if rec.get("disabled"):
                    raise BrowserError(f"Element {rec['ref']} is disabled.")
                cx, cy = target["cx"], target["cy"]
                label = rec.get("text") or rec.get("type") or rec.get("tag") or ""
                summary = f"Clicked [{rec['ref']}] {rec.get('type') or 'element'} {_short(label, 60)!r} at ({cx:.0f},{cy:.0f})"
            else:
                if x is None or y is None:
                    raise BrowserError("click needs a ref or both x and y.")
                cx, cy = self._coord(cx=x, cy=y)
                summary = f"Clicked at ({cx:.0f},{cy:.0f})"
            self._click_locked(float(cx), float(cy))
            self._settle_after_action_locked()
            self._enforce_locked()
            snap = self._observe_locked(include_image=include_image)
            snap["summary"] = summary
            return snap

    def type_text(self, ref: str, text: str, *, include_image: bool = True) -> dict[str, Any]:
        if not isinstance(text, str) or not text:
            raise BrowserError("text is required.")
        if len(text) > 2000:
            raise BrowserError("Text is too long (2000 characters max). Split it into smaller calls.")
        if any((ord(ch) < 32 and ch not in "\n\r\t") or ord(ch) == 127 for ch in text):
            raise BrowserError("Text must not contain control characters.")
        if not ref:
            raise BrowserError("type_text needs a ref from observe.")
        with self._lock:
            self._require_running_locked()
            self._enforce_locked()
            rec, target = self._resolve_ref_locked(ref)
            if rec.get("disabled"):
                raise BrowserError(f"Element {rec['ref']} is disabled.")
            if not target.get("editable"):
                raise BrowserError(f"Element {rec['ref']} is not an editable text field.")
            self._click_locked(float(target["cx"]), float(target["cy"]))
            self._settle_short_locked(0.06)
            focused = self._eval_value_locked(_js_focus(rec), timeout=self._action_timeout)
            if focused is not True:
                raise BrowserError(f"Could not focus {rec['ref']} before typing; nothing was typed.")
            self._page_conn.send(
                "Input.insertText",
                {"text": text},
                timeout=self._action_timeout,
            )
            self._settle_short_locked(0.08)
            self._enforce_locked()
            snap = self._observe_locked(include_image=include_image)
            label = rec.get("text") or rec.get("type") or "field"
            snap["summary"] = f"Typed {len(text)} character{'s' if len(text) != 1 else ''} into [{rec['ref']}] {_short(label, 60)!r}"
            return snap

    def key(self, keys: str, *, include_image: bool = True) -> dict[str, Any]:
        spec = parse_key_spec(keys)
        with self._lock:
            self._require_running_locked()
            self._enforce_locked()
            self._dispatch_key_locked(spec)
            self._settle_short_locked(0.1)
            self._enforce_locked()
            snap = self._observe_locked(include_image=include_image)
            snap["summary"] = f"Pressed {spec['display']}"
            return snap

    def scroll(
        self,
        *,
        dy: Any = None,
        pages: Any = None,
        include_image: bool = True,
    ) -> dict[str, Any]:
        if dy is None and pages is None:
            raise BrowserError("scroll needs dy (pixels) or pages.")
        if dy is not None and pages is not None:
            raise BrowserError("Provide either dy or pages, not both.")
        with self._lock:
            self._require_running_locked()
            self._enforce_locked()
            vw, vh = self._viewport_locked()
            if dy is not None:
                try:
                    total = float(dy)
                except (TypeError, ValueError):
                    raise BrowserError("dy must be a number.") from None
                if not (total == total) or total in (float("inf"), float("-inf")):
                    raise BrowserError("dy must be finite.")
                if abs(total) > 10000:
                    raise BrowserError("dy is too large (max 10000 pixels per call).")
            else:
                try:
                    page_count = float(pages)
                except (TypeError, ValueError):
                    raise BrowserError("pages must be a number.") from None
                if not (page_count == page_count) or page_count in (float("inf"), float("-inf")):
                    raise BrowserError("pages must be finite.")
                if abs(page_count) > 10:
                    raise BrowserError("pages is too large (max 10 pages per call).")
                total = page_count * max(100.0, vh * 0.85)
            x = round(vw / 2.0, 1)
            y = round(vh / 2.0, 1)
            self._page_conn.send(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseWheel",
                    "x": x,
                    "y": y,
                    "deltaX": 0.0,
                    "deltaY": float(total),
                },
                timeout=self._action_timeout,
            )
            self._settle_short_locked(0.16)
            self._enforce_locked()
            snap = self._observe_locked(include_image=include_image)
            if dy is not None:
                snap["summary"] = f"Scrolled {total:+.0f} px vertically"
            else:
                snap["summary"] = f"Scrolled {float(pages):+g} page(s) vertically"
            return snap

    def peek_ref(self, ref: Any) -> dict[str, Any] | None:
        """Return metadata for a live ref without touching the page."""
        if not isinstance(ref, str):
            return None
        key = ref.strip().lower()
        with self._lock:
            if self._snapshot_token is None:
                return None
            rec = self._active_refs.get(key)
            if not rec or rec.get("token") != self._snapshot_token:
                return None
            return {
                "ref": rec.get("ref"),
                "tag": rec.get("tag"),
                "type": rec.get("type"),
                "text": rec.get("text"),
                "disabled": bool(rec.get("disabled")),
            }

    def status(self) -> dict[str, Any]:
        with self._lock:
            if not self._alive_locked() and self._proc is not None:
                proc = self._proc
                try:
                    alive_proc = proc.poll() is None
                except Exception:
                    alive_proc = False
                if alive_proc:
                    self._reconnect_locked()
            running = self._alive_locked()
            if not running and self._proc is not None:
                self._cleanup_locked(keep_profile=False)
            out = {
                "running": bool(running),
                "browser": self._browser_name if running else "",
                "url": self._last_url if running else "",
                "title": self._last_title if running else "",
                "elements": len(self._active_refs) if running else 0,
                "popups_closed": int(self._popups_closed),
            }
            return out

    def close(self) -> None:
        with self._lock:
            self._cleanup_locked(keep_profile=False)

    def __enter__(self) -> "BrowserSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ---------------- internals: launch / connect ----------------

    def _alive_locked(self) -> bool:
        return bool(
            not self._closed
            and self._proc is not None
            and self._proc.poll() is None
            and self._conn_open(self._browser_conn)
            and self._conn_open(self._page_conn)
        )

    @staticmethod
    def _is_closed_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return "connection closed" in text or "connection is closed" in text

    def _ensure_alive_locked(self) -> None:
        """Reconnect to a running browser, or cleanly launch a new one."""
        if self._alive_locked():
            return
        if self._reconnect_locked():
            return
        if self._proc is not None:
            self._cleanup_locked(keep_profile=False)
        self._launch_locked()

    def _reconnect_locked(self) -> bool:
        """Reconnect CDP sockets to an already-running browser process.

        Keeps the existing window/page instead of relaunching after an idle
        websocket drop. Returns False when the process/endpoint is gone.
        """
        proc = self._proc
        if proc is None:
            return False
        try:
            if proc.poll() is not None:
                return False
        except Exception:
            return False
        port = int(self._port or 0)
        if not (0 < port < 65536):
            return False
        browser_path = str(self._browser_path or "")
        if not browser_path and self._profile_dir is not None:
            try:
                lines = [
                    ln.strip()
                    for ln in (self._profile_dir / "DevToolsActivePort")
                    .read_text(encoding="utf-8", errors="replace")
                    .splitlines()
                ]
                if (
                    len(lines) >= 2
                    and lines[0].isdigit()
                    and int(lines[0]) == port
                    and lines[1].startswith("/devtools/browser/")
                ):
                    browser_path = lines[1]
            except OSError:
                browser_path = ""
        if not browser_path:
            return False
        old_browser = self._browser_conn
        old_page = self._page_conn
        self._browser_conn = None
        self._page_conn = None
        self._active_refs = {}
        self._selector_refs = {}
        self._snapshot_token = None
        self._queue_close_targets.clear()
        self._dialog_pending = False
        for conn in (old_page, old_browser):
            if conn is not None:
                try:
                    conn._close_quietly()
                except Exception:
                    pass
        deadline = time.monotonic() + max(1.0, min(self._launch_timeout, 5.0))
        try:
            self._open_cdp_locked(port, browser_path, deadline=deadline)
        except Exception:
            new_browser = self._browser_conn
            new_page = self._page_conn
            self._browser_conn = None
            self._page_conn = None
            for conn in (new_page, new_browser):
                if conn is not None:
                    try:
                        conn._close_quietly()
                    except Exception:
                        pass
            return False
        self._closed = False
        self._browser_path = browser_path
        return True

    def _require_running_locked(self) -> None:
        if not self._alive_locked():
            if self._reconnect_locked():
                return
            if self._proc is not None:
                self._cleanup_locked(keep_profile=False)
            raise BrowserError("No browser is open. Call desktop_browser with action 'open' first.")

    def _launch_locked(self) -> None:
        exe = self._executable or find_browser_executable()
        if not exe:
            raise BrowserError("Chrome or Edge was not found on this computer.")
        self._browser_name = "edge" if "edge" in str(exe).lower() else "chrome"
        self._profile_dir = Path(tempfile.mkdtemp(prefix="airdrive-browser-"))
        if os.name != "nt":
            try:
                os.chmod(self._profile_dir, 0o700)
            except OSError:
                pass
        args = launch_args(
            exe,
            self._profile_dir,
            headless=self._headless,
            maximized=self._maximized,
        )
        creationflags = 0
        start_new_session = False
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            start_new_session = True
        try:
            self._proc = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=creationflags,
                start_new_session=start_new_session,
            )
        except Exception:
            self._proc = None
            self._remove_profile_locked()
            raise BrowserError("Could not launch the isolated browser.") from None
        try:
            self._connect_locked()
        except BrowserError:
            self._cleanup_locked(keep_profile=False)
            raise
        except Exception:
            self._cleanup_locked(keep_profile=False)
            raise BrowserError("Could not connect to the isolated browser.") from None

    def _connect_locked(self) -> None:
        assert self._profile_dir is not None and self._proc is not None
        port_file = self._profile_dir / "DevToolsActivePort"
        deadline = time.monotonic() + self._launch_timeout
        port = 0
        browser_path = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise BrowserError("Browser exited before it was ready.")
            try:
                if port_file.is_file():
                    lines = [ln.strip() for ln in port_file.read_text(encoding="utf-8", errors="replace").splitlines()]
                    if len(lines) >= 2 and lines[0].isdigit() and lines[1].startswith("/devtools/browser/"):
                        candidate_port = int(lines[0])
                        if 0 < candidate_port < 65536:
                            port = candidate_port
                            browser_path = lines[1]
                            break
            except OSError:
                pass
            time.sleep(0.05)
        if not port or not browser_path:
            raise BrowserError("Browser did not expose a DevTools endpoint in time.")
        self._port = port
        self._browser_path = browser_path
        self._open_cdp_locked(port, browser_path, deadline=deadline)

    def _open_cdp_locked(self, port: int, browser_path: str, *, deadline: float) -> None:
        browser_url = f"ws://127.0.0.1:{port}{browser_path}"

        def on_browser_event(method: str, params: dict[str, Any]) -> None:
            self._handle_browser_event_locked(method, params)

        def on_page_event(method: str, params: dict[str, Any]) -> None:
            self._handle_page_event_locked(method, params)

        self._browser_conn = _CDPConnection(
            browser_url,
            timeout=self._cdp_timeout,
            on_event=on_browser_event,
        )
        try:
            self._browser_conn.send("Target.setDiscoverTargets", {"discover": True}, timeout=self._cdp_timeout)
        except BrowserError:
            raise
        target = self._wait_for_page_target_locked(deadline)
        self._page_target_id = target["id"]
        self._queue_close_targets = [
            tid for tid in self._queue_close_targets if tid != self._page_target_id
        ]
        page_url = f"ws://127.0.0.1:{port}/devtools/page/{self._page_target_id}"
        self._page_conn = _CDPConnection(
            page_url,
            timeout=self._cdp_timeout,
            on_event=on_page_event,
        )
        self._page_conn.send("Page.enable", timeout=self._cdp_timeout)
        try:
            self._page_conn.send("Page.setLifecycleEventsEnabled", {"enabled": True}, timeout=self._cdp_timeout)
        except BrowserError:
            pass
        # Block downloads on both targets when supported; fail closed if neither
        # target can be told to deny downloads.
        denied = False
        try:
            self._browser_conn.send("Browser.setDownloadBehavior", {"behavior": "deny", "eventsEnabled": False}, timeout=self._cdp_timeout)
            denied = True
        except BrowserError:
            pass
        try:
            self._page_conn.send("Page.setDownloadBehavior", {"behavior": "deny"}, timeout=self._cdp_timeout)
            denied = True
        except BrowserError:
            pass
        if not denied:
            raise BrowserError("Could not block browser downloads.")
        try:
            self._page_conn.send("Page.setInterceptFileChooserDialog", {"enabled": True}, timeout=self._cdp_timeout)
        except BrowserError:
            pass
        if not self._maximized:
            try:
                self._page_conn.send(
                    "Emulation.setDeviceMetricsOverride",
                    {
                        "width": VIEWPORT_WIDTH,
                        "height": VIEWPORT_HEIGHT,
                        "deviceScaleFactor": 1,
                        "mobile": False,
                    },
                    timeout=self._cdp_timeout,
                )
            except BrowserError:
                pass
        self._closed = False
        self._last_url = _ABOUT_BLANK
        self._last_title = ""
        # Capture initial loader id for same-document navigation detection.
        try:
            tree = self._page_conn.send("Page.getFrameTree", timeout=self._cdp_timeout)
            frame = (tree.get("frameTree") or {}).get("frame") or {}
            self._main_loader_id = str(frame.get("loaderId") or "")
        except BrowserError:
            self._main_loader_id = ""
        self._enforce_locked()

    def _wait_for_page_target_locked(self, deadline: float) -> dict[str, Any]:
        import urllib.request

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://127.0.0.1:{self._port}/json/list"
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise BrowserError("Browser exited before opening a page.")
            try:
                with opener.open(url, timeout=1.0) as resp:
                    raw = resp.read(256 * 1024)
                data = json.loads(raw.decode("utf-8", "replace"))
                if isinstance(data, list):
                    pages = [
                        item
                        for item in data
                        if isinstance(item, dict)
                        and item.get("type") == "page"
                        and isinstance(item.get("id"), str)
                        and item.get("id")
                    ]
                    if pages:
                        return pages[0]
            except Exception as exc:
                last_error = exc
            time.sleep(0.05)
        raise BrowserError("Browser did not open a page in time.")

    # ---------------- internals: events / enforcement ----------------

    def _handle_browser_event_locked(self, method: str, params: dict[str, Any]) -> None:
        if method in ("Target.targetCreated", "Target.targetInfoChanged"):
            info = params.get("targetInfo")
            if not isinstance(info, dict):
                return
            tid = str(info.get("targetId") or "")
            if not tid or tid == self._page_target_id:
                return
            if info.get("type") == "page":
                if tid not in self._queue_close_targets:
                    self._queue_close_targets.append(tid)
            return
        if method == "Target.targetDestroyed":
            tid = str(params.get("targetId") or "")
            if tid in self._queue_close_targets:
                self._queue_close_targets.remove(tid)

    def _handle_page_event_locked(self, method: str, params: dict[str, Any]) -> None:
        if method == "Page.javascriptDialogOpening":
            self._dialog_pending = True
            return
        if method == "Page.frameNavigated":
            frame = params.get("frame")
            if not isinstance(frame, dict):
                return
            if frame.get("parentId"):
                return
            url = str(frame.get("url") or "")
            self._generation += 1
            self._invalidate_refs_locked(reset_refs=True)
            try:
                validate_url(url)
            except BrowserError:
                self._blocked_url = url[:200]
            return
        if method == "Page.lifecycleEvent":
            params_name = str(params.get("name") or "")
            if params_name == "init" or params_name == "commit":
                loader = str(params.get("loaderId") or "")
                if loader and params_name == "init":
                    self._main_loader_id = loader

    def _invalidate_refs_locked(self, *, reset_refs: bool = False) -> None:
        self._active_refs = {}
        self._snapshot_token = None
        if reset_refs:
            self._selector_refs = {}

    def _enforce_locked(self) -> None:
        if not self._alive_locked():
            return
        for _ in range(4):
            changed = False
            targets = list(self._queue_close_targets)
            if targets:
                self._queue_close_targets.clear()
                changed = True
                for tid in targets:
                    if not tid or tid == self._page_target_id:
                        continue
                    try:
                        self._browser_conn.send(
                            "Target.closeTarget",
                            {"targetId": tid},
                            timeout=min(1.5, self._cdp_timeout),
                        )
                        self._popups_closed += 1
                        self.closed_popups = self._popups_closed
                    except BrowserError:
                        pass
            if self._dialog_pending:
                self._dialog_pending = False
                changed = True
                try:
                    self._page_conn.send(
                        "Page.handleJavaScriptDialog",
                        {"accept": False},
                        timeout=min(1.5, self._cdp_timeout),
                    )
                except BrowserError:
                    pass
            if not changed:
                break

    def _drain_events_locked(self, timeout: float = 0.03) -> None:
        if not self._alive_locked():
            return
        try:
            self._browser_conn.poll_events(timeout)
        except Exception:
            pass
        try:
            self._page_conn.poll_events(timeout)
        except Exception:
            pass

    def _check_blocked_locked(self) -> None:
        blocked = self._blocked_url
        if not blocked:
            return
        self._blocked_url = None
        self._blocked_navigation_count += 1
        self._invalidate_refs_locked(reset_refs=True)
        try:
            self._navigate_raw_locked(_ABOUT_BLANK)
        except BrowserError:
            pass
        raise BrowserError("Blocked navigation to a non-http(s) URL; returned to about:blank.")

    # ---------------- internals: navigation / evaluation / input ----------------

    def _current_url_quick(self) -> str:
        try:
            value = self._eval_value_locked("String(location.href)", timeout=min(1.0, self._cdp_timeout))
            return str(value or "")
        except BrowserError:
            return ""

    def _eval_value_locked(self, expression: str, *, timeout: float | None = None) -> Any:
        assert self._page_conn is not None
        try:
            res = self._page_conn.send(
                "Runtime.evaluate",
                {
                    "expression": expression,
                    "returnByValue": True,
                    "awaitPromise": False,
                    "userGesture": False,
                },
                timeout=float(self._cdp_timeout if timeout is None else timeout),
            )
        except BrowserError:
            raise
        if res.get("exceptionDetails"):
            raise BrowserError("Page script evaluation failed.")
        result = res.get("result")
        if not isinstance(result, dict):
            raise BrowserError("Page returned no value.")
        if "value" in result:
            return result.get("value")
        return None

    def _wait_for_load_locked(self, loader_id: str | None, *, timeout: float | None = None) -> None:
        assert self._page_conn is not None
        wait = self._nav_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + wait
        main = str(loader_id or "")

        def matches(method: str, params: dict[str, Any]) -> bool:
            if method == "Page.loadEventFired":
                return True
            if method == "Page.lifecycleEvent":
                if str(params.get("name") or "") != "load":
                    return False
                if not main:
                    return True
                return str(params.get("loaderId") or "") == main
            return False

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BrowserError("Navigation timed out.")
            ev = self._page_conn.wait_event(("Page.lifecycleEvent", "Page.loadEventFired"), timeout=remaining, predicate=matches)
            if ev is not None:
                return
            # wait_event returned None only on timeout; loop raises above.

    def _navigate_raw_locked(self, url: str) -> None:
        assert self._page_conn is not None
        self._enforce_locked()
        self._page_conn.discard_events("Page.loadEventFired")
        old_loader = self._main_loader_id
        res = self._page_conn.send(
            "Page.navigate",
            {"url": url},
            timeout=self._nav_timeout,
        )
        err = str(res.get("errorText") or "")
        loader = str(res.get("loaderId") or "")
        if err and err not in ("net::ERR_ABORTED",):
            raise BrowserError(f"Navigation failed ({err}).")
        same_doc = bool(loader and old_loader and loader == old_loader)
        if loader:
            self._main_loader_id = loader
        if not same_doc and url != _ABOUT_BLANK:
            self._wait_for_load_locked(loader or None)
        else:
            self._settle_short_locked(0.08)
        self._invalidate_refs_locked(reset_refs=True)
        try:
            self._current_url_quick()
        except BrowserError:
            pass

    def _navigate_locked(self, url: str) -> None:
        self._invalidate_refs_locked(reset_refs=True)
        self._navigate_raw_locked(url)
        self._enforce_locked()
        self._check_blocked_locked()

    def _observe_locked(self, *, include_image: bool = True) -> dict[str, Any]:
        assert self._page_conn is not None
        self._drain_events_locked(0.02)
        self._enforce_locked()
        self._check_blocked_locked()
        self._snapshot_seq += 1
        token = f"s{self._snapshot_seq}"
        expr = _js_snapshot(token)
        raw = self._eval_value_locked(expr, timeout=self._cdp_timeout)
        if not isinstance(raw, dict):
            raise BrowserError("Could not read the page snapshot.")
        url = str(raw.get("url") or "")
        try:
            validate_url(url)
        except BrowserError:
            self._blocked_url = url[:200]
            self._check_blocked_locked()
            raise BrowserError("Page URL is not an allowed http/https URL.") from None
        title = _short(str(raw.get("title") or ""), 200)
        self._last_url = url
        self._last_title = title
        self._snapshot_token = token
        active: dict[str, dict[str, Any]] = {}
        public_elements: list[dict[str, Any]] = []
        seen_selectors: set[str] = set()
        raw_elements = raw.get("elements")
        if isinstance(raw_elements, list):
            for item in raw_elements[:MAX_ELEMENTS]:
                if not isinstance(item, dict):
                    continue
                selector = str(item.get("selector") or "").strip()
                if not selector or selector in seen_selectors:
                    continue
                seen_selectors.add(selector)
                ref_id = self._selector_refs.get(selector)
                if not ref_id:
                    self._ref_seq += 1
                    ref_id = f"b{self._ref_seq}"
                    self._selector_refs[selector] = ref_id
                tag = str(item.get("tag") or "").lower()[:24]
                etype = str(item.get("type") or "").lower()[:32]
                label = _short(str(item.get("text") or ""), 120)
                value = _short(str(item.get("value") or ""), 80)
                disabled = bool(item.get("disabled"))
                try:
                    x = round(float(item.get("x") or 0.0), 1)
                    y = round(float(item.get("y") or 0.0), 1)
                    w = round(float(item.get("w") or 0.0), 1)
                    h = round(float(item.get("h") or 0.0), 1)
                    cx = round(float(item.get("cx") or 0.0), 1)
                    cy = round(float(item.get("cy") or 0.0), 1)
                except (TypeError, ValueError):
                    continue
                record = {
                    "ref": ref_id,
                    "selector": selector,
                    "tag": tag,
                    "type": etype,
                    "text": label,
                    "value": value,
                    "disabled": disabled,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "cx": cx,
                    "cy": cy,
                    "token": token,
                }
                active[ref_id] = record
                public_elements.append(
                    {
                        "ref": ref_id,
                        "selector": selector,
                        "tag": tag,
                        "type": etype,
                        "text": label,
                        "value": value,
                        "disabled": disabled,
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                    }
                )
        self._active_refs = active
        viewport = raw.get("viewport") if isinstance(raw.get("viewport"), dict) else {}
        snap: dict[str, Any] = {
            "title": title,
            "url": url,
            "text": _short(str(raw.get("text") or ""), MAX_TEXT_CHARS),
            "viewport": {
                "w": int(viewport.get("w") or VIEWPORT_WIDTH),
                "h": int(viewport.get("h") or VIEWPORT_HEIGHT),
            },
            "elements": public_elements,
            "snapshot": self._snapshot_seq,
        }
        if include_image:
            snap["jpeg"] = self._screenshot_jpeg_locked()
        return snap

    def _screenshot_jpeg_locked(self) -> bytes:
        assert self._page_conn is not None
        self._enforce_locked()
        try:
            res = self._page_conn.send(
                "Page.captureScreenshot",
                {
                    "format": "jpeg",
                    "quality": self._quality,
                    "fromSurface": True,
                    "captureBeyondViewport": False,
                },
                timeout=self._screenshot_timeout,
            )
        except BrowserError as exc:
            raise BrowserError(f"Could not capture a page screenshot: {exc}") from None
        data = str(res.get("data") or "")
        if not data:
            raise BrowserError("Could not capture a page screenshot.")
        try:
            jpeg = base64.b64decode(data, validate=False)
        except Exception:
            raise BrowserError("Could not decode the page screenshot.") from None
        if not jpeg:
            raise BrowserError("Could not capture a page screenshot.")
        return jpeg

    def _viewport_locked(self) -> tuple[int, int]:
        try:
            val = self._eval_value_locked(
                "JSON.stringify({w: window.innerWidth || 0, h: window.innerHeight || 0})",
                timeout=min(1.0, self._cdp_timeout),
            )
            obj = json.loads(str(val or "{}"))
            w = int(obj.get("w") or 0)
            h = int(obj.get("h") or 0)
            if w > 0 and h > 0:
                return w, h
        except Exception:
            pass
        return VIEWPORT_WIDTH, VIEWPORT_HEIGHT

    def _coord(self, *, cx: Any, cy: Any) -> tuple[float, float]:
        try:
            x = float(cx)
            y = float(cy)
        except (TypeError, ValueError):
            raise BrowserError("x and y must be numbers.") from None
        if x != x or y != y or x in (float("inf"), float("-inf")) or y in (float("inf"), float("-inf")):
            raise BrowserError("x and y must be finite numbers.")
        vw, vh = self._viewport_locked()
        if not (0 <= x < vw and 0 <= y < vh):
            raise BrowserError(f"Point ({x:.0f},{y:.0f}) is outside the browser viewport ({vw}x{vh}).")
        return x, y

    def _resolve_ref_locked(self, ref: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(ref, str) or not ref.strip():
            raise BrowserError("ref must be a string like 'b1' from observe.")
        key = ref.strip().lower()
        rec = self._active_refs.get(key)
        if rec is None:
            raise BrowserError(f"Unknown or stale ref {ref!r}; call desktop_browser with action 'observe' first.")
        if self._snapshot_token is None or rec.get("token") != self._snapshot_token:
            raise BrowserError(f"Ref {key} is stale; call desktop_browser with action 'observe' again.")
        self._drain_events_locked(0.01)
        self._enforce_locked()
        expr = _js_validate(rec)
        val = self._eval_value_locked(expr, timeout=self._cdp_timeout)
        if not isinstance(val, dict):
            raise BrowserError(f"Could not validate ref {key}; observe again.")
        if not val.get("ok"):
            why = str(val.get("why") or "page changed")
            self._invalidate_refs_locked(reset_refs=True)
            raise BrowserError(f"Ref {key} is stale ({why}); call desktop_browser with action 'observe' again.")
        try:
            cx = float(val.get("cx"))
            cy = float(val.get("cy"))
        except (TypeError, ValueError):
            raise BrowserError(f"Ref {key} has no usable position; observe again.") from None
        target = {
            "cx": cx,
            "cy": cy,
            "editable": bool(val.get("editable")),
            "disabled": bool(val.get("disabled")),
        }
        return rec, target

    def _click_locked(self, x: float, y: float) -> None:
        assert self._page_conn is not None
        base = {"x": float(x), "y": float(y), "button": "left", "buttons": 0}
        self._page_conn.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": float(x), "y": float(y), "button": "none", "buttons": 0},
            timeout=self._action_timeout,
        )
        self._page_conn.send(
            "Input.dispatchMouseEvent",
            {"type": "mousePressed", "x": float(x), "y": float(y), "button": "left", "buttons": 1, "clickCount": 1},
            timeout=self._action_timeout,
        )
        self._page_conn.send(
            "Input.dispatchMouseEvent",
            {"type": "mouseReleased", "x": float(x), "y": float(y), "button": "left", "buttons": 0, "clickCount": 1},
            timeout=self._action_timeout,
        )

    def _dispatch_key_locked(self, spec: dict[str, Any]) -> None:
        assert self._page_conn is not None
        modifiers = int(spec.get("modifiers") or 0)
        key = str(spec["key"])
        code = str(spec["code"])
        vk = int(spec.get("vk") or 0)
        text = spec.get("text")
        base: dict[str, Any] = {
            "key": key,
            "code": code,
            "modifiers": modifiers,
            "windowsVirtualKeyCode": vk,
            "nativeVirtualKeyCode": vk,
        }
        if text is not None and not (modifiers & (1 | 2 | 4)):
            down = dict(base)
            down.update({"type": "keyDown", "text": text, "unmodifiedText": text})
        else:
            down = dict(base)
            down["type"] = "rawKeyDown"
        self._page_conn.send("Input.dispatchKeyEvent", down, timeout=self._action_timeout)
        up = dict(base)
        up["type"] = "keyUp"
        self._page_conn.send("Input.dispatchKeyEvent", up, timeout=self._action_timeout)

    def _settle_short_locked(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.02, remaining))
            self._drain_events_locked(0.005)
        self._enforce_locked()

    def _settle_after_action_locked(self) -> None:
        self._settle_short_locked(0.12)
        # If the action started a navigation, wait for the new document's load.
        try:
            href = self._eval_value_locked("String(location.href)", timeout=min(1.5, self._cdp_timeout))
        except BrowserError:
            href = ""
        if self._blocked_url:
            self._check_blocked_locked()
        if href and self._last_url and href != self._last_url:
            try:
                self._wait_for_load_locked(self._main_loader_id or None, timeout=min(self._nav_timeout, 6.0))
            except BrowserError:
                pass
        self._drain_events_locked(0.03)
        self._enforce_locked()

    # ---------------- internals: cleanup ----------------

    def _cleanup_locked(self, *, keep_profile: bool = False) -> None:
        browser_conn = self._browser_conn
        page_conn = self._page_conn
        self._browser_conn = None
        self._page_conn = None
        self._active_refs = {}
        self._selector_refs = {}
        self._snapshot_token = None
        self._queue_close_targets.clear()
        self._dialog_pending = False
        if page_conn is not None:
            try:
                page_conn._close_quietly()
            except Exception:
                pass
        if browser_conn is not None:
            try:
                browser_conn._close_quietly()
            except Exception:
                pass
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=self._close_timeout)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._closed = True
        if not keep_profile:
            self._remove_profile_locked()
        else:
            self._profile_dir = None

    def _remove_profile_locked(self) -> None:
        profile = self._profile_dir
        self._profile_dir = None
        if profile is None:
            return
        for attempt in range(6):
            try:
                shutil.rmtree(profile)
                return
            except FileNotFoundError:
                return
            except OSError:
                if attempt == 5:
                    shutil.rmtree(profile, ignore_errors=True)
                    return
                time.sleep(0.1 * (attempt + 1))


# ---------------------------------------------------------------------------
# Windows foreground activation (PID-targeted)


def _win32_bring_to_front(pid: int) -> bool:
    """Maximize and foreground the main window of browser process ``pid``."""
    if os.name != "nt":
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
        user32.SetFocus.argtypes = [wintypes.HWND]
        user32.SetFocus.restype = wintypes.HWND
        user32.AttachThreadInput.argtypes = [
            wintypes.DWORD, wintypes.DWORD, wintypes.BOOL,
        ]
        user32.AttachThreadInput.restype = wintypes.BOOL
        user32.GetWindowRect.argtypes = [
            wintypes.HWND, ctypes.POINTER(wintypes.RECT),
        ]
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.keybd_event.argtypes = [
            wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_void_p,
        ]
        user32.keybd_event.restype = None
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        target_pid = int(pid)
        found: list[dict[str, Any]] = []
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
        user32.EnumWindows.restype = wintypes.BOOL

        def callback(hwnd: Any, _lparam: Any) -> bool:
            try:
                if not user32.IsWindowVisible(hwnd):
                    return True
                win_pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(win_pid))
                if int(win_pid.value) != target_pid:
                    return True
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                area = max(0, rect.right - rect.left) * max(0, rect.bottom - rect.top)
                found.append(
                    {
                        "hwnd": int(hwnd),
                        "pid": int(win_pid.value),
                        "visible": True,
                        "title_len": int(user32.GetWindowTextLengthW(hwnd)),
                        "area": int(area),
                    }
                )
            except Exception:
                pass
            return True

        user32.EnumWindows(enum_proc(callback), 0)
        hwnd = choose_main_hwnd(found, target_pid)
        if not hwnd:
            return False
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
        if user32.GetForegroundWindow() == hwnd:
            return True

        cur_thread = int(kernel32.GetCurrentThreadId())
        target_owner = wintypes.DWORD()
        target_thread = int(
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(target_owner))
        )
        fg_hwnd = user32.GetForegroundWindow()
        fg_thread = 0
        if fg_hwnd:
            fg_owner = wintypes.DWORD()
            fg_thread = int(
                user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(fg_owner))
            )
        attached: list[int] = []
        for tid in (fg_thread, target_thread):
            if tid and tid != cur_thread and tid not in attached:
                try:
                    if user32.AttachThreadInput(cur_thread, tid, True):
                        attached.append(tid)
                except Exception:
                    pass
        try:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
            try:
                user32.SetFocus(hwnd)
            except Exception:
                pass
            if user32.GetForegroundWindow() != hwnd:
                # Synthetic Alt tap unlocks SetForegroundWindow on Windows.
                user32.keybd_event(0x12, 0, 0, None)
                user32.keybd_event(0x12, 0, 2, None)
                user32.SetForegroundWindow(hwnd)
            return bool(user32.GetForegroundWindow() == hwnd)
        finally:
            for tid in attached:
                try:
                    user32.AttachThreadInput(cur_thread, tid, False)
                except Exception:
                    pass
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Text formatting and key parsing helpers


def _short(text: str, n: int = 36) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: max(1, n - 1)] + "…"


_MODIFIER_KEYS = {
    "ctrl": ("Control", 2, 17, "ControlLeft"),
    "control": ("Control", 2, 17, "ControlLeft"),
    "alt": ("Alt", 1, 18, "AltLeft"),
    "option": ("Alt", 1, 18, "AltLeft"),
    "shift": ("Shift", 8, 16, "ShiftLeft"),
    "meta": ("Meta", 4, 91, "MetaLeft"),
    "cmd": ("Meta", 4, 91, "MetaLeft"),
    "command": ("Meta", 4, 91, "MetaLeft"),
    "win": ("Meta", 4, 91, "MetaLeft"),
    "super": ("Meta", 4, 91, "MetaLeft"),
}

_NAMED_KEYS: dict[str, tuple[str, str, int, str | None]] = {
    "enter": ("Enter", "Enter", 13, "\r"),
    "return": ("Enter", "Enter", 13, "\r"),
    "tab": ("Tab", "Tab", 9, None),
    "escape": ("Escape", "Escape", 27, None),
    "esc": ("Escape", "Escape", 27, None),
    "space": (" ", "Space", 32, " "),
    "spacebar": (" ", "Space", 32, " "),
    "backspace": ("Backspace", "Backspace", 8, None),
    "delete": ("Delete", "Delete", 46, None),
    "del": ("Delete", "Delete", 46, None),
    "insert": ("Insert", "Insert", 45, None),
    "home": ("Home", "Home", 36, None),
    "end": ("End", "End", 35, None),
    "pageup": ("PageUp", "PageUp", 33, None),
    "pagedown": ("PageDown", "PageDown", 34, None),
    "arrowup": ("ArrowUp", "ArrowUp", 38, None),
    "up": ("ArrowUp", "ArrowUp", 38, None),
    "arrowdown": ("ArrowDown", "ArrowDown", 40, None),
    "down": ("ArrowDown", "ArrowDown", 40, None),
    "arrowleft": ("ArrowLeft", "ArrowLeft", 37, None),
    "left": ("ArrowLeft", "ArrowLeft", 37, None),
    "arrowright": ("ArrowRight", "ArrowRight", 39, None),
    "right": ("ArrowRight", "ArrowRight", 39, None),
}

_PUNCT_KEYS = {
    "-": ("-", "Minus", 189),
    "=": ("=", "Equal", 187),
    "[": ("[", "BracketLeft", 219),
    "]": ("]", "BracketRight", 221),
    "\\": ("\\", "Backslash", 220),
    ";": (";", "Semicolon", 186),
    "'": ("'", "Quote", 222),
    ",": (",", "Comma", 188),
    ".": (".", "Period", 190),
    "/": ("/", "Slash", 191),
    "`": ("`", "Backquote", 192),
}


def parse_key_spec(keys: Any) -> dict[str, Any]:
    """Parse a key or chord like ``Enter``, ``ctrl+a`` or ``shift+tab``.

    Returns the CDP dispatch fields plus the normalized gate display string.
    Raises BrowserError for unknown keys or malformed chords.
    """
    raw = str(keys or "").strip()
    if not raw or len(raw) > 64:
        raise BrowserError("keys is required (for example Enter, Tab, Escape, ctrl+a).")
    parts = [p.strip() for p in raw.split("+")]
    if not parts or any(not p for p in parts):
        raise BrowserError("keys must be a key or chord like 'Enter', 'Tab', 'Escape' or 'ctrl+a'.")
    modifiers = 0
    gate_mods: list[str] = []
    key_token: str | None = None
    gate_key: str | None = None
    for token in parts:
        low = token.lower()
        if low in _MODIFIER_KEYS and key_token is None:
            _name, bit, _vk, _code = _MODIFIER_KEYS[low]
            if modifiers & bit:
                raise BrowserError("keys has a duplicate modifier.")
            modifiers |= bit
            gate_name = {"meta": "cmd", "cmd": "cmd", "command": "cmd", "win": "cmd", "super": "cmd"}.get(low, low)
            if gate_name == "control":
                gate_name = "ctrl"
            if gate_name == "option":
                gate_name = "alt"
            gate_mods.append(gate_name)
            continue
        if key_token is not None:
            raise BrowserError("keys must be one key with optional modifiers, e.g. ctrl+a.")
        if low in _NAMED_KEYS:
            key, code, vk, text = _NAMED_KEYS[low]
            key_token = key
            gate_key = {
                "enter": "return",
                "return": "return",
                "escape": "escape",
                "esc": "escape",
                "backspace": "delete",
                "del": "forwarddelete",
                "delete": "forwarddelete",
                "up": "up",
                "down": "down",
                "left": "left",
                "right": "right",
                "arrowup": "up",
                "arrowdown": "down",
                "arrowleft": "left",
                "arrowright": "right",
                "spacebar": "space",
            }.get(low, low)
            spec_text = text
            spec_code = code
            spec_vk = vk
            continue
        if len(token) == 1 and token.isalpha():
            ch = token.lower()
            key = ch
            code = f"Key{ch.upper()}"
            vk = ord(ch.upper())
            key_token = key
            gate_key = ch
            spec_text = ch
            spec_code = code
            spec_vk = vk
            continue
        if len(token) == 1 and token.isdigit():
            key_token = token
            gate_key = token
            spec_text = token
            spec_code = f"Digit{token}"
            spec_vk = ord(token)
            continue
        if token in _PUNCT_KEYS:
            key, code, vk = _PUNCT_KEYS[token]
            key_token = key
            gate_key = token
            spec_text = key
            spec_code = code
            spec_vk = vk
            continue
        if re.fullmatch(r"f([1-9]|1[0-2])", low):
            n = int(low[1:])
            key_token = f"F{n}"
            gate_key = key_token.lower()
            spec_text = None
            spec_code = key_token
            spec_vk = 111 + n
            continue
        raise BrowserError(f"Unknown key {token!r}; use Enter, Tab, Escape, arrows, F1-F12, a-z, 0-9 or ctrl/alt/shift/meta chords.")
    if key_token is None:
        raise BrowserError("keys needs a non-modifier key (for example ctrl+a or Escape).")
    if modifiers & 8 and len(key_token) == 1 and key_token.isalpha():
        key_token = key_token.upper()
        spec_text = key_token if not (modifiers & (1 | 2 | 4)) else None
    elif spec_text is not None and (modifiers & (1 | 2 | 4)):
        spec_text = None
    gate_parts = gate_mods + [gate_key or ""]
    return {
        "key": key_token,
        "code": spec_code,
        "vk": spec_vk,
        "text": spec_text,
        "modifiers": modifiers,
        "gate": "press " + "+".join(gate_parts),
        "display": "+".join([m for m in gate_mods] + [key_token]) if gate_mods else key_token,
    }


def format_snapshot(snap: dict[str, Any], *, text_limit: int = 600) -> str:
    """Compact model-facing text for one page snapshot."""
    title = _short(str(snap.get("title") or ""), 120)
    url = str(snap.get("url") or "")
    lines = [f'Page: "{title}" — {url}']
    page_text = " ".join(str(snap.get("text") or "").split())
    if page_text:
        lines.append("Text: " + (page_text if len(page_text) <= text_limit else page_text[: max(0, text_limit - 1)] + "…"))
    elements = snap.get("elements")
    if isinstance(elements, list) and elements:
        lines.append(f"Elements ({len(elements)}):")
        for el in elements:
            if not isinstance(el, dict):
                continue
            ref = el.get("ref") or "?"
            etype = el.get("type") or el.get("tag") or "element"
            label = _short(str(el.get("text") or ""), 60)
            bits = [f"[{ref}] {etype}"]
            if label:
                bits.append(repr(label))
            value = str(el.get("value") or "")
            if value:
                bits.append(f"value={_short(value, 40)!r}")
            if el.get("disabled"):
                bits.append("disabled")
            bits.append(f"selector={el.get('selector')}")
            try:
                bits.append(
                    f"x={float(el.get('x') or 0):.0f} y={float(el.get('y') or 0):.0f} "
                    f"w={float(el.get('w') or 0):.0f} h={float(el.get('h') or 0):.0f}"
                )
            except (TypeError, ValueError):
                pass
            lines.append("  " + " ".join(bits))
    else:
        lines.append("Elements: none visible.")
    return "\n".join(lines)


def snapshot_details(snap: dict[str, Any]) -> dict[str, Any]:
    """Plain-JSON details for a snapshot (never includes profile/endpoint)."""
    out: dict[str, Any] = {
        "url": str(snap.get("url") or ""),
        "title": str(snap.get("title") or ""),
        "viewport": snap.get("viewport") if isinstance(snap.get("viewport"), dict) else {},
        "elements": snap.get("elements") if isinstance(snap.get("elements"), list) else [],
        "text": str(snap.get("text") or ""),
    }
    if snap.get("snapshot") is not None:
        out["snapshot"] = int(snap.get("snapshot") or 0)
    return out


__all__ = [
    "BrowserError",
    "BrowserSession",
    "choose_main_hwnd",
    "find_browser_executable",
    "format_snapshot",
    "launch_args",
    "parse_key_spec",
    "snapshot_details",
    "validate_url",
]

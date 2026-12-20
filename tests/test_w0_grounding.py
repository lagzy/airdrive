"""Tests for Wave 0 grounding infrastructure (UIA snapshot cache, native OCR)."""

from __future__ import annotations

import asyncio
import io
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from airdrive import ocr, uia
from airdrive.core.capture import backends
from airdrive.core.capture.capturer import Capturer
from airdrive.core.clock import SessionClock
from airdrive.core.types import DisplayGeometry


# ------------------------------------------------------------------ UIA S2


class _FakeRoot:
    def __init__(self, tray):
        self._tray = tray

    def Control(self, **kwargs):
        raise AssertionError("UIA optional-class Control search must not be used")

    def GetChildren(self):
        return [self._tray] if self._tray is not None else []


class _FakeAuto:
    def __init__(self, fg):
        self._fg = fg
        if fg is None:
            self._fg = None

    def GetForegroundControl(self):
        return self._fg


def _row(name: str, x: float, y: float, w: float = 80.0, h: float = 30.0, aid: str = "") -> dict:
    return {
        "name": name,
        "automation_id": aid,
        "control_type": "ButtonControl",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "offscreen": False,
    }


def _resolver_with_fakes(monkeypatch, tray_rows, fg_rows, *, key=lambda: 4242):
    resolver = uia.UiaResolver()
    monkeypatch.setattr(resolver, "_foreground_key", key)
    tray = SimpleNamespace(kind="tray", ClassName="Shell_TrayWnd")
    fg = SimpleNamespace(kind="fg", ClassName="ForegroundWindow")
    calls: list[tuple[str, int, int, float]] = []

    def fake_walk(ctrl, max_depth, limit, budget):
        calls.append((ctrl.kind, max_depth, limit, budget))
        return list(tray_rows if ctrl is tray else fg_rows)

    monkeypatch.setattr(resolver, "_walk", fake_walk)
    return resolver, _FakeAuto(fg), _FakeRoot(tray), calls


def test_uia_find_miss_then_candidates_reuse_one_snapshot(monkeypatch):
    tray_rows = [_row("Chrome", 10, 1040, 40, 40, aid="Appid: Chrome")]
    fg_rows = [
        _row("Save", 500, 300, aid="btnSave1"),
        _row("Save", 700, 300, aid="btnSave2"),
    ]
    resolver, auto, root, calls = _resolver_with_fakes(monkeypatch, tray_rows, fg_rows)
    display = (0.0, 0.0, 1920.0, 1080.0)

    # Duplicate "Save" controls: find refuses to guess and returns None.
    assert resolver._find_sync(auto, root, "Save", display=display, frame_w=1280, frame_h=720) is None
    assert [c[0] for c in calls] == ["tray", "fg"]
    # Per-window time budgets and depths are preserved.
    assert calls[0][1:] == (4, 120, 0.55)
    assert calls[1][1:] == (3, 120, 0.65)

    # Immediate candidates() call reuses the same snapshot: no second walk.
    cands = resolver._candidates_sync(auto, root, "Save", display=display, frame_w=1280, frame_h=720)
    assert len(calls) == 2
    assert {c.text for c in cands} == {"Save"}
    assert len(cands) == 2
    assert all(abs(c.x - 500 * 1280 / 1920) < 0.01 for c in cands if c.automation_id == "btnSave1")


def test_uia_decisive_tray_hit_skips_fg_then_candidates_walks_it_once(monkeypatch):
    tray_rows = [_row("Chrome", 10, 1040, 40, 40, aid="Appid: Chrome")]
    fg_rows = [_row("Cancel", 500, 300, aid="btnCancel")]
    resolver, auto, root, calls = _resolver_with_fakes(monkeypatch, tray_rows, fg_rows)
    display = (0.0, 0.0, 1920.0, 1080.0)

    hit = resolver._find_sync(auto, root, "Chrome button", display=display, frame_w=1280, frame_h=720)
    assert hit is not None and hit.text == "Chrome"
    assert [c[0] for c in calls] == ["tray"]

    cands = resolver._candidates_sync(auto, root, "Chrome button", display=display, frame_w=1280, frame_h=720)
    assert [c[0] for c in calls] == ["tray", "fg"]
    assert cands and cands[0].text == "Chrome"


def test_uia_cache_invalidate_ttl_and_foreground_key(monkeypatch):
    tray_rows = [_row("Chrome", 10, 1040, 40, 40, aid="Appid: Chrome")]
    fg_rows = [_row("Cancel", 500, 300, aid="btnCancel")]
    key = {"hwnd": 111}
    resolver, auto, root, calls = _resolver_with_fakes(monkeypatch, tray_rows, fg_rows, key=lambda: key["hwnd"])
    display = (0.0, 0.0, 1920.0, 1080.0)

    resolver._find_sync(auto, root, "Cancel", display=display, frame_w=1280, frame_h=720)
    assert [c[0] for c in calls] == ["tray", "fg"]

    # Explicit invalidation forces a fresh walk.
    resolver.invalidate()
    resolver._find_sync(auto, root, "Cancel", display=display, frame_w=1280, frame_h=720)
    assert [c[0] for c in calls] == ["tray", "fg", "tray", "fg"]

    # Expired TTL forces a fresh walk.
    resolver._cache_at -= resolver._snapshot_ttl + 0.1
    resolver._find_sync(auto, root, "Cancel", display=display, frame_w=1280, frame_h=720)
    assert len(calls) == 6

    # A foreground HWND change invalidates the keyed snapshot.
    key["hwnd"] = 222
    resolver._find_sync(auto, root, "Cancel", display=display, frame_w=1280, frame_h=720)
    assert len(calls) == 8


# ------------------------------------------------------------------ Native capture G2


class _FakeNativeBackend:
    name = "fake"

    def __init__(self, image: Image.Image, *, error: Exception | None = None):
        self.image = image
        self.error = error
        self.edges: list[int | None] = []
        self._lock = threading.Lock()

    def grab(self, display, max_edge=None):
        with self._lock:
            self.edges.append(max_edge)
        if self.error is not None:
            raise self.error
        if max_edge:
            return self.image.resize(
                (int(self.image.width * max_edge / max(self.image.size)), int(self.image.height * max_edge / max(self.image.size)))
            )
        return self.image


def _display(width: int = 1600, height: int = 900) -> DisplayGeometry:
    return DisplayGeometry(display_id=1, x=0, y=0, width_pt=width, height_pt=height, scale=1.0)


def test_capturer_native_png_grabs_native_cached_and_failure_guarded(monkeypatch):
    img = Image.new("RGB", (1600, 900), (20, 30, 40))
    ImageDraw.Draw(img).rectangle([10, 20, 40, 50], fill=(200, 100, 50))
    backend = _FakeNativeBackend(img)
    cap = Capturer(backend, _display(), SessionClock())

    first = cap.native_png()
    assert first is not None
    png, width, height = first
    assert (width, height) == (1600, 900)
    decoded = Image.open(io.BytesIO(png))
    assert decoded.size == (1600, 900)
    assert decoded.getpixel((20, 30)) == (200, 100, 50)
    assert backend.edges == [0]

    # Second call within TTL is served from cache (including across threads).
    assert cap.native_png() is first
    results = []
    threads = [threading.Thread(target=lambda: results.append(cap.native_png())) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2)
    assert results == [first, first]
    assert backend.edges == [0]

    # Expired cache grabs again at native resolution.
    cap._native_at = time.monotonic() - 10.0
    second = cap.native_png()
    assert second is not None and second[1:] == (1600, 900)
    assert backend.edges == [0, 0]

    # Backend failure returns None instead of raising or serving stale data.
    backend.error = RuntimeError("grab failed")
    cap._native_at = time.monotonic() - 10.0
    assert cap.native_png() is None
    assert cap._native_png is None

    # Recovery after a transient failure.
    backend.error = None
    recovered = cap.native_png()
    assert recovered is not None and recovered[1:] == (1600, 900)


def test_capturer_native_png_cache_is_keyed_to_frame_sequence():
    img = Image.new("RGB", (1600, 900), (20, 30, 40))
    backend = _FakeNativeBackend(img)
    cap = Capturer(backend, _display(), SessionClock())
    first = cap.native_png(frame_seq=1)
    assert first is not None
    assert cap.native_png(frame_seq=1) is first
    assert backend.edges == [0]
    # A newer captured frame must not reuse the previous screen's PNG.
    second = cap.native_png(frame_seq=2)
    assert second is not None and second is not first
    assert backend.edges == [0, 0]


def test_maybe_downscale_zero_and_none_keep_native_resolution():
    img = Image.new("RGB", (400, 200), (1, 2, 3))
    assert backends._maybe_downscale(img, 0) is img
    assert backends._maybe_downscale(img, None) is img
    small = backends._maybe_downscale(img, 100)
    assert small.size == (100, 50)


def test_dxcam_native_grab_and_mss_fallback_pass_zero_edge(monkeypatch):
    class FakeCamera:
        def __init__(self, frame, fail=False):
            self.frame = frame
            self.fail = fail
            self.is_released = False

        def grab(self, **kwargs):
            if self.fail:
                raise RuntimeError("dxgi lost")
            return self.frame

        def release(self):
            self.is_released = True

    frame = np.zeros((900, 1600, 4), dtype=np.uint8)
    fake_camera = FakeCamera(frame)
    mod = types.ModuleType("dxcam")
    mod._cameras = []
    mod.create = lambda **kwargs: fake_camera
    mod.output_info = lambda: "Device[0] Output[0]: Res:(1600, 900) Rot:0 Primary:True\n"
    monkeypatch.setattr(backends.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "dxcam", mod)

    backend = backends.DxCamBackend()
    display = _display()
    native = backend.grab(display, 0)
    assert native.size == (1600, 900)
    scaled = backend.grab(display, 800)
    assert scaled.size == (800, 450)
    backend.close()

    class FakeMSS:
        def __init__(self):
            self.edges = []

        def grab(self, display, max_edge):
            self.edges.append(max_edge)
            assert max_edge == 0
            return Image.new("RGB", (1600, 900), (5, 5, 5))

        def close(self):
            pass

    monkeypatch.setattr(backends, "MSSBackend", FakeMSS)
    failing = FakeCamera(frame, fail=True)
    mod.create = lambda **kwargs: failing
    backend2 = backends.DxCamBackend()
    with pytest.raises(backends.CaptureError):
        backend2.grab(display, 0)
    fallback_img = backend2.grab(display, 0)  # second failure degrades to mss
    assert fallback_img.size == (1600, 900)
    assert backend2._fallback is not None
    assert backend2._fallback.edges == [0]
    backend2.close()


# ------------------------------------------------------------------ OCR G2


class _FakeRect:
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height


class _FakeWord:
    def __init__(self, text, x, y, w, h):
        self.text = text
        self.bounding_rect = _FakeRect(x, y, w, h)


class _FakeLine:
    def __init__(self, words):
        self.words = words


class _FakeRaw:
    def __init__(self, lines):
        self.lines = lines


def test_winocr_read_native_scales_coordinates_and_guards_empty(monkeypatch):
    svc = ocr.WinOcr()
    seen: list[bytes] = []

    async def fake_raw(data: bytes):
        seen.append(data)
        return _FakeRaw([_FakeLine([_FakeWord("Save", 200, 300, 100, 40)])])

    monkeypatch.setattr(svc, "_recognize_raw", fake_raw)
    result = asyncio.run(svc.read_native(b"PNG", 1600, 900, 1280, 720))
    assert seen == [b"PNG"]
    assert (result.width, result.height) == (1280, 720)
    word = result.lines[0].words[0]
    assert (word.x, word.y, word.w, word.h) == pytest.approx((160.0, 240.0, 80.0, 32.0))
    assert ocr.find_label(result, "Save") is not None

    # Existing read() path remains unchanged (JPEG/bytes in frame space).
    async def fake_raw_jpeg(data: bytes):
        return _FakeRaw([_FakeLine([_FakeWord("Save", 10, 20, 30, 12)])])

    monkeypatch.setattr(svc, "_recognize_raw", fake_raw_jpeg)
    direct = asyncio.run(svc.read(b"JPEG", 640, 480))
    assert (direct.width, direct.height) == (640, 480)
    w = direct.lines[0].words[0]
    assert (w.x, w.y, w.w, w.h) == pytest.approx((10.0, 20.0, 30.0, 12.0))

    # Empty inputs/zero dimensions are guarded without calling the engine.
    monkeypatch.setattr(svc, "_recognize_raw", fake_raw)
    assert asyncio.run(svc.read_native(b"", 1600, 900, 1280, 720)).empty
    assert asyncio.run(svc.read_native(b"PNG", 0, 900, 1280, 720)).empty
    assert asyncio.run(svc.read_native(b"PNG", 1600, 900, 0, 720)).empty


def test_linuxocr_read_native_uses_sparse_psm_stdin_png_and_scales(monkeypatch):
    calls: list[tuple[tuple, dict]] = []
    inputs: list[bytes] = []
    tsv = "\n".join(
        [
            "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
            "5\t1\t1\t1\t1\t1\t100\t200\t50\t20\t94.0\tSave",
        ]
    )

    class FakeProc:
        def __init__(self, code=0):
            self.returncode = code

        async def communicate(self, data=None):
            inputs.append(data)
            return tsv.encode(), b""

    async def fake_exec(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeProc()

    async def fake_exec_fail(*args, **kwargs):
        return FakeProc(code=1)

    monkeypatch.setattr(ocr.asyncio, "create_subprocess_exec", fake_exec)
    svc = ocr.LinuxOcr(language="en-US", timeout=1.0)
    svc._started = True
    svc._tesseract = "tesseract"

    result = asyncio.run(svc.read_native(b"PNGDATA", 1600, 900, 1280, 720))
    assert inputs == [b"PNGDATA"]
    args = calls[0][0]
    assert args[0] == "tesseract"
    idx = args.index("--psm")
    assert args[idx + 1] == "11"
    assert args[-1] == "tsv"
    assert (result.width, result.height) == (1280, 720)
    w = result.lines[0].words[0]
    assert (w.x, w.y, w.w, w.h) == pytest.approx((80.0, 160.0, 40.0, 16.0))

    # Existing read() keeps standard PSM 3.
    direct = asyncio.run(svc.read(b"JPEGDATA", 640, 480))
    assert inputs == [b"PNGDATA", b"JPEGDATA"]
    direct_args = calls[1][0]
    assert direct_args[direct_args.index("--psm") + 1] == "3"
    assert (direct.width, direct.height) == (640, 480)

    # Tesseract failure returns an empty result in target space, never raises.
    monkeypatch.setattr(ocr.asyncio, "create_subprocess_exec", fake_exec_fail)
    failed = asyncio.run(svc.read_native(b"PNGDATA", 1600, 900, 1280, 720))
    assert failed.empty and (failed.width, failed.height) == (1280, 720)

"""Wave 1 capture/privacy tests: adaptive fps, DXGI fast path, masks, gate."""

from __future__ import annotations

import io
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from airdrive.core.capture import backends, capturer as capturer_mod, window_mask
from airdrive.core.capture.backends import CaptureError, DxCamBackend
from airdrive.core.capture.capturer import Capturer
from airdrive.core.capture.gate import THUMB, ChangeGate, thumbnail
from airdrive.core.capture.ring import FrameRing
from airdrive.core.capture.window_mask import WindowMasker, WindowRect, make_masker
from airdrive.core.clock import SessionClock
from airdrive.core.config import (
    Config,
    _only_adds_exclusions,
    _untrusted,
)
from airdrive.core.types import DisplayGeometry


def _display(
    x: float = 0,
    y: float = 0,
    width: float = 64,
    height: float = 32,
    *,
    display_id: int = 1,
    scale: float = 1.0,
    is_main: bool = True,
) -> DisplayGeometry:
    return DisplayGeometry(
        display_id=display_id,
        x=x,
        y=y,
        width_pt=width,
        height_pt=height,
        scale=scale,
        is_main=is_main,
    )


def _solid(size: tuple[int, int] = (100, 100), value: int = 40) -> Image.Image:
    return Image.new("RGB", size, (value, value, value))


def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached before timeout")


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t


class _FakeBackend:
    name = "fake"

    def __init__(self, images: list, *, fresh_images: list | None = None):
        self.images = list(images)
        self.fresh_images = list(fresh_images) if fresh_images is not None else None
        self.calls = 0
        self.fresh_calls = 0
        self.closed = 0

    def grab(self, display, max_edge):
        self.calls += 1
        item = self.images[min(self.calls - 1, len(self.images) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def grab_fresh(self, display, max_edge):
        self.fresh_calls += 1
        if self.fresh_images is None:
            return self.grab(display, max_edge)
        item = self.fresh_images[min(self.fresh_calls - 1, len(self.fresh_images) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.closed += 1


# ------------------------------------------------------------------ Capturer


def test_capturer_set_fps_is_read_each_loop_pass():
    backend = _FakeBackend([_solid()])
    cap = Capturer(
        backend,
        _display(100, 100),
        SessionClock(),
        gate=ChangeGate(heartbeat_s=0.0),
        fps=0.5,
        retry_backoff_s=0.005,
        max_backoff_s=0.01,
    )
    assert cap.set_fps(7.0) is None
    assert cap.fps == 7.0
    cap.set_fps(0.0)
    assert cap.fps == 0.1

    cap.set_fps(0.5)
    cap.start()
    try:
        _wait_until(lambda: cap.stats["grabs"] >= 1)
        cap.set_fps(50.0)
        grabs_at_change = cap.stats["grabs"]
        _wait_until(lambda: cap.stats["grabs"] >= grabs_at_change + 3, timeout=1.0)
    finally:
        cap.stop()


def test_capturer_none_fast_path_updates_verified_t_and_skips_encode(monkeypatch):
    base = _solid((120, 80), 42)
    backend = _FakeBackend([base, None])
    clock = _FakeClock()
    ring = FrameRing()
    cap = Capturer(backend, _display(120, 80), clock, ring, gate=ChangeGate(threshold=1.5, heartbeat_s=10.0))
    first = cap.capture_once()
    assert first is not None
    thumb_before = cap.gate.last_thumb
    encoded: list[int] = []
    real_encode = capturer_mod.encode_jpeg

    def counting_encode(img, quality=70):
        encoded.append(1)
        return real_encode(img, quality)

    monkeypatch.setattr(capturer_mod, "encode_jpeg", counting_encode)
    clock.t = 1.25
    assert cap.capture_once() is None
    assert ring.newest().meta["verified_t"] == 1.25
    assert cap.gate.last_thumb is thumb_before
    assert encoded == []
    assert cap.stats["grabs"] == 2
    assert cap.stats["kept"] == 1


def test_capturer_none_fast_path_does_not_report_capture_lost():
    backend = _FakeBackend([_solid(), None])
    ring = FrameRing()
    lost: list[int] = []
    cap = Capturer(
        backend,
        _display(),
        SessionClock(),
        ring,
        fps=50.0,
        gate=ChangeGate(heartbeat_s=10.0),
        on_capture_lost=lambda: lost.append(1),
        retry_backoff_s=0.005,
        max_backoff_s=0.01,
    )
    cap.start()
    try:
        _wait_until(lambda: backend.calls >= 4)
        assert lost == []
        assert cap.stats["errors"] == 0
        assert cap.stats["grabs"] >= 3
    finally:
        cap.stop()
    assert backend.closed == 1


def test_capturer_heartbeat_reuses_previous_jpeg_bytes(monkeypatch):
    base = _solid((160, 120), 30)
    other = _solid((160, 120), 220)
    backend = _FakeBackend([base, base, other])
    clock = _FakeClock()
    cap = Capturer(
        backend,
        _display(160, 120),
        clock,
        gate=ChangeGate(threshold=1.5, heartbeat_s=1.0),
    )
    encoded: list[int] = []
    real_encode = capturer_mod.encode_jpeg

    def counting_encode(img, quality=70):
        encoded.append(1)
        return real_encode(img, quality)

    monkeypatch.setattr(capturer_mod, "encode_jpeg", counting_encode)

    first = cap.capture_once()
    assert first is not None and encoded == [1]

    clock.t = 2.0
    heartbeat = cap.capture_once()
    assert heartbeat is not None and not heartbeat.changed
    assert heartbeat.jpeg == first.jpeg
    assert heartbeat.meta.get("reused_jpeg") is True
    assert heartbeat.meta["encode_ms"] == 0.0
    assert encoded == [1]

    clock.t = 2.1
    changed = cap.capture_once()
    assert changed is not None and changed.changed
    assert changed.jpeg != first.jpeg
    assert encoded == [1, 1]


def test_capturer_applies_masker_before_gate_and_encode():
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    rects = [WindowRect(app="1Password.exe", x=10, y=10, width=30, height=30)]
    masker = WindowMasker(["1password"], enumerator=lambda: rects)
    backend = _FakeBackend([img])
    cap = Capturer(backend, _display(0, 0, 100, 100), _FakeClock(), masker=masker)
    frame = cap.capture_once()
    assert frame is not None
    decoded = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    assert decoded.getpixel((25, 25))[0] < 15
    assert decoded.getpixel((80, 80))[0] > 240
    # The image returned by the backend was not mutated in place.
    assert img.getpixel((25, 25)) == (255, 255, 255)


def test_capturer_masker_failure_fails_closed():
    img = _solid((80, 80), 200)
    backend = _FakeBackend([img])
    ring = FrameRing()

    class BoomMasker:
        def mask(self, image, display):
            raise CaptureError("enumeration failed")

    cap = Capturer(backend, _display(80, 80), _FakeClock(), ring, masker=BoomMasker())
    with pytest.raises(CaptureError, match="enumeration failed"):
        cap.capture_once()
    assert ring.newest() is None
    assert cap.stats["kept"] == 0


def test_capturer_native_png_forces_fresh_capture_next_frame():
    base = _solid((80, 80), 40)
    ocr_img = _solid((120, 120), 90)
    next_img = _solid((90, 90), 130)
    backend = _FakeBackend([base], fresh_images=[ocr_img, next_img])
    ring = FrameRing()
    cap = Capturer(
        backend,
        _display(80, 80),
        _FakeClock(),
        ring,
        gate=ChangeGate(threshold=1.5, heartbeat_s=10.0),
    )
    first = cap.capture_once()
    assert first is not None and first.width == 80
    assert backend.calls == 1 and backend.fresh_calls == 0

    png = cap.native_png()
    assert png is not None
    assert backend.fresh_calls == 1
    assert cap._force_fresh is True

    # The next capture must use grab_fresh (not the pending new_frame_only
    # fast path) so the frame consumed by native_png does not leave the ring
    # marked verified.
    second = cap.capture_once()
    assert second is not None and second.width == 90
    assert backend.fresh_calls == 2
    assert backend.calls == 1
    assert cap._force_fresh is False


def test_capturer_masking_failure_forces_fresh_and_skips_verified_update_on_none():
    base = _solid((60, 60), 50)
    backend = _FakeBackend([base, base], fresh_images=[None])
    ring = FrameRing()
    clock = _FakeClock()
    attempts = {"n": 0}

    class FlakyMasker:
        def mask(self, image, display):
            attempts["n"] += 1
            if attempts["n"] == 2:
                raise CaptureError("mask failed")
            return image

    cap = Capturer(
        backend,
        _display(60, 60),
        clock,
        ring,
        gate=ChangeGate(threshold=1.5, heartbeat_s=10.0),
        masker=FlakyMasker(),
    )
    first = cap.capture_once()
    assert first is not None
    ring.newest().meta["verified_t"] = 0.25

    clock.t = 1.0
    with pytest.raises(CaptureError, match="mask failed"):
        cap.capture_once()
    assert cap._force_fresh is True
    assert ring.newest().meta["verified_t"] == 0.25

    clock.t = 2.0
    # Forced grab_fresh returns None: do NOT mark the stale ring frame verified.
    assert cap.capture_once() is None
    assert backend.fresh_calls == 1
    assert backend.calls == 2
    assert ring.newest().meta["verified_t"] == 0.25
    assert cap._force_fresh is False


def test_capturer_encode_failure_forces_fresh_grab(monkeypatch):
    base = _solid((80, 80), 20)
    fresh = _solid((80, 80), 150)
    backend = _FakeBackend([base], fresh_images=[fresh])
    cap = Capturer(
        backend,
        _display(80, 80),
        _FakeClock(),
        gate=ChangeGate(threshold=1.5, heartbeat_s=10.0),
    )
    real_encode = capturer_mod.encode_jpeg
    attempts = {"n": 0}

    def flaky_encode(img, quality=70):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("encode failed")
        return real_encode(img, quality)

    monkeypatch.setattr(capturer_mod, "encode_jpeg", flaky_encode)
    with pytest.raises(RuntimeError, match="encode failed"):
        cap.capture_once()
    assert backend.calls == 1
    assert cap._force_fresh is True

    frame = cap.capture_once()
    assert frame is not None and frame.changed
    assert backend.fresh_calls == 1
    assert backend.calls == 1
    assert cap._force_fresh is False


def test_capturer_gate_exception_after_grab_forces_fresh():
    base = _solid((60, 60), 20)
    backend = _FakeBackend([base])
    ring = FrameRing()

    class BrokenGate:
        last_thumb = None
        last_kept_t = None

        def check(self, image, t):
            raise RuntimeError("gate failed")

    cap = Capturer(backend, _display(60, 60), _FakeClock(), ring, gate=BrokenGate())
    with pytest.raises(RuntimeError, match="gate failed"):
        cap.capture_once()
    assert cap._force_fresh is True
    assert ring.newest() is None


def test_capturer_native_png_uses_fresh_grab_and_masker():
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    backend = _FakeBackend([None], fresh_images=[img])
    masker = WindowMasker(
        ["keepassxc"],
        enumerator=lambda: [WindowRect(app="keepassxc", x=40, y=40, width=20, height=20)],
    )
    cap = Capturer(backend, _display(0, 0, 100, 100), _FakeClock(), masker=masker)
    result = cap.native_png()
    assert result is not None
    png, width, height = result
    assert (width, height) == (100, 100)
    assert backend.fresh_calls == 1
    decoded = Image.open(io.BytesIO(png)).convert("RGB")
    assert decoded.getpixel((50, 50)) == (0, 0, 0)
    assert decoded.getpixel((5, 5)) == (255, 255, 255)
    assert cap._force_fresh is True


# ---------------------------------------------------------------- DXGI backend


class _FakeCamera:
    def __init__(self, frames, *, fail_release: bool = False):
        self.frames = list(frames)
        self.calls = 0
        self.grab_kwargs: list[dict] = []
        self.is_released = False
        self.release_calls = 0
        self.fail_release = fail_release

    def grab(self, **kwargs):
        self.grab_kwargs.append(kwargs)
        index = min(self.calls, len(self.frames) - 1)
        self.calls += 1
        item = self.frames[index]
        if isinstance(item, Exception):
            raise item
        return item

    def release(self):
        self.release_calls += 1
        if self.fail_release:
            raise RuntimeError("release failed")
        self.is_released = True


def _fake_dxcam(outputs, *, create_camera, info=None, include_factory=True):
    mod = types.ModuleType("dxcam")
    metadata: dict[str, list] = {}
    lines: list[str] = []
    groups = []
    for device_idx, specs in enumerate(outputs):
        group = []
        for output_idx, spec in enumerate(specs):
            name, left, top, width, height, primary = spec[:6]
            rotation = spec[6] if len(spec) > 6 else 0
            coords = SimpleNamespace(left=left, top=top, right=left + width, bottom=top + height)
            desc_kwargs = {"DesktopCoordinates": coords, "DeviceName": name}
            if rotation is not None:
                desc_kwargs["Rotation"] = rotation
            group.append(
                SimpleNamespace(
                    devicename=name,
                    desc=SimpleNamespace(**desc_kwargs),
                    resolution=(width, height),
                )
            )
            metadata[name] = ["Fake Display", primary, []]
            lines.append(
                f"Device[{device_idx}] Output[{output_idx}]: "
                f"Res:({width}, {height}) Rot:0 Primary:{primary}\n"
            )
        groups.append(group)
    mod._creates = []
    mod._cameras = []

    def create(**kwargs):
        mod._creates.append(kwargs)
        camera = create_camera(kwargs)
        mod._cameras.append(camera)
        return camera

    mod.create = create
    mod.output_info = lambda: info if info is not None else "".join(lines)
    if include_factory:
        setattr(mod, "__factory", SimpleNamespace(outputs=groups, output_metadata=metadata))
    return mod


def _use_fake(monkeypatch, mod):
    monkeypatch.setattr(backends.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "dxcam", mod)
    monkeypatch.setattr(backends, "_winrt_capture_available", lambda: False)


def test_dxcam_new_frame_only_fast_path_and_grab_fresh(monkeypatch):
    frame = np.zeros((2, 3, 4), dtype=np.uint8)
    frame[0, 0] = (10, 20, 30, 255)
    camera = _FakeCamera([frame, None, frame])
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kw: camera,
    )
    _use_fake(monkeypatch, mod)
    backend = DxCamBackend()
    display = _display(0, 0, 3, 2)
    first = backend.grab(display, max_edge=1280)
    assert first.size == (3, 2)
    assert camera.grab_kwargs == [{"new_frame_only": False}]

    # Unchanged screen: new_frame_only returns None; skip PIL conversion entirely.
    assert backend.grab(display, max_edge=1280) is None
    assert camera.grab_kwargs == [{"new_frame_only": False}, {"new_frame_only": True}]

    # OCR/native_png asks for a fresh frame and bypasses the fast path.
    fresh = backend.grab_fresh(display, max_edge=1280)
    assert fresh.size == (3, 2)
    assert fresh.getpixel((0, 0)) == (30, 20, 10)
    assert camera.grab_kwargs[-1] == {"new_frame_only": False}


def test_dxcam_fresh_camera_none_frame_drops_and_retries(monkeypatch):
    frame = np.zeros((2, 3, 4), dtype=np.uint8)
    cameras = [_FakeCamera([None]), _FakeCamera([frame])]
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kw: cameras.pop(0),
    )
    _use_fake(monkeypatch, mod)
    backend = DxCamBackend()
    display = _display(0, 0, 3, 2)
    with pytest.raises(CaptureError, match="returned no frame"):
        backend.grab(display, max_edge=1280)
    assert mod._cameras[0].release_calls == 1
    image = backend.grab(display, max_edge=1280)
    assert image.size == (3, 2)
    assert len(mod._creates) == 2


def test_dxcam_fallback_retries_dxgi_after_cooldown(monkeypatch):
    from PIL import Image

    frame = np.zeros((2, 3, 4), dtype=np.uint8)
    frame[:, :] = (9, 8, 7, 255)
    cameras = [
        _FakeCamera([RuntimeError("lost 1")]),
        _FakeCamera([RuntimeError("lost 2")]),
        _FakeCamera([frame]),
    ]
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kw: cameras.pop(0),
    )
    _use_fake(monkeypatch, mod)
    closes: list[bool] = []

    class FakeMSS:
        name = "mss"

        def grab(self, display, max_edge):
            return Image.new("RGB", (4, 3), (1, 2, 3))

        def close(self):
            closes.append(True)

    monkeypatch.setattr(backends, "MSSBackend", FakeMSS)
    backend = DxCamBackend()
    assert backend.fallback_retry_s == 30.0
    assert backends.DX_FALLBACK_RETRY_S == 30.0
    backend.fallback_retry_s = 0.0
    display = _display(0, 0, 3, 2)

    with pytest.raises(CaptureError, match="dxcam grab failed"):
        backend.grab(display, max_edge=1280)
    assert backend.grab(display, max_edge=1280).size == (4, 3)  # mss fallback
    assert len(mod._creates) == 2

    # Cooldown elapsed: probe DXGI again and return to it once it works.
    recovered = backend.grab(display, max_edge=1280)
    assert recovered.size == (3, 2)
    assert recovered.getpixel((0, 0)) == (7, 8, 9)
    assert len(mod._creates) == 3
    assert backend._fallback is not None
    backend.close()
    assert closes == [True]


def test_dxcam_rotation_aware_output_matching(monkeypatch):
    info = "Device[0] Output[0]: Res:(64, 32) Rot:90 Primary:False\n"
    frame = np.zeros((64, 32, 4), dtype=np.uint8)
    mod = _fake_dxcam(
        [],
        include_factory=False,
        info=info,
        create_camera=lambda _kw: _FakeCamera([frame]),
    )
    _use_fake(monkeypatch, mod)
    backend = DxCamBackend()
    portrait = _display(200, 0, width=32, height=64, display_id=99, is_main=False)
    image = backend.grab(portrait, max_edge=1280)
    assert image.size == (32, 64)
    assert mod._creates[0]["output_idx"] == 0

    # The same output with no rotation does not match the portrait display.
    info_plain = "Device[0] Output[0]: Res:(64, 32) Rot:0 Primary:False\n"
    mod2 = _fake_dxcam(
        [],
        include_factory=False,
        info=info_plain,
        create_camera=lambda _kw: _FakeCamera([frame]),
    )
    _use_fake(monkeypatch, mod2)
    backend2 = DxCamBackend()
    with pytest.raises(CaptureError, match="does not match any DXGI output"):
        backend2.grab(portrait, max_edge=1280)


def test_dxcam_factory_rotation_enum_is_normalized(monkeypatch):
    # DXGI_MODE_ROTATION: 1 == IDENTITY, 2 == ROTATE90, 3 == ROTATE180, 4 == ROTATE270.
    assert backends._rotation_degrees(0) == 0
    assert backends._rotation_degrees(1) == 0
    assert backends._rotation_degrees(2) == 90
    assert backends._rotation_degrees(3) == 180
    assert backends._rotation_degrees(4) == 270
    assert backends._rotation_degrees("90") == 90
    assert backends._rotation_degrees("180") == 180
    assert backends._rotation_degrees("270") == 270

    mod = _fake_dxcam(
        [[("", 0, 0, 64, 32, False, 2)]],
        create_camera=lambda _kw: _FakeCamera([np.zeros((64, 32, 4), dtype=np.uint8)]),
    )
    _use_fake(monkeypatch, mod)
    backend = DxCamBackend()
    output = backend._outputs[0]
    assert output.rotation == 90
    portrait = _display(200, 0, width=32, height=64, display_id=99, is_main=False)
    assert backend._resolve_output(portrait) is output

    identity_mod = _fake_dxcam(
        [[("", 0, 0, 64, 32, False, 1)]],
        create_camera=lambda _kw: _FakeCamera([np.zeros((32, 64, 4), dtype=np.uint8)]),
    )
    _use_fake(monkeypatch, identity_mod)
    assert DxCamBackend()._outputs[0].rotation == 0


# ------------------------------------------------------------------ ChangeGate


def test_gate_thumbnail_resizes_before_grayscale():
    img = Image.new("RGB", (640, 480))
    draw = ImageDraw.Draw(img)
    for x in range(0, 640, 40):
        draw.rectangle([x, 0, x + 19, 480], fill=(220, 30, 60))
        draw.rectangle([x + 20, 0, x + 39, 480], fill=(20, 90, 230))
    expected = img.resize(THUMB, Image.Resampling.BILINEAR).convert("L")
    actual = thumbnail(img)
    assert actual.mode == "L" and actual.size == THUMB
    assert actual.tobytes() == expected.tobytes()


# ------------------------------------------------------------------ WindowMasker


def test_window_masker_maps_rects_with_display_offset_scale_and_clipping():
    img = Image.new("RGB", (400, 200), (255, 255, 255))
    display = _display(100, 50, width=200, height=100, scale=1.0)
    windows = [
        WindowRect(app="1Password.exe", x=140, y=70, width=40, height=30, pid=10),
        WindowRect(app="1password", x=50, y=40, width=60, height=20, pid=11),  # clipped to top-left
        WindowRect(app="notepad.exe", x=100, y=50, width=200, height=100, pid=12),
    ]
    masker = WindowMasker(["1Password.exe", "Bitwarden"], enumerator=lambda: windows)
    masked = masker.mask(img, display)
    assert masked is not img
    # First window: local (40,20)-(80,50) * 2x scale -> pixels (80,40)-(160,100).
    assert masked.getpixel((100, 60)) == (0, 0, 0)
    assert masked.getpixel((159, 99)) == (0, 0, 0)
    assert masked.getpixel((170, 60)) == (255, 255, 255)
    # Second window is clipped to pixels (0,0)-(20,20).
    assert masked.getpixel((2, 2)) == (0, 0, 0)
    assert masked.getpixel((25, 25)) == (255, 255, 255)
    # Non-matching app leaves the rest of the screen untouched.
    assert masked.getpixel((300, 150)) == (255, 255, 255)
    assert img.getpixel((100, 60)) == (255, 255, 255)


def test_window_masker_caches_enumeration_and_invalidates():
    calls = {"n": 0}
    windows = [WindowRect(app="1password.exe", x=0, y=0, width=10, height=10)]

    def enumerator():
        calls["n"] += 1
        return windows

    masker = WindowMasker(["1password"], ttl=60.0, enumerator=enumerator)
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    display = _display(0, 0, 100, 100)
    masker.mask(img, display)
    masker.mask(img, display)
    assert calls["n"] == 1
    masker.invalidate()
    masker.mask(img, display)
    assert calls["n"] == 2
    masker.ttl = 0.0
    masker.mask(img, display)
    assert calls["n"] == 3


def test_window_masker_fails_closed_when_configured_and_enumeration_fails():
    def broken():
        raise RuntimeError("EnumWindows failed")

    masker = WindowMasker(["1password"], enumerator=broken)
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    with pytest.raises(CaptureError, match="sensitive window masking failed"):
        masker.mask(img, _display(0, 0, 100, 100))

    # With no configured apps and no own-PID requirement, a failure is ignored.
    empty = WindowMasker([], enumerator=broken, include_own_pid=False)
    assert empty.mask(img, _display(0, 0, 100, 100)) is img


def test_window_masker_masks_own_pid_window_regardless_of_apps():
    windows = [
        WindowRect(app="airdrive-ui", x=20, y=20, width=30, height=30, pid=4321),
        WindowRect(app="other", x=60, y=60, width=20, height=20, pid=9999),
    ]
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    display = _display(0, 0, 100, 100)
    owner = WindowMasker([], enumerator=lambda: windows, own_pid=4321, include_own_pid=True)
    masked = owner.mask(img, display)
    assert masked.getpixel((30, 30)) == (0, 0, 0)
    assert masked.getpixel((70, 70)) == (255, 255, 255)

    no_own = WindowMasker([], enumerator=lambda: windows, own_pid=4321, include_own_pid=False)
    assert no_own.mask(img, display) is img


def test_make_masker_respects_config():
    disabled = SimpleNamespace(mask_sensitive_windows=False, sensitive_window_apps=["1password"])
    assert make_masker(disabled) is None
    enabled = SimpleNamespace(mask_sensitive_windows=True, sensitive_window_apps=["1Password"])
    masker = make_masker(enabled)
    assert isinstance(masker, WindowMasker)
    assert masker.apps == ("1Password",)
    assert "1password" in masker._app_set


def test_config_defaults_and_cwd_config_cannot_disable_masking():
    cfg = Config()
    assert cfg.mask_sensitive_windows is True
    assert "1password" in cfg.sensitive_window_apps
    assert "bitwarden" in cfg.sensitive_window_apps
    assert "keepassxc" in cfg.sensitive_window_apps

    sanitized = _untrusted({"mask_sensitive_windows": False, "display": 2, "max_edge": 800})
    assert "mask_sensitive_windows" not in sanitized
    assert "display" not in sanitized
    assert sanitized["max_edge"] == 800

    merged = _only_adds_exclusions(
        cfg, {"sensitive_window_apps": ["my-secret-app"], "mask_sensitive_windows": False}
    )
    assert merged["sensitive_window_apps"] == [*cfg.sensitive_window_apps, "my-secret-app"]


def test_capturer_controller_mode_grabs_native_and_downscales_bilinear():
    from airdrive.core.capture.shared import SharedFrameReader

    class NativeBackend:
        name = "native-fake"

        def __init__(self):
            self.max_edges = []
            # Two-pixel checkerboard at native 2x scale so bilinear sampling
            # is observable after 2x downscale (nearest aliases grid cells).
            arr = np.zeros((360, 640, 3), dtype=np.uint8)
            arr[0::2, 0::2] = (255, 0, 0)
            arr[1::2, 1::2] = (0, 0, 255)
            self.frame = Image.fromarray(arr, mode="RGB")

        def grab(self, display, max_edge=0):
            self.max_edges.append(max_edge)
            return self.frame.copy()

        def grab_fresh(self, display, max_edge=0):
            return self.grab(display, max_edge)

        def close(self):
            pass

    backend = NativeBackend()
    disp = DisplayGeometry(1, 0.0, 0.0, 320.0, 180.0, 1.0)
    cap = Capturer(backend, disp, SessionClock(), FrameRing(4), fps=30.0, max_edge=320)
    name = cap.begin_shared_frames()
    reader = None
    try:
        assert cap._controller_mode is True
        cap.capture_once()
        assert backend.max_edges == [0]
        reader = SharedFrameReader(name)
        snap = reader.read_latest(copy=True)
        assert snap is not None
        assert (snap.width, snap.height) == (320, 180)
        expected = np.asarray(
            backend.frame.resize((320, 180), Image.Resampling.BILINEAR)
        )
        assert np.array_equal(snap.array, expected)
    finally:
        if reader is not None:
            reader.close()
        cap.end_shared_frames(name)
        cap.stop()

"""Unit tests for the Windows dxcam backend and its fallbacks (no real DXGI)."""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from airdrive.core.capture import backends
from airdrive.core.capture.backends import CaptureError, DxCamBackend, make_backend
from airdrive.core.types import DisplayGeometry


class FakeCamera:
    def __init__(self, frame=None, *, fail_grab: Exception | None = None, fail_release: bool = False):
        self.frame = frame
        self.fail_grab = fail_grab
        self.fail_release = fail_release
        self.is_released = False
        self.grab_kwargs: list[dict] = []
        self.release_calls = 0
        self.stop_calls = 0

    def grab(self, **kwargs):
        self.grab_kwargs.append(kwargs)
        if self.fail_grab is not None:
            raise self.fail_grab
        if self.is_released:
            raise RuntimeError("camera already released")
        return self.frame

    def release(self):
        self.release_calls += 1
        if self.fail_release:
            raise RuntimeError("release failed")
        self.is_released = True

    def stop(self):
        self.stop_calls += 1


def _display(
    *,
    display_id: int = 1,
    x: float = 0,
    y: float = 0,
    width: float = 64,
    height: float = 32,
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


def _fake_dxcam(
    outputs_by_device,
    *,
    include_factory: bool = True,
    info: str | None = None,
    create_camera=None,
):
    """Build a fake dxcam module exposing output_info() and optionally __factory."""
    mod = types.ModuleType("dxcam")
    metadata: dict[str, list] = {}
    lines: list[str] = []
    groups = []
    for device_idx, specs in enumerate(outputs_by_device):
        group = []
        for output_idx, (name, left, top, width, height, primary) in enumerate(specs):
            coords = SimpleNamespace(left=left, top=top, right=left + width, bottom=top + height)
            output = SimpleNamespace(
                devicename=name,
                desc=SimpleNamespace(DesktopCoordinates=coords, DeviceName=name),
                resolution=(width, height),
            )
            group.append(output)
            metadata[name] = ["Fake Display", primary, []]
            lines.append(
                f"Device[{device_idx}] Output[{output_idx}]: "
                f"Res:({width}, {height}) Rot:0 Primary:{primary}\n"
            )
        groups.append(group)

    mod._creates: list[dict] = []
    mod._cameras: list[FakeCamera] = []

    def create(**kwargs):
        mod._creates.append(kwargs)
        camera = (
            create_camera(kwargs)
            if create_camera is not None
            else FakeCamera(np.zeros((2, 3, 4), dtype=np.uint8))
        )
        mod._cameras.append(camera)
        return camera

    mod.create = create
    mod.output_info = lambda: info if info is not None else "".join(lines)
    if include_factory:
        setattr(
            mod,
            "__factory",
            SimpleNamespace(outputs=groups, output_metadata=metadata),
        )
    return mod


def _use_fake(monkeypatch, mod, *, winrt: bool = False) -> None:
    monkeypatch.setattr(backends.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "dxcam", mod)
    # Keep legacy unit tests on the DXGI path; WinRT is covered explicitly.
    monkeypatch.setattr(backends, "_winrt_capture_available", lambda: bool(winrt))


# ------------------------------------------------------------------ selection


def test_make_backend_auto_prefers_dxcam_and_creates_camera_lazily(monkeypatch):
    mod = _fake_dxcam([[("\\\\.\\DISPLAY1", 0, 0, 64, 32, True)]])
    _use_fake(monkeypatch, mod)

    class NoMSS:
        def __init__(self):
            raise AssertionError("mss should not be constructed when dxcam initializes")

    monkeypatch.setattr(backends, "MSSBackend", NoMSS)

    backend = make_backend("auto")
    assert isinstance(backend, DxCamBackend)
    # Camera creation is deferred to grab(), which runs on the capturer thread.
    assert mod._creates == []


def test_make_backend_auto_falls_back_to_mss_when_dxcam_module_missing(monkeypatch):
    monkeypatch.setattr(backends.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "dxcam", None)

    class FakeMSS:
        name = "mss"

    monkeypatch.setattr(backends, "MSSBackend", FakeMSS)
    assert isinstance(make_backend("auto"), FakeMSS)


def test_make_backend_explicit_mss_ignores_available_dxcam(monkeypatch):
    mod = _fake_dxcam([[("\\\\.\\DISPLAY1", 0, 0, 64, 32, True)]])
    _use_fake(monkeypatch, mod)

    class FakeMSS:
        name = "mss"

    monkeypatch.setattr(backends, "MSSBackend", FakeMSS)
    assert isinstance(make_backend("mss"), FakeMSS)


def test_make_backend_auto_falls_back_when_dxcam_init_fails(monkeypatch):
    empty = _fake_dxcam([])
    _use_fake(monkeypatch, empty)

    class FakeMSS:
        name = "mss"

    monkeypatch.setattr(backends, "MSSBackend", FakeMSS)
    assert isinstance(make_backend("auto"), FakeMSS)


def test_make_backend_explicit_dxcam_raises_clear_error(monkeypatch):
    monkeypatch.setattr(backends.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "dxcam", None)
    with pytest.raises(CaptureError, match="dxcam"):
        make_backend("dxcam")

    empty = _fake_dxcam([])
    _use_fake(monkeypatch, empty)
    with pytest.raises(CaptureError, match="dxcam") as excinfo:
        make_backend("dxcam")
    assert "no DXGI outputs" in str(excinfo.value)


# ----------------------------------------------------------------------- grab


def test_grab_converts_bgra_to_rgb_and_uses_cached_dxcam_frame(monkeypatch):
    frame = np.zeros((2, 3, 4), dtype=np.uint8)
    frame[0, 0] = (10, 20, 30, 255)  # B, G, R, A
    frame[1, 2] = (1, 2, 3, 0)
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kwargs: FakeCamera(frame),
    )
    _use_fake(monkeypatch, mod)

    backend = DxCamBackend()
    display = _display(display_id=1, width=3, height=2)
    image = backend.grab(display, max_edge=1280)

    assert image.size == (3, 2)
    assert image.getpixel((0, 0)) == (30, 20, 10)
    assert image.getpixel((2, 1)) == (3, 2, 1)
    assert mod._creates == [
        {"backend": "dxgi", "output_idx": 0, "output_color": "RGB", "processor_backend": "numpy"}
    ]
    camera = mod._cameras[0]
    assert camera.grab_kwargs == [{"new_frame_only": False}]

    # After the first frame, dxcam is asked only for new frames. A fake camera
    # that always returns its frame still converts (an unchanged screen returns
    # None from real dxcam and is handled by the Capturer fast path).
    second = backend.grab(display, max_edge=1280)
    assert second.size == (3, 2)
    assert len(mod._creates) == 1
    assert camera.grab_kwargs == [{"new_frame_only": False}, {"new_frame_only": True}]


def test_grab_downscales_to_max_edge_and_preserves_aspect(monkeypatch):
    frame = np.zeros((32, 64, 4), dtype=np.uint8)
    frame[:, :] = (5, 6, 7, 255)
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 64, 32, True)]],
        create_camera=lambda _kwargs: FakeCamera(frame),
    )
    _use_fake(monkeypatch, mod)

    backend = DxCamBackend()
    display = _display(display_id=1, width=64, height=32)
    image = backend.grab(display, max_edge=16)
    assert image.size == (16, 8)


def test_primary_mapping_works_from_output_info_only(monkeypatch):
    info = (
        "Device[0] Output[0]: Res:(64, 32) Rot:0 Primary:True\n"
        "Device[0] Output[1]: Res:(32, 16) Rot:0 Primary:False\n"
    )
    frame = np.zeros((32, 64, 4), dtype=np.uint8)
    mod = _fake_dxcam(
        [],
        include_factory=False,
        info=info,
        create_camera=lambda _kwargs: FakeCamera(frame),
    )
    _use_fake(monkeypatch, mod)

    backend = DxCamBackend()
    # display_id is not in output_info; the primary flag still maps the main display.
    display = _display(display_id=99, width=1, height=1, is_main=True)
    image = backend.grab(display, max_edge=1280)
    assert image.size == (64, 32)
    assert mod._creates[0]["output_idx"] == 0


def test_secondary_display_maps_by_desktop_geometry_and_device_name(monkeypatch):
    mod = _fake_dxcam(
        [
            [
                ("\\\\.\\DISPLAY1", 0, 0, 64, 32, True),
                ("\\\\.\\DISPLAY2", 64, 0, 32, 16, False),
            ]
        ]
    )
    _use_fake(monkeypatch, mod)

    backend = DxCamBackend()
    secondary = _display(display_id=2, x=64, y=0, width=32, height=16, is_main=False)
    image = backend.grab(secondary, max_edge=1280)
    assert image.size == (3, 2)  # default fake camera frame
    assert mod._creates[0]["output_idx"] == 1

    # Rect matching also finds the secondary when the display id differs.
    backend2 = DxCamBackend()
    rect_only = _display(display_id=99, x=64, y=0, width=32, height=16, is_main=False)
    backend2.grab(rect_only, max_edge=1280)
    assert mod._creates[-1]["output_idx"] == 1


def test_unknown_display_raises_capture_error(monkeypatch):
    mod = _fake_dxcam([[("\\\\.\\DISPLAY1", 0, 0, 64, 32, True)]])
    _use_fake(monkeypatch, mod)
    backend = DxCamBackend()
    unknown = _display(display_id=5, x=500, y=0, width=800, height=600, is_main=False)
    with pytest.raises(CaptureError, match="does not match any DXGI output"):
        backend.grab(unknown, max_edge=1280)


def test_grab_failure_releases_camera_and_raises_capture_error(monkeypatch):
    frames = [FakeCamera(fail_grab=RuntimeError("access lost")), FakeCamera(np.zeros((2, 3, 4), dtype=np.uint8))]
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kwargs: frames.pop(0),
    )
    _use_fake(monkeypatch, mod)
    backend = DxCamBackend()
    display = _display(display_id=1, width=3, height=2)
    with pytest.raises(CaptureError, match="dxcam grab failed"):
        backend.grab(display, max_edge=1280)
    assert mod._cameras[0].release_calls == 1

    # The failed camera was dropped, so the next grab starts a fresh one.
    image = backend.grab(display, max_edge=1280)
    assert image.size == (3, 2)
    assert len(mod._cameras) == 2


def test_grab_repeated_failures_switch_to_mss_fallback(monkeypatch):
    from PIL import Image

    frames = [
        FakeCamera(fail_grab=RuntimeError("access lost 1")),
        FakeCamera(fail_grab=RuntimeError("access lost 2")),
    ]
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kwargs: frames.pop(0),
    )
    _use_fake(monkeypatch, mod)
    closes = []

    class FakeMSS:
        name = "mss"

        def grab(self, display, max_edge):
            return Image.new("RGB", (4, 3), (1, 2, 3))

        def close(self):
            closes.append(True)

    monkeypatch.setattr(backends, "MSSBackend", FakeMSS)
    backend = DxCamBackend()
    display = _display(display_id=1, width=3, height=2)
    with pytest.raises(CaptureError, match="dxcam grab failed"):
        backend.grab(display, max_edge=1280)
    # Second consecutive failure degrades to the portable mss backend.
    image = backend.grab(display, max_edge=1280)
    assert image.size == (4, 3)
    assert image.getpixel((0, 0)) == (1, 2, 3)
    # Subsequent grabs keep using the fallback without touching dxcam.
    creates = len(mod._creates)
    assert backend.grab(display, max_edge=1280).size == (4, 3)
    assert len(mod._creates) == creates
    backend.close()
    assert closes == [True]


def test_winrt_backend_uses_rgb_polling_for_fresh_frames(monkeypatch):
    class SequenceCamera(FakeCamera):
        def __init__(self, frames):
            super().__init__()
            self.frames = list(frames)

        def grab(self, **kwargs):
            self.grab_kwargs.append(kwargs)
            if not self.frames:
                return None
            return self.frames.pop(0)

    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0] = (30, 20, 10)
    rgb[1, 2] = (3, 2, 1)
    camera = SequenceCamera([None, rgb, None, rgb])
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kwargs: camera,
    )
    _use_fake(monkeypatch, mod, winrt=True)

    backend = DxCamBackend()
    display = _display(display_id=1, width=3, height=2)
    image = backend.grab(display, max_edge=1280)
    assert image.size == (3, 2)
    assert image.getpixel((0, 0)) == (30, 20, 10)
    assert image.getpixel((2, 1)) == (3, 2, 1)
    assert mod._creates[0]["backend"] == "winrt"
    assert mod._creates[0]["output_color"] == "RGB"
    assert camera.grab_kwargs == [{"new_frame_only": True}, {"new_frame_only": True}]

    # Static screen: WinRT polls once with new_frame_only and returns None.
    assert backend.grab(display, max_edge=1280) is None
    assert camera.grab_kwargs[-1] == {"new_frame_only": True}
    backend.close()
    assert camera.release_calls == 1


def test_winrt_create_failure_falls_back_to_dxgi(monkeypatch):
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[:, :] = (7, 8, 9)
    calls: list[dict] = []

    def create(kwargs):
        calls.append(kwargs)
        if kwargs.get("backend") == "winrt":
            raise RuntimeError("WinRT unavailable")
        return FakeCamera(frame)

    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=create,
    )
    _use_fake(monkeypatch, mod, winrt=True)
    backend = DxCamBackend()
    image = backend.grab(_display(display_id=1, width=3, height=2), max_edge=1280)
    assert image.getpixel((0, 0)) == (7, 8, 9)
    assert [c["backend"] for c in calls] == ["winrt", "dxgi"]
    assert backend._backend_preference == "dxgi"


def test_rgb_frame_conversion_accepts_three_channels():
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 1] = (11, 22, 33)
    image = backends._dxcam_frame_to_pil(rgb)
    assert image.size == (3, 2)
    assert image.getpixel((1, 0)) == (11, 22, 33)


# ---------------------------------------------------------------------- close


def test_close_releases_cameras_and_is_idempotent_and_safe(monkeypatch):
    cameras = [
        FakeCamera(np.zeros((2, 3, 4), dtype=np.uint8), fail_release=True),
        FakeCamera(np.zeros((2, 3, 4), dtype=np.uint8)),
    ]
    mod = _fake_dxcam(
        [[("\\\\.\\DISPLAY1", 0, 0, 3, 2, True)]],
        create_camera=lambda _kwargs: cameras.pop(0),
    )
    _use_fake(monkeypatch, mod)
    backend = DxCamBackend()
    display = _display(display_id=1, width=3, height=2)
    backend.grab(display, max_edge=1280)
    first = mod._cameras[0]

    backend.close()  # release() raises; close() must fall back to stop() and not raise.
    assert first.release_calls == 1
    assert first.stop_calls == 1

    backend.close()  # second close has nothing left to release.
    assert first.release_calls == 1

    backend.grab(display, max_edge=1280)
    second = mod._cameras[1]
    backend.close()
    assert second.release_calls == 1
    assert second.is_released is True


# ------------------------------------------------------------------- platforms


def test_dxcam_is_rejected_on_non_windows(monkeypatch):
    mod = _fake_dxcam([[("\\\\.\\DISPLAY1", 0, 0, 64, 32, True)]])
    monkeypatch.setattr(backends.sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "dxcam", mod)
    with pytest.raises(CaptureError, match="Windows-only"):
        DxCamBackend()
    with pytest.raises(CaptureError, match="Windows-only"):
        make_backend("dxcam")


@pytest.mark.skipif(sys.platform == "win32", reason="non-Windows host only")
def test_make_backend_auto_never_selects_dxcam_off_windows(monkeypatch):
    mod = _fake_dxcam([[("\\\\.\\DISPLAY1", 0, 0, 64, 32, True)]])
    monkeypatch.setitem(sys.modules, "dxcam", mod)

    class FakeMSS:
        name = "mss"

    monkeypatch.setattr(backends, "MSSBackend", FakeMSS)
    assert isinstance(make_backend("auto"), FakeMSS)


@pytest.mark.skipif(sys.platform != "win32", reason="real dxcam is Windows-only")
def test_real_dxcam_smoke_is_opt_in():
    if os.environ.get("AIRDRIVE_DXCAM_SMOKE") != "1":
        pytest.skip("set AIRDRIVE_DXCAM_SMOKE=1 to run the real DXGI smoke test")
    import dxcam

    assert callable(dxcam.create)
    assert callable(dxcam.output_info)

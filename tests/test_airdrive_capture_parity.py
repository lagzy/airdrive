"""Focused tests for capture gating, persistent MSS reuse and error recovery."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import pytest
from PIL import Image, ImageDraw

from airdrive.core.capture import capturer as capturer_mod
from airdrive.core.capture.backends import MSSBackend
from airdrive.core.capture.capturer import Capturer
from airdrive.core.capture.gate import ChangeGate
from airdrive.core.capture.ring import FrameRing
from airdrive.core.clock import SessionClock
from airdrive.core.types import DisplayGeometry


def _display(width: int = 320, height: int = 240) -> DisplayGeometry:
    return DisplayGeometry(display_id=1, x=0, y=0, width_pt=width, height_pt=height, scale=1.0)


def _solid(size: tuple[int, int] = (1600, 900), value: int = 40) -> Image.Image:
    return Image.new("RGB", size, (value, value, value))


def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached before timeout")


# ------------------------------------------------------------------ ChangeGate


def test_gate_tile_detects_small_local_change_and_meta_rect():
    gate = ChangeGate(threshold=1.5, heartbeat_s=10.0)
    base = _solid()
    keep, changed, score = gate.check(base, 0.0)
    assert (keep, changed, score) == (True, True, 255.0)

    # Same screen before the heartbeat: rejected.
    keep, changed, _ = gate.check(_solid(), 0.1)
    assert not keep and not changed

    # Small local patch: global mean stays under threshold, one tile spikes.
    local = _solid()
    ImageDraw.Draw(local).rectangle([600, 400, 660, 430], fill=(250, 250, 250))
    keep, changed, score = gate.check(local, 0.2)
    assert keep and changed
    assert score < gate.threshold
    assert gate.last_tile_score >= gate.tile_threshold
    assert gate.last_rect is not None and len(gate.last_rect) == 4

    # A quiet, unchanged frame is rejected until the heartbeat.
    keep, changed, _ = gate.check(local.copy(), 0.3)
    assert not keep and not changed
    assert gate.last_rect is None
    keep, changed, _ = gate.check(local.copy(), 10.3)
    assert keep and not changed


def test_gate_ignores_tiny_noise_but_keeps_global_changes():
    base = _solid((640, 480), 40)
    noisy = Image.new("RGB", base.size)
    px = noisy.load()
    for y in range(noisy.height):
        for x in range(noisy.width):
            v = 40 + ((x + y) & 1)  # +1 checkerboard compression-like noise
            px[x, y] = (v, v, v)

    gate = ChangeGate(threshold=1.5, heartbeat_s=10.0)
    assert gate.check(base, 0.0) == (True, True, 255.0)
    keep, changed, score = gate.check(noisy, 0.1)
    assert not keep and not changed
    assert score < gate.threshold
    assert gate.last_tile_score < gate.tile_threshold

    # A uniform small global shift still triggers the global threshold.
    global_shift = _solid((640, 480), 44)
    keep, changed, score = gate.check(global_shift, 0.2)
    assert keep and changed
    assert score >= gate.threshold
    assert gate.last_rect is None  # not represented as a tiny local change


# ------------------------------------------------------------------ MSSBackend


class _FakeShot:
    def __init__(self, width: int, height: int):
        self.size = (width, height)
        self.raw = bytes(width * height * 4)


def _install_fake_mss(monkeypatch, *, fail_first: int = 0):
    created: list = []
    lock = threading.Lock()
    remaining_failures = [fail_first]

    class FakeMSS:
        def __init__(self):
            self.owner = threading.get_ident()
            self.grabs = 0
            self.closed = 0
            with lock:
                created.append(self)

        def grab(self, region):
            assert threading.get_ident() == self.owner, "MSS instance used from another thread"
            self.grabs += 1
            with lock:
                if remaining_failures[0] > 0:
                    remaining_failures[0] -= 1
                    raise RuntimeError("transient grab failure")
            return _FakeShot(region["width"], region["height"])

        def close(self):
            self.closed += 1

    import mss

    monkeypatch.setattr(mss, "MSS", FakeMSS)
    return created


def test_mss_backend_reuses_instance_per_thread_and_closes(monkeypatch):
    created = _install_fake_mss(monkeypatch)
    backend = MSSBackend()
    display = _display(64, 48)

    first = backend.grab(display, 128)
    second = backend.grab(display, 128)
    assert first.size == second.size == (64, 48)
    assert len(created) == 1
    assert created[0].grabs == 2

    worker_result: dict = {}

    def worker():
        backend.grab(display, 128)
        worker_result["instances"] = len(created)
        worker_result["owner"] = threading.get_ident()
        backend.close()
        worker_result["closed_in_worker"] = created[-1].closed

    t = threading.Thread(target=worker)
    t.start()
    t.join(timeout=2)
    assert not t.is_alive()
    assert worker_result == {"instances": 2, "owner": created[1].owner, "closed_in_worker": 1}
    assert created[0].closed == 0

    backend.close()
    assert created[0].closed == 1
    # Closing drops the cached instance; the next grab opens a fresh one.
    backend.grab(display, 128)
    assert len(created) == 3
    backend.close()


def test_mss_backend_discards_failed_instance_for_clean_retry(monkeypatch):
    created = _install_fake_mss(monkeypatch, fail_first=1)
    backend = MSSBackend()
    display = _display(32, 24)

    with pytest.raises(RuntimeError, match="transient grab failure"):
        backend.grab(display, 64)
    assert len(created) == 1
    assert created[0].closed == 1

    img = backend.grab(display, 64)
    assert img.size == (32, 24)
    assert len(created) == 2
    assert created[1].grabs == 1
    backend.close()


# ------------------------------------------------------------------ Capturer


class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t


class _FakeBackend:
    name = "fake"

    def __init__(self, images: list[Image.Image]):
        self.images = images
        self.calls = 0
        self.fail = False
        self.closed = 0

    def grab(self, display, max_edge):
        self.calls += 1
        if self.fail:
            raise RuntimeError("grab failed")
        return self.images[min(self.calls - 1, len(self.images) - 1)]

    def close(self):
        self.closed += 1


def test_capturer_meta_heartbeat_and_local_diff():
    base = _solid((400, 300), 20)
    local = base.copy()
    ImageDraw.Draw(local).rectangle([100, 80, 124, 92], fill=(250, 250, 250))
    backend = _FakeBackend([base, base, local])
    clock = _FakeClock()
    ring = FrameRing()
    cap = Capturer(
        backend,
        _display(400, 300),
        clock,
        ring,
        gate=ChangeGate(threshold=1.5, heartbeat_s=5.0),
    )

    first = cap.capture_once()
    assert first is not None and first.changed
    assert first.meta["backend"] == "fake"
    assert first.meta["diff"] == first.diff
    assert "tile_diff" in first.meta
    assert "grab_ms" in first.meta and "encode_ms" in first.meta

    clock.t = 0.1
    assert cap.capture_once() is None
    assert ring.newest().meta["verified_t"] == 0.1

    clock.t = 0.2
    changed = cap.capture_once()
    assert changed is not None and changed.changed
    assert changed.diff < 1.5
    assert changed.meta["tile_diff"] >= 6.0
    rect = changed.meta["changed_rect"]
    assert len(rect) == 4 and rect[2] > 0 and rect[3] > 0

    clock.t = 5.2
    heartbeat = cap.capture_once()
    assert heartbeat is not None and not heartbeat.changed
    assert heartbeat.meta["tile_diff"] == 0.0
    assert "changed_rect" not in heartbeat.meta
    assert cap.stats["grabs"] == 4
    assert cap.stats["kept"] == 3


def test_capturer_encode_failure_restores_gate_state(monkeypatch):
    base = _solid((320, 240), 30)
    backend = _FakeBackend([base])
    cap = Capturer(backend, _display(), _FakeClock(), gate=ChangeGate())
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
    assert cap.gate.last_thumb is None
    assert cap.stats["grabs"] == 1
    assert cap.stats["kept"] == 0
    assert cap.stats["encode_ms"] >= 0.0

    frame = cap.capture_once()
    assert frame is not None and frame.changed
    assert cap.stats["grabs"] == 2
    assert cap.stats["kept"] == 1


def test_capturer_rolling_stats_bounded():
    base = _solid((160, 120), 10)
    other = _solid((160, 120), 200)
    backend = _FakeBackend([base if i % 2 == 0 else other for i in range(45)])
    clock = _FakeClock()
    cap = Capturer(backend, _display(160, 120), clock, gate=ChangeGate(heartbeat_s=50.0))
    for _ in range(45):
        clock.t += 0.5
        cap.capture_once()
    assert cap.stats["grabs"] == 45
    assert cap.stats["kept"] == 45
    assert len(cap._grab_timing._samples) == 32
    assert len(cap._encode_timing._samples) == 32
    assert cap.stats["grab_ms"] >= 0.0
    assert cap.stats["encode_ms"] >= 0.0
    assert cap.stats["last_grab_ms"] >= 0.0
    assert cap.stats["last_encode_ms"] >= 0.0


def test_capturer_retries_transient_errors_reports_once_and_recovers():
    base = _solid((240, 180), 30)
    other = _solid((240, 180), 210)
    backend = _FakeBackend([base, other])
    clock = SessionClock()
    ring = FrameRing()
    lost: list[int] = []

    def on_lost():
        lost.append(1)
        raise AssertionError("callback error must not kill capture")

    # Start failing before any frame exists: retries happen, callback waits.
    backend.fail = True
    cap = Capturer(
        backend,
        _display(240, 180),
        clock,
        ring,
        fps=50.0,
        gate=ChangeGate(heartbeat_s=0.05),
        on_capture_lost=on_lost,
        retry_backoff_s=0.005,
        max_backoff_s=0.02,
    )
    cap.start()
    try:
        _wait_until(lambda: cap.stats["errors"] >= 2)
        assert lost == []
        assert cap.last_error == "grab failed"

        backend.fail = False
        _wait_until(lambda: ring.newest() is not None)
        assert lost == []
        assert cap.stats["grabs"] >= 1

        # Persistent failure after a frame: report once, keep retrying.
        backend.fail = True
        _wait_until(lambda: lost == [1])
        errors_at_loss = cap.stats["errors"]
        _wait_until(lambda: cap.stats["errors"] >= errors_at_loss + 3)
        assert lost == [1]

        # Recovery keeps the same thread/cumulative stats and pushes frames.
        kept_before = cap.stats["kept"]
        backend.fail = False
        _wait_until(lambda: cap.stats["kept"] > kept_before)
        assert cap.stats["grabs"] >= 2
        assert cap.stats["kept"] >= 2
        assert cap.last_error == "grab failed"
    finally:
        cap.stop()
    assert backend.closed == 1

"""Continuous change-gated capture loop on a background thread."""

from __future__ import annotations

import io
import threading
import time
from collections import deque
from typing import Callable

from PIL import Image

from ..clock import SessionClock
from ..types import DisplayGeometry, Frame
from .gate import ChangeGate, downscale, encode_jpeg, fit_size
from .ring import FrameRing

_MISSING = object()
_NATIVE_CACHE_S = 0.3


def _encode_png(img: Image.Image) -> bytes:
    """Encode an image as PNG (fast compression; OCR consumes the bytes)."""
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class _RollingAverage:
    """Bounded mean of recent timing samples (no unbounded growth)."""

    __slots__ = ("_samples", "_total")

    def __init__(self, maxlen: int = 32):
        self._samples: deque[float] = deque(maxlen=maxlen)
        self._total = 0.0

    def add(self, value: float) -> float:
        if len(self._samples) == self._samples.maxlen:
            self._total -= self._samples[0]
        self._samples.append(value)
        self._total += value
        return self._total / len(self._samples)


class Capturer:
    """Grabs the chosen display at up to `fps`, keeps changed (or heartbeat)
    frames, encodes them to JPEG and pushes them into a FrameRing."""

    def __init__(
        self,
        backend,
        display: DisplayGeometry,
        clock: SessionClock,
        ring: FrameRing | None = None,
        *,
        fps: float = 4.0,
        max_edge: int = 1280,
        jpeg_quality: int = 70,
        gate: ChangeGate | None = None,
        on_frame: Callable[[Frame], None] | None = None,
        on_capture_lost: Callable[[], None] | None = None,
        retry_backoff_s: float = 0.1,
        max_backoff_s: float = 2.0,
        masker=None,
    ):
        self.backend = backend
        self.display = display
        self.clock = clock
        self.ring = ring or FrameRing()
        self.fps = fps
        self.max_edge = max_edge
        self.jpeg_quality = jpeg_quality
        self.gate = gate or ChangeGate()
        self.on_frame = on_frame
        self.on_capture_lost = on_capture_lost
        self.masker = masker
        self.retry_backoff_s = max(0.0, retry_backoff_s)
        self.max_backoff_s = max(self.retry_backoff_s, max_backoff_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._native_lock = threading.Lock()
        self._native_png: tuple[bytes, int, int] | None = None
        self._native_at = -1.0
        self._native_seq: int | None = None
        self._grab_timing = _RollingAverage()
        self._encode_timing = _RollingAverage()
        self.stats = {
            "grabs": 0,
            "kept": 0,
            "errors": 0,
            "grab_ms": 0.0,  # rolling mean of recent grabs
            "encode_ms": 0.0,  # rolling mean of recent encodes
            "last_grab_ms": 0.0,
            "last_encode_ms": 0.0,
        }
        self.last_error: str | None = None
        self._consecutive_errors = 0
        self._lost_reported = False
        # Set when a frame was consumed or lost outside the normal delivery
        # path (native_png grab, mask/gate/encode failure). The next capture
        # then forces a fresh grab so a stale ring frame is not marked verified.
        self._force_fresh = False
        # Optional controller shared-memory frame channel. While enabled the
        # capture loop publishes raw RGB frames at high fps without running
        # the change gate / JPEG encode / ring push, so a sandboxed controller
        # process can read live frames without opening a second DXGI consumer.
        self._shared_lock = threading.RLock()
        self._shared_writer = None
        self._controller_mode = False
        self._last_shared_img = None
        self._last_shared_heartbeat = 0.0

    def _record_grab_ms(self, value: float) -> None:
        self.stats["last_grab_ms"] = value
        self.stats["grab_ms"] = round(self._grab_timing.add(value), 1)

    def _record_encode_ms(self, value: float) -> None:
        self.stats["last_encode_ms"] = value
        self.stats["encode_ms"] = round(self._encode_timing.add(value), 1)

    def set_fps(self, fps: float) -> None:
        """Change the capture cadence; the loop reads `self.fps` every pass."""
        self.fps = max(0.1, float(fps))

    def begin_shared_frames(self, width: int | None = None, height: int | None = None) -> str:
        """Start publishing raw frames to a shared-memory buffer.

        Uses the current ring frame's dimensions when available (the exact
        screenshot pixel space controllers receive), otherwise computes the
        downscaled display size. Returns the shared-memory name.
        """
        from .gate import fit_size
        from .shared import SharedFrameWriter

        with self._shared_lock:
            if self._shared_writer is not None:
                return self._shared_writer.name
            w = h = 0
            latest = None
            try:
                latest = self.ring.newest()
            except Exception:
                latest = None
            if latest is not None:
                try:
                    w, h = int(latest.width), int(latest.height)
                except Exception:
                    w = h = 0
            if w <= 0 or h <= 0:
                nw = max(1, int(round(float(self.display.native_width))))
                nh = max(1, int(round(float(self.display.native_height))))
                if self.max_edge and int(self.max_edge) > 0:
                    w, h = fit_size(nw, nh, int(self.max_edge))
                else:
                    w, h = nw, nh
            if width and width > w:
                w = int(width)
            if height and height > h:
                h = int(height)
            writer = SharedFrameWriter.create(max_width=int(w), max_height=int(h), slots=3)
            self._shared_writer = writer
            self._controller_mode = True
            self._last_shared_img = None
            self._last_shared_heartbeat = 0.0
            # Force one fresh grab on the very next loop pass so a static
            # screen still publishes a first frame for the controller.
            self._force_fresh = True
            return writer.name

    def _publish_shared_heartbeat(self, t: float) -> None:
        """Republish the last image at <=2 Hz while the screen is static.

        Lets controller readers distinguish a static screen from a wedged
        capture loop (seq would otherwise freeze forever).
        """
        now = time.monotonic()
        with self._shared_lock:
            writer = self._shared_writer
            img = self._last_shared_img
            if writer is None or img is None:
                return
            if now - self._last_shared_heartbeat < 0.5:
                return
            try:
                if getattr(img, "mode", "") != "RGB":
                    img = img.convert("RGB")
                writer.write(img, time.time())
            except Exception as exc:
                self.last_error = f"shared heartbeat write failed: {type(exc).__name__}: {exc}"
            self._last_shared_heartbeat = now

    def end_shared_frames(self, name: str | None = None) -> None:
        """Stop publishing shared frames and release the shared memory."""
        with self._shared_lock:
            writer = self._shared_writer
            if writer is None:
                self._controller_mode = False
                return
            if name is not None and str(name) != str(writer.name):
                # A newer buffer was already installed; leave it untouched.
                return
            self._shared_writer = None
            self._controller_mode = False
            self._last_shared_img = None
            self._last_shared_heartbeat = 0.0
            # The ring still holds pre-controller pixels. Force the next normal
            # capture to grab a fresh frame and drop any stale verified mark.
            self._force_fresh = True
            try:
                newest = self.ring.newest()
                if newest is not None:
                    newest.meta.pop("verified_t", None)
            except Exception:
                pass
            try:
                writer.close()
            except Exception:
                pass

    def _mask(self, img: Image.Image) -> Image.Image:
        masker = self.masker
        if masker is None:
            return img
        mask = getattr(masker, "mask", None)
        if callable(mask):
            masked = mask(img, self.display)
        elif callable(masker):
            masked = masker(img, self.display)
        else:
            apply = getattr(masker, "apply", None)
            if callable(apply):
                masked = apply(img, self.display)
            else:
                raise TypeError("capturer masker must expose mask(img, display) or be callable")
        return img if masked is None else masked

    def native_png(self, frame_seq: int | None = None) -> tuple[bytes, int, int] | None:
        """Grab the display at native resolution as PNG bytes.

        Returns ``(png, native_w, native_h)`` for OCR fallback when a
        downscaled frame misses a label. When ``frame_seq`` (or the ring's
        newest sequence) is known the short cache is keyed to that frame so
        back-to-back OCR misses on a newer frame never reuse old pixels;
        failures return None instead of raising.
        """
        with self._native_lock:
            now = time.monotonic()
            seq = frame_seq
            if seq is None:
                ring = getattr(self, "ring", None)
                try:
                    newest = ring.newest() if ring is not None else None
                    seq = getattr(newest, "seq", None) if newest is not None else None
                except Exception:
                    seq = None
            if self._native_png is not None and self._native_at >= 0.0:
                if seq is not None:
                    if self._native_seq == seq:
                        return self._native_png
                elif self._native_seq is None and now - self._native_at < _NATIVE_CACHE_S:
                    return self._native_png
            try:
                fresh = getattr(self.backend, "grab_fresh", None)
                if callable(fresh):
                    # This grab may consume DXGI's pending new frame; make the
                    # next capture request another fresh frame for the ring.
                    self._force_fresh = True
                    img = fresh(self.display, 0)
                else:
                    img = self.backend.grab(self.display, 0)
                if img is None:
                    raise RuntimeError("capture backend returned no frame")
                img = self._mask(img)
                result = (_encode_png(img), int(img.width), int(img.height))
            except Exception:
                self._native_png = None
                self._native_at = -1.0
                self._native_seq = None
                return None
            self._native_png = result
            self._native_at = time.monotonic()
            self._native_seq = seq
            return result

    def capture_once(self) -> Frame | None:
        t = self.clock.now()
        force_fresh = bool(self._force_fresh)
        with self._shared_lock:
            controller_mode = bool(self._controller_mode)
        # Controllers receive a 30 fps shared stream; skip the backend's
        # bilinear resize and downscale with nearest-neighbour below instead
        # (much faster than PIL bilinear while remaining accurate for vision).
        target_max_edge = 0 if controller_mode else self.max_edge
        t0 = time.monotonic()
        try:
            if force_fresh:
                fresh = getattr(self.backend, "grab_fresh", None)
                if callable(fresh):
                    img: Image.Image | None = fresh(self.display, target_max_edge)
                else:
                    img = self.backend.grab(self.display, target_max_edge)
                self._force_fresh = False
            else:
                img = self.backend.grab(self.display, target_max_edge)
        except Exception:
            # A failed grab may have consumed or lost the pending frame.
            self._force_fresh = True
            raise
        t1 = time.monotonic()
        grab_ms = round((t1 - t0) * 1000, 1)
        self.stats["grabs"] += 1
        self._record_grab_ms(grab_ms)
        if img is None:
            if force_fresh:
                # A forced grab returned no image: do not claim the previously
                # consumed/stale ring frame was verified just now.
                return None
            with self._shared_lock:
                shared_mode = bool(self._controller_mode)
                forced_after = bool(self._force_fresh)
            if forced_after:
                # end_shared_frames() ran concurrently and wants a fresh grab
                # before this ring frame may be trusted.
                return None
            if shared_mode:
                # Static screen in controller mode: keep the shared sequence
                # alive as a heartbeat and never mark the pre-controller ring
                # frame as freshly verified.
                self._publish_shared_heartbeat(t)
                return None
            # DXGI new_frame_only fast path: nothing changed since the last
            # delivered frame. Record that the screen was verified now without
            # converting pixels or touching the change gate.
            newest = self.ring.newest()
            if newest is not None:
                newest.meta["verified_t"] = t
            return None
        try:
            img = self._mask(img)
            if self._controller_mode:
                with self._shared_lock:
                    writer = self._shared_writer
                    if writer is not None:
                        try:
                            if getattr(img, "mode", "") != "RGB":
                                img = img.convert("RGB")
                            if self.max_edge and int(self.max_edge) > 0:
                                target_size = fit_size(img.width, img.height, int(self.max_edge))
                                if img.size != target_size:
                                    # Bilinear preserves the periodic cell
                                    # profile that find_board_grid relies on;
                                    # nearest-neighbour aliases 44px cells at
                                    # 1920->1280 and breaks grid detection.
                                    img = downscale(img, int(self.max_edge))
                            if img.width > writer.max_width or img.height > writer.max_height:
                                raise ValueError(
                                    f"controller frame {img.width}x{img.height} exceeds "
                                    f"shared buffer {writer.max_width}x{writer.max_height}"
                                )
                            writer.write(img, time.time())
                            self._last_shared_img = img
                            self._last_shared_heartbeat = time.monotonic()
                        except Exception as exc:
                            # Shared-memory publish failure must not kill the
                            # main capture loop; the controller will report a
                            # stale/missing frame instead.
                            self.last_error = f"shared frame write failed: {type(exc).__name__}: {exc}"
                # Skip change gate, JPEG encoding and ring update while the
                # controller owns the screen at high fps.
                return None
            prev_thumb = getattr(self.gate, "last_thumb", _MISSING)
            prev_kept_t = getattr(self.gate, "last_kept_t", _MISSING)
            keep, changed, score = self.gate.check(img, t)
            tile_diff = round(float(getattr(self.gate, "last_tile_score", 0.0)), 2)
            changed_rect = getattr(self.gate, "last_rect", None)
            if not keep:
                # The screen still matches the newest kept frame: record that so the
                # observation clock measures real staleness, not gate hold time.
                newest = self.ring.newest()
                if newest is not None:
                    newest.meta["verified_t"] = t
                return None
            reused_jpeg = False
            encode_start = time.monotonic()
            if not changed:
                newest = self.ring.newest()
                if (
                    newest is not None
                    and newest.width == img.width
                    and newest.height == img.height
                ):
                    # Heartbeat on an unchanged screen: reuse the previous JPEG
                    # bytes instead of re-encoding identical pixels.
                    jpeg = newest.jpeg
                    reused_jpeg = True
                else:
                    try:
                        jpeg = encode_jpeg(img, self.jpeg_quality)
                    except Exception:
                        encode_ms = round((time.monotonic() - encode_start) * 1000, 1)
                        self._record_encode_ms(encode_ms)
                        # Do not consume the gate state for a frame that was never kept;
                        # the retry must still see this screen as changed.
                        if prev_thumb is not _MISSING:
                            self.gate.last_thumb = prev_thumb
                        if prev_kept_t is not _MISSING:
                            self.gate.last_kept_t = prev_kept_t
                        raise
            else:
                try:
                    jpeg = encode_jpeg(img, self.jpeg_quality)
                except Exception:
                    encode_ms = round((time.monotonic() - encode_start) * 1000, 1)
                    self._record_encode_ms(encode_ms)
                    if prev_thumb is not _MISSING:
                        self.gate.last_thumb = prev_thumb
                    if prev_kept_t is not _MISSING:
                        self.gate.last_kept_t = prev_kept_t
                    raise
            encode_ms = 0.0 if reused_jpeg else round((time.monotonic() - encode_start) * 1000, 1)
            self._record_encode_ms(encode_ms)
            self.stats["kept"] += 1
            meta = {
                "grab_ms": grab_ms,
                "encode_ms": encode_ms,
                "backend": self.backend.name,
                "diff": round(score, 2),
                "tile_diff": tile_diff,
            }
            if changed_rect is not None:
                meta["changed_rect"] = list(changed_rect)
            if reused_jpeg:
                meta["reused_jpeg"] = True
            frame = Frame(
                jpeg=jpeg,
                width=img.width,
                height=img.height,
                t=t,
                display=self.display,
                changed=changed,
                diff=round(score, 2),
                meta=meta,
            )
            self.ring.push(frame)
            if self.on_frame:
                self.on_frame(frame)
            return frame
        except Exception:
            # Masking, gate, encode or callback failed after the grab: the
            # screen still needs a fresh capture on the retry.
            self._force_fresh = True
            raise

    def _report_capture_lost(self) -> None:
        # Before the first frame there is no stale observation to act on.
        # Report once per failure streak; callback errors must not kill capture.
        if self._lost_reported or self.on_capture_lost is None:
            return
        if self._stop.is_set() or self.ring.newest() is None:
            return
        self._lost_reported = True
        try:
            self.on_capture_lost()
        except Exception:
            pass

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                # Read fps every pass so set_fps() can speed up while a task
                # runs (partials/voice) and slow down when idle.
                period = 1.0 / max(float(self.fps), 0.1)
                start = time.monotonic()
                failed = False
                try:
                    self.capture_once()
                except Exception as exc:
                    failed = True
                    self.stats["errors"] += 1
                    self.last_error = str(exc)
                    self._consecutive_errors += 1
                    self._report_capture_lost()
                else:
                    self._consecutive_errors = 0
                    self._lost_reported = False
                if self._stop.is_set():
                    break
                if failed:
                    shift = min(self._consecutive_errors - 1, 8)
                    backoff = max(period, self.retry_backoff_s * (2**shift))
                    delay = min(self.max_backoff_s, backoff)
                    self._stop.wait(max(0.0, delay))
                else:
                    # Re-read fps while waiting so set_fps() (fast during a
                    # task, slow when idle) takes effect promptly.
                    while not self._stop.is_set():
                        current_period = 1.0 / max(float(self.fps), 0.1)
                        remaining = current_period - (time.monotonic() - start)
                        if remaining <= 0:
                            break
                        self._stop.wait(min(remaining, 0.05))
        finally:
            close = getattr(self.backend, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def start(self) -> "Capturer":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="airdrive-capture", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self.end_shared_frames()
        except Exception:
            pass
        with self._native_lock:
            self._native_png = None
            self._native_at = -1.0
            self._native_seq = None

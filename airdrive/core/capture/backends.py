"""Screen grab backends. Each returns a PIL image already at the target size.

- ScreenCaptureKit (macOS 14+): SCScreenshotManager with an SCContentFilter
  that can exclude apps by bundle id. The GPU scales to the target size, so a
  5K display costs about the same as a 1280 px one.
- mss: portable fallback (CGWindowListCreateImage on macOS). Scales on CPU.
- dxcam (Windows 10+): DXGI Desktop Duplication through numpy. mss stays the
  fallback when DXGI is unavailable (RDP, headless, old drivers).
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import threading
import time

from PIL import Image

from ..types import DisplayGeometry
from .gate import downscale, fit_size


class CaptureError(RuntimeError):
    pass


# How long dxcam waits on the mss fallback before probing DXGI again.
DX_FALLBACK_RETRY_S = 30.0


def _maybe_downscale(img: Image.Image, max_edge: int | None) -> Image.Image:
    """Downscale unless max_edge is None/0 (native-resolution grab)."""
    if max_edge is None or int(max_edge) <= 0:
        return img
    return downscale(img, int(max_edge))


def _cgimage_to_pil(cgimage) -> Image.Image:
    import Quartz as Q

    w = Q.CGImageGetWidth(cgimage)
    h = Q.CGImageGetHeight(cgimage)
    bpr = Q.CGImageGetBytesPerRow(cgimage)
    data = Q.CGDataProviderCopyData(Q.CGImageGetDataProvider(cgimage))
    img = Image.frombuffer("RGBA", (w, h), bytes(data), "raw", "BGRA", bpr, 1)
    return img.convert("RGB")


def _wait(fn, timeout: float = 5.0):
    """Call an ObjC API that takes a completion handler; block for its result."""
    done = threading.Event()
    box: dict = {}

    def handler(*args):
        box["args"] = args
        done.set()

    fn(handler)
    if not done.wait(timeout):
        raise CaptureError("ScreenCaptureKit timed out")
    return box["args"]


class SCKBackend:
    name = "screencapturekit"

    def __init__(self, exclude_bundle_ids: list[str] | None = None, shows_cursor: bool = True):
        import ScreenCaptureKit  # noqa: F401  (import check)

        self.exclude = set(exclude_bundle_ids or [])
        self.shows_cursor = shows_cursor
        self._filter = None
        self._filter_display: int | None = None
        self._filter_at = 0.0

    def _content(self):
        import ScreenCaptureKit as SCK

        content, error = _wait(
            lambda h: (
                SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                    False, True, h
                )
            )
        )
        if content is None:
            raise CaptureError(f"no shareable content (Screen Recording permission?): {error}")
        return content

    def _get_filter(self, display: DisplayGeometry):
        import ScreenCaptureKit as SCK

        now = time.monotonic()
        if self._filter is not None and self._filter_display == display.display_id and now - self._filter_at < 5.0:
            return self._filter
        content = self._content()
        sc_display = next((d for d in content.displays() if int(d.displayID()) == display.display_id), None)
        if sc_display is None:
            raise CaptureError(f"display {display.display_id} not shareable")
        apps = [a for a in content.applications() if a.bundleIdentifier() in self.exclude]
        self._filter = SCK.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(
            sc_display, apps, []
        )
        self._filter_display = display.display_id
        self._filter_at = now
        return self._filter

    def grab(self, display: DisplayGeometry, max_edge: int | None = 0) -> Image.Image:
        import ScreenCaptureKit as SCK

        filt = self._get_filter(display)
        native_w = int(display.width_pt * display.scale)
        native_h = int(display.height_pt * display.scale)
        if max_edge is None or int(max_edge) <= 0:
            w, h = native_w, native_h
        else:
            w, h = fit_size(native_w, native_h, int(max_edge))
        cfg = SCK.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(w)
        cfg.setHeight_(h)
        cfg.setShowsCursor_(self.shows_cursor)
        cfg.setScalesToFit_(True)
        image, error = _wait(
            lambda hnd: SCK.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(filt, cfg, hnd)
        )
        if image is None:
            raise CaptureError(f"capture failed: {error}")
        return _cgimage_to_pil(image)


class MSSBackend:
    name = "mss"

    def __init__(self) -> None:
        import mss

        # mss objects hold native display/GDI resources and are thread-affine
        # (the Xlib backend may only be used on the thread that created it).
        # Keep one persistent instance per calling thread instead of creating
        # a fresh one for every grab; close() releases this thread's instance.
        self._mss = mss.MSS
        self._local = threading.local()

    def _get_sct(self):
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = self._mss()
            self._local.sct = sct
        return sct

    def close(self) -> None:
        """Release the mss instance owned by the calling thread."""
        sct = getattr(self._local, "sct", None)
        self._local.sct = None
        if sct is not None:
            close = getattr(sct, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def grab(self, display: DisplayGeometry, max_edge: int | None = 0) -> Image.Image:
        region = {
            "left": int(display.x),
            "top": int(display.y),
            "width": int(display.width_pt),
            "height": int(display.height_pt),
        }
        sct = self._get_sct()
        try:
            shot = sct.grab(region)
        except Exception:
            # A failed grab may have left the native connection wedged;
            # discard this thread's instance so the retry starts clean.
            self.close()
            raise
        # ScreenShot.raw is the same BGRx pixels as .bgra without making a
        # second bytes copy. Pillow still converts BGRx to packed RGB here;
        # that is required before the resize.
        pixels = getattr(shot, "raw", None)
        if pixels is None:
            pixels = shot.bgra
        img = Image.frombytes("RGB", shot.size, pixels, "raw", "BGRX")
        return _maybe_downscale(img, max_edge)


class _DxOutput:
    """One DXGI output as reported by dxcam."""

    __slots__ = (
        "device_idx",
        "output_idx",
        "width",
        "height",
        "left",
        "top",
        "right",
        "bottom",
        "device_name",
        "is_primary",
        "rotation",
    )

    def __init__(
        self,
        device_idx: int,
        output_idx: int,
        *,
        width: int | None = None,
        height: int | None = None,
        left: int | None = None,
        top: int | None = None,
        right: int | None = None,
        bottom: int | None = None,
        device_name: str = "",
        is_primary: bool | None = None,
        rotation: int = 0,
    ) -> None:
        self.device_idx = device_idx
        self.output_idx = output_idx
        self.width = width
        self.height = height
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom
        self.device_name = device_name
        self.is_primary = is_primary
        self.rotation = rotation


_DX_OUTPUT_INFO = re.compile(
    r"Device\[(\d+)\]\s+Output\[(\d+)\]:\s*Res:\(\s*(\d+)\s*,\s*(\d+)\s*\)"
    r"(?:\s+Rot:\s*(\d+))?(?:\s+Primary:\s*(True|False))?"
)


def _device_number(name: str) -> int | None:
    """Trailing number of a Windows device name (`\\\\.\\DISPLAY2` -> 2)."""
    match = re.search(r"(\d+)$", name or "")
    return int(match.group(1)) if match else None


def _as_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# DXGI_MODE_ROTATION: 0 UNSPECIFIED, 1 IDENTITY, 2 ROTATE90, 3 ROTATE180,
# 4 ROTATE270. dxcam output_info prints degrees (0/90/180/270) instead.
_DXGI_MODE_ROTATION_DEGREES = {0: 0, 1: 0, 2: 90, 3: 180, 4: 270}


def _rotation_degrees(value) -> int:
    """Normalize a DXGI rotation (degrees or DXGI_MODE_ROTATION enum) to 0/90/180/270."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    if number in (90, 180, 270):
        return number
    if number in _DXGI_MODE_ROTATION_DEGREES:
        return _DXGI_MODE_ROTATION_DEGREES[number]
    return (round(number / 90) * 90) % 360


def _output_matches_size(output: _DxOutput, width: int, height: int) -> bool:
    """Match a display's physical size to an output, including 90/270 rotation."""
    if output.width is None or output.height is None:
        return False
    if output.width == width and output.height == height:
        return True
    if output.rotation % 180 == 90 and output.height == width and output.width == height:
        return True
    return False


def _discover_dxcam_outputs(dxcam) -> list[_DxOutput]:
    """Enumerate dxcam's DXGI outputs, preferring its rich output objects.

    `dxcam.output_info()` gives device/output indices, resolution and the
    primary flag in every 0.3.x build. Newer builds also expose a factory
    whose outputs carry desktop coordinates and device names, which lets us
    map secondary monitors exactly; without it we can still map the primary.
    """
    parsed: dict[tuple[int, int], tuple[int, int, bool | None, int]] = {}
    try:
        text = dxcam.output_info()
    except Exception:
        text = ""
    if isinstance(text, str):
        for match in _DX_OUTPUT_INFO.finditer(text):
            device_idx = int(match.group(1))
            output_idx = int(match.group(2))
            width = int(match.group(3))
            height = int(match.group(4))
            primary_flag = match.group(6)
            is_primary = None if primary_flag is None else primary_flag == "True"
            rotation = _rotation_degrees(match.group(5)) if match.group(5) is not None else 0
            parsed[(device_idx, output_idx)] = (width, height, is_primary, rotation)

    found: list[_DxOutput] = []
    factory = getattr(dxcam, "__factory", None)
    raw_outputs = getattr(factory, "outputs", None)
    metadata = getattr(factory, "output_metadata", None)
    if raw_outputs:
        for device_idx, device_outputs in enumerate(raw_outputs):
            for output_idx, output in enumerate(device_outputs or []):
                desc = getattr(output, "desc", None)
                coords = getattr(desc, "DesktopCoordinates", None)
                left = _as_int(getattr(coords, "left", None))
                top = _as_int(getattr(coords, "top", None))
                right = _as_int(getattr(coords, "right", None))
                bottom = _as_int(getattr(coords, "bottom", None))
                if left is not None and top is not None and right is not None and bottom is not None:
                    width = right - left
                    height = bottom - top
                else:
                    width = height = None
                    left = top = right = bottom = None
                resolution = getattr(output, "resolution", None)
                if (width is None or height is None) and isinstance(resolution, (tuple, list)) and len(resolution) == 2:
                    width = _as_int(resolution[0])
                    height = _as_int(resolution[1])
                device_name = str(getattr(output, "devicename", "") or getattr(desc, "DeviceName", "") or "")
                factory_rotation = _rotation_degrees(
                    getattr(desc, "Rotation", None)
                    if getattr(desc, "Rotation", None) is not None
                    else getattr(output, "rotation", None)
                )
                info = parsed.get((device_idx, output_idx))
                if info is not None:
                    if width is None or height is None:
                        width, height = info[0], info[1]
                    is_primary = info[2]
                    rotation = info[3] or factory_rotation
                else:
                    is_primary = None
                    rotation = factory_rotation
                if is_primary is None and isinstance(metadata, dict):
                    meta = metadata.get(device_name) if device_name else None
                    if isinstance(meta, (list, tuple)) and len(meta) > 1:
                        is_primary = bool(meta[1])
                found.append(
                    _DxOutput(
                        device_idx,
                        output_idx,
                        width=width,
                        height=height,
                        left=left,
                        top=top,
                        right=right,
                        bottom=bottom,
                        device_name=device_name,
                        is_primary=is_primary,
                        rotation=rotation,
                    )
                )
    if not found and parsed:
        for (device_idx, output_idx), (width, height, is_primary, rotation) in sorted(parsed.items()):
            found.append(
                _DxOutput(
                    device_idx,
                    output_idx,
                    width=width,
                    height=height,
                    is_primary=is_primary,
                    rotation=rotation,
                )
            )
    return found


def _dxcam_frame_to_pil(frame) -> Image.Image:
    """Convert a dxcam RGB/BGRA frame to an RGB Pillow image."""
    shape = getattr(frame, "shape", None)
    if shape is None:
        raise CaptureError("dxcam returned a frame without a shape")
    try:
        dims = tuple(int(value) for value in shape)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"dxcam frame has an invalid shape: {shape!r}") from exc
    if len(dims) != 3 or dims[2] not in (3, 4) or dims[0] <= 0 or dims[1] <= 0:
        raise CaptureError(f"dxcam frame must be RGB (h, w, 3) or BGRA (h, w, 4), got shape {dims}")
    height, width, channels = dims
    if channels == 3:
        if getattr(frame, "dtype", None) is not None and str(getattr(frame, "dtype")) != "uint8":
            raise CaptureError(f"dxcam frame has unsupported dtype {getattr(frame, 'dtype')!r}")
        raw = frame.tobytes() if hasattr(frame, "tobytes") else bytes(frame)
        if len(raw) != width * height * 3:
            raise CaptureError(f"dxcam frame has {len(raw)} bytes, expected {width * height * 3}")
        return Image.frombytes("RGB", (width, height), raw, "raw", "RGB")
    tobytes = getattr(frame, "tobytes", None)
    raw = tobytes() if callable(tobytes) else bytes(frame)
    if len(raw) != width * height * 4:
        raise CaptureError(f"dxcam frame has {len(raw)} bytes, expected {width * height * 4}")
    return Image.frombytes("RGB", (width, height), raw, "raw", "BGRX")


def _winrt_capture_available() -> bool:
    """Whether dxcam's WinRT (Windows Graphics Capture) backend can be used."""
    try:
        for name in (
            "winrt.windows.graphics.capture",
            "winrt.windows.graphics.capture.interop",
            "winrt.windows.graphics.directx.direct3d11.interop",
        ):
            if importlib.util.find_spec(name) is None:
                return False
        return True
    except Exception:
        return False


class DxCamBackend:
    """Windows DXGI Desktop Duplication via dxcam.

    dxcam's camera objects are COM/D3D resources, so the camera for an output
    is created lazily on the first grab (on the capturer thread) and reused.
    """

    name = "dxcam"

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise CaptureError("dxcam is Windows-only")
        try:
            import dxcam
        except Exception as exc:
            raise CaptureError(f"dxcam unavailable: {exc}") from exc
        self._dxcam = dxcam
        try:
            self._outputs = _discover_dxcam_outputs(dxcam)
        except Exception as exc:
            raise CaptureError(f"dxcam output discovery failed: {exc}") from exc
        if not self._outputs:
            raise CaptureError("dxcam found no DXGI outputs")
        # Prefer Windows Graphics Capture (WinRT) when available: on hybrid /
        # Optimus laptops DXGI Desktop Duplication often receives no frames,
        # while WinRT is GPU-backed and ~6x faster than the MSS fallback.
        # Hide the WGC capture-border indicator on Windows 11.
        os.environ.setdefault("DXCAM_WINRT_BORDER_REQUIRED", "0")
        self._backend_preference = "winrt" if _winrt_capture_available() else "dxgi"
        self._lock = threading.RLock()
        self._cameras: dict[tuple[int, int], object] = {}
        self._camera_backends: dict[tuple[int, int], str] = {}
        # Outputs whose camera has not delivered a first frame yet: ask dxcam
        # for a fresh frame once so an idle screen does not look like failure.
        self._fresh: set[tuple[int, int]] = set()
        self._grab_failures = 0
        self._fallback: MSSBackend | None = None
        self._fallback_until = 0.0
        # After DXGI degrades to mss, probe DXGI again after this many seconds
        # instead of using mss forever (driver/RDP conditions often recover).
        self.fallback_retry_s = DX_FALLBACK_RETRY_S

    def _resolve_output(self, display: DisplayGeometry) -> _DxOutput:
        outputs = self._outputs
        # 1. Device name (`\\.\DISPLAYn`) matches Windows' Monitor ID exactly.
        if display.display_id is not None:
            named = [o for o in outputs if o.device_name and _device_number(o.device_name) == display.display_id]
            if len(named) == 1:
                return named[0]
        # 2. Exact desktop rectangle match (including rotated output shape).
        width = int(round(display.width_pt * display.scale))
        height = int(round(display.height_pt * display.scale))
        left = int(round(display.x))
        top = int(round(display.y))
        rect_matches = [
            o
            for o in outputs
            if o.left is not None
            and (o.left, o.top, o.right, o.bottom) == (left, top, left + width, top + height)
        ]
        if len(rect_matches) == 1:
            return rect_matches[0]
        if not rect_matches:
            rotated_rect_matches = [
                o
                for o in outputs
                if o.left is not None
                and o.right is not None
                and o.bottom is not None
                and (o.left, o.top) == (left, top)
                and o.rotation % 180 == 90
                and (o.right - o.left, o.bottom - o.top) == (height, width)
            ]
            if len(rotated_rect_matches) == 1:
                return rotated_rect_matches[0]
        # 3. Primary monitor: the unique DXGI primary output.
        if display.is_main:
            primaries = [o for o in outputs if o.is_primary is True]
            if len(primaries) == 1:
                return primaries[0]
        # 4. Resolution match (rotation/shape-aware), preferring the matching
        # primary/secondary role.
        size_matches = [o for o in outputs if _output_matches_size(o, width, height)]
        if len(size_matches) > 1:
            if display.is_main:
                preferred = [o for o in size_matches if o.is_primary is True]
            else:
                preferred = [o for o in size_matches if o.is_primary is not True]
            if len(preferred) == 1:
                return preferred[0]
        if len(size_matches) == 1:
            return size_matches[0]
        # 5. Single-output setups where dxcam does not flag the primary.
        if display.is_main and len(outputs) == 1:
            return outputs[0]
        raise CaptureError(
            f"dxcam: display {display.display_id} ({width}x{height} at {left},{top}) "
            "does not match any DXGI output"
        )

    @staticmethod
    def _is_released(camera) -> bool:
        released = getattr(camera, "is_released", False)
        if callable(released):
            try:
                released = released()
            except Exception:
                return False
        return bool(released)

    @staticmethod
    def _release_camera(camera) -> None:
        if camera is None:
            return
        release = getattr(camera, "release", None)
        if callable(release):
            try:
                release()
                return
            except Exception:
                pass
        stop = getattr(camera, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass

    def _camera_for(self, output: _DxOutput):
        key = (output.device_idx, output.output_idx)
        camera = self._cameras.get(key)
        if camera is not None and not self._is_released(camera):
            return camera
        if camera is not None:
            self._cameras.pop(key, None)
            self._release_camera(camera)
        kwargs = {
            "output_idx": output.output_idx,
            "output_color": "RGB",
            "processor_backend": "numpy",
        }
        if output.device_idx:
            kwargs["device_idx"] = output.device_idx
        camera = None
        chosen = None
        last_exc: Exception | None = None
        preferences = [self._backend_preference]
        if self._backend_preference == "winrt":
            preferences.append("dxgi")
        for backend_name in preferences:
            try:
                camera = self._dxcam.create(backend=backend_name, **kwargs)
                chosen = backend_name
                break
            except Exception as exc:
                last_exc = exc
        if camera is None:
            raise CaptureError(f"dxcam camera init failed: {last_exc}") from None
        if chosen:
            self._backend_preference = chosen
        self._cameras[key] = camera
        self._camera_backends[key] = chosen or "dxgi"
        self._fresh.add(key)
        return camera

    def _drop_camera(self, output: _DxOutput) -> None:
        key = (output.device_idx, output.output_idx)
        self._fresh.discard(key)
        self._camera_backends.pop(key, None)
        camera = self._cameras.pop(key, None)
        self._release_camera(camera)

    def _grab_dxcam(
        self, display: DisplayGeometry, max_edge: int | None, *, force_frame: bool = False
    ) -> Image.Image | None:
        output = self._resolve_output(display)
        key = (output.device_idx, output.output_idx)
        with self._lock:
            camera = self._camera_for(output)
            fresh = key in self._fresh
            backend_name = self._camera_backends.get(key, "dxgi")
            frame = None
            if backend_name == "winrt":
                # WinRT polls the frame pool; wait briefly for a new frame
                # (WinRT's update_frame wait is only ~2 ms).
                if fresh or force_frame:
                    deadline = time.monotonic() + (0.6 if fresh else 0.3)
                    while True:
                        try:
                            frame = camera.grab(new_frame_only=True)
                        except Exception as exc:
                            self._drop_camera(output)
                            raise CaptureError(f"dxcam grab failed: {exc}") from exc
                        if frame is not None or time.monotonic() >= deadline:
                            break
                        time.sleep(0.002)
                else:
                    try:
                        frame = camera.grab(new_frame_only=True)
                    except Exception as exc:
                        self._drop_camera(output)
                        raise CaptureError(f"dxcam grab failed: {exc}") from exc
                if frame is None:
                    if not (fresh or force_frame):
                        # Static screen: no new frame since the last grab.
                        return None
                    raise CaptureError(f"dxcam returned no frame for display {display.display_id}")
                self._fresh.discard(key)
            else:
                # First grab on a new camera asks for the latest frame; after
                # that DXGI's new_frame_only fast path returns None while the
                # screen is unchanged (no PIL conversion at all).
                new_frame_only = not (fresh or force_frame)
                try:
                    frame = camera.grab(new_frame_only=new_frame_only)
                except Exception as exc:
                    self._drop_camera(output)
                    raise CaptureError(f"dxcam grab failed: {exc}") from exc
                if frame is None:
                    if new_frame_only:
                        return None
                    self._drop_camera(output)
                    raise CaptureError(f"dxcam returned no frame for display {display.display_id}")
                self._fresh.discard(key)
        try:
            image = _dxcam_frame_to_pil(frame)
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError(f"dxcam frame conversion failed: {exc}") from exc
        return _maybe_downscale(image, max_edge)

    def _grab_any(self, display: DisplayGeometry, max_edge: int | None, *, force_frame: bool) -> Image.Image | None:
        now = time.monotonic()
        with self._lock:
            fallback = self._fallback
            prefer_fallback = fallback is not None and now < self._fallback_until
        if prefer_fallback:
            return fallback.grab(display, max_edge)
        try:
            image = self._grab_dxcam(display, max_edge, force_frame=force_frame)
        except Exception as exc:
            switched = False
            with self._lock:
                self._grab_failures += 1
                if self._grab_failures >= 2 and self._fallback is None:
                    try:
                        self._fallback = MSSBackend()
                    except Exception as fb_exc:
                        # Keep trying dxcam/retrying cleanly; report both reasons.
                        if isinstance(exc, CaptureError):
                            raise CaptureError(
                                f"{exc}; mss fallback unavailable: {fb_exc}"
                            ) from exc
                        raise CaptureError(
                            f"dxcam grab failed: {exc}; mss fallback unavailable: {fb_exc}"
                        ) from exc
                fallback = self._fallback
                if self._grab_failures >= 2 and fallback is not None:
                    self._fallback_until = time.monotonic() + max(0.0, float(self.fallback_retry_s))
                    switched = True
            if switched and fallback is not None:
                # DXGI can vanish mid-session (RDP/headless/driver reset). After
                # a short failure streak degrade to the portable mss backend
                # and probe DXGI again after a cooldown.
                return fallback.grab(display, max_edge)
            if isinstance(exc, CaptureError):
                raise exc
            raise CaptureError(f"dxcam grab failed: {exc}") from exc
        with self._lock:
            self._grab_failures = 0
            self._fallback_until = 0.0
        return image

    def grab(self, display: DisplayGeometry, max_edge: int | None = 0) -> Image.Image | None:
        return self._grab_any(display, max_edge, force_frame=False)

    def grab_fresh(self, display: DisplayGeometry, max_edge: int | None = 0) -> Image.Image:
        """Grab a freshly converted frame, bypassing the new_frame_only fast path."""
        return self._grab_any(display, max_edge, force_frame=True)

    def close(self) -> None:
        with self._lock:
            cameras = list(self._cameras.values())
            self._cameras.clear()
            self._camera_backends.clear()
            self._fresh.clear()
            fallback = self._fallback
            self._fallback = None
            self._fallback_until = 0.0
            for camera in cameras:
                self._release_camera(camera)
        if fallback is not None:
            try:
                fallback.close()
            except Exception:
                pass


def make_backend(prefer: str = "auto", exclude_bundle_ids: list[str] | None = None):
    if prefer == "auto":
        # User override: on some hybrid-GPU laptops WinRT/DXGI capture stalls
        # for ~300 ms during GPU-heavy browser games while mss stays at 15 fps.
        env_pref = (os.environ.get("AIRDRIVE_CAPTURE_BACKEND") or "").strip().lower()
        if env_pref in ("mss", "dxcam"):
            prefer = env_pref
    errors = []
    if sys.platform == "win32":
        if exclude_bundle_ids:
            raise CaptureError("--exclude-app requires macOS. Windows captures the entire selected display.")
        if prefer in ("sck", "screencapturekit"):
            raise CaptureError("sck is macOS-only; use --capture-backend mss or dxcam on Windows")
        if prefer in ("auto", "dxcam"):
            try:
                return DxCamBackend()
            except Exception as exc:
                errors.append(f"dxcam: {exc}")
            if prefer == "dxcam":
                raise CaptureError("; ".join(errors))
        if prefer in ("auto", "mss"):
            try:
                return MSSBackend()
            except Exception as exc:
                errors.append(f"mss: {exc}")
        raise CaptureError("; ".join(errors) or f"unknown capture backend {prefer}")
    if sys.platform.startswith("linux"):
        if exclude_bundle_ids:
            raise CaptureError("--exclude-app requires macOS. Linux captures the entire selected display.")
        if prefer in ("sck", "screencapturekit"):
            raise CaptureError("sck is macOS-only; use --capture-backend mss on Linux")
        if prefer == "dxcam":
            raise CaptureError("dxcam is Windows-only; use --capture-backend mss on Linux")
        if prefer == "auto":
            prefer = "mss"
    elif prefer == "dxcam":
        raise CaptureError("dxcam is Windows-only; use --capture-backend sck or mss on macOS")
    if prefer in ("auto", "sck", "screencapturekit"):
        try:
            return SCKBackend(exclude_bundle_ids)
        except Exception as exc:  # pyobjc missing or macOS < 14
            errors.append(f"sck: {exc}")
    if prefer in ("auto", "mss"):
        try:
            return MSSBackend()
        except Exception as exc:
            errors.append(f"mss: {exc}")
    raise CaptureError("; ".join(errors) or f"unknown capture backend {prefer}")

"""Pure-Pillow image helpers: downscale, JPEG encode and change gating."""

from __future__ import annotations

import io

from PIL import Image, ImageChops, ImageStat

THUMB = (96, 60)
TILE_GRID = (12, 10)  # 8x6 thumbnail pixels per tile
TILE_NOISE_FLOOR = 6.0  # ignore tiny local compression/antialias noise


def fit_size(width: int, height: int, max_edge: int) -> tuple[int, int]:
    """Size with the long edge capped at max_edge, aspect kept, never upscaled."""
    long_edge = max(width, height)
    if long_edge <= max_edge:
        return width, height
    s = max_edge / long_edge
    return max(1, round(width * s)), max(1, round(height * s))


def downscale(img: Image.Image, max_edge: int) -> Image.Image:
    size = fit_size(img.width, img.height, max_edge)
    if size == img.size:
        return img
    return img.resize(size, Image.Resampling.BILINEAR)


def encode_jpeg(img: Image.Image, quality: int = 70) -> bytes:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def thumbnail(img: Image.Image) -> Image.Image:
    # Resize while still RGB (much less work than converting a full-resolution
    # frame to grayscale first), then drop color on the tiny thumbnail.
    return img.resize(THUMB, Image.Resampling.BILINEAR).convert("L")


def diff_score(a: Image.Image | None, b: Image.Image) -> float:
    """Mean absolute difference of two gray thumbnails, 0..255. None -> 255."""
    if a is None:
        return 255.0
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


def _tile_peak(diff: Image.Image, grid: tuple[int, int]) -> tuple[float, int]:
    """Max mean absolute difference over a grid of tiles, and its index."""
    cols, rows = grid
    tiles = diff.resize((cols, rows), Image.Resampling.BOX)
    data = tiles.tobytes()
    if not data:
        return 0.0, 0
    peak = max(data)
    return float(peak), data.index(peak)


def _tile_rect(size: tuple[int, int], grid: tuple[int, int], idx: int) -> list[int]:
    """Changed tile box as [x, y, w, h] in image pixels."""
    cols, rows = grid
    width, height = size
    if cols <= 0 or rows <= 0 or width <= 0 or height <= 0:
        return [0, 0, max(1, width), max(1, height)]
    col = idx % cols
    row = idx // cols
    x0 = min(width - 1, (col * width) // cols)
    x1 = max(x0 + 1, ((col + 1) * width + cols - 1) // cols)
    y0 = min(height - 1, (row * height) // rows)
    y1 = max(y0 + 1, ((row + 1) * height + rows - 1) // rows)
    return [x0, y0, max(1, min(width, x1) - x0), max(1, min(height, y1) - y0)]


class ChangeGate:
    """Keep a frame when it differs enough from the last kept frame, or when
    `heartbeat_s` has passed so the model never works from a stale view.

    A change counts when either the whole-thumbnail mean difference reaches
    `threshold` or one tile's mean difference reaches `tile_threshold`, so a
    small local change (a dialog, a typed line) is not diluted by the rest of
    the screen. The tile threshold has a noise floor to keep tiny compression
    or antialiasing differences from waking the model.
    """

    def __init__(
        self,
        threshold: float = 1.5,
        heartbeat_s: float = 2.0,
        *,
        tile_threshold: float | None = None,
        tile_grid: tuple[int, int] = TILE_GRID,
    ):
        self.threshold = threshold
        self.heartbeat_s = heartbeat_s
        self.tile_grid = tile_grid
        self.tile_threshold = (
            max(threshold, TILE_NOISE_FLOOR) if tile_threshold is None else tile_threshold
        )
        self.last_thumb: Image.Image | None = None
        self.last_kept_t: float | None = None
        self.last_score = 0.0
        self.last_tile_score = 0.0
        self.last_rect: list[int] | None = None

    def check(self, img: Image.Image, t: float) -> tuple[bool, bool, float]:
        """Return (keep, changed, score).

        After the call, `last_tile_score` is the strongest tile difference
        (0..255) and `last_rect` is its bbox in image pixels when the change
        was local rather than global.
        """
        th = thumbnail(img)
        if self.last_thumb is None:
            score = 255.0
            tile_score = 255.0
            tile_idx = 0
            global_changed = True
            local_changed = True
        else:
            diff = ImageChops.difference(self.last_thumb, th)
            score = float(ImageStat.Stat(diff).mean[0])
            tile_score, tile_idx = _tile_peak(diff, self.tile_grid)
            global_changed = score >= self.threshold
            local_changed = tile_score >= self.tile_threshold
        changed = global_changed or local_changed
        heartbeat = self.last_kept_t is None or (t - self.last_kept_t) >= self.heartbeat_s
        keep = changed or heartbeat
        self.last_score = score
        self.last_tile_score = tile_score
        self.last_rect = (
            _tile_rect(img.size, self.tile_grid, tile_idx)
            if local_changed and not global_changed
            else None
        )
        if keep:
            self.last_thumb = th
            self.last_kept_t = t
        return keep, changed, score

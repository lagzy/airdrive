#!/usr/bin/env python3
r"""Generate AirDrive's minimal README and social images in Porcelain Light style.

Run from the repository root on Windows:
    .venv\Scripts\python.exe scripts\make_readme_assets.py

Uses the real orb renderer and overlay primitives, then composes clean,
low-text graphics with Pillow and Windows fonts. Output goes to assets/.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from airdrive.bridge import Bridge  # noqa: E402
from airdrive.core.commands import Command, parse_line  # noqa: E402
from airdrive.overlay import AirDriveOverlay  # noqa: E402
from airdrive.orb import OrbWindow  # noqa: E402

OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)
WIN_FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

INK = "#1b1c20"
INK_SOFT = "#4e5058"
MUTED = "#787a82"
CORAL = "#ff6a3d"
CORAL_DEEP = "#c24720"
WHITE = "#ffffff"
MINT = "#2eb187"
CYAN = "#3aa9c9"
VIOLET = "#7b6cd9"
AMBER = "#d98a1f"

_APP: QApplication | None = None
_TMP = tempfile.TemporaryDirectory(prefix="airdrive-assets-")


def rgb(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


def font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    candidates = {
        "regular": ["segoeui.ttf", "arial.ttf"],
        "semibold": ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"],
        "bold": ["segoeuib.ttf", "arialbd.ttf"],
        "mono": ["consola.ttf", "cour.ttf"],
    }[weight]
    for name in candidates:
        path = WIN_FONTS / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def qapp() -> QApplication:
    global _APP
    if _APP is None:
        _APP = QApplication.instance() or QApplication(sys.argv[:1])
    return _APP


def qimage_to_pil(img: QImage) -> Image.Image:
    path = Path(_TMP.name) / "grab.png"
    img.save(str(path), "PNG")
    return Image.open(path).convert("RGBA")


def grab_widget(widget) -> Image.Image:
    qapp().processEvents()
    return qimage_to_pil(widget.grab().toImage())


def wallpaper(w: int, h: int) -> Image.Image:
    """Soft Porcelain Light background: warm paper into pale cool blue."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1)
    v = yy / max(1, h - 1)
    ang = math.radians(138)
    t = u * math.cos(ang) + v * math.sin(ang)
    t = (t - t.min()) / max(1e-6, t.max() - t.min())
    c0 = np.array([247, 243, 238], np.float32)
    c1 = np.array([242, 242, 239], np.float32)
    c2 = np.array([233, 236, 240], np.float32)
    img = np.empty((h, w, 3), np.float32)
    m = t < 0.45
    img[m] = c0 + (c1 - c0) * (t[m] / 0.45)[:, None]
    img[~m] = c1 + (c2 - c1) * ((t[~m] - 0.45) / 0.55)[:, None]

    def glow(cx: float, cy: float, rx: float, ry: float, color, alpha: float) -> None:
        nonlocal img
        g = np.exp(-(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2))
        a = (g * alpha)[..., None]
        img = img * (1.0 - a) + np.array(color, np.float32) * a

    glow(0.07, 0.16, 0.46, 0.56, [255, 224, 205], 0.60)
    glow(0.88, 0.03, 0.42, 0.46, [210, 228, 238], 0.55)
    glow(0.52, 1.06, 0.70, 0.34, [255, 253, 249], 0.85)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def rounded_shadow(
    base: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    blur: int = 24,
    offset: tuple[int, int] = (0, 10),
    opacity: int = 32,
) -> Image.Image:
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = box
    d.rounded_rectangle((x0 + offset[0], y0 + offset[1], x1 + offset[0], y1 + offset[1]), radius, fill=(58, 38, 26, opacity))
    return Image.alpha_composite(base, layer.filter(ImageFilter.GaussianBlur(blur)))


def card(base: Image.Image, box: tuple[int, int, int, int], radius: int, fill: str = "#fffdfa", outline=(27, 28, 32, 22)) -> Image.Image:
    base = rounded_shadow(base, box, radius)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle(box, radius, fill=rgb(fill), outline=outline, width=1)
    return Image.alpha_composite(base, layer)


def text_center(d: ImageDraw.ImageDraw, cx: int, y: int, text: str, fnt, fill: str) -> None:
    d.text((cx - d.textlength(text, font=fnt) / 2, y), text, font=fnt, fill=fill)


def headline_with_period(d: ImageDraw.ImageDraw, x: int, y: int, text: str, fnt, fill: str = INK) -> None:
    d.text((x, y), text, font=fnt, fill=fill)
    end = x + int(d.textlength(text, font=fnt))
    d.text((end + 1, y), ".", font=fnt, fill=CORAL)


def draw_mark(base: Image.Image, xy: tuple[int, int], size: int, upper: str = INK, lower: str = CORAL) -> Image.Image:
    qapp()
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(size / 24.0, size / 24.0)
    for pts, color in (
        (((21.3, 12.0), (4.3, 4.4), (9.6, 10.7)), QColor(upper)),
        (((21.3, 12.0), (4.3, 19.6), (9.6, 13.3)), QColor(lower)),
    ):
        path = QPainterPath()
        path.moveTo(*pts[0])
        path.lineTo(*pts[1])
        path.lineTo(*pts[2])
        path.closeSubpath()
        p.setBrush(color)
        p.setPen(QPen(color, 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
    p.end()
    base.alpha_composite(qimage_to_pil(img), dest=xy)
    return base


def orb_img(
    state: str,
    size: int = 152,
    t: float = 2.0,
    state_age: float = 0.0,
    level: float | None = None,
) -> Image.Image:
    qapp()
    sub = type(f"AirOrb{size}", (OrbWindow,), {"SIZE": size})
    w = sub()
    w.set_state(state)
    w.set_preview_time(t, state_age=state_age, level=level)
    return grab_widget(w)


def overlay_png(w: int, h: int, commands: list[str], now: float = 102.0) -> Image.Image:
    qapp()
    bridge = Bridge()
    overlay = AirDriveOverlay(bridge, preview_size=(w, h))
    clock = [100.0]
    overlay._clock = lambda: clock[0]
    for line in commands:
        cmd = parse_line(line, width=w, height=h)
        if isinstance(cmd, Command):
            bridge.draw_cmd.emit(cmd, w, h)
    overlay._now = now
    qimg = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    qimg.fill(Qt.GlobalColor.transparent)
    paint = QPainter(qimg)
    overlay.paint_overlay(paint, now)
    paint.end()
    return qimage_to_pil(qimg)


# --------------------------------------------------------------------------- logo + icon
def make_logo(dark: bool = False) -> Image.Image:
    h = 240
    probe = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    pd = ImageDraw.Draw(probe)
    fg = "#f5f3ef" if dark else INK
    sub = "#aeb1b8" if dark else "#6a6c74"
    head_font = font(132, "semibold")
    head_bbox = pd.textbbox((0, 0), "AirDrive", font=head_font, anchor="la")
    head_w = head_bbox[2] - head_bbox[0]
    head_h = head_bbox[3] - head_bbox[1]
    divider_x = 260 + head_w + 54
    sub_x = divider_x + 32
    sub_font = font(44, "semibold")
    for_font = font(32, "regular")
    sub_w = max(pd.textlength("for", font=for_font), pd.textlength("Windows & Linux", font=sub_font))
    w = int(sub_x + sub_w + 36)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img = draw_mark(img, (26, 20), 200, upper=fg, lower=CORAL)
    d = ImageDraw.Draw(img)
    ty = (h - head_h) / 2.0 - head_bbox[1]
    d.text((260 - head_bbox[0], ty), "AirDrive", font=head_font, fill=fg, anchor="la")
    d.line((divider_x, 58, divider_x, 184), fill=(255, 255, 255, 36) if dark else (27, 28, 32, 32), width=2)
    d.text((sub_x, 88), "for", font=for_font, fill=sub, anchor="lm")
    d.text((sub_x, 136), "Windows & Linux", font=sub_font, fill=fg, anchor="lm")
    return img


def make_icon() -> None:
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((16, 16, size - 16, size - 16), 112, fill=rgb("#fbfaf8"), outline=(27, 28, 32, 24), width=4)
    img = draw_mark(img, (112, 112), 288)
    img.save(OUT / "airdrive-icon.png")
    img.resize((256, 256), Image.Resampling.LANCZOS).save(
        OUT / "airdrive.ico",
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


# --------------------------------------------------------------------------- hero
def make_hero() -> None:
    w, h = 1600, 760
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)

    # tiny brand lockup
    img = draw_mark(img, (96, 68), 44)
    d = ImageDraw.Draw(img)
    d.text((154, 92), "AirDrive", font=font(34, "semibold"), fill=INK, anchor="lm")

    f_head = font(92, "semibold")
    d.text((94, 188), "Describe it once.", font=f_head, fill=INK)
    headline_with_period(d, 94, 296, "Watch it happen", f_head)
    d.text((98, 444), "Your desktop, on voice command.", font=font(34), fill=INK_SOFT)

    orb = orb_img("working", size=360, t=2.0, state_age=0.8)
    img.alpha_composite(orb, dest=(1048, 200))
    img.convert("RGB").save(OUT / "airdrive-hero.png", optimize=True)
    print("wrote airdrive-hero.png")


# --------------------------------------------------------------------------- orb states
def make_orb_states() -> None:
    w, h = 1600, 540
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    text_center(d, w // 2, 52, "One orb. Seven states.", font(58, "semibold"), INK)
    states = [
        ("Idle", "idle", 2.0, 0.0),
        ("Listening", "listening", 1.3, 0.0),
        ("Processing", "processing", 0.8, 0.0),
        ("Thinking", "thinking", 1.3, 0.0),
        ("Working", "working", 2.0, 0.8),
        ("Done", "done", 1.0, 0.9),
        ("Error", "error", 1.1, 0.0),
    ]
    gap = (w - 7 * 152) / 8.0
    levels = {"listening": 0.72}
    for i, (label, state, t, age) in enumerate(states):
        x = int(round(gap + i * (152 + gap)))
        img.alpha_composite(
            orb_img(state, size=152, t=t, state_age=age, level=levels.get(state)),
            dest=(x, 176),
        )
        d = ImageDraw.Draw(img)
        text_center(d, x + 76, 384, label, font(27, "semibold"), INK)
    img.convert("RGB").save(OUT / "airdrive-orb-states.png", optimize=True)
    print("wrote airdrive-orb-states.png")


# --------------------------------------------------------------------------- modes
def make_modes() -> None:
    w, h = 1600, 720
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    text_center(d, w // 2, 54, "Pick how hands-on it should be.", font(58, "semibold"), INK)

    cards = [
        ("Drive", "Does it for you.", CORAL, "#fdece4"),
        ("Dry-run", "Shows every step.", MINT, "#ebf3ef"),
        ("Guide", "Explains and points.", VIOLET, "#eceffb"),
    ]
    cw, ch, gap = 440, 470, 40
    x0, y0 = 100, 186
    for i, (name, caption, accent, tint) in enumerate(cards):
        x = x0 + i * (cw + gap)
        box = (x, y0, x + cw, y0 + ch)
        img = card(img, box, 34)
        d = ImageDraw.Draw(img)
        vy0, vy1 = y0 + 24, y0 + 256
        d.rounded_rectangle((x + 24, vy0, x + cw - 24, vy1), 24, fill=rgb(tint))
        # simple mini surface: two placeholder bars + a Save button
        px0, py0, px1, py1 = x + 64, y0 + 72, x + cw - 64, y0 + 208
        d.rounded_rectangle((px0, py0, px1, py1), 16, fill=rgb("#fffdfa"), outline=(27, 28, 32, 20), width=1)
        for k, lw in enumerate((104, 148)):
            d.rounded_rectangle((px0 + 22, py0 + 26 + k * 18, px0 + 22 + lw, py0 + 34 + k * 18), 4, fill=rgb("#e3e0da"))
        save = (px1 - 110, py1 - 54, px1 - 22, py1 - 18)
        d.rounded_rectangle(save, 10, fill=rgb(CORAL))
        d.text(((save[0] + save[2]) // 2, (save[1] + save[3]) // 2), "Save", font=font(17, "semibold"), fill=WHITE, anchor="mm")
        if name == "Drive":
            scx, scy = save[2] - 28, save[3] - 12
            d.ellipse((scx - 22, scy - 22, scx + 22, scy + 22), outline=rgb(CORAL), width=3)
            d.polygon([(scx, scy), (scx + 24, scy + 10), (scx + 12, scy + 15), (scx + 7, scy + 27)], fill=rgb(CORAL))
            d.polygon([(scx + 3, scy + 3), (scx + 17, scy + 9), (scx + 10, scy + 12), (scx + 6, scy + 19)], fill=rgb(WHITE))
        elif name == "Dry-run":
            bx0, by0, bx1, by1 = save[0] - 10, save[1] - 10, save[2] + 10, save[3] + 10
            for k in range(0, bx1 - bx0, 14):
                d.line((bx0 + k, by0, min(bx0 + k + 8, bx1), by0), fill=rgb(accent), width=2)
                d.line((bx0 + k, by1, min(bx0 + k + 8, bx1), by1), fill=rgb(accent), width=2)
            for k in range(0, by1 - by0, 14):
                d.line((bx0, by0 + k, bx0, min(by0 + k + 8, by1)), fill=rgb(accent), width=2)
                d.line((bx1, by0 + k, bx1, min(by0 + k + 8, by1)), fill=rgb(accent), width=2)
        else:
            ax, ay = save[0] - 88, save[1] - 38
            d.line((ax, ay, save[0] - 4, save[1] + 2), fill=rgb(accent), width=4)
            d.polygon([(save[0] - 4, save[1] + 2), (save[0] - 22, save[1] - 6), (save[0] - 17, save[1] + 10)], fill=rgb(accent))
        text_center(d, x + cw // 2, y0 + 304, name, font(42, "semibold"), INK)
        text_center(d, x + cw // 2, y0 + 372, caption, font(26), INK_SOFT)
    img.convert("RGB").save(OUT / "airdrive-feature-modes.png", optimize=True)
    print("wrote airdrive-feature-modes.png")


# --------------------------------------------------------------------------- overlay
def make_overlay() -> None:
    w, h = 1600, 720
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    text_center(d, w // 2, 54, "Shown, not just done.", font(58, "semibold"), INK)

    wx0, wy0, wx1, wy1 = 140, 200, 1460, 660
    img = card(img, (wx0, wy0, wx1, wy1), 28)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((wx0, wy0, wx1, wy0 + 46), 28, fill=rgb("#f5f3ef"))
    d.rectangle((wx0, wy0 + 24, wx1, wy0 + 46), fill=rgb("#f5f3ef"))
    for k, col in enumerate(("#ff6a5f", "#f6bd4c", "#4fc77f")):
        d.ellipse((wx0 + 22 + k * 19, wy0 + 17, wx0 + 35 + k * 19, wy0 + 30), fill=rgb(col))
    # clean document placeholders (no text except the Save button)
    d.rounded_rectangle((wx0 + 44, wy0 + 86, wx0 + 250, wy1 - 36), 18, fill=rgb("#f7f5f1"))
    for k, lw in enumerate((130, 100, 140, 90)):
        d.rounded_rectangle((wx0 + 68, wy0 + 118 + k * 46, wx0 + 68 + lw, wy0 + 131 + k * 46), 6, fill=rgb("#e4e1db"))
    mx = wx0 + 330
    for k, lw in enumerate((760, 660, 820, 520)):
        d.rounded_rectangle((mx, wy0 + 112 + k * 48, mx + lw, wy0 + 130 + k * 48), 9, fill=rgb("#e9e6e0"))
    save = (1278, 576, 1408, 626)
    d.rounded_rectangle(save, 14, fill=rgb(CORAL))
    d.text(((save[0] + save[2]) // 2, (save[1] + save[3]) // 2), "Save", font=font(21, "semibold"), fill=WHITE, anchor="mm")

    overlay = overlay_png(w, h, [
        "highlight 1258 558 170 88 color=orange @hl",
        'arrow 1120 676 1268 626 "Click Save" color=orange @arr',
    ], now=102.0)
    img.alpha_composite(overlay, dest=(0, 0))
    img.convert("RGB").save(OUT / "airdrive-feature-overlay.png", optimize=True)
    print("wrote airdrive-feature-overlay.png")


# --------------------------------------------------------------------------- how it works
def make_how_it_works() -> None:
    w, h = 1600, 388
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    text_center(d, w // 2, 34, "From request to result.", font(58, "semibold"), INK)

    steps = [
        ("1", "You ask", "Voice or text", CORAL),
        ("2", "Pi plans", "Persistent session", VIOLET),
        ("3", "Grounded", "Controls + OCR", CYAN),
        ("4", "Safety gate", "Checks every step", AMBER),
        ("5", "Acts", "Clicks, types, draws", MINT),
    ]
    col_w, gap = 268, 30
    x0 = (w - (5 * col_w + 4 * gap)) // 2
    cy = 144
    for i, (num, title, caption, accent) in enumerate(steps):
        x = x0 + i * (col_w + gap)
        cx = x + col_w // 2
        d.ellipse((cx - 28, cy - 28, cx + 28, cy + 28), fill=rgb(accent))
        d.text((cx, cy), num, font=font(24, "semibold"), fill=WHITE, anchor="mm")
        text_center(d, cx, 202, title, font(31, "semibold"), INK)
        text_center(d, cx, 254, caption, font(23), INK_SOFT)
        if i < len(steps) - 1:
            ax = x + col_w + gap // 2
            d.line((ax - 6, cy, ax + 6, cy), fill=rgb(CORAL), width=3)
            d.polygon([(ax + 7, cy), (ax, cy - 6), (ax, cy + 6)], fill=rgb(CORAL))
    img.convert("RGB").save(OUT / "airdrive-how-it-works.png", optimize=True)
    print("wrote airdrive-how-it-works.png")


# --------------------------------------------------------------------------- social preview
def make_social() -> None:
    w, h = 1280, 640
    img = wallpaper(w, h)
    img.alpha_composite(orb_img("working", size=300, t=2.0, state_age=0.8), dest=(88, 170))
    img = draw_mark(img, (476, 104), 64)
    d = ImageDraw.Draw(img)
    d.text((556, 138), "AirDrive", font=font(60, "semibold"), fill=INK, anchor="lm")
    d.text((478, 226), "Describe it once.", font=font(70, "semibold"), fill=INK)
    headline_with_period(d, 478, 310, "Watch it happen", font(70, "semibold"))
    d.text((480, 420), "Voice-first desktop agent for Windows & Linux.", font=font(28), fill=INK_SOFT)
    img.convert("RGB").save(OUT / "airdrive-social-preview.png", optimize=True)
    print("wrote airdrive-social-preview.png")


def main() -> int:
    qapp()
    make_logo(False).save(OUT / "airdrive-logo-light.png", optimize=True)
    make_logo(True).save(OUT / "airdrive-logo-dark.png", optimize=True)
    make_icon()
    make_hero()
    make_orb_states()
    make_modes()
    make_overlay()
    make_how_it_works()
    make_social()
    # Remove assets from the older, text-heavy set.
    for name in (
        "airdrive-feature-panel.png",
        "airdrive-feature-confirm.png",
        "airdrive-settings.png",
    ):
        path = OUT / name
        if path.exists():
            path.unlink()
    print("Done ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

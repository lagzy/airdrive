#!/usr/bin/env python3
r"""Generate AirDrive's README and social images in the Porcelain Light style.

Run from the repository root on Windows:
    .venv\Scripts\python.exe scripts\make_readme_assets.py

The script grabs real AirDrive widgets (orb, task panel, settings, confirm card,
overlay annotations) with Qt's offscreen platform and Windows fonts, then
composes them with Pillow. Output goes to assets/.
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
from PySide6.QtCore import QPoint, QRect, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from airdrive.bridge import Bridge  # noqa: E402
from airdrive.core.commands import Command, parse_line  # noqa: E402
from airdrive.overlay import AirDriveOverlay  # noqa: E402
from airdrive.orb import OrbWindow  # noqa: E402
from airdrive.porcelain import AirDriveUi, ConfirmCard, SettingsDialog  # noqa: E402

OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)
WIN_FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"

INK = "#1b1c20"
INK_SOFT = "#4e5058"
MUTED = "#787a82"
SUBTLE = "#8a8c94"
CORAL = "#ff6a3d"
CORAL_DEEP = "#c24720"
PANEL = "#fbfaf8"
CARD = "#f5f3ef"
WHITE = "#ffffff"
MINT = "#2eb187"
GREEN = "#3ddc97"
AMBER = "#d98a1f"
CYAN = "#3aa9c9"
VIOLET = "#7b6cd9"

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
        "light": ["segoeuil.ttf", "segoeui.ttf"],
        "mono": ["consola.ttf", "cour.ttf"],
        "monob": ["consolab.ttf", "consola.ttf"],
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
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1)
    v = yy / max(1, h - 1)
    ang = math.radians(138)
    t = u * math.cos(ang) + v * math.sin(ang)
    t = (t - t.min()) / max(1e-6, t.max() - t.min())
    c0 = np.array([246, 241, 235], np.float32)
    c1 = np.array([240, 241, 238], np.float32)
    c2 = np.array([230, 234, 238], np.float32)
    img = np.empty((h, w, 3), np.float32)
    m = t < 0.44
    tt = (t[m] / 0.44)[:, None]
    img[m] = c0 + (c1 - c0) * tt
    tt = ((t[~m] - 0.44) / 0.56)[:, None]
    img[~m] = c1 + (c2 - c1) * tt

    def glow(cx: float, cy: float, rx: float, ry: float, color, alpha: float) -> None:
        nonlocal img
        g = np.exp(-(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2))
        a = (g * alpha)[..., None]
        img = img * (1.0 - a) + np.array(color, np.float32) * a

    glow(0.08, 0.18, 0.45, 0.52, [255, 212, 188], 0.78)
    glow(0.84, 0.04, 0.42, 0.48, [196, 222, 233], 0.78)
    glow(0.52, 1.08, 0.66, 0.36, [255, 251, 246], 0.96)
    dist = np.sqrt(((u - 0.5) * 1.05) ** 2 + ((v - 0.5) * 1.05) ** 2)
    vig = np.clip((dist - 0.58) * 0.22, 0.0, 0.09)[..., None]
    img = img * (1.0 - vig) + np.array([112, 82, 60], np.float32) * vig
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def rounded_shadow(
    base: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    blur: int = 24,
    offset: tuple[int, int] = (0, 12),
    opacity: int = 42,
    color: tuple[int, int, int] = (58, 38, 26),
) -> Image.Image:
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x0, y0, x1, y1 = box
    d.rounded_rectangle((x0 + offset[0], y0 + offset[1], x1 + offset[0], y1 + offset[1]), radius, fill=(*color, opacity))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return Image.alpha_composite(base, layer)


def draw_card(
    base: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    fill: str = PANEL,
    outline: tuple[int, int, int, int] = (27, 28, 32, 22),
    shadow: bool = True,
    shadow_opacity: int = 36,
    shadow_blur: int = 22,
) -> Image.Image:
    if shadow:
        base = rounded_shadow(base, box, radius, blur=shadow_blur, opacity=shadow_opacity, offset=(0, 10))
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle(box, radius, fill=rgb(fill), outline=outline, width=1)
    return Image.alpha_composite(base, layer)


def paste_image(
    base: Image.Image,
    img: Image.Image,
    xy: tuple[int, int],
    width: int | None = None,
    radius: int = 0,
    shadow: bool = True,
    shadow_opacity: int = 46,
    shadow_blur: int = 28,
) -> Image.Image:
    if width:
        h = round(img.height * width / img.width)
        img = img.resize((width, h), Image.Resampling.LANCZOS)
    if radius:
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius, fill=255)
        if shadow:
            base = rounded_shadow(
                base,
                (xy[0], xy[1], xy[0] + img.width, xy[1] + img.height),
                radius,
                blur=shadow_blur,
                opacity=shadow_opacity,
                offset=(0, 14),
            )
        alpha = Image.composite(img.getchannel("A"), Image.new("L", img.size, 0), mask)
        img.putalpha(alpha)
    base.alpha_composite(img, dest=xy)
    return base


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split():
            trial = f"{current} {word}".strip()
            if draw.textlength(trial, font=fnt) <= max_width or not current:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def draw_paragraph(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    fnt,
    fill: str,
    max_width: int,
    line_height: int,
    anchor: str = "la",
) -> int:
    x, y = xy
    lines = wrap(draw, text, fnt, max_width)
    for line in lines:
        draw.text((x, y), line, font=fnt, fill=fill, anchor=anchor)
        y += line_height
    return y


def draw_tracked(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fnt, fill: str, tracking: float = 2.0) -> None:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + tracking


def draw_eyebrow(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill: str = MUTED, size: int = 18) -> None:
    x, y = xy
    draw.rounded_rectangle((x, y + 2, x + 9, y + 11), 3, fill=CORAL)
    draw_tracked(draw, (x + 20, y), text, font(size, "bold"), fill, tracking=1.6)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    fill: str,
    fg: str,
    fnt,
    icon: str | None = None,
    outline: tuple[int, int, int, int] | None = None,
) -> None:
    x0, y0, x1, y1 = box
    r = (y1 - y0) // 2
    draw.rounded_rectangle(box, r, fill=rgb(fill), outline=outline, width=1 if outline else 0)
    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    tw = draw.textlength(text, font=fnt)
    total = tw + (22 if icon else 0)
    tx = cx - total / 2
    if icon == "play":
        draw.polygon([(tx, cy - 8), (tx, cy + 8), (tx + 13, cy)], fill=fg)
        tx += 22
    elif icon == "eye":
        draw.ellipse((tx, cy - 6, tx + 18, cy + 6), outline=fg, width=2)
        draw.ellipse((tx + 6, cy - 3, tx + 12, cy + 3), fill=fg)
        tx += 22
    elif icon == "compass":
        draw.ellipse((tx, cy - 8, tx + 16, cy + 8), outline=fg, width=2)
        draw.line((tx + 5, cy + 5, tx + 11, cy - 5), fill=fg, width=2)
        tx += 22
    draw.text((tx, cy), text, font=fnt, fill=fg, anchor="lm")


def draw_kbd(draw: ImageDraw.ImageDraw, x: int, y: int, label: str, fnt) -> int:
    tw = int(draw.textlength(label, font=fnt))
    box = (x, y, x + tw + 24, y + 34)
    draw.rounded_rectangle(box, 8, fill=rgb(WHITE), outline=(27, 28, 32, 24), width=1)
    draw.text((x + 12, y + 17), label, font=fnt, fill=INK, anchor="lm")
    return box[2]


def draw_mark(base: Image.Image, xy: tuple[int, int], size: int, upper: str = INK, lower: str = CORAL) -> Image.Image:
    """Draw the folded-wing mark with rounded joins at pixel size `size`."""
    qapp()
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scale = size / 24.0
    p.scale(scale, scale)
    pen_w = 1.2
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
        p.setPen(QPen(color, pen_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
    p.end()
    mark = qimage_to_pil(img)
    base.alpha_composite(mark, dest=xy)
    return base


def orb_img(state: str, size: int = 360, t: float = 2.0, state_age: float = 0.0) -> Image.Image:
    qapp()
    sub = type(f"AirOrb{size}", (OrbWindow,), {"SIZE": size})
    w = sub()
    w.set_state(state)
    w.set_preview_time(t, state_age=state_age)
    return grab_widget(w)


def panel_img() -> Image.Image:
    ui = AirDriveUi({
        "stt_model": "cohere",
        "planner_model": "muse-ember-1.1",
        "reasoning_effort": "low",
        "confirm_mode": "risky",
        "voice_mode": "voice",
        "talk_mode": "ptt",
        "action_speed": "balanced",
    })
    ui.show()
    qapp().processEvents()
    ui.set_state("working", "Downloading the attachment…")
    ui.set_task("Find the latest invoice and open its PDF")
    ui.set_steps([
        {"icon": "search", "label": "Locate the invoice email", "done": True, "dur": 1.8},
        {"icon": "click", "label": "Open the message", "done": True, "dur": 0.9},
        {"icon": "download", "label": "Download the PDF attachment", "done": False, "dur": None},
    ])
    ui.set_elapsed(12.4)
    ui.set_transcript("you", "open the latest invoice and download the PDF")
    ui.show_panel()
    qapp().processEvents()
    return grab_widget(ui.panel)


def settings_img() -> Image.Image:
    dlg = SettingsDialog()
    dlg.set_settings({
        "custom_instructions": "Prefer Chrome. Ask before sending email or making payments.",
        "action_speed": "balanced",
        "voice_mode": "voice",
        "talk_mode": "ptt",
        "confirm_mode": "risky",
        "stt_model": "cohere",
        "planner_model": "muse-ember-1.1",
        "reasoning_effort": "low",
    })
    dlg._fit()
    dlg.show()
    qapp().processEvents()
    img = grab_widget(dlg)
    dlg.hide()
    return img


def confirm_img() -> Image.Image:
    cc = ConfirmCard()
    cc.set_content("press ctrl+s  ·  save report.docx", "Ask when risky: the report has unsaved changes.")
    cc.set_remaining(28)
    cc.resize(560, 190)
    cc.show()
    qapp().processEvents()
    img = grab_widget(cc)
    cc.hide()
    return img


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


# --------------------------------------------------------------------------- logos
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
    sub_w = max(pd.textlength("for", font=for_font), pd.textlength("Windows", font=sub_font))
    w = int(sub_x + sub_w + 36)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img = draw_mark(img, (26, 20), 200, upper=fg, lower=CORAL)
    d = ImageDraw.Draw(img)
    ty = (h - head_h) / 2.0 - head_bbox[1]
    d.text((260 - head_bbox[0], ty), "AirDrive", font=head_font, fill=fg, anchor="la")
    d.line((divider_x, 58, divider_x, 184), fill=(255, 255, 255, 36) if dark else (27, 28, 32, 32), width=2)
    d.text((sub_x, 88), "for", font=for_font, fill=sub, anchor="lm")
    d.text((sub_x, 136), "Windows", font=sub_font, fill=fg, anchor="lm")
    return img


def make_icon() -> None:
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((16, 16, size - 16, size - 16), 112, fill=rgb("#fbfaf8"), outline=(27, 28, 32, 26), width=4)
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).ellipse((112, 138, 404, 430), fill=(255, 106, 61, 32))
    img = Image.alpha_composite(img, shadow.filter(ImageFilter.GaussianBlur(30)))
    img = draw_mark(img, (116, 126), 288)
    img.save(OUT / "airdrive-icon.png")
    img.resize((256, 256), Image.Resampling.LANCZOS).save(
        OUT / "airdrive.ico",
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )


# --------------------------------------------------------------------------- hero
def make_hero() -> None:
    w, h = 1600, 900
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)

    draw_eyebrow(d, (92, 104), "WINDOWS 10 / 11  ·  VOICE + TYPING")
    f_head = font(82, "semibold")
    d.text((88, 146), "Describe it once.", font=f_head, fill=INK)
    line2 = "Watch it happen"
    d.text((88, 244), line2, font=f_head, fill=INK)
    lx = 88 + int(d.textlength(line2, font=f_head))
    d.text((lx + 2, 244), ".", font=f_head, fill=CORAL)
    draw_paragraph(
        d,
        (92, 372),
        "AirDrive is a Windows desktop agent that hears or reads your request, plans the steps, and carries them out on screen — visibly, and under your control.",
        font(26, "regular"),
        INK_SOFT,
        690,
        40,
    )

    # mode pills
    draw_pill(d, (92, 548, 302, 604), "Drive", CORAL, WHITE, font(22, "semibold"), icon="play")
    draw_pill(d, (322, 548, 568, 604), "Dry-run", WHITE, INK, font(22, "semibold"), icon="eye", outline=(27, 28, 32, 26))
    draw_pill(d, (588, 548, 806, 604), "Guide", WHITE, INK, font(22, "semibold"), icon="compass", outline=(27, 28, 32, 26))

    f_key = font(18, "semibold")
    x = draw_kbd(d, 94, 652, "Ctrl", f_key)
    d.text((x + 10, 669), "+", font=font(20, "regular"), fill=MUTED, anchor="lm")
    x = draw_kbd(d, x + 34, 652, "Space", f_key)
    d.text((x + 16, 669), "opens the panel", font=font(19, "regular"), fill=MUTED, anchor="lm")
    d.text((x + 180, 669), "·", font=font(20, "regular"), fill=SUBTLE, anchor="lm")
    k2 = draw_kbd(d, x + 200, 652, "Esc", f_key)
    d.text((k2 + 16, 669), "stops a task", font=font(19, "regular"), fill=MUTED, anchor="lm")

    draw_paragraph(
        d,
        (92, 782),
        "Pi coding-agent harness  ·  local speech-to-text  ·  UI Automation + OCR grounding  ·  fail-closed safety gate",
        font(17, "regular"),
        SUBTLE,
        700,
        26,
    )

    # right: orb + real AskPanel
    aura = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ad = ImageDraw.Draw(aura)
    for radius, alpha in ((280, 24), (220, 28), (160, 32)):
        ad.ellipse((1231 - radius, 171 - radius, 1231 + radius, 171 + radius), fill=(255, 138, 61, alpha))
    img = Image.alpha_composite(img, aura.filter(ImageFilter.GaussianBlur(56)))
    orb = orb_img("working", size=310, t=2.0, state_age=0.8)
    img.alpha_composite(orb, dest=(1076, 16))

    panel = panel_img()
    img = paste_image(img, panel, (936, 332), width=590, shadow=True, shadow_opacity=52, shadow_blur=34)

    img.convert("RGB").save(OUT / "airdrive-hero.png", optimize=True)
    print("wrote airdrive-hero.png")


# --------------------------------------------------------------------------- orb states
def make_orb_states() -> None:
    w, h = 1600, 760
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    draw_eyebrow(d, (80, 56), "PORCELAIN LIGHT  ·  AT A GLANCE")
    d.text((78, 88), "One orb. Seven states.", font=font(58, "semibold"), fill=INK)
    d.text((80, 162), "A quiet status light above the panel — you can read what AirDrive is doing without reading text.", font=font(21), fill=INK_SOFT)

    states = [
        ("Idle", "idle", 2.0, 0.0, "Slow aurora drift · ready"),
        ("Listening", "listening", 1.3, 0.0, "Soft ripples while you speak"),
        ("Processing", "processing", 0.8, 0.0, "Transcribing your speech"),
        ("Thinking", "thinking", 1.3, 0.0, "Planning the next move"),
        ("Working", "working", 2.0, 0.8, "Acting on screen"),
        ("Done", "done", 1.0, 0.9, "Green check · complete"),
        ("Error", "error", 1.1, 0.0, "Red pulse · needs attention"),
    ]
    tile_w, tile_h, gap = 350, 250, 20
    start_x, start_y = 80, 226
    for i, (label, state, t, age, desc) in enumerate(states):
        row, col = divmod(i, 4)
        row_count = 4 if row == 0 else 3
        row_gap = 20
        row_w = row_count * tile_w + (row_count - 1) * row_gap
        x = (w - row_w) // 2 + col * (tile_w + row_gap)
        y = start_y + row * (tile_h + 20)
        box = (x, y, x + tile_w, y + tile_h)
        img = draw_card(img, box, 26, fill="#fffdfa", shadow=True, shadow_opacity=24, shadow_blur=20)
        d = ImageDraw.Draw(img)
        o = orb_img(state, size=150, t=t, state_age=age)
        ox = x + (tile_w - o.width) // 2
        img.alpha_composite(o, dest=(ox, y + 14))
        d = ImageDraw.Draw(img)
        d.text((x + tile_w // 2, y + 172), label, font=font(23, "semibold"), fill=INK, anchor="mm")
        d.text((x + tile_w // 2, y + 207), desc, font=font(15), fill=MUTED, anchor="mm")
    img.convert("RGB").save(OUT / "airdrive-orb-states.png", optimize=True)
    print("wrote airdrive-orb-states.png")


# --------------------------------------------------------------------------- feature: panel
def make_feature_panel() -> None:
    w, h = 1600, 900
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    draw_eyebrow(d, (90, 92), "SPEAK OR TYPE  ·  STEER MID-TASK")
    d.text((88, 130), "A quiet panel\nthat keeps up.", font=font(72, "semibold"), fill=INK, spacing=2)

    rows = [
        ("Ask", "Voice or typing, with live subtitles under the orb."),
        ("Choose", "Drive, Dry-run, or Guide — change it in one click."),
        ("Follow", "Every step is timed, listed, and checkable."),
    ]
    y = 388
    for i, (title, body) in enumerate(rows):
        cx, cy = 120, y + 26
        d.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=CORAL)
        d.text((cx, cy), str(i + 1), font=font(23, "semibold"), fill=WHITE, anchor="mm")
        d.text((164, y), title, font=font(28, "semibold"), fill=INK)
        draw_paragraph(d, (164, y + 40), body, font(19), INK_SOFT, 430, 28)
        y += 138

    d.text((94, 824), "Enter to send   ·   Esc stops a task or hides the panel   ·   Ctrl+Space opens it from anywhere", font=font(17, "mono"), fill=SUBTLE)

    panel = panel_img()
    img = paste_image(img, panel, (900, 154), width=610, shadow=True, shadow_opacity=52, shadow_blur=36)
    img.convert("RGB").save(OUT / "airdrive-feature-panel.png", optimize=True)
    print("wrote airdrive-feature-panel.png")


# --------------------------------------------------------------------------- feature: modes
def make_feature_modes() -> None:
    w, h = 1600, 900
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    draw_eyebrow(d, (90, 76), "THREE MODES  ·  ONE ORB")
    d.text((88, 112), "Pick how hands-on it should be.", font=font(64, "semibold"), fill=INK)
    d.text((90, 202), "Switch any time in the panel. Nothing acts before the mode allows it.", font=font(22), fill=INK_SOFT)

    cards = [
        ("Drive", "Acts live on your screen — clicks and types for you.", "play", "#ffe8dd", CORAL, "Live mouse + keyboard"),
        ("Dry-run", "Previews every step before anything moves.", "eye", "#ebf2ef", MINT, "No clicks or typing"),
        ("Guide", "Explains each step and points — nothing gets clicked.", "compass", "#eaeefb", VIOLET, "Annotates & teaches"),
    ]
    cw, ch, gap, x0, y0 = 460, 560, 30, 90, 286
    for i, (name, body, icon, tint, accent, badge) in enumerate(cards):
        x = x0 + i * (cw + gap)
        box = (x, y0, x + cw, y0 + ch)
        img = draw_card(img, box, 34, fill="#fffdfa", shadow=True, shadow_opacity=36, shadow_blur=28)
        d = ImageDraw.Draw(img)
        # visual zone
        vz = (x + 24, y0 + 24, x + cw - 24, y0 + 246)
        d.rounded_rectangle(vz, 24, fill=rgb(tint))
        # mini window
        wx0, wy0, wx1, wy1 = x + 62, y0 + 78, x + cw - 62, y0 + 222
        d.rounded_rectangle((wx0, wy0, wx1, wy1), 14, fill=rgb(WHITE), outline=(27, 28, 32, 25), width=1)
        d.rounded_rectangle((wx0, wy0, wx1, wy0 + 22), 14, fill=rgb("#f3f1ed"))
        d.rectangle((wx0, wy0 + 10, wx1, wy0 + 22), fill=rgb("#f3f1ed"))
        for k, col in enumerate(("#ff6a5f", "#f6bd4c", "#4fc77f")):
            d.ellipse((wx0 + 10 + k * 11, wy0 + 8, wx0 + 16 + k * 11, wy0 + 14), fill=rgb(col))
        # faux content lines and a button
        for k, lw in enumerate((86, 122, 70)):
            d.rounded_rectangle((wx0 + 18, wy0 + 38 + k * 14, wx0 + 18 + lw, wy0 + 44 + k * 14), 3, fill=rgb("#dbd8d2"))
        btn = (wx1 - 78, wy1 - 38, wx1 - 18, wy1 - 12)
        d.rounded_rectangle(btn, 8, fill=rgb(CORAL))
        d.text(((btn[0] + btn[2]) // 2, (btn[1] + btn[3]) // 2), "Save", font=font(13, "semibold"), fill=WHITE, anchor="mm")
        if name == "Dry-run":
            # dashed highlight box
            for k in range(0, 170, 12):
                d.line((btn[0] - 8 + k, btn[1] - 8, btn[0] - 8 + min(k + 6, 170), btn[1] - 8), fill=rgb(CORAL), width=2)
                d.line((btn[0] - 8 + k, btn[3] + 8, btn[0] - 8 + min(k + 6, 170), btn[3] + 8), fill=rgb(CORAL), width=2)
            d.text((wx0 + 18, wy1 - 24), "Preview only", font=font(13, "semibold"), fill=rgb(MINT), anchor="lm")
        elif name == "Guide":
            # arrow + label
            ax, ay = btn[0] - 120, btn[1] - 48
            d.line((ax, ay, btn[0] - 8, btn[1]), fill=rgb(VIOLET), width=3)
            d.polygon([(btn[0] - 8, btn[1]), (btn[0] - 24, btn[1] - 9), (btn[0] - 19, btn[1] + 6)], fill=rgb(VIOLET))
            d.rounded_rectangle((ax - 70, ay - 38, ax + 36, ay - 8), 10, fill=rgb(VIOLET))
            d.text((ax - 17, ay - 23), "Press Save", font=font(13, "semibold"), fill=WHITE, anchor="mm")
        else:
            # cursor + click ring on Save
            scx, scy = (btn[0] + btn[2]) // 2, (btn[1] + btn[3]) // 2
            for rr, a in ((26, 70), (16, 120)):
                d.ellipse((scx - rr, scy - rr, scx + rr, scy + rr), outline=rgb(CORAL, a), width=3)
            d.polygon([(scx - 2, scy - 2), (scx + 28, scy + 10), (scx + 14, scy + 16), (scx + 8, scy + 30)], fill=rgb(CORAL))
            d.polygon([(scx + 1, scy + 1), (scx + 20, scy + 9), (scx + 12, scy + 12), (scx + 8, scy + 21)], fill=rgb(WHITE))
        # title + body
        d.ellipse((x + 28, y0 + 278, x + 62, y0 + 312), fill=rgb(accent))
        d.text((x + 45, y0 + 295), name[0], font=font(18, "semibold"), fill=WHITE, anchor="mm")
        d.text((x + 76, y0 + 295), name, font=font(31, "semibold"), fill=INK, anchor="lm")
        draw_paragraph(d, (x + 28, y0 + 338), body, font(20), INK_SOFT, cw - 56, 30)
        d.rounded_rectangle((x + 28, y0 + 486, x + 28 + int(d.textlength(badge, font=font(16, "semibold"))) + 28, y0 + 524), 19, fill=rgb("#f3f1ed"))
        d.text((x + 42, y0 + 505), badge, font=font(16, "semibold"), fill=INK_SOFT, anchor="lm")
    img.convert("RGB").save(OUT / "airdrive-feature-modes.png", optimize=True)
    print("wrote airdrive-feature-modes.png")


# --------------------------------------------------------------------------- feature: overlay
def make_feature_overlay() -> None:
    w, h = 1600, 900
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    draw_eyebrow(d, (86, 60), "CLICK-THROUGH OVERLAY  ·  CAPTURE-EXCLUDED")
    d.text((84, 96), "Shown, not just done.", font=font(64, "semibold"), fill=INK)
    d.text((88, 182), "Highlights, numbered targets, and labels are drawn over your screen — and never feed back into screenshots.", font=font(21), fill=INK_SOFT)

    # mock document window
    wx0, wy0, wx1, wy1 = 90, 270, 1510, 826
    img = draw_card(img, (wx0, wy0, wx1, wy1), 28, fill="#fffdfa", shadow=True, shadow_opacity=40, shadow_blur=30)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((wx0, wy0, wx1, wy0 + 54), 28, fill=rgb("#f5f3ef"))
    d.rectangle((wx0, wy0 + 30, wx1, wy0 + 54), fill=rgb("#f5f3ef"))
    for k, col in enumerate(("#ff6a5f", "#f6bd4c", "#4fc77f")):
        d.ellipse((wx0 + 22 + k * 20, wy0 + 20, wx0 + 36 + k * 20, wy0 + 34), fill=rgb(col))
    d.text((wx0 + 102, wy0 + 27), "Report — Q3_Review.docx", font=font(17, "semibold"), fill=INK_SOFT, anchor="lm")
    # sidebar
    d.rounded_rectangle((wx0 + 22, wy0 + 78, wx0 + 330, wy1 - 26), 18, fill=rgb("#f7f5f1"))
    for k, label in enumerate(("Files", "Recent", "Shared", "Templates")):
        yy = wy0 + 106 + k * 52
        if k == 0:
            d.rounded_rectangle((wx0 + 40, yy - 4, wx0 + 300, yy + 36), 10, fill=rgb("#ffe8dd"))
        d.text((wx0 + 62, yy + 16), label, font=font(18, "semibold" if k == 0 else "regular"), fill=CORAL_DEEP if k == 0 else INK_SOFT, anchor="lm")
    # main content
    mx = wx0 + 390
    d.text((mx, wy0 + 92), "Q3 Review", font=font(40, "semibold"), fill=INK)
    d.text((mx, wy0 + 148), "Finance team  ·  Updated just now", font=font(17), fill=MUTED)
    y = wy0 + 206
    for lw in (820, 720, 860, 560):
        d.rounded_rectangle((mx, y, mx + lw, y + 14), 7, fill=rgb("#e9e6e0"))
        y += 34
    # info cards
    for k, (title, value) in enumerate((("Revenue", "$1.24M"), ("Growth", "18%"), ("Open items", "3"))):
        bx = mx + k * 226
        d.rounded_rectangle((bx, wy0 + 388, bx + 204, wy0 + 480), 16, fill=rgb("#f7f5f1"), outline=(27, 28, 32, 18), width=1)
        d.text((bx + 18, wy0 + 410), title, font=font(15, "semibold"), fill=MUTED)
        d.text((bx + 18, wy0 + 440), value, font=font(28, "semibold"), fill=INK)
    # Save button
    save = (1330, 722, 1460, 772)
    d.rounded_rectangle(save, 14, fill=rgb(CORAL))
    d.text(((save[0] + save[2]) // 2, (save[1] + save[3]) // 2), "Save", font=font(21, "semibold"), fill=WHITE, anchor="mm")

    # real overlay primitives in matching screen coordinates
    overlay = overlay_png(w, h, [
        'step 1 1140 330 "Check the totals" @s1',
        'step 2 1140 392 "Save the report" @s2',
        'highlight 1316 708 160 80 color=orange @hl',
        'arrow 1178 790 1320 758 "Click Save" color=orange @arr',
        'point 1395 747',
    ], now=102.0)
    img.alpha_composite(overlay, dest=(0, 0))
    img.convert("RGB").save(OUT / "airdrive-feature-overlay.png", optimize=True)
    print("wrote airdrive-feature-overlay.png")


# --------------------------------------------------------------------------- feature: confirm
def make_feature_confirm() -> None:
    w, h = 1600, 680
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    cc = confirm_img()
    img = paste_image(img, cc, (82, 220), width=720, shadow=True, shadow_opacity=46, shadow_blur=32)
    d = ImageDraw.Draw(img)
    draw_eyebrow(d, (880, 122), "TRUST & CONTROLS  ·  ASK WHEN RISKY")
    d.text((878, 160), "Risky steps pause\nfor your yes.", font=font(64, "semibold"), fill=INK, spacing=2)
    y = 366
    for title, body in (
        ("YOLO", "Acts immediately; quit/close shortcuts still ask."),
        ("Ask when risky", "Full safety-gate check and a confirmation card first. Silence declines after 28 s."),
    ):
        d.ellipse((888, y + 8, 902, y + 22), fill=CORAL)
        d.text((920, y), title, font=font(24, "semibold"), fill=INK)
        draw_paragraph(d, (920, y + 34), body, font(18), INK_SOFT, 560, 26)
        y += 110
    d.text((884, 596), "Y to allow   ·   Esc / N to cancel   ·   hiding the panel declines", font=font(16, "mono"), fill=SUBTLE)
    img.convert("RGB").save(OUT / "airdrive-feature-confirm.png", optimize=True)
    print("wrote airdrive-feature-confirm.png")


# --------------------------------------------------------------------------- how it works
def make_how_it_works() -> None:
    w, h = 1600, 900
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    draw_eyebrow(d, (84, 66), "ARCHITECTURE  ·  LOCAL HANDS, PI BRAIN")
    d.text((82, 102), "From spoken task to verified result.", font=font(62, "semibold"), fill=INK)
    d.text((86, 188), "Pi owns the model loop. Python owns the hands. Every action is grounded, checked, and shown.", font=font(21), fill=INK_SOFT)

    cards = [
        ("1", "You ask", "Voice or typing.\nLocal speech-to-text on 127.0.0.1:8178, or exact commands with no model call.", CORAL),
        ("2", "Pi plans", "Persistent coding-agent session calls native desktop tools and keeps context across follow-ups.", INK),
        ("3", "Targets are grounded", "Windows UI Automation first, then OCR. Chosen controls carry IDs and are revalidated before acting.", CYAN),
        ("4", "Safety gate", "Hard denies, confirm rules, Jev risk checks, and risky-target floors. Stale or ambiguous targets fail closed.", AMBER),
        ("5", "Acts & verifies", "Click, type, drag, scroll, draw, answer. Fresh frames flow back into the same session.", MINT),
    ]
    cw, ch, gap = 274, 392, 24
    x0 = 84
    y0 = 288
    for i, (num, title, body, accent) in enumerate(cards):
        x = x0 + i * (cw + gap)
        box = (x, y0, x + cw, y0 + ch)
        img = draw_card(img, box, 26, fill="#fffdfa", shadow=True, shadow_opacity=30, shadow_blur=24)
        d = ImageDraw.Draw(img)
        circle = (x + 26, y0 + 28, x + 68, y0 + 70)
        d.ellipse(circle, fill=rgb(accent))
        d.text((x + 47, y0 + 49), num, font=font(22, "semibold"), fill=WHITE, anchor="mm")
        d.text((x + 26, y0 + 96), title, font=font(25, "semibold"), fill=INK)
        draw_paragraph(d, (x + 26, y0 + 144), body, font(17), INK_SOFT, cw - 52, 26)
        if i < len(cards) - 1:
            ax = x + cw + 5
            ay = y0 + ch // 2
            d.line((ax, ay, ax + 15, ay), fill=rgb(CORAL), width=3)
            d.polygon([(ax + 15, ay), (ax + 7, ay - 6), (ax + 7, ay + 6)], fill=rgb(CORAL))
    # bottom strip
    box = (84, 724, 1516, 838)
    img = draw_card(img, box, 22, fill="#fffdfa", shadow=False)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((84, 724, 1516, 838), 22, fill=rgb("#fffdfa"), outline=(27, 28, 32, 18), width=1)
    d.text((120, 756), "OpenCode Go planner", font=font(18, "semibold"), fill=INK)
    d.text((120, 788), "via loopback proxy 127.0.0.1:8179", font=font(16), fill=MUTED)
    d.text((600, 756), "Pi sidecar (Node)", font=font(18, "semibold"), fill=INK)
    d.text((600, 788), "model loop · session tree · steering · compaction", font=font(16), fill=MUTED)
    d.text((1080, 756), "Your Windows desktop", font=font(18, "semibold"), fill=INK)
    d.text((1080, 788), "screen frames · UIA · OCR · mouse/keyboard", font=font(16), fill=MUTED)
    img.convert("RGB").save(OUT / "airdrive-how-it-works.png", optimize=True)
    print("wrote airdrive-how-it-works.png")


# --------------------------------------------------------------------------- social preview
def make_social() -> None:
    w, h = 1280, 640
    img = wallpaper(w, h)
    d = ImageDraw.Draw(img)
    orb = orb_img("working", size=300, t=2.0, state_age=0.8)
    img.alpha_composite(orb, dest=(70, 166))
    d = ImageDraw.Draw(img)
    img = draw_mark(img, (490, 108), 72)
    d = ImageDraw.Draw(img)
    d.text((580, 144), "AirDrive", font=font(64, "semibold"), fill=INK, anchor="lm")
    d.text((492, 230), "Describe it once.", font=font(76, "semibold"), fill=INK)
    watch = "Watch it happen"
    d.text((492, 320), watch, font=font(76, "semibold"), fill=INK)
    wx_end = 492 + int(d.textlength(watch, font=font(76, "semibold")))
    d.text((wx_end + 1, 320), ".", font=font(76, "semibold"), fill=CORAL)
    d.text((494, 428), "A voice-first desktop agent for Windows.", font=font(28), fill=INK_SOFT)
    draw_pill(d, (492, 494, 660, 544), "Drive", CORAL, WHITE, font(20, "semibold"), icon="play")
    draw_pill(d, (676, 494, 874, 544), "Dry-run", WHITE, INK, font(20, "semibold"), icon="eye", outline=(27, 28, 32, 26))
    draw_pill(d, (890, 494, 1056, 544), "Guide", WHITE, INK, font(20, "semibold"), icon="compass", outline=(27, 28, 32, 26))
    img.convert("RGB").save(OUT / "airdrive-social-preview.png", optimize=True)
    print("wrote airdrive-social-preview.png")


def main() -> int:
    qapp()
    make_logo(False).save(OUT / "airdrive-logo-light.png", optimize=True)
    make_logo(True).save(OUT / "airdrive-logo-dark.png", optimize=True)
    make_icon()
    make_hero()
    make_orb_states()
    make_feature_panel()
    make_feature_modes()
    make_feature_overlay()
    make_feature_confirm()
    make_how_it_works()
    make_social()
    settings_img().save(OUT / "airdrive-settings.png", optimize=True)
    print("wrote airdrive-settings.png")
    print("Done ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

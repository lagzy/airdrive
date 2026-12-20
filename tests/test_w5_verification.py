"""Wave 5 verification tests: full-resolution patch comparison, local target
rect verification, caret/static masking, and pure value readback helpers."""
from __future__ import annotations

import io
import random

from PIL import Image, ImageDraw

from airdrive.core.types import Frame
from airdrive.verification import (
    compare_frames,
    compare_patch,
    normalize_visible_text,
    verify_action,
    verify_value_readback,
)

SIZE = (320, 200)


def _image(draw=None, *, size=SIZE, base="white"):
    img = Image.new("RGB", size, base)
    if draw is not None:
        draw(ImageDraw.Draw(img))
    return img


def _jpeg(img: Image.Image | None = None, *, draw=None, quality=90, size=SIZE) -> Frame:
    if img is None:
        img = _image(draw, size=size)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return Frame(buf.getvalue(), img.width, img.height, 1.0, 1)


def _toggle(draw: ImageDraw.ImageDraw, x: int, y: int, size: int = 3):
    draw.rectangle((x, y, x + size - 1, y + size - 1), fill="black")


# ---------------------------------------------------------------- compare_patch
def test_compare_patch_detects_small_toggle_whole_frame_thumbnail_misses():
    x, y = 150, 100
    before = _jpeg()
    after = _jpeg(draw=lambda d: _toggle(d, x, y, 3))

    # The 96x60 whole-frame thumbnail + tiles miss a 3x3 toggle...
    whole = compare_frames(before, after)
    assert whole["changed"] is False, whole

    # ...but a full-resolution patch catches it.
    patch = compare_patch(before, after)
    assert patch["changed"] is True
    assert patch["changed_pixels"] == 9
    assert patch["changed_fraction"] > 0
    assert patch["bbox"] == [x, y, x + 3, y + 3]
    assert patch["max_delta"] >= 100

    tight = compare_patch(before, after, rect=(x - 4, y - 4, 11, 11))
    assert tight["changed"] is True
    assert tight["bbox"] == [x, y, x + 3, y + 3]
    assert tight["mean_delta"] > patch["mean_delta"]
    assert tight["changed_fraction"] > patch["changed_fraction"]


def test_compare_patch_identical_reencoded_and_low_noise_frames_not_false_positive():
    same = _jpeg()
    assert compare_patch(same, same)["changed"] is False
    assert compare_patch(same, same)["changed_pixels"] == 0

    reencoded = _jpeg(quality=80)
    result = compare_patch(same, reencoded)
    assert result["changed"] is False, result
    assert result["bbox"] is None

    # Deterministic faint pixel noise stays below the per-pixel threshold.
    rng = random.Random(1234)
    base = _image(draw=lambda d: d.rectangle((30, 30, 240, 150), fill=(230, 232, 235)))
    noisy = base.copy()
    px = noisy.load()
    for yy in range(noisy.height):
        for xx in range(noisy.width):
            r, g, b = px[xx, yy]
            delta = rng.randint(-3, 3)
            px[xx, yy] = (
                max(0, min(255, r + delta)),
                max(0, min(255, g + delta)),
                max(0, min(255, b - delta)),
            )
    result = compare_patch(_jpeg(base, quality=92), _jpeg(noisy, quality=92))
    assert result["changed"] is False, result

    # A lone single-pixel speck is below the caret/noise floor too.
    speck = _jpeg(draw=lambda d: d.point((120, 80), fill="black"))
    assert compare_patch(same, speck)["changed"] is False


def test_compare_patch_ignores_animation_outside_rect_and_clips_bounds():
    before = _jpeg()
    animated = _jpeg(draw=lambda d: d.rectangle((10, 10, 50, 50), fill="red"))
    target = _jpeg(draw=lambda d: d.rectangle((200, 120, 219, 139), fill="black"))

    # Animation outside the target rect is ignored; change inside is detected.
    outside = compare_patch(before, animated, rect=(180, 100, 60, 60))
    assert outside["changed"] is False
    assert outside["changed_pixels"] == 0 and outside["bbox"] is None

    inside = compare_patch(before, target, rect=(180, 100, 60, 60))
    assert inside["changed"] is True
    assert inside["bbox"] == [200, 120, 220, 140]

    # Rect extending past the frame is clipped without error.
    clipped = compare_patch(before, target, rect=(180, 100, 300, 300))
    assert clipped["changed"] is True
    assert clipped["bbox"] == [200, 120, 220, 140]
    assert clipped["changed_fraction"] > 0

    # A rect entirely outside the frame is an empty region, not a crash.
    oob = compare_patch(before, target, rect=(5000, 5000, 10, 10))
    assert oob["changed"] is False
    assert oob["changed_pixels"] == 0 and oob["bbox"] is None

    # Negative origin clips to the visible corner.
    corner = _jpeg(draw=lambda d: d.rectangle((0, 0, 5, 5), fill="black"))
    neg = compare_patch(before, corner, rect=(-10, -10, 30, 30))
    assert neg["changed"] is True
    assert neg["bbox"] == [0, 0, 6, 6]


def test_compare_patch_rect_mapping_and_half_open_forms():
    before = _jpeg()
    after = _jpeg(draw=lambda d: d.rectangle((100, 80, 119, 99), fill="black"))

    mapping = compare_patch(before, after, rect={"x": 90, "y": 70, "w": 40, "h": 40})
    assert mapping["changed"] is True and mapping["bbox"] == [100, 80, 120, 100]

    ltrb = compare_patch(before, after, rect={"left": 90, "top": 70, "right": 130, "bottom": 110})
    assert ltrb["changed"] is True and ltrb["bbox"] == [100, 80, 120, 100]

    # Third/fourth values that would run past the frame are treated as x1/y1.
    half_open = compare_patch(before, after, rect=(250, 150, 320, 200))
    assert half_open["changed"] is False

    bad = compare_patch(before, after, rect="not-a-rect")
    assert bad["changed"] is False


def test_compare_patch_ignores_caret_and_static_regions_but_keeps_real_changes():
    before = _jpeg()
    caret = _jpeg(draw=lambda d: d.rectangle((100, 50, 101, 70), fill="black"))
    caret_patch = compare_patch(before, caret, rect=(90, 40, 30, 50))
    assert caret_patch["changed"] is False, caret_patch
    assert caret_patch["bbox"] is None

    # A blinking clock-like region can be masked explicitly when it is
    # unrelated to the target rect (static-region masking).
    clock = _jpeg(draw=lambda d: d.rectangle((270, 4, 300, 18), fill="black"))
    masked = compare_patch(
        before,
        clock,
        rect=(260, 0, 60, 180),
        ignore_rects=[(268, 2, 36, 20)],
    )
    assert masked["changed"] is False
    unmasked = compare_patch(before, clock, rect=(260, 0, 60, 180))
    assert unmasked["changed"] is True

    # Caret + real toggle: caret is filtered, the toggle is reported.
    both = _jpeg(
        draw=lambda d: (
            d.rectangle((100, 50, 101, 70), fill="black"),
            d.rectangle((200, 120, 219, 139), fill="black"),
        )
    )
    result = compare_patch(before, both)
    assert result["changed"] is True
    assert result["bbox"] == [200, 120, 220, 140]


def test_compare_patch_textured_shapes_threshold_and_shape_mismatch():
    def textured(draw: ImageDraw.ImageDraw):
        for yy in range(0, SIZE[1], 8):
            for xx in range(0, SIZE[0], 8):
                fill = (190, 200, 210) if (xx // 8 + yy // 8) % 2 == 0 else (160, 170, 180)
                draw.rectangle((xx, yy, xx + 7, yy + 7), fill=fill)
        draw.ellipse((80, 40, 140, 100), fill="white")

    base_img = _image(textured)
    changed_img = base_img.copy()
    ImageDraw.Draw(changed_img).rectangle((240, 140, 259, 159), fill="black")
    assert compare_patch(_jpeg(base_img), _jpeg(changed_img))["changed"] is True

    # Shape mismatch (same area-ish circle vs square) is a change.
    circle = _image(draw=lambda d: d.ellipse((100, 60, 160, 120), fill="black"))
    square = _image(draw=lambda d: d.rectangle((100, 60, 160, 120), fill="black"))
    shape = compare_patch(_jpeg(circle), _jpeg(square))
    assert shape["changed"] is True
    assert shape["changed_pixels"] > 0

    # Threshold control: a faint delta is ignored, a strong one is not.
    faint = _image(draw=lambda d: d.rectangle((100, 100, 139, 139), fill=(240, 240, 240)))
    strong = _image(draw=lambda d: d.rectangle((100, 100, 139, 139), fill=(200, 200, 200)))
    before = _jpeg()
    assert compare_patch(before, _jpeg(faint), threshold=20)["changed"] is False
    assert compare_patch(before, _jpeg(strong), threshold=20)["changed"] is True

    # Different frame dimensions never raise; they count as changed.
    small_before = _jpeg(size=(320, 200))
    small_after = _jpeg(size=(200, 100))
    mismatch = compare_patch(small_before, small_after)
    assert mismatch["changed"] is True
    assert mismatch["shape_mismatch"] is True
    assert mismatch["bbox"] == [0, 0, 320, 200]

    # Missing/undecodable frames fall back cleanly.
    assert compare_patch(None, None)["changed"] is False
    assert compare_patch(Frame(b"", 320, 200, 1.0, 1), small_before)["changed"] is False
    assert compare_patch(Frame(b"aaa", 320, 200, 1.0, 1), Frame(b"bbb", 320, 200, 1.0, 2))["changed"] is True
    assert compare_patch(Frame(b"same", 320, 200, 1.0, 1), Frame(b"same", 320, 200, 1.0, 2))["changed"] is False


# ---------------------------------------------------------------- verify_action
def test_verify_action_target_rect_detects_small_toggle_and_preserves_no_rect_decision():
    x, y = 160, 110
    before = _jpeg()
    after = _jpeg(draw=lambda d: _toggle(d, x, y, 3))

    # No rect: existing whole-frame decision is preserved (unverified).
    plain = verify_action("desktop_click", {"x": x, "y": y}, before, after, {}, {})
    assert plain["status"] == "unverified"
    assert plain["changed"] is False
    assert "changed_box" not in plain

    # Target rect in extra: local patch verifies even though whole frame missed it.
    local = verify_action(
        "desktop_click",
        {"x": x, "y": y},
        before,
        after,
        {},
        {},
        extra={"target_rect": (x - 10, y - 10, 24, 24)},
    )
    assert local["status"] == "verified", local
    assert local["method"] == "pixels"
    assert local["changed"] is True
    assert local["full_frame_changed"] is False
    assert local["changed_box"] == [x, y, x + 3, y + 3]
    assert local["changed_pixels"] == 9
    assert local["local"]["mean_delta"] > 0
    assert local["patch"] == local["local"]

    # Mapping target rect from extra['target'] (ControlRef details shape).
    target = verify_action(
        "desktop_click",
        {},
        before,
        after,
        {},
        {},
        extra={"target": {"rect": [x - 10, y - 10, 24, 24]}},
    )
    assert target["status"] == "verified"

    # Type action with an explicit local rect also verifies via pixels.
    typed = verify_action(
        "desktop_type",
        {"text": "abc"},
        before,
        after,
        {},
        {},
        extra={"target_rect": {"x": x - 10, "y": y - 10, "w": 24, "h": 24}},
    )
    assert typed["status"] == "verified" and typed["method"] == "pixels"
    assert typed["changed_box"] == [x, y, x + 3, y + 3]


def test_verify_action_target_rect_ignores_change_outside_rect_and_navigation_unchanged():
    before = _jpeg()
    animated = _jpeg(draw=lambda d: d.rectangle((10, 10, 50, 50), fill="red"))
    rect = (180, 100, 60, 60)

    # Whole-frame change exists (animation), but target region did not change.
    local = verify_action(
        "desktop_click",
        {"x": 210, "y": 130},
        before,
        animated,
        {},
        {},
        extra={"target_rect": rect},
    )
    assert local["status"] == "unverified", local
    assert local["changed"] is False
    assert local["full_frame_changed"] is True
    assert local["changed_box"] is None

    # Without a rect the same animation still verifies (existing behavior).
    plain = verify_action("desktop_click", {"x": 210, "y": 130}, before, animated, {}, {})
    assert plain["status"] == "verified"

    # Whole-page navigation keeps foreground/whole-frame decisions: a tiny
    # local toggle must not verify desktop_open, while a foreground change does.
    toggle = _jpeg(draw=lambda d: _toggle(d, 160, 110, 3))
    nav_tiny = verify_action(
        "desktop_open",
        {"target": "notepad"},
        before,
        toggle,
        {"app": "explorer", "title": "Home"},
        {"app": "explorer", "title": "Home"},
        extra={"target_rect": (150, 100, 24, 24)},
    )
    assert nav_tiny["status"] == "unverified"
    assert "changed_box" not in nav_tiny

    nav_fg = verify_action(
        "desktop_open",
        {"target": "notepad"},
        before,
        before,
        {"app": "explorer", "title": "Home"},
        {"app": "notepad", "title": "Untitled"},
        extra={"target_rect": (150, 100, 24, 24)},
    )
    assert nav_fg["status"] == "verified"
    assert nav_fg["method"] == "foreground"


def test_verify_action_args_rect_and_readback_helpers():
    x, y = 160, 110
    before = _jpeg()
    after = _jpeg(draw=lambda d: _toggle(d, x, y, 3))
    # Rect derived from tool args when all x/y/w/h are present.
    derived = verify_action(
        "desktop_click",
        {"x": x, "y": y, "w": 20, "h": 20},
        before,
        after,
        {},
        {},
    )
    assert derived["status"] == "verified"
    assert derived["changed_box"] == [x, y, x + 3, y + 3]

    assert normalize_visible_text("  Hello\u200b\u202e   WORLD\n") == "hello world"
    assert normalize_visible_text("ＡＢＣ  123") == "abc 123"
    assert normalize_visible_text("Keep Case", casefold=False) == "Keep Case"

    matcher = verify_value_readback("Hello World", "hello   world\u200b")
    assert matcher is True or matcher
    assert matcher["verified"] is True and matcher["status"] == "verified"
    assert matcher["match"] is True
    assert "world" not in str(matcher).casefold()

    mismatch = verify_value_readback("expected", "actual")
    assert not mismatch
    assert mismatch["verified"] is False and mismatch["status"] == "failed"

    assert verify_value_readback("Case", "case", case_sensitive=True)["verified"] is False
    assert verify_value_readback("saved", "Document saved!", substring=True)["verified"] is True
    assert verify_value_readback(None, None)["verified"] is True
    assert verify_value_readback(object(), object())["verified"] in (True, False)

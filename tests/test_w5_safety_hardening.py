"""Wave 5 safety hardening: secure fields, frame redaction, target integrity,
and SafetyGate typed-line accumulation / secure-target refusal."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from airdrive import uia
from airdrive.core import privacy
from airdrive.core.commands import Command
from airdrive.core.safety import gate as gate_mod
from airdrive.core.safety.gate import SafetyGate
from airdrive.core.safety.secure import (
    is_secure_control,
    pointer_drifted,
    redact_frame_regions,
    redact_secure_controls,
    secure_control_rects,
    target_patch_fingerprint,
    target_region_changed,
)
from airdrive.core.types import DisplayGeometry


# ---------------------------------------------------------------- secure fields
def test_is_secure_control_recognises_flags_roles_and_labels():
    secure_rows = [
        {"password": True},
        {"is_password": True},
        {"password": False, "isPassword": True},
        {"role": "AXSecureTextField", "name": "Card"},
        {"control_type": "EditControl", "name": "Password"},
        {"role": "field", "subrole": "secure"},
        {"control_type": "password text"},
        {"name": "Пароль"},
        {"name": "Enter passcode"},
        {"name": "Client secret"},
        {"name": "PIN"},
        {"automation_id": "passwordField"},
        {"name": "User name", "raw": {"password": True}},
        uia.UiaTarget(text="Username", x=0, y=0, w=10, h=10, password=True),
    ]
    for row in secure_rows:
        assert is_secure_control(row) is True, row

    ordinary = [
        None,
        {},
        {"name": "Search", "control_type": "EditControl"},
        {"name": "Username", "role": "AXTextField"},
        {"name": "Shipping address"},
        {"password": False, "name": "Email"},
        {"password": "false", "name": "Email"},
        uia.UiaTarget(text="Search", x=0, y=0, w=10, h=10, control_type="EditControl"),
    ]
    for row in ordinary:
        assert is_secure_control(row) is False, row


def test_secure_control_rects_filters_visible_secure_rows():
    rows = [
        {"name": "Password", "password": True, "x": 10, "y": 20, "w": 100, "h": 30},
        {"name": "Search", "role": "AXTextField", "x": 0, "y": 0, "w": 10, "h": 10},
        {"name": "PIN", "password": True, "offscreen": True, "x": 5, "y": 5, "w": 20, "h": 20},
        {"name": "Passcode", "role": "EditControl", "x": -5, "y": -5, "w": 20, "h": 20},
        {"name": "Bad", "password": True, "x": "nope", "y": 1, "w": 2, "h": 3},
        {"name": "Zero", "password": True, "x": 1, "y": 1, "w": 0, "h": 3},
    ]
    assert secure_control_rects(rows) == [(10.0, 20.0, 100.0, 30.0), (-5.0, -5.0, 20.0, 20.0)]
    assert secure_control_rects(None) == []


class _FakeRect:
    left = 10.0
    top = 20.0

    def width(self) -> float:
        return 100.0

    def height(self) -> float:
        return 30.0


def _fake_control(**extra):
    attrs = {
        "BoundingRectangle": _FakeRect(),
        "IsOffscreen": False,
        "Name": "Password",
        "AutomationId": "pwd",
        "IsEnabled": True,
        "HasKeyboardFocus": False,
        "HelpText": "",
        "FullDescription": "",
    }
    attrs.update(extra)
    return SimpleNamespace(**attrs)


def test_uia_node_row_reads_is_password_and_propagates_to_target():
    row = uia.UiaResolver._node_row(_fake_control(IsPassword=True), "EditControl")
    assert row is not None
    assert row["password"] is True
    # Existing row schema is preserved alongside the new flag.
    assert row["name"] == "Password" and row["automation_id"] == "pwd"
    assert row["control_type"] == "EditControl"
    assert row["x"] == 10.0 and row["y"] == 20.0 and row["w"] == 100.0 and row["h"] == 30.0

    plain = uia.UiaResolver._node_row(_fake_control(Name="Search"), "EditControl")
    assert plain is not None and plain["password"] is False
    missing = uia.UiaResolver._node_row(_fake_control(), "EditControl")  # no IsPassword attr
    assert missing is not None and missing["password"] is False
    callable_flag = uia.UiaResolver._node_row(_fake_control(IsPassword=lambda: True), "EditControl")
    assert callable_flag is not None and callable_flag["password"] is True

    target = uia.match_controls(
        [
            {"name": "Password", "control_type": "EditControl", "x": 10, "y": 20, "w": 100, "h": 30, "password": True},
            {"name": "Search", "control_type": "EditControl", "x": 200, "y": 20, "w": 100, "h": 30},
        ],
        "Password",
        display=(0.0, 0.0, 1000.0, 1000.0),
        frame_w=1000,
        frame_h=1000,
    )
    assert target is not None and target.password is True
    assert uia.UiaTarget(text="Search", x=0, y=0, w=1, h=1).password is False
    # Linux rows pass a supplied password flag through (legacy rows unchanged).
    linux_rows = uia.LinuxAtspiResolver._rows(
        [{"name": "Password", "role": "entry", "x": 1, "y": 2, "w": 3, "h": 4, "password": True}]
    )
    assert linux_rows[0]["password"] is True


# ---------------------------------------------------------------- redaction
def test_redact_frame_regions_pil_rgb_clips_and_does_not_mutate():
    img = Image.new("RGB", (100, 100), (200, 200, 200))
    out = redact_frame_regions(
        img,
        [
            (10, 20, 30, 40),
            (-10, -10, 20, 20),
            (90, 90, 50, 50),  # clipped to the bottom-right corner
            (500, 500, 10, 10),  # outside: skipped
            (10, 10, 0, 5),  # degenerate: skipped
        ],
    )
    assert out is not img
    assert img.getpixel((15, 25)) == (200, 200, 200)  # original untouched
    assert out.getpixel((10, 20)) == (0, 0, 0)
    assert out.getpixel((39, 59)) == (0, 0, 0)
    assert out.getpixel((40, 20)) == (200, 200, 200)
    assert out.getpixel((10, 60)) == (200, 200, 200)
    assert out.getpixel((0, 0)) == (0, 0, 0)
    assert out.getpixel((9, 9)) == (0, 0, 0)
    assert out.getpixel((10, 10)) == (200, 200, 200)
    assert out.getpixel((99, 99)) == (0, 0, 0)
    assert out.getpixel((89, 89)) == (200, 200, 200)

    # Fractional rects round outward so no sliver stays unmasked.
    frac = redact_frame_regions(img, [(10.2, 10.2, 5, 5)])
    assert frac.getpixel((10, 10)) == (0, 0, 0)
    assert frac.getpixel((15, 15)) == (0, 0, 0)
    assert frac.getpixel((16, 16)) == (200, 200, 200)


def test_redact_frame_regions_pil_modes_and_empty_rects():
    rgba = Image.new("RGBA", (20, 20), (100, 100, 100, 128))
    out = redact_frame_regions(rgba, [(5, 5, 5, 5)])
    assert out.mode == "RGBA"
    assert out.getpixel((6, 6)) == (0, 0, 0, 255)
    assert out.getpixel((0, 0)) == (100, 100, 100, 128)

    gray = Image.new("L", (20, 20), 120)
    out_gray = redact_frame_regions(gray, [{"x": 2, "y": 3, "w": 4, "h": 4}])
    assert out_gray.getpixel((2, 3)) == 0
    assert out_gray.getpixel((5, 6)) == 0
    assert out_gray.getpixel((6, 7)) == 120

    # No valid intersection: the same object is returned, unmodified.
    assert redact_frame_regions(rgba, []) is rgba
    assert redact_frame_regions(rgba, [(100, 100, 5, 5)]) is rgba


def test_redact_frame_regions_maps_display_coordinates():
    img = Image.new("RGB", (200, 100), (255, 255, 255))
    # Display origin (100, 50), size 400x200 -> half-scale capture.
    display = (100.0, 50.0, 400.0, 200.0)
    out = redact_frame_regions(img, [(200, 100, 100, 40), (450, 200, 100, 100)], display=display)
    # First rect maps to frame (50, 25, 50, 20).
    assert out.getpixel((50, 25)) == (0, 0, 0)
    assert out.getpixel((99, 44)) == (0, 0, 0)
    assert out.getpixel((49, 25)) == (255, 255, 255)
    assert out.getpixel((100, 45)) == (255, 255, 255)
    # Second rect maps to (175, 75, 50, 50), clipped to the frame edge.
    assert out.getpixel((175, 75)) == (0, 0, 0)
    assert out.getpixel((199, 99)) == (0, 0, 0)
    assert out.getpixel((174, 75)) == (255, 255, 255)

    # Negative-origin display and mapping display form (DisplayGeometry/dict).
    neg = DisplayGeometry(display_id=2, x=-100, y=-50, width_pt=200, height_pt=100, scale=1.0, is_main=False)
    out2 = redact_frame_regions(img, [(-50, 0, 50, 50)], display=neg)
    assert out2.getpixel((50, 50)) == (0, 0, 0)
    assert out2.getpixel((99, 99)) == (0, 0, 0)
    assert out2.getpixel((49, 50)) == (255, 255, 255)

    out3 = redact_frame_regions(img, [(-50, 0, 50, 50)], display={"x": -100, "y": -50, "width_pt": 200, "height_pt": 100})
    assert out3.getpixel((50, 50)) == (0, 0, 0)


def test_redact_frame_regions_numpy_dtypes_and_shapes():
    base = np.full((40, 60, 3), 180, dtype=np.uint8)
    out = redact_frame_regions(base, [(10, 5, 20, 10)])
    assert isinstance(out, np.ndarray) and out is not base
    assert np.all(base == 180)  # original untouched
    assert np.all(out[5:15, 10:30] == 0)
    assert np.all(out[4, 10:30] == 180)
    assert np.all(out[5:15, 9] == 180)
    assert np.array_equal(privacy.redact_frame_regions(base, [(10, 5, 20, 10)]), out)

    gray_u8 = np.full((30, 30), 200, dtype=np.uint8)
    out_u8 = redact_frame_regions(gray_u8, [(-5, -5, 15, 15)])
    assert out_u8.dtype == np.uint8
    assert np.all(out_u8[0:10, 0:10] == 0)
    assert out_u8[10, 10] == 200

    for dtype in (np.uint16, np.float32, np.float64):
        arr = np.full((20, 20), 150, dtype=dtype)
        red = redact_frame_regions(arr, [(2, 2, 5, 5)])
        assert red.dtype == dtype
        assert np.all(red[2:7, 2:7] == 0)
        assert red[1, 2] == 150

    with pytest.raises(TypeError):
        redact_frame_regions(object(), [(0, 0, 1, 1)])


def test_redact_secure_controls_end_to_end():
    img = Image.new("RGB", (100, 100), (255, 255, 255))
    rows = [
        {"name": "Password", "password": True, "x": 10, "y": 10, "w": 30, "h": 10},
        {"name": "Search", "control_type": "EditControl", "x": 50, "y": 50, "w": 20, "h": 20},
    ]
    out = redact_secure_controls(img, rows)
    assert out.getpixel((15, 15)) == (0, 0, 0)
    assert out.getpixel((55, 55)) == (255, 255, 255)

    # Rows in screen coordinates with a display mapping.
    screen_rows = [{"name": "Пароль", "password": True, "x": 120, "y": 60, "w": 40, "h": 20}]
    out2 = redact_secure_controls(img, screen_rows, display=(100, 50, 200, 200))
    # 200x200 display -> 100x100 frame: scale 0.5, rect -> (10, 5, 20, 10).
    assert out2.getpixel((10, 5)) == (0, 0, 0)
    assert out2.getpixel((29, 14)) == (0, 0, 0)
    assert out2.getpixel((30, 15)) == (255, 255, 255)


# ---------------------------------------------------------------- target guards
def _pattern_pil(size=(64, 64), left=80, right=160):
    img = Image.new("L", size, 100)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, size[0] // 2 - 1, size[1] - 1), fill=left)
    draw.rectangle((size[0] // 2, 0, size[0] - 1, size[1] - 1), fill=right)
    return img.convert("RGB")


def test_target_patch_fingerprint_identical_noisy_and_changed():
    rng = np.random.default_rng(7)
    base = np.full((64, 64, 3), 100, dtype=np.uint8)
    noisy = np.clip(base.astype(np.int16) + rng.integers(-2, 3, size=base.shape), 0, 255).astype(np.uint8)
    changed = base.copy()
    changed[16:48, 16:48] = 200
    rect = (8, 8, 48, 48)

    fp = target_patch_fingerprint(base, rect)
    assert len(fp) == 16 * 16
    assert target_patch_fingerprint(base, rect) == fp
    assert target_patch_fingerprint(noisy, rect) == fp
    assert target_patch_fingerprint(changed, rect) != fp

    # PIL and numpy inputs of the same image share the signature.
    pil = _pattern_pil()
    assert target_patch_fingerprint(pil, (4, 4, 56, 56)) == target_patch_fingerprint(np.asarray(pil), (4, 4, 56, 56))

    # Clipping to the frame, custom sizes and invalid rects.
    assert target_patch_fingerprint(base, (-10, -10, 100, 100)) == target_patch_fingerprint(base, (0, 0, 64, 64))
    assert len(target_patch_fingerprint(base, rect, size=(8, 4))) == 32
    assert target_patch_fingerprint(base, (100, 100, 10, 10)) == b""
    assert target_patch_fingerprint(base, (0, 0, 0, 10)) == b""
    assert target_patch_fingerprint(object(), rect) == b""


def test_target_region_changed_identical_noisy_changed_and_clipped():
    rng = np.random.default_rng(11)
    base = np.full((100, 100, 3), 100, dtype=np.uint8)
    noisy = np.clip(base.astype(np.int16) + rng.integers(-1, 2, size=base.shape), 0, 255).astype(np.uint8)
    rect = (20, 20, 50, 50)

    same = target_region_changed(base, base.copy(), rect)
    assert same["changed"] is False
    assert same["diff"] == 0.0 and same["max_diff"] == 0.0 and same["changed_fraction"] == 0.0
    assert same["method"] == "pixels"

    noise = target_region_changed(base, noisy, rect)
    assert noise["changed"] is False
    assert noise["diff"] < 2.0 and noise["max_diff"] <= 2.0

    changed = base.copy()
    changed[40:50, 40:50] = 250
    diff = target_region_changed(base, changed, rect)
    assert diff["changed"] is True
    assert diff["diff"] > 2.0 and diff["max_diff"] == 150.0
    assert diff["changed_fraction"] == pytest.approx((10 * 10) / (50 * 50), rel=1e-3)

    # A change outside the target region leaves it unchanged.
    outside = base.copy()
    outside[0:10, 0:10] = 0
    assert target_region_changed(base, outside, rect)["changed"] is False

    # Partial clipping compares only the visible part.
    small = np.full((30, 30, 3), 100, dtype=np.uint8)
    edited = small.copy()
    edited[0:5, 0:5] = 220
    clipped = target_region_changed(small, edited, (-5, -5, 20, 20))
    assert clipped["changed"] is True and clipped["method"] == "pixels"

    # Fully off-frame region and frame-size mismatch fail closed.
    off = target_region_changed(base, base.copy(), (500, 500, 10, 10))
    assert off["changed"] is True and off["method"] == "unavailable"
    mismatch = target_region_changed(base, np.zeros((120, 120, 3), dtype=np.uint8), rect)
    assert mismatch["changed"] is True and mismatch["method"] == "size-mismatch"

    # PIL inputs and a custom threshold.
    pil_before = _pattern_pil((80, 80), left=80, right=80)
    pil_after = _pattern_pil((80, 80), left=160, right=80)
    pil_diff = target_region_changed(pil_before, pil_after, (10, 10, 60, 60), threshold=0.5)
    assert pil_diff["changed"] is True and pil_diff["threshold"] == 0.5


def test_pointer_drifted_distance_tolerance_and_fail_closed():
    assert pointer_drifted((10, 10), (10, 10), tolerance_px=0) is False
    assert pointer_drifted((0, 0), (3, 4), tolerance_px=4.9) is True
    assert pointer_drifted((0, 0), (3, 4), tolerance_px=5.0) is False
    assert pointer_drifted({"x": 100.0, "y": 50.0}, SimpleNamespace(x=110, y=50), tolerance_px=24) is False
    assert pointer_drifted(SimpleNamespace(x=100, y=50), (200, 50), tolerance_px=24) is True
    assert pointer_drifted(None, (0, 0)) is True
    assert pointer_drifted((0, 0), None) is True
    assert pointer_drifted((float("nan"), 0), (0, 0)) is True
    assert pointer_drifted((0, 0), (0, 0), tolerance_px=float("inf")) is True
    assert pointer_drifted((5, 5), (5, 5), tolerance_px=-3) is False


# ---------------------------------------------------------------- gate hardening
def _type(text: str) -> Command:
    return Command("type", {"text": text}, f'type "{text}"')


def _return() -> Command:
    return Command("press", {"keys": ["return"]}, "press return")


def test_gate_typed_line_accumulates_and_blocks_split_commands():
    async def run_split(pieces: list[str]):
        gate = SafetyGate(None, mode="off", confirmations=False, platform="linux")
        verdicts = []
        for piece in pieces:
            v = await gate.check(_type(piece))
            verdicts.append((v, gate.typed_line))
        final = await gate.check(_return())
        return verdicts, final, gate

    async def go():
        verdicts, final, gate = await run_split(["rm", " -rf /"])
        assert all(v.action == "allow" for v, _ in verdicts)
        assert [line for _, line in verdicts] == ["rm", "rm -rf /"]
        assert final.action == "deny"
        assert "dangerous shell text" in final.reason
        assert gate_mod.TYPED_LINE_NOTE in final.reason
        # Calling line_check again is idempotent.
        again = gate.line_check(_return())
        assert again is not None and again.action == "deny"

        verdicts, final, _ = await run_split(["su", "do ls"])
        assert all(v.action == "allow" for v, _ in verdicts)
        assert final.action == "deny"

        # Delete edits the rolling line; a harmless Return clears it.
        gate = SafetyGate(None, mode="off", confirmations=False, platform="linux")
        await gate.check(_type("rm"))
        await gate.check(Command("press", {"keys": ["delete"]}, "press delete"))
        assert gate.typed_line == "r"
        await gate.check(_return())
        assert gate.typed_line == ""
        hello = await gate.check(_type("hello"))
        assert hello.action == "allow"
        assert gate.typed_line == "hello"
        await gate.check(_return())
        assert gate.typed_line == ""

        # With no buffer yet, a multiline text command that enters the line
        # is still checked by line_check directly (not only by rule_check).
        fresh = SafetyGate(None, mode="off", confirmations=False, platform="linux")
        multiline = Command("type", {"text": "rm -rf /\n"}, 'type "rm -rf /\\n"')
        direct = fresh.line_check(multiline)
        assert direct is not None and direct.action == "deny"
        assert gate_mod.TYPED_LINE_NOTE in direct.reason
        harmless = Command("type", {"text": "hello\n"}, 'type "hello\\n"')
        assert fresh.line_check(harmless) is None
        assert fresh.line_check(_return()) is None

    asyncio.run(go())


def test_gate_typed_line_backslash_continuation_and_control_return():
    async def go():
        gate = SafetyGate(None, mode="off", confirmations=False, platform="linux")
        assert (await gate.check(_type("su\\"))).action == "allow"
        assert gate.typed_line == "su\\"
        # Return after a trailing backslash continues the line instead of
        # clearing it (the shell joins the next line onto this one).
        assert (await gate.check(_return())).action == "allow"
        assert gate.typed_line == "su\\\n"
        assert (await gate.check(_type("do ls"))).action == "allow"
        assert gate.typed_line == "su\\\ndo ls"
        final = await gate.check(_return())
        assert final.action == "deny" and gate_mod.TYPED_LINE_NOTE in final.reason

        # Control+M is a Return chord: it checks the line but does not append
        # the typed "m" as text.
        gate = SafetyGate(None, mode="off", confirmations=False, platform="linux")
        await gate.check(_type("su"))
        hold = await gate.check(Command("hold", {"key": "control", "modifier": True}, "hold control"))
        assert hold.action == "allow"
        chord_ret = await gate.check(_type("m"))
        assert chord_ret.action == "allow"
        assert gate.typed_line == ""

    asyncio.run(go())


def test_gate_secure_target_verdict_and_fast_field():
    gate = SafetyGate(None, confirmations=False, platform="windows")
    secure_row = {"name": "Account", "role": "EditControl", "password": True}
    verdict = gate.secure_target_verdict(secure_row)
    assert verdict is not None and verdict.action == "deny"
    assert "secure" in verdict.reason

    assert gate.secure_target_verdict(secure_row, _type("secret")) is not None
    click = Command("click", {"x": 1, "y": 2}, "click 1 2")
    assert gate.secure_target_verdict(secure_row, click) is None
    assert gate.secure_target_verdict({"name": "Search", "role": "AXTextField"}) is None
    assert gate.secure_target_verdict(uia.UiaTarget(text="Account", x=1, y=2, w=10, h=10, password=True)) is not None

    # Fast path must not treat a password-flagged ordinary role as safe.
    assert SafetyGate.fast_field({"role": "AXTextField", "label": "Search"}) is True
    assert SafetyGate.fast_field({"role": "AXTextField", "label": "Account", "password": True}) is False
    assert SafetyGate.fast_field({"role": "AXSecureTextField", "label": "Search"}) is False
    assert SafetyGate.fast_field({"role": "AXTextField", "label": "Пароль"}) is False

"""Focused MCP observe tests: differential metadata, ROI/scale, validation and tool wiring."""

from __future__ import annotations

import asyncio
import base64
import io
import json

import pytest
from PIL import Image

from airdrive.core.config import Config
from airdrive.core.mcp import build
from airdrive.core.server.session import OBSERVE_MAX_EDGE, OBSERVE_MIN_EDGE, Session
from airdrive.core.types import Frame

EXISTING_TOOLS = {
    "airdrive_observe",
    "airdrive_run_task",
    "airdrive_task_status",
    "airdrive_tasks",
    "airdrive_act",
    "airdrive_point",
    "airdrive_decide",
    "airdrive_stop",
    "airdrive_set_mode",
}


def _jpeg(width=200, height=100, color=(20, 120, 200), *, split=False):
    image = Image.new("RGB", (width, height), color)
    if split:
        # Left half red, right half blue so ROI crops are distinguishable.
        for x in range(width // 2):
            for y in range(height):
                image.putpixel((x, y), (240, 20, 20))
        for x in range(width // 2, width):
            for y in range(height):
                image.putpixel((x, y), (20, 20, 240))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _push(session: Session, width=200, height=100, *, t=0.0, split=False, changed=True):
    frame = Frame(
        _jpeg(width, height, split=split),
        width,
        height,
        t,
        changed=changed,
    )
    session.ring.push(frame)
    return frame


@pytest.fixture
def session():
    s = Session(Config(), ws=object())
    try:
        yield s
    finally:
        s.tasks.close()


def _text(content):
    assert len(content) >= 1
    return json.loads(content[0].text)


# ------------------------------------------------------------- MCP tool surface


def test_existing_nine_tools_and_observe_arguments_are_preserved():
    class Bridge:
        async def close(self):
            pass

        async def call(self, op, **args):
            return {}

    async def go():
        m = build(bridge=Bridge())
        tools = await m.list_tools()
        assert {tool.name for tool in tools} == EXISTING_TOOLS
        observe = next(tool for tool in tools if tool.name == "airdrive_observe")
        props = observe.inputSchema["properties"]
        assert set(props) == {"since_seq", "roi", "max_edge", "include_image"}

    asyncio.run(go())


def test_mcp_tools_still_route_existing_operations():
    class Bridge:
        def __init__(self):
            self.calls = []

        async def close(self):
            pass

        async def call(self, op, **args):
            self.calls.append((op, args))
            return []

    bridge = Bridge()

    async def go():
        m = build(bridge=bridge)
        await m.call_tool("airdrive_tasks", {})
        await m.call_tool("airdrive_task_status", {"id": 7})
        await m.call_tool("airdrive_act", {"lines": ["click 10 20"]})
        await m.call_tool("airdrive_point", {"instruction": "Click Save"})
        await m.call_tool("airdrive_stop", {})
        await m.call_tool("airdrive_set_mode", {"mode": "drive"})

    asyncio.run(go())
    assert [op for op, _ in bridge.calls] == [
        "tasks",
        "task_status",
        "act",
        "act",
        "stop",
        "set_mode",
    ]
    assert bridge.calls[1][1] == {"id": 7}
    assert bridge.calls[2][1] == {"lines": ["click 10 20"]}
    assert bridge.calls[3][1] == {"lines": ['point "Click Save"']}
    assert bridge.calls[5][1] == {"mode": "drive"}


def test_mcp_observe_changed_returns_text_and_image_without_jpeg_duplication():
    class Bridge:
        async def close(self):
            pass

        async def call(self, op, **args):
            return {
                "seq": 4,
                "status": "changed",
                "observation_id": "obs_test",
                "width": 20,
                "height": 10,
                "label": "Listening",
                "mode": "dry-run",
                "tasks": [],
                "jpeg": base64.b64encode(b"jpeg-bytes").decode(),
            }

    async def go():
        result = await build(bridge=Bridge()).call_tool("airdrive_observe", {})
        assert len(result) == 2
        text = _text(result)
        assert text["seq"] == 4 and text["status"] == "changed"
        assert "jpeg" not in text
        assert result[1].type == "image"
        assert result[1].mimeType == "image/jpeg"
        assert base64.b64decode(result[1].data) == b"jpeg-bytes"

    asyncio.run(go())


def test_mcp_observe_unchanged_or_include_image_false_has_no_image():
    class Bridge:
        def __init__(self, response):
            self.response = response
            self.calls = []

        async def close(self):
            pass

        async def call(self, op, **args):
            self.calls.append((op, args))
            return dict(self.response)

    async def go():
        unchanged = {
            "seq": 4,
            "status": "unchanged",
            "observation_id": "obs_test",
            "width": 20,
            "height": 10,
            # Even if a bridge included a stale jpeg, unchanged must not expose it.
            "jpeg": "c3RhbGU=",
        }
        bridge = Bridge(unchanged)
        result = await build(bridge=bridge).call_tool("airdrive_observe", {"since_seq": 4})
        assert len(result) == 1
        assert result[0].type == "text"
        assert _text(result)["status"] == "unchanged"
        assert bridge.calls[0] == ("observe", {"since_seq": 4})

        bridge2 = Bridge(unchanged | {"status": "changed", "jpeg": "Y2hhbmdlZA=="})
        result = await build(bridge=bridge2).call_tool(
            "airdrive_observe",
            {"since_seq": 4, "roi": [1, 2, 3, 4], "max_edge": 64, "include_image": False},
        )
        assert len(result) == 1
        assert bridge2.calls[0] == (
            "observe",
            {"since_seq": 4, "roi": [1, 2, 3, 4], "max_edge": 64, "include_image": False},
        )

    asyncio.run(go())


def test_mcp_observe_end_to_end_with_session(session):
    class LocalBridge:
        async def close(self):
            pass

        async def call(self, op, **args):
            return await session.call(op, **args)

    async def go():
        _push(session)
        m = build(bridge=LocalBridge())
        first = await m.call_tool("airdrive_observe", {})
        assert len(first) == 2
        data = _text(first)
        assert data["status"] == "changed"
        assert data["seq"] == 1
        assert data["width"] == 200 and data["height"] == 100
        assert "observation_id" in data and "viewport" in data

        again = await m.call_tool("airdrive_observe", {"since_seq": data["seq"]})
        assert len(again) == 1
        same = _text(again)
        assert same["status"] == "unchanged"
        assert same["observation_id"] == data["observation_id"]
        assert same["seq"] == data["seq"]

        _push(session, split=True)
        changed = await m.call_tool(
            "airdrive_observe",
            {"since_seq": data["seq"], "roi": [100, 0, 200, 100], "max_edge": 50},
        )
        assert len(changed) == 2
        fresh = _text(changed)
        assert fresh["status"] == "changed"
        assert fresh["seq"] == 2
        assert fresh["width"] == 50 and fresh["height"] == 50
        assert fresh["viewport"]["roi"] == [100, 0, 200, 100]
        assert fresh["viewport"]["max_edge"] == 50

    asyncio.run(go())


# --------------------------------------------------------------- Session observe


def test_observe_backward_compatible_keys_and_revision_fields(session):
    _push(session)

    async def go():
        data = await session.call("observe")
        for key in ("jpeg", "seq", "label", "mode", "tasks"):
            assert key in data
        assert data["status"] == "changed"
        assert data["seq"] == data["frame_seq"] == 1
        assert data["label"] == session.status and data["mode"] == session.mode
        assert data["tasks"] == []
        assert data["observation_id"]
        assert data["width"] == 200 and data["height"] == 100
        assert data["viewport"] == {
            "roi": None,
            "max_edge": None,
            "width": 200,
            "height": 100,
        }

    asyncio.run(go())


def test_observe_unchanged_only_for_same_seq_and_viewport(session):
    _push(session)

    async def go():
        first = await session.call("observe")
        assert first["status"] == "changed" and "jpeg" in first

        same = await session.call("observe", since_seq=first["seq"])
        assert same["status"] == "unchanged"
        assert same["seq"] == first["seq"]
        assert same["observation_id"] == first["observation_id"]
        assert "jpeg" not in same

        # Same frame but a different viewport is a fresh observation.
        cropped = await session.call("observe", since_seq=first["seq"], max_edge=80)
        assert cropped["status"] == "changed" and "jpeg" in cropped
        assert cropped["width"] == 80 and cropped["height"] == 40
        assert cropped["observation_id"] != first["observation_id"]

        repeat = await session.call("observe", since_seq=first["seq"], max_edge=80)
        assert repeat["status"] == "unchanged" and "jpeg" not in repeat
        assert repeat["observation_id"] == cropped["observation_id"]

        # A new frame returns a fresh image even when max_edge matches.
        _push(session, changed=False)
        fresh = await session.call("observe", since_seq=first["seq"], max_edge=80)
        assert fresh["status"] == "changed" and "jpeg" in fresh
        assert fresh["seq"] == 2
        assert fresh["observation_id"] != cropped["observation_id"]

    asyncio.run(go())


def test_observe_include_image_false_and_late_image_does_not_claim_unchanged(session):
    _push(session)

    async def go():
        meta = await session.call("observe", since_seq=1, include_image=False)
        assert meta["status"] == "changed"
        assert "jpeg" not in meta
        assert meta["seq"] == 1 and meta["observation_id"]

        # The caller never received an image, so requesting one must deliver it.
        image = await session.call("observe", since_seq=1, include_image=True)
        assert image["status"] == "changed"
        assert "jpeg" in image
        assert image["observation_id"] == meta["observation_id"]

        # Metadata-only poll over the same viewport stays differential.
        unchanged = await session.call("observe", since_seq=1, include_image=False)
        assert unchanged["status"] == "unchanged"
        assert "jpeg" not in unchanged

    asyncio.run(go())


def test_observe_roi_crops_the_correct_pixels_and_downscales(session):
    _push(session, split=True)

    async def go():
        data = await session.call("observe", roi=[100, 0, 200, 100], max_edge=50)
        assert data["status"] == "changed"
        assert data["width"] == 50 and data["height"] == 50
        assert data["viewport"] == {
            "roi": [100, 0, 200, 100],
            "max_edge": 50,
            "width": 50,
            "height": 50,
        }
        image = Image.open(io.BytesIO(base64.b64decode(data["jpeg"])))
        assert image.size == (50, 50)
        r, g, b = image.getpixel((25, 25))
        # Right half was blue; the crop must not return the red half or full frame.
        assert b > 150 and r < 100

    asyncio.run(go())


def test_observe_clamps_max_edge_to_bounded_range(session):
    _push(session, width=3000, height=100)

    async def go():
        huge = await session.call("observe", max_edge=999999)
        assert huge["width"] == OBSERVE_MAX_EDGE
        assert max(huge["width"], huge["height"]) <= OBSERVE_MAX_EDGE
        assert huge["viewport"]["max_edge"] == OBSERVE_MAX_EDGE
        decoded = Image.open(io.BytesIO(base64.b64decode(huge["jpeg"])))
        assert decoded.size == (huge["width"], huge["height"])

        tiny = await session.call("observe", max_edge=1)
        assert tiny["width"] == OBSERVE_MIN_EDGE
        assert tiny["viewport"]["max_edge"] == OBSERVE_MIN_EDGE

        negative = await session.call("observe", max_edge=-10)
        assert negative["viewport"]["max_edge"] == OBSERVE_MIN_EDGE

    asyncio.run(go())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"since_seq": -1},
        {"since_seq": "1"},
        {"since_seq": True},
        {"roi": [0, 0, 10]},
        {"roi": [0, 0, 10, "x"]},
        {"roi": [-1, 0, 10, 10]},
        {"roi": [10, 0, 10, 10]},
        {"roi": [0, 10, 10, 10]},
        {"roi": [0, 0, 201, 100]},
        {"roi": [0, 0, 200, 101]},
        {"max_edge": "small"},
        {"max_edge": True},
        {"max_edge": 1.5},
        {"include_image": "yes"},
    ],
)
def test_observe_rejects_invalid_arguments(session, kwargs):
    _push(session)

    async def go():
        with pytest.raises(ValueError):
            await session.call("observe", **kwargs)
        # Invalid requests never consume or replace the last observation.
        assert session._last_observe is None

    asyncio.run(go())


def test_observe_freshness_fields_and_held_frames(session, monkeypatch):
    frame = _push(session, t=2.0, changed=False)
    monkeypatch.setattr(session.clock, "now", lambda: 2.5)

    async def go():
        data = await session.call("observe")
        assert data["status"] == "changed"
        assert data["age_ms"] == 500.0
        assert data["captured_t"] == 2.0
        assert data["changed"] is False
        assert data["fresh"] is True
        assert data["frame_seq"] == frame.seq

        # A held frame is stale and must never be returned, even if seq matches.
        session.note_frames_held("password field hidden")
        with pytest.raises(ValueError, match="held:"):
            await session.call("observe", since_seq=frame.seq)

    asyncio.run(go())

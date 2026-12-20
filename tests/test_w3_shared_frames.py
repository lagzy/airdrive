"""Wave 3 shared-memory frame channel tests (writer/reader, cross-process)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import time
import uuid
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from airdrive.core.capture.shared import (
    HEADER_SIZE,
    MAGIC,
    VERSION,
    FrameSnapshot,
    SharedFrameReader,
    SharedFrameWriter,
)

_HEADER_FMT = "<IIQdIIIIQ"


def _unique_name(tag: str) -> str:
    return f"airdrive_test_{tag}_{os.getpid()}_{uuid.uuid4().hex[:10]}"


def test_write_read_roundtrip_pil_and_numpy():
    writer = SharedFrameWriter.create(32, 24, slots=3)
    assert writer.max_width == 32
    assert writer.max_height == 24
    assert writer.slots == 3
    assert writer.name
    reader = SharedFrameReader(writer.name)
    try:
        assert writer.stats() == {"seq": 0, "writes": 0, "width": 0, "height": 0}
        assert reader.read_latest() is None

        img = Image.new("RGB", (7, 5), (10, 20, 30))
        assert writer.write(img, timestamp=123.5) == 1
        snap = reader.read_latest()
        assert isinstance(snap, FrameSnapshot)
        assert (snap.seq, snap.width, snap.height) == (1, 7, 5)
        assert snap.timestamp == 123.5
        assert snap.array.shape == (5, 7, 3)
        assert snap.array.dtype == np.uint8
        assert snap.array.flags.writeable
        assert np.all(snap.array == np.array([10, 20, 30], dtype=np.uint8))
        assert writer.stats() == {"seq": 1, "writes": 1, "width": 7, "height": 5}

        frame = (np.arange(12 * 9 * 3, dtype=np.uint8) * 3).reshape(12, 9, 3)
        assert writer.write(frame, timestamp=9.0) == 2
        snap = reader.read_latest()
        assert (snap.seq, snap.width, snap.height) == (2, 9, 12)
        assert snap.timestamp == 9.0
        assert np.array_equal(snap.array, frame)
        assert writer.stats() == {"seq": 2, "writes": 2, "width": 9, "height": 12}

        # Capacity boundary is accepted.
        full = np.full((24, 32, 3), 42, dtype=np.uint8)
        assert writer.write(full) == 3
        assert np.array_equal(reader.read_latest().array, full)
    finally:
        reader.close()
        writer.close()


def test_oversized_and_invalid_frames_rejected():
    writer = SharedFrameWriter.create(8, 6)
    reader = SharedFrameReader(writer.name)
    try:
        with pytest.raises(ValueError, match="exceeds"):
            writer.write(np.zeros((7, 8, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="exceeds"):
            writer.write(np.zeros((6, 9, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="dtype"):
            writer.write(np.zeros((6, 8, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="shape"):
            writer.write(np.zeros((6, 8), dtype=np.uint8))
        with pytest.raises(ValueError, match="shape"):
            writer.write(np.zeros((6, 8, 4), dtype=np.uint8))
        with pytest.raises(ValueError, match="dimensions"):
            writer.write(np.zeros((0, 4, 3), dtype=np.uint8))
        with pytest.raises(ValueError, match="RGB"):
            writer.write(Image.new("RGBA", (4, 4), (1, 2, 3, 4)))
        with pytest.raises(TypeError):
            writer.write("not an image")

        # Rejections must not publish a frame or advance statistics.
        assert writer.stats() == {"seq": 0, "writes": 0, "width": 0, "height": 0}
        assert reader.read_latest() is None

        ok = np.zeros((6, 8, 3), dtype=np.uint8)
        assert writer.write(ok) == 1
        assert reader.read_latest().seq == 1
    finally:
        reader.close()
        writer.close()


def test_wraparound_across_more_than_slots():
    writer = SharedFrameWriter.create(10, 8, slots=3)
    reader = SharedFrameReader(writer.name)
    try:
        for i in range(1, 11):
            frame = ((np.arange(8 * 10 * 3, dtype=np.uint8) + i) % 251).reshape(8, 10, 3)
            seq = writer.write(frame, timestamp=float(i))
            assert seq == i
            snap = reader.read_latest()
            assert snap is not None
            assert snap.seq == i
            assert snap.timestamp == float(i)
            assert snap.array.shape == (8, 10, 3)
            assert np.array_equal(snap.array, frame)
        assert writer.stats() == {"seq": 10, "writes": 10, "width": 10, "height": 8}
        # Slot metadata must track the latest frame after wraparound.
        final = np.full((8, 10, 3), 200, dtype=np.uint8)
        assert writer.write(final) == 11
        snap = reader.read_latest(wait_seq_after=10, timeout_s=0.5)
        assert snap is not None and snap.seq == 11
        assert np.array_equal(snap.array, final)
    finally:
        reader.close()
        writer.close()


def test_copy_true_fresh_writeable_copy_false_readonly_view():
    writer = SharedFrameWriter.create(8, 6, slots=3)
    reader = SharedFrameReader(writer.name)
    view = None
    try:
        frame1 = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
        writer.write(frame1)

        snap = reader.read_latest()  # copy=True default
        assert snap.array.flags.writeable
        assert np.array_equal(snap.array, frame1)
        snap.array[:] = 0
        assert np.array_equal(reader.read_latest().array, frame1)

        view = reader.read_latest(copy=False)
        assert view is not None
        assert not view.array.flags.writeable
        assert np.array_equal(view.array, frame1)
        with pytest.raises(ValueError):
            view.array[0, 0, 0] = 1

        before = reader.read_latest(copy=True)
        frame2 = np.full((6, 8, 3), 99, dtype=np.uint8)
        writer.write(frame2)
        assert np.array_equal(before.array, frame1)
        after = reader.read_latest(copy=True)
        assert after.seq == 2
        assert np.array_equal(after.array, frame2)
        assert after.array.flags.writeable

        # Closing while a copy=False view is alive must stay safe and the
        # deferred detach completes once the view is gone.
        view = None
        live_view = reader.read_latest(copy=False)
        assert live_view is not None
        reader.close()
        del live_view
        reader.close()
    finally:
        view = None
        reader.close()
        reader.close()
        writer.close()


def test_torn_read_retries_and_returns_consistent_frame():
    writer = SharedFrameWriter.create(16, 12, slots=3)
    reader = SharedFrameReader(writer.name)
    try:
        frame1 = np.full((12, 16, 3), 11, dtype=np.uint8)
        frame2 = np.full((12, 16, 3), 77, dtype=np.uint8)
        assert writer.write(frame1) == 1

        original_copy = reader._copy_frame
        calls = {"n": 0}

        def torn_copy(slot, width, height, copy):
            # Simulate the writer publishing a new frame mid-copy: the
            # reader's header re-check must discard the torn result.
            calls["n"] += 1
            if calls["n"] == 1:
                assert writer.write(frame2) == 2
            return original_copy(slot, width, height, copy)

        reader._copy_frame = torn_copy  # type: ignore[method-assign]
        snap = reader.read_latest()
        assert calls["n"] == 2
        assert snap is not None
        assert snap.seq == 2
        assert np.array_equal(snap.array, frame2)
    finally:
        reader.close()
        writer.close()


def test_wait_behavior_timeout_and_empty_buffer():
    writer = SharedFrameWriter.create(8, 6, slots=3)
    reader = SharedFrameReader(writer.name)
    try:
        assert reader.read_latest(wait_seq_after=0, timeout_s=0.0) is None
        t0 = time.monotonic()
        assert reader.read_latest(wait_seq_after=0, timeout_s=0.04) is None
        assert time.monotonic() - t0 >= 0.025

        frame1 = np.ones((6, 8, 3), dtype=np.uint8)
        writer.write(frame1, timestamp=1.5)
        snap = reader.read_latest(wait_seq_after=0, timeout_s=0.0)
        assert snap is not None and snap.seq == 1

        # Timeout with no newer sequence returns the latest (same) frame.
        t0 = time.monotonic()
        same = reader.read_latest(wait_seq_after=1, timeout_s=0.04)
        elapsed = time.monotonic() - t0
        assert same is not None and same.seq == 1
        assert elapsed >= 0.025

        frame2 = np.full((6, 8, 3), 7, dtype=np.uint8)
        writer.write(frame2, timestamp=2.5)
        t0 = time.monotonic()
        newer = reader.read_latest(wait_seq_after=1, timeout_s=1.0)
        assert newer is not None and newer.seq == 2
        assert newer.timestamp == 2.5
        assert np.array_equal(newer.array, frame2)
        assert time.monotonic() - t0 < 0.5
    finally:
        reader.close()
        writer.close()


_CHILD_SCRIPT = r"""
import json
import sys
import time

from airdrive.core.capture.shared import SharedFrameReader


def snap_dict(s):
    if s is None:
        return None
    return {
        "seq": s.seq,
        "width": s.width,
        "height": s.height,
        "timestamp": s.timestamp,
        "sum": int(s.array.sum()),
        "shape": list(s.array.shape),
        "writeable": bool(s.array.flags.writeable),
    }


name = sys.argv[1]
reader = SharedFrameReader(name)
print("ready", flush=True)

a = reader.read_latest(wait_seq_after=0, timeout_s=5.0)
print("json " + json.dumps({"a": snap_dict(a)}), flush=True)

sys.stdin.readline()

b = reader.read_latest(wait_seq_after=a.seq, timeout_s=5.0)
print("json " + json.dumps({"b": snap_dict(b)}), flush=True)

t0 = time.monotonic()
c = reader.read_latest(wait_seq_after=b.seq, timeout_s=0.08)
print("json " + json.dumps({"c": snap_dict(c), "dt": time.monotonic() - t0}), flush=True)

e = reader.read_latest(wait_seq_after=b.seq + 100, timeout_s=0.02)
print("json " + json.dumps({"e": snap_dict(e)}), flush=True)

reader.close()
reader.close()
print("done", flush=True)
"""


def _read_child_line(proc: subprocess.Popen) -> str:
    line = proc.stdout.readline()
    if not line:
        err = proc.stderr.read() if proc.stderr is not None else ""
        proc.wait(timeout=5)
        pytest.fail(f"child exited early (rc={proc.returncode}): {err}")
    return line.strip()


def _parse_json_line(line: str) -> dict:
    assert line.startswith("json "), line
    return json.loads(line[len("json "):])


def test_cross_process_reader_wait_and_timeout():
    repo_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    writer = SharedFrameWriter.create(32, 24, slots=3)
    frame1 = (np.arange(24 * 32 * 3, dtype=np.uint8) % 251).reshape(24, 32, 3)
    assert writer.write(frame1, timestamp=11.0) == 1

    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", _CHILD_SCRIPT, writer.name],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert _read_child_line(proc) == "ready"

        a = _parse_json_line(_read_child_line(proc))["a"]
        assert a is not None
        assert (a["seq"], a["width"], a["height"]) == (1, 32, 24)
        assert a["timestamp"] == 11.0
        assert a["shape"] == [24, 32, 3]
        assert a["sum"] == int(frame1.sum())
        assert a["writeable"] is True

        frame2 = ((np.arange(12 * 16 * 3, dtype=np.uint8) * 7) % 253).reshape(12, 16, 3)
        assert writer.write(frame2, timestamp=22.5) == 2
        assert proc.stdin is not None
        proc.stdin.write("go\n")
        proc.stdin.flush()

        b = _parse_json_line(_read_child_line(proc))["b"]
        assert b is not None
        assert (b["seq"], b["width"], b["height"]) == (2, 16, 12)
        assert b["timestamp"] == 22.5
        assert b["shape"] == [12, 16, 3]
        assert b["sum"] == int(frame2.sum())

        c_obj = _parse_json_line(_read_child_line(proc))
        c = c_obj["c"]
        assert c is not None and c["seq"] == 2
        assert c["sum"] == int(frame2.sum())
        assert c_obj["dt"] >= 0.05

        e = _parse_json_line(_read_child_line(proc))["e"]
        assert e is not None and e["seq"] == 2

        assert _read_child_line(proc) == "done"
        assert proc.wait(timeout=5) == 0
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        if proc.stderr is not None:
            proc.stderr.close()
        if proc.stdout is not None:
            proc.stdout.close()
        writer.close()
    assert proc.returncode == 0, stderr


def test_idempotent_close_context_manager_and_no_mapping_leak():
    name = _unique_name("ctx")
    with SharedFrameWriter.create(8, 6, name=name) as writer:
        assert writer.name == name
        reader = SharedFrameReader(writer.name)
        writer.write(np.zeros((6, 8, 3), dtype=np.uint8))
        snap = reader.read_latest()
        assert snap is not None and snap.seq == 1
        reader.close()
        reader.close()
        with pytest.raises(RuntimeError):
            reader.read_latest()

    # Writer was closed by the context manager; double close is a no-op.
    writer.close()
    with pytest.raises(RuntimeError):
        writer.write(np.zeros((6, 8, 3), dtype=np.uint8))
    with pytest.raises(OSError):
        SharedFrameReader(name)

    if sys.platform == "win32":
        import _winapi

        with pytest.raises(OSError):
            _winapi.OpenFileMapping(_winapi.FILE_MAP_READ, False, name)


def test_create_failure_and_duplicate_name_do_not_leak_or_unlink_foreign_buffer():
    name = _unique_name("dup")
    writer = SharedFrameWriter.create(8, 6, name=name)
    try:
        with pytest.raises(FileExistsError):
            SharedFrameWriter.create(8, 6, name=name)
        reader = SharedFrameReader(name)
        assert reader.read_latest() is None
        reader.close()
        # Original buffer is still usable after the failed duplicate create.
        assert writer.write(np.zeros((6, 8, 3), dtype=np.uint8)) == 1
    finally:
        writer.close()

    with pytest.raises(ValueError):
        SharedFrameWriter.create(0, 10)
    with pytest.raises(ValueError):
        SharedFrameWriter.create(8, 6, slots=0)
    with pytest.raises(ValueError):
        SharedFrameWriter.create(8, 6, slots=99)

    fail_name = _unique_name("fail")
    with pytest.MonkeyPatch.context() as mp:
        def boom(self):
            raise RuntimeError("init boom")

        mp.setattr(SharedFrameWriter, "_init_header", boom)
        with pytest.raises(RuntimeError, match="init boom"):
            SharedFrameWriter.create(8, 6, name=fail_name)
    with pytest.raises(OSError):
        SharedFrameReader(fail_name)


def test_corrupt_and_mismatched_buffers_raise_value_error():
    cases = [
        ("magic", {"magic": 0x12345678}, 1024, "magic"),
        ("version", {"version": 99}, HEADER_SIZE + 3 * 192, "version"),
        ("channels", {"channels": 4}, HEADER_SIZE + 3 * 192, "channels"),
        ("slots", {"slots": 0}, HEADER_SIZE + 3 * 192, "slots"),
        ("slot_bytes", {"slot_bytes": 32}, HEADER_SIZE + 3 * 192, "slot_bytes"),
        ("truncated", {"slots": 16, "slot_bytes": 4096}, 1024, "corrupt"),
    ]
    for tag, overrides, size, match in cases:
        name = _unique_name(f"bad_{tag}")
        shm = SharedMemory(create=True, size=size, name=name)
        try:
            header = {
                "magic": MAGIC,
                "version": VERSION,
                "latest_seq": 0,
                "timestamp": 0.0,
                "slots": 3,
                "width": 8,
                "height": 6,
                "channels": 3,
                "slot_bytes": 192,
            }
            header.update(overrides)
            struct.pack_into(
                _HEADER_FMT,
                shm.buf,
                0,
                header["magic"],
                header["version"],
                header["latest_seq"],
                header["timestamp"],
                header["slots"],
                header["width"],
                header["height"],
                header["channels"],
                header["slot_bytes"],
            )
            with pytest.raises(ValueError, match=match):
                SharedFrameReader(name)
        finally:
            shm.close()
            shm.unlink()

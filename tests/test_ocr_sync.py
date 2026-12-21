"""Synchronous OCR bridge tests for WinOcr/LinuxOcr read_sync."""
from __future__ import annotations

import asyncio
import threading
import time

from airdrive.ocr import (
    LinuxOcr,
    OcrLine,
    OcrResult,
    OcrWord,
    WinOcr,
)


def _result(width, height):
    return OcrResult(
        lines=(OcrLine((OcrWord("ok", 1, 2, 3, 4, 0, True),)),),
        width=int(width),
        height=int(height),
    )


def test_read_sync_empty_input_never_raises():
    for cls in (WinOcr, LinuxOcr):
        ocr = cls(timeout=0.05)
        try:
            res = ocr.read_sync(b"", 10, 20)
            assert isinstance(res, OcrResult)
            assert (res.width, res.height) == (10, 20)
            assert res.empty
        finally:
            ocr.stop()


def test_linux_read_sync_runs_coroutine_and_never_raises():
    ocr = LinuxOcr(timeout=0.05)

    async def ok_read(jpeg, width, height):
        return _result(width, height)

    ocr.read = ok_read
    res = ocr.read_sync(b"jpeg", 30, 40)
    assert res.lines and res.lines[0].text == "ok"
    assert (res.width, res.height) == (30, 40)

    async def bad_read(jpeg, width, height):
        raise RuntimeError("boom")

    ocr.read = bad_read
    res = ocr.read_sync(b"jpeg", 30, 40)
    assert res.empty and (res.width, res.height) == (30, 40)

    async def slow_read(jpeg, width, height):
        await asyncio.sleep(0.5)
        return _result(width, height)

    ocr.read = slow_read
    started = time.monotonic()
    res = ocr.read_sync(b"jpeg", 30, 40, timeout=0.05)
    assert res.empty
    assert time.monotonic() - started < 0.45


def test_winocr_read_sync_uses_own_loop_and_times_out():
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert ready.wait(1.0)
    ocr = WinOcr(timeout=0.05)
    ocr._loop = loop
    ocr._thread = thread
    ocr._engine = object()
    ocr._error = None
    ocr._ready.set()
    try:
        async def ok_read(jpeg, width, height):
            return _result(width, height)

        ocr.read = ok_read
        res = ocr.read_sync(b"jpeg", 50, 60)
        assert res.lines and res.lines[0].text == "ok"
        assert (res.width, res.height) == (50, 60)

        async def bad_read(jpeg, width, height):
            raise RuntimeError("boom")

        ocr.read = bad_read
        res = ocr.read_sync(b"jpeg", 50, 60)
        assert res.empty and (res.width, res.height) == (50, 60)

        async def slow_read(jpeg, width, height):
            await asyncio.sleep(0.5)
            return _result(width, height)

        ocr.read = slow_read
        started = time.monotonic()
        res = ocr.read_sync(b"jpeg", 50, 60, timeout=0.05)
        assert res.empty
        assert time.monotonic() - started < 0.5

        ocr._closed = True
        assert ocr.read_sync(b"jpeg", 50, 60).empty
    finally:
        try:
            loop.call_soon_threadsafe(loop.stop)
        except Exception:
            pass
        thread.join(1.0)
        try:
            loop.close()
        except Exception:
            pass

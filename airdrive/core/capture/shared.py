"""Cross-process triple-buffered shared-memory frame channel.

A single writer process publishes RGB frames into a fixed-size shared memory
buffer; any number of reader processes attach by name and read the latest
frame without copying pixels through a pipe or socket.

Layout (all integers little-endian, 64-byte aligned slots):

* ``[0, 512)`` fixed header:

  - control block at offset 0 (``<IIQdIIIIQ``):
    magic, version, latest_seq, timestamp, slots, width, height, channels,
    slot_bytes
  - per-slot metadata table at offset 64, ``MAX_SLOTS`` entries of
    ``<QdII``: seq, timestamp, width, height
* ``[512, ...)``: ``slots`` contiguous pixel slots, each ``slot_bytes``
  long. Frame rows are stored contiguous RGB uint8 (h * w * 3 bytes).

Publication protocol (single writer, no locks):

1. mark the target slot's sequence 0
2. copy pixels into the slot
3. write the slot metadata (seq, timestamp, width, height)
4. store the new ``latest_seq``

Readers pick ``slot = (latest_seq - 1) % slots``, verify the slot's sequence
matches, copy the pixels and re-check both ``latest_seq`` and the slot
sequence afterwards.  If anything changed during the copy the read is
discarded and retried, so partially overwritten (torn) frames are never
returned.
"""

from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np
from PIL import Image

MAGIC = int.from_bytes(b"AFRM", "little")
VERSION = 1
CHANNELS = 3
MAX_SLOTS = 16
HEADER_SIZE = 512
SLOT_ALIGN = 64
SLOT_META_OFFSET = 64
SLOT_META_SIZE = 24  # <QdII

# magic, version, latest_seq, timestamp, slots, width, height, channels, slot_bytes
_HEADER_FMT = "<IIQdIIIIQ"
_HEADER_SIZE_ACTUAL = struct.calcsize(_HEADER_FMT)  # 48 bytes
_OFF_LATEST_SEQ = 8
_OFF_HEADER_TIMESTAMP = 16
_SLOT_META_FMT = "<QdII"

_POLL_S = 0.004
_MAX_READ_ATTEMPTS = 128


def _align64(value: int) -> int:
    return (value + SLOT_ALIGN - 1) // SLOT_ALIGN * SLOT_ALIGN


@dataclass(frozen=True)
class FrameSnapshot:
    """A frame read from shared memory.

    ``array`` is RGB uint8 with shape ``(height, width, 3)``. It is a fresh
    writeable ndarray when read with ``copy=True`` (the default). With
    ``copy=False`` it is a read-only view into shared memory whose contents
    may change on the next write and which is invalidated by ``close()``.
    """

    seq: int
    width: int
    height: int
    timestamp: float
    array: np.ndarray


class SharedFrameWriter:
    """Creates and owns a shared-memory frame buffer."""

    def __init__(self, shm: SharedMemory, max_width: int, max_height: int, slots: int, slot_bytes: int):
        self._shm = shm
        self.name = shm.name
        self.max_width = max_width
        self.max_height = max_height
        self.slots = slots
        self._slot_bytes = slot_bytes
        self._buf: memoryview | None = shm.buf
        self._lock = threading.Lock()
        self._closed = False
        self._seq = 0
        self._writes = 0
        self._last_width = 0
        self._last_height = 0

    @classmethod
    def create(
        cls,
        max_width: int,
        max_height: int,
        slots: int = 3,
        name: str | None = None,
    ) -> "SharedFrameWriter":
        max_width = int(max_width)
        max_height = int(max_height)
        slots = int(slots)
        if max_width <= 0 or max_height <= 0:
            raise ValueError("max_width and max_height must be positive")
        if not 1 <= slots <= MAX_SLOTS:
            raise ValueError(f"slots must be between 1 and {MAX_SLOTS}, got {slots}")
        slot_bytes = _align64(max_width * max_height * CHANNELS)
        size = HEADER_SIZE + slots * slot_bytes

        shm = SharedMemory(create=True, size=size, name=name)
        try:
            writer = cls(shm, max_width, max_height, slots, slot_bytes)
            writer._init_header()
            return writer
        except BaseException:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
            raise

    def _init_header(self) -> None:
        buf = self._buf
        assert buf is not None
        buf[:HEADER_SIZE] = b"\x00" * HEADER_SIZE
        struct.pack_into(
            _HEADER_FMT,
            buf,
            0,
            MAGIC,
            VERSION,
            0,
            0.0,
            self.slots,
            self.max_width,
            self.max_height,
            CHANNELS,
            self._slot_bytes,
        )

    def write(self, image: Any, timestamp: float | None = None) -> int:
        """Publish a frame into the next slot and return its sequence number."""
        array = self._coerce(image)
        height, width = int(array.shape[0]), int(array.shape[1])
        if width > self.max_width or height > self.max_height:
            raise ValueError(
                f"frame {width}x{height} exceeds shared buffer capacity "
                f"{self.max_width}x{self.max_height}"
            )
        ts = time.time() if timestamp is None else float(timestamp)

        with self._lock:
            if self._closed or self._buf is None:
                raise RuntimeError("SharedFrameWriter is closed")
            seq = self._seq + 1
            slot = (seq - 1) % self.slots
            meta_off = SLOT_META_OFFSET + slot * SLOT_META_SIZE
            pixel_off = HEADER_SIZE + slot * self._slot_bytes
            count = width * height * CHANNELS
            # 1) invalidate slot metadata while pixels are overwritten
            struct.pack_into("<Q", self._buf, meta_off, 0)
            # 2) copy pixels
            view = np.frombuffer(
                self._buf, dtype=np.uint8, count=count, offset=pixel_off
            ).reshape(height, width, CHANNELS)
            view[:] = array
            del view
            # 3) publish slot metadata
            struct.pack_into(_SLOT_META_FMT, self._buf, meta_off, seq, ts, width, height)
            # 4) publish the new sequence last
            struct.pack_into("<Q", self._buf, _OFF_LATEST_SEQ, seq)
            struct.pack_into("<d", self._buf, _OFF_HEADER_TIMESTAMP, ts)
            self._seq = seq
            self._writes += 1
            self._last_width = width
            self._last_height = height
            return seq

    def _coerce(self, image: Any) -> np.ndarray:
        if isinstance(image, Image.Image):
            if image.mode != "RGB":
                raise ValueError(f"expected an RGB PIL image, got mode {image.mode!r}")
            array = np.asarray(image)
        else:
            if not isinstance(image, np.ndarray):
                raise TypeError(f"image must be a PIL RGB Image or numpy array, got {type(image).__name__}")
            if image.dtype != np.uint8:
                raise ValueError(f"image array must have dtype uint8, got {image.dtype}")
            if image.ndim != 3 or image.shape[2] != CHANNELS:
                raise ValueError(f"image array must have shape (h, w, 3), got {image.shape}")
            array = np.ascontiguousarray(image)
        if array.ndim != 3 or array.shape[2] != CHANNELS or array.dtype != np.uint8:
            raise ValueError(f"frame must be an RGB uint8 array, got shape {array.shape} dtype {array.dtype}")
        if array.shape[0] <= 0 or array.shape[1] <= 0:
            raise ValueError(f"frame dimensions must be positive, got {array.shape}")
        return array

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "seq": self._seq,
                "writes": self._writes,
                "width": self._last_width,
                "height": self._last_height,
            }

    def close(self) -> None:
        """Close and unlink the buffer. Safe to call more than once."""
        if self._closed:
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            shm = self._shm
            self._shm = None
            self._buf = None
            if shm is None:
                return
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass

    def __enter__(self) -> "SharedFrameWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class SharedFrameReader:
    """Attaches to a shared-memory frame buffer created by a SharedFrameWriter."""

    def __init__(self, name: str):
        shm = SharedMemory(name=name, create=False)
        try:
            if shm.size < HEADER_SIZE:
                raise ValueError(
                    f"corrupt shared frame buffer: size {shm.size} is smaller than header"
                )
            buf = shm.buf
            (
                magic,
                version,
                _latest_seq,
                _timestamp,
                slots,
                max_width,
                max_height,
                channels,
                slot_bytes,
            ) = struct.unpack_from(_HEADER_FMT, buf, 0)
            if magic != MAGIC:
                raise ValueError(f"corrupt shared frame buffer: bad magic 0x{magic:08x}")
            if version != VERSION:
                raise ValueError(f"unsupported shared frame buffer version {version}")
            if channels != CHANNELS:
                raise ValueError(
                    f"corrupt shared frame buffer: channels {channels} != {CHANNELS}"
                )
            if not 1 <= slots <= MAX_SLOTS:
                raise ValueError(f"corrupt shared frame buffer: invalid slots {slots}")
            if max_width <= 0 or max_height <= 0:
                raise ValueError(
                    f"corrupt shared frame buffer: invalid dimensions {max_width}x{max_height}"
                )
            min_slot_bytes = max_width * max_height * CHANNELS
            if slot_bytes < min_slot_bytes or slot_bytes % SLOT_ALIGN != 0:
                raise ValueError(f"corrupt shared frame buffer: invalid slot_bytes {slot_bytes}")
            expected = HEADER_SIZE + slots * slot_bytes
            if shm.size < expected:
                raise ValueError(
                    f"corrupt shared frame buffer: size {shm.size} < expected {expected}"
                )
        except BaseException:
            shm.close()
            raise

        self._shm = shm
        self._buf: memoryview | None = shm.buf
        self.name = shm.name
        self.slots = int(slots)
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self._slot_bytes = int(slot_bytes)
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed or self._buf is None:
            raise RuntimeError("SharedFrameReader is closed")

    def _latest_seq(self) -> int:
        buf = self._buf
        assert buf is not None
        return struct.unpack_from("<Q", buf, _OFF_LATEST_SEQ)[0]

    def read_latest(
        self,
        wait_seq_after: int | None = None,
        timeout_s: float = 0.0,
        copy: bool = True,
    ) -> FrameSnapshot | None:
        """Return the latest published frame snapshot, or None if none exists.

        With ``wait_seq_after`` set, poll until a frame with
        ``seq > wait_seq_after`` is published or ``timeout_s`` elapses. On
        timeout the latest frame is returned even if its sequence is not newer
        (or None if no frame has ever been written).

        ``copy=True`` returns a fresh writeable ndarray. ``copy=False``
        returns a read-only view into shared memory which is only valid until
        the next write or ``close()``.
        """
        self._ensure_open()
        if wait_seq_after is not None:
            deadline = time.monotonic() + max(0.0, float(timeout_s))
            while True:
                self._ensure_open()
                if self._latest_seq() > wait_seq_after:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                time.sleep(min(_POLL_S, remaining))
        return self._read_snapshot(copy=copy)

    def _copy_frame(self, slot: int, width: int, height: int, copy: bool) -> np.ndarray:
        buf = self._buf
        assert buf is not None
        offset = HEADER_SIZE + slot * self._slot_bytes
        count = width * height * CHANNELS
        view = np.frombuffer(buf, dtype=np.uint8, count=count, offset=offset).reshape(
            height, width, CHANNELS
        )
        if copy:
            return view.copy()
        view.setflags(write=False)
        return view

    def _read_snapshot(self, copy: bool) -> FrameSnapshot | None:
        for attempt in range(_MAX_READ_ATTEMPTS):
            self._ensure_open()
            buf = self._buf
            assert buf is not None
            seq = self._latest_seq()
            if seq == 0:
                return None
            slot = (seq - 1) % self.slots
            meta_off = SLOT_META_OFFSET + slot * SLOT_META_SIZE
            slot_seq, timestamp, width, height = struct.unpack_from(_SLOT_META_FMT, buf, meta_off)
            if (
                slot_seq != seq
                or width <= 0
                or height <= 0
                or width > self.max_width
                or height > self.max_height
            ):
                self._retry_pause(attempt)
                continue

            array = self._copy_frame(slot, width, height, copy)

            # Confirm the writer did not overwrite this frame while we copied.
            if self._latest_seq() != seq:
                self._retry_pause(attempt)
                continue
            if struct.unpack_from("<Q", buf, meta_off)[0] != seq:
                self._retry_pause(attempt)
                continue
            return FrameSnapshot(seq, int(width), int(height), float(timestamp), array)
        raise RuntimeError(
            "could not read a consistent frame from shared memory "
            "(writer may be updating continuously or the buffer is corrupt)"
        )

    @staticmethod
    def _retry_pause(attempt: int) -> None:
        if attempt >= 4:
            time.sleep(0.001)

    def close(self) -> None:
        """Detach from shared memory. Safe to call more than once."""
        if self._closed and self._shm is None:
            return
        self._closed = True
        shm = self._shm
        if shm is None:
            return
        self._buf = None
        try:
            shm.close()
            self._shm = None
        except BufferError:
            # A copy=False snapshot still exports the mapping. Keep the
            # handle; a later close() call retries once the view is gone.
            self._shm = shm

    def __enter__(self) -> "SharedFrameReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

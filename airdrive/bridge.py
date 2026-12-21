"""Qt signal bridge from the asyncio engine to the UI (thread-safe).

Emitting a signal from the engine thread queues it to the Qt main thread.
All slots on Overlay/Orb run on the Qt main thread.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class Bridge(QObject):
    # --- overlay ---
    draw_cmd = Signal(object, int, int)      # airdrive.commands.Command, frame_w, frame_h
    pointer = Signal(float, float, int, int)  # x, y, frame_w, frame_h (frame pixel coords)
    agent_action = Signal(str, float, float, int, int)  # label, x, y, frame_w, frame_h (virtual cursor)
    agent_drag = Signal(str, float, float, float, float, int, int)  # label, x1, y1, x2, y2, frame_w, frame_h
    say_text = Signal(str)                    # transient spoken/say bubble
    answer_text = Signal(str)                 # written answer (also sent as draw answer command)
    numbers = Signal(object)                  # {"points": [{x, y, number}], "width", "height"} or None
    drawings_changed = Signal(int)             # live annotation count (capsule Clear button)
    clipboard_image = Signal(bytes)            # PNG bytes copied to the system clipboard

    # --- orb / ask panel ---
    state_changed = Signal(str, str)          # state: idle|listening|thinking|working|done|error, detail
    task_changed = Signal(str)                # current task text ('' when idle)
    steps_changed = Signal(list)              # list[dict(icon=str, label=str, done=bool, dur=float|None)]
    transcript = Signal(str, str)             # kind ('intent'|'final'|'steer'|'say'), text
    confirm_request = Signal(str, str, float)  # command text, reason, timeout seconds
    confirm_closed = Signal()
    elapsed = Signal(float)                  # current task elapsed seconds (0 when none)
    level = Signal(float)                    # microphone level 0..1 (optional orb pulse)
    error = Signal(str)
    log = Signal(str)
    stt_model_changed = Signal(str)           # confirmed active STT model after switch
    capture_hidden_changed = Signal(bool)      # exclude AirDrive UI from controller captures

    # --- tasks / pause / history ---
    paused_changed = Signal(bool)             # task paused/resumed
    history_changed = Signal(list)            # list[dict] persistent task history

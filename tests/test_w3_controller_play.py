"""Synthetic grid-game test proving generic vision helpers + input can play.

The product contains no game logic. This test renders a tiny synthetic grid
world to a fake capture backend and runs a compact planner-style controller
that only uses public ControllerAPI pixels/vision/input methods.
"""
from __future__ import annotations

import time

from PIL import Image, ImageDraw

from airdrive import script_runner
from airdrive.core.types import DisplayGeometry


BOARD = (100, 50, 500, 300)
COLS, ROWS = 5, 5
GREEN = (170, 210, 80)
HEAD = (30, 80, 220)
BODY = (70, 120, 240)
APPLE = (230, 50, 40)


class _GridGame:
    def __init__(self):
        self.cols = COLS
        self.rows = ROWS
        self.body = [(1, 2)]
        self.direction = (1, 0)
        self.score = 0
        self.apple = (4, 2)
        self.last_tick = time.monotonic()
        self.tick_s = 0.06

    def set_direction(self, dx, dy):
        if (dx, dy) == (-self.direction[0], -self.direction[1]):
            return
        self.direction = (dx, dy)

    def _spawn_apple(self):
        occupied = set(self.body)
        for y in range(self.rows):
            for x in range(self.cols):
                if (x, y) not in occupied:
                    self.apple = (x, y)
                    return

    def tick(self):
        now = time.monotonic()
        while now - self.last_tick >= self.tick_s:
            self.last_tick += self.tick_s
            hx, hy = self.body[0]
            dx, dy = self.direction
            nx, ny = hx + dx, hy + dy
            if not (0 <= nx < self.cols and 0 <= ny < self.rows) or (nx, ny) in self.body[:-1]:
                # Crash -> restart snake, keep score for this test.
                self.body = [(1, 2)]
                self.direction = (1, 0)
                continue
            self.body.insert(0, (nx, ny))
            if (nx, ny) == self.apple:
                self.score += 1
                self._spawn_apple()
            else:
                self.body.pop()

    def render(self) -> Image.Image:
        self.tick()
        img = Image.new("RGB", (640, 360), (30, 30, 36))
        draw = ImageDraw.Draw(img)
        x0, y0, x1, y1 = BOARD
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=GREEN)
        cw = (x1 - x0) / self.cols
        ch = (y1 - y0) / self.rows
        for i, (cx, cy) in enumerate(self.body):
            color = HEAD if i == 0 else BODY
            draw.rectangle(
                (
                    int(x0 + cx * cw + 2),
                    int(y0 + cy * ch + 2),
                    int(x0 + (cx + 1) * cw - 3),
                    int(y0 + (cy + 1) * ch - 3),
                ),
                fill=color,
            )
        ax, ay = self.apple
        draw.ellipse(
            (
                int(x0 + ax * cw + 12),
                int(y0 + ay * ch + 10),
                int(x0 + (ax + 1) * cw - 12),
                int(y0 + (ay + 1) * ch - 10),
            ),
            fill=APPLE,
        )
        return img


class _GameCapture:
    name = "fake"

    def __init__(self, game):
        self.game = game

    def grab_fresh(self, display, max_edge=0):
        time.sleep(0.02)  # pace the loop like a ~50 fps capture source
        return self.game.render()

    def close(self):
        pass


class _GameBackend:
    def __init__(self, game):
        self.game = game
        self.keys = []
        self._down = None

    def post(self, event):
        kind = getattr(event, "kind", "")
        if kind == "key_down":
            self._down = getattr(event, "key", None)
        elif kind == "key_up":
            key = getattr(event, "key", None) or self._down
            self.keys.append(key)
            mapping = {
                "right": (1, 0),
                "left": (-1, 0),
                "up": (0, -1),
                "down": (0, 1),
            }
            if key in mapping:
                self.game.set_direction(*mapping[key])
            self._down = None


CONTROLLER = """
import numpy as np
def run(api):
    frame = api.grab()
    board = api.find_color(frame, (170, 210, 80), tol=25)
    if not board:
        return 'no board'
    rect = tuple(board['bbox'])
    x0, y0, x1, y1 = rect
    cols, rows = 5, 5
    keymap = {(1, 0): 'right', (-1, 0): 'left', (0, 1): 'down', (0, -1): 'up'}
    head_rgb, body_rgb, apple_rgb = (30, 80, 220), (70, 120, 240), (230, 50, 40)
    apples = 0
    last_apple = None
    t0 = api.elapsed_s
    while api.elapsed_s - t0 < 6.0 and not api.stop_requested:
        frame = api.grab()
        head = api.find_color(frame, head_rgb, tol=30)
        apple = api.find_color(frame, apple_rgb, tol=30)
        if not head or not apple:
            api.log('missing head/apple', bool(head), bool(apple))
            api.sleep(10)
            continue
        head_grid = api.cell_fractions(frame, rect, cols, rows, head_rgb, tol=40)
        body_grid = api.cell_fractions(frame, rect, cols, rows, body_rgb, tol=40)
        blocked = (head_grid > 0.25) | (body_grid > 0.25)
        hy, hx = np.unravel_index(int(np.argmax(head_grid)), head_grid.shape)
        ax = int((apple['center'][0] - x0) / ((x1 - x0) / cols))
        ay = int((apple['center'][1] - y0) / ((y1 - y0) / rows))
        if last_apple is not None and (ax, ay) != last_apple:
            apples += 1
            api.log('ate apple', apples, 'score', api.state.get('best', apples))
            api.state['best'] = apples
        last_apple = (ax, ay)
        if apples >= 3:
            api.finish(f'ate {apples} apples')
        blocked[int(hy), int(hx)] = False
        blocked[ay, ax] = False
        path = api.bfs((int(hx), int(hy)), (ax, ay), blocked)
        if len(path) >= 2:
            nx, ny = path[1]
            key = keymap[(nx - int(hx), ny - int(hy))]
            api.press_edge(key, hold_ms=5)
        stats = api.stats()
        if stats['frames'] % 200 == 0:
            api.log('stats', stats)
    return f'timeout apples={apples}'
"""


def test_synthetic_grid_game_controller_uses_generic_helpers():
    game = _GridGame()
    backend = _GameBackend(game)
    cfg = {
        "frame_width": 640,
        "frame_height": 360,
        "seconds": 8.0,
        "display": {
            "display_id": 1,
            "x": 0.0,
            "y": 0.0,
            "width_pt": 640.0,
            "height_pt": 360.0,
            "scale": 1.0,
            "is_main": True,
        },
    }
    api = script_runner.ControllerAPI(
        cfg, backend=backend, capture=_GameCapture(game)
    )
    out = script_runner._run_script(CONTROLLER, cfg, api=api)
    assert out["ok"] is True, out
    assert out["status"] == "finished", out
    assert "ate 3 apples" in out["result"]
    assert game.score >= 3
    assert out["stats"]["frames"] >= 10
    assert out["stats"]["backend"] == "fake"
    assert backend.keys, "controller never pressed a key"
    # The same task-local state is available to subsequent controller calls.
    assert out["state_keys"] == ["best"]

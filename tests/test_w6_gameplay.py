"""Focused synthetic tests for AirDrive's local visual game autopilot.

All frames and inputs are synthetic (numpy only, plus a fake ControllerAPI);
no screen, OS input, network or filesystem access is involved.
"""
from __future__ import annotations

import numpy as np
import pytest

from airdrive import gameplay
from airdrive import script_runner


# ---------------------------------------------------------------------------
# Synthetic frame painting helpers
# ---------------------------------------------------------------------------
BG = (30, 30, 36)
BOARD_GREEN = (170, 210, 80)
BOARD_GREEN2 = (162, 207, 73)
SNAKE_HEAD = (30, 80, 220)
SNAKE_BODY = (70, 120, 240)
APPLE_RED = (230, 50, 40)
MENU_BG = (20, 30, 25)
MENU_CARD = (34, 88, 52)
PLAY_BLUE = (42, 102, 217)


def _paint(arr, x0, y0, x1, y1, color):
    h, w = arr.shape[:2]
    ax0 = max(0, min(w, int(round(x0))))
    ay0 = max(0, min(h, int(round(y0))))
    ax1 = max(0, min(w, int(round(x1))))
    ay1 = max(0, min(h, int(round(y1))))
    if ax1 > ax0 and ay1 > ay0:
        arr[ay0:ay1, ax0:ax1] = np.asarray(color, dtype=np.uint8)


def render_snake_board(body, apple, *, cols, rows, rect=(100, 50, 400, 250),
                       checker=False, head_color=SNAKE_HEAD, eyes=False):
    arr = np.empty((360, 640, 3), dtype=np.uint8)
    arr[:] = BG
    x0, y0, x1, y1 = rect
    cw = (x1 - x0) / float(cols)
    ch = (y1 - y0) / float(rows)
    if checker:
        for r in range(rows):
            for c in range(cols):
                col = BOARD_GREEN if (r + c) % 2 == 0 else BOARD_GREEN2
                _paint(arr, x0 + c * cw, y0 + r * ch,
                       x0 + (c + 1) * cw, y0 + (r + 1) * ch, col)
    else:
        _paint(arr, x0, y0, x1, y1, BOARD_GREEN)
    for i, (cx, cy) in enumerate(body):
        color = head_color if i == 0 else SNAKE_BODY
        _paint(arr, x0 + cx * cw + 2, y0 + cy * ch + 2,
               x0 + (cx + 1) * cw - 3, y0 + (cy + 1) * ch - 3, color)
    if eyes and body:
        hx, hy = body[0]
        _paint(arr, x0 + hx * cw + cw * 0.55, y0 + hy * ch + ch * 0.22,
               x0 + hx * cw + cw * 0.66, y0 + hy * ch + ch * 0.40, (250, 250, 250))
        _paint(arr, x0 + hx * cw + cw * 0.59, y0 + hy * ch + ch * 0.28,
               x0 + hx * cw + cw * 0.62, y0 + hy * ch + ch * 0.34, (8, 8, 8))
    ax, ay = apple
    _paint(arr, x0 + ax * cw + cw * 0.2, y0 + ay * ch + ch * 0.2,
           x0 + (ax + 1) * cw - cw * 0.2, y0 + (ay + 1) * ch - ch * 0.2, APPLE_RED)
    return arr


def render_menu(rect=(100, 50, 400, 250)):
    arr = np.empty((360, 640, 3), dtype=np.uint8)
    arr[:] = MENU_BG
    _paint(arr, 180, 45, 460, 185, MENU_CARD)
    _paint(arr, 270, 205, 370, 245, PLAY_BLUE)
    # white play triangle / label pixels inside the button (still one blob)
    _paint(arr, 292, 214, 304, 236, (245, 245, 245))
    _paint(arr, 315, 219, 356, 227, (245, 245, 245))
    return arr


PLAY_BUTTON = (270, 205, 370, 245)


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------
def test_detect_board_and_infer_grid_generic_and_google_layouts():
    # Generic 5x5 uniform green board (existing controller-play test layout).
    arr = render_snake_board([(1, 2), (2, 2), (3, 2)], (4, 2), cols=5, rows=5)
    board = gameplay.detect_board(arr)
    assert board is not None
    assert board["rect"] == (100, 50, 400, 250)
    grid = gameplay.infer_grid(arr, board["rect"])
    assert (grid["cols"], grid["rows"]) == (5, 5)
    theme = gameplay.extract_theme(arr, board["rect"])
    assert theme["apple_color"] == APPLE_RED
    assert SNAKE_BODY in theme["snake_colors"] and SNAKE_HEAD in theme["snake_colors"]
    apple = gameplay.detect_apple(arr, board["rect"], 5, 5, theme)
    assert apple["cell"] == (4, 2)

    # Google-like 17x15 green checkerboard + blue snake + red apple colors.
    arr2 = render_snake_board(
        [(5, 7), (6, 7), (7, 7), (7, 8)], (12, 6),
        cols=17, rows=15, checker=True,
    )
    board2 = gameplay.detect_board(arr2)
    assert board2 is not None and board2["rect"] == (100, 50, 400, 250)
    grid2 = gameplay.infer_grid(arr2, board2["rect"])
    assert (grid2["cols"], grid2["rows"]) == (17, 15)
    theme2 = gameplay.extract_theme(arr2, board2["rect"])
    assert theme2["snake_color"] in (SNAKE_BODY, SNAKE_HEAD)
    apple2 = gameplay.detect_apple(arr2, board2["rect"], 17, 15, theme2)
    assert apple2["cell"] == (12, 6)
    snake2 = gameplay.detect_snake(arr2, board2["rect"], 17, 15, theme2)
    assert snake2["head"] == (5, 7)
    assert snake2["tail"] == (7, 8)
    assert snake2["heading"] == (-1, 0)


def test_head_tracking_around_bends_and_motion_continuity():
    # Bent snake: head at the right end, body turns down and left (Z shape).
    body = [(4, 2), (3, 2), (3, 3), (2, 3), (1, 3)]
    for checker in (False, True):
        arr = render_snake_board(body, (0, 0), cols=6, rows=6, checker=checker)
        theme = gameplay.extract_theme(arr, (100, 50, 400, 250))
        st = gameplay.detect_snake(arr, (100, 50, 400, 250), 6, 6, theme)
        assert st is not None
        assert st["head"] == (4, 2), st
        assert st["tail"] == (1, 3)
        assert st["heading"] == (1, 0)
        assert gameplay.is_centered(*st["head_frac"])

    # Same-colored body/head: eye contrast picks the head on the first frame.
    arr = render_snake_board(
        [(2, 3), (2, 2), (3, 2), (4, 2)], (5, 5),
        cols=6, rows=6, head_color=SNAKE_BODY, eyes=True,
    )
    theme = gameplay.extract_theme(arr, (100, 50, 400, 250))
    first = gameplay.detect_snake(arr, (100, 50, 400, 250), 6, 6, theme)
    assert first["head"] == (2, 3)
    # Next tick the head moved up to (2,2); prev_head continuity keeps it.
    arr_next = render_snake_board(
        [(2, 2), (2, 3), (2, 4), (3, 4)], (5, 5),
        cols=6, rows=6, head_color=SNAKE_BODY, eyes=True,
    )
    moved = gameplay.detect_snake(
        arr_next, (100, 50, 400, 250), 6, 6,
        gameplay.extract_theme(arr_next, (100, 50, 400, 250)),
        prev_head=first["head"], prev_heading=(0, -1),
    )
    assert moved["head"] == (2, 2)
    assert moved["heading"] == (0, -1)


def test_plan_wall_body_and_flood_fill_avoidance():
    # Head at the right wall facing right; reverse is forbidden and the wall
    # cell is out of bounds, so it must turn (up toward apple).
    body = [(4, 2), (3, 2)]
    head = (4, 2)
    move = gameplay.plan_snake_move(
        head, body, (4, 0), (1, 0), width=5, height=5, tail=(3, 2)
    )
    assert move in ((0, -1), (0, 1))
    assert head == (4, 2) and body == [(4, 2), (3, 2)]  # inputs never mutated

    # A body wall blocks the direct route; BFS must go around the gap.
    body_wall = [(4, 2), (3, 2), (3, 1), (3, 0), (3, 3), (3, 4), (3, 5)]
    move2 = gameplay.plan_snake_move(
        (4, 2), body_wall, (1, 2), (1, 0), width=7, height=7, tail=None
    )
    assert move2 == (0, 1), move2  # down toward the open row 6 gap

    # Flood-fill fallback: the right neighbor is a one-cell pocket while the
    # other open neighbor has plenty of room, and apple is unreachable.
    blockers = [
        (4, 2), (4, 4), (5, 3), (4, 1), (4, 5), (5, 2), (5, 4),
    ]
    head3 = (3, 3)
    body3 = [head3] + blockers
    move3 = gameplay.plan_snake_move(
        head3, body3, None, (0, -1), width=7, height=7, tail=None
    )
    assert move3 is not None
    assert move3 != (1, 0), "must not enter the one-cell dead-end pocket"
    nx, ny = head3[0] + move3[0], head3[1] + move3[1]
    assert 0 <= nx < 7 and 0 <= ny < 7
    assert (nx, ny) not in set(body3)
    # Tail-safe BFS avoids the body; never a 180-degree reversal.
    blocked = np.zeros((7, 7), dtype=bool)
    for x, y in blockers + [head3]:
        blocked[y, x] = True
    assert gameplay.flood_reachable((4, 3), blocked, 7, 7) == 1
    assert gameplay.plan_snake_move(
        (4, 2), [(4, 2), (3, 2)], (2, 2), (1, 0), 7, 7, tail=(3, 2)
    ) != (-1, 0)


def test_classify_colors():
    assert gameplay.classify_rgb(APPLE_RED) == "apple"
    assert gameplay.classify_rgb(SNAKE_HEAD) == "snake"
    assert gameplay.classify_rgb(SNAKE_BODY) == "snake"
    assert gameplay.classify_rgb(BOARD_GREEN) == "board"
    assert gameplay.classify_rgb((30, 30, 36)) == "neutral"


def test_busy_browser_frame_board_and_button_detection():
    # 1280x720 screen with a light Chrome bar on top and a dark green page:
    # the border median is not a single page color, so detection must still
    # find the bright checkerboard and the blue Play button.
    arr = np.empty((720, 1280, 3), dtype=np.uint8)
    arr[:] = (28, 62, 42)
    arr[:90] = (222, 222, 228)  # browser chrome
    bx0, by0, bx1, by1 = 357, 167, 912, 658
    cols, rows = 17, 15
    cw = (bx1 - bx0) / cols
    ch = (by1 - by0) / rows
    for r in range(rows):
        for c in range(cols):
            color = BOARD_GREEN if (r + c) % 2 == 0 else BOARD_GREEN2
            _paint(arr, bx0 + c * cw, by0 + r * ch,
                   bx0 + (c + 1) * cw, by0 + (r + 1) * ch, color)
    body = [(5, 7), (6, 7), (7, 7)]
    for i, (cx, cy) in enumerate(body):
        _paint(arr, bx0 + cx * cw + 3, by0 + cy * ch + 3,
               bx0 + (cx + 1) * cw - 4, by0 + (cy + 1) * ch - 4,
               SNAKE_HEAD if i == 0 else SNAKE_BODY)
    _paint(arr, bx0 + 11 * cw + 6, by0 + 4 * ch + 6,
           bx0 + 12 * cw - 7, by0 + 5 * ch - 7, APPLE_RED)
    board = gameplay.detect_board(arr)
    assert board is not None
    assert max(abs(a - b) for a, b in zip(board["rect"], (bx0, by0, bx1, by1))) <= 3
    grid = gameplay.infer_grid(arr, board["rect"])
    assert (grid["cols"], grid["rows"]) == (17, 15)
    assert gameplay.detect_game(arr) == "snake"

    menu = np.array(arr, copy=True)
    menu[90:] = (22, 42, 32)
    _paint(menu, 430, 190, 850, 410, MENU_CARD)  # big sky/dark card
    _paint(menu, 590, 470, 695, 516, PLAY_BLUE)  # blue Play button
    _paint(menu, 615, 484, 627, 503, (245, 245, 245))
    _paint(menu, 635, 489, 676, 497, (245, 245, 245))
    btn = gameplay.detect_play_button(menu)
    assert btn is not None, "Play button not detected on mixed browser frame"
    cx, cy = btn["center"]
    assert 590 <= cx <= 695 and 470 <= cy <= 516


def _render_google_menu_with_illustrations():
    """1280x720 mixed-window Google Snake-like menu (left white window,
    right green game panel with big snake/apple art, sky card, blue Play)."""
    arr = np.empty((720, 1280, 3), dtype=np.uint8)
    arr[:] = (245, 245, 247)  # left/other window (white)
    _paint(arr, 80, 120, 420, 560, (210, 214, 224))
    arr[:, 640:] = (26, 44, 32)  # right game panel
    bx0, by0, bx1, by1 = 680, 140, 1240, 660
    cols, rows = 17, 15
    cw = (bx1 - bx0) / cols
    ch = (by1 - by0) / rows
    for r in range(rows):
        for c in range(cols):
            color = BOARD_GREEN if (r + c) % 2 == 0 else BOARD_GREEN2
            _paint(arr, bx0 + c * cw, by0 + r * ch,
                   bx0 + (c + 1) * cw, by0 + (r + 1) * ch, color)
    # Large decorative snake + apple illustrations on the menu board.
    for i, (c, r) in enumerate([(3, 8), (4, 8), (5, 8), (6, 8), (6, 9)]):
        _paint(arr, bx0 + c * cw + 5, by0 + r * ch + 5,
               bx0 + (c + 1) * cw - 5, by0 + (r + 1) * ch - 5,
               SNAKE_HEAD if i == 0 else SNAKE_BODY)
    _paint(arr, bx0 + 10 * cw + 6, by0 + 4 * ch + 6,
           bx0 + 11 * cw - 6, by0 + 5 * ch - 6, APPLE_RED)
    # Bright sky-blue menu card and the blue Play button below it.
    _paint(arr, 760, 170, 1160, 425, (120, 190, 235))
    _paint(arr, 1090, 481, 1190, 521, PLAY_BLUE)
    _paint(arr, 1105, 489, 1117, 513, (245, 245, 245))
    _paint(arr, 1128, 495, 1172, 505, (245, 245, 245))
    return arr


GOOGLE_MENU_BUTTON = (1090, 481, 1190, 521)


def test_google_menu_illustration_does_not_count_as_active_game():
    frame = _render_google_menu_with_illustrations()
    # Without Play/menu precedence the illustration board looks like a game.
    assert gameplay.detect_board(frame) is not None
    assert gameplay._has_menu_card(frame) is True
    btn = gameplay.detect_play_button(frame)
    assert btn is not None
    bx0, by0, bx1, by1 = GOOGLE_MENU_BUTTON
    cx, cy = btn["center"]
    assert bx0 - 2 <= cx <= bx1 + 2 and by0 - 2 <= cy <= by1 + 2, btn
    assert gameplay._menu_overlay_present(frame) is True
    assert gameplay._snake_active_now(frame) is False


def test_google_menu_start_only_and_autoplay_click_play_then_play_board():
    class _MenuThenGameAPI(FakeAPI):
        def __init__(self, menu_frame, sim):
            super().__init__(sim)
            self.menu_frame = menu_frame
            self.started = False

        def grab(self):
            if not self.started:
                self.t += self.frame_dt
                return self.menu_frame
            return super().grab()

        def click(self, x, y, button="left"):
            self.clicks.append((round(x, 1), round(y, 1)))
            bx0, by0, bx1, by1 = GOOGLE_MENU_BUTTON
            if bx0 <= x <= bx1 and by0 <= y <= by1:
                self.started = True
                self.sim.last_tick = self.t
            self.t += 0.01
            if self.started:
                self.sim.step_to(self.t)

        def sleep(self, ms):
            self.t += float(ms) / 1000.0
            if self.started:
                self.sim.step_to(self.t)

    menu_frame = _render_google_menu_with_illustrations()
    sim = FakeSnake(
        cols=5, rows=5, body=[(1, 2)], direction=(1, 0), apple=(2, 2),
        tick_s=0.08,
    )
    api = _MenuThenGameAPI(menu_frame, sim)
    result = gameplay.autoplay(api, game="snake", start_only=True)
    assert "clicked" in result.lower(), result
    assert api.started is True
    assert len(api.clicks) == 1
    bx0, by0, bx1, by1 = GOOGLE_MENU_BUTTON
    assert bx0 <= api.clicks[0][0] <= bx1 and by0 <= api.clicks[0][1] <= by1

    # Non-start_only autoplay also clicks Play from the menu, then detects the
    # real (640x360) board and plays to the target score.
    sim2 = FakeSnake(
        cols=5, rows=5, body=[(1, 2)], direction=(1, 0), apple=(2, 2),
        tick_s=0.08,
    )
    api2 = _MenuThenGameAPI(menu_frame, sim2)
    result2 = gameplay.autoplay(
        api2, game="snake", target_score=1, seconds=5.0
    )
    assert "target score 1" in result2, result2
    assert sim2.eaten_total >= 1
    assert sim2.crashes == 0
    assert api2.clicks, "autoplay never clicked Play on the menu"
    assert any(bx0 <= x <= bx1 and by0 <= y <= by1 for x, y in api2.clicks)


# ---------------------------------------------------------------------------
# Fake API + deterministic grid snake simulator
# ---------------------------------------------------------------------------
class FakeAPI:
    def __init__(self, sim, *, frame_dt=0.008):
        self.sim = sim
        self.frame_dt = frame_dt
        self.t = 0.0
        self.state = {}
        self.logs = []
        self.keys = []
        self.clicks = []
        self.frame_width = 640
        self.frame_height = 360
        self.seconds = 60.0
        self._last_edge = None
        self._stop = False

    @property
    def elapsed_s(self):
        return self.t

    @property
    def stop_requested(self):
        return self._stop or self.t >= self.seconds

    def grab(self):
        self.t += self.frame_dt
        self.sim.step_to(self.t)
        return self.sim.render()

    def press(self, key, hold_ms=30):
        self.keys.append((key, round(self.t, 4)))
        self.sim.press(key, self.t)
        self.t += max(0.0005, float(hold_ms) / 1000.0)
        self.sim.step_to(self.t)

    def press_edge(self, key, hold_ms=30):
        if key == self._last_edge:
            return False
        self._last_edge = key
        self.press(key, hold_ms=hold_ms)
        return True

    def click(self, x, y, button="left"):
        self.clicks.append((round(x, 1), round(y, 1)))
        self.sim.click(x, y, self.t)
        self.t += 0.01
        self.sim.step_to(self.t)

    def sleep(self, ms):
        self.t += float(ms) / 1000.0
        self.sim.step_to(self.t)

    def log(self, *args):
        self.logs.append(" ".join(str(a) for a in args))


class FakeSnake:
    """Deterministic grid snake rendered to numpy frames."""

    def __init__(self, *, cols=6, rows=6, body=None, direction=(1, 0),
                 apple=None, tick_s=0.05, menu=False, checker=False,
                 crash_after_eaten=None):
        self.cols = cols
        self.rows = rows
        self.start_body = list(body or [(1, 2)])
        self.start_dir = direction
        self.start_apple = apple if apple is not None else (cols - 1, 0)
        self.tick_s = tick_s
        self.menu = menu
        self.game_over = False
        self.checker = checker
        self.crash_after_eaten = crash_after_eaten
        self.restarts = 0
        self.crashes = 0
        self.eaten_total = 0
        self.ticks = 0
        self._eaten_this_run = 0
        self._pending_overlay = False
        self.press_log = []
        self.reset_state()
        self.last_tick = 0.0

    def reset_state(self):
        self.body = list(self.start_body)
        self.direction = self.start_dir
        self.apple = self.start_apple
        self.score = 0

    def _spawn_apple(self):
        occupied = set(self.body)
        for y in range(self.rows):
            for x in range(self.cols):
                if (x, y) not in occupied:
                    self.apple = (x, y)
                    return

    def press(self, key, t):
        mapping = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}
        if key not in mapping:
            return
        dx, dy = mapping[key]
        hx, hy = self.body[0]
        self.press_log.append(
            {
                "t": t,
                "key": key,
                "head": (hx, hy),
                "dir_before": self.direction,
                "dir_after": (dx, dy),
            }
        )
        if self.menu or self.game_over:
            return
        if (dx, dy) == (-self.direction[0], -self.direction[1]):
            return
        self.direction = (dx, dy)

    def click(self, x, y, t):
        bx0, by0, bx1, by1 = PLAY_BUTTON
        if (self.menu or self.game_over) and bx0 <= x <= bx1 and by0 <= y <= by1:
            was_menu = self.menu
            self.menu = False
            self.game_over = False
            self.reset_state()
            self._eaten_this_run = 0
            self._pending_overlay = False
            self.last_tick = t
            if not was_menu:
                self.restarts += 1

    def step_to(self, t):
        while t - self.last_tick >= self.tick_s:
            self.last_tick += self.tick_s
            self.ticks += 1
            if self.menu or self.game_over:
                continue
            if self._pending_overlay:
                self._pending_overlay = False
                self.game_over = True
                continue
            hx, hy = self.body[0]
            dx, dy = self.direction
            nx, ny = hx + dx, hy + dy
            if (
                not (0 <= nx < self.cols and 0 <= ny < self.rows)
                or (nx, ny) in self.body[:-1]
            ):
                self.crashes += 1
                self.game_over = True
                continue
            self.body.insert(0, (nx, ny))
            if (nx, ny) == self.apple:
                self.score += 1
                self.eaten_total += 1
                self._eaten_this_run += 1
                self._spawn_apple()
                if (
                    self.crash_after_eaten is not None
                    and self.eaten_total >= self.crash_after_eaten
                ):
                    self._pending_overlay = True
            else:
                self.body.pop()

    def render(self):
        if self.menu or self.game_over:
            return render_menu()
        return render_snake_board(
            self.body, self.apple, cols=self.cols, rows=self.rows,
            checker=self.checker,
        )


class FakePong:
    """Simple fake Pong: paddle rectangle + moving ball rendered in numpy."""

    def __init__(self):
        self.w = 640
        self.h = 360
        self.paddle_w = 64
        self.paddle_h = 8
        self.paddle_x = 320.0
        self.paddle_y = 330.0
        self.paddle_speed = 420.0
        self.ball_x = 120.0
        self.ball_y = 60.0
        self.ball_vx = 220.0
        self.ball_vy = 150.0
        self.ball_size = 8
        self.keys: set[str] = set()
        self.hits = 0
        self.misses = 0
        self.last_t = 0.0
        self.reset_ball_dir = 1

    def key_down(self, key):
        self.keys.add(key)

    def key_up(self, key):
        self.keys.discard(key)

    def press(self, key, hold_ms=30):
        # Tap fallback: nudge paddle slightly toward the direction.
        if key == "left":
            self.paddle_x = max(self.paddle_w / 2, self.paddle_x - 12)
        elif key == "right":
            self.paddle_x = min(self.w - self.paddle_w / 2, self.paddle_x + 12)

    def step_to(self, t):
        dt = max(0.0, min(0.1, t - self.last_t))
        self.last_t = t
        if dt <= 0:
            return
        if "left" in self.keys:
            self.paddle_x -= self.paddle_speed * dt
        if "right" in self.keys:
            self.paddle_x += self.paddle_speed * dt
        half = self.paddle_w / 2
        self.paddle_x = max(half, min(self.w - half, self.paddle_x))
        self.ball_x += self.ball_vx * dt
        self.ball_y += self.ball_vy * dt
        r = self.ball_size / 2
        if self.ball_x < r:
            self.ball_x = r
            self.ball_vx = abs(self.ball_vx)
        if self.ball_x > self.w - r:
            self.ball_x = self.w - r
            self.ball_vx = -abs(self.ball_vx)
        if self.ball_y < r:
            self.ball_y = r
            self.ball_vy = abs(self.ball_vy)
        # Paddle collision near the paddle's top edge.
        if (
            self.ball_vy > 0
            and self.ball_y + r >= self.paddle_y
            and self.ball_y - r <= self.paddle_y + self.paddle_h
            and abs(self.ball_x - self.paddle_x) <= self.paddle_w / 2 + r
        ):
            self.hits += 1
            self.ball_y = self.paddle_y - r
            self.ball_vy = -abs(self.ball_vy)
        elif self.ball_y > self.h + 20:
            self.misses += 1
            self.ball_x = 320.0
            self.ball_y = 60.0
            self.ball_vy = 150.0
            self.ball_vx = 220.0 * (1 if self.misses % 2 == 0 else -1)

    def render(self):
        arr = np.empty((self.h, self.w, 3), dtype=np.uint8)
        arr[:] = (10, 10, 14)
        left = self.paddle_x - self.paddle_w / 2
        _paint(arr, left, self.paddle_y, left + self.paddle_w,
               self.paddle_y + self.paddle_h, (240, 240, 240))
        r = self.ball_size / 2
        _paint(arr, self.ball_x - r, self.ball_y - r,
               self.ball_x + r, self.ball_y + r, (250, 250, 250))
        return arr


class PongAPI(FakeAPI):
    def __init__(self, sim, *, frame_dt=0.01):
        super().__init__(sim, frame_dt=frame_dt)

    def key_down(self, key):
        self.sim.key_down(key)

    def key_up(self, key):
        self.sim.key_up(key)

    def press(self, key, hold_ms=30):
        self.keys.append((key, round(self.t, 4)))
        self.sim.press(key)

    def release_keys(self):
        self.sim.keys.clear()


# ---------------------------------------------------------------------------
# Autopilot tests
# ---------------------------------------------------------------------------
def test_snake_apple_chase_turn_timing_and_target_score_finish():
    # Apple up-right of a right-moving snake: needs a turn, then more turns.
    sim = FakeSnake(
        cols=6, rows=6, body=[(1, 3), (0, 3)], direction=(1, 0),
        apple=(4, 1), tick_s=0.05,
    )
    api = FakeAPI(sim)
    result = gameplay.autoplay(
        api, game="snake", target_score=3, seconds=20.0
    )
    assert "target score 3" in result, result
    assert sim.crashes == 0
    assert sim.score >= 3
    assert api.keys, "autopilot never sent a direction key"
    # Turning is paced to game ticks / head cells, not spammed every frame.
    presses = sim.press_log
    assert len(presses) <= sim.ticks + 2, (len(presses), sim.ticks)
    for prev_p, p in zip(presses, presses[1:]):
        assert prev_p["head"] != p["head"], "two direction keys sent in one head cell"
    for p in presses:
        # Every emitted direction is a legal non-reversing, non-wall cell step.
        dx, dy = p["dir_after"]
        assert (dx, dy) != (-p["dir_before"][0], -p["dir_before"][1])
        hx, hy = p["head"]
        nx, ny = hx + dx, hy + dy
        assert 0 <= nx < sim.cols and 0 <= ny < sim.rows
    # Finished early instead of burning the whole seconds budget.
    assert api.t < 20.0


def test_emit_key_forces_press_when_edge_guard_coalesces_restart_direction():
    sim = FakeSnake(
        cols=6, rows=6, body=[(1, 2)], direction=(1, 0), apple=(5, 2),
        tick_s=0.05,
    )
    api = FakeAPI(sim)
    api._last_edge = "right"
    gameplay._emit_key(api, "right")
    assert api.keys == []
    assert gameplay._emit_key(api, "right", force=True) is True
    assert api.keys and api.keys[0][0] == "right"


def test_snake_menu_start_game_over_restart_and_score_accumulation():
    sim = FakeSnake(
        cols=6, rows=6, body=[(1, 2)], direction=(1, 0),
        apple=(2, 2), menu=True, tick_s=0.10, crash_after_eaten=1,
    )
    api = FakeAPI(sim)
    result = gameplay.autoplay(api, game="snake", target_score=2, seconds=20.0)
    assert "target score 2" in result, result
    assert sim.menu is False
    assert len(api.clicks) >= 2, api.clicks  # menu Play + game-over restart
    assert sim.restarts >= 1
    assert sim.eaten_total >= 2
    # Both apples accumulated across the restart (score reset by the game).
    assert any("clicked Play" in line for line in api.logs)


def test_snake_auto_detect_and_head_centering_gate():
    frame = render_snake_board(
        [(1, 2), (2, 2), (3, 2)], (4, 2), cols=5, rows=5
    )
    assert gameplay.detect_game(frame) == "snake"
    assert gameplay.is_centered(0.5, 0.5)
    assert not gameplay.is_centered(0.05, 0.5)
    assert not gameplay.is_centered(0.5, 0.95)
    # Apple sits at the right of a left-moving snake: autoplay auto-detects
    # game='' and plays without assuming a fixed initial direction.
    sim = FakeSnake(
        cols=5, rows=5, body=[(3, 2), (2, 2)], direction=(-1, 0),
        apple=(4, 2), tick_s=0.05,
    )
    api = FakeAPI(sim)
    result = gameplay.autoplay(api, game="", target_score=1, seconds=10.0)
    assert "target score 1" in result, result
    assert sim.eaten_total >= 1


def test_start_only_clicks_play_and_detects_already_playing():
    menu_frame = render_menu()
    assert gameplay.detect_play_button(menu_frame) is not None

    sim = FakeSnake(menu=True)
    api = FakeAPI(sim)
    result = gameplay.autoplay(api, game="snake", start_only=True)
    assert "clicked" in result.lower(), result
    assert sim.menu is False
    assert len(api.clicks) == 1
    bx0, by0, bx1, by1 = PLAY_BUTTON
    cx, cy = api.clicks[0]
    assert bx0 <= cx <= bx1 and by0 <= cy <= by1
    assert api.t < 0.5

    # Already playing: no click, returns promptly.
    sim2 = FakeSnake(menu=False)
    api2 = FakeAPI(sim2)
    result2 = gameplay.autoplay(api2, game="snake", start_only=True)
    assert "already" in result2.lower(), result2
    assert api2.clicks == []


def test_pong_profile_tracks_ball_with_left_right_keys():
    sim = FakePong()
    api = PongAPI(sim)
    frame = sim.render()
    assert gameplay.detect_paddle(frame) is not None
    assert gameplay.detect_ball(frame, paddle=gameplay.detect_paddle(frame)) is not None
    result = gameplay.autoplay(api, game="pong", seconds=8.0)
    assert "pong" in result
    assert sim.hits >= 1, f"paddle never intercepted the ball (misses={sim.misses})"
    assert sim.misses == 0
    assert sim.keys == set()  # keys released when the run ends


def test_controller_play_game_public_api_and_seconds_forwarding(monkeypatch):
    assert "play_game" in script_runner._PUBLIC_API_ATTRS
    code = (
        "def run(api):\n"
        "    return api.play_game(game='snake', target_score=3, seconds=2.0, start_only=False)\n"
    )
    assert script_runner.validate_controller_code(code) == code
    code2 = "def run(api):\n    return api.play_game()\n"
    assert script_runner.validate_controller_code(code2) == code2

    captured = {}

    def fake_autoplay(api, **kwargs):
        captured["kwargs"] = kwargs
        return "fake-ok"

    monkeypatch.setattr(gameplay, "autoplay", fake_autoplay)
    cfg = {"frame_width": 640, "frame_height": 360, "seconds": 7.5}
    api = script_runner.ControllerAPI(cfg)
    assert api.play_game(game="snake", target_score=4) == "fake-ok"
    assert captured["kwargs"] == {
        "game": "snake",
        "target_score": 4,
        "seconds": 7.5,
        "start_only": False,
    }
    assert api.play_game(game="snake", seconds=2.0, start_only=True) == "fake-ok"
    assert captured["kwargs"]["seconds"] == 2.0
    assert captured["kwargs"]["start_only"] is True

    # top_colors accepts the n= alias used by planner callers.
    frame = render_snake_board([(1, 2)], (4, 2), cols=5, rows=5)
    assert api.top_colors(frame, n=3) == api.top_colors(frame, count=3)


def test_worker_facade_exposes_play_game_and_runs_fake_snake():
    class _Dummy:
        def play_game(self, **kwargs):
            return "called %s" % kwargs

    facade = script_runner._ControllerFacade(_Dummy())
    assert facade.play_game(game="snake") == "called {'game': 'snake'}"
    with pytest.raises(AttributeError):
        facade._api


def test_controller_api_end_to_end_plays_synthetic_snake(monkeypatch):
    """ControllerAPI + _run_script: `api.play_game` runs the autopilot."""
    from PIL import Image

    from airdrive.core.types import DisplayGeometry

    class _GameCapture:
        name = "fake"

        def __init__(self, sim):
            self.sim = sim

        def grab_fresh(self, display, max_edge=0):
            self.sim.step_to(_clock())
            return Image.fromarray(self.sim.render())

        def close(self):
            pass

    class _Backend:
        def __init__(self, sim):
            self.sim = sim
            self.keys = []

        def post(self, event):
            kind = getattr(event, "kind", "")
            key = getattr(event, "key", None)
            if kind == "key_up" and key:
                self.keys.append(key)
                mapping = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}
                if key in mapping:
                    self.sim.press(key, _clock())
            elif kind == "mouse_down":
                x = getattr(event, "x", None)
                y = getattr(event, "y", None)
                if x is not None and y is not None:
                    self.sim.click(float(x), float(y), _clock())

    import time as _time

    origin = _time.monotonic()

    def _clock():
        return (_time.monotonic() - origin)

    sim = FakeSnake(
        cols=5, rows=5, body=[(1, 2)], direction=(1, 0), apple=(4, 2),
        tick_s=0.15,
    )
    sim.last_tick = 0.0
    # Advance the simulator on a real-time origin so the controller's real
    # press/click sleeps line up with snake ticks.
    api_clock = _clock

    orig_step = sim.step_to

    def step_real(_t=None):
        orig_step(_clock())

    sim.step_to = step_real

    backend = _Backend(sim)
    capture = _GameCapture(sim)
    cfg = {
        "frame_width": 640,
        "frame_height": 360,
        "seconds": 6.0,
        "display": {
            "display_id": 1, "x": 0.0, "y": 0.0,
            "width_pt": 640.0, "height_pt": 360.0,
            "scale": 1.0, "is_main": True,
        },
    }
    api = script_runner.ControllerAPI(cfg, backend=backend, capture=capture)
    code = (
        "def run(api):\n"
        "    return api.play_game(game='snake', target_score=2, seconds=5.0)\n"
    )
    out = script_runner._run_script(code, cfg, api=api)
    assert out["ok"] is True, out
    assert out["status"] == "done", out
    assert "target score 2" in out["result"], out
    assert sim.crashes == 0
    assert sim.eaten_total >= 2
    assert backend.keys, "no key events reached the backend"
    assert api.counts["frames"] >= 2

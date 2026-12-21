---
name: gameplay
description: Generic staged playbook for any board, arcade, canvas or 3D game without per-game solvers.
triggers: play a game, win the game, game score, board game, arcade game, browser game, 3D game
tools: desktop_controller, desktop_observe, desktop_browser, desktop_verify, desktop_open, desktop_skill
---
# Gameplay (generic)

Use this for any game in a browser or app. Nothing here is game-specific:
observe live pixels, calibrate constants, then let a controller plan and act.

## Game task assumptions
- When the task starts with a `GAME TASK` block, AirDrive already opened and
  foregrounded the page. Do **not** reopen the browser, press `alt+F4`, close
  apps, or blindly click `New Game`/`Play`; that can destroy a live run.
- Do **not** call `api.play_game` (removed). Write generic controller code.
- Controllers never change focus. Focus the target first only if the initial
  screenshot shows the wrong window, a picker, or another app on top.
- The initial screenshot is observation only; do not spend turns re-observing.

## Staged protocol
1. **PROBE** (~8s, read-only calibration): locate the play area/board HUD,
   sample colors and grid geometry, OCR labels, measure latency and timing.
   Store every discovered constant in `api.state` and log them as one JSON
   object. No movement, clicks or key presses during PROBE.
2. **TRIAL** (~15s): validate state parsing and one small action or move loop.
   Check the final screenshot, `Result`, `Logs`, `Inputs`, `Telemetry`,
   `state_keys` and `state_snapshot` diagnostics.
3. **FULL** (<=90s, chain runs if needed): run the validated loop to the goal.
   For long targets, exit cleanly with `api.finish(...)` and call the
   controller again reusing `api.state` constants.

Limits: at most 3 PROBE/TRIAL iterations. Every retry must change code or
constants (region, palette, timing, threshold), never repeat the same script.
Verify the goal before reporting success: target score, win text, OCR HUD
state, or the requested end condition in the final screenshot.

## Perception primitives
- `api.frame_info()` -> width/height/seq/age_ms of the shared live frame.
- `api.describe_scene(frame=None, max_colors=12)` -> dominant colors and blobs.
- `api.ocr(frame=None, region=None, scale=1.0)` -> OCR lines in full-frame
  coordinates (`text`, `x`, `y`, `w`, `h`, `cx`, `cy`, `words`).
- `api.find_text(text, frame=None, region=None, near=None)` -> best match or
  `None` (ambiguous matches return `None`).
- `api.sample_cells(frame, rect, cols, rows, inset=0.3)` -> per-cell median
  RGB grid using each cell's inner rectangle (avoids borders and glyphs).
- Existing helpers: `find_color`, `find_all_color` (all blobs, largest first),
  `color_mask`, `components`, `top_colors`, `diff`, `motion_components`,
  `estimate_motion(prev, cur, region=None, max_shift=64)` -> `{dx, dy,
  confidence}` content displacement in pixels, `sample_grid`, `cell_fractions`,
  `detect_grid(..., cols=None, rows=None)`, `bfs`, `match_template`.
- Milestones: `api.checkpoint(tag, payload=None, wake=False)` stores a bounded
  JSON-safe payload in `api._checkpoints` (returned as `checkpoints`) and logs
  one line; `wake=True` calls `api.finish(...)` with tag/payload so the run
  returns cleanly for model check-in.

## Board and grid games
- Localize the largest square/rectangle play area from color/components or
  edges; store the board rect in `api.state`.
- Use `api.detect_grid(frame, rect, cols=None, rows=None)` on the board rect.
  Known `cols`/`rows` hints return `{"cols", "rows", "cell_w", "cell_h",
  "source": "hint", "confidence": 0.0}` when pixel detection fails. Read cells
  with `api.sample_cells` median palette plus `api.ocr`/`api.find_text` glyphs
  to build a discrete state matrix (e.g. empty, wall, piece, goal, score).
- Wait for animations to settle before reading changing board/tile values:
  `api.sleep(200)` then grab/compare frames until stable.
- Simulate/plan in controller code (BFS/DFS/search/heuristics from `api.bfs`
  or plain Python); choose moves before sending input.
- After each move use `frame, changed = api.wait_change(prev, region=board_rect,
  timeout_ms=...)` on the board ROI instead of blind sleeps.
- Debounce no-op moves: if the board state is unchanged, do not repeat the same
  key blindly; change strategy or exit early with the observed state.
- Track score/high-score via OCR HUD and finish at the target score.

## Real-time 2D/arcade and 3D games
- Classify the scene by color blobs, motion, templates, or OCR HUD; keep a
  compact running state in `api.state` across frames.
- Control continuously with `api.key_down(key)`/`api.key_up(key)` and
  `api.release_keys()` before returning. Use `api.press` only for discrete
  state changes with a short debounce.
- Aim with relative mouse movement (`api.move_relative(dx, dy)`) or drag deltas
  (`api.move`, `api.mouse_down`/`api.mouse_up`, `api.drag`), not absolute
  clicks on stale guesses. Calibrate relative mouse sensitivity with
  `api.estimate_motion(prev, cur, region=...)`: measure the content shift after
  a known delta before trusting aim gains. Aim targets at the screen
  center/crosshair; use `api.find_all_color` to track multiple blobs/enemies
  sorted by area.
- Cap reaction latency: loop with `api.next_frame`/`api.wait_change`, act on
  fresh frames only, and measure per-frame processing time in PROBE. Never spam
  inputs on stale frames or flip directions every frame.
- Finish early with `api.finish(...)` on goal/win, missing expected state,
  unstable tracking, or no progress (~6s static / stalled cutoff).

## 3D FPS / Minecraft-style block-sandbox loops
- Read HUD regions with `api.ocr`/`api.find_text` (health, ammo, score, timers)
  and store baseline numbers in `api.state`.
- Track targets centered near the crosshair with color/motion/components on a
  small center ROI; move the mouse by delta (`api.move_relative`) to center the
  target before acting, calibrating sensitivity with `api.estimate_motion`.
- Hold movement keys for traversal and release them before turning or stopping;
  keep a simple state machine (explore, approach, aim, act, retreat).
- Log a periodic state summary (HUD values, target offset, current action) as
  compact JSON or `api.checkpoint(tag, payload=...)` so failures are diagnosable
  from Logs/checkpoints/state_snapshot. Prune stale `api.state` keys by
  overwriting or deleting (`del api.state['key']`) so snapshots stay small.
- Wait for animations/transitions to settle (`api.sleep(200)` + stable frame
  check) before reading changing board, tile or HUD values.

## Diagnostics
Controller results include `counts`, `stats`/`Telemetry`, `input_events`,
`state_keys`, and a bounded JSON-safe `state_snapshot` of `api.state`. Inspect
them and `checkpoints` to refine constants; use `api.log(...)` for a single JSON
constants line, `api.checkpoint(...)` for bounded milestones and
`api.finish(...)` with a concise summary when done or blocked.

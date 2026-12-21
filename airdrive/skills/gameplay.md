---
name: gameplay
description: Generic playbook for a controller-generating agent in any board, arcade, maze, canvas or 3D game without per-game solvers.
triggers: play a game, win the game, game score, board game, arcade game, maze game, browser game, 3D game, fps game, sandbox game
tools: desktop_controller, desktop_observe, desktop_browser, desktop_verify, desktop_open, desktop_skill
---
# Gameplay (generic)

Use this for any game in a browser or app. Nothing here is game-specific:
observe live pixels, calibrate constants, then let a generated controller
plan and act on fresh frames. Prefer one fast controller run over many
model turns.

## Game task assumptions
- When the task starts with a `GAME TASK` block, AirDrive already opened and
  foregrounded the page. Do **not** reopen the browser, press `alt+F4`, close
  apps, or blindly click `New Game`/`Play`; that can destroy a live run.
- Do **not** call `api.play_game` (removed). Write generic controller code.
- Controllers never change focus. Focus the target first only if the initial
  screenshot shows the wrong window, a picker, or another app on top.
- The initial screenshot is observation only; do not spend turns re-observing.

## Fast protocol
1. **First tool call is `desktop_controller` — ONE controller call is the
   whole attempt.** When the page is already open and foregrounded, do not
   spend turns on `desktop_skill`, `desktop_observe`, `desktop_click`, or
   `desktop_play`; go straight to code. Skip `desktop_browser` unless the DOM
   exposes exact state.
2. **One script does everything.** In the same controller call: handle
   loading/popups/modals, **start or restart the game first**, then calibrate
   on the **ACTIVE play frame** (~8s PROBE: frame size, play rect/grid,
   palette, HUD; menus dim or cover boards, so never calibrate on a menu
   overlay), validate one action (~15s TRIAL),
   play (<=90s per FULL cycle, repeating cycles inside the call's budget up to
   240s where enabled), and verify the goal. Never return after a read-only
   PROBE or just to print logs/constants — log them once as JSON inside the
   script and keep playing. Store discoveries in `api.state` across calls.
3. **Return only on a verified goal/win OR a genuine blocker with evidence.**
   On success call `api.finish("verified: <evidence>", success=True)` (target
   score, OCR win text, level-clear, HUD state). Return early only for a real
   blocker (wrong window/unfocusable, unreadable game after retries,
   unrecoverable error) with observed evidence in the message. Otherwise keep
   looping internally with watchdog timing, internal retries, and
   `api.checkpoint(tag, payload)` milestones.
4. **At most 2-3 controller calls total for the whole task.** Every retry must
   change code or constants (region, palette, threshold, timing), never rerun
   the same script. A second call is justified only by a new decision or
   evidence-backed blocker; reuse `api.state` geometry, palette, bindings,
   and timing.
5. **Popups and modals.** Before calibrating and whenever play input has no
   effect, check for overlays: LOCATE a close "X" at the popup's top-right
   corner and/or buttons labeled No/Skip/Close/Play/Cancel/Continue via
   `api.ocr`/`api.find_text` (or exact DOM via `desktop_browser` when
   available), dismiss the chosen control, re-grab, verify the modal OCR text
   disappeared (frame diff/OCR check), then continue playing in the same
   script. Never blind-click fixed coordinates or end the call because a popup
   appeared.
6. **Know your frame reads.** `api.grab()` and `api.grab_roi(...)` return the
   latest frame immediately (no waiting); `api.next_frame(timeout_ms=...)` and
   `api.wait_change(..., timeout_ms=...)` wait for a new/changed frame or
   timeout. Use short timeouts (50-250ms) in loops, only when waiting for an
   expected change. Never use long timeouts like 3000ms on static screens or
   menus — read with `grab()` and act.
7. **OCR misses are common on non-Latin or stylized menus.** If `click_text`
   cannot find the expected Play/Start label, do not fall through to random
   keys. Call `api.find_buttons(frame, region=playfield)` and try the
   lower-half candidates top-to-bottom (or equivalent `top_colors` +
   `components`), clicking each center and checking whether
   `api.find_board_grid` returns an active board (HUD/player visible). Only
   then calibrate. If no visible start after ~8s, finish with a blocker and
   the observed OCR/scene; never loop idly.

## Generic perception calibration
- **Detect frame-size changes.** Compare `api.frame_info()` width/height with
  the cached size on every run and periodically in long loops. On change,
  recalibrate the play rect and all coordinates; store positions as fractions
  of the play rect, never raw pixels from a previous layout.
- **Calibrate the play-area rect** from borders, `describe_scene` /
  `top_colors`, largest color component, edge lines, or canvas bounds; exclude
  HUD/margins. Store `(x, y, w, h)` and cell/tile size.
- **Calibrate palette and entities** from `top_colors` and `components`, then
  verify labels by logging hypotheses (color -> label, blob count, centroid)
  and confirming an entity actually moves/changes after a known input.
  Tighten tolerance and ROI when background or HUD shares a color.
- **Build discrete states from samples and masks** (`api.sample_cells`,
  `api.cell_fractions`, `api.color_mask`, `api.range_mask`), not raw pixels.
  Re-sample when palette drift or confidence drops.
- **Respect animations and settle frames**: `api.sleep(200)` then compare
  frames until stable before reading tiles, or use `api.wait_change` on the
  affected ROI. Ignore transient transition frames and flashes.
- **Use OCR for HUD/menus**: `api.ocr(frame, region=roi, scale=1.5-2.0)` and
  `api.find_text("...", frame, region)` on cropped HUD regions; parse numbers
  defensively and keep the last known good value on OCR misses.

## 2D board/grid games
- Start the game first, then calibrate on an **active** frame: call
  `api.find_board_grid(frame)` (returns the exact board `bbox` plus
  `cols`/`rows`/`cell_w`/`cell_h`/`confidence`). **Visible menu/Play button**:
  click OCR `Play`/`Играть` or `api.find_buttons(frame)[0]` (the first wide
  labeled button, never a uniform preview strip). **Start splash with no
  button**: press ONE movement key (Right/arrow) or Enter/Space once, wait
  ~300ms, THEN grab and call `find_board_grid` once — do not click random UI
  or sit polling while the splash stays up. If it still returns `None`, try
  OCR Play / `api.find_buttons` / one arrow or Enter/Space, wait ~300ms, grab
  again, max **3 attempts total**, then `api.finish` a blocker with observed
  OCR/state. **Never poll 40x or wait 8s**, and **never write your own
  fallback checkerboard/green-mask grid** or guess insets/fixed dimensions
  when it returns `None`; a wrong grid makes every later observation wrong.
  If it returns a grid, reuse that exact rect and `cols`/`rows`; call
  `api.detect_grid` only when `find_board_grid` is unavailable.
- `api.next_frame(timeout_ms=...)` returns the frame only;
  `api.wait_change(...)` returns `(frame, changed)`.
- **Success must be real:** finish `success=True` only when the requested
  target/win/level-clear is visibly reached (HUD score/tile value equals the
  target, win overlay text, level transition). One apple/point is not score
  10; never hardcode a success message or infer victory from one growth step.
- **Static validation:** define/import every referenced name at the top of
  the script (even in dead branches); avoid blocked builtins
  (`locals`/`globals`/`getattr`/`eval`). Keep controllers compact and reuse
  `api.bfs(start, goal, blocked_2d, width=cols, height=rows)` instead of
  duplicating BFS code.
- Read every cell with `api.cell_fractions`/`api.mask_grid` (vectorized) or
  `api.sample_cells` medians plus `api.ocr`/`api.find_text` glyphs into a
  state matrix (empty, wall, piece, goal, score). Never loop over every cell
  in Python on each frame when a fraction grid can compute occupancy in one
  pass; target ≥10 fps and keep OCR out of the tight loop.
- Identify the moving entity's **front/head from motion only**. After Play,
  press one direction key immediately (Right first; if no cell moves after
  ~0.5s try Up/Down/Left once) — never sit 3s while paused or under the hand
  overlay. After a move, the head is the new cell in
  `body_now - body_prev` adjacent to the previous body. Never use eyes,
  highlights, min/max bbox corners, or mean-patch thresholds: eye whites also
  appear on the tail and rounded end cells vanish from mean patches. Re-confirm
  direction after restart/death and classify occupancy from
  `api.cell_fractions`/`api.sample_cells` cell centers, not broad patches.
- For grid movement: keep the ordered body head→tail; block body cells
  except the tail; take a BFS step only if the post-move flood space is at
  least body length + 3 (or the tail remains reachable), otherwise follow the
  tail/maximize space and never reverse into the neck. A sudden occupancy jump
  (>2 cells in one frame or >board/3), missing HUD, `find_board_grid() is
  None`, or `find_buttons` showing Play means a menu/death/overlay, **not
  growth**; menus often reuse entity colors (a blue menu card can look like
  a huge entity), so never count menu pixels as entities/score. Click
  `find_buttons[0]` or OCR Play, wait ~250ms, re-find the grid, reset the
  baseline, and retry; finish success only when the requested target is
  visibly reached (HUD score/target tile/level clear).
- Plan in controller code before sending input: simulate moves, run
  search/lookahead/heuristics (`api.bfs` or plain Python), and track visited
  states/hashes to avoid repeating dead positions. Choose the best move, not
  just the best immediate heuristic.
- Send one move, then wait on the board ROI with `api.wait_change` (or stable
  frame compare) and re-read the state. Debounce no-op moves: if the matrix
  did not change, do not resend the same key; change strategy or finish.
- Detect win/loss/menu overlays via OCR or palette on the full frame. Restart
  cleanly only when an explicit restart/play-again prompt is visible (or the
  task asks); click its OCR-found control, never a blind fixed coordinate.

## Real-time arcade/maze games
Generic algorithm for grid-based real-time movement, chasing, and pellets:
- **Build a static map once.** From the calibrated play rect, create a wall
  mask by color, downsample to a corridor grid (cell = tile size), then cache
  `free_cells`, wall mask, corridor graph/intersections, and distance fields.
  Recompute only on frame-size/map/level change.
- **Detect menu/death and restart inside the loop.** A sudden jump in occupied
  cells (a large menu card/overlay) or disappearance of the moving entity
  means death/menu, not a new game state. Restart via the same OCR/visual
  button helper, verify the active board, re-run `api.find_board_grid(frame)`,
  and resume; never keep steering stale cells.
- **Update only dynamic entities per frame.** Crop the play ROI; detect player,
  dots/pellets, power-ups and enemies with calibrated masks (`api.color_mask`,
  `api.find_all_color`, `api.components`). Match blobs to tracks by nearest
  centroid with a speed gate plus velocity prediction; drop blobs inside walls
  or HUD (misdetections).
- **Use fast BFS primitives.** If available, use `api.mask_grid` and
  `api.bfs_distances`; otherwise implement grid BFS with numpy/deque on cached
  corridor nodes. Never run full-frame BFS or palette scans every frame:
  precompute static wall/dead-end fields and replan only on events (arrival at
  intersection, target consumed, enemy near, map change).
- **Pick nearest safe target** from distance fields (nearest pellet/dot or
  unvisited corridor). Avoid dead ends unless forced; commit to a waypoint or
  direction until the next intersection or until the target disappears.
- **Prevent oscillation.** Add hysteresis: do not reverse direction on
  consecutive frames, keep the current key held through corridors, and pulse
  only at intersections. Prefer the shortest path that does not cross an
  enemy's predicted cell.
- **Handle enemies.** Threat radius scales with calibrated tile speed and
  measured FPS. When the nearest enemy ETA is low, run a distance field from
  enemy cells and flee to the reachable branch with the greatest enemy
  distance, preferring a path toward a power-up; use power-ups when enemies
  are close or a safe route allows, then chase only while vulnerable.
- **Loop, restart, and verify.** Each iteration reads a fresh
  `api.next_frame`, updates tracking, and steers with held keys
  (`api.key_down`/`api.key_up`, `api.press` for discrete menu actions). Detect
  game-over/win via OCR HUD and full-frame state. On death, checkpoint, restart
  via the explicit prompt/menu if the task allows, reset run state (visited,
  tracks) while keeping calibrated map if the geometry is unchanged. Call
  `api.checkpoint` per run/score; finish only when level clear/win is verified.

```python
while api.elapsed_s < deadline:
    frame = api.next_frame(50)
    if frame.shape[:2] != size: recalibrate(frame)
    ents = track_entities(frame, roi, palette)      # dynamic ROI only
    if goal_verified(frame): api.finish("level clear verified", success=True)
    if game_over(frame):
        api.checkpoint("game_over", summary(ents)); restart_run(); continue
    if should_replan(ents):
        field = choose_target_field(ents, cached_fields)
        waypoint = first_step(field, player_cell(ents))
    drive(waypoint)                                  # committed key, no flip-flop
    if tick % 60 == 0: api.checkpoint("run", compact_stats(ents, api.stats()))
```

## 3D FPS / Minecraft-style sandbox games
- **Never guess controls.** Inspect the menu/options/controls/help or
  on-screen key hints with OCR first; otherwise test one action at a time and
  confirm the frame diff or motion. Do not assume a key is "use", "fire", or
  "jump" — verify and log the binding map in `api.state`.
- **Confirm focus and pointer lock.** Click the canvas center once, then verify
  that relative mouse motion changes the view and a movement key changes
  position; handle pause/menu overlays by re-clicking or dismissing as needed.
- **Calibrate mouse sensitivity before aiming.** Move by a known
  `api.move_relative(dx, dy)`, measure the scene shift with
  `api.estimate_motion` on a scene ROI (or track a fixed landmark), compute
  gain, and verify on a second point. Aim with relative deltas only, never
  absolute clicks on stale positions.
- **Movement and turns.** Hold movement keys with `api.key_down` for traversal
  and release with `api.key_up` (or `release_keys`) before turning. Use
  discrete calibrated turns for navigation; keep a state machine: explore ->
  approach -> aim -> act (fire or use) -> retreat. Keep use/interact and
  fire/attack keys distinct and confirmed.
- **HUD checks.** OCR health, ammo, keys, armor, objective and timers from
  cropped HUD regions; detect bars by calibrated color-mask width ratios.
  Track deltas: health drop means damage, ammo drop confirms fire, objective
  text change confirms progress.
- **Navigation.** Wall-following on the calibrated wall color/local occupancy
  or visual landmarks/minimap OCR; re-perceive after each turn. If the scene
  stops changing while moving, strafe or turn to escape the obstacle.
- **Combat centered on the crosshair.** Track targets in a small center ROI
  (`api.find_all_color`, `components`, motion); convert target offset to mouse
  deltas with the calibrated gain; fire only when centered within tolerance,
  strafe while firing, reload when low, and retreat when health is low (e.g.
  bottom quarter or losing health twice quickly) or ammo is dry.
- **Verify exits and survive.** Find switches/exits via OCR/text or distinct
  palette; verify level/objective change after interacting. Checkpoint
  periodically (health, ammo, objective) and after cleared areas. On death,
  restart cleanly through the menu/restart prompt; if a trap kills repeatedly,
  change route/approach and log the diagnosis.

```python
hud = read_hud(frame)                                # ocr + bar masks
assert controls_verified and sensitivity_gain       # probe before full loop
while api.elapsed_s < deadline:
    frame = api.next_frame(50); hud = read_hud(frame)
    if hud.dead: api.checkpoint("death", hud); restart_clean(); continue
    if hud.health < low or hud.ammo == 0: retreat_or_use_heal()
    target = acquire_center_target(frame, roi)       # crosshair-centered
    if target: aim_with_gain(target); fire_if_centered(target)
    else: navigate_step(frame, wall_mask, landmarks)
    if verify_exit(frame, hud): api.finish("exit/level verified", success=True)
```

## Performance rules (target >= 20fps)
- Read fresh frames only via `api.next_frame` / `api.wait_change`; avoid
  blind sleeps and stale-frame input.
- Crop ROIs (`api.grab_roi` or region kwargs) for masks, OCR, and diffs;
  downsample/quantize masks and use vectorized numpy boolean ops — no
  per-pixel Python loops.
- Cache static geometry, wall masks, corridor graphs, palettes and distance
  fields; update only dynamic entity ROIs between events. No full-frame BFS
  or palette scan per frame.
- Throttle HUD OCR (on change or ~1-2Hz), planning (events/intersections), and
  logging (counters, not per-frame arrays).
- Check `api.stats()` for fps/grab latency/tracking stability. If the loop
  drops below ~15-20fps or tracking becomes unstable, checkpoint/finish early
  with the diagnosis instead of burning the budget.

## Diagnostics
- Results expose `counts`, `stats`/`Telemetry`, `input_events`, `state_keys`,
  bounded `state_snapshot`, and `checkpoints`. Log constants as one JSON line
  with `api.log`; record milestones with `api.checkpoint(tag, payload)`; prune
  stale keys with `del api.state["key"]` or overwrite them so snapshots stay
  small. Keep telemetry compact (state, score/health, fps, action).
- Common failure signatures and fixes:
  - No change after input -> wrong focus, key, or coordinates; verify one
    action and re-read the frame before scaling up.
  - Oscillation/twitching -> replanning every frame; commit to a waypoint with
    hysteresis and wait for arrival.
  - Entities misdetected -> palette/threshold or HUD/flash overlap; log blob
    hypotheses, tighten ROI/tolerance, require motion consistency.
  - Works once then breaks after resize/fullscreen -> stale fixed coordinates;
    store fractions of the calibrated rect and recalibrate on frame-info change.
  - Loop after game over -> no game-over detection; OCR/mask the overlay,
    restart only via explicit prompt, and reset run state.
  - Dies repeatedly or can't hit -> unverified controls or sensitivity;
    calibrate `move_relative` with `estimate_motion`, watch health HUD, and
    retreat earlier.
  - Slow loop -> full-frame scans or BFS per frame; cache grids, crop ROIs,
    use fast masks and replan on events.
- If blocked, finish with a concise summary of verified state and what failed;
  never fabricate success.

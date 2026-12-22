"""Generic controller helpers for game task prompts.

The prompt inlines short starting snippets; the reusable implementation lives
here so controllers stay small and fast to emit.  Everything here uses only
the public ControllerAPI surface: live frames, vision helpers and ordinary
keyboard input.  No game names, file paths, window handles or hidden state.
"""

from collections import deque

import numpy as np

# Inlined into the game-task prompt.  The planner adapts the color/target
# constants for the game it is looking at and calls the generic helper.
GRID_CHASE_TEMPLATE = r"""def run(api):
    api.game_grid_chase(player_rgb=(70,120,235), target_rgb=(225,65,35), target=20, timeout_s=170)
"""

_DIRS = ((0, -1, "up"), (0, 1, "down"), (-1, 0, "left"), (1, 0, "right"))
_KEY = {(0, -1): "up", (0, 1): "down", (-1, 0): "left", (1, 0): "right"}


def _head_from_eyes(roi, blue, body, api, cols, rows, cw, ch):
    if not body:
        return None
    xs = [c[0] for c in body]
    ys = [c[1] for c in body]
    bx0 = int(max(0, (min(xs) - 1) * cw))
    bx1 = int(min(roi.shape[1], (max(xs) + 2) * cw))
    by0 = int(max(0, (min(ys) - 1) * ch))
    by1 = int(min(roi.shape[0], (max(ys) + 2) * ch))
    if bx1 - bx0 < 4 or by1 - by0 < 4:
        return None
    sub = roi[by0:by1, bx0:bx1, :3]
    sb = blue[by0:by1, bx0:bx1]
    white = (
        (sub[:, :, 0] > 188)
        & (sub[:, :, 1] > 188)
        & (sub[:, :, 2] > 188)
        & ((sub.max(axis=2) - sub.min(axis=2)) < 48)
    )
    eyes = []
    for c in api.components(white, min_area=4, max_components=30) or ():
        ex0, ey0, ex1, ey1 = c["bbox"]
        w = ex1 - ex0 + 1
        h = ey1 - ey0 + 1
        if w > max(cw * 0.8, 6) or h > max(ch * 0.8, 6):
            continue
        a0 = max(0, ey0 - 4)
        a1 = min(sb.shape[0], ey1 + 5)
        b0 = max(0, ex0 - 4)
        b1 = min(sb.shape[1], ex1 + 5)
        if sb[a0:a1, b0:b1].mean() < 0.12:
            continue
        cx, cy = c["center"]
        eyes.append((cx + bx0, cy + by0))
    if not eyes:
        return None
    best = None
    for i in range(len(eyes)):
        for j in range(i + 1, len(eyes)):
            dx = eyes[j][0] - eyes[i][0]
            dy = eyes[j][1] - eyes[i][1]
            dist = (dx * dx + dy * dy) ** 0.5
            if 0.55 * min(cw, ch) <= dist <= 1.6 * max(cw, ch):
                align = min(abs(dx), abs(dy)) / max(abs(dx), abs(dy), 1e-6)
                if best is None or align < best[0]:
                    best = (
                        align,
                        (eyes[i][0] + eyes[j][0]) / 2,
                        (eyes[i][1] + eyes[j][1]) / 2,
                        dx,
                        dy,
                    )
    if best is not None:
        _, mx, my, edx, edy = best
        horiz = abs(edy) >= abs(edx)
        r = 2.4 * max(cw, ch)
        xlo = int(max(0, mx - r))
        xhi = int(min(blue.shape[1], mx + r + 1))
        ylo = int(max(0, my - r))
        yhi = int(min(blue.shape[0], my + r + 1))
        yy, xx = np.nonzero(blue[ylo:yhi, xlo:xhi])
        if len(xx) == 0:
            return None
        xx = xx + xlo
        yy = yy + ylo
        if horiz:
            corr = np.abs(yy - my) <= 0.65 * ch
            ax = (xx - mx) * corr
            pos = ax.max() if (corr & (ax > 0)).any() else 0.0
            neg = (-ax.min()) if (corr & (ax < 0)).any() else 0.0
            fx, fy = (1, 0) if pos <= neg else (-1, 0)
            reach = min(pos, neg)
            step = cw
        else:
            corr = np.abs(xx - mx) <= 0.65 * cw
            ax = (yy - my) * corr
            pos = ax.max() if (corr & (ax > 0)).any() else 0.0
            neg = (-ax.min()) if (corr & (ax < 0)).any() else 0.0
            fx, fy = (0, 1) if pos <= neg else (0, -1)
            reach = min(pos, neg)
            step = ch
        hx = mx + fx * (reach - 0.45 * step)
        hy = my + fy * (reach - 0.45 * step)
        col = max(0, min(cols - 1, int(np.floor(hx / cw))))
        row = max(0, min(rows - 1, int(np.floor(hy / ch))))
        return (col, row)
    # Single visible eye (boundary clipping): nearest body endpoint.
    best_eye = None
    for ex, ey in eyes:
        for cell in body:
            n = 0
            for dx, dy, _ in _DIRS:
                if (cell[0] + dx, cell[1] + dy) in body:
                    n += 1
            if n > 1:
                continue
            cx = (cell[0] + 0.5) * cw - ex
            cy = (cell[1] + 0.5) * ch - ey
            d2 = cx * cx + cy * cy
            if best_eye is None or d2 < best_eye[0]:
                best_eye = (d2, cell)
    if best_eye is not None and best_eye[0] <= (1.8 * max(cw, ch)) ** 2:
        return best_eye[1]
    return None


def _end_cells(body):
    out = []
    for c in body:
        n = 0
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            if (c[0] + dx, c[1] + dy) in body:
                n += 1
        if n <= 1:
            out.append(c)
    return out


def _tail_of(body, head):
    ends = []
    for c in body:
        n = 0
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            if (c[0] + dx, c[1] + dy) in body:
                n += 1
        if n <= 1 and c != head:
            ends.append(c)
    if not ends:
        return None
    return max(ends, key=lambda c: abs(c[0] - head[0]) + abs(c[1] - head[1]))


def _bfs_dist(goal, blocked, cols, rows):
    dist = {goal: 0}
    q = deque([goal])
    while q:
        c = q.popleft()
        for dx, dy, _ in _DIRS:
            n = (c[0] + dx, c[1] + dy)
            if (
                0 <= n[0] < cols
                and 0 <= n[1] < rows
                and n not in dist
                and n not in blocked
            ):
                dist[n] = dist[c] + 1
                q.append(n)
    return dist


def _flood(start, blocked, cols, rows):
    seen = {start}
    q = deque([start])
    while q:
        c = q.popleft()
        for dx, dy, _ in _DIRS:
            n = (c[0] + dx, c[1] + dy)
            if (
                0 <= n[0] < cols
                and 0 <= n[1] < rows
                and n not in seen
                and n not in blocked
            ):
                seen.add(n)
                q.append(n)
    return len(seen)


def _on_edge(c, cols, rows):
    return c[0] in (0, cols - 1) or c[1] in (0, rows - 1)


def _seq_ok(start, cmds, occ, cols, rows):
    blocked = set(occ)
    pos = start
    for c in cmds:
        v = next((d for d in _DIRS if d[2] == c), None)
        if v is None:
            return False
        n = (pos[0] + v[0], pos[1] + v[1])
        if not (0 <= n[0] < cols and 0 <= n[1] < rows):
            return False
        if n in blocked:
            return False
        blocked.add(pos)
        pos = n
    return True


def _choose_dir(start, cur_dir, occ, apple_pos, cols, rows, alt_start=None, alt_start2=None):
    tail = _tail_of(occ, start)
    blocked = set(occ) - {start}
    if tail is not None and len(occ) > 2:
        blocked.discard(tail)
    rev = (-cur_dir[0], -cur_dir[1]) if cur_dir else None
    dist = _bfs_dist(apple_pos, blocked, cols, rows) if apple_pos is not None else {}
    corner = (
        apple_pos is not None
        and apple_pos[0] in (0, cols - 1)
        and apple_pos[1] in (0, rows - 1)
    )
    start_edge = _on_edge(start, cols, rows)
    wall_near = False
    if apple_pos is not None:
        wall_near = (
            (start[0] == 0 and apple_pos[0] == 0 and abs(apple_pos[1] - start[1]) <= 4)
            or (
                start[0] == cols - 1
                and apple_pos[0] == cols - 1
                and abs(apple_pos[1] - start[1]) <= 4
            )
            or (start[1] == 0 and apple_pos[1] == 0 and abs(apple_pos[0] - start[0]) <= 4)
            or (
                start[1] == rows - 1
                and apple_pos[1] == rows - 1
                and abs(apple_pos[0] - start[0]) <= 4
            )
        )
    cands = []
    for dx, dy, key in _DIRS:
        if rev is not None and (dx, dy) == rev:
            continue
        n = (start[0] + dx, start[1] + dy)
        if not (0 <= n[0] < cols and 0 <= n[1] < rows):
            continue
        if n in blocked:
            continue
        if alt_start is not None and alt_start != start:
            an = (alt_start[0] + dx, alt_start[1] + dy)
            if not (0 <= an[0] < cols and 0 <= an[1] < rows) or an in blocked:
                continue
        if alt_start2 is not None and alt_start2 != start and alt_start2 != alt_start:
            an2 = (alt_start2[0] + dx, alt_start2[1] + dy)
            if not (0 <= an2[0] < cols and 0 <= an2[1] < rows) or an2 in blocked:
                continue
        eat = apple_pos is not None and n == apple_pos
        if start_edge and not wall_near and not eat and _on_edge(n, cols, rows):
            continue
        b_after = set(occ)
        if tail is not None and not eat and len(occ) > 2:
            b_after.discard(tail)
        fl = _flood(n, b_after, cols, rows)
        d = 0 if eat else dist.get(n, 999)
        wall = min(n[0], cols - 1 - n[0], n[1], rows - 1 - n[1])
        pen = 0 if eat else (2 if wall == 0 else (0.5 if wall == 1 else 0))
        safe = fl >= len(occ) + 2
        score = d + pen - fl * 0.01
        cands.append((safe, d, score, fl, -wall, key, (dx, dy), n))
    if not cands:
        return None
    safe_cands = [c for c in cands if c[0]]
    pick = (
        min(safe_cands, key=lambda c: (c[2], c[1]))
        if safe_cands
        else max(cands, key=lambda c: (c[3], c[4], -c[1]))
    )
    wnow = min(start[0], cols - 1 - start[0], start[1], rows - 1 - start[1])
    if wnow == 0 and cur_dir is not None:
        out = (
            (start[0] == 0 and cur_dir[0] < 0)
            or (start[0] == cols - 1 and cur_dir[0] > 0)
            or (start[1] == 0 and cur_dir[1] < 0)
            or (start[1] == rows - 1 and cur_dir[1] > 0)
        )
        if out:
            op = [c for c in cands if c[6] != cur_dir]
            if op:
                pick = max(
                    op, key=lambda c: (c[7] == apple_pos, c[3], c[4], -c[1])
                )
    return pick[5]


def _perp_escape(v2, d1v, apple_pos, cols, rows):
    dx, dy = d1v[0], d1v[1]
    cands = []
    for ex, ey in ((-dy, dx), (dy, -dx)):
        n = (v2[0] + ex, v2[1] + ey)
        if 0 <= n[0] < cols and 0 <= n[1] < rows:
            cands.append((ex, ey, n))
    if not cands:
        return None
    if apple_pos is not None:
        base = abs(v2[0] - apple_pos[0]) + abs(v2[1] - apple_pos[1])
        near = [
            c
            for c in cands
            if abs(c[2][0] - apple_pos[0]) + abs(c[2][1] - apple_pos[1]) < base
        ]
        if near:
            near.sort(
                key=lambda c: abs(c[2][0] - apple_pos[0])
                + abs(c[2][1] - apple_pos[1])
            )
            return _KEY[(near[0][0], near[0][1])]
    cx = (cols - 1) / 2.0
    cy = (rows - 1) / 2.0
    best = min(
        cands, key=lambda c: (c[2][0] - cx) ** 2 + (c[2][1] - cy) ** 2
    )
    return _KEY[(best[0], best[1])]


def run_grid_chase(
    api,
    player_rgb=(70, 120, 235),
    target_rgb=(225, 65, 35),
    target=20,
    timeout_s=170.0,
    debug=False,
):
    """Generic grid-chase controller: follow a moving body, eat targets.

    Uses live pixels only: color masks give body/target cells, the head is
    tracked from the sprite's eye pixels with a body-endpoint fallback, and
    two-step input lookahead uses the game's direction queue.  Intended for
    grid-chase games (moving entity collects targets on a board); other game
    classes use their own helpers.
    """
    P = tuple(int(v) for v in player_rgb)
    A = tuple(int(v) for v in target_rgb)
    TARGET = max(1, int(target))
    timeout_s = max(5.0, float(timeout_s))

    head = None
    actual = None
    apple = None
    eaten = 0
    lost_at = None
    far_cand = None
    far_count = 0
    noeye = 0
    prev_apple = None
    prev_gone = False
    prev_since = 0.0
    ap_miss = 0
    prev_body = set()
    moved_once = False
    last_press = api.elapsed_s - 1.0
    last_move = api.elapsed_s
    last_start = 0.0
    none_since = None
    last_key = None
    last_key_t = 0.0
    pending = None
    pending_since = 0.0
    last_ar = int(api.auto_restarts)
    grid = None
    grid_at = -9.0

    while api.elapsed_s < timeout_s and eaten < TARGET:
        fr = api.grab()
        now = api.elapsed_s
        if grid is None or (now - grid_at) > 0.35:
            grid = api.find_board_grid(fr)
            grid_at = now
        if grid is None:
            if none_since is None:
                none_since = now
            if now - none_since > 1.8 and now - last_start > 2.0:
                api.log("menu_start", "eaten", eaten)
                api.start_game(fr)
                last_start = now
                none_since = now
                eaten = 0
            head = None
            actual = None
            apple = None
            lost_at = None
            far_cand = None
            far_count = 0
            noeye = 0
            prev_apple = None
            prev_gone = False
            ap_miss = 0
            prev_body = set()
            moved_once = False
            last_move = now
            last_key = None
            pending = None
            grid = None
            grid_at = now
            api.sleep(100)
            continue
        none_since = None
        ar = int(api.auto_restarts)
        if ar != last_ar:
            api.log("autorestart", "eaten", eaten)
            eaten = 0
            apple = None
            prev_apple = None
            prev_gone = False
            ap_miss = 0
            prev_body = set()
            moved_once = False
            head = None
            actual = None
            lost_at = None
            far_cand = None
            far_count = 0
            noeye = 0
            last_move = now
            pending = None
            last_ar = ar
        x0, y0, x1, y1 = tuple(int(v) for v in grid["bbox"])
        cols = int(grid["cols"])
        rows = int(grid["rows"])
        cw = (x1 - x0) / cols
        ch = (y1 - y0) / rows
        roi = fr[y0:y1, x0:x1, :3]
        blue = api.color_mask(fr, P, tol=45, region=(x0, y0, x1, y1))
        red = api.color_mask(fr, A, tol=45, region=(x0, y0, x1, y1))
        bf = api.mask_grid(blue, None, cols, rows, threshold=0.0)
        rf = api.mask_grid(red, None, cols, rows, threshold=0.0)
        body = set()
        ap = None
        apv = 0.14
        for y in range(rows):
            for x in range(cols):
                if bf[y][x] >= 0.12:
                    body.add((x, y))
                v = rf[y][x]
                if v >= apv:
                    apv = v
                    ap = (x, y)
        body_now = set(body)
        body |= prev_body
        prev_body = body_now

        ends = _end_cells(body)
        eh = None
        eye_checked = False

        def _check_eyes():
            nonlocal eh, eye_checked
            if eye_checked or not body:
                return None
            eye_checked = True
            eh = _head_from_eyes(roi, blue, body, api, cols, rows, cw, ch)
            if eh is not None and eh not in body:
                eh = None
            return eh

        stale_head = head is not None and (now - last_move) > 0.18
        if head is None or actual is None or stale_head:
            _check_eyes()
        if head is None:
            if eh is not None:
                head = eh
                actual = None
                last_move = now
                lost_at = None
                far_cand = None
                far_count = 0
                noeye = 0
            else:
                if now - last_press > 0.45 and len(body) >= 2:
                    api.press("right", 25)
                    last_press = now
                    last_key = "right"
                    last_key_t = now
                continue
        else:
            chosen = None
            if eh is not None:
                md = abs(eh[0] - head[0]) + abs(eh[1] - head[1])
                if md <= 1 or (
                    md == 2
                    and (stale_head or eh[0] == head[0] or eh[1] == head[1])
                ):
                    chosen = eh
            if chosen is None:
                near = []
                for e in ends:
                    md = abs(e[0] - head[0]) + abs(e[1] - head[1])
                    if md <= 2:
                        near.append((md, e))
                if near:
                    mind = min(m[0] for m in near)
                    cands = [e for md, e in near if md == mind]
                    if len(cands) == 1:
                        chosen = cands[0]
                    else:
                        eh2 = _check_eyes()
                        if eh2 is not None and eh2 in cands:
                            chosen = eh2
                    if chosen is None and actual is not None:
                        for e in cands:
                            if (e[0] - head[0], e[1] - head[1]) == actual:
                                chosen = e
                                break
                        if chosen is None:
                            for e in cands:
                                if (e[0] - head[0], e[1] - head[1]) != (
                                    -actual[0],
                                    -actual[1],
                                ):
                                    chosen = e
                                    break
                    if chosen is None:
                        chosen = cands[0]
                    if chosen is not None:
                        chk = abs(chosen[0] - head[0]) + abs(chosen[1] - head[1])
                        if chk > 1 and not stale_head:
                            chosen = None
            if chosen is not None:
                dx = chosen[0] - head[0]
                dy = chosen[1] - head[1]
                md = abs(dx) + abs(dy)
                lost_at = None
                far_cand = None
                far_count = 0
                if md == 1:
                    actual = (dx, dy)
                    head = chosen
                    last_move = now
                    moved_once = True
                    noeye = 0
                elif md == 2:
                    actual = None
                    head = chosen
                    last_move = now
                    noeye = 0
                else:
                    noeye = 0 if eh is not None else noeye + 1
            elif head in body:
                noeye = 0 if eh is not None else noeye + 1
            else:
                if eh is not None:
                    dx = eh[0] - head[0]
                    dy = eh[1] - head[1]
                    md = abs(dx) + abs(dy)
                    if far_cand == eh:
                        far_count += 1
                    else:
                        far_cand = eh
                        far_count = 1
                    if far_count >= 2:
                        api.log("head_jump", md, "eaten", eaten)
                        head = eh
                        actual = None
                        far_cand = None
                        far_count = 0
                        last_move = now
                        lost_at = None
                        noeye = 0
                        pending = None
                    else:
                        continue
                else:
                    noeye += 1
                    if lost_at is None:
                        lost_at = now
                        api.log("head_gap", "eaten", eaten)
                    continue
        if head is None:
            if now - last_press > 0.45 and len(body) >= 2:
                api.press("right", 25)
                last_press = now
                last_key = "right"
                last_key_t = now
            continue
        if (now - last_move) > 0.45 and eh is None:
            if debug and noeye % 40 == 0:
                api.log("stale", round(now - last_move, 2), "head", head)
            noeye += 1
            continue

        # Frame loop is fast (~35-45 fps): the observed head is the live
        # head.  Keep the one-cell-ahead cell only as a safety alternative
        # for the rare laggy frame.
        ahead = head
        ahead2 = None
        if actual is not None:
            nh = (head[0] + actual[0], head[1] + actual[1])
            if 0 <= nh[0] < cols and 0 <= nh[1] < rows and nh not in body:
                ahead = nh
                nh2 = (nh[0] + actual[0], nh[1] + actual[1])
                if 0 <= nh2[0] < cols and 0 <= nh2[1] < rows and nh2 not in body:
                    ahead2 = nh2
        ph = head

        # Count targets only when the old target actually disappears/changes.
        ap_miss = ap_miss + 1 if ap is None else 0
        if prev_apple is not None:
            if ap is None:
                prev_gone = True
            elif ap != prev_apple or prev_gone:
                eaten += 1
                api.log("apple", eaten)
                prev_apple = None
                prev_gone = False
                apple = ap
                if eaten >= TARGET:
                    api.sleep(350)
                    api.finish("success: score " + str(eaten), success=True)
                    return
            elif now - prev_since > 0.9:
                apple = ap
                prev_apple = None
                prev_gone = False
        else:
            if ap is not None:
                if apple is None:
                    apple = ap
                elif ap != apple:
                    eaten += 1
                    api.log("apple", eaten)
                    apple = ap
                    if eaten >= TARGET:
                        api.sleep(350)
                        api.finish("success: score " + str(eaten), success=True)
                        return
            if apple is not None and head is not None and head == apple:
                prev_apple = apple
                prev_gone = False
                prev_since = now
                apple = None
            elif apple is not None and ap is None and ap_miss >= 2:
                prev_apple = apple
                prev_gone = True
                prev_since = now
                apple = None

        body_frame = set(body)
        body.add(head)
        if ph != head:
            body.add(ph)
        if pending is not None:
            actual_key_now = _KEY.get(actual) if actual else None
            pend_age = now - pending_since
            if pend_age >= 0.12 * len(pending) and actual_key_now == pending[-1]:
                pending = None
            elif pend_age > 0.55:
                pending = None
            else:
                danger = False
                if actual is not None:
                    nx, ny = head[0] + actual[0], head[1] + actual[1]
                    if not (0 <= nx < cols and 0 <= ny < rows):
                        danger = True
                    elif min(nx, cols - 1 - nx, ny, rows - 1 - ny) == 0:
                        danger = True
                if not danger:
                    continue
                pending = None
        actual_key = _KEY.get(actual) if actual else None
        d1 = _choose_dir(
            ph,
            actual,
            body,
            apple,
            cols,
            rows,
            alt_start=ahead if ahead != head else None,
            alt_start2=ahead2,
        )
        if not d1:
            if now - last_move > 0.6 and now - last_press > 0.35:
                api.press(actual_key or "right", 25)
                last_press = now
                last_key = actual_key
                last_key_t = now
            continue
        d1v = next((v for v in _DIRS if v[2] == d1), None)
        if d1v is None:
            continue
        v2 = (ph[0] + d1v[0], ph[1] + d1v[1])
        inb = 0 <= v2[0] < cols and 0 <= v2[1] < rows
        out_into = False
        if inb:
            out_into = (
                (v2[0] == 0 and d1v[0] < 0)
                or (v2[0] == cols - 1 and d1v[0] > 0)
                or (v2[1] == 0 and d1v[1] < 0)
                or (v2[1] == rows - 1 and d1v[1] > 0)
            )
        is_apple = inb and apple is not None and v2 == apple
        edge_apple = apple is not None and _on_edge(apple, cols, rows)
        need_esc = inb and (out_into or is_apple)

        def seq_ok_for(cmds):
            if not _seq_ok(ph, cmds, body_frame, cols, rows):
                return False
            if ahead != head and not _seq_ok(ahead, cmds, body_frame, cols, rows):
                return False
            if ahead2 is not None and not _seq_ok(ahead2, cmds, body_frame, cols, rows):
                return False
            return True

        if d1 == actual_key:
            if need_esc and (out_into or edge_apple):
                esc = _perp_escape(
                    v2, d1v, apple if not is_apple else None, cols, rows
                )
                if esc and esc != d1 and seq_ok_for([d1, esc]):
                    if debug:
                        api.log("edge-q", [d1, esc], "head", head, "ph", ph)
                    api.press(d1, 25)
                    api.sleep(22)
                    api.press(esc, 25)
                    last_key = esc
                    last_key_t = api.elapsed_s
                    last_press = api.elapsed_s
                    pending = [d1, esc]
                    pending_since = api.elapsed_s
            continue
        cmds = [d1]
        if need_esc:
            esc = _perp_escape(
                v2, d1v, apple if not is_apple else None, cols, rows
            )
            if esc and esc != d1:
                cmds.append(esc)
        elif inb and apple is not None and v2 != apple:
            body2 = set(body)
            body2.add(v2)
            d2 = _choose_dir(v2, d1v[:2], body2, apple, cols, rows)
            if d2 and d2 != d1:
                cmds.append(d2)
        if not seq_ok_for(cmds):
            if need_esc:
                continue
            if len(cmds) > 1 and seq_ok_for([cmds[0]]):
                cmds = [cmds[0]]
            elif not seq_ok_for([d1]):
                continue
            else:
                cmds = [d1]
        if cmds[0] != last_key or now - last_key_t > 0.06:
            if debug:
                api.log("turn", cmds, "from", actual, "head", head, "ph", ph, "apple", apple, "len", len(body), "pend", pending)
            for i, c in enumerate(cmds):
                if i:
                    api.sleep(22)
                api.press(c, 25)
            last_key = cmds[-1]
            last_key_t = api.elapsed_s
            last_press = api.elapsed_s
            pending = list(cmds)
            pending_since = api.elapsed_s
        elif now - last_move > 0.6 and now - last_press > 0.35:
            api.press(actual_key or "right", 25)
            last_press = now
            last_key = actual_key
            last_key_t = now
    api.finish("timeout: apples=" + str(eaten), success=False)

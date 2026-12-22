"""Generic grid-chase controller: eye-first tracking with lookahead.

The prompt inlines a short starter snippet; the reusable implementation lives
here so controllers stay small and fast to emit.  Everything uses only the
public ControllerAPI surface: live frames, vision helpers and ordinary
keyboard input.  No game names, file paths, window handles or hidden state.
"""

import heapq
import math
from collections import deque

import numpy as np

GRID_CHASE_TEMPLATE = r"""def run(api):
    api.game_grid_chase(player_rgb=(70,120,235), target_rgb=(225,65,35), target=20, timeout_s=170)
"""

_DIRS = ((0, -1, "up"), (0, 1, "down"), (-1, 0, "left"), (1, 0, "right"))
_KEY = {(0, -1): "up", (0, 1): "down", (-1, 0): "left", (1, 0): "right"}
_OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


# ------------------------------------------------------------------ vision

def _largest_component(cells, cols, rows):
    """Largest 8-connected component of a cell set (deterministic)."""
    remaining = set(cells)
    best = set()
    while remaining:
        seed = min(remaining, key=lambda c: (c[1], c[0]))
        comp = {seed}
        q = deque([seed])
        remaining.discard(seed)
        while q:
            x, y = q.popleft()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    n = (x + dx, y + dy)
                    if n in remaining:
                        remaining.discard(n)
                        comp.add(n)
                        q.append(n)
        if len(comp) > len(best) or (
            len(comp) == len(best) and (not best or min(comp) < min(best))
        ):
            best = comp
    return best


def _near_body(cell, body, maxd=1):
    x, y = cell
    for dy in range(-maxd, maxd + 1):
        for dx in range(-maxd, maxd + 1):
            if abs(dx) + abs(dy) <= maxd and (x + dx, y + dy) in body:
                return True
    return False


def _head_from_eyes_ex(roi, blue, body, api, cols, rows, cw, ch, hint=None, fill=None):
    """Locate the head cell from the eye pair (or one clipped eye).

    Returns ``(cell, axis, count)``; axis is ``"h"`` when travel is
    horizontal (eyes stacked vertically) and ``"v"`` for vertical travel.
    """
    if not body:
        return None, None, 0
    xs = [c[0] for c in body]
    ys = [c[1] for c in body]
    bx0 = int(max(0, (min(xs) - 1) * cw))
    bx1 = int(min(roi.shape[1], (max(xs) + 2) * cw))
    by0 = int(max(0, (min(ys) - 1) * ch))
    by1 = int(min(roi.shape[0], (max(ys) + 2) * ch))
    if bx1 - bx0 < 4 or by1 - by0 < 4:
        return None, None, 0
    sub = roi[by0:by1, bx0:bx1, :3]
    sb = blue[by0:by1, bx0:bx1]
    white = (
        (sub[:, :, 0] > 168)
        & (sub[:, :, 1] > 168)
        & (sub[:, :, 2] > 168)
        & ((sub.max(axis=2) - sub.min(axis=2)) < 72)
    )
    eyes = []
    for c in api.components(white, min_area=2, max_components=30) or ():
        ex0, ey0, ex1, ey1 = c["bbox"]
        w = ex1 - ex0 + 1
        h = ey1 - ey0 + 1
        if w > max(cw * 0.85, 6) or h > max(ch * 0.85, 6):
            continue
        a0 = max(0, ey0 - 3)
        a1 = min(sb.shape[0], ey1 + 4)
        b0 = max(0, ex0 - 3)
        b1 = min(sb.shape[1], ex1 + 4)
        if sb[a0:a1, b0:b1].mean() < 0.08:
            continue
        cx, cy = c["center"]
        eyes.append((cx + bx0, cy + by0, float(c.get("area") or w * h)))
    # High-fill core body: rounded head-cap and side bleeds are low-fill
    # cells (<= ~0.2) while the actual snake cells are ~0.6-0.99.  The true
    # head is always an endpoint of this core graph, so it both validates eye
    # hits and provides a stable fallback across blink frames.
    core = body
    if fill is not None:
        hi = set()
        for cx, cy in body:
            try:
                if float(fill[cy][cx]) >= 0.32:
                    hi.add((cx, cy))
            except Exception:
                pass
        if len(hi) >= 2:
            core = hi
    core_endpoints = []
    if len(core) >= 2 and len(core) <= len(body):
        for cx, cy in core:
            nbr = sum(
                1
                for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if (cx + ox, cy + oy) in core
            )
            if nbr <= 1:
                core_endpoints.append((cx, cy))

    def _near_core_endpoint(cell):
        if not core_endpoints or len(body) < 4:
            return True
        # A validated eye pair midpoint must land on the head endpoint
        # itself; a neighbour inside the coil is a cap-bleed / eye-fragment
        # artifact (e.g. body 9,1..9,8 moving up with eyes reported at 9,2).
        return cell in core_endpoints

    def _endpoint_fallback():
        if len(body) < 3 or hint is None or not core_endpoints:
            return None
        cands = sorted(
            (abs(cx - hint[0]) + abs(cy - hint[1]), (cx, cy))
            for cx, cy in core_endpoints
        )
        if cands and cands[0][0] <= 1:
            # Only accept a body-endpoint fallback right at the kinematic
            # prediction; a farther endpoint is usually the tail of a coil
            # and steering from it turns into the snake's own body.
            return cands[0][1]
        return None

    if not eyes:
        fb = _endpoint_fallback()
        if fb is not None:
            return fb, None, 0
        return None, None, 0

    cell_min = min(cw, ch)

    def _cell_of(px, py):
        return (
            max(0, min(cols - 1, int(px // cw))),
            max(0, min(rows - 1, int(py // ch))),
        )

    best = None
    for i in range(len(eyes)):
        for j in range(i + 1, len(eyes)):
            ax, ay, aa = eyes[i]
            bx, by, ba = eyes[j]
            if max(aa, ba) > 8.0 * max(1.0, min(aa, ba)):
                continue
            dx = bx - ax
            dy = by - ay
            sep = (dx * dx + dy * dy) ** 0.5
            if sep < 0.28 * cell_min or sep > 1.15 * max(cw, ch):
                continue
            align = min(abs(dx), abs(dy)) / max(abs(dx), abs(dy), 1e-6)
            if align > 0.7:
                continue
            mx = (ax + bx) / 2.0
            my = (ay + by) / 2.0
            cell = _cell_of(mx, my)
            if cell not in body and not _near_body(cell, body, 1):
                continue
            # A coherent two-eye pair on blue pixels is the head even when
            # the body mask is folded/blobby and its core endpoint is wrong
            # (coils produce 2-cell-thick masks).  Only gate on temporal
            # continuity so stray particles cannot teleport the head.
            if hint is not None:
                if abs(cell[0] - hint[0]) + abs(cell[1] - hint[1]) > 4:
                    continue
            if fill is not None:
                try:
                    ffill = float(fill[cell[1]][cell[0]])
                except Exception:
                    ffill = 0.0
                if cell not in body and ffill < 0.12:
                    continue
            score = align * 2.0 + abs(sep - 0.58 * cell_min) / max(cell_min, 1.0)
            if cell not in body:
                score += 0.5
            if hint is not None:
                score += 0.12 * (abs(cell[0] - hint[0]) + abs(cell[1] - hint[1]))
            axis = "v" if abs(dx) >= abs(dy) else "h"
            item = (score, abs(dx) + abs(dy), cell, axis, 2)
            if best is None or item[:2] < best[:2]:
                best = item
    if best is not None:
        return best[2], best[3], 2

    singles = []
    for ex, ey, area in eyes:
        cell = _cell_of(ex, ey)
        if cell not in body and not _near_body(cell, body, 1):
            continue
        if not _near_core_endpoint(cell):
            continue
        if hint is not None:
            if abs(cell[0] - hint[0]) + abs(cell[1] - hint[1]) > 1:
                continue
        score = 0.0 if cell in body else 0.4
        if hint is not None:
            score += 0.12 * (abs(cell[0] - hint[0]) + abs(cell[1] - hint[1]))
        singles.append((score, -area, cell))
    if singles:
        singles.sort()
        return singles[0][2], None, 1
    fb = _endpoint_fallback()
    if fb is not None:
        return fb, None, 0
    return None, None, 0


def _head_from_eyes(roi, blue, body, api, cols, rows, cw, ch, hint=None):
    return _head_from_eyes_ex(roi, blue, body, api, cols, rows, cw, ch, hint=hint)[0]


def _apple_cell(red, cols, rows, cw, ch, api, previous=None):
    """Locate the apple by its largest red blob (robust to cell-edge splits)."""
    comps = api.components(red, min_area=8, max_components=8) or ()
    best = None
    for c in comps:
        area = float(c.get("area") or 0)
        x0, y0, x1, y1 = c["bbox"]
        w = x1 - x0 + 1
        h = y1 - y0 + 1
        if w > max(cw * 1.6, 12) or h > max(ch * 1.6, 12):
            continue
        if area < max(8.0, 0.004 * cw * ch):
            continue
        cx, cy = c["center"]
        cell = (
            max(0, min(cols - 1, int(cx // cw))),
            max(0, min(rows - 1, int(cy // ch))),
        )
        score = area * (1.1 if previous is not None and cell == previous else 1.0)
        if best is None or score > best[0]:
            best = (score, cell)
    return best[1] if best is not None else None


# ------------------------------------------------------------- body geometry

def _body_dir(body, head, hint=None, fill=None):
    """Direction of travel from the body graph at ``head`` (neck -> head)."""
    if head is None or head not in body:
        return None
    x, y = head
    neighbours = [
        (x + dx, y + dy)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if (x + dx, y + dy) in body
    ]
    if len(neighbours) == 1:
        nx, ny = neighbours[0]
        return (x - nx, y - ny)
    if hint is not None:
        # Continuity wins over pixel fill: the rounded head-cap bleed cell
        # ahead of the head can out-fill the true neck and reverse direction.
        v = next((d for d in _DIRS if d[2] == hint), None)
        if v is not None and (x - v[0], y - v[1]) in neighbours:
            return (v[0], v[1])
    if fill is not None and neighbours:
        # The rounded head cap can spill enough blue into the cell ahead to
        # join the body mask.  The true neck is the filled body neighbour;
        # pick the neighbour with the highest blue fill.
        best = None
        for nx, ny in neighbours:
            try:
                f = float(fill[ny][nx])
            except Exception:
                f = 0.0
            if best is None or f > best[0]:
                best = (f, (nx, ny))
        if best is not None and best[0] >= 0.20:
            nx, ny = best[1]
            return (x - nx, y - ny)
    return None


def _tail_cell(body, head):
    """Body cell farthest from the head along the body graph (handles folds)."""
    if not body or head is None or head not in body:
        return None
    dist = {head: 0}
    q = deque([head])
    while q:
        c = q.popleft()
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (c[0] + dx, c[1] + dy)
            if n in body and n not in dist:
                dist[n] = dist[c] + 1
                q.append(n)
    if len(dist) <= 1:
        return None
    return max(
        dist, key=lambda c: (dist[c], abs(c[0] - head[0]) + abs(c[1] - head[1]))
    )


def _on_edge(c, cols, rows):
    return c[0] in (0, cols - 1) or c[1] in (0, rows - 1)


def _is_corner(c, cols, rows):
    return c[0] in (0, cols - 1) and c[1] in (0, rows - 1)


def _points_outward(c, d, cols, rows):
    return (
        (c[0] == 0 and d[0] < 0)
        or (c[0] == cols - 1 and d[0] > 0)
        or (c[1] == 0 and d[1] < 0)
        or (c[1] == rows - 1 and d[1] > 0)
    )


def _straight_free(head, cur_dir, body, cols, rows, cap=6):
    """Number of straight cells available before a wall or body cell."""
    c = head
    free = 0
    for _ in range(cap):
        nx = c[0] + cur_dir[0]
        ny = c[1] + cur_dir[1]
        if not (0 <= nx < cols and 0 <= ny < rows):
            break
        if (nx, ny) in body and (nx, ny) != head:
            break
        free += 1
        c = (nx, ny)
    return free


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


def _best_turn(head, cur_key, body, apple, cols, rows):
    """Best safe perpendicular turn from ``head`` (for forced/emergency)."""
    occ = set(body)
    occ.add(head)
    tail = _tail_cell(occ, head)
    best = None
    for dx, dy, key in _DIRS:
        if key in (cur_key, _OPPOSITE.get(cur_key)):
            continue
        n = (head[0] + dx, head[1] + dy)
        if not (0 <= n[0] < cols and 0 <= n[1] < rows):
            continue
        if n in occ and not (n == tail and tail != head):
            continue
        if _points_outward(n, (dx, dy), cols, rows):
            continue
        eat = apple is not None and n == apple
        after = set(occ)
        if tail is not None and len(occ) > 2 and not eat:
            after.discard(tail)
        after.add(n)
        fl = _flood(n, after - {n}, cols, rows)
        room = _straight_free(n, (dx, dy), after, cols, rows, cap=8)
        wall = min(n[0], cols - 1 - n[0], n[1], rows - 1 - n[1])
        if eat:
            d = 0
        elif apple is not None and apple not in after:
            d = _bfs_dist(apple, after, cols, rows).get(n, 999)
        else:
            d = 999
        score = (d, wall == 0, -fl, -room, -wall, key)
        if best is None or score < best[0]:
            best = (score, key)
    return best[1] if best is not None else None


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


# ----------------------------------------------------------------- planning

def _plan_move(head, cur_dir, body, apple, cols, rows, tail=None):
    """Pick one safe direction.  Returns ``(direction_key, edge_eat)``."""
    occ = set(body)
    occ.add(head)
    if tail is None:
        tail = _tail_cell(occ, head)
    rev = (-cur_dir[0], -cur_dir[1]) if cur_dir else None
    blocked = set(occ) - {head}
    cands = []
    for dx, dy, key in _DIRS:
        if rev is not None and (dx, dy) == rev:
            continue
        n = (head[0] + dx, head[1] + dy)
        if not (0 <= n[0] < cols and 0 <= n[1] < rows):
            continue
        eat = apple is not None and n == apple
        if n in blocked and not (n == tail and not eat):
            continue
        outward = _points_outward(n, (dx, dy), cols, rows)
        edge_eat = eat and _on_edge(n, cols, rows)
        if outward and not edge_eat:
            continue
        after = set(occ)
        if not eat and len(occ) > 2 and tail is not None:
            after.discard(tail)
        after.add(n)
        free_after = after - {n}
        fl = _flood(n, free_after, cols, rows)
        if apple is None or (apple in free_after and apple != n):
            d = 999
        elif eat:
            d = 0
        else:
            d = _bfs_dist(apple, free_after, cols, rows).get(n, 999)
        sx, sy = n[0] + dx, n[1] + dy
        straight_ok = (
            0 <= sx < cols and 0 <= sy < rows and (sx, sy) not in free_after
        )
        wall = min(n[0], cols - 1 - n[0], n[1], rows - 1 - n[1])
        if eat:
            pen = 0.0
        elif wall == 0:
            pen = 30.0
        elif wall == 1:
            pen = 12.0
        elif wall == 2:
            pen = 4.0
        elif wall == 3:
            pen = 1.0
        else:
            pen = 0.0
        # Avoid turning into a cell with no straight escape room: e.g. a
        # one-cell pocket before the body/wall, where the next required turn
        # cannot be delivered before a collision under input latency.
        room_ahead = _straight_free(n, (dx, dy), after, cols, rows, cap=4)
        pocket_pen = 0.0 if eat else (80.0 if room_ahead < 2 else 0.0)
        score = d + pen + (0.0 if straight_ok else 1.5) + pocket_pen
        if apple is None and cur_dir is not None and (dx, dy) == cur_dir:
            score -= 2.5
        room = _straight_free(n, (dx, dy), after, cols, rows, cap=8)
        crowd = 0
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                if ox == 0 and oy == 0:
                    continue
                if (n[0] + ox, n[1] + oy) in blocked:
                    crowd += 1
        score += 1.2 * crowd
        safe = fl >= len(after) + 2
        cands.append(
            {
                "key": key,
                "d": d,
                "score": score,
                "fl": fl,
                "wall": wall,
                "room": room,
                "safe": safe,
                "edge_eat": edge_eat,
            }
        )
    if not cands:
        return None, False
    safe_c = [c for c in cands if c["safe"]]
    if safe_c:
        pick = min(
            safe_c,
            key=lambda c: (
                c["d"],
                c["score"],
                -c["room"],
                -c["fl"],
                -c["wall"],
                c["key"],
            ),
        )
    else:
        pick = max(
            cands,
            key=lambda c: (c["fl"], c["room"], c["wall"], -c["d"], c["key"]),
        )
    return pick["key"], bool(pick["edge_eat"])


def _plan_path(
    start, cur_dir_key, body, apple, cols, rows, min_run, allow_apple_goal=False
):
    """Dijkstra path from ``start`` through ``apple`` to one safe exit.

    Turns are only allowed after ``min_run`` straight cells since the last
    turn, matching the input-latency band.  Edge cells and cells hugging the
    body are penalised so small timing errors cannot trap the snake.
    Returns a list of cells including start and the exit cell, or None.
    """
    if apple is None or start is None:
        return None
    dirs = _DIRS
    keys = [d[2] for d in dirs]
    start_i = keys.index(cur_dir_key) if cur_dir_key in keys else 0
    blocked = set(body)
    blocked.discard(start)
    m = max(1, int(min_run))
    start_state = (start[0], start[1], start_i, m, False)
    parent = {start_state: None}
    costs = {start_state: 0.0}
    heap = [(0.0, 0, start_state)]
    seq = 1
    goal = None
    exit_cell = None
    while heap:
        cost, _, state = heapq.heappop(heap)
        if cost > costs.get(state, 1e9) + 1e-9:
            continue
        x, y, di, run, ate = state
        if ate:
            if (x, y) != apple:
                goal = state
                break
            on_h_edge = y in (0, rows - 1)
            on_v_edge = x in (0, cols - 1)
            corner = on_h_edge and on_v_edge
            if on_h_edge and not corner:
                # Non-corner edge apple: approach parallel to the edge so
                # the snake can simply continue along the edge past it; a
                # perpendicular arrival forces a turn on the edge, where one
                # cell of timing jitter is fatal.
                dx2, dy2, key2 = dirs[di]
                ex, ey = x + dx2, y + dy2
                if (
                    dx2 != 0
                    and 0 <= ex < cols
                    and (ex, ey) not in blocked
                    and not _points_outward((ex, ey), (dx2, dy2), cols, rows)
                ):
                    goal = state
                    exit_cell = (ex, ey)
                    break
                # No safe parallel exit: fall through to the generic exit
                # check (perpendicular arrival followed by an edge-parallel
                # turn), instead of orbiting the apple for half a minute.
            if on_v_edge and not corner:
                dx2, dy2, key2 = dirs[di]
                ex, ey = x + dx2, y + dy2
                if (
                    dy2 != 0
                    and 0 <= ey < rows
                    and (ex, ey) not in blocked
                    and not _points_outward((ex, ey), (dx2, dy2), cols, rows)
                ):
                    goal = state
                    exit_cell = (ex, ey)
                    break
            # Interior or corner apple: choose the legal exit with the
            # greatest wall margin (toward the board centre) instead of the
            # first valid direction, so eating near a wall does not continue
            # straight into it.
            best_exit = None
            best_margin = -1
            for dx2, dy2, key2 in dirs:
                if key2 == _OPPOSITE.get(keys[di]):
                    continue
                ex, ey = x + dx2, y + dy2
                if (
                    0 <= ex < cols
                    and 0 <= ey < rows
                    and (ex, ey) not in blocked
                    and not _points_outward((ex, ey), (dx2, dy2), cols, rows)
                ):
                    margin = min(ex, cols - 1 - ex, ey, rows - 1 - ey)
                    if margin > best_margin:
                        best_margin = margin
                        best_exit = (ex, ey)
            if best_exit is not None:
                goal = state
                exit_cell = best_exit
                break
            continue
        cur_key = keys[di]
        order = [di] + [ni for ni in range(len(dirs)) if ni != di]
        for ni in order:
            dx, dy, key = dirs[ni]
            if key == _OPPOSITE.get(cur_key):
                continue
            nx, ny = x + dx, y + dy
            if not (0 <= nx < cols and 0 <= ny < rows):
                continue
            n = (nx, ny)
            if n in blocked:
                continue
            is_turn = ni != di
            if is_turn and run < m:
                continue
            nrun = 1 if is_turn else min(m, run + 1)
            eat = (not ate) and n == apple
            nate = ate or eat
            wall = min(nx, cols - 1 - nx, ny, rows - 1 - ny)
            step_cost = 1.0
            if n != apple:
                if wall == 0:
                    step_cost += 30.0
                elif wall == 1:
                    step_cost += 12.0
                elif wall == 2:
                    step_cost += 4.0
                elif wall == 3:
                    step_cost += 1.0
            crowd = 0
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if ox == 0 and oy == 0:
                        continue
                    if (nx + ox, ny + oy) in blocked:
                        crowd += 1
            step_cost += 1.2 * crowd
            if is_turn:
                step_cost += 0.2
                # Keep a one-cell timing tolerance around each corner: if
                # the key fires a cell early or late, neither alternative
                # should immediately hit a wall or the body.
                in_dx, in_dy, _ = dirs[di]
                ex, ey = x - in_dx, y - in_dy
                exn = (ex + dx, ey + dy)
                lx, ly = x + in_dx, y + in_dy
                ln = (lx + dx, ly + dy)
                if (
                    not (0 <= exn[0] < cols and 0 <= exn[1] < rows)
                    or exn in blocked
                    or _points_outward(exn, (dx, dy), cols, rows)
                ):
                    step_cost += 4.0
                if (
                    not (0 <= lx < cols and 0 <= ly < rows)
                    or (lx, ly) in blocked
                    or not (0 <= ln[0] < cols and 0 <= ln[1] < rows)
                    or ln in blocked
                    or _points_outward(ln, (dx, dy), cols, rows)
                ):
                    step_cost += 4.0
            ns = (nx, ny, ni, nrun, nate)
            nc = cost + step_cost
            if nc + 1e-9 >= costs.get(ns, 1e9):
                continue
            costs[ns] = nc
            parent[ns] = state
            heapq.heappush(heap, (nc, seq, ns))
            seq += 1
    if goal is None:
        return None
    cells = []
    st = goal
    while st is not None:
        cells.append((st[0], st[1]))
        st = parent[st]
    cells.reverse()
    if exit_cell is not None:
        cells.append(exit_cell)
    # A repeated cell is only safe when the loop is long enough for the old
    # occupancy to have vacated; short loops would drive into the snake body.
    seen = {}
    body_len = len(body)
    for i, cell in enumerate(cells):
        prev = seen.get(cell)
        if prev is not None and i - prev <= body_len + 1:
            return None
        seen[cell] = i
    return cells


def _project_straight(head, cur_dir, body, apple, steps, cols, rows):
    """Advance a copy of the snake straight for ``steps`` ticks.

    A key pressed now takes effect when the head reaches the returned cell;
    apples crossed during the projection are consumed for planning.
    """
    sim_head = head
    sim_body = set(body)
    sim_apple = apple
    blocked = False
    for _ in range(max(0, int(steps))):
        nx = sim_head[0] + cur_dir[0]
        ny = sim_head[1] + cur_dir[1]
        if not (0 <= nx < cols and 0 <= ny < rows):
            blocked = True
            break
        nxt = (nx, ny)
        tail = _tail_cell(sim_body, sim_head)
        eat = sim_apple is not None and nxt == sim_apple
        if nxt in sim_body and nxt not in (sim_head, tail):
            blocked = True
            break
        if nxt == tail and eat and tail != sim_head:
            blocked = True
            break
        if not eat and len(sim_body) > 2 and tail is not None:
            sim_body.discard(tail)
        sim_body.add(nxt)
        sim_head = nxt
        if eat:
            sim_apple = None
    return sim_head, sim_body, sim_apple, blocked


# --------------------------------------------------------------- controller

def run_grid_chase(
    api,
    player_rgb=(70, 120, 235),
    target_rgb=(225, 65, 35),
    target=20,
    timeout_s=170.0,
    debug=False,
):
    """Generic grid-chase controller: follow a moving body, eat targets.

    Head tracking is eye-first and validated by the eye-pair axis.  Between
    distinct shared frames the head/body prediction advances by the measured
    tick clock so skipped or delayed frames do not delay turn commands.
    Turn latency is learned from observed key-response delays.
    """
    P = tuple(int(v) for v in player_rgb)
    A = tuple(int(v) for v in target_rgb)
    TARGET = max(1, int(target))
    timeout_s = max(5.0, float(timeout_s))

    head = None
    prev_head = None
    cur_key = "right"
    cur_dir = (1, 0)
    apple = None
    eaten = 0
    apple_missing = 0
    cand_ap = None
    ignore_apple_cell = None
    ignore_apple_until = 0.0
    last_ar = int(api.auto_restarts)
    grid = None
    grid_at = -9.0
    last_seq = None
    cols = rows = 0
    cw = ch = 0.0
    bf = None
    last_body = set()
    head_trail = deque(maxlen=40)
    last_eye_t = -9.0
    last_eye_change_t = -9.0
    last_move_t = -9.0
    tick_s = 0.14
    latency_time_s = 0.26
    capture_age_s = 0.02
    obs_hist = []
    latency_cells = 2.0
    pred_head = None
    pred_body = set()
    obs_body = set()
    last_pred_t = -9.0
    pred_active = False
    pending_key = None
    pending_since = -9.0
    pending_head = None
    pending_dir = None
    pending_steps = 2
    pending_turn_cell = None
    pending_turn_key = None
    pending_age_s = 0.0
    pending_gap_s = 0.0
    pending_press_t = -9.0
    pending_retries = 0
    last_press_head = None
    last_obs_t = -9.0
    bad_head = None
    bad_until = 0.0
    last_retry_t = -9.0
    path = None
    path_apple = None
    path_mrun = None
    path_at = -9.0
    started = False
    last_press_t = -9.0
    last_pressed_key = None
    noeye_logged = False
    wake_sent = False

    def _reset_life():
        nonlocal head, prev_head, cur_key, cur_dir, apple, eaten
        nonlocal apple_missing, cand_ap, ignore_apple_cell, ignore_apple_until
        nonlocal last_eye_t, last_eye_change_t, last_move_t, tick_s, latency_time_s
        nonlocal obs_hist, latency_cells, pred_head, pred_body, obs_body, last_pred_t
        nonlocal pred_active, pending_key, pending_since, pending_head
        nonlocal pending_dir, path, path_apple, path_mrun, started, last_pressed_key
        nonlocal pending_retries, pending_press_t, last_press_head
        nonlocal pending_steps, pending_turn_cell, last_obs_t, bad_head, bad_until
        nonlocal last_press_t, last_retry_t, noeye_logged, last_body, bf
        nonlocal wake_sent, head_trail
        head = None
        prev_head = None
        cur_key = "right"
        cur_dir = (1, 0)
        apple = None
        eaten = 0
        apple_missing = 0
        cand_ap = None
        ignore_apple_cell = None
        ignore_apple_until = 0.0
        last_eye_t = -9.0
        last_eye_change_t = -9.0
        last_move_t = -9.0
        tick_s = 0.14
        latency_time_s = 0.26
        obs_hist = []
        latency_cells = 2.0
        pred_head = None
        pred_body = set()
        obs_body = set()
        last_pred_t = -9.0
        pred_active = False
        pending_key = None
        pending_since = -9.0
        pending_head = None
        pending_dir = None
        pending_steps = 2
        pending_turn_cell = None
        pending_turn_key = None
        pending_age_s = 0.0
        pending_gap_s = 0.0
        pending_press_t = -9.0
        pending_retries = 0
        last_press_head = None
        last_obs_t = -9.0
        bad_head = None
        bad_until = 0.0
        last_press_t = -9.0
        last_retry_t = -9.0
        noeye_logged = False
        wake_sent = False
        last_body = set()
        head_trail = deque(maxlen=40)
        bf = None
        path = None
        path_apple = None
        path_mrun = None
        path_at = -9.0
        started = False
        last_pressed_key = None

    while api.elapsed_s < timeout_s and eaten < TARGET:
        fr = api.grab()
        now = api.elapsed_s
        eye_ok = False
        eye_unstable = False
        try:
            finfo = api.frame_info()
            fseq = finfo.get("seq")
            ca = finfo.get("capture_age_ms")
        except Exception:
            finfo = {}
            fseq = None
            ca = None
        if ca is not None:
            try:
                capture_age_s = min(0.25, max(0.0, float(ca) / 1000.0))
            except Exception:
                pass
        new_frame = fseq is None or fseq != last_seq
        if fseq is not None and new_frame:
            last_seq = fseq

        ar = int(api.auto_restarts)
        if ar != last_ar:
            api.log("autorestart", "eaten", eaten)
            last_ar = ar
            _reset_life()
            grid_at = -9.0
            api.sleep(5)
            continue

        if new_frame:
            if grid is None or (now - grid_at) > 0.7:
                g = api.find_board_grid(fr)
                if g is not None:
                    if grid is None or (int(g["cols"]), int(g["rows"])) == (
                        int(grid["cols"]),
                        int(grid["rows"]),
                    ):
                        grid = g
                elif grid is None:
                    api.sleep(25)
                    continue
                grid_at = now

        if new_frame and grid is not None:
            x0, y0, x1, y1 = tuple(int(v) for v in grid["bbox"])
            cols = int(grid["cols"])
            rows = int(grid["rows"])
            cw = (x1 - x0) / cols
            ch = (y1 - y0) / rows
            if cw <= 2 or ch <= 2:
                api.sleep(10)
                continue
            roi = fr[y0:y1, x0:x1, :3]
            blue = api.color_mask(fr, P, tol=45, region=(x0, y0, x1, y1))
            red = api.color_mask(fr, A, tol=45, region=(x0, y0, x1, y1))
            bf = api.mask_grid(blue, None, cols, rows, threshold=0.0)
            weak = set()
            for y in range(rows):
                for x in range(cols):
                    if bf[y][x] >= 0.10:
                        weak.add((x, y))
            # Bridge one-cell detection gaps along straight body runs (fast
            # motion/interpolation can dim a single cell below the color
            # threshold, which would disconnect the tail from the head).
            for _ in range(2):
                add = set()
                for y in range(rows):
                    for x in range(cols):
                        if (x, y) in weak or bf[y][x] < 0.015:
                            continue
                        if (
                            ((x - 1, y) in weak and (x + 1, y) in weak)
                            or ((x, y - 1) in weak and (x, y + 1) in weak)
                        ):
                            add.add((x, y))
                if not add:
                    break
                weak |= add
            largest_body = _largest_component(weak, cols, rows)
            body = {
                (x, y)
                for (x, y) in weak
                if any(
                    (x + ox, y + oy) in weak
                    for ox in (-1, 0, 1)
                    for oy in (-1, 0, 1)
                    if (ox or oy)
                )
            }
            if len(body) > 36 or len(body) < 3:
                body = largest_body
            if len(body) > 36 or len(body) < 3:
                # Game-over / menu artwork or no coherent snake.
                if len(body) < 3 and now - last_eye_t > 0.6:
                    if head is not None:
                        bad_head = head
                        bad_until = now + 5.0
                    head = None
                    prev_head = None
                    pred_head = None
                    pred_body = set()
                    path = None
                    pending_key = None
                    started = False
                if len(body) > 36:
                    if head is not None:
                        bad_head = head
                        bad_until = now + 5.0
                    head = None
                    prev_head = None
                    pred_head = None
                    pred_body = set()
                    path = None
                    pending_key = None
                    started = False
                api.sleep(15)
                continue

            # --- apple detection / counting -----------------------------
            # Track the target cell; score is counted only when the head path
            # actually reaches the old apple cell (below).  Centroid changes
            # alone are not proof of eating: occlusion/flicker must not inflate
            # the score.
            apple_before = apple
            ap = _apple_cell(red, cols, rows, cw, ch, api, previous=apple)
            if (
                ap is not None
                and ignore_apple_cell is not None
                and now < ignore_apple_until
                and abs(ap[0] - ignore_apple_cell[0])
                + abs(ap[1] - ignore_apple_cell[1])
                <= 2
            ):
                # Red juice particles around a just-eaten apple must not be
                # mistaken for a new target (they would be counted again as
                # the head passes their cells).
                ap = None
            if apple is None:
                if ap is not None:
                    if cand_ap == ap:
                        apple = ap
                        apple_missing = 0
                        cand_ap = None
                    else:
                        cand_ap = ap
                else:
                    cand_ap = None
            elif ap is not None and ap != apple:
                # While the head/tail is adjacent, a partially occluded apple
                # centroid can drift into a neighbouring cell.  Freeze the
                # target cell there; only treat a change as a real respawn
                # when the snake is not covering the old apple cell.
                near_old = False
                for _h in (head, prev_head):
                    if _h is None:
                        continue
                    if abs(_h[0] - apple[0]) + abs(_h[1] - apple[1]) <= 2:
                        near_old = True
                        break
                if not near_old:
                    apple = ap
                    apple_missing = 0
                    path = None
                    path_apple = None
            elif ap is None:
                apple_missing += 1
            else:
                apple_missing = 0

            # --- eyes / head -------------------------------------------
            # Advance the tracking hint by whole ticks elapsed since the last
            # accepted eye frame so a skipped frame still finds the eye pair
            # (and its single-eye fallback) near the real head.
            eye_hint = head
            if head is not None and last_obs_t > 0:
                missed = int(
                    round(
                        max(0.0, now - capture_age_s - last_obs_t)
                        / max(tick_s, 0.07)
                    )
                )
                if 1 <= missed <= 6:
                    cxh, cyh = head
                    for _ in range(missed):
                        nxh = cxh + cur_dir[0]
                        nyh = cyh + cur_dir[1]
                        if not (0 <= nxh < cols and 0 <= nyh < rows):
                            break
                        cxh, cyh = nxh, nyh
                    eye_hint = (cxh, cyh)
            ec, axis, n_eyes = _head_from_eyes_ex(
                roi, blue, body, api, cols, rows, cw, ch,
                hint=eye_hint, fill=bf,
            )
            if ec is not None and head is not None and ec != head:
                _obs_gate_t = now - capture_age_s
                _dm_gate = abs(ec[0] - head[0]) + abs(ec[1] - head[1])
                _allow = int(
                    max(0.0, _obs_gate_t - last_obs_t) / max(tick_s, 0.07)
                ) + 2
                _bdx = ec[0] - head[0]
                _bdy = ec[1] - head[1]
                _along = _bdx * cur_dir[0] + _bdy * cur_dir[1]
                if _dm_gate > max(2, _allow):
                    # Implausible teleport (menu/game-over artwork or stray
                    # white pair): keep the tracked head untouched.
                    ec = None
                elif _along < 0 and n_eyes >= 2:
                    # A snake cannot move against its travel direction; a
                    # coherent white pair on folded body segments can look
                    # like eyes when the real head blinks.  Reject any
                    # backward component rather than steering from a ghost.
                    ec = None
                elif (
                    n_eyes == 1
                    and _along < 0
                    and _dm_gate > 1
                    and (ec in body or _near_body(ec, body, 1))
                ):
                    # A lone eye jumping backward onto the body is an edge
                    # highlight/sprite artifact, not the head.  Validated
                    # two-eye pairs are trusted even when they show a turn
                    # later/earlier than the pending model expected.
                    ec = None
            if ec is not None:
                old_head = head
                head = ec
                if old_head is None:
                    head_trail.clear()
                    head_trail.append(ec)
                elif old_head != ec:
                    # Record every traversed cell (interpolate straight skips)
                    # so self-collision checks do not depend solely on pixel
                    # detection of every body segment.
                    ddx_t = ec[0] - old_head[0]
                    ddy_t = ec[1] - old_head[1]
                    steps_t = max(abs(ddx_t), abs(ddy_t))
                    if 1 <= steps_t <= 16 and (ddx_t == 0 or ddy_t == 0):
                        sx_t = (ddx_t > 0) - (ddx_t < 0)
                        sy_t = (ddy_t > 0) - (ddy_t < 0)
                        for kt in range(1, steps_t + 1):
                            head_trail.append((old_head[0] + sx_t * kt, old_head[1] + sy_t * kt))
                    else:
                        head_trail.append(ec)
                obs_t = now - capture_age_s
                last_obs_t = obs_t
                if old_head is not None and old_head != ec:
                    last_move_t = now
                    ddx = ec[0] - old_head[0]
                    ddy = ec[1] - old_head[1]
                    dm = abs(ddx) + abs(ddy)
                    if ddx != 0 and ddy != 0:
                        eye_unstable = True
                    if (
                        1 <= dm <= 8
                        and (ddx == 0 or ddy == 0)
                        and 0.02 <= (obs_t - last_eye_change_t) <= 0.8
                    ):
                        per = (obs_t - last_eye_change_t) / dm
                        if 0.03 <= per <= 0.30:
                            tick_s = 0.65 * tick_s + 0.35 * per
                    last_eye_change_t = obs_t
                    pred_active = True
                elif old_head is None:
                    last_eye_change_t = obs_t
                prev_head = old_head
                last_eye_t = now
                noeye_logged = False
                eye_ok = True
                if ec not in body and _near_body(ec, body, 1):
                    body.add(ec)
                # Direction from the neck sign + eye-pair axis validation.
                inferred = _body_dir(body, ec, hint=cur_key, fill=bf)
                if inferred is not None:
                    if axis == "h" and inferred[1] != 0:
                        inferred = None
                    elif axis == "v" and inferred[0] != 0:
                        inferred = None
                    elif axis is None and inferred != cur_dir:
                        # A lone eye carries no axis evidence; never let the
                        # fill heuristic overturn confirmed travel direction.
                        inferred = None
                if inferred is None and axis in ("h", "v"):
                    if old_head is not None and old_head != ec:
                        dx = ec[0] - old_head[0]
                        dy = ec[1] - old_head[1]
                        if axis == "h" and dx != 0:
                            inferred = (1 if dx > 0 else -1, 0)
                        elif axis == "v" and dy != 0:
                            inferred = (0, 1 if dy > 0 else -1)
                    if inferred is None and cur_dir is not None:
                        if axis == "h" and cur_dir[0] != 0:
                            inferred = cur_dir
                        elif axis == "v" and cur_dir[1] != 0:
                            inferred = cur_dir
                if inferred is not None:
                    new_key = _KEY[inferred]
                    if pending_key is not None and new_key == pending_key:
                        if pending_head is not None and pending_dir is not None:
                            obs = (ec[0] - pending_head[0]) * pending_dir[0] + (
                                ec[1] - pending_head[1]
                            ) * pending_dir[1]
                            if 0 <= obs <= 6:
                                obs_hist = (obs_hist + [obs])[-5:]
                                latency_cells = sum(obs_hist) / len(obs_hist)
                                if pending_press_t > 0:
                                    _cap_press = pending_press_t - pending_age_s
                                    _sample = (obs_t - _cap_press) - tick_s
                                    _sample = max(
                                        tick_s, min(0.7, _sample)
                                    )
                                    latency_time_s = (
                                        0.7 * latency_time_s + 0.3 * _sample
                                    )
                                if debug:
                                    api.log(
                                        "lat",
                                        round(latency_cells, 2),
                                        "obs",
                                        obs,
                                        "want",
                                        pending_steps,
                                        "tick",
                                        round(tick_s, 3),
                                        "lt",
                                        round(latency_time_s, 3),
                                        "cage",
                                        round(capture_age_s, 3),
                                        "page",
                                        round(pending_age_s, 3),
                                        "pgap",
                                        round(pending_gap_s, 3),
                                    )
                        pending_key = None
                        pending_turn_key = None
                    cur_dir = inferred
                    cur_key = new_key
                    if (
                        pending_key is not None
                        and new_key != pending_key
                        and pending_head is not None
                        and abs(ec[0] - pending_head[0])
                        + abs(ec[1] - pending_head[1])
                        >= pending_steps + 3
                    ):
                        pending_key = None
                    if debug and old_head is not None and old_head != ec:
                        dist = abs(old_head[0] - ec[0]) + abs(old_head[1] - ec[1])
                        if dist > 2:
                            api.log(
                                "headjump",
                                old_head,
                                "->",
                                ec,
                                "eyes",
                                n_eyes,
                                "axis",
                                axis,
                                "len",
                                len(body),
                            )
                        api.log(
                            "h",
                            ec,
                            "k",
                            cur_key,
                            "eyes",
                            n_eyes,
                            "len",
                            len(body),
                        )
                elif old_head is not None and old_head != ec:
                    dx = ec[0] - old_head[0]
                    dy = ec[1] - old_head[1]
                    if abs(dx) + abs(dy) == 1:
                        cur_dir = (dx, dy)
                    elif abs(dx) >= abs(dy) and dx != 0:
                        cur_dir = (1 if dx > 0 else -1, 0)
                    elif dy != 0:
                        cur_dir = (0, 1 if dy > 0 else -1)
                    if cur_dir is not None:
                        cur_key = _KEY[cur_dir]
                        if pending_key is not None and cur_key == pending_key:
                            pending_key = None
                if head not in body:
                    body.add(head)
                if len(body) > 36:
                    body = _largest_component(body, cols, rows)
                # Reset the short-horizon prediction to this observation.
                pred_head = ec
                pred_body = set(body)
                pred_body.add(ec)
                obs_body = set(body)
                obs_body.add(ec)
                last_pred_t = obs_t
                last_body = set(body)
                # Reach-cell check: the observed head moved from old_head to
                # ec this frame.  If that segment crosses the target apple
                # cell (or ends/starts on it), it was eaten.
                if apple_before is not None and now - last_move_t < 0.9:
                    reached = ec == apple_before or (
                        old_head is not None and old_head == apple_before
                    )
                    if not reached and old_head is not None:
                        if (
                            old_head[0] == ec[0] == apple_before[0]
                            and min(old_head[1], ec[1])
                            <= apple_before[1]
                            <= max(old_head[1], ec[1])
                        ):
                            reached = True
                        elif (
                            old_head[1] == ec[1] == apple_before[1]
                            and min(old_head[0], ec[0])
                            <= apple_before[0]
                            <= max(old_head[0], ec[0])
                        ):
                            reached = True
                        elif old_head[0] != ec[0] and old_head[1] != ec[1]:
                            # A skipped frame can jump around a corner.
                            if apple_before in (
                                (ec[0], old_head[1]),
                                (old_head[0], ec[1]),
                            ):
                                reached = True
                    if reached:
                        eaten += 1
                        api.log("apple", eaten)
                        ignore_apple_cell = apple_before
                        ignore_apple_until = now + 1.0
                        if apple == apple_before:
                            apple = None
                        apple_missing = 0
                        path = None
                        path_apple = None
                        if eaten >= TARGET:
                            api.sleep(300)
                            api.finish(
                                "success: score " + str(eaten), success=True
                            )
                            return
            else:
                if now - last_eye_t > 1.0:
                    if not noeye_logged and debug:
                        api.log("noeye", "t", round(now, 2))
                        noeye_logged = True
                    if head is not None:
                        bad_head = head
                        bad_until = now + 5.0
                    head = None
                    prev_head = None
                    pred_head = None
                    pred_body = set()
                    path = None
                    pending_key = None
                    started = False
                    api.sleep(10)
                    continue

        if not started:
            if head is not None and pred_head is not None and cols > 0:
                if (
                    bad_head is not None
                    and head == bad_head
                    and now < bad_until
                ):
                    api.sleep(20)
                    continue
                if now - last_press_t > 0.25:
                    # Never impose a fixed direction on resumption: game-over
                    # previews/mid-life reacquires already have a body, and a
                    # wrong "right" turns into a reverse or an early wall hit.
                    d0 = _body_dir(body, head, hint=None, fill=bf)
                    if d0 is None:
                        d0 = (1, 0)
                    k0 = _KEY[d0]
                    api.press(k0, 25)
                    last_press_t = api.elapsed_s
                    last_pressed_key = k0
                    cur_key = k0
                    cur_dir = d0
                    started = True
                    last_move_t = api.elapsed_s
                    if debug:
                        api.log("start", "head", head, "dir", k0)
                api.sleep(4)
                continue
            api.sleep(5)
            continue

        if cols <= 0 or head is None or not obs_body:
            api.sleep(5)
            continue

        if started and now - last_move_t > 1.2:
            # Frozen frame (game-over panel or lost focus): stop pressing
            # phantom keys and remember not to "start" on this overlay head.
            bad_head = head
            bad_until = now + 5.0
            head = None
            prev_head = None
            pred_head = None
            pred_body = set()
            obs_body = set()
            path = None
            path_apple = None
            pending_key = None
            started = False
            api.sleep(10)
            continue

        if now - last_eye_t > 1.0:
            if head is not None:
                bad_head = head
                bad_until = now + 5.0
            head = None
            prev_head = None
            pred_head = None
            pred_body = set()
            obs_body = set()
            path = None
            pending_key = None
            started = False
            api.sleep(8)
            continue

        if not new_frame:
            # Planning/pressing is gated on fresh pixels below; speculatively
            # advancing a fabricated head here poisons the eye gate and body.
            api.sleep(2)
            continue

        if pending_key is not None:
            # Stay latched until the turn is confirmed or the head has
            # clearly passed the expected turn cell.  Never inject a
            # different direction while the game's single pending-direction
            # slot may still hold this one.  Repeating the SAME direction is
            # harmless and recovers keys dropped during a brief focus loss.
            ptimeout = max(0.90, latency_time_s + 2.0 * tick_s)
            adv = None
            pd = pending_dir or cur_dir
            if (
                head is not None
                and pending_head is not None
                and pd is not None
            ):
                adv = (head[0] - pending_head[0]) * pd[0] + (
                    head[1] - pending_head[1]
                ) * pd[1]
            if (
                adv is not None
                and adv >= pending_steps
                and pending_retries < 2
                and now - last_press_t > max(0.16, 1.4 * tick_s)
            ):
                api.press(pending_key, 25)
                last_press_t = now
                pending_retries += 1
                if debug:
                    api.log("retry", pending_key, pending_retries, "head", head)
                api.sleep(3)
                continue
            if now - pending_since > ptimeout:
                if (
                    adv is not None
                    and adv > pending_steps + 2
                    and pending_retries >= 2
                ):
                    pending_key = None
                else:
                    if now - last_press_t > 0.18:
                        api.press(pending_key, 25)
                        last_press_t = now
                        pending_retries = min(2, pending_retries + 1)
                        if debug:
                            api.log(
                                "keepalive",
                                pending_key,
                                "head",
                                head,
                            )
                    api.sleep(3)
                    continue
            else:
                # Same-key retry only if the snake is about to leave the
                # board or hit its body and the key may have been dropped.
                if head is not None and cur_dir is not None and cols > 0:
                    _wall_body = set(obs_body if obs_body else body_plan)
                    _ax = head[0] + cur_dir[0]
                    _ay = head[1] + cur_dir[1]
                    if (_ax, _ay) in _wall_body:
                        _onward = any(
                            (n0, n1) != head
                            and (n0, n1) in _wall_body
                            for n0, n1 in (
                                (_ax - 1, _ay),
                                (_ax + 1, _ay),
                                (_ax, _ay - 1),
                                (_ax, _ay + 1),
                            )
                        )
                        if not _onward:
                            _wall_body.discard((_ax, _ay))
                    if (
                        _straight_free(
                            head, cur_dir, _wall_body, cols, rows, cap=2
                        )
                        <= 1
                        and now - last_press_t > 0.03
                    ):
                        api.press(pending_key, 25)
                        last_press_t = now
                api.sleep(3)
                continue

        if not new_frame:
            # Planning on an unchanged frame repeats identical work and can
            # only invent timeout-driven turns; wait for fresh pixels.
            api.sleep(2)
            continue

        # Google Snake (and similar keyboard games) can pause on a control-hint
        # overlay after Play is clicked and need any arrow key to actually
        # start the clock.  If the head is on screen and the path wants to go
        # straight, no turn is ever sent, so wake the game once per life by
        # pressing the current travel direction (a no-op turn in-game).
        if not wake_sent and head is not None and cur_dir is not None:
            api.press(cur_key, 25)
            wake_sent = True
            last_press_t = api.elapsed_s
            last_pressed_key = cur_key
            if debug:
                api.log("wake", cur_key)

        # Prune low-fill animation bleed cells hugging the observed head.
        body_plan = set(obs_body)
        if cur_dir is not None and bf is not None:
            hx, hy = head
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    cell = (hx + dx, hy + dy)
                    if not (0 <= cell[0] < cols and 0 <= cell[1] < rows):
                        continue
                    if cell not in body_plan:
                        continue
                    if bf[cell[1]][cell[0]] < 0.32:
                        body_plan.discard(cell)
                        continue
                    if cell == (hx + cur_dir[0], hy + cur_dir[1]):
                        onward = [
                            (cell[0] + ox, cell[1] + oy)
                            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            if (cell[0] + ox, cell[1] + oy) != head
                            and (cell[0] + ox, cell[1] + oy) in body_plan
                        ]
                        if not onward:
                            body_plan.discard(cell)

        # Supplement the pixel body mask with recent head positions: sprite
        # overlap / fast turns can hide a segment for a frame, and turning
        # into that invisible cell is an instant self-collision.
        if head_trail:
            _keep = max(6, min(36, len(body_plan) + 1))
            for _tc in list(head_trail)[-_keep:]:
                if _tc != head:
                    body_plan.add(_tc)

        # Input latency is roughly constant in time (~0.26 s: frame age +
        # dispatch + game tick phase), so the number of cells the head covers
        # before a key takes effect grows as the game speeds up.
        # Learned capture-to-effect latency (median ~2 ticks including game
        # tick phase + dispatch), plus extra cells for a stale captured frame.
        # Track the most recent confirmed turn-cell offset directly: it
        # changes with game speed and capture stalls, and adapting on the
        # previous turn keeps the planned corner where the snake actually
        # turns (instead of one cell early every turn).
        if obs_hist:
            _sh = sorted(obs_hist)
            steps = int(round(_sh[len(_sh) // 2]))
        else:
            steps = 2
        if capture_age_s > 1.5 * tick_s:
            steps += 1
        steps = max(1, min(4, steps))
        sim_head, sim_body, sim_apple, sim_blocked = _project_straight(
            head, cur_dir, body_plan, apple, steps, cols, rows
        )
        straight_room = _straight_free(
            head, cur_dir, body_plan, cols, rows, cap=8
        )
        desired = None
        edge_action = _points_outward(sim_head, cur_dir, cols, rows)
        straight_wall_apple = False
        if (
            apple is not None
            and head is not None
            and cur_dir is not None
            and min(apple[0], cols - 1 - apple[0], apple[1], rows - 1 - apple[1]) == 0
        ):
            _adx, _ady = apple[0] - head[0], apple[1] - head[1]
            _da = abs(_adx) + abs(_ady)
            if (
                0 < _da <= 3
                and (cur_dir[0] == 0 or _ady == 0)
                and (cur_dir[1] == 0 or _adx == 0)
                and (_adx * cur_dir[0] + _ady * cur_dir[1]) > 0
            ):
                straight_wall_apple = True
        if sim_blocked:
            # The key pressed now takes effect at sim_head, so evaluate
            # exits at that action cell (not at the already-passed head).
            path = None
            pick = _best_turn(
                sim_head, cur_key, sim_body, sim_apple, cols, rows
            )
            if pick is not None:
                desired = pick
            else:
                tail = _tail_cell(sim_body, sim_head)
                desired, _ = _plan_move(
                    sim_head,
                    cur_dir,
                    sim_body,
                    sim_apple,
                    cols,
                    rows,
                    tail=tail,
                )
        elif straight_wall_apple and sim_apple is not None:
            # A wall-edge apple is straight ahead: drive along the lane and
            # use the exact edge-cell exit at the apple instead of following
            # a cached detour that can orbit the wall for tens of seconds.
            path = None
            desired = cur_key
        elif sim_apple is None:
            path = None
            if edge_action:
                # The action cell is an edge cell moving outward: any further
                # straight motion leaves the board.  Turn along the edge now.
                pick = _best_turn(sim_head, cur_key, sim_body, None, cols, rows)
                if pick is not None:
                    desired = pick
            if desired is None:
                tail = _tail_cell(sim_body, sim_head)
                desired, _ = _plan_move(
                    sim_head, cur_dir, sim_body, None, cols, rows, tail=tail
                )
        else:
            mrun = max(3, steps + 1)
            if apple != path_apple:
                path = None
            if path is not None and path_mrun != mrun:
                path = None
            if path is not None and sim_head not in path:
                path = None
            if path is None:
                path = _plan_path(
                    sim_head,
                    cur_key,
                    sim_body,
                    sim_apple,
                    cols,
                    rows,
                    mrun,
                )
                if path is not None:
                    path_apple = sim_apple
                    path_mrun = mrun
                    path_at = now
                if debug:
                    api.log(
                        "plan",
                        "len",
                        len(path) if path else None,
                        "head",
                        head,
                        "act",
                        sim_head,
                        "apple",
                        sim_apple,
                        "m",
                        mrun,
                    )
            if path is not None:
                idx = path.index(sim_head)
                if idx + 1 < len(path):
                    nx, ny = path[idx + 1]
                    ndx, ndy = nx - sim_head[0], ny - sim_head[1]
                    nxt = (nx, ny)
                    if (
                        nxt in sim_body
                        or _points_outward(nxt, (ndx, ndy), cols, rows)
                    ):
                        path = None
                    else:
                        desired = _KEY.get((ndx, ndy))
                else:
                    path = None
            if desired is None:
                # No safe Apple path (usually the body is coiled around the
                # target).  Do not keep orbiting the apple into the pocket:
                # steer for open space/wall margin so the body unwinds, then
                # replan on the next fresh frame.
                tail = _tail_cell(sim_body, sim_head)
                desired, _ = _plan_move(
                    sim_head, cur_dir, sim_body, None, cols, rows, tail=tail
                )

        stall_extra = min(
            2, int(max(0.0, now - last_obs_t) / max(tick_s, 0.07))
        )
        if (
            path is None
            and desired == cur_key
            and straight_room <= max(2, steps + 1)
        ):
            # Without a committed path, hugging the wall is unsafe under
            # frame/latency jitter: turn one cell early unless the apple is
            # straight ahead on this ray.  A committed path may legitimately
            # approach a wall-line apple and must not be overridden into an
            # endless orbit two cells before the wall.
            apple_ahead = False
            if apple is not None:
                for _k in range(1, straight_room + 2):
                    _c = (
                        head[0] + cur_dir[0] * _k,
                        head[1] + cur_dir[1] * _k,
                    )
                    if _c == apple:
                        apple_ahead = True
                        break
            if not apple_ahead:
                pick = _best_turn(
                    sim_head, cur_key, sim_body, sim_apple, cols, rows
                )
                if pick is not None:
                    desired = pick
                    path = None

        if desired is None:
            api.sleep(5)
            continue
        desired_v = next((v for v in _DIRS if v[2] == desired), None)
        if desired_v is None:
            api.sleep(5)
            continue
        if desired == cur_key:
            api.sleep(4)
            continue
        if desired == _OPPOSITE.get(cur_key):
            alt = None
            for dx, dy, key in _DIRS:
                if key in (cur_key, _OPPOSITE.get(cur_key)):
                    continue
                n = (sim_head[0] + dx, sim_head[1] + dy)
                if (
                    0 <= n[0] < cols
                    and 0 <= n[1] < rows
                    and n not in sim_body
                    and not _points_outward(n, (dx, dy), cols, rows)
                ):
                    alt = key
                    break
            if alt is None:
                api.sleep(5)
                continue
            desired = alt
            desired_v = next(v for v in _DIRS if v[2] == desired)

        if now - last_press_t < 0.07 and last_pressed_key == desired:
            api.sleep(3)
            continue
        # Do not press from a stale head: the current frame rejected the eye
        # pair (or no new frame arrived), so the action cell would be a guess.
        if not eye_ok or eye_unstable:
            api.sleep(3)
            continue
        if last_move_t > 0 and (now - last_move_t) > max(0.30, 2.0 * tick_s):
            api.sleep(3)
            continue
        # Latch: never send a different direction from the same head cell
        # while a previous press from that cell is in flight.
        if (
            head is not None
            and last_press_head == head
            and desired != last_pressed_key
        ):
            api.sleep(3)
            continue
        if (
            pending_key is not None
            and desired == _OPPOSITE.get(pending_key)
        ):
            api.sleep(3)
            continue
        # Never re-send the same turn while that press is still pending;
        # a duplicate queues a second turn for a later cell.  Once the
        # pending lock timed out or was emergency-unlocked, allow the retry.
        if (
            desired == last_pressed_key
            and pending_key is not None
            and now - last_press_t < 1.0
        ):
            api.sleep(3)
            continue
        if debug:
            api.log(
                "turn",
                desired,
                "from",
                cur_key,
                "head",
                head,
                "act",
                sim_head,
                "apple",
                apple,
                "len",
                len(body_plan),
                "eyes",
                n_eyes,
                "axis",
                axis,
                "steps",
                steps,
                "tick",
                round(tick_s, 3),
                "lt",
                round(latency_time_s, 3),
            )
        pending_press_t = api.elapsed_s
        api.press(desired, 25)
        last_press_t = api.elapsed_s
        last_pressed_key = desired
        last_press_head = head
        pending_key = desired
        pending_since = api.elapsed_s
        pending_retries = 0
        pending_head = head
        pending_dir = cur_dir
        pending_steps = steps
        pending_turn_cell = sim_head
        pending_turn_key = desired
        pending_age_s = capture_age_s
        pending_gap_s = max(0.0, api.elapsed_s - last_obs_t)
        api.sleep(3)

    api.finish("timeout: apples=" + str(eaten), success=False)

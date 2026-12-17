"""Checks for a sketch (the JSON the Maze Sketchpad exports) before anything is written.

`validate(sketch)` returns a `Report` with `errors` (nothing is generated while there is one), `warnings` and `info`
(the planner-free free-space path: length and time with all doors open and with every door locked). The free-path
search is a coarse grid estimate (0.25 cells, 16 directions, within a few percent of the true shortest path); it ignores
the agents entirely, so it only tells you whether the maze itself is solvable and how long the unobstructed trip is.
"""
from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

EXAMPLES_DIR = Path(__file__).resolve().parents[1]  # examples/recursive
SLUG = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
KINDS = ("obstacle", "key")

Box = Tuple[Tuple[float, float], Tuple[float, float]]  # (lo, hi)


@dataclass
class Report:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: Dict[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict:
        return dict(ok=self.ok, errors=self.errors, warnings=self.warnings, info=self.info)


def name_is_taken_by_hand_written(name: str, examples_dir: Path = EXAMPLES_DIR) -> bool:
    """A hand-written example module (or a package folder) of that name exists next to the generated ones."""
    return (examples_dir / f"{name}.py").exists() or (examples_dir / name).is_dir()


def _num(r: Report, v, what: str, lo: Optional[float] = None, hi: Optional[float] = None, integer: bool = False,
         strict_lo: bool = False) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        r.errors.append(f"{what} must be a number")
        return None
    if not math.isfinite(x):
        r.errors.append(f"{what} must be finite")
        return None
    if integer and abs(x - round(x)) > 1e-9:
        r.errors.append(f"{what} must be a whole number")
        return None
    if lo is not None and (x <= lo if strict_lo else x < lo):
        r.errors.append(f"{what} must be {'>' if strict_lo else '>='} {lo:g}")
        return None
    if hi is not None and x > hi:
        r.errors.append(f"{what} must be <= {hi:g}")
        return None
    return x


def _point(r: Report, v, what: str, bounds: Tuple[float, float]) -> Optional[Tuple[float, float]]:
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        r.errors.append(f"{what} must be [x, y]")
        return None
    x, y = _num(r, v[0], f"{what} x"), _num(r, v[1], f"{what} y")
    if x is None or y is None:
        return None
    if not (0 <= x <= bounds[0] and 0 <= y <= bounds[1]):
        r.errors.append(f"{what} ({x:g}, {y:g}) is outside the field")
        return None
    return x, y


def _box(r: Report, d, what: str, bounds: Tuple[float, float]) -> Optional[Box]:
    if not isinstance(d, dict) or "lo" not in d or "hi" not in d:
        r.errors.append(f"{what} needs lo and hi corners")
        return None
    lo, hi = _point(r, d["lo"], f"{what} lo", bounds), _point(r, d["hi"], f"{what} hi", bounds)
    if lo is None or hi is None:
        return None
    if not (lo[0] < hi[0] and lo[1] < hi[1]):
        r.errors.append(f"{what} must have lo < hi in both coordinates, got {lo} .. {hi}")
        return None
    return lo, hi


def _inside(p: Sequence[float], box: Box, tol: float = 0.0) -> bool:
    return box[0][0] - tol <= p[0] <= box[1][0] + tol and box[0][1] - tol <= p[1] <= box[1][1] + tol


MAX_WAYPOINTS = 40


def _path_points(r: Report, v, what: str, bounds: Tuple[float, float]) -> List[Tuple[float, float]]:
    """A list of [x, y] points inside the field (empty when absent); problems go into `r`."""
    if v is None:
        return []
    if not isinstance(v, (list, tuple)):
        r.errors.append(f"{what} must be a list of [x, y] points")
        return []
    if len(v) > MAX_WAYPOINTS:
        r.errors.append(f"{what} has {len(v)} points, at most {MAX_WAYPOINTS} are allowed")
        return []
    pts = [_point(r, p, f"{what}, point {i + 1}", bounds) for i, p in enumerate(v)]
    return [p for p in pts if p is not None]


def _hits_wall(p: Sequence[float], q: Sequence[float], walls: Sequence[Box], step: float = 0.1) -> bool:
    n = max(1, int(math.ceil(math.hypot(q[0] - p[0], q[1] - p[1]) / step)))
    for i in range(n + 1):
        x, y = p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n
        if any(_inside((x, y), wb) for wb in walls):
            return True
    return False


def _nominal_branch_point(start: Tuple[float, float], heading: float, approach: Sequence[Tuple[float, float]],
                          speed: float, t_branch: float) -> Tuple[float, float]:
    """Where a noise-free agent is at the branching time (along the approach path, or straight on)."""
    left = speed * t_branch
    if not approach:
        return start[0] + left * math.cos(heading), start[1] + left * math.sin(heading)
    cur = start
    for nxt in approach:
        seg = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
        if seg >= left > 0:
            f = left / seg
            return cur[0] + f * (nxt[0] - cur[0]), cur[1] + f * (nxt[1] - cur[1])
        left -= seg
        cur = nxt
    return cur


def free_path_length(bounds: Tuple[float, float], walls: Sequence[Box], blocked_doors: Sequence[Box],
                     start: Sequence[float], goal: Sequence[float], res: float = 0.25) -> Optional[float]:
    """Shortest path length on a grid (16 directions), `None` when the goal cannot be reached."""
    nx, ny = int(round(bounds[0] / res)) + 1, int(round(bounds[1] / res)) + 1
    blocked = [[False] * ny for _ in range(nx)]
    for lo, hi in list(walls) + list(blocked_doors):
        for i in range(max(0, int(math.floor(lo[0] / res - 1e-9))), min(nx, int(math.ceil(hi[0] / res + 1e-9)) + 1)):
            for j in range(max(0, int(math.floor(lo[1] / res - 1e-9))), min(ny, int(math.ceil(hi[1] / res + 1e-9)) + 1)):
                if lo[0] - 1e-9 <= i * res <= hi[0] + 1e-9 and lo[1] - 1e-9 <= j * res <= hi[1] + 1e-9:
                    blocked[i][j] = True
    s = (min(nx - 1, int(round(start[0] / res))), min(ny - 1, int(round(start[1] / res))))
    g = (min(nx - 1, int(round(goal[0] / res))), min(ny - 1, int(round(goal[1] / res))))
    if blocked[s[0]][s[1]] or blocked[g[0]][g[1]]:
        return None
    steps = [(dx, dy, res * math.hypot(dx, dy)) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)
             if (dx, dy) != (0, 0) and math.gcd(abs(dx), abs(dy)) == 1]
    dist = {s: 0.0}
    heap = [(0.0, s)]
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if d > dist.get((i, j), math.inf):
            continue
        if (i, j) == g:
            return d
        for dx, dy, c in steps:
            a, b = i + dx, j + dy
            if 0 <= a < nx and 0 <= b < ny and not blocked[a][b] and d + c < dist.get((a, b), math.inf):
                dist[(a, b)] = d + c
                heapq.heappush(heap, (d + c, (a, b)))
    return None


def validate(sketch, examples_dir: Path = EXAMPLES_DIR, check_name: bool = True) -> Report:
    r = Report()
    if not isinstance(sketch, dict):
        r.errors.append("the sketch must be a JSON object")
        return r
    name = sketch.get("name")
    if not isinstance(name, str) or not SLUG.match(name):
        r.errors.append("name must be lowercase letters, digits and underscores, starting with a letter (it becomes "
                        "the module and the example name)")
    elif check_name and name_is_taken_by_hand_written(name, examples_dir):
        r.errors.append(f"the name {name!r} belongs to a hand-written example module; choose another")

    fld = sketch.get("field")
    bounds: Optional[Tuple[float, float]] = None
    if isinstance(fld, (list, tuple)) and len(fld) == 2:
        w, h = _num(r, fld[0], "field width", 1, 200, strict_lo=True), _num(r, fld[1], "field height", 1, 200, strict_lo=True)
        if w is not None and h is not None:
            bounds = (w, h)
    else:
        r.errors.append("field must be [width, height]")
    dt = _num(r, sketch.get("dt", 1.0), "dt", 0, 10, strict_lo=True)
    n_anchor = _num(r, sketch.get("n_anchor"), "n_anchor", 2, 60, integer=True)
    n_replan = _num(r, sketch.get("n_replan", 5), "n_replan", 1, 60, integer=True)
    speed = _num(r, sketch.get("robot_speed_limit"), "robot_speed_limit", 0, 50, strict_lo=True)
    for flag in ("allow_deferred_start", "closed_loop_only"):
        if flag in sketch and not isinstance(sketch[flag], bool):
            r.errors.append(f"{flag} must be true or false")
    if n_anchor is not None and n_replan is not None and n_replan > n_anchor - 1:
        r.errors.append(f"n_replan ({n_replan:g}) must be at most n_anchor - 1 ({n_anchor - 1:g})")
    if bounds is None:
        return r

    start = _point(r, sketch.get("robot_start"), "robot_start", bounds)
    goal = _point(r, sketch.get("goal"), "goal", bounds)
    walls: List[Box] = []
    for i, d in enumerate(sketch.get("walls") or []):
        b = _box(r, d, f"wall {i + 1}", bounds)
        if b:
            walls.append(b)
    doors: List[Box] = []
    door_keys: List[Optional[str]] = []
    for i, d in enumerate(sketch.get("doors") or []):
        b = _box(r, d, f"door {i + 1}", bounds)
        if b:
            doors.append(b)
            door_keys.append(d.get("opened_by"))
            if not d.get("opened_by"):
                r.errors.append(f"door {i + 1} is not linked to a key (set 'opened_by')")

    agents = sketch.get("agents")
    if not isinstance(agents, list) or not agents:
        r.errors.append("a sketch needs at least one agent")
        agents = []
    names, key_names = set(), []
    horizon = n_anchor * dt if n_anchor is not None and dt is not None else None
    for i, a in enumerate(agents):
        tag = f"agent {i + 1}"
        if not isinstance(a, dict):
            r.errors.append(f"{tag} must be an object")
            continue
        nm = a.get("name")
        if not isinstance(nm, str) or not nm.strip():
            r.errors.append(f"{tag} needs a name")
        elif nm in names:
            r.errors.append(f"agent name {nm!r} is used twice")
        else:
            names.add(nm)
            tag = f"agent {nm!r}"
        if a.get("kind") not in KINDS:
            r.errors.append(f"{tag}: kind must be one of {KINDS}")
        elif a["kind"] == "key":
            key_names.append(nm)
        if a.get("start_varies_to"):
            r.errors.append(f"{tag}: a start that varies along a segment is not supported (set start_varies_to to null)")
        p = _point(r, a.get("start"), f"{tag} start", bounds)
        if p and any(_inside(p, wb) for wb in walls):
            r.warnings.append(f"{tag} starts inside a wall (agents ignore walls in the simulation)")
        sp = _num(r, a.get("speed"), f"{tag} speed", 0, 50, strict_lo=True)
        mx = a.get("speed_max")
        if mx is not None:
            mx = _num(r, mx, f"{tag} speed_max", 0, 50, strict_lo=True)
            if mx is not None and sp is not None and mx < sp:
                r.errors.append(f"{tag}: speed_max ({mx:g}) must be at least the speed ({sp:g})")
        _num(r, a.get("speed_noise_std", 0.1), f"{tag} speed_noise_std", 0)
        _num(r, a.get("heading_noise_std", 0.05), f"{tag} heading_noise_std", 0)
        _num(r, a.get("radius"), f"{tag} radius", 0, 20, strict_lo=True)
        if a.get("heading_rad") is None and a.get("heading_deg") is None:
            r.errors.append(f"{tag} needs heading_rad (or heading_deg)")
        elif a.get("heading_rad") is not None:
            _num(r, a["heading_rad"], f"{tag} heading_rad")
        else:
            _num(r, a["heading_deg"], f"{tag} heading_deg")
        approach = _path_points(r, a.get("approach"), f"{tag} approach path", bounds)
        uncertain = a.get("behaviour", "uncertain") == "uncertain"
        branches = a.get("branches") or []
        branch_paths: List[Tuple[str, List[Tuple[float, float]]]] = []
        if uncertain:
            if not branches:
                r.errors.append(f"{tag}: an uncertain agent needs at least one branch")
            if len(branches) == 1:
                r.warnings.append(f"{tag}: a single branch is the same as fixed behaviour")
            bn = set()
            for k, b in enumerate(branches):
                if not isinstance(b, dict) or not str(b.get("name", "")).strip():
                    r.errors.append(f"{tag}: branch {k + 1} needs a name")
                    continue
                if b["name"] in bn:
                    r.errors.append(f"{tag}: branch name {b['name']!r} is used twice")
                bn.add(b["name"])
                wps = _path_points(r, b.get("waypoints"), f"{tag}, branch {b['name']!r} waypoints", bounds)
                if wps:
                    branch_paths.append((b["name"], wps))
                elif b.get("heading_offset_rad") is None and b.get("heading_offset_deg") is None:
                    r.errors.append(f"{tag}, branch {b['name']!r}: needs waypoints or heading_offset_rad (or _deg)")
                _num(r, b.get("speed_factor", 1.0), f"{tag}, branch {b['name']!r} speed_factor", 0)
            if len(branches) >= 2:
                tb = _num(r, a.get("t_branch"), f"{tag} t_branch", 0, None, strict_lo=True)
                if tb is not None and horizon is not None and tb >= horizon:
                    r.errors.append(f"{tag}: t_branch ({tb:g}) must be before the horizon ({horizon:g})")
        elif a.get("behaviour") != "fixed":
            r.errors.append(f"{tag}: behaviour must be 'uncertain' or 'fixed'")

        # agents do not avoid walls on their own: a path that cuts through one is almost always a mistake
        if p is not None and (approach or branch_paths) and sp is not None:
            try:
                hd = float(a["heading_rad"]) if a.get("heading_rad") is not None else math.radians(float(a.get("heading_deg", 0)))
                tb_nom = float(a["t_branch"]) if uncertain and a.get("t_branch") is not None else 0.0
            except (TypeError, ValueError):
                hd, tb_nom = 0.0, 0.0
            routes = []
            if approach:
                routes.append(("approach path", [p] + approach))
            bp = _nominal_branch_point(p, hd, approach, sp, tb_nom)
            routes += [(f"branch {nm!r}", [bp] + pts) for nm, pts in branch_paths]
            for label, route in routes:
                if any(_hits_wall(u, v, walls) for u, v in zip(route[:-1], route[1:])):
                    r.warnings.append(f"{tag}: the {label} passes through a wall (agents do not steer around walls: add "
                                      f"waypoints at the corners)")

    opens: Dict[str, int] = {}
    for dk in door_keys:
        if dk is None:
            continue
        if dk not in key_names:
            r.errors.append(f"a door is opened by {dk!r}, which is not a key agent")
        else:
            opens[dk] = opens.get(dk, 0) + 1
    for kn in key_names:
        if opens.get(kn, 0) > 1:
            r.errors.append(f"key {kn!r} opens {opens[kn]} doors; a key can open only one")
        if opens.get(kn, 0) == 0:
            r.warnings.append(f"key {kn!r} opens no door")

    if start is not None and goal is not None:
        for what, p in (("robot_start", start), ("goal", goal)):
            if any(_inside(p, wb) for wb in walls):
                r.errors.append(f"{what} is inside a wall")
        if r.ok:
            speed_v = speed or 1.0
            open_len = free_path_length(bounds, walls, [], start, goal)
            closed_len = free_path_length(bounds, walls, doors, start, goal) if doors else open_len
            r.info["free_path_doors_open"] = None if open_len is None else dict(length=round(open_len, 2), time=round(open_len / speed_v, 2))
            if doors:
                r.info["free_path_doors_locked"] = None if closed_len is None else dict(length=round(closed_len, 2), time=round(closed_len / speed_v, 2))
            if open_len is None:
                r.errors.append("the goal cannot be reached from the robot start (walls close every route)")
            else:
                t_free = open_len / speed_v
                if horizon is not None and t_free > horizon:
                    r.errors.append(f"even alone the robot needs about {t_free:.1f} s, more than the horizon of {horizon:g} s")
                elif horizon is not None and t_free > 0.7 * horizon:
                    r.warnings.append(f"the unobstructed trip takes about {t_free:.1f} s of a {horizon:g} s horizon: little room to wait")
                if doors and closed_len is not None:
                    r.warnings.append("the goal is reachable with every door locked: the keys are not needed")
    return r

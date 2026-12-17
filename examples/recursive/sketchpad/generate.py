"""Sketch (JSON) -> example module.

    python -m examples.recursive.sketchpad.generate path/to/sketch.json      # write sketches/<name>.json + generated/<name>.py
    python -m examples.recursive.sketchpad.generate --all                    # regenerate every sketch in sketches/
    python -m examples.recursive.sketchpad.generate --check                  # fail if a generated module is out of date

The JSON is the source of truth; the module is a readable, deterministic rendering of it (the same sketch always gives
byte-identical output). Mapping to the pipeline:

* one agent that is an obstacle and no doors -> `TaskSpec(kind="avoid")` (the one-agent path of the loop);
  anything else (keys, doors, several agents) -> `kind="multi"` with one `AgentRole` per agent;
* behaviour "fixed" -> a single branch `go`; "uncertain" -> one `BranchMode` per branch at `t_branch`;
* an agent may follow paths instead of straight lines: `approach` (waypoints followed from t=0 until `t_branch`; for a
  fixed agent for the whole horizon) and, per branch, `waypoints` (followed after `t_branch`, replacing the heading
  offset). The agent steers towards the next waypoint at its own speed (`BranchMode.waypoints` in `dynamics.py`);
* optional per-agent `speed_max` (default 1.2 x speed) is the rate bound of the agent; optional top-level `advanced`:
  `rounding_k` (planner, default 2000), `cluster_bandwidth` (default 1.0), `door_seam` (walls that touch a door box are
  extended into it by this much so the free-space decomposition sees them as touching; default 0, the two-key example
  uses 0.3).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .validate import EXAMPLES_DIR, validate

SKETCHES_DIR = EXAMPLES_DIR / "sketches"
GENERATED_DIR = EXAMPLES_DIR / "generated"


def _f(x: float) -> str:
    x = round(float(x), 9)
    return repr(0.0 if x == 0 else x)


def _pt(p) -> str:
    return f"({_f(p[0])}, {_f(p[1])})"


def _pts(points) -> str:
    return ", ".join(_pt(p) for p in points)


def _box(b) -> str:
    return f"({_pt(b[0])}, {_pt(b[1])})"


def apply_door_seam(walls: List[Tuple[Tuple[float, float], Tuple[float, float]]],
                    doors: List[Tuple[Tuple[float, float], Tuple[float, float]]], seam: float):
    """Extend every wall that touches a door box (shares a boundary segment of positive length) into it by `seam`."""
    if seam <= 0 or not doors:
        return list(walls)
    eps = 1e-9
    out = []
    for (wl, wh) in walls:
        x0, y0, x1, y1 = wl[0], wl[1], wh[0], wh[1]
        for (dl, dh) in doors:
            x_overlap = min(wh[0], dh[0]) - max(wl[0], dl[0]) > eps
            y_overlap = min(wh[1], dh[1]) - max(wl[1], dl[1]) > eps
            if x_overlap and abs(wh[1] - dl[1]) < eps:
                y1 = max(y1, wh[1] + seam)
            if x_overlap and abs(wl[1] - dh[1]) < eps:
                y0 = min(y0, wl[1] - seam)
            if y_overlap and abs(wh[0] - dl[0]) < eps:
                x1 = max(x1, wh[0] + seam)
            if y_overlap and abs(wl[0] - dh[0]) < eps:
                x0 = min(x0, wl[0] - seam)
        out.append(((x0, y0), (x1, y1)))
    return out


FOREVER = 1_000_000.0  # t_branch of a fixed agent that follows a path: it never leaves the path


def _path(points) -> List[Tuple[float, float]]:
    return [(float(p[0]), float(p[1])) for p in (points or [])]


def _mode(b: dict):
    """(name, heading offset [rad], speed factor) or, with a path, (name, offset, speed factor, waypoints)."""
    off = 0.0
    if b.get("heading_offset_rad") is not None:
        off = float(b["heading_offset_rad"])
    elif b.get("heading_offset_deg") is not None:
        off = math.radians(float(b["heading_offset_deg"]))
    wps = _path(b.get("waypoints"))
    base = (b["name"], off, float(b.get("speed_factor", 1.0)))
    return base + (wps,) if wps else base


def normalise(sketch: dict) -> dict:
    """Defaults filled in, angles in radians, keys linked to door indices."""
    adv = sketch.get("advanced") or {}
    doors = [(tuple(d["lo"]), tuple(d["hi"])) for d in sketch.get("doors") or []]
    door_of_key: Dict[str, int] = {}
    for i, d in enumerate(sketch.get("doors") or []):
        door_of_key[d["opened_by"]] = i
    walls = [(tuple(w["lo"]), tuple(w["hi"])) for w in sketch.get("walls") or []]
    walls = apply_door_seam(walls, doors, float(adv.get("door_seam", 0.0)))
    agents = []
    for a in sketch["agents"]:
        speed = float(a["speed"])
        uncertain = a.get("behaviour", "uncertain") == "uncertain" and bool(a.get("branches"))
        if uncertain:
            modes = [_mode(b) for b in a["branches"]]
        else:
            modes = [("go", 0.0, 1.0)]
        heading = float(a["heading_rad"]) if a.get("heading_rad") is not None else math.radians(float(a["heading_deg"]))
        approach = _path(a.get("approach"))
        # a fixed agent that follows a path keeps following it for the whole horizon (it never "branches")
        t_branch = float(a["t_branch"]) if a.get("t_branch") is not None else 1.0
        if not uncertain and approach:
            t_branch = FOREVER
        agents.append(dict(
            name=a["name"], kind=a["kind"], start=tuple(a["start"]), heading=heading, speed=speed,
            speed_max=float(a["speed_max"]) if a.get("speed_max") else round(1.2 * speed, 6),
            speed_noise_std=float(a.get("speed_noise_std", 0.1)), heading_noise_std=float(a.get("heading_noise_std", 0.05)),
            radius=float(a["radius"]), door=door_of_key.get(a["name"]) if a["kind"] == "key" else None,
            t_branch=t_branch, modes=modes, approach=approach,
        ))
    single_obstacle = len(agents) == 1 and agents[0]["kind"] == "obstacle" and not doors
    return dict(
        name=sketch["name"], scenario=sketch.get("scenario") or sketch["name"],
        description=sketch.get("description") or f"sketched layout {sketch.get('scenario') or sketch['name']}",
        field=tuple(sketch["field"]), robot_start=tuple(sketch["robot_start"]), goal=tuple(sketch["goal"]),
        walls=walls, doors=doors, dt=float(sketch.get("dt", 1.0)), n_anchor=int(sketch["n_anchor"]),
        n_replan=int(sketch.get("n_replan", 5)), speed_limit=float(sketch["robot_speed_limit"]),
        rounding_k=int(adv.get("rounding_k", 2000)), cluster_bandwidth=float(adv.get("cluster_bandwidth", 1.0)),
        door_seam=float(adv.get("door_seam", 0.0)), kind="avoid" if single_obstacle else "multi", agents=agents,
        allow_deferred_start=bool(sketch.get("allow_deferred_start", False)),
        closed_loop_only=bool(sketch.get("closed_loop_only", False)),
    )


_TEMPLATE = '''"""{title}

GENERATED by the Maze Sketchpad from `sketches/{name}.json` -- do not edit this file. Change the sketch (open it with
`python -m examples.recursive.sketchpad`) and save again, or regenerate with
`python -m examples.recursive.sketchpad.generate examples/recursive/sketches/{name}.json`.

{summary}
Overrides (`--set name=value`): `t_branch` (every uncertain agent), `n_replan`, `n_anchor` (horizon steps),
`classifier`, `speed_limit` (robot), `angle_scale` (multiplies every straight branch's turn angle; waypoint branches
keep their path).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode
from conformal_gcs.recursive.loop import AgentRole, TaskSpec
from conformal_gcs.recursive.predictors import ClassifierSpec

from examples.recursive.base import RecursiveExample, register
from examples.recursive.planner import planner_kwargs

NAME = {name!r}
DESCRIPTION = {description!r}
KIND = {kind!r}  # "avoid": one obstacle agent, no doors; "multi": roles (keys, doors, several agents)
FIELD_BOUNDS = (0.0, {W}, 0.0, {H})
ROBOT_START = np.array({robot})
GOAL = np.array({goal})
WALLS = [{walls}]  # (lo, hi) boxes{seam_note}
DOORS = [{doors}]
DT = {dt}
N_ANCHOR = {n_anchor}
N_REPLAN = {n_replan}
SPEED_LIMIT = {speed_limit}
ROUNDING_K = {rounding_k}
CLUSTER_BANDWIDTH = {cluster_bandwidth}{flag_consts}
AGENTS = [{agents}]


def _boxes(items):
    return [(np.array(lo, dtype=float), np.array(hi, dtype=float)) for lo, hi in items]


def _path(points):
    return tuple((float(x), float(y)) for x, y in points or ())


def _mode(m, angle_scale):
    # (name, heading offset, speed factor[, waypoints]); waypoints replace the straight line, the angle scale only turns it
    return BranchMode(m[0], m[1] * angle_scale, speed_factor=m[2], waypoints=_path(m[3] if len(m) > 3 else ()))


@register(NAME)
def example(
    t_branch: Optional[float] = None, n_replan: int = N_REPLAN, n_anchor: Optional[int] = None,
    classifier: str = "logreg", speed_limit: float = SPEED_LIMIT, angle_scale: float = 1.0,
) -> RecursiveExample:
    specs, roles = [], []
    for a in AGENTS:
        tb = a["t_branch"] if t_branch is None or len(a["modes"]) == 1 else float(t_branch)
        specs.append(AgentSpec(
            start=np.array(a["start"], dtype=float), heading0=a["heading"], speed=a["speed"],
            speed_noise_std=a["speed_noise_std"], speed_max=a["speed_max"], heading_noise_std=a["heading_noise_std"],
            t_branch=tb, modes=[_mode(m, angle_scale) for m in a["modes"]], approach=_path(a.get("approach")),
            stop_bounds=FIELD_BOUNDS,  # the agent stops at the field edge instead of driving out of the scene
        ))
        roles.append(AgentRole(a["kind"], a["radius"], a["speed_max"], door=a["door"], name=a["name"]))
    common = dict(
        name=NAME, field_bounds=FIELD_BOUNDS, robot_start=ROBOT_START, goal=GOAL, dt=DT,
        n_anchor=N_ANCHOR if n_anchor is None else int(n_anchor),
        planner_kwargs=planner_kwargs(speed_limit=speed_limit, rounding_kwargs={{"k": ROUNDING_K}}), walls=_boxes(WALLS),
    )
    if KIND == "avoid":
        task = TaskSpec(kind="avoid", v_max=roles[0].v_max, rho=roles[0].rho, **common)
    else:
        task = TaskSpec(kind="multi", v_max=max(r.v_max for r in roles), rho=max(r.rho for r in roles),
                        doors=_boxes(DOORS), roles=roles, **common)
    return RecursiveExample(
        name=NAME, description=DESCRIPTION, task=task, agents=specs, n_replan=int(n_replan),
        cluster_bandwidth=CLUSTER_BANDWIDTH, classifier=ClassifierSpec.parse(classifier),{flag_kwargs}
    )
'''


def _agents_block(agents: List[dict]) -> str:
    rows = []
    for a in agents:
        modes = ", ".join(f"({m[0]!r}, {_f(m[1])}, {_f(m[2])}" + (f", [{_pts(m[3])}]" if len(m) > 3 else "") + ")"
                          for m in a["modes"])
        approach = f",\n         approach=[{_pts(a['approach'])}]" if a["approach"] else ""
        rows.append(
            f"    dict(name={a['name']!r}, kind={a['kind']!r}, start={_pt(a['start'])}, heading={_f(a['heading'])},\n"
            f"         speed={_f(a['speed'])}, speed_max={_f(a['speed_max'])}, speed_noise_std={_f(a['speed_noise_std'])},\n"
            f"         heading_noise_std={_f(a['heading_noise_std'])}, radius={_f(a['radius'])}, door={a['door']!r},\n"
            f"         t_branch={_f(a['t_branch'])}, modes=[{modes}]{approach}),"
        )
    return "\n" + "\n".join(rows) + "\n"


def render_module(sketch: dict) -> str:
    n = normalise(sketch)
    walls = "".join(f"\n    {_box(b)}," for b in n["walls"]) + ("\n" if n["walls"] else "")
    doors = "".join(f"\n    {_box(b)}," for b in n["doors"]) + ("\n" if n["doors"] else "")
    lines = [f"Field {_f(n['field'][0])} x {_f(n['field'][1])}, robot {_pt(n['robot_start'])} -> goal {_pt(n['goal'])}, "
             f"{len(n['walls'])} wall(s), {len(n['doors'])} door(s), horizon {n['n_anchor']} steps of {_f(n['dt'])} s, "
             f"robot speed limit {_f(n['speed_limit'])}."]
    for a in n["agents"]:
        what = "fixed" if len(a["modes"]) == 1 else f"branches at t={_f(a['t_branch'])}: " + " / ".join(
            m[0] + (f" ({len(m[3])} waypoint(s))" if len(m) > 3 else "") for m in a["modes"])
        if a["approach"]:
            what += f"; follows a path of {len(a['approach'])} waypoint(s)" + (" before that" if len(a["modes"]) > 1 else "")
        size = (f"pickup square of half-width {_f(a['radius'])}" if a["kind"] == "key"
                else f"radius {_f(a['radius'])}")
        lines.append(f"Agent {a['name']!r} ({a['kind']}, {size}): {what}.")
    if n["allow_deferred_start"]:
        lines.append("Deferred start: while no plan exists the robot waits in place (if that spot is safe) until one does.")
    if n["closed_loop_only"]:
        lines.append("Closed loop only: no open-loop calibration or planning (the open loop is known to find nothing).")
    flag_consts = "".join(f"\n{c} = True" for c, on in (("ALLOW_DEFERRED_START", n["allow_deferred_start"]),
                                                       ("CLOSED_LOOP_ONLY", n["closed_loop_only"])) if on)
    flag_kwargs = "".join(f"\n        {k}={c}," for k, c, on in (
        ("allow_deferred_start", "ALLOW_DEFERRED_START", n["allow_deferred_start"]),
        ("closed_loop_only", "CLOSED_LOOP_ONLY", n["closed_loop_only"])) if on)
    text = _TEMPLATE.format(
        flag_consts=flag_consts, flag_kwargs=flag_kwargs,
        title=n["scenario"].replace('"""', "'''"), name=n["name"], summary="\n".join(lines).replace('"""', "'''"),
        description=n["description"], kind=n["kind"], W=_f(n["field"][0]), H=_f(n["field"][1]),
        robot=f"[{_f(n['robot_start'][0])}, {_f(n['robot_start'][1])}]", goal=f"[{_f(n['goal'][0])}, {_f(n['goal'][1])}]",
        walls=walls, doors=doors, dt=_f(n["dt"]), n_anchor=n["n_anchor"], n_replan=n["n_replan"],
        speed_limit=_f(n["speed_limit"]), rounding_k=n["rounding_k"], cluster_bandwidth=_f(n["cluster_bandwidth"]),
        agents=_agents_block(n["agents"]),
        seam_note=f" (walls touching a door extended into it by {_f(n['door_seam'])})" if n["door_seam"] > 0 and n["doors"] else "",
    )
    return text


def sketch_json_text(sketch: dict) -> str:
    return json.dumps(sketch, indent=1) + "\n"


def write_example(sketch: dict, sketches_dir: Path = SKETCHES_DIR, generated_dir: Path = GENERATED_DIR,
                  examples_dir: Path = EXAMPLES_DIR) -> Tuple[Path, Path]:
    report = validate(sketch, examples_dir)
    if not report.ok:
        raise ValueError("invalid sketch: " + "; ".join(report.errors))
    sketches_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)
    jpath, ppath = sketches_dir / f"{sketch['name']}.json", generated_dir / f"{sketch['name']}.py"
    jpath.write_text(sketch_json_text(sketch), encoding="utf-8", newline="\n")
    ppath.write_text(render_module(sketch), encoding="utf-8", newline="\n")
    return jpath, ppath


def is_up_to_date(json_path: Path, generated_dir: Path = GENERATED_DIR) -> bool:
    sketch = json.loads(Path(json_path).read_text(encoding="utf-8"))
    py = generated_dir / f"{sketch['name']}.py"
    return py.exists() and py.read_text(encoding="utf-8") == render_module(sketch)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="sketch JSON file(s)")
    ap.add_argument("--all", action="store_true", help="every sketch in the sketches folder")
    ap.add_argument("--check", action="store_true", help="only report whether the generated modules are up to date")
    ap.add_argument("--sketches-dir", type=Path, default=SKETCHES_DIR)
    ap.add_argument("--generated-dir", type=Path, default=GENERATED_DIR)
    args = ap.parse_args(argv)
    paths = list(args.paths) + (sorted(args.sketches_dir.glob("*.json")) if args.all else [])
    if not paths:
        ap.error("give a sketch file or --all")
    status = 0
    for path in paths:
        sketch = json.loads(path.read_text(encoding="utf-8"))
        if args.check:
            ok = is_up_to_date(path, args.generated_dir)
            print(f"{'ok      ' if ok else 'OUT OF DATE'} {path}")
            status |= 0 if ok else 1
            continue
        try:
            jp, pp = write_example(sketch, args.sketches_dir, args.generated_dir)
        except ValueError as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            status = 1
            continue
        print(f"wrote {jp} and {pp}\nrun it:  sbatch cluster/run_recursive.sh {sketch['name']}   "
              f"(or python -m examples.recursive.run_recursive --example {sketch['name']} --reach)")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

"""Run a recursive-planning example: open loop vs closed loop on the same test scenes.

    python -m examples.recursive.run_recursive --example key_carried_deferred --reach            # local, minutes, no planning
    python -m examples.recursive.run_recursive --example key_carried_deferred --n-test 20        # cluster-sized
    python -m examples.recursive.run_recursive --example key_carried_deferred --render-only      # redraw, no planning
    python -m examples.recursive.run_recursive --example key_carried_deferred --set branch_angle=0.6 --set n_replan=3

`--reach`    calibrates the OPEN loop only and estimates, by time-expanded reachability on a grid (no planner), whether
             an open-loop trajectory can exist and how early it could arrive (key examples: also which certified key
             regions can be reached in time). A necessary-condition check -- use it to tune an example. Local, minutes.
`--preview`  (one-agent examples) calibrates open and closed loop, prints C_OL / C_CL, the empirical P(E_CL), and for a
             few test scenes the running-certificate size per replanning step (no GCS solves).
default      plans on every test scene in both modes; writes results.jsonl, scenes/scene_XX.pkl (snapshots), a
             summary figure and, for selected scenes (one per agent branch, a violation, the largest gap), a
             time-sliced grid and a video to `outputs/recursive/<example>/`. Heavy: one GCS solve per replanning
             step per scene. `--render-only` redraws everything from the pickles.
`--set k=v`  overrides an example parameter (see the example's docstring); repeatable.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner
from conformal_gcs.recursive.calibration_cl import (
    ClosedLoopCalibration,
    JointCalibration,
    calibrate_closed_loop,
    calibrate_joint,
)
from conformal_gcs.recursive.certificates import (
    RunningKeyCertificate,
    RunningObstacleCertificate,
    key_step_pieces,
    obstacle_step_tubes,
)
from conformal_gcs.recursive.dynamics import Scenes, simulate_scenes
from conformal_gcs.recursive.loop import RunResult, occupancy_grid, run_closed_loop

from conformal_gcs.visualization.labels import example_title, pretty_example_name

from . import get_example
from .base import RecursiveExample, parse_overrides
from .plots import make_video, plot_scene_grid, plot_summary

OUTPUT_ROOT = Path("outputs/recursive")
AGENT_SEED_STRIDE = 7919  # agent i draws its scenes from seed + stride * i (agent 0 keeps the one-agent seeds)


def simulate_agents(ex: RecursiveExample, n: int, seed: int) -> List[Scenes]:
    task = ex.task
    return [simulate_scenes(spec, n, seed + AGENT_SEED_STRIDE * i, task.n_anchor, task.dt, ex.substeps)
            for i, spec in enumerate(ex.agents)]


def _calibrate(ex: RecursiveExample, n_facets: int, n_replan: int, verbose: bool):
    """One agent -> `ClosedLoopCalibration`; several -> `JointCalibration` with one shared quantile."""
    N = ex.task.n_anchor
    trains = simulate_agents(ex, ex.n_train, ex.seed + 1000)
    cals = simulate_agents(ex, ex.n_cal, ex.seed)
    checks = simulate_agents(ex, ex.n_check, ex.seed + 2000)
    if len(ex.agents) == 1:
        return calibrate_closed_loop(trains[0], trains[0].mode, cals[0], checks[0], N, n_replan, ex.cal_cfg(), n_facets,
                                     verbose=verbose, classifier=ex.classifier)
    return calibrate_joint(trains, cals, checks, N, n_replan, [ex.cal_cfg(i) for i in range(len(ex.agents))], n_facets,
                           verbose=verbose, classifiers=[ex.classifier] * len(ex.agents))


def build_open_calibration(ex: RecursiveExample, n_facets: int, verbose: bool = True):
    """Open-loop calibration only (R = 1: a handful of pairs, much cheaper than the closed-loop one)."""
    print(f"[{ex.name}] open-loop calibration (R=1, N={ex.task.n_anchor}, {len(ex.agents)} agent(s))", flush=True)
    return _calibrate(ex, n_facets, 1, verbose)


def build_calibrations(ex: RecursiveExample, n_facets: int, verbose: bool = True):
    print(f"[{ex.name}] closed-loop calibration (R={ex.n_replan}, N={ex.task.n_anchor}, {len(ex.agents)} agent(s))",
          flush=True)
    closed = _calibrate(ex, n_facets, ex.n_replan, verbose)
    if ex.closed_loop_only:
        print(f"[{ex.name}] closed loop only: the open loop is not calibrated and not run", flush=True)
        return None, closed
    print(f"[{ex.name}] open-loop calibration (R=1)", flush=True)
    open_ = _calibrate(ex, n_facets, 1, verbose)
    return open_, closed


def reach_check(ex: RecursiveExample, n_facets: int, closed: bool = False) -> None:
    """Calibration + grid reachability of the step-0 problem (and, for keys, the certified key regions). Default: the
    open-loop calibration; `closed`: the closed-loop one (larger C_CL, so a larger step-0 tube)."""
    from .reach_grid import print_grid_reach

    if closed:
        print(f"[{ex.name}] closed-loop calibration (R={ex.n_replan}, N={ex.task.n_anchor})", flush=True)
        calib = _calibrate(ex, n_facets, ex.n_replan, False)
        print(f"  C_CL = {calib.target_score:.3f}  (P(E) = {calib.empirical_coverage:.3f})")
        print_grid_reach(ex, calib)
        return
    calib = build_open_calibration(ex, n_facets, verbose=False)
    print(f"  C_OL = {calib.target_score:.3f}  (P(E) = {calib.empirical_coverage:.3f})")
    if len(ex.agents) == 1 and ex.task.agent_roles[0].kind == "key":
        from .reach import open_loop_reachability, print_reachability
        print_reachability(ex, open_loop_reachability(ex, calib))
    print_grid_reach(ex, calib)


def classifier_report(ex: RecursiveExample, calib, n: int = 400) -> List[Dict]:
    """Per agent and replanning step: fraction of scenes whose branch is revealed and accuracy among those."""
    calibs = calib.agents if isinstance(calib, JointCalibration) else [calib]
    checks = simulate_agents(ex, n, ex.seed + 4000)
    return [dict(agent=i, kind=ex.classifier.kind, p_min=ex.classifier.p_min, feature_noise=ex.classifier.feature_noise,
                 by_step=c.predictor.accuracy_by_step(checks[i].coarse, checks[i].mode))
            for i, c in enumerate(calibs)]


def certificate_trace(ex: RecursiveExample, calib: ClosedLoopCalibration, coarse: np.ndarray) -> List[Dict]:
    """Running-certificate size per replanning step for one scene, without any planning (one-agent examples)."""
    task = ex.task
    role = task.agent_roles[0]
    tau = task.tau
    obst, key = RunningObstacleCertificate(), RunningKeyCertificate()
    grid = occupancy_grid(task)
    rows = []
    for s in range(calib.n_replan):
        hist = coarse[: s + 1]
        pred = calib.predictor.predict(hist, s)
        if role.kind == "obstacle":
            obst.update(obstacle_step_tubes(calib, s, hist[s], pred, tau, role.v_max, role.rho))
            rows.append(dict(s=s, cls=calib.predictor.classify(hist, s),
                             polys=sum(len(v) for v in obst.intervals.values()),
                             occupancy=round(obst.occupancy(grid), 4)))
        else:
            key.update(s, key_step_pieces(calib, s, hist[s], pred, tau, role.v_max, role.rho_inner(task.key_margin)))
            windows = sorted({k for _s, k, _p in key.pieces if k >= s})
            rows.append(dict(s=s, cls=calib.predictor.classify(hist, s), pieces=len(key.pieces),
                             certified_intervals_ahead=windows))
    return rows


def preview(ex: RecursiveExample, n_facets: int, n_scenes: int) -> None:
    if len(ex.agents) != 1:
        print(f"[{ex.name}] --preview supports one-agent examples; use --reach")
        return
    open_, closed = build_calibrations(ex, n_facets)
    c_ol = ("not run (closed loop only)" if open_ is None
            else f"{open_.target_score:.3f} (P(E)={open_.empirical_coverage:.3f})")
    print(f"\nC_OL = {c_ol}   C_CL = {closed.target_score:.3f} (P(E)={closed.empirical_coverage:.3f})")
    task = ex.task
    test = simulate_scenes(ex.agent, n_scenes, ex.seed + 3000, task.n_anchor, task.dt, ex.substeps)
    for i in range(n_scenes):
        print(f"\n--- test scene {i} (mode {ex.agent.modes[int(test.mode[i])].name}) ---")
        if open_ is not None:
            print("open loop, step 0  :", certificate_trace(ex, open_, test.coarse[i])[0])
        for row in certificate_trace(ex, closed, test.coarse[i]):
            print("closed loop        :", row)


def _metrics(res: Optional[RunResult]) -> Dict:
    if res is None:  # the open loop of a closed-loop-only example: never planned
        return dict(skipped=True, returned=False, first_feasible_step=None, reached_goal=False, arrival_time=None,
                    path_length=0.0, collision=False, min_clearance=None, door_violation=False, key_time_true=None,
                    key_times_true=[], violation=False, steps=[])
    fin = lambda x: None if not np.isfinite(x) else x  # noqa: E731
    return dict(
        returned=res.returned, first_feasible_step=res.first_feasible_step, reached_goal=res.reached_goal,
        arrival_time=fin(res.arrival_time), path_length=res.path_length,
        collision=res.collision, min_clearance=fin(res.min_clearance),
        door_violation=res.door_violation, key_time_true=fin(res.key_time_true),
        key_times_true=[fin(t) for t in getattr(res, "key_times_true", [])],
        violation=res.violation,
        steps=[dict(s=l.s, status=l.status, seconds=round(l.solve_seconds, 1), obstacle_polys=l.n_obstacle_polys,
                    obstacle_occupancy=l.obstacle_occupancy, key_occupancy=l.key_occupancy,
                    key_pieces=l.n_key_pieces, cls=l.classified_mode, classes=getattr(l, "classified_modes", []),
                    unlocked=l.unlocked) for l in res.steps],
    )


def _outcome(m: Dict) -> str:
    if m.get("skipped"):
        return "not run"
    if not m["returned"]:
        return "no trajectory"
    arr = ("goal not reached" if m["arrival_time"] is None
           else f"arrival {m['arrival_time']:.2f} s, length {m['path_length']:.1f}")
    return f"{arr}, {'VIOLATION' if m['violation'] else 'ok'}"


def select_scenes(rows: List[Dict], max_scenes: int = 5) -> List[int]:
    """One scene per agent branch, then a violation (if any), then the largest open/closed arrival gap."""
    chosen: List[int] = []
    seen = set()
    for r in rows:
        if r["agent_mode"] not in seen:
            seen.add(r["agent_mode"])
            chosen.append(r["scene"])
    bad = [r["scene"] for r in rows if r["closed"]["violation"] or r["open"]["violation"]]
    if bad:
        chosen.append(bad[0])
    gaps = [(abs(r["closed"]["arrival_time"] - r["open"]["arrival_time"]), r["scene"]) for r in rows
            if r["closed"]["arrival_time"] is not None and r["open"]["arrival_time"] is not None]
    if gaps:
        chosen.append(max(gaps)[1])
    out: List[int] = []
    for i in chosen:
        if i not in out:
            out.append(i)
    return out[:max_scenes]


def _names(ex: RecursiveExample):
    """Branch names: a list for one agent, a list of lists for several."""
    per_agent = [[m.name for m in a.modes] for a in ex.agents]
    return per_agent[0] if len(per_agent) == 1 else per_agent


def render(ex: RecursiveExample, out_dir: Path, video: bool = True, viz: bool = True) -> None:
    """Summary + selected scene grids/videos from `results.jsonl` and `scenes/*.pkl` (no planning). `viz`: also the
    filmstrip, space-time cube (PNG/PDF/HTML) and time slider of every selected scene (see `viz_scene.py`)."""
    with open(out_dir / "results.jsonl") as fh:
        rows = [json.loads(line) for line in fh][1:]
    names = _names(ex)
    first_names = [m.name for m in ex.agents[0].modes]
    plot_summary(rows, ex.task, ex.delta, first_names, out_dir / "summary.png")
    for i in select_scenes(rows):
        with open(out_dir / "scenes" / f"scene_{i:02d}.pkl", "rb") as fh:
            data = pickle.load(fh)
        r = rows[i]
        header = (example_title("closed", pretty_example_name(ex.name),
                                f"scene {i}, agent branch: {first_names[r['agent_mode']]}") + "\n"
                  + ("" if r["open"].get("skipped") else f"open loop: {_outcome(r['open'])}   |   ")
                  + f"closed loop: {_outcome(r['closed'])}")
        stem = f"scene_{i:02d}_{first_names[r['agent_mode']]}"
        plot_scene_grid(ex.task, data["fine"], data["open"], data["closed"], out_dir / (stem + "_grid.png"), names,
                        header)
        if video:
            out = make_video(ex.task, data["fine"], data["open"], data["closed"], out_dir / (stem + "_video"), names,
                             header)
            print(f"    wrote {out}", flush=True)
        if viz:
            from .viz_scene import make_scene_viz

            for p in make_scene_viz(ex, data, out_dir, stem, header.split(chr(10))[0]):
                print(f"    wrote {p}", flush=True)


def run(ex: RecursiveExample, n_test: int, n_facets: int, out_dir: Path, video: bool = True,
        render_outputs: bool = True, save_scenes: bool = True, viz: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_scenes:
        (out_dir / "scenes").mkdir(exist_ok=True)
    open_, closed = build_calibrations(ex, n_facets)
    task = ex.task
    planner = AugmentedGCSPlanner(**task.planner_kwargs)
    plan_cache: Dict = {}  # identical planning problems (step 0 in every scene) are solved once
    tests = simulate_agents(ex, n_test, ex.seed + 3000)
    results_path = out_dir / "results.jsonl"
    header = dict(example=ex.name, params=ex.params, closed_loop_only=ex.closed_loop_only,
                  C_OL=None if open_ is None else open_.target_score, C_CL=closed.target_score,
                  P_E_OL=None if open_ is None else open_.empirical_coverage, P_E_CL=closed.empirical_coverage,
                  delta=ex.delta,
                  n_replan=ex.n_replan, n_anchor=task.n_anchor, n_facets=n_facets, n_agents=len(ex.agents),
                  classifier=classifier_report(ex, closed))
    rows: List[Dict] = []
    with open(results_path, "w") as fh:
        fh.write(json.dumps(dict(header=header), default=float) + "\n")
        for i in range(n_test):
            t0 = time.time()
            print(f"\n=== test scene {i + 1}/{n_test} ===", flush=True)
            fine = tests[0].fine[i] if len(tests) == 1 else np.stack([t.fine[i] for t in tests])
            res_o = None if open_ is None else run_closed_loop(
                task, open_, fine, ex.substeps, planner, mode="open", plan_cache=plan_cache)
            res_c = run_closed_loop(task, closed, fine, ex.substeps, planner, mode="closed",
                                    allow_deferred_start=ex.allow_deferred_start, plan_cache=plan_cache)
            row = dict(scene=i, agent_mode=int(tests[0].mode[i]), agent_modes=[int(t.mode[i]) for t in tests],
                       open=_metrics(res_o), closed=_metrics(res_c))
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if save_scenes:
                with open(out_dir / "scenes" / f"scene_{i:02d}.pkl", "wb") as pk:
                    pickle.dump(dict(scene=i, agent_mode=int(tests[0].mode[i]), fine=fine, open=res_o, closed=res_c), pk)
            open_txt = ("open loop not run | " if res_o is None else
                        f"open arrival={res_o.arrival_time:.2f} returned={res_o.returned} "
                        f"violation={res_o.violation} | ")
            print(f"    scene {i}: {open_txt}closed arrival={res_c.arrival_time:.2f} "
                  f"returned={res_c.returned} violation={res_c.violation} ({time.time() - t0:.0f}s)", flush=True)
    for mode in (("closed",) if open_ is None else ("open", "closed")):
        ret = np.mean([r[mode]["returned"] for r in rows])
        vio = np.mean([r[mode]["violation"] for r in rows])
        print(f"{mode:>6}: returned {ret:.2f}, violation rate {vio:.3f} (target <= {ex.delta})")
    if render_outputs:
        render(ex, out_dir, video, viz)


def default_out_dir(ex: RecursiveExample, smoke: bool = False) -> Path:
    tag = "".join(f"_{k}={v}" for k, v in sorted(ex.params.items()))
    return OUTPUT_ROOT / (ex.name + tag + ("_smoke" if smoke else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--example", required=True)
    parser.add_argument("--set", action="append", dest="overrides", metavar="NAME=VALUE",
                        help="override an example parameter (repeatable)")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="tiny budget, for a local sanity check only")
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument("--n-facets", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--reach", action="store_true",
                        help="open-loop calibration only, then a planner-free reachability estimate of whether an "
                             "open-loop plan can exist; runs locally in minutes")
    parser.add_argument("--reach-closed", action="store_true",
                        help="like --reach, but with the CLOSED-loop calibration (the larger step-0 tube the closed "
                             "loop really faces); heavier: run it as a batch job")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-viz", action="store_true",
                        help="skip the filmstrip / space-time cube / time slider of the selected scenes")
    parser.add_argument("--render-only", action="store_true",
                        help="redraw summary/grids/videos/filmstrips/cubes/sliders from an existing output directory "
                             "(no planning)")
    args = parser.parse_args()

    ex = get_example(args.example, **parse_overrides(args.overrides))
    if args.smoke:
        ex = ex.smoke()
    out_dir = args.out or default_out_dir(ex, args.smoke)
    if args.reach or args.reach_closed:
        reach_check(ex, args.n_facets, closed=args.reach_closed)
    elif args.preview:
        preview(ex, args.n_facets, min(args.n_test, 3))
    elif args.render_only:
        render(ex, out_dir, video=not args.no_video, viz=not args.no_viz)
    else:
        run(ex, args.n_test, args.n_facets, out_dir, video=not args.no_video, viz=not args.no_viz)


if __name__ == "__main__":
    main()

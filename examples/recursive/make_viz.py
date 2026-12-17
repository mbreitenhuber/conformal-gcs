"""(Re)make filmstrip, space-time cube and time slider from finished recursive runs. No planning, no calibration.

    python -m examples.recursive.make_viz --all                         # every finished example in outputs/recursive
    python -m examples.recursive.make_viz --example obstacle            # the scenes `run_recursive` selects
    python -m examples.recursive.make_viz --example obstacle --scene 0 --scene 3
    python -m examples.recursive.make_viz --example obstacle --all-scenes --only slider
    python -m examples.recursive.make_viz --dir outputs/recursive/key_door --dt 0.1

Skips folders ending in `_smoke` / `_prev` (short tests, older results) unless `--include-smoke` / `--include-prev`, and
scenes whose files already exist unless `--force`. Outputs land next to the results, e.g.
`outputs/recursive/obstacle/scene_00_down_slider.html`.
"""
from __future__ import annotations

import argparse
import json
import pickle
import traceback
from pathlib import Path
from typing import List, Optional

from conformal_gcs.visualization.labels import example_title, pretty_example_name
from conformal_gcs.visualization.scene_viz import SLIDER_DT

from . import get_example
from .run_recursive import OUTPUT_ROOT, select_scenes
from .viz_scene import ALL_KINDS, make_scene_viz


def _header_and_rows(folder: Path):
    with open(folder / "results.jsonl") as fh:
        lines = [json.loads(l) for l in fh]
    return lines[0]["header"], lines[1:]


def process_folder(folder: Path, scenes: Optional[List[int]], all_scenes: bool, only, dt: float, force: bool) -> int:
    header, rows = _header_and_rows(folder)
    ex = get_example(header["example"], **header.get("params", {}))
    names = [m.name for m in ex.agents[0].modes]
    chosen = [r["scene"] for r in rows] if all_scenes else (scenes if scenes else select_scenes(rows))
    n = 0
    for i in chosen:
        pkl = folder / "scenes" / f"scene_{i:02d}.pkl"
        if not pkl.exists():
            print(f"  scene {i}: no pickle, skipped", flush=True)
            continue
        with open(pkl, "rb") as fh:
            data = pickle.load(fh)
        row = rows[i]
        stem = f"scene_{i:02d}_{names[row['agent_mode']]}"
        title = example_title("closed", pretty_example_name(header["example"]),
                              f"scene {i}, agent branch: {names[row['agent_mode']]}")
        written = make_scene_viz(ex, data, folder, stem, title, only=only, dt=dt, force=force)
        n += len(written)
        print(f"  scene {i}: wrote {', '.join(p.name for p in written) or 'nothing new'}", flush=True)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--example", help="example name: processes outputs/recursive/<example>")
    ap.add_argument("--dir", type=Path, help="one results folder (with results.jsonl and scenes/)")
    ap.add_argument("--all", action="store_true", help="every finished example folder in outputs/recursive")
    ap.add_argument("--scene", type=int, action="append", help="scene index (repeatable); default: the selected scenes")
    ap.add_argument("--all-scenes", action="store_true", help="every scene of the folder (slow, large)")
    ap.add_argument("--only", default=",".join(ALL_KINDS), help="comma list of: filmstrip,cube,slider")
    ap.add_argument("--dt", type=float, default=SLIDER_DT, help="seconds between slider frames (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="overwrite existing files (default: keep them)")
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--include-prev", action="store_true")
    args = ap.parse_args()

    if args.dir:
        folders = [args.dir]
    elif args.example:
        folders = [OUTPUT_ROOT / args.example]
    elif args.all:
        folders = sorted(p for p in OUTPUT_ROOT.iterdir()
                         if (p / "results.jsonl").exists() and (p / "scenes").exists()
                         and (args.include_smoke or not p.name.endswith("_smoke"))
                         and (args.include_prev or not p.name.endswith("_prev")))
    else:
        ap.error("give --example, --dir or --all")
    only = [s for s in args.only.split(",") if s]
    failed = []
    for folder in folders:
        print(f"[{folder.name}]", flush=True)
        try:
            process_folder(folder, args.scene, args.all_scenes, only, args.dt, args.force)
        except Exception:  # noqa: BLE001  one broken (e.g. outdated) result folder must not stop the others
            traceback.print_exc()
            failed.append(folder.name)
    if failed:
        print(f"\nfailed: {', '.join(failed)}")


if __name__ == "__main__":
    main()

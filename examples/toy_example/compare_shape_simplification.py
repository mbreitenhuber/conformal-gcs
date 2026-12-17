"""Outer approximation with r fixed normals (Sec. 7.2.1, `calibration.simplify_shape`) on the fork dataset's
forward-only tube. Each region P is replaced by the polygon with r evenly spaced normals and P's support offsets, which
contains P. Measured per r: area ratio and maximal protrusion per region, geometric coverage of fresh trajectories,
and tube volume. The tube volume can fall below the unsimplified reference, since forward growth depends only on the
normal directions.

The reference is `run_fork_pipeline_option3(n_facets=10_000)`; every r is rebuilt from its shapes (`_tube_for_m`).
Two checks run every time: the r = 4 tube matches a real pipeline run, and the reference's geometric coverage equals
its score-based coverage.

    python -m examples.toy_example.compare_shape_simplification
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial import ConvexHull

from conformal_gcs import geometry
from conformal_gcs.conformal.calibration import CalibratedShape, simplify_shape
from conformal_gcs.conformal.pipeline import place_interval_shapes_at_instance
from conformal_gcs.conformal.regularity import fixed_bridging_regularity, fixed_regularity
from conformal_gcs.conformal.spacetime_obstacle import assemble_union_forward_only
from conformal_gcs.trajectory_generator import stack_modes
from conformal_gcs.visualization import palette as pal

from .fork_scenario import SCENARIO, _fork_batch_generator_from_start, run_fork_pipeline_option3
from .scenario import CAL_CFG, L_FWD

pal.apply_matplotlib_defaults()  # lines without an explicit colour follow the repo palette (Okabe-Ito order)
ORIGINAL_COLOR = pal.OKABE_ITO["blue"]        # original (calibrated) regions
SIMPLIFIED_COLOR = pal.OKABE_ITO["vermillion"]  # simplified regions

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "compare_shape_simplification"

M_VALUES = [3, 4, 6, 8, 12, 16]
REFERENCE_N_FACETS = 10_000  # above every fitted facet count: no simplification
N_CHECK_PER_MODE_PIPELINE = 200
N_FRESH_PER_MODE = 667  # x 3 branches ~ 2000 fresh trajectories
FRESH_SEED_OFFSET = 9000  # disjoint from calibration (+0) and check (+2000) seeds
GRID_RES = 300  # cross-section grid per axis, as in the earlier tube-volume comparison
N_T_SAMPLES_PER_INTERVAL = 15
OVERLAY_M_VALUES = [4, 8, 16]
TOL = 1e-9
_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz  # np.trapz is deprecated in NumPy 2


# ---------------------------------------------------------------------------
# Tube construction
# ---------------------------------------------------------------------------

def _simplify_all(timestep_shapes: Dict[int, Dict[str, CalibratedShape]], m: int):
    return {t: {name: simplify_shape(s, m) for name, s in shapes.items()} for t, shapes in timestep_shapes.items()}


def _tube_for_m(ref, m: int):
    """Forward-only tube for facet count `m` from the reference's calibrated shapes, in the order of
    `pipeline._finish_pipeline_forward_only` (simplify, rate bounds, world placement, assembly)."""
    timestep_shapes = _simplify_all(ref.timestep_shapes, m)
    regularity = fixed_regularity(SCENARIO, timestep_shapes, L_FWD, 0.0)  # L_back unused
    bridging_regularity = fixed_bridging_regularity(SCENARIO, timestep_shapes, L_FWD, 0.0)
    world_predictor, world_shapes = place_interval_shapes_at_instance(
        ref.predictor, {t: (shapes, {}) for t, shapes in timestep_shapes.items()},
        SCENARIO.obstacle_initial_position, SCENARIO.obstacle_initial_heading,
    )
    world_shapes = {t: left for t, (left, _right) in world_shapes.items()}
    return assemble_union_forward_only(SCENARIO, world_predictor, world_shapes, regularity, bridging_regularity)


def _check_tube_matches_pipeline(ref, m: int = 4) -> None:
    rebuilt = _tube_for_m(ref, m)
    real = run_fork_pipeline_option3(n_facets=m, verbose=False).slabs
    key = lambda s: (s.interval_index, str(s.mode))  # noqa: E731
    rebuilt, real = sorted(rebuilt, key=key), sorted(real, key=key)
    assert len(rebuilt) == len(real), (len(rebuilt), len(real))
    for a, b in zip(rebuilt, real):
        assert np.allclose(a.constraints, b.constraints, atol=1e-9), f"slab {key(a)} differs from the pipeline's"
    print(f"    check OK: m={m} tube rebuilt from reference shapes == run_fork_pipeline_option3(n_facets={m}) "
          f"({len(real)} slabs, row for row)")


# ---------------------------------------------------------------------------
# 1. Region excess
# ---------------------------------------------------------------------------

def _vertices(shape: CalibratedShape) -> np.ndarray:
    verts = geometry.polytope_vertices(shape.A, shape.b, shape.interior_point)
    return verts[ConvexHull(verts).vertices]  # counter-clockwise, deduplicated


def _area(shape: CalibratedShape) -> float:
    return float(ConvexHull(geometry.polytope_vertices(shape.A, shape.b, shape.interior_point)).volume)


def _distance_to_polygon(p: np.ndarray, shape: CalibratedShape, ring: np.ndarray) -> float:
    """Euclidean distance from `p` to the convex polygon `shape` (0 inside);
    `ring` is its counter-clockwise vertex list."""
    if np.all(shape.A @ p <= shape.b + TOL):
        return 0.0
    best = np.inf
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        ab = b - a
        s = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(p - (a + s * ab))))
    return best


def region_excess(ref_shapes) -> Dict[int, dict]:
    """Per m: area ratio and maximal protrusion of every region, and the number of unchanged regions."""
    out = {}
    for m in M_VALUES:
        ratios, protrusions, unchanged = [], [], 0
        for shapes in ref_shapes.values():
            for shape in shapes.values():
                simplified = simplify_shape(shape, m)
                if simplified is shape:
                    unchanged += 1
                ring = _vertices(shape)
                ratios.append(_area(simplified) / _area(shape))
                protrusions.append(max(_distance_to_polygon(v, shape, ring) for v in _vertices(simplified)))
        out[m] = {"area_ratio": ratios, "protrusion": protrusions, "n_unchanged": unchanged}
    return out


# ---------------------------------------------------------------------------
# 2. Over-coverage
# ---------------------------------------------------------------------------

def _residuals(ref, n_per_mode: int, seed: int) -> np.ndarray:
    Y, _ = stack_modes(_fork_batch_generator_from_start(SCENARIO, n_per_mode, seed))
    return ref.predictor.residuals(Y)  # (N, n_timesteps, 2), relative frame


def _inside_per_instant(Z: np.ndarray, timestep_shapes) -> np.ndarray:
    """(N, n_instants) bool: residual inside the union of that instant's regions."""
    instants = sorted(timestep_shapes)
    inside = np.zeros((Z.shape[0], len(instants)), dtype=bool)
    for j, t in enumerate(instants):
        for shape in timestep_shapes[t].values():
            inside[:, j] |= np.all(Z[:, t, :] @ shape.A.T <= shape.b[None, :] + TOL, axis=1)
    return inside


def _check_coverage_matches_scores(ref) -> None:
    Z = _residuals(ref, N_CHECK_PER_MODE_PIPELINE, CAL_CFG.seed + 2000)
    geometric = float(_inside_per_instant(Z, ref.timestep_shapes).all(axis=1).mean())
    assert abs(geometric - ref.empirical_coverage) < 1e-12, (geometric, ref.empirical_coverage)
    print(f"    check OK: reference geometric scene coverage {geometric:.4f} == pipeline's score-based "
          f"empirical_coverage on the same {Z.shape[0]} draws")


def over_coverage(ref) -> Dict[str, dict]:
    Z = _residuals(ref, N_FRESH_PER_MODE, CAL_CFG.seed + FRESH_SEED_OFFSET)
    out = {}
    for label, shapes in [("reference", ref.timestep_shapes)] + [(m, _simplify_all(ref.timestep_shapes, m)) for m in M_VALUES]:
        inside = _inside_per_instant(Z, shapes)
        out[str(label)] = {"per_instant": inside.mean(axis=0).tolist(), "scene": float(inside.all(axis=1).mean())}
    out["n_trajectories"] = int(Z.shape[0])
    return out


# ---------------------------------------------------------------------------
# 3. Tube volume
# ---------------------------------------------------------------------------

def _cross_section_area(slabs, t: float, points: np.ndarray, cell_area: float) -> float:
    """TRUE union area of the slabs active at `t` (each grid point counted once)."""
    covered = np.zeros(points.shape[0], dtype=bool)
    for slab in slabs:
        if not (slab.t_start - TOL <= t <= slab.t_end + TOL):
            continue
        sliced = geometry.slice_hrep_at_t(slab.constraints, t)
        if sliced is None or sliced[0].shape[0] == 0:
            continue
        A2, b2 = sliced
        covered |= np.all(points @ A2.T <= b2[None, :] + TOL, axis=1)
    return float(covered.sum()) * cell_area


def tube_volume(slabs) -> float:
    x0, x1, y0, y1 = SCENARIO.field_bounds
    X, Y = np.meshgrid(np.linspace(x0, x1, GRID_RES), np.linspace(y0, y1, GRID_RES))
    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    cell_area = ((x1 - x0) / (GRID_RES - 1)) * ((y1 - y0) / (GRID_RES - 1))
    bounds = sorted({0.0} | {s.t_start for s in slabs} | {s.t_end for s in slabs})
    total = 0.0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ts = np.linspace(lo, hi, N_T_SAMPLES_PER_INTERVAL)
        total += float(_TRAPEZOID([_cross_section_area(slabs, t, points, cell_area) for t in ts], ts))
    return total


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _disk_ratio(m) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    return (m / np.pi) * np.tan(np.pi / m)


def plot_summary(results: dict, path: Path) -> None:
    ms = M_VALUES
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ratios = [np.asarray(results["region"][m]["area_ratio"]) for m in ms]
    ax.plot(ms, [r.mean() for r in ratios], marker="o", label="mean over regions")
    ax.plot(ms, [r.max() for r in ratios], marker="^", linestyle="--", label="worst region")
    m_fine = np.linspace(3, max(ms), 200)
    ax.plot(m_fine, _disk_ratio(m_fine), color=pal.REFERENCE_LINE, linestyle=":", label="disk: (m/pi) tan(pi/m)")
    ax.set_ylabel("area(simplified) / area(original)")
    ax.set_title("1. Region excess area")

    ax = axes[0, 1]
    prot = [np.asarray(results["region"][m]["protrusion"]) for m in ms]
    ax.plot(ms, [p.mean() for p in prot], marker="o", label="mean over regions")
    ax.plot(ms, [p.max() for p in prot], marker="^", linestyle="--", label="worst region")
    ax.set_ylabel("max protrusion beyond original region")
    ax.set_title("1. Region protrusion (Hausdorff)")

    ax = axes[1, 0]
    cov = results["coverage"]
    ax.plot(ms, [cov[str(m)]["scene"] for m in ms], marker="o", label="scene event (all instants)")
    per_instant = np.array([cov[str(m)]["per_instant"] for m in ms])
    for j in range(per_instant.shape[1]):
        ax.plot(ms, per_instant[:, j], linewidth=0.9, alpha=0.6, label=f"instant {j}")
    ax.axhline(cov["reference"]["scene"], color=pal.REFERENCE_LINE, linestyle="--", alpha=0.7, label="reference, scene event")
    ax.axhline(1.0 - CAL_CFG.delta, color=pal.REFERENCE_LINE, linestyle=":", alpha=0.7, label="target 1-delta")
    ax.set_ylabel(f"empirical coverage ({cov['n_trajectories']} fresh trajectories)")
    ax.set_title("2. Coverage of the simplified regions")

    ax = axes[1, 1]
    v_ref = results["tube"]["reference"]["volume"]
    ax.plot(ms, [100.0 * (results["tube"][str(m)]["volume"] / v_ref - 1.0) for m in ms], marker="o")
    ax.set_ylabel("tube volume excess over reference (%)")
    ax.set_title("3. Spacetime tube volume")

    for ax in axes.ravel():
        ax.set_xticks(ms)
        ax.set_xlabel("m (facets per region)")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig.suptitle("Cost of region simplification, forward-only fork tube", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overlay(ref_shapes, path: Path) -> None:
    """Original vs. simplified regions at the instant with the most total
    facets -- where simplification removes the most detail."""
    t = max(ref_shapes, key=lambda k: sum(s.A.shape[0] for s in ref_shapes[k].values()))
    fig, axes = plt.subplots(1, len(OVERLAY_M_VALUES), figsize=(3.3 * len(OVERLAY_M_VALUES), 4.4), sharex=True, sharey=True)
    for ax, m in zip(axes, OVERLAY_M_VALUES):
        for shape in ref_shapes[t].values():
            ring = _vertices(shape)
            ax.fill(ring[:, 0], ring[:, 1], color=ORIGINAL_COLOR, alpha=0.35, linewidth=0)
            simp = _vertices(simplify_shape(shape, m))
            closed = np.vstack([simp, simp[:1]])
            ax.plot(closed[:, 0], closed[:, 1], color=SIMPLIFIED_COLOR, linewidth=1.4)
        ax.set_title(f"$r = {m}$")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("relative x")
    axes[0].set_ylabel("relative y")
    handles = [Line2D([], [], color=ORIGINAL_COLOR, alpha=0.35, linewidth=6, label="original (calibrated)"),
               Line2D([], [], color=SIMPLIFIED_COLOR, label="simplified")]
    fig.tight_layout(rect=(0, 0.12, 1, 0.97), w_pad=0.3)  # panels share both axes: keep them close
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.0))  # below the plots, centred
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_table(results: dict) -> None:
    v_ref = results["tube"]["reference"]["volume"]
    cov = results["coverage"]
    header = (f"{'m':>9}{'area mean':>11}{'area max':>10}{'prot mean':>11}{'prot max':>10}"
              f"{'unchanged':>11}{'scene cov':>11}{'rows':>6}{'volume':>9}{'excess':>9}")
    print()
    print(header)
    print("-" * len(header))
    for m in M_VALUES:
        r = results["region"][m]
        tube = results["tube"][str(m)]
        print(f"{m:>9}{np.mean(r['area_ratio']):>11.3f}{np.max(r['area_ratio']):>10.3f}"
              f"{np.mean(r['protrusion']):>11.3f}{np.max(r['protrusion']):>10.3f}"
              f"{r['n_unchanged']:>7}/{len(r['area_ratio']):<3}{cov[str(m)]['scene']:>11.3f}"
              f"{tube['rows']:>6}{tube['volume']:>9.2f}{100.0 * (tube['volume'] / v_ref - 1.0):>8.1f}%")
    ref = results["tube"]["reference"]
    print(f"{'reference':>9}{1.0:>11.3f}{1.0:>10.3f}{0.0:>11.3f}{0.0:>10.3f}{'':>11}"
          f"{cov['reference']['scene']:>11.3f}{ref['rows']:>6}{ref['volume']:>9.2f}{0.0:>8.1f}%")


def main() -> None:
    t0 = time.time()
    print("Reference pipeline (unsimplified regions), ~100s...", flush=True)
    ref = run_fork_pipeline_option3(n_facets=REFERENCE_N_FACETS, verbose=False)
    facets = {f"t{t}/{name}": int(s.A.shape[0]) for t, shapes in ref.timestep_shapes.items() for name, s in shapes.items()}
    print(f"    {len(facets)} regions, facet counts {sorted(facets.values())}")

    print("Consistency checks...", flush=True)
    _check_coverage_matches_scores(ref)
    _check_tube_matches_pipeline(ref)

    print("1. Region excess...", flush=True)
    region = region_excess(ref.timestep_shapes)

    print("2. Over-coverage...", flush=True)
    coverage = over_coverage(ref)

    print("3. Tube volume...", flush=True)
    tube = {"reference": {"volume": tube_volume(ref.slabs), "rows": int(sum(s.constraints.shape[0] for s in ref.slabs))}}
    for m in M_VALUES:
        slabs = _tube_for_m(ref, m)
        tube[str(m)] = {"volume": tube_volume(slabs), "rows": int(sum(s.constraints.shape[0] for s in slabs))}

    results = {
        "config": {"M_VALUES": M_VALUES, "GRID_RES": GRID_RES, "N_FRESH_PER_MODE": N_FRESH_PER_MODE},
        "facet_counts": facets, "region": region, "coverage": coverage, "tube": tube,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "results.json", "w") as f:
        json.dump({**results, "region": {str(m): v for m, v in region.items()}}, f, indent=2)

    print_table(results)
    plot_summary(results, OUTPUT_DIR / "simplification_vs_m.png")
    plot_overlay(ref.timestep_shapes, OUTPUT_DIR / "simplification_overlay.png")
    print(f"\nwrote {OUTPUT_DIR} (results.json, simplification_vs_m.png, simplification_overlay.png) "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

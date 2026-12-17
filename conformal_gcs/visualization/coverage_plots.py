"""Path-coverage-vs-n_O figure shared by the open-loop (`examples/toy_example/run_path_coverage_experiment.py`) and the
closed-loop (`examples/recursive/run_path_coverage_cl.py`) sweeps, so both figures read the same way.

Plotted per calibration arm and n_O: the collision-free fraction of the executions of the RETURNED plans, with a 95 %
Wilson interval over the executions; `n` at every point is the number of returned plans. An arm without any returned
plan at an n_O has no point and is marked "no plan". The two sweeps differ only in what one execution is:
  open loop    one planned trajectory per trial, checked against J realizations of the agents (J executions per plan);
  closed loop  one execution per held-out scene (the plan is recomputed in every scene).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from . import palette as pal


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95 % Wilson score interval of the proportion k / n ((0, 0) for n = 0)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0.0), min(c + h, 1.0)


def plot_path_coverage_vs_k(
    counts: Dict[str, Dict[int, Tuple[int, int, int]]],
    output_path: Path,
    *,
    target: float,
    note: str,
    arms: Sequence[str],
    intervals: bool = True,
    title: str = r"Path Coverage across $n_O$ (returned plans)",
    ylim_low: float | None = None,
    figsize: Tuple[float, float] = (7.5, 5),
) -> None:
    """`counts[arm][k] = (collision_free_executions, executions, returned_plans)`. `note` is the second line of the
    x label, saying what one execution is and how many plans were attempted per n_O. `arms` in legend order; the
    target line is inserted where `palette.ARM_LEGEND_ORDER` has it (before the fully split Bonferroni arm).
    `intervals=False`: no Wilson interval (the open-loop sweep, whose J realizations of one plan are not independent
    across calibration draws, so an interval over executions would be over-confident). `ylim_low` fixes the lower
    y limit (two figures placed next to each other then share the axis); default: below the lowest interval."""
    ks = sorted({k for per_k in counts.values() for k in per_k})
    fig, ax = plt.subplots(figsize=figsize)
    lowest = target
    shift = {arm: 2.0 ** ((i - (len(arms) - 1) / 2) * 0.07) for i, arm in enumerate(arms)}  # keeps points apart
    target_drawn = False
    for i_arm, arm in enumerate(arms):
        if arm in ("bonferroni_kt", "bonferroni_kp") and not target_drawn:
            ax.axhline(target, color=pal.REFERENCE_LINE, ls="--", lw=1, label=pal.ARM_LABELS["target"])
            target_drawn = True
        color = pal.ARM_COLORS[arm]
        xs, cov, lo, hi = [], [], [], []
        for k in ks:
            free, executions, returned = counts[arm].get(k, (0, 0, 0))
            if not returned:
                ax.text(k * shift[arm], 0.02, f"{pal.ARM_LABELS[arm]}: no plan", color=color, fontsize=7,
                        ha="center", va="bottom", transform=ax.get_xaxis_transform(), rotation=90)
                continue
            c = free / executions
            a, b = wilson(free, executions) if intervals else (c, c)
            xs.append(k * shift[arm])
            cov.append(c)
            lo.append(max(c - a, 0.0))  # clamp float round-off (the Wilson bound at p = 1 can be 1 - 1e-16)
            hi.append(max(b - c, 0.0))
            lowest = min(lowest, a)
            ax.annotate(f"n={returned}", (k * shift[arm], c), textcoords="offset points", xytext=(0, 6 + 10 * i_arm),
                        ha="center", fontsize=7, color=color)  # staggered per arm so the labels never overlap
        if xs and intervals:
            ax.errorbar(xs, cov, yerr=[lo, hi], fmt=pal.arm_fmt(arm), capsize=3, color=color,
                        label=pal.ARM_LABELS[arm])
        elif xs:
            ax.plot(xs, cov, pal.arm_fmt(arm), color=color, label=pal.ARM_LABELS[arm])
    if not target_drawn:
        ax.axhline(target, color=pal.REFERENCE_LINE, ls="--", lw=1, label=pal.ARM_LABELS["target"])
    ax.set_ylim(max(0.0, lowest - 0.06) if ylim_low is None else ylim_low, 1.1)
    ax.set_xscale("log", base=2)
    ax.set_xlim(ks[0] / 1.3, ks[-1] * 1.3)  # room for the shifted points and "no plan" labels at both ends
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel(r"$n_O$ (number of agents)" + "\n" + note)
    ax.set_ylabel("collision-free fraction of executions\n(95% Wilson interval)" if intervals else
                  "empirical path coverage\n(mean over the returned plans)")
    if title:
        ax.set_title(title)
    # legend in the order of `arms` with the target line before the fully split arm (matplotlib would list it first)
    handles = dict(zip(*reversed(ax.get_legend_handles_labels())))
    order = [pal.ARM_LABELS[a] for a in arms]
    i_split = next((i for i, a in enumerate(arms) if a in ("bonferroni_kt", "bonferroni_kp")), len(arms))
    order.insert(i_split, pal.ARM_LABELS["target"])
    order = [label for label in order if label in handles]
    ax.legend([handles[label] for label in order], order, frameon=False, fontsize=8, loc="lower left",
              bbox_to_anchor=(0.0, 0.12))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

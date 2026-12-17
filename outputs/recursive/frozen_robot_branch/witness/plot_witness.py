"""Thesis figure: frozen robot, problem P_1 with the door open. Rover tube cross-sections, the grid witness
(clearance 0.15) and the restricted GCS trajectory through its 35 cells, at six times of the planner clock t' = t - tau_1.
Usage (repo root): python plot_witness.py <scratch dir with gridpath.npz, witness_gcs.npz> <out dir>"""
import pickle, sys, importlib, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D
sys.path.insert(0, ".")
from conformal_gcs import geometry
from conformal_gcs.recursive import polytopes as pt
from examples.recursive import base

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
name, S = "frozen_robot_branch", 1
importlib.import_module(f"examples.recursive.generated.{name}")
task = base.get_example(name).task
snap = {s.s: s for s in pickle.load(open(f"outputs/recursive/{name}/scenes/scene_01.pkl", "rb"))["closed"].snapshots}[S]
tau = float(task.tau[S])
pieces = [pt.shift_time(C, tau) for k in sorted(snap.obstacle) if k >= S for C in snap.obstacle[k]]
grid = np.load(SRC / "gridpath.npz")["xyt"]
gcs = np.load(SRC / "witness_gcs.npz")
traj = gcs["xyt"]

# palette (validated: blue/orange pass CVD; orange < 3:1 on white -> distinct line styles + legend)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, WALL, TUBE, TUBE_EDGE, GRIDLINE = "#191919", "#666666", "#666666", "#d9d9d9", "#9c9c9c", "#e7e7e7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "serif", "mathtext.fontset": "cm"})

def tube_slices(t):
    out = []
    for C in pieces:
        sl = geometry.slice_hrep_at_t(C, t)
        if sl is None:
            continue
        A, b = sl
        c = geometry.chebyshev_center(A, b)
        if c is None:
            continue
        V = geometry.polytope_vertices(A, b, c)
        if V is None or len(V) < 3:
            continue
        ctr = V.mean(0)
        V = V[np.argsort(np.arctan2(V[:, 1] - ctr[1], V[:, 0] - ctr[0]))]
        out.append(V)
    return out

def pos(xyt, t):
    return np.array([np.interp(t, xyt[:, 2], xyt[:, d]) for d in range(2)])

times = [3.0, 5.8, 8.0, 10.5, 11.6, 16.0]
fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.6), sharex=True, sharey=True)
for ax, t in zip(axes.flat, times):
    ax.set_facecolor("white")
    for V in tube_slices(t):
        ax.add_patch(Polygon(V, closed=True, facecolor=TUBE, edgecolor=TUBE_EDGE, lw=0.5, zorder=1))
    for lo, hi in task.walls:
        ax.add_patch(Rectangle(lo, hi[0] - lo[0], hi[1] - lo[1], facecolor=WALL, edgecolor="none", zorder=2))
    for lo, hi in task.door_boxes:
        ax.add_patch(Rectangle(lo, hi[0] - lo[0], hi[1] - lo[1], facecolor="none", edgecolor=WALL,
                               lw=0.8, ls=(0, (2, 1.5)), zorder=2))
    for xyt, col, ls in ((grid, BLUE, (0, (3, 1.5))), (traj, ORANGE, "-")):
        ax.plot(xyt[:, 0], xyt[:, 1], color=col, lw=0.8, ls=ls, alpha=0.25, zorder=3)
        done = xyt[xyt[:, 2] <= t]
        ax.plot(done[:, 0], done[:, 1], color=col, lw=2, ls=ls, zorder=4, solid_capstyle="round")
        p = pos(xyt, t)
        ax.plot(*p, "o", ms=6, color=col, mec="white", mew=1.2, zorder=5)
    ax.plot(*snap.robot_pos, "o", ms=4, mfc="white", mec=INK, mew=0.8, zorder=6)
    ax.plot(*task.goal, "*", ms=8, color=INK, zorder=6)
    ax.set_title(f"$t' = {t:g}$ s", color=INK, fontsize=9, pad=3)
    ax.set_xlim(0, 20); ax.set_ylim(0, 20); ax.set_aspect("equal")
    ax.set_xticks([0, 5, 10, 15, 20]); ax.set_yticks([0, 5, 10, 15, 20])
    ax.grid(color=GRIDLINE, lw=0.4, zorder=0)
    ax.tick_params(length=2)
for ax in axes[1]:
    ax.set_xlabel("$x$")
for ax in axes[:, 0]:
    ax.set_ylabel("$y$")
handles = [
    Line2D([], [], color=BLUE, lw=2, ls=(0, (3, 1.5)), label="grid witness (clearance 0.15)"),
    Line2D([], [], color=ORANGE, lw=2, label="restricted GCS trajectory (35 cells)"),
    Rectangle((0, 0), 1, 1, facecolor=TUBE, edgecolor=TUBE_EDGE, lw=0.5, label="rover tube at $t'$"),
    Rectangle((0, 0), 1, 1, facecolor=WALL, label="walls"),
    Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=WALL, ls=(0, (2, 1.5)), label="door (open)"),
    Line2D([], [], marker="o", ls="none", ms=4, mfc="white", mec=INK, label="start"),
    Line2D([], [], marker="*", ls="none", ms=8, color=INK, label="target"),
]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0),
           handlelength=2.4, columnspacing=1.2, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=1.6, w_pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"witness_step1_door_open.{ext}", dpi=250, bbox_inches="tight")
shutil.copy(SRC / "gridpath.npz", OUT / "gridpath.npz")
shutil.copy(SRC / "witness_gcs.npz", OUT / "witness_gcs.npz")
shutil.copy(__file__, OUT / "plot_witness.py")
print("saved to", OUT, "| GCS cost", float(gcs["cost"]), "| arrival at goal t' ~",
      float(traj[np.argmax(np.hypot(*(traj[:, :2] - task.goal).T) < 1e-3), 2]))

"""Renders docs/color_scheme.png (and docs/color_scheme_cvd.png: the same figure under simulated colour-vision
deficiency) from the constants in conformal_gcs/visualization/palette.py, so the preview can never drift from the code.

    python docs/make_color_scheme_preview.py [output.png]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from PIL import Image

from conformal_gcs.visualization import palette as pal

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "color_scheme.png"
OI = pal.OKABE_ITO
OBST_CMAP, KEY_CMAP = pal.tube_cmap("obstacle"), pal.tube_cmap("key")

fig = plt.figure(figsize=(17, 11.5), facecolor="white")
gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1, 1], height_ratios=[1.3, 1], hspace=0.5, wspace=0.3)

# ============================ scene ===============================================
ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.set_aspect("equal")
ax.set_title("Scene objects (2D)", loc="left", fontweight="bold")
for k, (x, y, w) in enumerate([(2.0, 5.5, 1.1), (3.1, 5.8, 1.3), (4.4, 6.0, 1.5)]):
    ax.add_patch(Rectangle((x, y), w, 1.0, facecolor=OBST_CMAP((k + 1) / 4), edgecolor="none", alpha=0.6, lw=0))
ax.add_patch(Rectangle((1.0, 5.4), 1.0, 1.0, facecolor=pal.OBSTACLE, edgecolor="black", alpha=0.95, lw=1.5))
ax.text(1.5, 5.9, "O1", ha="center", va="center", fontsize=9, color="black", fontweight="bold")
ax.add_patch(Circle((7.8, 6.4), 0.85, facecolor=OBST_CMAP(0.7), edgecolor="none", alpha=0.35, lw=0))
ax.add_patch(Circle((7.8, 6.4), 0.45, facecolor=pal.OBSTACLE, edgecolor="black", alpha=0.95, lw=1.5))
ax.text(7.8, 6.4, "O2", ha="center", va="center", fontsize=8, color="black", fontweight="bold")
ax.add_patch(Rectangle((0.3, 3.55), 3.9, 0.35, facecolor=pal.WALL, edgecolor="black", alpha=0.95))
ax.add_patch(Rectangle((6.4, 3.55), 3.3, 0.35, facecolor=pal.WALL, edgecolor="black", alpha=0.95))
# doors: D1 (matches K1) closed = filled; D2 (matches K2) open = outline only, same colour
ax.add_patch(Rectangle((4.2, 3.45), 0.8, 0.55, facecolor=pal.DOOR, edgecolor=pal.DOOR_EDGE, lw=2.0))
ax.add_patch(Rectangle((5.6, 3.45), 0.8, 0.55, facecolor="none", edgecolor=pal.DOOR_EDGE, ls="-", lw=2.0))
ax.text(4.6, 3.725, "D1", ha="center", va="center", fontsize=8, fontweight="bold", color="black")
ax.text(6.0, 3.725, "D2", ha="center", va="center", fontsize=8, fontweight="bold", color="black")
for k, (x, w) in enumerate([(2.5, 0.9), (3.4, 1.0), (4.4, 1.1)]):
    ax.add_patch(Rectangle((x, 1.3), w, 1.0, facecolor=KEY_CMAP((k + 1) / 4), edgecolor="none", lw=0, alpha=0.7))
for (cx, cy, n) in [(1.8, 1.8, "K1"), (8.1, 1.8, "K2")]:
    ax.add_patch(Rectangle((cx - 0.7, cy - 0.55), 1.4, 1.1, facecolor=pal.KEY, alpha=0.25, edgecolor="dimgray"))
    ax.plot([cx], [cy], "D", mfc=pal.KEY, mec="black", ms=19, mew=1.2)
    ax.text(cx, cy, n, ha="center", va="center", fontsize=7, fontweight="bold", color="black")
t = np.linspace(0, 1, 60)
x1 = 0.8 + 3.0 * t; y1 = 0.7 + np.sin(2.4 * t) + 2.4 * t
ax.plot(x1, y1, color=pal.ROBOT, lw=2.6)
ax.plot(x1[-1], y1[-1], "o", color=pal.ROBOT, mec="k", ms=9)
ax.plot([x1[-1], 5.0, 6.6, 7.8], [y1[-1], 4.6, 3.1, 1.2], color=pal.ROBOT, lw=1.6, ls="--")
ax.plot([4.8, 5.6, 6.5], [5.0, 5.0, 4.6], color=pal.ROBOT, ls=":", lw=2, marker="x", ms=6)
ax.text(5.6, 5.25, "placeholder\n(infeasible)", ha="center", fontsize=7, color=pal.ROBOT)
ax.plot([0.7], [0.55], "*", color=pal.START, ms=16)
ax.plot([5.3], [7.4], "*", mfc=pal.GOAL, mec="black", ms=18, mew=1.2)
ax.text(0.7, 0.15, "start", ha="center", fontsize=8)
ax.text(5.3, 7.75, "goal", ha="center", fontsize=8)
ax.set_xticks([]); ax.set_yticks([])
ax.legend(handles=[
    Line2D([], [], color=pal.ROBOT, lw=2.6, marker="o", mec="k", label="robot (executed)"),
    Line2D([], [], color=pal.ROBOT, lw=1.6, ls="--", label="robot (current plan)"),
    Patch(facecolor=pal.OBSTACLE, edgecolor="black", label="obstacle"),
    Patch(facecolor=pal.KEY, edgecolor="black", label="key"),
    Patch(facecolor=pal.DOOR, edgecolor=pal.DOOR_EDGE, lw=2.0, label="door closed"),
    Patch(facecolor="none", edgecolor=pal.DOOR_EDGE, lw=2.0, label="door open"),
    Patch(facecolor=pal.WALL, label="wall"),
    Line2D([], [], marker="*", color=pal.START, mec="k", ls="", ms=12, label="start"),
    Line2D([], [], marker="*", color=pal.GOAL, mec="k", ls="", ms=12, label="goal"),
], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=8, frameon=False)
for j, (cm, nm) in enumerate([(OBST_CMAP, "obstacle tube"), (KEY_CMAP, "key tube")]):  # slim gradient bars
    yb = -0.275 - 0.075 * j
    bar = ax.inset_axes([0.22, yb, 0.62, 0.035])
    bar.imshow(np.linspace(0, 1, 256)[None, :], cmap=cm, aspect="auto"); bar.axis("off")
    ax.text(0.19, yb + 0.0175, nm, transform=ax.transAxes, ha="right", va="center", fontsize=8)
ax.text(0.22, -0.275 - 0.075 * 2 + 0.03, "t = 0", transform=ax.transAxes, fontsize=7, va="top")
ax.text(0.84, -0.275 - 0.075 * 2 + 0.03, "t = T (darker = later)", transform=ax.transAxes, fontsize=7, va="top", ha="right")

# ============================ colour per object class ===============================
ax = fig.add_subplot(gs[0, 1]); ax.axis("off")
ax.set_title("Color per object class", loc="left", fontweight="bold")
def grad(cmap, n=4): return [cmap(x) for x in np.linspace(0, 1, n)]
rows = [("robot / trajectory", [pal.ROBOT], pal.ROBOT),
        ("key", [pal.KEY], pal.KEY),
        ("obstacle", [pal.OBSTACLE], pal.OBSTACLE),
        ("obstacle tube", grad(OBST_CMAP), " > ".join(c.upper() for c in pal.OBSTACLE_TUBE_STOPS)),
        ("key tube", grad(KEY_CMAP), " > ".join(c.upper() for c in pal.KEY_TUBE_STOPS)),
        ("door: fill > frame (open: frame only)", [pal.DOOR, pal.DOOR_EDGE], f"{pal.DOOR} > {pal.DOOR_EDGE}"),
        ("goal", [pal.GOAL], pal.GOAL),
        ("start", [pal.START], pal.START),
        ("wall", [pal.WALL], pal.WALL),
        ("obstacle tube: grey EXEMPTION", [pal.TUBE_GREY], pal.TUBE_GREY)]  # partition figures, fork presentation 1-3
for i, (n, cols, hx) in enumerate(rows):
    y = 1 - (i + 1) * 0.095
    w = 0.16 / len(cols)
    for j, c in enumerate(cols):
        ax.add_patch(Rectangle((j * w, y), w, 0.075, fc=c, ec="black", lw=0.6, transform=ax.transAxes))
    ax.text(0.2, y + 0.052, n, va="center", fontsize=10, fontweight="bold", transform=ax.transAxes)
    ax.text(0.2, y + 0.014, hx.upper() if ">" not in hx else hx.upper(), va="center", fontsize=8,
            family="monospace", color="#333", transform=ax.transAxes)

# ============================ right column: free cells / branches ===================
sub = gs[:, 2].subgridspec(2, 1, height_ratios=[1.5, 1.3], hspace=0.35)

ax = fig.add_subplot(sub[0]); ax.set_title("Free cells", loc="left", fontweight="bold")
# drawn exactly as free_space_debug.py: fill alpha 0.5, edgecolor black (so the edge is only 50% black), lw 0.6, bold id
for i in range(8):
    r, c = divmod(i, 4)
    ax.add_patch(Rectangle((c * 1.05, 1.1 - r * 1.05), 1.0, 1.0, facecolor=pal.FREE_CELL_PALETTE[i], edgecolor="black",
                           alpha=0.5, lw=0.6))
    ax.text(c * 1.05 + 0.5, 1.1 - r * 1.05 + 0.5, str(i), ha="center", va="center", fontsize=8, fontweight="bold")
ax.set_xlim(-0.05, 4.25); ax.set_ylim(-0.05, 2.2); ax.set_aspect("equal"); ax.axis("off")

ax = fig.add_subplot(sub[1]); ax.set_title("Branches of one agent", loc="left", fontweight="bold")
rng = np.random.default_rng(1)
for a_i, c in enumerate(pal.AGENT_COLORS):
    for m, mk in enumerate(pal.BRANCH_MARKERS[:3]):
        x = np.arange(5) + 0.12 * m
        ax.plot(x, 6.0 + 1.6 * a_i + 0.25 * m + 0.25 * rng.standard_normal(5), mk, color=c, mec="k", ms=7)
handles = [Line2D([], [], marker=mk, ls="", mfc="none", mec="black", ms=7, label=f"branch: {n}")
           for n, mk in zip(["left", "straight", "right"], pal.BRANCH_MARKERS)]
handles += [Patch(facecolor=c, edgecolor="black", label=an) for an, c in zip(["agent 1", "agent 2"], pal.AGENT_COLORS)]
ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper left", ncol=2); ax.set_ylim(5.0, 10.0)
ax.set_xlabel("test scene", fontsize=8); ax.tick_params(labelsize=8)

# ============================ plot series: method arms ============================
ax = fig.add_subplot(gs[1, 0])
ax.set_title("Plot series: method arms", loc="left", fontweight="bold")
ks = np.arange(1, 9)
curves = {"joint": 0.955 - 0.002 * ks, "bonferroni": 0.975 - 0.001 * ks, "naive": 0.95 - 0.135 * (1 - 0.82 ** ks),
          "bonferroni_kt": 0.99 - 0.0008 * ks}
names = {"joint": "joint", "bonferroni": "Bonferroni", "naive": "naive", "bonferroni_kt": "Bonferroni K*T"}
for arm, cov in curves.items():
    ax.errorbar(ks, cov, yerr=0.012, fmt=pal.arm_fmt(arm), color=pal.ARM_COLORS[arm], capsize=3, label=names[arm])
ax.axhline(0.95, color="k", ls="--", lw=1, label="target 1 - delta")
ax.axhline(0.9, color="k", ls=":", lw=1.2, label="floor")
ax.set_xlabel("K"); ax.set_ylabel("coverage"); ax.legend(fontsize=8, ncol=2, loc="lower left")

# ============================ plot series: open vs closed =========================
ax = fig.add_subplot(gs[1, 1])
ax.set_title("Plot series: open vs closed loop", loc="left", fontweight="bold")
xs = np.arange(1, 7)
ax.plot(xs, 0.6 + 0.05 * xs, "-o", color=pal.LOOP_OPEN, label="open: returned")
ax.plot(xs, 0.58 + 0.05 * xs, "--s", color=pal.LOOP_OPEN, label="open: reached goal")
ax.plot(xs, 0.85 + 0.01 * xs, "-o", color=pal.LOOP_CLOSED, label="closed: returned")
ax.plot(xs, 0.82 + 0.01 * xs, "--s", color=pal.LOOP_CLOSED, label="closed: reached goal")
ax.axhline(0.95, color="k", ls="--", lw=1, label="1 - delta")
ax.legend(fontsize=8, loc="lower right"); ax.set_xlabel("step")

fig.suptitle("Repo Color Scheme", fontsize=17, fontweight="bold", y=0.985)
fig.text(0.5, 0.945, "Okabe-Ito", fontsize=12, ha="center", color="#555555")
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=140, facecolor="white", bbox_inches="tight")
plt.close(fig)

# ---- the same figure under simulated colour-vision deficiency (Machado et al. 2009, severity 1) ----
M = {
    "Normal vision": None,
    "Deuteranopia (no green cones)": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "Protanopia (no red cones)": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "Tritanopia (no blue cones)": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}
img = np.asarray(Image.open(OUT).convert("RGB")).astype(float) / 255
lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
fig2, axes = plt.subplots(2, 2, figsize=(21, 14.5), facecolor="white")
for a, (name, m) in zip(axes.ravel(), M.items()):
    if m is None:
        s = img
    else:
        s = np.clip(lin @ m.T, 0, 1)
        s = np.where(s <= 0.0031308, s * 12.92, 1.055 * s ** (1 / 2.4) - 0.055)
    a.imshow(np.clip(s, 0, 1)); a.set_title(name, fontweight="bold", fontsize=14); a.axis("off")
fig2.tight_layout()
fig2.savefig(OUT.with_name(OUT.stem + "_cvd.png"), dpi=100, facecolor="white")
print(OUT)

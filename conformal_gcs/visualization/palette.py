"""The repo's colour scheme, used by every figure, animation and plot.

Based on Okabe-Ito (colour-blind safe). Rules: one colour per object class; instances differ by label, never by hue;
open doors are drawn as outline only; prediction tubes are a gradient that darkens with lead time (obstacle:
vermillion -> indigo, key: yellow -> teal); series told apart by colour also get a marker and line style. Exception:
the partition figures and fork presentation images 1-3 draw the obstacle tube in grey (`TUBE_GREY`).
matplotlib is imported only when needed.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------- the Okabe-Ito set
OKABE_ITO: Dict[str, str] = {
    "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
    "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000",
}

# ----------------------------------------------------------------------------- object classes (one colour each)
ROBOT = OKABE_ITO["blue"]            # executed trajectory (solid), current plan (dashed), placeholder (dotted)
KEY = OKABE_ITO["yellow"]            # every key, labelled K1, K2, ...
KEY_EDGE = "#958D29"                 # darker shade of KEY: pickup-zone outline, trail of a key agent
OBSTACLE = OKABE_ITO["vermillion"]   # every obstacle, labelled O1, O2, ...
DOOR = OKABE_ITO["sky"]              # closed door: filled with DOOR ...
DOOR_EDGE = "#3D85B2"                # ... and framed with DOOR_EDGE; open door: DOOR_EDGE outline only, no fill
GOAL = OKABE_ITO["orange"]
START = OKABE_ITO["black"]
WALL = "#8C8C8C"

# ----------------------------------------------------------------------------- prediction tubes (gradient, no frame)
OBSTACLE_TUBE_STOPS: Tuple[str, ...] = (OBSTACLE, "#B5467F", "#7A3E9D", "#3B2A85")  # vermillion -> magenta -> indigo
KEY_TUBE_STOPS: Tuple[str, ...] = (KEY, OKABE_ITO["green"], "#0B3C49")  # yellow -> bluish green -> deep teal
TUBE_STOPS: Dict[str, Tuple[str, ...]] = {"obstacle": OBSTACLE_TUBE_STOPS, "key": KEY_TUBE_STOPS}


def _rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def tube_rgb255(kind: str, fracs) -> np.ndarray:
    """(n, 3) RGB values in 0..255 along the gradient of `kind` ("obstacle" | "key") at `fracs` in [0, 1] (0 = now /
    shortest lead time, 1 = end of the horizon). Piecewise linear between equally spaced stops."""
    stops = np.array([_rgb(c) for c in TUBE_STOPS[kind]])
    f = np.clip(np.atleast_1d(np.asarray(fracs, dtype=float)), 0.0, 1.0)
    xs = np.linspace(0.0, 1.0, len(stops))
    return np.stack([np.interp(f, xs, stops[:, ch]) for ch in range(3)], axis=1)


def tube_hex(kind: str, frac: float) -> str:
    r, g, b = (int(round(v)) for v in tube_rgb255(kind, frac)[0])
    return f"#{r:02x}{g:02x}{b:02x}"


def tube_cmap(kind: str):
    """The gradient of `kind` as a matplotlib colormap."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(f"{kind}_tube", list(TUBE_STOPS[kind]))


# ----------------------------------------------------------------------------- spacetime-slab modes -> class
def slab_class(mode: str) -> str:
    """Which object class a `SpacetimeSlab.mode` belongs to:
    "door" | "key" (the certain, eroded key region) | "key_tube" (the key's uncertainty region) | "wall" |
    "obstacle_tube" (everything else: the obstacle prediction tubes, hand-built "static" ones included)."""
    if mode == "door" or mode.startswith("door_"):
        return "door"
    if mode in ("key", "key_a", "key_b"):
        return "key"
    if mode == "key_uncertainty" or (mode.startswith("key_") and mode.endswith("_uncertainty")):
        return "key_tube"
    if mode == "wall":
        return "wall"
    return "obstacle_tube"


def tube_kind_of(mode: str) -> str:
    """"key" for the key's uncertainty tube, "obstacle" for every other (tube-like) slab."""
    return "key" if slab_class(mode) == "key_tube" else "obstacle"


# ----------------------------------------------------------------------------- free cells
# Free-space cells are arbitrary partitions of the field: multi-colour, cycled by cell index. Always drawn with the
# cell id written on them (2D) so neighbours sharing a colour can still be told apart.
FREE_CELL_PALETTE: List[str] = [
    OKABE_ITO["sky"], OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["purple"],
    OKABE_ITO["yellow"], OKABE_ITO["vermillion"], OKABE_ITO["blue"], "#999999",
]

# ----------------------------------------------------------------------------- agents and their branches
# Each agent has one colour; its branches (left / straight / right / ...) share it and differ by marker.
AGENT_COLORS: List[str] = [OKABE_ITO["purple"], OKABE_ITO["orange"]]
BRANCH_MARKERS: List[str] = ["o", "s", "^", "D"]

# ----------------------------------------------------------------------------- several robots (rare): same colour
EXTRA_ROBOT_LINESTYLES: List[str] = ["--", "-.", ":"]          # matplotlib
EXTRA_ROBOT_DASHES: List[str] = ["dash", "dashdot", "dot"]     # plotly
EXTRA_ROBOT_MARKERS: List[str] = ["s", "^", "D"]

# ----------------------------------------------------------------------------- plot series
LOOP_OPEN = "#5BA300"     # open-loop series (strong yellow-green)
LOOP_CLOSED = "#00A6B2"   # closed-loop series (blue-green / teal)

# Calibration strategies ("arms") of the coverage experiments: colour + marker + line style each.
ARM_COLORS: Dict[str, str] = {
    "joint": OKABE_ITO["blue"], "bonferroni": OKABE_ITO["orange"], "naive": OKABE_ITO["vermillion"],
    "bonferroni_kt": OKABE_ITO["purple"],
}
ARM_MARKERS: Dict[str, str] = {"joint": "o", "bonferroni": "^", "naive": "s", "bonferroni_kt": "v"}
ARM_LINESTYLES: Dict[str, str] = {"joint": "-", "bonferroni": "--", "naive": "-.", "bonferroni_kt": ":"}
# Legend names of the arms (open-loop coverage plots), and the order the legends list them in; "target" is the
# 1 - delta reference line, listed between the three per-obstacle arms and the fully split Bonferroni arm.
ARM_LABELS: Dict[str, str] = {  # the names used in the thesis
    "joint": "joint", "bonferroni": "Bonferroni over agents", "naive": "naive",
    "bonferroni_kt": "Bonferroni over agents and anchors", "target": "target",
}
ARM_LEGEND_ORDER: List[str] = ["joint", "bonferroni", "naive", "target", "bonferroni_kt"]
for _alias, _arm in {"bonferroni_kp": "bonferroni_kt"}.items():  # the recursive experiments' name for the same arm
    ARM_COLORS[_alias], ARM_MARKERS[_alias], ARM_LINESTYLES[_alias] = (
        ARM_COLORS[_arm], ARM_MARKERS[_arm], ARM_LINESTYLES[_arm])
# closed loop: the fully split arm splits over (agent, pair (k, s)) instead of (agent, anchor)
ARM_LABELS["bonferroni_kp"] = "Bonferroni over agents and pairs"


def arm_fmt(arm: str) -> str:
    """matplotlib `fmt` string (line style + marker) of an arm, e.g. "--^"."""
    return ARM_LINESTYLES[arm] + ARM_MARKERS[arm]


# ----------------------------------------------------------------------------- neutral / auxiliary categories
DATA = "#666666"          # calibration data points
TUBE_GREY = "#B3B3B3"  # grey obstacle tube (partition figures, presentation images 1-3)
TUBE_GREY_EDGE = "#5E5E5E"  # the solid, darker grey outline of the grey tube (partition figures, presentation 1-3)
REFERENCE_LINE = "#000000"  # target 1 - delta, reference values, floors: thin black, dashed / dotted
ALERT_TEXT = "#000000"    # warnings and event labels inside figures: black bold text on a white box


# ----------------------------------------------------------------------------- matplotlib defaults
def apply_matplotlib_defaults() -> None:
    """Make matplotlib's default colour cycle the Okabe-Ito order (for plots that do not set a colour themselves)."""
    import matplotlib as mpl
    from cycler import cycler
    o = OKABE_ITO
    mpl.rcParams["axes.prop_cycle"] = cycler(color=[o["blue"], o["orange"], o["green"], o["vermillion"], o["sky"],
                                                    o["purple"], o["yellow"], o["black"]])

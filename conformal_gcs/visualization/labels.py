"""Shared figure text: example titles, robot legend names, axis labels.

Units: positions are in the field's abstract length unit (the field is 20 units wide; the stats boxes say "units"),
not metres, so the x / y axes carry no unit. Time is in seconds (speeds are units per second), so t keeps "(s)".
"""
from __future__ import annotations

X_LABEL = "x in m"
Y_LABEL = "y in m"
T_LABEL = "t in s"


def example_title(loop: str, name: str, detail: str = "") -> str:
    """Headline of every per-example figure, e.g. `example_title("open", "Key-Door")` -> "Open Loop: Key-Door-Example".
    `loop` is "open" or "closed"; `detail` (optional) is appended in parentheses."""
    head = {"open": "Open Loop", "closed": "Closed Loop"}[loop]
    out = f"{head}: {name}-Example"
    return f"{out} ({detail})" if detail else out


def robot_legend_label(label: str, n_robots: int) -> str:
    """Legend name of one robot. One robot: "robot trajectory". Several: "robot (<what tells them apart>)", e.g.
    "robot: speed_limit=12" -> "robot (speed limit=12)"."""
    if n_robots <= 1:
        return "robot trajectory"
    s = label.strip()
    if s.startswith("robot"):
        s = s[len("robot"):].lstrip(":").strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    s = s.replace("speed_limit", "speed limit")
    return f"robot ({s})" if s else "robot"


def pretty_example_name(name: str) -> str:
    """Registry name -> title name, e.g. "key_carried_early" -> "Key-Carried-Early"."""
    return "-".join(w.capitalize() for w in name.replace("-", "_").split("_") if w)

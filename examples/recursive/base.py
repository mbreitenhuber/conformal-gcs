"""Example registry for the recursive pipeline.

An example is a `RecursiveExample`: the uncontrolled agents' dynamics (`AgentSpec`, one or several), the mission
(`TaskSpec`) and the calibration/simulation budget. To add an example, create a module that builds one and register it:

    from .base import register, RecursiveExample

    @register("my_example")
    def my_example(branch_angle: float = 0.8) -> RecursiveExample: ...

then import the module in `examples/recursive/__init__.py`. Nothing else in the pipeline needs to change.

Every keyword argument of the factory is an OVERRIDE that can be set from the command line (`--set branch_angle=0.6`);
`get_example(name, **overrides)` records them in `RecursiveExample.params`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional

from conformal_region_designer.clustering import MeanShiftClustering

from conformal_gcs.config import CalibrationConfig
from conformal_gcs.recursive.dynamics import AgentSpec
from conformal_gcs.recursive.loop import TaskSpec
from conformal_gcs.recursive.predictors import ClassifierSpec


@dataclass
class RecursiveExample:
    name: str
    description: str
    task: TaskSpec
    agent: Optional[AgentSpec] = None  # one-agent examples; `agents` is the general form
    substeps: int = 10
    n_replan: int = 5  # replanning steps s = 0..R-1 (tau_0 = 0 up to tau_{R-1})
    delta: float = 0.1
    n_train: int = 400  # disjoint from calibration: fits the predictor h
    n_cal: int = 400  # split 50/50 into Dcal,1 / Dcal,2
    n_check: int = 400  # fresh scenes for the empirical check of the event E_CL
    cluster_bandwidth: float = 1.0
    allow_deferred_start: bool = False
    # skip the open loop entirely (no open-loop calibration, no open-loop planning, no comparison): for examples where
    # the open loop is already known to find nothing; outputs then show the closed loop only
    closed_loop_only: bool = False
    seed: int = 7
    agents: List[AgentSpec] = field(default_factory=list)  # one per `task.agent_roles`
    classifier: ClassifierSpec = field(default_factory=ClassifierSpec)
    params: Dict[str, object] = field(default_factory=dict)  # overrides that produced this example

    def __post_init__(self) -> None:
        if not self.agents:
            if self.agent is None:
                raise ValueError("an example needs `agent` or `agents`")
            self.agents = [self.agent]
        elif self.agent is None:
            self.agent = self.agents[0]
        if len(self.agents) != len(self.task.agent_roles):
            raise ValueError(f"{len(self.agents)} agent(s) but {len(self.task.agent_roles)} role(s)")

    @property
    def n_lookahead(self) -> int:
        """Anchors beyond the last replanning time: N = (R - 1) + lookahead."""
        return self.task.n_anchor - (self.n_replan - 1)

    def cal_cfg(self, agent_index: int = 0) -> CalibrationConfig:
        return CalibrationConfig(
            delta=self.delta, n_trajectories_per_mode=self.n_cal, n_train_per_mode=self.n_train,
            cal_split_fraction=0.5, seed=self.seed + 101 * agent_index,
            clustering=MeanShiftClustering(bandwidth=self.cluster_bandwidth),
        )

    def smoke(self) -> "RecursiveExample":
        """Tiny budget for a quick local sanity check (NOT for results)."""
        return replace(self, n_replan=2, n_train=120, n_cal=80, n_check=60)


EXAMPLES: Dict[str, Callable[..., RecursiveExample]] = {}


def register(name: str):
    def deco(factory: Callable[..., RecursiveExample]):
        EXAMPLES[name] = factory
        return factory
    return deco


def get_example(name: str, **overrides) -> RecursiveExample:
    if name not in EXAMPLES:
        raise KeyError(f"Unknown example {name!r}; available: {sorted(EXAMPLES)}")
    ex = EXAMPLES[name](**overrides)
    ex.params = dict(overrides)
    return ex


def parse_value(text: str):
    """CLI value -> int, float, bool or str."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_overrides(items: Optional[List[str]]) -> Dict[str, object]:
    """`['a=1', 'b=x']` -> `{'a': 1, 'b': 'x'}`."""
    out: Dict[str, object] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects name=value, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = parse_value(value)
    return out

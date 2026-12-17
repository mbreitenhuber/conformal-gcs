"""Fork variant of `scenario.py`'s obstacle: straight for the first coarse interval, then straight / left / right
with equal probability, held for the rest of the horizon.

- `run_fork_pipeline_option3`: forward-only propagation (Sec. 5.4.3), used by every experiment.
- `run_fork_pipeline_option1`: two-sided propagation (Remark 5.4.4), for comparison.

Both calibrate per timestep, so the split from one cluster into three needs no special treatment.
"""
from __future__ import annotations

from typing import Dict

from conformal_gcs.config import Mode, ScenarioConfig
from conformal_gcs.conformal.pipeline import (
    ForwardOnlyPipelineResult,
    MismatchedModesPipelineResult,
    run_conformal_pipeline_forward_only,
    run_conformal_pipeline_mismatched_modes,
)
from conformal_gcs.trajectory_generator import TrajectoryBatch, generate_fork_batches_from_start

from .scenario import CAL_CFG, L_BACK, L_FWD, SCENARIO

_MODES_BY_NAME: Dict[str, Mode] = {m.name: m for m in SCENARIO.modes}
SHARED_MODE = _MODES_BY_NAME["straight"]
BRANCH_MODES: Dict[str, Mode] = {
    "straight": _MODES_BY_NAME["straight"],
    "left": _MODES_BY_NAME["left"],
    "right": _MODES_BY_NAME["right"],
}


def _fork_batch_generator_from_start(scenario: ScenarioConfig, n_per_batch: int, seed: int) -> Dict[str, TrajectoryBatch]:
    """Fork batches for any `scenario` (reads its `n_future_coarse`)."""
    return generate_fork_batches_from_start(scenario, SHARED_MODE, BRANCH_MODES, n_per_batch, seed)


def run_fork_pipeline_option1(
    n_facets: int = 4, n_check_per_mode: int = 200, verbose: bool = True,
) -> MismatchedModesPipelineResult:
    """Two-sided propagation (Remark 5.4.4) on the fork dataset; same scenario and calibration sizes as option 3."""
    return run_conformal_pipeline_mismatched_modes(
        SCENARIO, CAL_CFG, L_FWD, L_BACK, n_facets=n_facets, n_check_per_mode=n_check_per_mode, verbose=verbose,
        mode_names=list(BRANCH_MODES.keys()), batch_generator=_fork_batch_generator_from_start,
    )


def run_fork_pipeline_option3(
    n_facets: int = 4, n_check_per_mode: int = 200, verbose: bool = True,
    scenario: "ScenarioConfig | None" = None,
) -> ForwardOnlyPipelineResult:
    """Forward-only propagation (Sec. 5.4.3) on the fork dataset, over the whole horizon in one pass. Pass a
    `scenario` with another `n_future_coarse` / `dt_coarse` to resolve the same horizon on a finer grid."""
    scenario = scenario if scenario is not None else SCENARIO
    return run_conformal_pipeline_forward_only(
        scenario, CAL_CFG, L_FWD, n_facets=n_facets, n_check_per_mode=n_check_per_mode, verbose=verbose,
        mode_names=list(BRANCH_MODES.keys()), batch_generator=_fork_batch_generator_from_start,
    )

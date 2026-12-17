"""Configuration dataclasses. `delta` is always the failure probability (miscoverage), never a coverage level."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Mode:
    """One of the discrete motion modes (Sec. 5.4.2)."""

    name: str
    omega: float  # nominal turn rate, rad/s. 0.0 = straight.


@dataclass
class ScenarioConfig:
    """Physical toy-example scenario: field, obstacle shape, robot start/goal."""

    field_bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    start: np.ndarray  # robot start position, shape (2,)
    goal: np.ndarray  # robot goal position, shape (2,)

    # Obstacle footprint as offsets from its centroid at heading 0. Calibration tracks the centroid only; the polygon is
    # used for rendering and for the circumradius rho of the dilation (5.24).
    obstacle_vertices_local: np.ndarray  # shape (5, 2)
    obstacle_initial_position: np.ndarray  # shape (2,)
    obstacle_initial_heading: float  # radians

    modes: List[Mode]
    speed: float  # nominal centroid speed, units/s
    heading_noise_std: float  # process noise on omega, rad/s
    speed_noise_std: float  # process noise on speed, units/s

    dt_coarse: float  # thesis's discrete timestep spacing (tau_{k+1} - tau_k)
    n_future_coarse: int  # T: number of future coarse timesteps tau = 1..T
    fine_substeps: int = 10  # fine samples per coarse interval, for estimating the
    # rate bounds (5.16)

    # Jitter of the obstacle's start pose in the CALIBRATION data only (trajectory_generator._sample_instance_pose), so
    # the context varies across samples; the deployed instance keeps the nominal pose.
    start_position_jitter_std: float = 0.0  # per-axis Gaussian std, world units
    start_heading_jitter_std: float = 0.0  # Gaussian std, radians

    # Hard speed bound (units/s): the sampled speed is clipped to [0, speed_max], so the rate bound (5.16) holds
    # almost surely. None: no clipping.
    speed_max: Optional[float] = None

    @property
    def dt_fine(self) -> float:
        return self.dt_coarse / self.fine_substeps

    @property
    def n_future_fine(self) -> int:
        return self.n_future_coarse * self.fine_substeps

    @property
    def obstacle_circumradius(self) -> float:
        """rho in (5.24): smallest ball containing the footprint at any heading."""
        return float(np.max(np.linalg.norm(self.obstacle_vertices_local, axis=1)))

    @property
    def tau_grid(self) -> np.ndarray:
        """Coarse future timestamps tau_1, ..., tau_T (time 0 = last observed point)."""
        return self.dt_coarse * np.arange(1, self.n_future_coarse + 1)


@dataclass
class CalibrationConfig:
    """Conformal calibration settings (Sec. 5.4.2)."""

    delta: float  # paper's failure probability delta in (0, 1)
    n_trajectories_per_mode: int  # split between Dcal,1 and Dcal,2 by cal_split_fraction
    n_train_per_mode: int = 200  # separate pool used only to fit the mean predictor h,
    # disjoint from Dcal,1/Dcal,2 so residuals Z = Y - h(X) aren't optimistically biased
    cal_split_fraction: float = 0.5  # fraction of each mode's trajectories going to Dcal,1
    seed: int = 0
    density_estimator: str = "kde"
    clustering: str = "meanshift"
    shape_template: str = "convexhull"

    @property
    def coverage_level(self) -> float:
        """conformal_region_designer's `delta` kwarg means target coverage (1 - paper's delta)."""
        return 1.0 - self.delta

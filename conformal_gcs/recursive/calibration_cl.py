"""Closed-loop joint calibration ((6.3), (6.4)).

Pairs P = {(k, s) : 0 <= s < R, s < k <= N - 1}: at step s the planner needs the shape at every later anchor k
(interval I_s is anchored at the observed position). Each pair is treated as one "timestep" of the open-loop
machinery ((5.7)-(5.11)), giving

    R_CL(Z) = max_{(k,s) in P} beta_{k|s} * min_m alpha_{m,k|s} f_{theta_{m,k|s}}(Z_{tau_k|s})

and one quantile C_CL on Dcal,2 for every pair. `n_replan = 1` is the open-loop design. With several agents
(`calibrate_joint`) the scores are also max-pooled across agents (5.12), so one shared C covers the joint event.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from conformal_region_designer.utils import conformalized_quantile

from ..config import CalibrationConfig
from ..conformal.calibration import CalibratedShape, TimeSeriesCalibrator, simplify_shape
from ..conformal.interval_calibration import (
    finalize_timestep_shapes,
    fit_interval_beta,
    pooled_score,
    raw_timestep_scores,
)
from .dynamics import Scenes
from .predictors import ClassifierSpec, ModeClassifierPredictor


def make_pairs(n_anchor: int, n_replan: int) -> List[Tuple[int, int]]:
    if n_replan > n_anchor - 1:
        raise ValueError(f"n_replan={n_replan} needs n_anchor >= n_replan + 1 (got n_anchor={n_anchor}).")
    return [(k, s) for s in range(n_replan) for k in range(s + 1, n_anchor)]


@dataclass
class ClosedLoopCalibration:
    predictor: ModeClassifierPredictor
    n_anchor: int
    n_replan: int
    delta: float
    pairs: List[Tuple[int, int]]
    calibrator: TimeSeriesCalibrator
    beta: np.ndarray  # (n_pairs,)
    target_score: float  # C_CL
    shapes: Dict[Tuple[int, int], Dict[str, CalibratedShape]]  # (k, s) -> simplified, offset shapes (residual frame)
    empirical_coverage: float  # P(R_CL <= C_CL) on fresh scenes
    n_facets: int

    def score(self, coarse: np.ndarray) -> np.ndarray:
        """R_CL for a batch of scenes (n, N+1, 2) -- the quantity the event E^CL is defined on."""
        Z = self.predictor.residual_matrix(coarse, self.pairs)
        R = raw_timestep_scores(self.calibrator, len(self.pairs), Z)
        return pooled_score(R, self.beta)

    def in_certified_set(self, coarse: np.ndarray) -> np.ndarray:
        """Boolean per scene: E^CL = {R_CL <= C_CL}; P(E^CL) >= 1 - delta (Thm. 6.2.2)."""
        return self.score(coarse) <= self.target_score


@dataclass
class JointCalibration:
    """One `ClosedLoopCalibration` per agent, all sharing the quantile `target_score`."""

    agents: List[ClosedLoopCalibration]
    target_score: float
    empirical_coverage: float  # P(every agent's score <= C) on fresh scenes

    @property
    def n_anchor(self) -> int:
        return self.agents[0].n_anchor

    @property
    def n_replan(self) -> int:
        return self.agents[0].n_replan

    @property
    def delta(self) -> float:
        return self.agents[0].delta

    def in_certified_set(self, coarse_list: Sequence[np.ndarray]) -> np.ndarray:
        ok = np.ones(coarse_list[0].shape[0], dtype=bool)
        for a, c in zip(self.agents, coarse_list):
            ok &= a.score(c) <= self.target_score
        return ok


@dataclass
class AgentScores:
    """Everything one agent contributes before a quantile is chosen (shared by the calibrations and the coverage
    experiments, which compare several ways of choosing the quantile)."""

    predictor: ModeClassifierPredictor
    pairs: List[Tuple[int, int]]
    calibrator: TimeSeriesCalibrator
    beta: np.ndarray
    raw_cal2: np.ndarray  # (n_cal2, P): per-pair raw scores on Dcal,2
    pooled_cal2: np.ndarray  # (n_cal2,)
    raw_check: Optional[np.ndarray] = None  # (n_check, P)
    pooled_check: Optional[np.ndarray] = None  # (n_check,)


def fit_agent_scores(
    train: Scenes, labels_train: np.ndarray, cal: Scenes, check: Optional[Scenes], n_anchor: int, n_replan: int,
    cal_cfg: CalibrationConfig, classifier: Optional[ClassifierSpec] = None, verbose: bool = False,
) -> AgentScores:
    """Fit h on `train`; shape templates and beta on Dcal,1; score Dcal,2 (and `check`). No quantile yet."""
    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    pairs = make_pairs(n_anchor, n_replan)
    P = len(pairs)
    predictor = ModeClassifierPredictor(n_anchor, n_replan, spec=classifier).fit(train.coarse, labels_train)

    n1 = int(round(cal.n * cal_cfg.cal_split_fraction))
    Z1 = predictor.residual_matrix(cal.coarse[:n1], pairs)
    Z2 = predictor.residual_matrix(cal.coarse[n1:], pairs)

    log(f"  fitting {P} per-pair shape templates (R={n_replan} replanning steps, N={n_anchor} anchors)...")
    calibrator = TimeSeriesCalibrator(P, cal_cfg)
    calibrator.fit(Z1)

    R1 = raw_timestep_scores(calibrator, P, Z1)
    beta = fit_interval_beta(R1, cal_cfg.coverage_level)
    if np.any(beta <= 0.0):
        bad = [pairs[i] for i in np.flatnonzero(beta <= 0.0)]
        raise RuntimeError(f"No usable shape for pair(s) (k, s) = {bad}: clustering found no cluster there.")
    R2 = raw_timestep_scores(calibrator, P, Z2)
    out = AgentScores(predictor, pairs, calibrator, beta, R2, pooled_score(R2, beta))
    if check is not None:
        Rc = raw_timestep_scores(calibrator, P, predictor.residual_matrix(check.coarse, pairs))
        out.raw_check, out.pooled_check = Rc, pooled_score(Rc, beta)
    return out


def finalize_agent(
    fit: AgentScores, C: float, n_anchor: int, n_replan: int, delta: float, n_facets: int,
) -> ClosedLoopCalibration:
    """Offset shapes for the quantile `C` (shared or not) and the packaged calibration."""
    P = len(fit.pairs)
    raw = finalize_timestep_shapes(fit.calibrator, C, fit.beta, P)
    shapes = {
        fit.pairs[p]: {name: simplify_shape(shape, n_facets) for name, shape in raw[p].items()} for p in range(P)
    }
    return ClosedLoopCalibration(
        predictor=fit.predictor, n_anchor=n_anchor, n_replan=n_replan, delta=delta, pairs=fit.pairs,
        calibrator=fit.calibrator, beta=fit.beta, target_score=C, shapes=shapes, empirical_coverage=float("nan"),
        n_facets=n_facets,
    )


def calibrate_closed_loop(
    train: Scenes, labels_train: np.ndarray, cal: Scenes, check: Scenes,
    n_anchor: int, n_replan: int, cal_cfg: CalibrationConfig, n_facets: int = 4,
    p_min: Optional[float] = None, verbose: bool = True, classifier: Optional[ClassifierSpec] = None,
) -> ClosedLoopCalibration:
    """Fit h on `train`; fit shape templates on Dcal,1 (first `cal_split_fraction` of `cal`), beta on Dcal,1, and the
    single quantile C on Dcal,2; check E^CL on `check`. `n_replan = 1` gives the open-loop design."""
    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    spec = classifier if classifier is not None else ClassifierSpec()
    if p_min is not None:
        spec = ClassifierSpec(spec.kind, p_min, spec.feature_noise)
    fit = fit_agent_scores(train, labels_train, cal, None, n_anchor, n_replan, cal_cfg, spec, verbose)
    C = float(np.quantile(fit.pooled_cal2, conformalized_quantile(fit.pooled_cal2.shape[0], cal_cfg.coverage_level)))
    log(f"  C = {C:.4f}  (n_cal2 = {fit.pooled_cal2.shape[0]})")
    calib = finalize_agent(fit, C, n_anchor, n_replan, cal_cfg.delta, n_facets)
    calib.empirical_coverage = float(np.mean(calib.in_certified_set(check.coarse)))
    log(f"  empirical P(E_CL) on {check.n} fresh scenes: {calib.empirical_coverage:.3f} (target {1 - cal_cfg.delta:.3f})")
    return calib


def calibrate_joint(
    trains: Sequence[Scenes], cals: Sequence[Scenes], checks: Sequence[Scenes], n_anchor: int, n_replan: int,
    cal_cfgs: Sequence[CalibrationConfig], n_facets: int = 4, verbose: bool = True,
    classifiers: Optional[Sequence[Optional[ClassifierSpec]]] = None,
) -> JointCalibration:
    """Several agents, one shared quantile on the max-pooled score (agents' scenes are paired by index; they are
    independent draws, which is all exchangeability needs)."""
    A = len(trains)
    classifiers = classifiers if classifiers is not None else [None] * A
    fits = []
    for i in range(A):
        if verbose:
            print(f"  agent {i}:", flush=True)
        fits.append(fit_agent_scores(
            trains[i], trains[i].mode, cals[i], None, n_anchor, n_replan, cal_cfgs[i], classifiers[i], verbose,
        ))
    joint_cal2 = np.maximum.reduce([f.pooled_cal2 for f in fits])
    level = cal_cfgs[0].coverage_level
    C = float(np.quantile(joint_cal2, conformalized_quantile(joint_cal2.shape[0], level)))
    if verbose:
        print(f"  shared C = {C:.4f}  (n_cal2 = {joint_cal2.shape[0]}, {A} agents)", flush=True)
    agents = [finalize_agent(f, C, n_anchor, n_replan, cal_cfgs[0].delta, n_facets) for f in fits]
    joint = JointCalibration(agents=agents, target_score=C, empirical_coverage=float("nan"))
    for a, ck in zip(agents, checks):
        a.empirical_coverage = float(np.mean(a.in_certified_set(ck.coarse)))
    joint.empirical_coverage = float(np.mean(joint.in_certified_set([c.coarse for c in checks])))
    if verbose:
        print(f"  empirical joint P(E_CL) on {checks[0].n} fresh scenes: {joint.empirical_coverage:.3f} "
              f"(target {level:.3f})", flush=True)
    return joint

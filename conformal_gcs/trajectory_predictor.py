"""Open-loop predictor h(X) = Ybar, the mean future trajectory of the training data. Mode-blind by design, so the
residuals are multi-modal (one cluster per mode), which the multi-modal calibration (Sec. 5.4.2) handles."""
from __future__ import annotations

import numpy as np


class MeanTrajectoryPredictor:
    """h(X) = Ybar, a fixed mean future trajectory independent of context."""

    def __init__(self) -> None:
        self.mean_future: np.ndarray | None = None  # shape (T, 2)

    def fit(self, Y: np.ndarray) -> "MeanTrajectoryPredictor":
        """`Y` has shape (N, T, 2): future coarse trajectories pooled across all modes."""
        self.mean_future = Y.mean(axis=0)
        return self

    def predict(self, n_samples: int = 1) -> np.ndarray:
        """Return the (constant) mean prediction, broadcast to `n_samples` rows.

        Shape (n_samples, T, 2) if n_samples > 1, else (T, 2).
        """
        if self.mean_future is None:
            raise RuntimeError("MeanTrajectoryPredictor.fit() must be called first")
        if n_samples == 1:
            return self.mean_future
        return np.broadcast_to(self.mean_future, (n_samples, *self.mean_future.shape)).copy()

    def residuals(self, Y: np.ndarray) -> np.ndarray:
        """Z = Y - h(X) for a batch Y of shape (N, T, 2)."""
        if self.mean_future is None:
            raise RuntimeError("MeanTrajectoryPredictor.fit() must be called first")
        return Y - self.mean_future[None, :, :]

    def predict_continuous(self, t: float, tau_grid: np.ndarray) -> np.ndarray:
        """Piecewise-linear interpolation of the mean prediction to time `t`."""
        if self.mean_future is None:
            raise RuntimeError("MeanTrajectoryPredictor.fit() must be called first")
        x = np.concatenate([[0.0], tau_grid])
        y = np.concatenate([self.mean_future[:1], self.mean_future], axis=0)
        # Use the first future point as a stand-in for t=0's predicted position
        # (the mean predictor has no separate "current position" output).
        return np.stack([np.interp(t, x, y[:, d]) for d in range(y.shape[1])])

"""History-conditioned predictor h(X_s) for the closed loop.

`ModeClassifierPredictor` classifies the agent's branch from its observed anchors Y_0..Y_s (one logistic regression
per step; below `p_min` the class is -1, "unrevealed") and predicts `Yhat_{k|s} = Y_s + Dbar[s][class][k - s]`,
fitted on a training set disjoint from the calibration data. `Dbar` is fitted on the classifier's own output, so
misclassifications show up as extra residual clusters and the guarantee does not need a perfect classifier. At s = 0
this is the open-loop mean predictor.

Variants (`ClassifierSpec`): `logreg` (default), `none` (never reveals the branch), `noise:<std>` (deterministic
feature noise), `pmin:<p>`.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

UNREVEALED = -1


@dataclass(frozen=True)
class ClassifierSpec:
    kind: str = "logreg"  # "logreg" | "none"
    p_min: float = 0.8
    feature_noise: float = 0.0

    @staticmethod
    def parse(text: str) -> "ClassifierSpec":
        """`logreg`, `none`, `noise:<std>`, `pmin:<p>` (noise/pmin variants are logistic regressions)."""
        text = text.strip().lower()
        if text in ("logreg", "default"):
            return ClassifierSpec()
        if text == "none":
            return ClassifierSpec(kind="none")
        if text.startswith("noise:"):
            return ClassifierSpec(feature_noise=float(text.split(":", 1)[1]))
        if text.startswith("pmin:"):
            return ClassifierSpec(p_min=float(text.split(":", 1)[1]))
        raise ValueError(f"unknown classifier {text!r}; use logreg, none, noise:<std> or pmin:<p>")


def _features(coarse: np.ndarray, s: int, noise: float = 0.0) -> np.ndarray:
    """History features at step s, shape (n, 4): displacement since t=0 and last-step displacement."""
    since_start = coarse[:, s, :] - coarse[:, 0, :]
    last_step = coarse[:, s, :] - coarse[:, s - 1, :] if s >= 1 else np.zeros_like(since_start)
    feats = np.concatenate([since_start, last_step], axis=1)
    if noise > 0.0:
        for i in range(feats.shape[0]):  # seeded by the observed history only -> deterministic per scene and step
            seed = zlib.crc32(np.round(coarse[i, : s + 1], 6).tobytes())
            feats[i] += np.random.default_rng(seed).normal(0.0, noise, size=4)
    return feats


class ModeClassifierPredictor:
    def __init__(
        self, n_anchor: int, n_replan: int, spec: Optional[ClassifierSpec] = None, reg_C: float = 10.0,
        p_min: Optional[float] = None,
    ) -> None:
        self.n_anchor = n_anchor  # N: last anchor index
        self.n_replan = n_replan  # R: replanning steps s = 0..R-1
        self.spec = spec if spec is not None else ClassifierSpec()
        if p_min is not None:
            self.spec = ClassifierSpec(self.spec.kind, p_min, self.spec.feature_noise)
        self.p_min = self.spec.p_min
        self.reg_C = reg_C
        self.clf: Dict[int, LogisticRegression] = {}
        self.dbar: Dict[Tuple[int, int], np.ndarray] = {}  # (s, class) -> (N - s, 2)

    # ------------------------------------------------------------------ fitting
    def fit(self, coarse: np.ndarray, labels: np.ndarray) -> "ModeClassifierPredictor":
        if self.spec.kind == "logreg":
            for s in range(self.n_replan):
                if s >= 1 and len(np.unique(labels)) > 1:
                    X = _features(coarse, s, self.spec.feature_noise)
                    self.clf[s] = LogisticRegression(C=self.reg_C, max_iter=500).fit(X, labels)
        for s in range(self.n_replan):
            cls = self.classify_batch(coarse, s)
            future = coarse[:, s + 1:, :] - coarse[:, s:s + 1, :]
            pooled = future[cls == UNREVEALED].mean(axis=0) if np.any(cls == UNREVEALED) else future.mean(axis=0)
            self.dbar[(s, UNREVEALED)] = pooled
            for c in np.unique(cls):
                if c != UNREVEALED:
                    self.dbar[(s, int(c))] = future[cls == c].mean(axis=0)
        return self

    # ---------------------------------------------------------------- inference
    def classify_batch(self, coarse: np.ndarray, s: int) -> np.ndarray:
        """Class per scene at step s using ONLY the observed history `coarse[:, :s + 1]`."""
        n = coarse.shape[0]
        if self.spec.kind == "none":
            return np.full(n, UNREVEALED, dtype=int)
        if s not in self.clf:
            return np.full(n, UNREVEALED, dtype=int)
        proba = self.clf[s].predict_proba(_features(coarse, s, self.spec.feature_noise))
        cls = self.clf[s].classes_[proba.argmax(axis=1)].astype(int)
        return np.where(proba.max(axis=1) >= self.p_min, cls, UNREVEALED)

    def predict_batch(self, coarse: np.ndarray, s: int) -> np.ndarray:
        """`Yhat_{k|s}` for k = s+1..N, shape (n, N - s, 2)."""
        cls = self.classify_batch(coarse, s)
        out = np.empty((coarse.shape[0], self.n_anchor - s, 2))
        for i, c in enumerate(cls):
            d = self.dbar.get((s, int(c)), self.dbar[(s, UNREVEALED)])
            out[i] = coarse[i, s] + d
        return out

    def _pad(self, history: np.ndarray, s: int) -> np.ndarray:
        padded = np.zeros((1, self.n_anchor + 1, 2))
        padded[0, :s + 1] = history
        return padded

    def predict(self, history: np.ndarray, s: int) -> np.ndarray:
        """Single scene: `history` is `(s + 1, 2)`; returns `(N - s, 2)`."""
        return self.predict_batch(self._pad(history, s), s)[0]

    def classify(self, history: np.ndarray, s: int) -> int:
        return int(self.classify_batch(self._pad(history, s), s)[0])

    # ---------------------------------------------------------------- residuals
    def residual_matrix(
        self, coarse: np.ndarray, pairs: List[Tuple[int, int]],
    ) -> np.ndarray:
        """`Z[:, p] = Y_{tau_k} - Yhat_{k|s}` for pair p = (k, s); shape (n, n_pairs, 2)."""
        by_step = {s: self.predict_batch(coarse, s) for s in {s for _, s in pairs}}
        Z = np.empty((coarse.shape[0], len(pairs), 2))
        for p, (k, s) in enumerate(pairs):
            Z[:, p, :] = coarse[:, k, :] - by_step[s][:, k - s - 1, :]
        return Z

    # ------------------------------------------------------------- diagnostics
    def accuracy_by_step(self, coarse: np.ndarray, modes: np.ndarray) -> List[Dict[str, float]]:
        """Per replanning step: fraction of scenes whose branch is revealed, and accuracy among those."""
        rows = []
        for s in range(self.n_replan):
            cls = self.classify_batch(coarse, s)  # the true modes are only used to score the classifier
            revealed = cls != UNREVEALED
            acc = float(np.mean(cls[revealed] == np.asarray(modes)[revealed])) if revealed.any() else float("nan")
            rows.append(dict(s=s, revealed=float(revealed.mean()), accuracy=acc))
        return rows

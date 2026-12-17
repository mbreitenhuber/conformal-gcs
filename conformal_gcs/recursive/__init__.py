"""Recursive (closed-loop) conformal spacetime planning -- Chapter "Recursive Planning".

The open-loop pipeline in `conformal_gcs.conformal` computes the certified uncertainty set once at t=0.
This package replans at the anchor times with fresh predictions and keeps the guarantee:

* `dynamics`       -- scene simulator for one uncontrolled agent (branching modes, bounded speed);
* `predictors`     -- history-conditioned predictor h(X_s) (mode classifier);
* `calibration_cl` -- closed-loop joint calibration over (anchor k, replanning s) pairs (Eqs. 19-20);
* `polytopes`      -- small helpers for (x, y, t) polytopes (intersection, pruning, membership);
* `certificates`   -- per-step tubes, running certificates (outer: intersect, inner: unite);
* `loop`           -- Algorithm 1 (`run_closed_loop`) and its open-loop counterpart (`run_open_loop`).

Examples live in `examples/recursive/`.
"""

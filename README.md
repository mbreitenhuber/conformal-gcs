# conformal-gcs

Code for the master's thesis *Probabilistically Safe Motion Planning in Uncertain Dynamic Environments*
(M. Breitenhuber, Automatic Control Laboratory, ETH Zurich, 2026).

A robot plans continuous-time trajectories with a spacetime graph of convex sets (GCS) for STL precedence missions
(keys, doors, targets, obstacles) whose regions are carried by uncertain agents. Multi-modal conformal prediction
yields outer certificates for obstacles and doors and inner certificates for keys and targets, so the probability of
returning a trajectory that violates the mission is at most δ. Recursive closed-loop replanning keeps this
guarantee, is recursively feasible and never increases the cost.

Results gallery: https://mbreitenhuber.github.io/conformal-gcs/

## Install

```bash
conda create -n conformal-gcs python=3.12 && conda activate conformal-gcs
pip install -r requirements.txt && pip install -e .
```

Requires licences for MOSEK (GCS relaxation) and Gurobi (cell enumeration), and `ffmpeg` for MP4 videos.

## Layout

| Path | Content | Thesis |
|---|---|---|
| `conformal_gcs/conformal/` | calibration, rate bounds, spacetime certificates | Ch. 5 |
| `conformal_gcs/planning/gcs_backend.py` | spacetime GCS planner on top of augmented-gcs | Sec. 7.1 |
| `conformal_gcs/recursive/` | closed-loop calibration, running certificates, replanning loop | Ch. 6 |
| `examples/toy_example/` | open-loop experiments | Sec. 7.2 |
| `examples/recursive/` | closed-loop experiments, Maze Sketchpad | Sec. 7.3, App. A |
| `site/` | generator of the results website | |
| `logs/` | SLURM logs of the reported runs | |
| `cluster/` | SLURM job scripts, submitted from the repo root (`sbatch cluster/run_recursive.sh <example>`) | |
| `outputs/` | results of the reported runs | |

## Reproduce

Run from the repo root; heavy runs were done on a SLURM cluster (`cluster/`). Outputs go to `outputs/`.

| Thesis | Command (`python -m ...`) |
|---|---|
| 7.2.1 design choices | `examples.toy_example.make_fork_pipeline_3d`, `compare_guarantee_options`, `compare_interval_partitioning`, `compare_partition_merging`, `compare_shape_simplification`, `compare_fork_option3_rounding` |
| 7.2.2 coverage | `examples.toy_example.run_joint_coverage_experiment`, `run_path_coverage_experiment` |
| 7.2.3–7.2.5 | `examples.toy_example.generate_datasets`, then `run_key_door`, `run_uncertain_key_room`, `run_two_key_two_door_room_joint` |
| 7.3.2 closed-loop coverage | `examples.recursive.run_coverage_cl`, `run_path_coverage_cl` |
| 7.3.3–7.3.8 | `examples.recursive.run_recursive --example <name>` with `obstacle`, `key_door`, `key_carried_deferred`, `two_keys`, `key_and_rover_sketch`, `frozen_robot`, `frozen_robot_branch` |
| Table 7.6 | `examples.recursive.replay_step` |
| App. A | `examples.recursive.sketchpad` |

`run_recursive --render-only` redraws figures from saved scenes without planning.

## Dependencies

- [conformal_region_designer](https://github.com/nandantumu/conformal_region_designer): shape templates
- [augmented-gcs](https://github.com/TSummersLab/augmented-gcs), branch `feat/dijkstra-rounding`, commit `9f5f0ee`
- Drake 1.57.0, MOSEK 11.1.2, Gurobi 13.0.3

## License

MIT, see `LICENSE`.

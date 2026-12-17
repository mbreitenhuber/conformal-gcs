#!/bin/bash
# Re-solve ONE saved closed-loop planning problem with another planner setting (see examples/recursive/replay_step.py).
# Needs the scene pickle of an earlier run: outputs/recursive/<example>/scenes/scene_XX.pkl
#   sbatch cluster/run_replay.sh frozen_robot_branch --scene 1 --step 1 --variant native
# One variant per job, all in parallel:
#   for v in baseline flow2000 native distance turning door_open; do
#       sbatch cluster/run_replay.sh frozen_robot_branch --scene 1 --step 1 --variant $v
#   done
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16000     # 64 GB, as for the full run
#SBATCH --job-name=replay
#SBATCH --output=slurm-replay-%j.out

EXAMPLE=${1:?usage: sbatch cluster/run_replay.sh <example> --scene N --step S --variant V}
shift

module load stack/2024-06 gcc/12.2.0 python/3.12.8 ffmpeg/6.0
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u -m examples.recursive.replay_step --example "$EXAMPLE" "$@"

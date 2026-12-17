#!/bin/bash
# Recursive planning: open loop vs closed loop on the same test scenes, for one example.
#   sbatch cluster/run_recursive.sh key_carried_deferred
#   sbatch cluster/run_recursive.sh two_keys            # two keys, two doors, calm and noisy key calibrated jointly
# Extra arguments are passed through, e.g.  sbatch cluster/run_recursive.sh key_carried_deferred --n-test 10
# or an example parameter:                  sbatch cluster/run_recursive.sh key_carried_deferred --set branch_angle=0.6
# Tune a new example locally first (open-loop calibration only, minutes, no planner):
#   python -m examples.recursive.run_recursive --example key_carried_deferred --reach
# Rough cost: calibration (R*N MeanShift fits) ~10-20 min, then ~1-3 min per scene and mode per replanning step
# => 20 scenes ~ 3-6 h. Tune an example first with --preview (no planning, minutes).
#SBATCH --time=120:00:00
#SBATCH --ntasks=4
#SBATCH --mem-per-cpu=16000
#SBATCH --tmp=20G               # local scratch disk for joblib (see below)
#SBATCH --job-name=recursive
#SBATCH --output=slurm-%j.out

EXAMPLE=${1:?usage: sbatch cluster/run_recursive.sh <example> [extra args]}
shift

module load stack/2024-06 gcc/12.2.0 python/3.12.8 ffmpeg/6.0
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBLIB_TEMP_FOLDER="$TMPDIR"

python -u -m examples.recursive.run_recursive --example "$EXAMPLE" "$@"
# example: key_carried_deferred
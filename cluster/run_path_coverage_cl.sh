#!/bin/bash
# Closed-loop PATH-coverage-vs-K experiment: calibrate K jointly tracked obstacles, then run the closed loop (real GCS
# solves) on held-out scenes for the naive / joint / Bonferroni thresholds and count collision-free executions.
# Heavy. Validate the pipeline first (K = 1, 1 trial, 2 scenes):
#   python -m examples.recursive.run_path_coverage_cl --validate --out outputs/recursive_path_coverage_validate
# Then one array task per (K, block); the 10 trials of every K are spread over 5 blocks of 2 trials:
#   task id = 5 * (index of K in 1 2 4 8) + block (K=1: 0-4, K=2: 5-9, K=4: 10-14, K=8: 15-19)
#   sbatch --array=0-19 cluster/run_path_coverage_cl.sh   # or one K at a time, e.g. --array=0-4 for K = 1
# and draw the figure from all finished trials:
#   python -m examples.recursive.run_path_coverage_cl --replot
# Resumable: resubmitting an array task skips the trials its file already holds.
#SBATCH --time=96:00:00
#SBATCH --ntasks=4
#SBATCH --mem-per-cpu=8000
#SBATCH --job-name=rec_pathcov
#SBATCH --output=slurm-%A_%a.out

N_BLOCKS=5
KS=(1 2 4 8)
ID=${SLURM_ARRAY_TASK_ID:?submit with --array=0-19}
K=${KS[$((ID / N_BLOCKS))]}
BLOCK=$((ID % N_BLOCKS))

module load stack/2024-06 gcc/12.2.0 python/3.12.8
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u -m examples.recursive.run_path_coverage_cl --k "$K" --block "$BLOCK" --n-blocks "$N_BLOCKS" \
    --tag "_k${K}_b${BLOCK}" --resume "$@"

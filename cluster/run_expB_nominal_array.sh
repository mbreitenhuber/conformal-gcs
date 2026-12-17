#!/bin/bash
# Experiment B (open-loop path coverage, nominal start pose) as a job array: one task per (K, block of trials).
# Seeds depend only on (K, trial), so the split into tasks does not change the trials.
# The 50 trials of every K are split into N_BLOCKS blocks (trial t goes to block t % N_BLOCKS):
#   task id = N_BLOCKS * (index of K in 1 2 4 8) + block    (N_BLOCKS=10: K=1: 0-9, K=2: 10-19, K=4: 20-29, K=8: 30-39)
#   sbatch --array=0-39 cluster/run_expB_nominal_array.sh            # everything; or e.g. --array=30-39 for K = 8 only
# Each task writes outputs/path_coverage_experiment_nominal/trials_k<K>_b<block>.jsonl. When all are done:
#   python -m examples.toy_example.run_path_coverage_experiment --merge      # results.json + figures
# Resumable: resubmitting a task skips the trials already in any checkpoint file.
#SBATCH --time=24:00:00
#SBATCH --ntasks=4
#SBATCH --mem-per-cpu=8000
#SBATCH --job-name=expBarr
#SBATCH --output=slurm-%A_%a.out

N_BLOCKS=10
KS=(1 2 4 8)
ID=${SLURM_ARRAY_TASK_ID:?submit with --array=0-39}
K=${KS[$((ID / N_BLOCKS))]}
BLOCK=$((ID % N_BLOCKS))

module load stack/2024-06 gcc/12.2.0 python/3.12.8 ffmpeg/6.0
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u -m examples.toy_example.run_path_coverage_experiment --k "$K" --block "$BLOCK" --n-blocks "$N_BLOCKS" \
    --fit-backend loky "$@"

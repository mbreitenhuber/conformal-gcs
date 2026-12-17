#!/bin/bash
# Closed-loop COVERAGE-vs-K experiment (statistics only, no planner): naive / joint / Bonferroni / Bonferroni over
# (agent, pair), K = 1, 2, 4, 8 agents, 50 trials each. The trials of every K are spread over 5 blocks, one array
# task per (K, block):  task id = 5 * (index of K in 1 2 4 8) + block
#   sbatch --array=0-19 cluster/run_coverage_cl.sh
# then draw the figure from all finished trials:
#   python -m examples.recursive.run_coverage_cl --replot
# A quick check of the pipeline first (K = 1, 2 trials):
#   python -m examples.recursive.run_coverage_cl --validate --out outputs/recursive_coverage_validate
# Resumable: resubmitting an array task skips the trials its file already holds.
#SBATCH --time=24:00:00
#SBATCH --ntasks=4
#SBATCH --mem-per-cpu=4000
#SBATCH --job-name=rec_cov
#SBATCH --output=slurm-%A_%a.out

N_BLOCKS=5
KS=(1 2 4 8)
ID=${SLURM_ARRAY_TASK_ID:?submit with --array=0-19}
K=${KS[$((ID / N_BLOCKS))]}
BLOCK=$((ID % N_BLOCKS))

module load stack/2024-06 gcc/12.2.0 python/3.12.8
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u -m examples.recursive.run_coverage_cl --k "$K" --block "$BLOCK" --n-blocks "$N_BLOCKS" \
    --tag "_k${K}_b${BLOCK}" --resume "$@"

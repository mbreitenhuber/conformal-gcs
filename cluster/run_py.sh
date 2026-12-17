#!/bin/bash
# Run ANY python command as a batch job, with the cluster's python module and the virtual environment loaded
# (plain `python` does not exist on the login node). Usage:
#   sbatch cluster/run_py.sh -m examples.recursive.run_coverage_cl --validate --out outputs/recursive_coverage_validate
#   sbatch cluster/run_py.sh -m examples.recursive.run_path_coverage_cl --validate --out outputs/recursive_path_coverage_validate
# Light commands (figures from finished results) can run on the login node after loading the environment by hand:
#   module load stack/2024-06 gcc/12.2.0 python/3.12.8 && source .venv/bin/activate
#   python -m examples.recursive.run_path_coverage_cl --replot
#SBATCH --time=04:00:00
#SBATCH --ntasks=4
#SBATCH --mem-per-cpu=8000
#SBATCH --job-name=rec_py
#SBATCH --output=slurm-%j.out

module load stack/2024-06 gcc/12.2.0 python/3.12.8 ffmpeg/6.0
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -u "$@"

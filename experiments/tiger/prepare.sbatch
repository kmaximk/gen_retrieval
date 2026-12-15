#!/usr/bin/env bash
#SBATCH --job-name=tiger-data
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"
srun .venv/bin/python -u -m experiments.tiger fetch "$@"
srun .venv/bin/python -u -m experiments.tiger prepare "$@"

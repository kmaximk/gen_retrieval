#!/usr/bin/env bash
#SBATCH --job-name=tiger
#SBATCH --partition=batch
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
case "${1:-}" in
    encode|index|train|evaluate) ;;
    *) printf 'Use encode, index, train or evaluate.\n' >&2; exit 2 ;;
esac
quota -s
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"
srun .venv/bin/python -u -m experiments.tiger "$@" --device cuda

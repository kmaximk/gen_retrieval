#!/usr/bin/env bash
#SBATCH --job-name=tiger-cuda
#SBATCH --partition=batch
#SBATCH --gres=shard:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"
quota -s
srun .venv/bin/python -u -c '
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA with BF16 is required.")
print(torch.__version__, torch.cuda.get_device_name())
'
srun .venv/bin/python -m pytest -v -rs experiments/tiger -k cuda

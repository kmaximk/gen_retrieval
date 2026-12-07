#!/usr/bin/env bash
#SBATCH --job-name=msmarco-bm25
#SBATCH --ntasks=1
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
here=$PWD/experiments/msmarco
export WORK_DIR=${WORK_DIR:-"$PWD/.cache/msmarco"}

case "${1:-reference}" in
    reference)
        bash "$here/fetch.sh" reference
        bash "$here/reference.sh"
        ;;
    project|project-gpu)
        device=cpu
        if [[ $1 == project-gpu ]]; then
            device=cuda
        fi
        bash "$here/fetch.sh" project
        .venv-msmarco/bin/python -u "$here/benchmark.py" msmarco \
            --work-dir "$WORK_DIR" --device "$device" --batch-size "${BM25_BATCH_SIZE:-4}"
        cd "$WORK_DIR"
        bash "$here/evaluate.sh" "runs/$1-bm25.trec" | tee "runs/$1-trec-eval.txt"
        ;;
    *) printf 'Use reference, project or project-gpu.\n' >&2; exit 2 ;;
esac

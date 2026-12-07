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
    project)
        bash "$here/fetch.sh" all
        .venv-msmarco/bin/python -u "$here/benchmark.py" msmarco --work-dir "$WORK_DIR"
        cd "$WORK_DIR"
        bash "$here/evaluate.sh" runs/project-bm25.trec | tee runs/project-trec-eval.txt
        ;;
    *) printf 'Use reference or project.\n' >&2; exit 2 ;;
esac

#!/usr/bin/env bash
#SBATCH --job-name=msmarco-bm25
#SBATCH --ntasks=1
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
here=$PWD/experiments/msmarco
export WORK_DIR=${WORK_DIR:-"$PWD/.cache/msmarco"}
mode=${1:-reference}
runs=${RUNS_DIR:-"$WORK_DIR/runs${SLURM_JOB_ID:+/$SLURM_JOB_ID}"}
mkdir -p "$runs"
runs=$(cd -- "$runs" && pwd)
export RUNS_DIR=$runs

case "$mode" in
    reference)
        bash "$here/fetch.sh" reference
        bash "$here/reference.sh"
        ;;
    project|project-gpu|compare)
        python=.venv-msmarco/bin/python
        if [[ ! -x $python ]]; then
            printf 'Create .venv-msmarco and install the benchmark dependencies first.\n' >&2
            exit 1
        fi
        device=cuda
        if [[ $mode == project ]]; then
            device=cpu
        fi
        bash "$here/fetch.sh" project
        "$python" -u -m experiments.msmarco.benchmark msmarco \
            --work-dir "$WORK_DIR" --runs-dir "$runs" --device "$device"
        if [[ $mode == compare ]]; then
            bash "$here/fetch.sh" reference
            bash "$here/reference.sh"
            awk 'BEGIN {FS = OFS = "\t"; print "metric", "gpu", "anserini", "difference"}
                 NR == FNR {gpu[$1] = $3; next}
                 {printf "%s\t%.4f\t%.4f\t%+.4f\n", $1, gpu[$1], $3, gpu[$1] - $3}' \
                "$runs/project-gpu-trec-eval.txt" "$runs/anserini-metrics.txt" \
                | tee "$runs/comparison.tsv"
        fi
        ;;
    *) printf 'Use compare, reference, project or project-gpu.\n' >&2; exit 2 ;;
esac

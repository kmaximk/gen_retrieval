#!/usr/bin/env bash
#SBATCH --job-name=msmarco-bm25
#SBATCH --ntasks=1
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
here=$PWD/experiments/msmarco
export WORK_DIR=${WORK_DIR:-"$PWD/.cache/msmarco"}
mode=${1:-reference}
runs=${RUNS_DIR:-"$WORK_DIR/runs"}
mkdir -p "$runs"
runs=$(cd -- "$runs" && pwd)
export RUNS_DIR=$runs

case "$mode" in
    compare|lucene-gpu)
        bash "$here/fetch.sh" reference
        .venv-msmarco/bin/python -u -m experiments.msmarco.lucene_gpu \
            --work-dir "$WORK_DIR" --runs-dir "$runs" --batch-size "${BM25_BATCH_SIZE:-4}"
        (
            cd "$WORK_DIR"
            bash "$here/evaluate.sh" "$runs/lucene-gpu-bm25.trec"
        ) | tee "$runs/lucene-gpu-trec-eval.txt"
        if [[ $mode == compare ]]; then
            bash "$here/reference.sh"
            awk 'BEGIN {FS = OFS = "\t"; print "metric", "gpu", "anserini", "difference"}
                 NR == FNR {gpu[$1] = $3; next}
                 {printf "%s\t%.4f\t%.4f\t%+.4f\n", $1, gpu[$1], $3, gpu[$1] - $3}' \
                "$runs/lucene-gpu-trec-eval.txt" "$runs/anserini-metrics.txt" \
                | tee "$runs/comparison.tsv"
        fi
        ;;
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
            --work-dir "$WORK_DIR" --runs-dir "$runs" --device "$device" \
            --batch-size "${BM25_BATCH_SIZE:-4}" --analyzer "${BM25_ANALYZER:-regex}" \
            --k1 "${BM25_K1:-1.5}" --b "${BM25_B:-0.75}"
        cd "$WORK_DIR"
        bash "$here/evaluate.sh" "$runs/$1-bm25.trec" | tee "$runs/$1-trec-eval.txt"
        ;;
    *) printf 'Use compare, lucene-gpu, reference, project or project-gpu.\n' >&2; exit 2 ;;
esac

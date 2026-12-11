#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=${WORK_DIR:-"$here/../../.cache/msmarco"}
cd "$work"
runs=${RUNS_DIR:-"$PWD/runs"}
mkdir -p "$runs"

java_bin=${JAVA:-java}
output=$runs/anserini-bm25.trec
"$java_bin" "-Xmx${JAVA_HEAP:-4g}" -cp anserini.jar io.anserini.search.SearchCollection \
    -topics topics.tsv -topicReader TsvInt -index index-slim \
    -hits 1000 -parallelism "${SLURM_CPUS_PER_TASK:-4}" \
    -bm25 -bm25.k1 0.82 -bm25.b 0.68 -output "$output"

python3 "$here/evaluate.py" qrels.tsv "$output" | tee "$runs/anserini-metrics.txt"

#!/usr/bin/env bash
set -euo pipefail

run=$1
java_bin=${JAVA:-java}
"$java_bin" -cp anserini.jar trec_eval -c -M 10 -m recip_rank qrels.tsv "$run"
"$java_bin" -cp anserini.jar trec_eval -c -m recall.100 -m recall.1000 qrels.tsv "$run"

#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=${WORK_DIR:-"$here/../../.cache/msmarco"}
mkdir -p "$work"
cd "$work"

fetch() {
    local url=$1 file=$2 staging
    [[ -s $file ]] && return 0
    staging=$(mktemp "$file.part.XXXXXX")
    if ! curl -LsS --fail --retry 2 --connect-timeout 15 -o "$staging" "$url"; then
        rm -f -- "$staging"
        return 1
    fi
    mv -- "$staging" "$file"
}

mode=${1:-all}
case "$mode" in
    all|reference|collection|project) ;;
    *) printf 'Usage: %s [all|reference|collection|project]\n' "$0" >&2; exit 2 ;;
esac

if [[ $mode != collection ]]; then
    maven=https://repo.maven.apache.org/maven2/io/anserini/anserini/2.4.0
    fetch "$maven/anserini-2.4.0-fatjar.jar" anserini.jar
    base=https://raw.githubusercontent.com/castorini/eval/ed9d1c51ae652ecd86f09da18ddf77b95bf53850
    fetch "$base/topics/topics.msmarco-passage.dev-subset.txt" topics.tsv
    fetch "$base/qrels/qrels.msmarco-passage.dev-subset.txt" qrels.tsv
fi

if [[ $mode == reference || $mode == all ]]; then
    index_root=https://huggingface.co/datasets/castorini/prebuilt-indexes-msmarco-v1/resolve/main/passage/original/lucene-inverted/tf
    archive=lucene-inverted.msmarco-v1-passage-slim.20221004.252b5e.tar.gz
    if [[ ! -s index-slim/.ready ]]; then
        if [[ -e index-slim ]]; then
            printf 'index-slim already exists without a completion marker. Use a fresh WORK_DIR.\n' >&2
            exit 1
        fi
        fetch "$index_root/$archive" "$archive"
        python3 - "$archive" <<'PY'
import hashlib
import sys

with open(sys.argv[1], "rb") as archive:
    digest = hashlib.file_digest(archive, "md5").hexdigest()
if digest != "229c750cc39eaa25f0c37bf69c2c708f":
    raise SystemExit(f"Anserini index checksum mismatch: {digest}")
PY
        stage=$(mktemp -d .index.XXXXXX)
        tar -xzf "$archive" -C "$stage" --strip-components=1
        printf 'msmarco-v1-passage-slim\n' > "$stage/.ready"
        mv -- "$stage" index-slim
    fi
fi

if [[ $mode != reference ]]; then
    fetch https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz collection.tar.gz
fi

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..data.unpack import load_limit
from ..embeddings.colbert import (
    COLBERT_ID,
    COLBERT_REVISION,
    encode_colbert_limit,
)
from ..embeddings.limit import MODEL_ID, MODEL_REVISION, encode_limit
from .benchmark import CUTOFFS
from .ivf import IVFIndex
from .maxsim import rerank_maxsim
from .metrics import recall_at_k, reciprocal_rank_at_k


@dataclass(slots=True)
class Rankings:
    ann: list[NDArray[np.intp]] = field(default_factory=list)
    reranked: list[NDArray[np.intp]] = field(default_factory=list)
    rerank_ms: list[float] = field(default_factory=list)


def _latency(times: list[float]) -> dict[str, float]:
    p50, p95 = np.percentile(times, [50, 95])
    return {"p50": float(p50), "p95": float(p95)}


def _evaluate(
    rankings: Sequence[NDArray[np.intp]],
    doc_ids: list[str],
    gold: list[set[str]],
) -> dict[str, float | dict[int, float]]:
    ranked_ids = [
        [doc_ids[row] for row in ranking[: max(CUTOFFS)]]
        for ranking in rankings
    ]
    return {
        "recall_pct": {
            k: 100
            * mean(
                recall_at_k(ranking, relevant, k)
                for ranking, relevant in zip(ranked_ids, gold, strict=True)
            )
            for k in CUTOFFS
        },
        "mrr_at_10_pct": 100
        * mean(
            reciprocal_rank_at_k(ranking, relevant, 10)
            for ranking, relevant in zip(ranked_ids, gold, strict=True)
        ),
    }


def benchmark(args: argparse.Namespace) -> None:
    data = load_limit(args.data_dir)
    doc_ids = list(data.corpus)
    gold = [
        {
            doc_id
            for doc_id, score in data.qrels.get(query_id, {}).items()
            if score > 0
        }
        for query_id in data.queries
    ]
    if not gold or not all(gold):
        raise ValueError(
            "Every evaluated query must have a positive judgment."
        )
    if max(args.depths) > len(doc_ids) or args.clusters > len(doc_ids):
        raise ValueError(
            "Candidate depth and cluster count cannot exceed corpus size."
        )

    dense_docs, dense_queries, _ = encode_limit(
        data,
        args.data_dir,
        args.cache_dir,
        device=args.device,
        batch_size=args.batch_size,
        threads=args.threads,
    )
    token_docs, token_queries = encode_colbert_limit(
        data,
        args.data_dir,
        args.cache_dir,
        device=args.device,
        batch_size=args.batch_size,
        threads=args.threads,
    )
    start = perf_counter()
    index = IVFIndex.fit(dense_docs, n_clusters=args.clusters, seed=args.seed)
    build_seconds = perf_counter() - start
    runs = {depth: Rankings() for depth in args.depths}
    ann_times = []
    scanned = []
    deepest = max(runs)

    for row in range(min(16, len(gold))):
        candidates, _ = index.search(
            dense_queries[row], deepest, nprobe=args.nprobe
        )
        rerank_maxsim(token_queries[row], candidates, token_docs)

    for row, query in enumerate(dense_queries):
        start = perf_counter()
        candidates, count = index.search(query, deepest, nprobe=args.nprobe)
        ann_times.append((perf_counter() - start) * 1_000)
        scanned.append(count)
        for depth, run in runs.items():
            pool = candidates[:depth]
            start = perf_counter()
            ranked = rerank_maxsim(token_queries[row], pool, token_docs)
            run.rerank_ms.append((perf_counter() - start) * 1_000)
            run.ann.append(pool)
            run.reranked.append(ranked)
        if (row + 1) % 100 == 0:
            print(f"Reranked {row + 1:,}/{len(gold):,} queries", flush=True)

    settings = []
    for depth, run in runs.items():
        candidate_recall = 100 * mean(
            recall_at_k([doc_ids[row] for row in pool], relevant, depth)
            for pool, relevant in zip(run.ann, gold, strict=True)
        )
        settings.append(
            {
                "depth": depth,
                "mean_candidates": mean(map(len, run.ann)),
                "candidate_recall_pct": candidate_recall,
                "ann": _evaluate(run.ann, doc_ids, gold),
                "ann_maxsim": _evaluate(run.reranked, doc_ids, gold),
                "rerank_ms": _latency(run.rerank_ms),
            }
        )

    report = {
        "documents": len(doc_ids),
        "queries": len(gold),
        "dense_model": MODEL_ID,
        "dense_revision": MODEL_REVISION,
        "token_model": COLBERT_ID,
        "token_revision": COLBERT_REVISION,
        "clusters": args.clusters,
        "nprobe": args.nprobe,
        "seed": args.seed,
        "ivf_build_seconds": build_seconds,
        "ann_search_depth": deepest,
        "ann_search_ms": _latency(ann_times),
        "mean_documents_scored_by_ann": mean(scanned),
        "timing_scope": "single query, cached vectors; encoding excluded",
        "pools": settings,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "results.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("src/gen_retrieval/data/limit")
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".cache/embeddings")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/limit-maxsim")
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--clusters", type=int, default=128)
    parser.add_argument("--nprobe", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depths", type=int, nargs="+", default=[100, 1_000])
    args = parser.parse_args()
    args.depths = sorted(set(args.depths))
    if not 1 <= args.nprobe <= args.clusters:
        parser.error("Require 1 <= nprobe <= clusters.")
    if args.depths[0] < max(CUTOFFS):
        parser.error(f"Candidate depths must be at least {max(CUTOFFS)}.")
    if min(args.batch_size, args.threads) < 1 or args.seed < 0:
        parser.error(
            "Batch size and threads must be positive, and seed non-negative."
        )
    benchmark(args)


if __name__ == "__main__":
    main()

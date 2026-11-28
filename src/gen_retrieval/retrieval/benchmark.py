import argparse
import json
import os
import platform
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..data.unpack import load_limit
from ..embeddings.limit import MODEL_ID, MODEL_REVISION, encode_limit
from .dense import exact_top
from .ivf import IVFIndex
from .metrics import neighbor_recall_at_k, recall_at_k
from .plot_limit import plot_results

CUTOFFS = (2, 10, 100)
PAPER_RECALL = {
    "BM25": {2: 85.7, 10: 90.4, 100: 93.6},
    "GTE-ModernColBERT": {2: 23.1, 10: 34.6, 100: 54.8},
    "Promptriever 8B (4096d)": {2: 3.0, 10: 6.8, 100: 18.9},
}

type Search = Callable[[NDArray[np.float32]], tuple[NDArray[np.intp], int]]


@dataclass(frozen=True, slots=True)
class SearchRun:
    rankings: list[list[int]]
    median_ms: float
    p95_ms: float
    mean_candidates: float


def measure(
    search: Search, queries: NDArray[np.float32], repeats: int
) -> SearchRun:
    for query in queries[:32]:
        search(query)
    timings = []
    rankings = []
    candidates = []
    for repeat in range(repeats):
        for query in queries:
            start = perf_counter()
            rows, count = search(query)
            timings.append((perf_counter() - start) * 1000)
            if repeat == 0:
                rankings.append(rows.tolist())
                candidates.append(count)
    median_ms, p95_ms = np.percentile(timings, [50, 95])
    return SearchRun(
        rankings, float(median_ms), float(p95_ms), mean(candidates)
    )


@dataclass(frozen=True, slots=True)
class MethodResult:
    method: str
    nprobe: int | None
    recall_pct: dict[int, float]
    neighbor_recall_pct: dict[int, float]
    median_ms: float
    p95_ms: float
    mean_candidates: float


def summarize(
    run: SearchRun,
    exact: SearchRun,
    doc_ids: Sequence[str],
    gold: Sequence[set[str]],
    nprobe: int | None,
) -> MethodResult:
    retrieved = [[doc_ids[row] for row in ranking] for ranking in run.rankings]
    return MethodResult(
        method="Exact MiniLM"
        if nprobe is None
        else f"IVF MiniLM (nprobe={nprobe})",
        nprobe=nprobe,
        recall_pct={
            k: 100
            * mean(
                recall_at_k(ranking, relevant, k)
                for ranking, relevant in zip(retrieved, gold, strict=True)
            )
            for k in CUTOFFS
        },
        neighbor_recall_pct={
            k: 100
            * mean(
                neighbor_recall_at_k(approx, target, k)
                for approx, target in zip(
                    run.rankings, exact.rankings, strict=True
                )
            )
            for k in CUTOFFS
        },
        median_ms=run.median_ms,
        p95_ms=run.p95_ms,
        mean_candidates=run.mean_candidates,
    )


def benchmark(args: argparse.Namespace) -> None:
    data_dir: Path = args.data_dir
    dataset = load_limit(data_dir)
    if (len(dataset.corpus), len(dataset.queries)) != (50_000, 1_000):
        raise ValueError(
            "This comparison expects full LIMIT (50,000 docs, 1,000 queries)."
        )
    gold = [
        {
            doc_id
            for doc_id, score in dataset.qrels.get(query_id, {}).items()
            if score > 0
        }
        for query_id in dataset.queries
    ]
    if any(len(relevant) != 2 for relevant in gold):
        raise ValueError("Expected two positive judgments per LIMIT query.")

    documents, queries, encoding_seconds = encode_limit(
        dataset,
        data_dir,
        args.cache_dir,
        device=args.device,
        batch_size=args.batch_size,
        threads=args.threads,
    )
    if (
        documents.ndim != 2
        or len(documents) != len(dataset.corpus)
        or queries.shape != (len(dataset.queries), documents.shape[1])
    ):
        raise ValueError("Embedding shapes do not match the LIMIT dataset.")
    k = max(CUTOFFS)

    start = perf_counter()
    index = IVFIndex.fit(
        documents,
        n_clusters=args.clusters,
        iterations=args.iterations,
        seed=args.seed,
    )
    build_seconds = perf_counter() - start
    print(
        f"Built IVF with {args.clusters} clusters in {build_seconds:.2f} s",
        flush=True,
    )

    def search_exact(
        query: NDArray[np.float32],
    ) -> tuple[NDArray[np.intp], int]:
        return exact_top(documents, query, k), len(documents)

    doc_ids = list(dataset.corpus)
    exact = measure(search_exact, queries, args.repeats)
    reports = [summarize(exact, exact, doc_ids, gold, None)]
    for nprobe in args.probes:
        ann = measure(
            partial(index.search, k=k, nprobe=nprobe), queries, args.repeats
        )
        reports.append(summarize(ann, exact, doc_ids, gold, nprobe))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for filename in ("corpus.jsonl", "queries.jsonl", "qrels.jsonl"):
        with (data_dir / filename).open("rb") as source:
            hashes[filename] = file_digest(source, "sha256").hexdigest()
    payload = {
        "documents": len(documents),
        "queries": len(queries),
        "dataset_sha256": hashes,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dimension": documents.shape[1],
        "encoding_seconds": encoding_seconds,
        "ivf_build_seconds": build_seconds,
        "clusters": args.clusters,
        "iterations": args.iterations,
        "seed": args.seed,
        "timing_repeats": args.repeats,
        "search_batch_size": 1,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "blas_threads_env": {
            name: os.environ.get(name)
            for name in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        "sentence_transformers": version("sentence-transformers"),
        "torch": version("torch"),
        "paper_recall_pct": PAPER_RECALL,
        "methods": [asdict(report) for report in reports],
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_results(payload, args.output_dir / "limit-ann.png")
    cutoffs = "/".join(map(str, CUTOFFS))
    for report in reports:
        recalls = " / ".join(f"{v:.2f}%" for v in report.recall_pct.values())
        print(
            f"{report.method:24} R@{cutoffs}: {recalls}  "
            f"overlap@{k}: {report.neighbor_recall_pct[k]:.2f}%  "
            f"p50/p95: {report.median_ms:.3f}/{report.p95_ms:.3f} ms  "
            f"scanned: {report.mean_candidates:.0f}"
        )
    print(f"Saved results to {args.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path, default=Path("src/gen_retrieval/data/limit")
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".cache/embeddings")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/limit-ann")
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--threads", type=int, default=4, help="PyTorch encoding threads"
    )
    parser.add_argument("--clusters", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--probes", type=int, nargs="+", default=[1, 4, 16, 32, 64]
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.iterations, args.repeats) < 1:
        parser.error(
            "Batch size, threads, iterations, and repeats must be positive."
        )
    args.probes = sorted(set(args.probes))
    if args.probes[0] < 1 or not args.probes[-1] <= args.clusters <= 50_000:
        parser.error("Require 1 <= nprobe <= clusters <= 50,000.")
    if args.seed < 0:
        parser.error("Seed must be non-negative.")
    benchmark(args)


if __name__ == "__main__":
    main()

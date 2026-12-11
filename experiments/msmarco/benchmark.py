import argparse
import json
import math
import os
import sys
import tarfile
from collections import Counter
from collections.abc import Iterator
from itertools import batched
from pathlib import Path, PurePosixPath
from time import perf_counter

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.msmarco"

from .analyzer import make_analyzer
from .evaluate import format_metrics, mean_metrics, read_qrels

MSMARCO_DOCUMENTS = 8_841_823
MSMARCO_QUERIES = 6_980
TOP_K = 1000
ANALYZERS = ("english", "regex", "stopwords", "porter")


def collection_rows(path: Path) -> Iterator[tuple[int, str]]:
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile() or PurePosixPath(member.name).name != "collection.tsv":
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Could not read collection.tsv from {path}.")
            with source:
                for line in source:
                    pid, text = line.decode("utf-8").rstrip("\r\n").split("\t", 1)
                    yield int(pid), text
            return
    raise ValueError(f"No collection.tsv member in {path}.")


def read_dev(work: Path) -> tuple[dict[str, str], dict[str, set[int]]]:
    with (work / "topics.tsv").open(encoding="utf-8") as source:
        topics = dict(line.rstrip("\r\n").split("\t", 1) for line in source)
    gold = {
        qid: {int(pid) for pid in pids}
        for qid, pids in read_qrels(work / "qrels.tsv").items()
    }
    if len(topics) != MSMARCO_QUERIES or topics.keys() != gold.keys():
        raise ValueError("Queries and qrels do not match the 6,980-query dev-subset.")
    return topics, gold


def save_report(report: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(report, indent=2)
    path.write_text(contents + "\n", encoding="utf-8")
    print(contents, flush=True)


def run_msmarco(
    work: Path,
    k1: float,
    b: float,
    threads: int,
    *,
    device: str = "cpu",
    batch_size: int = 4,
    analyzer: str = "english",
    runs_dir: Path | None = None,
) -> None:
    import numpy as np
    import torch

    from .bm25 import BM25Index, BM25Ranker

    target = torch.device(device)
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Request a GPU through Slurm.")
        print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    torch.set_num_threads(threads)

    analyze = make_analyzer(analyzer)
    topics, gold = read_dev(work)
    queries = {qid: Counter(analyze(query)) for qid, query in topics.items()}
    start = perf_counter()
    index = BM25Index.build(
        collection_rows(work / "collection.tar.gz"),
        queries.values(),
        analyze,
        k1=k1,
        b=b,
    )
    pids = index.passage_ids
    if len(pids) != MSMARCO_DOCUMENTS:
        raise ValueError(f"Expected {MSMARCO_DOCUMENTS:,} passages, got {len(pids):,}.")
    unique = np.unique(pids)
    if len(unique) != len(pids) or not np.isin(list(set.union(*gold.values())), unique).all():
        raise ValueError("Corpus IDs are duplicated or do not cover the dev qrels.")
    build_seconds = perf_counter() - start
    print(f"Index ready in {build_seconds:.1f} seconds.", flush=True)

    start = perf_counter()
    ranker = BM25Ranker(index, target)
    load_seconds = perf_counter() - start
    del index

    runs_dir = work / "runs" if runs_dir is None else runs_dir
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_name = "project-gpu" if target.type == "cuda" else "project"
    path = runs_dir / f"{run_name}-bm25.trec"
    staging = path.with_suffix(".part")

    def write_rankings() -> Iterator[tuple[list[int], set[int]]]:
        processed = 0
        with staging.open("w", encoding="utf-8") as output:
            for batch in batched(queries.items(), batch_size):
                results = ranker.rank_batch([query for _, query in batch], TOP_K)
                for (qid, _), rows in zip(batch, results, strict=True):
                    ranking = pids[rows].tolist()
                    for rank, pid in enumerate(ranking, 1):
                        output.write(f"{qid} Q0 {pid} {rank} {TOP_K + 1 - rank} {run_name}-bm25\n")
                    processed += 1
                    if processed % 1000 == 0:
                        print(f"Ranked {processed:,}/{len(queries):,} queries", flush=True)
                    yield ranking, gold[qid]

    start = perf_counter()
    metrics = mean_metrics(write_rankings(), len(queries))
    staging.replace(path)
    search_seconds = perf_counter() - start
    (runs_dir / f"{run_name}-trec-eval.txt").write_text(
        format_metrics(metrics), encoding="utf-8"
    )
    save_report(
        {
            "dataset": "MS MARCO Passage Ranking v1, dev-subset",
            "documents": len(pids),
            "queries": len(queries),
            "tokenizer": analyzer,
            "k1": k1,
            "b": b,
            "device": device,
            "batch_size": batch_size,
            "build_seconds": build_seconds,
            "load_seconds": load_seconds,
            "search_seconds": search_seconds,
            "metrics_in_run_order": {
                "mrr@10": metrics["recip_rank"],
                "recall@100": metrics["recall_100"],
                "recall@1000": metrics["recall_1000"],
            },
        },
        runs_dir / f"{run_name}-metrics.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("limit", "msmarco"))
    parser.add_argument("--work-dir", type=Path, default=Path(".cache/msmarco"))
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--limit-dir", type=Path, default=Path(".cache/limit"))
    parser.add_argument("--k1", type=float, default=os.environ.get("BM25_K1", "0.82"))
    parser.add_argument("--b", type=float, default=os.environ.get("BM25_B", "0.68"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--batch-size", type=int, default=os.environ.get("BM25_BATCH_SIZE", "4")
    )
    parser.add_argument(
        "--analyzer",
        choices=ANALYZERS,
        default=os.environ.get("BM25_ANALYZER"),
    )
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    )
    args = parser.parse_args()
    if args.analyzer is not None and args.analyzer not in ANALYZERS:
        parser.error(f"BM25_ANALYZER must be one of {', '.join(ANALYZERS)}.")
    if not math.isfinite(args.k1) or args.k1 < 0 or not 0 <= args.b <= 1:
        parser.error("Require finite k1 >= 0 and 0 <= b <= 1.")
    if min(args.threads, args.batch_size) < 1:
        parser.error("Threads and batch size must be positive.")

    match args.dataset:
        case "limit":
            if args.device != "cpu" or args.analyzer not in (None, "regex") or args.runs_dir:
                parser.error("LIMIT uses the original CPU BM25 and regex tokenizer.")
            from experiments.limit.benchmark import run_limit

            save_report(run_limit(args.limit_dir), args.work_dir / "runs" / "limit-project.json")
        case "msmarco":
            run_msmarco(
                args.work_dir,
                args.k1,
                args.b,
                args.threads,
                device=args.device,
                batch_size=args.batch_size,
                analyzer=args.analyzer or "english",
                runs_dir=args.runs_dir,
            )


if __name__ == "__main__":
    main()

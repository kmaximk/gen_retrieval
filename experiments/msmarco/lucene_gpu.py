import argparse
import os
import subprocess
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import BinaryIO

import numpy as np
import torch
from numpy.typing import NDArray

from .benchmark import (
    MSMARCO_DOCUMENTS,
    MSMARCO_QUERIES,
    quality,
    read_dev,
    save_report,
)

K1 = 0.82
B = 0.68
TOP_K = 1000
POSTING_DTYPE = np.dtype([("row", ">i4"), ("weight", ">f4")])


def read_array(source: BinaryIO, dtype: str | np.dtype, count: int) -> NDArray:
    data = np.fromfile(source, dtype=dtype, count=count)
    if len(data) != count:
        raise ValueError("Incomplete Lucene export.")
    return data


def read_int(source: BinaryIO) -> int:
    return int(read_array(source, ">i4", 1)[0])


def load_export(
    source: BinaryIO, device: torch.device
) -> tuple[
    NDArray[np.int32],
    dict[str, list[int]],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    size = read_int(source)
    if size != MSMARCO_DOCUMENTS:
        raise ValueError(f"Expected {MSMARCO_DOCUMENTS:,} indexed passages, got {size:,}.")
    pids = read_array(source, ">i4", size).astype(np.int32)
    count = read_int(source)
    if count != MSMARCO_QUERIES:
        raise ValueError(f"Expected {MSMARCO_QUERIES:,} topics, got {count:,}.")
    queries = {}
    for _ in range(count):
        qid = str(read_int(source))
        queries[qid] = read_array(source, ">i4", read_int(source)).tolist()

    postings = []
    for _ in range(read_int(source)):
        pairs = read_array(source, POSTING_DTYPE, read_int(source))
        rows = torch.from_numpy(pairs["row"].astype(np.int32)).to(device)
        weights = torch.from_numpy(pairs["weight"].astype(np.float64)).to(device)
        postings.append((rows, weights))
    return pids, queries, postings


class LuceneRanker:
    def __init__(
        self,
        pids: NDArray[np.int32],
        postings: list[tuple[torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> None:
        self.postings = postings
        self.device = device
        self.size = len(pids)
        order = np.argsort(pids.astype("S10"))
        self.tie_order = np.empty(self.size, dtype=np.int32)
        self.tie_order[order] = np.arange(self.size, dtype=np.int32)
        self.tie_keys = torch.from_numpy(self.tie_order).to(device)

    @torch.inference_mode()
    def rank_batch(self, queries: list[list[int]], k: int) -> list[list[int]]:
        scores = torch.zeros(
            (len(queries), self.size), dtype=torch.float64, device=self.device
        )
        for score, query in zip(scores, queries, strict=True):
            for term in query:
                rows, weights = self.postings[term]
                score.index_add_(0, rows, weights)
        scores = scores.to(torch.float32)

        count = min(k, self.size)
        cutoff = scores.topk(count, sorted=False).values.amin(dim=1, keepdim=True)
        keys = torch.where(scores < cutoff, self.size, self.tie_keys)
        keys.masked_fill_(scores > cutoff, -1)
        selected = keys.topk(count, largest=False, sorted=False).indices

        rankings = []
        for rows, values in zip(
            selected.cpu().numpy(), scores.gather(1, selected).cpu().numpy(), strict=True
        ):
            order = np.lexsort((self.tie_order[rows], -values))
            rankings.append(rows[order][values[order] > 0].tolist())
        return rankings


def run(work: Path, runs: Path, batch_size: int, device: torch.device) -> None:
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Request a GPU through Slurm.")

    topics, gold = read_dev(work)
    work = work.resolve()
    exporter = Path(__file__).with_name("ExportBm25.java")
    start = perf_counter()
    with TemporaryDirectory(prefix="lucene-bm25-", dir=work) as temporary:
        export = Path(temporary) / "postings.bin"
        subprocess.run(
            [
                os.environ.get("JAVA", "java"),
                "-Xmx" + os.environ.get("JAVA_HEAP", "4g"),
                "-cp",
                str(work / "anserini.jar"),
                str(exporter),
                str(work / "index-slim"),
                str(work / "topics.tsv"),
                str(K1),
                str(B),
                str(export),
            ],
            check=True,
        )
        export_seconds = perf_counter() - start
        print(f"Exported Lucene postings in {export_seconds:.1f} seconds.", flush=True)
        start = perf_counter()
        with export.open("rb") as source:
            pids, queries, postings = load_export(source, device)
        model = LuceneRanker(pids, postings, device)
        load_seconds = perf_counter() - start

    if queries.keys() != topics.keys():
        raise ValueError("The exported query IDs differ from the dev topics.")
    if not np.isin(list(set.union(*gold.values())), pids).all():
        raise ValueError("The Lucene index does not cover the dev qrels.")

    runs.mkdir(parents=True, exist_ok=True)
    output = runs / "lucene-gpu-bm25.trec"
    staging = output.with_suffix(".part")
    evaluated = []
    start = perf_counter()
    with staging.open("w", encoding="utf-8") as handle:
        for batch in batched(queries.items(), batch_size):
            rankings = model.rank_batch([terms for _, terms in batch], TOP_K)
            for (qid, _), rows in zip(batch, rankings, strict=True):
                passages = [int(pids[row]) for row in rows]
                for rank, pid in enumerate(passages, 1):
                    handle.write(f"{qid} Q0 {pid} {rank} {TOP_K + 1 - rank} lucene-gpu-bm25\n")
                evaluated.append((passages, gold[qid]))
    staging.replace(output)
    save_report(
        {
            "dataset": "MS MARCO Passage Ranking v1, dev-subset",
            "index": "Anserini msmarco-v1-passage-slim",
            "tokenizer": "Anserini DefaultEnglishAnalyzer",
            "documents": len(pids),
            "queries": len(queries),
            "k1": K1,
            "b": B,
            "device": str(device),
            "batch_size": batch_size,
            "export_seconds": export_seconds,
            "load_seconds": load_seconds,
            "search_seconds": perf_counter() - start,
            "metrics_in_run_order": quality(evaluated),
        },
        runs / "lucene-gpu-metrics.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    run(args.work_dir, args.runs_dir, args.batch_size, torch.device("cuda"))


if __name__ == "__main__":
    main()

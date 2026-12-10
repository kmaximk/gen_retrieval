import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path, PurePosixPath
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

TOKEN = re.compile(r"\b\w+\b")
ENGLISH_STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)
MSMARCO_DOCUMENTS = 8_841_823
MSMARCO_QUERIES = 6_980


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def tokenize_without_stopwords(text: str) -> list[str]:
    return [word for word in tokenize(text) if word not in ENGLISH_STOPWORDS]


def make_tokenizer(analyzer: str) -> Callable[[str], list[str]]:
    match analyzer:
        case "regex":
            return tokenize
        case "stopwords":
            return tokenize_without_stopwords
        case "porter":
            try:
                from Stemmer import Stemmer
            except ModuleNotFoundError as error:
                raise RuntimeError("Install PyStemmer to use the porter analyzer.") from error
            stemmer = Stemmer("porter")

            def tokenize_with_stemming(text: str) -> list[str]:
                return stemmer.stemWords(tokenize_without_stopwords(text))

            return tokenize_with_stemming
        case _:
            raise ValueError(f"Unknown analyzer: {analyzer}")


class QueryVocabularyBM25:
    def __init__(
        self,
        texts: Iterable[str],
        query_terms: set[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        self.tokenize = tokenizer
        raw: dict[str, tuple[array, array]] = defaultdict(
            lambda: (array("I"), array("I"))
        )
        lengths = array("I")
        for row, text in enumerate(texts):
            tokens = self.tokenize(text)
            lengths.append(len(tokens))
            for term, count in Counter(t for t in tokens if t in query_terms).items():
                rows, counts = raw[term]
                rows.append(row)
                counts.append(count)
            if (row + 1) % 1_000_000 == 0:
                print(f"Indexed {row + 1:,} passages", flush=True)

        self.size = len(lengths)
        if not self.size:
            raise ValueError("The corpus is empty.")
        doc_lengths = np.frombuffer(lengths, dtype=np.uint32)
        average = float(doc_lengths.mean())
        norm = k1 * (1 - b + b * (doc_lengths / (average or 1.0)))
        self.postings: dict[str, tuple[NDArray[np.uint32], NDArray[np.float64]]] = {}
        for term in tuple(raw):
            row_buffer, tf_buffer = raw.pop(term)
            rows = np.frombuffer(row_buffer, dtype=np.uint32)
            tf = np.frombuffer(tf_buffer, dtype=np.uint32)
            idf = math.log(1 + (self.size - len(rows) + 0.5) / (len(rows) + 0.5))
            weights = idf * (tf * (k1 + 1) / (tf + norm[rows]))
            self.postings[term] = (rows, weights)

    def rank(self, query: str, k: int) -> list[tuple[int, float]]:
        items = [self.postings[t] for t in self.tokenize(query) if t in self.postings]
        if not items:
            return []
        scores = np.zeros(self.size, dtype=np.float64)
        for rows, weights in items:
            scores[rows] += weights
        boundary = max(0, self.size - k)
        threshold = np.partition(scores, boundary)[boundary]
        selected = np.flatnonzero(
            (scores >= threshold) if threshold > 0 else (scores > 0)
        )

        priority = np.full(len(selected), len(items), dtype=np.intp)
        candidate_rows = selected.astype(np.uint32)
        for i, (rows, _) in enumerate(items):
            positions = np.minimum(np.searchsorted(rows, candidate_rows), len(rows) - 1)
            priority[(priority == len(items)) & (rows[positions] == candidate_rows)] = i
        order = np.lexsort((selected, priority, -scores[selected]))[:k]
        return [(int(row), float(scores[row])) for row in selected[order]]


class TorchBM25:
    def __init__(self, model: QueryVocabularyBM25, device: str) -> None:
        import torch

        self.size = model.size
        self.device = device
        self.tokenize = model.tokenize
        self.rows = torch.arange(model.size, device=device)
        self.postings = {
            term: (
                torch.from_numpy(rows.astype(np.int64)).to(device),
                torch.from_numpy(weights).to(device),
            )
            for term, (rows, weights) in model.postings.items()
        }

    def rank_batch(
        self, queries: tuple[str, ...], k: int
    ) -> list[list[tuple[int, float]]]:
        import torch

        count = min(k, self.size)
        if not queries or count < 1:
            return [[] for _ in queries]

        scores = torch.zeros(
            (len(queries), self.size), dtype=torch.float64, device=self.device
        )
        priorities = torch.zeros_like(scores, dtype=torch.int32)
        for score, priority, query in zip(scores, priorities, queries, strict=True):
            items = [self.postings[t] for t in self.tokenize(query) if t in self.postings]
            for rows, weights in items:
                score.index_add_(0, rows, weights)
            for i in range(len(items) - 1, -1, -1):
                priority.index_fill_(0, items[i][0], i)

        cutoff = scores.topk(count, sorted=False).values.amin(dim=1, keepdim=True)
        keys = priorities.to(torch.int64).mul_(self.size).add_(self.rows)
        keys.masked_fill_(scores > cutoff, -1)
        keys.masked_fill_(scores < cutoff, torch.iinfo(keys.dtype).max)
        selected = keys.topk(count, largest=False, sorted=False).indices

        rankings = []
        for rows, priority, score in zip(
            selected.cpu().numpy(),
            priorities.gather(1, selected).cpu().numpy(),
            scores.gather(1, selected).cpu().numpy(),
            strict=True,
        ):
            order = np.lexsort((rows, priority, -score))
            rankings.append(
                [(int(rows[i]), float(score[i])) for i in order if score[i] > 0]
            )
        return rankings


def collection_rows(path: Path) -> Iterator[tuple[int, str]]:
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            if member.isfile() and PurePosixPath(member.name).name == "collection.tsv":
                source = archive.extractfile(member)
                if source is not None:
                    with source:
                        for line in source:
                            pid, text = (
                                line.decode("utf-8").rstrip("\r\n").split("\t", 1)
                            )
                            yield int(pid), text
                    return
    raise ValueError(f"No collection.tsv member in {path}.")


def read_dev(work: Path) -> tuple[dict[str, str], dict[str, set[int]]]:
    with (work / "topics.tsv").open(encoding="utf-8") as source:
        topics = dict(line.rstrip("\r\n").split("\t", 1) for line in source)
    gold: dict[str, set[int]] = defaultdict(set)
    with (work / "qrels.tsv").open(encoding="utf-8") as source:
        for line in source:
            qid, _, pid, grade = line.split()
            if int(grade) > 0:
                gold[qid].add(int(pid))
    if len(topics) != MSMARCO_QUERIES or topics.keys() != gold.keys():
        raise ValueError("Queries and qrels do not match the 6,980-query dev-subset.")
    return topics, gold


def quality(ranks: Iterable[tuple[list[int], set[int]]]) -> dict[str, float]:
    rows = list(ranks)
    return {
        "mrr@10": mean(
            next((1 / i for i, pid in enumerate(pids[:10], 1) if pid in gold), 0.0)
            for pids, gold in rows
        ),
        **{
            f"recall@{k}": mean(
                len(gold.intersection(pids[:k])) / len(gold) for pids, gold in rows
            )
            for k in (100, 1000)
        },
    }


def save_report(report: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def run_msmarco(
    work: Path,
    k1: float,
    b: float,
    threads: int,
    *,
    device: str = "cpu",
    batch_size: int = 4,
    analyzer: str = "regex",
    runs_dir: Path | None = None,
) -> None:
    tokenizer = make_tokenizer(analyzer)
    runs_dir = work / "runs" if runs_dir is None else runs_dir
    if device == "cuda":
        try:
            import torch
        except ModuleNotFoundError as error:
            raise RuntimeError("Install PyTorch with CUDA support for this run.") from error
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Request a GPU through Slurm.")
        print(f"GPU: {torch.cuda.get_device_name()}", flush=True)

    topics, gold = read_dev(work)
    corpus_ids = array("I")

    def passages() -> Iterator[str]:
        for pid, text in collection_rows(work / "collection.tar.gz"):
            corpus_ids.append(pid)
            yield text

    start = perf_counter()
    model = QueryVocabularyBM25(
        passages(),
        {t for text in topics.values() for t in tokenizer(text)},
        k1=k1,
        b=b,
        tokenizer=tokenizer,
    )
    if model.size != MSMARCO_DOCUMENTS:
        raise ValueError(
            f"Expected {MSMARCO_DOCUMENTS:,} passages, got {model.size:,}."
        )
    pids = np.frombuffer(corpus_ids, dtype=np.uint32)
    unique = np.unique(pids)
    relevant_pids = set.union(*gold.values())
    if len(unique) != len(pids) or not np.isin(list(relevant_pids), unique).all():
        raise ValueError("Corpus IDs are duplicated or do not cover the dev qrels.")
    build_seconds = perf_counter() - start
    print(f"Index ready in {build_seconds:.1f} seconds", flush=True)

    gpu = None
    upload_seconds = 0.0
    if device == "cuda":
        start = perf_counter()
        gpu = TorchBM25(model, device)
        upload_seconds = perf_counter() - start
        print(f"Index uploaded in {upload_seconds:.1f} seconds", flush=True)

    def rankings() -> Iterator[list[tuple[int, float]]]:
        if gpu is not None:
            for batch in batched(topics.values(), batch_size):
                yield from gpu.rank_batch(batch, 1000)
        else:
            rank = partial(model.rank, k=1000)
            with ThreadPoolExecutor(max_workers=threads) as pool:
                for batch in batched(topics.values(), 4 * threads):
                    yield from pool.map(rank, batch)

    start = perf_counter()
    run_name = "project-gpu" if gpu is not None else "project"
    path = runs_dir / f"{run_name}-bm25.trec"
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".part")
    ranked = []
    with staging.open("w", encoding="utf-8") as run:
        for qid, results in zip(topics, rankings(), strict=True):
            retrieved = []
            for position, (row, score) in enumerate(results, 1):
                pid = int(pids[row])
                retrieved.append(pid)
                run.write(f"{qid} Q0 {pid} {position} {score:.17g} {run_name}-bm25\n")
            ranked.append((retrieved, gold[qid]))
            if len(ranked) % 1000 == 0:
                print(f"Ranked {len(ranked):,}/{len(topics):,} queries", flush=True)
    staging.replace(path)
    save_report(
        {
            "dataset": "MS MARCO Passage Ranking v1, dev-subset",
            "documents": len(pids),
            "queries": len(topics),
            "tokenizer": {
                "regex": "lowercase + Unicode word regex",
                "stopwords": "lowercase + Unicode word regex + Lucene stopwords",
                "porter": "lowercase + Unicode word regex + Lucene stopwords + Porter",
            }[analyzer],
            "k1": k1,
            "b": b,
            "device": device,
            **(
                {"batch_size": batch_size, "upload_seconds": upload_seconds}
                if gpu is not None
                else {"threads": threads}
            ),
            "build_seconds": build_seconds,
            "search_seconds": perf_counter() - start,
            "metrics_in_run_order": quality(ranked),
        },
        runs_dir / f"{run_name}-metrics.json",
    )


def run_limit(data: Path, output: Path) -> None:
    paths = [
        "src/gen_retrieval/__init__.py",
        "src/gen_retrieval/retrieval/__init__.py",
        "src/gen_retrieval/retrieval/bm25.py",
        "src/gen_retrieval/tokenization",
    ]
    source = subprocess.check_output(["git", "archive", "bm25", *paths])
    with (
        TemporaryDirectory() as checkout,
        tarfile.open(fileobj=io.BytesIO(source)) as archive,
    ):
        archive.extractall(checkout, filter="data")
        sys.path.insert(0, str(Path(checkout) / "src"))
        from gen_retrieval.retrieval.bm25 import BM25

    def load(name: str) -> list[dict]:
        with (data / f"{name}.jsonl").open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]

    corpus, queries = load("corpus"), load("queries")
    if (len(corpus), len(queries)) != (50_000, 1_000):
        raise ValueError("Expected full LIMIT (50,000 documents, 1,000 queries).")
    documents = [record["text"] for record in corpus]
    query_texts = [record["text"] for record in queries]
    ids = {document["_id"]: i for i, document in enumerate(corpus)}
    gold: dict[str, set[int]] = defaultdict(set)
    for row in load("qrels"):
        if row["score"] > 0:
            gold[row["query-id"]].add(ids[row["corpus-id"]])
    model = BM25()
    model.fit(documents)
    expected = model.batcher(query_texts, topk=100)
    compact = QueryVocabularyBM25(
        documents, {t for q in query_texts for t in tokenize(q)}
    )
    for query, ranking in zip(query_texts, expected, strict=True):
        if [row for row, _ in compact.rank(query, 100)] != ranking:
            raise AssertionError(
                f"Compact index disagrees with legacy BM25 for {query!r}."
            )
    targets = [gold[query["_id"]] for query in queries]
    if any(len(target) != 2 for target in targets):
        raise ValueError("Expected two positive qrels per LIMIT query.")
    save_report(
        {
            "dataset": "LIMIT full",
            "documents": len(corpus),
            "queries": len(queries),
            "compact_index_matches_legacy_top100": True,
            "recall_pct": {
                k: 100
                * mean(
                    len(target.intersection(rank[:k])) / len(target)
                    for rank, target in zip(expected, targets, strict=True)
                )
                for k in (2, 10, 100)
            },
        },
        output,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("limit", "msmarco"))
    parser.add_argument("--work-dir", type=Path, default=Path(".cache/msmarco"))
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--limit-dir", type=Path, default=Path(".cache/limit"))
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--analyzer", choices=("regex", "stopwords", "porter"), default="regex")
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2"))
    )
    args = parser.parse_args()
    if (
        not math.isfinite(args.k1)
        or args.k1 < 0
        or not 0 <= args.b <= 1
        or args.threads < 1
        or args.batch_size < 1
    ):
        parser.error("Require finite k1 >= 0, 0 <= b <= 1, and positive threads and batch size.")
    if args.dataset == "limit":
        if args.device != "cpu":
            parser.error("CUDA is available for the msmarco benchmark.")
        if args.analyzer != "regex" or args.runs_dir is not None:
            parser.error("--analyzer and --runs-dir are available for the msmarco benchmark.")
        run_limit(args.limit_dir, args.work_dir / "runs" / "limit-project.json")
    else:
        run_msmarco(
            args.work_dir,
            args.k1,
            args.b,
            args.threads,
            device=args.device,
            batch_size=args.batch_size,
            analyzer=args.analyzer,
            runs_dir=args.runs_dir,
        )


if __name__ == "__main__":
    main()

import io
import json
import math
import subprocess
import sys
import tarfile
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from experiments.msmarco.analyzer import simple_words as tokenize

LIMIT_BASELINE = "790033eaace682ae27af6246cd0d6ceaa29b138c"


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


def run_limit(data: Path) -> dict[str, object]:
    paths = [
        "src/gen_retrieval/__init__.py",
        "src/gen_retrieval/retrieval/__init__.py",
        "src/gen_retrieval/retrieval/bm25.py",
        "src/gen_retrieval/tokenization",
    ]
    source = subprocess.check_output(
        ["git", "archive", LIMIT_BASELINE, *paths],
        cwd=Path(__file__).resolve().parents[2],
    )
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
    return {
        "dataset": "LIMIT full",
        "documents": len(corpus),
        "queries": len(queries),
        "compact_index_matches_legacy_top100": True,
        "recall_pct": {
            k: 100 * mean(
                len(target.intersection(rank[:k])) / len(target)
                for rank, target in zip(expected, targets, strict=True)
            )
            for k in (2, 10, 100)
        },
    }

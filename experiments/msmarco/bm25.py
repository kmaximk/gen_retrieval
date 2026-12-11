import math
from array import array
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

DEFAULT_K1 = 0.82
DEFAULT_B = 0.68
LENGTH_BUCKETS = np.array(
    [
        *range(32),
        *(24 + (mantissa << shift) for shift in range(28) for mantissa in range(8, 16)),
    ],
    dtype=np.int32,
)

type QueryTerm = tuple[str, int]
type Postings = tuple[NDArray[np.int32], NDArray[np.float32]]


@dataclass(frozen=True)
class BM25Index:
    passage_ids: NDArray[np.uint32]
    postings: dict[QueryTerm, Postings]

    @classmethod
    def build(
        cls,
        documents: Iterable[tuple[int, str]],
        queries: Iterable[Mapping[str, int]],
        analyze: Callable[[str], list[str]],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> "BM25Index":
        if not 0 <= k1 <= np.finfo(np.float32).max or not 0 <= b <= 1:
            raise ValueError("Require finite float32 k1 >= 0 and 0 <= b <= 1.")
        query_frequencies: dict[str, set[int]] = {}
        for query in queries:
            for term, frequency in query.items():
                query_frequencies.setdefault(term, set()).add(frequency)

        raw: dict[str, tuple[array, array]] = {}
        lengths = array("I")
        passage_ids = array("I")
        for row, (pid, text) in enumerate(documents):
            words = analyze(text)
            lengths.append(len(words))
            passage_ids.append(pid)
            for term, count in Counter(word for word in words if word in query_frequencies).items():
                if term not in raw:
                    raw[term] = array("i"), array("I")
                rows, counts = raw[term]
                rows.append(row)
                counts.append(count)
            if (row + 1) % 1_000_000 == 0:
                print(f"Indexed {row + 1:,} passages", flush=True)

        doc_lengths = np.frombuffer(lengths, dtype=np.uint32)
        doc_count = np.count_nonzero(doc_lengths)
        if not doc_count:
            raise ValueError("The corpus has no tokens after analysis.")

        avg_length = np.float32(doc_lengths.sum() / doc_count)
        buckets = np.searchsorted(LENGTH_BUCKETS, doc_lengths, side="right") - 1
        decoded_lengths = LENGTH_BUCKETS.astype(np.float32)
        k1_float, b_float = np.float32(k1), np.float32(b)
        with np.errstate(divide="ignore"):
            inverse_norms = 1 / (
                k1_float * (1 - b_float + b_float * decoded_lengths / avg_length)
            )

        postings: dict[QueryTerm, Postings] = {}
        for term in tuple(raw):
            row_buffer, count_buffer = raw.pop(term)
            rows = np.frombuffer(row_buffer, dtype=np.int32)
            term_freq = np.frombuffer(count_buffer, dtype=np.uint32).astype(np.float32)
            idf = np.float32(math.log(1 + (doc_count - len(rows) + 0.5) / (len(rows) + 0.5)))
            denominator = 1 + term_freq * inverse_norms[buckets[rows]]
            for query_freq in query_frequencies[term]:
                weight = np.float32(query_freq) * idf
                postings[term, query_freq] = rows, weight - weight / denominator
        return cls(np.frombuffer(passage_ids, dtype=np.uint32), postings)


class BM25Ranker:
    def __init__(self, index: BM25Index, device: torch.device) -> None:
        self.device = device
        self.size = len(index.passage_ids)
        order = np.argsort(index.passage_ids.astype("S10"))
        self.tie_order = np.empty(self.size, dtype=np.int32)
        self.tie_order[order] = np.arange(self.size, dtype=np.int32)
        self.tie_keys = torch.from_numpy(self.tie_order).to(device)
        self.postings = {
            term: (
                torch.from_numpy(rows).to(device),
                torch.from_numpy(weights).to(device, dtype=torch.float64),
            )
            for term, (rows, weights) in index.postings.items()
        }

    @torch.inference_mode()
    def rank_batch(self, queries: Sequence[Mapping[str, int]], k: int) -> list[list[int]]:
        count = min(k, self.size)
        if not queries or count < 1:
            return [[] for _ in queries]

        scores = torch.zeros((len(queries), self.size), dtype=torch.float64, device=self.device)
        for score, query in zip(scores, queries, strict=True):
            for term in query.items():
                if term in self.postings:
                    rows, weights = self.postings[term]
                    score.index_add_(0, rows, weights)
        scores = scores.to(torch.float32)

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

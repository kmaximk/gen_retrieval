import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

_LIMIT_QUERY = re.compile(r"Who likes (.+)\?", re.IGNORECASE)


def _key(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(frozen=True, slots=True)
class TrainingPairs:
    queries: list[str]
    query_rows: NDArray[np.int64]
    document_rows: NDArray[np.int64]


def build_training_pairs(
    corpus: Mapping[str, str],
    heldout_queries: Sequence[str],
    *,
    pairs_per_document: int = 6,
    seed: int = 42,
) -> TrainingPairs:
    if pairs_per_document < 1:
        raise ValueError("Sample at least one pair per document.")
    forbidden = set()
    for query in heldout_queries:
        match = _LIMIT_QUERY.fullmatch(query.strip())
        if match is None:
            raise ValueError(f"Unsupported LIMIT query format: {query!r}")
        forbidden.add(_key(match[1]))

    rng = np.random.default_rng(seed)
    query_ids: dict[str, int] = {}
    query_rows = []
    document_rows = []
    for row, (doc_id, text) in enumerate(corpus.items()):
        prefix = f"{doc_id} likes "
        if not text.startswith(prefix):
            raise ValueError(f"Unsupported LIMIT document format: {doc_id!r}")
        attributes = {
            _key(part) for part in text[len(prefix) :].split(", ")[:-1]
        }
        allowed = sorted(attributes - forbidden - {""})
        for attr_index in rng.permutation(len(allowed))[:pairs_per_document]:
            query = f"Who likes {allowed[attr_index]}?"
            query_rows.append(query_ids.setdefault(query, len(query_ids)))
            document_rows.append(row)
    if not document_rows:
        raise ValueError("No non-test attributes available for training.")
    return TrainingPairs(
        list(query_ids),
        np.asarray(query_rows, dtype=np.int64),
        np.asarray(document_rows, dtype=np.int64),
    )

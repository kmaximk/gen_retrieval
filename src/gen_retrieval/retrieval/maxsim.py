from collections.abc import Sequence
from itertools import batched

import numpy as np
from numpy.typing import NDArray

from ..embeddings.colbert import TokenVectors


def maxsim_scores(
    query: NDArray[np.float32],
    documents: Sequence[NDArray[np.float32]],
) -> NDArray[np.float32]:
    if query.ndim != 2 or not all(query.shape):
        raise ValueError("Expected a non-empty query token matrix.")
    if not documents:
        return np.empty(0, dtype=np.float32)
    if any(
        doc.ndim != 2 or not len(doc) or doc.shape[1] != query.shape[1]
        for doc in documents
    ):
        raise ValueError(
            "Expected non-empty document token matrices matching the query \
                dimension."
        )

    starts = np.cumsum([0, *(len(doc) for doc in documents[:-1])])
    similarities = np.concatenate(documents, axis=0) @ query.T
    return np.maximum.reduceat(similarities, starts, axis=0).sum(axis=1)


def rerank_maxsim(
    query: NDArray[np.float32],
    candidates: NDArray[np.intp],
    documents: TokenVectors,
) -> NDArray[np.intp]:
    if not len(candidates):
        return candidates
    scores = np.concatenate(
        [
            maxsim_scores(query, [documents[row] for row in block])
            for block in batched(candidates, 128)
        ]
    )
    return candidates[np.argsort(-scores, kind="stable")]

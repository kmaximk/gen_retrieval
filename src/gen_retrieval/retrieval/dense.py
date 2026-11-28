import numpy as np
from numpy.typing import NDArray


def _top_rows(
    scores: NDArray[np.floating],
    row_ids: NDArray[np.intp],
    k: int,
) -> NDArray[np.intp]:
    if scores.size == 0:
        return row_ids
    if k < scores.size:
        cutoff = scores.size - k
        threshold = np.partition(scores, cutoff)[cutoff]
        candidates = np.flatnonzero(scores >= threshold)
        row_ids, scores = row_ids[candidates], scores[candidates]
    return row_ids[np.lexsort((row_ids, -scores))[:k]]


def exact_top(
    doc_emb: NDArray[np.float32 | np.float64],
    query_emb: NDArray[np.float32 | np.float64],
    k: int,
) -> NDArray[np.intp]:
    if doc_emb.ndim != 2 or query_emb.ndim != 1:
        raise ValueError("Expected a 2D document matrix and a 1D query.")
    if doc_emb.shape[1] != query_emb.shape[0]:
        raise ValueError("Document and query dimensions must match.")
    if not 1 <= k <= doc_emb.shape[0]:
        raise ValueError("k must be between 1 and the number of documents.")

    scores = doc_emb @ query_emb
    return _top_rows(scores, np.arange(doc_emb.shape[0], dtype=np.intp), k)

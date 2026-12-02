from collections.abc import Sequence, Set


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Set[str],
    k: int,
) -> float:
    if k < 1 or not relevant_ids:
        raise ValueError(
            "Recall requires a positive cutoff and relevant documents."
        )
    return len(relevant_ids & set(ranked_ids[:k])) / len(relevant_ids)


def neighbor_recall_at_k(
    approximate: Sequence[int],
    exact: Sequence[int],
    k: int,
) -> float:
    if not 1 <= k <= len(exact):
        raise ValueError("The exact ranking must contain at least k results.")
    return len(set(exact[:k]).intersection(approximate[:k])) / k


def reciprocal_rank_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Set[str],
    k: int,
) -> float:
    if k < 1:
        raise ValueError("Reciprocal rank requires a positive cutoff.")
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0

import numpy as np
import pytest

from gen_retrieval.embeddings.colbert import TokenVectors
from gen_retrieval.retrieval.maxsim import maxsim_scores, rerank_maxsim
from gen_retrieval.retrieval.metrics import reciprocal_rank_at_k


def test_maxsim_uses_best_document_token_for_each_query_token():
    query = np.eye(2, dtype=np.float32)
    documents = [
        np.array([[-0.6, -0.8], [-1, 0]], dtype=np.float32),
        np.array([[0.8, 0.6]], dtype=np.float32),
        np.eye(2, dtype=np.float32),
    ]
    np.testing.assert_allclose(
        maxsim_scores(query, documents), [-0.6, 1.4, 2.0]
    )
    with pytest.raises(ValueError):
        maxsim_scores(query, [np.empty((0, 2), dtype=np.float32)])


def test_rerank_preserves_candidates_and_breaks_ties_by_ann_order():
    query = np.array([[1, 0]], dtype=np.float32)
    documents = TokenVectors(
        np.array([[1, 0], [0, 1], [1, 0], [-1, 0]], dtype=np.float32),
        np.arange(5, dtype=np.int64),
    )
    candidates = np.array([1, 2, 0], dtype=np.intp)
    assert rerank_maxsim(query, candidates, documents).tolist() == [2, 0, 1]


def test_reciprocal_rank_counts_only_the_first_hit_in_the_cutoff():
    ranked = ["distractor", "answer", "also relevant"]
    gold = {"answer", "also relevant"}
    assert reciprocal_rank_at_k(ranked, gold, 1) == 0.0
    assert reciprocal_rank_at_k(ranked, gold, 3) == 0.5

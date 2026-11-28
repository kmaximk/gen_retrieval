"""Check IVF candidate selection and the two kinds of recall."""

import numpy as np
import pytest

from gen_retrieval.retrieval.dense import exact_top
from gen_retrieval.retrieval.ivf import IVFIndex
from gen_retrieval.retrieval.metrics import neighbor_recall_at_k, recall_at_k


def test_full_probe_matches_exact_on_normalized_vectors():
    rng = np.random.default_rng(7)
    documents = rng.standard_normal((301, 16), dtype=np.float32)
    documents /= np.linalg.norm(documents, axis=1, keepdims=True)
    index = IVFIndex.fit(documents, n_clusters=12, iterations=4)

    for query in documents[:16]:
        approx, count = index.search(query, k=20, nprobe=12)
        assert count == len(documents)
        np.testing.assert_array_equal(
            approx, exact_top(documents, query, k=20)
        )


def test_ivf_scores_only_the_selected_group_and_can_return_fewer_than_k():
    documents = np.array([[1, 0], [1, 0], [-1, 0], [-1, 0]], dtype=np.float32)
    index = IVFIndex.fit(documents, n_clusters=2, seed=42)
    rows, count = index.search(documents[0], k=3, nprobe=1)
    assert count == 2
    assert rows.tolist() == [0, 1]


def test_exact_top_preserves_corpus_order_at_a_tied_cutoff():
    documents = np.array([[0, 1], [1, 0], [1, 0], [-1, 0]], dtype=np.float32)
    assert exact_top(documents, documents[1], k=1).tolist() == [1]


def test_relevance_and_exact_neighbor_recall_measure_different_things():
    assert (
        recall_at_k(["distractor", "answer"], {"answer", "missing"}, 2) == 0.5
    )
    assert recall_at_k(["answer", "answer"], {"answer", "missing"}, 2) == 0.5
    assert neighbor_recall_at_k([2, 1], [1, 2], 2) == 1.0
    assert neighbor_recall_at_k([2], [1, 2], 2) == 0.5
    with pytest.raises(ValueError):
        neighbor_recall_at_k([2], [1], 2)

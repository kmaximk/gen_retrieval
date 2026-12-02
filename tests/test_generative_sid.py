import numpy as np
import pytest
import torch
from torch.nn import functional as F

from gen_retrieval.retrieval.tiger.model import (
    PrefixIndex,
    SemanticDecoder,
    generate_rows,
)
from gen_retrieval.retrieval.tiger.semantic_ids import (
    disambiguate,
    residual_kmeans_ids,
)
from gen_retrieval.retrieval.tiger.training_data import build_training_pairs


def test_semantic_ids_keep_collision_prefix_and_assign_unique_suffixes():
    codes = np.array([[0, 7], [1, 0], [0, 7], [0, 7]], dtype=np.int64)
    assert disambiguate(codes).tolist() == [
        [0, 7, 0],
        [1, 0, 0],
        [0, 7, 1],
        [0, 7, 2],
    ]
    vectors = np.array([[1, 0], [-1, 0], [1, 0], [0, 1]], dtype=np.float32)
    ids = residual_kmeans_ids(vectors, centroids=2, levels=2, iterations=2)
    assert np.unique(ids, axis=0).shape == (4, 3)
    np.testing.assert_array_equal(ids[0, :-1], ids[2, :-1])


def test_trie_beam_matches_full_sequence_scoring_when_it_can_keep_all_prefixes():
    torch.manual_seed(7)
    codes = np.array([[0, 0], [0, 2], [1, 2], [2, 1]], dtype=np.int64)
    sizes = [3, 3]
    index = PrefixIndex.from_codes(codes, sizes)
    model = SemanticDecoder(4, sizes, hidden=8).eval()
    queries = torch.randn(2, 4)
    beam = generate_rows(model, queries, index, k=8, beam=8)
    inputs = torch.from_numpy(codes)
    for query, ranking in zip(queries, beam, strict=True):
        logits = model(query.expand(len(codes), -1), inputs)
        log_prob = sum(
            F.log_softmax(scores, dim=-1)
            .gather(1, inputs[:, level, None])
            .squeeze(1)
            for level, scores in enumerate(logits)
        )
        assert ranking == log_prob.argsort(descending=True).tolist()
    with pytest.raises(ValueError, match="unique"):
        PrefixIndex.from_codes(codes[[0, 0]], sizes)


def test_training_pair_builder_excludes_heldout_attributes():
    pairs = build_training_pairs(
        {"Ana": "Ana likes Apples, Bagels, Art and Tea."},
        ["WHO LIKES APPLES?"],
    )
    assert pairs.queries == ["Who likes bagels?"]
    assert pairs.query_rows.tolist() == pairs.document_rows.tolist() == [0]

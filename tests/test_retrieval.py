import json
from pathlib import Path
import tempfile
import unittest

import faiss
import numpy as np

from gen_retrieval.retrieval.evaluation import evaluate_run, read_qrels
from gen_retrieval.retrieval.faiss_search import build_index, exact_overlap, make_run, search


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(42)
        self.documents = rng.normal(size=(50, 16)).astype(np.float32)
        self.documents /= np.linalg.norm(self.documents, axis=1, keepdims=True)
        self.queries = rng.normal(size=(4, 16)).astype(np.float32)
        self.queries /= np.linalg.norm(self.queries, axis=1, keepdims=True)

    def test_exact_matches_numpy_cosine_and_preserves_ids(self):
        scores, positions = search(build_index(self.documents), self.queries, 5)
        cosine = self.queries @ self.documents.T
        expected = np.argsort(-cosine, axis=1)[:, :5]
        np.testing.assert_array_equal(positions, expected)
        np.testing.assert_allclose(scores, np.take_along_axis(cosine, expected, axis=1), atol=1e-6)
        doc_ids = [f"person {i}" for i in range(50)]
        run = make_run(scores, positions, [f"query {i}" for i in range(4)], doc_ids)
        self.assertEqual(list(run["query 0"]), [doc_ids[i] for i in expected[0]])

    def test_hnsw_and_saved_index(self):
        index = build_index(self.documents, "hnsw", hnsw_m=16, ef_search=100)
        scores, positions = search(index, self.queries, 5)
        _, exact = search(build_index(self.documents), self.queries, 5)
        self.assertEqual(exact_overlap(exact, positions, [1, 5]), {"overlap@1": 1.0, "overlap@5": 1.0})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "index.faiss"
            faiss.write_index(index, str(path))
            restored_scores, restored_positions = search(faiss.read_index(str(path)), self.queries, 5)
        np.testing.assert_array_equal(positions, restored_positions)
        np.testing.assert_allclose(scores, restored_scores)

    def test_metrics_account_for_multiple_positives(self):
        qrels = {"query 1": {"doc a": 1, "doc b": 1}, "query 2": {"doc c": 1}}
        run = {"query 1": {"doc a": 1.0, "doc x": 0.5}, "query 2": {"doc x": 1.0, "doc c": 0.5}}
        metrics = evaluate_run(qrels, run, [1, 2])
        self.assertAlmostEqual(metrics["R@1"], 0.25)
        self.assertAlmostEqual(metrics["R@2"], 0.75)
        self.assertAlmostEqual(metrics["RR@2"], 0.75)
        with self.assertRaisesRegex(ValueError, "missing"):
            evaluate_run(qrels, {"query 1": run["query 1"]}, [1])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "normalized"):
            build_index(self.documents * 2)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            search(build_index(self.documents), np.ones((1, 3)), 1)
        with self.assertRaisesRegex(ValueError, "top_k"):
            search(build_index(self.documents), self.queries, 51)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            build_index(self.documents, "typo")

    def test_qrels_must_match_embedding_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "qrels.jsonl"
            path.write_text(json.dumps({"query-id": "q1", "corpus-id": "missing", "score": 1}) + "\n")
            with self.assertRaisesRegex(ValueError, "absent"):
                read_qrels(path, ["q1"], ["d1"])


if __name__ == "__main__":
    unittest.main()

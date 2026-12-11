import io
import json
import tarfile
from collections import Counter

import pytest

from experiments.msmarco import benchmark
from experiments.msmarco.analyzer import make_analyzer, simple_words
from experiments.msmarco.evaluate import evaluate


def test_limit_cli_uses_the_limit_experiment(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from experiments.limit import benchmark as limit_benchmark

    data = tmp_path / "data"
    report = tmp_path / "runs" / "limit-project.json"
    monkeypatch.setattr(limit_benchmark, "run_limit", lambda path: {"data": str(path)})
    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark", "limit", "--limit-dir", str(data),
            "--work-dir", str(tmp_path), "--analyzer", "regex",
        ],
    )

    benchmark.main()

    assert json.loads(report.read_text(encoding="utf-8")) == {"data": str(data)}


def test_project_pipeline_uses_original_ids_and_trec_order(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "MSMARCO_DOCUMENTS", 3)
    monkeypatch.setattr(benchmark, "MSMARCO_QUERIES", 2)
    contents = b"19\tred blue\n7\tblue red\n42\tgreen\n"
    with tarfile.open(tmp_path / "collection.tar.gz", "w:gz") as archive:
        member = tarfile.TarInfo("data/collection.tsv")
        member.size = len(contents)
        archive.addfile(member, io.BytesIO(contents))
    (tmp_path / "topics.tsv").write_text("1\tred\n2\tgreen\n", encoding="utf-8")
    (tmp_path / "qrels.tsv").write_text("1 0 7 1\n2 0 42 1\n", encoding="utf-8")

    pytest.importorskip("torch")
    benchmark.run_msmarco(tmp_path, 0.82, 0.68, threads=2, analyzer="regex")

    run = (tmp_path / "runs" / "project-bm25.trec").read_text().splitlines()
    assert [line.split()[:4] for line in run] == [
        ["1", "Q0", "19", "1"],
        ["1", "Q0", "7", "2"],
        ["2", "Q0", "42", "1"],
    ]
    report = json.loads((tmp_path / "runs" / "project-metrics.json").read_text())
    assert report["metrics_in_run_order"]["mrr@10"] == 0.75
    assert evaluate(tmp_path / "qrels.tsv", tmp_path / "runs" / "project-bm25.trec") == {
        "recip_rank": 0.75,
        "recall_100": 1.0,
        "recall_1000": 1.0,
    }


def test_english_analysis():
    pytest.importorskip("Stemmer")
    pytest.importorskip("regex")
    analyze = make_analyzer("english")
    assert analyze("The dogs’ and cat's toys cost 1,230.45 in İstanbul.") == [
        "dog", "cat", "toi", "cost", "1,230.45", "istanbul",
    ]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bm25_uses_query_counts_and_breaks_cutoff_ties_by_external_id(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from experiments.msmarco.bm25 import BM25Index, BM25Ranker

    queries = [
        Counter({"red": 1}),
        Counter({"red": 1, "blue": 1}),
        Counter({"red": 2}),
        Counter(),
    ]
    index = BM25Index.build(
        [(2, "red blue"), (10, "red"), (3, "red")],
        queries,
        simple_words,
        k1=0,
    )
    ranker = BM25Ranker(index, torch.device(device))
    assert ranker.rank_batch(queries, 2) == [[1, 0], [0, 1], [1, 0], []]
    assert index.postings["red", 2][1].tolist() == pytest.approx(
        2 * index.postings["red", 1][1]
    )


def test_evaluator_uses_scores_and_counts_missing_queries(tmp_path):
    qrels = tmp_path / "qrels.tsv"
    qrels.write_text("1 0 42 1\n2 0 7 1\n", encoding="utf-8")
    run = tmp_path / "run.trec"
    run.write_text("1 Q0 42 1 1 fixture\n1 Q0 99 2 2 fixture\n", encoding="utf-8")
    assert evaluate(qrels, run) == {
        "recip_rank": 0.25,
        "recall_100": 0.5,
        "recall_1000": 0.5,
    }

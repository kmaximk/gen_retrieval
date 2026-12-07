import io
import tarfile

import pytest

from experiments.msmarco import benchmark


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

    benchmark.run_msmarco(tmp_path, 1.5, 0.75, threads=2)

    run = (tmp_path / "runs" / "project-bm25.trec").read_text().splitlines()
    assert [line.split()[:4] for line in run] == [
        ["1", "Q0", "19", "1"],
        ["1", "Q0", "7", "2"],
        ["2", "Q0", "42", "1"],
    ]
    assert benchmark.quality([([19, 7], {7}), ([42], {42})])["mrr@10"] == 0.75


def test_query_vocabulary_keeps_global_frequency_and_document_norm():
    model = benchmark.QueryVocabularyBM25(
        ["red red blue", "red blue blue blue", "green"],
        {"red"},
        k1=1.5,
        b=0.75,
    )
    ranking = model.rank("red red", 2)
    assert [row for row, _ in ranking] == [0, 1]
    assert ranking[0][1] == pytest.approx(2 * model.rank("red", 1)[0][1])
    assert model.rank("blue", 1) == []


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_topk_matches_cpu_at_ties_and_with_repeated_terms(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    model = benchmark.QueryVocabularyBM25(
        ["blue", "red", "red", "blue", "red blue green", "green"],
        {"red", "blue", "green"},
        k1=0,
    )
    search = benchmark.TorchBM25(model, device)
    queries = ("red blue", "blue red", "red red blue", "green", "missing", "")

    for k in (1, 2, 4, 1000):
        assert search.rank_batch(queries, k) == [model.rank(q, k) for q in queries]

import csv
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import T5Config, T5ForConditionalGeneration, T5Model

from . import __main__ as cli
from . import data, fetch, vectors
from .artifacts import digest, positions, read_json, write_json
from .evaluate import evaluate, metrics, rerank
from .index import Index, build_index, code_shape, residual_codes
from .model import Tiger
from .train import train, training_targets, validate, validation_sample


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny_t5(*args, **kwargs):
    return T5Model(T5Config(
        vocab_size=32, d_model=16, d_ff=32, d_kv=4, num_heads=2,
        num_layers=1, num_decoder_layers=1, dropout_rate=0.1,
    ))


class Tokenizer:
    pad_token_id = 0

    def __call__(self, texts, max_length, **kwargs):
        output = np.zeros((len(texts), max_length), dtype=int)
        for i, text in enumerate(texts):
            output[i, :2] = [len(text) % 29 + 2, 1]
        return {"input_ids": output}


def test_constrained_beam_matches_exhaustive_teacher_forcing():
    torch.manual_seed(7)
    valid = np.array([[True, False, True], [False] * 3, [True, True, True]])
    model = Tiger(tiny_t5(), valid).eval()
    queries = torch.tensor([[2, 3, 1], [4, 1, 0]])
    choices = np.flatnonzero(valid)
    with torch.no_grad():
        expected = []
        for query in queries:
            scores = {sid: model(query[None], torch.tensor([sid])).item() for sid in choices}
            expected.append(sorted(scores, key=scores.get))
    assert model.route(queries, 5, 5).tolist() == expected
    assert model.route(queries, 2, 2).tolist() == [row[:2] for row in expected]
    with pytest.raises(ValueError, match="occupied"):
        model.route(queries, 6, 6)


def test_collisions_keep_documents_and_deduplicate_only_training_targets():
    ids = np.array([45, 80, 52, 94])
    index = Index.build(ids, np.array([2, 0, 0, 2]), (2, 2), 42)
    pairs = np.array([[1, 52], [1, 80], [1, 94], [2, 45]])
    assert training_targets(pairs, index).tolist() == [[1, 0], [1, 2], [2, 2]]
    _, owners, codes = validation_sample(pairs, index, 2)
    assert owners.tolist() == [0, 0, 0, 1]
    assert codes.tolist() == [0, 0, 2, 2]
    rows = index.candidates(np.array([2, 0]))
    assert sorted(rows) == list(range(4))
    assert set(ids[rows[:2]]) == {45, 94}
    assert index.stats()["shared_document_fraction"] == 1
    perm = np.array([3, 0, 2, 1])
    other = Index.build(ids[perm], index.codes[perm], (2, 2), 42)
    capped = other.candidates(np.array([2, 0]), 3)
    assert other.ids[capped].tolist() == ids[rows[:3]].tolist()
    with pytest.raises(ValueError, match="Missing"):
        positions(ids, np.array([999]))
    with pytest.raises(ValueError, match="duplicate"):
        positions(np.array([1, 1]), np.array([1]))


def test_coverage_counts_distinct_documents_and_averages_by_query():
    class FixedRoutes:
        def eval(self):
            pass

        def route(self, query, top, beam):
            return torch.tensor([[2, 0], [0, 2]])

    sample = (np.array([0, 1]), np.array([0, 0, 0, 1]), np.array([2, 2, 0, 2]))
    result = validate(
        FixedRoutes(), np.ones((2, 3)), sample, np.array([10, 0, 50]), [1, 2], 2, "cpu", 2,
    )
    assert result["validation_coverage"] == {"1": pytest.approx(1 / 3), "2": 1.0}
    assert result["mean_candidates"] == {"1": 30, "2": 60}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_large_beam_only_returns_different_occupied_ids(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    occupied = np.ones((16, 16), dtype=bool)
    occupied[::3, ::2] = False
    tiger = Tiger(tiny_t5(), occupied).to(device).eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        predicted = tiger.route(torch.tensor([[2, 1], [4, 1]], device=device), 128, 128).cpu().numpy()
    assert predicted.shape == (2, 128)
    assert occupied.ravel()[predicted].all()
    assert all(len(set(row)) == 128 for row in predicted)


def test_residual_codes_match_codebooks_across_blocks():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    shape = code_shape(len(x), 5)
    codes, first, second = residual_codes(x, shape, 32, 4, 42, "cpu", block=7)
    a = np.linalg.norm(x[:, None] - first, axis=2).argmin(axis=1)
    b = np.linalg.norm((x - first[a])[:, None] - second, axis=2).argmin(axis=1)
    np.testing.assert_array_equal(codes, a * shape[1] + b)
    assert len(np.unique(codes)) < len(x)
    x[0] = 0
    with pytest.raises(ValueError, match="normalized"):
        residual_codes(x, shape, 32, 4, 42, "cpu")


def test_dot_order_ties_and_binary_metrics():
    store = torch.tensor([[0., 1.], [1., 0.], [1., 0.]])
    rows = rerank(store, torch.tensor([1., 0.]), np.array([0, 2, 1]))
    assert rows.tolist() == [2, 1, 0]
    scores = metrics(rows, {1, 9})
    assert scores["mrr@10"] == scores["recall@10"] == 0.5
    assert scores["ndcg@10"] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert all(value == 0 for value in metrics(rows, {3}).values())


IDS = [4, 10, 9, 7, 3, 11, 0, 6, 2, 1, 5, 8]


def fixture_data(tmp_path: Path, dataset: str, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setitem(data.DOCUMENTS, dataset, len(IDS))
    monkeypatch.setitem(data.DEV_QUERIES, dataset, 2)
    monkeypatch.setattr(vectors, "DIMENSION", 4)
    lookup = "D" if dataset == "orcas" else ""
    validation = next(f"valid {i}" for i in range(1000) if data.held_out(f"valid {i}"))
    train_q = {i: f"train {i}" for i in range(1, 8)}
    assert not any(data.held_out(text) for text in train_q.values())
    train_q[8] = "ＦＯＯ   qa"
    train_q[10] = train_q[11] = validation
    pairs = [(qid, qid) for qid in train_q] + [(1, 5), (10, 2)]
    monkeypatch.setitem(data.TRAIN_PAIRS, dataset, len(pairs))
    lines = [
        "".join(f"{q}\t{text}\n" for q, text in train_q.items()),
        "".join(f"{q} 0 {lookup}{d} 1\n" for q, d in pairs) + f"1 0 {lookup}3 0\n",
        "7\tfoo Qa\n9\tbar\n",
        f"7 0 {lookup}0 1\n7 0 {lookup}4 1\n9 0 {lookup}1 1\n",
    ]
    for name, text in zip(data.FILES[dataset], lines, strict=True):
        contents = text.encode()
        (raw / name).write_bytes(gzip.compress(contents) if name.endswith(".gz") else contents)
    if dataset == "orcas":
        docs = "".join(f"D{did}\turl\t\titem {did}\n" for did in IDS)
        (raw / "msmarco-docs.tsv.gz").write_bytes(gzip.compress(docs.encode()))
    return raw


def passage_vectors(out: Path):
    out.mkdir()
    artifacts = {}
    for name, ids, axes in (
        ("corpus", IDS, np.array(IDS) % 4),
        ("queries", [9, 100000, 7], [1, 3, 0]),
    ):
        matrix = np.eye(4, dtype=np.float32)[axes]
        vector_path = out / f"{name}.npy"
        id_path = out / f"{name}_ids.json"
        np.save(vector_path, matrix)
        write_json(id_path, list(map(str, ids)))
        artifacts[name] = {
            "vectors": vector_path.name, "ids": id_path.name, "shape": matrix.shape,
            "vectors_sha256": digest(vector_path), "ids_sha256": digest(id_path),
        }
    write_json(out / "manifest.json", {
        "format_version": 1, "status": "complete", "encoder": vectors.ENCODER,
        "artifacts": artifacts,
    })


class MockEncoder:
    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.inputs = []

    def encode(self, texts, **kwargs):
        if self.fail_at == len(self.inputs):
            raise RuntimeError("interrupted")
        self.inputs.extend(texts)
        axes = []
        for text in texts:
            if text.startswith("title: none | text: item "):
                axes.append(int(text.split()[-1]) % 4)
            else:
                assert text.startswith("task: search result | query: ")
                axes.append(int(text.endswith("bar")))
        return torch.eye(4)[axes]


def test_encoding_resumes_from_last_complete_chunk(tmp_path, monkeypatch):
    raw = fixture_data(tmp_path, "orcas", monkeypatch)
    out = tmp_path / "vectors"
    with pytest.raises(RuntimeError, match="interrupted"):
        vectors.encode_orcas(raw, out, MockEncoder(fail_at=4), 2, 4)
    assert not (out / "manifest.json").exists()
    with pytest.raises(ValueError, match="resume"):
        vectors.encode_orcas(raw, out, MockEncoder(), 1, 4)
    encoder = MockEncoder()
    vectors.encode_orcas(raw, out, encoder, 2, 4)
    assert len(encoder.inputs) == len(IDS) - 4 + 2
    matrix, ids = vectors.corpus(out, "orcas")
    assert ids.tolist() == IDS
    np.testing.assert_array_equal(matrix.argmax(axis=1), ids % 4)


def test_local_encoder_uses_only_the_pinned_snapshot(tmp_path, monkeypatch):
    module = SimpleNamespace(SentenceTransformer=lambda path, **options: (path, options))
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    with pytest.raises(ValueError, match="snapshot"):
        vectors.gemma("cpu", tmp_path)
    snapshot = tmp_path / vectors.ENCODER["config"]["revision"]
    snapshot.mkdir()
    with pytest.raises(FileNotFoundError):
        vectors.gemma("cpu", snapshot)
    for name in ("model.safetensors", "modules.json", "config.json", "tokenizer.json"):
        (snapshot / name).touch()
    path, options = vectors.gemma("cpu", snapshot)
    assert path == str(snapshot)
    assert options["local_files_only"] and options["revision"] is None


def test_manifest_and_id_checks(tmp_path, monkeypatch):
    out = tmp_path / "vectors"
    monkeypatch.setattr(vectors, "DIMENSION", 4)
    passage_vectors(out)
    assert vectors.dev_vectors(out, ["7", "9"]).argmax(axis=1).tolist() == [0, 1]
    with pytest.raises(ValueError, match="missing"):
        vectors.dev_vectors(out, ["900"])
    with pytest.raises(ValueError, match="Document"):
        data.doc_id("7", "orcas")
    with pytest.raises(ValueError, match="document ID"):
        data.doc_id("D7", "passage")
    (out / "queries_ids.json").write_text("[]")
    with pytest.raises(ValueError, match="Checksum"):
        vectors.dev_vectors(out, ["7"])


@pytest.mark.parametrize("dataset", ["passage", "orcas"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_pipeline_resume_and_dev_metrics(tmp_path, monkeypatch, dataset, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    raw = fixture_data(tmp_path, dataset, monkeypatch)
    prepared, embeddings = tmp_path / "data", tmp_path / "vectors"
    data.prepare(dataset, raw, prepared, Tokenizer(), 8)
    report = read_json(prepared / "manifest.json")
    assert report["excluded_queries"] == (2 if dataset == "passage" else 1)
    assert report["validation_queries"] == 2
    assert report["train_queries"] == (6 if dataset == "passage" else 7)
    if dataset == "orcas":
        vectors.encode_orcas(raw, embeddings, MockEncoder(), 2, 4)
    else:
        passage_vectors(embeddings)
    index = tmp_path / "index"
    build_index(dataset, prepared, embeddings, index, 3, 42, device, iterations=4)
    monkeypatch.setattr(T5Model, "from_pretrained", tiny_t5)
    options = dict(
        seed=42, epochs=2, lr=1e-3, batch_size=3, device=device, buckets=[1, 2],
        beam=4, checkpoint_every=2, validation_queries=2, route_batch_size=2,
    )
    run = tmp_path / "run"
    train(dataset, prepared, index, run, steps_per_job=1, **options)
    assert not read_json(run / "training.json")["complete"]
    with pytest.raises(ValueError, match="Checkpoint"):
        train(dataset, prepared, index, run, **{**options, "seed": 99})
    checkpoint = run / "state.pt"
    common = dict(buckets=[1, 2], beam=4, device=device, cap=2, write_run=True)
    with pytest.raises(ValueError, match="Finish training"):
        evaluate(dataset, prepared, embeddings, index, checkpoint, tmp_path / "dev", **common)
    train(dataset, prepared, index, run, **options)
    train(dataset, prepared, index, tmp_path / "reference", **options)
    restored = torch.load(checkpoint, weights_only=True)
    reference = torch.load(tmp_path / "reference" / "state.pt", weights_only=True)
    assert restored["step"] == restored["total_steps"] == reference["step"]
    for name, tensor in restored["model"].items():
        tolerances = {"rtol": 0, "atol": 0} if device == "cpu" else {}
        torch.testing.assert_close(tensor, reference["model"][name], **tolerances)

    out = tmp_path / "dev"
    evaluate(dataset, prepared, embeddings, index, checkpoint, out, **common)
    summary = read_json(out / "manifest.json")
    assert summary["queries"] == 2
    assert summary["metrics"]["2"]["candidates"] == 2
    with gzip.open(out / "queries.jsonl.gz", "rt") as source:
        records = [json.loads(line) for line in source]
    assert [row["qid"] for row in records] == ["7", "9"]
    with gzip.open(out / "dot-b2.trec.gz", "rt") as source:
        run_rows = [line.split() for line in source]
    assert len(run_rows) == 4
    assert all(row[2].startswith("D") == (dataset == "orcas") for row in run_rows)
    if device == "cpu":
        from experiments.msmarco.evaluate import evaluate as trec_evaluate

        qrels = raw / data.FILES[dataset][-1]
        if dataset == "orcas":
            (tmp_path / "gold.tsv").write_bytes(gzip.decompress(qrels.read_bytes()))
            qrels = tmp_path / "gold.tsv"
        run_path = tmp_path / "dot.trec"
        run_path.write_bytes(gzip.decompress((out / "dot-b2.trec.gz").read_bytes()))
        trec = trec_evaluate(qrels, run_path)
        measured = summary["metrics"]["2"]
        assert measured["mrr@10"] == trec["recip_rank"]
        assert measured["recall@100"] == trec["recall_100"]
        assert measured["recall@1000"] == trec["recall_1000"]
    for row in records:
        assert len(set(row["sid"])) == 2
        result = row["results"]["2"]
        assert result["full_coverage"] >= result["coverage"] == result["recall@10"]
        assert result["coverage"] == result["sid_recall@10"]


def test_index_checks_dev_ids_before_clustering(tmp_path, monkeypatch):
    raw = fixture_data(tmp_path, "passage", monkeypatch)
    data.prepare("passage", raw, tmp_path / "data", Tokenizer())
    embeddings = tmp_path / "vectors"
    passage_vectors(embeddings)
    write_json(embeddings / "queries_ids.json", ["1", "2", "7"])
    manifest = read_json(embeddings / "manifest.json")
    manifest["artifacts"]["queries"]["ids_sha256"] = digest(embeddings / "queries_ids.json")
    write_json(embeddings / "manifest.json", manifest)
    with pytest.raises(ValueError, match="missing dev"):
        build_index("passage", tmp_path / "data", embeddings, tmp_path / "index", 3, 42, "cpu")
    assert not (tmp_path / "index" / "manifest.json").exists()


def test_passage_fetch_uses_only_train_queries_from_archive(tmp_path, monkeypatch):
    with tarfile.open(tmp_path / "queries.tar.gz", "w:gz") as archive:
        for name in ("queries.dev.tsv", "data/queries.train.tsv"):
            record = tarfile.TarInfo(name)
            body = name.encode()
            record.size = len(body)
            archive.addfile(record, io.BytesIO(body))
    monkeypatch.setitem(fetch.MD5, "queries.tar.gz", (digest(tmp_path / "queries.tar.gz", "md5"),))
    for name in ("qrels.train.tsv", "topics.tsv", "qrels.tsv"):
        (tmp_path / name).write_bytes(b"synthetic")
    train_checksum = digest(tmp_path / "qrels.train.tsv", "md5")
    monkeypatch.setitem(fetch.MD5, "qrels.train.tsv", (train_checksum,))
    fetch.fetch("passage", tmp_path)
    assert (tmp_path / "queries.train.tsv").read_text() == "data/queries.train.tsv"
    assert not (tmp_path / "queries.dev.tsv").exists()
    (tmp_path / "queries.tar.gz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        fetch.fetch("passage", tmp_path)


def test_cli_with_local_checkpoint_and_tokenizer(tmp_path, monkeypatch, capsys):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from . import train as training

    path = tmp_path / "tiny"
    T5ForConditionalGeneration(tiny_t5().config).save_pretrained(path)
    tokenizer = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "train": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(path)
    for module in (data, cli, training):
        monkeypatch.setattr(module, "T5", str(path))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    root = tmp_path / "passage"
    root.mkdir()
    fixture_data(root, "passage", monkeypatch)
    passage_vectors(tmp_path / "embeddings")

    def invoke(stage, *args):
        argv = ["tiger", stage, "passage", "--work-dir", str(tmp_path), *args]
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()

    embeddings = ["--embeddings", str(tmp_path / "embeddings")]
    settings = ["--size", "3", "--buckets", "1", "2", "--beam", "4"]
    invoke("prepare")
    invoke("index", "--size", "3", "--iterations", "4", *embeddings)
    invoke("train", "--epochs", "1", *settings)
    capsys.readouterr()
    invoke("report", "--validation")
    curve = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    assert [point["step"] for point in curve if point["B"] == "1"] == ["0", "1"]
    assert all(float(point["mean_candidates"]) > 0 for point in curve)
    assert all(not Path(point["file"]).is_absolute() for point in curve)
    invoke("evaluate", *settings, *embeddings)
    capsys.readouterr()
    invoke("report")
    results = list(csv.DictReader(io.StringIO(capsys.readouterr().out), delimiter="\t"))
    assert [row["B"] for row in results] == ["1", "2"]
    assert all(row["coverage"] == row["full_coverage"] for row in results)
    assert all(row["cap"] == "all" for row in results)
    assert all(not Path(row["file"]).is_absolute() for row in results)
    assert float(results[1]["coverage"]) >= float(results[0]["coverage"])
    table_path = tmp_path / "results" / "passage.tsv"
    invoke("report", "--output", str(table_path))
    with table_path.open(encoding="utf-8") as file:
        assert list(csv.DictReader(file, delimiter="\t")) == results
    with pytest.raises(FileExistsError):
        invoke("report", "--output", str(table_path))
    with pytest.raises(FileExistsError):
        invoke("index", "--size", "3", *embeddings)
    with pytest.raises(SystemExit):
        invoke("train", "--buckets", "2", "--beam", "1")

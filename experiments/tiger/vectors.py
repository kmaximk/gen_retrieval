import gzip
import json
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .artifacts import digest, new_stage, read_json, runtime, write_json
from .data import DEV_QUERIES, DOCUMENTS, FILES, doc_id, queries

ENCODER = {
    "backend": "sentence-transformers",
    "config": {
        "model": "google/embeddinggemma-2",
        "revision": "f9972ac22e696a105c482202646979e33e4b5a1e",
        "dtype": "bfloat16",
        "max_length": 1024,
    },
    "query_prefix": "task: search result | query: ",
    "document_template": "title: {title} | text: {text}",
    "text_only": True, "normalization": "l2", "output_dtype": "float32",
}
DIMENSION = 768


def load_matrix(root: Path, name: str) -> tuple[np.ndarray, list[str]]:
    manifest = read_json(root / "manifest.json")
    if manifest.get("status") != "complete" or manifest["format_version"] != 1:
        raise ValueError(f"Incomplete or unknown embedding format in {root}.")
    encoder = manifest["encoder"]
    for key, expected in ENCODER.items():
        if key == "config":
            if all(encoder[key].get(k) == v for k, v in expected.items()):
                continue
        elif encoder.get(key) == expected:
            continue
        raise ValueError(f"Incompatible encoder field {key}.")
    info = manifest["artifacts"][name]
    for key in ("vectors", "ids"):
        if digest(root / info[key]) != info[f"{key}_sha256"]:
            raise ValueError(f"Checksum mismatch for {name} {key}.")
    vectors = np.load(root / info["vectors"], mmap_mode="r", allow_pickle=False)
    ids = json.loads((root / info["ids"]).read_text(encoding="utf-8"))
    if (
        not isinstance(ids, list) or vectors.dtype != np.float32
        or vectors.shape != (len(ids), DIMENSION) or list(vectors.shape) != info["shape"]
    ):
        raise ValueError(f"Invalid vectors or IDs for {name}.")
    return vectors, ids


def corpus(root: Path, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    vectors, raw = load_matrix(root, "corpus")
    if len(raw) != DOCUMENTS[dataset]:
        raise ValueError(f"Expected {DOCUMENTS[dataset]} {dataset} rows, got {len(raw)}.")
    ids = np.fromiter((doc_id(str(item), dataset) for item in raw), np.int32, count=len(raw))
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate corpus IDs.")
    return vectors, ids


def check_norms(vectors: np.ndarray) -> None:
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=0.01):
        raise ValueError("Expected finite, L2-normalized embeddings.")


def dev_vectors(root: Path, qids: list[str]) -> np.ndarray:
    vectors, ids = load_matrix(root, "queries")
    lookup = {str(qid): i for i, qid in enumerate(ids)}
    if len(lookup) != len(ids) or set(qids).difference(lookup):
        raise ValueError("Duplicate query IDs or missing dev query embeddings.")
    selected = vectors[[lookup[qid] for qid in qids]]
    check_norms(selected)
    return selected


def documents(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            did, _, title, body = line.rstrip("\r\n").split("\t", 3)
            doc_id(did, "orcas")
            yield did, ENCODER["document_template"].format(title=title.strip() or "none", text=body)


def gemma(device: str, snapshot: Path | None = None):
    from sentence_transformers import SentenceTransformer

    config = ENCODER["config"]
    if snapshot is not None:
        if snapshot.name != config["revision"]:
            raise ValueError(f"Expected a Hugging Face snapshot named {config['revision']}.")
        for name in ("model.safetensors", "modules.json", "config.json", "tokenizer.json"):
            if not (snapshot / name).is_file():
                raise FileNotFoundError(snapshot / name)
    return SentenceTransformer(
        str(snapshot) if snapshot else config["model"],
        revision=None if snapshot else config["revision"],
        local_files_only=snapshot is not None, device=device,
        config_kwargs={"vision_config": None, "audio_config": None},
        model_kwargs={"dtype": torch.bfloat16},
    )


def encode_orcas(raw: Path, out: Path, model, batch_size: int, chunk_size: int = 4096) -> None:
    start = perf_counter()
    new_stage(out)
    docs, topics = raw / "msmarco-docs.tsv.gz", raw / FILES["orcas"][2]
    inputs = {path.name: digest(path) for path in (docs, topics)}
    config = {"inputs": inputs, "encoder": ENCODER, "batch": batch_size, "chunk": chunk_size}
    progress = out / "progress.json"
    resume = read_json(progress) if progress.exists() else {"config": config, "rows": {}}
    if resume["config"] != config:
        raise ValueError("Cannot resume encoding with different inputs or parameters.")
    artifacts = {}
    dev = ((str(qid), ENCODER["query_prefix"] + text) for qid, text in queries(topics))
    for name, rows, expected in (
        ("corpus", documents(docs), DOCUMENTS["orcas"]),
        ("queries", dev, DEV_QUERIES["orcas"]),
    ):
        vector_path, id_path = out / f"{name}.npy", out / f"{name}_ids.json"
        done = resume["rows"].get(name, 0)
        matrix = np.lib.format.open_memmap(
            vector_path, mode="r+" if done else "w+", dtype=np.float32, shape=(expected, DIMENSION),
        )
        if matrix.shape != (expected, DIMENSION) or matrix.dtype != np.float32:
            raise ValueError("Invalid partial embedding matrix.")
        ids = []
        for chunk in batched(rows, chunk_size):
            begin = len(ids)
            ids.extend(item for item, _ in chunk)
            if len(ids) <= done:
                continue
            if len(ids) > expected:
                raise ValueError(f"Too many {name} rows.")
            embeddings = model.encode(
                [text for _, text in chunk], batch_size=batch_size, prompt="",
                show_progress_bar=False, convert_to_tensor=True,
                processing_kwargs={
                    "text": {"max_length": ENCODER["config"]["max_length"], "truncation": True}
                },
            )
            vectors = torch.nn.functional.normalize(embeddings.float()).cpu().numpy()
            check_norms(vectors)
            matrix[begin:len(ids)] = vectors
            matrix.flush()
            resume["rows"][name] = len(ids)
            write_json(progress, resume)
            print(f"{name} {len(ids):,}/{expected:,}", flush=True)
        if len(ids) != expected or len(set(ids)) != expected:
            raise ValueError(f"Expected {expected} unique {name} IDs.")
        id_path.write_text(json.dumps(ids), encoding="utf-8")
        artifacts[name] = {
            "vectors": vector_path.name, "ids": id_path.name, "shape": list(matrix.shape),
            "vectors_sha256": digest(vector_path), "ids_sha256": digest(id_path),
        }
    write_json(out / "manifest.json", {
        "status": "complete", "format_version": 1, **config, "artifacts": artifacts,
        "runtime": runtime(start),
    })

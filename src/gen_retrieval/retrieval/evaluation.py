import json
from pathlib import Path

import ir_measures
import numpy as np
from ir_measures import R, RR, nDCG

from gen_retrieval.data.jsonl import file_sha256


def load_embeddings(folder: Path):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Embedding calculation is not complete")
    matrices = {}
    ids = {}
    for kind in ("corpus", "queries"):
        artifact = manifest["artifacts"][kind]
        for key in ("vectors", "ids"):
            if file_sha256(folder / artifact[key]) != artifact[f"{key}_sha256"]:
                raise ValueError(f"Embedding artifact checksum mismatch: {kind}/{key}")
        matrices[kind] = np.load(folder / artifact["vectors"], mmap_mode="r", allow_pickle=False)
        ids[kind] = json.loads((folder / artifact["ids"]).read_text())
        if matrices[kind].shape != tuple(artifact["shape"]):
            raise ValueError(f"Unexpected embedding shape: {kind}")
        if len(ids[kind]) != matrices[kind].shape[0] or len(set(ids[kind])) != len(ids[kind]):
            raise ValueError(f"Missing or duplicate embedding IDs: {kind}")
        if not all(isinstance(identifier, str) and identifier for identifier in ids[kind]):
            raise ValueError(f"Invalid embedding IDs: {kind}")
    return matrices, ids, manifest


def read_qrels(path: Path, query_ids: list[str], doc_ids: list[str]) -> dict:
    queries, documents = set(query_ids), set(doc_ids)
    qrels = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            query, document, relevance = row["query-id"], row["corpus-id"], row["score"]
            if query not in queries or document not in documents:
                raise ValueError("Qrels refer to queries or documents absent from the embeddings")
            if not isinstance(relevance, int) or relevance < 0:
                raise ValueError("Expected nonnegative integer relevance labels")
            labels = qrels.setdefault(query, {})
            if document in labels:
                raise ValueError("Duplicate query/document pair in qrels")
            labels[document] = relevance
    if not qrels or any(not any(score > 0 for score in labels.values()) for labels in qrels.values()):
        raise ValueError("Each evaluated query must have at least one positive judgment")
    return qrels


def evaluate_run(qrels: dict, run: dict, cutoffs: list[int]) -> dict:
    if not set(qrels) <= run.keys():
        raise ValueError("Run is missing evaluated queries")
    if not cutoffs or min(cutoffs) < 1:
        raise ValueError("Metric cutoffs must be positive")
    measures = [measure @ k for k in sorted(set(cutoffs)) for measure in (R, RR, nDCG)]
    values = ir_measures.calc_aggregate(measures, qrels, run)
    return {str(measure): float(value) for measure, value in values.items()}

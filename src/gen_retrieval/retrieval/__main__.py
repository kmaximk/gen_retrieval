import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time
import tomllib

import faiss
import numpy as np
from tqdm.auto import tqdm

from gen_retrieval.data.jsonl import file_sha256
from gen_retrieval.retrieval.evaluation import evaluate_run, load_embeddings, read_qrels
from gen_retrieval.retrieval.faiss_search import build_index, exact_overlap, make_run, search


@dataclass(frozen=True)
class SearchConfig:
    embeddings: Path
    qrels: Path
    output: Path
    top_k: int = 100
    cutoffs: tuple[int, ...] = (2, 10, 100)
    threads: int = 4
    query_batch_size: int = 128
    hnsw_m: int = 32
    ef_construction: int = 200
    ef_search: int = 128
    save_indexes: bool = True

    def __post_init__(self):
        if min(self.top_k, self.threads, self.query_batch_size, self.hnsw_m, self.ef_construction, self.ef_search) < 1:
            raise ValueError("Search parameters must be positive")
        if not self.cutoffs or min(self.cutoffs) < 1 or max(self.cutoffs) > self.top_k:
            raise ValueError("Metric cutoffs must be between 1 and top_k")


def run_comparison(config: SearchConfig) -> dict:
    if config.output.exists() and any(config.output.iterdir()):
        raise ValueError("Output is not empty; use another directory for a new experiment")
    matrices, ids, manifest = load_embeddings(config.embeddings)
    qrels = read_qrels(config.qrels, ids["queries"], ids["corpus"])
    if config.top_k > len(ids["corpus"]):
        raise ValueError("top_k exceeds corpus size")
    faiss.omp_set_num_threads(config.threads)
    config.output.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "in_progress",
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(config).items()},
        "packages": {name: version(name) for name in ("faiss-cpu", "numpy", "ir-measures")},
        "platform": platform.platform(),
        "embedding_manifest_sha256": file_sha256(config.embeddings / "manifest.json"),
        "qrels_sha256": file_sha256(config.qrels),
        "encoder": manifest["encoder"],
        "documents": len(ids["corpus"]),
        "queries": len(ids["queries"]),
        "evaluated_queries": len(qrels),
        "timing_mode": "CPU batched search after one warmup batch; includes vector validation, excludes encoding and disk IO",
        "results": {},
    }
    exact_positions = None
    for method in ("exact", "hnsw"):
        print(f"Building {method} index", flush=True)
        started = time.perf_counter()
        index = build_index(matrices["corpus"], method, config.hnsw_m, config.ef_construction, config.ef_search)
        build_seconds = time.perf_counter() - started
        if config.save_indexes:
            faiss.write_index(index, str(config.output / f"{method}.faiss"))
        scores = np.empty((len(ids["queries"]), config.top_k), dtype=np.float32)
        positions = np.empty(scores.shape, dtype=np.int64)
        warmup = matrices["queries"][:config.query_batch_size]
        search(index, warmup, config.top_k)
        elapsed = 0.0
        for offset in tqdm(range(0, len(ids["queries"]), config.query_batch_size), desc=method, unit="batch"):
            batch = matrices["queries"][offset:offset + config.query_batch_size]
            started = time.perf_counter()
            batch_scores, batch_positions = search(index, batch, config.top_k)
            elapsed += time.perf_counter() - started
            scores[offset:offset + len(batch)] = batch_scores
            positions[offset:offset + len(batch)] = batch_positions
        run = make_run(scores, positions, ids["queries"], ids["corpus"])
        (config.output / f"{method}_run.json").write_text(json.dumps(run, ensure_ascii=False) + "\n")
        result = {
            "metrics": evaluate_run(qrels, run, list(config.cutoffs)),
            "build_seconds": build_seconds,
            "batched_search_seconds": elapsed,
            "queries_per_second": len(ids["queries"]) / elapsed,
        }
        if method == "exact":
            exact_positions = positions
        else:
            result["overlap_with_exact"] = exact_overlap(exact_positions, positions, list(config.cutoffs))
        report["results"][method] = result
        (config.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({method: result}, indent=2), flush=True)
        del index
    report["status"] = "complete"
    (config.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare exact and HNSW cosine search with FAISS")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        settings = tomllib.load(stream)
    for name in ("embeddings", "qrels", "output"):
        settings[name] = Path(settings[name])
    run_comparison(SearchConfig(**settings))


if __name__ == "__main__":
    main()

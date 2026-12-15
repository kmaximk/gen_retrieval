import gzip
import json
import math
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .artifacts import check_stage, digest, finish_stage, new_stage, positions, read_json, runtime
from .index import Index
from .train import load_model, token_batch
from .vectors import corpus, dev_vectors


def metrics(ranking: np.ndarray, relevant: set[int]) -> dict[str, float]:
    ranks = [rank for rank, did in enumerate(ranking[:10], 1) if did in relevant]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), 10)))
    return {
        "mrr@10": 1 / ranks[0] if ranks else 0.0,
        "ndcg@10": sum(1 / math.log2(rank + 1) for rank in ranks) / ideal,
        **{f"recall@{k}": len(relevant.intersection(ranking[:k])) / len(relevant)
           for k in (10, 100, 1000)},
    }


def item_store(vectors: np.ndarray, device: str) -> torch.Tensor:
    store = torch.empty(vectors.shape, dtype=torch.float32, device=device)
    for start in range(0, len(vectors), 16_384):
        block = vectors[start:start + 16_384]
        store[start:start + len(block)].copy_(torch.from_numpy(block.copy()))
    return store


def rerank(store: torch.Tensor, query: torch.Tensor, rows: np.ndarray) -> np.ndarray:
    indices = torch.as_tensor(rows, device=store.device, dtype=torch.long)
    # Ограничиваем временную матрицу даже при попадании в очень большой бакет.
    scores = torch.cat([store.index_select(0, part) @ query for part in indices.split(32_768)])
    order = scores.argsort(descending=True, stable=True)[:1000]
    return rows[order.cpu().numpy()]


def aggregate(records: list[dict]) -> dict:
    result = {}
    for key in records[0]:
        values = [record[key] for record in records]
        result[key] = float(np.mean(values))
        if key.endswith("_ms") or key in ("candidates", "full_candidates"):
            result[key + "_p50"] = float(np.median(values))
            result[key + "_p95"] = float(np.percentile(values, 95))
    result["search_qps"] = 1000 / result["search_ms"]
    return result


@torch.inference_mode()
def evaluate(
    dataset: str, data: Path, embeddings: Path, index_dir: Path, checkpoint: Path, out: Path,
    *, device: str, buckets: list[int], beam: int, cap: int | None, write_run: bool,
) -> None:
    start = perf_counter()
    new_stage(out)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    config = state["config"]
    if state["step"] != state["total_steps"]:
        raise ValueError("Finish training before evaluating on the official dev split.")
    if (
        config["dataset"] != dataset
        or config["index_sha256"] != digest(index_dir / "manifest.json")
        or config["data_sha256"] != digest(data / "manifest.json")
    ):
        raise ValueError("Checkpoint, input data and SID index do not match.")
    check_stage(data, dataset)
    index = Index.load(index_dir, dataset)
    info = read_json(index_dir / "manifest.json")
    if info["vectors_manifest_sha256"] != digest(embeddings / "manifest.json"):
        raise ValueError("The embedding manifest has changed since indexing.")
    gold = read_json(data / "dev.json")
    qids = list(gold)
    tokens = np.load(data / "dev_tokens.npy")
    queries = torch.from_numpy(dev_vectors(embeddings, qids)).to(device)
    relevant_ids = np.array([did for docs in gold.values() for did in docs], dtype=np.int32)
    codes = index.codes[positions(index.ids, relevant_ids)]
    seen = np.isin(codes, state["seen"].numpy())
    model = load_model(state, index).to(device).eval()
    vectors, ids = corpus(embeddings, dataset)
    if not np.array_equal(index.ids, ids):
        raise ValueError("Corpus row order differs from the index.")
    store = item_store(vectors, device)
    records = {k: [] for k in buckets}
    routed = np.empty((len(qids), max(buckets)), dtype=np.int32)
    sizes = np.diff(index.offsets)

    def route(row: int) -> np.ndarray:
        query = token_batch(tokens, np.array([row]), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            return model.route(query, max(buckets), beam)[0].cpu().numpy()

    warmup = route(0)
    rerank(store, queries[0], index.candidates(warmup, cap))
    outputs = ["queries.jsonl.gz"]
    with ExitStack() as stack:
        details = stack.enter_context(gzip.open(out / outputs[0], "wt", encoding="utf-8"))
        runs = {}
        if write_run:
            for k in buckets:
                outputs.append(f"dot-b{k}.trec.gz")
                runs[k] = stack.enter_context(gzip.open(out / outputs[-1], "wt", compresslevel=1))
        offset = 0
        for i, qid in enumerate(qids):
            relevant = set(gold[qid])
            rel_codes = codes[offset:offset + len(relevant)]
            offset += len(relevant)
            begin = perf_counter()
            chosen = route(i)
            route_ms = (perf_counter() - begin) * 1000
            routed[i] = chosen
            results = {}
            for k in buckets:
                selected = chosen[:k]
                begin = perf_counter()
                rows = index.candidates(selected, cap)
                ranking = ids[rerank(store, queries[i], rows)]
                rank_ms = (perf_counter() - begin) * 1000
                full = float(np.isin(rel_codes, selected).mean())
                covered = full
                if cap is not None:
                    covered = len(relevant.intersection(ids[rows])) / len(relevant)
                result = {
                    "full_candidates": int(sizes[selected].sum()), "candidates": len(rows),
                    "full_coverage": full, "coverage": covered,
                    "router_ms": route_ms, "rerank_ms": rank_ms, "search_ms": route_ms + rank_ms,
                    **metrics(ranking, relevant),
                    **{f"sid_{m}": v for m, v in metrics(ids[rows[:1000]], relevant).items()},
                }
                records[k].append(result)
                results[k] = result
                if write_run:
                    prefix = "D" if dataset == "orcas" else ""
                    runs[k].writelines(
                        f"{qid} Q0 {prefix}{did} {rank} {1001 - rank} tiger-dot\n"
                        for rank, did in enumerate(ranking, 1)
                    )
            record = {"qid": qid, "sid": chosen.tolist(), "results": results}
            details.write(json.dumps(record) + "\n")
    report = {k: aggregate(records[k]) for k in buckets}
    for k in buckets:
        counts = np.bincount(routed[:, :k].ravel())
        report[k]["routed_bucket_fraction"] = np.count_nonzero(counts) / model.bucket_count
        report[k]["most_selected_bucket_query_fraction"] = float(counts.max() / len(qids))
    print(json.dumps(report, indent=2), flush=True)
    finish_stage(out, {
        "dataset": dataset, "queries": len(qids), "seed": config["seed"],
        "checkpoint_sha256": digest(checkpoint), "step": state["step"],
        "index_sha256": config["index_sha256"], "data_sha256": config["data_sha256"],
        "seen_relevant_fraction": float(seen.mean()), "target_size": info["target_size"],
        "bucket_stats": info["stats"], "vectors_manifest_sha256": info["vectors_manifest_sha256"],
        "beam": beam, "cap": cap, "metrics": report, "batch_size": 1,
        "precomputed_tokens_and_query_vectors": True,
        "store_bytes": store.nbytes, "index_bytes": (index_dir / "index.npz").stat().st_size,
        "model_bytes": sum(p.nbytes for p in model.parameters()), "runtime": runtime(start),
    }, outputs)

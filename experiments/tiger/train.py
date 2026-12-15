import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import T5Config, T5Model

from .artifacts import check_stage, digest, positions, read_json, runtime, write_json
from .data import T5, T5_REVISION
from .index import Index
from .model import Tiger


def training_targets(pairs: np.ndarray, index: Index) -> np.ndarray:
    rows = positions(index.ids, pairs[:, 1])
    # У запроса один пример на каждый SID, даже если туда попало несколько документов.
    size = math.prod(index.shape)
    keys = pairs[:, 0].astype(np.int64) * size + index.codes[rows]
    unique = np.unique(keys)
    targets = np.empty((len(unique), 2), dtype=np.int32)
    targets[:, 0], targets[:, 1] = divmod(unique, size)
    return targets


def validation_sample(pairs: np.ndarray, index: Index, limit: int):
    rows = np.unique(pairs[:, 0])
    if limit < len(rows):
        rows = np.sort(np.random.default_rng(0).choice(rows, limit, replace=False))
    sample = pairs[np.isin(pairs[:, 0], rows)]
    codes = index.codes[positions(index.ids, sample[:, 1])]
    # Два разных релевантных документа с одним SID дают два попадания.
    return rows, np.searchsorted(rows, sample[:, 0]), codes


def token_batch(tokens: np.ndarray, rows: np.ndarray, device: str) -> torch.Tensor:
    batch = tokens[rows]
    active = np.flatnonzero(batch.any(axis=0))
    if not len(active):
        raise ValueError("Empty token batch.")
    length = int(active[-1]) + 1
    return torch.as_tensor(batch[:, :length], dtype=torch.long, device=device)


@torch.inference_mode()
def validate(
    model: Tiger, tokens: np.ndarray, sample: tuple, sizes: np.ndarray,
    buckets: list[int], beam: int, device: str, batch_size: int,
) -> dict:
    model.eval()
    rows, owners, codes = sample
    predicted = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for start in range(0, len(rows), batch_size):
            batch = token_batch(tokens, rows[start:start + batch_size], device)
            predicted.append(model.route(batch, max(buckets), beam).cpu().numpy())
    chosen = np.concatenate(predicted)
    hits = chosen[owners] == codes[:, None]
    candidates = sizes[chosen].cumsum(axis=1)
    counts = np.bincount(owners)
    coverage, mean_candidates = {}, {}
    for k in buckets:
        found = np.bincount(owners, weights=hits[:, :k].any(axis=1))
        coverage[str(k)] = float(np.mean(found / counts))
        mean_candidates[str(k)] = float(candidates[:, k - 1].mean())
    return {"validation_coverage": coverage, "mean_candidates": mean_candidates}


def load_model(checkpoint: dict, index: Index) -> Tiger:
    model = T5Model(T5Config.from_dict(checkpoint["t5_config"]))
    tiger = Tiger(model, index.valid)
    tiger.load_state_dict(checkpoint["model"])
    return tiger


def train(
    dataset: str, data: Path, index_dir: Path, out: Path, *, device: str, seed: int,
    epochs: int, batch_size: int, lr: float, buckets: list[int], beam: int,
    checkpoint_every: int, validation_queries: int, route_batch_size: int,
    steps_per_job: int | None = None,
) -> None:
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    prepared = check_stage(data, dataset)
    if (prepared["tokenizer"], prepared["revision"]) != (T5, T5_REVISION):
        raise ValueError("Incompatible tokenizer.")
    index = Index.load(index_dir, dataset)
    data_digest = digest(data / "manifest.json")
    index_info = read_json(index_dir / "manifest.json")
    if index_info["data_sha256"] != data_digest:
        raise ValueError("Different splits were used for indexing and training.")
    if not max(buckets) <= min(beam, index.valid.sum()):
        raise ValueError("Too few occupied buckets or too small a beam for validation.")
    config = {
        "dataset": dataset, "data_sha256": data_digest,
        "index_sha256": digest(index_dir / "manifest.json"), "seed": seed,
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "buckets": buckets, "beam": beam,
        "checkpoint_every": checkpoint_every, "validation_queries": validation_queries,
        "route_batch_size": route_batch_size, "device": device,
    }
    path = out / "state.pt"
    state = None
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if state is not None and state["config"] != config:
        raise ValueError("Checkpoint does not match the dataset, index or training configuration.")
    report = out / "training.json"
    if state is not None and state["step"] == state["total_steps"]:
        write_json(report, state["report"])
        return
    torch.manual_seed(seed)
    tokens = np.load(data / "tokens.npy", mmap_mode="r")
    targets = training_targets(np.load(data / "train.npy"), index)
    sample = validation_sample(np.load(data / "validation.npy"), index, validation_queries)
    seen = np.unique(targets[:, 1])
    per_epoch = math.ceil(len(targets) / batch_size)
    total = epochs * per_epoch
    if state is None:
        model = Tiger(T5Model.from_pretrained(T5, revision=T5_REVISION), index.valid)
    else:
        model = load_model(state, index)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    step, history, elapsed = 0, [], 0.0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["report"]["history"]
        elapsed = history[-1]["elapsed_seconds"]
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    stop = total if steps_per_job is None else min(total, step + steps_per_job)
    summary = {
        "config": config, "target_size": index_info["target_size"],
        "total_steps": total, "examples": len(targets),
        "seen_buckets": len(seen), "occupied_buckets": int(index.valid.sum()),
        "validation_queries": len(sample[0]), "history": history,
    }
    sizes = np.diff(index.offsets)

    def measure(examples_seen: int, loss: float | None) -> None:
        result = validate(model, tokens, sample, sizes, buckets, beam, device, route_batch_size)
        history.append({
            "step": step, "epoch": examples_seen / len(targets), "examples_seen": examples_seen,
            "elapsed_seconds": elapsed + perf_counter() - start, "mean_loss": loss, **result,
        })
        print(history[-1], flush=True)
        model.train()

    if step == 0:
        measure(0, None)
    loss_sum = torch.zeros((), device=device)
    examples = 0
    for epoch in range(step // per_epoch, epochs):
        order = np.random.default_rng(seed + epoch).permutation(len(targets))
        for i in range(step % per_epoch, per_epoch):
            rows, codes = targets[order[i * batch_size:(i + 1) * batch_size]].T
            query = token_batch(tokens, rows, device)
            labels = torch.as_tensor(codes, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(query, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.detach() * len(rows)
            examples += len(rows)
            step += 1
            if step % checkpoint_every and step % per_epoch and step != stop:
                continue
            seen_examples = epoch * len(targets) + min((i + 1) * batch_size, len(targets))
            measure(seen_examples, loss_sum.item() / examples)
            loss_sum.zero_()
            examples = 0
            tmp = path.with_suffix(".pt.part")
            snapshot = {**summary, "complete": step == total, "runtime": runtime(start)}
            torch.save({
                "config": config, "step": step, "total_steps": total,
                "report": snapshot,
                "seen": torch.from_numpy(seen),
                "t5_config": json.loads(model.t5.config.to_json_string(use_diff=False)),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
            }, tmp)
            tmp.replace(path)
            write_json(report, snapshot)
            if step == stop:
                return

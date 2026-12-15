import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .artifacts import check_stage, digest, finish_stage, new_stage, positions, read_json, runtime
from .data import FILES
from .vectors import check_norms, corpus, dev_vectors


def code_shape(rows: int, target: int) -> tuple[int, int]:
    buckets = max(1, round(rows / target))
    first = max(1, round(math.sqrt(buckets)))
    return first, round(buckets / first)


def nearest(x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    return (2 * x @ centers.T - centers.square().sum(dim=1)).argmax(dim=1)


def kmeans(x: torch.Tensor, k: int, iterations: int, rng: np.random.Generator) -> torch.Tensor:
    centers = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iterations):
        labels = nearest(x, centers)
        weights = torch.nn.functional.one_hot(labels, k).to(x.dtype).T
        sizes = weights.sum(dim=1, keepdim=True)
        means = (weights @ x) / sizes.clamp_min(1)
        centers = torch.where(sizes > 0, means, centers)
    return centers


def residual_codes(
    vectors: np.ndarray, shape: tuple[int, int], sample_size: int, iterations: int,
    seed: int, device: str, block: int = 16_384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    count = min(len(vectors), sample_size)
    if count < max(shape):
        raise ValueError(f"Need at least {max(shape)} sample vectors.")
    rows = np.sort(rng.choice(len(vectors), count, replace=False))
    sample = torch.from_numpy(vectors[rows]).to(device)
    first = kmeans(sample, shape[0], iterations, rng)
    residuals = sample - first[nearest(sample, first)]
    second = kmeans(residuals, shape[1], iterations, rng)
    codes = np.empty(len(vectors), dtype=np.int32)
    for start in range(0, len(vectors), block):
        chunk = vectors[start:start + block]
        check_norms(chunk)
        x = torch.from_numpy(chunk.copy()).to(device)
        a = nearest(x, first)
        b = nearest(x - first[a], second)
        codes[start:start + block] = (a * shape[1] + b).cpu().numpy()
    return codes, first.cpu().numpy(), second.cpu().numpy()


@dataclass
class Index:
    ids: np.ndarray
    codes: np.ndarray
    offsets: np.ndarray
    order: np.ndarray
    shape: tuple[int, int]

    @classmethod
    def build(cls, ids: np.ndarray, codes: np.ndarray, shape: tuple[int, int], seed: int):
        sizes = np.bincount(codes, minlength=math.prod(shape))
        offsets = np.concatenate(([0], sizes.cumsum()))
        # Порядок при равных оценках не зависит от строк исходной матрицы.
        rows = np.argsort(ids).astype(np.int32)
        np.random.default_rng(seed).shuffle(rows)
        order = rows[np.argsort(codes[rows], kind="stable")]
        return cls(ids, codes, offsets, order, shape)

    @classmethod
    def load(cls, root: Path, dataset: str):
        manifest = check_stage(root, dataset)
        with np.load(root / "index.npz") as data:
            return cls(**data, shape=tuple(manifest["shape"]))

    @property
    def valid(self) -> np.ndarray:
        return (np.diff(self.offsets) > 0).reshape(self.shape)

    def candidates(self, codes: np.ndarray, cap: int | None = None) -> np.ndarray:
        starts = self.offsets[codes]
        stops = self.offsets[codes + 1]
        parts = []
        remaining = len(self.ids) if cap is None else cap
        for start, stop in zip(starts, stops, strict=True):
            part = self.order[start:min(stop, start + remaining)]
            parts.append(part)
            remaining -= len(part)
            if not remaining:
                break
        return np.concatenate(parts)

    def stats(self) -> dict:
        sizes = np.diff(self.offsets)
        occupied = sizes[sizes > 0]
        return {
            "documents": len(self.ids), "occupied": len(occupied),
            "empty": len(sizes) - len(occupied),
            "shared_document_fraction": float(occupied[occupied > 1].sum() / len(self.ids)),
            "mean": float(occupied.mean()), "median": float(np.median(occupied)),
            "p95": float(np.percentile(occupied, 95)), "p99": float(np.percentile(occupied, 99)),
            "max": int(occupied.max()),
        }


def build_index(
    dataset: str, data: Path, embeddings: Path, out: Path, target: int, seed: int, device: str,
    sample_size: int = 65_536, iterations: int = 25,
) -> None:
    start = perf_counter()
    new_stage(out)
    prepared = check_stage(data, dataset)
    if dataset == "orcas":
        topics = FILES[dataset][2]
        inputs = read_json(embeddings / "manifest.json")["inputs"]
        if inputs[topics] != prepared["raw_sha256"][topics]:
            raise ValueError("Different query files were used for encoding and evaluation.")
    gold = read_json(data / "dev.json")
    dev_vectors(embeddings, list(gold))
    vectors, ids = corpus(embeddings, dataset)
    positions(ids, np.array([did for docs in gold.values() for did in docs], dtype=np.int32))
    shape = code_shape(len(ids), target)
    codes, first, second = residual_codes(vectors, shape, sample_size, iterations, seed, device)
    index = Index.build(ids, codes, shape, seed)
    np.savez(out / "index.npz", ids=ids, codes=codes, offsets=index.offsets, order=index.order)
    np.savez(out / "codebooks.npz", first=first, second=second)
    stats = index.stats()
    print(stats, flush=True)
    finish_stage(out, {
        "dataset": dataset, "target_size": target, "seed": seed, "shape": shape,
        "sample_size": min(len(ids), sample_size), "iterations": iterations, "stats": stats,
        "vectors_manifest_sha256": digest(embeddings / "manifest.json"),
        "data_sha256": digest(data / "manifest.json"),
        "runtime": runtime(start),
    }, ["index.npz", "codebooks.npz"])

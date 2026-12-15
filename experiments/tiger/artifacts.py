import hashlib
import json
import os
import platform
import resource
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def write_json(path: Path, data: object) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def new_stage(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if (path / "manifest.json").exists():
        raise FileExistsError(f"Finished stage already exists in {path}. Use a new work directory.")


def finish_stage(path: Path, metadata: dict, files: list[str]) -> None:
    files_sha256 = {name: digest(path / name) for name in files}
    write_json(path / "manifest.json", {**metadata, "sha256": files_sha256})


def check_stage(path: Path, dataset: str) -> dict:
    manifest = read_json(path / "manifest.json")
    if manifest["dataset"] != dataset:
        raise ValueError(f"{path} belongs to {manifest['dataset']}, expected {dataset}.")
    for name, expected in manifest["sha256"].items():
        if digest(path / name) != expected:
            raise ValueError(f"Checksum mismatch for {path / name}.")
    return manifest


def runtime(start: float) -> dict:
    packages = {}
    for name in ("numpy", "torch", "transformers", "sentence-transformers", "tokenizers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "seconds": perf_counter() - start,
        "python": platform.python_version(),
        "packages": packages,
        "cpu": platform.processor() or platform.machine(),
        "threads": torch.get_num_threads(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
        "source_sha256": {
            file.name: digest(file)
            for file in sorted(Path(__file__).parent.glob("*.py"))
            if not file.name.startswith("test_")
        },
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_initialized() else None,
        "cuda": torch.version.cuda,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
    }


def positions(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Возвращает номера строк для внешних ID, в том числе при перемешанном корпусе."""
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    if not len(ids) or np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("Empty or duplicate IDs.")
    rows = np.searchsorted(sorted_ids, wanted)
    if np.any(rows == len(ids)) or not np.array_equal(sorted_ids[rows], wanted):
        raise ValueError("Missing IDs in the source table.")
    return order[rows].astype(np.int32)

from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..data.unpack import LimitDataset

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def encode_limit(
    dataset: LimitDataset,
    data_dir: Path,
    cache_dir: Path,
    *,
    device: str | None = None,
    batch_size: int = 64,
    threads: int = 4,
) -> tuple[NDArray[np.float32], NDArray[np.float32], float | None]:
    digest = sha256(f"{MODEL_ID}:{MODEL_REVISION}:cosine-float32".encode())
    for name in ("corpus.jsonl", "queries.jsonl"):
        with (data_dir / name).open("rb") as source:
            digest.update(file_digest(source, "sha256").digest())
    cache_path = cache_dir / f"limit-{digest.hexdigest()[:20]}.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            return cache["documents"], cache["queries"], None

    from sentence_transformers import SentenceTransformer
    from torch import set_num_threads

    set_num_threads(threads)
    model = SentenceTransformer(
        MODEL_ID, revision=MODEL_REVISION, device=device
    )
    print(
        f"Encoding LIMIT on {model.device} (batch size {batch_size})",
        flush=True,
    )
    start = perf_counter()
    vectors = []
    for texts in (dataset.corpus.values(), dataset.queries.values()):
        encoded = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        vectors.append(np.ascontiguousarray(encoded, dtype=np.float32))
    documents, queries = vectors
    elapsed = perf_counter() - start
    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir) as directory:
        temporary = Path(directory) / cache_path.name
        np.savez(temporary, documents=documents, queries=queries)
        temporary.replace(cache_path)
    return documents, queries, elapsed

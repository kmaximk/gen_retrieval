from collections.abc import Callable
from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from ..data.unpack import LimitDataset

COLBERT_ID = "answerdotai/answerai-colbert-small-v1"
COLBERT_REVISION = "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e"


@dataclass(frozen=True, slots=True)
class TokenVectors:
    vectors: NDArray[np.float32]
    offsets: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, row: int) -> NDArray[np.float32]:
        if not 0 <= row < len(self):
            raise IndexError(row)
        return self.vectors[self.offsets[row] : self.offsets[row + 1]]


def _read_cache(path: Path, dimension: int) -> TokenVectors:
    offsets = np.load(path / "offsets.npy", allow_pickle=False)
    vectors = np.memmap(
        path / "tokens.f32",
        dtype=np.float32,
        mode="r",
        shape=(int(offsets[-1]), dimension),
    )
    return TokenVectors(vectors, offsets)


def _write_cache(
    path: Path,
    texts: list[str],
    encode: Callable[[list[str]], list[NDArray[np.float32]]],
    dimension: int,
) -> None:
    offsets = [0]
    with TemporaryDirectory(dir=path.parent) as temp:
        staging = Path(temp) / "vectors"
        staging.mkdir()
        with (staging / "tokens.f32").open("wb") as output:
            for block in batched(texts, 2_048):
                embeddings = encode(list(block))
                if len(embeddings) != len(block):
                    raise ValueError("Wrong number of ColBERT embeddings.")
                for embedding in embeddings:
                    if (
                        embedding.ndim != 2
                        or not len(embedding)
                        or embedding.shape[1] != dimension
                    ):
                        raise ValueError(
                            "Expected a non-empty ColBERT token matrix."
                        )
                    np.ascontiguousarray(embedding, dtype=np.float32).tofile(
                        output
                    )
                    offsets.append(offsets[-1] + len(embedding))
                print(
                    f"ColBERT {len(offsets) - 1:,}/{len(texts):,}", flush=True
                )
        np.save(staging / "offsets.npy", np.asarray(offsets, dtype=np.int64))
        try:
            staging.rename(path)
        except OSError:
            if not path.is_dir():
                raise


def encode_colbert_limit(
    dataset: LimitDataset,
    data_dir: Path,
    cache_dir: Path,
    *,
    device: str | None = None,
    batch_size: int = 64,
    threads: int = 4,
) -> tuple[TokenVectors, TokenVectors]:
    dimension = 96
    tasks = (
        ("corpus.jsonl", dataset.corpus),
        ("queries.jsonl", dataset.queries),
    )
    paths = []
    for filename, _ in tasks:
        digest = sha256(
            f"{COLBERT_ID}:{COLBERT_REVISION}:{filename}:f32-v1".encode()
        )
        with (data_dir / filename).open("rb") as source:
            digest.update(file_digest(source, "sha256").digest())
        paths.append(cache_dir / f"colbert-{digest.hexdigest()[:20]}")

    if not all(path.is_dir() for path in paths):
        from sentence_transformers import MultiVectorEncoder
        from torch import set_num_threads

        cache_dir.mkdir(parents=True, exist_ok=True)
        set_num_threads(threads)
        model = MultiVectorEncoder(
            COLBERT_ID, revision=COLBERT_REVISION, device=device
        )
        print(f"Encoding ColBERT token vectors on {model.device}", flush=True)
        for path, (filename, texts) in zip(paths, tasks, strict=True):
            if path.is_dir():
                continue
            encode = (
                model.encode_document
                if filename == "corpus.jsonl"
                else model.encode_query
            )

            def batch_encode(batch: list[str]) -> list[NDArray[np.float32]]:
                embeddings = encode(
                    batch,
                    batch_size=batch_size,
                    output_value="token_embeddings",
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                return list(embeddings)

            _write_cache(path, list(texts.values()), batch_encode, dimension)

    documents, queries = (_read_cache(path, dimension) for path in paths)
    if len(documents) != len(dataset.corpus) or len(queries) != len(
        dataset.queries
    ):
        raise ValueError(
            "The ColBERT cache does not match the LIMIT row counts."
        )
    return documents, queries

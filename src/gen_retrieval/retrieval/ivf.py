from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .dense import _top_rows


@dataclass(frozen=True, slots=True)
class IVFIndex:
    _centers: NDArray[np.float32]
    _vectors: NDArray[np.float32]
    _rows: NDArray[np.intp]
    _offsets: NDArray[np.intp]

    @classmethod
    def fit(
        cls,
        documents: NDArray[np.float32],
        *,
        n_clusters: int,
        iterations: int = 12,
        seed: int = 42,
    ) -> "IVFIndex":
        if documents.ndim != 2 or not all(documents.shape):
            raise ValueError(
                "Expected a non-empty matrix of unit document vectors."
            )
        if not 1 <= n_clusters <= len(documents) or iterations < 1:
            raise ValueError(
                "Use 1 <= n_clusters <= documents and iterations >= 1."
            )

        rng = np.random.default_rng(seed)
        centers = documents[
            rng.choice(len(documents), n_clusters, replace=False)
        ]
        labels = np.empty(len(documents), dtype=np.intp)
        for step in range(iterations + 1):
            for start in range(0, len(documents), 4096):
                block = slice(start, start + 4096)
                labels[block] = (documents[block] @ centers.T).argmax(axis=1)
            if step == iterations:
                break
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, documents)
            norms = np.linalg.norm(sums, axis=1)
            nonzero = norms > 0
            centers[nonzero] = sums[nonzero] / norms[nonzero, None]
            centers[~nonzero] = documents[
                rng.integers(len(documents), size=(~nonzero).sum())
            ]
        rows = np.argsort(labels, kind="stable")
        sizes = np.bincount(labels, minlength=n_clusters)
        offsets = np.empty(n_clusters + 1, dtype=np.intp)
        offsets[0] = 0
        sizes.cumsum(out=offsets[1:])
        return cls(centers, documents[rows], rows, offsets)

    def search(
        self,
        query: NDArray[np.float32],
        k: int,
        *,
        nprobe: int,
    ) -> tuple[NDArray[np.intp], int]:
        if query.shape != (self._centers.shape[1],):
            raise ValueError(
                "Expected one query vector matching the document dimension."
            )
        if not 1 <= nprobe <= len(self._centers) or not 1 <= k <= len(
            self._vectors
        ):
            raise ValueError("nprobe and k must be within the index bounds.")

        selected = np.argsort(-(self._centers @ query), kind="stable")[:nprobe]
        starts, stops = self._offsets[selected], self._offsets[selected + 1]
        count = int((stops - starts).sum())
        scores = np.empty(count, dtype=np.float32)
        row_ids = np.empty(count, dtype=np.intp)
        cursor = 0
        for start, stop in zip(starts, stops, strict=True):
            end = cursor + stop - start
            scores[cursor:end] = self._vectors[start:stop] @ query
            row_ids[cursor:end] = self._rows[start:stop]
            cursor = end
        return _top_rows(scores, row_ids, k), count

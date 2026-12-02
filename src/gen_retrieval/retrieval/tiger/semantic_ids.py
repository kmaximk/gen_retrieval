import numpy as np
from numpy.typing import NDArray


def disambiguate(codes: NDArray[np.int64]) -> NDArray[np.int64]:
    _, groups = np.unique(codes, axis=0, return_inverse=True)
    next_suffix = np.zeros(int(groups.max()) + 1, dtype=np.int64)
    suffixes = np.empty(len(codes), dtype=np.int64)
    for row, group in enumerate(groups):
        suffixes[row] = next_suffix[group]
        next_suffix[group] += 1
    return np.column_stack((codes, suffixes))


def residual_kmeans_ids(
    vectors: NDArray[np.float32],
    *,
    centroids: int = 128,
    levels: int = 3,
    iterations: int = 12,
    seed: int = 42,
) -> NDArray[np.int64]:
    if vectors.ndim != 2 or not all(vectors.shape):
        raise ValueError("Expected a non-empty matrix of document vectors.")
    if not 1 <= centroids <= len(vectors) or min(levels, iterations) < 1:
        raise ValueError("Invalid residual k-means settings.")

    rng = np.random.default_rng(seed)
    residuals = vectors.copy()
    codes = np.empty((len(vectors), levels), dtype=np.int64)
    for level in range(levels):
        centers = residuals[rng.choice(len(vectors), centroids, replace=False)]
        labels = codes[:, level]
        for iteration in range(iterations + 1):
            bias = np.einsum("ij,ij->i", centers, centers)
            for start in range(0, len(vectors), 4_096):
                block = slice(start, start + 4_096)
                scores = residuals[block] @ centers.T
                labels[block] = (2 * scores - bias).argmax(axis=1)
            if iteration == iterations:
                break
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, residuals)
            counts = np.bincount(labels, minlength=centroids)
            used = counts > 0
            centers[used] = sums[used] / counts[used, None]
            centers[~used] = residuals[
                rng.integers(len(vectors), size=(~used).sum())
            ]
        residuals -= centers[labels]
    return disambiguate(codes)

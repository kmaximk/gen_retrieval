import faiss
import numpy as np


def validate_vectors(vectors: np.ndarray, dimension: int | None = None) -> np.ndarray:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not vectors.shape[0] or not vectors.shape[1]:
        raise ValueError("Expected a nonempty matrix of vectors")
    if dimension is not None and vectors.shape[1] != dimension:
        raise ValueError("Query and document dimensions differ")
    if not np.isfinite(vectors).all():
        raise ValueError("Vectors contain NaN or infinity")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Cosine search requires L2-normalized document and query vectors")
    return vectors


def build_index(
    vectors: np.ndarray,
    method: str = "exact",
    hnsw_m: int = 32,
    ef_construction: int = 200,
    ef_search: int = 128,
) -> faiss.Index:
    vectors = validate_vectors(vectors)
    dimension = vectors.shape[1]
    if method == "exact":
        index = faiss.IndexFlatIP(dimension)
    elif method == "hnsw":
        if min(hnsw_m, ef_construction, ef_search) < 1:
            raise ValueError("HNSW parameters must be positive")
        index = faiss.IndexHNSWFlat(dimension, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
    else:
        raise ValueError(f"Unknown search method: {method}")
    index.add(vectors)
    return index


def search(index: faiss.Index, queries: np.ndarray, top_k: int = 100):
    queries = validate_vectors(queries, index.d)
    if not 1 <= top_k <= index.ntotal:
        raise ValueError("top_k must be between 1 and the number of indexed documents")
    scores, positions = index.search(queries, top_k)
    if (positions < 0).any() or not np.isfinite(scores).all():
        raise ValueError("FAISS returned incomplete results or invalid scores")
    return scores, positions


def make_run(scores, positions, query_ids: list[str], doc_ids: list[str]) -> dict:
    if scores.shape != positions.shape or scores.shape[0] != len(query_ids):
        raise ValueError("Search results do not match query IDs")
    if (positions < 0).any() or (positions >= len(doc_ids)).any():
        raise ValueError("Search result contains an invalid document position")
    return {
        query_id: {
            doc_ids[int(position)]: float(score)
            for score, position in zip(query_scores, query_positions, strict=True)
        }
        for query_id, query_scores, query_positions in zip(query_ids, scores, positions, strict=True)
    }


def exact_overlap(exact_positions, ann_positions, cutoffs: list[int]) -> dict:
    if exact_positions.shape != ann_positions.shape:
        raise ValueError("Exact and ANN result shapes differ")
    result = {}
    for k in cutoffs:
        if not 1 <= k <= exact_positions.shape[1]:
            raise ValueError("Overlap cutoff exceeds the retrieved depth")
        result[f"overlap@{k}"] = float(np.mean([
            len(set(exact[:k]) & set(ann[:k])) / k
            for exact, ann in zip(exact_positions, ann_positions, strict=True)
        ]))
    return result

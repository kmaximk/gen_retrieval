from itertools import islice
from pathlib import Path

from sentence_transformers import SentenceTransformer

from ..data.unpack import load_limit
from .dense import exact_top


def prepare_example(data_dir: Path) -> tuple[list[str], list[str], str]:
    dataset = load_limit(data_dir)
    doc_ids = list(islice(dataset.corpus, 25))
    doc_texts = [dataset.corpus[doc_id] for doc_id in doc_ids]
    return doc_ids, doc_texts, dataset.queries["query_0"]


def run_demo(data_dir: Path) -> None:
    """Print the five documents closest to the sample LIMIT query."""
    doc_ids, doc_texts, query = prepare_example(data_dir)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    doc_emb = model.encode(
        doc_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_emb = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    top_indices = exact_top(doc_emb, query_emb, k=5)
    print(query)
    for rank, index in enumerate(top_indices, start=1):
        print(f"{rank}. {doc_ids[index]}")

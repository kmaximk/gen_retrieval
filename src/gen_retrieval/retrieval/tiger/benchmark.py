import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from ...data.unpack import load_limit
from ...embeddings.limit import MODEL_ID, MODEL_REVISION, encode_limit
from .model import PrefixIndex, SemanticDecoder, generate_rows
from .semantic_ids import residual_kmeans_ids
from .training_data import TrainingPairs, build_training_pairs

CUTOFFS = (2, 10, 100)


def encode_queries(texts: list[str], device: str) -> NDArray[np.float32]:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(
        MODEL_ID, revision=MODEL_REVISION, device=device
    )
    return encoder.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    )


def fit_decoder(
    documents: NDArray[np.float32],
    auxiliary_queries: NDArray[np.float32],
    pairs: TrainingPairs,
    codes: NDArray[np.int64],
    sizes: list[int],
    args: argparse.Namespace,
) -> tuple[SemanticDecoder, list[float]]:
    device = args.device
    model = SemanticDecoder(documents.shape[1], sizes, args.hidden).to(device)
    features = torch.from_numpy(
        np.concatenate((auxiliary_queries, documents))
    ).to(device)
    tokens = torch.from_numpy(codes).to(device)
    corpus_rows = np.arange(len(documents))
    inputs = torch.from_numpy(
        np.concatenate(
            (pairs.query_rows, len(auxiliary_queries) + corpus_rows)
        )
    ).to(device)
    targets = torch.from_numpy(
        np.concatenate((pairs.document_rows, corpus_rows))
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    losses = []
    for epoch in range(args.epochs):
        order = torch.randperm(len(inputs), device=device)
        total_loss = features.new_zeros(())
        for batch in order.split(args.batch_size):
            expected = tokens[targets[batch]]
            logits = model(features[inputs[batch]], expected)
            loss = torch.stack(
                [
                    F.cross_entropy(scores, expected[:, level])
                    for level, scores in enumerate(logits)
                ]
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)
        losses.append(float(total_loss.item()) / len(inputs))
        print(
            f"Epoch {epoch + 1}/{args.epochs}: mean token loss {losses[-1]:.4f}",
            flush=True,
        )
    return model.eval(), losses


def evaluate(
    rankings: list[list[int]], gold: list[set[int]]
) -> dict[str, object]:
    pairs = list(zip(rankings, gold, strict=True))
    return {
        "recall_pct": {
            k: 100
            * mean(
                len(relevant.intersection(ranking[:k])) / len(relevant)
                for ranking, relevant in pairs
            )
            for k in CUTOFFS
        },
        "mrr_at_10_pct": 100
        * mean(
            next(
                (
                    1 / rank
                    for rank, row in enumerate(ranking[:10], 1)
                    if row in relevant
                ),
                0.0,
            )
            for ranking, relevant in pairs
        ),
    }


def _save_checkpoint(
    path: Path,
    model: SemanticDecoder,
    codes: NDArray[np.int64],
    doc_ids: list[str],
    sizes: list[int],
    hidden: int,
    input_dim: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        target = Path(temp) / path.name
        torch.save(
            {
                "state": {
                    key: value.cpu()
                    for key, value in model.state_dict().items()
                },
                "codes": torch.from_numpy(codes),
                "doc_ids": doc_ids,
                "code_sizes": sizes,
                "hidden": hidden,
                "input_dim": input_dim,
            },
            target,
        )
        target.replace(path)


def run(args: argparse.Namespace) -> None:
    data = load_limit(args.data_dir)
    doc_ids = list(data.corpus)
    query_texts = list(data.queries.values())
    if len(doc_ids) < max(CUTOFFS) or not query_texts:
        raise ValueError(
            "The benchmark requires at least 100 documents and one query."
        )
    pairs = build_training_pairs(
        data.corpus,
        query_texts,
        pairs_per_document=args.pairs_per_document,
        seed=args.seed,
    )
    normalized_test = {
        " ".join(query.casefold().split()) for query in query_texts
    }
    overlap = normalized_test.intersection(pairs.queries)
    if overlap:
        raise ValueError(
            "An official test query is present in the training pairs."
        )
    print(
        f"Training: {len(pairs.query_rows):,} auxiliary pairs + {len(doc_ids):,} self-indexing pairs",
        flush=True,
    )
    documents, queries, _ = encode_limit(
        data,
        args.data_dir,
        args.cache_dir,
        device=args.device,
        threads=args.threads,
    )
    auxiliary = encode_queries(pairs.queries, args.device)

    start = perf_counter()
    codes = residual_kmeans_ids(
        documents, centroids=args.centroids, seed=args.seed
    )
    sizes = [args.centroids] * 3 + [int(codes[:, -1].max()) + 1]
    print(
        f"Built {len(codes):,} semantic IDs in {perf_counter() - start:.2f} s",
        flush=True,
    )
    start = perf_counter()
    model, losses = fit_decoder(
        documents, auxiliary, pairs, codes, sizes, args
    )
    train_seconds = perf_counter() - start
    _save_checkpoint(
        args.checkpoint,
        model,
        codes,
        doc_ids,
        sizes,
        args.hidden,
        documents.shape[1],
    )

    index = PrefixIndex.from_codes(codes, sizes, device=args.device)
    features = torch.from_numpy(queries).to(args.device)
    start = perf_counter()
    generated = [
        ranking
        for batch in features.split(16)
        for ranking in generate_rows(
            model, batch, index, k=max(CUTOFFS), beam=args.beam
        )
    ]
    decode_seconds = perf_counter() - start
    exact = [
        np.argsort(-(documents @ query), kind="stable")[
            : max(CUTOFFS)
        ].tolist()
        for query in queries
    ]
    rows = {doc_id: row for row, doc_id in enumerate(doc_ids)}
    gold = [
        {
            rows[doc_id]
            for doc_id, score in data.qrels.get(query_id, {}).items()
            if score > 0
        }
        for query_id in data.queries
    ]
    if not all(gold):
        raise ValueError(
            "Each evaluation query needs at least one positive judgment."
        )
    relevant_documents = set().union(*gold)

    report = {
        "documents": len(doc_ids),
        "queries": len(query_texts),
        "encoder": MODEL_ID,
        "encoder_revision": MODEL_REVISION,
        "training": {
            "auxiliary_queries": len(pairs.queries),
            "auxiliary_pairs": len(pairs.query_rows),
            "self_indexing_pairs": len(doc_ids),
            "supervised_test_query_overlap": len(overlap),
            "uses_test_qrels": False,
            "batch_size": args.batch_size,
            "hidden_size": args.hidden,
            "learning_rate": args.learning_rate,
            "token_loss": losses,
            "seconds": train_seconds,
            "device": args.device,
            "seed": args.seed,
        },
        "evaluation": {
            "relevant_documents": len(relevant_documents),
            "relevant_documents_seen_in_auxiliary_pairs": len(
                relevant_documents.intersection(pairs.document_rows)
            ),
        },
        "semantic_ids": {
            "method": "residual k-means on content embeddings",
            "vocab_sizes": sizes,
            "rows_needing_collision_suffix": int(
                np.count_nonzero(codes[:, -1])
            ),
        },
        "generation": {
            "decoder": "GRU",
            "beam": args.beam,
            "batch_size": 16,
            "decode_seconds": decode_seconds,
            "mean_returned": mean(map(len, generated)),
            "example_query": query_texts[0],
            "example_top_5": [
                dict(doc_id=doc_ids[row], sid=codes[row].tolist())
                for row in generated[0][:5]
            ],
        },
        "methods": {
            "exact_minilm": evaluate(exact, gold),
            "generative_sid": evaluate(generated, gold),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["methods"], indent=2))


def retrieve(
    query: str, checkpoint: Path, device: str, k: int, beam: int
) -> None:
    """Load a trained generator and print IDs for a new query."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sizes = state["code_sizes"]
    model = SemanticDecoder(state["input_dim"], sizes, state["hidden"]).to(
        device
    )
    model.load_state_dict(state["state"])
    model.eval()
    codes: Tensor = state["codes"]
    index = PrefixIndex.from_codes(codes.numpy(), sizes, device=device)
    query_vectors = torch.from_numpy(encode_queries([query], device)).to(
        device
    )
    (ranking,) = generate_rows(model, query_vectors, index, k=k, beam=beam)
    for rank, row in enumerate(ranking, start=1):
        print(f"{rank:3d}. {state['doc_ids'][row]}  SID={codes[row].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".cache/limit"))
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".cache/embeddings")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/limit-generative")
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(".cache/tiger/model.pt")
    )
    parser.add_argument(
        "--device", default="cpu", choices=("cpu", "mps", "cuda")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--centroids", type=int, default=128)
    parser.add_argument("--pairs-per-document", type=int, default=6)
    parser.add_argument("--beam", type=int, default=128)
    parser.add_argument("--query")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if (
        args.seed < 0
        or min(args.threads, args.epochs, args.batch_size, args.hidden) < 1
    ):
        parser.error(
            "Require a non-negative seed and positive training sizes."
        )
    if args.query is None and (
        args.beam < max(CUTOFFS) or args.learning_rate <= 0
    ):
        parser.error(
            f"Require beam >= {max(CUTOFFS)} and positive learning rate for training."
        )
    if args.query is not None and not 1 <= args.top <= args.beam:
        parser.error("Require 1 <= top <= beam.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.query is None:
        run(args)
    else:
        retrieve(args.query, args.checkpoint, args.device, args.top, args.beam)


if __name__ == "__main__":
    main()

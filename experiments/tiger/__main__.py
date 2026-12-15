import argparse
import math
import os
from pathlib import Path

import torch

from .data import DOCUMENTS, T5, T5_REVISION, prepare


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.tiger", description="TIGER with shared two-token semantic IDs."
    )
    commands = parser.add_subparsers(dest="stage", required=True)
    stages = {}
    for name, description in (
        ("fetch", "Download official training and evaluation inputs"),
        ("prepare", "Filter overlaps, split training data and tokenize queries"),
        ("encode", "Encode the Document v1 corpus and docdev queries"),
        ("index", "Fit two residual codebooks and build the bucket index"),
        ("train", "Train or resume the T5 router"),
        ("evaluate", "Score selected documents and write dev metrics"),
        ("report", "Export dev metrics or validation curves to TSV"),
    ):
        command = stages[name] = commands.add_parser(name, help=description)
        datasets = ("orcas",) if name == "encode" else tuple(DOCUMENTS)
        command.add_argument("dataset", choices=datasets)
        command.add_argument("--work-dir", type=Path, default=Path(".cache/tiger"))
        if name in ("encode", "index", "train", "evaluate"):
            command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if name in ("index", "evaluate"):
            command.add_argument("--embeddings", type=Path)
        if name in ("index", "train", "evaluate"):
            command.add_argument("--size", type=positive, default=500)
            command.add_argument("--seed", type=int, default=42)
        if name in ("train", "evaluate"):
            command.add_argument("--buckets", type=positive, nargs="+", default=[8, 32, 128])
            command.add_argument("--beam", type=positive, default=128)
    stages["prepare"].add_argument("--max-length", type=positive, default=32)
    stages["encode"].add_argument("--batch-size", type=positive, default=16)
    stages["encode"].add_argument(
        "--encoder-snapshot", type=Path, help="Local Hugging Face snapshot of EmbeddingGemma 2"
    )
    stages["index"].add_argument("--sample-size", type=positive, default=65_536)
    stages["index"].add_argument("--iterations", type=positive, default=25)
    training = stages["train"]
    training.add_argument("--epochs", type=positive, default=3)
    training.add_argument("--batch-size", type=positive, default=128)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--checkpoint-every", type=positive, default=1000)
    training.add_argument("--steps-per-job", type=positive)
    training.add_argument("--validation-queries", type=positive, default=1024)
    training.add_argument("--route-batch-size", type=positive, default=8)
    stages["evaluate"].add_argument("--cap", type=positive)
    stages["evaluate"].add_argument("--write-run", action="store_true")
    stages["report"].add_argument("--validation", action="store_true")
    stages["report"].add_argument("--output", type=Path, help="Write a new TSV file")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    if getattr(args, "device", None) == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Request a GPU through Slurm.")
    if hasattr(args, "buckets") and (
        max(args.buckets) > args.beam or len(set(args.buckets)) != len(args.buckets)
    ):
        parser.error("Use distinct B values with --beam >= max B.")
    root = args.work_dir / args.dataset
    raw, data = root / "raw", root / "data"
    if args.stage in ("index", "evaluate"):
        if args.dataset == "passage" and args.embeddings is None:
            parser.error("Provide the Passage embedding directory with --embeddings.")
        embeddings = args.embeddings or root / "vectors"
    if args.stage in ("index", "train", "evaluate"):
        if args.seed < 0:
            parser.error("Use a nonnegative seed.")
        run = root / f"size-{args.size}-seed-{args.seed}"
        index = run / "index"

    match args.stage:
        case "fetch":
            from .fetch import fetch

            fetch(args.dataset, raw)
        case "prepare":
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(T5, revision=T5_REVISION)
            prepare(args.dataset, raw, data, tokenizer, args.max_length)
        case "encode":
            from .vectors import encode_orcas, gemma

            encoder = gemma(args.device, args.encoder_snapshot)
            encode_orcas(raw, root / "vectors", encoder, args.batch_size)
        case "index":
            from .index import build_index

            build_index(
                args.dataset, data, embeddings, index, args.size, args.seed, args.device,
                args.sample_size, args.iterations,
            )
        case "train":
            from .train import train

            if not math.isfinite(args.lr) or args.lr <= 0:
                parser.error("Use a finite positive learning rate.")
            train(
                args.dataset, data, index, run, device=args.device, seed=args.seed,
                epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                buckets=args.buckets, beam=args.beam, checkpoint_every=args.checkpoint_every,
                steps_per_job=args.steps_per_job, validation_queries=args.validation_queries,
                route_batch_size=args.route_batch_size,
            )
        case "evaluate":
            from .evaluate import evaluate

            sizes = "-".join(map(str, args.buckets))
            out = run / f"dev-b{sizes}-beam-{args.beam}-cap-{args.cap or 'all'}"
            evaluate(
                args.dataset, data, embeddings, index, run / "state.pt", out, device=args.device,
                buckets=args.buckets, beam=args.beam, cap=args.cap, write_run=args.write_run,
            )
        case "report":
            from .report import report

            report(root, args.validation, args.output)


if __name__ == "__main__":
    main()

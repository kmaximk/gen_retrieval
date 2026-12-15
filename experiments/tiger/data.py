import gzip
import hashlib
import unicodedata
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np

from .artifacts import digest, finish_stage, new_stage, runtime, write_json

T5 = "google-t5/t5-small"
T5_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
DOCUMENTS = {"passage": 8_841_823, "orcas": 3_213_835}
DEV_QUERIES = {"passage": 6_980, "orcas": 5_193}
TRAIN_PAIRS = {"passage": 532_761, "orcas": 18_823_602}
FILES = {
    "passage": ("queries.train.tsv", "qrels.train.tsv", "topics.tsv", "qrels.tsv"),
    "orcas": (
        "orcas-doctrain-queries.tsv.gz", "orcas-doctrain-qrels.tsv.gz",
        "msmarco-docdev-queries.tsv.gz", "msmarco-docdev-qrels.tsv.gz",
    ),
}


def doc_id(value: str, dataset: str) -> int:
    if dataset == "orcas":
        if not value.startswith("D"):
            raise ValueError(f"Expected a Document v1 ID, got {value!r}.")
        value = value[1:]
    if not value.isascii() or not value.isdecimal() or not 0 <= int(value) < 2**31:
        raise ValueError(f"Invalid document ID {value!r} for {dataset}.")
    return int(value)


def queries(path: Path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as source:
        for line in source:
            qid, text = line.rstrip("\r\n").split("\t", 1)
            yield int(qid), text


def positives(path: Path, dataset: str) -> np.ndarray:
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as source:
        pairs = (
            (int(qid), doc_id(did, dataset))
            for qid, _, did, grade in map(str.split, source) if int(grade) > 0
        )
        return np.fromiter(pairs, dtype=(np.int32, 2))


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def held_out(key: str) -> bool:
    # Одинаковые тексты при разных qid всегда попадают в одну выборку.
    code = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(code) % 100 == 0


def tokenize(tokenizer, texts: list[str], length: int) -> np.ndarray:
    batch = tokenizer(
        texts, padding="max_length", max_length=length, truncation=True, return_tensors="np"
    )
    ids = batch["input_ids"]
    if ids.min() < 0 or ids.max() > np.iinfo(np.uint16).max or tokenizer.pad_token_id != 0:
        raise ValueError("Expected T5 token IDs with zero padding.")
    return ids.astype(np.uint16)


def prepare(dataset: str, raw: Path, out: Path, tokenizer, length: int = 32) -> None:
    start = perf_counter()
    new_stage(out)
    train_q, train_r, dev_q, dev_r = [raw / name for name in FILES[dataset]]
    dev = {}
    for qid, text in queries(dev_q):
        if qid in dev or not normalize(text):
            raise ValueError(f"Duplicate or empty dev query {qid}.")
        dev[qid] = text
    gold = {qid: set() for qid in dev}
    for qid, did in positives(dev_r, dataset):
        if qid not in dev:
            raise ValueError(f"Unknown dev query {qid}.")
        gold[qid].add(int(did))
    if len(dev) != DEV_QUERIES[dataset] or not all(gold.values()):
        raise ValueError("Incomplete dev split or missing positive qrels.")
    dev_keys = {normalize(text) for text in dev.values()}
    write_json(out / "dev.json", {str(q): sorted(docs) for q, docs in gold.items()})
    np.save(out / "dev_tokens.npy", tokenize(tokenizer, list(dev.values()), length))

    pairs = positives(train_r, dataset)
    if len(pairs) != TRAIN_PAIRS[dataset]:
        raise ValueError(f"Expected {TRAIN_PAIRS[dataset]} positive train pairs, got {len(pairs)}.")
    qids, rows = np.unique(pairs[:, 0], return_inverse=True)
    pairs[:, 0] = rows
    del rows
    split = np.full(len(qids), -1, dtype=np.int8)
    tokens = np.lib.format.open_memmap(
        out / "tokens.npy", mode="w+", dtype=np.uint16, shape=(len(qids), length)
    )
    for batch in batched(queries(train_q), 4096):
        indices, texts = [], []
        for (qid, text), row in zip(batch, np.searchsorted(qids, [q for q, _ in batch])):
            if row == len(qids) or qids[row] != qid:
                continue
            if split[row] != -1:
                raise ValueError(f"Duplicate train query {qid}.")
            key = normalize(text)
            if not key or key in dev_keys or (dataset == "passage" and qid in dev):
                split[row] = 0
                continue
            split[row] = 2 if held_out(key) else 1
            indices.append(row)
            texts.append(text)
        if texts:
            tokens[indices] = tokenize(tokenizer, texts, length)
    tokens.flush()
    if (split < 0).any():
        raise ValueError("Train qrels refer to missing queries.")
    if not (split == 1).any() or not (split == 2).any():
        raise ValueError("No training or internal validation queries after filtering.")

    labels = split[pairs[:, 0]]
    np.save(out / "train.npy", pairs[labels == 1])
    np.save(out / "validation.npy", np.unique(pairs[labels == 2], axis=0))
    np.save(out / "qids.npy", qids)
    metadata = {
        "dataset": dataset, "tokenizer": T5, "revision": T5_REVISION, "max_length": length,
        "raw_sha256": {name: digest(raw / name) for name in FILES[dataset]},
        "dev_queries": len(dev), "positive_pairs": len(pairs),
        "excluded_queries": int((split == 0).sum()), "excluded_pairs": int((labels == 0).sum()),
        "train_queries": int((split == 1).sum()), "validation_queries": int((split == 2).sum()),
        "runtime": runtime(start),
    }
    finish_stage(out, metadata, [
        "dev.json", "dev_tokens.npy", "tokens.npy", "qids.npy", "train.npy", "validation.npy",
    ])

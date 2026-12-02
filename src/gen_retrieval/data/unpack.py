import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class LimitDataset:
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def _rows(path: Path) -> Iterator[tuple[int, dict[str, object]]]:
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            yield line_no, row


def _load_texts(path: Path) -> dict[str, str]:
    texts: dict[str, str] = {}
    for line_no, row in _rows(path):
        record_id, text = row.get("_id"), row.get("text")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"{path}:{line_no}: \
                             expected a non-empty string '_id'")
        if not isinstance(text, str):
            raise ValueError(f"{path}:{line_no}: expected a string 'text'")
        if record_id in texts:
            raise ValueError(f"{path}:{line_no}: duplicate ID {record_id!r}")
        texts[record_id] = text
    return texts


def load_limit(directory: str | Path) -> LimitDataset:
    root = Path(directory)
    corpus = _load_texts(root / "corpus.jsonl")
    queries = _load_texts(root / "queries.jsonl")
    qrels: dict[str, dict[str, int]] = {}
    path = root / "qrels.jsonl"
    for line_no, row in _rows(path):
        query_id = row.get("query-id")
        doc_id = row.get("corpus-id")
        score = row.get("score")

        if not isinstance(query_id, str) or query_id not in queries:
            raise ValueError(f"{path}:{line_no}: unknown query ID {query_id!r}")
        if not isinstance(doc_id, str) or doc_id not in corpus:
            raise ValueError(f"{path}:{line_no}: unknown document ID {doc_id!r}")
        if type(score) is not int or score < 0:
            raise ValueError(f"{path}:{line_no}: expected a non-negative integer 'score'")

        grades = qrels.setdefault(query_id, {})
        if doc_id in grades:
            raise ValueError(f"{path}:{line_no}: duplicate qrel for {query_id!r}, {doc_id!r}")
        grades[doc_id] = score

    return LimitDataset(corpus=corpus, queries=queries, qrels=qrels)

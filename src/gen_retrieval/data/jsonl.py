import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    title: str = ""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_records(path: Path, limit: int | None = None) -> list[Record]:
    records = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if limit is not None and len(records) >= limit:
                break
            row = json.loads(line)
            identifier = row.get("_id")
            text = row.get("text")
            title = row.get("title", "")
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                raise ValueError(f"{path}:{line_number}: missing or duplicate string _id")
            if not isinstance(text, str) or not text.strip() or not isinstance(title, str):
                raise ValueError(f"{path}:{line_number}: invalid text or title")
            seen.add(identifier)
            records.append(Record(identifier, text, title))
    if not records:
        raise ValueError(f"Empty input: {path}")
    return records

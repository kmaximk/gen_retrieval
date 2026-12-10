import argparse
from itertools import groupby
from pathlib import Path


def evaluate(qrels: Path, run: Path) -> dict[str, float]:
    gold: dict[str, set[str]] = {}
    with qrels.open(encoding="utf-8") as source:
        for line in source:
            qid, _, pid, grade = line.split()
            relevant = gold.setdefault(qid, set())
            if int(grade) > 0:
                relevant.add(pid)
    if not gold:
        raise ValueError("The qrels file contains no queries.")

    reciprocal_rank = 0.0
    recall_100 = 0.0
    recall_1000 = 0.0
    seen = set()
    with run.open(encoding="utf-8") as source:
        rows = (line.split() for line in source if line.strip())
        for qid, entries in groupby(rows, key=lambda row: row[0]):
            if qid in seen:
                raise ValueError(f"Run entries for topic {qid} are not contiguous.")
            seen.add(qid)
            relevant = gold.get(qid, set())
            if not relevant:
                continue
            scores = sorted(
                ((float(score), pid) for _, _, pid, _, score, _ in entries),
                reverse=True,
            )
            pids = [pid for _, pid in scores[:1000]]
            if len(set(pids)) != len(pids):
                raise ValueError(f"Duplicate results for topic {qid}.")
            reciprocal_rank += next(
                (1 / rank for rank, pid in enumerate(pids[:10], 1) if pid in relevant),
                0.0,
            )
            recall_100 += len(relevant.intersection(pids[:100])) / len(relevant)
            recall_1000 += len(relevant.intersection(pids)) / len(relevant)
    if not seen.intersection(gold):
        raise ValueError("The run has no queries in common with the qrels.")
    return {
        "recip_rank": reciprocal_rank / len(gold),
        "recall_100": recall_100 / len(gold),
        "recall_1000": recall_1000 / len(gold),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("qrels", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    for metric, value in evaluate(args.qrels, args.run).items():
        print(f"{metric}\tall\t{value:.4f}")


if __name__ == "__main__":
    main()

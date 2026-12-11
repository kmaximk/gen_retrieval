import argparse
from collections.abc import Iterable, Iterator, Sequence
from itertools import groupby
from pathlib import Path


def read_qrels(qrels: Path) -> dict[str, set[str]]:
    gold: dict[str, set[str]] = {}
    with qrels.open(encoding="utf-8") as source:
        for line in source:
            qid, _, pid, grade = line.split()
            relevant = gold.setdefault(qid, set())
            if int(grade) > 0:
                relevant.add(pid)
    if not gold:
        raise ValueError("The qrels file contains no queries.")
    return gold


def mean_metrics[PassageId: (int, str)](
    rankings: Iterable[tuple[Sequence[PassageId], set[PassageId]]],
    queries: int,
) -> dict[str, float]:
    totals = {"recip_rank": 0.0, "recall_100": 0.0, "recall_1000": 0.0}
    for pids, relevant in rankings:
        if not relevant:
            continue
        totals["recip_rank"] += next(
            (1 / rank for rank, pid in enumerate(pids[:10], 1) if pid in relevant),
            0.0,
        )
        totals["recall_100"] += len(relevant.intersection(pids[:100])) / len(relevant)
        totals["recall_1000"] += len(relevant.intersection(pids[:1000])) / len(relevant)
    return {metric: total / queries for metric, total in totals.items()}


def judged_rankings(
    run: Path, gold: dict[str, set[str]]
) -> Iterator[tuple[list[str], set[str]]]:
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
            yield pids, relevant
    if not seen.intersection(gold):
        raise ValueError("The run has no queries in common with the qrels.")


def evaluate(qrels: Path, run: Path) -> dict[str, float]:
    gold = read_qrels(qrels)
    return mean_metrics(judged_rankings(run, gold), len(gold))


def format_metrics(metrics: dict[str, float]) -> str:
    return "".join(f"{metric}\tall\t{value:.4f}\n" for metric, value in metrics.items())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("qrels", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(format_metrics(evaluate(args.qrels, args.run)), end="")


if __name__ == "__main__":
    main()

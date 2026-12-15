import csv
import hashlib
import json
import sys
from pathlib import Path

from .artifacts import read_json


def environment(run: dict) -> dict:
    runtime = run["runtime"]
    source = json.dumps(runtime["source_sha256"], sort_keys=True).encode()
    return {
        "job_id": runtime["slurm_job"], "device": runtime["gpu"] or runtime["cpu"],
        "python": runtime["python"], "torch": runtime["packages"]["torch"],
        "transformers": runtime["packages"]["transformers"],
        "code_sha256": hashlib.sha256(source).hexdigest(),
    }


def learning_curves(root: Path):
    for path in sorted(root.glob("size-*-seed-*/training.json")):
        run = read_json(path)
        config = run["config"]
        for point in run["history"]:
            for b, value in point["validation_coverage"].items():
                yield {
                    "dataset": config["dataset"], "seed": config["seed"],
                    "size": run["target_size"],
                    "B": int(b), "beam": config["beam"], "step": point["step"],
                    "epoch": point["epoch"], "examples_seen": point["examples_seen"],
                    "elapsed_seconds": point["elapsed_seconds"], "mean_loss": point["mean_loss"],
                    "validation_queries": run["validation_queries"], "validation_coverage": value,
                    "mean_candidates": point["mean_candidates"][b],
                    "batch_size": config["batch_size"], "lr": config["lr"],
                    **environment(run),
                    "data_sha256": config["data_sha256"], "file": str(path.relative_to(root)),
                }


def dev_results(root: Path):
    for path in sorted(root.glob("size-*-seed-*/dev-*/manifest.json")):
        run = read_json(path)
        for b, metrics in run["metrics"].items():
            yield {
                "dataset": run["dataset"], "seed": run["seed"], "size": run["target_size"],
                "actual_mean": run["bucket_stats"]["mean"],
                "occupied": run["bucket_stats"]["occupied"],
                "B": int(b), "beam": run["beam"], "cap": run["cap"] or "all",
                "step": run["step"], "queries": run["queries"], **environment(run),
                **metrics, "index_bytes": run["index_bytes"], "store_bytes": run["store_bytes"],
                "model_bytes": run["model_bytes"],
                "peak_cuda_bytes": run["runtime"]["peak_cuda_bytes"],
                "checkpoint_sha256": run["checkpoint_sha256"],
                "data_sha256": run["data_sha256"], "vectors_sha256": run["vectors_manifest_sha256"],
                "file": str(path.relative_to(root)),
            }


def report(root: Path, validation: bool, output: Path | None = None) -> None:
    rows = list(learning_curves(root) if validation else dev_results(root))
    if not rows:
        raise FileNotFoundError(f"No matching reports under {root}.")
    rows.sort(key=lambda row: (row["seed"], row["size"], row["B"], row["beam"]))

    def write(file):
        table = csv.DictWriter(file, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)

    if output is None:
        write(sys.stdout)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as file:
            write(file)

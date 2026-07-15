import argparse
import json
from pathlib import Path

import pandas as pd


METRICS = [
    "lattice",
    "valid_lattice_xe_loss",
    "valid_lattice_acc",
    "valid_lattice_beam_acc",
    "valid_lattice_perfect",
    "training_time_sec",
    "gpu_memory_mb",
]


def load_run(path):
    path = Path(path)
    metrics_path = path / "metrics.csv"
    if metrics_path.exists():
        return pd.read_csv(metrics_path)
    jsonl_path = path / "metrics.jsonl"
    if jsonl_path.exists():
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(rows)
    raise FileNotFoundError(f"No metrics.csv or metrics.jsonl found in {path}")


def summarize(name, frame):
    last = frame.iloc[-1].to_dict()
    best_loss = frame["valid_lattice_xe_loss"].min() if "valid_lattice_xe_loss" in frame else None
    out = {"run": name, "epochs_to_convergence": len(frame), "best_valid_lattice_xe_loss": best_loss}
    for metric in METRICS:
        if metric in last:
            out[f"final_{metric}"] = last[metric]
    return out


def main():
    parser = argparse.ArgumentParser(description="Compare original SALSA and Modern SALSA experiment logs.")
    parser.add_argument("--original", required=True, help="Original SALSA run directory")
    parser.add_argument("--modern", required=True, help="Modern SALSA run directory")
    parser.add_argument("--output", default="", help="Optional CSV output path")
    args = parser.parse_args()

    result = pd.DataFrame([
        summarize("original_salsa", load_run(args.original)),
        summarize("modern_salsa", load_run(args.modern)),
    ])
    print(result.to_string(index=False))
    if args.output:
        result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()

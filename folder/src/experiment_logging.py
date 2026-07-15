import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
try:
    import yaml
except ImportError:
    yaml = None


class ExperimentLogger:
    """Structured metric logging without changing the original train.log format."""

    def __init__(self, dump_path):
        self.dump_path = Path(dump_path)
        self.csv_path = self.dump_path / "metrics.csv"
        self.jsonl_path = self.dump_path / "metrics.jsonl"
        self.start_time = time.time()
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=str(self.dump_path / "tensorboard"))
        except Exception:
            self.writer = None

    def log_scores(self, scores, step):
        scores = dict(scores)
        scores["training_time_sec"] = time.time() - self.start_time
        scores["gpu_memory_mb"] = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        )
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(scores) + "\n")

        write_header = not self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(scores.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(scores)

        if self.writer is not None:
            for key, value in scores.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, step)
            self.writer.flush()

    def close(self):
        if self.writer is not None:
            self.writer.close()


def save_reproducibility_artifacts(params):
    dump_path = Path(params.dump_path)
    config = {k: v for k, v in sorted(vars(params).items()) if _yaml_safe(v)}
    with (dump_path / "config.yaml").open("w", encoding="utf-8") as handle:
        if yaml is not None:
            yaml.safe_dump(config, handle, sort_keys=True)
        else:
            json.dump(config, handle, indent=2)

    metadata = {
        "git_commit": _git_commit(),
        "random_seed": getattr(params, "seed", None),
        "python_version": sys.version,
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    with (dump_path / "reproducibility.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def _yaml_safe(value):
    return isinstance(value, (str, int, float, bool, list, tuple, dict, type(None)))


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"

"""Record a local run manifest without copying patient identifiers."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from ..config import ExperimentConfig
from ..data import read_file_list
from .logging import write_json


def _source_revision() -> dict[str, str | bool | None]:
    root = Path(__file__).resolve().parents[3]
    unknown = {"commit": None, "dirty": None}
    if not (root / ".git").exists():
        return unknown

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.PIPE, timeout=5
        ).strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.SubprocessError):
        return unknown


def inspect_splits(directory: Path, *, evaluate_only: bool) -> dict[str, dict]:
    """Check filename disjointness and record digests of available split lists.

    Patient-level separation still requires the private case mapping.
    """
    seen: set[str] = set()
    details = {}
    for split in ("train", "val", "test"):
        path = directory / f"{split}_files.txt"
        if evaluate_only and split != "test" and not path.exists():
            continue
        names = read_file_list(path)
        unique = set(names)
        if len(names) != len(unique):
            raise ValueError(f"Repeated sample in {path}")
        if seen & unique:
            raise ValueError(f"Split overlap in {directory.name} at {split}")
        seen.update(unique)
        details[split] = {
            "count": len(names),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return details


def record_run(
    cfg: ExperimentConfig, fold: int, device: torch.device, *, evaluate_only: bool
) -> Path:
    """Validate the selected fold and save the effective settings before execution."""
    name = f"fold_{fold}"
    splits = inspect_splits(cfg.split_root / name, evaluate_only=evaluate_only)
    mode = "evaluate" if evaluate_only else "train"
    timestamp = datetime.now(timezone.utc)
    path = cfg.output_dir / "logs" / name / f"{mode}_{timestamp:%Y%m%dT%H%M%S%fZ}.json"
    write_json(
        path,
        {
            "timestamp": timestamp.isoformat(),
            "mode": mode,
            "fold": fold,
            "source": _source_revision(),
            "command": sys.argv,
            "config": {
                k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()
            },
            "splits": splits,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                p: version(p)
                for p in (
                    "tak-net",
                    "torch",
                    "torchvision",
                    "numpy",
                    "scipy",
                    "pillow",
                    "ml-collections",
                )
            },
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
            "cuda": torch.version.cuda,
        },
    )
    return path

"""Experiment settings shared by training, inference and evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentConfig:
    """Store the model, optimization and data settings for a run."""

    dataset_root: Path
    split_root: Path
    output_dir: Path
    pretrained_path: Path
    vit_name: str
    img_size: int
    num_classes: int
    n_skip: int
    vit_patches_size: int
    folds: list[int]
    epochs: int
    batch_size: int
    grad_accum: int
    num_workers: int
    log_interval: int
    lr: float
    weight_decay: float
    adam_eps: float
    warmup_steps: int
    max_grad_norm: float
    seed: int
    patience: int
    min_delta: float
    min_epochs: int
    threshold: float
    mixed_precision: str
    lgd_aux_weight: float
    lgd_locator_weight: float
    locator_dilate_radius: int
    foreground_tversky_weight: float
    foreground_tversky_alpha: float
    foreground_tversky_beta: float
    mce_residual_init_weight: float
    lgd_gate_gamma: float
    device: str
    ruler_scale_csv: str | Path = ""
    enable_mcrc: bool = True
    mcrc_gamma: float = 0.0
    mcrc_levels: str = "1,2"
    enable_dsrc: bool = False
    dsrc_gamma: float = 0.02
    dsrc_levels: str = "1,2"
    dsrc_dilations: str = "1,2,4"
    dsrc_reduction: int = 4
    enable_locator_head: bool = True
    enable_locator_gate: bool = True
    enable_aux_head: bool = True

    def __post_init__(self) -> None:
        for key in ("batch_size", "grad_accum", "epochs", "dsrc_reduction"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not self.folds or len(set(self.folds)) != len(self.folds):
            raise ValueError("Specify a nonempty list of distinct folds")
        if any(type(fold) is not int or fold < 1 for fold in self.folds):
            raise ValueError("Fold numbers must be positive integers")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        if self.img_size < 16 or self.img_size % 16 or self.vit_patches_size != 16:
            raise ValueError("Use 16-pixel patches and img_size divisible by 16")
        if self.num_classes != 2 or not 0 <= self.n_skip <= 3:
            raise ValueError("TAK-Net requires two classes and 0 to 3 skip levels")

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        """Resolve relative paths against the parent of the configuration directory."""
        config_path = Path(path)
        data = json.loads(config_path.read_text(encoding="utf-8"))
        root = config_path.resolve().parents[1]

        def resolve(value: str) -> Path:
            path_value = Path(value)
            return path_value if path_value.is_absolute() else root / path_value

        path_keys = {
            "dataset_root",
            "split_root",
            "output_dir",
            "pretrained_path",
            "ruler_scale_csv",
        }
        resolved: dict[str, Any] = {
            key: resolve(value) if key in path_keys and value else value
            for key, value in data.items()
        }
        return cls(**resolved)

    def with_updates(self, **updates: Any) -> ExperimentConfig:
        """Return a copy with all non-None overrides applied."""
        return replace(self, **{k: v for k, v in updates.items() if v is not None})

"""Exercise full TAK-Net inference and a small optimizer/checkpoint round trip."""

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from taknet import engine
from taknet.cli import evaluate, train
from taknet.cli.demo import run_demo
from taknet.config import ExperimentConfig


def test_full_cpu_inference(config_path: Path):
    result = run_demo(config_path)
    assert result["samples"] == 1
    assert result["logits"] == [1, 2, 64, 64]
    assert result["aux_logits"] == [[1, 1, 32, 32]]
    assert result["locator_logits"] == [[1, 1, 16, 16]]
    assert 0 <= result["dice"] <= 1
    assert math.isfinite(result["loss"]) and result["loss"] > 0


class _TinyModel(nn.Module):
    """Keep optimizer and checkpoint tests independent of pretrained weights."""

    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(6, 2, 1)

    def forward(self, bmode, ceus, return_aux=False):
        logits = self.head(torch.cat([bmode, ceus], dim=1))
        if return_aux:
            return {"logits": logits, "aux_logits": [], "locator_logits": []}
        return logits


def test_training_checkpoint_and_evaluation(experiment, monkeypatch):
    calls = []

    def build(cfg, device, load_pretrained):
        calls.append(load_pretrained)
        return _TinyModel().to(device)

    monkeypatch.setattr(engine, "build_model", build)
    monkeypatch.setattr(ExperimentConfig, "from_json", lambda path: experiment)
    monkeypatch.setattr(
        sys, "argv", ["taknet-train", "--folds", "1", "--device", "cpu"]
    )
    train.main()
    output = experiment.output_dir
    checkpoint = output / "checkpoints/fold_1/best_model.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["epoch"] == 1
    assert 0 <= state["best_val_dice"] <= 1
    assert len((output / "logs/fold_1/train_history.csv").read_text().splitlines()) == 2
    prediction = output / "outputs/fold_1/pred_masks/test.png"
    with Image.open(prediction) as image:
        assert image.size == (18, 12)
        assert set(image.get_flattened_data()) <= {0, 255}
    metrics = output / "metrics/fold_1/fold_1_test_metrics.json"
    assert json.loads(metrics.read_text())["n"] == 1
    assert calls == [True, False]
    monkeypatch.setattr(sys, "argv", ["taknet-train", "--evaluate-only"])
    train.main()
    assert calls == [True, False, False]
    monkeypatch.setattr(sys, "argv", ["taknet-train", "--skip-existing"])
    train.main()
    assert calls == [True, False, False]


def test_evaluation_cli(experiment, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "taknet-evaluate",
            "--gt-dir",
            str(experiment.dataset_root),
            "--pred-dir",
            str(experiment.dataset_root / "masks"),
            "--file-list",
            str(experiment.split_root / "fold_1/test_files.txt"),
            "--output-dir",
            str(experiment.output_dir),
        ],
    )
    evaluate.main()
    result = json.loads(capsys.readouterr().out)
    assert result["global"]["dice"] == pytest.approx(1)
    assert result["n_calibrated"] == 0
    assert Path(result["files"]["per_image_metrics_csv"]).is_file()

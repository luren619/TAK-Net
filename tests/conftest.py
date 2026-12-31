"""Temporary inputs shared across data and pipeline tests."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from taknet.config import ExperimentConfig


@pytest.fixture(scope="session")
def config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "experiment.json"


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def experiment(tmp_path: Path, config_path: Path) -> ExperimentConfig:
    cfg = ExperimentConfig.from_json(config_path).with_updates(
        dataset_root=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        split_root=tmp_path / "splits",
        pretrained_path=tmp_path / "missing.npz",
        batch_size=1,
        epochs=1,
        num_workers=0,
        img_size=32,
        device="cpu",
        folds=[1],
    )
    split = cfg.split_root / "fold_1"
    split.mkdir(parents=True)
    image = np.zeros((12, 18), dtype=np.uint8)
    image[3:9, 2:7] = 255
    image[0, :] = 128
    for name in ("train", "val", "test"):
        (split / f"{name}_files.txt").write_text(f"{name}.png\n", encoding="utf-8")
        for folder in ("imgs", "ceus", "masks"):
            directory = cfg.dataset_root / folder
            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(directory / f"{name}.png")
    return cfg

"""Contracts for paired inputs, configuration and private split metadata."""

import json
import pickle
from pathlib import Path

import pytest
import torch

from taknet.config import ExperimentConfig
from taknet.data import CarotidDualModalDataset, make_loader, read_file_list
from taknet.utils.provenance import inspect_splits, record_run


def test_relative_paths_do_not_depend_on_working_directory(
    config_path, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = ExperimentConfig.from_json(config_path)
    assert cfg.dataset_root == config_path.parents[1] / "data"
    assert cfg.with_updates(batch_size=1).batch_size == 1
    assert cfg.batch_size == 4


@pytest.mark.parametrize(
    "setting",
    [
        {"batch_size": 0},
        {"grad_accum": 0},
        {"threshold": 1.1},
        {"folds": [1, 1]},
        {"img_size": 31},
        {"num_workers": -1},
        {"num_classes": 3},
    ],
)
def test_invalid_settings(experiment, setting):
    with pytest.raises(ValueError):
        experiment.with_updates(**setting)


def test_paired_normalization_and_ignore_label(experiment):
    split = experiment.split_root / "fold_1" / "val_files.txt"
    loader = make_loader(experiment, split, False, False)
    # A nested initializer cannot be pickled by spawn-based workers.
    pickle.dumps(loader.worker_init_fn)
    batch = next(iter(loader))
    assert batch["original_size"].tolist() == [[12, 18]]
    assert batch["bmode"].shape == (1, 3, 32, 32)
    assert batch["bmode"].dtype == torch.float32
    assert batch["bmode"].amin() == -1 and batch["bmode"].amax() == 1
    torch.testing.assert_close(batch["bmode"], batch["ceus"])
    assert set(batch["label"].unique().tolist()) == {0, 1, 255}
    assert batch["label"][0, 0, 0] == 255
    assert batch["label"][0, 16, 7] == 1


def test_synchronized_flip(experiment):
    dataset = CarotidDualModalDataset(experiment.dataset_root, ["train.png"], 32, False)
    original = dataset[0]
    dataset.augment = True
    dataset.aug_cfg.update(
        hflip_prob=1,
        affine_prob=0,
        intensity_augmentation_independent_per_modality=False,
    )
    flipped = dataset[0]
    for key in ("label", "bmode", "ceus"):
        torch.testing.assert_close(flipped[key], original[key].flip(-1))


def test_missing_modality(experiment):
    (experiment.dataset_root / "ceus" / "val.png").unlink()
    with pytest.raises(FileNotFoundError, match="ceus"):
        CarotidDualModalDataset(experiment.dataset_root, ["val.png"], 32, False)


@pytest.mark.parametrize("entry", ["", "../other.png", "/image.png"])
def test_invalid_manifest(tmp_path: Path, entry):
    path = tmp_path / "list.txt"
    path.write_text(entry)
    with pytest.raises(ValueError):
        read_file_list(path)


@pytest.mark.parametrize("entries", ["train.png\n", "one.png\none.png\n"])
def test_split_overlap_or_duplicates(experiment, entries):
    fold = experiment.split_root / "fold_1"
    (fold / "test_files.txt").write_text(entries)
    with pytest.raises(ValueError, match="overlap|Repeated"):
        inspect_splits(fold, evaluate_only=False)


def test_evaluation_without_training_lists(experiment):
    fold = experiment.split_root / "fold_1"
    (fold / "train_files.txt").unlink()
    path = record_run(experiment, 1, torch.device("cpu"), evaluate_only=True)
    record = json.loads(path.read_text())
    assert record["splits"]["test"]["count"] == 1
    assert len(record["splits"]["test"]["sha256"]) == 64
    assert record["config"]["seed"] == experiment.seed
    assert "test.png" not in path.read_text()
    with pytest.raises(FileNotFoundError):
        inspect_splits(fold, evaluate_only=False)

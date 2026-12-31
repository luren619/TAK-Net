"""Check overlap, physical scale and aggregation conventions."""

import json
import math

import numpy as np
import pytest

from taknet.evaluation import evaluate_prediction_dir
from taknet.metrics import boundary_metrics, compute_binary_metrics, nsd_values
from taknet.utils.summary import summarize_metric_files


def test_ignore_pixels_and_uncalibrated_distances():
    pred = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    gt = np.array([[1, 0, 1], [0, 0, 0]], dtype=bool)
    valid = np.ones_like(gt)
    valid[1, 0] = False
    scores = compute_binary_metrics(pred, gt, valid)
    assert [scores[k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 2]
    assert scores["dice"] == pytest.approx(0.5)
    assert scores["iou"] == pytest.approx(1 / 3)
    assert math.isnan(scores["hd95_mm"])
    assert math.isnan(scores["nsd_0.25mm"])


def test_physical_distances_and_tolerance():
    gt = np.zeros((12, 12), bool)
    gt[4, 4] = True
    pred = np.roll(gt, 3, axis=1)
    scores = compute_binary_metrics(pred, gt, px_per_cm=40)
    assert scores["hd95_pixels"] == 3
    assert scores["assd_mm"] == pytest.approx(0.75)
    assert scores["nsd_0.25mm"] == 0
    assert scores["nsd_1.00mm"] == 1


def test_nsd_filters_ignore_halo():
    mask = np.zeros((12, 12), bool)
    mask[3:9, 3:9] = True
    valid = np.ones_like(mask)
    valid[2, 5] = False
    scores = nsd_values(mask, mask, valid, 0.1)
    assert scores["ignored_gt_contour_elements"] > 0
    assert scores["gt_contour_elements"] > 0
    assert scores["nsd_0.25mm"] == 1


def test_empty_contour_conventions():
    empty = np.zeros((3, 4), bool)
    valid = ~empty
    assert boundary_metrics(empty, empty) == (0, 0)
    assert boundary_metrics(empty, valid) == (5, 5)
    assert nsd_values(empty, empty, valid, 1)["nsd_0.25mm"] == 1
    assert nsd_values(empty, valid, valid, 1)["nsd_0.25mm"] == 0
    with pytest.raises(ValueError):
        nsd_values(empty, empty, valid, 0)


def test_calibration_and_fold_aggregation(experiment, tmp_path):
    ruler = tmp_path / "scale.csv"
    ruler.write_text("file,modality,px_per_cm\ntest.png,imgs,40\ntest.png,ceus,20\n")
    path = evaluate_prediction_dir(
        experiment.dataset_root,
        experiment.dataset_root / "masks",
        experiment.split_root / "fold_1" / "test_files.txt",
        tmp_path,
        "perfect",
        ruler,
    )
    result = json.loads(path.read_text())
    assert result["n_calibrated"] == 1
    assert result["global"]["dice"] == pytest.approx(1)
    assert result["per_image"]["nsd_0.25mm"]["mean"] == 1
    other = tmp_path / "other.json"
    result["global"]["dice"] = 0
    other.write_text(json.dumps(result))
    summary = summarize_metric_files([path, other], tmp_path / "summary.json")
    dice = json.loads(summary.read_text())["summary"]["global_dice"]
    assert dice["mean"] == pytest.approx(0.5)
    assert dice["std"] == pytest.approx(math.sqrt(0.5))
    assert summary.with_suffix(".csv").is_file()

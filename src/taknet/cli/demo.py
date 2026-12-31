"""Offline CPU smoke test for the real paired-image segmentation pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from taknet.config import ExperimentConfig
from taknet.data import make_loader
from taknet.engine import save_prediction_png, training_losses
from taknet.evaluation import evaluate_prediction_dir
from taknet.modeling import build_model
from taknet.utils.logging import seed_everything


def _make_sample(root: Path, size: int) -> Path:
    y, x = np.indices((size, size))
    distance = np.hypot(x - size / 2, y - size / 2)
    wall = (distance <= size / 3) & (distance >= size / 4)
    images = {
        "imgs": 30 + 170 * wall,
        "ceus": 10 + 230 * (distance < size / 4),
        "masks": np.where(y < 2, 128, 255 * wall),
    }
    for folder, pixels in images.items():
        (root / folder).mkdir()
        Image.fromarray(pixels.astype(np.uint8)).save(root / folder / "ring.png")
    manifest = root / "samples.txt"
    manifest.write_text("ring.png\n", encoding="utf-8")
    return manifest


@torch.inference_mode()
def run_demo(config: Path) -> dict:
    """Score a synthetic pair with a randomly initialized TAK-Net on CPU.

    Args:
        config: Path to the repository experiment JSON.

    Returns:
        Output shapes, training objective and global Dice for a single ring.
    """
    with TemporaryDirectory(prefix="taknet-") as directory:
        root = Path(directory)
        cfg = ExperimentConfig.from_json(config).with_updates(
            dataset_root=root, img_size=64, device="cpu", num_workers=0, batch_size=1
        )
        seed_everything(cfg.seed)
        manifest = _make_sample(root, cfg.img_size)
        loader = make_loader(cfg, manifest, augment=False, shuffle=False)
        batch = next(iter(loader))
        model = build_model(cfg, torch.device("cpu"), load_pretrained=False).eval()
        out = model(batch["bmode"], batch["ceus"], return_aux=True)
        loss, *_ = training_losses(out, batch["label"], cfg)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss in synthetic example")
        pred = out["logits"].softmax(dim=1)[0, 1] >= cfg.threshold
        save_prediction_png(pred.numpy(), root / "pred" / "ring.png")
        metrics = evaluate_prediction_dir(root, root / "pred", manifest, root, "demo")
        scores = json.loads(metrics.read_text(encoding="utf-8"))
        return {
            "synthetic": True,
            "samples": scores["n"],
            "logits": list(out["logits"].shape),
            "aux_logits": [list(t.shape) for t in out["aux_logits"]],
            "locator_logits": [list(t.shape) for t in out["locator_logits"]],
            "loss": loss.item(),
            "dice": scores["global"]["dice"],
        }


def main() -> None:
    """Print diagnostics for a synthetic sample without using private data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run_demo(args.config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

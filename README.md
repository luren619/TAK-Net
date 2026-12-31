# TAK-Net

[![CI](https://github.com/luren619/TAK-Net/actions/workflows/ci.yml/badge.svg)](https://github.com/luren619/TAK-Net/actions/workflows/ci.yml)

Official PyTorch implementation of **TAK-Net**, a paired B-mode/contrast-enhanced
ultrasound (CEUS) network for carotid wall segmentation in Takayasu arteritis.

TAK-Net contains three task-oriented components:

- **DAF** adaptively fuses aligned B-mode and CEUS features at corresponding encoder levels.
- **MCE** aggregates full-scale features and calibrates multi-scale spatial context.
- **LGD** predicts a detached localization map and uses it to guide decoder features.

A separate auxiliary segmentation head supervises high-resolution decoder features
during training. The default inference interface returns only the main logits.

## Repository scope

This repository includes training, evaluation, automated tests and a CPU demo.
Clinical images, split lists, pretrained weights, checkpoints, and experiment logs are
not redistributed.

## Quick start

Run the following commands in a new checkout. Python 3.10, 3.11 and 3.12
have been tested on CPU. Runtime and development dependencies are defined in
[pyproject.toml](pyproject.toml). The requirements file delegates to that project.

```bash
git clone https://github.com/luren619/TAK-Net.git
cd TAK-Net
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
taknet-demo
```

The demo runs the full network with random weights on a synthetic 64 × 64
pair. It loads the images, computes all three losses, writes a temporary
mask and scores it. No clinical data, GPU, pretrained archive or network
access is required after installation. Expect one sample and these shapes.

| Output | Shape (N, C, H, W) |
| --- | --- |
| Segmentation logits | 1 × 2 × 64 × 64 |
| Auxiliary logits | 1 × 1 × 32 × 32 |
| Localization logits | 1 × 1 × 16 × 16 |

The printed loss and Dice are smoke-test diagnostics. Clinical scores cannot
be reproduced from this public checkout alone.

## Project layout

| Path | Purpose |
| --- | --- |
| [src/taknet](src/taknet) | Paired data, losses, training, inference and metrics |
| [models](src/taknet/models) | Dual encoders, DAF, MCE, LGD and transformer decoder |
| [configs](configs) | Reference experiment settings |
| [data](data/README.md) and [splits](splits/README.md) | Input format and patient-level partitioning |
| [tests](tests) | Unit tests and offline integration tests |
| [docs](docs/reproducibility.md) | Experiment protocol, output files and metric aggregation |

## Paper experiment setup

The paper experiments used Python 3.10, PyTorch 2.6.0, and torchvision 0.21.0.
For a runtime-only environment, start from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Download the ImageNet-21k pretrained hybrid R50-ViT-B/16 weights and place them at:

```text
weights/imagenet21k_R50+ViT-B_16.npz
```

The weights are distributed by the original ViT/TransUNet projects and are not included
in this repository. They can be downloaded with:

```bash
mkdir -p weights
curl -L \
  https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz \
  -o weights/imagenet21k_R50+ViT-B_16.npz
```

## Data layout

The paired images and masks must share the same filename:

```text
data/
  imgs/       # grayscale B-mode images
  ceus/       # spatially corresponding grayscale CEUS images
  masks/      # binary carotid-wall masks
```

Images may retain their original resolution; they are resized to 224 x 224 for model
input, and predictions are restored to the original image size. Mask values are `0` for
background and `255` for carotid wall. The optional value `128` marks ignored pixels.

Prepare the five-fold text files according to [splits/README.md](splits/README.md).
The data split must be case-disjoint.

## Configuration

The paper configuration is provided in
[`configs/experiment.json`](configs/experiment.json). Paths are resolved relative to the
repository root. If a ruler-scale CSV is available, set `ruler_scale_csv` to its path to
report HD95, ASSD, and NSD in millimetres. Otherwise, pixel-based
metrics are still reported and physical metrics (including NSD) are recorded as NaN. The
scale CSV accepts the columns `relative_path`, `modality`,
and `px_per_cm`; only `relative_path` (or `file`) and `px_per_cm` are required.

## Training and evaluation

Run one fold:

```bash
taknet-train --config configs/experiment.json --folds 1
```

Run all five folds sequentially:

```bash
taknet-train --config configs/experiment.json
```

Evaluate existing checkpoints without retraining:

```bash
taknet-train --config configs/experiment.json --evaluate-only
```

Predicted masks, checkpoints, logs, and metric summaries are written
under `outputs/taknet_5fold/` by default.

To evaluate externally generated binary masks:

```bash
taknet-evaluate \
  --gt-dir data \
  --pred-dir path/to/pred_masks \
  --file-list splits/fold_1/test_files.txt \
  --output-dir outputs/external_eval \
  --run-name external
```

## Metrics

`taknet-evaluate` reports overlap metrics (Dice, IoU, precision, recall), boundary metrics
(HD95, ASSD) and the normalized surface Dice (NSD).

NSD follows the contour-length-weighted formulation of Nikolov et al. (2021).
Contour elements are extracted with the marching-square lookup tables of the official
[DeepMind surface-distance](https://github.com/deepmind/surface-distance) implementation
(version 0.1, vendored unmodified under `src/taknet/_vendor/surface_distance/`,
Apache License 2.0), weighted by their physical contour length, and compared against the
distance tolerance `tau`. The paper uses `tau = 0.25` mm as the primary tolerance and
`tau = 0.50`/`1.00` mm as sensitivity analyses; `nsd_values` accepts custom tolerances.
Contour elements that touch ignored mask pixels (`128`) or their one-pixel halo are
removed from both the numerator and the denominator, instead of zeroing the mask before
contour extraction (which would create artificial boundaries). When both contours are
empty, NSD is 1; when exactly one is empty, it is 0. NSD is defined in millimetres and
therefore requires the ruler-scale CSV.

## Development checks

```bash
ruff check .
ruff format --check .
python -m pytest -q --cov --cov-report=term-missing --cov-fail-under=70
```

CI runs these checks on pull requests and pushes to main. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the review workflow.

## Reproducibility notes

See the [run guide](docs/reproducibility.md) for checkpoint selection,
split checks, per-fold logs, output layout and aggregation conventions.


- The default random seed is 42, with deterministic PyTorch operations enabled when available.
- B-mode and CEUS share geometric augmentation parameters; intensity augmentation is sampled independently.
- The supplied configuration records all model, loss, optimization, and five-fold settings used by the main experiment.
- The clinical dataset is not included because it contains sensitive medical data.

## Acknowledgements

The hybrid ResNetV2-ViT backbone and decoder are adapted from
[TransUNet](https://github.com/Beckschen/TransUNet), which is distributed under
the Apache License 2.0. The normalized surface Dice implementation vendors the
official [DeepMind surface-distance](https://github.com/deepmind/surface-distance)
library (version 0.1, Apache License 2.0, unmodified). TAK-Net adds the paired
B-mode/CEUS encoders, DAF, MCE,
LGD, task-specific training objectives, data pipeline, the ignore-aware NSD contour
filtering, and evaluation code.

## License

This project is released under the Apache License 2.0.

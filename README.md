# TAK-Net

**Dual-Modal Adaptive Fusion and Localization-Guided Carotid Wall Segmentation in Takayasu Arteritis**

[Method](#method) · [Quick start](#quick-start) · [Training](#training) · [Evaluation](#evaluation) · [Model code](src/taknet/models/taknet.py) · [Experiment configuration](configs/experiment.json)

This repository provides the official PyTorch implementation of **TAK-Net**.
Given a pair of longitudinal B-mode and contrast-enhanced ultrasound (CEUS)
images of the same carotid artery segment, TAK-Net predicts a binary mask of
the arterial wall.

## Method

The carotid wall is thin, and the visibility of its boundaries varies along
the vessel. B-mode ultrasound shows tissue structure around the artery, while
CEUS highlights the lumen–wall interface. TAK-Net learns how much to rely on
each modality at each location. During decoding, it first estimates where
the wall lies, then uses that estimate to refine the boundary.

```mermaid
flowchart LR
    B["B-mode encoder"] --> F["DAF"]
    C["CEUS encoder"] --> F
    F --> M["MCE"]
    M -->|Deepest scale| V["ViT"]
    M -->|Three skip connections| D["Decoder with LGD"]
    V --> D
    D --> Y["Wall mask"]
    classDef module fill:#e6f3f1,stroke:#26786e,color:#123d38
    class F,M,D module
```

Two independent ResNetV2 encoders extract features at four resolutions.
A 12-layer Vision Transformer processes the coarsest features, and a
four-stage decoder reconstructs the mask. Three modules connect these stages.

- **[Dual-Modal Adaptive Fusion (DAF)](src/taknet/models/taknet.py#L24)**
  combines local and global context to weight B-mode and CEUS features
  across spatial locations and channels at each resolution.
- **[Multi-Scale Context Encoding (MCE)](src/taknet/models/taknet.py#L96)**
  aligns features from all four scales at each target resolution. This
  gives fine boundary features access to the surrounding anatomy.
- **[Localization-Guided Decoding (LGD)](src/taknet/models/taknet.py#L145)**
  predicts a coarse wall region after the second decoder stage. A spatial
  gate uses this prediction to refine features before the third stage.
  A dilated wall mask supervises the localization head. The gate receives
  a detached copy of the resulting probability map.

At encoder levels 2 and 3, [modality context residual calibration (MCRC)](src/taknet/models/taknet.py#L201)
refines each modality before fusion. After cross-scale aggregation,
[dilated spatial residual calibration (DSRC)](src/taknet/models/taknet.py#L273)
combines three parallel 3 × 3 convolutions at dilation rates 1, 2 and 4
with a global pooling branch.

## Quick start

The paper experiments used Python 3.10, PyTorch 2.6.0 and torchvision 0.21.0.
Install the package and run the model from the repository root.

```bash
git clone https://github.com/luren619/TAK-Net.git
cd TAK-Net
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
taknet-demo
```

The CPU demo uses random weights and a synthetic 64 × 64 image pair. It runs the
forward pass, computes the [training losses](src/taknet/engine.py#L119)
and evaluates the predicted mask. No downloads are needed after installation.

<details>
<summary>Run TAK-Net from Python at the paper resolution</summary>

```python
import torch

from taknet.config import ExperimentConfig
from taknet.modeling import build_model

cfg = ExperimentConfig.from_json("configs/experiment.json")
model = build_model(cfg, torch.device("cpu"), load_pretrained=False).eval()

# Each modality is a grayscale image repeated across three channels.
bmode = torch.rand(1, 3, 224, 224) * 2 - 1
ceus = torch.rand(1, 3, 224, 224) * 2 - 1

with torch.inference_mode():
    logits = model(bmode, ceus)
    wall = logits.softmax(dim=1)[:, 1] >= cfg.threshold

print(wall.shape)  # torch.Size([1, 224, 224])
```

Use [load_model_for_inference](src/taknet/engine.py#L380) with a trained
checkpoint for predictions on real images.

</details>

## Training

### Paired ultrasound data

Place each aligned image pair and its annotation under the same filename.

```text
data/
├── imgs/example.png       # B-mode
├── ceus/example.png       # CEUS
└── masks/example.png      # Carotid wall
```

Use grayscale masks with pixel values `0` for background, `255` for the wall
and `128` for ignored regions. The loader resizes each pair to 224 × 224 and
applies the same geometric augmentation to both images and the mask.

The clinical images and patient assignments remain private. To train on
your own cohort, follow the [data guide](data/README.md) and prepare
[patient-disjoint split lists](splits/README.md) for each fold.

### Backbone initialization

Download the ImageNet-21k R50-ViT-B/16 weights to the path used by
[the reference configuration](configs/experiment.json).

```bash
mkdir -p weights
curl -fL https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz \
  -o weights/imagenet21k_R50+ViT-B_16.npz
```

### Five-fold cross-validation

```bash
# Train and evaluate one fold
taknet-train --config configs/experiment.json --folds 1

# Train and evaluate all five folds
taknet-train --config configs/experiment.json
```

For each fold, the training script selects the checkpoint with the highest
validation Dice, restores foreground probabilities to the original image
size and thresholds them at 0.5. Checkpoints, masks, logs and scores are
saved under `outputs/taknet_5fold/`. The [experiment guide](docs/reproducibility.md)
describes the training schedule, output files and fold aggregation.

## Evaluation

To evaluate trained checkpoints or score masks produced by another model,
use the corresponding command below.

```bash
# Evaluate saved TAK-Net checkpoints
taknet-train --config configs/experiment.json --evaluate-only

# Score external binary masks on the same test split
taknet-evaluate \
  --gt-dir data \
  --pred-dir path/to/pred_masks \
  --file-list splits/fold_1/test_files.txt \
  --output-dir outputs/external_eval \
  --run-name external
```

The [evaluation code](src/taknet/metrics.py) reports Dice, IoU, precision,
recall, HD95, ASSD and normalized surface Dice (NSD). Supply
[image calibration](data/README.md#splitting-and-calibration) through
`ruler_scale_csv` in the configuration or `--ruler-csv` in `taknet-evaluate`
to compute distances in millimetres and NSD at **0.25 mm**, 0.50 mm and
1.00 mm. See the [metric definitions](docs/reproducibility.md#surface-metrics)
for contour weighting and treatment of ignored regions.

## Acknowledgements and license

The hybrid backbone and decoder build on
[TransUNet](https://github.com/Beckschen/TransUNet). The NSD implementation
uses [DeepMind surface-distance](https://github.com/deepmind/surface-distance)
with an ignore-aware contour filter in TAK-Net. Both projects are licensed
under Apache 2.0.

[Apache 2.0 license](LICENSE) · [Contributing and tests](CONTRIBUTING.md) · [CI](https://github.com/luren619/TAK-Net/actions/workflows/ci.yml)

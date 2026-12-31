# Reproducing an experiment

## Before training

1. Use a clean checkout of a recorded commit and install from the repository
   root. Record the approved dataset version and annotation procedure privately.
2. Verify case disjointness, spatial alignment and native ruler measurements.
   Record the source and checksum of the pretrained weights. The code expects
   the hybrid ImageNet-21k R50-ViT-B/16 NPZ archive.
3. Start from [experiment.json](../configs/experiment.json). For overrides,
   copy it to `configs/experiment.local.json`. Relative paths in JSON are
   resolved from the parent of the configuration directory. CLI paths use
   the working directory.
4. Keep a separate output directory for each model, configuration and seed.
   Reusing one can overwrite histories, checkpoints and predictions.
   The optional `--skip-existing` checks only sample count and global Dice.
   Use it only when the split, checkpoint and settings are unchanged.

## Example run

With data, weights and three split lists per fold prepared,
run from the repository root.

```bash
mkdir -p outputs/baseline
python -m pip freeze > outputs/baseline/environment.txt
PYTHONHASHSEED=42 taknet-train --config configs/experiment.json --output-dir outputs/baseline
```

The reference configuration uses 224 × 224 inputs, batch size 4, eight
accumulation steps, AdamW, learning rate 0.00005 and up to 50 epochs per fold.
Seed 42 is set for each fold. PyTorch requests deterministic kernels in
warning mode. Results may vary by hardware and library version.

Training uses the training partition for gradient updates. Validation Dice
selects the best checkpoint and controls early stopping. Keep the threshold
fixed before testing. The reference value is 0.5. Validation uses a strict
greater-than comparison on the model grid. Test inference restores foreground
probabilities by bilinear interpolation and uses greater-than-or-equal at
native resolution. Report the distinction when comparing scores.

## Run records

| Relative path inside the output directory | Contents |
| --- | --- |
| `logs/fold_N/train_*.json`, `logs/fold_N/evaluate_*.json` | Command, effective settings, seed, Git revision and dirty state when available, split counts and SHA-256 hashes, device and package versions |
| `logs/fold_N/train_history.csv` | Epoch losses, validation scores, learning rate and gradient norm |
| `checkpoints/fold_N/best_model.pth` | Model, selected epoch, validation Dice and configuration for inference |
| `outputs/fold_N/pred_masks/` | Native-size binary predictions |
| `metrics/fold_N/` | Test summary and per-image CSV |
| `metrics/test_5fold_summary.json` and `.csv` | Summary for runs with at least two selected folds |

Manifests hash file lists only. Archive the dataset version and weight checksum
separately. Logs may contain private paths and per-image results. Keep them local.
The checkpoint omits optimizer and scheduler state and supports inference only.

## Reporting

Global overlap pools valid pixels within each fold. Per-image summaries
average finite observations. The cross-fold summary gives equal weight to
each finite fold score and uses the sample standard deviation, or zero
for one finite score. Report which folds ran, metric units, calibrated image
count and NSD tolerances. Missing physical metrics appear as NaN. With both
masks empty the implemented test Dice is 0 and NSD is 1.

The public demo uses one synthetic ring and random weights. It checks the
software path only. Clinical performance requires approved data, original
splits, calibration and trained weights. No clinical scores are inferred from
the demonstration.

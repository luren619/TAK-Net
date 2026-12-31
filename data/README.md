# Preparing paired data

The study uses registered B-mode and contrast-enhanced ultrasound (CEUS)
images with carotid-wall masks. The clinical dataset, patient-to-frame mapping,
fold lists and scale measurements are private. This project provides no patient
data download. Use only data for which you have approval. For a public example,
run `taknet-demo` from the repository root.

## File contract

For each sample, prepare three grayscale, spatially aligned, lossless PNGs
with the same filename and native dimensions. For example,

```text
data/
  imgs/example.png
  ceus/example.png
  masks/example.png
```

Use 8-bit B-mode and CEUS inputs. For masks use exactly these intensity values.

| Stored value | Meaning | Training label |
| --- | --- | --- |
| 0 | Background | 0 |
| 255 | Carotid wall | 1 |
| 128 | Ignore | 255 |

The loader resizes images with bilinear interpolation and masks with nearest
neighbour. Each grayscale image is replicated into three channels and normalized
to [-1, 1]. Geometric augmentation is shared across the pair and mask.
Independent intensity perturbations apply only to training images.

## Splitting and calibration

Assign patients to partitions before exporting any frames. Follow the
[fold layout](../splits/README.md). Give each file a globally unique basename
so that the optional ruler CSV can match it unambiguously. Example only:

```csv
relative_path,modality,px_per_cm
example.png,imgs,40
```

Set `ruler_scale_csv` in a private `configs/experiment.local.json` copied from
the example configuration. Use a positive pixel density at native resolution.
If multiple rows exist for an image, the B-mode row takes precedence.

Keep the dataset release ID, labeling protocol, authorized source, scale CSV
and patient assignments in your controlled research storage. Remove identifiers
from filenames, metadata and burned-in overlays before any permitted sharing.
Git ignores this directory's contents except this guide.

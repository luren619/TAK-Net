# Split files

Create one directory per fold:

```text
splits/
  fold_1/
    train_files.txt
    val_files.txt
    test_files.txt
  ...
  fold_5/
    train_files.txt
    val_files.txt
    test_files.txt
```

Each text file contains one image filename per line. The same filename must exist
under `data/imgs`, `data/ceus`, and `data/masks`. Keep all frames from the same
case in the same fold to prevent case-level leakage.

Within each fold, training, validation and test sets must be disjoint at the
patient level. A patient's frames may move between partitions across
cross-validation folds. Each patient should contribute to one held-out test fold.

The training CLI rejects empty manifests, duplicate sample names and names
shared between partitions in a fold. It cannot infer patient identity from
different filenames. Verify the patient mapping separately. Evaluation-only
runs require the test list and check any other lists present. Keep private
manifests under this directory and out of Git.

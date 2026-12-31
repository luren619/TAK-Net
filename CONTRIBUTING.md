# Contributing to TAK-Net

Use a short-lived branch such as `feature/paired-loader` or `fix/ignore-mask`.
Keep formatting separate from behavioral changes. Use focused commits such
as `fix: mask ignored pixels in auxiliary loss`.

From the repository root, activate a virtual environment and run

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
python -m pytest -q --cov --cov-report=term-missing --cov-fail-under=70
```

Use `ruff format .` to apply formatting. Python source uses an 88-column
limit, type annotations and Google-style docstrings for public APIs.
Describe tensor dimensions, units and ignore values where relevant.
Preserve third-party attribution. Ruff and coverage exclude the unchanged
vendored library.

Use synthetic fixtures in tests. Keep clinical images, split lists, machine
paths, logs and model files private. Before publishing, review `git diff --cached`
and `git status`. Open a pull request against `main`, describe the verification
and any experimental impact, and check CI before merging. For a final
experiment, retain the Git revision and tag the reviewed version used.

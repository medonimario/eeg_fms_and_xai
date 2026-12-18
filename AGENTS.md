# Working on EEG classification

The active package is `src/finetune`. Keep it independent of other checkouts. Scope changes to the classification stage until the user requests explainability or a new foundation model.

## Environment and checks

- Use Python 3.11 in `conda activate eeg_fms_and_xai` locally. Install with `python -m pip install -e '.[dev]'`. Keep direct application pins in `requirements.txt`, test and lint tools in `requirements_dev.txt`, and the matched CUDA wheels in `requirements-hpc.txt`.
- Run `python -m pytest -q`, `python -m ruff check .` and `python -m ruff format --check .`. Keep 120 columns, type hints and concise Google-style docstrings. Test with synthetic data. Report skips and distinguish local tests from actual cluster execution.
- Consult `python -m finetune --help` and the [workflow](README.md). Update the relevant guides when CLI, saved artifacts, dependencies or model defaults change.
- Never commit .env files, private LSF jobs, datasets, participant manifests, caches, checkpoints or run outputs. Use .env.example for public settings. Keep credentials and absolute paths out of logged configs. Default to disabled W&B for tests. Keep local job edits when regenerating scripts.

## Experiment invariants

- Preserve the ordered 64 × 800 input, microvolt cache, single neural division by 100, group seed 42, train seed 0 and rotation of ten disjoint folds. Validate any data changes for group leakage and cache compatibility.
- Fit preprocessing and estimators on training groups. Select epochs or C by validation balanced accuracy. Test diagnostics must not affect model state, RNG or selection. Keep smoke results out of summaries.
- Add a binary adapter in `model.py` and a builder and defaults in `profiles.py`. Use the shared fold runner, result schema and tracking. Explicitly handle model-specific preprocessing, optimizer groups and checkpoint formats. Test trainable parameters, batch size one, a CPU fit, restore and saved predictions. Scratch models must not read pretrained weights.
- Read [methods](src/finetune/README.md) and [DTU instructions](src/finetune/hpc/README.md) before changing experiment behavior. Validate generated scripts with `bash -n`. Never submit training jobs or upload results as a side effect of testing.

## REVE
- See [REVE methods and setup](src/finetune/REVE.md). Use `python -m finetune.reve_assets` once on a connected machine and `python -m finetune.reve_assets --check` offline. Keep the two pinned assets outside Git and verify the native Braindecode adapter against both on upgrade.
- Preserve the 25-epoch, 256-effective-batch profiles and their distinct normalization and readout policies. Test with `python -m pytest tests/finetune/test_reve.py`. Never update source files in a checkout running sequential folds.

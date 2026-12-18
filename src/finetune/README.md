# Finetuning and baseline reference

[Local quick start](../../README.md) · [DTU jobs](hpc/README.md) · [Environment example](../../.env.example)

The unit of prediction is a four-second EEG window from one participant. The unit of splitting is the whole interaction group. Prepare one cache per task and reuse it across models and seeds. None of the runs depend on another model's predictions.

## Prepare a task

Run from the repository root. Set the corresponding dataset variable in `.env` or pass `--data-dir`. Use the directory containing the files or the parent of `preprocessed/`. Run only the commands for the tasks you need.

```bash
python -m finetune prepare --dataset mg --contrast solo-coordination --cache data/processed/mg_solo_coordination
python -m finetune prepare --dataset mg --contrast solo-spontaneous --cache data/processed/mg_solo_spontaneous
python -m finetune prepare --dataset mg --contrast spontaneous-coordination --cache data/processed/mg_spont_coord
python -m finetune prepare --dataset fg --fg-task feedback --cache data/processed/fg_feedback
python -m finetune prepare --dataset fg --fg-task interaction --cache data/processed/fg_interaction
python -m finetune prepare --dataset circling --cache data/processed/circling
```

| Task | Class 0 | Class 1 | Group |
|---|---|---|---|
| MirrorGame solo-coordination | Solo | Coordination | Dyad |
| MirrorGame solo-spontaneous | Solo | Spontaneous | Dyad |
| MirrorGame spontaneous-coordination | Spontaneous | Coordination | Dyad |
| ForceGame feedback | Event ends in `n` | All other events | Triad |
| ForceGame interaction | Event starts with `T1P` | Event starts with `T3P` | Triad |
| Circling | `closed1` | `open` | Dyad |

**MirrorGame** uses `MG_DATASET_PATH`. In `s_101_Solo.set`, the first digit identifies the member and the last two identify the dyad. Both members must have both selected conditions. Add the average-reference projector without applying it, resample each six-second epoch to 200 Hz, reorder the channels and retain samples `[0:800]` and `[400:1200]`.

**ForceGame** uses `FG_DATASET_PATH`. In `301A…-epo.fif`, 301 identifies the triad and A identifies the member. For interaction, retain only the two listed prefixes regardless of feedback suffix. Assign triads before filtering. The epoch must start at −0.5 s. Crop through 3.5 s and resample to 200 Hz. The default `--fg-endpoint strict` expects 800 samples. If the inclusive endpoint yields 801, verify the timing and repeat in a fresh cache with `--fg-endpoint trim`. It discards only sample 801 and records the choice.

**Circling** uses `CIRCLING_DATASET_PATH` and files matching `*_ave_epo.fif` with `pair<digits>` in the name. Use only a trusted local artifact dictionary. Set `CIRCLING_BAD_SEGMENTS`, pass `--bad-segments` or put `dict_with_short_bad_epochs.pickle` in the parent of the recording directory. Crop the first two seconds, drop six practice epochs (twelve for pair 2030), then slide four-second windows every two seconds. Each bad index identifies trial `i // 3` and six-second section `i % 3`. Exclude all overlapping windows before resampling.

### Validate the cache

```bash
export CACHE_DIR=data/processed/fg_interaction
python -m finetune check
```

This export selects the active cache for subsequent commands in this shell. Use `unset CACHE_DIR` to return to the value in `.env`. Passing `--cache` to a single command leaves the active setting unchanged.

A finished cache has `files.csv`, `windows.csv`, one float32 microvolt array per included recording and a final `cache.json`. New manifests use recording basenames. Treat them as private. Preserve the whole directory unchanged across models. A failed preparation may leave partial files. Use a new destination when retrying.

The check validates the metadata hash, ten folds, both classes in every partition, group and participant separation, unique window references, array shapes and index bounds. It reads array headers. It does not hash every signal or verify that the event labels reflect the study design. Inspect the event counts and group IDs yourself before interpreting a run.

## Evaluation protocol

1. Sort group IDs, shuffle with NumPy RandomState seed 42, then apply ten-fold KFold without further shuffling. Fold `k` is test, `(k + 1) % 10` is validation, and the remaining eight are training. Both participants of a dyad or all three members of a triad stay together, including all overlapping windows. Training seed defaults to 0.
2. Select by validation balanced accuracy. Ties keep the first neural epoch or the smallest logistic C. The test curves are diagnostic. Do not select hyperparameters or the epoch from test scores.
3. Restore the selected model, then evaluate the held-out fold. Probability must exceed 0.5 to predict class 1. Scores are window-level loss, accuracy, balanced accuracy, ROC AUC, trapezoidal PR AUC, average precision, F1 and a confusion matrix ordered by classes 0, 1.
4. Report equal-weight fold means and sample SD. Overlapping windows are correlated. The SD is descriptive and is not a confidence interval.

## Models and defaults

### Spectral baselines

`baseline` extracts fixed log10 absolute power in delta (1–4 Hz), theta (4–8), alpha (8–13), beta (13–30) and low gamma (30–45). It uses Welch spectra, a periodic Hann window of 400 samples, a 200-sample stride, trapezoidal integration and a floor of 1e−12 µV². `bandpower` averages periodograms before taking logs and gives 320 features. `time-bandpower` retains separate 0–2, 1–3 and 2–4 s bins and gives 960 features.

Each fold fits StandardScaler and L2 logistic regression on training windows only. The default C grid is 0.01, 0.1, 1, 10, 100. Override with `--c-values 0.01 0.1 1`. The solver is LBFGS with `--max-iter 2000`. A convergence warning fails the fit. Use `--feature-batch-size` and `--num-threads` to control resources.

### Neural profiles

For REVE, see the [checkpoint setup, patching and comparison protocol](REVE.md). The REVE full LR below is the encoder rate. The readout uses a 10× multiplier.

| CLI choice | Epochs | Warmup | Batch × accumulation | Peak LR | Layer decay | Weight decay | DropPath |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--model reve-probe` | 25 | 0 | 16 × 16 | 1e−3 | 1 | 0 | 0 |
| `--model reve` | 25 | 5 | 16 × 16 | 3e−5 | 1 | 0.05 | 0 |
| `--model eegnet` | 100 | 0 | 64 × 1 | 1e−3 | 1 | 0 | 0 |
| `--model labram-probe` | 10 | 0 | 128 × 2 | 1e−3 | 1 | 0 | 0 |
| `--model labram` (default) | 10 | 5 | 128 × 2 | MG 1e−4, others 5e−4 | 0.65 | 0.05 | 0.2 |
| `--model labram --initialization random` | 100 | 5 | 128 × 2 | 1e−4 | 1 | 0.05 | 0.2 |

- **EEGNet-8,2** trains from scratch with `--eegnet-dropout 0.5`. It never loads a checkpoint.
- **LaBraM linear probe** is a new starting recipe. It loads the pretrained LaBraM student and freezes the whole encoder, including mean-pooling normalization. The encoder stays in eval mode. Only 200 linear weights and one bias train. Features are computed on each pass.
- **LaBraM full finetuning** adapts all parameters. The adapter converts original student weights into Braindecode LaBraM Base, keeps four temporal patches, uses channel names to select positions from the 128-channel table, initializes a fresh pooling norm and binary head, and strictly loads the converted backbone.
- **Random LaBraM** uses the same architecture without reading pretrained weights. Its default training budget differs. For a comparison that isolates initialization, match the full pretrained command and add `--initialization random --epochs 10 --layer-decay 0.65 --lr 1e-4` for MirrorGame or use `--lr 5e-4` for the other datasets.

Neural inputs are ordered 64 × 800 windows divided by 100 once. Each model produces one logit. Training uses unweighted BCEWithLogitsLoss and AdamW (betas 0.9 and 0.999, epsilon 1e−8). The schedule uses inclusive linear warmup then per-update cosine decay toward `--min-lr 1e-6`. CUDA uses mixed precision unless `--no-amp` is set. CPU uses float32.

Drop incomplete training batches and accumulation groups. Validation and test keep every window. If memory is tight, try `--batch-size 64 --update-freq 4` for LaBraM to preserve the effective batch size. Record the change. The training partition must support at least one complete update. When shortening a run, set `--warmup-epochs` below `--epochs`.

## Logs, recovery and figures

| Location | Contents |
|---|---|
| `fold_k/config.json` | Resolved options, cache and source hashes, package versions, optimizer or classifier settings. Neural configs include trainable count, effective batch, steps per epoch, AMP status and pretrained hash when applicable. |
| `fold_k/execution.json` | UTC start time, Git commit when available, platform and LSF job ID |
| `fold_k/*_windows.csv`, `*_predictions.csv` | Exact window membership and predicted probabilities with labels |
| `fold_k/history.json`, `epoch_metrics.csv` | Per-batch history and per-epoch train, validation and test curves, final update LR range and timings |
| `fold_k/best_model.pt` | Selected neural state dictionary with `backbone.*` names |
| `features.json`, `features.npy`, `feature_*.csv` | Baseline feature specification, matrix and row/column identities |
| `fold_k/selection.csv`, `coefficients.csv`, `model.joblib` | Baseline validation grid, coefficients and selected fitted pipeline |
| `fold_k/result.json` | Completion marker, config hash, selected epoch or C and final scores |
| CV root | `experiment.json` for settings shared by all folds, `selected.csv` for fold choices, `fold_metrics.csv` for test scores and `summary.json` for mean and SD |

A single neural `train` command writes directly to its output directory. A single `baseline --fold k` still creates a `fold_k/` subdirectory. Full CV summarizes automatically. To recover interrupted neural CV, preserve completed folds, move any incomplete fold aside and rerun missing folds with identical settings, source, environment and cache. Use the same W&B group. This example replaces missing fold 3 in the local quick start.

```bash
python -m finetune train --model labram --fold 3 --device cpu --num-workers 0 --output runs/mg/finetune/fold_3
python -m finetune summarize --output runs/mg/finetune
python -m finetune plot --output runs/mg/finetune
```

The saved weights do not include resumable optimizer state. Restart interrupted baselines in a fresh output directory. Summary rejects incomplete, smoke, modified-config and mismatched runs. Neural plots use evaluation-mode training scores and show mean ± sample SD across folds. Find PNG, PDF, SVG and curve CSVs under `figures/`. Use the [comparison command](../../README.md#5-read-and-compare-results) for cross-model tables.

### Optional W&B

Set `WANDB_MODE=offline` to record locally or `online` for live tracking. Use `WANDB_PROJECT`, optional `WANDB_ENTITY` and `WANDB_API_KEY` in the private `.env`, or authenticate via `wandb login`. CLI tracking flags take precedence. One run per fold shares a group named after the experiment directory unless `WANDB_RUN_GROUP` or `--wandb-group` is specified. Give explicit groups unique names across tasks and sweeps.

The integration logs resolved configs, candidate or optimizer metrics, epoch diagnostics and final scores. Neural progress logs every 20 updates and the last update of each epoch. Change with `--wandb-log-every`. Code, Git, console capture and SDK metadata collection are disabled in the integration. No EEG, predictions or weights are attached. Sync an offline run only when intended with `wandb sync RUN/fold_0/wandb/offline-run-*`. Local exports work with tracking disabled.

## Code map

`__main__.py` handles arguments and private settings. `data.py` handles caching and grouped splits. `baseline.py` owns the spectral pipeline. Neural builders and defaults live in `profiles.py`, adapters in `model.py`, and optimization in `training.py`. `runner.py` orchestrates neural folds. `monitoring.py` records curves, `tracking.py` manages W&B, `results.py` validates and compares runs, and `plotting.py` exports figures.

# Hyperscanning EEG classification

Compare band-power logistic regression, EEGNet, linear probes and full finetuning of LaBraM and REVE-Base on identical dyad or triad splits. Randomly initialized LaBraM is available as a pretraining control. All commands run from the repository root. This stage covers classification only.

- [REVE setup and comparison](src/finetune/REVE.md) covers offline weights, DTU jobs and the 25-epoch protocol.
- [Experiments and methods](src/finetune/README.md) covers all six tasks, model defaults, outputs and recovery.
- [DTU cluster guide](src/finetune/hpc/README.md) covers the Python venv, cache transfer, LSF files and submission order.
- [Development guide](AGENTS.md) covers tests, privacy and adding a model.

## 1. Set up locally

Use Python 3.11. The existing `eeg_fms_and_xai` environment already has the editable package and test tools installed on the development Mac. On a new machine, create it first with `conda create -n eeg_fms_and_xai python=3.11 pip`.

```bash
conda activate eeg_fms_and_xai
python -m pip install -e '.[dev]'
python -m pip check
python -m finetune --help
cp -n .env.example .env
```

Edit your private `.env` using [the example](.env.example) as a guide. For the example below, set `MG_DATASET_PATH` to the directory of preprocessed MirrorGame recordings or its parent. Keep `CACHE_DIR=data/processed/mg_solo_coordination`. Set `LABRAM_CHECKPOINT` to your original student checkpoint if it is outside `models/labram-base.pth`. Only pretrained LaBraM runs need that file. For REVE, run `python -m finetune.reve_assets` once first. No model downloads occur during training.

CLI arguments override shell exports, which override the repository `.env`. Relative paths are relative to the working directory. Keep a separate `.env` on each machine. W&B defaults to disabled. The repository excludes credentials, raw data, caches, model weights, results and private LSF jobs from Git under the documented paths.

## 2. Prepare and inspect one task

```bash
python -m finetune prepare --dataset mg --contrast solo-coordination
python -m finetune check
```

If you already have a complete classification cache from the earlier Braindecode project, point `CACHE_DIR` at it and start with `check`. The table should show ten folds with both classes represented. Inspect `files.csv` and `windows.csv` before training. Each new task needs its own cache directory. Use `--cache PATH` on any preparation or training command to override the active cache.

## 3. Smoke-test the pipeline

```bash
python -m finetune train --model labram --fold 0 --device cpu --num-workers 0 \
  --batch-size 2 --update-freq 2 --epochs 1 --warmup-epochs 0 --smoke-windows-per-class 2
```

With no checkpoint, substitute `--model eegnet`. The command prints a fresh directory under `RUN_ROOT` and saves the settings, validation-selected weights and predictions. Smoke runs cannot enter CV summaries.

## 4. Run the comparisons

These commands use the same active cache. Each trains ten folds sequentially. Start with the CPU baselines, then use the [GPU jobs](src/finetune/hpc/README.md) for the neural experiments or run the commands below locally. On a CUDA machine switch to `--device cuda`. Full CPU runs can be slow.

```bash
python -m finetune baseline --output runs/mg/power
python -m finetune baseline --feature-mode time-bandpower --output runs/mg/time-power
python -m finetune cv --model eegnet --device cpu --num-workers 0 --output runs/mg/eegnet
python -m finetune cv --model labram-probe --device cpu --num-workers 0 --output runs/mg/probe
python -m finetune cv --model labram --device cpu --num-workers 0 --output runs/mg/finetune
python -m finetune cv --model labram --initialization random --device cpu --num-workers 0 --output runs/mg/random
```

For parameter sweeps, omit `--output` to get a new timestamped directory per invocation under `RUN_ROOT/<cache-name>/`. Existing experiment directories are protected. Use `train --fold 0` for one neural fold or `baseline --fold 0` for one classical fold. Each model trains independently of the others.

## 5. Read and compare results

```bash
python -m finetune compare runs/mg/power runs/mg/time-power runs/mg/eegnet \
  runs/mg/probe runs/mg/finetune runs/mg/random --output runs/mg/comparison.csv
python -m finetune plot --output runs/mg/finetune
```

Pass any two or more completed experiments on the same cache. The comparison CSV includes resolved parameters, test means and sample standard deviations across folds. Each experiment has `experiment.json`, `selected.csv`, `fold_metrics.csv` and `summary.json`. Read `fold_0/config.json` for a specific fold's settings, including during training. Use validation balanced accuracy for selection. Test curves are diagnostics only.

## Checks

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Tests use synthetic recordings. Pretrained integration tests use the local checkpoint when present. The offline W&B test starts a local SDK service and needs socket access. In a restricted sandbox run `python -m pytest -q -k 'not real_offline_sdk'` and run the offline test separately on a machine that permits local sockets.

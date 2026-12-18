# REVE-Base for grouped EEG classification

[Main workflow](../../README.md) · [DTU jobs](hpc/README.md) · [Data and splits](README.md)

Use the existing classification cache for both `reve-probe` and `reve`. Compare each against the corresponding 25-epoch LaBraM run. Each profile starts independently from the official REVE-Base weights. The finetuning run does not depend on a probe checkpoint.

## 1. Stage the files

**Keep any checkout used by running CV jobs unchanged.** Each fold hashes the source files. A pull during training can give successive folds different hashes and prevent summarization. Wait for running jobs to finish before updating that checkout, or unpack the separate REVE bundle into a fresh directory. In a separate directory, create a private `.env` from the cluster settings and keep `CACHE_DIR`, `RUN_ROOT` and W&B settings consistent. Use absolute cluster paths. Never copy a Mac dataset path to the cluster.

On DTU, activate your existing Python 3.11 venv, then run from the new root. These commands also work in your local Conda environment. Set `PYTHONPATH` so staged code takes precedence over any older editable install.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install safetensors==0.6.2
python -m pip check
mkdir -p logs
python -m finetune.reve_assets
python -m finetune.reve_assets --check
```

The first asset command requires a connected host only when files are absent. It downloads the pinned [official REVE-Base checkpoint](https://huggingface.co/brain-bzh/reve-base) and [electrode bank](https://huggingface.co/brain-bzh/reve-positions), checks both SHA-256 digests and keeps existing files. The second runs offline. No remote model code is executed. Review the [model license](https://huggingface.co/brain-bzh/reve-base/blob/main/LICENSE) before redistributing weights.

Alternatively, copy the two verified local files to the cluster together and run only the offline check. The defaults are `models/reve-base/model.safetensors` and `models/reve-base/reve_positions.json`. To store them elsewhere, set `REVE_CHECKPOINT` to the full path of the safetensors file in the cluster `.env`. Keep the JSON in that same directory. Training checks the hashes again and sets Braindecode's position cache before constructing the model. `LABRAM_CHECKPOINT` stays unchanged.

## 2. Run in sequence

Use the supplied private scripts or generate missing defaults with `python src/finetune/hpc/make_jobs.py`. Generated defaults use `.venv` unless you export `VENV` before submission. Each CV job runs all ten folds in one process. It requests one V100 on a XeonGold6126 node and groups W&B runs by task, model and LSF job ID. No job arrays or changes to the earlier LaBraM submissions are required.

1. Run `bsub < src/finetune/hpc/reve_smoke.lsf`. Check the V100 memory, both asset checks, finite losses and a completed fold 0. With 256 windows per class, two epochs and no warmup, expect four planned updates. Verify `completed_updates` in `result.json`. AMP can skip an update on overflow. A persistent gap deserves investigation. Ignore smoke scores.
2. Run `bsub < src/finetune/hpc/reve_probe_cv.lsf`. Expect 513 trainable parameters in `fold_0/config.json`. Encoding takes place before the first epoch. Confirm ten fold results, `selected.csv` and `summary.json`.
3. Run `bsub < src/finetune/hpc/reve_cv.lsf`. Expect 69,191,169 trainable parameters. Check the first fold runtime against the 16-hour job limit. Ten sequential folds need under 96 minutes each on average, including diagnostics and checkpoint writes. Allow about 2.6 GiB per ten-fold experiment for weights alone.
4. Save the paths printed after `Output` and use the [comparison command](../../README.md#5-read-and-compare-results) for both REVE runs, both LaBraM runs, EEGNet and the two spectral baselines. Only completed CV experiments from identical cache metadata are accepted. Use validation balanced accuracy for checkpoint selection and report test mean and sample SD.

On out-of-memory errors, try a 32 GB V100 node or use `--batch-size 8 --update-freq 32` consistently. If a timeout interrupts CV, keep completed folds. Move the partial directory aside, rerun missing folds with `train --fold K --output EXPERIMENT/fold_K` using the identical options, code and original W&B group, then run `python -m finetune summarize --output EXPERIMENT`. Set the original group explicitly with `--wandb-group` because a resubmitted LSF job gets a new ID.

For a local CPU check on a prepared cache, use either model name.

```bash
python -m finetune train --model reve --fold 0 --device cpu --num-workers 0 \
  --epochs 1 --warmup-epochs 0 --batch-size 1 --update-freq 2 \
  --smoke-windows-per-class 1 --wandb-mode disabled
```

## 3. What the comparison measures

| Setting | REVE probe | REVE full |
|---|---:|---:|
| Epochs | 25 | 25 |
| Batch × accumulation | 16 × 16 | 16 × 16 |
| Peak backbone LR | Frozen | 3e-5 |
| Peak readout LR | 1e-3 | 3e-4 |
| Warmup epochs | 0 | 5 |
| Weight decay | 0 | 0.05 |
| Trainable parameters | 513 | 69,191,169 |

The two profiles use AdamW, seed 0, the existing grouped partitions, BCE loss, validation-selected checkpoints and per-update cosine scheduling. The full readout receives 10 times the scheduled encoder LR, including the minimum. The LR values are starting choices for this study. They have not been tuned on these data. LaBraM's 12-block layer-decay mapping is disabled for REVE. The probe freezes the entire pretrained network including its attention query and the pooling normalization. It computes the fixed 512-dimensional features once per partition per fold in memory, then trains only a linear layer. The saved probe can still predict directly from scaled EEG windows.

With the same cache, 25 epochs and effective batch of 256, the planned updates per fold equal `25 * floor(n_train / 256)`. The supplied MirrorGame solo-coordination counts give 2,050 for folds 0, 5 and 6 and 2,025 for the rest. The total is 20,325 per CV run. This assumes the LaBraM jobs retained batch 128 and accumulation 2. Verify `steps_per_epoch` and `options.epochs` in the old configs. Compare `planned_updates` and `completed_updates` in new results. Matching optimizer budgets still allows differences in compute, parameter count and selected epoch.

### Model-specific decisions

- The [REVE paper](https://arxiv.org/html/2510.21585v1) describes spatiotemporal positional encoding and session-based standardization with clipping at 15 standard deviations. The cache supplies 64 ordered channels at 200 Hz. We use official coordinates for each channel and jointly standardize each window across channels and time, clipping to ±15. This preserves relative channel amplitudes and requires no session-wide statistics. The shared input divisor of 100 precedes this operation.
- [Braindecode REVE](https://braindecode.org/stable/generated/braindecode.models.REVE.html) exposes temporal patching and attention pooling. The installed 1.8.1 implementation uses complete patches. At 200 samples per patch with the original 20-sample overlap, 800 samples produce starts at 0, 180, 360 and 540, leaving 60 samples unused. We set overlap to zero to cover all four seconds without padding. Each example has 256 channel-time tokens. The pretrained attention query pools them into one vector.
- This is a direct full-encoder comparison with LaBraM. The original paper also studies a continuous probe-to-unfreeze strategy, LoRA, augmentation and alternative schedules. We evaluate a separate frozen probe and a separate end-to-end fit. A subsequent performance-tuned run should have its own group and validation-only selection rule. Avoid choosing a rate or stopping epoch from diagnostic test curves.

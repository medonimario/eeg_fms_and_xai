"""Reproducible fold execution, prediction exports, and cross-validation summaries."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from .data import WindowDataset, fold_datasets, sha256
from .monitoring import evaluate_partition
from .profiles import PROFILES, resolve_model_options
from .results import metrics, save_config, write_json
from .tracking import WandbProgress, log_result, tracked_run
from .training import make_classifier


def run_fold(cache: Path, output: Path, checkpoint: Path, fold: int, options: dict) -> dict:
    """Fit with diagnostic curves, then report the validation-selected model on test data.

    Args:
        cache: Complete prepared dataset cache.
        output: New directory for this fold; existing results are never overwritten.
        checkpoint: Original local LaBraM pretraining checkpoint; unused for EEGNet.
        fold: Held-out test fold in 0 through 9.
        options: Validated training options from the CLI.

    Returns:
        Test metrics and the selected epoch, also saved in result.json.
    """
    cache_config, datasets = fold_datasets(cache, fold)
    options = resolve_model_options(options, cache_config["dataset"])
    if options["smoke_windows_per_class"]:
        for role, dataset in datasets.items():
            rows = dataset.metadata.groupby("target", sort=True).head(options["smoke_windows_per_class"])
            datasets[role] = WindowDataset(cache, rows)
    steps = len(datasets["train"]) // (options["batch_size"] * options["update_freq"])
    if steps < 1:
        raise ValueError("Training partition is too small for one full batch-size × update-freq update.")
    if options["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; check the environment or use --device cpu.")
    random.seed(options["seed"])
    np.random.seed(options["seed"])
    torch.manual_seed(options["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(options["seed"])
    torch.backends.cudnn.benchmark = False
    model = PROFILES[options["model"]].build(checkpoint, options)
    output.mkdir(parents=True, exist_ok=False)
    config = dict(
        cache=cache_config,
        model=options["model"],
        initialization=options["initialization"],
        input_divisor=100,
        n_parameters=sum(parameter.numel() for parameter in model.parameters()),
        checkpoint_sha256=sha256(checkpoint) if options["initialization"] == "pretrained" else None,
        fold=fold,
        options=options,
        steps_per_epoch=steps,
        epoch_diagnostics_version=1,
        n_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        effective_batch_size=options["batch_size"] * options["update_freq"],
        amp_enabled=options["amp"] and options["device"] == "cuda",
        optimizer=dict(name="AdamW", betas=[0.9, 0.999], eps=1e-8, schedule="linear warmup then cosine"),
        loss="BCEWithLogitsLoss",
        threshold=0.5,
        selection="max valid_balanced_accuracy, first on ties",
    )
    save_config(output, config)
    for role, dataset in datasets.items():
        dataset.metadata.to_csv(output / f"{role}_windows.csv", index=False)
        print(
            f"{role}: {len(dataset)} windows, {dataset.metadata.group.nunique()} groups; "
            f"class counts {dataset.metadata.target.value_counts().to_dict()}",
            flush=True,
        )
    with tracked_run(config, output) as run:
        net = make_classifier(model, datasets["valid"], output, options, test=datasets["test"])
        if run is not None:
            net.set_params(
                callbacks=net.callbacks + [("wandb", WandbProgress(run, options.get("wandb_log_every", 20)))]
            )
        net.fit(datasets["train"], y=None)
        if len(net.history) != options["epochs"] or "valid_balanced_accuracy" not in net.history[-1]:
            raise RuntimeError("Training interrupted before all epochs completed.")
        best = max(net.history, key=lambda row: row["valid_balanced_accuracy"])
        result = dict(fold=fold, best_epoch=best["epoch"], smoke=bool(options["smoke_windows_per_class"]))
        for role in ("valid", "test"):
            probability = net.predict_proba(datasets[role])[:, 1]
            rows = datasets[role].metadata.copy()
            result[role] = metrics(rows.target.to_numpy(), probability)
            result[role]["loss"] = evaluate_partition(net, datasets[role])["loss"]
            rows["probability_class_1"] = probability
            rows["prediction"] = (probability > 0.5).astype(int)
            rows.to_csv(output / f"{role}_predictions.csv", index=False)
        log_result(run, result)
    result["config_sha256"] = sha256(output / "config.json")
    write_json(output / "result.json", result)
    print(f"Completed fold {fold}: {result['test']}", flush=True)
    return result

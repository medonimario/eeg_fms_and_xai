"""Shared metrics, experiment provenance and grouped CV reporting."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

from .data import ROOT, sha256


def save_config(output: Path, config: dict) -> None:
    """Separate fold-specific execution metadata from comparable experiment settings."""
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.relative_to(Path(__file__).parent).as_posix().encode())
        source.update(path.read_bytes())
    config["source_sha256"] = source.hexdigest()
    config["versions"] = {
        name: version(name)
        for name in (
            "numpy",
            "scipy",
            "scikit-learn",
            "pandas",
            "joblib",
            "mne",
            "torch",
            "torchaudio",
            "braindecode",
            "skorch",
            "wandb",
            "matplotlib",
            "threadpoolctl",
            "python-dotenv",
        )
    }
    config["versions"]["python"] = platform.python_version()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    write_json(
        output / "execution.json",
        dict(
            started_utc=datetime.now(timezone.utc).isoformat(),
            git_commit=commit,
            lsf_job_id=os.getenv("LSB_JOBID"),
            platform=platform.system(),
            machine=platform.machine(),
        ),
    )
    write_json(output / "config.json", config)


def write_json(path: Path, value: dict) -> None:
    """Write readable JSON, refusing non-finite metrics."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def metrics(target: np.ndarray, probability: np.ndarray) -> dict:
    """Compute window-level metrics with a fixed 0.5 decision threshold."""
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Invalid prediction probabilities.")
    predicted = (probability > 0.5).astype(int)
    precision, recall, _ = precision_recall_curve(target, probability)
    return dict(
        accuracy=float(accuracy_score(target, predicted)),
        balanced_accuracy=float(balanced_accuracy_score(target, predicted)),
        roc_auc=float(roc_auc_score(target, probability)),
        pr_auc=float(auc(recall, precision)),
        average_precision=float(average_precision_score(target, probability)),
        f1=float(f1_score(target, predicted, zero_division=0)),
        confusion_matrix=confusion_matrix(target, predicted, labels=[0, 1]).tolist(),
    )


def summarize(directory: Path) -> dict:
    """Require ten comparable completed folds and report mean/sample SD of test metrics."""
    results, signatures = [], []
    for fold in range(10):
        folder = directory / f"fold_{fold}"
        result = json.loads((folder / "result.json").read_text())
        config = json.loads((folder / "config.json").read_text())
        if result["fold"] != fold or config["fold"] != fold or result["smoke"]:
            raise ValueError("Summary requires all ten distinct, full-data folds.")
        if sha256(folder / "config.json") != result["config_sha256"]:
            raise ValueError("Run configuration changed after completion.")
        signatures.append({key: value for key, value in config.items() if key not in {"fold", "steps_per_epoch"}})
        results.append(result)
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError("Fold configurations differ; do not combine these runs.")
    write_json(directory / "experiment.json", signatures[0])
    selections = [
        {
            key: result[key]
            for key in ("fold", "best_epoch", "best_C", "planned_updates", "completed_updates")
            if key in result
        }
        for result in results
    ]
    pd.DataFrame(selections).to_csv(directory / "selected.csv", index=False)
    scores = pd.DataFrame(
        [{key: value for key, value in row["test"].items() if key != "confusion_matrix"} for row in results]
    )
    scores.index.name = "fold"
    scores.to_csv(directory / "fold_metrics.csv")
    summary = {key: dict(mean=float(scores[key].mean()), sample_std=float(scores[key].std(ddof=1))) for key in scores}
    write_json(directory / "summary.json", summary)
    return summary


def compare(directories: list[Path], destination: Path) -> pd.DataFrame:
    """Compare complete CV runs only when their input task and window manifests match."""
    rows = []
    reference = None
    if len(directories) < 2 or len(set(path.resolve() for path in directories)) != len(directories):
        raise ValueError("Provide at least two distinct CV directories.")
    for directory in directories:
        summary = summarize(directory)
        config = json.loads((directory / "experiment.json").read_text())
        cache = config["cache"]
        if reference is not None and cache != reference:
            raise ValueError("Cannot compare different tasks, splits or cache metadata.")
        reference = cache
        row = dict(run=directory.name, dataset=cache["dataset"], contrast=cache["contrast"], model=config["model"])
        row.update({key: value for key, value in config["options"].items() if not key.startswith("wandb_")})
        row.update({f"{metric}_{stat}": value for metric, stats in summary.items() for stat, value in stats.items()})
        rows.append(row)
    table = pd.DataFrame(rows)
    destination.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(destination, index=False, mode="x")
    return table

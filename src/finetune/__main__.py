"""Prepare, check, train and compare grouped hyperscanning EEG classifiers."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .data import CONTRASTS, ENVIRONMENTS, ROOT, prepare_cache, source_directory
from .profiles import PROFILES, resolve_model_options


def env_path(name: str, fallback: Path | None = None) -> Path | None:
    """Resolve paths without interpreting an empty setting as the current directory."""
    value = os.getenv(name)
    return Path(value).expanduser() if value else fallback


def model_checkpoint(args: argparse.Namespace) -> Path:
    """Dispatch explicit paths first, then the correct model family's default."""
    if args.checkpoint is not None:
        return args.checkpoint.expanduser()
    if args.model in {"reve", "reve-probe"}:
        from .reve_assets import checkpoint_path

        return checkpoint_path()
    return env_path("LABRAM_CHECKPOINT") or ROOT / "models" / "labram-base.pth"


def add_cache(command: argparse.ArgumentParser) -> None:
    """Allow an explicit cache directory to override the active cache in .env."""
    default = env_path("CACHE_DIR")
    command.add_argument("--cache", type=Path, default=default, required=default is None, help="Defaults to CACHE_DIR")


def add_run_options(command: argparse.ArgumentParser) -> None:
    """Share local paths and tracking controls across all experiment types."""
    add_cache(command)
    command.add_argument("--output", type=Path, help="New directory. Default: RUN_ROOT/cache/profile-UTC")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument(
        "--wandb-mode", choices=["online", "offline", "disabled"], default=os.getenv("WANDB_MODE") or "disabled"
    )
    command.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT") or "eeg-fms-and-xai")
    command.add_argument("--wandb-entity", default=os.getenv("WANDB_ENTITY") or None)
    command.add_argument("--wandb-group", default=os.getenv("WANDB_RUN_GROUP") or None)


def run_directory(args: argparse.Namespace) -> Path:
    """Generate an independent experiment name for repeated invocations."""
    if args.output:
        return args.output
    if args.command == "baseline":
        name = args.feature_mode
    else:
        name = args.model + ("-random" if args.model == "labram" and args.initialization == "random" else "")
        if args.smoke_windows_per_class:
            name += "-smoke"
    if getattr(args, "fold", None) is not None:
        name += f"-fold{args.fold}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return env_path("RUN_ROOT", Path("runs")) / args.cache.resolve().name / f"{name}-{stamp}"


def parser() -> argparse.ArgumentParser:
    """Define explicit dataset preparation and fine-tuning commands."""
    load_dotenv(ROOT / ".env", override=False)
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Preprocess MNE files once into a reusable array cache")
    prepare.add_argument("--dataset", choices=ENVIRONMENTS, required=True)
    prepare.add_argument("--data-dir", type=Path)
    add_cache(prepare)
    prepare.add_argument("--contrast", choices=CONTRASTS, default="solo-coordination")
    prepare.add_argument("--bad-segments", type=Path, help="Trusted local Circling exclusion pickle")
    prepare.add_argument("--fg-endpoint", choices=["strict", "trim"], default="strict")
    prepare.add_argument(
        "--fg-task",
        choices=["feedback", "interaction"],
        default="feedback",
        help="FG target: feedback suffix (default), or solo T1P* vs interactive trio T3P*",
    )
    for command in ("train", "cv"):
        run = commands.add_parser(command, help="Train one fold" if command == "train" else "Run all ten folds")
        add_run_options(run)
        run.add_argument("--model", choices=PROFILES, default="labram")
        run.add_argument(
            "--initialization",
            choices=["pretrained", "random"],
            help="Default: LaBraM pretrained; EEGNet random. Scratch LaBraM: 100 epochs, LR 1e-4, layer decay 1.",
        )
        run.add_argument(
            "--checkpoint", type=Path, help="Overrides the model-specific REVE_CHECKPOINT or LABRAM_CHECKPOINT"
        )
        if command == "train":
            run.add_argument("--fold", type=int, choices=range(10), required=True)
        run.add_argument("--epochs", type=int, help="Default: pretrained LaBraM 10; random LaBraM/EEGNet 100, REVE 25")
        run.add_argument("--warmup-epochs", type=int, help="Default: full LaBraM/REVE 5, probe/EEGNet 0")
        run.add_argument("--batch-size", type=int, help="Default: LaBraM 128, EEGNet 64, REVE 16")
        run.add_argument("--update-freq", type=int, help="Default: LaBraM 2, EEGNet 1, REVE 16")
        run.add_argument(
            "--lr",
            type=float,
            help="Default: pretrained LaBraM MG 1e-4, FG/Circling 5e-4; random 1e-4, probe/EEGNet 1e-3, REVE 3e-5",
        )
        run.add_argument("--min-lr", type=float, default=1e-6)
        run.add_argument("--layer-decay", type=float, help="Default: full pretrained LaBraM 0.65, others 1")
        run.add_argument("--weight-decay", type=float, help="Default: full LaBraM/REVE 0.05, probe/EEGNet 0")
        run.add_argument("--drop-path", type=float, help="Default: LaBraM full 0.2, probe/EEGNet/REVE 0 (required)")
        run.add_argument("--eegnet-dropout", type=float, default=0.5)
        run.add_argument("--num-workers", type=int, default=4)
        run.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
        run.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
        run.add_argument(
            "--wandb-log-every",
            type=int,
            default=20,
            help="Log training progress every N optimizer updates, plus the last update of each epoch",
        )
        run.add_argument(
            "--smoke-windows-per-class",
            type=int,
            default=0,
            help="Diagnostic subset per partition; results excluded from CV summaries",
        )
    summary = commands.add_parser("summarize", help="Summarize ten completed full-data folds")
    summary.add_argument("--output", type=Path, required=True)
    plot = commands.add_parser("plot", help="Plot ten-fold train/validation/test mean ± SD curves")
    plot.add_argument("--output", type=Path, required=True, help="Completed CV experiment directory")
    plot.add_argument("--figures-dir", type=Path, help="Default: OUTPUT/figures")
    baseline = commands.add_parser("baseline", help="Fit log-band-power logistic regression on grouped folds")
    add_run_options(baseline)
    baseline.add_argument("--fold", type=int, choices=range(10), help="Omit to run all ten folds")
    baseline.add_argument("--feature-mode", choices=["bandpower", "time-bandpower"], default="bandpower")
    baseline.add_argument("--c-values", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    baseline.add_argument("--max-iter", type=int, default=2000)
    baseline.add_argument("--num-threads", type=int, default=4)
    baseline.add_argument("--feature-batch-size", type=int, default=64)
    check = commands.add_parser("check", help="Validate cache and report grouped fold counts")
    add_cache(check)
    comparison = commands.add_parser("compare", help="Compare completed CV runs on the same cache")
    comparison.add_argument("runs", type=Path, nargs="+")
    comparison.add_argument("--output", type=Path, required=True, help="New comparison CSV file")
    return root


def main() -> None:
    """Validate arguments and dispatch with optional experiment tracking."""
    cli = parser()
    args = cli.parse_args()
    if args.command == "prepare":
        if args.dataset != "fg" and (args.fg_task != "feedback" or args.fg_endpoint != "strict"):
            cli.error("--fg-task and --fg-endpoint require --dataset fg.")
        if args.dataset != "circling" and args.bad_segments:
            cli.error("--bad-segments requires --dataset circling.")
        if args.dataset != "mg" and args.contrast != "solo-coordination":
            cli.error("--contrast requires --dataset mg.")
        prepare_cache(
            source_directory(args.dataset, args.data_dir),
            args.cache,
            args.dataset,
            args.contrast,
            args.bad_segments or (env_path("CIRCLING_BAD_SEGMENTS") if args.dataset == "circling" else None),
            args.fg_endpoint,
            args.fg_task,
        )
        return
    if args.command == "check":
        from .data import check_cache

        print(check_cache(args.cache).to_string(index=False))
        return
    if args.command == "compare":
        from .results import compare

        print(compare(args.runs, args.output).to_string(index=False))
        return
    if args.command in {"train", "cv", "baseline"}:
        if args.wandb_mode not in {"online", "offline", "disabled"}:
            cli.error("WANDB_MODE must be disabled, offline or online.")
        args.output = run_directory(args)
        if args.output.exists():
            cli.error("Output already exists. Choose a new directory.")
        if not (args.cache / "cache.json").is_file():
            cli.error("Missing cache.json. Check CACHE_DIR or --cache and run prepare before training.")
        print(f"Output: {args.output}", flush=True)
        if not args.wandb_group:
            args.wandb_group = args.output.name
            if args.command == "train" and args.output.name == f"fold_{args.fold}":
                args.wandb_group = args.output.parent.name
    if args.command == "baseline":
        from .baseline import run_baseline

        options = {key: value for key, value in vars(args).items() if key not in {"command", "cache", "output", "fold"}}
        options["smoke_windows_per_class"] = 0
        run_baseline(args.cache, args.output, options, args.fold)
        return
    if args.command == "plot":
        from .plotting import plot_curves

        print(f"Saved figures and tables: {plot_curves(args.output, args.figures_dir)}")
        return
    from .results import summarize

    if args.command == "summarize":
        print(json.dumps(summarize(args.output), indent=2))
        return
    args.checkpoint = model_checkpoint(args)
    from .runner import run_fold

    try:
        args = argparse.Namespace(**resolve_model_options(vars(args)))
    except ValueError as error:
        cli.error(str(error))

    options = {
        key: value
        for key, value in vars(args).items()
        if key not in {"command", "cache", "output", "checkpoint", "fold"}
    }
    if (
        min(args.batch_size, args.update_freq, args.epochs) < 1
        or not 0 <= args.warmup_epochs < args.epochs
        or args.wandb_log_every < 1
        or args.num_workers < 0
        or args.smoke_windows_per_class < 0
        or not 0 < args.layer_decay <= 1
        or not 0 <= args.drop_path < 1
        or not 0 <= args.eegnet_dropout < 1
        or args.weight_decay < 0
        or args.min_lr < 0
        or (args.lr is not None and args.lr <= 0)
        or any(isinstance(value, float) and not math.isfinite(value) for value in options.values())
    ):
        cli.error("Invalid training options: require positive sizes/LR, 0 <= warmup < epochs, and finite values.")
    if args.command == "train":
        run_fold(args.cache, args.output, args.checkpoint, args.fold, options)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for fold in range(10):
            run_fold(args.cache, args.output / f"fold_{fold}", args.checkpoint, fold, options)
        if not args.smoke_windows_per_class:
            print(json.dumps(summarize(args.output), indent=2))


if __name__ == "__main__":
    main()

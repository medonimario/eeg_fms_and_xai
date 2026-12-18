"""Check the workflow shared across models, private settings and saved reports."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from finetune import __main__ as cli
from finetune.data import check_cache, fold_datasets, sha256
from finetune.hpc.make_jobs import JOBS, render
from finetune.model import DEFAULT_CHECKPOINT, BinaryLabram
from finetune.profiles import PROFILES, resolve_model_options
from finetune.results import compare, summarize
from finetune.training import parameter_groups

from .test_eegnet import make_cache
from .test_monitoring import make_experiment


def test_private_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Load .env before dispatch, respecting shell and explicit CLI overrides."""
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    for key in ("WANDB_MODE", "WANDB_PROJECT", "LABRAM_CHECKPOINT", "CACHE_DIR", "RUN_ROOT", "WANDB_API_KEY"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    (tmp_path / ".env").write_text(
        "WANDB_MODE=offline\nWANDB_PROJECT=example\nWANDB_API_KEY=fake-test-value\n"
        "LABRAM_CHECKPOINT=private.pth\nCACHE_DIR=cache/task\nRUN_ROOT=local-runs\n"
    )
    monkeypatch.setenv("WANDB_PROJECT", "shell")
    parser = cli.parser()
    args = parser.parse_args(["cv", "--model", "labram-probe"])
    assert (args.wandb_mode, args.wandb_project, cli.model_checkpoint(args)) == (
        "offline",
        "shell",
        Path("private.pth"),
    )
    assert "fake-test-value" not in repr(args)
    assert cli.run_directory(args).parent == Path("local-runs/task")
    args = parser.parse_args(["cv", "--cache", "explicit", "--wandb-mode", "disabled", "--checkpoint", "c.pth"])
    assert (args.cache, args.wandb_mode, args.checkpoint) == (Path("explicit"), "disabled", Path("c.pth"))


def test_cache_inspection_and_duplicates(tmp_path: Path) -> None:
    """Detect duplicated signal references even when metadata hashes have been regenerated."""
    cache = tmp_path / "cache"
    make_cache(cache)
    report = check_cache(cache)
    assert len(report) == 10 and (report[["class_0", "class_1"]] == 1).all().all()
    windows = pd.read_csv(cache / "windows.csv")
    windows.loc[2, "array_index"] = windows.loc[0, "array_index"]
    windows.to_csv(cache / "windows.csv", index=False)
    with pytest.raises(ValueError, match="metadata changed"):
        check_cache(cache)
    config = json.loads((cache / "cache.json").read_text())
    config["metadata_sha256"] = sha256(cache / "windows.csv")
    (cache / "cache.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Duplicate"):
        fold_datasets(cache, 0)


def test_profile_defaults_and_guards() -> None:
    """Keep dataset-specific peak rates and the pretrained-only probe explicit."""
    assert resolve_model_options({}, "mg")["lr"] == 1e-4
    assert resolve_model_options({}, "fg")["lr"] == 5e-4
    assert resolve_model_options({"lr": 0.002}, "circling")["lr"] == 0.002
    with pytest.raises(ValueError, match="pretrained"):
        resolve_model_options(dict(model="labram-probe", initialization="random"))


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(), reason="Local LaBraM weights unavailable")
def test_probe_updates_only_readout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify deterministic frozen features and train a real probe through the CLI."""
    torch.set_num_threads(2)
    options = resolve_model_options(dict(model="labram-probe"))
    model = PROFILES["labram-probe"].build(DEFAULT_CHECKPOINT, options)
    assert isinstance(model, BinaryLabram)
    model.eval().train()
    assert model.backbone.final_layer.training and not model.backbone.blocks.training
    params = [p for group in parameter_groups(model, 1e-3, 1, 0) for p in group["params"]]
    assert set(params) == set(model.backbone.final_layer.parameters())
    initial = model.backbone.blocks[0].attn.qkv.weight.detach().clone()
    cache = tmp_path / "cache"
    make_cache(cache)
    monkeypatch.setenv("RUN_ROOT", str(tmp_path / "results"))
    monkeypatch.setenv("WANDB_API_KEY", "dummy-credential")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finetune",
            "train",
            "--model",
            "labram-probe",
            "--checkpoint",
            str(DEFAULT_CHECKPOINT),
            "--cache",
            str(cache),
            "--fold",
            "0",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--smoke-windows-per-class",
            "2",
            "--wandb-mode",
            "disabled",
            "--lr",
            "0.003",
        ],
    )
    cli.main()
    (output,) = (tmp_path / "results" / "cache").glob("labram-probe-smoke-fold0-*")
    saved = torch.load(output / "best_model.pt", map_location="cpu", weights_only=True)
    assert torch.equal(initial, saved["backbone.blocks.0.attn.qkv.weight"])
    assert saved["backbone.final_layer.weight"].abs().max() > 0.001
    text = (output / "config.json").read_text()
    assert "dummy-credential" not in text and str(tmp_path) not in text
    config = json.loads(text)
    assert config["options"]["lr"] == 0.003 and config["effective_batch_size"] == 4
    assert config["n_trainable"] == 201 and not config["amp_enabled"]
    assert config["checkpoint_sha256"] == sha256(DEFAULT_CHECKPOINT)
    assert config["source_sha256"] and config["versions"]["python"]
    assert (output / "execution.json").exists()


def test_comparison_and_summary_guards(tmp_path: Path) -> None:
    """Require ten matching, full-data folds before comparing distinct experiments."""
    paths = [tmp_path / name for name in ("eegnet", "labram", "different")]
    for directory in paths:
        make_experiment(directory)
        for folder in directory.glob("fold_*"):
            config = json.loads((folder / "config.json").read_text())
            config.update(
                model=directory.name,
                cache=dict(dataset="fg", contrast="feedback", metadata_sha256="b" if directory == paths[-1] else "a"),
            )
            (folder / "config.json").write_text(json.dumps(config))
            result = json.loads((folder / "result.json").read_text())
            result.update(best_epoch=1, config_sha256=sha256(folder / "config.json"))
            (folder / "result.json").write_text(json.dumps(result))
    table = compare(paths[:2], tmp_path / "comparison.csv")
    assert table.model.tolist() == ["eegnet", "labram"]
    assert table.accuracy_mean.tolist() == [0.5, 0.5]
    assert len(pd.read_csv(paths[0] / "selected.csv")) == 10
    with pytest.raises(ValueError, match="different tasks"):
        compare(paths, tmp_path / "other.csv")
    result_path = paths[0] / "fold_3/result.json"
    result_path.write_text(json.dumps(json.loads(result_path.read_text()) | {"smoke": True}))
    with pytest.raises(ValueError, match="full-data"):
        summarize(paths[0])


def test_lsf_templates() -> None:
    """Check that the generated jobs parse in Bash and invoke valid CLI commands."""
    for name, arguments in JOBS.items():
        script = render(name, arguments)
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        assert 'source "$VENV/bin/activate"' in script
        assert ("#BSUB -gpu" in script) == ("--device cuda" in arguments)
        if "--device cuda" in arguments:
            assert '#BSUB -q gpuv100\n#BSUB -R "select[model==XeonGold6126]"' in script
            assert '#BSUB -gpu "num=1:mode=exclusive_process"' in script
            assert "#BSUB -W 16:00" in script
            assert "LSB_JOBINDEX" not in script
        else:
            assert '#BSUB -R "select[model==XeonGold6226R]"' in script
        cli.parser().parse_args([*arguments.split(), "--cache", "cache"])

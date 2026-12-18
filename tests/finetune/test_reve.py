"""REVE-Base offline contracts and integration tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from finetune.__main__ import model_checkpoint, parser
from finetune.data import CHANNELS, ROOT, fold_datasets
from finetune.model import BinaryREVE, standardize_reve
from finetune.profiles import resolve_model_options
from finetune.reve_assets import POSITIONS, WEIGHTS
from finetune.runner import run_fold
from finetune.training import parameter_groups

from .test_eegnet import make_cache

CHECKPOINT = ROOT / "models" / "reve-base" / WEIGHTS


def test_reve_paths_and_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same fold and seed yield the same scheduled update budget as 25-epoch LaBraM."""
    monkeypatch.setenv("LABRAM_CHECKPOINT", "labram.pth")
    monkeypatch.setenv("REVE_CHECKPOINT", "reve/model.safetensors")
    cli = parser()
    for model in ("reve", "reve-probe"):
        args = cli.parse_args(["cv", "--cache", "data", "--model", model])
        assert model_checkpoint(args) == Path("reve/model.safetensors")
        args.checkpoint = Path("override")
        assert model_checkpoint(args) == Path("override")
        opts = resolve_model_options(vars(args), "mg")
        assert opts["epochs"] == 25
        assert opts["batch_size"] * opts["update_freq"] == 256
        assert (21004 // 256) * opts["epochs"] == 2050
        assert opts["initialization"] == "pretrained"
        with pytest.raises(ValueError):
            resolve_model_options(dict(model=model, initialization="random"))
        with pytest.raises(ValueError):
            resolve_model_options(dict(model=model, layer_decay=0.65))


def test_reve_scaling() -> None:
    """Use only the current window's statistics and bound extreme values."""
    x = torch.randn(2, 64, 800)
    y = standardize_reve(x)
    torch.testing.assert_close(y[0], standardize_reve(3 * x[:1] + 2)[0])
    x[1].zero_()
    assert standardize_reve(x)[1].count_nonzero() == 0
    x[1, 0, -1] = 100
    assert standardize_reve(x)[1, 0, -1] == 15
    with pytest.raises(ValueError):
        standardize_reve(x[:, :, :-1])


def test_reve_rejects_bad_assets(tmp_path: Path) -> None:
    """Fail before any model download can be attempted."""
    path = tmp_path / WEIGHTS
    with pytest.raises(FileNotFoundError):
        BinaryREVE(path)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        BinaryREVE(path)


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="Run python -m finetune.reve_assets for integration tests")
@pytest.mark.parametrize("probe", [True, False])
def test_pretrained_reve_fit_and_restore(tmp_path: Path, probe: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real pooling token, update groups, training and restored raw-window predictions."""
    torch.set_num_threads(2)
    monkeypatch.setenv("REVE_POSITIONS_PATH", "previous")
    monkeypatch.setattr("pooch.retrieve", lambda *a, **kw: pytest.fail("unexpected network access"))
    cache = tmp_path / "cache"
    make_cache(cache)
    output = tmp_path / "fold_0"
    model_name = "reve-probe" if probe else "reve"
    opts = dict(
        model=model_name,
        device="cpu",
        num_workers=0,
        amp=False,
        seed=4,
        min_lr=1e-6,
        batch_size=1,
        update_freq=2,
        epochs=1,
        warmup_epochs=0,
        smoke_windows_per_class=1,
        wandb_mode="disabled",
    )
    result = run_fold(cache, output, CHECKPOINT, 0, opts)
    assert result["planned_updates"] == result["completed_updates"] == 1
    config = json.loads((output / "config.json").read_text())
    assert config["n_trainable"] == (513 if probe else config["n_parameters"])
    assert config["reve"]["cached_frozen_features"] == probe
    model = BinaryREVE(CHECKPOINT, probe=probe).train()
    assert model.backbone.training == (not probe)
    assert model.backbone.patch_overlap == 0
    bank = json.loads(CHECKPOINT.with_name(POSITIONS).read_text())
    torch.testing.assert_close(model.positions, torch.tensor([bank[name] for name in CHANNELS]))
    groups = parameter_groups(model, 3e-5, 1, 0.05)
    assert {g["lr_scale"] for g in groups} == ({1} if probe else {1, 10})
    original = model.backbone.transformer.layers[0][0].to_qkv.weight.detach().clone()
    model.load_state_dict(torch.load(output / "best_model.pt", map_location="cpu", weights_only=True))
    assert torch.equal(original, model.backbone.transformer.layers[0][0].to_qkv.weight) == probe
    _, splits = fold_datasets(cache, 0)
    x = torch.from_numpy(np.stack([splits["test"][i][0] for i in range(2)]))
    model.eval()
    with torch.no_grad():
        assert model(x[:1]).shape == (1,)
        actual = model(x).sigmoid().numpy()
    expected = pd.read_csv(output / "test_predictions.csv").probability_class_1.to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5)

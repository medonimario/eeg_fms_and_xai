"""Neural experiment profiles shared by the CLI and fold runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True)
class Profile:
    """Bind one training recipe to its model adapter and initialization policy."""

    build: Callable[[Path, dict], nn.Module]
    defaults: dict
    initializations: tuple[str, ...] = ("pretrained",)


def build_labram(checkpoint: Path, options: dict) -> nn.Module:
    """Load the selected encoder and optionally freeze everything except the readout."""
    from .model import load_model

    model = load_model(checkpoint, options["drop_path"], options["initialization"])
    if options["model"] == "labram-probe":
        model.freeze_encoder()
    return model


def build_eegnet(checkpoint: Path, options: dict) -> nn.Module:
    """Build EEGNet without accessing any checkpoint."""
    from .model import BinaryEEGNet

    return BinaryEEGNet(options["eegnet_dropout"])


def build_reve(checkpoint: Path, options: dict) -> nn.Module:
    """Load a frozen or end-to-end trainable REVE-Base."""
    from .model import BinaryREVE

    return BinaryREVE(checkpoint, probe=options["model"] == "reve-probe")


REVE_DEFAULTS = dict(
    epochs=25,
    warmup_epochs=5,
    batch_size=16,
    update_freq=16,
    lr=3e-5,
    layer_decay=1.0,
    weight_decay=0.05,
    drop_path=0.0,
)

LABRAM = dict(
    epochs=10,
    warmup_epochs=5,
    batch_size=128,
    update_freq=2,
    layer_decay=0.65,
    weight_decay=0.05,
    drop_path=0.2,
    lr=None,
)
PROFILES = {
    "reve": Profile(build_reve, REVE_DEFAULTS),
    "reve-probe": Profile(build_reve, dict(REVE_DEFAULTS, warmup_epochs=0, lr=1e-3, weight_decay=0.0)),
    "labram": Profile(build_labram, LABRAM, ("pretrained", "random")),
    "labram-probe": Profile(
        build_labram,
        dict(
            epochs=10,
            warmup_epochs=0,
            batch_size=128,
            update_freq=2,
            layer_decay=1.0,
            weight_decay=0.0,
            drop_path=0.0,
            lr=1e-3,
        ),
    ),
    "eegnet": Profile(
        build_eegnet,
        dict(
            epochs=100,
            warmup_epochs=0,
            batch_size=64,
            update_freq=1,
            layer_decay=1.0,
            weight_decay=0.0,
            drop_path=0.0,
            lr=1e-3,
        ),
        ("random",),
    ),
}


def resolve_model_options(options: dict, dataset: str | None = None) -> dict:
    """Apply profile and dataset defaults only to unspecified options."""
    result = dict(options)
    model = result.setdefault("model", "labram")
    if model not in PROFILES:
        raise ValueError(f"Unsupported model: {model}")
    profile = PROFILES[model]
    initialization = result.get("initialization") or profile.initializations[0]
    if initialization not in profile.initializations:
        label = "EEGNet" if model == "eegnet" else model
        raise ValueError(f"{label} supports only --initialization {' or '.join(profile.initializations)}.")
    result["initialization"] = initialization
    defaults = profile.defaults.copy()
    if model == "labram":
        if initialization == "random":
            defaults.update(epochs=100, layer_decay=1.0, lr=1e-4)
        elif dataset:
            defaults["lr"] = 1e-4 if dataset == "mg" else 5e-4
    for key, value in defaults.items():
        if result.get(key) is None:
            result[key] = value
    if model in {"eegnet", "labram-probe", "reve", "reve-probe"} and (
        result["layer_decay"] != 1 or result["drop_path"] != 0
    ):
        raise ValueError(f"{model} requires --layer-decay 1 and --drop-path 0.")
    result.setdefault("eegnet_dropout", 0.5)
    return result

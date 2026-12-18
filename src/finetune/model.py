"""Binary adapters for pretrained LaBraM and randomly initialized native EEGNet."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from braindecode.models import EEGNet, Labram
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from torch import nn

from .data import CHANNELS

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "labram-base.pth"


class BinaryEEGNet(nn.Module):
    """Adapt native EEGNet-8,2 to the shared single-logit classification interface."""

    def __init__(self, drop_prob: float = 0.5) -> None:
        """Initialize EEGNet from scratch for 64-channel, 200 Hz, four-second windows."""
        super().__init__()
        self.backbone = EEGNet(
            n_chans=len(CHANNELS),
            n_times=800,
            n_outputs=1,
            sfreq=200,
            F1=8,
            D=2,
            F2=16,
            kernel_length=64,
            depthwise_kernel_length=16,
            pool1_kernel_size=4,
            pool2_kernel_size=8,
            drop_prob=drop_prob,
            final_layer_with_constraint=True,
            conv_spatial_max_norm=1,
            norm_rate=0.25,
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """Return one raw logit per window, retaining the batch axis for batch size one."""
        if signal.ndim != 3 or signal.shape[1:] != (len(CHANNELS), 800):
            raise ValueError("Expected (batch, 64, 800) model input.")
        return self.backbone(signal).reshape(signal.shape[0])


class BinaryLabram(nn.Module):
    """Bind channel identities to native LaBraM and return one logit per window."""

    def __init__(self, backbone: Labram, ch_names: list[str]) -> None:
        """Validate the ordered input channels and register the pretrained backbone.

        Args:
            backbone: LaBraM with a single-output classification head.
            ch_names: Names in exactly the order of the input channel axis.

        Raises:
            ValueError: If channels are empty, duplicated, or unknown to LaBraM.
        """
        super().__init__()
        names = [name.upper() for name in ch_names]
        canonical = {name.upper() for name in LABRAM_CHANNEL_ORDER}
        if not names or len(names) != len(set(names)) or not set(names) <= canonical:
            raise ValueError("Channel names must be unique and belong to LaBraM's canonical channel list.")
        self.backbone = backbone
        self.ch_names = list(ch_names)
        self.probe = False

    def freeze_encoder(self) -> None:
        """Train a linear probe on fixed pooled features, including fixed fc_norm."""
        self.probe = True
        self.backbone.requires_grad_(False)
        self.backbone.final_layer.requires_grad_(True)
        self.train(self.training)

    def train(self, mode: bool = True) -> BinaryLabram:
        """Keep the frozen encoder deterministic across skorch's train/eval switches."""
        super().train(mode)
        if self.probe:
            self.backbone.eval()
            self.backbone.final_layer.train(mode)
        return self

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """Return raw logits with shape (batch,), suitable for BCEWithLogitsLoss.

        Args:
            signal: Already scaled float tensor shaped (batch, channels, 800).

        Returns:
            One unbounded classification score per window.

        Raises:
            ValueError: If the input shape does not match the four-second contract.
        """
        if signal.ndim != 3 or signal.shape[1:] != (len(self.ch_names), 800):
            raise ValueError("Expected (batch, configured channels, 800) model input.")
        return self.backbone(signal, ch_names=self.ch_names).squeeze(-1)


def read_student_weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    """Read the original student backbone without unrestricted pickle loading.

    Args:
        checkpoint: Original LaBraM pretraining checkpoint containing a model dictionary.

    Returns:
        Student parameter dictionary with the student prefix removed.

    Raises:
        ValueError: If the expected student backbone is absent.
    """
    allowed = [
        argparse.Namespace,
        np.dtype,
        type(np.dtype("float64")),
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    ]
    with torch.serialization.safe_globals(allowed):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    student = {
        name.removeprefix("student."): value for name, value in saved["model"].items() if name.startswith("student.")
    }
    if not student:
        raise ValueError("Expected student.* weights in checkpoint['model'].")
    return student


def convert_student_weights(student: dict[str, torch.Tensor], n_time_entries: int) -> dict[str, torch.Tensor]:
    """Translate original LaBraM parameter names to Braindecode names.

    Args:
        student: Original student backbone weights, without the student prefix.
        n_time_entries: Temporal-table length required by the target model.

    Returns:
        Headless mean-pooling backbone weights for strict loading.
    """
    converted = {}
    for name, value in student.items():
        if name in {"mask_token", "lm_head.weight", "lm_head.bias", "norm.weight", "norm.bias"}:
            continue
        if name == "pos_embed":
            name = "position_embedding"
        elif name == "time_embed":
            name = "temporal_embedding"
            value = value[:, :n_time_entries].clone()
        elif name.startswith("patch_embed."):
            name = name.replace("patch_embed.", "patch_embed.temporal_conv.", 1)
        name = name.replace(".mlp.fc1.", ".mlp.0.").replace(".mlp.fc2.", ".mlp.2.")
        converted[name] = value
    return converted


def load_model(
    checkpoint: Path = DEFAULT_CHECKPOINT, drop_path: float = 0.2, initialization: str = "pretrained"
) -> BinaryLabram:
    """Construct identical LaBraM architectures with pretrained or native random weights.

    Args:
        drop_path: Stochastic depth rate used during fine-tuning.
        checkpoint: Original local labram-base.pth file; no network access is used.
        initialization: pretrained loads the backbone; random never reads the checkpoint.

    Returns:
        Trainable binary model with mean pooling and the same fresh head initialization.
    """
    if initialization not in {"pretrained", "random"}:
        raise ValueError(f"Unknown LaBraM initialization: {initialization}")
    backbone = Labram(
        n_times=800,
        n_chans=128,
        n_outputs=0,
        sfreq=200,
        use_mean_pooling=True,
        drop_path_prob=drop_path,
        qkv_bias=False,
        use_abs_pos_emb=True,
    )
    if initialization == "pretrained":
        student = read_student_weights(checkpoint)
        state = convert_student_weights(student, backbone.temporal_embedding.shape[1])
        state.update({name: value for name, value in backbone.state_dict().items() if name.startswith("fc_norm.")})
        backbone.load_state_dict(state, strict=True)
    backbone.reset_head(1)
    nn.init.trunc_normal_(backbone.final_layer.weight, std=0.02)
    nn.init.zeros_(backbone.final_layer.bias)
    with torch.no_grad():
        backbone.final_layer.weight.mul_(0.001)
    return BinaryLabram(backbone, CHANNELS)


def standardize_reve(signal: torch.Tensor) -> torch.Tensor:
    """Standardize each window jointly over channels and time, preserving spatial ratios."""
    if signal.ndim != 3 or signal.shape[1:] != (len(CHANNELS), 800):
        raise ValueError("Expected (batch, 64, 800) REVE input.")
    std, mean = torch.std_mean(signal.float(), dim=(1, 2), correction=0, keepdim=True)
    return ((signal.float() - mean) / std.clamp_min(1e-6)).clamp(-15, 15)


class BinaryREVE(nn.Module):
    """Native REVE-Base with pretrained attention pooling and a binary readout."""

    def __init__(self, checkpoint: Path, probe: bool = False) -> None:
        """Load the official encoder and position bank without downloading executable code."""
        import os

        from braindecode.models import REVE
        from safetensors.torch import load_file

        from .reve_assets import POSITIONS, WEIGHTS, verify_asset

        super().__init__()
        verify_asset(checkpoint, WEIGHTS)
        verify_asset(checkpoint.with_name(POSITIONS), POSITIONS)
        previous = os.environ.get("REVE_POSITIONS_PATH")
        os.environ["REVE_POSITIONS_PATH"] = str(checkpoint.resolve().parent)
        try:
            self.backbone = REVE(
                n_chans=len(CHANNELS), n_times=800, sfreq=200, n_outputs=1, attention_pooling=True, patch_overlap=0
            )
        finally:
            if previous is None:
                os.environ.pop("REVE_POSITIONS_PATH")
            else:
                os.environ["REVE_POSITIONS_PATH"] = previous

        state = load_file(str(checkpoint), device="cpu")
        head = self.backbone.final_layer
        state.update({f"final_layer.{key}": value for key, value in head.state_dict().items()})
        self.backbone.load_state_dict(state, strict=True)
        positions = self.backbone.get_positions(CHANNELS)
        if positions.shape != (64, 3) or not positions.isfinite().all() or positions.unique(dim=0).size(0) != 64:
            raise ValueError("Expected 64 distinct finite REVE electrode positions.")
        self.register_buffer("positions", positions)
        self.probe = probe
        self.readout = head[-1]
        head[-1] = nn.Identity()
        self.head_lr_scale = 1.0 if probe else 10.0
        if probe:
            self.backbone.requires_grad_(False)
            self.train()

    def train(self, mode: bool = True) -> BinaryREVE:
        """Keep attention pooling and normalization fixed for the linear probe."""
        super().train(mode)
        if self.probe:
            self.backbone.eval()
        return self

    def features(self, signal: torch.Tensor) -> torch.Tensor:
        """Return one normalized pooled embedding per window using the pretrained query."""
        positions = self.positions.expand(signal.size(0), -1, -1)
        return self.backbone(standardize_reve(signal), pos=positions)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """Accept raw model inputs or precomputed frozen probe features."""
        if self.probe and signal.ndim == 2 and signal.shape[1] == self.backbone.embed_dim:
            features = signal
        else:
            features = self.features(signal)
        return self.readout(features).squeeze(-1)

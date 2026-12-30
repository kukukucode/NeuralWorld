"""Full training checkpoints: model + optimizer + RNG state.

``models.state_mlp.save_checkpoint`` stores only what inference needs
(model weights, codec, training config).  This module stores what a
*training run* needs to resume where it left off: the model weights, the
optimizer state, an epoch counter, caller-supplied extras, and the global
RNG states (PyTorch CPU, NumPy legacy global, and Python ``random``) that
the existing deterministic training setup relies on
(``train_model`` seeds all of them from ``TrainingConfig.seed``).

Checkpoint files are loaded with ``weights_only=False`` because they carry
optimizer and RNG state, so only load files you trust — the same rule as
for any ordinary PyTorch training checkpoint.
"""

from __future__ import annotations

import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
from torch import nn

FORMAT_VERSION = 1


def capture_rng_state() -> dict[str, Any]:
    """Snapshot the global RNG states used by the deterministic setup."""

    numpy_state = np.random.get_state()
    python_state = random.getstate()
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        # NumPy's legacy state is (algorithm, 624 uint32 keys, pos,
        # has_gauss, cached_gaussian); keys are stored as plain ints.
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "pos": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        # Python's state is (version, 625-int tuple, gauss); nested tuples
        # are stored as lists and rebuilt on restore.
        "python": {
            "version": int(python_state[0]),
            "internal": list(python_state[1]),
            "gauss": python_state[2],
        },
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore a snapshot taken by :func:`capture_rng_state`."""

    if "torch" in state:
        # torch.load(map_location=...) also moves saved RNG tensors; RNG
        # setters require CPU ByteTensors even when the model is on CUDA.
        torch.set_rng_state(state["torch"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    if "numpy" in state:
        numpy_state = state["numpy"]
        np.random.set_state(
            (
                numpy_state["algorithm"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(numpy_state["pos"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        )
    if "python" in state:
        python_state = state["python"]
        random.setstate(
            (
                int(python_state["version"]),
                tuple(int(value) for value in python_state["internal"]),
                python_state["gauss"],
            )
        )


def save_training_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    extra: dict[str, Any] | None = None,
    include_rng: bool = True,
) -> Path:
    """Save model, optimizer, epoch, extras, and (by default) RNG state.

    The payload is written to a temporary file next to ``path`` and then
    atomically replaced, so an interrupted or failed save leaves any
    previously valid checkpoint intact.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "extra": dict(extra or {}),
        "rng_state": capture_rng_state() if include_rng else None,
    }
    # Each save owns its temporary file, even when two runs share a directory.
    temporary = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            torch.save(payload, temporary)
        # Windows requires the file to be closed before replacement.
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def load_training_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore a checkpoint saved by :func:`save_training_checkpoint`.

    The model weights are always restored.  The optimizer state is restored
    when both the checkpoint and the caller provide an optimizer, and the
    RNG state is restored unless ``restore_rng`` is false.  Returns a dict
    with ``epoch``, ``extra``, and booleans saying what was restored.
    Only load checkpoint files you trust (see the module docstring).
    """

    # weights_only=False is deliberate and required: checkpoints carry
    # optimizer state, RNG state, and caller extras (e.g. best weights and
    # the DataLoader generator state saved by train_model), which the
    # weights-only unpickler rejects.  Only load files you trust.
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"unsupported training checkpoint format: {checkpoint.get('format_version')!r}"
        )
    model.load_state_dict(checkpoint["model_state"])
    optimizer_restored = False
    if optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        optimizer_restored = True
    rng_restored = False
    if restore_rng and checkpoint.get("rng_state") is not None:
        restore_rng_state(checkpoint["rng_state"])
        rng_restored = True
    return {
        "epoch": checkpoint.get("epoch"),
        "extra": checkpoint.get("extra") or {},
        "optimizer_restored": optimizer_restored,
        "rng_restored": rng_restored,
    }

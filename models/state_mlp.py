"""MLP baseline for one-step ground-truth state prediction."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from data.dataset import StateCodec, TransitionDataset
from models.checkpoint import load_training_checkpoint, save_training_checkpoint


class StateMLP(nn.Module):
    """Predict normalized next Agent/Box coordinates from state and action."""

    def __init__(
        self,
        state_size: int,
        *,
        action_count: int = 5,
        target_size: int = 4,
        hidden_sizes: tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        if not hidden_sizes or any(size < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive layer sizes")
        self.state_size = state_size
        self.action_count = action_count
        self.target_size = target_size
        self.hidden_sizes = hidden_sizes

        sizes = (state_size + action_count, *hidden_sizes, target_size)
        layers: list[nn.Module] = []
        for layer_index, (input_size, output_size) in enumerate(
            zip(sizes, sizes[1:])
        ):
            layers.append(nn.Linear(input_size, output_size))
            if layer_index < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.network = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        one_hot_actions = functional.one_hot(
            actions.long(), num_classes=self.action_count
        ).to(dtype=states.dtype)
        return self.network(torch.cat((states, one_hot_actions), dim=-1))


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 42

    def validate(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")


@dataclass(frozen=True, slots=True)
class TrainingResult:
    train_loss: tuple[float, ...]
    validation_loss: tuple[float, ...]
    best_epoch: int


def _mean_loss(
    model: StateMLP,
    dataset: TransitionDataset,
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_examples = 0
    model.eval()
    with torch.no_grad():
        for states, actions, targets in loader:
            states, actions, targets = (
                states.to(device),
                actions.to(device),
                targets.to(device),
            )
            predictions = model(states, actions)
            total_loss += functional.mse_loss(
                predictions, targets, reduction="sum"
            ).item()
            total_examples += targets.numel()
    return total_loss / total_examples


def _validate_resume_training_config(
    saved_config: Any, config: TrainingConfig
) -> None:
    """Reject resume runs whose training settings differ from the checkpoint."""

    if not isinstance(saved_config, dict):
        raise ValueError(
            "training checkpoint is missing training_config; "
            "cannot verify resume compatibility"
        )
    current = asdict(config)
    mismatches = []
    for field_info in fields(TrainingConfig):
        name = field_info.name
        if name == "epochs":
            continue
        saved_value = saved_config.get(name, "<missing>")
        if saved_value != current[name]:
            mismatches.append(
                f"{name}: checkpoint={saved_value!r}, current={current[name]!r}"
            )
    if mismatches:
        raise ValueError(
            "cannot resume with changed training settings "
            f"({'; '.join(mismatches)}); only epochs may differ"
        )


def train_model(
    model: StateMLP,
    train: TransitionDataset,
    validation: TransitionDataset,
    config: TrainingConfig,
    *,
    device: str | torch.device = "cpu",
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    checkpoint_every_epochs: int = 1,
) -> TrainingResult:
    """Train deterministically and restore the best validation checkpoint.

    Two optional hooks connect the full training checkpoint support from
    ``models.checkpoint`` without changing the default behaviour:

    - ``resume_from``: restore model, optimizer, and RNG state from a
      training checkpoint before the loop starts, and skip the epochs it
      already completed.  Checkpoints written by this function also carry
      the best-so-far loss/epoch/weights and the DataLoader shuffle
      generator state in their ``extra`` payload, and those are restored
      too, so a resumed run keeps the pre-interruption best model and
      continues the same shuffle sequence as an uninterrupted run.
      The checkpoint's recorded ``training_config`` must match ``config``
      for every field except ``epochs`` (which may only be extended);
      optimizer hyperparameters are applied from ``config`` after restore
      so the effective optimizer settings and recorded config stay equal.
    - ``checkpoint_path``: save a training checkpoint (model, optimizer,
      RNG state, epoch count, best-so-far tracker) at the end of every
      ``checkpoint_every_epochs`` completed epochs (default: every epoch)
      and again at training completion if needed.  Writes are atomic, so
      a failed save keeps the last valid checkpoint.  If training is
      interrupted mid-epoch, resuming restores the last saved epoch
      boundary and discards work after it.  This is in addition to the
      inference checkpoint written by ``save_checkpoint``.

    The two kinds of weights are kept separate (NW-01/NW-02): the training
    checkpoint stores the *final* epoch's model weights together with the
    final optimizer state — the consistent pair a resume needs — plus the
    best-so-far weights in ``extra``.  Only after the final checkpoint is
    written are the best weights loaded back into ``model`` for inference.
    """

    config.validate()
    if checkpoint_every_epochs < 1:
        raise ValueError("checkpoint_every_epochs must be positive")
    device = torch.device(device)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    model.to(device)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        train,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    train_history: list[float] = []
    validation_history: list[float] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    start_epoch = 0
    if resume_from is not None:
        restored = load_training_checkpoint(
            resume_from, model, optimizer=optimizer, map_location=device
        )
        extra = restored.get("extra") or {}
        _validate_resume_training_config(extra.get("training_config"), config)
        start_epoch = int(restored["epoch"] or 0)
        if start_epoch < 0:
            raise ValueError(f"checkpoint epoch must be non-negative: {start_epoch}")
        if start_epoch > config.epochs:
            raise ValueError(
                f"checkpoint has completed {start_epoch} epochs, "
                f"which exceeds config.epochs={config.epochs}"
            )
        # optimizer.load_state_dict() restores the saved param groups, so
        # re-apply the validated config to guarantee that the effective
        # optimizer hyperparameters match what will be recorded on save.
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate
            group["weight_decay"] = config.weight_decay
        best_epoch = start_epoch
        model.to(device)
        # NW-02/NW-04: restore the best-so-far tracker and the DataLoader
        # generator state saved by a previous train_model checkpoint, so
        # resuming neither forgets the pre-interruption best model nor
        # restarts the shuffle sequence from the seed.
        if extra.get("best_state") is not None and extra.get("best_loss") is not None:
            best_loss = float(extra["best_loss"])
            best_epoch = int(extra.get("best_epoch", start_epoch))
            best_state = deepcopy(extra["best_state"])
        generator_state = extra.get("dataloader_generator_state")
        if generator_state is not None:
            generator.set_state(generator_state.cpu())

    def save_state(completed_epoch: int) -> None:
        assert checkpoint_path is not None
        save_training_checkpoint(
            checkpoint_path,
            model,
            optimizer=optimizer,
            epoch=completed_epoch,
            extra={
                "training_config": asdict(config),
                "best_epoch": best_epoch,
                "best_loss": best_loss if best_state is not None else None,
                "best_state": deepcopy(best_state) if best_state is not None else None,
                "dataloader_generator_state": generator.get_state(),
            },
        )

    last_saved_epoch: int | None = None
    for epoch in range(start_epoch, config.epochs):
        model.train()
        total_loss = 0.0
        total_values = 0
        for states, actions, targets in loader:
            states, actions, targets = (
                states.to(device),
                actions.to(device),
                targets.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            predictions = model(states, actions)
            loss = functional.mse_loss(predictions, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * targets.numel()
            total_values += targets.numel()

        train_history.append(total_loss / total_values)
        validation_loss = _mean_loss(
            model,
            validation,
            batch_size=config.batch_size,
            device=device,
        )
        validation_history.append(validation_loss)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

        completed_epoch = epoch + 1
        if (
            checkpoint_path is not None
            and completed_epoch % checkpoint_every_epochs == 0
        ):
            # NW-01: save the training checkpoint *before* restoring the
            # best weights, so it holds this completed epoch's model
            # weights paired with its optimizer state (a consistent resume
            # point).  The best weights travel separately in ``extra``
            # (NW-02), together with the DataLoader generator state (NW-04).
            save_state(completed_epoch)
            last_saved_epoch = completed_epoch

    if checkpoint_path is not None and last_saved_epoch != config.epochs:
        save_state(config.epochs)
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainingResult(tuple(train_history), tuple(validation_history), best_epoch)


def evaluate_model(
    model: StateMLP,
    dataset: TransitionDataset,
    codec: StateCodec,
    *,
    batch_size: int = 1024,
    device: str | torch.device = "cpu",
) -> dict[str, float | int]:
    """Evaluate one-step predictions on a held-out transition split."""

    device = torch.device(device)
    model.to(device).eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for states, actions, next_states in loader:
            predicted = model(states.to(device), actions.to(device))
            predictions.append(predicted.cpu().numpy())
            targets.append(next_states.numpy())

    prediction_array = np.concatenate(predictions)
    target_array = np.concatenate(targets)
    predicted_grid = codec.target_to_grid(prediction_array)
    target_grid = codec.target_to_grid(target_array)
    exact_rows = np.all(predicted_grid == target_grid, axis=1)
    player_exact = np.all(predicted_grid[:, :2] == target_grid[:, :2], axis=1)
    box_exact = np.all(predicted_grid[:, 2:] == target_grid[:, 2:], axis=1)
    coordinate_accuracy = np.mean(predicted_grid == target_grid)
    grid_mae = np.mean(np.abs(predicted_grid - target_grid))
    return {
        "samples": len(dataset),
        "mse": float(np.mean(np.square(prediction_array - target_array))),
        "coordinate_accuracy": float(coordinate_accuracy),
        "player_position_accuracy": float(np.mean(player_exact)),
        "box_position_accuracy": float(np.mean(box_exact)),
        "exact_state_accuracy": float(np.mean(exact_rows)),
        "grid_mae": float(grid_mae),
    }


def save_checkpoint(
    path: str | Path,
    model: StateMLP,
    *,
    codec: StateCodec,
    training_config: TrainingConfig,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model": {
                "state_size": model.state_size,
                "action_count": model.action_count,
                "target_size": model.target_size,
                "hidden_sizes": model.hidden_sizes,
            },
            "codec": {"width": codec.width, "height": codec.height},
            "training": asdict(training_config),
        },
        path,
    )
    return path


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> tuple[StateMLP, StateCodec, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    model_config = checkpoint["model"]
    model = StateMLP(
        model_config["state_size"],
        action_count=model_config["action_count"],
        target_size=model_config["target_size"],
        hidden_sizes=tuple(model_config["hidden_sizes"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    codec = StateCodec(**checkpoint["codec"])
    return model, codec, checkpoint["training"]

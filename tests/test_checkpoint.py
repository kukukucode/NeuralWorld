"""Round-trip tests for full training checkpoints (model/optimizer/RNG)."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
import torch

import models.state_mlp as state_mlp_module
from data.dataset import TransitionDataset
from models.checkpoint import (
    capture_rng_state,
    load_training_checkpoint,
    restore_rng_state,
    save_training_checkpoint,
)
from models.state_mlp import StateMLP, TrainingConfig, train_model


def make_model() -> StateMLP:
    torch.manual_seed(5)
    return StateMLP(10, hidden_sizes=(16,))


def test_training_checkpoint_round_trip_restores_model_optimizer_and_rng(
    tmp_path: Path,
) -> None:
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # One real optimizer step so the optimizer carries state (exp_avg etc.).
    loss = model(torch.zeros((2, 10)), torch.zeros(2, dtype=torch.long)).sum()
    loss.backward()
    optimizer.step()
    expected_parameters = [parameter.detach().clone() for parameter in model.parameters()]

    path = save_training_checkpoint(
        tmp_path / "training.pt", model, optimizer=optimizer, epoch=3, extra={"note": "x"}
    )

    # Draw the "next" random values the restored RNG must reproduce.
    expected_torch = torch.rand(4)
    expected_numpy = np.random.rand(4)
    expected_python = [random.random() for _ in range(4)]

    restored_model = make_model()
    restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=0.01)
    info = load_training_checkpoint(path, restored_model, optimizer=restored_optimizer)

    assert info["epoch"] == 3
    assert info["extra"] == {"note": "x"}
    assert info["optimizer_restored"] is True
    assert info["rng_restored"] is True
    for expected, actual in zip(expected_parameters, restored_model.parameters()):
        torch.testing.assert_close(expected, actual)
    restored_state = restored_optimizer.state_dict()["state"]
    original_state = optimizer.state_dict()["state"]
    assert restored_state.keys() == original_state.keys()
    for key in original_state:
        torch.testing.assert_close(
            restored_state[key]["exp_avg"], original_state[key]["exp_avg"]
        )
    torch.testing.assert_close(expected_torch, torch.rand(4))
    np.testing.assert_allclose(expected_numpy, np.random.rand(4))
    assert expected_python == [random.random() for _ in range(4)]


def test_rng_state_round_trip_without_checkpoint_file() -> None:
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    state = capture_rng_state()
    expected = (torch.rand(3), np.random.rand(3), random.random())
    restore_rng_state(state)
    actual = (torch.rand(3), np.random.rand(3), random.random())
    torch.testing.assert_close(expected[0], actual[0])
    np.testing.assert_allclose(expected[1], actual[1])
    assert expected[2] == actual[2]


def test_load_rejects_unknown_format(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"format_version": 999, "model_state": {}}, path)
    with pytest.raises(ValueError, match="format"):
        load_training_checkpoint(path, make_model())


def test_checkpoint_without_optimizer_reports_not_restored(tmp_path: Path) -> None:
    path = save_training_checkpoint(tmp_path / "model_only.pt", make_model(), epoch=1)
    info = load_training_checkpoint(
        path, make_model(), optimizer=torch.optim.Adam(make_model().parameters())
    )
    assert info["optimizer_restored"] is False
    assert info["epoch"] == 1


def make_identity_dataset(samples: int = 64) -> TransitionDataset:
    rng = np.random.default_rng(3)
    states = rng.uniform(0.0, 1.0, size=(samples, 10)).astype(np.float32)
    actions = rng.integers(0, 5, size=samples, dtype=np.int64)
    targets = states[:, :4].copy()
    return TransitionDataset(states, actions, targets)


def test_train_model_checkpoint_hook_and_resume(tmp_path: Path) -> None:
    dataset = make_identity_dataset()
    checkpoint = tmp_path / "resume.pt"
    model = make_model()
    config = TrainingConfig(epochs=2, batch_size=32, learning_rate=0.01, seed=11)
    result = train_model(model, dataset, dataset, config, checkpoint_path=checkpoint)
    assert len(result.train_loss) == 2
    assert checkpoint.exists()

    info = load_training_checkpoint(checkpoint, make_model())
    assert info["epoch"] == 2
    assert info["extra"]["training_config"]["seed"] == 11

    # Resuming a checkpoint that already completed all configured epochs is
    # a no-op: no further epochs run and the weights are the restored ones.
    resumed_model = make_model()
    resumed = train_model(
        resumed_model, dataset, dataset, config, resume_from=checkpoint
    )
    assert resumed.train_loss == ()
    for expected, actual in zip(model.parameters(), resumed_model.parameters()):
        torch.testing.assert_close(expected, actual)


def test_resumed_training_matches_uninterrupted_run(tmp_path: Path) -> None:
    """NW-05: interruption + resume + further training == uninterrupted.

    Compares full loss histories and final (best-restored) weights between
    a single 4-epoch run and a 2-epoch run resumed for 2 more epochs.  This
    only holds if the optimizer state, the global RNG state, the
    DataLoader generator state (NW-04), and the best tracker (NW-02) all
    survive the checkpoint round trip.
    """

    dataset = make_identity_dataset()
    full_config = TrainingConfig(epochs=4, batch_size=32, learning_rate=0.01, seed=11)

    uninterrupted_model = make_model()
    uninterrupted = train_model(
        uninterrupted_model, dataset, dataset, full_config
    )

    checkpoint = tmp_path / "interrupt.pt"
    first_model = make_model()
    first = train_model(
        first_model,
        dataset,
        dataset,
        TrainingConfig(epochs=2, batch_size=32, learning_rate=0.01, seed=11),
        checkpoint_path=checkpoint,
    )
    resumed_model = make_model()
    resumed = train_model(
        resumed_model, dataset, dataset, full_config, resume_from=checkpoint
    )

    assert len(resumed.train_loss) == 2
    assert first.train_loss + resumed.train_loss == uninterrupted.train_loss
    assert (
        first.validation_loss + resumed.validation_loss
        == uninterrupted.validation_loss
    )
    assert resumed.best_epoch == uninterrupted.best_epoch
    for expected, actual in zip(
        uninterrupted_model.parameters(), resumed_model.parameters()
    ):
        torch.testing.assert_close(expected, actual)


def test_training_checkpoint_separates_best_and_final_weights(
    tmp_path: Path,
) -> None:
    """NW-01/NW-02: checkpoint model = final epoch, best kept separately.

    With lr=0.3 the validation loss is best at epoch 0 and worse later, so
    the best and final weights genuinely differ (verified precondition).
    """

    dataset = make_identity_dataset()
    checkpoint = tmp_path / "separated.pt"
    model = make_model()
    config = TrainingConfig(epochs=4, batch_size=32, learning_rate=0.3, seed=11)
    result = train_model(model, dataset, dataset, config, checkpoint_path=checkpoint)
    assert result.best_epoch == 0
    assert result.validation_loss[0] == min(result.validation_loss)

    holder = make_model()
    info = load_training_checkpoint(checkpoint, holder)
    extra = info["extra"]
    assert extra["best_epoch"] == 0
    assert extra["best_loss"] == result.validation_loss[0]
    # The returned model carries the best weights...
    for expected, actual in zip(extra["best_state"].values(), model.parameters()):
        torch.testing.assert_close(expected, actual)
    # ...while the checkpoint's own model_state is the final epoch's
    # weights, which differ from the best ones.
    final_state = holder.state_dict()
    assert any(
        not torch.equal(final_state[name], best)
        for name, best in extra["best_state"].items()
    )

    # NW-02: resuming (even with no epochs left to run) restores the best
    # tracker and returns the best weights, not the final ones.
    resumed_model = make_model()
    resumed = train_model(
        resumed_model, dataset, dataset, config, resume_from=checkpoint
    )
    assert resumed.train_loss == ()
    assert resumed.best_epoch == 0
    for expected, actual in zip(model.parameters(), resumed_model.parameters()):
        torch.testing.assert_close(expected, actual)


@pytest.mark.parametrize(
    ("overrides", "field_name"),
    [
        ({"learning_rate": 0.5}, "learning_rate"),
        ({"batch_size": 16}, "batch_size"),
        ({"weight_decay": 0.1}, "weight_decay"),
        ({"seed": 12}, "seed"),
    ],
)
def test_resume_rejects_changed_training_settings(
    tmp_path: Path, overrides: dict[str, object], field_name: str
) -> None:
    dataset = make_identity_dataset()
    config = TrainingConfig(epochs=1, batch_size=32, learning_rate=0.01, seed=11)
    checkpoint = tmp_path / "base.pt"
    train_model(make_model(), dataset, dataset, config, checkpoint_path=checkpoint)

    changed = replace(config, epochs=2, **overrides)
    with pytest.raises(ValueError, match=field_name):
        train_model(
            make_model(), dataset, dataset, changed, resume_from=checkpoint,
        )


def test_resume_rejects_shrinking_below_checkpoint_epoch(tmp_path: Path) -> None:
    dataset = make_identity_dataset()
    config = TrainingConfig(epochs=2, batch_size=32, learning_rate=0.01, seed=11)
    checkpoint = tmp_path / "base.pt"
    train_model(make_model(), dataset, dataset, config, checkpoint_path=checkpoint)

    with pytest.raises(ValueError, match="exceeds config.epochs"):
        train_model(
            make_model(),
            dataset,
            dataset,
            replace(config, epochs=1),
            resume_from=checkpoint,
        )


def test_resume_same_config_saves_effective_optimizer_settings(
    tmp_path: Path,
) -> None:
    dataset = make_identity_dataset()
    config = TrainingConfig(
        epochs=2,
        batch_size=32,
        learning_rate=0.02,
        weight_decay=0.03,
        seed=11,
    )
    checkpoint = tmp_path / "first.pt"
    train_model(make_model(), dataset, dataset, config, checkpoint_path=checkpoint)

    resumed_checkpoint = tmp_path / "resumed.pt"
    result = train_model(
        make_model(),
        dataset,
        dataset,
        replace(config, epochs=3),
        resume_from=checkpoint,
        checkpoint_path=resumed_checkpoint,
    )
    assert len(result.train_loss) == 1

    holder = make_model()
    holder_optimizer = torch.optim.Adam(
        holder.parameters(), lr=999.0, weight_decay=999.0
    )
    info = load_training_checkpoint(
        resumed_checkpoint, holder, optimizer=holder_optimizer
    )
    assert info["extra"]["training_config"]["learning_rate"] == 0.02
    assert info["extra"]["training_config"]["weight_decay"] == 0.03
    for group in holder_optimizer.param_groups:
        assert group["lr"] == 0.02
        assert group["weight_decay"] == 0.03


def test_resume_applies_config_over_stale_saved_optimizer_lr(
    tmp_path: Path,
) -> None:
    dataset = make_identity_dataset()
    config = TrainingConfig(epochs=1, batch_size=32, learning_rate=0.01, seed=11)
    checkpoint = tmp_path / "stale.pt"
    train_model(make_model(), dataset, dataset, config, checkpoint_path=checkpoint)

    # Simulate a checkpoint produced by the old bug: the recorded config
    # claims lr=0.5 while the saved optimizer still carries lr=0.01.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["extra"]["training_config"]["learning_rate"] = 0.5
    torch.save(payload, checkpoint)

    resumed_checkpoint = tmp_path / "resumed.pt"
    resumed = train_model(
        make_model(),
        dataset,
        dataset,
        replace(config, epochs=2, learning_rate=0.5),
        resume_from=checkpoint,
        checkpoint_path=resumed_checkpoint,
    )
    assert len(resumed.train_loss) == 1
    saved = torch.load(resumed_checkpoint, map_location="cpu", weights_only=False)
    assert saved["extra"]["training_config"]["learning_rate"] == 0.5
    for group in saved["optimizer_state"]["param_groups"]:
        assert group["lr"] == 0.5


def test_save_preserves_neighboring_checkpoint_with_tmp_suffix(tmp_path: Path) -> None:
    model = make_model()
    neighbor = save_training_checkpoint(tmp_path / "training.pt.tmp", model, epoch=1)
    original = neighbor.read_bytes()
    checkpoint = save_training_checkpoint(tmp_path / "training.pt", model, epoch=2)
    assert neighbor.read_bytes() == original
    assert load_training_checkpoint(checkpoint, make_model())["epoch"] == 2
    assert set(tmp_path.iterdir()) == {checkpoint, neighbor}


def test_failed_checkpoint_save_preserves_existing_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "training.pt"
    model = make_model()
    save_training_checkpoint(checkpoint, model, epoch=1, extra={"note": "valid"})
    original_bytes = checkpoint.read_bytes()

    def failing_save(payload: object, target: BinaryIO, *args: object, **kwargs: object) -> None:
        target.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        save_training_checkpoint(checkpoint, model, epoch=2, extra={"note": "new"})

    assert checkpoint.read_bytes() == original_bytes
    assert set(tmp_path.iterdir()) == {checkpoint}
    info = load_training_checkpoint(checkpoint, make_model())
    assert info["epoch"] == 1
    assert info["extra"] == {"note": "valid"}


def test_periodic_checkpoint_resumes_from_last_saved_epoch_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_identity_dataset()
    config = TrainingConfig(epochs=5, batch_size=32, learning_rate=0.01, seed=11)
    uninterrupted_model = make_model()
    uninterrupted = train_model(uninterrupted_model, dataset, dataset, config)

    checkpoint = tmp_path / "periodic.pt"
    original_mean_loss = state_mlp_module._mean_loss
    calls = 0

    def interrupting_mean_loss(*args: object, **kwargs: object) -> float:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated interruption")
        return original_mean_loss(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(state_mlp_module, "_mean_loss", interrupting_mean_loss)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train_model(
                make_model(),
                dataset,
                dataset,
                config,
                checkpoint_path=checkpoint,
                checkpoint_every_epochs=2,
            )

    info = load_training_checkpoint(checkpoint, make_model())
    assert info["epoch"] == 2

    resumed_model = make_model()
    resumed = train_model(
        resumed_model, dataset, dataset, config, resume_from=checkpoint
    )
    assert resumed.train_loss == uninterrupted.train_loss[2:]
    assert resumed.validation_loss == uninterrupted.validation_loss[2:]
    assert resumed.best_epoch == uninterrupted.best_epoch
    for expected, actual in zip(
        uninterrupted_model.parameters(), resumed_model.parameters()
    ):
        torch.testing.assert_close(expected, actual)


def test_final_epoch_checkpoint_is_saved_off_interval(tmp_path: Path) -> None:
    dataset = make_identity_dataset()
    config = TrainingConfig(epochs=3, batch_size=32, learning_rate=0.01, seed=11)
    checkpoint = tmp_path / "final.pt"
    train_model(
        make_model(),
        dataset,
        dataset,
        config,
        checkpoint_path=checkpoint,
        checkpoint_every_epochs=2,
    )
    info = load_training_checkpoint(checkpoint, make_model())
    assert info["epoch"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_training_checkpoint_restores_rng_and_resumes(tmp_path: Path) -> None:
    device = torch.device("cuda")
    dataset = make_identity_dataset()
    model = make_model().to(device)
    path = tmp_path / "cuda.pt"
    first = TrainingConfig(epochs=1, batch_size=32, learning_rate=0.01, seed=11)
    train_model(model, dataset, dataset, first, device=device, checkpoint_path=path)
    expected_cpu = torch.rand(4)
    expected_cuda = torch.rand(4, device=device)
    restored_model = make_model().to(device)
    info = load_training_checkpoint(path, restored_model, map_location=device)
    assert info["rng_restored"]
    torch.testing.assert_close(torch.rand(4), expected_cpu, rtol=0, atol=0)
    torch.testing.assert_close(torch.rand(4, device=device), expected_cuda, rtol=0, atol=0)
    resumed = train_model(
        restored_model, dataset, dataset,
        TrainingConfig(epochs=2, batch_size=32, learning_rate=0.01, seed=11),
        device=device, resume_from=path,
    )
    assert len(resumed.train_loss) == 1

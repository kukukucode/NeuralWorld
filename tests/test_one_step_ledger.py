"""The one-step experiment records itself in the experiment ledger."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from experiments.one_step import run_experiment
from experiments.tracking import load_records

CONFIG = """\
[dataset]
episodes = 6
steps_per_episode = 10
seed = 42
train_fraction = 0.70
validation_fraction = 0.15

[model]
hidden_sizes = [16]

[training]
epochs = 2
batch_size = 32
learning_rate = 0.01
weight_decay = 0.00001
seed = 123
"""


def test_one_step_run_appends_ledger_record(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_path.write_text(CONFIG, encoding="utf-8")
    output_dir = tmp_path / "out"

    result = run_experiment(
        config_path=config_path, output_dir=output_dir, regenerate=True
    )

    ledger_path = output_dir / "experiment_log.jsonl"
    assert result["experiment_log"] == str(ledger_path)
    records = load_records(ledger_path)
    assert len(records) == 1
    record = records[0]
    assert record.name == "one_step"
    assert record.seed == 123
    assert record.config["training"]["epochs"] == 2
    assert record.config["dataset"]["seed"] == 42
    assert record.config["model"]["hidden_sizes"] == [16]
    assert record.metrics["test"]["samples"] == result["test"]["samples"]
    assert record.metrics["training"]["best_epoch"] == result["training"]["best_epoch"]
    assert record.timestamp
    # git_commit is a hash when run inside a checkout, otherwise None; the
    # returned result must agree with what was recorded either way.
    assert result["git_commit"] == record.git_commit

    # A second run appends rather than overwriting.
    run_experiment(config_path=config_path, output_dir=output_dir)
    assert len(load_records(ledger_path)) == 2


def test_one_step_ledger_records_actual_dataset_and_detects_mismatch(
    tmp_path: Path,
) -> None:
    """NW-03: the ledger records the loaded dataset's metadata + hash, and
    reusing a dataset whose stored seed contradicts the config is an error
    instead of a silently mislabelled ledger entry."""

    config_path = tmp_path / "config.toml"
    config_path.write_text(CONFIG, encoding="utf-8")
    output_dir = tmp_path / "out"
    result = run_experiment(
        config_path=config_path, output_dir=output_dir, regenerate=True
    )

    dataset_path = output_dir / "transitions.npz"
    expected_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    assert result["dataset_sha256"] == expected_hash
    assert result["dataset_reused"] is False
    record = load_records(output_dir / "experiment_log.jsonl")[0]
    assert record.extra["dataset_sha256"] == expected_hash
    assert record.extra["dataset_actual"] == result["dataset"]
    assert record.extra["dataset_reused"] is False

    # Reuse with the same config is fine and is recorded as a reuse.
    run_experiment(config_path=config_path, output_dir=output_dir)
    reused = load_records(output_dir / "experiment_log.jsonl")[1]
    assert reused.extra["dataset_reused"] is True
    assert reused.extra["dataset_actual"]["seed"] == 42

    # Reuse with a config whose dataset seed contradicts the stored
    # metadata must be detected, not recorded as if it generated the data.
    config_path.write_text(CONFIG.replace("seed = 42", "seed = 999"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        run_experiment(config_path=config_path, output_dir=output_dir)
    assert len(load_records(output_dir / "experiment_log.jsonl")) == 2

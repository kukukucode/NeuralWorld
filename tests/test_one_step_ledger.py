"""The one-step experiment records itself in the experiment ledger."""

from __future__ import annotations

from pathlib import Path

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

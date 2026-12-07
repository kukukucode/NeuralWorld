"""Round-trip tests for the JSONL experiment ledger."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.tracking import ExperimentLedger, ExperimentRecord, load_records


def test_ledger_append_and_read_back_round_trip(tmp_path: Path) -> None:
    ledger = ExperimentLedger(tmp_path / "nested" / "experiment_log.jsonl")
    first = ledger.append(
        "one_step",
        config={"training": {"epochs": 2, "seed": 42}, "hidden_sizes": (16, 16)},
        seed=42,
        metrics={"test": {"mse": 0.25}},
        extra={"checkpoint": "model.pt"},
        git_commit="abc123",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    second = ledger.append(
        "one_step",
        config={"training": {"epochs": 3}},
        seed=7,
        metrics={"test": {"mse": np.float32(0.5)}},
        git_commit=None,
        timestamp="2026-01-01T01:00:00+00:00",
    )

    records = ledger.read_all()
    assert records == [first, second]
    assert len(ledger) == 2
    assert records[0].name == "one_step"
    assert records[0].config["training"] == {"epochs": 2, "seed": 42}
    # Tuples in configs are stored as JSON arrays.
    assert records[0].config["hidden_sizes"] == [16, 16]
    assert records[0].seed == 42
    assert records[0].metrics["test"]["mse"] == 0.25
    assert records[0].timestamp == "2026-01-01T00:00:00+00:00"
    assert records[0].git_commit == "abc123"
    assert records[1].git_commit is None
    # NumPy scalars in metrics are stored as plain JSON numbers.
    assert records[1].metrics["test"]["mse"] == 0.5

    lines = ledger.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["seed"] == 42


def test_ledger_missing_file_reads_as_empty(tmp_path: Path) -> None:
    assert load_records(tmp_path / "missing.jsonl") == []


def test_ledger_appends_without_truncating(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    ExperimentLedger(path).append("a", git_commit=None, timestamp="t1")
    ExperimentLedger(path).append("b", git_commit=None, timestamp="t2")
    assert [record.name for record in load_records(path)] == ["a", "b"]


def test_record_converts_dataclasses_and_paths() -> None:
    @dataclass
    class Settings:
        epochs: int

    record = ExperimentRecord(
        name="x",
        config={"settings": Settings(epochs=3), "path": Path("a/b")},  # type: ignore[dict-item]
    )
    data = record.to_dict()
    assert data["config"] == {"settings": {"epochs": 3}, "path": "a/b"}
    assert ExperimentRecord.from_dict(data) == ExperimentRecord(
        name="x", config={"settings": {"epochs": 3}, "path": "a/b"}
    )

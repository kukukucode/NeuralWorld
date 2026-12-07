"""Append-only JSONL ledger for experiment runs.

Every training / experiment run appends one JSON object per line with its
configuration, seed, headline metrics, a UTC timestamp, and the git commit
hash when it can be determined.  The ledger is plain JSONL so records can be
read back with nothing but the standard library, diffed, and grepped.

The seed recorded here is the same seed the training code already uses
(``TrainingConfig.seed`` / the dataset seed in the config file): the ledger
does not introduce a second source of randomness, it only writes down the
seed that drove the run so the run can be reproduced later.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


def get_git_commit(start_dir: str | Path | None = None) -> str | None:
    """Return the current ``HEAD`` commit hash, or ``None`` when unavailable.

    Never raises: not being inside a git checkout (or git being missing) is
    a normal situation for an experiment run, not an error.
    """

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(start_dir) if start_dir is not None else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def _to_jsonable(value: Any) -> Any:
    """Convert common config / metric values into JSON-serializable data."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _to_jsonable(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_to_jsonable(item) for item in value), key=repr)
    return repr(value)


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """One ledger entry: a single experiment run."""

    name: str
    config: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""
    git_commit: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "config": _to_jsonable(self.config),
            "seed": self.seed,
            "metrics": _to_jsonable(self.metrics),
            "timestamp": self.timestamp,
            "git_commit": self.git_commit,
            "extra": _to_jsonable(self.extra),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentRecord":
        return cls(
            name=str(data["name"]),
            config=dict(data.get("config") or {}),
            seed=data.get("seed"),
            metrics=dict(data.get("metrics") or {}),
            timestamp=str(data.get("timestamp") or ""),
            git_commit=data.get("git_commit"),
            extra=dict(data.get("extra") or {}),
        )


_AUTO = object()


class ExperimentLedger:
    """Append and read back :class:`ExperimentRecord` entries in a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(
        self,
        name: str,
        *,
        config: dict[str, Any] | None = None,
        seed: int | None = None,
        metrics: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        git_commit: Any = _AUTO,
        timestamp: str | None = None,
    ) -> ExperimentRecord:
        """Append one run and return the record as stored.

        ``git_commit`` defaults to auto-detection; pass a string to record it
        verbatim or ``None`` to record that no commit is known.
        """

        record = ExperimentRecord(
            name=name,
            config=dict(config or {}),
            seed=seed,
            metrics=dict(metrics or {}),
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
            git_commit=get_git_commit() if git_commit is _AUTO else git_commit,
            extra=dict(extra or {}),
        )
        # Normalize through the JSON representation so the returned record
        # is exactly what a later read will produce (tuples become lists,
        # NumPy scalars become plain numbers, and so on).
        record = ExperimentRecord.from_dict(record.to_dict())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as ledger_file:
            ledger_file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def read_all(self) -> list[ExperimentRecord]:
        """Return every record in append order; a missing file reads as empty."""

        if not self.path.exists():
            return []
        records: list[ExperimentRecord] = []
        with self.path.open(encoding="utf-8") as ledger_file:
            for line in ledger_file:
                line = line.strip()
                if line:
                    records.append(ExperimentRecord.from_dict(json.loads(line)))
        return records

    def __len__(self) -> int:
        return len(self.read_all())

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self.read_all())


def load_records(path: str | Path) -> list[ExperimentRecord]:
    """Read all records from the ledger at ``path``."""

    return ExperimentLedger(path).read_all()

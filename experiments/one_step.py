"""Train and evaluate the v0.2 one-step State MLP baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

import torch

from data.dataset import load_dataset
from data.generate import generate_dataset
from experiments.tracking import ExperimentLedger
from models.state_mlp import (
    StateMLP,
    TrainingConfig,
    evaluate_model,
    save_checkpoint,
    train_model,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_reused_dataset_matches_config(
    dataset_config: dict[str, Any], metadata: dict[str, Any], dataset_path: Path
) -> None:
    """Reject a reused dataset whose stored metadata contradicts the config.

    Only ``episodes`` and ``seed`` are stored in the NPZ metadata, so only
    those can be checked; the recorded SHA-256 hash covers the rest of the
    file's contents.
    """

    mismatches = [
        f"{key}: config={dataset_config[key]!r} dataset={metadata[key]!r}"
        for key in ("episodes", "seed")
        if key in dataset_config and key in metadata and dataset_config[key] != metadata[key]
    ]
    if mismatches:
        raise ValueError(
            f"existing dataset at {dataset_path} does not match the config "
            f"({'; '.join(mismatches)}); pass regenerate=True to replace it"
        )


def run_experiment(
    *,
    config_path: str | Path,
    output_dir: str | Path,
    regenerate: bool = False,
    ledger_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate data, train the MLP, and evaluate only on the held-out test split.

    Each run is also appended to a JSONL experiment ledger (by default
    ``<output_dir>/experiment_log.jsonl``; override with ``ledger_path``)
    with the full config, the training seed, headline metrics, a timestamp,
    and the git commit hash when available.
    """

    config_path = Path(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)

    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = TrainingConfig(**config["training"])
    dataset_path = output_dir / "transitions.npz"
    dataset_reused = not regenerate and dataset_path.exists()
    if not dataset_reused:
        generate_dataset(dataset_path, **dataset_config)

    bundle = load_dataset(dataset_path)
    if dataset_reused:
        # NW-03: the ledger must describe the data actually loaded, not
        # just the current config file.  Verify the checkable metadata
        # fields and record the actual metadata + file hash below.
        _check_reused_dataset_matches_config(dataset_config, bundle.metadata, dataset_path)
    dataset_sha256 = _file_sha256(dataset_path)
    torch.manual_seed(training_config.seed)
    model = StateMLP(
        bundle.codec.state_size,
        target_size=bundle.codec.target_size,
        hidden_sizes=tuple(model_config["hidden_sizes"]),
    )
    training_result = train_model(
        model,
        bundle.train,
        bundle.validation,
        training_config,
    )
    test_metrics = evaluate_model(model, bundle.test, bundle.codec)
    checkpoint_path = save_checkpoint(
        output_dir / "state_mlp.pt",
        model,
        codec=bundle.codec,
        training_config=training_config,
    )
    result: dict[str, Any] = {
        "version": "0.2.0",
        "dataset": bundle.metadata,
        "dataset_sha256": dataset_sha256,
        "dataset_reused": dataset_reused,
        "splits": {
            "train": len(bundle.train),
            "validation": len(bundle.validation),
            "test": len(bundle.test),
        },
        "training": {
            "best_epoch": training_result.best_epoch + 1,
            "best_validation_mse": min(training_result.validation_loss),
            "final_train_mse": training_result.train_loss[-1],
        },
        "test": test_metrics,
        "checkpoint": str(checkpoint_path),
    }
    ledger = ExperimentLedger(
        ledger_path if ledger_path is not None else output_dir / "experiment_log.jsonl"
    )
    record = ledger.append(
        "one_step",
        config={
            "dataset": dataset_config,
            "model": model_config,
            "training": config["training"],
        },
        seed=training_config.seed,
        metrics={"training": result["training"], "test": test_metrics},
        extra={
            "version": result["version"],
            "checkpoint": str(checkpoint_path),
            # NW-03: what was actually loaded, regardless of the config.
            "dataset_actual": bundle.metadata,
            "dataset_sha256": dataset_sha256,
            "dataset_reused": dataset_reused,
        },
    )
    result["experiment_log"] = str(ledger.path)
    result["git_commit"] = record.git_commit
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NeuralWorld v0.2 baseline")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/state_mlp.toml")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/v0.2"))
    parser.add_argument(
        "--regenerate", action="store_true", help="replace an existing dataset"
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="experiment ledger JSONL path (default: <output>/experiment_log.jsonl)",
    )
    args = parser.parse_args()
    result = run_experiment(
        config_path=args.config,
        output_dir=args.output,
        regenerate=args.regenerate,
        ledger_path=args.ledger,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

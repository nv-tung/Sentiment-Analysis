"""Explicit E1/E2 experiment entry point. Importing it never trains a model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import random
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import collate_examples, find_cross_split_overlaps, load_ablation_splits
from .evaluate import evaluate_model
from .fasttext_loader import build_embedding_matrix, load_fasttext_binary
from .model import BiLSTMClassifier
from .train import TrainingConfig, fit
from .vocabulary import Vocabulary


def build_loaders(paired_splits, view: str, provider, batch_size: int, seed: int):
    train_data = paired_splits["train"][view]
    vocabulary = Vocabulary().fit(example.text for example in train_data.examples)
    collate = partial(
        collate_examples, vocabulary=vocabulary, vector_provider=provider, embedding_dim=300
    )
    generator = torch.Generator().manual_seed(seed)
    loaders = {
        split: DataLoader(
            paired_splits[split][view],
            batch_size=batch_size,
            shuffle=(split == "train"),
            generator=generator if split == "train" else None,
            collate_fn=collate,
        )
        for split in ("train", "dev", "test")
    }
    return vocabulary, loaders


def _require_outside_repository(path: str | Path, purpose: str) -> Path:
    """Prevent model weights or checkpoints from being written/read in Git."""
    resolved = Path(path).expanduser().resolve()
    repository = Path(__file__).resolve().parents[2]
    if resolved == repository or repository in resolved.parents:
        raise ValueError(f"{purpose} must be stored outside the repository: {resolved}")
    return resolved


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_state() -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"head": head, "working_tree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"head": None, "working_tree_dirty": None}


def _write_run_artifacts(output_root: Path, view: str, training: dict[str, Any], metrics: dict[str, Any]) -> None:
    history = training["history"]
    curve_path = output_root / f"{view.lower()}_training_curves.csv"
    with curve_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "train_loss", "dev_loss", "dev_macro_f1"])
        writer.writeheader()
        writer.writerows(history)
    matrix_path = output_root / f"{view.lower()}_confusion_matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", "negative", "neutral", "positive"])
        for label, row in zip(("negative", "neutral", "positive"), metrics["confusion_matrix"], strict=True):
            writer.writerow([label, *row])


def _run_metadata(
    csv_paths: dict[str, str | Path],
    fasttext_path: str | Path,
    config: TrainingConfig,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    try:
        fasttext_package_version = importlib.metadata.version("fasttext-community")
    except importlib.metadata.PackageNotFoundError:
        fasttext_package_version = "unknown"
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "numpy": importlib.metadata.version("numpy"),
        "pandas": importlib.metadata.version("pandas"),
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "fasttext_package": fasttext_package_version,
    }
    return {
        "git": _git_state(),
        "versions": versions,
        "seed": seed,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "batch_size": batch_size,
        "max_length": 128,
        "training_config": {
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "gradient_clip_norm": config.gradient_clip_norm,
        },
        "dataset_sha256": {
            split: _sha256_file(path) for split, path in csv_paths.items()
        },
        "fasttext_binary": str(fasttext_path),
        "fasttext_sha256": _sha256_file(fasttext_path),
    }


def run_ablation(
    csv_paths: dict[str, str | Path],
    fasttext_path: str | Path,
    output_dir: str | Path,
    *,
    batch_size: int = 64,
    seed: int = 42,
    device: str = "cpu",
    acknowledge_existing_overlap: bool = False,
    preflight_only: bool = False,
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    """Run both experiments, or validate the exact setup without training."""
    paired = load_ablation_splits(csv_paths)
    overlaps = find_cross_split_overlaps(paired)
    has_overlap = any(count for view in overlaps.values() for count in view.values())
    if has_overlap and not acknowledge_existing_overlap:
        raise RuntimeError(
            "processed-text overlap exists across splits; no rows were changed. "
            "Obtain the group's decision, then explicitly acknowledge the unchanged "
            "original split to run: " + json.dumps(overlaps, sort_keys=True)
        )

    fasttext_path = _require_outside_repository(fasttext_path, "fastText model")
    output_dir = _require_outside_repository(output_dir, "experiment output directory")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    provider = load_fasttext_binary(fasttext_path, expected_dimension=300)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if preflight_only:
        views = {}
        for view in ("E1", "E2"):
            train_data = paired["train"][view]
            vocabulary = Vocabulary().fit(example.text for example in train_data.examples)
            weights = build_embedding_matrix(vocabulary, provider)
            views[view] = {
                "train_rows": len(train_data),
                "vocab_size": len(vocabulary),
                "embedding_shape": list(weights.shape),
                "text_column": train_data.text_column,
            }
        return {
            "status": "preflight_passed",
            "preflight_only": True,
            "no_training_performed": True,
            "device_requested": str(target_device),
            "device_name": torch.cuda.get_device_name(target_device) if target_device.type == "cuda" else "CPU",
            "fasttext_dimension": provider.dimension,
            "overlap_report": overlaps,
            "overlap_acknowledged": acknowledge_existing_overlap,
            "metadata": _run_metadata(
                csv_paths, fasttext_path, config, seed, batch_size, target_device
            ),
            "views": views,
        }

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")

    result: dict[str, Any] = {
        "seed": seed,
        "device": str(target_device),
        "overlap_report": overlaps,
        "overlap_acknowledged": acknowledge_existing_overlap,
        "metadata": _run_metadata(
            csv_paths, fasttext_path, config, seed, batch_size, target_device
        ),
        "runs": {},
    }
    output_root = Path(output_dir)

    for view in ("E1", "E2"):
        vocabulary, loaders = build_loaders(paired, view, provider, batch_size, seed)
        weights = build_embedding_matrix(vocabulary, provider)
        model = BiLSTMClassifier(
            vocab_size=len(vocabulary),
            embedding_dim=300,
            hidden_size=128,
            num_classes=3,
            dropout=0.3,
            pad_idx=vocabulary.pad_idx,
            unk_idx=vocabulary.unk_idx,
            embedding_weights=weights,
        )
        checkpoint = output_root / f"{view.lower()}_best.pt"
        training = fit(
            model,
            loaders["train"],
            loaders["dev"],
            config=config,
            device=target_device,
            checkpoint_path=checkpoint,
        )
        test_metrics = evaluate_model(
            model, loaders["test"], device=target_device, include_examples=True
        )
        test_examples = test_metrics.pop("examples")
        output_root.mkdir(parents=True, exist_ok=True)
        _write_run_artifacts(output_root, view, training, test_metrics)
        train_texts = {example.text for example in paired["train"][view].examples}
        test_dataset = paired["test"][view]
        retained_indices = [
            index for index, example in enumerate(test_dataset.examples)
            if example.text not in train_texts
        ]
        nonoverlap_loader = DataLoader(
            Subset(test_dataset, retained_indices), batch_size=batch_size,
            shuffle=False, collate_fn=loaders["test"].collate_fn,
        )
        nonoverlap_metrics = evaluate_model(model, nonoverlap_loader, device=target_device)
        error_path = output_root / f"{view.lower()}_test_predictions.csv"
        output_root.mkdir(parents=True, exist_ok=True)
        with error_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["row_index", "text", "label", "prediction", "confidence"]
            )
            writer.writeheader()
            writer.writerows(test_examples)
        result["runs"][view] = {
            "vocab_size": len(vocabulary),
            "training": training,
            "test": test_metrics,
            "test_excluding_train_text_overlap": {
                "excluded_overlap_rows": len(test_dataset) - len(retained_indices),
                "retained_rows": len(retained_indices),
                "metrics": nonoverlap_metrics,
                "selection_used": False,
            },
            "predictions_file": str(error_path),
            "checkpoint": str(checkpoint),
        }

    output_root.mkdir(parents=True, exist_ok=True)
    result_path = output_root / "ablation_metrics.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["metrics_file"] = str(result_path)
    return result


def run_multiple_seeds(
    csv_paths: dict[str, str | Path], fasttext_path: str | Path,
    output_dir: str | Path, *, seeds: list[int], batch_size: int = 64,
    device: str = "cuda", acknowledge_existing_overlap: bool = False,
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    """Execute an explicitly requested seed list; preserve completed results on failure."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list with no duplicates")
    root = _require_outside_repository(output_dir, "experiment output directory")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    runs: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for seed in seeds:
        try:
            runs[str(seed)] = run_ablation(
                csv_paths, fasttext_path, root / f"seed_{seed}",
                batch_size=batch_size, seed=seed, device=device,
                acknowledge_existing_overlap=acknowledge_existing_overlap,
                config=config,
            )
        except Exception as exc:
            failures[str(seed)] = f"{type(exc).__name__}: {exc}"
            (root / f"seed_{seed}_failure.txt").write_text(failures[str(seed)], encoding="utf-8")

    summary: dict[str, Any] = {
        "seeds_requested": seeds, "runs_completed": list(runs), "failures": failures,
        "aggregate": {},
    }
    for view in ("E1", "E2"):
        metrics: dict[str, list[float]] = {key: [] for key in ("accuracy", "macro_f1")}
        for run in runs.values():
            if view in run.get("runs", {}):
                for key in metrics:
                    metrics[key].append(float(run["runs"][view]["test"][key]))
        summary["aggregate"][view] = {}
        for key, values in metrics.items():
            summary["aggregate"][view][key] = {
                "values": values,
                "mean": float(np.mean(values)) if values else None,
                "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None),
                "n": len(values),
            }
    summary_path = root / "multi_seed_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (root / "multi_seed_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "view", "accuracy", "macro_f1", "best_epoch", "best_dev_macro_f1"])
        for seed, result in runs.items():
            for view, values in result.get("runs", {}).items():
                writer.writerow([seed, view, values["test"]["accuracy"], values["test"]["macro_f1"], values["training"]["best_epoch"], values["training"]["best_dev_macro_f1"]])
    summary["summary_file"] = str(summary_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/train_segmented.csv")
    parser.add_argument("--dev", default="data/dev_segmented.csv")
    parser.add_argument("--test", default="data/test_segmented.csv")
    parser.add_argument("--fasttext", required=True, help="path to downloaded cc.vi.300.bin")
    parser.add_argument(
        "--output-dir",
        default=str(Path.home() / ".cache" / "viet-sentiment-bilstm"),
        help="model outputs (defaults outside the repository)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=None, help="single-seed compatibility option")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="run each requested seed")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--acknowledge-existing-overlap",
        action="store_true",
        help="run the original split unchanged after the group accepts its overlap",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate datasets, pretrained vectors, and E1/E2 setup without training",
    )
    args = parser.parse_args(argv)
    csv_paths = {"train": args.train, "dev": args.dev, "test": args.test}
    if args.preflight_only:
        result = run_ablation(
            csv_paths, args.fasttext, args.output_dir, batch_size=args.batch_size,
            seed=(args.seed if args.seed is not None else (args.seeds or [42])[0]),
            device=args.device, acknowledge_existing_overlap=args.acknowledge_existing_overlap,
            preflight_only=True,
        )
    elif args.seeds:
        result = run_multiple_seeds(
            csv_paths, args.fasttext, args.output_dir, seeds=args.seeds,
            batch_size=args.batch_size, device=args.device,
            acknowledge_existing_overlap=args.acknowledge_existing_overlap,
        )
    else:
        result = run_ablation(
            csv_paths, args.fasttext, args.output_dir, batch_size=args.batch_size,
            seed=(args.seed if args.seed is not None else 42), device=args.device,
            acknowledge_existing_overlap=args.acknowledge_existing_overlap,
        )
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

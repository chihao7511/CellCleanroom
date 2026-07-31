"""Evaluate precomputed embeddings with a lightweight linear probe."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .h5ad_sparse_pilot import mean_metrics, read_obs_field, write_group_label_counts


def evaluate_probe(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> dict[str, Any]:
    train_labels = sorted(set(train_y))
    eligible = np.array([label in train_labels for label in test_y], dtype=bool)
    if not np.any(eligible) or len(train_labels) < 2:
        return {
            "n_train": int(train_x.shape[0]),
            "n_test": int(test_x.shape[0]),
            "n_evaluated": 0,
            "accuracy": 0.0,
            "macro_accuracy": 0.0,
            "train_labels": len(train_labels),
            "test_labels_evaluated": 0,
        }

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_x)
    x_test = scaler.transform(test_x[eligible])
    y_test = test_y[eligible]
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=0,
    )
    model.fit(x_train, train_y)
    pred = model.predict(x_test)
    per_label_total: Counter[str] = Counter()
    per_label_correct: Counter[str] = Counter()
    for label, prediction in zip(y_test, pred):
        per_label_total[str(label)] += 1
        if label == prediction:
            per_label_correct[str(label)] += 1
    label_accuracies = [
        per_label_correct[label] / total
        for label, total in per_label_total.items()
        if total > 0
    ]
    return {
        "n_train": int(train_x.shape[0]),
        "n_test": int(test_x.shape[0]),
        "n_evaluated": int(len(y_test)),
        "accuracy": round(float(np.mean(pred == y_test)), 4),
        "macro_accuracy": round(sum(label_accuracies) / len(label_accuracies), 4),
        "train_labels": len(train_labels),
        "test_labels_evaluated": len(per_label_total),
    }


def random_split(features: np.ndarray, labels: np.ndarray, seed: str) -> dict[str, Any]:
    test_mask = np.zeros(features.shape[0], dtype=bool)
    for index in range(features.shape[0]):
        digest = sha256(f"{seed}:{index}".encode()).hexdigest()
        test_mask[index] = int(digest[:8], 16) / 0xFFFFFFFF < 0.2
    result = evaluate_probe(features[~test_mask], labels[~test_mask], features[test_mask], labels[test_mask])
    result["split"] = "random_cell"
    result["heldout_group"] = seed
    return result


def summarize_random(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = mean_metrics(results)
    summary.update(
        {
            "split": "random_cell",
            "heldout_group": "mean",
            "n_train": round(sum(int(result["n_train"]) for result in results) / len(results)),
            "n_test": round(sum(int(result["n_test"]) for result in results) / len(results)),
            "n_evaluated": round(sum(int(result["n_evaluated"]) for result in results) / len(results)),
            "train_labels": max(int(result["train_labels"]) for result in results),
            "test_labels_evaluated": max(int(result["test_labels_evaluated"]) for result in results),
            "accuracy_sd": round(float(np.std([result["accuracy"] for result in results], ddof=1)), 4)
            if len(results) > 1
            else 0.0,
            "macro_accuracy_sd": round(float(np.std([result["macro_accuracy"] for result in results], ddof=1)), 4)
            if len(results) > 1
            else 0.0,
        }
    )
    return summary


def group_heldout(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    split_name: str,
    min_test: int,
) -> list[dict[str, Any]]:
    results = []
    for group in sorted(set(groups)):
        test_mask = groups == group
        if int(test_mask.sum()) < min_test:
            continue
        result = evaluate_probe(features[~test_mask], labels[~test_mask], features[test_mask], labels[test_mask])
        result["split"] = split_name
        result["heldout_group"] = str(group)
        results.append(result)
    return results


def write_performance(path: Path, random_result: dict[str, Any], *groups: list[dict[str, Any]]) -> None:
    fieldnames = [
        "split",
        "heldout_group",
        "n_train",
        "n_test",
        "n_evaluated",
        "accuracy",
        "macro_accuracy",
        "train_labels",
        "test_labels_evaluated",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({key: random_result.get(key, "") for key in fieldnames})
        for group_results in groups:
            for result in group_results:
                writer.writerow({key: result.get(key, "") for key in fieldnames})


def run_linear_probe(
    embeddings_path: str | Path,
    metadata_h5ad: str | Path,
    out_dir: str | Path,
    label_field: str,
    random_repeats: int,
    min_test: int,
    normalize: bool,
) -> dict[str, Any]:
    embeddings_path = Path(embeddings_path)
    metadata_h5ad = Path(metadata_h5ad)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    features = np.load(embeddings_path).astype(np.float32)
    if normalize:
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features = features / np.maximum(norms, 1e-8)
    with h5py.File(metadata_h5ad, "r") as handle:
        labels = np.array(read_obs_field(handle, label_field), dtype=object)
        donors = np.array(read_obs_field(handle, "donor_id"), dtype=object)
        tissues = np.array(read_obs_field(handle, "tissue"), dtype=object)

    valid = np.array([label not in {"", "unknown", "nan"} for label in labels], dtype=bool)
    features = features[valid]
    labels = labels[valid]
    donors = donors[valid]
    tissues = tissues[valid]

    random_results = [random_split(features, labels, f"random-{repeat}") for repeat in range(max(random_repeats, 1))]
    random_result = summarize_random(random_results)
    donor_results = group_heldout(features, labels, donors, "donor_heldout", min_test=min_test)
    tissue_results = group_heldout(features, labels, tissues, "tissue_heldout", min_test=min_test)
    result = {
        "embeddings_path": str(embeddings_path),
        "metadata_h5ad": str(metadata_h5ad),
        "label_field": label_field,
        "random_repeats": random_repeats,
        "min_test": min_test,
        "normalize": normalize,
        "n_cells_used": int(features.shape[0]),
        "embedding_dim": int(features.shape[1]),
        "label_counts": dict(Counter(labels).most_common()),
        "donor_counts": dict(Counter(donors).most_common()),
        "tissue_counts": dict(Counter(tissues).most_common()),
        "random_split": random_result,
        "random_splits": random_results,
        "donor_heldout_mean": mean_metrics(donor_results),
        "tissue_heldout_mean": mean_metrics(tissue_results),
        "donor_heldout": donor_results,
        "tissue_heldout": tissue_results,
    }
    result["interpretation"] = {
        "random_minus_donor_accuracy": round(
            random_result["accuracy"] - result["donor_heldout_mean"]["accuracy"], 4
        ),
        "random_minus_tissue_accuracy": round(
            random_result["accuracy"] - result["tissue_heldout_mean"]["accuracy"], 4
        ),
    }
    (out_dir / "embedding_linear_probe_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_performance(out_dir / "split_performance.csv", random_result, donor_results, tissue_results)
    write_group_label_counts(out_dir / "group_label_counts.csv", labels, donors, tissues)
    print(f"Wrote embedding linear-probe outputs to {out_dir}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--metadata-h5ad", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label-field", default="cell_type")
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--min-test", type=int, default=250)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args(argv)
    run_linear_probe(
        args.embeddings,
        args.metadata_h5ad,
        args.out_dir,
        args.label_field,
        args.random_repeats,
        args.min_test,
        args.normalize,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

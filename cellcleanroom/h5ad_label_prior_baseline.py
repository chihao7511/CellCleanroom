"""Run label-prior baselines for H5AD split experiments."""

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

from .h5ad_sparse_pilot import read_obs_field


def run_label_prior_baseline(
    h5ad_path: str | Path,
    out_dir: str | Path,
    label_field: str,
    random_repeats: int = 10,
    min_test: int = 250,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5ad_path, "r") as handle:
        labels = np.array(read_obs_field(handle, label_field), dtype=object)
        donors = np.array(read_obs_field(handle, "donor_id"), dtype=object)
        tissues = np.array(read_obs_field(handle, "tissue"), dtype=object)

    valid = np.array([label not in {"", "unknown", "nan"} for label in labels], dtype=bool)
    labels = labels[valid]
    donors = donors[valid]
    tissues = tissues[valid]

    random_results = evaluate_random_repeats(labels, repeats=random_repeats)
    random_result = summarize_random(random_results)
    donor_results = evaluate_group(labels, donors, "donor_heldout", min_test=min_test)
    tissue_results = evaluate_group(labels, tissues, "tissue_heldout", min_test=min_test)

    result = {
        "h5ad_path": str(h5ad_path),
        "label_field": label_field,
        "random_repeats": random_repeats,
        "min_test": min_test,
        "n_cells_used": int(len(labels)),
        "label_counts": dict(Counter(labels).most_common()),
        "random_split": random_result,
        "random_splits": random_results,
        "donor_heldout": donor_results,
        "donor_heldout_mean": mean_metrics(donor_results),
        "tissue_heldout": tissue_results,
        "tissue_heldout_mean": mean_metrics(tissue_results),
        "interpretation": {
            "random_minus_donor_accuracy": round(
                float(random_result["accuracy"]) - float(mean_metrics(donor_results)["accuracy"]),
                4,
            ),
            "random_minus_tissue_accuracy": round(
                float(random_result["accuracy"]) - float(mean_metrics(tissue_results)["accuracy"]),
                4,
            ),
        },
    }
    (out_dir / "label_prior_baseline_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_rows(out_dir / "label_prior_split_performance.csv", random_result, donor_results, tissue_results)
    print(f"Wrote label-prior baseline to {out_dir}")
    return result


def evaluate_random(labels: np.ndarray, seed: str = "random-0") -> dict[str, Any]:
    test = np.zeros(len(labels), dtype=bool)
    for index in range(len(labels)):
        digest = sha256(f"{seed}:{index}".encode()).hexdigest()
        test[index] = int(digest[:8], 16) / 0xFFFFFFFF < 0.2
    return {
        "split": "random_cell",
        "heldout_group": seed,
        **evaluate_majority(labels[~test], labels[test]),
    }


def evaluate_random_repeats(labels: np.ndarray, repeats: int) -> list[dict[str, Any]]:
    return [evaluate_random(labels, seed=f"random-{repeat}") for repeat in range(max(repeats, 1))]


def summarize_random(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = mean_metrics(rows)
    summary.update(
        {
            "split": "random_cell",
            "heldout_group": "mean",
            "n_train": round(sum(int(row["n_train"]) for row in rows) / len(rows)),
            "n_test": round(sum(int(row["n_test"]) for row in rows) / len(rows)),
            "n_evaluated": round(sum(int(row["n_evaluated"]) for row in rows) / len(rows)),
            "train_labels": max(int(row["train_labels"]) for row in rows),
            "test_labels_evaluated": max(int(row["test_labels_evaluated"]) for row in rows),
            "majority_label": Counter(row["majority_label"] for row in rows).most_common(1)[0][0],
            "accuracy_sd": round(float(np.std([row["accuracy"] for row in rows], ddof=1)), 4)
            if len(rows) > 1
            else 0.0,
            "macro_accuracy_sd": round(
                float(np.std([row["macro_accuracy"] for row in rows], ddof=1)), 4
            )
            if len(rows) > 1
            else 0.0,
        }
    )
    return summary


def evaluate_group(labels: np.ndarray, groups: np.ndarray, split: str, min_test: int) -> list[dict[str, Any]]:
    rows = []
    for group in sorted(set(groups)):
        test = groups == group
        if int(test.sum()) < min_test:
            continue
        rows.append({"split": split, "heldout_group": str(group), **evaluate_majority(labels[~test], labels[test])})
    return rows


def evaluate_majority(train_y: np.ndarray, test_y: np.ndarray) -> dict[str, Any]:
    train_counts = Counter(train_y)
    if not train_counts:
        return {"n_train": 0, "n_test": len(test_y), "n_evaluated": 0, "accuracy": 0.0, "macro_accuracy": 0.0}
    majority_label = train_counts.most_common(1)[0][0]
    per_label_total: Counter[str] = Counter()
    per_label_correct: Counter[str] = Counter()
    correct = 0
    for label in test_y:
        per_label_total[str(label)] += 1
        if label == majority_label:
            correct += 1
            per_label_correct[str(label)] += 1
    label_accuracies = [
        per_label_correct[label] / total for label, total in per_label_total.items() if total > 0
    ]
    return {
        "n_train": int(len(train_y)),
        "n_test": int(len(test_y)),
        "n_evaluated": int(len(test_y)),
        "accuracy": round(correct / len(test_y), 4) if len(test_y) else 0.0,
        "macro_accuracy": round(sum(label_accuracies) / len(label_accuracies), 4) if label_accuracies else 0.0,
        "majority_label": str(majority_label),
        "train_labels": len(train_counts),
        "test_labels_evaluated": len(per_label_total),
    }


def mean_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"accuracy": 0.0, "macro_accuracy": 0.0, "folds": 0}
    return {
        "accuracy": round(sum(float(row["accuracy"]) for row in rows) / len(rows), 4),
        "macro_accuracy": round(sum(float(row["macro_accuracy"]) for row in rows) / len(rows), 4),
        "folds": len(rows),
    }


def write_rows(path: Path, random_result: dict[str, Any], donor_results: list[dict[str, Any]], tissue_results: list[dict[str, Any]]) -> None:
    fieldnames = [
        "split",
        "heldout_group",
        "n_train",
        "n_test",
        "n_evaluated",
        "accuracy",
        "macro_accuracy",
        "majority_label",
        "train_labels",
        "test_labels_evaluated",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in [random_result, *donor_results, *tissue_results]:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label-field", default="cell_type")
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--min-test", type=int, default=250)
    args = parser.parse_args(argv)
    run_label_prior_baseline(
        args.h5ad,
        args.out_dir,
        args.label_field,
        random_repeats=args.random_repeats,
        min_test=args.min_test,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

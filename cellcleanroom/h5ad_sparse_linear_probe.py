"""Run a linear-probe consequence pilot on sparse H5AD expression features."""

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
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .h5ad_sparse_pilot import (
    mean_metrics,
    read_obs_field,
    read_var_names,
    write_group_label_counts,
)


def select_top_variable_genes_from_training(
    matrix: csr_matrix,
    train_mask: np.ndarray,
    top_genes: int,
) -> np.ndarray:
    train = matrix[train_mask]
    means = np.asarray(train.mean(axis=0)).ravel()
    mean_squares = np.asarray(train.power(2).mean(axis=0)).ravel()
    variances = mean_squares - means * means
    return np.argsort(variances)[-top_genes:][::-1].astype(np.int32)


def materialize_fold_features(
    matrix: csr_matrix,
    selected: np.ndarray,
    row_totals: np.ndarray,
) -> np.ndarray:
    features = matrix[:, selected].astype(np.float32).tocsr(copy=True)
    scales = np.divide(
        10_000.0,
        row_totals,
        out=np.zeros_like(row_totals, dtype=np.float64),
        where=row_totals > 0,
    )
    features = features.multiply(scales[:, None]).tocsr()
    features.data = np.log1p(features.data)
    return features.toarray()


def evaluate_train_selected_split(
    matrix: csr_matrix,
    labels: np.ndarray,
    test_mask: np.ndarray,
    top_genes: int,
    row_totals: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    train_mask = ~test_mask
    selected = select_top_variable_genes_from_training(matrix, train_mask, top_genes)
    features = materialize_fold_features(matrix, selected, row_totals)
    result = evaluate_probe(
        features[train_mask],
        labels[train_mask],
        features[test_mask],
        labels[test_mask],
    )
    selected_names = [feature_names[int(index)] for index in selected]
    result["selected_gene_count"] = len(selected_names)
    result["selected_genes_sha256"] = sha256("\n".join(selected_names).encode()).hexdigest()
    result["selected_genes"] = selected_names[:100]
    return result


def evaluate_probe(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> dict[str, Any]:
    train_labels = sorted(set(train_y))
    eligible = np.array([label in train_labels for label in test_y], dtype=bool)
    if len(train_labels) < 2 or not np.any(eligible):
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
        "macro_accuracy": round(sum(label_accuracies) / len(label_accuracies), 4) if label_accuracies else 0.0,
        "train_labels": len(train_labels),
        "test_labels_evaluated": len(per_label_total),
    }


def random_split(
    matrix: csr_matrix,
    labels: np.ndarray,
    seed: str,
    top_genes: int,
    row_totals: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    test_mask = np.zeros(matrix.shape[0], dtype=bool)
    for index in range(matrix.shape[0]):
        digest = sha256(f"{seed}:{index}".encode()).hexdigest()
        test_mask[index] = int(digest[:8], 16) / 0xFFFFFFFF < 0.2
    result = evaluate_train_selected_split(
        matrix,
        labels,
        test_mask,
        top_genes,
        row_totals,
        feature_names,
    )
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
    matrix: csr_matrix,
    labels: np.ndarray,
    groups: np.ndarray,
    split_name: str,
    min_test: int,
    top_genes: int,
    row_totals: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    results = []
    for group in sorted(set(groups)):
        test_mask = groups == group
        if int(test_mask.sum()) < min_test:
            continue
        result = evaluate_train_selected_split(
            matrix,
            labels,
            test_mask,
            top_genes,
            row_totals,
            feature_names,
        )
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


def run_h5ad_linear_probe(
    h5ad_path: str | Path,
    out_dir: str | Path,
    label_field: str,
    top_genes: int,
    matrix_path: str,
    random_repeats: int,
    min_test: int,
) -> dict[str, Any]:
    h5ad_path = Path(h5ad_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5ad_path, "r") as handle:
        labels_raw = read_obs_field(handle, label_field)
        donors_raw = read_obs_field(handle, "donor_id")
        tissues_raw = read_obs_field(handle, "tissue")
        matrix_group = handle[matrix_path]
        shape = tuple(int(value) for value in matrix_group.attrs["shape"])
        matrix = csr_matrix(
            (
                matrix_group["data"][:],
                matrix_group["indices"][:],
                matrix_group["indptr"][:],
            ),
            shape=shape,
        )
        feature_names = read_var_names(handle, list(range(shape[1])))

    labels = np.array(labels_raw, dtype=object)
    donors = np.array(donors_raw, dtype=object)
    tissues = np.array(tissues_raw, dtype=object)
    valid = np.array([label not in {"", "unknown", "nan"} for label in labels], dtype=bool)
    matrix = matrix[valid]
    labels = labels[valid]
    donors = donors[valid]
    tissues = tissues[valid]
    row_totals = np.asarray(matrix.sum(axis=1)).ravel()

    random_results = [
        random_split(
            matrix,
            labels,
            f"random-{repeat}",
            top_genes,
            row_totals,
            feature_names,
        )
        for repeat in range(max(random_repeats, 1))
    ]
    random_result = summarize_random(random_results)
    donor_results = group_heldout(
        matrix,
        labels,
        donors,
        "donor_heldout",
        min_test=min_test,
        top_genes=top_genes,
        row_totals=row_totals,
        feature_names=feature_names,
    )
    tissue_results = group_heldout(
        matrix,
        labels,
        tissues,
        "tissue_heldout",
        min_test=min_test,
        top_genes=top_genes,
        row_totals=row_totals,
        feature_names=feature_names,
    )
    result = {
        "h5ad_path": str(h5ad_path),
        "matrix_path": matrix_path,
        "label_field": label_field,
        "top_genes": top_genes,
        "random_repeats": random_repeats,
        "min_test": min_test,
        "feature_selection_scope": "training cells within each evaluated split",
        "n_cells_total": shape[0],
        "n_features_total": shape[1],
        "n_cells_used": int(matrix.shape[0]),
        "selected_genes": random_results[0]["selected_genes"],
        "label_counts": dict(Counter(labels).most_common()),
        "donor_counts": dict(Counter(donors).most_common()),
        "tissue_counts": dict(Counter(tissues).most_common()),
        "random_split": random_result,
        "random_splits": random_results,
        "donor_heldout_mean": mean_metrics(donor_results),
        "tissue_heldout_mean": mean_metrics(tissue_results),
        "donor_heldout": donor_results,
        "tissue_heldout": tissue_results,
        "interpretation": {
            "random_minus_donor_accuracy": round(
                random_result["accuracy"] - mean_metrics(donor_results)["accuracy"],
                4,
            ),
            "random_minus_tissue_accuracy": round(
                random_result["accuracy"] - mean_metrics(tissue_results)["accuracy"],
                4,
            ),
        },
    }
    (out_dir / "h5ad_linear_probe_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_performance(out_dir / "split_performance.csv", random_result, donor_results, tissue_results)
    write_group_label_counts(out_dir / "group_label_counts.csv", labels, donors, tissues)
    print(f"Wrote sparse H5AD linear-probe outputs to {out_dir}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label-field", default="cell_type")
    parser.add_argument("--top-genes", type=int, default=1000)
    parser.add_argument("--matrix-path", default="X")
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--min-test", type=int, default=250)
    args = parser.parse_args(argv)
    run_h5ad_linear_probe(
        args.h5ad,
        args.out_dir,
        args.label_field,
        args.top_genes,
        args.matrix_path,
        args.random_repeats,
        args.min_test,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

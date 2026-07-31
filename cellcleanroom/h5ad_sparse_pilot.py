"""Run a lightweight sparse-H5AD consequence pilot."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def run_h5ad_pilot(
    h5ad_path: str | Path,
    out_dir: str | Path,
    label_field: str,
    top_genes: int = 500,
    matrix_path: str = "X",
    random_repeats: int = 1,
) -> dict[str, Any]:
    """Run nearest-centroid random/donor/tissue split analyses on a CSR H5AD."""

    h5ad_path = Path(h5ad_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5ad_path, "r") as handle:
        obs = {
            "label": read_obs_field(handle, label_field),
            "donor_id": read_obs_field(handle, "donor_id"),
            "tissue": read_obs_field(handle, "tissue"),
            "cell_type": read_obs_field(handle, "cell_type") if label_field != "cell_type" else None,
        }
        matrix = handle[matrix_path]
        shape = tuple(int(value) for value in matrix.attrs["shape"])
        selected = select_top_variable_genes(matrix, shape, top_genes)
        features = materialize_selected_features(matrix, shape, selected["indices"])
        feature_names = read_var_names(handle, selected["indices"])

    valid_mask = np.array([label not in {"", "unknown", "nan"} for label in obs["label"]], dtype=bool)
    features = features[valid_mask]
    labels = np.array(obs["label"], dtype=object)[valid_mask]
    donors = np.array(obs["donor_id"], dtype=object)[valid_mask]
    tissues = np.array(obs["tissue"], dtype=object)[valid_mask]

    random_results = evaluate_random_splits(features, labels, repeats=random_repeats)
    random_result = summarize_split_results(random_results, split_name="random_cell")
    donor_results = evaluate_group_heldout(features, labels, donors, "donor_heldout", min_test=250)
    tissue_results = evaluate_group_heldout(features, labels, tissues, "tissue_heldout", min_test=250)

    result = {
        "h5ad_path": str(h5ad_path),
        "matrix_path": matrix_path,
        "label_field": label_field,
        "top_genes": top_genes,
        "random_repeats": random_repeats,
        "n_cells_total": shape[0],
        "n_features_total": shape[1],
        "n_cells_used": int(features.shape[0]),
        "selected_genes": feature_names[:100],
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
    result["interpretation"] = interpret_result(result)

    (out_dir / "h5ad_sparse_pilot_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_performance(out_dir / "split_performance.csv", random_result, donor_results, tissue_results)
    write_repeated_performance(out_dir / "random_split_repeats.csv", random_results)
    write_group_label_counts(out_dir / "group_label_counts.csv", labels, donors, tissues)
    print(f"Wrote sparse H5AD pilot outputs to {out_dir}")
    return result


def read_obs_field(handle: h5py.File, field: str) -> list[str]:
    obj = handle["obs"][field]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        categories = [_decode(value) for value in obj["categories"][:]]
        codes = obj["codes"][:]
        return [categories[int(code)] if int(code) >= 0 else "" for code in codes]
    values = obj[:]
    return [_decode(value) for value in values]


def read_var_names(handle: h5py.File, indices: list[int]) -> list[str]:
    var = handle["var"]
    key = "gene_symbols" if "gene_symbols" in var else "feature_name" if "feature_name" in var else "_index"
    values = _read_frame_column(var[key])
    names = [values[index] for index in indices]
    return names


def select_top_variable_genes(matrix: h5py.Group, shape: tuple[int, int], top_genes: int) -> dict[str, Any]:
    n_cells, n_genes = shape
    data = matrix["data"]
    indices = matrix["indices"]
    indptr = matrix["indptr"][:]
    sums = np.zeros(n_genes, dtype=np.float64)
    sumsqs = np.zeros(n_genes, dtype=np.float64)

    for start_row in range(0, n_cells, 512):
        end_row = min(start_row + 512, n_cells)
        start = int(indptr[start_row])
        end = int(indptr[end_row])
        chunk_indices = indices[start:end]
        chunk_data = data[start:end].astype(np.float64)
        sums += np.bincount(chunk_indices, weights=chunk_data, minlength=n_genes)
        sumsqs += np.bincount(chunk_indices, weights=chunk_data * chunk_data, minlength=n_genes)

    means = sums / max(n_cells, 1)
    variances = sumsqs / max(n_cells, 1) - means * means
    selected = np.argsort(variances)[-top_genes:][::-1].astype(int).tolist()
    return {"indices": selected}


def materialize_selected_features(
    matrix: h5py.Group,
    shape: tuple[int, int],
    selected_indices: list[int],
) -> np.ndarray:
    n_cells, n_genes = shape
    data = matrix["data"]
    indices = matrix["indices"]
    indptr = matrix["indptr"][:]
    selected_map = np.full(n_genes, -1, dtype=np.int32)
    selected_map[np.array(selected_indices, dtype=np.int32)] = np.arange(len(selected_indices), dtype=np.int32)
    features = np.zeros((n_cells, len(selected_indices)), dtype=np.float32)

    for row in range(n_cells):
        start = int(indptr[row])
        end = int(indptr[row + 1])
        row_indices = indices[start:end]
        row_data = data[start:end].astype(np.float32)
        total = float(row_data.sum())
        if total <= 0:
            continue
        positions = selected_map[row_indices]
        mask = positions >= 0
        if np.any(mask):
            features[row, positions[mask]] = np.log1p(row_data[mask] * (10000.0 / total))
    return features


def evaluate_random_splits(features: np.ndarray, labels: np.ndarray, repeats: int) -> list[dict[str, Any]]:
    return [evaluate_random_split(features, labels, seed=f"random-{repeat}") for repeat in range(max(repeats, 1))]


def evaluate_random_split(features: np.ndarray, labels: np.ndarray, seed: str = "random-0") -> dict[str, Any]:
    test_mask = np.zeros(features.shape[0], dtype=bool)
    for index in range(features.shape[0]):
        digest = sha256(f"{seed}:{index}".encode()).hexdigest()
        test_mask[index] = int(digest[:8], 16) / 0xFFFFFFFF < 0.2
    return {
        "split": "random_cell",
        "heldout_group": seed,
        **evaluate_nearest_centroid(features[~test_mask], labels[~test_mask], features[test_mask], labels[test_mask]),
    }


def evaluate_group_heldout(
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
        result = evaluate_nearest_centroid(features[~test_mask], labels[~test_mask], features[test_mask], labels[test_mask])
        result["split"] = split_name
        result["heldout_group"] = str(group)
        results.append(result)
    return results


def evaluate_nearest_centroid(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
) -> dict[str, Any]:
    labels = sorted(set(train_y))
    centroids = {}
    for label in labels:
        mask = train_y == label
        centroids[label] = train_x[mask].mean(axis=0)
    correct = 0
    evaluated = 0
    per_label_total: Counter[str] = Counter()
    per_label_correct: Counter[str] = Counter()
    centroid_labels = list(centroids)
    centroid_matrix = np.vstack([centroids[label] for label in centroid_labels]).astype(np.float32)

    for start in range(0, test_x.shape[0], 1024):
        end = min(start + 1024, test_x.shape[0])
        batch = test_x[start:end]
        true = test_y[start:end]
        eligible = np.array([label in centroids for label in true], dtype=bool)
        if not np.any(eligible):
            continue
        batch = batch[eligible]
        true = true[eligible]
        distances = ((batch[:, None, :] - centroid_matrix[None, :, :]) ** 2).sum(axis=2)
        pred = np.array([centroid_labels[index] for index in distances.argmin(axis=1)], dtype=object)
        evaluated += len(true)
        correct += int((pred == true).sum())
        for label, prediction in zip(true, pred):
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
        "n_evaluated": int(evaluated),
        "accuracy": round(correct / evaluated, 4) if evaluated else 0.0,
        "macro_accuracy": round(sum(label_accuracies) / len(label_accuracies), 4) if label_accuracies else 0.0,
        "train_labels": len(labels),
        "test_labels_evaluated": len(per_label_total),
    }


def mean_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {"accuracy": 0.0, "macro_accuracy": 0.0, "folds": 0}
    return {
        "accuracy": round(sum(float(result["accuracy"]) for result in results) / len(results), 4),
        "macro_accuracy": round(sum(float(result["macro_accuracy"]) for result in results) / len(results), 4),
        "folds": len(results),
    }


def summarize_split_results(results: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
    summary = mean_metrics(results)
    summary.update({
        "split": split_name,
        "heldout_group": "mean",
        "n_train": round(sum(int(result["n_train"]) for result in results) / len(results)),
        "n_test": round(sum(int(result["n_test"]) for result in results) / len(results)),
        "n_evaluated": round(sum(int(result["n_evaluated"]) for result in results) / len(results)),
        "train_labels": round(sum(int(result["train_labels"]) for result in results) / len(results)),
        "test_labels_evaluated": round(sum(int(result["test_labels_evaluated"]) for result in results) / len(results)),
        "accuracy_sd": _sd([float(result["accuracy"]) for result in results]),
        "macro_accuracy_sd": _sd([float(result["macro_accuracy"]) for result in results]),
    })
    return summary


def _sd(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return round(float(np.sqrt(variance)), 4)


def interpret_result(result: dict[str, Any]) -> dict[str, Any]:
    random_accuracy = float(result["random_split"]["accuracy"])
    donor_accuracy = float(result["donor_heldout_mean"]["accuracy"])
    tissue_accuracy = float(result["tissue_heldout_mean"]["accuracy"])
    return {
        "random_minus_donor_accuracy": round(random_accuracy - donor_accuracy, 4),
        "random_minus_tissue_accuracy": round(random_accuracy - tissue_accuracy, 4),
        "takeaway": "Tissue-heldout evaluation is substantially harder than random cell splitting."
        if random_accuracy - tissue_accuracy >= 0.05
        else "This pilot shows modest split sensitivity with the current baseline.",
    }


def write_performance(
    path: Path,
    random_result: dict[str, Any],
    donor_results: list[dict[str, Any]],
    tissue_results: list[dict[str, Any]],
) -> None:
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
        for row in [random_result, *donor_results, *tissue_results]:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_repeated_performance(path: Path, random_results: list[dict[str, Any]]) -> None:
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
        for row in random_results:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_group_label_counts(path: Path, labels: np.ndarray, donors: np.ndarray, tissues: np.ndarray) -> None:
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for label, donor, tissue in zip(labels, donors, tissues):
        counts[(str(donor), str(tissue), str(label))] += 1
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["donor_id", "tissue", "label", "cells"])
        for (donor, tissue, label), count in sorted(counts.items()):
            writer.writerow([donor, tissue, label, count])


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _read_frame_column(obj: h5py.Dataset | h5py.Group) -> list[str]:
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        categories = [_decode(value) for value in obj["categories"][:]]
        return [categories[int(code)] if int(code) >= 0 else "" for code in obj["codes"][:]]
    return [_decode(value) for value in obj[:]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label-field", default="Manually_curated_celltype")
    parser.add_argument("--top-genes", type=int, default=500)
    parser.add_argument("--matrix-path", default="X")
    parser.add_argument("--random-repeats", type=int, default=1)
    args = parser.parse_args(argv)

    run_h5ad_pilot(
        args.h5ad,
        args.out_dir,
        args.label_field,
        args.top_genes,
        args.matrix_path,
        random_repeats=args.random_repeats,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

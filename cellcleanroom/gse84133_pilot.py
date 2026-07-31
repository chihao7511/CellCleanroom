"""Run a lightweight GSE84133 consequence pilot with no ML dependencies."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import tarfile
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Iterable, TextIO


def run_pilot(tar_path: str | Path, out_dir: str | Path, top_genes: int = 500) -> dict[str, object]:
    """Run feature selection and nearest-centroid splits on GSE84133 human cells."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = Path(tar_path)

    summary = summarize_tar(tar_path)
    selected = select_top_genes(tar_path, species_prefix="human", top_genes=top_genes)
    cells = load_selected_cells(tar_path, selected["indices"], species_prefix="human")

    random_result = evaluate_random_split(cells)
    donor_results = evaluate_donor_heldout(cells)
    donor_mean = _mean_metrics(donor_results)

    result = {
        "tar_path": str(tar_path),
        "top_genes": top_genes,
        "summary": summary,
        "selected_genes": selected["genes"][:50],
        "random_split": random_result,
        "donor_heldout_mean": donor_mean,
        "donor_heldout": donor_results,
        "interpretation": _interpret(random_result, donor_mean),
    }

    (out_dir / "gse84133_pilot_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_split_results(out_dir / "split_performance.csv", random_result, donor_results)
    _write_cell_summary(out_dir / "cell_summary.csv", cells)
    print(f"Wrote GSE84133 pilot outputs to {out_dir}")
    return result


def summarize_tar(tar_path: str | Path) -> dict[str, object]:
    sample_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    species_counts: Counter[str] = Counter()
    gene_count = 0
    with tarfile.open(tar_path) as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".csv.gz"):
                continue
            sample = _sample_from_member(member.name)
            species = _species_from_sample(sample)
            with _open_member_text(archive, member) as handle:
                reader = csv.reader(handle)
                header = next(reader)
                gene_count = max(gene_count, len(header) - 3)
                for row in reader:
                    if len(row) < 4:
                        continue
                    sample_counts[sample] += 1
                    species_counts[species] += 1
                    label_counts[row[2] or "unknown"] += 1
    return {
        "gene_count": gene_count,
        "sample_counts": dict(sorted(sample_counts.items())),
        "species_counts": dict(sorted(species_counts.items())),
        "label_counts": dict(label_counts.most_common()),
    }


def select_top_genes(tar_path: str | Path, species_prefix: str, top_genes: int) -> dict[str, object]:
    gene_names: list[str] = []
    sums: list[float] = []
    sumsqs: list[float] = []
    n_cells = 0

    for _sample, _cell_id, _label, _barcode, header, values in _iter_rows(tar_path, species_prefix):
        if not gene_names:
            gene_names = header[3:]
            sums = [0.0] * len(gene_names)
            sumsqs = [0.0] * len(gene_names)
        n_cells += 1
        for index, text in enumerate(values):
            value = float(text or 0.0)
            sums[index] += value
            sumsqs[index] += value * value

    variances = []
    for index, total in enumerate(sums):
        mean = total / max(n_cells, 1)
        variance = sumsqs[index] / max(n_cells, 1) - mean * mean
        variances.append((variance, index))

    indices = [index for _variance, index in sorted(variances, reverse=True)[:top_genes]]
    return {
        "indices": indices,
        "genes": [gene_names[index] for index in indices],
        "n_cells": n_cells,
    }


def load_selected_cells(
    tar_path: str | Path,
    indices: list[int],
    species_prefix: str,
) -> list[dict[str, object]]:
    cells = []
    index_set = set(indices)
    ordered_indices = list(indices)
    for sample, cell_id, label, barcode, _header, values in _iter_rows(tar_path, species_prefix):
        total = sum(float(value or 0.0) for value in values)
        scale = 10000.0 / total if total else 0.0
        selected_by_index = {
            index: math.log1p(float(values[index] or 0.0) * scale)
            for index in index_set
        }
        vector = [selected_by_index[index] for index in ordered_indices]
        cells.append({
            "cell_id": cell_id,
            "barcode": barcode,
            "sample": sample,
            "label": label or "unknown",
            "vector": vector,
        })
    return cells


def evaluate_random_split(cells: list[dict[str, object]]) -> dict[str, object]:
    train = []
    test = []
    for cell in cells:
        digest = sha256(str(cell["cell_id"]).encode()).hexdigest()
        value = int(digest[:8], 16) / 0xFFFFFFFF
        (test if value < 0.2 else train).append(cell)
    return {"split": "random_cell", **evaluate_nearest_centroid(train, test)}


def evaluate_donor_heldout(cells: list[dict[str, object]]) -> list[dict[str, object]]:
    results = []
    samples = sorted({str(cell["sample"]) for cell in cells})
    for heldout in samples:
        train = [cell for cell in cells if cell["sample"] != heldout]
        test = [cell for cell in cells if cell["sample"] == heldout]
        result = evaluate_nearest_centroid(train, test)
        result["split"] = "donor_heldout"
        result["heldout_sample"] = heldout
        results.append(result)
    return results


def evaluate_nearest_centroid(
    train: list[dict[str, object]],
    test: list[dict[str, object]],
) -> dict[str, object]:
    centroids = _fit_centroids(train)
    correct = 0
    evaluated = 0
    per_label_total: Counter[str] = Counter()
    per_label_correct: Counter[str] = Counter()

    for cell in test:
        label = str(cell["label"])
        if label not in centroids:
            continue
        prediction = _predict_centroid(cell["vector"], centroids)  # type: ignore[arg-type]
        evaluated += 1
        per_label_total[label] += 1
        if prediction == label:
            correct += 1
            per_label_correct[label] += 1

    label_accuracies = [
        per_label_correct[label] / total
        for label, total in per_label_total.items()
        if total > 0
    ]
    return {
        "n_train": len(train),
        "n_test": len(test),
        "n_evaluated": evaluated,
        "accuracy": round(correct / evaluated, 4) if evaluated else 0.0,
        "macro_accuracy": round(sum(label_accuracies) / len(label_accuracies), 4) if label_accuracies else 0.0,
        "train_labels": len(centroids),
        "test_labels_evaluated": len(per_label_total),
    }


def _fit_centroids(cells: list[dict[str, object]]) -> dict[str, list[float]]:
    sums: dict[str, list[float]] = {}
    counts: Counter[str] = Counter()
    for cell in cells:
        label = str(cell["label"])
        vector = cell["vector"]  # type: ignore[assignment]
        if label not in sums:
            sums[label] = [0.0] * len(vector)
        counts[label] += 1
        for index, value in enumerate(vector):
            sums[label][index] += float(value)
    return {
        label: [value / counts[label] for value in values]
        for label, values in sums.items()
        if counts[label] > 0
    }


def _predict_centroid(vector: list[float], centroids: dict[str, list[float]]) -> str:
    best_label = ""
    best_distance = float("inf")
    for label, centroid in centroids.items():
        distance = sum((value - centroid[index]) ** 2 for index, value in enumerate(vector))
        if distance < best_distance:
            best_distance = distance
            best_label = label
    return best_label


def _iter_rows(
    tar_path: str | Path,
    species_prefix: str,
) -> Iterable[tuple[str, str, str, str, list[str], list[str]]]:
    with tarfile.open(tar_path) as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".csv.gz"):
                continue
            sample = _sample_from_member(member.name)
            if not sample.startswith(species_prefix):
                continue
            with _open_member_text(archive, member) as handle:
                reader = csv.reader(handle)
                header = next(reader)
                for row in reader:
                    if len(row) < 4:
                        continue
                    yield sample, row[0], row[2], row[1], header, row[3:]


def _open_member_text(archive: tarfile.TarFile, member: tarfile.TarInfo) -> TextIO:
    binary = archive.extractfile(member)
    if binary is None:
        raise FileNotFoundError(member.name)
    return gzip.open(binary, mode="rt", newline="")


def _sample_from_member(name: str) -> str:
    parts = name.split("_")
    return parts[1] if len(parts) > 1 else parts[0]


def _species_from_sample(sample: str) -> str:
    if sample.startswith("human"):
        return "human"
    if sample.startswith("mouse"):
        return "mouse"
    return "unknown"


def _mean_metrics(results: list[dict[str, object]]) -> dict[str, object]:
    if not results:
        return {"accuracy": 0.0, "macro_accuracy": 0.0}
    return {
        "accuracy": round(sum(float(result["accuracy"]) for result in results) / len(results), 4),
        "macro_accuracy": round(sum(float(result["macro_accuracy"]) for result in results) / len(results), 4),
        "folds": len(results),
    }


def _interpret(random_result: dict[str, object], donor_mean: dict[str, object]) -> dict[str, object]:
    random_accuracy = float(random_result["accuracy"])
    donor_accuracy = float(donor_mean["accuracy"])
    return {
        "accuracy_delta_random_minus_donor": round(random_accuracy - donor_accuracy, 4),
        "takeaway": "Random cell splits are optimistic relative to donor-heldout splits."
        if random_accuracy > donor_accuracy
        else "This pilot did not show random-split optimism with the current baseline.",
    }


def _write_split_results(
    path: Path,
    random_result: dict[str, object],
    donor_results: list[dict[str, object]],
) -> None:
    fieldnames = [
        "split",
        "heldout_sample",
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
        writer.writerow({field: random_result.get(field, "") for field in fieldnames})
        for result in donor_results:
            writer.writerow({field: result.get(field, "") for field in fieldnames})


def _write_cell_summary(path: Path, cells: list[dict[str, object]]) -> None:
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for cell in cells:
        counts[(str(cell["sample"]), str(cell["label"]))] += 1
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample", "label", "cells"])
        for (sample, label), count in sorted(counts.items()):
            writer.writerow([sample, label, count])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar", default="outputs/gse84133_pilot/GSE84133_RAW.tar")
    parser.add_argument("--out-dir", default="outputs/gse84133_pilot")
    parser.add_argument("--top-genes", type=int, default=500)
    args = parser.parse_args(argv)

    run_pilot(args.tar, args.out_dir, top_genes=args.top_genes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

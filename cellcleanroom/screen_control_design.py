"""Screen candidate control datasets before expensive model inference."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .h5ad_sparse_pilot import read_obs_field


def screen_assets(asset_csv: str | Path, out_csv: str | Path, out_json: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(asset_csv).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(score_asset(row))
    rows.sort(key=lambda row: (-float(row["design_score"]), float(row["asset_filesize_mb"] or 0)))
    write_rows(Path(out_csv), rows)
    Path(out_json).write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(rows)} asset-screen rows to {out_csv}")
    return rows


def score_asset(row: dict[str, str]) -> dict[str, Any]:
    n_donors = as_int(row.get("n_donors"))
    n_tissues = as_int(row.get("n_tissues"))
    n_cell_types = as_int(row.get("n_cell_types"))
    cells = as_int(row.get("cell_count"))
    mb = as_float(row.get("asset_filesize_mb"))
    disease = (row.get("disease") or "").lower()
    title = (row.get("dataset_title") or row.get("study_title") or "").lower()
    assay = (row.get("assays") or "").lower()

    score = 0.0
    score += min(n_donors, 20) * 2.0
    score += min(n_tissues, 8) * 4.0
    score += min(n_cell_types, 12) * 3.0
    if 5_000 <= cells <= 80_000:
        score += 12
    if n_tissues >= 2 and n_donors >= 5 and n_cell_types >= 5:
        score += 20
    if n_tissues >= 3 and n_donors >= 8 and n_cell_types >= 5:
        score += 10
    if "normal" in disease and not any(term in disease for term in ["cancer", "carcinoma", "dementia", "alzheimer"]):
        score += 8
    if any(term in assay for term in ["visium", "slide-seq", "spatial"]):
        score -= 20
    if any(term in title for term in ["umap", "supercluster", "class"]):
        score -= 8
    if n_cell_types <= 2:
        score -= 25
    if n_tissues <= 1:
        score -= 20
    if n_donors <= 3:
        score -= 15
    if mb > 300:
        score -= min((mb - 300) / 20, 25)

    decision = "download_candidate"
    if n_tissues < 2 or n_donors < 4 or n_cell_types < 4:
        decision = "reject_metadata_design"
    elif score < 45:
        decision = "weak_metadata_design"
    return {
        **row,
        "cell_count": cells,
        "n_donors": n_donors,
        "n_tissues": n_tissues,
        "n_cell_types": n_cell_types,
        "asset_filesize_mb": mb,
        "design_score": round(score, 2),
        "decision": decision,
    }


def screen_h5ad(
    h5ad_path: str | Path,
    out_dir: str | Path,
    label_field: str,
    min_group_cells: int,
    min_labels_per_group: int,
) -> dict[str, Any]:
    h5ad_path = Path(h5ad_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5ad_path, "r") as handle:
        labels = np.array(read_obs_field(handle, label_field), dtype=object)
        donors = np.array(read_obs_field(handle, "donor_id"), dtype=object)
        tissues = np.array(read_obs_field(handle, "tissue"), dtype=object)
        shape = tuple(int(value) for value in handle["X"].attrs["shape"])

    valid = np.array([label not in {"", "unknown", "nan"} for label in labels], dtype=bool)
    labels = labels[valid]
    donors = donors[valid]
    tissues = tissues[valid]
    tissue_counts = Counter(tissues)
    donor_counts = Counter(donors)
    label_counts = Counter(labels)
    major_tissues = [tissue for tissue, count in tissue_counts.items() if count >= min_group_cells]
    major_donors = [donor for donor, count in donor_counts.items() if count >= min_group_cells]

    label_by_tissue = nested_counts(tissues, labels)
    donor_by_tissue = nested_counts(tissues, donors)
    tissue_by_label = nested_counts(labels, tissues)
    labels_in_major_tissues = {
        str(label): sum(1 for tissue in major_tissues if label_by_tissue[tissue].get(label, 0) > 0)
        for label in label_counts
    }
    shared_labels = [
        label
        for label, coverage in labels_in_major_tissues.items()
        if coverage >= min(2, len(major_tissues))
    ]
    group_quality = []
    for tissue in sorted(major_tissues):
        labels_here = label_by_tissue[tissue]
        donors_here = donor_by_tissue[tissue]
        group_quality.append(
            {
                "tissue": str(tissue),
                "n_cells": int(tissue_counts[tissue]),
                "n_labels": len(labels_here),
                "n_donors": len(donors_here),
                "max_label_fraction": round(max(labels_here.values()) / tissue_counts[tissue], 4),
                "max_donor_fraction": round(max(donors_here.values()) / tissue_counts[tissue], 4),
            }
        )

    major_group_pass = [
        item
        for item in group_quality
        if item["n_labels"] >= min_labels_per_group and item["n_donors"] >= 2 and item["max_donor_fraction"] <= 0.8
    ]
    score = 0.0
    score += min(len(major_tissues), 6) * 10
    score += min(len(major_donors), 10) * 4
    score += min(len(shared_labels), 10) * 4
    score += len(major_group_pass) * 8
    if len(major_tissues) < 2:
        score -= 30
    if len(shared_labels) < 4:
        score -= 20
    if any(item["max_donor_fraction"] > 0.9 for item in group_quality):
        score -= 20
    decision = "usable_control_design" if score >= 80 and len(major_group_pass) >= 2 else "reject_or_manual_review"

    result = {
        "h5ad_path": str(h5ad_path),
        "shape": [int(shape[0]), int(shape[1])],
        "label_field": label_field,
        "n_cells_used": int(len(labels)),
        "n_labels": len(label_counts),
        "n_donors": len(donor_counts),
        "n_tissues": len(tissue_counts),
        "major_tissues": sorted(map(str, major_tissues)),
        "major_donors": sorted(map(str, major_donors)),
        "shared_labels_across_major_tissues": sorted(shared_labels),
        "group_quality": group_quality,
        "top_labels": dict(label_counts.most_common(20)),
        "top_tissues": dict(tissue_counts.most_common(20)),
        "top_donors": dict(donor_counts.most_common(20)),
        "design_score": round(score, 2),
        "decision": decision,
    }
    (out_dir / "control_design_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_matrix(out_dir / "label_by_tissue.csv", label_by_tissue)
    write_matrix(out_dir / "donor_by_tissue.csv", donor_by_tissue)
    write_matrix(out_dir / "tissue_by_label.csv", tissue_by_label)
    print(f"Wrote H5AD control-design screen to {out_dir}")
    return result


def nested_counts(primary: np.ndarray, secondary: np.ndarray) -> dict[Any, Counter]:
    counts: dict[Any, Counter] = defaultdict(Counter)
    for key, value in zip(primary, secondary):
        counts[key][value] += 1
    return counts


def write_matrix(path: Path, matrix: dict[Any, Counter]) -> None:
    columns = sorted({str(col) for counter in matrix.values() for col in counter})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", *columns])
        for group in sorted(matrix, key=str):
            counter = matrix[group]
            writer.writerow([str(group), *[counter.get(column, 0) for column in columns]])


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_int(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    asset_parser = subparsers.add_parser("assets")
    asset_parser.add_argument("--asset-csv", required=True)
    asset_parser.add_argument("--out-csv", required=True)
    asset_parser.add_argument("--out-json", required=True)

    h5ad_parser = subparsers.add_parser("h5ad")
    h5ad_parser.add_argument("--h5ad", required=True)
    h5ad_parser.add_argument("--out-dir", required=True)
    h5ad_parser.add_argument("--label-field", default="cell_type")
    h5ad_parser.add_argument("--min-group-cells", type=int, default=250)
    h5ad_parser.add_argument("--min-labels-per-group", type=int, default=4)

    args = parser.parse_args(argv)
    if args.command == "assets":
        screen_assets(args.asset_csv, args.out_csv, args.out_json)
    else:
        screen_h5ad(args.h5ad, args.out_dir, args.label_field, args.min_group_cells, args.min_labels_per_group)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

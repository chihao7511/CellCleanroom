"""Summarize multiple sparse H5AD pilot output directories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def summarize_pilots(input_dirs: list[str | Path], output_csv: str | Path, output_json: str | Path) -> list[dict[str, object]]:
    rows = []
    for input_dir in input_dirs:
        input_dir = Path(input_dir)
        summary_path = input_dir / "h5ad_sparse_pilot_summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        row = {
            "pilot": input_dir.name,
            "label_field": summary["label_field"],
            "random_repeats": summary.get("random_repeats", 1),
            "n_cells": summary["n_cells_used"],
            "n_labels": len(summary["label_counts"]),
            "random_accuracy": summary["random_split"]["accuracy"],
            "random_accuracy_sd": summary["random_split"].get("accuracy_sd", 0.0),
            "random_accuracy_ci95": _ci95(summary["random_split"].get("accuracy_sd", 0.0), summary.get("random_repeats", 1)),
            "random_macro_accuracy": summary["random_split"]["macro_accuracy"],
            "random_macro_accuracy_sd": summary["random_split"].get("macro_accuracy_sd", 0.0),
            "random_macro_accuracy_ci95": _ci95(summary["random_split"].get("macro_accuracy_sd", 0.0), summary.get("random_repeats", 1)),
            "donor_accuracy": summary["donor_heldout_mean"]["accuracy"],
            "donor_macro_accuracy": summary["donor_heldout_mean"]["macro_accuracy"],
            "donor_folds": summary["donor_heldout_mean"]["folds"],
            "tissue_accuracy": summary["tissue_heldout_mean"]["accuracy"],
            "tissue_macro_accuracy": summary["tissue_heldout_mean"]["macro_accuracy"],
            "tissue_folds": summary["tissue_heldout_mean"]["folds"],
            "random_minus_donor_accuracy": summary["interpretation"]["random_minus_donor_accuracy"],
            "random_minus_tissue_accuracy": summary["interpretation"]["random_minus_tissue_accuracy"],
            "random_minus_donor_macro_accuracy": round(
                float(summary["random_split"]["macro_accuracy"])
                - float(summary["donor_heldout_mean"]["macro_accuracy"]),
                4,
            ),
            "random_minus_tissue_macro_accuracy": round(
                float(summary["random_split"]["macro_accuracy"])
                - float(summary["tissue_heldout_mean"]["macro_accuracy"]),
                4,
            ),
        }
        rows.append(row)

    rows = sorted(rows, key=lambda row: row["pilot"])
    write_csv(rows, Path(output_csv))
    aggregate = aggregate_summary(rows)
    Path(output_json).write_text(json.dumps({"rows": rows, "aggregate": aggregate}, indent=2, sort_keys=True), encoding="utf-8")
    return rows


def aggregate_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {}
    return {
        "pilots": len(rows),
        "total_cells_across_pilots": sum(int(row["n_cells"]) for row in rows),
        "mean_random_minus_donor_accuracy": round(mean(float(row["random_minus_donor_accuracy"]) for row in rows), 4),
        "mean_random_minus_donor_macro_accuracy": round(mean(float(row["random_minus_donor_macro_accuracy"]) for row in rows), 4),
        "mean_random_minus_tissue_accuracy": round(mean(float(row["random_minus_tissue_accuracy"]) for row in rows), 4),
        "mean_random_minus_tissue_macro_accuracy": round(mean(float(row["random_minus_tissue_macro_accuracy"]) for row in rows), 4),
        "max_random_minus_donor_accuracy": max(float(row["random_minus_donor_accuracy"]) for row in rows),
        "max_random_minus_tissue_accuracy": max(float(row["random_minus_tissue_accuracy"]) for row in rows),
    }


def _ci95(sd: float | str, n: int | str) -> float:
    n = int(n)
    if n <= 1:
        return 0.0
    return round(1.96 * float(sd) / (n ** 0.5), 4)


def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "pilot",
        "label_field",
        "random_repeats",
        "n_cells",
        "n_labels",
        "random_accuracy",
        "random_accuracy_sd",
        "random_accuracy_ci95",
        "random_macro_accuracy",
        "random_macro_accuracy_sd",
        "random_macro_accuracy_ci95",
        "donor_accuracy",
        "donor_macro_accuracy",
        "donor_folds",
        "tissue_accuracy",
        "tissue_macro_accuracy",
        "tissue_folds",
        "random_minus_donor_accuracy",
        "random_minus_donor_macro_accuracy",
        "random_minus_tissue_accuracy",
        "random_minus_tissue_macro_accuracy",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dirs", nargs="+")
    parser.add_argument("--output-csv", default="outputs/cellxgene_medium_pilot/pilot_summary.csv")
    parser.add_argument("--output-json", default="outputs/cellxgene_medium_pilot/pilot_summary.json")
    args = parser.parse_args(argv)
    rows = summarize_pilots(args.input_dirs, args.output_csv, args.output_json)
    print(f"Wrote {len(rows)} pilot summaries to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

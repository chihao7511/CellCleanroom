"""Summarize embedding pilot result JSON files into a compact table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def infer_compartment(path: Path) -> str:
    name = path.as_posix()
    if "b_cell" in name:
        return "b_cell"
    if "myeloid" in name:
        return "myeloid"
    if "t_innate" in name:
        return "t_innate"
    return path.parent.name


def infer_probe(path: Path) -> str:
    name = path.as_posix()
    if "linear_probe" in name:
        return "linear_probe"
    if "centroid" in name or "embedding_pilot" in path.name:
        return "nearest_centroid"
    return "unknown"


def load_result(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    random_split = data["random_split"]
    donor = data["donor_heldout_mean"]
    tissue = data["tissue_heldout_mean"]
    return {
        "compartment": infer_compartment(path),
        "probe": infer_probe(path),
        "label_field": data.get("label_field", ""),
        "n_cells": data.get("n_cells_used", ""),
        "embedding_dim": data.get("embedding_dim", ""),
        "random_accuracy": random_split.get("accuracy", ""),
        "random_accuracy_sd": random_split.get("accuracy_sd", ""),
        "random_macro_accuracy": random_split.get("macro_accuracy", ""),
        "random_macro_accuracy_sd": random_split.get("macro_accuracy_sd", ""),
        "donor_accuracy": donor.get("accuracy", ""),
        "donor_macro_accuracy": donor.get("macro_accuracy", ""),
        "donor_folds": donor.get("folds", ""),
        "tissue_accuracy": tissue.get("accuracy", ""),
        "tissue_macro_accuracy": tissue.get("macro_accuracy", ""),
        "tissue_folds": tissue.get("folds", ""),
        "random_minus_donor_accuracy": round(
            float(random_split.get("accuracy", 0)) - float(donor.get("accuracy", 0)),
            4,
        ),
        "random_minus_tissue_accuracy": round(
            float(random_split.get("accuracy", 0)) - float(tissue.get("accuracy", 0)),
            4,
        ),
        "path": str(path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("summaries", nargs="+")
    args = parser.parse_args(argv)

    rows = [load_result(Path(path)) for path in args.summaries]
    rows.sort(key=lambda row: (row["compartment"], row["label_field"], row["probe"]))
    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    output_json.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

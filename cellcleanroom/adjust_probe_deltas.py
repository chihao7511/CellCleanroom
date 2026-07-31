"""Compute label-prior-adjusted split deltas from integrated probe summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def row_key(row: dict[str, str]) -> tuple[str, str]:
    return row["compartment"], row["label_field"]


def adjust_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    priors = {
        row_key(row): row
        for row in rows
        if row["feature_layer"] == "label_prior"
    }
    adjusted = []
    for row in rows:
        if row["feature_layer"] == "label_prior":
            continue
        prior = priors.get(row_key(row))
        if prior is None:
            continue
        tissue_delta = as_float(row["random_minus_tissue_accuracy"])
        donor_delta = as_float(row["random_minus_donor_accuracy"])
        prior_tissue_delta = as_float(prior["random_minus_tissue_accuracy"])
        prior_donor_delta = as_float(prior["random_minus_donor_accuracy"])
        adjusted.append(
            {
                "compartment": row["compartment"],
                "label_field": row["label_field"],
                "feature_layer": row["feature_layer"],
                "probe": row["probe"],
                "n_cells": row["n_cells"],
                "raw_random_minus_tissue_accuracy": round(tissue_delta, 4),
                "label_prior_random_minus_tissue_accuracy": round(prior_tissue_delta, 4),
                "adjusted_random_minus_tissue_accuracy": round(tissue_delta - prior_tissue_delta, 4),
                "raw_random_minus_donor_accuracy": round(donor_delta, 4),
                "label_prior_random_minus_donor_accuracy": round(prior_donor_delta, 4),
                "adjusted_random_minus_donor_accuracy": round(donor_delta - prior_donor_delta, 4),
                "random_accuracy": as_float(row["random_accuracy"]),
                "tissue_accuracy": as_float(row["tissue_accuracy"]),
                "path": row["path"],
            }
        )
    adjusted.sort(
        key=lambda row: (
            group_order(str(row["compartment"])),
            str(row["label_field"]),
            layer_order(str(row["feature_layer"])),
        )
    )
    return adjusted


def contrast_rows(adjusted: list[dict[str, Any]], control_compartment: str) -> list[dict[str, Any]]:
    controls = {
        (row["feature_layer"], row["label_field"]): row
        for row in adjusted
        if row["compartment"] == control_compartment
    }
    # Prefer any control with the same feature layer if label differs.
    controls_by_layer = {
        row["feature_layer"]: row
        for row in adjusted
        if row["compartment"] == control_compartment
    }
    contrasts = []
    for row in adjusted:
        if row["compartment"] == control_compartment:
            continue
        control = controls.get((row["feature_layer"], row["label_field"])) or controls_by_layer.get(row["feature_layer"])
        if control is None:
            continue
        contrasts.append(
            {
                "compartment": row["compartment"],
                "label_field": row["label_field"],
                "feature_layer": row["feature_layer"],
                "adjusted_delta": row["adjusted_random_minus_tissue_accuracy"],
                "control_compartment": control_compartment,
                "control_adjusted_delta": control["adjusted_random_minus_tissue_accuracy"],
                "adjusted_delta_minus_control": round(
                    float(row["adjusted_random_minus_tissue_accuracy"])
                    - float(control["adjusted_random_minus_tissue_accuracy"]),
                    4,
                ),
            }
        )
    return contrasts


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def group_order(group: str) -> int:
    order = {
        "b_cell": 0,
        "myeloid": 1,
        "t_innate": 2,
        "tabula_sapiens_skin": 3,
        "skin_epithelial_control": 4,
    }
    return order.get(group, 99)


def layer_order(layer: str) -> int:
    order = {
        "hvg1000_expression": 0,
        "scgpt_cp_embedding": 1,
        "uce_4l_embedding": 2,
        "uce_33l_embedding": 3,
    }
    return order.get(layer, 99)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--contrast-csv", required=True)
    parser.add_argument("--contrast-json", required=True)
    parser.add_argument("--control-compartment", default="skin_epithelial_control")
    args = parser.parse_args(argv)

    adjusted = adjust_rows(load_rows(args.input_csv))
    contrasts = contrast_rows(adjusted, args.control_compartment)
    write_csv(Path(args.output_csv), adjusted)
    Path(args.output_json).write_text(json.dumps(adjusted, indent=2, sort_keys=True), encoding="utf-8")
    write_csv(Path(args.contrast_csv), contrasts)
    Path(args.contrast_json).write_text(json.dumps(contrasts, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(adjusted)} adjusted rows and {len(contrasts)} contrasts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

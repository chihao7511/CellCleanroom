"""Bootstrap uncertainty for split-delta probe summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .summarize_probe_results import infer_compartment, infer_feature_layer, infer_probe


def sign_stability(p_gt_zero: float) -> float:
    """Return the dominant bootstrap sign frequency on a 0.5-to-1 scale."""

    probability = float(p_gt_zero)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("sign probability must lie in [0, 1]")
    return max(probability, 1.0 - probability)


def stable_sign_direction(p_gt_zero: float, threshold: float = 0.95) -> str:
    probability = float(p_gt_zero)
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("sign-stability threshold must lie in [0.5, 1]")
    if probability >= threshold:
        return "positive"
    if probability <= 1.0 - threshold:
        return "negative"
    return "uncertain"


def load_values(data: dict[str, Any], key: str) -> dict[str, list[float]]:
    random_rows = data.get("random_splits") or [data.get("random_split", {})]
    donor_rows = data.get("donor_heldout") or []
    tissue_rows = data.get("tissue_heldout") or []
    return {
        "random": [float(row[key]) for row in random_rows if key in row],
        "donor": [float(row[key]) for row in donor_rows if key in row],
        "tissue": [float(row[key]) for row in tissue_rows if key in row],
    }


def bootstrap_delta(
    random_values: list[float],
    heldout_values: list[float],
    iterations: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    if not random_values or not heldout_values:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_gt_0": 0.0}
    random_array = np.asarray(random_values, dtype=float)
    heldout_array = np.asarray(heldout_values, dtype=float)
    observed = float(random_array.mean() - heldout_array.mean())
    draws = np.empty(iterations, dtype=float)
    for index in range(iterations):
        r = rng.choice(random_array, size=len(random_array), replace=True).mean()
        h = rng.choice(heldout_array, size=len(heldout_array), replace=True).mean()
        draws[index] = r - h
    return {
        "delta": round(observed, 4),
        "ci_low": round(float(np.quantile(draws, 0.025)), 4),
        "ci_high": round(float(np.quantile(draws, 0.975)), 4),
        "p_gt_0": round(float(np.mean(draws > 0)), 4),
    }


def summarize_file(path: Path, iterations: int, seed: int) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    accuracy = load_values(data, "accuracy")
    macro = load_values(data, "macro_accuracy")
    donor_acc = bootstrap_delta(accuracy["random"], accuracy["donor"], iterations, rng)
    tissue_acc = bootstrap_delta(accuracy["random"], accuracy["tissue"], iterations, rng)
    donor_macro = bootstrap_delta(macro["random"], macro["donor"], iterations, rng)
    tissue_macro = bootstrap_delta(macro["random"], macro["tissue"], iterations, rng)
    return {
        "compartment": infer_compartment(path),
        "feature_layer": infer_feature_layer(path, data),
        "probe": infer_probe(path),
        "label_field": data.get("label_field", ""),
        "n_cells": data.get("n_cells_used", ""),
        "donor_delta_accuracy": donor_acc["delta"],
        "donor_delta_accuracy_ci_low": donor_acc["ci_low"],
        "donor_delta_accuracy_ci_high": donor_acc["ci_high"],
        "donor_delta_accuracy_p_gt_0": donor_acc["p_gt_0"],
        "tissue_delta_accuracy": tissue_acc["delta"],
        "tissue_delta_accuracy_ci_low": tissue_acc["ci_low"],
        "tissue_delta_accuracy_ci_high": tissue_acc["ci_high"],
        "tissue_delta_accuracy_p_gt_0": tissue_acc["p_gt_0"],
        "donor_delta_macro": donor_macro["delta"],
        "donor_delta_macro_ci_low": donor_macro["ci_low"],
        "donor_delta_macro_ci_high": donor_macro["ci_high"],
        "tissue_delta_macro": tissue_macro["delta"],
        "tissue_delta_macro_ci_low": tissue_macro["ci_low"],
        "tissue_delta_macro_ci_high": tissue_macro["ci_high"],
        "path": str(path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("summaries", nargs="+")
    args = parser.parse_args(argv)

    rows = [
        summarize_file(Path(path), iterations=args.iterations, seed=args.seed + index)
        for index, path in enumerate(args.summaries)
    ]
    rows.sort(key=lambda row: (row["compartment"], row["label_field"], row["feature_layer"]))
    out_csv = Path(args.output_csv)
    out_json = Path(args.output_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out_json.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote bootstrap uncertainty for {len(rows)} summaries to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

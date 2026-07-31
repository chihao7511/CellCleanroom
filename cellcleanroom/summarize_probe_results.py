"""Summarize scGPT, expression, and prior split-probe results."""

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
    if "tabula_sapiens_extension" in name or "tabula_skin" in name:
        return "tabula_sapiens_skin"
    if "tabula_endothelium" in name or "exact_tabula_endothelium" in name:
        return "tabula_sapiens_endothelium_warning"
    if "skin_epithelial" in name:
        return "skin_epithelial_control"
    if "plasma_b_lowrisk" in name or "plasma_b_gi" in name:
        return "plasma_b_gi_secondary_control"
    if "gse84133" in name:
        return "gse84133_pancreas_donor_buffer"
    if "uterus_endothelial" in name:
        return "uterus_endothelial_candidate"
    if "neural" in name:
        return "neural_rejected_control"
    if "salivary" in name:
        return "salivary_rejected_control"
    return path.parent.name


def infer_feature_layer(path: Path, data: dict) -> str:
    name = path.as_posix()
    if "label_prior" in name:
        return "label_prior"
    if "hvg" in name or "h5ad_linear_probe_summary" in path.name:
        return f"hvg{data.get('top_genes', '')}_expression"
    if "uce" in name:
        if "33l" in name:
            return "uce_33l_embedding"
        return "uce_4l_embedding"
    if "geneformer" in name:
        return "geneformer_v1_embedding"
    if "scgpt" in name or "embedding" in data:
        return "scgpt_cp_embedding"
    return "unknown"


def infer_probe(path: Path) -> str:
    name = path.as_posix()
    if "linear_probe" in name or "h5ad_linear_probe_summary" in path.name:
        return "linear_probe"
    if "label_prior" in name:
        return "majority_prior"
    if "centroid" in name or "embedding_pilot_summary" in path.name:
        return "nearest_centroid"
    return "unknown"


def load_result(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    random_split = data["random_split"]
    donor = data["donor_heldout_mean"]
    tissue = data["tissue_heldout_mean"]
    return {
        "compartment": infer_compartment(path),
        "feature_layer": infer_feature_layer(path, data),
        "probe": infer_probe(path),
        "label_field": data.get("label_field", ""),
        "n_cells": data.get("n_cells_used", ""),
        "random_accuracy": random_split.get("accuracy", ""),
        "random_macro_accuracy": random_split.get("macro_accuracy", ""),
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
    rows.sort(key=lambda row: (row["compartment"], row["label_field"], row["feature_layer"], row["probe"]))
    output_csv = Path(args.output_csv)
    output_json = Path(args.output_json)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    output_json.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create a task-level benchmark manifest for CellCleanroom pilots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


TASKS = [
    {
        "task_id": "exact_b_cell_manual",
        "risk_group": "exact_overlap",
        "dataset_family": "cross_tissue_immune",
        "compartment": "b_cell",
        "label_field": "Manually_curated_celltype",
        "h5ad": "outputs/scgpt_embedding_pilot/b_cell_stratified_donor_label_5000.h5ad",
        "risk_evidence": "corpus_scgpt_cross_tissue_immune_component",
    },
    {
        "task_id": "exact_myeloid_manual",
        "risk_group": "exact_overlap",
        "dataset_family": "cross_tissue_immune",
        "compartment": "myeloid",
        "label_field": "Manually_curated_celltype",
        "h5ad": "outputs/scgpt_embedding_pilot/myeloid_stratified_donor_label_5000.h5ad",
        "risk_evidence": "corpus_scgpt_cross_tissue_immune_component",
    },
    {
        "task_id": "exact_t_innate_manual",
        "risk_group": "exact_overlap",
        "dataset_family": "cross_tissue_immune",
        "compartment": "t_innate",
        "label_field": "Manually_curated_celltype",
        "h5ad": "outputs/scgpt_embedding_pilot/t_innate_stratified_donor_label_5000.h5ad",
        "risk_evidence": "corpus_scgpt_cross_tissue_immune_component",
    },
    {
        "task_id": "exact_tabula_sapiens_skin_celltype",
        "risk_group": "exact_overlap",
        "dataset_family": "tabula_sapiens",
        "compartment": "tabula_sapiens_skin",
        "label_field": "cell_type",
        "h5ad": "outputs/tabula_sapiens_extension/tabula_skin_stratified_tissue_label_5000.h5ad",
        "risk_evidence": "corpus_scgpt_tabula_sapiens_component",
    },
    {
        "task_id": "lowrisk_skin_epithelial_celltype",
        "risk_group": "screened_low_risk",
        "dataset_family": "skin_epithelial",
        "compartment": "skin_epithelial_control",
        "label_field": "cell_type",
        "h5ad": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_tissue_label_5000.h5ad",
        "risk_evidence": "no current possible/exact corpus overlap call; passed control-design screen",
    },
    {
        "task_id": "exact_tabula_sapiens_endothelium_warning",
        "risk_group": "exact_overlap",
        "dataset_family": "tabula_sapiens",
        "compartment": "tabula_sapiens_endothelium_warning",
        "label_field": "cell_type",
        "h5ad": "outputs/phase2_expansion/exact_tabula_endothelium/tabula_endothelium_stratified_tissue_label_6000.h5ad",
        "risk_evidence": "corpus_scgpt_tabula_sapiens_component; retained as label-prior warning task, not model-positive evidence",
    },
    {
        "task_id": "lowrisk_plasma_b_gi_secondary_control",
        "risk_group": "screened_low_risk",
        "dataset_family": "plasma_b_gi",
        "compartment": "plasma_b_gi_secondary_control",
        "label_field": "cell_type",
        "h5ad": "outputs/phase2_expansion/controls/plasma_b_lowrisk/plasma_b_lowrisk.h5ad",
        "risk_evidence": "backup low-risk control; expression-stable but disease mixture and label-prior shift keep it secondary",
    },
    {
        "task_id": "exact_gse84133_pancreas_donor_buffer",
        "risk_group": "exact_overlap",
        "dataset_family": "gse84133_pancreas",
        "compartment": "gse84133_pancreas_donor_buffer",
        "label_field": "cell_type",
        "h5ad": "outputs/gse84133_pilot/gse84133_human_pancreas.h5ad",
        "risk_evidence": "exact GEO overlap with curated Geneformer pancreas-overlap corpus note; retained as third-atlas donor/sample-heldout buffer, not a flagship positive result",
    },
]


def load_summary(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[(row["compartment"], row["feature_layer"])] = row
    return rows


def load_adjusted(path: str | Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[(row["compartment"], row["feature_layer"])] = row
    return rows


def build_tasks(summary_csv: str | Path, adjusted_csv: str | Path) -> list[dict[str, Any]]:
    summary = load_summary(summary_csv)
    adjusted = load_adjusted(adjusted_csv)
    tasks = []
    for task in TASKS:
        metrics = {}
        for layer in [
            "label_prior",
            "hvg1000_expression",
            "scgpt_cp_embedding",
            "geneformer_v1_embedding",
            "uce_4l_embedding",
            "uce_33l_embedding",
        ]:
            row = summary.get((task["compartment"], layer))
            if not row:
                continue
            layer_metrics = {
                "random_accuracy": to_float(row["random_accuracy"]),
                "donor_accuracy": to_float(row["donor_accuracy"]),
                "tissue_accuracy": to_float(row["tissue_accuracy"]),
                "random_minus_donor_accuracy": to_float(row["random_minus_donor_accuracy"]),
                "random_minus_tissue_accuracy": to_float(row["random_minus_tissue_accuracy"]),
                "source": row["path"],
            }
            adj = adjusted.get((task["compartment"], layer))
            if adj:
                layer_metrics["label_prior_adjusted_random_minus_tissue_accuracy"] = to_float(
                    adj["adjusted_random_minus_tissue_accuracy"]
                )
            metrics[layer] = layer_metrics
        tasks.append({**task, "metrics": metrics})
    return tasks


def to_float(value: str) -> float:
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return 0.0


def write_tasks(tasks: list[dict[str, Any]], output_json: str | Path, output_csv: str | Path) -> None:
    Path(output_json).write_text(json.dumps(tasks, indent=2, sort_keys=True), encoding="utf-8")
    rows = []
    for task in tasks:
        for layer, metrics in task["metrics"].items():
            rows.append(
                {
                    "task_id": task["task_id"],
                    "risk_group": task["risk_group"],
                    "dataset_family": task["dataset_family"],
                    "compartment": task["compartment"],
                    "label_field": task["label_field"],
                    "feature_layer": layer,
                    "random_accuracy": metrics.get("random_accuracy", ""),
                    "donor_accuracy": metrics.get("donor_accuracy", ""),
                    "tissue_accuracy": metrics.get("tissue_accuracy", ""),
                    "random_minus_tissue_accuracy": metrics.get("random_minus_tissue_accuracy", ""),
                    "label_prior_adjusted_random_minus_tissue_accuracy": metrics.get(
                        "label_prior_adjusted_random_minus_tissue_accuracy", ""
                    ),
                    "h5ad": task["h5ad"],
                    "source": metrics.get("source", ""),
                }
            )
    with Path(output_csv).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", default="outputs/final_integrated_probe_summary.csv")
    parser.add_argument("--adjusted-csv", default="outputs/final_integrated_probe_adjusted_deltas.csv")
    parser.add_argument("--output-json", default="outputs/cellcleanroom_benchmark_tasks.json")
    parser.add_argument("--output-csv", default="outputs/cellcleanroom_benchmark_tasks.csv")
    args = parser.parse_args(argv)

    tasks = build_tasks(args.summary_csv, args.adjusted_csv)
    write_tasks(tasks, args.output_json, args.output_csv)
    print(f"Wrote {len(tasks)} benchmark tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

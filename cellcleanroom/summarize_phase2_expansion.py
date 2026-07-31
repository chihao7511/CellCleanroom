"""Summarize Phase 2 expansion candidate gates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


CANDIDATES = [
    {
        "candidate_id": "lowrisk_skin_epithelial_full",
        "risk_group": "screened_low_risk",
        "family": "skin_epithelial",
        "status_hint": "retain",
        "design": "outputs/phase2_expansion/controls/skin_epithelial_full_design_screen/control_design_summary.json",
        "label_prior": "outputs/phase2_expansion/controls/skin_epithelial_full_label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/phase2_expansion/controls/skin_epithelial_full_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "",
    },
    {
        "candidate_id": "lowrisk_plasma_b_gi",
        "risk_group": "screened_low_risk",
        "family": "plasma_b_gi",
        "status_hint": "backup",
        "design": "outputs/phase2_expansion/controls/plasma_b_lowrisk/design_screen/control_design_summary.json",
        "label_prior": "outputs/phase2_expansion/controls/plasma_b_lowrisk/label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/phase2_expansion/controls/plasma_b_lowrisk/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "",
    },
    {
        "candidate_id": "lowrisk_meninx_epithelial",
        "risk_group": "screened_low_risk",
        "family": "meninx_epithelial",
        "status_hint": "reject",
        "design": "outputs/phase2_expansion/controls/meninx_epithelial_design_screen/control_design_summary.json",
        "label_prior": "outputs/phase2_expansion/controls/meninx_epithelial_label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/phase2_expansion/controls/meninx_epithelial_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "",
    },
    {
        "candidate_id": "lowrisk_uterus_endothelial",
        "risk_group": "screened_low_risk",
        "family": "uterus_endothelial",
        "status_hint": "reject",
        "design": "outputs/phase2_expansion/controls/uterus_endothelial_design_screen/control_design_summary.json",
        "label_prior": "outputs/nonoverlap_control_candidates/uterus_endothelial_label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/nonoverlap_control_candidates/uterus_endothelial_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "",
    },
    {
        "candidate_id": "exact_tabula_neural",
        "risk_group": "exact_overlap",
        "family": "tabula_sapiens",
        "status_hint": "reject",
        "design": "outputs/phase2_expansion/exact_tabula_neural/design_screen/control_design_summary.json",
        "label_prior": "outputs/phase2_expansion/exact_tabula_neural/label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/phase2_expansion/exact_tabula_neural/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "",
    },
    {
        "candidate_id": "exact_tabula_heart",
        "risk_group": "exact_overlap",
        "family": "tabula_sapiens",
        "status_hint": "reject",
        "design": "outputs/phase2_expansion/exact_tabula_heart/design_screen/control_design_summary.json",
        "label_prior": "outputs/phase2_expansion/exact_tabula_heart/label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/phase2_expansion/exact_tabula_heart/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "",
    },
    {
        "candidate_id": "exact_tabula_small_intestine",
        "risk_group": "exact_overlap",
        "family": "tabula_sapiens",
        "status_hint": "reject",
        "design": "outputs/phase2_expansion/exact_tabula_small_intestine/design_screen/control_design_summary.json",
        "label_prior": "outputs/phase2_expansion/exact_tabula_small_intestine/label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/phase2_expansion/exact_tabula_small_intestine/hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "",
    },
    {
        "candidate_id": "exact_tabula_endothelium_stratified_6000",
        "risk_group": "exact_overlap",
        "family": "tabula_sapiens",
        "status_hint": "retain_warning",
        "design": "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_design_screen/control_design_summary.json",
        "label_prior": "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_label_prior_celltype/label_prior_baseline_summary.json",
        "hvg": "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_hvg1000_linear_probe_celltype/h5ad_linear_probe_summary.json",
        "scgpt": "outputs/phase2_expansion/exact_tabula_endothelium/stratified_6000_scgpt_cp_m512_linear_probe_celltype/embedding_linear_probe_summary.json",
    },
]


METADATA_SCREEN_REJECTIONS = [
    {
        "candidate_id": "metadata_all_fbl_brain",
        "risk_group": "screened_low_risk",
        "family": "brain_fibroblast_like",
        "dataset_title": "All_FBL",
        "screen": "outputs/phase2_expansion/control_asset_design_screen.csv",
    },
    {
        "candidate_id": "metadata_class_erythrocyte_brain",
        "risk_group": "screened_low_risk",
        "family": "brain_erythrocyte",
        "dataset_title": "ClassErythrocyte",
        "screen": "outputs/phase2_expansion/control_asset_design_screen.csv",
    },
    {
        "candidate_id": "metadata_liver_endothelial",
        "risk_group": "screened_low_risk",
        "family": "liver_endothelial",
        "dataset_title": "Endothelial cells from human healthy donor liver samples",
        "screen": "outputs/phase2_expansion/control_asset_design_screen.csv",
    },
    {
        "candidate_id": "metadata_supercluster_vascular_brain",
        "risk_group": "screened_low_risk",
        "family": "brain_vascular",
        "dataset_title": "Supercluster: Vascular",
        "screen": "outputs/phase2_expansion/control_asset_design_screen.csv",
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-csv", default="outputs/phase2_expansion/phase2_candidate_gate_summary.csv")
    parser.add_argument("--output-json", default="outputs/phase2_expansion/phase2_candidate_gate_summary.json")
    args = parser.parse_args(argv)

    rows = [summarize_candidate(candidate) for candidate in CANDIDATES]
    rows.extend(summarize_metadata_rejection(candidate) for candidate in METADATA_SCREEN_REJECTIONS)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(args.output_json).write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {len(rows)} Phase 2 candidate rows to {output_csv}")
    return 0


def summarize_candidate(candidate: dict[str, str]) -> dict[str, Any]:
    design = read_json(candidate["design"])
    label_prior = read_json(candidate["label_prior"])
    hvg = read_json(candidate["hvg"])
    scgpt = read_json(candidate["scgpt"])
    design_decision = design.get("decision", "missing")
    label_delta = delta(label_prior)
    hvg_delta = delta(hvg)
    max_donor_fraction = max(
        [float(item.get("max_donor_fraction", 0.0)) for item in design.get("group_quality", [])] or [0.0]
    )
    gate = decide_gate(candidate["status_hint"], design_decision, label_delta, hvg_delta, max_donor_fraction)
    return {
        "candidate_id": candidate["candidate_id"],
        "risk_group": candidate["risk_group"],
        "family": candidate["family"],
        "gate": gate,
        "design_decision": design_decision,
        "design_score": design.get("design_score", ""),
        "n_cells": design.get("n_cells_used", label_prior.get("n_cells_used", hvg.get("n_cells_used", ""))),
        "n_labels": design.get("n_labels", ""),
        "n_donors": design.get("n_donors", ""),
        "n_tissues": design.get("n_tissues", ""),
        "max_major_tissue_donor_fraction": round(max_donor_fraction, 4),
        "label_prior_tissue_delta": label_delta,
        "hvg1000_tissue_delta": hvg_delta,
        "scgpt_tissue_delta": delta(scgpt),
        "status_hint": candidate["status_hint"],
        "design_path": existing_artifact_path(candidate["design"]),
        "label_prior_path": existing_artifact_path(candidate["label_prior"]),
        "hvg_path": existing_artifact_path(candidate["hvg"]),
        "scgpt_path": existing_artifact_path(candidate["scgpt"]),
    }


def summarize_metadata_rejection(candidate: dict[str, str]) -> dict[str, Any]:
    row = find_screen_row(candidate["screen"], candidate["dataset_title"])
    design_decision = row.get("decision", "missing")
    gate = "reject_metadata_design" if design_decision != "download_candidate" else "manual_review_metadata_only"
    return {
        "candidate_id": candidate["candidate_id"],
        "risk_group": candidate["risk_group"],
        "family": candidate["family"],
        "gate": gate,
        "design_decision": design_decision,
        "design_score": row.get("design_score", ""),
        "n_cells": row.get("cell_count", ""),
        "n_labels": row.get("n_cell_types", ""),
        "n_donors": row.get("n_donors", ""),
        "n_tissues": row.get("n_tissues", ""),
        "max_major_tissue_donor_fraction": "",
        "label_prior_tissue_delta": "",
        "hvg1000_tissue_delta": "",
        "scgpt_tissue_delta": "",
        "status_hint": "metadata_reject",
        "design_path": candidate["screen"],
        "label_prior_path": "",
        "hvg_path": "",
        "scgpt_path": "",
    }


def decide_gate(
    status_hint: str,
    design_decision: str,
    label_delta: float | None,
    hvg_delta: float | None,
    max_donor_fraction: float,
) -> str:
    if design_decision != "usable_control_design":
        return "reject_design_confounding"
    if max_donor_fraction >= 0.9:
        return "reject_donor_tissue_confounding"

    prior_warning = label_delta is not None and abs(label_delta) > 0.15
    expression_warning = hvg_delta is not None and abs(hvg_delta) > 0.12
    if status_hint == "retain_warning":
        if prior_warning and expression_warning:
            return "retain_exact_overlap_prior_and_expression_warning"
        if prior_warning:
            return "retain_exact_overlap_label_prior_warning"
        if expression_warning:
            return "retain_exact_overlap_expression_warning"
        return "retain_exact_overlap_stress_test"
    if prior_warning:
        return "reject_label_prior_shift"
    if expression_warning:
        return "reject_expression_shift"
    if status_hint == "retain":
        return "retain_main_control"
    if status_hint == "backup":
        if hvg_delta is not None and abs(hvg_delta) <= 0.02:
            return "backup_control_expression_stable"
        return "backup_or_reject"
    return "manual_review"


def read_json(path: str) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def existing_artifact_path(path: str) -> str:
    if not path:
        return ""
    return path if Path(path).is_file() else ""


def find_screen_row(path: str, dataset_title: str) -> dict[str, str]:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("dataset_title") == dataset_title:
                return row
    return {}


def delta(summary: dict[str, Any]) -> float | None:
    try:
        return float(summary["interpretation"]["random_minus_tissue_accuracy"])
    except (KeyError, TypeError, ValueError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())

"""Pure row builders for the v14 reference-model extension."""

from __future__ import annotations

from typing import Any


TASK_TO_COMPARTMENT = {
    "skin_epithelial_reference": "skin_epithelial_control",
    "plasma_b_gi_reference": "plasma_b_gi_secondary_control",
}


def build_probe_row(
    attempt: dict[str, Any],
    task: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    random_split = summary["random_split"]
    donor = summary["donor_heldout_mean"]
    tissue = summary["tissue_heldout_mean"]
    donor_delta = float(random_split["accuracy"]) - float(donor["accuracy"])
    tissue_delta = float(random_split["accuracy"]) - float(tissue["accuracy"])
    prior_delta = float(task["prior_tissue_delta"])
    adjusted_delta = tissue_delta - prior_delta
    if adjusted_delta > 0.02:
        direction = "positive_after_prior_adjustment"
    elif adjusted_delta < -0.02:
        direction = "negative_after_prior_adjustment"
    else:
        direction = "attenuated_after_prior_adjustment"
    return {
        "compartment": TASK_TO_COMPARTMENT[attempt["task_id"]],
        "feature_layer": attempt["feature_layer"],
        "probe": "linear_probe",
        "label_field": summary.get("label_field", task["label_field"]),
        "n_cells": summary.get("n_cells_used", task["probe_cells"]),
        "random_accuracy": random_split["accuracy"],
        "random_macro_accuracy": random_split["macro_accuracy"],
        "donor_accuracy": donor["accuracy"],
        "donor_macro_accuracy": donor["macro_accuracy"],
        "donor_folds": donor["folds"],
        "tissue_accuracy": tissue["accuracy"],
        "tissue_macro_accuracy": tissue["macro_accuracy"],
        "tissue_folds": tissue["folds"],
        "random_minus_donor_accuracy": round(donor_delta, 4),
        "random_minus_tissue_accuracy": round(tissue_delta, 4),
        "path": attempt["probe"],
        "extension_status": attempt["status"],
        "attempt_id": attempt["attempt_id"],
        "reference_role": task["reference_role"],
        "prior_tissue_delta": round(prior_delta, 4),
        "tissue_delta_adjusted_for_label_prior": round(adjusted_delta, 4),
        "adjusted_direction": direction,
    }


def add_uncertainty_context(
    attempt: dict[str, Any],
    task: dict[str, Any],
    uncertainty: dict[str, Any],
) -> dict[str, Any]:
    row = dict(uncertainty)
    row["compartment"] = TASK_TO_COMPARTMENT[attempt["task_id"]]
    row["feature_layer"] = attempt["feature_layer"]
    row["probe"] = "linear_probe"
    row["path"] = attempt["probe"]
    row["extension_status"] = attempt["status"]
    row["attempt_id"] = attempt["attempt_id"]
    row["reference_role"] = task["reference_role"]
    row["prior_tissue_delta"] = round(float(task["prior_tissue_delta"]), 4)
    row["tissue_delta_adjusted_for_label_prior"] = round(
        float(row["tissue_delta_accuracy"]) - float(task["prior_tissue_delta"]),
        4,
    )
    return row


def build_adjusted_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    priors = {
        row["compartment"]: row
        for row in summary_rows
        if row["feature_layer"] == "label_prior"
    }
    adjusted = []
    for row in summary_rows:
        if row["feature_layer"] == "label_prior":
            continue
        prior = priors.get(row["compartment"])
        if prior is None:
            raise ValueError(f"Missing label prior for {row['compartment']}")
        raw_tissue = float(row["random_minus_tissue_accuracy"])
        raw_donor = float(row["random_minus_donor_accuracy"])
        prior_tissue = float(prior["random_minus_tissue_accuracy"])
        prior_donor = float(prior["random_minus_donor_accuracy"])
        adjusted.append(
            {
                "compartment": row["compartment"],
                "label_field": row["label_field"],
                "feature_layer": row["feature_layer"],
                "probe": row["probe"],
                "n_cells": row["n_cells"],
                "raw_random_minus_tissue_accuracy": round(raw_tissue, 4),
                "label_prior_random_minus_tissue_accuracy": round(prior_tissue, 4),
                "adjusted_random_minus_tissue_accuracy": round(raw_tissue - prior_tissue, 4),
                "raw_random_minus_donor_accuracy": round(raw_donor, 4),
                "label_prior_random_minus_donor_accuracy": round(prior_donor, 4),
                "adjusted_random_minus_donor_accuracy": round(raw_donor - prior_donor, 4),
                "random_accuracy": row["random_accuracy"],
                "tissue_accuracy": row["tissue_accuracy"],
                "path": row["path"],
            }
        )
    return adjusted


def build_reference_contrasts(
    adjusted_rows: list[dict[str, Any]],
    reference_compartment: str,
    *,
    include_compartments: set[str] | None = None,
) -> list[dict[str, Any]]:
    reference = {
        row["feature_layer"]: row
        for row in adjusted_rows
        if row["compartment"] == reference_compartment
    }
    contrasts = []
    for row in adjusted_rows:
        compartment = row["compartment"]
        if compartment == reference_compartment:
            continue
        if include_compartments is not None and compartment not in include_compartments:
            continue
        control = reference.get(row["feature_layer"])
        if control is None:
            continue
        value = float(row["adjusted_random_minus_tissue_accuracy"])
        control_value = float(control["adjusted_random_minus_tissue_accuracy"])
        contrasts.append(
            {
                "compartment": compartment,
                "label_field": row["label_field"],
                "feature_layer": row["feature_layer"],
                "adjusted_delta": round(value, 4),
                "control_compartment": reference_compartment,
                "control_adjusted_delta": round(control_value, 4),
                "adjusted_delta_minus_control": round(value - control_value, 4),
            }
        )
    return contrasts


def append_extension_task_rows(
    frozen_task_rows: list[dict[str, Any]],
    extension_probe_rows: list[dict[str, Any]],
    adjusted_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    templates: dict[str, dict[str, Any]] = {}
    for row in frozen_task_rows:
        templates.setdefault(row["compartment"], row)
    adjusted = {
        (row["compartment"], row["feature_layer"]): row for row in adjusted_rows
    }
    combined = [dict(row) for row in frozen_task_rows]
    existing = {(row["compartment"], row["feature_layer"]) for row in combined}
    for probe in extension_probe_rows:
        key = (probe["compartment"], probe["feature_layer"])
        if key in existing:
            raise ValueError(f"Extension task-feature row already exists in frozen tasks: {key}")
        template = templates.get(probe["compartment"])
        if template is None:
            raise ValueError(f"Missing frozen task template for {probe['compartment']}")
        delta = adjusted[key]
        combined.append(
            {
                "task_id": template["task_id"],
                "risk_group": template["risk_group"],
                "dataset_family": template["dataset_family"],
                "compartment": probe["compartment"],
                "label_field": probe["label_field"],
                "feature_layer": probe["feature_layer"],
                "random_accuracy": probe["random_accuracy"],
                "donor_accuracy": probe["donor_accuracy"],
                "tissue_accuracy": probe["tissue_accuracy"],
                "random_minus_tissue_accuracy": probe["random_minus_tissue_accuracy"],
                "label_prior_adjusted_random_minus_tissue_accuracy": delta[
                    "adjusted_random_minus_tissue_accuracy"
                ],
                "h5ad": template["h5ad"],
                "source": probe["path"],
            }
        )
        existing.add(key)
    return combined

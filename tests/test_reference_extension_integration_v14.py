from cellcleanroom.reference_extension_integration import (
    add_uncertainty_context,
    append_extension_task_rows,
    build_adjusted_rows,
    build_probe_row,
    build_reference_contrasts,
)


ATTEMPT = {
    "attempt_id": "skin_epithelial_reference__geneformer_v1_embedding",
    "task_id": "skin_epithelial_reference",
    "feature_layer": "geneformer_v1_embedding",
    "probe": "probe.json",
    "status": "VERIFIED",
}
TASK = {
    "label_field": "cell_type",
    "probe_cells": 100,
    "prior_tissue_delta": -0.05,
    "reference_role": "primary_epithelial_reference",
}
SUMMARY = {
    "label_field": "cell_type",
    "n_cells_used": 100,
    "random_split": {"accuracy": 0.7, "macro_accuracy": 0.6},
    "donor_heldout_mean": {"accuracy": 0.66, "macro_accuracy": 0.55, "folds": 4},
    "tissue_heldout_mean": {"accuracy": 0.6, "macro_accuracy": 0.5, "folds": 3},
}


def test_probe_row_adjusts_model_delta_for_task_specific_prior():
    row = build_probe_row(ATTEMPT, TASK, SUMMARY)

    assert row["random_minus_tissue_accuracy"] == 0.1
    assert row["tissue_delta_adjusted_for_label_prior"] == 0.15
    assert row["adjusted_direction"] == "positive_after_prior_adjustment"


def test_uncertainty_row_keeps_bootstrap_interval_and_adds_prior_context():
    uncertainty = {
        "tissue_delta_accuracy": 0.1,
        "tissue_delta_accuracy_ci_low": 0.03,
        "tissue_delta_accuracy_ci_high": 0.17,
    }

    row = add_uncertainty_context(ATTEMPT, TASK, uncertainty)

    assert row["tissue_delta_accuracy_ci_low"] == 0.03
    assert row["tissue_delta_adjusted_for_label_prior"] == 0.15
    assert row["reference_role"] == "primary_epithelial_reference"


def test_adjustment_and_reference_contrast_are_task_matched():
    summary = [
        {
            "compartment": "skin_epithelial_control",
            "feature_layer": "label_prior",
            "probe": "majority_prior",
            "label_field": "cell_type",
            "n_cells": 100,
            "random_minus_tissue_accuracy": -0.05,
            "random_minus_donor_accuracy": 0.01,
            "random_accuracy": 0.4,
            "tissue_accuracy": 0.45,
            "path": "skin-prior.json",
        },
        {
            "compartment": "skin_epithelial_control",
            "feature_layer": "geneformer_v1_embedding",
            "probe": "linear_probe",
            "label_field": "cell_type",
            "n_cells": 100,
            "random_minus_tissue_accuracy": 0.1,
            "random_minus_donor_accuracy": 0.03,
            "random_accuracy": 0.7,
            "tissue_accuracy": 0.6,
            "path": "skin-model.json",
        },
        {
            "compartment": "b_cell",
            "feature_layer": "label_prior",
            "probe": "majority_prior",
            "label_field": "cell_type",
            "n_cells": 100,
            "random_minus_tissue_accuracy": 0.02,
            "random_minus_donor_accuracy": 0.0,
            "random_accuracy": 0.2,
            "tissue_accuracy": 0.18,
            "path": "b-prior.json",
        },
        {
            "compartment": "b_cell",
            "feature_layer": "geneformer_v1_embedding",
            "probe": "linear_probe",
            "label_field": "cell_type",
            "n_cells": 100,
            "random_minus_tissue_accuracy": 0.08,
            "random_minus_donor_accuracy": 0.01,
            "random_accuracy": 0.7,
            "tissue_accuracy": 0.62,
            "path": "b-model.json",
        },
    ]

    adjusted = build_adjusted_rows(summary)
    contrasts = build_reference_contrasts(adjusted, "skin_epithelial_control")

    skin = next(row for row in adjusted if row["compartment"] == "skin_epithelial_control")
    b_cell = next(row for row in adjusted if row["compartment"] == "b_cell")
    assert skin["adjusted_random_minus_tissue_accuracy"] == 0.15
    assert b_cell["adjusted_random_minus_tissue_accuracy"] == 0.06
    assert contrasts[0]["adjusted_delta_minus_control"] == -0.09


def test_extension_task_row_inherits_frozen_task_identity():
    frozen = [
        {
            "task_id": "skin-task",
            "risk_group": "screened_low_risk",
            "dataset_family": "skin",
            "compartment": "skin_epithelial_control",
            "label_field": "cell_type",
            "feature_layer": "label_prior",
            "random_accuracy": 0.4,
            "donor_accuracy": 0.4,
            "tissue_accuracy": 0.45,
            "random_minus_tissue_accuracy": -0.05,
            "label_prior_adjusted_random_minus_tissue_accuracy": "",
            "h5ad": "skin.h5ad",
            "source": "prior.json",
        }
    ]
    probe = [
        {
            "compartment": "skin_epithelial_control",
            "feature_layer": "geneformer_v1_embedding",
            "label_field": "cell_type",
            "random_accuracy": 0.7,
            "donor_accuracy": 0.65,
            "tissue_accuracy": 0.6,
            "random_minus_tissue_accuracy": 0.1,
            "path": "model.json",
        }
    ]
    adjusted = [
        {
            "compartment": "skin_epithelial_control",
            "feature_layer": "geneformer_v1_embedding",
            "adjusted_random_minus_tissue_accuracy": 0.15,
        }
    ]

    combined = append_extension_task_rows(frozen, probe, adjusted)

    assert combined[1]["task_id"] == "skin-task"
    assert combined[1]["h5ad"] == "skin.h5ad"
    assert combined[1]["label_prior_adjusted_random_minus_tissue_accuracy"] == 0.15

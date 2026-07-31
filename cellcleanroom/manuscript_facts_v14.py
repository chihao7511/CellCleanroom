"""Pure summaries used by the CellCleanroom v14 manuscript fact freeze."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _count_signs(values: pd.Series) -> dict[str, int]:
    numeric = values.astype(float)
    return {
        "positive": int((numeric > 0).sum()),
        "negative": int((numeric < 0).sum()),
        "zero": int((numeric == 0).sum()),
    }


def build_reference_facts(
    adjusted: pd.DataFrame,
    uncertainty: pd.DataFrame,
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    dual: pd.DataFrame,
) -> dict[str, Any]:
    adjusted_values = adjusted["adjusted_random_minus_tissue_accuracy"].astype(float)
    raw_values = adjusted["raw_random_minus_tissue_accuracy"].astype(float)
    sign_changed = raw_values.apply(lambda value: value > 0) != adjusted_values.apply(
        lambda value: value > 0
    )
    stable = uncertainty["tissue_delta_accuracy_sign_stability"].astype(float) >= 0.95
    directions = uncertainty["tissue_delta_accuracy_stable_direction"].astype(str)

    references = adjusted[
        adjusted["compartment"].isin(
            ["skin_epithelial_control", "plasma_b_gi_secondary_control"]
        )
    ].copy()
    reference_pivot = references.pivot(
        index="feature_layer",
        columns="compartment",
        values="adjusted_random_minus_tissue_accuracy",
    ).dropna()
    shared_records = []
    for feature, row in reference_pivot.sort_index().iterrows():
        skin = float(row["skin_epithelial_control"])
        plasma = float(row["plasma_b_gi_secondary_control"])
        shared_records.append(
            {
                "feature_layer": feature,
                "skin_adjusted_delta": skin,
                "plasma_b_gi_adjusted_delta": plasma,
                "absolute_reference_difference": abs(skin - plasma),
                "sign_concordant": (skin > 0) == (plasma > 0),
            }
        )

    architecture = {}
    for reference in ("skin_epithelial_control", "plasma_b_gi_secondary_control"):
        values = references[references["compartment"] == reference].set_index(
            "feature_layer"
        )["adjusted_random_minus_tissue_accuracy"]
        if {"uce_4l_embedding", "uce_33l_embedding"} <= set(values.index):
            uce4 = float(values["uce_4l_embedding"])
            uce33 = float(values["uce_33l_embedding"])
            architecture[reference] = {
                "uce_4l_adjusted_delta": uce4,
                "uce_33l_adjusted_delta": uce33,
                "uce_33l_minus_uce_4l": uce33 - uce4,
            }

    def extreme_record(frame: pd.DataFrame, value_column: str, kind: str) -> dict[str, Any]:
        numeric = frame[value_column].astype(float)
        index = numeric.idxmin() if kind == "minimum" else numeric.idxmax()
        row = frame.loc[index]
        return {
            "compartment": row.get("compartment"),
            "feature_layer": row.get("feature_layer"),
            "value": float(row[value_column]),
        }

    return {
        "nonprior_rows": int(len(adjusted)),
        "stable_sign_rows": int(stable.sum()),
        "stable_positive_rows": int(((directions == "positive") & stable).sum()),
        "stable_negative_rows": int(((directions == "negative") & stable).sum()),
        "adjusted_signs": _count_signs(adjusted_values),
        "raw_to_adjusted_sign_changes": int(sign_changed.sum()),
        "raw_to_adjusted_sign_change_records": adjusted.loc[
            sign_changed,
            [
                "compartment",
                "feature_layer",
                "raw_random_minus_tissue_accuracy",
                "adjusted_random_minus_tissue_accuracy",
            ],
        ].to_dict(orient="records"),
        "adjusted_range": [float(adjusted_values.min()), float(adjusted_values.max())],
        "adjusted_extremes": {
            "minimum": extreme_record(adjusted, "adjusted_random_minus_tissue_accuracy", "minimum"),
            "maximum": extreme_record(adjusted, "adjusted_random_minus_tissue_accuracy", "maximum"),
        },
        "primary_skin_contrasts": {
            "rows": int(len(primary)),
            **_count_signs(primary["adjusted_delta_minus_control"]),
        },
        "secondary_immune_contrasts": {
            "rows": int(len(secondary)),
            **_count_signs(secondary["adjusted_delta_minus_control"]),
        },
        "primary_skin_contrast_extremes": {
            "minimum": extreme_record(primary, "adjusted_delta_minus_control", "minimum"),
            "maximum": extreme_record(primary, "adjusted_delta_minus_control", "maximum"),
        },
        "secondary_immune_contrast_extremes": {
            "minimum": extreme_record(secondary, "adjusted_delta_minus_control", "minimum"),
            "maximum": extreme_record(secondary, "adjusted_delta_minus_control", "maximum"),
        },
        "dual_reference": {
            "rows": int(len(dual)),
            "sign_concordant": int(dual["sign_concordant"].astype(str).str.lower().eq("true").sum()),
            "sign_discordant": int(dual["sign_concordant"].astype(str).str.lower().eq("false").sum()),
        },
        "shared_reference_features": shared_records,
        "shared_reference_sign_concordant": int(sum(row["sign_concordant"] for row in shared_records)),
        "uce_architecture_sensitivity": architecture,
    }

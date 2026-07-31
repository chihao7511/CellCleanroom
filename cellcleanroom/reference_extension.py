"""Contracts for the versioned reference-task model extension."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ALLOWED_STATUSES = {"PLANNED", "RUNNING", "VERIFIED", "BLOCKED", "FAILED", "EXCLUDED"}


TASKS: dict[str, dict[str, Any]] = {
    "skin_epithelial_reference": {
        "source_h5ad": "outputs/nonoverlap_control_candidates/skin_epithelial_stratified_tissue_label_5000.h5ad",
        "source_cells": 4153,
        "probe_cells": 4153,
        "donors": 35,
        "tissues": 8,
        "labels": 5,
        "label_field": "cell_type",
        "min_test": 120,
        "prior_tissue_delta": -0.0547,
        "reference_role": "primary_epithelial_reference",
    },
    "plasma_b_gi_reference": {
        "source_h5ad": "outputs/phase2_expansion/controls/plasma_b_lowrisk/plasma_b_lowrisk.h5ad",
        "source_cells": 9015,
        "probe_cells": 6927,
        "donors": 40,
        "tissues": 8,
        "labels": 3,
        "label_field": "cell_type",
        "min_test": 120,
        "prior_tissue_delta": 0.1003,
        "reference_role": "secondary_immune_lineage_reference",
    },
}


MODEL_SPECS = {
    "scgpt_cp_embedding": {
        "model": "scgpt",
        "checkpoint": "outputs/scgpt_checkpoints/scGPT_CP/best_model.pt",
    },
    "geneformer_v1_embedding": {
        "model": "geneformer",
        "checkpoint": "external/Geneformer_V1_10M/Geneformer-V1-10M/model.safetensors",
    },
    "uce_4l_embedding": {
        "model": "uce",
        "checkpoint": "model_files/4layer_model.torch",
    },
    "uce_33l_embedding": {
        "model": "uce",
        "checkpoint": "outputs/uce_second_model/33l_8ep_1024t_1280.torch",
    },
}


ATTEMPT_MATRIX = (
    ("skin_epithelial_reference", "geneformer_v1_embedding"),
    ("skin_epithelial_reference", "uce_4l_embedding"),
    ("skin_epithelial_reference", "uce_33l_embedding"),
    ("plasma_b_gi_reference", "scgpt_cp_embedding"),
    ("plasma_b_gi_reference", "geneformer_v1_embedding"),
    ("plasma_b_gi_reference", "uce_4l_embedding"),
    ("plasma_b_gi_reference", "uce_33l_embedding"),
)


def _attempt(task_id: str, feature_layer: str) -> dict[str, Any]:
    model_spec = MODEL_SPECS[feature_layer]
    attempt_id = f"{task_id}__{feature_layer}"
    return {
        "attempt_id": attempt_id,
        "task_id": task_id,
        "feature_layer": feature_layer,
        "model": model_spec["model"],
        "source_h5ad": TASKS[task_id]["source_h5ad"],
        "checkpoint": model_spec["checkpoint"],
        "embedding": f"outputs/reference_model_extension_v14/embeddings/{attempt_id}.npy",
        "embedding_meta": f"outputs/reference_model_extension_v14/embeddings/{attempt_id}.meta.json",
        "probe": f"outputs/reference_model_extension_v14/probes/{attempt_id}/embedding_linear_probe_summary.json",
        "environment": f"outputs/reference_model_extension_v14/environments/{model_spec['model']}.freeze.txt",
        "log": f"outputs/reference_model_extension_v14/logs/{attempt_id}.log",
        "status": "PLANNED",
        "command": "",
        "exit_code": None,
        "runtime_seconds": None,
        "sha256": {
            "source_h5ad": "",
            "checkpoint": "",
            "embedding": "",
            "probe": "",
            "environment": "",
        },
    }


def build_extension_manifest(project_root: Path) -> dict[str, Any]:
    """Build the frozen v14 extension contract without executing any model."""

    return {
        "schema_version": "1.0",
        "extension_id": "cellcleanroom_reference_model_extension_v14",
        "project_root": str(project_root.resolve()),
        "frozen_source_version": "v13",
        "tasks": {key: dict(value) for key, value in TASKS.items()},
        "attempts": [_attempt(task_id, feature_layer) for task_id, feature_layer in ATTEMPT_MATRIX],
        "evaluation_contract": {
            "random_repeats": 10,
            "normalize_embeddings": True,
            "scaler_scope": "training_split_only",
            "classifier": "class_balanced_multinomial_logistic_regression",
            "group_boundaries": ["donor_id", "tissue"],
            "invalid_labels": ["", "unknown", "nan"],
            "bootstrap_iterations": 10000,
            "interval_scope": "observed_split_resampling_sensitivity",
        },
    }


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finalize_attempt(
    manifest: dict[str, Any],
    attempt_id: str,
    project_root: Path,
    *,
    command: str,
    exit_code: int,
    runtime_seconds: float | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Close one attempt fail-closed and return its updated manifest row."""
    matches = [row for row in manifest.get("attempts", []) if row.get("attempt_id") == attempt_id]
    if len(matches) != 1:
        raise ValueError(f"expected one manifest row for {attempt_id}, found {len(matches)}")
    row = matches[0]
    row["command"] = command
    row["exit_code"] = int(exit_code)
    row["runtime_seconds"] = runtime_seconds

    required = ("source_h5ad", "checkpoint", "embedding", "embedding_meta", "probe", "environment")
    missing = [field for field in required if not (project_root / row[field]).is_file()]
    row["status"] = "VERIFIED" if exit_code == 0 and not missing else "FAILED"

    for field in ("source_h5ad", "checkpoint", "embedding", "probe", "environment"):
        path = project_root / row[field]
        row["sha256"][field] = sha256_file(path) if path.is_file() else ""

    log_path = project_root / row["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(
            {
                "attempt_id": attempt_id,
                "closed_at_utc": datetime.now(timezone.utc).isoformat(),
                "command": command,
                "exit_code": int(exit_code),
                "missing_artifacts": missing,
                "note": note,
                "runtime_seconds": runtime_seconds,
                "status": row["status"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return row


def validate_extension_manifest(manifest: dict[str, Any], project_root: Path) -> list[str]:
    """Return fail-closed validation errors for an extension manifest."""

    errors: list[str] = []
    attempts = manifest.get("attempts", [])
    attempt_ids = [row.get("attempt_id") for row in attempts]
    if len(attempt_ids) != len(set(attempt_ids)):
        errors.append("attempt_id values must be unique")
    task_features = [(row.get("task_id"), row.get("feature_layer")) for row in attempts]
    if len(task_features) != len(set(task_features)):
        errors.append("task-feature pairs must be unique")

    for row in attempts:
        status = row.get("status")
        if status not in ALLOWED_STATUSES:
            raise ValueError(f"unsupported status: {status}")
        if status != "VERIFIED":
            continue

        for field in ("embedding", "embedding_meta", "probe", "environment", "log"):
            value = row.get(field)
            if not value or not (project_root / value).is_file():
                errors.append(f"{row.get('attempt_id')}: missing {field} artifact")
        if row.get("exit_code") != 0:
            errors.append(f"{row.get('attempt_id')}: verified row requires exit_code 0")
        hashes = row.get("sha256", {})
        for field in ("source_h5ad", "checkpoint", "embedding", "probe", "environment"):
            if not _is_sha256(hashes.get(field)):
                errors.append(f"{row.get('attempt_id')}: invalid sha256 for {field}")
    return errors


def attempt_artifact_content_errors(
    manifest: dict[str, Any], project_root: Path
) -> list[str]:
    """Return content-level errors for verified extension artifacts."""

    import numpy as np

    def same_path(value: object, expected: str) -> bool:
        if not isinstance(value, str) or not value:
            return False
        observed_path = Path(value)
        expected_path = Path(expected)
        if not observed_path.is_absolute():
            observed_path = project_root / observed_path
        if not expected_path.is_absolute():
            expected_path = project_root / expected_path
        return observed_path.resolve() == expected_path.resolve()

    errors: list[str] = []
    for row in manifest.get("attempts", []):
        if row.get("status") != "VERIFIED":
            continue
        attempt_id = str(row.get("attempt_id"))
        task = manifest.get("tasks", {}).get(row.get("task_id"), {})
        embedding_path = project_root / str(row.get("embedding", ""))
        meta_path = project_root / str(row.get("embedding_meta", ""))
        probe_path = project_root / str(row.get("probe", ""))
        if not embedding_path.is_file() or not meta_path.is_file() or not probe_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{attempt_id}: invalid embedding metadata: {error}")
            continue
        try:
            probe = json.loads(probe_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{attempt_id}: invalid probe summary: {error}")
            continue
        try:
            embedding = np.load(embedding_path, mmap_mode="r")
        except (OSError, ValueError) as error:
            errors.append(f"{attempt_id}: invalid embedding array: {error}")
            continue

        expected_rows = int(task.get("source_cells", -1))
        if embedding.ndim != 2 or embedding.shape[0] != expected_rows or embedding.shape[1] < 1:
            errors.append(
                f"{attempt_id}: embedding shape {tuple(embedding.shape)} does not match "
                f"the {expected_rows}-cell source contract"
            )
        elif any(
            not np.isfinite(embedding[start : start + 1024]).all()
            for start in range(0, embedding.shape[0], 1024)
        ):
            errors.append(f"{attempt_id}: embedding contains non-finite values")
        meta_shape = tuple(meta.get("shape", ()))
        if meta_shape != tuple(embedding.shape):
            errors.append(
                f"{attempt_id}: metadata shape {meta_shape} does not match embedding shape "
                f"{tuple(embedding.shape)}"
            )
        if "output_npy" in meta and not same_path(meta.get("output_npy"), row["embedding"]):
            errors.append(f"{attempt_id}: embedding metadata output_npy is not the declared embedding")

        if str(row.get("feature_layer", "")).startswith("uce_") and meta.get(
            "cell_order_match"
        ) is not True:
            errors.append(
                f"{attempt_id}: cell_order_match must be true for UCE embeddings"
            )
        if not same_path(probe.get("embeddings_path"), row["embedding"]):
            errors.append(f"{attempt_id}: probe embeddings_path is not the declared embedding")
        if int(probe.get("n_cells_used", -1)) != int(task.get("probe_cells", -2)):
            errors.append(f"{attempt_id}: probe n_cells_used does not match the task contract")
        if embedding.ndim == 2 and int(probe.get("embedding_dim", -1)) != int(
            embedding.shape[1]
        ):
            errors.append(f"{attempt_id}: probe embedding_dim does not match the embedding")
        if probe.get("label_field") != task.get("label_field"):
            errors.append(f"{attempt_id}: probe label_field does not match the task contract")
    return errors

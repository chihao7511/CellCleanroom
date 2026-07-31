from pathlib import Path

import json
import numpy as np

import pytest

from cellcleanroom.reference_extension import (
    attempt_artifact_content_errors,
    build_extension_manifest,
    finalize_attempt,
    validate_extension_manifest,
)


def test_manifest_declares_two_reference_tasks_and_seven_new_rows(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)

    assert set(manifest["tasks"]) == {
        "skin_epithelial_reference",
        "plasma_b_gi_reference",
    }
    assert len(manifest["attempts"]) == 7
    assert len({row["attempt_id"] for row in manifest["attempts"]}) == 7


def test_manifest_preserves_frozen_task_cell_contracts(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)

    assert manifest["tasks"]["skin_epithelial_reference"]["source_cells"] == 4153
    assert manifest["tasks"]["skin_epithelial_reference"]["probe_cells"] == 4153
    assert manifest["tasks"]["plasma_b_gi_reference"]["source_cells"] == 9015
    assert manifest["tasks"]["plasma_b_gi_reference"]["probe_cells"] == 6927
    assert manifest["tasks"]["plasma_b_gi_reference"]["prior_tissue_delta"] == 0.1003


def test_planned_attempts_do_not_require_generated_artifacts(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)

    assert validate_extension_manifest(manifest, tmp_path) == []


def test_verified_attempt_requires_embedding_probe_environment_and_hashes(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)
    attempt = manifest["attempts"][0]
    attempt["status"] = "VERIFIED"

    errors = validate_extension_manifest(manifest, tmp_path)

    assert any("embedding" in error for error in errors)
    assert any("probe" in error for error in errors)
    assert any("environment" in error for error in errors)
    assert any("sha256" in error for error in errors)


def test_validator_rejects_unknown_status(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)
    manifest["attempts"][0]["status"] = "DONE"

    with pytest.raises(ValueError, match="unsupported status"):
        validate_extension_manifest(manifest, tmp_path)


def test_finalize_attempt_marks_only_complete_success_as_verified(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)
    attempt = manifest["attempts"][0]
    for field in (
        "source_h5ad",
        "checkpoint",
        "embedding",
        "embedding_meta",
        "probe",
        "environment",
    ):
        path = tmp_path / attempt[field]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(field.encode("ascii"))

    finalized = finalize_attempt(
        manifest,
        attempt["attempt_id"],
        tmp_path,
        command="run-model && run-probe",
        exit_code=0,
        runtime_seconds=12.5,
    )

    assert finalized["status"] == "VERIFIED"
    assert finalized["runtime_seconds"] == 12.5
    assert validate_extension_manifest(manifest, tmp_path) == []


def test_finalize_attempt_fails_closed_when_probe_is_missing(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)
    attempt = manifest["attempts"][0]
    for field in ("source_h5ad", "checkpoint", "embedding", "embedding_meta", "environment"):
        path = tmp_path / attempt[field]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(field.encode("ascii"))

    finalized = finalize_attempt(
        manifest,
        attempt["attempt_id"],
        tmp_path,
        command="run-model",
        exit_code=0,
    )

    assert finalized["status"] == "FAILED"
    assert validate_extension_manifest(manifest, tmp_path) == []


def test_attempt_content_audit_rejects_uce_order_mismatch(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)
    attempt = next(
        row
        for row in manifest["attempts"]
        if row["feature_layer"] == "uce_4l_embedding"
    )
    attempt["status"] = "VERIFIED"
    task = manifest["tasks"][attempt["task_id"]]

    embedding = tmp_path / attempt["embedding"]
    embedding.parent.mkdir(parents=True, exist_ok=True)
    np.save(embedding, np.ones((task["source_cells"], 4), dtype=np.float32))

    meta = tmp_path / attempt["embedding_meta"]
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(
        json.dumps(
            {
                "cell_order_match": False,
                "output_npy": attempt["embedding"],
                "shape": [task["source_cells"], 4],
            }
        ),
        encoding="utf-8",
    )

    probe = tmp_path / attempt["probe"]
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(
        json.dumps(
            {
                "embeddings_path": attempt["embedding"],
                "embedding_dim": 4,
                "n_cells_used": task["probe_cells"],
                "label_field": task["label_field"],
            }
        ),
        encoding="utf-8",
    )

    errors = attempt_artifact_content_errors(manifest, tmp_path)

    assert any("cell_order_match" in error for error in errors)


def test_attempt_content_audit_binds_embedding_shape_and_probe(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)
    attempt = next(
        row
        for row in manifest["attempts"]
        if row["feature_layer"] == "uce_4l_embedding"
    )
    attempt["status"] = "VERIFIED"
    task = manifest["tasks"][attempt["task_id"]]

    embedding = tmp_path / attempt["embedding"]
    embedding.parent.mkdir(parents=True, exist_ok=True)
    np.save(embedding, np.ones((task["source_cells"] - 1, 4), dtype=np.float32))

    meta = tmp_path / attempt["embedding_meta"]
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(
        json.dumps(
            {
                "cell_order_match": True,
                "output_npy": "wrong.npy",
                "shape": [task["source_cells"] - 1, 4],
            }
        ),
        encoding="utf-8",
    )

    probe = tmp_path / attempt["probe"]
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(
        json.dumps(
            {
                "embeddings_path": "wrong.npy",
                "embedding_dim": 4,
                "n_cells_used": task["probe_cells"] - 1,
                "label_field": task["label_field"],
            }
        ),
        encoding="utf-8",
    )

    errors = attempt_artifact_content_errors(manifest, tmp_path)

    assert any("embedding shape" in error for error in errors)
    assert any("output_npy" in error for error in errors)
    assert any("embeddings_path" in error for error in errors)
    assert any("n_cells_used" in error for error in errors)


def test_attempt_content_audit_rejects_nonfinite_embeddings(tmp_path: Path):
    manifest = build_extension_manifest(tmp_path)
    attempt = next(
        row
        for row in manifest["attempts"]
        if row["feature_layer"] == "uce_4l_embedding"
    )
    attempt["status"] = "VERIFIED"
    task = manifest["tasks"][attempt["task_id"]]

    values = np.ones((task["source_cells"], 2), dtype=np.float32)
    values[0, 0] = np.nan
    embedding = tmp_path / attempt["embedding"]
    embedding.parent.mkdir(parents=True, exist_ok=True)
    np.save(embedding, values)

    meta = tmp_path / attempt["embedding_meta"]
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(
        json.dumps(
            {
                "cell_order_match": True,
                "output_npy": attempt["embedding"],
                "shape": [task["source_cells"], 2],
            }
        ),
        encoding="utf-8",
    )

    probe = tmp_path / attempt["probe"]
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(
        json.dumps(
            {
                "embeddings_path": attempt["embedding"],
                "embedding_dim": 2,
                "n_cells_used": task["probe_cells"],
                "label_field": task["label_field"],
            }
        ),
        encoding="utf-8",
    )

    errors = attempt_artifact_content_errors(manifest, tmp_path)

    assert any("non-finite" in error for error in errors)


def test_figure_validator_rejects_missing_panel_letter(tmp_path: Path):
    from cellcleanroom.figure_render_audit import panel_letter_check

    panel = tmp_path / "Figure08D_v14.svg"
    panel.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><text>Bootstrap sign frequency</text></svg>',
        encoding="utf-8",
    )

    result = panel_letter_check([panel])

    assert result["pass"] is False
    assert result["failures"] == ["Figure08D_v14.svg:missing_D"]

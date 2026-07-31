"""Public registry helpers for CellCleanroom benchmark releases."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_TASKS_JSON = Path("outputs/cellcleanroom_benchmark_tasks.json")
DEFAULT_PHASE2_CSV = Path("outputs/phase2_expansion/phase2_candidate_gate_summary.csv")
DEFAULT_RELEASE_DIR = Path("release/cellcleanroom_benchmark_v0_1")
DEFAULT_EXTERNAL_ADAPTER_DIR = Path("outputs/external_benchmark_adapter/demo")

REQUIRED_TASK_FIELDS = {
    "task_id",
    "risk_group",
    "dataset_family",
    "compartment",
    "label_field",
    "h5ad",
    "risk_evidence",
    "metrics",
}
REQUIRED_METRIC_FIELDS = {
    "random_accuracy",
    "donor_accuracy",
    "tissue_accuracy",
    "random_minus_tissue_accuracy",
    "source",
}
REQUIRED_PHASE2_FIELDS = {
    "candidate_id",
    "risk_group",
    "family",
    "gate",
    "design_decision",
    "design_path",
    "label_prior_path",
    "hvg_path",
}
REQUIRED_EXTERNAL_CANDIDATE_FIELDS = {
    "record_id",
    "source",
    "dataset_name",
    "label_field",
    "best_risk",
    "best_score",
    "best_corpus",
    "exact_calls",
    "unknown_calls",
}
KNOWN_RISKS = {"exact", "likely", "possible", "unknown", "clean"}
KNOWN_RISK_GROUPS = {"exact_overlap", "screened_low_risk"}


def load_tasks(path: str | Path = DEFAULT_TASKS_JSON) -> list[dict[str, Any]]:
    """Load the CellCleanroom task registry JSON."""
    task_path = Path(path)
    if not task_path.exists():
        raise FileNotFoundError(task_path)
    return json.loads(task_path.read_text(encoding="utf-8"))


def load_phase2_candidates(path: str | Path = DEFAULT_PHASE2_CSV) -> list[dict[str, str]]:
    """Load the Phase 2 candidate gate table."""
    candidate_path = Path(path)
    if not candidate_path.exists():
        raise FileNotFoundError(candidate_path)
    with candidate_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Create a compact, machine-readable task registry summary."""
    risk_counts = Counter(task.get("risk_group", "unknown") for task in tasks)
    dataset_counts = Counter(task.get("dataset_family", "unknown") for task in tasks)
    layer_counts: Counter[str] = Counter()
    tasks_without_metrics = []
    for task in tasks:
        metrics = task.get("metrics", {})
        if not metrics:
            tasks_without_metrics.append(task.get("task_id", ""))
        for layer in metrics:
            layer_counts[layer] += 1
    return {
        "task_count": len(tasks),
        "risk_group_counts": dict(sorted(risk_counts.items())),
        "dataset_family_counts": dict(sorted(dataset_counts.items())),
        "feature_layer_counts": dict(sorted(layer_counts.items())),
        "tasks_without_metrics": [item for item in tasks_without_metrics if item],
    }


def validate_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate task-card structure without requiring local H5AD matrices."""
    errors = []
    warnings = []
    seen_task_ids = set()
    for index, task in enumerate(tasks):
        task_id = str(task.get("task_id", f"row_{index}"))
        missing = sorted(REQUIRED_TASK_FIELDS - set(task))
        if missing:
            errors.append({"task_id": task_id, "issue": "missing_task_fields", "fields": missing})
        if task_id in seen_task_ids:
            errors.append({"task_id": task_id, "issue": "duplicate_task_id"})
        seen_task_ids.add(task_id)
        risk_group = task.get("risk_group")
        if risk_group not in KNOWN_RISK_GROUPS:
            errors.append({"task_id": task_id, "issue": "unknown_risk_group", "value": risk_group})
        metrics = task.get("metrics", {})
        if not isinstance(metrics, dict) or not metrics:
            errors.append({"task_id": task_id, "issue": "missing_metrics"})
            continue
        if "label_prior" not in metrics:
            warnings.append({"task_id": task_id, "issue": "missing_label_prior_metric"})
        for layer, metric in metrics.items():
            if not isinstance(metric, dict):
                errors.append({"task_id": task_id, "feature_layer": layer, "issue": "metric_not_object"})
                continue
            metric_missing = sorted(REQUIRED_METRIC_FIELDS - set(metric))
            if metric_missing:
                errors.append(
                    {
                        "task_id": task_id,
                        "feature_layer": layer,
                        "issue": "missing_metric_fields",
                        "fields": metric_missing,
                    }
                )
    return {
        "valid": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def summarize_phase2(candidates: list[dict[str, str]]) -> dict[str, Any]:
    """Summarize retained, rejected, and warning expansion candidates."""
    gate_counts = Counter(row.get("gate", "unknown") for row in candidates)
    risk_counts = Counter(row.get("risk_group", "unknown") for row in candidates)
    retained = [
        row.get("candidate_id", "")
        for row in candidates
        if row.get("gate", "").startswith(("retain", "backup"))
    ]
    rejected = [
        row.get("candidate_id", "")
        for row in candidates
        if row.get("gate", "").startswith("reject")
    ]
    return {
        "candidate_count": len(candidates),
        "gate_counts": dict(sorted(gate_counts.items())),
        "risk_group_counts": dict(sorted(risk_counts.items())),
        "retained_or_backup_candidates": [item for item in retained if item],
        "rejected_candidates": [item for item in rejected if item],
    }


def validate_phase2_candidates(candidates: list[dict[str, str]]) -> dict[str, Any]:
    """Validate Phase 2 gate table structure."""
    errors = []
    warnings = []
    seen_candidate_ids = set()
    for index, row in enumerate(candidates):
        candidate_id = row.get("candidate_id") or f"row_{index}"
        missing = sorted(field for field in REQUIRED_PHASE2_FIELDS if field not in row)
        if missing:
            errors.append({"candidate_id": candidate_id, "issue": "missing_phase2_fields", "fields": missing})
        if candidate_id in seen_candidate_ids:
            errors.append({"candidate_id": candidate_id, "issue": "duplicate_candidate_id"})
        seen_candidate_ids.add(candidate_id)
        if row.get("risk_group") not in KNOWN_RISK_GROUPS:
            errors.append(
                {
                    "candidate_id": candidate_id,
                    "issue": "unknown_risk_group",
                    "value": row.get("risk_group"),
                }
            )
        gate = row.get("gate", "")
        if not gate:
            errors.append({"candidate_id": candidate_id, "issue": "missing_gate"})
        elif not gate.startswith(("retain", "backup", "reject", "manual_review")):
            warnings.append({"candidate_id": candidate_id, "issue": "unrecognized_gate_prefix", "gate": gate})
    return {
        "valid": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def load_external_adapter_candidates(
    path: str | Path = DEFAULT_EXTERNAL_ADAPTER_DIR / "external_benchmark_candidate_summary.csv",
) -> list[dict[str, str]]:
    """Load external benchmark adapter candidate summaries."""
    candidate_path = Path(path)
    if not candidate_path.exists():
        raise FileNotFoundError(candidate_path)
    with candidate_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_external_adapter_summary(
    path: str | Path = DEFAULT_EXTERNAL_ADAPTER_DIR / "external_benchmark_adapter_summary.json",
) -> dict[str, Any]:
    """Load external benchmark adapter run summary."""
    summary_path = Path(path)
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    return json.loads(summary_path.read_text(encoding="utf-8"))


def summarize_external_adapter(candidates: list[dict[str, str]], summary: dict[str, Any]) -> dict[str, Any]:
    """Summarize external adapter output for the registry snapshot."""
    best_risk_counts = Counter(row.get("best_risk", "unknown") for row in candidates)
    return {
        "benchmark_count": int(summary.get("benchmark_count", len(candidates))),
        "corpus_count": int(summary.get("corpus_count", 0)),
        "risk_call_count": int(summary.get("risk_call_count", 0)),
        "best_risk_counts": dict(sorted(best_risk_counts.items())),
    }


def validate_external_adapter_candidates(candidates: list[dict[str, str]]) -> dict[str, Any]:
    """Validate external adapter candidate-summary structure."""
    errors = []
    warnings = []
    seen_record_ids = set()
    for index, row in enumerate(candidates):
        record_id = row.get("record_id") or f"row_{index}"
        missing = sorted(field for field in REQUIRED_EXTERNAL_CANDIDATE_FIELDS if field not in row)
        if missing:
            errors.append({"record_id": record_id, "issue": "missing_external_candidate_fields", "fields": missing})
        if record_id in seen_record_ids:
            errors.append({"record_id": record_id, "issue": "duplicate_external_record_id"})
        seen_record_ids.add(record_id)
        best_risk = row.get("best_risk", "")
        if best_risk not in KNOWN_RISKS:
            errors.append({"record_id": record_id, "issue": "unknown_best_risk", "value": best_risk})
        try:
            score = float(row.get("best_score", ""))
        except ValueError:
            errors.append({"record_id": record_id, "issue": "non_numeric_best_score"})
        else:
            if not 0.0 <= score <= 1.0:
                errors.append({"record_id": record_id, "issue": "best_score_out_of_range", "value": score})
        if best_risk == "exact" and not row.get("best_matched_fields"):
            warnings.append({"record_id": record_id, "issue": "exact_without_matched_fields"})
    return {
        "valid": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def load_release_manifest(release_dir: str | Path = DEFAULT_RELEASE_DIR) -> dict[str, Any]:
    """Load a built benchmark release manifest."""
    manifest_path = Path(release_dir) / "MANIFEST.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def validate_release_bundle(release_dir: str | Path = DEFAULT_RELEASE_DIR) -> dict[str, Any]:
    """Validate that a release bundle manifest points to existing files."""
    release_path = Path(release_dir)
    manifest = load_release_manifest(release_path)
    missing = []
    empty = []
    for record in manifest.get("files", []):
        rel_path = record.get("path", "")
        if not rel_path:
            continue
        file_path = release_path / rel_path
        if not file_path.exists():
            missing.append(rel_path)
        elif file_path.is_file() and file_path.stat().st_size == 0:
            empty.append(rel_path)
    required = [
        "README.md",
        "TASK_CARDS.md",
        "data/cellcleanroom_benchmark_tasks.csv",
        "data/phase2_candidate_gate_summary.csv",
        "data/target_vs_corpus_calls.csv",
        "data/study_clean_split.csv",
        "supplementary_tables/supplementary_table_index.csv",
    ]
    missing_required = [item for item in required if not (release_path / item).exists()]
    return {
        "release_dir": str(release_path),
        "declared_file_count": len(manifest.get("files", [])),
        "missing_declared_files": missing,
        "empty_declared_files": empty,
        "missing_required_files": missing_required,
        "valid": not missing and not empty and not missing_required,
    }


def registry_snapshot(
    tasks_json: str | Path = DEFAULT_TASKS_JSON,
    phase2_csv: str | Path = DEFAULT_PHASE2_CSV,
    release_dir: str | Path = DEFAULT_RELEASE_DIR,
    external_adapter_dir: str | Path = DEFAULT_EXTERNAL_ADAPTER_DIR,
) -> dict[str, Any]:
    """Return a combined project snapshot for reports and CLI output."""
    tasks = load_tasks(tasks_json)
    phase2 = load_phase2_candidates(phase2_csv)
    external_dir = Path(external_adapter_dir)
    external_candidates = load_external_adapter_candidates(external_dir / "external_benchmark_candidate_summary.csv")
    external_summary = load_external_adapter_summary(external_dir / "external_benchmark_adapter_summary.json")
    task_validation = validate_tasks(tasks)
    phase2_validation = validate_phase2_candidates(phase2)
    external_validation = validate_external_adapter_candidates(external_candidates)
    return {
        "tasks": summarize_tasks(tasks),
        "phase2": summarize_phase2(phase2),
        "external_adapter": summarize_external_adapter(external_candidates, external_summary),
        "schema_validation": {
            "valid": task_validation["valid"] and phase2_validation["valid"] and external_validation["valid"],
            "tasks": task_validation,
            "phase2": phase2_validation,
            "external_adapter": external_validation,
        },
        "release_validation": validate_release_bundle(release_dir),
    }

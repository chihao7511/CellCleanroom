"""Build a compact public benchmark-release directory for CellCleanroom."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


DEFAULT_RELEASE_DIR = "release/cellcleanroom_benchmark_v0_1"
RISK_CALLS_SOURCE = "outputs/cross_portal_preanalysis_skip/target_vs_corpus_calls.csv"
STUDY_SPLIT_SOURCE = "outputs/cross_portal_preanalysis_skip/study_clean_split.csv"

CORE_FILES = {
    "data/final_integrated_probe_summary.csv": "outputs/final_integrated_probe_summary.csv",
    "data/final_integrated_probe_uncertainty.csv": "outputs/final_integrated_probe_uncertainty.csv",
    "data/final_integrated_probe_adjusted_deltas.csv": "outputs/final_integrated_probe_adjusted_deltas.csv",
    "data/final_integrated_probe_adjusted_contrasts.csv": "outputs/final_integrated_probe_adjusted_contrasts.csv",
    "data/cellcleanroom_benchmark_tasks.csv": "outputs/cellcleanroom_benchmark_tasks.csv",
    "data/cellcleanroom_benchmark_tasks.json": "outputs/cellcleanroom_benchmark_tasks.json",
    "data/phase2_candidate_gate_summary.csv": "outputs/phase2_expansion/phase2_candidate_gate_summary.csv",
    "data/phase2_candidate_gate_summary.json": "outputs/phase2_expansion/phase2_candidate_gate_summary.json",
    "data/external_adapter_demo_summary.json": "outputs/external_benchmark_adapter/demo/external_benchmark_adapter_summary.json",
    "data/external_adapter_demo_candidates.csv": "outputs/external_benchmark_adapter/demo/external_benchmark_candidate_summary.csv",
    "data/external_adapter_demo_risk_calls.csv": "outputs/external_benchmark_adapter/demo/external_benchmark_risk_calls.csv",
    "supplementary_tables/supplementary_table_index.csv": "outputs/supplementary_tables/supplementary_table_index.csv",
    "supplementary_tables/supplementary_table_index.json": "outputs/supplementary_tables/supplementary_table_index.json",
    "supplementary_tables/README.md": "outputs/supplementary_tables/README.md",
    "data/submission_readiness_dashboard.json": "outputs/submission_readiness_dashboard.json",
    "data/task_split_manifest_index.csv": "outputs/cellcleanroom_task_split_manifest_index.csv",
    "data/task_split_manifest_index.json": "outputs/cellcleanroom_task_split_manifest_index.json",
    "data/target_vs_corpus_calls.csv": RISK_CALLS_SOURCE,
    "data/study_clean_split.csv": STUDY_SPLIT_SOURCE,
    "data/cellcleanroom_release_manifest.json": "outputs/cellcleanroom_release_manifest.json",
    "figures/final_integrated_probe_summary.svg": "outputs/final_integrated_probe_summary.svg",
    "figures/final_integrated_probe_uncertainty_forest.svg": "outputs/final_integrated_probe_uncertainty_forest.svg",
    "docs/morning_landing_report_2026_05_08.md": "docs/morning_landing_report_2026_05_08.md",
    "docs/geneformer_third_model_report_2026_05_08.md": "docs/geneformer_third_model_report_2026_05_08.md",
    "docs/benchmark_release_and_figures_2026_05_08.md": "docs/benchmark_release_and_figures_2026_05_08.md",
    "docs/nature_methods_manuscript_draft_2026_05_08.md": "docs/nature_methods_manuscript_draft_2026_05_08.md",
    "docs/current_top_tier_readiness_2026_05_08.md": "docs/current_top_tier_readiness_2026_05_08.md",
    "docs/manuscript_blueprint_2026_05_07.md": "docs/manuscript_blueprint_2026_05_07.md",
    "docs/phase2_expansion_gate_report_2026_05_08.md": "docs/phase2_expansion_gate_report_2026_05_08.md",
    "docs/api_schema_specification_2026_05_08.md": "docs/api_schema_specification_2026_05_08.md",
    "docs/methods_and_availability_2026_05_08.md": "docs/methods_and_availability_2026_05_08.md",
    "docs/reviewer_positioning_table_2026_05_08.md": "docs/reviewer_positioning_table_2026_05_08.md",
    "docs/results_narrative_draft_2026_05_08.md": "docs/results_narrative_draft_2026_05_08.md",
    "docs/data_sufficiency_and_expansion_plan_2026_05_08.md": "docs/data_sufficiency_and_expansion_plan_2026_05_08.md",
    "docs/external_benchmark_adapter_report_2026_05_08.md": "docs/external_benchmark_adapter_report_2026_05_08.md",
    "docs/submission_readiness_dashboard_2026_05_08.md": "docs/submission_readiness_dashboard_2026_05_08.md",
    "docs/gse84133_pancreas_buffer_report_2026_05_08.md": "docs/gse84133_pancreas_buffer_report_2026_05_08.md",
    "docs/manuscript_main_text_draft_2026_05_08.md": "docs/manuscript_main_text_draft_2026_05_08.md",
    "docs/figure_legends_2026_05_08.md": "docs/figure_legends_2026_05_08.md",
    "docs/abstract_and_title_options_2026_05_08.md": "docs/abstract_and_title_options_2026_05_08.md",
    "docs/cover_letter_draft_2026_05_08.md": "docs/cover_letter_draft_2026_05_08.md",
    "docs/editorial_submission_package_2026_05_08.md": "docs/editorial_submission_package_2026_05_08.md",
    "docs/figure_logic_storyboard_2026_05_08.md": "docs/figure_logic_storyboard_2026_05_08.md",
    "docs/top_tier_figure_logic_lock_2026_05_08.md": "docs/top_tier_figure_logic_lock_2026_05_08.md",
    "docs/top_tier_manuscript_blueprint_2026_05_08.md": "docs/top_tier_manuscript_blueprint_2026_05_08.md",
    "docs/submission_manuscript_v1_2026_05_08.md": "docs/submission_manuscript_v1_2026_05_08.md",
    "docs/submission_manuscript_v2_2026_05_11.md": "docs/submission_manuscript_v2_2026_05_11.md",
    "docs/cover_letter_v2_2026_06_09.md": "docs/cover_letter_v2_2026_06_09.md",
    "docs/editor_facing_novelty_memo_2026_06_09.md": "docs/editor_facing_novelty_memo_2026_06_09.md",
    "docs/reviewer_response_playbook_2026_06_09.md": "docs/reviewer_response_playbook_2026_06_09.md",
    "docs/figure_polish_note_2026_06_09.md": "docs/figure_polish_note_2026_06_09.md",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--task-split-dir", default="outputs/cellcleanroom_task_splits")
    parser.add_argument("--manuscript-figure-dir", default="outputs/manuscript_figures")
    args = parser.parse_args(argv)

    release_dir = Path(args.release_dir)
    if release_dir.exists():
        shutil.rmtree(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)

    copied = copy_core_files(release_dir)
    copied.extend(copy_split_manifests(release_dir, Path(args.task_split_dir)))
    copied.extend(copy_supplementary_tables(release_dir, Path("outputs/supplementary_tables")))
    copied.extend(copy_manuscript_figures(release_dir, Path(args.manuscript_figure_dir)))
    write_release_readme(release_dir)
    write_task_cards(release_dir)
    write_manifest(release_dir, copied)

    print(f"Wrote benchmark release to {release_dir}")
    return 0


def copy_core_files(release_dir: Path) -> list[dict[str, Any]]:
    copied = []
    for rel_path, src_path in CORE_FILES.items():
        src = Path(src_path)
        if not src.exists():
            continue
        dst = release_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(file_record(release_dir, dst.relative_to(release_dir), src))
    return copied


def copy_split_manifests(release_dir: Path, split_dir: Path) -> list[dict[str, Any]]:
    copied = []
    if not split_dir.exists():
        return copied
    for src in sorted(split_dir.glob("*/*")):
        if not src.is_file():
            continue
        dst = release_dir / "split_manifests" / src.parent.name / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(file_record(release_dir, dst.relative_to(release_dir), src))
    return copied


def copy_supplementary_tables(release_dir: Path, table_dir: Path) -> list[dict[str, Any]]:
    copied = []
    if not table_dir.exists():
        return copied
    for src in sorted(table_dir.glob("supplementary_table_*.csv")):
        dst = release_dir / "supplementary_tables" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(file_record(release_dir, dst.relative_to(release_dir), src))
    return copied


def copy_manuscript_figures(release_dir: Path, figure_dir: Path) -> list[dict[str, Any]]:
    copied = []
    if not figure_dir.exists():
        return copied
    for src in sorted(figure_dir.glob("figure*.svg")):
        dst = release_dir / "figures" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(file_record(release_dir, dst.relative_to(release_dir), src))
    return copied


def write_release_readme(release_dir: Path) -> None:
    text = """# CellCleanroom Benchmark v0.1

This directory is a compact release bundle for the CellCleanroom pilot
benchmark. It is designed to make the benchmark tasks, split manifests,
overlap-risk calls, model-probe summaries, and manuscript figures portable.

## Contents

- `data/cellcleanroom_benchmark_tasks.csv`: task-by-feature-layer benchmark
  table.
- `data/phase2_candidate_gate_summary.csv`: screened expansion candidates,
  including retained controls, rejected candidates, and warning tasks.
- `data/external_adapter_demo_candidates.csv`: demo external benchmark
  adapter output showing how outside task registries are normalized and
  risk-scored.
- `supplementary_tables/`: manuscript-oriented table bundle with stable
  supplementary table numbering.
- `data/final_integrated_probe_summary.csv`: random-cell, donor-heldout, and
  tissue-heldout probe performance.
- `data/final_integrated_probe_uncertainty.csv`: bootstrap uncertainty for
  split deltas.
- `data/final_integrated_probe_adjusted_deltas.csv`: label-prior-adjusted
  split deltas.
- `data/target_vs_corpus_calls.csv`: benchmark-versus-corpus overlap-risk
  calls.
- `split_manifests/*/cell_split_manifest.csv`: per-cell deterministic split
  assignments for each task.
- `figures/figure*.svg`: manuscript-oriented figure drafts.
- `docs/`: compact interpretation and manuscript-planning reports.

## Benchmark Principle

Exact public-atlas overlap is treated as a risk condition, not as automatic
proof of memorization. CellCleanroom therefore reports genealogy-aware risk
calls and empirical split sensitivity under random-cell, donor-heldout, and
tissue-heldout evaluations.

## Current Scope

The release contains eight tasks:

- exact-overlap cross-tissue immune B-cell subtype prediction;
- exact-overlap cross-tissue immune myeloid subtype prediction;
- exact-overlap cross-tissue immune T/innate subtype prediction;
- exact-overlap Tabula Sapiens skin cell-type prediction;
- exact-overlap Tabula Sapiens endothelium warning task;
- exact-overlap GSE84133 pancreas donor/sample-heldout buffer task;
- screened low-risk skin epithelial cell-type control;
- secondary plasma/B-cell gastrointestinal control.

The current model/feature layers include label-prior, HVG-expression, scGPT,
UCE, and Geneformer where available.

Phase 2 additionally records screened expansion candidates. These candidates
are not all promoted into the main benchmark; they document why several large
public datasets were rejected or downgraded because of donor/tissue confounding
or label-prior-dominated behavior.

The external adapter demo is not a new biological result. It is a format check
showing that an outside benchmark task table can be normalized into
CellCleanroom records and compared with curated model-corpus disclosures.

## Rebuild Command

From the repository root:

```bash
python -m cellcleanroom.reproduce_final_artifacts --bootstrap-iterations 10000
```

After package installation, the same release can be inspected through the
CellCleanroom CLI:

```bash
cellcleanroom snapshot
cellcleanroom validate-registry
cellcleanroom validate-release
```
"""
    (release_dir / "README.md").write_text(text, encoding="utf-8")


def write_task_cards(release_dir: Path) -> None:
    task_json = Path("outputs/cellcleanroom_benchmark_tasks.json")
    if not task_json.exists():
        return
    tasks = json.loads(task_json.read_text(encoding="utf-8"))
    lines = ["# CellCleanroom Task Cards", ""]
    for task in tasks:
        lines.extend(
            [
                f"## {task['task_id']}",
                "",
                f"- Risk group: `{task['risk_group']}`",
                f"- Dataset family: `{task['dataset_family']}`",
                f"- Compartment: `{task['compartment']}`",
                f"- Label field: `{task['label_field']}`",
                f"- H5AD: `{task['h5ad']}`",
                f"- Risk evidence: {task['risk_evidence']}",
                "",
                "| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for layer, metrics in task["metrics"].items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        layer,
                        fmt(metrics.get("random_accuracy")),
                        fmt(metrics.get("donor_accuracy")),
                        fmt(metrics.get("tissue_accuracy")),
                        fmt(metrics.get("random_minus_tissue_accuracy")),
                    ]
                )
                + " |"
            )
        lines.append("")
    (release_dir / "TASK_CARDS.md").write_text("\n".join(lines), encoding="utf-8")


def write_manifest(release_dir: Path, copied: list[dict[str, Any]]) -> None:
    risk_counts = count_csv_values(Path(RISK_CALLS_SOURCE), "risk")
    task_table = Path("outputs/cellcleanroom_benchmark_tasks.csv")
    tasks = count_csv_rows(task_table)
    summary = {
        "name": "CellCleanroom Benchmark v0.1",
        "date": "2026-05-08",
        "task_count": count_unique_csv_values(task_table, "task_id"),
        "task_feature_layer_rows": tasks,
        "risk_call_counts": risk_counts,
        "files": copied,
    }
    (release_dir / "MANIFEST.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def file_record(release_dir: Path, rel_path: Path, source: Path) -> dict[str, Any]:
    dst = release_dir / rel_path
    return {
        "path": rel_path.as_posix(),
        "source": source.as_posix(),
        "bytes": dst.stat().st_size if dst.exists() else None,
    }


def count_csv_values(path: Path, column: str) -> dict[str, int]:
    if not path.exists():
        return {}
    counts: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row.get(column, "unknown") or "unknown"
            counts[value] = counts.get(value, 0) + 1
    return counts


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def count_unique_csv_values(path: Path, column: str) -> int:
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        return len({row.get(column, "") for row in csv.DictReader(handle) if row.get(column)})


def fmt(value: Any) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    raise SystemExit(main())

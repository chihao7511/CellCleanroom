"""Build a manuscript-oriented supplementary table bundle."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


DEFAULT_OUT_DIR = Path("outputs/supplementary_tables")

TABLES = [
    {
        "table_id": "Supplementary_Table_1",
        "title": "Benchmark-versus-corpus overlap-risk calls",
        "source": "outputs/cross_portal_preanalysis_skip/target_vs_corpus_calls.csv",
        "filename": "supplementary_table_1_target_vs_corpus_calls.csv",
        "description": "Pairwise exact, possible, and unknown calls between benchmark targets and corpus disclosures.",
    },
    {
        "table_id": "Supplementary_Table_2",
        "title": "Study-level split assignment",
        "source": "outputs/cross_portal_preanalysis_skip/study_clean_split.csv",
        "filename": "supplementary_table_2_study_clean_split.csv",
        "description": "Study-level train/test assignments for metadata-level isolation analysis.",
    },
    {
        "table_id": "Supplementary_Table_3",
        "title": "CellCleanroom benchmark task cards",
        "source": "outputs/cellcleanroom_benchmark_tasks.csv",
        "filename": "supplementary_table_3_benchmark_tasks.csv",
        "description": "Task-by-feature-layer registry for promoted benchmark tasks.",
    },
    {
        "table_id": "Supplementary_Table_4",
        "title": "Per-task split manifest index",
        "source": "outputs/cellcleanroom_task_split_manifest_index.csv",
        "filename": "supplementary_table_4_task_split_manifest_index.csv",
        "description": "Index of deterministic per-cell random, donor-heldout, and tissue-heldout split manifests.",
    },
    {
        "table_id": "Supplementary_Table_5",
        "title": "Integrated probe summary",
        "source": "outputs/final_integrated_probe_summary.csv",
        "filename": "supplementary_table_5_integrated_probe_summary.csv",
        "description": "Random-cell, donor-heldout, and tissue-heldout performance for all task-feature rows.",
    },
    {
        "table_id": "Supplementary_Table_6",
        "title": "Bootstrap uncertainty for split deltas",
        "source": "outputs/final_integrated_probe_uncertainty.csv",
        "filename": "supplementary_table_6_bootstrap_uncertainty.csv",
        "description": "Bootstrap intervals and sign frequencies for non-label-prior split deltas.",
    },
    {
        "table_id": "Supplementary_Table_7",
        "title": "Label-prior-adjusted probe deltas",
        "source": "outputs/final_integrated_probe_adjusted_deltas.csv",
        "filename": "supplementary_table_7_label_prior_adjusted_deltas.csv",
        "description": "Task-matched feature-layer deltas after subtracting label-prior split deltas.",
    },
    {
        "table_id": "Supplementary_Table_8",
        "title": "Phase 2 candidate gate summary",
        "source": "outputs/phase2_expansion/phase2_candidate_gate_summary.csv",
        "filename": "supplementary_table_8_phase2_candidate_gates.csv",
        "description": "Retained, backup, warning, and rejected expansion candidates with gate evidence.",
    },
    {
        "table_id": "Supplementary_Table_9",
        "title": "External benchmark adapter candidate summary",
        "source": "outputs/external_benchmark_adapter/demo/external_benchmark_candidate_summary.csv",
        "filename": "supplementary_table_9_external_adapter_candidates.csv",
        "description": "Demo external task registry after normalization and corpus-risk scoring.",
    },
    {
        "table_id": "Supplementary_Table_10",
        "title": "External benchmark adapter risk calls",
        "source": "outputs/external_benchmark_adapter/demo/external_benchmark_risk_calls.csv",
        "filename": "supplementary_table_10_external_adapter_risk_calls.csv",
        "description": "Pairwise benchmark-corpus risk calls for the external adapter demonstration.",
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args(argv)
    build_tables(Path(args.out_dir))
    print(f"Wrote supplementary table bundle to {args.out_dir}")
    return 0


def build_tables(out_dir: Path) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for table in TABLES:
        source = Path(table["source"])
        if not source.exists():
            continue
        destination = out_dir / table["filename"]
        shutil.copy2(source, destination)
        index_rows.append(
            {
                "table_id": table["table_id"],
                "title": table["title"],
                "description": table["description"],
                "source": source.as_posix(),
                "release_path": destination.as_posix(),
                "row_count": count_csv_rows(destination),
                "column_count": count_csv_columns(destination),
            }
        )
    write_index(out_dir, index_rows)
    write_readme(out_dir, index_rows)
    return index_rows


def write_index(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    csv_path = out_dir / "supplementary_table_index.csv"
    json_path = out_dir / "supplementary_table_index.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_readme(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# CellCleanroom Supplementary Tables",
        "",
        "This bundle maps manuscript-oriented supplementary table numbers to the machine-readable CellCleanroom outputs.",
        "",
        "| Table | Rows | Columns | Title |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['table_id']} | {row['row_count']} | {row['column_count']} | {row['title']} |"
        )
    lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def count_csv_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def count_csv_columns(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        return len(header)


if __name__ == "__main__":
    raise SystemExit(main())

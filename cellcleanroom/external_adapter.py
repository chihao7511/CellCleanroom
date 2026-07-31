"""Adapt external benchmark registries into CellCleanroom audit records."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from .records import DatasetRecord
from .risk import RiskCall, compare_records


RECORD_FIELD_NAMES = {field.name for field in fields(DatasetRecord)}
EXTRA_FIELD_NAMES = {"extra"}
FIELD_ALIASES = {
    "benchmark_id": "record_id",
    "task_id": "record_id",
    "name": "dataset_name",
    "benchmark_name": "dataset_name",
    "dataset_title": "dataset_name",
    "publication_doi": "doi",
    "publication_pmid": "pmid",
    "dataset_url": "url",
    "cell_count": "n_cells",
    "donor_count": "n_donors",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-csv", required=True)
    parser.add_argument("--corpus-csv", required=True)
    parser.add_argument("--out-dir", default="outputs/external_benchmark_adapter")
    parser.add_argument("--benchmark-source", default="external_benchmark")
    parser.add_argument("--default-label-field", default="cell_type")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    result = adapt_external_benchmark(
        args.benchmark_csv,
        args.corpus_csv,
        out_dir,
        benchmark_source=args.benchmark_source,
        default_label_field=args.default_label_field,
    )
    print(
        "Wrote external benchmark adapter outputs to "
        f"{out_dir} ({result['summary']['benchmark_count']} benchmarks, "
        f"{result['summary']['risk_call_count']} risk calls)"
    )
    return 0


def adapt_external_benchmark(
    benchmark_csv: str | Path,
    corpus_csv: str | Path,
    out_dir: str | Path,
    benchmark_source: str = "external_benchmark",
    default_label_field: str = "cell_type",
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    benchmarks = read_records(
        benchmark_csv,
        default_role="benchmark",
        default_source=benchmark_source,
        default_label_field=default_label_field,
    )
    corpora = read_records(corpus_csv, default_role="corpus", default_source="model_corpus")
    calls = [compare_records(benchmark, corpus) for benchmark in benchmarks for corpus in corpora]
    candidate_rows = build_candidate_rows(benchmarks, calls)
    summary = summarize_adapter_run(benchmarks, corpora, calls, candidate_rows)

    write_records(out_path / "external_benchmark_records.csv", benchmarks)
    write_records_json(out_path / "external_benchmark_records.json", benchmarks)
    write_risk_calls(out_path / "external_benchmark_risk_calls.csv", calls)
    write_risk_calls_json(out_path / "external_benchmark_risk_calls.json", calls)
    write_candidate_rows(out_path / "external_benchmark_candidate_summary.csv", candidate_rows)
    (out_path / "external_benchmark_adapter_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "benchmarks": benchmarks,
        "corpora": corpora,
        "risk_calls": calls,
        "candidate_rows": candidate_rows,
        "summary": summary,
    }


def read_records(
    path: str | Path,
    default_role: str,
    default_source: str,
    default_label_field: str = "",
) -> list[DatasetRecord]:
    records = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle), start=1):
            records.append(row_to_record(row, index, default_role, default_source, default_label_field))
    return records


def row_to_record(
    row: dict[str, str],
    index: int,
    default_role: str,
    default_source: str,
    default_label_field: str,
) -> DatasetRecord:
    normalized: dict[str, str] = {}
    extra: dict[str, str] = {}
    for key, value in row.items():
        if key is None:
            continue
        clean_key = key.strip()
        target = FIELD_ALIASES.get(clean_key, clean_key)
        clean_value = str(value or "").strip()
        if target in RECORD_FIELD_NAMES and target not in EXTRA_FIELD_NAMES:
            normalized[target] = clean_value
        elif clean_value:
            extra[clean_key] = clean_value

    normalized.setdefault("record_id", f"{default_role}_{index}")
    normalized.setdefault("source", default_source)
    normalized.setdefault("dataset_name", normalized["record_id"])
    normalized.setdefault("role", default_role)
    if default_label_field and "label_field" not in extra:
        extra["label_field"] = default_label_field
    return DatasetRecord(**normalized, extra=extra)


def build_candidate_rows(benchmarks: list[DatasetRecord], calls: list[RiskCall]) -> list[dict[str, Any]]:
    by_benchmark: dict[str, list[RiskCall]] = {record.record_id: [] for record in benchmarks}
    for call in calls:
        by_benchmark.setdefault(call.left_id, []).append(call)

    rows = []
    rank = {"exact": 4, "likely": 3, "possible": 2, "unknown": 1, "clean": 0}
    for record in benchmarks:
        record_calls = sorted(
            by_benchmark.get(record.record_id, []),
            key=lambda call: (rank.get(call.risk, -1), call.score),
            reverse=True,
        )
        top = record_calls[0] if record_calls else None
        counts: dict[str, int] = {}
        for call in record_calls:
            counts[call.risk] = counts.get(call.risk, 0) + 1
        rows.append(
            {
                "record_id": record.record_id,
                "source": record.source,
                "dataset_name": record.dataset_name,
                "label_field": record.extra.get("label_field", ""),
                "task_type": record.extra.get("task_type", ""),
                "best_risk": top.risk if top else "unknown",
                "best_score": top.score if top else 0.0,
                "best_corpus": top.right_id if top else "",
                "best_matched_fields": ";".join(top.matched_fields) if top else "",
                "exact_calls": counts.get("exact", 0),
                "likely_calls": counts.get("likely", 0),
                "possible_calls": counts.get("possible", 0),
                "unknown_calls": counts.get("unknown", 0),
                "clean_calls": counts.get("clean", 0),
            }
        )
    return rows


def summarize_adapter_run(
    benchmarks: list[DatasetRecord],
    corpora: list[DatasetRecord],
    calls: list[RiskCall],
    candidate_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    risk_counts: dict[str, int] = {}
    for call in calls:
        risk_counts[call.risk] = risk_counts.get(call.risk, 0) + 1
    best_risk_counts: dict[str, int] = {}
    for row in candidate_rows:
        risk = str(row["best_risk"])
        best_risk_counts[risk] = best_risk_counts.get(risk, 0) + 1
    return {
        "benchmark_count": len(benchmarks),
        "corpus_count": len(corpora),
        "risk_call_count": len(calls),
        "risk_call_counts": dict(sorted(risk_counts.items())),
        "best_risk_counts": dict(sorted(best_risk_counts.items())),
        "outputs": {
            "records_csv": "external_benchmark_records.csv",
            "records_json": "external_benchmark_records.json",
            "risk_calls_csv": "external_benchmark_risk_calls.csv",
            "risk_calls_json": "external_benchmark_risk_calls.json",
            "candidate_summary_csv": "external_benchmark_candidate_summary.csv",
        },
    }


def write_records(path: Path, records: list[DatasetRecord]) -> None:
    fieldnames = [
        "record_id",
        "source",
        "dataset_name",
        "role",
        "doi",
        "pmid",
        "geo_accession",
        "sra_accession",
        "bioproject",
        "cellxgene_dataset_id",
        "organism",
        "tissue",
        "disease",
        "assay",
        "n_cells",
        "n_donors",
        "year",
        "title",
        "url",
        "label_field",
        "task_type",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {field: getattr(record, field, "") for field in fieldnames if field not in record.extra}
            row["label_field"] = record.extra.get("label_field", "")
            row["task_type"] = record.extra.get("task_type", "")
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_records_json(path: Path, records: list[DatasetRecord]) -> None:
    rows = []
    for record in records:
        row = {field: getattr(record, field) for field in RECORD_FIELD_NAMES if field != "extra"}
        row["extra"] = dict(record.extra)
        rows.append(row)
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_risk_calls(path: Path, calls: list[RiskCall]) -> None:
    fieldnames = ["benchmark", "corpus", "risk", "score", "matched_fields", "notes"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for call in calls:
            writer.writerow(
                {
                    "benchmark": call.left_id,
                    "corpus": call.right_id,
                    "risk": call.risk,
                    "score": call.score,
                    "matched_fields": ";".join(call.matched_fields),
                    "notes": call.notes,
                }
            )


def write_risk_calls_json(path: Path, calls: list[RiskCall]) -> None:
    rows = [
        {
            "benchmark": call.left_id,
            "corpus": call.right_id,
            "risk": call.risk,
            "score": call.score,
            "matched_fields": list(call.matched_fields),
            "notes": call.notes,
        }
        for call in calls
    ]
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_candidate_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "record_id",
        "source",
        "dataset_name",
        "label_field",
        "task_type",
        "best_risk",
        "best_score",
        "best_corpus",
        "best_matched_fields",
        "exact_calls",
        "likely_calls",
        "possible_calls",
        "unknown_calls",
        "clean_calls",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())

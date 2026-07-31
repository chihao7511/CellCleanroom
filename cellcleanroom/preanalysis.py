"""Run the CellCleanroom preanalysis pipeline."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from .audit import audit
from .build_graph import main as build_graph_main
from .io import load_records
from .loaders import (
    fetch_cellxgene_collections,
    fetch_cellxgene_dataset_index,
    write_json_summary,
    write_records_csv,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/preanalysis")
    parser.add_argument("--cellxgene-limit", type=int, default=200)
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {"steps": [], "status": "started"}

    if not args.skip_network:
        _record_step(report, "fetch_cellxgene_dataset_index", "started")
        datasets = fetch_cellxgene_dataset_index(limit=args.cellxgene_limit)
        datasets_csv = out_dir / "cellxgene_dataset_index.csv"
        write_records_csv(datasets, datasets_csv)
        _record_step(report, "fetch_cellxgene_dataset_index", "completed", records=len(datasets))

        _record_step(report, "fetch_cellxgene_collections", "started")
        collection_records = fetch_cellxgene_collections(limit=args.cellxgene_limit)
        collections_csv = out_dir / "cellxgene_collections_datasets.csv"
        write_records_csv(collection_records, collections_csv)
        _record_step(report, "fetch_cellxgene_collections", "completed", records=len(collection_records))
    else:
        datasets_csv = Path("examples/demo_datasets.csv")
        collections_csv = Path("examples/demo_datasets.csv")
        _record_step(report, "network", "skipped")

    corpora_csv = Path("examples/demo_corpora.csv")
    calls_csv = out_dir / "risk_calls.csv"
    _write_risk_calls(collections_csv, corpora_csv, calls_csv)
    _record_step(report, "audit", "completed", output=str(calls_csv))

    graph_dir = out_dir / "graph"
    build_graph_main([str(collections_csv), str(corpora_csv), "--out-dir", str(graph_dir)])
    _record_step(report, "graph", "completed", output=str(graph_dir))

    report["summaries"] = {
        "cellxgene_collections": _summarize_csv(collections_csv),
        "risk_calls": _summarize_risk_calls(calls_csv),
    }
    report["status"] = "completed"
    write_json_summary(report, out_dir / "preanalysis_report.json")
    print(f"Wrote preanalysis outputs to {out_dir}")
    return 0


def _write_risk_calls(benchmarks_csv: Path, corpora_csv: Path, out_csv: Path) -> None:
    calls = audit(str(benchmarks_csv), str(corpora_csv))
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["benchmark", "corpus", "risk", "score", "matched_fields", "notes"])
        for call in calls:
            writer.writerow([
                call.left_id,
                call.right_id,
                call.risk,
                call.score,
                ";".join(call.matched_fields),
                call.notes,
            ])


def _summarize_csv(path: Path) -> dict[str, object]:
    records = load_records(path)
    return {
        "path": str(path),
        "records": len(records),
        "sources": dict(Counter(record.source for record in records)),
        "roles": dict(Counter(record.role for record in records)),
        "with_doi": sum(bool(record.doi) for record in records),
        "with_cellxgene_dataset_id": sum(bool(record.cellxgene_dataset_id) for record in records),
    }


def _summarize_risk_calls(path: Path) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "path": str(path),
        "calls": len(rows),
        "risk_counts": dict(Counter(row["risk"] for row in rows)),
        "top_calls": rows[:10],
    }


def _record_step(report: dict[str, object], name: str, status: str, **extra: object) -> None:
    steps = report.setdefault("steps", [])
    assert isinstance(steps, list)
    steps.append({"name": name, "status": status, **extra})


if __name__ == "__main__":
    raise SystemExit(main())


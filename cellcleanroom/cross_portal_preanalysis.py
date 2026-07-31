"""Run a lightweight cross-portal metadata preanalysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from .audit import audit
from .build_graph import main as build_graph_main
from .combine_records import main as combine_records_main
from .corpus_report import summarize_corpora
from .io import load_records
from .loaders import (
    fetch_cellxgene_collections,
    fetch_hca_projects,
    fetch_ncbi_geo_by_term,
    fetch_ncbi_sra_by_term,
    write_json_summary,
    write_records_csv,
)
from .select_records import select_records
from .split_manifest import main as split_manifest_main
from .summarize_calls import summarize


DEFAULT_TARGET_DOIS = [
    "10.1126/science.abl4896",
    "10.1126/science.abl5197",
    "10.1038/s41591-023-02327-2",
    "10.1016/j.cels.2016.09.002",
    "10.1016/j.cell.2023.11.026",
]

DEFAULT_NCBI_TERMS = ["Tabula Sapiens", "GSE84133"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/cross_portal_preanalysis")
    parser.add_argument("--corpora-csv", default="data/model_corpora/curated_preanalysis_corpora.csv")
    parser.add_argument("--cellxgene-limit", type=int, default=10000)
    parser.add_argument("--hca-limit", type=int, default=100)
    parser.add_argument("--ncbi-limit", type=int, default=3)
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {"status": "started", "steps": []}
    corpora_csv = Path(args.corpora_csv)

    if args.skip_network:
        cellxgene_csv = Path("outputs/preanalysis_cellxgene_full/cellxgene_collections_datasets.csv")
        hca_csv = Path("outputs/hca_probe/hca_projects.csv")
        geo_csv = Path("outputs/ncbi_probe/geo_records.csv")
        sra_csv = Path("outputs/ncbi_probe/sra_records.csv")
        _step(report, "network", "skipped")
    else:
        cellxgene_records = fetch_cellxgene_collections(limit=args.cellxgene_limit)
        cellxgene_csv = out_dir / "cellxgene_collections.csv"
        write_records_csv(cellxgene_records, cellxgene_csv)
        _step(report, "cellxgene", "completed", records=len(cellxgene_records))

        hca_records = fetch_hca_projects(limit=args.hca_limit)
        hca_csv = out_dir / "hca_projects.csv"
        write_records_csv(hca_records, hca_csv)
        _step(report, "hca", "completed", records=len(hca_records))

        geo_records = []
        sra_records = []
        for term in DEFAULT_NCBI_TERMS:
            geo_records.extend(fetch_ncbi_geo_by_term(term, limit=args.ncbi_limit))
            sra_records.extend(fetch_ncbi_sra_by_term(term, limit=args.ncbi_limit))
        geo_csv = out_dir / "ncbi_geo.csv"
        sra_csv = out_dir / "ncbi_sra.csv"
        write_records_csv(geo_records, geo_csv)
        write_records_csv(sra_records, sra_csv)
        _step(report, "ncbi", "completed", geo_records=len(geo_records), sra_records=len(sra_records))

    cellxgene_records = load_records(cellxgene_csv)
    target_records = select_records(cellxgene_records, DEFAULT_TARGET_DOIS, [], [])
    target_csv = out_dir / "target_benchmarks.csv"
    write_records_csv(target_records, target_csv)
    _step(report, "target_selection", "completed", records=len(target_records))

    combined_csv = out_dir / "combined_metadata.csv"
    combine_records_main([str(combined_csv), str(target_csv), str(hca_csv), str(geo_csv), str(sra_csv)])
    _step(report, "combined_metadata", "completed", output=str(combined_csv))

    target_calls = audit(str(target_csv), str(corpora_csv))
    target_calls_csv = out_dir / "target_vs_corpus_calls.csv"
    _write_calls(target_calls, target_calls_csv)
    ncbi_calls = audit(str(geo_csv), str(corpora_csv))
    ncbi_calls_csv = out_dir / "ncbi_geo_vs_corpus_calls.csv"
    _write_calls(ncbi_calls, ncbi_calls_csv)
    _step(report, "audit", "completed", target_calls=len(target_calls), ncbi_calls=len(ncbi_calls))

    build_graph_main([str(combined_csv), str(corpora_csv), "--out-dir", str(out_dir / "combined_graph")])
    split_manifest_main([
        str(combined_csv),
        "--output",
        str(out_dir / "study_clean_split.csv"),
        "--summary",
        str(out_dir / "study_clean_split_summary.json"),
        "--isolation-level",
        "study",
    ])
    _step(report, "graph_and_split", "completed")

    report["summaries"] = {
        "corpus": summarize_corpora(corpora_csv),
        "target_vs_corpus": summarize(target_calls_csv, top_n=20),
        "ncbi_geo_vs_corpus": summarize(ncbi_calls_csv, top_n=20),
    }
    report["status"] = "completed"
    write_json_summary(report, out_dir / "cross_portal_report.json")
    print(f"Wrote cross-portal preanalysis to {out_dir}")
    return 0


def _write_calls(calls, path: Path) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as handle:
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


def _step(report: dict[str, object], name: str, status: str, **extra) -> None:
    steps = report.setdefault("steps", [])
    assert isinstance(steps, list)
    steps.append({"name": name, "status": status, **extra})


if __name__ == "__main__":
    raise SystemExit(main())

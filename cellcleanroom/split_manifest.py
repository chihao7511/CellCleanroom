"""Generate clean split manifests for metadata records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .io import load_records
from .split import assign_clean_split, split_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records_csv")
    parser.add_argument("--output", default="outputs/splits/clean_split.csv")
    parser.add_argument("--isolation-level", default="study")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", default="cellcleanroom")
    parser.add_argument("--summary", default="")
    parser.add_argument("--unbalanced", action="store_true")
    args = parser.parse_args(argv)

    records = load_records(args.records_csv)
    assignments = assign_clean_split(
        records,
        isolation_level=args.isolation_level,
        test_fraction=args.test_fraction,
        seed=args.seed,
        balanced=not args.unbalanced,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "record_id",
            "split",
            "isolation_level",
            "doi",
            "bioproject",
            "cellxgene_dataset_id",
            "hca_project_id",
            "geo_accession",
            "sra_accession",
            "source",
            "title",
        ])
        for record in records:
            writer.writerow([
                record.record_id,
                assignments[record.record_id],
                args.isolation_level,
                record.doi,
                record.bioproject,
                record.cellxgene_dataset_id,
                record.hca_project_id,
                record.geo_accession,
                record.sra_accession,
                record.source,
                record.title or record.dataset_name,
            ])
    summary = split_summary(records, assignments, args.isolation_level)
    summary["output"] = str(out)
    if args.summary:
        summary_path = Path(args.summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} split assignments to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Probe HEST metadata from a local metadata CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .loaders import write_json_summary, write_records_csv
from .records import DatasetRecord


def load_hest_metadata(path: str | Path, limit: int | None = None) -> list[DatasetRecord]:
    records = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            hest_id = row.get("id") or row.get("sample_id") or row.get("uuid") or str(len(records) + 1)
            records.append(
                DatasetRecord(
                    record_id=f"hest:{hest_id}",
                    source="HEST",
                    dataset_name=row.get("id", "") or row.get("sample_id", "") or "HEST sample",
                    role="benchmark",
                    doi=row.get("doi", "") or row.get("publication_doi", ""),
                    organism=row.get("species", "") or row.get("organism", ""),
                    tissue=row.get("organ", "") or row.get("tissue", ""),
                    disease=row.get("disease", "") or row.get("oncotree_code", ""),
                    assay=row.get("st_technology", "") or row.get("technology", ""),
                    n_cells=row.get("spots", "") or row.get("n_spots", ""),
                    title=row.get("study", "") or row.get("dataset_title", ""),
                    url=row.get("url", ""),
                    extra={key: value for key, value in row.items() if key not in set()},
                )
            )
            if limit is not None and len(records) >= limit:
                break
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-csv", default="")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", default="outputs/hest_probe/hest_metadata.csv")
    parser.add_argument("--summary", default="outputs/hest_probe/summary.json")
    args = parser.parse_args(argv)

    if not args.metadata_csv:
        write_json_summary(
            {
                "status": "blocked",
                "reason": "HEST metadata is gated on Hugging Face. Provide --metadata-csv after accepting dataset terms.",
                "records": 0,
            },
            args.summary,
        )
        print("HEST probe blocked: provide --metadata-csv after accepting Hugging Face dataset terms")
        return 0

    records = load_hest_metadata(args.metadata_csv, limit=args.limit)
    write_records_csv(records, args.output)
    write_json_summary(
        {
            "status": "completed",
            "records": len(records),
            "with_doi": sum(bool(record.doi) for record in records),
            "with_assay": sum(bool(record.assay) for record in records),
            "output": args.output,
        },
        args.summary,
    )
    print(f"Wrote {len(records)} HEST metadata records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

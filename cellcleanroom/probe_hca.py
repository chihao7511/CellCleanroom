"""Probe HCA Data Portal metadata availability."""

from __future__ import annotations

import argparse

from .loaders import fetch_hca_projects, write_json_summary, write_records_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--csv", default="outputs/hca_probe/hca_projects.csv")
    parser.add_argument("--summary", default="outputs/hca_probe/summary.json")
    args = parser.parse_args(argv)

    records = fetch_hca_projects(limit=args.limit)
    write_records_csv(records, args.csv)
    write_json_summary(
        {
            "records": len(records),
            "with_doi": sum(bool(record.doi) for record in records),
            "with_hca_project_id": sum(bool(record.hca_project_id) for record in records),
            "csv": args.csv,
        },
        args.summary,
    )
    print(f"Wrote {len(records)} HCA project records to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

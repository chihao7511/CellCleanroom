"""Probe NCBI GEO/SRA metadata for lightweight accession tracing."""

from __future__ import annotations

import argparse

from .loaders import (
    fetch_ncbi_geo_by_term,
    fetch_ncbi_sra_by_term,
    write_json_summary,
    write_records_csv,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--term", action="append", default=[])
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--geo-csv", default="outputs/ncbi_probe/geo_records.csv")
    parser.add_argument("--sra-csv", default="outputs/ncbi_probe/sra_records.csv")
    parser.add_argument("--summary", default="outputs/ncbi_probe/summary.json")
    args = parser.parse_args(argv)

    terms = args.term or ["Tabula Sapiens", "GSE84133"]
    geo_records = []
    sra_records = []
    for term in terms:
        geo_records.extend(fetch_ncbi_geo_by_term(term, limit=args.limit))
        sra_records.extend(fetch_ncbi_sra_by_term(term, limit=args.limit))

    write_records_csv(geo_records, args.geo_csv)
    write_records_csv(sra_records, args.sra_csv)
    write_json_summary(
        {
            "terms": terms,
            "geo_records": len(geo_records),
            "sra_records": len(sra_records),
            "geo_with_accession": sum(bool(record.geo_accession) for record in geo_records),
            "sra_with_accession": sum(bool(record.sra_accession) for record in sra_records),
            "sra_with_bioproject": sum(bool(record.bioproject) for record in sra_records),
        },
        args.summary,
    )
    print(f"Wrote {len(geo_records)} GEO records and {len(sra_records)} SRA records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

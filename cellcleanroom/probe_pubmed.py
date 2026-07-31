"""Probe PubMed DOI-to-accession links."""

from __future__ import annotations

import argparse

from .io import load_records
from .loaders import fetch_pubmed_accessions_by_doi, write_json_summary, write_records_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doi", action="append", default=[])
    parser.add_argument("--doi-csv", default="")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--output", default="outputs/pubmed_probe/pubmed_accessions.csv")
    parser.add_argument("--summary", default="outputs/pubmed_probe/summary.json")
    args = parser.parse_args(argv)

    dois = list(args.doi)
    if args.doi_csv:
        for record in load_records(args.doi_csv):
            if record.doi and record.doi not in dois:
                dois.append(record.doi)
            if len(dois) >= args.limit:
                break
    dois = dois[: args.limit]

    records = []
    for doi in dois:
        records.extend(fetch_pubmed_accessions_by_doi(doi))
    write_records_csv(records, args.output)
    write_json_summary(
        {
            "queried_dois": len(dois),
            "records": len(records),
            "with_geo_accession": sum(bool(record.geo_accession) for record in records),
            "with_sra_accession": sum(bool(record.sra_accession) for record in records),
            "with_bioproject": sum(bool(record.bioproject) for record in records),
        },
        args.summary,
    )
    print(f"Wrote {len(records)} PubMed accession records for {len(dois)} DOIs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

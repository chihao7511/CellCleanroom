"""Select records from a metadata CSV by DOI, title, or record id."""

from __future__ import annotations

import argparse

from .io import load_records
from .loaders import write_records_csv
from .records import DatasetRecord, normalize_text


def select_records(
    records: list[DatasetRecord],
    doi: list[str],
    title_contains: list[str],
    record_id: list[str],
) -> list[DatasetRecord]:
    doi_set = {item.lower() for item in doi}
    record_id_set = set(record_id)
    title_terms = [normalize_text(item) for item in title_contains]
    selected = []
    for record in records:
        title = normalize_text(record.title)
        if record.doi.lower() in doi_set:
            selected.append(record)
        elif record.record_id in record_id_set:
            selected.append(record)
        elif any(term and term in title for term in title_terms):
            selected.append(record)
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--doi", action="append", default=[])
    parser.add_argument("--title-contains", action="append", default=[])
    parser.add_argument("--record-id", action="append", default=[])
    args = parser.parse_args(argv)

    records = load_records(args.input_csv)
    selected = select_records(records, args.doi, args.title_contains, args.record_id)
    write_records_csv(selected, args.output_csv)
    print(f"Selected {len(selected)} records into {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

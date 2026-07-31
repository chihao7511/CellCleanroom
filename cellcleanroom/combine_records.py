"""Combine metadata CSV files into one normalized CSV."""

from __future__ import annotations

import argparse

from .io import load_records
from .loaders import write_records_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_csv")
    parser.add_argument("input_csv", nargs="+")
    args = parser.parse_args(argv)

    records = []
    for path in args.input_csv:
        records.extend(load_records(path))
    write_records_csv(records, args.output_csv)
    print(f"Wrote {len(records)} records to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

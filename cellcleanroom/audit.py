"""Command-line audit for benchmark-corpus contamination risk."""

from __future__ import annotations

import argparse
import csv
import sys

from .io import load_records
from .risk import RiskCall, compare_records


def audit(benchmarks_path: str, corpora_path: str) -> list[RiskCall]:
    benchmarks = load_records(benchmarks_path)
    corpora = load_records(corpora_path)
    calls = []
    for benchmark in benchmarks:
        for corpus in corpora:
            calls.append(compare_records(benchmark, corpus))
    return sorted(calls, key=lambda call: (-call.score, call.left_id, call.right_id))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks_csv")
    parser.add_argument("corpora_csv")
    parser.add_argument("--format", choices=["table", "csv"], default="table")
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)

    calls = audit(args.benchmarks_csv, args.corpora_csv)
    output_handle = open(args.output, "w", newline="", encoding="utf-8") if args.output else sys.stdout
    if args.format == "csv":
        writer = csv.writer(output_handle)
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
        if args.output:
            output_handle.close()
        return 0

    for call in calls:
        fields = ",".join(call.matched_fields) or "-"
        print(
            f"{call.left_id:18s} {call.right_id:18s} "
            f"{call.risk:8s} {call.score:0.3f} {fields} | {call.notes}"
            ,
            file=output_handle,
        )
    if args.output:
        output_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Summarize risk-call CSV files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(path: str | Path, top_n: int = 20) -> dict[str, object]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    by_risk = Counter(row["risk"] for row in rows)
    by_corpus = defaultdict(Counter)
    for row in rows:
        by_corpus[row["corpus"]][row["risk"]] += 1

    high = [row for row in rows if row["risk"] in {"exact", "likely", "possible"}]
    return {
        "path": str(path),
        "calls": len(rows),
        "risk_counts": dict(by_risk),
        "risk_by_corpus": {corpus: dict(counts) for corpus, counts in by_corpus.items()},
        "top_evidence": high[:top_n],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("risk_calls_csv")
    parser.add_argument("--output", default="")
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args(argv)

    summary = summarize(args.risk_calls_csv, top_n=args.top_n)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

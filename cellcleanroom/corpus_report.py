"""Summarize model corpus disclosure evidence."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .io import load_records


def summarize_corpora(path: str | Path) -> dict[str, object]:
    records = load_records(path)
    disclosure = Counter(record.training_disclosure or "unknown" for record in records)
    evidence = Counter(record.evidence_type or "missing" for record in records)
    by_model: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        by_model[record.model_name or record.source]["records"] += 1
        by_model[record.model_name or record.source][f"disclosure:{record.training_disclosure or 'unknown'}"] += 1
        by_model[record.model_name or record.source][f"evidence:{record.evidence_type or 'missing'}"] += 1

    missing_evidence = [
        record.record_id
        for record in records
        if not record.evidence_text or not record.evidence_url
    ]
    completeness = {
        record.record_id: _completeness_score(record)
        for record in records
    }

    return {
        "path": str(path),
        "records": len(records),
        "training_disclosure_counts": dict(disclosure),
        "evidence_type_counts": dict(evidence),
        "by_model": {model: dict(counts) for model, counts in by_model.items()},
        "missing_evidence_records": missing_evidence,
        "completeness_scores": completeness,
    }


def _completeness_score(record) -> dict[str, object]:
    fields = {
        "stable_identifier": any([record.doi, record.geo_accession, record.bioproject, record.cellxgene_dataset_id]),
        "release_version": bool(record.release_version),
        "inclusion_filter": bool(record.inclusion_filter),
        "exclusion_filter": bool(record.exclusion_filter),
        "evidence_text": bool(record.evidence_text),
        "evidence_url": bool(record.evidence_url),
    }
    disclosure_bonus = {
        "complete": 2,
        "partial": 1,
        "summary": 0,
        "unknown": -1,
        "": -1,
    }.get(record.training_disclosure, 0)
    raw = sum(1 for value in fields.values() if value) + disclosure_bonus
    score = max(0, min(raw / 8, 1))
    return {
        "score": round(score, 3),
        "training_disclosure": record.training_disclosure or "unknown",
        "fields": fields,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpora_csv")
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)

    summary = summarize_corpora(args.corpora_csv)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Rank consequence-experiment candidates from contamination calls."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .io import load_records
from .records import DatasetRecord


CALL_WEIGHTS = {"exact": 4.0, "likely": 3.0, "possible": 1.0}


def build_consequence_candidates(
    target_records: list[DatasetRecord],
    target_calls: list[dict[str, str]],
    ncbi_records: list[DatasetRecord] | None = None,
    ncbi_calls: list[dict[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Build ranked study candidates for expression-level follow-up."""

    groups: dict[str, dict[str, object]] = {}
    target_by_id = {record.record_id: record for record in target_records}
    ncbi_by_id = {record.record_id: record for record in ncbi_records or []}

    for record in target_records:
        key = _study_key(record)
        candidate = groups.setdefault(key, _new_candidate(key, record, "target_benchmark"))
        candidate["n_records"] = int(candidate["n_records"]) + 1
        _add_stable_ids(candidate, record)

    for call in target_calls:
        risk = call.get("risk", "")
        if risk not in CALL_WEIGHTS:
            continue
        record = target_by_id.get(call.get("benchmark", ""))
        if not record:
            continue
        candidate = groups.setdefault(_study_key(record), _new_candidate(_study_key(record), record, "target_benchmark"))
        _add_call(candidate, call)

    for call in ncbi_calls or []:
        risk = call.get("risk", "")
        if risk not in CALL_WEIGHTS:
            continue
        record = ncbi_by_id.get(call.get("benchmark", ""))
        if not record:
            continue
        key = _study_key(record)
        candidate = groups.setdefault(key, _new_candidate(key, record, "ncbi_geo"))
        candidate["n_records"] = int(candidate["n_records"]) + 1
        _add_stable_ids(candidate, record)
        _add_call(candidate, call)

    candidates = []
    for candidate in groups.values():
        risk_counts: Counter[str] = candidate.pop("_risk_counts")  # type: ignore[assignment]
        exact_corpora: set[str] = candidate.pop("_exact_corpora")  # type: ignore[assignment]
        likely_corpora: set[str] = candidate.pop("_likely_corpora")  # type: ignore[assignment]
        possible_corpora: set[str] = candidate.pop("_possible_corpora")  # type: ignore[assignment]
        stable_ids: set[str] = candidate.pop("_stable_ids")  # type: ignore[assignment]

        candidate["exact_overlaps"] = risk_counts["exact"]
        candidate["likely_overlaps"] = risk_counts["likely"]
        candidate["possible_overlaps"] = risk_counts["possible"]
        candidate["exact_corpora"] = "; ".join(sorted(exact_corpora))
        candidate["likely_corpora"] = "; ".join(sorted(likely_corpora))
        candidate["possible_corpora"] = "; ".join(sorted(possible_corpora))
        candidate["stable_ids"] = "; ".join(sorted(stable_ids))
        candidate["priority_score"] = round(_priority_score(candidate), 3)
        candidate["readiness"] = _readiness(candidate)
        candidate["recommended_next_step"] = _recommended_next_step(candidate)
        candidates.append(candidate)

    return sorted(candidates, key=lambda item: (-float(item["priority_score"]), str(item["study_title"])))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-records", default="outputs/final_lightweight_run/target_benchmarks.csv")
    parser.add_argument("--target-calls", default="outputs/final_lightweight_run/target_vs_corpus_calls.csv")
    parser.add_argument("--ncbi-records", default="outputs/final_lightweight_run/ncbi_geo.csv")
    parser.add_argument("--ncbi-calls", default="outputs/final_lightweight_run/ncbi_geo_vs_corpus_calls.csv")
    parser.add_argument("--out-dir", default="outputs/phase2_consequence_plan")
    args = parser.parse_args(argv)

    target_records = load_records(args.target_records)
    ncbi_records = load_records(args.ncbi_records) if Path(args.ncbi_records).exists() else []
    candidates = build_consequence_candidates(
        target_records=target_records,
        target_calls=_load_calls(args.target_calls),
        ncbi_records=ncbi_records,
        ncbi_calls=_load_calls(args.ncbi_calls) if Path(args.ncbi_calls).exists() else [],
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidate_csv = out_dir / "consequence_candidates.csv"
    _write_candidates(candidates, candidate_csv)

    summary = {
        "candidates": len(candidates),
        "top_candidates": candidates[:5],
        "counts_by_readiness": dict(Counter(str(item["readiness"]) for item in candidates)),
    }
    (out_dir / "consequence_plan_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote {len(candidates)} consequence candidates to {candidate_csv}")
    return 0


def _load_calls(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_candidates(candidates: list[dict[str, object]], path: Path) -> None:
    fieldnames = [
        "study_key",
        "study_title",
        "source_family",
        "n_records",
        "exact_overlaps",
        "likely_overlaps",
        "possible_overlaps",
        "exact_corpora",
        "likely_corpora",
        "possible_corpora",
        "stable_ids",
        "priority_score",
        "readiness",
        "recommended_next_step",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow({field: candidate.get(field, "") for field in fieldnames})


def _study_key(record: DatasetRecord) -> str:
    return record.doi or record.geo_accession or record.bioproject or record.record_id


def _new_candidate(key: str, record: DatasetRecord, source_family: str) -> dict[str, object]:
    return {
        "study_key": key,
        "study_title": record.title or record.dataset_name,
        "source_family": source_family,
        "n_records": 0,
        "_risk_counts": Counter(),
        "_exact_corpora": set(),
        "_likely_corpora": set(),
        "_possible_corpora": set(),
        "_stable_ids": set(),
    }


def _add_stable_ids(candidate: dict[str, object], record: DatasetRecord) -> None:
    stable_ids: set[str] = candidate["_stable_ids"]  # type: ignore[assignment]
    for label, value in (
        ("doi", record.doi),
        ("geo", record.geo_accession),
        ("sra", record.sra_accession),
        ("bioproject", record.bioproject),
        ("cellxgene", record.cellxgene_dataset_id),
    ):
        if value:
            stable_ids.add(f"{label}:{value}")


def _add_call(candidate: dict[str, object], call: dict[str, str]) -> None:
    risk_counts: Counter[str] = candidate["_risk_counts"]  # type: ignore[assignment]
    risk = call.get("risk", "")
    risk_counts[risk] += 1
    corpus = call.get("corpus", "")
    if risk == "exact":
        corpora: set[str] = candidate["_exact_corpora"]  # type: ignore[assignment]
        corpora.add(corpus)
    elif risk == "likely":
        corpora = candidate["_likely_corpora"]  # type: ignore[assignment]
        corpora.add(corpus)
    elif risk == "possible":
        corpora = candidate["_possible_corpora"]  # type: ignore[assignment]
        corpora.add(corpus)


def _priority_score(candidate: dict[str, object]) -> float:
    score = (
        float(candidate["exact_overlaps"]) * CALL_WEIGHTS["exact"]
        + float(candidate["likely_overlaps"]) * CALL_WEIGHTS["likely"]
        + float(candidate["possible_overlaps"]) * CALL_WEIGHTS["possible"]
        + min(float(candidate["n_records"]), 25.0) * 0.05
    )
    stable_ids = str(candidate.get("stable_ids", ""))
    if "geo:" in stable_ids:
        score += 2.0
    if "cellxgene:" in stable_ids:
        score += 0.5
    return score


def _readiness(candidate: dict[str, object]) -> str:
    stable_ids = str(candidate.get("stable_ids", ""))
    if int(candidate.get("exact_overlaps", 0)) > 0 and "geo:" in stable_ids:
        return "matrix_probe_ready"
    if int(candidate.get("exact_overlaps", 0)) > 0 and "cellxgene:" in stable_ids:
        return "cellxgene_matrix_needed"
    if int(candidate.get("exact_overlaps", 0)) > 0:
        return "exact_metadata_ready"
    if int(candidate.get("possible_overlaps", 0)) > 0:
        return "manual_review_first"
    return "not_ready"


def _recommended_next_step(candidate: dict[str, object]) -> str:
    readiness = candidate["readiness"]
    if readiness == "matrix_probe_ready":
        return "Probe public matrix files and run a small contaminated-vs-clean consequence experiment."
    if readiness == "cellxgene_matrix_needed":
        return "Use CELLxGENE dataset ids to materialize a compact expression subset before benchmarking."
    if readiness == "exact_metadata_ready":
        return "Resolve matrix accessions or portal dataset ids for expression-level confirmation."
    if readiness == "manual_review_first":
        return "Manually verify fuzzy evidence before using this study in a consequence experiment."
    return "Keep as background corpus coverage."


if __name__ == "__main__":
    raise SystemExit(main())

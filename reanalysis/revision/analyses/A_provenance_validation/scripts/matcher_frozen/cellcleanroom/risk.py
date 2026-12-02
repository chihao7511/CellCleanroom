"""Contamination risk scoring."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from .records import DatasetRecord, normalize_text


@dataclass(frozen=True)
class RiskCall:
    """Evidence-backed contamination risk call."""

    left_id: str
    right_id: str
    risk: str
    score: float
    matched_fields: tuple[str, ...]
    notes: str


def compare_records(left: DatasetRecord, right: DatasetRecord) -> RiskCall:
    """Compare two records and assign a conservative contamination risk."""

    exact_fields = _exact_accession_matches(left, right)
    if exact_fields:
        return RiskCall(
            left.record_id,
            right.record_id,
            "exact",
            1.0,
            tuple(exact_fields),
            "Shared stable accession or publication identifier.",
        )

    fuzzy_score, fuzzy_fields = _fuzzy_metadata_score(left, right)
    if fuzzy_score >= 0.78 and _has_specific_fuzzy_evidence(fuzzy_fields):
        return RiskCall(
            left.record_id,
            right.record_id,
            "likely",
            round(fuzzy_score, 3),
            tuple(fuzzy_fields),
            "Strong fuzzy metadata agreement without an exact shared accession.",
        )
    if fuzzy_score >= 0.52 and _has_specific_fuzzy_evidence(fuzzy_fields):
        return RiskCall(
            left.record_id,
            right.record_id,
            "possible",
            round(fuzzy_score, 3),
            tuple(fuzzy_fields),
            "Partial metadata agreement; manual review recommended.",
        )

    if _corpus_disclosure_is_limited(right):
        return RiskCall(
            left.record_id,
            right.record_id,
            "unknown",
            round(fuzzy_score, 3),
            tuple(fuzzy_fields),
            "Model corpus disclosure is incomplete; absence of overlap evidence is not evidence of cleanliness.",
        )

    if _metadata_is_sparse(left) or _metadata_is_sparse(right):
        return RiskCall(
            left.record_id,
            right.record_id,
            "unknown",
            round(fuzzy_score, 3),
            tuple(fuzzy_fields),
            "Insufficient metadata to make a clean call.",
        )

    return RiskCall(
        left.record_id,
        right.record_id,
        "clean",
        round(fuzzy_score, 3),
        tuple(fuzzy_fields),
        "No overlap evidence in the available metadata.",
    )


def _exact_accession_matches(left: DatasetRecord, right: DatasetRecord) -> list[str]:
    left_items = left.accession_items()
    right_items = right.accession_items()
    return [
        field
        for field, value in left_items.items()
        if field in right_items and value == right_items[field]
    ]


def _fuzzy_metadata_score(left: DatasetRecord, right: DatasetRecord) -> tuple[float, list[str]]:
    weighted_scores: list[tuple[float, float, str]] = []
    fields = [
        ("title", 0.26),
        ("dataset_name", 0.18),
        ("authors", 0.12),
        ("tissue", 0.10),
        ("disease", 0.08),
        ("assay", 0.08),
        ("organism", 0.06),
        ("year", 0.06),
        ("n_cells", 0.06),
    ]

    for field_name, weight in fields:
        left_value = normalize_text(getattr(left, field_name, ""))
        right_value = normalize_text(getattr(right, field_name, ""))
        if not left_value or not right_value:
            continue
        if field_name in {"year", "n_cells"}:
            similarity = 1.0 if left_value == right_value else 0.0
        else:
            similarity = SequenceMatcher(None, left_value, right_value).ratio()
        if similarity >= 0.65:
            weighted_scores.append((similarity, weight, field_name))

    if not weighted_scores:
        return 0.0, []

    total_weight = sum(weight for _, weight, _ in weighted_scores)
    score = sum(similarity * weight for similarity, weight, _ in weighted_scores)
    normalized = score / min(total_weight + 0.2, 1.0)
    matched_fields = [field_name for _, _, field_name in weighted_scores]
    return min(normalized, 1.0), matched_fields


def _metadata_is_sparse(record: DatasetRecord) -> bool:
    informative = [
        record.doi,
        record.pmid,
        record.geo_accession,
        record.sra_accession,
        record.bioproject,
        record.title,
        record.authors,
        record.tissue,
        record.assay,
    ]
    return sum(bool(str(value).strip()) for value in informative) < 3


def _corpus_disclosure_is_limited(record: DatasetRecord) -> bool:
    if record.role != "corpus":
        return False
    disclosure = normalize_text(record.training_disclosure)
    return disclosure in {"", "unknown", "summary", "partial"}


def _has_specific_fuzzy_evidence(fields: list[str]) -> bool:
    specific = {"title", "dataset_name", "authors", "n_cells"}
    return bool(specific.intersection(fields))

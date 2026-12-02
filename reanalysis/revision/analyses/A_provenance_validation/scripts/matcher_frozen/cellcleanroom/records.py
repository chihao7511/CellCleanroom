"""Metadata records for atlas genealogy."""

from __future__ import annotations

from dataclasses import dataclass, field


ACCESSION_FIELDS = (
    "doi",
    "pmid",
    "geo_accession",
    "sra_accession",
    "ena_accession",
    "bioproject",
    "arrayexpress_accession",
    "cellxgene_dataset_id",
    "hca_project_id",
    "scp_study_id",
)


@dataclass(frozen=True)
class DatasetRecord:
    """A compact metadata record for a dataset, benchmark, or model corpus."""

    record_id: str
    source: str
    dataset_name: str
    role: str = "unknown"
    model_name: str = ""
    model_version: str = ""
    corpus_name: str = ""
    training_disclosure: str = ""
    doi: str = ""
    pmid: str = ""
    geo_accession: str = ""
    sra_accession: str = ""
    ena_accession: str = ""
    bioproject: str = ""
    arrayexpress_accession: str = ""
    cellxgene_dataset_id: str = ""
    hca_project_id: str = ""
    scp_study_id: str = ""
    organism: str = ""
    tissue: str = ""
    disease: str = ""
    assay: str = ""
    technology: str = ""
    n_cells: str = ""
    n_samples: str = ""
    n_donors: str = ""
    year: str = ""
    authors: str = ""
    title: str = ""
    license: str = ""
    url: str = ""
    evidence_type: str = ""
    evidence_text: str = ""
    evidence_url: str = ""
    release_version: str = ""
    inclusion_filter: str = ""
    exclusion_filter: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    def normalized(self, field_name: str) -> str:
        value = getattr(self, field_name, "")
        return normalize_text(value)

    def accession_items(self) -> dict[str, str]:
        return {
            name: normalize_accession(getattr(self, name, ""))
            for name in ACCESSION_FIELDS
            if normalize_accession(getattr(self, name, ""))
        }


def normalize_accession(value: str) -> str:
    """Normalize an accession-like field while preserving useful punctuation."""

    return str(value or "").strip().lower()


def normalize_text(value: str) -> str:
    """Normalize free text for conservative fuzzy matching."""

    text = str(value or "").lower().strip()
    text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.split())

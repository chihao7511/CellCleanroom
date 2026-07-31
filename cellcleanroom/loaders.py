"""Public metadata loaders for preanalysis."""

from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import requests

from .records import DatasetRecord


CELLXGENE_DATASETS_INDEX = "https://api.cellxgene.cziscience.com/dp/v1/datasets/index"
CELLXGENE_COLLECTIONS = "https://api.cellxgene.cziscience.com/curation/v1/collections"
HCA_PROJECTS = "https://service.azul.data.humancellatlas.org/index/projects"
NCBI_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
NCBI_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def fetch_json(url: str, timeout: int = 60) -> Any:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_cellxgene_dataset_index(limit: int | None = None) -> list[DatasetRecord]:
    """Fetch public CZ CELLxGENE Discover dataset metadata."""

    payload = fetch_json(CELLXGENE_DATASETS_INDEX)
    if limit is not None:
        payload = payload[:limit]

    records = []
    for item in payload:
        record = DatasetRecord(
            record_id=f"cellxgene:{item.get('id') or item.get('dataset_id')}",
            source="CELLxGENE Discover",
            dataset_name=item.get("name", "") or item.get("title", ""),
            role="atlas",
            cellxgene_dataset_id=item.get("id", "") or item.get("dataset_id", ""),
            organism=_labels(item.get("organism")),
            tissue=_labels(item.get("tissue")),
            disease=_labels(item.get("disease")),
            assay=_labels(item.get("assay")),
            n_cells=str(item.get("cell_count", "") or ""),
            url=item.get("explorer_url", ""),
            extra={
                "collection_id": str(item.get("collection_id", "") or ""),
                "collection_name": str(item.get("collection_name", "") or ""),
            },
        )
        records.append(record)
    return records


def fetch_cellxgene_collections(limit: int | None = None) -> list[DatasetRecord]:
    """Fetch public CELLxGENE collections and flatten their datasets."""

    params_url = f"{CELLXGENE_COLLECTIONS}?visibility=PUBLIC"
    payload = fetch_json(params_url)
    if limit is not None:
        payload = payload[:limit]

    records = []
    for collection in payload:
        collection_id = collection.get("collection_id", "")
        doi = collection.get("doi", "") or ""
        year = _year_from_date(collection.get("published_at") or collection.get("created_at"))
        for dataset in collection.get("datasets", []):
            dataset_id = dataset.get("dataset_id", "")
            records.append(
                DatasetRecord(
                    record_id=f"cellxgene:{dataset_id}",
                    source="CELLxGENE Discover",
                    dataset_name=dataset.get("title") or dataset.get("name", ""),
                    role="atlas",
                    doi=doi,
                    cellxgene_dataset_id=dataset_id,
                    organism=_labels(dataset.get("organism")),
                    tissue=_labels(dataset.get("tissue")),
                    disease=_labels(dataset.get("disease")),
                    assay=_labels(dataset.get("assay")),
                    n_cells=str(dataset.get("cell_count", "") or ""),
                    year=year,
                    authors=collection.get("contact_name", "") or "",
                    title=collection.get("name", "") or "",
                    url=f"https://cellxgene.cziscience.com/collections/{collection_id}",
                    extra={"collection_id": collection_id},
                )
            )
    return records


def fetch_hca_projects(limit: int | None = 100) -> list[DatasetRecord]:
    """Fetch lightweight HCA Data Portal project metadata."""

    records: list[DatasetRecord] = []
    page_size = min(limit or 75, 75)
    url = f"{HCA_PROJECTS}?size={page_size}"
    while url and (limit is None or len(records) < limit):
        payload = _fetch_hca_json(url)
        for hit in payload.get("hits", []):
            project = (hit.get("projects") or [{}])[0]
            publications = project.get("publications") or []
            publication = publications[0] if publications else {}
            protocols = hit.get("protocols") or []
            records.append(
                DatasetRecord(
                    record_id=f"hca:{project.get('projectId') or hit.get('entryId')}",
                    source="HCA Data Portal",
                    dataset_name=project.get("projectTitle", ""),
                    role="atlas",
                    doi=publication.get("doi", "") or "",
                    hca_project_id=project.get("projectId", "") or hit.get("entryId", ""),
                    organism=_project_values(hit, "genusSpecies"),
                    tissue=_project_values(hit, "organ"),
                    disease=_project_values(hit, "disease"),
                    assay=_protocol_values(protocols, "libraryConstructionApproach"),
                    n_cells=str(project.get("estimatedCellCount", "") or ""),
                    authors=_contributors(project.get("contributors") or []),
                    title=project.get("projectTitle", ""),
                    url=f"https://data.humancellatlas.org/explore/projects/{project.get('projectId', '')}",
                    extra={
                        "data_use_restriction": str(project.get("dataUseRestriction", "") or ""),
                        "bionetwork": "; ".join(
                            str(item) for item in project.get("bionetworkName", []) if item
                        ),
                    },
                )
            )
            if limit is not None and len(records) >= limit:
                break
        url = payload.get("pagination", {}).get("next")
    return records


def _fetch_hca_json(url: str) -> Any:
    """Fetch an HCA page, retrying with smaller first-page sizes when needed."""

    try:
        return fetch_json(url)
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code != 400 or "size=" not in url:
            raise
        for page_size in (50, 25, 10):
            downgraded_url = re.sub(r"size=\d+", f"size={page_size}", url)
            try:
                return fetch_json(downgraded_url)
            except requests.HTTPError as retry_error:
                if retry_error.response is None or retry_error.response.status_code != 400:
                    raise
        raise


def fetch_ncbi_geo_by_term(term: str, limit: int = 20) -> list[DatasetRecord]:
    """Search NCBI GEO DataSets by term and return lightweight metadata."""

    ids = _ncbi_search("gds", term, limit)
    if not ids:
        return []
    summaries = _ncbi_summary("gds", ids)
    records = []
    for uid, item in summaries.items():
        if uid == "uids":
            continue
        accession = item.get("accession", "")
        records.append(
            DatasetRecord(
                record_id=f"ncbi_gds:{uid}",
                source="NCBI GEO DataSets",
                dataset_name=item.get("title", ""),
                role="atlas",
                geo_accession=accession,
                organism="; ".join(item.get("taxon", []) if isinstance(item.get("taxon"), list) else []),
                assay=item.get("gdstype", ""),
                n_samples=str(item.get("n_samples", "") or ""),
                year=_year_from_date(item.get("PDAT") or item.get("pdat")),
                title=item.get("title", ""),
                url=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}" if accession else "",
                extra={
                    "ncbi_uid": str(uid),
                    "term": term,
                },
            )
        )
    return records


def fetch_ncbi_sra_by_term(term: str, limit: int = 20) -> list[DatasetRecord]:
    """Search NCBI SRA by term and return lightweight metadata."""

    ids = _ncbi_search("sra", term, limit)
    if not ids:
        return []
    summaries = _ncbi_summary("sra", ids)
    records = []
    for uid, item in summaries.items():
        if uid == "uids":
            continue
        experiment = item.get("experiment", "")
        bioproject = _extract_bioproject(item)
        sra_accession = _extract_accession(experiment, prefix="SRX") or _extract_accession(
            item.get("runs", ""), prefix="SRR"
        )
        records.append(
            DatasetRecord(
                record_id=f"ncbi_sra:{uid}",
                source="NCBI SRA",
                dataset_name=item.get("title", ""),
                role="atlas",
                sra_accession=sra_accession,
                bioproject=bioproject,
                organism=item.get("organism", ""),
                assay=item.get("librarystrategy", ""),
                n_samples="1",
                year=_year_from_date(item.get("PDAT") or item.get("pdat")),
                title=item.get("title", ""),
                url=f"https://www.ncbi.nlm.nih.gov/sra/{sra_accession}" if sra_accession else "",
                extra={
                    "ncbi_uid": str(uid),
                    "term": term,
                },
            )
        )
    return records


def fetch_pubmed_accessions_by_doi(doi: str) -> list[DatasetRecord]:
    """Fetch PubMed-linked accession-like strings for a DOI."""

    pmids = _ncbi_search("pubmed", f"{doi}[doi]", 5)
    records = []
    for pmid in pmids:
        text = _ncbi_fetch_text("pubmed", pmid)
        accessions = _extract_known_accessions(text)
        for accession in sorted(accessions):
            records.append(
                DatasetRecord(
                    record_id=f"pubmed:{pmid}:{accession}",
                    source="NCBI PubMed",
                    dataset_name=f"PubMed accession linked to {doi}",
                    role="atlas",
                    doi=doi,
                    pmid=pmid,
                    geo_accession=accession if accession.startswith("GSE") else "",
                    sra_accession=accession if accession.startswith(("SRP", "SRR", "SRX", "SRS")) else "",
                    bioproject=accession if accession.startswith(("PRJNA", "PRJEB", "PRJDB")) else "",
                    title=f"Accession {accession} linked to DOI {doi}",
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    extra={"accession": accession},
                )
            )
    return records


def write_records_csv(records: list[DatasetRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [name for name in DatasetRecord.__dataclass_fields__ if name != "extra"]
    extra_keys = sorted({key for record in records for key in record.extra})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + extra_keys)
        writer.writeheader()
        for record in records:
            row = {field: getattr(record, field) for field in fields}
            row.update(record.extra)
            writer.writerow(row)


def write_json_summary(summary: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def _labels(values: Any) -> str:
    if not values:
        return ""
    if isinstance(values, str):
        return values
    labels = []
    for value in values:
        if isinstance(value, dict):
            label = value.get("label") or value.get("name")
            if label:
                labels.append(str(label))
        elif value:
            labels.append(str(value))
    return "; ".join(labels)


def _year_from_date(value: str | None) -> str:
    if not value:
        return ""
    text = str(value)
    return text[:4] if len(text) >= 4 and text[:4].isdigit() else ""


def _project_values(hit: dict[str, Any], key: str) -> str:
    values = set()
    for item in hit.get("samples", []) + hit.get("specimens", []) + hit.get("donors", []):
        value = item.get(key)
        if isinstance(value, list):
            values.update(str(v) for v in value if v)
        elif value:
            values.add(str(value))
    return "; ".join(sorted(values))


def _protocol_values(protocols: list[dict[str, Any]], key: str) -> str:
    values = []
    for protocol in protocols:
        value = protocol.get(key)
        if isinstance(value, list):
            values.extend(str(v) for v in value if v)
        elif value:
            values.append(str(value))
    return "; ".join(sorted(set(values)))


def _contributors(contributors: list[dict[str, Any]]) -> str:
    names = [item.get("contactName", "") for item in contributors[:5]]
    return "; ".join(name for name in names if name)


def _ncbi_search(db: str, term: str, limit: int) -> list[str]:
    response = _requests_get_with_retry(
        NCBI_ESEARCH,
        params={"db": db, "term": term, "retmode": "json", "retmax": str(limit)},
        timeout=60,
    )
    return response.json().get("esearchresult", {}).get("idlist", [])


def _ncbi_summary(db: str, ids: list[str]) -> dict[str, Any]:
    response = _requests_get_with_retry(
        NCBI_ESUMMARY,
        params={"db": db, "id": ",".join(ids), "retmode": "json"},
        timeout=60,
    )
    return response.json().get("result", {})


def _ncbi_fetch_text(db: str, identifier: str) -> str:
    response = _requests_get_with_retry(
        NCBI_EFETCH,
        params={"db": db, "id": identifier, "retmode": "text", "rettype": "abstract"},
        timeout=60,
    )
    return response.text


def _requests_get_with_retry(url: str, params: dict[str, str], timeout: int) -> requests.Response:
    last_response: requests.Response | None = None
    for attempt in range(5):
        response = requests.get(url, params=params, timeout=timeout)
        if response.status_code not in {429, 500, 502, 503, 504}:
            response.raise_for_status()
            return response
        last_response = response
        time.sleep(1.0 + attempt * 1.5)
    assert last_response is not None
    last_response.raise_for_status()
    return last_response


def _extract_accession(text: str, prefix: str) -> str:
    match = re.search(rf"\b{re.escape(prefix)}\d+\b", str(text or ""))
    return match.group(0) if match else ""


def _extract_bioproject(item: dict[str, Any]) -> str:
    text = " ".join(str(item.get(key, "")) for key in ("bioproject", "summary", "study", "runs"))
    return _extract_accession(text, "PRJNA") or _extract_accession(text, "PRJEB") or _extract_accession(text, "PRJDB")


def _extract_known_accessions(text: str) -> set[str]:
    patterns = [
        r"\bGSE\d+\b",
        r"\bGSM\d+\b",
        r"\bSRP\d+\b",
        r"\bSRR\d+\b",
        r"\bSRX\d+\b",
        r"\bSRS\d+\b",
        r"\bPRJNA\d+\b",
        r"\bPRJEB\d+\b",
        r"\bPRJDB\d+\b",
        r"\bE-MTAB-\d+\b",
    ]
    accessions = set()
    for pattern in patterns:
        accessions.update(re.findall(pattern, text or ""))
    return accessions

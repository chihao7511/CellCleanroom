"""Shared helpers for workstream A (stdlib only). See ../PROTOCOL.md (A-v1)."""
import csv, datetime, hashlib, json, os, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, LOGS = ROOT / "data", ROOT / "results", ROOT / "logs"
REV = ROOT.parent.parent  # .../as_revision_20261102
REPO = REV.parent.parent
INPUT_SOURCES = {
    "cellxgene_collections.json": REV / "provenance_validation_v2/sources/cellxgene_collections.json",
    "uce_training_inventory.csv": REV / "provenance_work/uce_inventory_v1/training_inventory.csv",
    "sccello_DATASET_PRESENCE.tsv": REV / "training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv",
    "geneformer_inventory.csv": REV / "provenance_validation_v2/geneformer_inventory.csv",
}
MATCHER_SOURCES = {n: REPO / "cellcleanroom" / n for n in ("risk.py", "records.py", "io.py")}
MATCHER_SHA = {
    "risk.py": "064282f4364f99c69dd4485d4407684433e8e740d94ad2e5013e758664ba3a18",
    "records.py": "d637492546c4a8079c24e547f51aea308981eb02b3241fbeeaea8e9b19c18ab6",
    "io.py": "c2ef779f58e82bb04ac9b992d062a2d5ac41dbea3255f136d48d679f250a2b58",
}
CUTOFFS = {  # protocol section 2 / 8
    "UCE33L": {"C_reg": "2023-07-10", "C_art": "2023-11-29"},
    "scCello": {"C_reg": "2023-07-25", "C_art": "2023-07-25"},
    "GeneformerV1": {"C_reg": None, "C_art": "2021-12-31"},
}
SEED = 20261125
N_BOOT = 2000
POSSIBLE_GRID = [0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70]
LIKELY_GRID = [0.55, 0.60, 0.65, 0.70, 0.75, 0.78, 0.80, 0.85, 0.90]
ACCESSION_FIELDS = ("doi", "pmid", "geo_accession", "sra_accession", "ena_accession", "bioproject",
                    "arrayexpress_accession", "cellxgene_dataset_id", "hca_project_id", "scp_study_id")
PRIMARY_PATTERNS = [
    r"integrat", r"meta-analy", r"meta analy", r"metaanaly", r"harmoni[sz]", r"compendium", r"atlas of atlases",
    r"publicly available", r"public(ly)? (data|dataset|datasets|single)", r"previously (published|reported|generated)",
    r"published (data|dataset|datasets|studies)", r"existing (data|dataset|datasets)", r"re-?analy", r"re-?process",
    r"curated", r"compil", r"aggregat", r"cross-study", r"across studies", r"multiple studies", r"multi-study",
    r"\bcensus\b", r"foundation model", r"benchmark", r"pan-?cancer", r"reference mapping", r"label transfer",
    r"\bv\d(\.\d)?\b", r"\b2\.0\b", r"\bextended\b", r"\bextension\b", r"\bexpanded\b", r"\bupdated?\b",
]
BROAD_EXTRA = [r"atlas", r"consorti", r"\breference\b"]
UCE_SPECIES = {"human": "Homo sapiens", "mouse": "Mus musculus", "zebrafish": "Danio rerio",
               "macaca_fascicularis": "Macaca fascicularis", "macaca_mulatta": "Macaca mulatta",
               "pig": "Sus scrofa", "frog": "Xenopus tropicalis", "mouse_lemur": "Microcebus murinus"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fold(text):
    text = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


def norm_doi(value):
    value = str(value or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if value.startswith(prefix):
            value = value[len(prefix):]
    return value.strip()


def load_collections():
    return json.loads((DATA / "inputs/cellxgene_collections.json").read_text())


def gse_links(collection):
    found = set()
    for link in collection.get("links") or []:
        found |= set(re.findall(r"GSE\d+", (link.get("link_url") or "") + " " + (link.get("link_name") or "")))
    return sorted(found, key=lambda a: int(a[3:]))


def build_families(collections):
    """Collections merged by lower-cased DOI; no-DOI collections stay single. Deterministic ids."""
    groups = {}
    for c in sorted(collections, key=lambda c: c["collection_id"]):
        doi = norm_doi(c.get("doi"))
        key = "doi:" + doi if doi else "collection:" + c["collection_id"]
        groups.setdefault(key, []).append(c)
    families = []
    for i, key in enumerate(sorted(groups), start=1):
        members = groups[key]
        datasets = [d for c in members for d in c["datasets"]]
        organisms = sorted({o["label"] for d in datasets for o in d.get("organism") or []})
        families.append({
            "family_id": f"F{i:04d}", "family_key": key, "doi": key[4:] if key.startswith("doi:") else "",
            "collection_ids": [c["collection_id"] for c in members],
            "collection_names": [c["name"] for c in members],
            "published_at": [c["published_at"] for c in members],
            "dataset_ids": [d["dataset_id"] for d in datasets],
            "n_datasets": len(datasets),
            "n_human_datasets": sum("Homo sapiens" in [o["label"] for o in d.get("organism") or []] for d in datasets),
            "organisms": organisms, "in_scope": "Homo sapiens" in organisms,
            "tissues": sorted({t["label"] for d in datasets for t in d.get("tissue") or []}),
            "gse": sorted({g for c in members for g in gse_links(c)}, key=lambda a: int(a[3:])),
            "members": members,
        })
    return families


def author_families(authors):
    """Family names in source order from Crossref/CxG author dicts."""
    out = []
    for a in authors or []:
        name = a.get("family") or a.get("name") or ""
        if name.strip():
            out.append(" ".join(name.split()))
    return out


def author_keys(authors):
    keys = []
    for a in authors or []:
        fam = fold(a.get("family") or "")
        given = fold(a.get("given") or "")
        if fam:
            keys.append(fam + "|" + (given[:1] if given else ""))
    return keys


def complete_date(parts):
    """[Y], [Y, M] or [Y, M, D] -> earliest possible ISO date."""
    if not parts or not parts[0]:
        return None
    y = int(parts[0]); m = int(parts[1]) if len(parts) > 1 and parts[1] else 1
    d = int(parts[2]) if len(parts) > 2 and parts[2] else 1
    try:
        return datetime.date(y, m, d).isoformat()
    except ValueError:
        return None


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})

"""Study-level documented provenance status of the lung cohort (protocol section 10).
Runs on the local mirror; reads three pinned local files; no model, no data matrix.
Usage: python3 08_provenance_status.py <as_revision_root> <output_dir>"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FULL, CORE = "9f222629-9e39-47d0-b83f-e08d610c7479", "066943a2-fdac-4b29-b348-40cede398e4e"
FILES = {"uce": "provenance_work/uce_inventory_v1/training_inventory.csv",
         "sccello": "training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv",
         "geneformer": "revision_local/A_provenance_validation/results/geneformer_citation_truth.tsv"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(path, delimiter):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


uce = rows(ROOT / FILES["uce"], ",")
sccello = rows(ROOT / FILES["sccello"], "\t")
gf = rows(ROOT / FILES["geneformer"], "\t")
uce_hit = {i: [r for r in uce if r["Dataset (CxG ID)"] == i] for i in (FULL, CORE)}
sc_hit = {i: [r for r in sccello if r["cell_dataset_id"] == i] for i in (FULL, CORE)}
gf_hit = [r for r in gf if r["first_surname"] == "Habermann" or "GSE135893" in r["citation"]]
table = []
for name, key in (("HLCA full", FULL), ("HLCA core", CORE)):
    u, s = uce_hit[key], sc_hit[key]
    table.append(dict(item=name, identifier=key, inventory="UCE training inventory (training_inventory.csv)",
        listed=bool(u), detail="; ".join(f"num_cells={r['num_cells']}, num_genes={r['num_genes']}, documented_label={r['documented_label']}, "
                                         f"submitted_checkpoint_label={r['submitted_checkpoint_label']}" for r in u) or "dataset ID not listed"))
    table.append(dict(item=name, identifier=key, inventory="scCello runtime corpus projection (runtime_DATASET_PRESENCE.tsv)",
        listed=bool(s), detail="; ".join(f"rows={r['rows']}, donor_categories={r['nonnull_local_donor_categories']}, coverage={r['coverage']}, "
                                         f"checkpoint_membership={r['checkpoint_membership']}" for r in s) or "dataset ID not listed"))
table.append(dict(item="Habermann et al. 2020 (Sci Adv 6:eaba1972; GSE135893)", identifier="10.1126/sciadv.aba1972",
    inventory="Geneformer Genecorpus-30M citation list (geneformer_citation_truth.tsv)", listed=bool(gf_hit),
    detail="; ".join(f"citation_id={r['citation_id']}, resolved_doi={r['resolved_doi']}, label={r['label']}" for r in gf_hit) or "citation not listed"))
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "provenance_status.tsv").open("x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]), delimiter="\t")
    w.writeheader()
    w.writerows(table)
record = dict(utc=datetime.now(timezone.utc).isoformat(), cohort="HLCA core, study Banovich_Kropski_2020 (27 donors, 27,000 cells)",
    inputs={k: dict(path=v, sha256=sha(ROOT / v)) for k, v in FILES.items()}, table=table,
    reading=[
        "UCE: the HLCA full dataset ID is in the documented training inventory (label TRAINING_DATASET_LISTED_FOR_PAPER_MODEL; "
        "checkpoint label UNKNOWN). The HLCA core dataset ID is not listed separately; the core cells are a subset of the full object.",
        "scCello: the HLCA full dataset ID is present in the frozen corpus projection; checkpoint membership is recorded as UNKNOWN.",
        "Geneformer: the Habermann et al. 2020 study is cited in the Genecorpus-30M source list. The HLCA study "
        "Banovich_Kropski_2020 contains that laboratory's control donors as re-distributed by the HLCA; which of the 27 donors used here "
        "were part of the 2020 GEO release was not resolved.",
        "scGPT CP: no dataset-level inventory was examined in this workstream."],
    limits="Study/dataset-level documentation only. Whether any individual cell of this cohort was in any model's training data is "
           "unknown (the inventories list 1,176,083 and 837,055 cells/rows for an object that now holds 2,282,447 cells). "
           "No causal statement about pre-training exposure follows from this cohort.")
with (OUT / "PROVENANCE_STATUS.json").open("x") as f:
    json.dump(record, f, indent=2)
    f.write("\n")
print(json.dumps(table, indent=1))

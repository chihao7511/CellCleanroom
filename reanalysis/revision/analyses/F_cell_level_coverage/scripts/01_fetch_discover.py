"""F01 - retrieve public CELLxGENE Discover curation-API metadata (no expression data).
Retrieval and hashing only; nothing is joined or analysed here."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

raw = F + "/data/raw/discover"
os.makedirs(raw + "/versions", exist_ok=True)
log = lambda *a: print(utcnow(), *a, flush=True)

# id list: corpus IDs, inventory IDs, every dataset of a family that is POSITIVE for either model, cohort collections
snap = json.load(open(SNAPSHOT))
c2d = {c["collection_id"]: [d["dataset_id"] for d in c["datasets"]] for c in snap}
ids = set(r["cell_dataset_id"] for r in read_tsv(SCCELLO_DS) if r["dataset_id_is_null"] == "False")
n_sc = len(ids)
uce = [r for r in read_tsv(UCE_INV, ",")]
uce_ids = set(r["Dataset (CxG ID)"] for r in uce if r["From CZI Cell X Gene Census"] == "yes")
ids |= uce_ids
for r in read_tsv(TRUTH):
    if r["UCE33L_label"] == "POSITIVE" or r["scCello_label"] == "POSITIVE":
        for c in r["collection_ids"].split(";"):
            ids.update(c2d.get(c.strip(), []))
cohort_cols = set()
for r in read_tsv(COHORT):
    try:
        ev = json.loads(r["evidence"])
    except Exception:
        continue
    if ev.get("collection_id"):
        cohort_cols.add(ev["collection_id"])
cohort_cols.add("6f6d381a-7701-4781-935c-db10d30de293")  # HLCA collection (resolved below from the dataset record if different)
for c in cohort_cols:
    ids.update(c2d.get(c, []))
ids |= {"9f222629-9e39-47d0-b83f-e08d610c7479", "066943a2-fdac-4b29-b348-40cede398e4e"}
log("ids", len(ids), "sccello", n_sc, "uce_cxg", len(uce_ids))

for name, url in [("collections_all", API + "/collections"), ("datasets_all", API + "/datasets"),
                  ("census_release_directory", "https://census.cellxgene.cziscience.com/cellxgene-census/v1/release.json")]:
    b, st = fetch(url, "discover" if "api." in url else "census_directory", name, raw + "/" + name + ".json", timeout=600)
    log(name, st, None if b is None else len(b))

ok = bad = 0
for i, d in enumerate(sorted(ids)):
    b, st = fetch(API + "/datasets/" + d + "/versions", "discover_versions", d, raw + "/versions/" + d + ".json")
    if b is None:
        bad += 1
        log("FAILED", d, st)
    else:
        ok += 1
    if i % 50 == 0:
        log("progress", i, ok, bad)
log("done versions ok", ok, "failed", bad)
json.dump({"utc": utcnow(), "n_ids": len(ids), "ok": ok, "failed": bad, "ids": sorted(ids)},
          open(F + "/data/raw/discover/FETCH_COMPLETE.json", "w"), indent=1)

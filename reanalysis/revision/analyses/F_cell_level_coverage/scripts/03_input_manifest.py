"""F03 - hash every input (fixed and retrieved). No parsing of retrieved content beyond hashing."""
import os, sys, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

fixed = [SCCELLO_DS, SCCELLO_DONOR, R + "/training_corpus_projection_actual_readback_v1/READBACK.json",
         R + "/training_corpus_projection_actual_readback_v1/runtime_FINAL_SEAL.json", UCE_INV,
         A + "/PROTOCOL.md", SNAPSHOT, TRUTH, COHORT,
         D + "/results/provenance/PROVENANCE_STATUS.json", D + "/results/provenance/MEMBERSHIP_IN_FULL_OBJECT.json",
         LUNG_ASSIGN, HLCA_OBS, R + "/provenance_validation_v2/geneformer_inventory.csv"]
m = {"created_utc": utcnow(), "fixed_inputs": [], "retrieved": {}, "docs": []}
for p in fixed:
    m["fixed_inputs"].append({"path": os.path.relpath(p, R), "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
raw = F + "/data/raw/discover"
for n in ["datasets_all.json", "collections_all.json", "census_release_directory.json", "FETCH_COMPLETE.json"]:
    p = raw + "/" + n
    m["retrieved"][n] = {"path": os.path.relpath(p, F), "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
lines = []
for n in sorted(os.listdir(raw + "/versions")):
    lines.append("%s  %s" % (sha256_file(raw + "/versions/" + n), n))
open(F + "/data/raw/discover/VERSIONS_SHA256SUMS.txt", "w").write("\n".join(lines) + "\n")
m["retrieved"]["versions"] = {"n_files": len(lines), "manifest": "data/raw/discover/VERSIONS_SHA256SUMS.txt",
                              "manifest_sha256": sha256_file(F + "/data/raw/discover/VERSIONS_SHA256SUMS.txt")}
cd = F + "/data/census_2023-07-25"
for n in sorted(os.listdir(cd)):
    p = cd + "/" + n
    m["retrieved"]["census/" + n] = {"path": os.path.relpath(p, F), "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
for n in sorted(os.listdir(F + "/data/docs")):
    p = F + "/data/docs/" + n
    m["docs"].append({"path": os.path.relpath(p, F), "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
m["network_ledger"] = {"path": "data/NETWORK_LEDGER.tsv", "sha256": sha256_file(LEDGER),
                       "rows": sum(1 for _ in open(LEDGER)) - 1}
json.dump(m, open(F + "/data/INPUT_MANIFEST.json", "w"), indent=1)
print(json.dumps({k: (v if k != "fixed_inputs" else len(v)) for k, v in m.items()}, indent=1))

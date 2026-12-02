#!/usr/bin/env python
"""C2 step 07 - write data/SOURCES.json and RECEIPT.json (inputs + hashes, versions, runtimes, failures, output hashes)."""
import os, sys, json, glob, time, subprocess, platform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2lib as L
C = L.C
sha = L.sha256
now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

dv = {"replogle_k562_essential": (7458695, "doi:10.7910/DVN/BD93JY", "84eed779531de88f83d3eb16a773a261", 669703049),
      "replogle_rpe1_essential": (7458694, "doi:10.7910/DVN/BD93JY", "169370a8da6093470f122172ab30f7c5", 665914266),
      "norman": (6154020, "GEARS default URL (Harvard Dataverse file 6154020; dataset version id 323892)", "cdc41d6050e619c37fd9dd44d440e2b4", 168758985)}
src = {"created_utc": now, "datasets": {}, "note": "All downloads were made on the server with a generic user agent (curl/8, aria2c); md5 values are the checksums published by the Dataverse API and were verified locally."}
for n, (fid, doi, md5, size) in dv.items():
    z = f"{C}/data/gears_dataverse/{n}/{n}.zip"; h = f"{C}/data/gears_dataverse/{n}/{n}/perturb_processed.h5ad"; p = f"{C}/data/pseudobulk/{n}.npz"
    info = json.load(open(f"{C}/data/pseudobulk/{n}.info.json"))
    md5_local = subprocess.run(["md5sum", z], capture_output=True, text=True).stdout.split()[0]
    src["datasets"][n] = {"url": f"https://dataverse.harvard.edu/api/access/datafile/{fid}", "dataverse_file_id": fid, "dataverse_dataset": doi,
                          "processed_by": "GEARS (Roohani, Huang & Leskovec, Nat Biotechnol 2024) PertData objects; same objects used by Ahlmann-Eltze et al. 2025",
                          "zip_bytes": os.path.getsize(z), "zip_bytes_dataverse": size, "zip_md5_dataverse": md5, "zip_md5_local": md5_local,
                          "zip_md5_match": md5 == md5_local, "zip_sha256": sha(z), "h5ad_bytes": os.path.getsize(h), "h5ad_sha256": info["h5ad_sha256"],
                          "pseudobulk_npz_sha256": sha(p), "n_cells": info["n_cells"], "n_genes": info["n_genes"],
                          "n_conditions_incl_ctrl": info["n_conditions_incl_ctrl"], "n_ctrl_cells": info["n_ctrl_cells"],
                          "cells_per_condition_min_median_max": info["cells_per_condition_min_median_max"], "X_max": info["X_max"]}
g = f"{C}/data/groups/corum_humanComplexes.txt"
src["corum"] = {"url": "https://mips.helmholtz-muenchen.de/fastapi-corum/public/file/download_current_file?file_id=human&file_format=txt",
                "http_last_modified": "Tue, 14 Apr 2026 08:44:43 GMT", "bytes": os.path.getsize(g), "sha256": sha(g), "n_complexes": 5628,
                "note": "CORUM current release (human complexes, tab-delimited text). data/groups/Enrichr_CORUM.txt was fetched as a fallback and is NOT used."}
src["reference_code"] = {"url": "https://github.com/const-ae/linear_perturbation_prediction-Paper", "commit": "bfa6eeea2bd145a1af2ec0127a2e808cc38456a9",
                         "paper": "Ahlmann-Eltze, Huber & Anders, Nat Methods 22(8):1657-1661 (2025), doi:10.1038/s41592-025-02772-6", "use": "read only, not executed"}
src["total_data_bytes"] = int(subprocess.run(["du", "-sb", f"{C}/data"], capture_output=True, text=True).stdout.split()[0])
json.dump(src, open(f"{C}/data/SOURCES.json", "w"), indent=1)

emb = json.load(open(f"{C}/data/embeddings/EMBEDDING_RECEIPT.json"))
rec = {"workstream": "C2_perturbation", "created_utc": now, "protocol": {l.split()[0]: " ".join(l.split()[1:]) for l in open(f"{C}/PROTOCOL.sha256").read().strip().split("\n")},
       "protocol_current_sha256": sha(f"{C}/PROTOCOL.md"), "protocol_frozen_copy_sha256": sha(f"{C}/PROTOCOL_v1.0_frozen.md"),
       "host": platform.node(), "python": platform.python_version(),
       "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.strip().split("\n"),
       "sources": src, "embeddings": emb,
       "checkpoint_hash_comparison": {
           "geneformer_v1_10m model.safetensors": "sha256 equals R/provenance_validation_v2/CHECKPOINT_BINDINGS.json (a5e33a75...)",
           "uce 33-layer": "sha256 equals CHECKPOINT_BINDINGS.json (3f458726...); md5 equals Figshare v5 file 43423236",
           "uce 4-layer": "sha256 equals R/controlled_encoders_v2/inputs_01/ASSET_AUDIT.json (acb28f3f...); md5 3e2f59d6... equals Figshare v5 file 42706576",
           "uce all_tokens.torch / protein_embeddings.tar.gz": "md5 equal Figshare v5 (3523ea43... / 6756d7fa...); sha256 equal ASSET_AUDIT.json",
           "uce human ESM2 dict": "values identical (max abs diff 0) to the human block of all_tokens.torch (offset 13466)",
           "scgpt CP best_model.pt / vocab.json / args.json": "sha256 equal ASSET_AUDIT.json (ad0252a1... / ee2b2c90... / 77fec83c...); no publisher-side checksum exists for this Google-Drive-distributed checkpoint",
       },
       "runs": {}, "scripts": {}, "outputs": {}, "failures_and_notes": []}
for f in sorted(glob.glob(f"{C}/logs/05_run_*.json")):
    d = json.load(open(f))
    rec["runs"][d["task"]] = {k: d[k] for k in d if k not in ("folds",)}
# coverage table (denominators) from the run designs
cov = [["dataset", "unit", "set", "n_covered", "n_total"]]
for t, d in rec["runs"].items():
    if t.startswith("replogle"):
        for k, v in d["coverage"].items():
            cov.append([t, "single-gene perturbations", {"expr": "expression arms (perturbed gene is a read-out gene)", "uce_esm2_input": "UCE (all three UCE arms)"}.get(k, k), v, d["n_conditions"]])
        cov.append([t, "single-gene perturbations", "intersection_fm (scGPT & Geneformer & UCE)", d["intersection_fm"], d["n_conditions"]])
        cov.append([t, "single-gene perturbations", "intersection_all (FM & expression)", d["intersection_all"], d["n_conditions"]])
    elif t == "norman":
        for k, v in d["gene_coverage"].items():
            cov.append([t, "perturbed genes", {"expr": "expression arms", "uce_esm2_input": "UCE (all three UCE arms)"}.get(k, k), v, 105])
        for k, v in d["coverage_sets"].items():
            cov.append([t, "single conditions", k, v["n_single"], d["n_single"]]); cov.append([t, "double conditions", k, v["n_double"], d["n_double"]])
    elif t == "xline":
        for dn, dd in d["directions"].items():
            for k, v in dd.items():
                cov.append([dn, "training pool (line A perturbations)", k, v["n_train_pool"], ""]); cov.append([dn, "test genes (perturbed in both lines)", k, v["n_test_genes"], d["n_shared_perturbed"]])
        cov.append(["xline", "shared read-out genes", "both objects", d["n_shared_readout"], 5000])
open(f"{C}/results/coverage.tsv", "w").write("\n".join("\t".join(map(str, r)) for r in cov) + "\n")
for f in sorted(glob.glob(f"{C}/scripts/*")):
    if os.path.isfile(f):
        rec["scripts"][os.path.basename(f)] = sha(f)
for f in sorted(glob.glob(f"{C}/results/*.tsv") + glob.glob(f"{C}/results/*.json") + glob.glob(f"{C}/results/*/*.gz")):
    rec["outputs"][os.path.relpath(f, C)] = {"bytes": os.path.getsize(f), "sha256": sha(f)}
notes = f"{C}/logs/NOTES_failures_and_deviations.json"
if os.path.exists(notes):
    rec["failures_and_notes"] = json.load(open(notes))
json.dump(rec, open(f"{C}/RECEIPT.json", "w"), indent=1)
print("RECEIPT written;", len(rec["outputs"]), "outputs;", {k: (v["n_jobs"], v["n_failed_jobs"], v["wall_seconds"]) for k, v in rec["runs"].items()})

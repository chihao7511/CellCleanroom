#!/usr/bin/env python
"""Build SOURCES.json: every asset / version / hash / URL / access date and software versions used in Workstream B.
Usage: python -I 06_sources.py <B_reference_screen dir> <out.json>"""
import sys, os, json, glob, hashlib, platform, subprocess, datetime
B, out = sys.argv[1], sys.argv[2]
def sha(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
api = {}
for f in sorted(glob.glob(os.path.join(B, "data/api/collection_*.json"))):
    c = json.load(open(f)); api[c["collection_id"]] = (f, c)
src = {"workstream": "B_reference_screen (metadata-only feasibility screen for reviewer comment R2.7)",
       "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
       "api_fetch_time_utc": open(os.path.join(B, "data/api/fetch_time_utc.txt")).read().strip(),
       "collections": [], "downloaded_assets": [], "literature": [], "software": {}, "local_pinned_inputs_note":
       "Corpus status used the local pinned files (sha256 recorded in results/corpus_status_inputs.sha256): provenance_validation_v2/sources/cellxgene_collections.json, provenance_work/uce_inventory_v1/training_inventory.csv, training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv"}
ds_index = {}
for cid, (f, c) in api.items():
    src["collections"].append(dict(collection_id=cid, collection_version_id=c["collection_version_id"], name=c["name"], doi=c.get("doi"), published_at=c.get("published_at"), revised_at=c.get("revised_at"),
        api_url="https://api.cellxgene.cziscience.com/curation/v1/collections/" + cid, api_json=os.path.relpath(f, B), api_json_sha256=sha(f), n_datasets=len(c["datasets"]),
        datasets=[dict(dataset_id=d["dataset_id"], dataset_version_id=d["dataset_version_id"], title=d.get("title"), cell_count=d.get("cell_count"), primary_cell_count=d.get("primary_cell_count"),
                       n_donor_ids=len(d.get("donor_id", [])), schema_version=d.get("schema_version"), published_at=d.get("published_at"), revised_at=d.get("revised_at"),
                       h5ad_url=[a["url"] for a in d["assets"] if a["filetype"] == "H5AD"][0], h5ad_filesize=[a["filesize"] for a in d["assets"] if a["filetype"] == "H5AD"][0]) for d in c["datasets"]]))
    for d in c["datasets"]: ds_index[d["dataset_version_id"]] = (cid, d)
for f in sorted(glob.glob(os.path.join(B, "data/h5ad/*/*.h5ad"))):
    vid = os.path.basename(f)[:-5]; cid, d = ds_index[vid]
    shaf = f + ".sha256"
    digest = open(shaf).read().split()[0] if os.path.exists(shaf) and os.path.getsize(shaf) else None
    hdr = {}
    hf = f[:-5] + ".headers.txt"
    if os.path.exists(hf):
        for line in open(hf):
            if ":" in line:
                k, v = line.split(":", 1)
                if k.lower() in ("etag", "last-modified", "content-length", "x-amz-version-id"): hdr[k.lower()] = v.strip()
    api_size = [a["filesize"] for a in d["assets"] if a["filetype"] == "H5AD"][0]
    src["downloaded_assets"].append(dict(tag=os.path.basename(os.path.dirname(f)).split("__")[0], collection_id=cid, dataset_id=d["dataset_id"], dataset_version_id=vid, title=d.get("title"),
        url="https://datasets.cellxgene.cziscience.com/%s.h5ad" % vid, path=f, size_bytes=os.path.getsize(f), size_matches_api=os.path.getsize(f) == api_size, sha256=digest, http_headers=hdr,
        used_for="obs / var / uns / matrix-layout metadata only; no expression values read"))
for f in sorted(glob.glob(os.path.join(B, "data/literature/PMC*.xml"))):
    pmc = os.path.basename(f)[:-4]
    src["literature"].append(dict(pmcid=pmc, url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=%s&rettype=xml" % pmc[3:], path=os.path.relpath(f, B), sha256=sha(f),
        doi={"PMC11578898": "10.1038/s41586-024-07571-1", "PMC10287567": "10.1038/s41591-023-02327-2"}.get(pmc)))
import anndata, h5py, pandas, numpy, pyarrow
src["software"] = dict(python=platform.python_version(), anndata=anndata.__version__, h5py=h5py.__version__, hdf5=h5py.version.hdf5_version, pandas=pandas.__version__, numpy=numpy.__version__, pyarrow=pyarrow.__version__,
    curl=subprocess.run(["curl", "--version"], capture_output=True, text=True).stdout.split("\n")[0], env_prefix=sys.prefix, os=platform.platform(),
    scripts={os.path.basename(s): sha(s) for s in sorted(glob.glob(os.path.join(B, "scripts/*")))})
json.dump(src, open(out, "w"), indent=1)
print("wrote", out, "assets:", len(src["downloaded_assets"]), [(a["tag"], a["size_matches_api"], bool(a["sha256"])) for a in src["downloaded_assets"]])

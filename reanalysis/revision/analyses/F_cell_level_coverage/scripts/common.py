"""Workstream F - shared paths and helpers. Standard library only."""
import csv, datetime, hashlib, json, os, time, urllib.request, urllib.error

R = "/path/to/cellcleanroom_work/work/as_revision_20261102"
F = R + "/revision/F_cell_level_coverage"
A = R + "/revision/A_provenance_validation"
D = R + "/revision/D_lung_encoders"
SCCELLO_DS = R + "/training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv"
SCCELLO_DONOR = R + "/training_corpus_projection_actual_readback_v1/runtime_DATASET_LOCAL_DONOR_PRESENCE.tsv"
UCE_INV = R + "/provenance_work/uce_inventory_v1/training_inventory.csv"
SNAPSHOT = A + "/data/inputs/cellxgene_collections.json"
TRUTH = A + "/results/truth_table.tsv"
COHORT = A + "/results/cohort_status.tsv"
HLCA_OBS = R + "/revision/B_reference_screen/data/obs/lung_hlca_full.obs.parquet"
LUNG_ASSIGN = D + "/data/lung/assignments.csv"
LEDGER = F + "/data/NETWORK_LEDGER.tsv"
UA = "metadata-audit/1.0"
API = "https://api.cellxgene.cziscience.com/curation/v1"


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def ledger(row):
    new = not os.path.exists(LEDGER)
    cols = ["accessed_utc", "source", "key", "url", "status", "bytes", "sha256", "saved_as", "error"]
    with open(LEDGER, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in cols})


def fetch(url, source, key, out_path, tries=4, pause=0.35, timeout=180):
    """GET url with a generic client name; save raw body; log every attempt."""
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return open(out_path, "rb").read(), "cached"
    last = None
    for i in range(tries):
        t = utcnow()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
                status = r.status
            tmp = out_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(body)
            os.replace(tmp, out_path)
            ledger(dict(accessed_utc=t, source=source, key=key, url=url, status=status, bytes=len(body),
                        sha256=sha256_bytes(body), saved_as=os.path.relpath(out_path, F)))
            time.sleep(pause)
            return body, status
        except urllib.error.HTTPError as e:
            last = "HTTP %s" % e.code
            ledger(dict(accessed_utc=t, source=source, key=key, url=url, status=e.code, error=last))
            if e.code in (403, 404, 410):
                return None, e.code
        except Exception as e:  # noqa
            last = "%s: %s" % (type(e).__name__, e)
            ledger(dict(accessed_utc=t, source=source, key=key, url=url, status="ERR", error=last[:300]))
        time.sleep(2 + 3 * i)
    return None, last


def read_tsv(p, delim="\t"):
    with open(p, newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))


def write_tsv(p, rows, cols):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)

"""F02 - CELLxGENE Census 2023-07-25 (LTS): cell-level METADATA only (obs columns), aggregated to group counts.
No expression matrix (X) is opened. Anonymous S3 read. At most 2 threads."""
import os, sys, json, hashlib, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import F, utcnow, sha256_file
import pyarrow as pa, pyarrow.compute as pc
import tiledbsoma as soma

pa.set_cpu_count(2); pa.set_io_thread_count(2)
out = F + "/data/census_2023-07-25"
os.makedirs(out, exist_ok=True)
log = lambda *a: print(utcnow(), *a, flush=True)
cfg = {"vfs.s3.region": "us-west-2", "vfs.s3.no_sign_request": "true",
       "sm.compute_concurrency_level": "2", "sm.io_concurrency_level": "2",
       "soma.init_buffer_bytes": str(512 * 1024 * 1024)}
ctx = soma.SOMATileDBContext(tiledb_config=cfg)
BUCKET = "s3://cellxgene-census-public-us-west-2/cell-census/"
base = BUCKET + "2023-07-25/soma/"
rec = {"started_utc": utcnow(), "base_uri": base, "tiledbsoma": soma.__version__, "pyarrow": pa.__version__, "tables": {}}

def dump(tbl, name, sort_cols):
    tbl = tbl.sort_by([(c, "ascending") for c in sort_cols])
    p = out + "/" + name + ".tsv"
    df = tbl.to_pandas()
    df.to_csv(p, sep="\t", index=False, lineterminator="\n")
    rec["tables"][name] = {"rows": tbl.num_rows, "sha256": sha256_file(p), "path": os.path.relpath(p, F), "written_utc": utcnow()}
    log("wrote", name, tbl.num_rows)

for name in ["summary", "datasets"]:
    with soma.DataFrame.open(base + "census_info/" + name, context=ctx) as s:
        t = s.read().concat()
    dump(t, "census_info_" + name, ["soma_joinid"])

cols = ["dataset_id", "donor_id", "is_primary_data", "assay", "disease", "suspension_type", "tissue_general"]
for org in ["homo_sapiens", "mus_musculus"]:
    parts = []; n = 0; t0 = time.time()
    with soma.DataFrame.open(base + "census_data/" + org + "/obs", context=ctx) as s:
        total = s.count
        for chunk in s.read(column_names=cols):
            n += chunk.num_rows
            g = chunk.group_by(cols).aggregate([([], "count_all")])
            parts.append(g)
            log(org, "rows read", n, "/", total, "groups in chunk", g.num_rows, "elapsed", round(time.time() - t0))
    allg = pa.concat_tables(parts).group_by(cols).aggregate([("count_all", "sum")]).rename_columns(cols + ["n_cells"])
    assert n == total, (n, total)
    assert pc.sum(allg["n_cells"]).as_py() == total
    rec["tables"]["obs_rows_" + org] = total
    dump(allg, "obs_group_counts_" + org, cols)

# is the weekly release named in the UCE paper (2023-07-10) still hosted?
try:
    with soma.DataFrame.open(BUCKET + "2023-07-10/soma/census_info/summary", context=ctx) as s:
        t = s.read().concat()
    rec["release_2023-07-10"] = {"hosted": True, "summary": t.to_pylist()}
except Exception as e:
    rec["release_2023-07-10"] = {"hosted": False, "error": (type(e).__name__ + ": " + str(e))[:500], "checked_utc": utcnow()}
rec["completed_utc"] = utcnow()
json.dump(rec, open(out + "/CENSUS_READ_RECEIPT.json", "w"), indent=1)
log("DONE")

"""C1 step 07: one metric unit = (cohort, representation, label key, full cells | donor resample r).
scib-metrics 0.5.8 functions called directly with Benchmarker argument conventions (PROTOCOL.md section 5).
Single-threaded by design (the driver runs up to 16 units in parallel inside a 16-CPU affinity set)."""
import os, sys
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ.setdefault(k, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, importlib.metadata, json, time, traceback, warnings
import numpy as np
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
import scib_metrics
from scib_metrics.nearest_neighbors import NeighborsResults
from scib_metrics.utils import principal_component_regression
import c1_fast_silhouette as fs
from c1_common import C, RES, COHORTS, all_reps, load_obs, load_rep, resample_donors

K = 90


def knn(x, cache=None):
    if cache is not None and cache.exists():
        z = np.load(cache)
        return NeighborsResults(indices=z["indices"], distances=z["distances"]), True
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=K, algorithm="brute", metric="euclidean").fit(x)
    dist, ind = nn.kneighbors(x)
    dist = dist.astype(np.float32); ind = ind.astype(np.int64)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + f".tmp{os.getpid()}.npz")
        np.savez(tmp, indices=ind, distances=dist); os.replace(tmp, cache)
    return NeighborsResults(indices=ind, distances=dist), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True); ap.add_argument("--rep", required=True)
    ap.add_argument("--label-key", required=True); ap.add_argument("--resample", type=int, default=0)
    a = ap.parse_args()
    cfg = COHORTS[a.cohort]; reps = all_reps(a.cohort); info = reps[a.rep]
    mode = "full" if a.resample == 0 else f"rs{a.resample:02d}"
    out = RES / "units" / a.cohort / mode / f"{a.rep}__{a.label_key}.json"
    if out.exists():
        print("EXISTS", out); return
    t_start = time.time()
    obs = load_obs(a.cohort); x = load_rep(a.cohort, a.rep); x_pre = load_rep(a.cohort, "expression_pca")
    primary_label = cfg["label_keys"][0]; primary_bk = cfg["batch_keys"][0]
    left_out = []
    if a.resample:
        assert a.label_key == primary_label and info["fit_batch_key"] in (None, primary_bk)
        kept, left_out = resample_donors(a.cohort, a.resample)
        mask = obs[cfg["donor"]].isin(kept).to_numpy()
        obs = obs.loc[mask].reset_index(drop=True); x = np.ascontiguousarray(x[mask]); x_pre = np.ascontiguousarray(x_pre[mask])
        batch_keys = [primary_bk]
    else:
        batch_keys = cfg["batch_keys"] if info["fit_batch_key"] is None else [info["fit_batch_key"]]
    labels = obs[a.label_key].to_numpy().astype(str)
    cache = None if a.resample else C / "reps" / "knn_cache" / a.cohort / f"{a.rep}.k{K}.npz"
    t = time.time(); nn90, from_cache = knn(x, cache); knn_seconds = round(time.time() - t, 1)
    self_first = float((nn90.indices[:, 0] == np.arange(len(x))).mean())
    self_any = float((nn90.indices == np.arange(len(x))[:, None]).any(axis=1).mean())

    def sub(n):  # same slicing as NeighborsResults.subset_neighbors, but C-contiguous (required by the numba signature of umap's fuzzy_simplicial_set)
        return NeighborsResults(indices=np.ascontiguousarray(nn90.indices[:, :n]), distances=np.ascontiguousarray(nn90.distances[:, :n]))

    nn90 = sub(K); nn50 = sub(50); nn15 = sub(15)
    fs.install()  # engineering decision E2
    rows = []

    def run(metric, batch_key, label_key, fn):
        t = time.time(); err = None; val = None
        try:
            val = fn()
        except Exception:  # recorded and reported; never silently repaired
            err = traceback.format_exc(limit=3)
        dt = round(time.time() - t, 1)
        if isinstance(val, dict):
            for k2, v2 in val.items():
                rows.append(dict(metric=f"{metric}_{k2}", batch_key=batch_key, label_key=label_key, value=float(v2), seconds=dt, error=None))
        else:
            v = None if val is None else float(val)
            if v is not None and not np.isfinite(v):
                v = None; err = err or "non-finite value"
            rows.append(dict(metric=metric, batch_key=batch_key, label_key=label_key, value=v, seconds=dt, error=err))
        print(f"[{mode}] {a.rep} {metric} bk={batch_key} lk={label_key} -> {rows[-1]['value']} ({dt}s){' ERROR' if err else ''}", flush=True)

    # --- bio conservation (label-only) ---
    run("silhouette_label", None, a.label_key, lambda: scib_metrics.silhouette_label(x, labels))
    run("clisi_knn", None, a.label_key, lambda: scib_metrics.clisi_knn(nn90, labels))
    run("nmi_ari_cluster_labels_leiden", None, a.label_key, lambda: scib_metrics.nmi_ari_cluster_labels_leiden(nn15, labels))
    if not a.resample and a.label_key == primary_label:
        run("nmi_ari_cluster_labels_kmeans", None, a.label_key, lambda: scib_metrics.nmi_ari_cluster_labels_kmeans(x, labels))
    # graph connectivity is classed as batch correction in scIB but depends on labels only
    run("graph_connectivity", None, a.label_key, lambda: scib_metrics.graph_connectivity(nn15, labels))
    for bk in batch_keys:
        batch = obs[bk].to_numpy().astype(str)
        run("isolated_labels", bk, a.label_key, lambda: scib_metrics.isolated_labels(x, labels, batch))
        run("ilisi_knn", bk, None, lambda: scib_metrics.ilisi_knn(nn90, batch))
        run("kbet_per_label", bk, a.label_key, lambda: scib_metrics.kbet_per_label(nn50, batch, labels))
        run("silhouette_batch", bk, a.label_key, lambda: scib_metrics.silhouette_batch(x, labels, batch))
        run("bras", bk, a.label_key, lambda: scib_metrics.bras(x, labels, batch))
        run("pcr_comparison", bk, None, lambda: scib_metrics.pcr_comparison(x_pre, x, batch, categorical=True))
        run("pcr_batch_r2_raw", bk, None, lambda: principal_component_regression(x, batch, categorical=True))
    unit = dict(cohort=a.cohort, rep_id=a.rep, base=info["base"], correction=info["correction"], fit_batch_key=info["fit_batch_key"],
                mode=mode, resample=a.resample, label_key=a.label_key, batch_keys=batch_keys,
                n_cells=int(len(x)), dims=int(x.shape[1]), n_donors=int(obs[cfg["donor"]].nunique()), donors_left_out=left_out,
                n_labels_present=int(len(np.unique(labels))), n_batches_present={bk: int(obs[bk].nunique()) for bk in batch_keys},
                knn=dict(k=K, method="sklearn brute euclidean, self included", from_cache=from_cache, seconds=knn_seconds,
                         fraction_self_first=self_first, fraction_self_in_neighbours=self_any),
                silhouette_kernel="E2 float64 BLAS replacement", metrics=rows,
                versions={p: importlib.metadata.version(p) for p in ["scib-metrics", "numpy", "scipy", "scikit-learn", "jax", "jaxlib", "igraph", "pynndescent", "umap-learn", "pandas"]},
                seconds_total=round(time.time() - t_start, 1), finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(unit, indent=1) + "\n"); os.replace(tmp, out)
    print("UNIT_DONE", out, unit["seconds_total"])


if __name__ == "__main__":
    main()

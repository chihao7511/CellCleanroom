"""Timing pilot on SYNTHETIC data only (no study data are read).

Shapes follow the largest cohort (blood: 64,000 cells x 32,357 genes, 48,000 training cells,
71 classes). One numerical thread, one pinned core. Measures: panel selection on a sparse count
matrix, feature construction, StandardScaler, seconds per lbfgs iteration of the class-balanced
multinomial logistic regression at 1,000 and 5,000 standardized features, PCA (covariance_eigh)
and a 50-feature fit. The per-iteration cost of a dense lbfgs fit does not depend on the data
values, so worst-case fit time = seconds/iteration x 1,000 (max_iter).
"""
import os, sys, time, json
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
core = int(sys.argv[1]); os.sched_setaffinity(0, {core})
import warnings
import numpy as np, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
out = {"core": core, "note": "synthetic data only"}
rng = np.random.default_rng(0)
N, G, NTR, K = 64000, 32357, 48000, 71
t = time.monotonic()
# sparse synthetic counts: ~1,900 detected genes per cell, gene-specific detection rates
p_gene = np.clip(rng.gamma(0.35, 0.17, size=G), 0, 0.95)
rows, cols = [], []
for start in range(0, N, 4000):
    m = rng.random((4000, G), dtype=np.float32) < p_gene
    r, c = np.nonzero(m); rows.append(r + start); cols.append(c)
rows = np.concatenate(rows); cols = np.concatenate(cols)
vals = rng.geometric(0.45, size=len(rows)).astype(np.float32)
x = sp.csr_matrix((vals, (rows, cols)), shape=(N, G)); del rows, cols, vals
out["synthetic_build_s"] = time.monotonic() - t; out["nnz_per_cell"] = x.nnz / N
train = np.zeros(N, bool); train[:NTR] = True
y = rng.choice(K, size=N, p=np.r_[np.full(K - 20, 0.012), np.full(20, (1 - 0.012 * (K - 20)) / 20)]).astype(str)

def panel(m, tr, n):
    tx = m[tr].astype(np.float64); mean = np.asarray(tx.mean(axis=0)).ravel()
    var = np.asarray(tx.power(2).mean(axis=0)).ravel() - mean * mean
    return np.argsort(var)[-n:][::-1]
t = time.monotonic(); p_raw = panel(x, train, 5000); out["select_raw_var_s"] = time.monotonic() - t
t = time.monotonic()
tot = np.asarray(x.sum(axis=1)).ravel()
lg = x[train].astype(np.float64).multiply((10000. / tot[train])[:, None]).tocsr(); lg.data = np.log1p(lg.data)
p_log = panel(lg, np.ones(lg.shape[0], bool), 5000); del lg
out["select_lognorm_var_s"] = time.monotonic() - t
for p in (1000, 5000):
    t = time.monotonic()
    v = x[:, p_raw[:p]].astype(np.float64).multiply((10000. / tot)[:, None]).tocsr(); v.data = np.log1p(v.data); f = v.toarray()
    out[f"features_p{p}_s"] = time.monotonic() - t
    t = time.monotonic(); sc = StandardScaler().fit(f[train]); tx = sc.transform(f[train]); qx = sc.transform(f[~train])
    out[f"scale_p{p}_s"] = time.monotonic() - t
    for iters in (10, 40):
        t = time.monotonic()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=iters, random_state=0).fit(tx, y[train])
        out[f"lr_p{p}_K{K}_iter{iters}_s"] = time.monotonic() - t
    out[f"lr_p{p}_K{K}_s_per_iter"] = (out[f"lr_p{p}_K{K}_iter40_s"] - out[f"lr_p{p}_K{K}_iter10_s"]) / 30
    t = time.monotonic(); m.predict(qx); out[f"predict_p{p}_s"] = time.monotonic() - t
    t = time.monotonic(); pca = PCA(n_components=50, svd_solver="covariance_eigh").fit(tx); z = pca.transform(tx)
    out[f"pca_eigh_p{p}_s"] = time.monotonic() - t
    t = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zs = StandardScaler().fit_transform(z)
        m2 = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=0).fit(zs, y[train])
    out[f"lr_pc50_from_p{p}_s"] = time.monotonic() - t; out[f"lr_pc50_from_p{p}_iters"] = int(m2.n_iter_.max())
    del f, tx, qx, v
    print(json.dumps(out, indent=1), flush=True)
import resource
out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print("FINAL", json.dumps(out, indent=1))

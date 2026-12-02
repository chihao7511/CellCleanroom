"""Supplement to the synthetic timing pilot (SYNTHETIC data only).

(1) seconds per lbfgs iteration, measured with class signal so that the fit does not stop early
    (the first pilot's noise labels converged in < 10 iterations and gave no per-iteration cost).
(2) does the number of BLAS/OpenMP threads (1, 2, 4) change coefficients or predictions of the
    fixed class-balanced logistic regression? Needed to decide how the stored fits (2 threads for
    skin/lung, 4 for blood) can be reproduced by single-threaded workers.
"""
import os, sys, time, json, warnings
cores = [int(c) for c in sys.argv[1].split(",")]
os.sched_setaffinity(0, set(cores))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(len(cores))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
out = {"cores": cores, "note": "synthetic data only"}
rng = np.random.default_rng(1)

def make(n, p, K, signal):
    y = rng.choice(K, size=n, p=np.r_[np.full(K - 20, 0.012), np.full(20, (1 - 0.012 * (K - 20)) / 20)])
    centers = rng.normal(0, signal, size=(K, p))
    x = rng.poisson(np.exp(0.3 * centers[y]) * 0.3).astype(np.float64)   # count-like, sparse-ish
    return x, y.astype(str)

# (1) per-iteration cost, one thread
with threadpool_limits(limits=1):
    for p in (1000, 5000):
        x, y = make(48000, p, 71, 1.0)
        tx = StandardScaler().fit_transform(x)
        for iters in (15, 45):
            t = time.monotonic()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=iters, random_state=0).fit(tx, y)
            out[f"lr_p{p}_maxiter{iters}"] = dict(seconds=time.monotonic() - t, n_iter=int(m.n_iter_.max()))
        a, b = out[f"lr_p{p}_maxiter15"], out[f"lr_p{p}_maxiter45"]
        out[f"lr_p{p}_K71_n48000_s_per_iter"] = (b["seconds"] - a["seconds"]) / max(1, b["n_iter"] - a["n_iter"])
        print(json.dumps(out, indent=1), flush=True)
        del x, tx
# (2) thread dependence
x, y = make(20000, 1000, 57, 1.0)
q, _ = make(7000, 1000, 57, 1.0)
sc = StandardScaler().fit(x); tx, qx = sc.transform(x), sc.transform(q)
res = {}
for threads in (1, 2, 4, 1):
    with threadpool_limits(limits=threads), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.monotonic()
        m = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=0).fit(tx, y)
        res.setdefault(threads, []).append(dict(coef=m.coef_.copy(), pred=m.predict(qx), tr=m.predict(tx), n_iter=int(m.n_iter_.max()), s=time.monotonic() - t))
ref = res[1][0]
out["thread_test"] = {"n_train": 20000, "p": 1000, "K": 57}
for threads, runs in res.items():
    for i, r in enumerate(runs):
        out["thread_test"][f"threads{threads}_run{i}"] = dict(n_iter=r["n_iter"], seconds=r["s"],
            coef_bitwise_equal_to_1thread=bool(r["coef"].tobytes() == ref["coef"].tobytes()),
            max_abs_coef_diff=float(np.abs(r["coef"] - ref["coef"]).max()),
            query_prediction_mismatches=int((r["pred"] != ref["pred"]).sum()), train_prediction_mismatches=int((r["tr"] != ref["tr"]).sum()))
print("FINAL", json.dumps(out, indent=1))

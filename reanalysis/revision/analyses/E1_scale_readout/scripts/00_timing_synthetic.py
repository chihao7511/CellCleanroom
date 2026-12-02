"""E1 timing pilot on SYNTHETIC data only (no study data are read).

Purpose: (i) single-thread cost of the fixed logistic-regression probe at the shapes of the three
cohorts, (ii) whether the numerical thread count changes fitted coefficients/predictions bit for bit
(decides how the reproduction gate must be run), (iii) cost of the brute-force kNN and of the
one-hidden-layer MLP, (iv) check that the hand-written kNN vote equals sklearn's KNeighborsClassifier.
Usage: 00_timing_synthetic.py <part> <cpu>     part in {lr, threads, knn, mlp}
"""
import os
import sys
part, cpu = sys.argv[1], [int(v) for v in sys.argv[2].split(",")]
nthreads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(nthreads)
os.sched_setaffinity(0, set(cpu))
sys.dont_write_bytecode = True
import json
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PARAMS = dict(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=0, tol=1e-4)


def synth(n, d, k, seed=0, sep=1.0, nq=0):
    """Zipf-like class sizes, Gaussian classes with shared low-rank structure."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, k + 1) ** 1.2
    p /= p.sum()
    y = rng.choice(k, size=n + nq, p=p)
    y[:k] = np.arange(k)                       # every class present in training
    means = rng.normal(size=(k, d)) * sep / np.sqrt(d) * 6
    x = means[y] + rng.normal(size=(n + nq, d))
    return x[:n], y[:n], x[n:], y[n:]


def out(**kw):
    print(json.dumps(kw), flush=True)


if part == "lr":
    # seconds per lbfgs iteration, single thread, at cohort shapes (30 iterations each)
    for name, n, d, k in (("blood_uce", 48000, 1280, 71), ("blood_scgpt", 48000, 512, 71), ("blood_gf", 48000, 256, 71),
                          ("blood_expr", 48000, 1000, 71), ("skin_uce", 26000, 1280, 86), ("skin_expr", 26000, 1000, 86),
                          ("lung_uce", 20000, 1280, 57), ("blood_uce_quarter", 12000, 1280, 71)):
        x, y, _, _ = synth(n, d, k)
        tx = StandardScaler().fit_transform(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = time.monotonic()
            m = LogisticRegression(**{**PARAMS, "max_iter": 30}).fit(tx, y)
            s = time.monotonic() - t
        out(part=part, shape=name, n=n, d=d, k=k, threads=nthreads, seconds_30_iter=s, seconds_per_iter=s / 30)
    # one fit to convergence to see a full fit end to end
    x, y, q, yq = synth(20000, 1280, 57, nq=7000)
    sc = StandardScaler().fit(x)
    t = time.monotonic()
    m = LogisticRegression(**PARAMS).fit(sc.transform(x), y)
    out(part=part, shape="lung_uce_to_convergence", iterations=int(m.n_iter_.max()), seconds=time.monotonic() - t,
        accuracy=float((m.predict(sc.transform(q)) == yq).mean()))

if part == "threads":
    # same fit with 1, 2 and 4 numerical threads: are coefficients / predictions identical?
    x, y, q, yq = synth(20000, 512, 57, seed=1, sep=0.6, nq=7000)
    sc = StandardScaler().fit(x)
    tx, tq = sc.transform(x), sc.transform(q)
    ref = None
    for t in (1, 2, 4):
        with threadpool_limits(limits=t):
            tick = time.monotonic()
            m = LogisticRegression(**PARAMS).fit(tx, y)
            pred = m.predict(tq)
        if ref is None:
            ref = (m.coef_.copy(), pred.copy())
        out(part=part, threads=t, iterations=int(m.n_iter_.max()), seconds=time.monotonic() - tick,
            coef_bitwise_equal_to_1thread=bool(m.coef_.tobytes() == ref[0].tobytes()),
            max_abs_coef_diff=float(np.abs(m.coef_ - ref[0]).max()), prediction_mismatches=int((pred != ref[1]).sum()),
            accuracy=float((pred == yq).mean()))

if part == "knn":
    from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
    for name, n, d, nq in (("blood_uce", 48000, 1280, 16000), ("blood_expr", 48000, 1000, 16000), ("lung_gf", 20000, 256, 7000)):
        x, y, q, yq = synth(n, d, 71, nq=nq, sep=0.8)
        sc = StandardScaler().fit(x)
        tx, tq = sc.transform(x), sc.transform(q)
        t = time.monotonic()
        nn = NearestNeighbors(n_neighbors=50, algorithm="brute", metric="euclidean").fit(tx)
        dist, idx = nn.kneighbors(tq)
        s = time.monotonic() - t
        lab = y[idx]
        votes = np.zeros((nq, 71), dtype=np.int64)
        np.add.at(votes, (np.repeat(np.arange(nq), 15), lab[:, :15].ravel()), 1)
        mine = votes.argmax(1)
        t = time.monotonic()
        ref = KNeighborsClassifier(n_neighbors=15, algorithm="brute", metric="euclidean", weights="uniform").fit(tx, y).predict(tq)
        out(part=part, shape=name, seconds_neighbors50=s, seconds_sklearn_k15=time.monotonic() - t,
            vote_equals_sklearn=bool(np.array_equal(mine, ref)), mismatches=int((mine != ref).sum()), accuracy=float((mine == yq).mean()))

if part == "mlp":
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name, n, d, k, nq in (("blood_uce", 48000, 1280, 71, 16000), ("lung_gf", 20000, 256, 57, 7000)):
        x, y, q, yq = synth(n, d, k, nq=nq, sep=0.8)
        sc = StandardScaler().fit(x)
        tx = torch.from_numpy(sc.transform(x).astype(np.float32))
        tq = torch.from_numpy(sc.transform(q).astype(np.float32))
        ty = torch.from_numpy(y.astype(np.int64))
        counts = np.bincount(y, minlength=k)
        w = torch.from_numpy((n / (k * counts)).astype(np.float32))
        preds = []
        for rep in range(2):
            torch.manual_seed(0)
            g = torch.Generator().manual_seed(0)
            net = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.ReLU(), torch.nn.Linear(512, k))
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
            loss_fn = torch.nn.CrossEntropyLoss(weight=w)
            t = time.monotonic()
            for epoch in range(30):
                perm = torch.randperm(n, generator=g)
                for i in range(0, n, 256):
                    b = perm[i:i + 256]
                    opt.zero_grad()
                    loss = loss_fn(net(tx[b]), ty[b])
                    loss.backward()
                    opt.step()
            s = time.monotonic() - t
            with torch.no_grad():
                preds.append(net(tq).argmax(1).numpy())
        out(part=part, shape=name, seconds_30_epochs=s, repeat_identical=bool(np.array_equal(preds[0], preds[1])),
            accuracy=float((preds[0] == yq).mean()), final_loss=float(loss))

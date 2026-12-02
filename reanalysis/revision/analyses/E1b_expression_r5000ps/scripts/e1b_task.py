"""E1b worker: the new expression arm for one (cohort, donor fold); pending units of one phase, in order.

Usage: e1b_task.py <cohort> <fold> <phase: gate|grid> <cpu>
Features follow E2's run_unit.py for the cell (log1p_cp10k, R5000, Ps) step by step, with every fitted step
(gene panel, gene scaler, PCA, PC scaler) fitted on the training cells of the unit at hand. One numerical thread.
Each unit is written once (array, then write-once marker); finished units are skipped.
"""
import os
import sys
cohort, fold, phase, cpu = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.sched_setaffinity(0, {cpu})
sys.dont_write_bytecode = True
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_common as b
e1 = b.e1
THREADS = 1


def log(*values):
    print(b.now(), *values, flush=True)


def neighbours(train_x, query_x):                       # as in E1 e1_task.py
    from sklearn.neighbors import NearestNeighbors
    with threadpool_limits(limits=THREADS):
        nn = NearestNeighbors(n_neighbors=e1.KNN_STORE, algorithm="brute", metric="euclidean").fit(train_x)
        return nn.kneighbors(query_x, return_distance=False)


def fit_mlp(tx, codes, qx, n_classes_total, seed):      # copied unchanged from E1 e1_task.py
    import torch
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    present = np.unique(codes)
    local = np.full(n_classes_total, -1, dtype=np.int64)
    local[present] = np.arange(len(present))
    yl = local[codes]
    counts = np.bincount(yl, minlength=len(present))
    weight = torch.from_numpy((len(yl) / (len(present) * counts)).astype(np.float32))
    xt, xq, yt = torch.from_numpy(tx.astype(np.float32)), torch.from_numpy(qx.astype(np.float32)), torch.from_numpy(yl)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(tx.shape[1], e1.MLP["hidden"]), torch.nn.ReLU(), torch.nn.Linear(e1.MLP["hidden"], len(present)))
    opt = torch.optim.Adam(net.parameters(), lr=e1.MLP["lr"], weight_decay=e1.MLP["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    loss = None
    for _ in range(e1.MLP["epochs"]):
        perm = torch.randperm(len(yl), generator=generator)
        for i in range(0, len(yl), e1.MLP["batch"]):
            sel = perm[i:i + e1.MLP["batch"]]
            opt.zero_grad()
            loss = loss_fn(net(xt[sel]), yt[sel])
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = present[net(xq).argmax(1).numpy()]
    return pred, dict(final_minibatch_loss=float(loss), torch=torch.__version__)


def build_features(k, x, train, query, n_panel):
    """E2 run_unit.py, cell (log1p_cp10k, R<n>, Ps): panel -> log1p CP10K -> scaler -> PCA 50 -> scaler."""
    rows = train | query
    tr, qr = train[rows], query[rows]
    with threadpool_limits(limits=THREADS):
        panel = k.core().select_panel(x, train, n_panel)                 # raw-count variance in the training cells
        feats = k.core().count_features(x[rows], panel)                   # library total over all genes; row-wise
        b.need(feats.dtype == np.float64 and np.isfinite(feats).all() and feats.shape[1] == len(panel), "Invalid features")
        scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(feats[tr])
        tx, qx = scaler.transform(feats[tr]), scaler.transform(feats[qr])
        del feats
        pca = PCA(n_components=b.N_PCS, svd_solver=b.PCA_SOLVER).fit(tx)
        ztr, zq = pca.transform(tx), pca.transform(qx)
        del tx, qx
        pc_scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(ztr)
        ptx, pqx = pc_scaler.transform(ztr), pc_scaler.transform(zq)
    info = dict(n_panel=int(len(panel)), panel_sha256=b.array_digest(np.asarray(panel, dtype=np.int64)),
                pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()),
                training_features_sha256=b.array_digest(ptx))
    return dict(ptx=ptx, pqx=pqx, ztr=ztr, zq=zq, info=info)


def main():
    k = e1.kernels()
    versions = k.validate_environment()
    b.need(fold in b.FOLDS and phase in ("gate", "grid"), "Invalid task")
    cfg = e1.COHORTS[cohort]
    protocol_sha = b.protocol_sha(cohort)
    if phase == "grid":
        b.need(b.read(b.gate_dir(cohort) / "GATE.json")["status"] == "PASS", "Cohort did not pass the E2 reproduction gate")
    todo = [u for u in b.units(cohort) if u["phase"] == phase and not b.unit_paths(cohort, fold, u["id"])[1].exists()]
    if not todo:
        log("nothing to do")
        return
    a = e1.load_assignments(cohort)
    y = a[cfg["label"]].astype(str).to_numpy()
    universe = sorted(set(y))
    code_of = {label: i for i, label in enumerate(universe)}
    ycode = np.array([code_of[v] for v in y], dtype=np.int16)
    x = e1.load_counts(cohort, a)                         # source dtype (skin, lung) / float64 (blood), as E1 and E2
    code_sha = {n: b.sha(b.HERE / n) for n in ("e1b_task.py", "e1b_common.py")}
    base = b.owned(b.unit_paths(cohort, fold, "x")[0].parent)
    base.mkdir(parents=True, exist_ok=True)
    rank_cache, memo = {}, {}
    for u in todo:
        npz, marker = b.unit_paths(cohort, fold, u["id"])
        if marker.exists():
            continue
        started = b.now()
        tick = time.monotonic()
        train, query = e1.train_mask(cohort, a, fold, u, rank_cache)
        b.need(set(a.loc[train, "donor_id"]).isdisjoint(a.loc[query, "donor_id"]), "Donor leakage")
        digest = b.ordered_digest(a.loc[train, "cell_id"])
        stored = b.e1_training_digests(cohort, fold, u["e1_id"])
        b.need(set(stored.values()) == {digest}, "Training cells differ from the stored E1 unit " + u["e1_id"])
        key = train.tobytes()
        if memo.get("key") != key:
            memo.clear()
            memo.update(key=key, **build_features(k, x, train, query, b.N_PANEL[cohort]))
        feature_seconds = time.monotonic() - tick
        ptx, pqx = memo["ptx"], memo["pqx"]
        classes = np.unique(ycode[train])
        eligible = np.isin(ycode[query], classes)
        counts = np.bincount(ycode[train], minlength=len(universe)).astype(np.int32)
        arrays, info = dict(eligible=eligible, train_class_counts=counts), {}
        tick = time.monotonic()
        if u["readout"] == "lr":
            model = LogisticRegression(**k.environment()["classifier_parameters"])
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=THREADS):
                warnings.simplefilter("always")
                model.fit(ptx, y[train])
                pred = model.predict(pqx)
            info = dict(converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                        iterations=int(model.n_iter_.max()), warnings=sorted({w.category.__name__ for w in caught}))
            arrays["pred"] = np.array([code_of[v] for v in pred], dtype=np.int16)
        elif u["readout"] == "knn-pcstd":
            arrays["neighbor_codes"] = ycode[train][neighbours(ptx, pqx)]
            info = dict(input="50 standardized PCs")
        elif u["readout"] == "knn-pcraw":
            arrays["neighbor_codes"] = ycode[train][neighbours(memo["ztr"], memo["zq"])]
            info = dict(input="50 PCs, not rescaled")
        elif u["readout"] == "mlp":
            pred, info = fit_mlp(ptx, ycode[train].astype(np.int64), pqx, len(universe), u["seed"])
            arrays["pred"] = pred.astype(np.int16)
        else:
            raise ValueError("Unknown readout")
        seconds = time.monotonic() - tick
        tmp = npz.with_name(npz.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, npz)
        b.write_new(marker, dict(
            binding=dict(cohort=cohort, rep=b.ARM, fold=fold, unit=u["id"], label=cfg["label"]), unit=dict(u),
            train_cells=int(train.sum()), train_donors=int(a.loc[train, "donor_id"].nunique()), train_classes=int(len(classes)),
            query_cells=int(query.sum()), unsupported_query_cells=int((~eligible).sum()), features=int(ptx.shape[1]),
            training_ids_sha256=digest, equals_e1_training_ids_of=sorted(stored),
            query_ids_sha256=b.ordered_digest(a.loc[query, "cell_id"]), label_universe_sha256=b.ordered_digest(universe),
            seconds=seconds, feature_seconds=feature_seconds, threads=THREADS, cpus=[cpu], pid=os.getpid(),
            started_utc=started, finished_utc=b.now(), versions=versions, code_sha256=code_sha, protocol_sha256=protocol_sha,
            npz_sha256=b.sha(npz), **memo["info"], **info))
        log("done", u["id"], "train", int(train.sum()), "feature_s", round(feature_seconds, 1), "fit_s", round(seconds, 1),
            {kk: info[kk] for kk in ("iterations", "converged") if kk in info})
    log("task complete")


if __name__ == "__main__":
    main()

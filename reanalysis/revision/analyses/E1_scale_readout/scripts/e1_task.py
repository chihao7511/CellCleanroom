"""E1 worker: one (cohort, representation, donor fold); runs the pending units of one phase in order.

Usage: e1_task.py <cohort> <rep> <fold> <phase: gate|grid> <cpus: comma list> <threads>
Every unit is written once (array file, then a write-once JSON marker); finished units are skipped.
"""
import os
import sys
cohort, rep, fold, phase = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cpus, threads = [int(v) for v in sys.argv[5].split(",")], int(sys.argv[6])
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = str(threads)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.sched_setaffinity(0, set(cpus))
sys.dont_write_bytecode = True
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c


def log(*values):
    print(c.now(), *values, flush=True)


def fit_lr(k, tx, ytrain, qx):
    model = LogisticRegression(**k.environment()["classifier_parameters"])
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=threads):
        warnings.simplefilter("always")
        model.fit(tx, ytrain)
        pred = model.predict(qx)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, pred, dict(converged=converged, iterations=int(model.n_iter_.max()),
                             warnings=sorted({w.category.__name__ for w in caught}))


def neighbours(train_x, query_x):
    from sklearn.neighbors import NearestNeighbors
    with threadpool_limits(limits=threads):
        nn = NearestNeighbors(n_neighbors=c.KNN_STORE, algorithm="brute", metric="euclidean").fit(train_x)
        return nn.kneighbors(query_x, return_distance=False)


def fit_mlp(tx, codes, qx, n_classes_total, seed):
    """One hidden layer, class-weighted cross-entropy, fixed epochs, last-epoch weights; classes = training labels."""
    import torch
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    present = np.unique(codes)
    local = np.full(n_classes_total, -1, dtype=np.int64)
    local[present] = np.arange(len(present))
    yl = local[codes]
    counts = np.bincount(yl, minlength=len(present))
    weight = torch.from_numpy((len(yl) / (len(present) * counts)).astype(np.float32))      # sklearn "balanced" weights
    xt, xq, yt = torch.from_numpy(tx.astype(np.float32)), torch.from_numpy(qx.astype(np.float32)), torch.from_numpy(yl)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(tx.shape[1], c.MLP["hidden"]), torch.nn.ReLU(), torch.nn.Linear(c.MLP["hidden"], len(present)))
    opt = torch.optim.Adam(net.parameters(), lr=c.MLP["lr"], weight_decay=c.MLP["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    loss = None
    for _ in range(c.MLP["epochs"]):
        perm = torch.randperm(len(yl), generator=generator)
        for i in range(0, len(yl), c.MLP["batch"]):
            b = perm[i:i + c.MLP["batch"]]
            opt.zero_grad()
            loss = loss_fn(net(xt[b]), yt[b])
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = present[net(xq).argmax(1).numpy()]
    return pred, dict(final_minibatch_loss=float(loss), torch=torch.__version__)


def main():
    k = c.kernels()
    versions = k.validate_environment()
    need = c.need
    need(rep in c.REPS and fold in c.FOLDS and phase in ("gate", "grid"), "Invalid task")
    cfg = c.COHORTS[cohort]
    need(phase != "gate" or threads == cfg["original_threads"], "Gate fits use the numerical thread count of the stored fits")
    need(phase != "grid" or (threads == 1 and len(cpus) == 1), "Grid fits are single-threaded on one CPU")
    protocol_sha = c.protocol_sha(cohort)
    if phase == "grid":
        need(c.read(c.gate_dir(cohort) / "GATE.json")["status"] == "PASS", "Cohort did not pass the reproduction gate")
    todo = [u for u in c.units(cohort, rep) if u["phase"] == phase and not c.unit_paths(cohort, rep, fold, u["id"])[1].exists()]
    if not todo:
        log("nothing to do")
        return
    a = c.load_assignments(cohort)
    y = a[cfg["label"]].astype(str).to_numpy()
    universe = sorted(set(y))
    code_of = {label: i for i, label in enumerate(universe)}
    ycode = np.array([code_of[v] for v in y], dtype=np.int16)
    if rep == "expression":
        x, z, source = c.load_counts(cohort, a), None, dict(source=str(cfg["counts"]), sha256=c.inputs()[cohort]["counts_sha256"])
    else:
        x = None
        z, source = c.load_embedding(cohort, rep, a)
    code_sha = {n: c.sha(c.HERE / n) for n in ("e1_task.py", "e1_common.py")}
    base = c.owned(c.unit_paths(cohort, rep, fold, "x")[0].parent)
    base.mkdir(parents=True, exist_ok=True)
    rank_cache, memo = {}, {}
    for u in todo:
        npz, marker = c.unit_paths(cohort, rep, fold, u["id"])
        if marker.exists():
            continue
        started = c.now()
        tick = time.monotonic()
        train, query = c.train_mask(cohort, a, fold, u, rank_cache)
        need(set(a.loc[train, "donor_id"]).isdisjoint(a.loc[query, "donor_id"]), "Donor leakage")
        need(len(set(y[train])) > 1, "Degenerate training classes")
        key = train.tobytes()
        if memo.get("key") != key:                       # features depend only on the training mask
            memo.clear()
            if rep == "expression":
                panel = k.core().select_panel(x, train, 1000)        # training-subset raw-count variance
                features = k.core().count_features(x, panel)          # CP10K, log1p, float64
            else:
                panel, features = np.array([], dtype=np.int64), z
            need(features.dtype == np.float64, "Features must be float64")
            scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(features[train])
            tx, qx = scaler.transform(features[train]), scaler.transform(features[query])
            need(np.isfinite(tx).all() and np.isfinite(qx).all(), "Nonfinite features")
            memo.update(key=key, panel=panel, scaler=scaler, tx=tx, qx=qx)
            del features
        panel, scaler, tx, qx = memo["panel"], memo["scaler"], memo["tx"], memo["qx"]
        feature_seconds = time.monotonic() - tick
        classes = np.unique(ycode[train])
        eligible = np.isin(ycode[query], classes)
        counts = np.bincount(ycode[train], minlength=len(universe)).astype(np.int32)
        arrays, info = dict(eligible=eligible, train_class_counts=counts), {}
        tick = time.monotonic()
        if u["readout"] == "lr":
            model, pred, info = fit_lr(k, tx, y[train], qx)
            arrays["pred"] = np.array([code_of[v] for v in pred], dtype=np.int16)
            if u["id"] == "lr__full__gate":
                params = npz.with_name(u["id"] + ".params.npz")
                tmp = params.with_name(params.name + ".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, panel=panel, mean=scaler.mean_, scale=scaler.scale_, coef=model.coef_,
                                        intercept=model.intercept_, classes=model.classes_.astype(str))
                os.replace(tmp, params)
                info.update(training_features_sha256=c.array_digest(tx), query_features_sha256=c.array_digest(qx),
                            params_sha256=c.sha(params))
        elif u["readout"] == "knn-std":
            arrays["neighbor_codes"] = ycode[train][neighbours(tx, qx)]
        elif u["readout"] == "knn-conv":
            if rep == "expression":
                from sklearn.decomposition import PCA
                with threadpool_limits(limits=threads):
                    pca = PCA(n_components=c.PCA_COMPONENTS, svd_solver="full").fit(tx)
                    ptx, pqx = pca.transform(tx), pca.transform(qx)
                info.update(pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()), input="pca50_of_standardized_expression")
                arrays["neighbor_codes"] = ycode[train][neighbours(ptx, pqx)]
            else:
                info.update(input="stored_l2_embedding_unscaled")
                arrays["neighbor_codes"] = ycode[train][neighbours(z[train], z[query])]
        elif u["readout"] == "mlp":
            pred, info = fit_mlp(tx, ycode[train].astype(np.int64), qx, len(universe), u["seed"])
            arrays["pred"] = pred.astype(np.int16)
        else:
            raise ValueError("Unknown readout")
        seconds = time.monotonic() - tick
        tmp = npz.with_name(npz.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, npz)
        c.write_new(marker, dict(
            binding=dict(cohort=cohort, rep=rep, fold=fold, unit=u["id"], label=cfg["label"]),
            unit={kk: vv for kk, vv in u.items()}, source=source,
            train_cells=int(train.sum()), train_donors=int(a.loc[train, "donor_id"].nunique()), train_classes=int(len(classes)),
            query_cells=int(query.sum()), unsupported_query_cells=int((~eligible).sum()), features=int(tx.shape[1]),
            training_ids_sha256=c.ordered_digest(a.loc[train, "cell_id"]), query_ids_sha256=c.ordered_digest(a.loc[query, "cell_id"]),
            training_labels_sha256=c.ordered_digest(y[train]), label_universe_sha256=c.ordered_digest(universe),
            seconds=seconds, feature_seconds=feature_seconds, threads=threads, cpus=cpus, pid=os.getpid(),
            started_utc=started, finished_utc=c.now(), versions=versions, code_sha256=code_sha, protocol_sha256=protocol_sha,
            npz_sha256=c.sha(npz), **info))
        log("done", u["id"], "train", int(train.sum()), "seconds", round(seconds, 1), {kk: info[kk] for kk in ("iterations", "converged") if kk in info})
    log("task complete")


if __name__ == "__main__":
    main()

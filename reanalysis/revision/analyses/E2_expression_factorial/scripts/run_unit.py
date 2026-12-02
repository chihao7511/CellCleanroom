"""One unit of work: one cohort x one feature specification x one donor fold; all label levels.

Usage: run_unit.py --unit <unit id> --cores <comma separated core ids>
The number of cores must equal the unit's thread count (1 for every unit except the 'anchor' units, which
reproduce stored fits and use the thread count of those stored fits). Each fit is written atomically
(temporary folder, then rename) and a completed fit is never refitted.
"""
import argparse
import os
import sys

_p = argparse.ArgumentParser()
_p.add_argument("--unit", required=True)
_p.add_argument("--cores", required=True)
ARGS = _p.parse_args()
CORES = [int(v) for v in ARGS.cores.split(",")]
os.sched_setaffinity(0, set(CORES))
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = str(len(CORES))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import json
import time
import traceback
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c

THREADS = len(CORES)


def row_totals(x):
    totals = np.asarray(x.sum(axis=1)).ravel()           # source dtype of x (float32 skin/lung, float64 blood)
    c.need((totals > 0).all(), "Zero-count cell")
    return totals


def select(x, train, sel, universe=None):
    """Training-fold gene panel. R = raw-count variance (published); L = variance of log1p(CP10K)."""
    criterion, size = sel[0], int(sel[1:])
    if universe is not None:
        c.need(criterion == "R", "Restricted universes use the published criterion only")
        local = c.core().select_panel(x[:, universe], train, size)
        return universe[local]
    if criterion == "R":
        return c.core().select_panel(x, train, size)
    raw_train = x[train]
    totals = row_totals(raw_train)
    logged = raw_train[:, np.arange(x.shape[1])].astype(np.float64).multiply((10000. / totals)[:, None]).tocsr()
    logged.data = np.log1p(logged.data)
    return c.core().select_panel(logged, np.ones(logged.shape[0], dtype=bool), size)


def features(x, panel, norm):
    if norm == "log1p_cp10k":
        return c.core().count_features(x, panel)          # pinned published recipe
    sub = x[:, panel].astype(np.float64)
    if norm == "cp10k":
        return sub.multiply((10000. / row_totals(x))[:, None]).tocsr().toarray()
    if norm == "raw":
        return sub.toarray()
    if norm == "log1p_raw":
        sub = sub.tocsr()
        sub.data = np.log1p(sub.data)
        return sub.toarray()
    raise ValueError(norm)


def fit_level(folder, unit, rep, level, a, train, query, tx, qx, extra_params, replay_features, meta):
    if folder.exists():
        done = c.read(folder / "COMPLETE.json")
        for name, digest in done["outputs"].items():
            c.need(c.sha(folder / name) == digest, "Completed fit changed: " + str(folder / name))
        return "REUSED_NO_REFIT"
    folder.parent.mkdir(parents=True, exist_ok=True)
    work = folder.with_name(folder.name + ".partial-" + uuid.uuid4().hex)
    work.mkdir()
    try:
        y = a[level].astype(str).to_numpy()
        c.need(len(set(y[train])) > 1, "Degenerate training classes")
        model = LogisticRegression(**c.environment()["classifier_parameters"])
        tick = time.monotonic()
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=THREADS):
            warnings.simplefilter("always")
            model.fit(tx, y[train])
            predictions = model.predict(qx)
        seconds = time.monotonic() - tick
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        params = dict(coef=model.coef_, intercept=model.intercept_, classes=model.classes_.astype(str), **extra_params)
        manual_mismatch = None
        if replay_features is not None:                   # stored-parameter replay (genes only), as in the production code
            with threadpool_limits(limits=THREADS):
                manual = c.independent().manual_predict(replay_features, params)
            manual_mismatch = int((manual != predictions).sum())
        np.savez_compressed(work / "parameters.npz", **params)
        rows = a.loc[query, ["cell_id", "donor_id"]].copy()
        rows["true_label"], rows["prediction"] = y[query], predictions
        rows["eligible"] = np.isin(y[query], model.classes_).astype(int)
        rows.to_csv(work / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        outputs = {p.name: c.sha(p) for p in sorted(work.iterdir())}
        (work / "COMPLETE.json").write_text(json.dumps(dict(
            unit=unit["id"], cohort=unit["cohort"], kind=unit["kind"], rep=rep, level=level, fold=unit["fold"],
            norm=unit["norm"], sel=unit["sel"], vocab=unit.get("vocab"), denom=unit.get("denom"), role=unit["role"],
            converged=converged, iterations=int(model.n_iter_.max()), seconds=seconds, threads=THREADS, cores=CORES,
            warning_categories=sorted({w.category.__name__ for w in caught}),
            train_cells=int(train.sum()), query_cells=int(query.sum()), n_features=int(tx.shape[1]),
            training_classes=int(len(model.classes_)), unsupported_query_cells=int((rows.eligible == 0).sum()),
            manual_replay_mismatches=manual_mismatch,
            training_ids_sha256=c.ordered_digest(a.loc[train, "cell_id"]), query_ids_sha256=c.ordered_digest(a.loc[query, "cell_id"]),
            training_features_sha256=c.array_digest(tx), **meta,
            classifier_parameters=model.get_params(), versions=c.validate_environment(), finished_at=c.now(),
            code_sha256={n: c.sha(c.HERE / n) for n in ("run_unit.py", "e2common.py")}, outputs=outputs), indent=2) + "\n")
        os.rename(work, folder)
        return "NEW_FIT" if converged else "NEW_FIT_NOT_CONVERGED"
    except BaseException:
        (work / "FAILED.json").write_text(json.dumps(dict(traceback=traceback.format_exc(), time=c.now()), indent=2) + "\n")
        os.rename(work, folder.with_name(folder.name + ".failed-" + uuid.uuid4().hex))
        raise


def main():
    unit = c.units()[ARGS.unit]
    c.need(THREADS == unit["threads"], "Core count differs from the unit's thread count")
    marker = c.unit_marker(unit)
    if marker.exists():
        print(json.dumps(dict(unit=unit["id"], state="ALREADY_COMPLETE")), flush=True)
        return
    protocol = c.read(c.BASE / "PROTOCOL.sha256.json")
    c.need(c.sha(c.BASE / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing")
    c.validate_environment()
    cfg = c.COHORTS[unit["cohort"]]
    levels = list(cfg["levels"])
    tick = time.monotonic()
    a, x, _ = c.load_inputs(unit["cohort"])
    query = a.donor_fold.to_numpy() == unit["fold"]
    train = ~query
    c.need(set(a.loc[train, "donor_id"]).isdisjoint(a.loc[query, "donor_id"]), "Donor leakage")
    meta = dict(source_dtype=str(x.dtype))
    universe = None
    if unit["kind"] == "restrict":
        masks = np.load(c.RESULTS / "coverage" / f"masks_{unit['cohort']}.npz")
        universe = np.flatnonzero(masks[unit["vocab"]])
        c.need(len(universe) >= 1000, "Fewer than 1,000 genes in the restricted universe")
        meta["universe_genes"] = int(len(universe))
    with threadpool_limits(limits=THREADS):
        if universe is not None and unit["denom"] == "restricted":
            xu = x[:, universe]                            # the published pipeline applied to the restricted matrix
            local = c.core().select_panel(xu, train, 1000)
            panel = universe[local]
            feats = c.core().count_features(xu, local)
        else:
            panel = select(x, train, unit["sel"], universe)
            feats = features(x, panel, unit["norm"])       # library totals over all retained genes
        c.need(feats.dtype == np.float64 and np.isfinite(feats).all() and feats.shape[1] == len(panel), "Invalid features")
        meta.update(panel_sha256=c.array_digest(np.asarray(panel, dtype=np.int64)), n_panel=int(len(panel)))
        scaler = StandardScaler(**c.environment()["scaler_parameters"]).fit(feats[train])
        tx, qx = scaler.transform(feats[train]), scaler.transform(feats[query])
        states = {}
        for rep in unit["reps"]:
            if rep in ("G", "G_t1diag"):
                extra = dict(panel=panel, mean=scaler.mean_, scale=scaler.scale_)
                for level in levels:
                    states[f"{rep}/{level}"] = fit_level(c.fit_dir(unit, rep, level), unit, rep, level, a, train, query,
                                                         tx, qx, extra, feats[query], meta)
            else:
                source_train, source_query = (tx, qx) if rep == "Ps" else (feats[train], feats[query])
                pca = PCA(n_components=c.N_PCS, svd_solver="covariance_eigh").fit(source_train)
                ztr, zq = pca.transform(source_train), pca.transform(source_query)
                pc_scaler = StandardScaler(**c.environment()["scaler_parameters"]).fit(ztr)
                ptx, pqx = pc_scaler.transform(ztr), pc_scaler.transform(zq)
                extra = dict(panel=panel, gene_mean=scaler.mean_, gene_scale=scaler.scale_, pca_components=pca.components_,
                             pca_mean=pca.mean_, explained_variance_ratio=pca.explained_variance_ratio_,
                             pc_mean=pc_scaler.mean_, pc_scale=pc_scaler.scale_)
                pmeta = dict(meta, pca_input="standardized genes" if rep == "Ps" else "centred genes (no variance scaling)",
                             pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()))
                for level in levels:
                    states[f"{rep}/{level}"] = fit_level(c.fit_dir(unit, rep, level), unit, rep, level, a, train, query,
                                                         ptx, pqx, extra, None, pmeta)
                del ztr, zq, ptx, pqx
    c.write_new(marker, dict(unit=unit, states=states, wall_seconds=time.monotonic() - tick, finished_at=c.now(), cores=CORES,
                             protocol_sha256=protocol["sha256"]))
    print(json.dumps(dict(unit=unit["id"], states=states, wall_seconds=time.monotonic() - tick)), flush=True)


if __name__ == "__main__":
    main()

"""One E3 unit: cohort x mask x library-size variant x configuration x donor fold; all label levels.

Usage: e3_task.py --unit <unit id> --cores <comma separated core ids>   (number of cores = thread count of the unit)
Order of operations is that of E2's run_unit.py (sha256 f8aadd6b...0a1) for the two E2 cells
(log1p_cp10k, R1000, G) and (log1p_cp10k, R5000, Ps); the only change is the count matrix that enters.
Each fit is written atomically and never refitted.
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
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c

THREADS = len(CORES)


def fit_level(folder, unit, level, a, train, query, tx, qx, extra_params, replay_features, meta):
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
        if replay_features is not None:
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
            unit=unit["id"], cohort=unit["cohort"], mask=unit["mask"], variant=unit["variant"], config=unit["config"], role=unit["role"],
            level=level, fold=unit["fold"], converged=converged, iterations=int(model.n_iter_.max()), seconds=seconds,
            threads=THREADS, cores=CORES, warning_categories=sorted({w.category.__name__ for w in caught}),
            train_cells=int(train.sum()), query_cells=int(query.sum()), n_features=int(tx.shape[1]),
            training_classes=int(len(model.classes_)), unsupported_query_cells=int((rows.eligible == 0).sum()),
            manual_replay_mismatches=manual_mismatch,
            training_ids_sha256=c.ordered_digest(a.loc[train, "cell_id"]), query_ids_sha256=c.ordered_digest(a.loc[query, "cell_id"]),
            training_features_sha256=c.array_digest(tx), **meta,
            classifier_parameters=model.get_params(), versions=c.validate_environment(), finished_at=c.now(),
            code_sha256={n: c.sha(c.HERE / n) for n in ("e3_task.py", "e3common.py")}, outputs=outputs), indent=2) + "\n")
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
    cfg, conf = c.COHORTS[unit["cohort"]], c.CONFIGS[unit["config"]]
    tick = time.monotonic()
    a, x, _ = c.load_inputs(unit["cohort"])
    query = a.donor_fold.to_numpy() == unit["fold"]
    train = ~query
    c.need(set(a.loc[train, "donor_id"]).isdisjoint(a.loc[query, "donor_id"]), "Donor leakage")
    if unit["mask"] == "none":
        mask = c.all_ones_mask(x)
        mask_sha = None
    else:
        receipt = c.mask_gate(unit["cohort"], unit["mask"])
        c.need(receipt is not None and receipt["status"] == "PASS", "Mask did not pass its gate")
        c.need(c.sha(c.mask_path(unit["cohort"], unit["mask"])) == receipt["mask_sha256"], "Mask file changed")
        mask = sp.load_npz(c.mask_path(unit["cohort"], unit["mask"])).tocsr()
        mask_sha = receipt["mask_sha256"]
    xm = c.apply_mask(x, mask)
    c.need(xm.nnz == mask.nnz, "Mask is not a subset of the stored counts")
    full_totals = np.asarray(x.sum(axis=1)).ravel()                    # source dtype, as in the pinned recipe
    masked_totals = np.asarray(xm.sum(axis=1)).ravel()
    c.need((masked_totals > 0).all(), "A cell has no count left after masking")
    meta = dict(source_dtype=str(x.dtype), mask_sha256=mask_sha, mask_entries=int(mask.nnz), count_entries=int(x.nnz),
                mean_masked_count_share=float(np.mean(masked_totals.astype(np.float64) / full_totals.astype(np.float64))))
    with threadpool_limits(limits=THREADS):
        panel = c.core().select_panel(xm, train, conf["n_genes"])       # training-fold raw-count variance of the masked counts
        if unit["variant"] == "unmasked_totals":
            values = xm[:, panel].astype(np.float64).multiply((10000. / full_totals)[:, None]).tocsr()
            values.data = np.log1p(values.data)
            feats = values.toarray()
        else:                                                           # 'masked_totals' and the all-ones gate arm
            feats = c.core().count_features(xm, panel)                  # pinned published recipe on the masked matrix
        c.need(feats.dtype == np.float64 and np.isfinite(feats).all() and feats.shape[1] == len(panel), "Invalid features")
        meta.update(panel_sha256=c.array_digest(np.asarray(panel, dtype=np.int64)), n_panel=int(len(panel)),
                    library_size="unmasked counts" if unit["variant"] == "unmasked_totals" else "masked counts")
        scaler = StandardScaler(**c.environment()["scaler_parameters"]).fit(feats[train])
        tx, qx = scaler.transform(feats[train]), scaler.transform(feats[query])
        states = {}
        if conf["pcs"] is None:
            extra = dict(panel=panel, mean=scaler.mean_, scale=scaler.scale_)
            for level in cfg["levels"]:
                states[level] = fit_level(c.fit_dir(unit, level), unit, level, a, train, query, tx, qx, extra, feats[query], meta)
        else:
            pca = PCA(n_components=conf["pcs"], svd_solver="covariance_eigh").fit(tx)
            ztr, zq = pca.transform(tx), pca.transform(qx)
            pc_scaler = StandardScaler(**c.environment()["scaler_parameters"]).fit(ztr)
            ptx, pqx = pc_scaler.transform(ztr), pc_scaler.transform(zq)
            extra = dict(panel=panel, gene_mean=scaler.mean_, gene_scale=scaler.scale_, pca_components=pca.components_,
                         pca_mean=pca.mean_, explained_variance_ratio=pca.explained_variance_ratio_,
                         pc_mean=pc_scaler.mean_, pc_scale=pc_scaler.scale_)
            pmeta = dict(meta, pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()))
            for level in cfg["levels"]:
                states[level] = fit_level(c.fit_dir(unit, level), unit, level, a, train, query, ptx, pqx, extra, None, pmeta)
    c.write_new(marker, dict(unit=unit, states=states, wall_seconds=time.monotonic() - tick, finished_at=c.now(), cores=CORES,
                             protocol_sha256=protocol["sha256"]))
    print(json.dumps(dict(unit=unit["id"], states=states, wall_seconds=time.monotonic() - tick)), flush=True)


if __name__ == "__main__":
    main()

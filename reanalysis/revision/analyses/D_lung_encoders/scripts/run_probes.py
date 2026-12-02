"""One probe worker: one representation x one split x one fold, both label levels.

Mirrors skin_annotation_production_v2/prod_engine.py (features_for, fit_level, run_fold):
float64 features, training-only StandardScaler, fixed class-balanced lbfgs logistic regression,
two numerical threads. Pinned kernels come from probe_kernels.py. Each label level is written
atomically (temporary folder, then rename); a completed level is never refitted.
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import time
import traceback
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import probe_kernels as k

MODEL_OF = {"geneformer": ("geneformer_v1", "embedding.npy", 256), "geneformer_secondary": ("geneformer_v1", "secondary_layer_minus2_l2.npy", 256),
            "scgpt": ("scgpt_cp", "embedding.npy", 512), "uce4": ("uce_4l", "embedding.npy", 1280), "uce33": ("uce_33l", "embedding.npy", 1280)}
METHODS = ("expression", "geneformer", "scgpt", "uce4", "uce33", "geneformer_secondary")


def array_digest(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(json.dumps([str(a.dtype), list(a.shape)]).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def load_inputs(cfg):
    import anndata as ad
    a = pd.read_csv(cfg["assignments"], keep_default_na=False)
    k.need(c.sha(cfg["assignments"]) == cfg["assignments_sha256"] and c.sha(cfg["counts_h5ad"]) == cfg["counts_sha256"], "Frozen inputs changed")
    k.need(a.cell_id.is_unique and not a[["cell_id", "donor_id", *cfg["levels"], "donor_fold", "random_fold"]].isna().any().any(), "Invalid assignments")
    for split in ("donor", "random"):
        k.need(set(a[split + "_fold"]) == set(range(4)), "Invalid four-fold assignments")
    k.need(a.groupby("donor_id").donor_fold.nunique().eq(1).all(), "Donor leakage in assignments")
    data = ad.read_h5ad(cfg["counts_h5ad"])
    k.need(data.obs_names.tolist() == a.cell_id.tolist(), "Counts and assignments differ in order")
    x = data.X.tocsr()                      # source dtype preserved (no cast before row totals)
    k.need(np.isfinite(x.data).all() and (x.data >= 0).all() and (x.data == np.floor(x.data)).all(), "Not raw counts")
    return a, x


def embedding(cfg, method, a):
    model, name, dimension = MODEL_OF[method]
    job = Path(cfg["embedding_jobs"][model])
    k.need((job / "VERIFIED.json").exists(), "Embedding job is not independently verified: " + model)
    marker = c.read(job / "COMPLETE.json")
    out = job / "invocations" / Path(marker["invocation"]).name
    k.need(c.sha(out / "COMPLETE.json") == marker["completion_sha256"], "Embedding completion changed")
    done = c.read(out / "COMPLETE.json")
    k.need(c.read(job / "VERIFIED.json")["completion_sha256"] == marker["completion_sha256"], "Stale embedding verification")
    k.need(c.sha(out / name) == done["output_sha256"][name], "Embedding bytes changed")
    k.need((out / "embedding_cell_ids.txt").read_text().splitlines() == a.cell_id.tolist(), "Embedding order differs from assignments")
    raw = np.load(out / name, allow_pickle=False, mmap_mode="r")
    k.need(raw.shape == (len(a), dimension) and raw.dtype.kind == "f" and np.isfinite(raw).all(), "Embedding axes/numerics")
    np.testing.assert_allclose(np.linalg.norm(raw, axis=1), 1, atol=1e-5, rtol=1e-5)
    source = dict(source=str(out / name), sha256=done["output_sha256"][name], source_dtype=str(raw.dtype), feature_dtype="float64",
                  layer=-2 if method == "geneformer_secondary" else (-1 if method == "geneformer" else None))
    return np.asarray(raw, dtype=np.float64), np.array([], dtype=np.int64), source


def features_for(cfg, a, x, method, train):
    if method == "expression":
        panel = k.core().select_panel(x, train, 1000)
        totals = np.asarray(x.sum(axis=1)).ravel()
        return k.core().count_features(x, panel), panel, {
            "source": "raw_counts", "source_dtype": str(x.dtype), "feature_dtype": "float64",
            "normalization_total_dtype": str(totals.dtype), "normalization_totals_sha256": array_digest(totals)}
    return embedding(cfg, method, a)


def fit_level(folder, cfg, a, method, split, fold, level, features, panel, scaler, source, train, query):
    if folder.exists():
        done = c.read(folder / "COMPLETE.json")
        for name, digest in done["outputs"].items():
            k.need(c.sha(folder / name) == digest, "Completed fit changed: " + name)
        return "REUSED_NO_REFIT"
    work = folder.with_name(folder.name + ".partial-" + uuid.uuid4().hex)
    work.mkdir(parents=True)
    recipe = k.environment()
    y = a[level].to_numpy(dtype=str)
    k.need(len(set(y[train])) > 1, "Degenerate training classes")
    tx = scaler.transform(features[train])
    qx = scaler.transform(features[query])
    model = LogisticRegression(**recipe["classifier_parameters"])
    binding = dict(cohort=cfg["name"], method=method, split=split, fold=fold, level=level)
    start = dict(binding=binding, source=source, feature_dtype=str(features.dtype),
        training_ids_sha256=c.ordered_digest(a.loc[train, "cell_id"]), query_ids_sha256=c.ordered_digest(a.loc[query, "cell_id"]),
        training_features_sha256=array_digest(tx), query_features_sha256=array_digest(qx),
        training_labels_sha256=c.ordered_digest(y[train]), classifier_parameters=model.get_params(),
        scaler_parameters=scaler.get_params(), versions=k.validate_environment(), started_at=c.now(), pid=os.getpid(),
        code_sha256={n: c.sha(c.HERE / n) for n in ("run_probes.py", "probe_kernels.py", "common.py")}, kernel_pins=k.PINS)
    (work / "STARTED.json").write_text(json.dumps(start, indent=2) + "\n")
    try:
        tick = time.monotonic()
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
            warnings.simplefilter("always")
            model.fit(tx, y[train])
            predictions = model.predict(qx)
            decisions = model.decision_function(qx)
        seconds = time.monotonic() - tick
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        params = dict(panel=panel, mean=scaler.mean_, scale=scaler.scale_, variance=scaler.var_,
            n_samples_seen=np.asarray(scaler.n_samples_seen_), coef=model.coef_, intercept=model.intercept_,
            classes=model.classes_.astype(str))
        with threadpool_limits(limits=2):
            manual = k.independent().manual_predict(features[query], params)
        k.need(np.array_equal(manual, predictions), "Manual replay of stored parameters differs from classifier predictions")
        np.savez_compressed(work / "parameters.npz", **params)
        np.save(work / "decisions.npy", decisions, allow_pickle=False)
        rows = a.loc[query, ["cell_id", "donor_id"]].copy()
        rows["batch_id"] = rows.donor_id            # identity column required by the pinned matched(); no batch bootstrap
        rows["true_label"], rows["prediction"] = y[query], predictions
        rows["eligible"] = np.isin(y[query], model.classes_).astype(int)
        rows["method"], rows["level"], rows["split"], rows["fold"] = method, level, split, fold
        rows.to_csv(work / "predictions.csv", index=False)
        metrics, labels = k.core().score(y[query], predictions, rows.eligible.astype(bool), sorted(set(y)))
        (work / "METRICS.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (work / "LABELS.json").write_text(json.dumps(labels, indent=2) + "\n")
        outputs = {p.name: c.sha(p) for p in sorted(work.iterdir())}
        (work / "COMPLETE.json").write_text(json.dumps(dict(binding=binding,
            status="FITTED" if converged else "FITTED_NOT_CONVERGED_RETAINED_AS_IS",
            converged=converged, iterations=int(model.n_iter_.max()),
            warning_categories=[w.category.__name__ for w in caught], warnings=[str(w.message) for w in caught],
            classifier_parameters=model.get_params(), train_cells=int(train.sum()), query_cells=int(query.sum()),
            training_classes={v: int((y[train] == v).sum()) for v in model.classes_},
            unsupported_query_cells=int((rows.eligible == 0).sum()), manual_replay_exact=True,
            seconds=seconds, finished_at=c.now(), outputs=outputs), indent=2) + "\n")
        os.rename(work, folder)
        return "NEW_FIT" if converged else "NEW_FIT_NOT_CONVERGED"
    except BaseException:
        (work / "FAILED.json").write_text(json.dumps(dict(traceback=traceback.format_exc(), time=c.now(), partial_retained=True), indent=2) + "\n")
        os.rename(work, folder.with_name(folder.name + ".failed-" + uuid.uuid4().hex))
        raise


def run_fold(cfg, method, split, fold):
    k.validate_environment()
    k.need(method in METHODS and split in ("random", "donor") and fold in range(4), "Invalid task")
    out = c.owned(Path(cfg["out"]) / method / f"{split}{fold}")
    levels = cfg["levels"]
    if all((out / level / "COMPLETE.json").exists() for level in levels):
        return [fit_level(out / level, cfg, None, method, split, fold, level, None, None, None, None, None, None) for level in levels]
    a, x = load_inputs(cfg)
    query = a[split + "_fold"].to_numpy() == fold
    train = ~query
    if split == "donor":
        k.need(set(a.loc[train, "donor_id"]).isdisjoint(a.loc[query, "donor_id"]), "Donor leakage")
    features, panel, source = features_for(cfg, a, x, method, train)
    k.need(features.dtype == np.float64 and np.isfinite(features).all(), "Nonfinite/nonfloat64 features")
    scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(features[train])
    out.mkdir(parents=True, exist_ok=True)
    return [fit_level(out / level, cfg, a, method, split, fold, level, features, panel, scaler, source, train, query) for level in levels]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--fold", type=int, required=True)
    args = p.parse_args()
    states = run_fold(c.read(args.config), args.method, args.split, args.fold)
    print(json.dumps(dict(method=args.method, split=args.split, fold=args.fold, states=states, time=c.now())), flush=True)

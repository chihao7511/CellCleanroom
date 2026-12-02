"""G1 fit worker: one unit = one representation x one composition x one reference panel; fit on the panel, predict
the fixed query cells. One numerical thread, one pinned core.

  g1_fit.py unit <arm> <composition> <reference> <cpu> [<output-root relative to G1>]
  g1_fit.py selftest <cpu>            synthetic Poisson counts / Gaussian embeddings only; reads no study data

arm: expr_P | expr_S | geneformer | scgpt | uce4 | uce33
  expr_P   log1p(CP10K) -> 1,000 genes with highest raw-count variance in the panel -> StandardScaler -> probe
           (pinned select_panel / count_features of external_annotation_v2/core.py, as in the matched-cohort analyses)
  expr_S   log1p(CP10K) -> 5,000 genes -> StandardScaler -> 50 PCs (covariance_eigh) -> StandardScaler -> probe
           (the construction of E1b / E2 cell log1p_cp10k-R5000-Ps)
  encoder  stored L2-normalised embedding as float64 -> StandardScaler -> probe
Probe: class-balanced L2 logistic regression, parameters read from the pinned PROBE_ENVIRONMENT.json
(C=1, lbfgs, tol 1e-4, max_iter 1000, random_state 0). Every fitted step uses the reference panel only.
Expression arms also predict the same query cells from their full-object counts with the same fitted model
(secondary S1; no extra fit). A finished unit is never refitted (write-once marker).
"""
import os
import sys

THREADS = 1
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = str(THREADS)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g

D_PROBE_KERNELS_SHA = "94aeeb907453d51c6bc7e5239c73e1ed595e56ce7634a7dee42cbb7731ff6e49"
N_PANEL = {"expr_P": 1000, "expr_S": 5000}
N_PCS, PCA_SOLVER = 50, "covariance_eigh"
LABELS = sorted(g.L8)


def kernels():
    """D's probe_kernels.py (read-only, SHA-256 pinned) loads the pinned select_panel / count_features and probe parameters."""
    path = g.D / "scripts/probe_kernels.py"
    g.need(g.sha(path) == D_PROBE_KERNELS_SHA, "D probe_kernels.py changed")
    import importlib.util
    spec = importlib.util.spec_from_file_location("d_probe_kernels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expression_features(k, arm, x_panel, x_queries):
    """x_panel, x_queries[*]: raw-count CSR matrices on the expression gene universe. Returns standardized features."""
    n = x_panel.shape[0]
    stacked = sparse.vstack([x_panel] + list(x_queries), format="csr")
    train = np.zeros(stacked.shape[0], dtype=bool)
    train[:n] = True
    extra = {}
    with threadpool_limits(limits=THREADS):
        panel = k.core().select_panel(stacked, train, N_PANEL[arm])   # raw-count variance in the panel cells only
        feats = k.core().count_features(stacked, panel)             # library total over the gene universe; row-wise
        g.need(feats.dtype == np.float64 and np.isfinite(feats).all() and feats.shape[1] == len(panel), "Invalid features")
        scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(feats[train])
        g.need((scaler.scale_ > 0).all() and (scaler.var_ > 0).all(), "A selected gene has zero variance in the panel")
        z = scaler.transform(feats)
        del feats
        params = dict(panel=np.asarray(panel, dtype=np.int64), gene_mean=scaler.mean_, gene_scale=scaler.scale_)
        if arm == "expr_S":
            pca = PCA(n_components=N_PCS, svd_solver=PCA_SOLVER).fit(z[train])
            pcs = pca.transform(z)
            pc_scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(pcs[train])
            z = pc_scaler.transform(pcs)
            params.update(pca_mean=pca.mean_, pca_components=pca.components_, pc_mean=pc_scaler.mean_, pc_scale=pc_scaler.scale_)
            extra["pca_explained_variance_ratio_sum"] = float(pca.explained_variance_ratio_.sum())
    out, start = [], n
    for xq in x_queries:
        out.append(z[start:start + xq.shape[0]])
        start += xq.shape[0]
    return z[:n], out, params, extra


def embedding_features(k, e_panel, e_queries):
    feats = np.asarray(e_panel, dtype=np.float64)
    with threadpool_limits(limits=THREADS):
        scaler = StandardScaler(**k.environment()["scaler_parameters"]).fit(feats)
        return scaler.transform(feats), [scaler.transform(np.asarray(e, dtype=np.float64)) for e in e_queries], dict(mean=scaler.mean_, scale=scaler.scale_), {}


def probe(k, tx, y, queries):
    model = LogisticRegression(**k.environment()["classifier_parameters"])
    tick = time.monotonic()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=THREADS):
        warnings.simplefilter("always")
        model.fit(tx, y)
        preds = [model.predict(q) for q in queries]
        manual = [model.classes_[np.argmax(q @ model.coef_.T + model.intercept_, axis=1)] for q in queries]
    g.need(all(np.array_equal(a, b) for a, b in zip(preds, manual)), "Replay from stored coefficients differs from classifier predictions")
    info = dict(converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught), iterations=int(model.n_iter_.max()),
                warnings=sorted({w.category.__name__ for w in caught}), fit_predict_seconds=time.monotonic() - tick,
                classifier_parameters=model.get_params())
    return model, preds, info


def codes(values):
    index = {label: i for i, label in enumerate(LABELS)}
    return np.array([index[v] for v in values], dtype=np.int8)


def embedding_job(job, cell_ids, dimension):
    """Verified encoder job (D layout): returns the L2-normalised embedding with the row order checked."""
    g.need((job / "VERIFIED.json").exists(), "Embedding job is not independently verified: " + str(job))
    marker = g.read(job / "COMPLETE.json")
    out = job / "invocations" / Path(marker["invocation"]).name
    g.need(g.sha(out / "COMPLETE.json") == marker["completion_sha256"], "Embedding completion changed")
    done = g.read(out / "COMPLETE.json")
    verified = g.read(job / "VERIFIED.json")
    g.need(verified["status"] == "PASS_INDEPENDENT_OUTPUT_AND_BATCH_INTEGRITY" and verified["completion_sha256"] == marker["completion_sha256"], "Stale verification")
    g.need(g.sha(out / "embedding.npy") == done["output_sha256"]["embedding.npy"], "Embedding bytes changed")
    g.need((out / "embedding_cell_ids.txt").read_text().splitlines() == list(cell_ids), "Embedding row order")
    e = np.load(out / "embedding.npy", allow_pickle=False, mmap_mode="r")
    g.need(e.shape == (len(cell_ids), dimension) and e.dtype.kind == "f", "Embedding axes")
    return e, dict(source=str(out / "embedding.npy"), sha256=done["output_sha256"]["embedding.npy"], binding=done["binding"])


def run_unit(arm, comp, ref, cpu, root):
    g.need(arm in g.SIX and comp in g.COMPOSITIONS and ref in g.REFERENCES, "Invalid unit")
    protocol = g.protocol_sha()
    base = g.owned(g.G1 / root / arm)
    npz, marker = base / f"{comp}__{ref}.npz", base / f"{comp}__{ref}.json"
    if marker.exists():
        print("exists", marker, flush=True)
        return
    main_run = Path(root) == Path("results/fits")
    if main_run:
        part = "expression" if arm in g.EXPRESSION_ARMS else "encoder"
        g.need(g.read(g.G1 / "results/gate_determinism" / f"GATE_{part}.json")["status"] == "PASS", "Determinism gate (" + part + ") not passed")
        g.need(g.read(g.G1 / "results/gate_b2/GATE.json")["status"].startswith("PASS"), "B2 reproduction gate not passed")
    k = kernels()
    versions = k.validate_environment()
    started, tick = g.now(), time.monotonic()
    materialized = g.read(g.G1 / "data/MATERIALIZED.json")
    def checked(rel):
        g.need(g.sha(g.G1 / rel) == materialized["files"][rel], "Input changed: " + rel)
        return g.G1 / rel
    panels = pd.read_csv(checked("data/panels/panels_long.csv"), dtype=str)
    p = panels[(panels.composition == comp) & (panels.reference == ref)]
    g.need(len(p) == 1800 and p.cell_id.is_unique, "Panel size")
    prow = p.reference_row.astype(int).to_numpy()
    y = p.label.to_numpy(dtype=str)
    g.need(sorted(set(y)) == LABELS, "Panel labels")
    query = pd.read_csv(checked("data/query/query_cells.csv"), dtype=str)
    qrow = query.master_row.astype(int).to_numpy()
    ref_ids = (checked("data/reference/cell_ids.txt")).read_text().splitlines()
    g.need([ref_ids[i] for i in prow] == p.cell_id.tolist(), "Panel rows")
    source, extra_arrays = {}, {}
    if arm in g.EXPRESSION_ARMS:
        import anndata as ad
        universe = pd.read_csv(checked("data/expression/expression_gene_universe.csv"))
        cols = universe.d_axis_column.to_numpy()
        r = ad.read_h5ad(checked("data/reference/reference_counts.h5ad"))
        g.need(r.obs_names.tolist() == ref_ids, "Reference order")
        d_receipt = g.read(g.D / "data/lung/lung_receipt.json")
        g.need(g.sha(d_receipt["input_h5ad"]) == d_receipt["input_sha256"], "D query counts changed")
        dq = ad.read_h5ad(d_receipt["input_h5ad"])
        g.need(dq.var_names.tolist() == r.var_names.tolist() and dq.obs_names[qrow].tolist() == query.cell_id.tolist(), "Query rows / gene axis")
        x_panel = r.X.tocsr()[prow][:, cols]
        x_query = dq.X.tocsr()[qrow][:, cols]
        x_query_full = sparse.load_npz(checked("data/query/query_counts_fullobject_daxis.npz")).tocsr()[:, cols]
        g.need(x_panel.dtype == x_query.dtype == x_query_full.dtype == np.float32, "Count dtype")
        tx, (qx, qx_full), params, extra = expression_features(k, arm, x_panel, [x_query, x_query_full])
        params["panel_gene_ids"] = universe.gene_id.to_numpy(dtype=str)[params["panel"]]
        source = dict(kind="raw_counts", reference="data/reference/reference_counts.h5ad (HLCA full object raw/X on the D axis)",
                      query=d_receipt["input_h5ad"] + " (HLCA core raw/X)", gene_universe=int(len(cols)), n_panel=int(len(params["panel"])),
                      panel_sha256=g.array_digest(params["panel"]), **extra)
        queries = [qx, qx_full]
    else:
        model_name = g.ENCODER_ARMS[arm]
        gate = sorted((g.G1 / "results/equivalence_gate").glob("*/GATE.json"))
        g.need(gate and model_name in g.read(gate[-1])["passed_models"], "Encoder did not pass the equivalence gate")
        e_ref, s_ref = embedding_job(g.G1 / "runs" / ("ref_" + model_name), ref_ids, g.DIMS[model_name])
        d_ids = (g.D / "data/lung/cell_ids.txt").read_text().splitlines()
        e_q, s_q = embedding_job(g.D / "runs" / ("lung_" + model_name), d_ids, g.DIMS[model_name])
        g.need([d_ids[i] for i in qrow] == query.cell_id.tolist(), "Query rows")
        g.need(all(s_ref["binding"][key] == s_q["binding"][key] for key in ("model", "assets_digest", "code_digest", "v2_code_digest")),
               "Reference and query embeddings come from different model assets / kernel code / wrapper code")
        same_environment = s_ref["binding"]["environment_digest"] == s_q["binding"]["environment_digest"]    # recorded; functional test = gate A
        e_panel, e_query = np.asarray(e_ref)[prow], np.asarray(e_q)[qrow]
        np.testing.assert_allclose(np.linalg.norm(e_panel, axis=1), 1, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(e_query, axis=1), 1, atol=1e-5, rtol=1e-5)
        tx, (qx,), params, extra = embedding_features(k, e_panel, [e_query])
        source = dict(kind="embedding", model=model_name, reference=s_ref["source"], reference_sha256=s_ref["sha256"], query=s_q["source"], query_sha256=s_q["sha256"],
                      same_environment_digest_as_query_job=same_environment)
        queries = [qx]
    g.need(tx.dtype == np.float64 and np.isfinite(tx).all() and all(np.isfinite(q).all() for q in queries), "Non-finite features")
    feature_seconds = time.monotonic() - tick
    model, preds, info = probe(k, tx, y, queries)
    g.need(list(model.classes_) == LABELS, "Classes")
    arrays = dict(pred=codes(preds[0]), coef=model.coef_, intercept=model.intercept_, classes=model.classes_.astype(str),
                  **{"param_" + name: value for name, value in params.items()})
    if arm in g.EXPRESSION_ARMS:
        arrays["pred_fullobjquery"] = codes(preds[1])
    base.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_name(npz.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, npz)
    counts = pd.Series(y).value_counts()
    g.write_new(marker, dict(binding=dict(arm=arm, composition=comp, reference=ref), label_origin=g.LABEL_ORIGIN[ref], protocol_sha256=protocol,
        train_cells=int(len(y)), train_donors=int(p.donor.nunique()), training_label_counts={l: int(counts[l]) for l in LABELS},
        query_cells=int(len(query)), features=int(tx.shape[1]), source=source,
        training_ids_sha256=g.ordered_digest(p.cell_id), query_ids_sha256=g.ordered_digest(query.cell_id),
        training_features_sha256=g.array_digest(tx), query_features_sha256=g.array_digest(queries[0]),
        coef_sha256=g.array_digest(model.coef_), intercept_sha256=g.array_digest(model.intercept_), pred_sha256=g.array_digest(arrays["pred"]),
        pred_fullobjquery_sha256=g.array_digest(arrays["pred_fullobjquery"]) if "pred_fullobjquery" in arrays else None,
        feature_seconds=feature_seconds, threads=THREADS, cpus=sorted(os.sched_getaffinity(0)),
        threadpools=[dict(api=t.get("user_api"), lib=t.get("internal_api"), threads=t.get("num_threads")) for t in threadpool_info()],
        pid=os.getpid(), started_utc=started, finished_utc=g.now(), versions=versions,
        code_sha256={n: g.sha(g.HERE / n) for n in ("g1_fit.py", "g1_common.py")}, d_probe_kernels_sha256=D_PROBE_KERNELS_SHA,
        npz_sha256=g.sha(npz), **info))
    print(g.now(), "done", arm, comp, ref, "features", tx.shape[1], "iter", info["iterations"], "converged", info["converged"],
          "feature_s", round(feature_seconds, 1), "fit_s", round(info["fit_predict_seconds"], 1), flush=True)


def selftest():
    """Synthetic data only: three classes, Poisson counts and Gaussian embeddings. Checks plumbing, not science."""
    k = kernels()
    k.validate_environment()
    rng = np.random.default_rng(0)
    n_genes, n_train, n_query = 6000, 600, 1500
    profile = rng.gamma(0.3, 1.0, size=(3, n_genes))
    def sample(n):
        yy = rng.integers(0, 3, n)
        return sparse.csr_matrix(rng.poisson(profile[yy] * 2.0).astype(np.float32)), np.array(["a", "b", "c"])[yy]
    xt, yt = sample(n_train)
    xq, yq = sample(n_query)
    out = {}
    for arm in ("expr_P", "expr_S"):
        tx, (qx, qx2), params, extra = expression_features(k, arm, xt, [xq, xq])
        model, preds, info = probe(k, tx, yt, [qx, qx2])
        g.need(np.array_equal(preds[0], preds[1]) and tx.shape[1] == (1000 if arm == "expr_P" else 50) and len(params["panel"]) == N_PANEL[arm], "Self-test shape")
        g.need(np.allclose(tx.mean(0), 0, atol=1e-9) and np.allclose(tx.std(0), 1, atol=1e-9), "Self-test standardization")
        out[arm] = dict(accuracy=float((preds[0] == yq).mean()), features=int(tx.shape[1]), **{a: info[a] for a in ("converged", "iterations")})
        g.need(out[arm]["accuracy"] > 0.9, "Self-test accuracy")
        tx_b, (qx_b,), _, _ = expression_features(k, arm, xt, [xq])
        g.need(tx_b.tobytes() == tx.tobytes() and qx_b.tobytes() == qx.tobytes(), "Features depend on the stacked query matrices")
    centers = rng.normal(size=(3, 64))
    def emb(yy):
        e = centers[np.searchsorted(["a", "b", "c"], yy)] + rng.normal(size=(len(yy), 64))
        return (e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32)
    tx, (qx,), _, _ = embedding_features(k, emb(yt), [emb(yq)])
    model, preds, info = probe(k, tx, yt, [qx])
    out["embedding"] = dict(accuracy=float((preds[0] == yq).mean()), features=int(tx.shape[1]), converged=info["converged"], iterations=info["iterations"])
    print("SELFTEST_OK (synthetic data only; no study data read)", json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        os.sched_setaffinity(0, {int(sys.argv[2])})
        selftest()
    else:
        arm, comp, ref, cpu = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
        os.sched_setaffinity(0, {cpu})
        run_unit(arm, comp, ref, cpu, sys.argv[6] if len(sys.argv) > 6 else "results/fits")

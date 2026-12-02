#!/usr/bin/env python
"""B2 step 4 — reference classifiers (recipe of reference_extension_v1/run_transfer.py, unchanged):
per cell normalize raw counts over the shared axis to 10,000, log1p; each reference panel selects its own 2,000
highest-population-variance genes (gene-ID tie-break), centered unscaled randomized PCA (50 components, seed 42),
unweighted LogisticRegression (lbfgs, C=1, max_iter 2000); query cells are projected without refitting.
One fit at a time, <= 8 threads. Refuses to run unless PROTOCOL.md matches FREEZE.json.
Usage: python -I 04_run_transfer.py run | selftest"""
import os, sys, json, time, platform, warnings
THREADS = 8
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(THREADS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy, sklearn
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from b2_common import *


def normalize(counts):                                   # run_transfer.normalize
    x = sparse.csr_matrix(counts, dtype=np.float64)
    if not np.isfinite(x.data).all() or (x.data < 0).any() or (x.data != np.floor(x.data)).any():
        raise ValueError("Not raw counts")
    total = np.asarray(x.sum(1)).ravel()
    if (total <= 0).any():
        raise ValueError("Zero shared-gene count row: protocol amendment required")
    x = sparse.diags(10000 / total) @ x
    x.data = np.log1p(x.data)
    return x.tocsr()


def fit_reference(x, y, genes):
    mean = np.asarray(x.mean(0)).ravel()
    variance = np.asarray(x.power(2).mean(0)).ravel() - mean ** 2
    chosen = np.lexsort((np.array(genes), -variance))[:2000]
    with threadpool_limits(limits=THREADS), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pca = PCA(n_components=50, svd_solver="randomized", random_state=42)
        z = pca.fit_transform(x[:, chosen].toarray())
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, class_weight=None)
        clf.fit(z, np.asarray(y))
    return chosen, pca, clf


def predict(chosen, pca, clf, x, chunk=20000):
    out = []
    with threadpool_limits(limits=THREADS):
        for a in range(0, x.shape[0], chunk):
            out.append(clf.predict(pca.transform(x[a:a + chunk][:, chosen].toarray())))
    return np.concatenate(out)


def selftest():
    rng = np.random.default_rng(0)
    genes = sorted("ENSG%011d" % i for i in range(3000))
    prof = rng.gamma(0.3, 1.0, size=(3, 3000))
    def sample(n):
        y = rng.integers(0, 3, n); return sparse.csr_matrix(rng.poisson(prof[y] * 2.0)), np.array(["a", "b", "c"])[y]
    xt, yt = sample(600); xq, yq = sample(2500)
    ch, pca, clf = fit_reference(normalize(xt), yt, genes)
    acc = (predict(ch, pca, clf, normalize(xq), chunk=700) == yq).mean()
    assert len(ch) == 2000 and pca.n_components_ == 50 and acc > 0.9, acc
    print("SELFTEST_OK synthetic accuracy %.3f (synthetic Poisson data only; no study data read)" % acc)


def main():
    freeze = json.load(open(B2 / "FREEZE.json"))
    assert freeze["protocol_sha256"] == sha(B2 / "PROTOCOL.md"), "PROTOCOL.md changed after freeze"
    here = os.path.dirname(os.path.abspath(__file__))
    for name, h in freeze["scripts"].items():
        assert sha(os.path.join(here, name)) == h, "script changed after freeze: " + name
    panels_path = B2 / "results/panels/PANELS.json"; inputs_path = B2 / "results/INPUTS.json"
    assert sha(panels_path) == freeze["panels_sha256"] and sha(inputs_path) == freeze["inputs_sha256"]
    panels = json.load(open(panels_path)); inputs = json.load(open(inputs_path))
    out = B2 / "results/predictions"; out.mkdir(exist_ok=False)
    fits = B2 / "results/fits"; fits.mkdir(exist_ok=False)
    write_json(B2 / "results/RUN_STARTED.json", dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), freeze_sha256=sha(B2 / "FREEZE.json"), threads=THREADS,
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)))
    genes = open(B2 / "data/selected/genes.txt").read().split()
    assert rank("ordered-json-ids-v1", json.dumps(genes, separators=(",", ":"))) == inputs["gene_axis"]["gene_ids_sha256"]
    X, where = {}, {}
    for s in STUDIES:
        p = B2 / "data/selected" / (s + ".counts.npz"); assert sha(p) == inputs["studies"][s]["counts_sha256"]
        X[s] = normalize(sparse.load_npz(p))
        cells = pd.read_csv(B2 / "data/selected" / (s + ".cells.tsv.gz"), sep="\t", dtype={"cell_id": str})
        where[s] = pd.Series(np.arange(len(cells)), index=cells.cell_id)
        assert X[s].shape == (len(cells), len(genes))
    index = {(p["label_set"], p["composition"], p["reference"]): p for p in panels["panels"]}
    def manifest(p):
        path = B2 / "results/panels" / p["manifest"]; assert sha(path) == p["sha256"]
        return pd.read_csv(path, dtype={"cell_id": str, "donor": str})
    records = []
    for ls, labels in LABELSETS.items():
        qinfo = panels["composition"][ls]["query"]
        qman = pd.read_csv(B2 / "results/panels" / qinfo["manifest"], dtype={"cell_id": str, "donor": str})
        assert sha(B2 / "results/panels" / qinfo["manifest"]) == qinfo["sha256"] and set(qman.label) == set(labels)
        xq = X[QUERY][where[QUERY].loc[qman.cell_id].to_numpy()]
        for comp in ("native", "matched"):
            for ref in REFERENCES:
                tag = "%s_%s_%s" % (ls, comp, ref)
                p = index.get((ls, comp, ref))
                rec = dict(label_set=ls, composition=comp, reference=ref, status="", label_origin=LABEL_ORIGIN[ref])
                if p is None or not p["all_labels_present"]:
                    rec["status"] = "NOT_ESTIMABLE_PANEL_MISSING_OR_LABEL_ABSENT"; records.append(rec); write_json(fits / (tag + ".json"), rec); continue
                man = manifest(p)
                t0 = time.time()
                try:
                    chosen, pca, clf = fit_reference(X[ref][where[ref].loc[man.cell_id].to_numpy()], man.label.to_numpy(), genes)
                except ConvergenceWarning as w:
                    rec["status"] = "FAILED_CONVERGENCE_WARNING: " + str(w); records.append(rec); write_json(fits / (tag + ".json"), rec); continue
                assert list(clf.classes_) == sorted(labels)
                frame = qman[["cell_id", "donor", "assay"]].copy(); frame["y_true"] = qman.label.to_numpy(); frame["y_pred"] = predict(chosen, pca, clf, xq)
                frame.to_csv(out / (tag + "__query.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
                targets = {}
                if comp == "native":
                    for other in REFERENCES:
                        if other == ref: continue
                        po = index[(ls, "native", other)]; mo = manifest(po)
                        f2 = mo[["cell_id", "donor", "assay"]].copy(); f2["y_true"] = mo.label.to_numpy()
                        f2["y_pred"] = predict(chosen, pca, clf, X[other][where[other].loc[mo.cell_id].to_numpy()])
                        fn = tag + "__target_" + other + ".csv.gz"
                        f2.to_csv(out / fn, index=False, compression={"method": "gzip", "mtime": 0}); targets[other] = sha(out / fn)
                counts = man.label.value_counts()
                rec.update(status="FITTED", training_cells=len(man), training_donors=int(man.donor.nunique()), training_label_counts={k: int(counts.get(k, 0)) for k in labels},
                    training_majority_label=sorted(counts.index, key=lambda l: (-counts[l], l))[0], lbfgs_iterations=int(np.max(clf.n_iter_)),
                    pca_explained_variance_ratio_sum=float(pca.explained_variance_ratio_.sum()), selected_genes_sha256=rank("ordered-json-ids-v1", json.dumps([genes[i] for i in chosen], separators=(",", ":"))),
                    query_predictions=tag + "__query.csv.gz", query_predictions_sha256=sha(out / (tag + "__query.csv.gz")), target_predictions_sha256=targets,
                    panel_manifest_sha256=p["sha256"], seconds=round(time.time() - t0, 1))
                records.append(rec); write_json(fits / (tag + ".json"), rec)
                print("FITTED", tag, "iter", rec["lbfgs_iterations"], "sec", rec["seconds"], flush=True)
    write_json(B2 / "results/RUN_COMPLETE.json", dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), freeze_sha256=sha(B2 / "FREEZE.json"), script_sha256=sha(os.path.abspath(__file__)),
        n_fitted=sum(r["status"] == "FITTED" for r in records), n_not_fitted=sum(r["status"] != "FITTED" for r in records), records=records))


if __name__ == "__main__":
    {"run": main, "selftest": selftest}[sys.argv[1]]()

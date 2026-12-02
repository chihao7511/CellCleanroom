"""Synthetic end-to-end self-test of the E2 code (NO study data). Usage: selftest_make.py <new root under cache/>

Builds a small synthetic cohort (8 donors x 150 cells, 5,200 genes, 8 fine / 3 coarse labels), an independent
'stored' expression baseline (written here with plain scikit-learn calls in the production order of operations,
2 threads), a stored summary in the format of the lung/skin summaries, noisy 'encoder' predictions and random
vocabulary masks. The driver is then run on it with E2_SELFTEST_ROOT set: anchors -> gate -> grid -> restriction
-> analysis. The self-test proves that the code path runs and that the gate logic can pass; it proves nothing
about study data.
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
sys.dont_write_bytecode = True
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c

root = c.owned(Path(sys.argv[1]).resolve())
root.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(7)
D, PER, G, KF = 8, 150, 5200, 8
n = D * PER
donor = np.repeat([f"D{i:02d}" for i in range(D)], PER)
fine = rng.integers(0, KF, size=n)
coarse = fine // 3
prof = rng.gamma(0.3, 1.0, size=(KF, G)) * (rng.random((KF, G)) < 0.25)
base = rng.gamma(0.3, 0.6, size=G)
depth = rng.lognormal(0, 0.5, size=n)[:, None]
donor_shift = rng.lognormal(0, 0.15, size=(D, G))[np.repeat(np.arange(D), PER)]
x = sp.csr_matrix(rng.poisson((base + prof[fine]) * depth * donor_shift * 0.4).astype(np.float32))
x = x[:, np.arange(G)]
keep = np.asarray(x.sum(1)).ravel() > 0
assert keep.all()
ids = [f"cell{i:05d}" for i in range(n)]
a = pd.DataFrame(dict(cell_id=ids, donor_id=donor, fine_label=[f"F{v}" for v in fine], coarse_label=[f"C{v}" for v in coarse],
                      donor_fold=np.repeat(np.arange(D) % 4, PER)))
a.to_csv(root / "assignments.csv", index=False)
var = pd.DataFrame(dict(gene_symbols=[f"SYM{i}" for i in range(G)]), index=[f"ENSG{i:011d}" for i in range(G)])
data = ad.AnnData(X=x, obs=pd.DataFrame(index=ids), var=var)
data.write_h5ad(root / "counts.h5ad")
levels = ["fine_label", "coarse_label"]
xr = ad.read_h5ad(root / "counts.h5ad").X.tocsr()
recipe = c.environment()
donors = sorted(a.donor_id.unique())
W = np.random.default_rng(123).multinomial(D, np.full(D, 1 / D), size=5000).astype(np.int16)
frames = {}
for fold in range(4):
    query = a.donor_fold.to_numpy() == fold
    train = ~query
    panel = c.core().select_panel(xr, train, 1000)
    feats = c.core().count_features(xr, panel)
    scaler = StandardScaler(**recipe["scaler_parameters"]).fit(feats[train])
    tx, qx = scaler.transform(feats[train]), scaler.transform(feats[query])
    for level in levels:
        y = a[level].to_numpy(dtype=str)
        model = LogisticRegression(**recipe["classifier_parameters"])
        with threadpool_limits(limits=2):
            model.fit(tx, y[train])
            pred = model.predict(qx)
        folder = root / "stored/expression" / f"donor{fold}" / level
        folder.mkdir(parents=True)
        rows = a.loc[query, ["cell_id", "donor_id"]].copy()
        rows["batch_id"] = rows.donor_id
        rows["true_label"], rows["prediction"] = y[query], pred
        rows["eligible"] = np.isin(y[query], model.classes_).astype(int)
        rows.to_csv(folder / "predictions.csv", index=False)
        np.savez_compressed(folder / "parameters.npz", panel=panel, mean=scaler.mean_, scale=scaler.scale_, coef=model.coef_,
                            intercept=model.intercept_, classes=model.classes_.astype(str))
        frames.setdefault(("expression", level), []).append(rows)
        for e in c.ENCODERS:
            noisy = rows.copy()
            flip = rng.random(len(noisy)) < {"geneformer": 0.4, "scgpt": 0.3, "uce4": 0.1, "uce33": 0.05}[e]
            noisy.loc[flip, "prediction"] = rng.choice(model.classes_, size=int(flip.sum()))
            folder = root / "stored" / e / f"donor{fold}" / level
            folder.mkdir(parents=True)
            noisy.to_csv(folder / "predictions.csv", index=False)
            frames.setdefault((e, level), []).append(noisy)
records = []
endpoint = c.skin_statistics().endpoint
for (method, level), parts in frames.items():
    f = pd.concat(parts).set_index("cell_id").loc[a.cell_id].reset_index()
    frames[method, level] = f
for (method, level), f in frames.items():
    records.append(dict(kind="endpoint", method=method, level=level, split="donor", stratum="all", values=endpoint(f, None, W, donors)))
    if method != "expression":
        records.append(dict(kind="method_minus_expression", method=method, level=level, split="donor", stratum="all",
                            values=endpoint(f, frames["expression", level], W, donors)))
(root / "stored/summary.json").write_text(json.dumps(records, indent=1))
np.savez(root / "weights.npz", donors=np.array(donors), donor_weights=W)
(root / "results/coverage").mkdir(parents=True)
m = {v: rng.random(G) < 0.8 for v in ("geneformer_v1", "scgpt_cp", "uce")}
m["all_four"] = m["geneformer_v1"] & m["scgpt_cp"] & m["uce"]
np.savez_compressed(root / "results/coverage/masks_synth.npz", **m)
(root / "results/coverage/MASKS_COMPLETE.json").write_text("{}\n")
cohorts = {"synth": dict(title="synthetic self-test", counts=str(root / "counts.h5ad"), counts_sha256=c.sha(root / "counts.h5ad"),
    assignments=str(root / "assignments.csv"), assignments_sha256=c.sha(root / "assignments.csv"), levels=levels, fine="fine_label",
    coarse="coarse_label", lineage="coarse_label", cast_float64_at_load=False, stored_threads=2,
    stored_expression=str(root / "stored/expression/donor{fold}/{level}"), stored_predictions="predictions.csv",
    stored_encoder=str(root / "stored/{method}/donor{fold}/{level}/predictions.csv"),
    bootstrap=dict(kind="file", path=str(root / "weights.npz"), sha256=c.sha(root / "weights.npz")),
    stored_summary=str(root / "stored/summary.json"), stored_summary_sha256=c.sha(root / "stored/summary.json"),
    donors=D, cells=n, genes=G)}
(root / "COHORTS.json").write_text(json.dumps(cohorts, indent=1))
(root / "PROTOCOL.md").write_text("synthetic self-test placeholder\n")
(root / "PROTOCOL.sha256.json").write_text(json.dumps(dict(sha256=c.sha(root / "PROTOCOL.md"))))
print("self-test root ready:", root)

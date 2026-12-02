#!/usr/bin/env python
"""C2 step 09 - independent re-computation of one stored fold (K562, random split, repeat 1, fold 0, intersection_all, readout pca10)
for mean_baseline, no_change and scgpt_cp, using sklearn Ridge / sklearn PCA instead of c2lib. Verification only."""
import numpy as np, pandas as pd, json
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
C = "/path/to/cellcleanroom_work/work/revision/C2_perturbation"
z = np.load(f"{C}/data/pseudobulk/replogle_k562_essential.npz")
conds = z["conditions"].tolist(); pb = z["pseudobulk"]; ctrl = pb[0]; X = pb[1:]; conds = conds[1:]
d = pd.read_csv(f"{C}/results/per_perturbation/replogle_k562_essential.tsv.gz", sep="\t")
d = d[(d.split == "random") & (d.coverage == "intersection_all") & (d.readout == "pca10") & (d.repeat == 1)]
folds = pd.read_csv(f"{C}/results/per_perturbation/replogle_k562_essential.folds.tsv.gz", sep="\t").set_index("condition")["random|rep1"]
cov = sorted(d.condition.unique())
tr = [c for c in cov if folds[c] != 0]; te = [c for c in cov if folds[c] == 0]
ix = {c: i for i, c in enumerate(conds)}
Xtr = X[[ix[c] for c in tr]]; Ytr = Xtr - ctrl; Yte = X[[ix[c] for c in te]] - ctrl
top = np.argsort(-ctrl, kind="stable")[:1000]
b = Ytr.mean(0)
l2 = lambda P: np.sqrt(((P - Yte)[:, top] ** 2).sum(1))
stored = d[d.fold == 0].set_index(["arm", "condition"])
res = {}
res["mean_baseline_maxabsdiff_l2"] = float(np.abs(l2(np.tile(b, (len(te), 1))) - stored.loc["mean_baseline"].loc[te, "l2_top1000"].values).max())
res["no_change_maxabsdiff_l2"] = float(np.abs(l2(np.zeros_like(Yte)) - stored.loc["no_change"].loc[te, "l2_top1000"].values).max())
e = np.load(f"{C}/data/embeddings/scgpt_cp.npz"); gi = {g: i for i, g in enumerate(e["genes"].tolist())}
Ptr = e["emb"][[gi[c] for c in tr]].astype(float); Pte = e["emb"][[gi[c] for c in te]].astype(float)
mu = Ptr.mean(0); s = np.sqrt(((Ptr - mu) ** 2).sum(1).mean()); A = (Ptr - mu) / s; B = (Pte - mu) / s
lam = float(stored.loc["scgpt_cp"].lam.iloc[0])
pc = Ridge(alpha=lam, fit_intercept=False, solver="svd").fit(A, Ytr - b).predict(B)
M = np.vstack([Xtr, ctrl]).T                          # genes x (train conditions + ctrl)
G = PCA(n_components=10, svd_solver="full").fit_transform(M)   # sklearn centres columns = prcomp
pred = pc @ G @ np.linalg.inv(G.T @ G + 0.1 * np.eye(10)) @ G.T + b
res["scgpt_cp_lambda_stored"] = lam
res["scgpt_cp_maxabsdiff_l2"] = float(np.abs(l2(pred) - stored.loc["scgpt_cp"].loc[te, "l2_top1000"].values).max())
pr = np.array([np.corrcoef(pred[i, top], Yte[i, top])[0, 1] for i in range(len(te))])
res["scgpt_cp_maxabsdiff_pearson_top1000"] = float(np.abs(pr - stored.loc["scgpt_cp"].loc[te, "pearson_top1000"].values).max())
res["n_train"], res["n_test"] = len(tr), len(te)
res["pass"] = bool(max(v for k, v in res.items() if "maxabsdiff" in k) < 1e-5)
json.dump(res, open(f"{C}/logs/09_independent_check.json", "w"), indent=1); print(json.dumps(res, indent=1))

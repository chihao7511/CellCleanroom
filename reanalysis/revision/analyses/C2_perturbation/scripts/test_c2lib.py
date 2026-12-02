"""Synthetic-data unit tests for c2lib (no real perturbation data touched)."""
import numpy as np, sys
sys.path.insert(0, sys.argv[1])
import c2lib as L
rng = np.random.default_rng(0)
n, g, d = 120, 300, 8
Ptrue = rng.standard_normal((n, d))
W = rng.standard_normal((d, g))
ctrl = rng.gamma(2., 1., g)
Y = Ptrue @ W * 0.3 + 0.5 * rng.standard_normal(g) + 0.05 * rng.standard_normal((n, g))
X = Y + ctrl
genes = [(f"G{i}",) for i in range(n)]
sym2row = {f"G{i}": i for i in range(n)}        # perturbed genes are read-out rows 0..n-1
tr, te = np.arange(90), np.arange(90, n)
# 1. dual ridge == primal ridge
core = L.RidgeCore(Ptrue[tr], Ptrue[te], Y[tr])
lam = 0.37
mu = Ptrue[tr].mean(0); A = Ptrue[tr] - mu; s = np.sqrt((A**2).sum(1).mean()); A /= s; B = (Ptrue[te] - mu) / s
b = Y[tr].mean(0)
primal = B @ np.linalg.solve(A.T @ A + lam * np.eye(d), A.T @ (Y[tr] - b))
assert np.allclose(core.pred_centered(lam), primal, atol=1e-8), "dual != primal"
# 2. projection factor == explicit hat matrix; reference formula W = (G'G+l)^-1 G' Yc' P (P'P+l)^-1
S = L.pca_gene_scores(X[tr], ctrl); G = S[:, :10]
H = G @ np.linalg.inv(G.T @ G + 0.1 * np.eye(10)) @ G.T
PA, PB = L.proj_factor(G)
assert np.allclose((primal @ PA) @ PB, primal @ H)
Wref = np.linalg.solve(G.T @ G + 0.1 * np.eye(10), G.T @ (Y[tr] - b).T @ A) @ np.linalg.inv(A.T @ A + lam * np.eye(d))
assert np.allclose((G @ Wref @ B.T).T, primal @ H, atol=1e-8), "reference bilinear form mismatch"
# 3. PCA scores == SVD-based prcomp
M = np.vstack([X[tr], ctrl]).T; M = M - M.mean(0)
U, sv, Vt = np.linalg.svd(M, full_matrices=False)
assert np.allclose(np.abs(S[:, :5]), np.abs(U[:, :5] * sv[:5]), atol=1e-6)
# 4. end-to-end: informative embedding beats mean, random does not; lambda->inf equals mean baseline
arms = [L.StaticEmb("true", {f"G{i}": Ptrue[i] for i in range(n)}),
        L.StaticEmb("rand", {f"G{i}": v for i, v in enumerate(rng.standard_normal((n, 64)))}),
        L.ExprEmb("expr_trainPCA10", 10)]
inner = [(np.flatnonzero(L.random_folds(90, 5) != k), np.flatnonzero(L.random_folds(90, 5) == k)) for k in range(5)]
rows = L.fit_eval(X[tr], ctrl, [genes[i] for i in tr], [genes[i] for i in te], Y[te], sym2row, arms, inner, np.arange(100), want_ref=True)
res = {(r["arm"], r["readout"]): (r["l2_top1000"].mean(), r["pearson_all"][0], r["lam"]) for r in rows}
for k_, v in res.items(): print(k_, v)
assert res[("true", "identity")][0] < 0.5 * res[("mean_baseline", "identity")][0]
assert res[("rand", "identity")][0] > 0.9 * res[("mean_baseline", "identity")][0]
assert np.isnan(res[("no_change", "pca10")][1])
core = L.RidgeCore(Ptrue[tr], Ptrue[te], Y[tr]); assert np.abs(core.pred_centered(1e12)).max() < 1e-6
# 5. folds
f = L.grouped_folds(["a"] * 50 + [f"s{i}" for i in range(70)], 1)
assert len(set(f[:50])) == 1 and sorted(np.bincount(f).tolist()) == [17, 17, 18, 18, 50], np.bincount(f)
f = L.random_folds(103, 3); assert sorted(np.bincount(f).tolist()) == [20, 20, 21, 21, 21]
print("ALL TESTS PASSED")

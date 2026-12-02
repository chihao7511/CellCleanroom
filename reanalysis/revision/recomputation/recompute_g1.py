"""Independent recheck of G1: recompute endpoints and intervals from stored predictions and query labels only."""
import numpy as np, pandas as pd, sys
R = sys.argv[1]
q = pd.read_csv(f"{R}/data/query/query_cells.csv")
print(q.columns.tolist()[:10], len(q))
lab_col = [c for c in q.columns if 'label' in c.lower()][0]
don_col = [c for c in q.columns if 'donor' in c.lower()][0]
y = q[lab_col].astype(str).to_numpy(); d = q[don_col].astype(str).to_numpy()
labels = sorted(set(y)); donors = sorted(set(d))
draws = np.random.default_rng(20261129).integers(0, 27, size=(5000, 27))
di = np.array([donors.index(x) for x in d]); li = np.array([labels.index(x) for x in y])
def counts(pred):
    ok = (pred.astype(str) == y)
    sup = np.zeros((27, 8)); cor = np.zeros((27, 8))
    np.add.at(sup, (di, li), 1); np.add.at(cor, (di, li), ok)
    return sup, cor
def mr(sup, cor, idx):
    s = sup[idx].sum(0); c = cor[idx].sum(0); m = s > 0
    return (c[m] / s[m]).mean()
def dea(sup, cor, idx):
    return (cor.sum(1) / sup.sum(1))[idx].mean()
arm = {"geneformer": "geneformer", "scgpt": "scgpt", "uce33": "uce33", "expr_P": "expr_P"}
tab = pd.read_csv(f"{R}/results/tables/contrasts_long.tsv", sep="\t")
for enc, ref in [("geneformer", "Misharin_Budinger_2018"), ("geneformer", "Schiller_2021"), ("uce33", "Teichmann_Meyer_2019"), ("scgpt", "Lafyatis_Rojas_2019")]:
    for comp in ["native"]:
        def P(arm):
            z = np.load(f"{R}/results/fits/{arm}/{comp}__{ref}.npz", allow_pickle=True)
            p = z["pred"]
            return z["classes"][p] if np.issubdtype(p.dtype, np.integer) else p
        a = P(enc); b = P("expr_P")
        if enc == "geneformer" and ref.startswith("Mish"): print("pred dtype example", a[:3], y[:3])
        sa, ca = counts(a); sb, cb = counts(b)
        full = np.arange(27)
        for ep, f in [("macro_recall", mr), ("donor_equal_accuracy", dea)]:
            diff = f(sa, ca, full) - f(sb, cb, full)
            boot = np.array([f(sa, ca, i) - f(sb, cb, i) for i in draws])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            t = tab[(tab.arm_a == enc) & (tab.arm_b == "expr_P") & (tab.composition == comp) & (tab.reference == ref) & (tab.endpoint == ep)].iloc[0]
            print(f"{enc:10s} {ref:24s} {ep:22s} mine {diff:+.4f} ({lo:+.4f},{hi:+.4f}) | table {t.difference:+.4f} ({t.ci95_low:+.4f},{t.ci95_high:+.4f})")

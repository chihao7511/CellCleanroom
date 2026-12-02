"""C2 perturbation-prediction library (see PROTOCOL.md v1.0). numpy only."""
import os, json, csv, collections, hashlib
import numpy as np

P_ROOT = "/path/to/cellcleanroom_work"
C = P_ROOT + "/work/revision/C2_perturbation"
LAMBDAS = 10.0 ** np.arange(-4, 5)          # protocol section 5
K_G, RIDGE_G, K_MAX = 10, 0.1, 50
RANDOM_DIMS, RANDOM_SEEDS = (10, 256, 512, 1280, 5120), (1, 2, 3)
FM_ARMS = ["scgpt_cp", "geneformer_v1_10m", "uce_esm2_input", "uce4l_token_encoder", "uce33l_token_encoder"]
EXPR_ARMS = ["expr_trainPCA10", "expr_trainPCA50"]
RANDOM_ARMS = [f"random_d{d}_s{s}" for d in RANDOM_DIMS for s in RANDOM_SEEDS]
READOUTS = ("pca10", "identity")
DATASETS = ["replogle_k562_essential", "replogle_rpe1_essential", "norman"]


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- data
class Dataset:
    def __init__(self, name, readout_ids=None):
        z = np.load(f"{C}/data/pseudobulk/{name}.npz")
        conds = z["conditions"].tolist()
        assert conds[0] == "ctrl"
        pb = z["pseudobulk"]
        gid, sym = z["gene_id"].tolist(), z["gene_symbol"].tolist()
        if readout_ids is not None:               # restrict / reorder read-out genes (cross-line)
            pos = {g: i for i, g in enumerate(gid)}
            cols = [pos[g] for g in readout_ids]
            pb, gid, sym = pb[:, cols], [gid[i] for i in cols], [sym[i] for i in cols]
        self.name = name
        self.conds = conds[1:]
        self.cond_genes = [tuple(c.split("+")) for c in self.conds]
        self.ctrl = pb[0].copy()
        self.X = pb[1:].copy()
        self.Y = self.X - self.ctrl
        self.gene_id, self.gene_symbol = gid, sym
        self.sym2row = {}
        for i, s in enumerate(sym):
            self.sym2row.setdefault(s, i)          # first occurrence for duplicated symbols
        self.sym2id = {s: gid[i] for s, i in self.sym2row.items()}
        self.top1000 = np.argsort(-self.ctrl, kind="stable")[:1000]
        self.pert_genes = sorted({g for t in self.cond_genes for g in t})
        self.cond_index = {c: i for i, c in enumerate(self.conds)}


def all_perturbed_genes():
    s = set()
    for n in DATASETS:
        z = np.load(f"{C}/data/pseudobulk/{n}.npz")
        for c in z["conditions"].tolist():
            if c != "ctrl":
                s.update(c.split("+"))
    return sorted(s)


# ----------------------------------------------------------------------------- embeddings
class StaticEmb:
    """gene -> vector lookup restricted to the perturbed genes (keeps memory small)."""
    def __init__(self, name, table):
        self.name, self.table, self.kind = name, table, "static"
        self.dim = len(next(iter(table.values()))) if table else 0

    def covers(self, gene):
        return gene in self.table

    def embed(self, cond_genes, scores=None, sym2row=None):
        return np.stack([np.sum([self.table[g] for g in t], axis=0) for t in cond_genes]).astype(np.float64)


class ExprEmb:
    """Reference 'training_data' perturbation embedding: PCA gene-score row of the perturbed gene."""
    def __init__(self, name, k):
        self.name, self.k, self.kind, self.dim = name, k, "expr", k

    def embed(self, cond_genes, scores, sym2row):
        S = scores[:, :self.k]
        return np.stack([np.sum([S[sym2row[g]] for g in t], axis=0) for t in cond_genes])


def load_static_embeddings(datasets):
    """returns {dataset_name: {arm: StaticEmb}} for FM and random arms."""
    genes_all = all_perturbed_genes()
    raw = {}
    for a in ["scgpt_cp", "uce_esm2_input", "uce4l_token_encoder", "uce33l_token_encoder", "geneformer_v1_10m"]:
        z = np.load(f"{C}/data/embeddings/{a}.npz")
        raw[a] = ({g: i for i, g in enumerate(z["genes"].tolist())}, z["emb"])
    gf_name2id = json.load(open(f"{C}/data/embeddings/geneformer_gc30M_symbol_to_ensembl.json"))
    rnd = {}
    for d in RANDOM_DIMS:
        for s in RANDOM_SEEDS:
            E = np.random.default_rng(7000000 + 10 * d + s).standard_normal((len(genes_all), d))
            rnd[f"random_d{d}_s{s}"] = {g: E[i] for i, g in enumerate(genes_all)}
    out = {}
    for ds in datasets:
        arms = {}
        for a in ["scgpt_cp", "uce_esm2_input", "uce4l_token_encoder", "uce33l_token_encoder"]:
            idx, E = raw[a]
            arms[a] = StaticEmb(a, {g: E[idx[g]].astype(np.float64) for g in ds.pert_genes if g in idx})
        idx, E = raw["geneformer_v1_10m"]
        tab = {}
        for g in ds.pert_genes:
            e = ds.sym2id.get(g)
            if e is None or e not in idx:
                e = gf_name2id.get(g)
            if e is not None and e in idx:
                tab[g] = E[idx[e]].astype(np.float64)
        arms["geneformer_v1_10m"] = StaticEmb("geneformer_v1_10m", tab)
        for a, t in rnd.items():
            arms[a] = StaticEmb(a, {g: t[g] for g in ds.pert_genes})
        out[ds.name] = arms
    return out


# ----------------------------------------------------------------------------- CORUM groups
def load_corum():
    comp = []
    for r in csv.DictReader(open(f"{C}/data/groups/corum_humanComplexes.txt", encoding="utf-8"), delimiter="\t"):
        g = {x.strip() for x in r["subunits_gene_name"].split(";") if x.strip() and x.strip() != "None"}
        comp.append((int(r["complex_id"]), r["complex_name"], g))
    return comp


def groups_strict(genes, corum):
    genes = sorted(genes); gs = set(genes)
    parent = {g: g for g in genes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for cid, _, mem in corum:
        m = sorted(mem & gs)
        for x in m[1:]:
            ra, rb = find(m[0]), find(x)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {g: "S:" + find(g) for g in genes}


def groups_primary(genes, corum):
    gs = set(genes); best = {}
    for cid, cname, mem in corum:
        m = mem & gs
        if len(m) < 2:
            continue
        for g in m:
            cur = best.get(g)
            if cur is None or (len(m), -cid) > (cur[0], -cur[1]):
                best[g] = (len(m), cid)
    return {g: (f"P:{best[g][1]}" if g in best else f"P:single:{g}") for g in sorted(genes)}


# ----------------------------------------------------------------------------- folds
def random_folds(n, seed, k=5):
    perm = np.random.default_rng(seed).permutation(n)
    f = np.empty(n, dtype=int)
    f[perm] = np.arange(n) % k
    return f


def grouped_folds(group_labels, seed, k=5):
    """shuffle groups, stable-sort by size (desc), assign greedily to the currently smallest fold."""
    labels = list(group_labels)
    cnt = collections.Counter(labels)
    groups = sorted(cnt)
    rng = np.random.default_rng(seed)
    groups = [groups[i] for i in rng.permutation(len(groups))]
    groups.sort(key=lambda g: -cnt[g])            # python sort is stable
    size = np.zeros(k, dtype=int); assign = {}
    for g in groups:
        j = int(np.argmin(size))
        assign[g] = j; size[j] += cnt[g]
    return np.array([assign[l] for l in labels], dtype=int)


# ----------------------------------------------------------------------------- linear algebra
def pca_gene_scores(Xtr, ctrl, k=K_MAX):
    """Reference: prcomp(genes x [training conditions + ctrl]), columns centred, no scaling; returns gene scores (g x k)."""
    M = np.vstack([Xtr, ctrl[None, :]]).T          # g x m
    M = M - M.mean(0, keepdims=True)
    w, V = np.linalg.eigh(M.T @ M)
    k = min(k, M.shape[1] - 1)
    return M @ V[:, np.argsort(-w)[:k]]


def proj_factor(G):
    """returns (A, B) with projection Z -> (Z @ A) @ B  ==  Z G (G'G + ridge I)^-1 G'."""
    return G @ np.linalg.inv(G.T @ G + RIDGE_G * np.eye(G.shape[1])), G.T


class RidgeCore:
    """Dual ridge of centred change on a standardised embedding (protocol section 5, steps 1-3)."""
    def __init__(self, Ptr, Pte, Ytr):
        mu = Ptr.mean(0)
        A = Ptr - mu
        s = np.sqrt((A ** 2).sum(1).mean())
        s = s if s > 0 else 1.0
        A = A / s; B = (Pte - mu) / s
        w, U = np.linalg.eigh(A @ A.T)
        self.w = np.clip(w, 0, None)
        self.b = Ytr.mean(0)
        self.UtY = U.T @ (Ytr - self.b)             # n x g
        self.QU = (B @ A.T) @ U                     # n_te x n

    def pred_centered(self, lam):
        return (self.QU / (self.w + lam)) @ self.UtY


def rowcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (a * b).sum(1) / den
    r[den < 1e-12] = np.nan
    return r


def metrics(pred, obs, top):
    d = pred - obs
    return {"l2_top1000": np.sqrt((d[:, top] ** 2).sum(1)), "pearson_top1000": rowcorr(pred[:, top], obs[:, top]),
            "pearson_all": rowcorr(pred, obs), "mse_all": (d ** 2).mean(1)}


def ref_lpm_fixed(Xtr, ctrl, genes_tr, genes_te, sym2row, S, ridge=0.1, k=K_G):
    """Literal lpm_selftrained of the reference: G = P = training PCA, ridge on both sides, ctrl = zero-embedding column."""
    G = S[:, :k]
    emb = lambda cg: np.stack([np.sum([G[sym2row[g]] for g in t], axis=0) for t in cg])
    Bt = np.vstack([emb(genes_tr), np.zeros((1, G.shape[1]))])           # (n+1) x k
    Y = np.vstack([Xtr - ctrl, np.zeros((1, Xtr.shape[1]))])             # (n+1) x g
    center = Y.mean(0)
    Yc = Y - center
    I = np.eye(G.shape[1])
    Khat = np.linalg.solve(G.T @ G + ridge * I, G.T @ Yc.T @ Bt) @ np.linalg.inv(Bt.T @ Bt + ridge * I)
    return (G @ Khat @ emb(genes_te).T).T + center


def fit_eval(Xtr, ctrl, genes_tr, genes_te, Yte, sym2row, arms, inner_folds, top, want_ref=False, extra_preds=None):
    """One outer fold. Returns rows: list of dict(arm, readout, lam, metrics arrays over test conditions).

    Xtr: n_tr x g pseudobulk expression of training conditions (training cell line), ctrl: its control mean.
    Yte: n_te x g observed change (evaluation cell line). inner_folds: list of (train_idx, test_idx) into the training set.
    extra_preds: {name: n_te x g predicted change} for comparators computed by the caller (additive, copy_same_gene).
    """
    Ytr = Xtr - ctrl
    b = Ytr.mean(0)
    rows = []
    def add(arm, readout, lam, pred):
        m = metrics(pred, Yte, top)
        rows.append({"arm": arm, "readout": readout, "lam": lam, **m})
    for ro in READOUTS:
        add("mean_baseline", ro, np.nan, np.tile(b, (len(genes_te), 1)))
        add("no_change", ro, np.nan, np.zeros_like(Yte))
        for nm, pr in (extra_preds or {}).items():
            add(nm, ro, np.nan, pr)
    if not arms and not want_ref:
        return rows
    need_expr = want_ref or any(a.kind == "expr" for a in arms)
    S = pca_gene_scores(Xtr, ctrl)
    PA, PB = proj_factor(S[:, :K_G])
    if want_ref:
        add("ref_lpm_fixed", "pca10", 0.1, ref_lpm_fixed(Xtr, ctrl, genes_tr, genes_te, sym2row, S))
    inner = []
    for itr, ite in inner_folds:
        Sin = pca_gene_scores(Xtr[itr], ctrl)
        a_, b_ = proj_factor(Sin[:, :K_G])
        inner.append((itr, ite, Sin, a_, b_))
    for arm in arms:
        sse = np.zeros((2, len(LAMBDAS))); nobs = 0
        for itr, ite, Sin, a_, b_ in inner:
            gtr = [genes_tr[i] for i in itr]; gte = [genes_tr[i] for i in ite]
            core = RidgeCore(arm.embed(gtr, Sin, sym2row), arm.embed(gte, Sin, sym2row), Ytr[itr])
            resid0 = Ytr[ite] - core.b
            nobs += resid0.size
            for j, lam in enumerate(LAMBDAS):
                pc = core.pred_centered(lam)
                sse[1, j] += ((pc - resid0) ** 2).sum()
                sse[0, j] += (((pc @ a_) @ b_ - resid0) ** 2).sum()
        core = RidgeCore(arm.embed(genes_tr, S, sym2row), arm.embed(genes_te, S, sym2row), Ytr)
        for r, ro in enumerate(READOUTS):
            mse = sse[r] / max(nobs, 1)
            j = int(np.flatnonzero(mse <= mse.min() * (1 + 1e-12)).max())      # ties -> larger lambda
            pc = core.pred_centered(LAMBDAS[j])
            if ro == "pca10":
                pc = (pc @ PA) @ PB
            add(arm.name, ro, LAMBDAS[j], pc + core.b)
            rows[-1]["inner_mse"] = mse
    return rows

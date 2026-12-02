#!/usr/bin/env python
"""B2 amendment A1 — POST HOC robustness analysis (added after the primary results were seen; cannot change them).
A1a repeated cell draws, A1b donor redraws, A1c larger native budget. Rules: PROTOCOL_AMENDMENTS.md.
The panel functions allocate / bounded_transport / relaxed_transport / round_robin are copied verbatim from the frozen
02_select_panels.py (that script executes on import and cannot be imported); the classifier functions are imported from
the frozen 04_run_transfer.py. Usage: python -I 09_robustness_A1.py check | run"""
import os, sys, json, time, warnings, itertools, importlib.util
THREADS = 8
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(THREADS)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import milp, Bounds, LinearConstraint
from b2_common import *
spec = importlib.util.spec_from_file_location("run_transfer", os.path.join(HERE, "04_run_transfer.py")); RT = importlib.util.module_from_spec(spec); spec.loader.exec_module(RT)

LS, LABELS = "L8", L8
N_CELL_DRAWS, N_DONOR_DRAWS, CAP_PER_DONOR = 20, 10, 2000
DONOR_REDRAW_STUDIES = ["Misharin_Budinger_2018", "Meyer_2021", "Schiller_2021"]
OUT = B2 / "results/robustness_A1"


def allocate(probabilities, total):
    raw = np.asarray(probabilities) * total
    result = np.floor(raw).astype(int)
    for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - result[i]), i))[:total - result.sum()]:
        result[i] += 1
    return result


def bounded_transport(capacity, row_sums, target):
    nd, nl = capacity.shape
    matrix = sparse.vstack([sparse.kron(sparse.eye(nd), np.ones((1, nl))), sparse.kron(np.ones((1, nd)), sparse.eye(nl))], format="csc")
    rhs = np.r_[np.asarray(row_sums), target]
    cost = np.array([int(rank("quota-v1", i)[:8], 16) % 1000000 for i in range(nd * nl)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        fit = milp(cost, integrality=np.ones(nd * nl), bounds=Bounds(0, capacity.ravel()), constraints=LinearConstraint(matrix, rhs, rhs),
                   options={"time_limit": 60, "mip_rel_gap": 0.0})
    if not fit.success:
        raise ValueError("NOT_ESTIMABLE exact transport: " + str(fit.message))
    q = np.rint(fit.x).astype(int).reshape(nd, nl)
    if (not np.allclose(fit.x, q.ravel(), atol=1e-6, rtol=0) or (q < 0).any() or (q > capacity).any()
            or not np.array_equal(q.sum(1), np.asarray(row_sums)) or not np.array_equal(q.sum(0), target)):
        raise ValueError("Invalid integer quotas")
    return q


def relaxed_transport(capacity, row_sums, target):
    nd, nl = capacity.shape
    nx = nd * nl
    rows = sparse.hstack([sparse.kron(sparse.eye(nd), np.ones((1, nl))), -sparse.eye(nd), sparse.eye(nd)])
    cols = sparse.hstack([sparse.kron(np.ones((1, nd)), sparse.eye(nl)), sparse.csr_matrix((nl, 2 * nd))])
    A = sparse.vstack([rows, cols], format="csc"); rhs = np.r_[np.asarray(row_sums), target]
    bounds = Bounds(np.zeros(nx + 2 * nd), np.r_[capacity.ravel(), np.full(2 * nd, float(sum(row_sums)))])
    integrality = np.ones(nx + 2 * nd)
    dev = np.r_[np.zeros(nx), np.ones(2 * nd)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        f1 = milp(dev, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, rhs, rhs), options={"time_limit": 60, "mip_rel_gap": 0.0})
        if not f1.success:
            raise ValueError("NOT_ESTIMABLE even with relaxed donor totals: " + str(f1.message))
        d_star = int(round(f1.fun))
        cost = np.r_[np.array([int(rank("quota-v1", i)[:8], 16) % 1000000 for i in range(nx)]), np.zeros(2 * nd)]
        f2 = milp(cost, integrality=integrality, bounds=bounds, constraints=[LinearConstraint(A, rhs, rhs), LinearConstraint(dev.reshape(1, -1), d_star, d_star)],
                  options={"time_limit": 60, "mip_rel_gap": 0.0})
    if not f2.success:
        raise ValueError("NOT_ESTIMABLE relaxed transport stage 2: " + str(f2.message))
    q = np.rint(f2.x[:nx]).astype(int).reshape(nd, nl)
    if (not np.allclose(f2.x[:nx], q.ravel(), atol=1e-6, rtol=0) or (q < 0).any() or (q > capacity).any() or not np.array_equal(q.sum(0), target)
            or int(np.abs(q.sum(1) - np.asarray(row_sums)).sum()) != d_star):
        raise ValueError("Invalid relaxed integer quotas")
    return q, d_star


def round_robin(avail, order, total):
    q = {d: 0 for d in order}
    if sum(avail[d] for d in order) < total:
        raise ValueError("NOT_ESTIMABLE: fewer eligible cells than the common total budget")
    n = 0
    while n < total:
        for d in order:
            if n < total and q[d] < avail[d]:
                q[d] += 1; n += 1
    return q


# ---- metadata ---------------------------------------------------------------------------------------------------------
E = eligible_obs(); SUB = E[E.label.isin(LABELS)]
PANELS = json.load(open(B2 / "results/panels/PANELS.json"))
PRIMARY_DONORS = PANELS["donors"]; TARGET = np.array(PANELS["composition"][LS]["target_label_totals"]); assert PANELS["composition"][LS]["labels"] == LABELS
PINFO = {(p["label_set"], p["composition"], p["reference"]): p for p in PANELS["panels"]}


def select_donors(study, donor_tag):
    """donor_tag None = primary selection; otherwise the A1b redraw salt suffix."""
    if donor_tag is None: return list(PRIMARY_DONORS[study])
    counts = SUB[SUB.study == study].groupby("donor").size()
    salt = DONOR_SALT + ":" + study + ":" + donor_tag
    cand = [d for d in counts.index if counts[d] >= MIN_DONOR_CELLS_FOR_RANKING]
    chosen = sorted(cand, key=lambda d: (rank(salt, d), d))[:DONORS_PER_REFERENCE]
    assert len(chosen) == DONORS_PER_REFERENCE
    return chosen


def build_panel(study, comp, donors, cell_tag):
    """cell_tag None = primary cell salt; otherwise the salt suffix. Returns (cell ids, info)."""
    x = SUB[SUB.study == study]
    salt = CELL_SALT + ":" + study + ":" + LS + ("" if cell_tag is None else ":" + cell_tag)
    avail = x.groupby("donor").size().to_dict()
    quotas = round_robin({d: avail.get(d, 0) for d in donors}, donors, TOTAL_BUDGET)
    info = dict(strict_blood_transport_feasible="", total_absolute_deviation_of_donor_totals="")
    if comp == "native":
        groups = x.groupby("donor").groups
        ids = [c for d in donors for c in sorted(map(str, groups[d]), key=lambda c: (rank(salt, c), c))[:quotas[d]]]
    else:
        tab = pd.crosstab(x.donor, x.label).reindex(index=donors, columns=LABELS, fill_value=0); cap = tab.to_numpy(dtype=int); rs = [quotas[d] for d in donors]
        try:
            q = bounded_transport(cap, rs, TARGET); info.update(strict_blood_transport_feasible=True, total_absolute_deviation_of_donor_totals=0)
        except ValueError:
            q, dev = relaxed_transport(cap, rs, TARGET); info.update(strict_blood_transport_feasible=False, total_absolute_deviation_of_donor_totals=int(dev))
        g2 = x.groupby(["donor", "label"]).groups
        ids = [c for i, d in enumerate(donors) for j, l in enumerate(LABELS) for c in sorted(map(str, g2.get((d, l), [])), key=lambda c: (rank(salt, c), c))[:q[i, j]]]
    assert len(ids) == TOTAL_BUDGET == len(set(ids))
    return ids, info


def build_capped_panel(study):
    x = SUB[SUB.study == study]; salt = CELL_SALT + ":" + study + ":" + LS; groups = x.groupby("donor").groups
    return [c for d in PRIMARY_DONORS[study] for c in sorted(map(str, groups[d]), key=lambda c: (rank(salt, c), c))[:CAP_PER_DONOR]]


def check():
    """Metadata only, nothing new: the panel code with the primary salts must reproduce the frozen primary manifests."""
    for s in PRIMARY:
        for comp in ("native", "matched"):
            ids, info = build_panel(s, comp, select_donors(s, None), None)
            man = pd.read_csv(B2 / "results/panels" / PINFO[(LS, comp, s)]["manifest"], dtype=str)
            assert ids == man.cell_id.tolist(), (s, comp)
            if comp == "matched": assert info["strict_blood_transport_feasible"] == PINFO[(LS, comp, s)]["strict_blood_transport_feasible"]
        cap = build_capped_panel(s); nat = pd.read_csv(B2 / "results/panels" / PINFO[(LS, "native", s)]["manifest"], dtype=str).cell_id
        assert set(nat) <= set(cap)
    print("CHECK_OK: primary manifests reproduced for 5 references x 2 compositions; capped panels contain the primary native panels")


def run():
    amend = json.load(open(OUT / "AMENDMENT_FREEZE.json"))
    assert amend["amendments_sha256"] == sha(B2 / "PROTOCOL_AMENDMENTS.md") and amend["script_sha256"] == sha(os.path.abspath(__file__))
    fr = json.load(open(B2 / "FREEZE.json")); assert fr["protocol_sha256"] == sha(B2 / "PROTOCOL.md")
    pred_dir = OUT / "predictions"; pred_dir.mkdir(exist_ok=False)
    genes = open(B2 / "data/selected/genes.txt").read().split()
    gdet = pd.read_csv(B2 / "results/gene_detection_by_study.tsv.gz", sep="\t", usecols=["gene_id"])
    pos = pd.Series(np.arange(len(gdet)), index=gdet.gene_id).loc[genes].to_numpy()
    # query: identical cells and normalization as the primary run
    qman = pd.read_csv(B2 / "results/panels" / PANELS["composition"][LS]["query"]["manifest"], dtype={"cell_id": str, "donor": str})
    qcells = pd.read_csv(B2 / "data/selected" / (QUERY + ".cells.tsv.gz"), sep="\t", dtype={"cell_id": str})
    xq = RT.normalize(sparse.load_npz(B2 / "data/selected" / (QUERY + ".counts.npz")))[pd.Series(np.arange(len(qcells)), index=qcells.cell_id).loc[qman.cell_id].to_numpy()]
    y = qman.label.to_numpy(); donors_q = sorted(qman.donor.unique()); nd = len(donors_q); di = pd.Series(np.arange(nd), index=donors_q).loc[qman.donor].to_numpy()
    li = pd.Series(np.arange(len(LABELS)), index=LABELS).loc[y].to_numpy(); S = np.zeros((nd, len(LABELS))); np.add.at(S, (di, li), 1.0)
    X, WHERE = {}, {}
    for s in PRIMARY:                                    # all eligible L8 cells of the reference, from the step-1 cache, on the shared axis
        rows = np.load(B2 / "data/counts_cache" / (s + ".rows.npy")); x = sparse.load_npz(B2 / "data/counts_cache" / (s + ".counts.npz")).tocsr()
        sub = SUB[SUB.study == s]; where = pd.Series(np.arange(len(rows)), index=rows)
        X[s] = RT.normalize(x[where.loc[sub.row.to_numpy()].to_numpy()][:, pos]); WHERE[s] = pd.Series(np.arange(len(sub)), index=sub.index)
    rows_m, rows_p, stats = [], [], {}
    def fit_and_score(analysis, study, comp, draw, ids, donors, info):
        lab = SUB.loc[ids, "label"].to_numpy(); t0 = time.time()
        chosen, pca, clf = RT.fit_reference(X[study][WHERE[study].loc[ids].to_numpy()], lab, genes)
        assert list(clf.classes_) == LABELS
        pred = RT.predict(chosen, pca, clf, xq); correct = (pred == y)
        C = np.zeros((nd, len(LABELS))); np.add.at(C, (di, li), correct.astype(float)); acc_d = C.sum(1) / S.sum(1); rec = C.sum(0) / S.sum(0)
        tag = "%s__%s__%s__%s" % (analysis, study, comp, draw)
        np.savez_compressed(pred_dir / (tag + ".npz"), y_pred_code=pd.Series(np.arange(len(LABELS)), index=LABELS).loc[pred].to_numpy().astype(np.int8))
        counts = pd.Series(lab).value_counts().reindex(LABELS, fill_value=0); frame = SUB.loc[ids]
        base = dict(analysis=analysis, reference=study, label_origin=LABEL_ORIGIN[study], composition=comp, draw=draw)
        rows_p.append(dict(base, cells=len(ids), donors=len(donors), donor_ids="; ".join(d.split("483747")[-1] for d in donors), cells_per_donor="; ".join(str(int((frame.donor == d).sum())) for d in donors),
                           **{"n_" + l: int(counts[l]) for l in LABELS}, **{"donors_with_" + l: int(frame[frame.label == l].donor.nunique()) for l in LABELS}, **info,
                           assay="; ".join("%s=%d" % kv for kv in frame.assay.value_counts().items())))
        rows_m.append(dict(base, cells_scored=len(y), query_donors=nd, donor_equal_accuracy=float(acc_d.mean()), pooled_accuracy=float(correct.mean()), macro_recall=float(rec.mean()),
                           **{"recall_" + l: float(r) for l, r in zip(LABELS, rec)}, lbfgs_iterations=int(np.max(clf.n_iter_)), seconds=round(time.time() - t0, 1)))
        stats[(analysis, study, comp, draw)] = (acc_d, C)
        print("DONE", tag, "%.4f %.4f" % (acc_d.mean(), rec.mean()), flush=True)
    # 0. replication of the primary fits through this code path
    prim = pd.read_csv(B2 / "results/scores/metrics_long.tsv", sep="\t"); rep = []
    for s in PRIMARY:
        for comp in ("native", "matched"):
            ids, info = build_panel(s, comp, select_donors(s, None), None); fit_and_score("primary_replication", s, comp, "primary", ids, PRIMARY_DONORS[s], info)
            old = pd.read_csv(B2 / "results/predictions" / ("%s_%s_%s__query.csv.gz" % (LS, comp, s)), dtype=str)
            new = np.load(pred_dir / ("primary_replication__%s__%s__primary.npz" % (s, comp)))["y_pred_code"]
            g = lambda mname: float(prim[(prim.label_set == LS) & (prim.composition == comp) & (prim.reference == s) & (prim.metric == mname) & prim.label.isna()].value.iloc[0])
            rep.append(dict(reference=s, composition=comp, predictions_identical=bool((np.array(LABELS)[new] == old.y_pred.to_numpy()).all()), n_cells_differing=int((np.array(LABELS)[new] != old.y_pred.to_numpy()).sum()),
                            donor_equal_accuracy_new=rows_m[-1]["donor_equal_accuracy"], donor_equal_accuracy_primary=g("donor_equal_accuracy"), macro_recall_new=rows_m[-1]["macro_recall"], macro_recall_primary=g("macro_recall")))
    pd.DataFrame(rep).to_csv(OUT / "A1_primary_replication_check.tsv", sep="\t", index=False)
    assert all(abs(r["donor_equal_accuracy_new"] - r["donor_equal_accuracy_primary"]) < 1e-9 and abs(r["macro_recall_new"] - r["macro_recall_primary"]) < 1e-9 for r in rep), "primary not reproduced"
    # A1a
    for k in range(1, N_CELL_DRAWS + 1):
        tag = "A1a-%02d" % k
        for s in PRIMARY:
            for comp in ("native", "matched"):
                ids, info = build_panel(s, comp, select_donors(s, None), tag); fit_and_score("A1a_cell_redraw", s, comp, tag, ids, PRIMARY_DONORS[s], info)
    # A1b
    for s in DONOR_REDRAW_STUDIES:
        for k in range(1, N_DONOR_DRAWS + 1):
            tag = "A1b-%02d" % k; donors = select_donors(s, tag)
            for comp in ("native", "matched"):
                try:
                    ids, info = build_panel(s, comp, donors, tag)
                except ValueError as err:
                    rows_p.append(dict(analysis="A1b_donor_redraw", reference=s, label_origin=LABEL_ORIGIN[s], composition=comp, draw=tag, cells=0, donors=len(donors), donor_ids="; ".join(d.split("483747")[-1] for d in donors), status=str(err))); continue
                fit_and_score("A1b_donor_redraw", s, comp, tag, ids, donors, info)
    # A1c
    for s in PRIMARY:
        ids = build_capped_panel(s); fit_and_score("A1c_capped_2000_per_donor", s, "native", "cap2000", ids, PRIMARY_DONORS[s], dict(strict_blood_transport_feasible="", total_absolute_deviation_of_donor_totals=""))
    M = pd.DataFrame(rows_m); P = pd.DataFrame(rows_p)
    M.to_csv(OUT / "A1_draw_metrics.tsv", sep="\t", index=False, float_format="%.10g"); P.to_csv(OUT / "A1_panel_label_counts.tsv", sep="\t", index=False)
    # ---- summaries -----------------------------------------------------------------------------------------------------
    STATS = ("donor_equal_accuracy", "macro_recall")
    pv = {(r.reference, r.composition): r for r in M[M.analysis == "primary_replication"].itertuples()}
    def by_ref(analysis, refs):
        out = []
        for s in refs:
            for comp in ("native", "matched"):
                d = M[(M.analysis == analysis) & (M.reference == s) & (M.composition == comp)]
                if not len(d): continue
                for st in STATS:
                    v = d[st].to_numpy(); p0 = getattr(pv[(s, comp)], st)
                    out.append(dict(analysis=analysis, reference=s, label_origin=LABEL_ORIGIN[s], composition=comp, statistic=st, n_draws=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), max=v.max(),
                                    primary_draw=p0, draws_below_primary=int((v < p0).sum()), primary_minus_mean_in_sd=(p0 - v.mean()) / v.std(ddof=1) if v.std(ddof=1) > 0 else np.nan))
        return out
    pd.DataFrame(by_ref("A1a_cell_redraw", PRIMARY) + by_ref("A1b_donor_redraw", DONOR_REDRAW_STUDIES)).to_csv(OUT / "A1ab_summary_by_reference.tsv", sep="\t", index=False, float_format="%.10g")
    val = lambda analysis, s, comp, draw, st: float(M[(M.analysis == analysis) & (M.reference == s) & (M.composition == comp) & (M.draw == draw)][st].iloc[0])
    spread, order, reorder = [], [], []
    pairs = list(itertools.combinations(PRIMARY, 2))
    for comp in ("native", "matched"):
        for st in STATS:
            p0 = {s: getattr(pv[(s, comp)], st) for s in PRIMARY}; ps = max(p0.values()) - min(p0.values())
            sp, sp_wo, minref = [], [], []
            for k in range(1, N_CELL_DRAWS + 1):
                v = {s: val("A1a_cell_redraw", s, comp, "A1a-%02d" % k, st) for s in PRIMARY}
                sp.append(max(v.values()) - min(v.values())); minref.append(min(v, key=v.get)); w = [v[s] for s in PRIMARY if s != "Misharin_Budinger_2018"]; sp_wo.append(max(w) - min(w))
                spread.append(dict(analysis="A1a_cell_redraw", varied="all five references (same draw index)", composition=comp, statistic=st, draw="A1a-%02d" % k, spread=sp[-1], min_reference=minref[-1], max_reference=max(v, key=v.get), spread_without_Misharin_Budinger=sp_wo[-1]))
            means = {s: np.mean([val("A1a_cell_redraw", s, comp, "A1a-%02d" % k, st) for k in range(1, N_CELL_DRAWS + 1)]) for s in PRIMARY}
            w0 = [p0[s] for s in PRIMARY if s != "Misharin_Budinger_2018"]
            spread.append(dict(analysis="A1a_cell_redraw", varied="SUMMARY", composition=comp, statistic=st, draw="20 draws", spread=float(np.mean(sp)), min_reference="; ".join("%s=%d" % kv for kv in pd.Series(minref).value_counts().items()),
                max_reference="", spread_without_Misharin_Budinger=float(np.mean(sp_wo)), sd=float(np.std(sp, ddof=1)), min=float(np.min(sp)), max=float(np.max(sp)), primary_spread=ps, draws_below_primary=int((np.array(sp) < ps).sum()),
                spread_of_reference_means=max(means.values()) - min(means.values()), primary_spread_without_Misharin_Budinger=max(w0) - min(w0)))
            for A, Bn in pairs:
                s0 = np.sign(p0[A] - p0[Bn]); a = np.array([val("A1a_cell_redraw", A, comp, "A1a-%02d" % k, st) for k in range(1, N_CELL_DRAWS + 1)]); b = np.array([val("A1a_cell_redraw", Bn, comp, "A1a-%02d" % k, st) for k in range(1, N_CELL_DRAWS + 1)])
                order.append(dict(analysis="A1a_cell_redraw", composition=comp, statistic=st, reference_A=A, reference_B=Bn, primary_difference_A_minus_B=p0[A] - p0[Bn], mean_difference_over_draws=float(a.mean() - b.mean()),
                                  same_order_same_index_of_20=int((np.sign(a - b) == s0).sum()), same_order_all_combinations_of_400=int((np.sign(a[:, None] - b[None, :]) == s0).sum())))
            for s in DONOR_REDRAW_STUDIES:
                d = M[(M.analysis == "A1b_donor_redraw") & (M.reference == s) & (M.composition == comp)]
                sb = []
                for r in d.itertuples():
                    v = dict(p0); v[s] = getattr(r, st); sb.append(max(v.values()) - min(v.values()))
                    spread.append(dict(analysis="A1b_donor_redraw", varied=s + " (other four at primary panels)", composition=comp, statistic=st, draw=r.draw, spread=sb[-1], min_reference=min(v, key=v.get), max_reference=max(v, key=v.get)))
                if sb:
                    spread.append(dict(analysis="A1b_donor_redraw", varied="SUMMARY " + s, composition=comp, statistic=st, draw="%d draws" % len(sb), spread=float(np.mean(sb)), sd=float(np.std(sb, ddof=1)), min=float(np.min(sb)), max=float(np.max(sb)), primary_spread=ps, draws_below_primary=int((np.array(sb) < ps).sum())))
                for other in PRIMARY:
                    if other == s or not len(d): continue
                    s0 = np.sign(p0[s] - p0[other]); a = d[st].to_numpy()
                    order.append(dict(analysis="A1b_donor_redraw", composition=comp, statistic=st, reference_A=s + " (redrawn donors)", reference_B=other + " (primary panel)", primary_difference_A_minus_B=p0[s] - p0[other],
                                      mean_difference_over_draws=float(a.mean() - p0[other]), same_order_same_index_of_20="", same_order_all_combinations_of_400="", same_order_of_donor_draws=int((np.sign(a - p0[other]) == s0).sum()), n_donor_draws=len(a)))
    for st in STATS:
        prim_flips = sum(np.sign(getattr(pv[(A, "native")], st) - getattr(pv[(Bn, "native")], st)) != np.sign(getattr(pv[(A, "matched")], st) - getattr(pv[(Bn, "matched")], st)) for A, Bn in pairs)
        for k in range(1, N_CELL_DRAWS + 1):
            t = "A1a-%02d" % k
            fl = [(A, Bn) for A, Bn in pairs if np.sign(val("A1a_cell_redraw", A, "native", t, st) - val("A1a_cell_redraw", Bn, "native", t, st)) != np.sign(val("A1a_cell_redraw", A, "matched", t, st) - val("A1a_cell_redraw", Bn, "matched", t, st))]
            reorder.append(dict(statistic=st, draw=t, pairs_changing_order_native_vs_matched_of_10=len(fl), primary_draw_value=int(prim_flips), pairs="; ".join("%s|%s" % x for x in fl)))
    pd.DataFrame(spread).to_csv(OUT / "A1ab_spread.tsv", sep="\t", index=False, float_format="%.10g"); pd.DataFrame(order).to_csv(OUT / "A1ab_pair_order.tsv", sep="\t", index=False, float_format="%.10g")
    pd.DataFrame(reorder).to_csv(OUT / "A1a_native_vs_matched_reordering.tsv", sep="\t", index=False)
    # A1c with donor-resampling interval for the spread (same draws as the primary analysis)
    W = np.zeros((10000, nd)); dr = np.random.default_rng(2707).integers(0, nd, size=(10000, nd)); np.add.at(W, (np.repeat(np.arange(10000), nd), dr.ravel()), 1.0)
    Sb = W @ S; cr = []
    def boots(key):
        acc_d, C = stats[key]; return W @ acc_d / nd, np.nanmean(np.where(Sb > 0, (W @ C) / np.where(Sb > 0, Sb, 1), np.nan), axis=1)
    for name, analysis, draw in (("primary native panels (1,800 cells)", "primary_replication", "primary"), ("capped panels (<=2,000 cells per donor)", "A1c_capped_2000_per_donor", "cap2000")):
        bs = {s: boots((analysis, s, "native", draw)) for s in PRIMARY}
        for i, st in enumerate(STATS):
            v = {s: val(analysis, s, "native", draw, st) for s in PRIMARY}; bm = np.stack([bs[s][i] for s in PRIMARY]); lo, hi = np.quantile(bm.max(0) - bm.min(0), [0.025, 0.975], method="linear")
            w = {s: v[s] for s in PRIMARY if s != "Misharin_Budinger_2018"}; bw = np.stack([bs[s][i] for s in PRIMARY if s != "Misharin_Budinger_2018"]); lo2, hi2 = np.quantile(bw.max(0) - bw.min(0), [0.025, 0.975], method="linear")
            cr.append(dict(panels=name, statistic=st, **{s: v[s] for s in PRIMARY}, spread=max(v.values()) - min(v.values()), spread_ci95_low=lo, spread_ci95_high=hi, min_reference=min(v, key=v.get), max_reference=max(v, key=v.get),
                           spread_without_Misharin_Budinger=max(w.values()) - min(w.values()), spread_without_MB_ci95_low=lo2, spread_without_MB_ci95_high=hi2))
    pd.DataFrame(cr).to_csv(OUT / "A1c_capped_vs_primary.tsv", sep="\t", index=False, float_format="%.10g")
    write_json(OUT / "A1_COMPLETE.json", dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), post_hoc=True, amendments_sha256=sha(B2 / "PROTOCOL_AMENDMENTS.md"), script_sha256=sha(os.path.abspath(__file__)),
        fits=len(M), fits_by_analysis=M.analysis.value_counts().to_dict(), panels_not_estimable=int((P.cells == 0).sum()), primary_predictions_reproduced_exactly=bool(all(r["predictions_identical"] for r in rep)),
        max_lbfgs_iterations=int(M.lbfgs_iterations.max()), outputs={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "A1_COMPLETE.json"}))
    print("A1 complete:", len(M), "fits")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()

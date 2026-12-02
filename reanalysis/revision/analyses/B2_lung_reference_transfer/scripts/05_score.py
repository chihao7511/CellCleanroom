#!/usr/bin/env python
"""B2 step 5 — scoring of saved predictions (no fitting). Predictions are fixed; intervals resample the query donors.
Usage: python -I 05_score.py [--pred-dir DIR] [--out-dir DIR]     (defaults: results/predictions, results/scores)"""
import os, sys, json, argparse, itertools
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "4"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from b2_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--pred-dir", default=str(B2 / "results/predictions")); ap.add_argument("--out-dir", default=str(B2 / "results/scores"))
args = ap.parse_args()
PRED, OUT = Path(args.pred_dir), Path(args.out_dir); OUT.mkdir(parents=True, exist_ok=False)
panels = json.load(open(B2 / "results/panels/PANELS.json"))
pinfo = {(p["label_set"], p["composition"], p["reference"]): p for p in panels["panels"]}
N_DRAWS, SEED = 10000, 2707
Q = lambda v: np.quantile(v, [0.025, 0.975], method="linear")


def read(tag, target="query"):
    path = PRED / ("%s__%s.csv.gz" % (tag, target if target == "query" else "target_" + target))
    return pd.read_csv(path, dtype=str) if path.exists() else None


def metrics(frame, labels):                              # same definitions as run_transfer.metrics
    correct = (frame.y_true == frame.y_pred)
    donor = correct.groupby(frame.donor).mean()
    precision, recall, f1, support = precision_recall_fscore_support(frame.y_true, frame.y_pred, labels=labels, zero_division=0)
    return dict(cells=len(frame), donors=len(donor), donor_equal_accuracy=float(donor.mean()), pooled_accuracy=float(correct.mean()), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), macro_f1=float(f1.mean())), dict(precision=precision, recall=recall, f1=f1, support=support), \
           confusion_matrix(frame.y_true, frame.y_pred, labels=labels), donor


rows_m, rows_c, rows_d, rows_pair, rows_coll, boots, point = [], [], [], [], [], {}, {}
for ls, labels in LABELSETS.items():
    qman = pd.read_csv(B2 / "results/panels" / panels["composition"][ls]["query"]["manifest"], dtype=str)
    donors = sorted(qman.donor.unique()); nd = len(donors); didx = pd.Series(np.arange(nd), index=donors)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, nd, size=(N_DRAWS, nd))
    W = np.zeros((N_DRAWS, nd)); np.add.at(W, (np.repeat(np.arange(N_DRAWS), nd), draws.ravel()), 1.0)
    lidx = pd.Series(np.arange(len(labels)), index=labels)
    for comp in ("native", "matched"):
        for ref in REFERENCES:
            tag = "%s_%s_%s" % (ls, comp, ref); f = read(tag)
            if f is None: continue
            assert f.cell_id.tolist() == qman.cell_id.tolist() and f.donor.tolist() == qman.donor.tolist() and f.y_true.tolist() == qman.label.tolist() and set(f.y_pred) <= set(labels)
            m, per, conf, donor_acc = metrics(f, labels)
            p = pinfo[(ls, comp, ref)]; counts = p["label_counts"]; majority = sorted(counts, key=lambda l: (-counts[l], l))[0]
            fb = f.copy(); fb["y_pred"] = majority; mb = metrics(fb, labels)[0]
            base = dict(label_set=ls, composition=comp, reference=ref, label_origin=LABEL_ORIGIN[ref], small_3_donor=ref in SMALL,
                        strict_blood_transport_feasible=p.get("strict_blood_transport_feasible", "") if comp == "matched" else "", target="query:" + QUERY, cells=m["cells"], donors=m["donors"])
            for k in ("donor_equal_accuracy", "pooled_accuracy", "macro_precision", "macro_recall", "macro_f1"):
                rows_m.append(dict(base, metric=k, label="", value=m[k]))
                rows_m.append(dict(base, metric="training_majority_baseline__" + k, label=majority, value=mb[k]))
            for j, l in enumerate(labels):
                for k in ("recall", "precision", "f1", "support"):
                    rows_m.append(dict(base, metric="per_label_" + k, label=l, value=float(per[k][j])))
                rows_m.append(dict(base, metric="training_cells_of_label", label=l, value=counts[l]))
                for j2, l2 in enumerate(labels):
                    rows_c.append(dict(label_set=ls, composition=comp, reference=ref, true_label=l, predicted_label=l2, count=int(conf[j, j2])))
            correct = (f.y_true == f.y_pred).to_numpy(); di = didx.loc[f.donor].to_numpy(); li = lidx.loc[f.y_true].to_numpy()
            S = np.zeros((nd, len(labels))); C = np.zeros((nd, len(labels))); np.add.at(S, (di, li), 1.0); np.add.at(C, (di, li), correct.astype(float))
            a = C.sum(1) / S.sum(1)
            assert np.allclose(a, donor_acc.reindex(donors).to_numpy()) and abs(a.mean() - m["donor_equal_accuracy"]) < 1e-12
            Sb, Cb = W @ S, W @ C
            with np.errstate(invalid="ignore", divide="ignore"):
                mr_b = np.nanmean(np.where(Sb > 0, Cb / Sb, np.nan), axis=1)
            boots[(ls, comp, ref)] = dict(acc=W @ a / nd, mr=mr_b, labels_missing_in_some_draw=int((Sb == 0).any(axis=1).sum()))
            point[(ls, comp, ref)] = dict(acc=m["donor_equal_accuracy"], mr=m["macro_recall"])
            ci_a, ci_m = Q(boots[(ls, comp, ref)]["acc"]), Q(boots[(ls, comp, ref)]["mr"])
            rows_m.append(dict(base, metric="donor_equal_accuracy_ci95_low", label="", value=ci_a[0])); rows_m.append(dict(base, metric="donor_equal_accuracy_ci95_high", label="", value=ci_a[1]))
            rows_m.append(dict(base, metric="macro_recall_ci95_low", label="", value=ci_m[0])); rows_m.append(dict(base, metric="macro_recall_ci95_high", label="", value=ci_m[1]))
            asy = f.groupby("donor").assay.first()
            for d in donors:
                rows_d.append(dict(label_set=ls, composition=comp, reference=ref, query_donor=d, assay=asy[d], cells=int(S[didx[d]].sum()), accuracy=float(a[didx[d]])))
    # ---- pairwise contrasts ---------------------------------------------------------------------------------------
    def contrast(k1, k2, stat):
        d = point[k1][stat] - point[k2][stat]; lo, hi = Q(boots[k1][stat] - boots[k2][stat]); return d, lo, hi
    pair_tab = {}
    for comp in ("native", "matched"):
        for A, Bn in itertools.combinations(REFERENCES, 2):
            k1, k2 = (ls, comp, A), (ls, comp, Bn)
            if k1 not in point or k2 not in point: continue
            r = dict(label_set=ls, composition=comp, reference_A=A, reference_B=Bn, label_origin_A=LABEL_ORIGIN[A], label_origin_B=LABEL_ORIGIN[Bn],
                     collections="; ".join(c for c, mem in COLLECTIONS.items() if A in mem and Bn in mem), cells=len(qman), donors=nd)
            for stat, name in (("acc", "donor_equal_accuracy"), ("mr", "macro_recall")):
                d, lo, hi = contrast(k1, k2, stat)
                r.update({"diff_" + name + "_A_minus_B": d, "diff_" + name + "_ci95_low": lo, "diff_" + name + "_ci95_high": hi, "diff_" + name + "_ci_excludes_0": bool(lo > 0 or hi < 0)})
            pair_tab[(comp, A, Bn)] = r; rows_pair.append(r)
    for A, Bn in itertools.combinations(REFERENCES, 2):   # change of each pair difference from native to matched (same four predictions per cell)
        if ("native", A, Bn) in pair_tab and ("matched", A, Bn) in pair_tab:
            r = dict(label_set=ls, composition="matched_minus_native", reference_A=A, reference_B=Bn, label_origin_A=LABEL_ORIGIN[A], label_origin_B=LABEL_ORIGIN[Bn],
                     collections=pair_tab[("native", A, Bn)]["collections"], cells=len(qman), donors=nd)
            for stat, name in (("acc", "donor_equal_accuracy"), ("mr", "macro_recall")):
                bn = boots[(ls, "native", A)][stat] - boots[(ls, "native", Bn)][stat]; bm = boots[(ls, "matched", A)][stat] - boots[(ls, "matched", Bn)][stat]
                d = pair_tab[("matched", A, Bn)]["diff_" + name + "_A_minus_B"] - pair_tab[("native", A, Bn)]["diff_" + name + "_A_minus_B"]; lo, hi = Q(bm - bn)
                r.update({"diff_" + name + "_A_minus_B": d, "diff_" + name + "_ci95_low": lo, "diff_" + name + "_ci95_high": hi, "diff_" + name + "_ci_excludes_0": bool(lo > 0 or hi < 0)})
            rows_pair.append(r)
    # ---- collection summaries -------------------------------------------------------------------------------------
    for cname, members in COLLECTIONS.items():
        for subset in ("all_references", "strict_blood_transport_feasible_only"):
            def avail(comp):
                refs = [r for r in members if (ls, comp, r) in point]
                if subset != "all_references":
                    refs = [r for r in refs if pinfo[(ls, "matched", r)].get("strict_blood_transport_feasible", False) and (ls, "matched", r) in point]
                return refs
            for comp in ("native", "matched"):
                refs = avail(comp)
                if len(refs) < 2: continue
                for stat, name in (("acc", "donor_equal_accuracy"), ("mr", "macro_recall")):
                    v = np.array([point[(ls, comp, r)][stat] for r in refs]); bmat = np.stack([boots[(ls, comp, r)][stat] for r in refs])
                    lo, hi = Q(bmat.max(0) - bmat.min(0))
                    rows_coll.append(dict(label_set=ls, collection=cname, reference_subset=subset, composition=comp, summary="spread_max_minus_min", statistic=name, n_references=len(refs),
                        value=float(v.max() - v.min()), ci95_low=lo, ci95_high=hi, detail="max=%s (%.4f); min=%s (%.4f); mean=%.4f" % (refs[int(v.argmax())], v.max(), refs[int(v.argmin())], v.min(), v.mean())))
            refs = [r for r in avail("native") if r in avail("matched")]
            pairs = list(itertools.combinations(refs, 2))
            if pairs:
                sg = lambda comp, A, Bn, stat: np.sign(point[(ls, comp, A)][stat] - point[(ls, comp, Bn)][stat])
                ex = lambda comp, A, Bn, name: pair_tab[(comp, A, Bn)]["diff_" + name + "_ci_excludes_0"]
                for stat, name in (("acc", "donor_equal_accuracy"), ("mr", "macro_recall")):
                    flips = [(A, Bn) for A, Bn in pairs if sg("native", A, Bn, stat) != sg("matched", A, Bn, stat)]
                    strong = [(A, Bn) for A, Bn in flips if ex("native", A, Bn, name) and ex("matched", A, Bn, name)]
                    rows_coll.append(dict(label_set=ls, collection=cname, reference_subset=subset, composition="native_vs_matched", summary="pairs_changing_order", statistic=name, n_references=len(refs),
                        value=len(flips), ci95_low="", ci95_high="", detail="of %d pairs; %d with both intervals excluding 0; flipped: %s" % (len(pairs), len(strong), "; ".join("%s|%s" % x for x in flips))))
                for comp in ("native", "matched"):
                    disc = [(A, Bn) for A, Bn in pairs if sg(comp, A, Bn, "acc") != sg(comp, A, Bn, "mr")]
                    strong = [(A, Bn) for A, Bn in disc if ex(comp, A, Bn, "donor_equal_accuracy") and ex(comp, A, Bn, "macro_recall")]
                    rows_coll.append(dict(label_set=ls, collection=cname, reference_subset=subset, composition=comp, summary="pairs_ordered_differently_by_accuracy_and_macro_recall", statistic="donor_equal_accuracy_vs_macro_recall",
                        n_references=len(refs), value=len(disc), ci95_low="", ci95_high="", detail="of %d pairs; %d with both intervals excluding 0; discordant: %s" % (len(pairs), len(strong), "; ".join("%s|%s" % x for x in disc))))
            if cname.startswith("primary"):
                for comp in ("native", "matched"):
                    refs = avail(comp); tr = [r for r in refs if LABEL_ORIGIN[r] == "transferred"]; ma = [r for r in refs if LABEL_ORIGIN[r] == "manual"]
                    if not tr or not ma: continue
                    for stat, name in (("acc", "donor_equal_accuracy"), ("mr", "macro_recall")):
                        d = np.mean([point[(ls, comp, r)][stat] for r in tr]) - np.mean([point[(ls, comp, r)][stat] for r in ma])
                        b = np.mean([boots[(ls, comp, r)][stat] for r in tr], axis=0) - np.mean([boots[(ls, comp, r)][stat] for r in ma], axis=0); lo, hi = Q(b)
                        rows_coll.append(dict(label_set=ls, collection=cname, reference_subset=subset, composition=comp, summary="mean_transferred_minus_mean_manual", statistic=name, n_references=len(refs),
                            value=float(d), ci95_low=lo, ci95_high=hi, detail="transferred: %s; manual: %s" % (", ".join(tr), ", ".join(ma))))
# ---- transfer matrix (native classifiers predicting the other references' native panels) -------------------------------
rows_t = []
for ls, labels in LABELSETS.items():
    for ref in REFERENCES:
        tag = "%s_native_%s" % (ls, ref)
        if (ls, "native", ref) in point:
            rows_t.append(dict(label_set=ls, training_reference=ref, target=QUERY, target_role="fixed_query", target_subset="all", cells=panels["composition"][ls]["query"]["scored_cells"],
                donors=panels["composition"][ls]["query"]["scored_donors"], labels_with_support=len(labels), donor_equal_accuracy=point[(ls, "native", ref)]["acc"], pooled_accuracy=np.nan, macro_recall=point[(ls, "native", ref)]["mr"]))
        for other in REFERENCES:
            f = read(tag, other)
            if f is None: continue
            man = pd.read_csv(B2 / "results/panels" / pinfo[(ls, "native", other)]["manifest"], dtype=str)
            assert f.cell_id.tolist() == man.cell_id.tolist() and f.y_true.tolist() == man.label.tolist()
            subsets = [("all", f)] + ([(a, f[f.assay == a]) for a in sorted(f.assay.unique())] if other == "Meyer_2021" else [])
            for sname, g in subsets:
                correct = g.y_true == g.y_pred; rec = [correct[g.y_true == l].mean() for l in labels if (g.y_true == l).any()]
                rows_t.append(dict(label_set=ls, training_reference=ref, target=other, target_role="rotating_small_panel", target_subset=sname, cells=len(g), donors=int(g.donor.nunique()),
                    labels_with_support=len(rec), donor_equal_accuracy=float(correct.groupby(g.donor).mean().mean()), pooled_accuracy=float(correct.mean()), macro_recall=float(np.mean(rec))))
T = pd.DataFrame(rows_t)
for r in rows_t:
    if r["target_role"] == "fixed_query":
        v = [x["value"] for x in rows_m if x["label_set"] == r["label_set"] and x["composition"] == "native" and x["reference"] == r["training_reference"] and x["metric"] == "pooled_accuracy"]
        r["pooled_accuracy"] = v[0]
T = pd.DataFrame(rows_t)
tsv = lambda rows, name: pd.DataFrame(rows).to_csv(OUT / name, sep="\t", index=False, float_format="%.10g")
tsv(rows_m, "metrics_long.tsv"); tsv(rows_c, "confusion_long.tsv"); tsv(rows_d, "query_donor_accuracy.tsv"); tsv(rows_pair, "pairwise_contrasts.tsv"); tsv(rows_coll, "collection_summaries.tsv")
T.to_csv(OUT / "transfer_matrix_long.tsv", sep="\t", index=False, float_format="%.10g")
if len(T):
    for ls in LABELSETS:
        for stat in ("donor_equal_accuracy", "macro_recall"):
            w = T[(T.label_set == ls) & (T.target_subset == "all")].pivot(index="training_reference", columns="target", values=stat).reindex(index=REFERENCES, columns=[QUERY] + REFERENCES)
            w.to_csv(OUT / ("transfer_matrix_%s_%s.tsv" % (ls, stat)), sep="\t", float_format="%.6f")
write_json(OUT / "SCORES_COMPLETE.json", dict(script_sha256=sha(os.path.abspath(__file__)), pred_dir=str(PRED), n_scored_fits=len(point), bootstrap=dict(draws=N_DRAWS, seed=SEED, unit="query donor", quantile="percentile, linear"),
    draws_with_a_label_absent={"|".join(k): v["labels_missing_in_some_draw"] for k, v in boots.items() if v["labels_missing_in_some_draw"]},
    outputs={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}))
print("scored fits:", len(point))

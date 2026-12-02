"""E1 scoring: training-size curves, paired contrasts against expression, trend summaries, readout comparison.

Reads only finished E1 units of cohorts that passed the gate. Writes plot-ready long tables into a new
directory (never overwrites). Usage: e1_score.py <output_dir>
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
sys.dont_write_bytecode = True
import math
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c
import e1_scoring as s

ENDPOINTS = (("equal_donor_macro_recall", "all_query", "macro_all"), ("accuracy", "all_query", "acc_all"),
             ("equal_donor_macro_recall", "closed_set", "macro_closed"), ("accuracy", "closed_set", "acc_closed"))
ENCODERS = tuple(r for r in c.REPS if r != "expression")
KNN_VARIANTS = [(k, vote) for k in (c.KNN_K,) + c.KNN_K_SENS for vote in ("uniform", "balanced")]


def status(low, high):
    return "above_expression" if low > 0 else ("below_expression" if high < 0 else "not_distinguishable")


def collect(ctx):
    """Per-donor scores of every variant of every representation; fit inventory."""
    cohort, a = ctx.cohort, ctx.a
    fold = a.donor_fold.to_numpy()
    scores, pooled, inventory, raw = {}, {}, [], {}
    n_classes = len(ctx.universe)
    for rep in c.REPS:
        for u in c.units(cohort, rep):
            preds = {}
            eligible = np.zeros(len(a), dtype=bool)
            for f in c.FOLDS:
                query = fold == f
                arrays, m = s.load_unit(cohort, rep, f, u["id"])
                c.need(len(arrays["eligible"]) == int(query.sum()) == m["query_cells"], "Unit query size differs")
                eligible[query] = arrays["eligible"]
                inventory.append(dict(cohort=cohort, representation=rep, fold=f, unit=u["id"], readout=u["readout"], axis=u["axis"],
                    size_label=size_label(u), order=u.get("order", "NA"), seed=u.get("seed", "NA"),
                    train_cells=m["train_cells"], train_donors=m["train_donors"], train_classes=m["train_classes"],
                    query_cells=m["query_cells"], unsupported_query_cells=m["unsupported_query_cells"], features=m["features"],
                    iterations=m.get("iterations", "NA"), converged=m.get("converged", "NA"), seconds=m["seconds"],
                    threads=m["threads"], npz_sha256=m["npz_sha256"]))
                if "pred" in arrays:
                    preds.setdefault("pred", np.full(len(a), -1, dtype=np.int64))[query] = arrays["pred"]
                else:
                    for k, vote in KNN_VARIANTS:
                        counts = arrays["train_class_counts"] if vote == "balanced" else None
                        preds.setdefault((k, vote), np.full(len(a), -1, dtype=np.int64))[query] = s.knn_vote(arrays["neighbor_codes"], k, n_classes, counts)
            for name, pred in preds.items():
                c.need((pred >= 0).all(), "Incomplete out-of-fold predictions")
                if u["readout"] == "lr":
                    key = ("lr", "gate") if u["id"] == "lr__full__gate" else (("lr", "t1") if u["id"] == "lr__full__t1" else
                           ("lr", u["axis"], size_label(u), u["order"]))
                elif u["readout"] == "mlp":
                    key = ("mlp", u["seed"])
                else:
                    key = (u["readout"],) + name
                scores[rep, key] = dict(ctx.donor_scores(pred, eligible), eligible=eligible)
                pooled[rep, key] = ctx.pooled_accuracy(pred)
                if key in (("lr", "gate"), ("lr", "t1")):
                    raw[rep, key] = pred
    return scores, pooled, pd.DataFrame(inventory), raw


def size_label(u):
    if u["axis"] == "donors":
        return f"{u['fraction'][0]}of{u['fraction'][1]}"
    if u["axis"] == "cells":
        return str(u["size"])
    return "full"


def levels(cohort, axis):
    """(label, numeric size) from smallest to full."""
    if axis == "donors":
        return [(f"{n}of{d}", n / d) for n, d in c.DONOR_FRACTIONS] + [("full", 1.0)]
    return [(str(v), float(v)) for v in c.CELL_SIZES[cohort]] + [("full", float(c.COHORTS[cohort]["cells_per_donor"]))]


def keys_for(axis, label):
    return [("lr", "gate")] if label == "full" else [("lr", axis, label, o) for o in range(c.N_ORDERS)]


def order_stack(scores, rep, axis, label, col):
    return np.vstack([scores[rep, key][col] for key in keys_for(axis, label)])      # orders x donors


def size_tables(ctx, scores, inventory):
    cohort = ctx.cohort
    curves, contrasts, trends, ranks, own = [], [], [], [], []
    inv = inventory[inventory.readout.eq("lr")]
    for axis in ("donors", "cells"):
        lv = levels(cohort, axis)
        xs = np.array([math.log2(v) for _, v in lv])
        donor_means = {}                                                  # (rep, col, label) -> per-donor mean over orders
        for label, value in lv:
            sel = inv[(inv.axis.eq("full") & inv.unit.eq("lr__full__gate"))] if label == "full" else inv[inv.axis.eq(axis) & inv.size_label.eq(label)]
            for rep in c.REPS:
                meta = sel[sel.representation.eq(rep)]
                base = dict(cohort=cohort, axis=axis, size_label=label, size_value=value, log2_size=math.log2(value),
                    mean_train_donors=float(meta.train_donors.mean()), mean_train_cells=float(meta.train_cells.mean()),
                    total_query_cells=len(ctx.a), test_donors=len(ctx.donors), n_orders=len(keys_for(axis, label)), n_fits=len(meta),
                    n_nonconverged_fits=int((meta.converged.astype(str) != "True").sum()),
                    mean_iterations=float(meta.iterations.astype(float).mean()),
                    supported_fraction=float(1 - meta.unsupported_query_cells.sum() / meta.query_cells.sum()))
                for endpoint, scope, col in ENDPOINTS:
                    stack = order_stack(scores, rep, axis, label, col)
                    per_order = np.nanmean(stack, axis=1)
                    donor_means[rep, col, label] = stack.mean(axis=0)
                    est = ctx.summarize(donor_means[rep, col, label])
                    curves.append(dict(**base, representation=rep, endpoint=endpoint, scope=scope, estimate=est["estimate"],
                        ci_low=est["low"], ci_high=est["high"], sd_between_orders=float(per_order.std(ddof=1)) if len(per_order) > 1 else float("nan"),
                        min_over_orders=float(per_order.min()), max_over_orders=float(per_order.max()), informative_donors=est["informative_donors"]))
            for rep in ENCODERS:
                for key in keys_for(axis, label):
                    c.need(np.array_equal(scores[rep, key]["eligible"], scores["expression", key]["eligible"]), "Unpaired support between representations")
                meta = sel[sel.representation.isin([rep, "expression"])]
                for endpoint, scope, col in ENDPOINTS:
                    diff = order_stack(scores, rep, axis, label, col) - order_stack(scores, "expression", axis, label, col)
                    per_order = np.nanmean(diff, axis=1)
                    est = ctx.summarize(diff.mean(axis=0))
                    contrasts.append(dict(cohort=cohort, axis=axis, size_label=label, size_value=value, log2_size=math.log2(value),
                        representation=rep, contrast="representation_minus_expression", endpoint=endpoint, scope=scope,
                        estimate=est["estimate"], ci_low=est["low"], ci_high=est["high"], status=status(est["low"], est["high"]),
                        sd_between_orders=float(per_order.std(ddof=1)) if len(per_order) > 1 else float("nan"),
                        min_over_orders=float(per_order.min()), max_over_orders=float(per_order.max()),
                        n_orders=len(per_order), orders_with_positive_difference=int((per_order > 0).sum()),
                        n_nonconverged_fits=int((meta.converged.astype(str) != "True").sum()), test_donors=len(ctx.donors),
                        informative_donors=est["informative_donors"]))
            order = sorted(c.REPS, key=lambda r: -float(np.nanmean(donor_means[r, "macro_all", label])))
            ranks.append(dict(cohort=cohort, axis=axis, size_label=label, size_value=value, endpoint="equal_donor_macro_recall", scope="all_query",
                              order_high_to_low=" > ".join(order), **{"rank_" + r: order.index(r) + 1 for r in c.REPS}))
        full_order = ranks[-1]["order_high_to_low"]
        for row in ranks[-len(lv):]:
            row["same_order_as_full_size"] = row["order_high_to_low"] == full_order
            row["expression_rank_same_as_full_size"] = row["rank_expression"] == ranks[-1]["rank_expression"]
        # trends: change from the smallest to the full size, slope per doubling (per-donor least squares, then donor mean)
        small, full = lv[0][0], "full"
        for endpoint, scope, col in ENDPOINTS:
            for rep in c.REPS:
                per_donor = np.vstack([donor_means[rep, col, label] for label, _ in lv])        # sizes x donors
                slope = ((xs - xs.mean())[:, None] * (per_donor - per_donor.mean(axis=0))).sum(axis=0) / ((xs - xs.mean()) ** 2).sum()
                a_, b_, ch, sl = (ctx.summarize(v) for v in (per_donor[0], per_donor[-1], per_donor[-1] - per_donor[0], slope))
                own.append(dict(cohort=cohort, axis=axis, representation=rep, endpoint=endpoint, scope=scope, smallest_size=small,
                    value_smallest=a_["estimate"], value_smallest_low=a_["low"], value_smallest_high=a_["high"],
                    value_full=b_["estimate"], value_full_low=b_["low"], value_full_high=b_["high"],
                    gain_full_minus_smallest=ch["estimate"], gain_low=ch["low"], gain_high=ch["high"],
                    slope_per_doubling=sl["estimate"], slope_low=sl["low"], slope_high=sl["high"],
                    last_step_gain=float(np.nanmean(per_donor[-1] - per_donor[-2])),
                    last_step_gain_low=ctx.summarize(per_donor[-1] - per_donor[-2])["low"],
                    last_step_gain_high=ctx.summarize(per_donor[-1] - per_donor[-2])["high"], last_step_from=lv[-2][0]))
            for rep in ENCODERS:
                d = np.vstack([donor_means[rep, col, label] - donor_means["expression", col, label] for label, _ in lv])
                slope = ((xs - xs.mean())[:, None] * (d - d.mean(axis=0))).sum(axis=0) / ((xs - xs.mean()) ** 2).sum()
                a_, b_, ch, sl, last = (ctx.summarize(v) for v in (d[0], d[-1], d[-1] - d[0], slope, d[-1] - d[-2]))
                states = [status(*(lambda e: (e["low"], e["high"]))(ctx.summarize(row))) for row in d]
                trends.append(dict(cohort=cohort, axis=axis, representation=rep, contrast="representation_minus_expression",
                    endpoint=endpoint, scope=scope, smallest_size=small,
                    difference_smallest=a_["estimate"], difference_smallest_low=a_["low"], difference_smallest_high=a_["high"],
                    status_smallest=status(a_["low"], a_["high"]),
                    difference_full=b_["estimate"], difference_full_low=b_["low"], difference_full_high=b_["high"],
                    status_full=status(b_["low"], b_["high"]),
                    change_full_minus_smallest=ch["estimate"], change_low=ch["low"], change_high=ch["high"],
                    change_class="toward_encoder" if ch["low"] > 0 else ("toward_expression" if ch["high"] < 0 else "no_detectable_change"),
                    slope_per_doubling=sl["estimate"], slope_low=sl["low"], slope_high=sl["high"],
                    slope_class="toward_encoder" if sl["low"] > 0 else ("toward_expression" if sl["high"] < 0 else "no_detectable_change"),
                    last_step_change=last["estimate"], last_step_change_low=last["low"], last_step_change_high=last["high"], last_step_from=lv[-2][0],
                    status_by_size=" | ".join(f"{label}:{st}" for (label, _), st in zip(lv, states)),
                    same_status_at_every_size=len(set(states)) == 1, sign_same_at_every_size=bool((np.sign(d.mean(axis=1)) == np.sign(d.mean(axis=1))[-1]).all())))
    return [pd.DataFrame(v) for v in (curves, contrasts, trends, ranks, own)]


def readout_variants():
    out = [("lr", ("lr", "gate"), "logistic regression (stored recipe; gate fit)", "primary")]
    out.append(("knn", ("knn-std", c.KNN_K, "uniform"), f"kNN k={c.KNN_K}, majority vote, standardized features", "primary"))
    out.append(("mlp", ("mlp", 0), "MLP one hidden layer, seed 0", "primary"))
    for k, vote in KNN_VARIANTS:
        if (k, vote) != (c.KNN_K, "uniform"):
            out.append(("knn", ("knn-std", k, vote), f"kNN k={k}, {vote} vote, standardized features", "sensitivity"))
    for k, vote in KNN_VARIANTS:
        out.append(("knn", ("knn-conv", k, vote), f"kNN k={k}, {vote} vote, conventional inputs (expression PCA-50; encoders unscaled L2 embedding)", "sensitivity"))
    for seed in c.MLP["seeds"][1:]:
        out.append(("mlp", ("mlp", seed), f"MLP one hidden layer, seed {seed}", "sensitivity"))
    out.append(("mlp", ("mlp", "mean"), "MLP one hidden layer, mean of per-donor scores over seeds 0-2", "sensitivity"))
    out.append(("lr", ("lr", "t1"), "logistic regression, same recipe, one numerical thread", "numerical_check"))
    return out


def readout_tables(ctx, scores):
    cohort = ctx.cohort
    for rep in c.REPS:                                    # seed-mean pseudo-variant
        scores[rep, ("mlp", "mean")] = {col: np.mean([scores[rep, ("mlp", sd)][col] for sd in c.MLP["seeds"]], axis=0) for col in s.COLS}
        scores[rep, ("mlp", "mean")]["eligible"] = scores[rep, ("mlp", 0)]["eligible"]
    values, contrasts, ranks, inter = [], [], [], []
    for family, key, text, role in readout_variants():
        vid = "__".join(str(v) for v in key)
        for endpoint, scope, col in ENDPOINTS:
            for rep in c.REPS:
                est = ctx.summarize(scores[rep, key][col])
                values.append(dict(cohort=cohort, readout=family, variant=vid, variant_description=text, role=role, representation=rep,
                    endpoint=endpoint, scope=scope, estimate=est["estimate"], ci_low=est["low"], ci_high=est["high"], test_donors=len(ctx.donors)))
            for rep in ENCODERS:
                c.need(np.array_equal(scores[rep, key]["eligible"], scores["expression", key]["eligible"]), "Unpaired support")
                d = scores[rep, key][col] - scores["expression", key][col]
                est = ctx.summarize(d)
                contrasts.append(dict(cohort=cohort, readout=family, variant=vid, variant_description=text, role=role, representation=rep,
                    contrast="representation_minus_expression_same_readout", endpoint=endpoint, scope=scope, estimate=est["estimate"],
                    ci_low=est["low"], ci_high=est["high"], status=status(est["low"], est["high"]), test_donors=len(ctx.donors)))
                if key != ("lr", "gate"):
                    lr = scores[rep, ("lr", "gate")][col] - scores["expression", ("lr", "gate")][col]
                    e2 = ctx.summarize(d - lr)
                    inter.append(dict(cohort=cohort, readout=family, variant=vid, role=role, representation=rep,
                        contrast="(representation_minus_expression under this readout) minus (same under logistic regression)",
                        endpoint=endpoint, scope=scope, estimate=e2["estimate"], ci_low=e2["low"], ci_high=e2["high"],
                        differs_from_lr="yes" if (e2["low"] > 0 or e2["high"] < 0) else "not_distinguishable"))
            if key != ("lr", "gate"):
                for rep in c.REPS:
                    e3 = ctx.summarize(scores[rep, key][col] - scores[rep, ("lr", "gate")][col])
                    inter.append(dict(cohort=cohort, readout=family, variant=vid, role=role, representation=rep,
                        contrast="this readout minus logistic regression, same representation", endpoint=endpoint, scope=scope,
                        estimate=e3["estimate"], ci_low=e3["low"], ci_high=e3["high"],
                        differs_from_lr="yes" if (e3["low"] > 0 or e3["high"] < 0) else "not_distinguishable"))
        order = sorted(c.REPS, key=lambda r: -float(np.nanmean(scores[r, key]["macro_all"])))
        ranks.append(dict(cohort=cohort, readout=family, variant=vid, variant_description=text, role=role, endpoint="equal_donor_macro_recall",
                          scope="all_query", order_high_to_low=" > ".join(order), **{"rank_" + r: order.index(r) + 1 for r in c.REPS}))
    lr_order = ranks[0]["order_high_to_low"]
    for row in ranks:
        row["same_order_as_logistic_regression"] = row["order_high_to_low"] == lr_order
        row["expression_rank_same_as_logistic_regression"] = row["rank_expression"] == ranks[0]["rank_expression"]
    return [pd.DataFrame(v) for v in (values, contrasts, ranks, inter)]


def per_donor_table(ctx, scores):
    rows = []
    for (rep, key), v in scores.items():
        for i, donor in enumerate(ctx.donors):
            rows.append(dict(cohort=ctx.cohort, representation=rep, variant="__".join(str(x) for x in key), donor_id=donor,
                donor_fold=ctx.fold_of_donor[i], query_cells=len(ctx.rows[i]), supported_cells=int(v["supported"][i]) if "supported" in v else "NA",
                macro_recall_all_query=v["macro_all"][i], accuracy_all_query=v["acc_all"][i],
                macro_recall_closed_set=v["macro_closed"][i], accuracy_closed_set=v["acc_closed"][i]))
    return pd.DataFrame(rows)


def thread_noise(ctx, scores, raw):
    rows = []
    for rep in c.REPS:
        g, t = raw[rep, ("lr", "gate")], raw[rep, ("lr", "t1")]
        d = scores[rep, ("lr", "t1")]["macro_all"] - scores[rep, ("lr", "gate")]["macro_all"]
        rows.append(dict(cohort=ctx.cohort, representation=rep, cells=len(g), predictions_changed=int((g != t).sum()),
            macro_recall_original_threads=float(scores[rep, ("lr", "gate")]["macro_all"].mean()),
            macro_recall_one_thread=float(scores[rep, ("lr", "t1")]["macro_all"].mean()), difference=float(d.mean()),
            max_abs_donor_difference=float(np.abs(d).max()), original_threads=ctx.cfg["original_threads"]))
    return pd.DataFrame(rows)


def main_numbers(trends, contrasts):
    """One row per cohort x encoder: primary endpoint (equal-donor macro recall, all queries)."""
    t = trends[trends.endpoint.eq("equal_donor_macro_recall") & trends.scope.eq("all_query")]
    r = contrasts[contrasts.endpoint.eq("equal_donor_macro_recall") & contrasts.scope.eq("all_query") & contrasts.role.eq("primary")]
    rows = []
    for (cohort, rep), g in t.groupby(["cohort", "representation"], sort=False):
        row = dict(cohort=cohort, representation=rep)
        for axis in ("donors", "cells"):
            x = g[g.axis.eq(axis)].iloc[0]
            for name in ("smallest_size", "difference_smallest", "difference_smallest_low", "difference_smallest_high", "status_smallest",
                         "difference_full", "difference_full_low", "difference_full_high", "status_full", "change_full_minus_smallest",
                         "change_low", "change_high", "change_class", "slope_per_doubling", "slope_low", "slope_high",
                         "same_status_at_every_size", "sign_same_at_every_size"):
                row[axis + "__" + name] = x[name]
        for x in r[r.cohort.eq(cohort) & r.representation.eq(rep)].itertuples():
            row[x.readout + "__difference"], row[x.readout + "__low"], row[x.readout + "__high"], row[x.readout + "__status"] = x.estimate, x.ci_low, x.ci_high, x.status
        rows.append(row)
    return pd.DataFrame(rows)


def main(output, only=None):
    out = c.owned(output)
    out.mkdir(parents=True, exist_ok=False)
    tables, cohorts = {}, []
    for cohort in ([only] if only else c.COHORT_ORDER):
        protocol_sha = c.protocol_sha(cohort)
        gate = c.gate_dir(cohort) / "GATE.json"
        if not gate.exists() or c.read(gate)["status"] != "PASS":
            print("skipping", cohort, "(no gate PASS)", flush=True)
            continue
        cohorts.append(cohort)
        ctx = s.Context(cohort, c.load_assignments(cohort))
        scores, pooled, inventory, raw = collect(ctx)
        for (rep, key), v in pooled.items():        # equal cells per donor: equal-donor accuracy must equal pooled accuracy
            c.need(abs(v - float(scores[rep, key]["acc_all"].mean())) < 1e-12, "Pooled and equal-donor accuracy differ")
        parts = dict(fit_inventory=inventory, thread_noise=thread_noise(ctx, scores, raw))
        parts["size_curves_long"], parts["size_contrasts_long"], parts["size_trend_summary"], parts["size_rank_order"], parts["size_gain_by_representation"] = size_tables(ctx, scores, inventory)
        parts["readout_long"], parts["readout_contrasts_long"], parts["readout_rank_order"], parts["readout_vs_lr_long"] = readout_tables(ctx, scores)
        parts["per_donor_scores_long"] = per_donor_table(ctx, scores)
        for name, frame in parts.items():
            tables.setdefault(name, []).append(frame)
        print("scored", cohort, flush=True)
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    tables["MAIN_NUMBERS"] = main_numbers(tables["size_trend_summary"], tables["readout_contrasts_long"])
    for name, frame in tables.items():
        frame.to_csv(out / (name + ".tsv"), sep="\t", index=False, na_rep="NA")
    c.write_new(out / "COMPLETE.json", dict(utc=c.now(), status="SCORED", cohorts=cohorts, protocol_sha256=protocol_sha,
        bootstrap="stored donor-multinomial draws of each cohort (5,000), conditional percentile 2.5-97.5",
        code_sha256={n: c.sha(c.HERE / n) for n in ("e1_score.py", "e1_scoring.py", "e1_common.py")},
        outputs={p.name: c.sha(p) for p in sorted(out.iterdir())}))
    print((out / "COMPLETE.json").read_text())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

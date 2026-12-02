"""E1b scoring: the new expression arm on the E1 grid, against the four encoders and the published expression arm.

Endpoints, donor draws, status and trend rules are those of E1 (E1 PROTOCOL.md section 7). Per-donor scores of the
five E1 representations come from the stored E1 units through E1's own collect(); nothing of E1 is refitted.
Self-check: the same code, pointed at the published expression arm as reference, must reproduce E1's stored
contrast and trend tables. Writes a new directory (never overwrites). Usage: e1b_score.py <output_dir> [cohort]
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
import e1b_common as b
e1 = b.e1
import e1_scoring as s
import e1_score as es                                    # E1's collect(), levels(), keys_for(), ENDPOINTS

ENDPOINTS = es.ENDPOINTS
KNN_VARIANTS = es.KNN_VARIANTS


def status3(low, high, names):
    return names[0] if low > 0 else (names[1] if high < 0 else "not_distinguishable")


def collect_arm(ctx):
    """Per-donor scores and inventory of the new arm (same keys as E1's collect())."""
    cohort, a = ctx.cohort, ctx.a
    fold = a.donor_fold.to_numpy()
    scores, inventory = {}, []
    for u in b.units(cohort):
        preds, eligible = {}, np.zeros(len(a), dtype=bool)
        for f in b.FOLDS:
            query = fold == f
            npz, marker = b.unit_paths(cohort, f, u["id"])
            m = b.read(marker)
            b.need(b.sha(npz) == m["npz_sha256"], "Unit array changed: " + str(npz))
            arrays = np.load(npz)
            eligible[query] = arrays["eligible"]
            inventory.append(dict(cohort=cohort, representation=b.ARM, fold=f, unit=u["id"], readout=u["readout"], axis=u["axis"],
                size_label=es.size_label(u), order=u.get("order", "NA"), seed=u.get("seed", "NA"), train_cells=m["train_cells"],
                train_donors=m["train_donors"], train_classes=m["train_classes"], query_cells=m["query_cells"],
                unsupported_query_cells=m["unsupported_query_cells"], features=m["features"], n_panel=m["n_panel"],
                pca_explained_variance_ratio_sum=m["pca_explained_variance_ratio_sum"], iterations=m.get("iterations", "NA"),
                converged=m.get("converged", "NA"), seconds=m["seconds"], feature_seconds=m["feature_seconds"],
                threads=m["threads"], training_ids_sha256=m["training_ids_sha256"], npz_sha256=m["npz_sha256"]))
            if "pred" in arrays:
                preds.setdefault("pred", np.full(len(a), -1, dtype=np.int64))[query] = arrays["pred"]
            else:
                for k, vote in KNN_VARIANTS:
                    counts = arrays["train_class_counts"] if vote == "balanced" else None
                    preds.setdefault((k, vote), np.full(len(a), -1, dtype=np.int64))[query] = s.knn_vote(arrays["neighbor_codes"], k, len(ctx.universe), counts)
        for name, pred in preds.items():
            b.need((pred >= 0).all(), "Incomplete out-of-fold predictions")
            if u["readout"] == "lr":
                key = ("lr", "gate") if u["id"] == "lr__full" else ("lr", u["axis"], es.size_label(u), u["order"])
            elif u["readout"] == "mlp":
                key = ("mlp", u["seed"])
            else:
                key = (u["readout"],) + name
            scores[b.ARM, key] = dict(ctx.donor_scores(pred, eligible), eligible=eligible)
            b.need(abs(ctx.pooled_accuracy(pred) - float(scores[b.ARM, key]["acc_all"].mean())) < 1e-12, "Pooled and equal-donor accuracy differ")
    return scores, pd.DataFrame(inventory)


def stack(scores, rep, axis, label, col):
    return np.vstack([scores[rep, key][col] for key in es.keys_for(axis, label)])      # orders x donors


def size_tables(ctx, scores, pairs, reps, names):
    """Curves of `reps`; contrasts and trends for every (left, right) pair; rank order of `reps`.
    names = (above, below, toward_left, toward_right) labels for status and trend class."""
    cohort = ctx.cohort
    curves, contrasts, trends, ranks = [], [], [], []
    for axis in ("donors", "cells"):
        lv = es.levels(cohort, axis)
        xs = np.array([math.log2(v) for _, v in lv])
        means = {}
        first = len(ranks)
        for label, value in lv:
            n_orders = len(es.keys_for(axis, label))
            for rep in reps:
                for endpoint, scope, col in ENDPOINTS:
                    st = stack(scores, rep, axis, label, col)
                    per_order = np.nanmean(st, axis=1)
                    means[rep, col, label] = st.mean(axis=0)
                    est = ctx.summarize(means[rep, col, label])
                    curves.append(dict(cohort=cohort, axis=axis, size_label=label, size_value=value, log2_size=math.log2(value),
                        representation=rep, endpoint=endpoint, scope=scope, estimate=est["estimate"], ci_low=est["low"], ci_high=est["high"],
                        n_orders=n_orders, sd_between_orders=float(per_order.std(ddof=1)) if n_orders > 1 else float("nan"),
                        min_over_orders=float(per_order.min()), max_over_orders=float(per_order.max()), test_donors=len(ctx.donors)))
            for left, right in pairs:
                for key in es.keys_for(axis, label):
                    b.need(np.array_equal(scores[left, key]["eligible"], scores[right, key]["eligible"]), "Unpaired support between representations")
                for endpoint, scope, col in ENDPOINTS:
                    diff = stack(scores, left, axis, label, col) - stack(scores, right, axis, label, col)
                    per_order = np.nanmean(diff, axis=1)
                    est = ctx.summarize(diff.mean(axis=0))
                    contrasts.append(dict(cohort=cohort, axis=axis, size_label=label, size_value=value, log2_size=math.log2(value),
                        left=left, right=right, contrast=f"{left}_minus_{right}", endpoint=endpoint, scope=scope, estimate=est["estimate"],
                        ci_low=est["low"], ci_high=est["high"], status=status3(est["low"], est["high"], names[left, right][:2]),
                        sd_between_orders=float(per_order.std(ddof=1)) if n_orders > 1 else float("nan"),
                        min_over_orders=float(per_order.min()), max_over_orders=float(per_order.max()), n_orders=n_orders,
                        orders_with_positive_difference=int((per_order > 0).sum()), test_donors=len(ctx.donors)))
            order = sorted(reps, key=lambda r: -float(np.nanmean(means[r, "macro_all", label])))
            ranks.append(dict(cohort=cohort, axis=axis, size_label=label, size_value=value, endpoint="equal_donor_macro_recall",
                              scope="all_query", order_high_to_low=" > ".join(order), **{"rank_" + r: order.index(r) + 1 for r in reps}))
        for row in ranks[first:]:
            row["same_order_as_full_size"] = row["order_high_to_low"] == ranks[-1]["order_high_to_low"]
        for endpoint, scope, col in ENDPOINTS:
            for left, right in pairs:
                above, below, toward_left, toward_right = names[left, right]
                d = np.vstack([means[left, col, label] - means[right, col, label] for label, _ in lv])
                slope = ((xs - xs.mean())[:, None] * (d - d.mean(axis=0))).sum(axis=0) / ((xs - xs.mean()) ** 2).sum()
                a_, b_, ch, sl, last = (ctx.summarize(v) for v in (d[0], d[-1], d[-1] - d[0], slope, d[-1] - d[-2]))
                states = [status3(e["low"], e["high"], (above, below)) for e in (ctx.summarize(row) for row in d)]
                trends.append(dict(cohort=cohort, axis=axis, left=left, right=right, contrast=f"{left}_minus_{right}",
                    endpoint=endpoint, scope=scope, smallest_size=lv[0][0],
                    difference_smallest=a_["estimate"], difference_smallest_low=a_["low"], difference_smallest_high=a_["high"],
                    status_smallest=states[0],
                    difference_full=b_["estimate"], difference_full_low=b_["low"], difference_full_high=b_["high"], status_full=states[-1],
                    change_full_minus_smallest=ch["estimate"], change_low=ch["low"], change_high=ch["high"],
                    change_class=status3(ch["low"], ch["high"], (toward_left, toward_right)).replace("not_distinguishable", "no_detectable_change"),
                    slope_per_doubling=sl["estimate"], slope_low=sl["low"], slope_high=sl["high"],
                    slope_class=status3(sl["low"], sl["high"], (toward_left, toward_right)).replace("not_distinguishable", "no_detectable_change"),
                    last_step_change=last["estimate"], last_step_change_low=last["low"], last_step_change_high=last["high"], last_step_from=lv[-2][0],
                    status_by_size=" | ".join(f"{label}:{st}" for (label, _), st in zip(lv, states)),
                    same_status_at_every_size=len(set(states)) == 1,
                    sign_same_at_every_size=bool((np.sign(d.mean(axis=1)) == np.sign(d.mean(axis=1))[-1]).all())))
    return [pd.DataFrame(v) for v in (curves, contrasts, trends, ranks)]


def selfcheck(ctx, scores):
    """The code above with the published expression arm as reference must equal E1's stored tables."""
    names = {(r, b.PUBLISHED): ("above_expression", "below_expression", "toward_encoder", "toward_expression") for r in b.ENCODERS}
    _, contrasts, trends, _ = size_tables(ctx, scores, [(r, b.PUBLISHED) for r in b.ENCODERS], e1.REPS, names)
    worst, compared = 0.0, 0
    ref = pd.read_csv(e1.E1 / "results/tables/size_contrasts_long.tsv", sep="\t")
    ref = ref[ref.cohort == ctx.cohort].set_index(["axis", "size_label", "representation", "endpoint", "scope"])
    for r in contrasts.itertuples():
        x = ref.loc[(r.axis, r.size_label, r.left, r.endpoint, r.scope)]
        for name in ("estimate", "ci_low", "ci_high"):
            worst = max(worst, abs(float(x[name]) - getattr(r, name)))
            compared += 1
        b.need(x["status"] == r.status, "Status differs from E1")
    ref = pd.read_csv(e1.E1 / "results/tables/size_trend_summary.tsv", sep="\t")
    ref = ref[ref.cohort == ctx.cohort].set_index(["axis", "representation", "endpoint", "scope"])
    for r in trends.itertuples():
        x = ref.loc[(r.axis, r.left, r.endpoint, r.scope)]
        for name in ("difference_smallest", "difference_full", "change_full_minus_smallest", "change_low", "change_high",
                     "slope_per_doubling", "slope_low", "slope_high", "last_step_change"):
            worst = max(worst, abs(float(x[name]) - getattr(r, name)))
            compared += 1
        b.need(x["change_class"] == r.change_class and bool(x["same_status_at_every_size"]) == r.same_status_at_every_size
               and x["status_by_size"] == r.status_by_size, "Trend class differs from E1")
    b.need(worst <= 1e-12, "Self-check against the stored E1 tables failed")
    return dict(cohort=ctx.cohort, values_compared=compared, max_abs_difference=worst)


def readout_map():
    """(family, label, role, key of the new arm, key of the E1 representations)."""
    out = [("lr", "logistic regression", "primary", ("lr", "gate"), ("lr", "gate")),
           ("mlp", "MLP, seed 0", "primary", ("mlp", 0), ("mlp", 0))]
    for kind, arm_key, e1_key, text in (("knn_standardized", "knn-pcstd", "knn-std", "kNN on standardized inputs (new arm: 50 standardized PCs; E1 arms: standardized features)"),
                                        ("knn_conventional", "knn-pcraw", "knn-conv", "kNN on conventional inputs (new arm: 50 PCs not rescaled; encoders: unscaled L2 embedding; published expression: PCA-50 of 1,000 genes)")):
        for k, vote in KNN_VARIANTS:
            role = "primary" if (k, vote) == (e1.KNN_K, "uniform") else "sensitivity"
            out.append((kind, f"{text}, k={k}, {vote} vote", role, (arm_key, k, vote), (e1_key, k, vote)))
    for seed in e1.MLP["seeds"][1:]:
        out.append(("mlp", f"MLP, seed {seed}", "sensitivity", ("mlp", seed), ("mlp", seed)))
    out.append(("mlp", "MLP, mean of per-donor scores over seeds 0-2", "sensitivity", ("mlp", "mean"), ("mlp", "mean")))
    return out


def readout_tables(ctx, scores):
    cohort = ctx.cohort
    for rep in b.SIX:
        scores[rep, ("mlp", "mean")] = {col: np.mean([scores[rep, ("mlp", sd)][col] for sd in e1.MLP["seeds"]], axis=0) for col in s.COLS}
        scores[rep, ("mlp", "mean")]["eligible"] = scores[rep, ("mlp", 0)]["eligible"]
    key_of = lambda rep, arm_key, e1_key: arm_key if rep == b.ARM else e1_key
    values, contrasts, ranks = [], [], []
    for family, text, role, arm_key, e1_key in readout_map():
        vid = "__".join(str(v) for v in arm_key)
        for endpoint, scope, col in ENDPOINTS:
            for rep in b.SIX:
                est = ctx.summarize(scores[rep, key_of(rep, arm_key, e1_key)][col])
                values.append(dict(cohort=cohort, readout=family, variant=vid, variant_description=text, role=role, representation=rep,
                    unit_variant="__".join(str(v) for v in key_of(rep, arm_key, e1_key)), endpoint=endpoint, scope=scope,
                    estimate=est["estimate"], ci_low=est["low"], ci_high=est["high"], test_donors=len(ctx.donors)))
            for left, right in [(r, b.ARM) for r in b.ENCODERS] + [(b.ARM, b.PUBLISHED)]:
                lk, rk = key_of(left, arm_key, e1_key), key_of(right, arm_key, e1_key)
                b.need(np.array_equal(scores[left, lk]["eligible"], scores[right, rk]["eligible"]), "Unpaired support")
                d = scores[left, lk][col] - scores[right, rk][col]
                est = ctx.summarize(d)
                names = ("above_expression", "below_expression") if right == b.ARM else ("above_published", "below_published")
                row = dict(cohort=cohort, readout=family, variant=vid, variant_description=text, role=role, left=left, right=right,
                    contrast=f"{left}_minus_{right}_same_readout", endpoint=endpoint, scope=scope, estimate=est["estimate"],
                    ci_low=est["low"], ci_high=est["high"], status=status3(est["low"], est["high"], names), test_donors=len(ctx.donors))
                if arm_key != ("lr", "gate"):
                    lr = scores[left, ("lr", "gate")][col] - scores[right, ("lr", "gate")][col]
                    e2 = ctx.summarize(d - lr)
                    row.update(minus_same_contrast_under_lr=e2["estimate"], minus_lr_low=e2["low"], minus_lr_high=e2["high"])
                contrasts.append(row)
        order = sorted(b.SIX, key=lambda r: -float(np.nanmean(scores[r, key_of(r, arm_key, e1_key)]["macro_all"])))
        ranks.append(dict(cohort=cohort, readout=family, variant=vid, variant_description=text, role=role, endpoint="equal_donor_macro_recall",
                          scope="all_query", order_high_to_low=" > ".join(order), **{"rank_" + r: order.index(r) + 1 for r in b.SIX}))
    for row in ranks:
        row["same_order_as_logistic_regression"] = row["order_high_to_low"] == ranks[0]["order_high_to_low"]
    return [pd.DataFrame(v) for v in (values, contrasts, ranks)]


def main_numbers(trends, contrasts):
    t = trends[trends.endpoint.eq("equal_donor_macro_recall") & trends.scope.eq("all_query")]
    r = contrasts[contrasts.endpoint.eq("equal_donor_macro_recall") & contrasts.scope.eq("all_query") & contrasts.role.eq("primary")]
    rows = []
    for (cohort, left, right), g in t.groupby(["cohort", "left", "right"], sort=False):
        row = dict(cohort=cohort, left=left, right=right)
        for axis in ("donors", "cells"):
            x = g[g.axis.eq(axis)].iloc[0]
            for name in ("smallest_size", "difference_smallest", "difference_smallest_low", "difference_smallest_high", "status_smallest",
                         "difference_full", "difference_full_low", "difference_full_high", "status_full", "change_full_minus_smallest",
                         "change_low", "change_high", "change_class", "slope_per_doubling", "slope_low", "slope_high",
                         "same_status_at_every_size", "sign_same_at_every_size"):
                row[axis + "__" + name] = x[name]
        for x in r[r.cohort.eq(cohort) & r.left.eq(left) & r.right.eq(right)].itertuples():
            row[x.readout + "__difference"], row[x.readout + "__low"], row[x.readout + "__high"], row[x.readout + "__status"] = x.estimate, x.ci_low, x.ci_high, x.status
        rows.append(row)
    return pd.DataFrame(rows)


def main(output, only=None):
    out = b.owned(output)
    out.mkdir(parents=True, exist_ok=False)
    tables, cohorts, checks = {}, [], []
    names = {(r, b.ARM): ("above_expression", "below_expression", "toward_encoder", "toward_expression") for r in b.ENCODERS}
    names[b.ARM, b.PUBLISHED] = ("above_published", "below_published", "toward_new_arm", "toward_published")
    pairs = [(r, b.ARM) for r in b.ENCODERS] + [(b.ARM, b.PUBLISHED)]
    for cohort in ([only] if only else b.COHORT_ORDER):
        protocol_sha = b.protocol_sha(cohort)
        gate = b.gate_dir(cohort) / "GATE.json"
        if not gate.exists() or b.read(gate)["status"] != "PASS":
            print("skipping", cohort, "(no gate PASS)", flush=True)
            continue
        cohorts.append(cohort)
        ctx = s.Context(cohort, e1.load_assignments(cohort))
        scores, _, e1_inventory, _ = es.collect(ctx)                  # stored E1 units of the five E1 representations
        if cohort != "synth":
            checks.append(selfcheck(ctx, scores))
        arm_scores, inventory = collect_arm(ctx)
        scores.update(arm_scores)
        parts = dict(fit_inventory=inventory)
        parts["size_curves_long"], parts["size_contrasts_long"], parts["size_trend_summary"], parts["size_rank_order"] = size_tables(ctx, scores, pairs, b.SIX, names)
        lr_inv = inventory[inventory.readout.eq("lr")]
        meta = lr_inv.assign(size_label=lr_inv.size_label.astype(str)).groupby(["axis", "size_label"]).agg(
            mean_train_donors=("train_donors", "mean"), mean_train_cells=("train_cells", "mean"), n_fits=("unit", "size"),
            n_nonconverged_fits=("converged", lambda v: int((v.astype(str) != "True").sum())),
            mean_iterations=("iterations", lambda v: float(v.astype(float).mean())),
            mean_pca_explained_variance=("pca_explained_variance_ratio_sum", "mean"),
            supported_fraction=("unsupported_query_cells", lambda v: float(1 - v.sum() / lr_inv.loc[v.index, "query_cells"].sum()))).reset_index()
        meta.insert(0, "cohort", cohort)
        parts["size_meta_new_arm"] = meta
        parts["readout_long"], parts["readout_contrasts_long"], parts["readout_rank_order"] = readout_tables(ctx, scores)
        rows = []
        for (rep, key), v in arm_scores.items():
            for i, donor in enumerate(ctx.donors):
                rows.append(dict(cohort=cohort, representation=rep, variant="__".join(str(x) for x in key), donor_id=donor,
                    donor_fold=ctx.fold_of_donor[i], query_cells=len(ctx.rows[i]), supported_cells=int(v["supported"][i]),
                    macro_recall_all_query=v["macro_all"][i], accuracy_all_query=v["acc_all"][i],
                    macro_recall_closed_set=v["macro_closed"][i], accuracy_closed_set=v["acc_closed"][i]))
        parts["per_donor_scores_long"] = pd.DataFrame(rows)
        for name, frame in parts.items():
            tables.setdefault(name, []).append(frame)
        print("scored", cohort, flush=True)
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in tables.items()}
    tables["MAIN_NUMBERS"] = main_numbers(tables["size_trend_summary"], tables["readout_contrasts_long"])
    for name, frame in tables.items():
        frame.to_csv(out / (name + ".tsv"), sep="\t", index=False, na_rep="NA")
    b.write_new(out / "COMPLETE.json", dict(utc=b.now(), status="SCORED", cohorts=cohorts, protocol_sha256=protocol_sha,
        selfcheck_against_stored_e1_tables=checks, bootstrap="stored donor-multinomial draws of each cohort (5,000), as E1",
        code_sha256={n: b.sha(b.HERE / n) for n in ("e1b_score.py", "e1b_common.py")},
        outputs={p.name: b.sha(p) for p in sorted(out.iterdir())}))
    print((out / "COMPLETE.json").read_text())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

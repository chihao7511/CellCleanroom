"""G1 scoring of stored predictions (no fitting). Predictions are fixed; intervals resample the query donors.

  05_score.py                 scores results/fits -> results/tables   (refuses unless all fits are complete)
  05_score.py selftest        seeded random predictions -> results/selftest_random/tables (numbers are meaningless)

Endpoints (definitions of B2's 05_score.py):
  donor_equal_accuracy  mean over the query donors of the within-donor accuracy
  macro_recall          unweighted mean over the 8 labels of the pooled per-label recall (all query cells pooled)
Intervals: 5,000 resamples of the query donors with replacement, numpy.random.default_rng(20261129).integers(0, n, (5000, n))
over the sorted donor IDs, one draw matrix shared by every statistic; percentile limits (2.5 %, 97.5 %), linear interpolation.
In a draw, donor-equal accuracy is the mean of the drawn donors' accuracies and macro recall is recomputed from the drawn
donors' pooled per-label counts (labels without a drawn cell are left out of that draw's mean; counted and reported).
"""
import itertools
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g

LABELS = sorted(g.L8)
ENDPOINTS = ("donor_equal_accuracy", "macro_recall")
ARM_ROLE = {**{a: "primary" for a in g.SIX}, g.B2_ARM: "consistency_check", **{a: "secondary_S1" for a in g.SENS_ARMS}}
ARM_NAME = {"expr_P": "Expression P (1,000 genes)", "expr_S": "Expression S (5,000 genes, 50 PCs)", "geneformer": "Geneformer", "scgpt": "scGPT",
            "uce4": "UCE 4-layer", "uce33": "UCE 33-layer", g.B2_ARM: "Expression, B2 recipe", "expr_P_fullobjquery": "Expression P, query counts from the full object",
            "expr_S_fullobjquery": "Expression S, query counts from the full object"}
Q = lambda v: np.quantile(v, [0.025, 0.975], method="linear")


def status(lo, hi):
    return "above" if lo > 0 else ("below" if hi < 0 else "includes_0")


def load_predictions(fits):
    pred, inventory = {}, []
    for arm in g.SIX + (g.B2_ARM,):
        for comp in g.COMPOSITIONS:
            for ref in g.REFERENCES:
                marker = g.read(fits / arm / f"{comp}__{ref}.json")
                npz = fits / arm / f"{comp}__{ref}.npz"
                g.need(g.sha(npz) == marker["npz_sha256"], "Fit array changed: " + str(npz))
                z = np.load(npz, allow_pickle=False)
                pred[(arm, comp, ref)] = z["pred"].astype(np.int64)
                if arm in g.EXPRESSION_ARMS:
                    pred[(arm + "_fullobjquery", comp, ref)] = z["pred_fullobjquery"].astype(np.int64)
                inventory.append(dict(arm=arm, role=ARM_ROLE[arm], composition=comp, reference=ref, label_origin=g.LABEL_ORIGIN[ref],
                    train_cells=marker.get("train_cells"), features=marker.get("features"), iterations=marker.get("iterations"), converged=marker.get("converged"),
                    threads=marker.get("threads"), cpus=",".join(map(str, marker.get("cpus", []))), fit_predict_seconds=marker.get("fit_predict_seconds", marker.get("seconds")),
                    feature_seconds=marker.get("feature_seconds"), finished_utc=marker.get("finished_utc"),
                    training_label_counts=json.dumps(marker.get("training_label_counts", {}), sort_keys=True),
                    training_ids_sha256=marker.get("training_ids_sha256"), query_ids_sha256=marker.get("query_ids_sha256"),
                    training_features_sha256=marker.get("training_features_sha256"), coef_sha256=marker.get("coef_sha256"), pred_sha256=marker.get("pred_sha256"),
                    npz_sha256=marker["npz_sha256"], protocol_sha256=marker.get("protocol_sha256")))
    return pred, inventory


def score(pred, query, out, inventory, meta):
    out.mkdir(parents=True, exist_ok=False)
    donors = sorted(query.donor_id.unique())
    nd = len(donors)
    di = pd.Series(np.arange(nd), index=donors).loc[query.donor_id].to_numpy()
    yi = pd.Series(np.arange(8), index=LABELS).loc[query.label].to_numpy()
    rng = np.random.default_rng(g.BOOT_SEED)
    draws = rng.integers(0, nd, size=(g.N_DRAWS, nd))
    W = np.zeros((g.N_DRAWS, nd))
    np.add.at(W, (np.repeat(np.arange(g.N_DRAWS), nd), draws.ravel()), 1.0)
    S = np.zeros((nd, 8))
    np.add.at(S, (di, yi), 1.0)
    Sb = W @ S
    point, boot, rows_s, rows_d = {}, {}, [], []
    arms = [a for a in ARM_ROLE if any(k[0] == a for k in pred)]
    for arm in arms:
        for comp in g.COMPOSITIONS:
            for ref in g.REFERENCES:
                p = pred[(arm, comp, ref)]
                g.need(len(p) == len(query) and p.min() >= 0 and p.max() < 8, "Prediction codes")
                correct = (p == yi).astype(float)
                C = np.zeros((nd, 8))
                np.add.at(C, (di, yi), correct)
                acc_d = C.sum(1) / S.sum(1)
                recall = C.sum(0) / S.sum(0)
                Cb = W @ C
                with np.errstate(invalid="ignore", divide="ignore"):
                    mr_b = np.nanmean(np.where(Sb > 0, Cb / Sb, np.nan), axis=1)
                key = (arm, comp, ref)
                point[key] = dict(donor_equal_accuracy=float(acc_d.mean()), macro_recall=float(recall.mean()))
                boot[key] = dict(donor_equal_accuracy=W @ acc_d / nd, macro_recall=mr_b)
                base = dict(arm=arm, arm_name=ARM_NAME[arm], role=ARM_ROLE[arm], composition=comp, reference=ref, label_origin=g.LABEL_ORIGIN[ref], cells=len(query), donors=nd)
                for e in ENDPOINTS:
                    lo, hi = Q(boot[key][e])
                    rows_s.append(dict(base, endpoint=e, label="", value=point[key][e], ci95_low=lo, ci95_high=hi))
                rows_s.append(dict(base, endpoint="pooled_accuracy", label="", value=float(correct.mean()), ci95_low="", ci95_high=""))
                for j, l in enumerate(LABELS):
                    rows_s.append(dict(base, endpoint="per_label_recall", label=l, value=float(recall[j]), ci95_low="", ci95_high=""))
                    rows_s.append(dict(base, endpoint="per_label_predicted_cells", label=l, value=int((p == j).sum()), ci95_low="", ci95_high=""))
                for d in range(nd):
                    rows_d.append(dict(arm=arm, role=ARM_ROLE[arm], composition=comp, reference=ref, query_donor=donors[d], cells=int(S[d].sum()), correct=int(C[d].sum()),
                        accuracy=float(acc_d[d]), **{"support__" + l: int(S[d, j]) for j, l in enumerate(LABELS)}, **{"correct__" + l: int(C[d, j]) for j, l in enumerate(LABELS)}))

    def diff(k1, k2, e):
        lo, hi = Q(boot[k1][e] - boot[k2][e])
        return point[k1][e] - point[k2][e], lo, hi

    # ---- contrasts: encoder minus expression arm --------------------------------------------------------------------
    rows_c, con = [], {}
    for expr in g.EXPRESSION_ARMS:
        for enc in g.ENCODER_ARMS:
            for comp in g.COMPOSITIONS:
                for ref in g.REFERENCES:
                    for e in ENDPOINTS:
                        d, lo, hi = diff((enc, comp, ref), (expr, comp, ref), e)
                        con[(enc, expr, comp, ref, e)] = dict(d=d, lo=lo, hi=hi, status=status(lo, hi), b=boot[(enc, comp, ref)][e] - boot[(expr, comp, ref)][e])
                        rows_c.append(dict(contrast="encoder_minus_expression", role="primary", arm_a=enc, arm_b=expr, composition=comp, reference=ref, label_origin=g.LABEL_ORIGIN[ref],
                            endpoint=e, value_a=point[(enc, comp, ref)][e], value_b=point[(expr, comp, ref)][e], difference=d, ci95_low=lo, ci95_high=hi, status=status(lo, hi)))
    for comp in g.COMPOSITIONS:                                   # descriptive: the two expression arms; consistency arm; S1
        for ref in g.REFERENCES:
            for e in ENDPOINTS:
                extra = [("expr_S", "expr_P", "expression_S_minus_P", "descriptive"), (g.B2_ARM, "expr_P", "B2recipe_minus_P", "consistency_check")]
                extra += [(a + "_fullobjquery", a, "S1_fullobject_query_minus_core_query", "secondary_S1") for a in g.EXPRESSION_ARMS]
                for a, b, name, role in extra:
                    if (a, comp, ref) in point and (b, comp, ref) in point:
                        d, lo, hi = diff((a, comp, ref), (b, comp, ref), e)
                        rows_c.append(dict(contrast=name, role=role, arm_a=a, arm_b=b, composition=comp, reference=ref, label_origin=g.LABEL_ORIGIN[ref], endpoint=e,
                            value_a=point[(a, comp, ref)][e], value_b=point[(b, comp, ref)][e], difference=d, ci95_low=lo, ci95_high=hi, status=status(lo, hi)))

    # ---- summary 2: direction changes between references, pair by pair ----------------------------------------------
    rows_x, main = [], []
    for expr in g.EXPRESSION_ARMS:
        for enc in g.ENCODER_ARMS:
            for comp in g.COMPOSITIONS:
                for e in ENDPOINTS:
                    cs = {ref: con[(enc, expr, comp, ref, e)] for ref in g.REFERENCES}
                    counts = {s: sum(c["status"] == s for c in cs.values()) for s in ("above", "includes_0", "below")}
                    main.append(dict(summary="1_status_counts", arm_a=enc, arm_b=expr, composition=comp, endpoint=e, value=json.dumps(counts, sort_keys=True),
                        detail="; ".join(f"{r}: {cs[r]['d']:+.4f} ({cs[r]['lo']:+.4f}, {cs[r]['hi']:+.4f}) {cs[r]['status']}" for r in g.REFERENCES)))
                    n_point, n_strong = 0, 0
                    for A, B in itertools.combinations(g.REFERENCES, 2):
                        a, b = cs[A], cs[B]
                        opposite = bool(np.sign(a["d"]) * np.sign(b["d"]) < 0)
                        strong = bool(opposite and a["status"] != "includes_0" and b["status"] != "includes_0")
                        lo, hi = Q(a["b"] - b["b"])
                        n_point += opposite
                        n_strong += strong
                        rows_x.append(dict(encoder=enc, expression_arm=expr, composition=comp, endpoint=e, reference_A=A, reference_B=B,
                            difference_A=a["d"], ci95_low_A=a["lo"], ci95_high_A=a["hi"], status_A=a["status"],
                            difference_B=b["d"], ci95_low_B=b["lo"], ci95_high_B=b["hi"], status_B=b["status"],
                            opposite_sign_point_estimates=opposite, direction_change_both_intervals_exclude_0=strong,
                            difference_A_minus_B=a["d"] - b["d"], dod_ci95_low=lo, dod_ci95_high=hi, dod_status=status(lo, hi)))
                    main.append(dict(summary="2_direction_changes", arm_a=enc, arm_b=expr, composition=comp, endpoint=e, value=n_strong,
                        detail=f"reference pairs with opposite signs and both intervals excluding 0: {n_strong} of 10; opposite point estimates: {n_point} of 10"))

    # ---- summary 3: rank orders and Kendall distances ----------------------------------------------------------------
    rows_r = []
    pairs6 = list(itertools.combinations(g.SIX, 2))
    for comp in g.COMPOSITIONS:
        for e in ENDPOINTS:
            orders, sign, strong_sign = {}, {}, {}
            for ref in g.REFERENCES:
                v = np.array([point[(a, comp, ref)][e] for a in g.SIX])
                order = np.argsort(-v, kind="stable")
                rank = np.empty(6, dtype=int)
                rank[order] = np.arange(1, 7)
                orders[ref] = " > ".join(g.SIX[i] for i in order)
                for i, a in enumerate(g.SIX):
                    rows_r.append(dict(record="rank", composition=comp, endpoint=e, reference=ref, reference_B="", arm=a, rank=int(rank[i]), value=float(v[i]), detail=orders[ref]))
                for a, b in pairs6:
                    d, lo, hi = diff((a, comp, ref), (b, comp, ref), e)
                    sign[(ref, a, b)] = np.sign(d)
                    strong_sign[(ref, a, b)] = np.sign(d) if (lo > 0 or hi < 0) else 0
            total, total_strong, worst = 0, 0, 0
            for A, B in itertools.combinations(g.REFERENCES, 2):
                disc = [(a, b) for a, b in pairs6 if sign[(A, a, b)] * sign[(B, a, b)] < 0]
                strong = [(a, b) for a, b in pairs6 if strong_sign[(A, a, b)] * strong_sign[(B, a, b)] < 0]
                total += len(disc); total_strong += len(strong); worst = max(worst, len(disc))
                rows_r.append(dict(record="kendall_distance", composition=comp, endpoint=e, reference=A, reference_B=B, arm="", rank="", value=len(disc),
                    detail=f"of 15 pairs of representations; {len(strong)} with both intervals excluding 0 under both references; discordant: "
                           + "; ".join(f"{a}|{b}" for a, b in disc) + (" ; robust: " + "; ".join(f"{a}|{b}" for a, b in strong) if strong else "")))
                rows_r.append(dict(record="kendall_distance_robust", composition=comp, endpoint=e, reference=A, reference_B=B, arm="", rank="", value=len(strong), detail=""))
            robust_pairs = [f"{a}|{b}" for a, b in pairs6 if {strong_sign[(r, a, b)] for r in g.REFERENCES} >= {1.0, -1.0}]
            main.append(dict(summary="3_rank_order", arm_a="", arm_b="", composition=comp, endpoint=e, value=total,
                detail=f"sum of Kendall distances over the 10 reference pairs (max 150); largest single distance {worst} of 15; distinct orders among the 5 references: {len(set(orders.values()))}; "
                       f"robust discordances summed: {total_strong}; pairs of representations ordered in both directions with intervals excluding 0: {len(robust_pairs)} ({'; '.join(robust_pairs)})"))
            top = {ref: orders[ref].split(" > ")[0] for ref in g.REFERENCES}
            main.append(dict(summary="3_top_representation", arm_a="", arm_b="", composition=comp, endpoint=e, value=len(set(top.values())),
                             detail="; ".join(f"{r}: {orders[r]}" for r in g.REFERENCES)))

    # ---- summary 4: spread across references -------------------------------------------------------------------------
    rows_p = []
    for comp in g.COMPOSITIONS:
        for e in ENDPOINTS:
            for arm in arms:
                v = np.array([point[(arm, comp, r)][e] for r in g.REFERENCES])
                bm = np.stack([boot[(arm, comp, r)][e] for r in g.REFERENCES])
                lo, hi = Q(bm.max(0) - bm.min(0))
                rows_p.append(dict(quantity="score", role=ARM_ROLE[arm], arm_a=arm, arm_b="", composition=comp, endpoint=e, spread_max_minus_min=float(v.max() - v.min()), ci95_low=lo, ci95_high=hi,
                    max_reference=g.REFERENCES[int(v.argmax())], max_value=float(v.max()), min_reference=g.REFERENCES[int(v.argmin())], min_value=float(v.min()), mean=float(v.mean())))
            for expr in g.EXPRESSION_ARMS:
                for enc in g.ENCODER_ARMS:
                    v = np.array([con[(enc, expr, comp, r, e)]["d"] for r in g.REFERENCES])
                    bm = np.stack([con[(enc, expr, comp, r, e)]["b"] for r in g.REFERENCES])
                    lo, hi = Q(bm.max(0) - bm.min(0))
                    rows_p.append(dict(quantity="encoder_minus_expression", role="primary", arm_a=enc, arm_b=expr, composition=comp, endpoint=e, spread_max_minus_min=float(v.max() - v.min()),
                        ci95_low=lo, ci95_high=hi, max_reference=g.REFERENCES[int(v.argmax())], max_value=float(v.max()), min_reference=g.REFERENCES[int(v.argmin())], min_value=float(v.min()), mean=float(v.mean())))
                    main.append(dict(summary="4_spread_of_contrast", arm_a=enc, arm_b=expr, composition=comp, endpoint=e, value=float(v.max() - v.min()),
                        detail=f"interval ({lo:.4f}, {hi:.4f}); max {g.REFERENCES[int(v.argmax())]} {v.max():+.4f}; min {g.REFERENCES[int(v.argmin())]} {v.min():+.4f}"))
    for r in rows_p:
        if r["quantity"] == "score" and r["role"] == "primary":
            main.append(dict(summary="4_spread_of_score", arm_a=r["arm_a"], arm_b="", composition=r["composition"], endpoint=r["endpoint"], value=r["spread_max_minus_min"],
                detail=f"interval ({r['ci95_low']:.4f}, {r['ci95_high']:.4f}); max {r['max_reference']} {r['max_value']:.4f}; min {r['min_reference']} {r['min_value']:.4f}"))
    for e in ENDPOINTS:                                             # totals over encoders, for the plain statement
        for expr in g.EXPRESSION_ARMS:
            sub = [r for r in rows_x if r["endpoint"] == e and r["expression_arm"] == expr]
            main.append(dict(summary="2_direction_changes_total", arm_a="all four encoders", arm_b=expr, composition="native+matched", endpoint=e,
                value=int(sum(r["direction_change_both_intervals_exclude_0"] for r in sub)),
                detail=f"of {len(sub)} encoder x composition x reference-pair comparisons; opposite point estimates: {int(sum(r['opposite_sign_point_estimates'] for r in sub))}; "
                       f"difference between the two references' contrasts with interval excluding 0: {int(sum(r['dod_status'] != 'includes_0' for r in sub))}"))
    main.insert(0, dict(summary="0_query", arm_a="", arm_b="", composition="", endpoint="", value=len(query),
        detail=f"{nd} donors; labels " + json.dumps(query.label.value_counts().reindex(LABELS).astype(int).to_dict()) + f"; bootstrap draws {g.N_DRAWS}, seed {g.BOOT_SEED}; "
               f"draws in which a label had no cell: {int((Sb == 0).any(axis=1).sum())}"))

    def tsv(rows, name):
        pd.DataFrame(rows).to_csv(out / name, sep="\t", index=False, float_format="%.10g")
    tsv(rows_s, "scores_long.tsv"); tsv(rows_c, "contrasts_long.tsv"); tsv(rows_x, "direction_changes.tsv"); tsv(rows_r, "rank_orders.tsv")
    tsv(rows_p, "spread.tsv"); tsv(rows_d, "per_donor_scores.tsv"); tsv(inventory, "fit_inventory.tsv"); tsv(main, "MAIN_NUMBERS.tsv")
    g.write_new(out / "COMPLETE.json", dict(utc=g.now(), **meta, cells=len(query), donors=nd, labels=LABELS, scored_units=len(point),
        bootstrap=dict(draws=g.N_DRAWS, seed=g.BOOT_SEED, unit="query donor", generator="numpy.random.default_rng(seed).integers(0, n_donors, (draws, n_donors)) over sorted donor IDs",
                       quantile="percentile 2.5/97.5, linear", draws_with_a_label_absent=int((Sb == 0).any(axis=1).sum())),
        not_converged=[f"{r['arm']}|{r['composition']}|{r['reference']}" for r in inventory if r["converged"] is False],
        outputs={p.name: g.sha(p) for p in sorted(out.iterdir()) if p.is_file()}, code_sha256=g.sha(__file__)))
    print("scored units:", len(point))


def main():
    query = pd.read_csv(g.G1 / "data/query/query_cells.csv", dtype=str)
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        rng = np.random.default_rng(7)
        yi = pd.Series(np.arange(8), index=LABELS).loc[query.label].to_numpy()
        pred = {}
        for i, arm in enumerate(g.SIX + (g.B2_ARM,) + g.SENS_ARMS):
            for comp in g.COMPOSITIONS:
                for ref in g.REFERENCES:
                    keep = rng.random(len(query)) < rng.uniform(0.3, 0.9)      # arbitrary hit rate; labels never inspected beyond this draw
                    pred[(arm, comp, ref)] = np.where(keep, yi, rng.integers(0, 8, len(query)))
                    if arm in g.SIX:                                         # stored so that 06_replay_check.py can be exercised too
                        folder = g.owned(g.G1 / "results/selftest_random/fits" / arm)
                        folder.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(folder / f"{comp}__{ref}.npz", pred=pred[(arm, comp, ref)].astype(np.int8))
        score(pred, query, g.owned(g.G1 / "results/selftest_random/tables"), [dict(arm="selftest", converged=True)],
              dict(status="SELFTEST_RANDOM_PREDICTIONS_NUMBERS_ARE_MEANINGLESS", fits_used=0))
        return
    protocol = g.protocol_sha()
    g.need((g.G1 / "results/fits/COMPLETE.json").exists(), "Fits are not complete")
    pred, inventory = load_predictions(g.G1 / "results/fits")
    g.need(all(r["protocol_sha256"] == protocol for r in inventory), "A fit was made under a different protocol hash")
    g.need(all(r["query_ids_sha256"] in (None, g.ordered_digest(query.cell_id)) for r in inventory), "Query order differs between fits and scoring")
    score(pred, query, g.owned(g.G1 / "results/tables"), inventory, dict(status="SCORED", protocol_sha256=protocol))


if __name__ == "__main__":
    main()

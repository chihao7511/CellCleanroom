"""Metrics, bootstrap CIs, threshold sweep, ROC, strata (protocol A-v1, section 7). Reads pair_scores.tsv.gz."""
import csv, gzip, json, math, random, sys
from collections import Counter, defaultdict
from common import *

BUILT = DATA / "built"
RANK = {"exact": 3, "likely": 2, "possible": 1}
MODELS = ("UCE33L", "scCello", "GeneformerV1")


def wilson(k, n):
    if n == 0:
        return ("", "")
    z = 1.959963984540054
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - half), 4), round(min(1.0, c + half), 4))


def pct(values, q):
    values = sorted(values)
    if not values:
        return ""
    pos = q * (len(values) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return round(values[lo] + (values[hi] - values[lo]) * (pos - lo), 4)


def auc(pos, neg):
    """Mann-Whitney P(s_pos > s_neg) + 0.5 P(tie)."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i, n = 0.0, 0, len(allv)
    while i < n:
        j = i
        while j < n and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + 1 + j) / 2.0
        rank_sum += avg * sum(lab for _, lab in allv[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def boot(pos, neg, stat, seed=SEED, n=N_BOOT):
    """Stratified family-level bootstrap; returns list of statistic dicts."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        p = [pos[rng.randrange(len(pos))] for _ in pos] if pos else []
        q = [neg[rng.randrange(len(neg))] for _ in neg] if neg else []
        out.append(stat(p, q))
    return out


def main():
    truth = {r["family_id"]: r for r in read_tsv(RESULTS / "truth_table.tsv")}
    qmap = {r["record_id"]: r for r in read_tsv(BUILT / "query_map.tsv")}
    dunit = {r["record_id"]: r["unit_id"] for r in read_tsv(BUILT / "disclosure_map.tsv")}
    cites = {r["citation_id"]: r for r in read_tsv(RESULTS / "geneformer_citation_truth.tsv")}

    # ---------- per-query aggregation
    agg = {}
    n_pairs = 0
    name_field_pairs = Counter()
    with gzip.open(RESULTS / "pair_scores.tsv.gz", "rt", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            n_pairs += 1
            key = (r["model"], r["condition"], r["view"], r["query_id"])
            a = agg.setdefault(key, {"unit": r["query_unit"], "n_records": 0, "s": 0.0, "any_exact": False,
                                     "tiers_av": Counter(), "tiers_ms": Counter(), "best_av": [], "best_ms": [],
                                     "top": None})
            a["n_records"] += 1
            score = float(r["fuzzy_score_unrounded"]); spec = r["specific_evidence"] == "1"
            a["tiers_av"][r["tier_ids_available"]] += 1; a["tiers_ms"][r["tier_ids_masked"]] += 1
            if "dataset_name" in r["fuzzy_fields"].split(";"):
                name_field_pairs[(r["model"], r["condition"], r["view"])] += 1
            if spec and score > a["s"]:
                a["s"] = score
            if r["tier_ids_available"] == "exact":
                a["any_exact"] = True
            if a["top"] is None or score > a["top"][0]:
                a["top"] = (score, r["disclosure_id"], r["fuzzy_fields"])
            for setting, tier in (("best_av", r["tier_ids_available"]), ("best_ms", r["tier_ids_masked"])):
                rk = RANK.get(tier, 0)
                if rk:
                    a[setting].append((rk, 1.0 if tier == "exact" else score, r["disclosure_id"]))

    def label_of(model, unit):
        if unit.startswith("GC"):
            return "POSITIVE" if model == "GeneformerV1" else None
        return truth[unit][f"{model}_label"]

    qrows = []
    for (model, cond, view, qid), a in sorted(agg.items()):
        unit = a["unit"]; row = {"model": model, "condition": cond, "view": view, "query_id": qid, "unit_id": unit,
                                 "label": label_of(model, unit), "n_disclosure_records": a["n_records"]}
        if not unit.startswith("GC"):
            t = truth[unit]
            row.update({"label_broad_rule": t[f"{model}_label_broad_rule"], "reasons": t[f"{model}_reasons"],
                        "stratum": t[f"{model}_stratum"], "doi": t["doi"]})
        else:
            row.update({"label_broad_rule": "POSITIVE", "reasons": "", "stratum": "", "doi": cites[unit]["resolved_doi"]})
        for setting, tag in (("best_av", "ids_available"), ("best_ms", "ids_masked")):
            best = max(a[setting]) if a[setting] else None
            tier = {3: "exact", 2: "likely", 1: "possible"}[best[0]] if best else "none"
            top = [d for rk, sc, d in a[setting] if best and rk == best[0] and sc == best[1]]
            row[f"tier_{tag}"] = tier
            row[f"concordant_{tag}"] = int(any(dunit.get(d) == unit for d in top)) if best else 0
            row[f"n_top_records_{tag}"] = len(top)
        row["score_ids_masked"] = repr(a["s"])
        row["score_ids_available"] = repr(1.0 if a["any_exact"] else a["s"])
        row["n_exact_pairs"] = a["tiers_av"]["exact"]; row["n_likely_pairs_masked"] = a["tiers_ms"]["likely"]
        row["n_possible_pairs_masked"] = a["tiers_ms"]["possible"]
        row["top_fuzzy_record"], row["top_fuzzy_score"], row["top_fuzzy_fields"] = a["top"][1], repr(a["top"][0]), a["top"][2]
        qrows.append(row)
    write_tsv(RESULTS / "query_calls.tsv", qrows)

    # ---------- denominators (families with / without a view)
    have = defaultdict(set)
    for r in qrows:
        have[(r["model"], r["view"])].add(r["unit_id"])
    units = {}
    for M in MODELS:
        u = {fid: t[f"{M}_label"] for fid, t in truth.items()}
        ub = {fid: t[f"{M}_label_broad_rule"] for fid, t in truth.items()}
        if M == "GeneformerV1":
            for cid, c in cites.items():
                u[cid] = ub[cid] = c["label"]
        units[M] = (u, ub)

    configs = sorted({(r["model"], r["view"], r["condition"]) for r in qrows})
    by_cfg = defaultdict(list)
    for r in qrows:
        by_cfg[(r["model"], r["view"], r["condition"])].append(r)

    metrics, sweep, rocpts, aucs, strata, ambig, dist = [], [], [], [], [], [], []
    for model, view, cond in configs:
        rows = by_cfg[(model, view, cond)]
        for rule, lab_key, lab_idx in (("primary", "label", 0), ("broad", "label_broad_rule", 1)):
            pos = [r for r in rows if r[lab_key] == "POSITIVE"]
            neg = [r for r in rows if r[lab_key] == "STRICT_NEGATIVE"]
            labs = units[model][lab_idx]
            n_pos_all = sum(v == "POSITIVE" for v in labs.values()); n_neg_all = sum(v == "STRICT_NEGATIVE" for v in labs.values())
            for ids in ("ids_available", "ids_masked"):
                for op, ok in (("possible_or_better", {"exact", "likely", "possible"}), ("likely_or_better", {"exact", "likely"})):
                    P = [int(r[f"tier_{ids}"] in ok) for r in pos]; N = [int(r[f"tier_{ids}"] in ok) for r in neg]
                    C = [int(r[f"tier_{ids}"] in ok and r[f"concordant_{ids}"]) for r in pos]
                    tp, fp = sum(P), sum(N); fn, tn = len(P) - tp, len(N) - fp
                    def stat(p, q):
                        a, b = sum(p), sum(q)
                        return (a / len(p) if p else None, b / len(q) if q else None, a / (a + b) if a + b else None)
                    bs = boot(P, N, stat)
                    ci = lambda i: (pct([b[i] for b in bs if b[i] is not None], .025), pct([b[i] for b in bs if b[i] is not None], .975))
                    sens_ci, fpr_ci, ppv_ci = ci(0), ci(1), ci(2)
                    metrics.append({
                        "model": model, "view": view, "disclosure_condition": cond, "identifier_setting": ids,
                        "operating_point": op, "integrative_rule": rule,
                        "n_positive_families_total": n_pos_all, "n_positive_with_view": len(P), "n_positive_missing_view": n_pos_all - len(P),
                        "n_strict_negative_families_total": n_neg_all, "n_negative_with_view": len(N), "n_negative_missing_view": n_neg_all - len(N),
                        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                        "sensitivity": round(tp / len(P), 4) if P else "", "sens_boot_lo": sens_ci[0], "sens_boot_hi": sens_ci[1],
                        "sens_wilson_lo": wilson(tp, len(P))[0], "sens_wilson_hi": wilson(tp, len(P))[1],
                        "specificity": round(tn / len(N), 4) if N else "",
                        "spec_boot_lo": round(1 - fpr_ci[1], 4) if fpr_ci[1] != "" else "", "spec_boot_hi": round(1 - fpr_ci[0], 4) if fpr_ci[0] != "" else "",
                        "spec_wilson_lo": wilson(tn, len(N))[0], "spec_wilson_hi": wilson(tn, len(N))[1],
                        "false_positive_rate": round(fp / len(N), 4) if N else "", "fpr_boot_lo": fpr_ci[0], "fpr_boot_hi": fpr_ci[1],
                        "PPV_at_design_prevalence": round(tp / (tp + fp), 4) if tp + fp else "", "ppv_boot_lo": ppv_ci[0], "ppv_boot_hi": ppv_ci[1],
                        "TP_target_concordant": sum(C),
                        "sensitivity_target_concordant": round(sum(C) / len(P), 4) if P else "",
                        "bootstrap": f"stratified family-level, {N_BOOT} resamples, seed {SEED}"})
            if rule != "primary":
                continue
            # ---- continuous score: distributions, ROC, AUC, sweep (primary rule only)
            for ids in ("ids_available", "ids_masked"):
                sp = [float(r[f"score_{ids}"]) for r in pos]; sn = [float(r[f"score_{ids}"]) for r in neg]
                ex_p = [r[f"tier_{ids}"] == "exact" for r in pos]; ex_n = [r[f"tier_{ids}"] == "exact" for r in neg]
                a = auc(sp, sn)
                if a is not None:
                    bs = boot(sp, sn, lambda p, q: auc(p, q))
                    aucs.append({"model": model, "view": view, "disclosure_condition": cond, "identifier_setting": ids,
                                 "n_pos": len(sp), "n_neg": len(sn), "AUC": round(a, 4), "auc_boot_lo": pct(bs, .025), "auc_boot_hi": pct(bs, .975),
                                 "pos_score_median": pct(sp, .5), "pos_score_q25": pct(sp, .25), "pos_score_q75": pct(sp, .75), "pos_score_max": max(sp),
                                 "neg_score_median": pct(sn, .5), "neg_score_q25": pct(sn, .25), "neg_score_q75": pct(sn, .75), "neg_score_max": max(sn),
                                 "pos_n_zero": sum(v == 0 for v in sp), "neg_n_zero": sum(v == 0 for v in sn)})
                    for thr in sorted(set(sp + sn + [0.0, 1.01])):
                        rocpts.append({"model": model, "view": view, "disclosure_condition": cond, "identifier_setting": ids,
                                       "threshold_score_ge": round(thr, 6), "TPR": round(sum(v >= thr for v in sp) / len(sp), 4),
                                       "FPR": round(sum(v >= thr for v in sn) / len(sn), 4)})
                for pthr in POSSIBLE_GRID:
                    for lthr in LIKELY_GRID:
                        if not pthr < lthr:
                            continue
                        call = lambda v, e, t: [int(x >= t or y) for x, y in zip(v, e)]
                        pp, pn, lp, ln = call(sp, ex_p, pthr), call(sn, ex_n, pthr), call(sp, ex_p, lthr), call(sn, ex_n, lthr)
                        if (pthr, lthr) == (0.52, 0.78):   # equivalence with compare_records tiers (protocol section 7)
                            for vec, rs, okset in ((pp, pos, {"exact", "likely", "possible"}), (pn, neg, {"exact", "likely", "possible"}),
                                                   (lp, pos, {"exact", "likely"}), (ln, neg, {"exact", "likely"})):
                                assert vec == [int(r[f"tier_{ids}"] in okset) for r in rs], (model, view, cond, ids)
                        sweep.append({"model": model, "view": view, "disclosure_condition": cond, "identifier_setting": ids,
                                      "possible_threshold": pthr, "likely_threshold": lthr, "is_original_setting": int((pthr, lthr) == (0.52, 0.78)),
                                      "n_pos": len(sp), "n_neg": len(sn),
                                      "sens_possible_or_better": round(sum(pp) / len(pp), 4) if pp else "",
                                      "fpr_possible_or_better": round(sum(pn) / len(pn), 4) if pn else "",
                                      "sens_likely_or_better": round(sum(lp) / len(lp), 4) if lp else "",
                                      "fpr_likely_or_better": round(sum(ln) / len(ln), 4) if ln else ""})
                # hard-negative strata
                for st in sorted({r["stratum"] for r in neg}):
                    sub = [r for r in neg if r["stratum"] == st]
                    for op, ok in (("possible_or_better", {"exact", "likely", "possible"}), ("likely_or_better", {"exact", "likely"})):
                        fp = sum(r[f"tier_{ids}"] in ok for r in sub)
                        strata.append({"model": model, "view": view, "disclosure_condition": cond, "identifier_setting": ids,
                                       "operating_point": op, "negative_stratum": st, "n_negatives": len(sub), "FP": fp,
                                       "false_positive_rate": round(fp / len(sub), 4), "fpr_wilson_lo": wilson(fp, len(sub))[0],
                                       "fpr_wilson_hi": wilson(fp, len(sub))[1],
                                       "max_score": max(float(r[f"score_{ids}"]) for r in sub)})
                # ambiguous families: call rates only
                amb = [r for r in rows if r["label"] == "AMBIGUOUS"]
                groups = defaultdict(list)
                for r in amb:
                    groups["ALL_AMBIGUOUS"].append(r)
                    for reason in r["reasons"].split(";"):
                        groups[reason].append(r)
                    groups["ONLY:" + r["reasons"]].append(r)
                for gname, sub in sorted(groups.items()):
                    c = sum(r[f"tier_{ids}"] in {"exact", "likely", "possible"} for r in sub)
                    ambig.append({"model": model, "view": view, "disclosure_condition": cond, "identifier_setting": ids,
                                  "ambiguous_group": gname, "n_families_with_view": len(sub), "n_called_possible_or_better": c,
                                  "call_rate": round(c / len(sub), 4), "note": "not sensitivity or specificity; truth undefined"})
    write_tsv(RESULTS / "metrics_primary.tsv", metrics)
    write_tsv(RESULTS / "threshold_sweep.tsv", sweep)
    write_tsv(RESULTS / "roc_points.tsv", rocpts)
    write_tsv(RESULTS / "auc_and_score_distributions.tsv", aucs)
    write_tsv(RESULTS / "hard_negative_strata.tsv", strata)
    if ambig:
        write_tsv(RESULTS / "ambiguous_call_rates.tsv", ambig)
    # plot-ready per-query score table (positives, negatives, ambiguous)
    write_tsv(RESULTS / "score_distribution_plot_data.tsv", [
        {k: r[k] for k in ("model", "view", "condition", "unit_id", "label", "label_broad_rule", "stratum",
                           "score_ids_masked", "score_ids_available", "tier_ids_masked", "tier_ids_available")} for r in qrows])
    summary = {"completed_utc": utcnow(), "pairs_read": n_pairs, "queries": len(qrows), "configs": len(configs),
               "sweep_settings": len({(s["possible_threshold"], s["likely_threshold"]) for s in sweep}),
               "pairs_where_dataset_name_contributed": {"/".join(k): v for k, v in name_field_pairs.items()},
               "tier_equivalence_assertion_at_0.52_0.78": "PASSED",
               "outputs": {p.name: sha256_file(p) for p in sorted(RESULTS.glob("*.tsv"))}}
    (RESULTS / "METRICS_COMPLETE.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

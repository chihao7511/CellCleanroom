"""Workstream E2 analysis: design-cell endpoints, factorial effects, encoder comparison, gene restriction,
coverage/retention summaries. Reads only stored predictions; fits nothing. Definitions: PROTOCOL.md section 6.

Output: results/tables/*.tsv (plot-ready long tables), MAIN_NUMBERS.json, COMPLETE.json. An existing tables folder
is moved aside (never deleted, never overwritten).
"""
import itertools
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c
import e2stats as s

NORM_F = {"raw": (0, 0), "cp10k": (1, 0), "log1p_raw": (0, 1), "log1p_cp10k": (1, 1)}     # A library-size scaling, B log1p
SEL_F = {"R1000": (0, 0), "L1000": (1, 0), "R5000": (0, 1), "L5000": (1, 1)}               # C criterion (log-normalised), D size (5,000)
REP_F = {"G": 0, "Ps": 1}                                                                  # R 50 principal components
LETTERS = "ABCDR"
LETTER_NAME = {"A": "library_size_scaling(CP10K vs none)", "B": "log1p(yes vs no)", "C": "selection_criterion(log-normalised vs raw-count variance)",
               "D": "panel_size(5000 vs 1000)", "R": "representation(50 PCs of standardized genes vs standardized genes)"}
GROUP_OF = {"A": "normalization", "B": "normalization", "C": "gene_selection", "D": "gene_selection", "R": "representation"}
CELLS = [(n, sl, r) for n in c.NORMS for sl in c.SELS for r in c.REPS]
PRIMARY = [i for i, cell in enumerate(CELLS) if cell[2] in c.PRIMARY_REPS]
PUB = CELLS.index(c.PUBLISHED)
ENDPOINTS = ("macro_recall", "accuracy")


def cell_name(cell):
    return "|".join(cell)


def signs(cell):
    return dict(zip(LETTERS, (*NORM_F[cell[0]], *SEL_F[cell[1]], REP_F[cell[2]])))


def vec(weights_by_cell):
    k = np.zeros(len(CELLS))
    for cell, w in weights_by_cell.items():
        k[CELLS.index(cell)] += w
    return k


def mean_over(norms=c.NORMS, sels=c.SELS, reps=c.PRIMARY_REPS):
    cells = [(n, sl, r) for n in norms for sl in sels for r in reps]
    return vec({cell: 1 / len(cells) for cell in cells})


def level_role(cfg, level):
    return "fine (primary)" if level == cfg["fine"] else ("coarse (secondary)" if level == cfg["coarse"] else "intermediate (secondary)")


def contrasts():
    """All pre-specified linear contrasts over the design cells: (family, factors, label, coefficient vector)."""
    out = []
    pn, ps, pr = c.PUBLISHED
    for n in c.NORMS:
        out.append(("marginal_mean", "normalization", n, mean_over(norms=[n])))
    for sl in c.SELS:
        out.append(("marginal_mean", "gene_selection", sl, mean_over(sels=[sl])))
    for r in c.PRIMARY_REPS:
        out.append(("marginal_mean", "representation", r, mean_over(reps=[r])))
    for x, y in itertools.combinations(c.NORMS, 2):
        out.append(("main_effect_contrast", "normalization", f"{y} minus {x}", mean_over(norms=[y]) - mean_over(norms=[x])))
    for x, y in itertools.combinations(c.SELS, 2):
        out.append(("main_effect_contrast", "gene_selection", f"{y} minus {x}", mean_over(sels=[y]) - mean_over(sels=[x])))
    out.append(("main_effect_contrast", "representation", "Ps minus G", mean_over(reps=["Ps"]) - mean_over(reps=["G"])))
    for n in c.NORMS:
        if n != pn:
            out.append(("simple_effect_at_published_cell", "normalization", f"{pn} minus {n} (at {ps}, {pr})", vec({(pn, ps, pr): 1, (n, ps, pr): -1})))
    for sl in c.SELS:
        if sl != ps:
            out.append(("simple_effect_at_published_cell", "gene_selection", f"{sl} minus {ps} (at {pn}, {pr})", vec({(pn, sl, pr): 1, (pn, ps, pr): -1})))
    out.append(("simple_effect_at_published_cell", "representation", f"Ps minus G (at {pn}, {ps})", vec({(pn, ps, "Ps"): 1, (pn, ps, "G"): -1})))
    out.append(("simple_effect_at_published_cell", "representation_supplementary", f"Pu minus G (at {pn}, {ps})", vec({(pn, ps, "Pu"): 1, (pn, ps, "G"): -1})))
    # two-way interactions as difference of differences against the published level of each factor, averaged over the third
    # (the conditioning factor is always taken as "other level minus published level")
    for n in c.NORMS:
        for sl in c.SELS:
            if n != pn and sl != ps:
                k = (mean_over([pn], [sl]) - mean_over([n], [sl])) - (mean_over([pn], [ps]) - mean_over([n], [ps]))
                out.append(("two_way_interaction", "normalization x gene_selection",
                            f"[{pn} minus {n}] at {sl} minus the same at {ps}", k))
    for n in c.NORMS:
        if n != pn:
            k = (mean_over([pn], reps=["Ps"]) - mean_over([n], reps=["Ps"])) - (mean_over([pn], reps=["G"]) - mean_over([n], reps=["G"]))
            out.append(("two_way_interaction", "normalization x representation", f"[{pn} minus {n}] at Ps minus the same at G", k))
    for sl in c.SELS:
        if sl != ps:
            k = (mean_over(sels=[sl], reps=["Ps"]) - mean_over(sels=[ps], reps=["Ps"])) - (mean_over(sels=[sl], reps=["G"]) - mean_over(sels=[ps], reps=["G"]))
            out.append(("two_way_interaction", "gene_selection x representation", f"[{sl} minus {ps}] at Ps minus the same at G", k))
    for n in c.NORMS:
        for sl in c.SELS:
            if n != pn and sl != ps:
                def dod(rep):
                    return ((mean_over([pn], [sl], [rep]) - mean_over([n], [sl], [rep])) - (mean_over([pn], [ps], [rep]) - mean_over([n], [ps], [rep])))
                out.append(("three_way_interaction", "normalization x gene_selection x representation",
                            f"{{[{pn} minus {n}] at {sl} minus the same at {ps}}} at Ps minus the same at G", dod("Ps") - dod("G")))
    # the five contrasts of the earlier two-factor skin experiment (standardized genes only), computed in every cohort
    g = lambda n, sl: vec({(n, sl, "G"): 1})
    lg, cp = "log1p_cp10k", "cp10k"
    for label, k in (("N_at_S0: log1p minus none at CP10K, raw-variance top-1000", g(lg, "R1000") - g(cp, "R1000")),
                     ("N_at_S1: log1p minus none at CP10K, log-normalised-variance top-1000", g(lg, "L1000") - g(cp, "L1000")),
                     ("S_at_N0: log-normalised minus raw-variance selection, CP10K without log", g(cp, "L1000") - g(cp, "R1000")),
                     ("S_at_N1: log-normalised minus raw-variance selection, CP10K with log1p", g(lg, "L1000") - g(lg, "R1000")),
                     ("NxS: N_at_S1 minus N_at_S0", (g(lg, "L1000") - g(cp, "L1000")) - (g(lg, "R1000") - g(cp, "R1000")))):
        out.append(("earlier_two_factor_contrasts_standardized_genes", "normalization x gene_selection", label, k))
    # binary 2^5 decomposition (difference-of-differences convention: coefficient = product of signs / 2^(5-order))
    for order in range(1, 6):
        for term in itertools.combinations(LETTERS, order):
            k = np.zeros(len(CELLS))
            for i in PRIMARY:
                sg = signs(CELLS[i])
                k[i] = np.prod([1 if sg[f] else -1 for f in term]) / 2 ** (5 - order)
            groups = sorted({GROUP_OF[f] for f in term})
            out.append(("binary_factorial_effect", " x ".join(groups), " x ".join(LETTER_NAME[f] for f in term), k))
    # supplementary PCA variant
    out.append(("supplementary_pca_variant", "representation_supplementary", "Pu minus Ps (mean over the 16 normalization x selection cells)",
                mean_over(reps=["Pu"]) - mean_over(reps=["Ps"])))
    out.append(("supplementary_pca_variant", "representation_supplementary", "Pu minus G (mean over the 16 normalization x selection cells)",
                mean_over(reps=["Pu"]) - mean_over(reps=["G"])))
    return out


def standard_effects():
    """31 x 32 matrix of standard 2^5 effects (product of signs / 16) on the primary cells, with group labels."""
    rows, groups, labels = [], [], []
    for order in range(1, 6):
        for term in itertools.combinations(LETTERS, order):
            rows.append([np.prod([1 if signs(CELLS[i])[f] else -1 for f in term]) / 16 for i in PRIMARY])
            groups.append(" x ".join(sorted({GROUP_OF[f] for f in term})))
            labels.append("".join(term))
    return np.array(rows), groups, labels


def q(samples):
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples)]            # a resample with zero between-cell variance has no share
    if not len(samples):
        return None, None
    return float(np.quantile(samples, .025)), float(np.quantile(samples, .975))


def stored_encoder_contrasts(cohort, level):
    cfg = c.COHORTS[cohort]
    out = {}
    if cohort == "blood":
        t = pd.read_csv(c.REV / cfg["stored_summary"])
        for e in c.ENCODERS:
            r = t[(t.arm == e) & (t.kind == "encoder_minus_expression") & (t.level == level) & (t.left_split == "donor")]
            m, acc = r[r.metric == "all_macro_recall"].iloc[0], r[r.metric == "all_accuracy"].iloc[0]
            out[e] = dict(macro_recall=(float(m.equal_donor_point), float(m.donor_low), float(m.donor_high)), accuracy=(float(acc.pooled_cell_point), None, None))
    else:
        for e in c.ENCODERS:
            rec = [r for r in c.read(c.REV / cfg["stored_summary"]) if r["kind"] == "method_minus_expression" and r["method"] == e
                   and r["level"] == level and r["split"] == "donor" and r["stratum"] == "all"]
            c.need(len(rec) == 1, "Stored encoder contrast not unique")
            v = rec[0]["values"]["all"]
            out[e] = dict(macro_recall=(v["equal_donor_macro_recall"], v["low"], v["high"]), accuracy=(v["pooled_accuracy"], None, None))
    return out


def grid_complete(cohort):
    cfg = c.COHORTS[cohort]
    missing = [str(p) for n, sl, r in CELLS for f in range(4) for lv in cfg["levels"]
               if not (p := c.FITS / cohort / "grid" / c.spec_name(n, sl) / f"fold{f}" / r / lv / "COMPLETE.json").exists()]
    return missing


def analyse_cohort(cohort, T):
    cfg = c.COHORTS[cohort]
    a = s.assignments(cohort)
    donors = sorted(a.donor_id.unique())
    W = s.donor_weights(cohort, donors)
    con = contrasts()
    K_std, std_groups, std_labels = standard_effects()
    main = {}
    for level in cfg["levels"]:
        role = level_role(cfg, level)
        base = dict(cohort=cohort, label_level=level, level_role=role, donors=len(donors))
        M = {e: np.zeros((len(donors), len(CELLS))) for e in ENDPOINTS}
        conv = {}
        for i, (n, sl, r) in enumerate(CELLS):
            sub = "grid/" + c.spec_name(n, sl)
            M["macro_recall"][:, i], M["accuracy"][:, i] = s.donor_scores(s.own_frame(cohort, a, sub, r, level), donors)
            recs = [c.read(c.FITS / cohort / sub / f"fold{f}" / r / level / "COMPLETE.json") for f in range(4)]
            conv[i] = (sum(not x["converged"] for x in recs), max(x["iterations"] for x in recs), sum(x["seconds"] for x in recs))
        enc = {}
        for e in c.ENCODERS:
            enc[e] = dict(zip(ENDPOINTS, s.donor_scores(s.stored_frame(cohort, a, level, cfg["stored_encoder"], method=e), donors)))
        stored_enc = stored_encoder_contrasts(cohort, level)
        for endpoint in ENDPOINTS:
            m = M[endpoint]
            b = dict(base, endpoint=endpoint)
            means = m.mean(0)
            rank = {i: int(r) for r, i in enumerate(sorted(PRIMARY, key=lambda i: -means[i]), 1)}
            for i, cell in enumerate(CELLS):
                est, low, high = s.estimate(m[:, i], W, donors)
                d = m[:, i] - m[:, PUB]
                dest, dlow, dhigh = (0.0, 0.0, 0.0) if i == PUB else s.estimate(d, W, donors)
                T["cells_long"].append(dict(b, normalization=cell[0], gene_selection=cell[1], representation=cell[2],
                    in_primary_factorial=cell[2] in c.PRIMARY_REPS, is_published_cell=i == PUB, estimate=est, ci_low=low, ci_high=high,
                    difference_from_published=dest, difference_ci_low=dlow, difference_ci_high=dhigh,
                    rank_among_32_primary_cells=rank.get(i), nonconverged_folds=conv[i][0], max_iterations=conv[i][1]))
            for family, factors, label, k in con:
                est, low, high = s.estimate(m @ k, W, donors)
                T["effects_long"].append(dict(b, family=family, factors=factors, contrast=label, estimate=est, ci_low=low, ci_high=high,
                                              interval_excludes_0=bool(low > 0 or high < 0) if family != "marginal_mean" else None))
            # variance decomposition of the 32 primary cell means and range across cells (resampled, non-linear)
            boot = s.boot_means(m, W)
            def shares(cell_means):
                e = cell_means[..., PRIMARY] @ K_std.T
                ss = (e / 2) ** 2
                return ss, ss.sum(-1)
            ss0, tot0 = shares(means)
            ssb, totb = shares(boot)
            for g in ["normalization", "gene_selection", "representation", "gene_selection x normalization", "normalization x representation",
                      "gene_selection x representation", "gene_selection x normalization x representation"]:
                idx = [j for j, x in enumerate(std_groups) if x == g]
                with np.errstate(invalid="ignore", divide="ignore"):
                    low, high = q(ssb[:, idx].sum(1) / totb)
                rl, rh = q(np.sqrt(ssb[:, idx].sum(1)))
                T["variance_shares"].append(dict(b, term=g.replace("gene_selection x normalization", "normalization x gene_selection"),
                    n_binary_effects=len(idx), share_of_between_cell_variance=float(ss0[idx].sum() / tot0), share_ci_low=low, share_ci_high=high,
                    rms_deviation=float(np.sqrt(ss0[idx].sum())), rms_ci_low=rl, rms_ci_high=rh))
            sl_, sh_ = q(np.sqrt(totb))
            T["variance_shares"].append(dict(b, term="all terms (SD of the 32 cell means)", n_binary_effects=31, share_of_between_cell_variance=1.0,
                share_ci_low=1.0, share_ci_high=1.0, rms_deviation=float(np.sqrt(tot0)), rms_ci_low=sl_, rms_ci_high=sh_))
            for name, idx in (("32 primary cells", PRIMARY), ("all 48 cells (incl. PCA of unscaled genes)", list(range(len(CELLS))))):
                hi, lo = max(idx, key=lambda i: means[i]), min(idx, key=lambda i: means[i])
                low, high = q(boot[:, idx].max(1) - boot[:, idx].min(1))
                f_low, f_high = s.interval(m[:, hi] - m[:, lo], W, donors)
                p_low, p_high = s.interval(m[:, PUB] - m[:, hi], W, donors)
                T["range"].append(dict(b, cell_set=name, best_cell=cell_name(CELLS[hi]), best_estimate=float(means[hi]),
                    worst_cell=cell_name(CELLS[lo]), worst_estimate=float(means[lo]), range=float(means[hi] - means[lo]),
                    range_ci_low_resampled_max_minus_min=low, range_ci_high_resampled_max_minus_min=high,
                    range_ci_low_fixed_best_and_worst=f_low, range_ci_high_fixed_best_and_worst=f_high,
                    published_estimate=float(means[PUB]), published_rank_among_primary=rank[PUB],
                    published_minus_best=float(means[PUB] - means[hi]), published_minus_best_ci_low=p_low, published_minus_best_ci_high=p_high))
            # encoders against every design cell
            for e in c.ENCODERS:
                st = stored_enc[e][endpoint]
                for i, cell in enumerate(CELLS):
                    est, low, high = s.estimate(enc[e][endpoint] - m[:, i], W, donors)
                    row = dict(b, encoder=e, normalization=cell[0], gene_selection=cell[1], representation=cell[2],
                        in_primary_factorial=cell[2] in c.PRIMARY_REPS, is_published_cell=i == PUB, encoder_minus_expression_cell=est,
                        ci_low=low, ci_high=high, verdict="encoder higher" if low > 0 else ("encoder lower" if high < 0 else "interval includes 0"))
                    T["encoder_vs_cells_long"].append(row)
                    if i == PUB:
                        ok = abs(est - st[0]) <= 1e-12 and (st[1] is None or (abs(low - st[1]) <= 1e-12 and abs(high - st[2]) <= 1e-12))
                        T["encoder_reference"].append(dict(b, encoder=e, stored_encoder_minus_expression=st[0], stored_ci_low=st[1], stored_ci_high=st[2],
                            recomputed=est, recomputed_ci_low=low, recomputed_ci_high=high, recomputed_equals_stored=bool(ok)))
                sub = [r for r in T["encoder_vs_cells_long"] if r["cohort"] == cohort and r["label_level"] == level and r["endpoint"] == endpoint and r["encoder"] == e]
                for name, rows in (("32 primary cells", [r for r in sub if r["in_primary_factorial"]]), ("all 48 cells", sub)):
                    vals = [r["encoder_minus_expression_cell"] for r in rows]
                    T["encoder_vs_cells_summary"].append(dict(b, encoder=e, cell_set=name, published_cell_contrast=st[0],
                        min_contrast=min(vals), max_contrast=max(vals),
                        cells_encoder_higher=sum(r["verdict"] == "encoder higher" for r in rows),
                        cells_interval_includes_0=sum(r["verdict"] == "interval includes 0" for r in rows),
                        cells_encoder_lower=sum(r["verdict"] == "encoder lower" for r in rows)))
            if level == cfg["fine"] and endpoint == "macro_recall":
                main = dict(published=float(means[PUB]), cell_means={cell_name(CELLS[i]): float(means[i]) for i in range(len(CELLS))})
        # thread-sensitivity diagnostic (single-thread duplicate of the anchor fits)
        for n, sl in c.anchor_specs(cohort):
            sub = "grid/" + c.spec_name(n, sl)
            if all((c.FITS / cohort / sub / f"fold{f}" / "G_t1diag" / level / "COMPLETE.json").exists() for f in range(4)):
                f1, f0 = s.own_frame(cohort, a, sub, "G_t1diag", level), s.own_frame(cohort, a, sub, "G", level)
                m1, m0 = s.donor_scores(f1, donors), s.donor_scores(f0, donors)
                T["thread_sensitivity"].append(dict(base, normalization=n, gene_selection=sl, stored_fit_threads=cfg["stored_threads"],
                    cells=len(f1), prediction_mismatches_1_thread_vs_anchor=int((f1.prediction != f0.prediction).sum()),
                    macro_recall_anchor=float(m0[0].mean()), macro_recall_1_thread=float(m1[0].mean()),
                    accuracy_anchor=float(m0[1].mean()), accuracy_1_thread=float(m1[1].mean())))
        # vocabulary-restricted refits of the published recipe
        pub_sub = "grid/" + c.spec_name(c.PUBLISHED[0], c.PUBLISHED[1])
        pub_panels = [np.load(c.FITS / cohort / pub_sub / f"fold{f}" / "G" / level / "parameters.npz")["panel"] for f in range(4)]
        masks = np.load(c.RESULTS / "coverage" / f"masks_{cohort}.npz") if (c.RESULTS / "coverage" / f"masks_{cohort}.npz").exists() else None
        for vocab in c.VOCABS:
            for denom in c.DENOMS:
                sub = f"restrict/{vocab}-{denom}"
                if not all((c.FITS / cohort / sub / f"fold{f}" / "G" / level / "COMPLETE.json").exists() for f in range(4)):
                    continue
                sc = dict(zip(ENDPOINTS, s.donor_scores(s.own_frame(cohort, a, sub, "G", level), donors)))
                panels = [np.load(c.FITS / cohort / sub / f"fold{f}" / "G" / level / "parameters.npz")["panel"] for f in range(4)]
                recs = [c.read(c.FITS / cohort / sub / f"fold{f}" / "G" / level / "COMPLETE.json") for f in range(4)]
                for endpoint in ENDPOINTS:
                    est, low, high = s.estimate(sc[endpoint], W, donors)
                    dest, dlow, dhigh = s.estimate(sc[endpoint] - M[endpoint][:, PUB], W, donors)
                    T["restriction_long"].append(dict(base, endpoint=endpoint, vocabulary=vocab,
                        applies_to="uce_4l and uce_33l" if vocab == "uce" else vocab,
                        library_total="restricted genes (published pipeline applied to the restricted matrix; primary)" if denom == "restricted"
                                      else "all retained genes (sensitivity)", denominators=denom,
                        genes_in_universe=int(masks[vocab].sum()), source_genes=int(len(masks[vocab])),
                        estimate=est, ci_low=low, ci_high=high, unrestricted_published=float(M[endpoint][:, PUB].mean()),
                        change_from_unrestricted=dest, change_ci_low=dlow, change_ci_high=dhigh,
                        interval_excludes_0=bool(dlow > 0 or dhigh < 0),
                        published_panel_genes_inside_vocabulary_mean_of_1000=float(np.mean([masks[vocab][p].sum() for p in pub_panels])),
                        restricted_panel_shared_with_published_mean_of_1000=float(np.mean([len(set(p) & set(r)) for p, r in zip(pub_panels, panels)])),
                        nonconverged_folds=sum(not x["converged"] for x in recs), max_iterations=max(x["iterations"] for x in recs)))
    return main


def coverage(T):
    out = c.RESULTS / "coverage"
    for cohort, cfg in c.COHORTS.items():
        a = s.assignments(cohort)
        for model in ("geneformer_v1", "scgpt_cp", "uce"):
            done = out / f"retention_{model}_{cohort}.COMPLETE.json"
            if not done.exists():
                T["coverage_status"].append(dict(cohort=cohort, model=model, status="NOT_AVAILABLE"))
                continue
            info = c.read(done)
            t = pd.read_csv(out / f"retention_{model}_{cohort}.tsv.gz", sep="\t")
            c.need(t.cell_id.astype(str).tolist() == a.cell_id.astype(str).tolist(), "Retention table order differs")
            T["coverage_status"].append(dict(cohort=cohort, model=model, status="EXACT" if info["exact"] else "PARTLY_VERIFIED",
                cells=len(t), cells_exact=int(info.get("cells_exact", len(t) if info["exact"] else 0)), method=info["method"],
                cells_over_length_limit=int(t.limited.sum())))
            if "exact" in t:
                t = t[t.exact == 1]
            lineage = a.set_index("cell_id").loc[t.cell_id, cfg["lineage"]].astype(str).to_numpy()
            t = t.assign(input_share_of_vocabulary_counts=t.input_count_share / t.vocab_count_share,
                         input_gene_share_of_accepted_detected=t.input_genes / t.accepted_detected_genes)
            strata = [("all cells", np.ones(len(t), bool))] + [(v, lineage == v) for v in sorted(set(lineage))]
            for name, mask in strata:
                for metric in ("vocab_count_share", "input_count_share", "input_share_of_vocabulary_counts", "accepted_detected_genes",
                               "input_genes", "input_gene_share_of_accepted_detected", "total_counts"):
                    v = t.loc[mask, metric].to_numpy(dtype=float)
                    T["coverage_long"].append(dict(cohort=cohort, model=model, applies_to="uce_4l and uce_33l" if model == "uce" else model,
                        stratum_column="all" if name == "all cells" else cfg["lineage"], stratum=name, cells=int(mask.sum()), metric=metric,
                        median=float(np.median(v)), mean=float(v.mean()), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)),
                        p2_5=float(np.quantile(v, .025)), p97_5=float(np.quantile(v, .975)), minimum=float(v.min()), maximum=float(v.max()),
                        cells_limited_by_input_construction=int(t.loc[mask, "limited"].sum())))


def inventory(T):
    for p in sorted(c.FITS.glob("*/*/*/fold*/*/*/COMPLETE.json")):
        r = c.read(p)
        T["fit_inventory"].append(dict(cohort=r["cohort"], kind=r["kind"], normalization=r["norm"], gene_selection=r["sel"], vocabulary=r.get("vocab"),
            denominators=r.get("denom"), representation=r["rep"], label_level=r["level"], fold=r["fold"], role=r["role"], threads=r["threads"],
            converged=r["converged"], iterations=r["iterations"], seconds=r["seconds"], n_features=r["n_features"], train_cells=r["train_cells"],
            query_cells=r["query_cells"], training_classes=r["training_classes"], unsupported_query_cells=r["unsupported_query_cells"],
            manual_replay_mismatches=r["manual_replay_mismatches"], complete_sha256=c.sha(p)))


def main():
    target = c.RESULTS / "tables"
    if target.exists():
        os.rename(target, c.RESULTS / ("tables.previous-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")))
    target.mkdir(parents=True)
    T = {k: [] for k in ("cells_long", "effects_long", "variance_shares", "range", "encoder_vs_cells_long", "encoder_vs_cells_summary",
                         "encoder_reference", "restriction_long", "thread_sensitivity", "coverage_long", "coverage_status", "fit_inventory",
                         "analysis_status")}
    main_numbers = {}
    for cohort in c.COHORTS:
        gate = c.RESULTS / "gate" / f"GATE_{cohort}.json"
        status = c.read(gate)["status"] if gate.exists() else "GATE_NOT_EVALUATED"
        missing = grid_complete(cohort) if status == "PASS" else []
        if status != "PASS" or missing:
            T["analysis_status"].append(dict(cohort=cohort, gate=status, analysed=False, missing_fits=len(missing)))
            continue
        main_numbers[cohort] = analyse_cohort(cohort, T)
        T["analysis_status"].append(dict(cohort=cohort, gate=status, analysed=True, missing_fits=0))
    coverage(T)
    inventory(T)
    for name, rows in T.items():
        pd.DataFrame(rows).to_csv(target / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
    (target / "MAIN_NUMBERS.json").write_text(json.dumps(main_numbers, indent=1) + "\n")
    c.write_new(target / "COMPLETE.json", dict(utc=c.now(), status="ANALYSED", cohorts=T["analysis_status"],
        units="all estimates are proportions (multiply by 100 for percentage points)",
        intervals="percentile 2.5-97.5 of the 5,000 stored donor-multinomial resamples of each cohort, conditional on the fitted probes",
        protocol_sha256=c.read(c.BASE / "PROTOCOL.sha256.json")["sha256"],
        code_sha256={n: c.sha(c.HERE / n) for n in ("analyze.py", "e2stats.py", "e2common.py")},
        outputs={p.name: c.sha(p) for p in sorted(target.iterdir())}))
    print((target / "COMPLETE.json").read_text()[:1500])


if __name__ == "__main__":
    main()

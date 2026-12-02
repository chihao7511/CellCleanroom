"""Table S3 - factorial experiment on the expression baseline, and the embedding-PC control."""
import re

import numpy as np
import pandas as pd

from common import (COHORT, COHORT_ORDER, DEF_ENDPOINT, DEF_EXPR_5K, DEF_EXPR_PUB, DEF_INTERVAL, ENC, ENC_ORDER, EXPR_5K, EXPR_PUB, GSEL, INPUT, L,
                    LEVEL_ORDER, LEVEL_ROLE, NORM, Sheet, n_labels, neutral_tokens, order_by, rel, tsv)

SCRIPT = "scripts/build_S3.py"
E2 = L / "E2_expression_factorial/results/tables"
E2B = L / "E2b_embedding_pcs/results"
EPN = {"macro_recall": "Macro recall", "accuracy": "Accuracy"}
DESIGN = ("Design: 4 normalizations (raw counts, CP10K, log1p of raw counts, log1p of CP10K) x 4 gene selections (1,000 or 5,000 genes, ranked by "
          "raw-count variance or by variance of log-normalized values) x 2 inputs to the classifier (standardized genes; 50 principal components of "
          "the standardized genes) = 32 configurations; 16 further configurations use 50 PCs of unscaled genes and are flagged as outside the factorial. "
          "Gene selection, scaling and PCA are fitted on the training fold. Same class-balanced logistic regression, cells, labels and donor folds as in Table S2.")
PUBLISHED = "Published configuration: log1p(CP10K), 1,000 genes by raw-count variance, standardized genes."


def _base(d):
    d = d.copy()
    d["Cohort"] = d.cohort.map(COHORT)
    d["Label level"] = d.label_level.map(LEVEL_ROLE)
    d["Labels [n]"] = [n_labels(c, l) for c, l in zip(d.cohort, d.label_level)]
    d["__l"] = d["Label level"].map(LEVEL_ORDER)
    return d


def _cfg(d):
    d["Normalization"] = d.normalization.map(NORM)
    d["Gene selection"] = d.gene_selection.map(GSEL)
    d["Input to the classifier"] = d.representation.map(INPUT)
    return d


CFG_ORDER = {"Normalization": list(NORM.values()), "Gene selection": list(GSEL.values()), "Input to the classifier": list(INPUT.values())}


def s3a():
    c = _cfg(_base(tsv(E2 / "cells_long.tsv")))
    key = ["cohort", "label_level", "normalization", "gene_selection", "representation"]
    assert c[key + ["endpoint"]].duplicated().sum() == 0 and len(c) == 672
    w = c.pivot(index=key, columns="endpoint", values=["estimate", "ci_low", "ci_high", "difference_from_published", "difference_ci_low",
                                                       "difference_ci_high", "rank_among_32_primary_cells"])
    w.columns = [f"{a}__{b}" for a, b in w.columns]
    w = w.reset_index().merge(c[key + ["Cohort", "Label level", "Labels [n]", "__l", "Normalization", "Gene selection", "Input to the classifier",
                                       "in_primary_factorial", "is_published_cell"]].drop_duplicates(), on=key, validate="1:1")
    second = (w.normalization == "log1p_cp10k") & (w.gene_selection == "R5000") & (w.representation == "Ps")
    out = pd.DataFrame({
        "Cohort": w["Cohort"], "Label level": w["Label level"], "Labels [n]": w["Labels [n]"], "__l": w["__l"],
        "Normalization": w["Normalization"], "Gene selection": w["Gene selection"], "Input to the classifier": w["Input to the classifier"],
        "One of the 32 factorial configurations": w.in_primary_factorial.map({True: "yes", False: "no (unscaled-PC arm)"}),
        "Role": np.where(w.is_published_cell, "published baseline", np.where(second, "5,000-gene, 50-PC baseline", "")),
    })
    for ep, nm in EPN.items():
        out[f"{nm} [%]"] = 100 * w[f"estimate__{ep}"]
        out[f"{nm}, 95% interval lower [%]"] = 100 * w[f"ci_low__{ep}"]
        out[f"{nm}, 95% interval upper [%]"] = 100 * w[f"ci_high__{ep}"]
        out[f"{nm}: rank among the 32 configurations [n]"] = w[f"rank_among_32_primary_cells__{ep}"]
        out[f"{nm} minus published configuration [percentage points]"] = 100 * w[f"difference_from_published__{ep}"]
        out[f"{nm} minus published, 95% interval lower [percentage points]"] = 100 * w[f"difference_ci_low__{ep}"]
        out[f"{nm} minus published, 95% interval upper [percentage points]"] = 100 * w[f"difference_ci_high__{ep}"]
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, **CFG_ORDER}).drop(columns="__l")
    notes = [DESIGN, PUBLISHED, DEF_ENDPOINT + " All query cells are scored.", DEF_INTERVAL,
             "Rank 1 is the highest value among the 32 factorial configurations; configurations of the unscaled-PC arm have no rank.",
             "The 5,000-gene, 50-PC baseline used in Tables S2 and S4 is the configuration log1p(CP10K), 5,000 genes by raw-count variance, 50 PCs."]
    return Sheet("S3a", "Table S3a. Factorial experiment: macro recall and accuracy of every expression configuration, cohort and label level.",
                 out, notes=notes, sources=[rel(E2 / "cells_long.tsv")], script=SCRIPT).finalize()


FAMILY = {"marginal_mean": "marginal mean (level)", "main_effect_contrast": "main effect (contrast of marginal means)",
          "simple_effect_at_published_cell": "simple effect at the published configuration", "two_way_interaction": "two-way interaction",
          "three_way_interaction": "three-way interaction",
          "earlier_two_factor_contrasts_standardized_genes": "two-factor contrasts of the earlier skin experiment (standardized genes, 1,000 genes)",
          "binary_factorial_effect": "effect of the 2^5 decomposition", "supplementary_pca_variant": "unscaled-PC arm (outside the factorial)"}
FACTORS = {"normalization": "normalization", "gene_selection": "gene selection", "representation": "input to the classifier",
           "representation_supplementary": "input to the classifier (unscaled-PC arm)"}


def _contrast_name(s):
    s = neutral_tokens(s)
    s = s.replace("library_size_scaling(CP10K vs none)", "library-size scaling [CP10K vs none]")
    s = s.replace("log1p(yes vs no)", "log transform [yes vs no]")
    s = s.replace("selection_criterion(log-normalized vs raw-count variance)", "selection criterion [log-normalized vs raw-count variance]")
    s = s.replace("panel_size(5000 vs 1000)", "panel size [5,000 vs 1,000 genes]")
    s = s.replace("representation(50 PCs of standardized genes vs standardized genes)", "input [50 PCs vs standardized genes]")
    s = re.sub(r"\bN_at_S0\b", "log effect with raw-count selection", s)
    s = re.sub(r"\bN_at_S1\b", "log effect with log-normalized selection", s)
    s = re.sub(r"\bS_at_N0\b", "selection effect without log", s)
    s = re.sub(r"\bS_at_N1\b", "selection effect with log", s)
    s = s.replace("NxS:", "interaction:").replace("top-1000", "top 1,000 genes").replace("selection cells", "selection configurations")
    return s


def s3b():
    e = _base(tsv(E2 / "effects_long.tsv"))
    assert e[["cohort", "label_level", "endpoint", "family", "factors", "contrast"]].duplicated().sum() == 0
    is_level = e.family == "marginal_mean"
    fac = e.factors.map(lambda s: " x ".join(FACTORS.get(t, t) for t in s.split(" x ")))
    out = pd.DataFrame({
        "Cohort": e["Cohort"], "Label level": e["Label level"], "Labels [n]": e["Labels [n]"], "__l": e["__l"],
        "Endpoint": e.endpoint.map(EPN), "Kind of quantity": e.family.map(FAMILY), "Factors": fac,
        "Level or contrast": e.contrast.map(_contrast_name),
        "Marginal mean [%]": np.where(is_level, 100 * e.estimate, np.nan),
        "Effect [percentage points]": np.where(is_level, np.nan, 100 * e.estimate),
        "95% interval lower [unit of the row]": 100 * e.ci_low, "95% interval upper [unit of the row]": 100 * e.ci_high,
        "Interval excludes 0": e.interval_excludes_0.map({True: "yes", False: "no"}).fillna(""),
    })
    assert not out["Level or contrast"].str.contains(r"\bR1000\b|\bPs\b|_cp10k|\bG\b", regex=True).any()
    fam_order = list(FAMILY.values())
    out["__i"] = np.arange(len(out))
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, "Endpoint": list(EPN.values()), "Kind of quantity": fam_order, "__i": None}).drop(
        columns=["__l", "__i"])
    notes = [DESIGN, PUBLISHED,
             "Marginal mean: mean of the endpoint over all configurations of the 32 that share the level. Main effect: difference between two marginal "
             "means. Simple effect: one factor changed, the others held at the published configuration. Interaction: difference of differences, "
             "written out in the column 'Level or contrast'. Effects of the 2^5 decomposition: the 31 orthogonal effects obtained by coding "
             "library-size scaling, log transform, selection criterion, panel size and input as five two-level factors.",
             "Unit of the interval columns: percent for marginal means (interval of the level), percentage points for all other rows (interval of "
             "the effect).",
             DEF_ENDPOINT + " All query cells are scored.", DEF_INTERVAL + " Intervals are not adjusted for the number of contrasts."]
    return Sheet("S3b", "Table S3b. Factorial experiment: marginal means, main effects, simple effects and interactions with 95% intervals.", out,
                 fmt={"95% interval lower [unit of the row]": "pct", "95% interval upper [unit of the row]": "pct"}, notes=notes, sources=[rel(E2 / "effects_long.tsv")], script=SCRIPT).finalize()


TERM = {"normalization": "normalization", "gene_selection": "gene selection", "representation": "input to the classifier",
        "normalization x gene_selection": "normalization x gene selection", "normalization x representation": "normalization x input",
        "gene_selection x representation": "gene selection x input", "normalization x gene_selection x representation": "three-way",
        "all terms (SD of the 32 cell means)": "all terms (SD of the 32 configuration means)"}


def s3c():
    v = _base(tsv(E2 / "variance_shares.tsv"))
    out = pd.DataFrame({
        "Cohort": v["Cohort"], "Label level": v["Label level"], "Labels [n]": v["Labels [n]"], "__l": v["__l"],
        "Endpoint": v.endpoint.map(EPN), "Term": v.term.map(TERM),
        "Share of the variance between the 32 configuration means [%]": 100 * v.share_of_between_cell_variance,
        "Share, 95% interval lower [%]": 100 * v.share_ci_low, "Share, 95% interval upper [%]": 100 * v.share_ci_high,
        "Root-mean-square deviation [percentage points]": 100 * v.rms_deviation,
        "RMS deviation, 95% interval lower [percentage points]": 100 * v.rms_ci_low,
        "RMS deviation, 95% interval upper [percentage points]": 100 * v.rms_ci_high,
    })
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, "Endpoint": list(EPN.values()), "Term": list(TERM.values())}).drop(columns="__l")
    notes = ["Share: sum of squares of the term divided by the total sum of squares of the 32 configuration means (balanced design, so the shares add "
             "to 100%). The row 'all terms' gives the standard deviation of the 32 configuration means and has no share.",
             "Shares of small terms are biased upward by sampling noise. " + DEF_INTERVAL, DESIGN]
    return Sheet("S3c", "Table S3c. Factorial experiment: share of the between-configuration variance attributed to each factor and interaction.", out,
                 notes=notes, sources=[rel(E2 / "variance_shares.tsv")], script=SCRIPT).finalize()


def _cell(s):
    a, b, c = s.split("|")
    return f"{NORM[a]}; {GSEL[b]}; {INPUT[c]}"


def s3d():
    r = _base(tsv(E2 / "range.tsv"))
    out = pd.DataFrame({
        "Cohort": r["Cohort"], "Label level": r["Label level"], "Labels [n]": r["Labels [n]"], "__l": r["__l"], "Endpoint": r.endpoint.map(EPN),
        "Configurations compared": r.cell_set.map({"32 primary cells": "32 factorial configurations",
                                                   "all 48 cells (incl. PCA of unscaled genes)": "all 48 (with the unscaled-PC arm)"}),
        "Highest configuration": r.best_cell.map(_cell), "Highest value [%]": 100 * r.best_estimate,
        "Lowest configuration": r.worst_cell.map(_cell), "Lowest value [%]": 100 * r.worst_estimate,
        "Range [percentage points]": 100 * r["range"],
        "Range, 95% interval lower [percentage points]": 100 * r.range_ci_low_resampled_max_minus_min,
        "Range, 95% interval upper [percentage points]": 100 * r.range_ci_high_resampled_max_minus_min,
        "Range with highest and lowest configuration fixed, lower [percentage points]": 100 * r.range_ci_low_fixed_best_and_worst,
        "Range with highest and lowest configuration fixed, upper [percentage points]": 100 * r.range_ci_high_fixed_best_and_worst,
        "Published configuration [%]": 100 * r.published_estimate,
        "Rank of the published configuration among the 32 [n]": r.published_rank_among_primary,
        "Published minus highest [percentage points]": 100 * r.published_minus_best,
        "Published minus highest, 95% interval lower [percentage points]": 100 * r.published_minus_best_ci_low,
        "Published minus highest, 95% interval upper [percentage points]": 100 * r.published_minus_best_ci_high,
    })
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, "Endpoint": list(EPN.values()),
                           "Configurations compared": ["32 factorial configurations", "all 48 (with the unscaled-PC arm)"]}).drop(columns="__l")
    notes = ["Range = highest minus lowest configuration mean. The first interval recomputes the maximum and minimum in every resample of test donors "
             "(biased upward); the second holds the highest and lowest configuration fixed.", PUBLISHED, DEF_ENDPOINT, DEF_INTERVAL,
             "The highest configuration was identified after the fact and is not proposed as a new standard."]
    return Sheet("S3d", "Table S3d. Factorial experiment: range of the expression baseline across configurations and position of the published configuration.",
                 out, notes=notes, sources=[rel(E2 / "range.tsv")], script=SCRIPT).finalize()


VERDICT = {"encoder lower": "encoder lower", "encoder higher": "encoder higher", "interval includes 0": "interval includes 0"}


def s3e():
    v = _cfg(_base(tsv(E2 / "encoder_vs_cells_long.tsv")))
    key = ["cohort", "label_level", "endpoint", "normalization", "gene_selection", "representation"]
    assert v[key + ["encoder"]].duplicated().sum() == 0 and len(v) == 2688
    w = v.pivot(index=key, columns="encoder", values=["encoder_minus_expression_cell", "ci_low", "ci_high", "verdict"])
    w.columns = [f"{a}__{b}" for a, b in w.columns]
    meta = v[key + ["Cohort", "Label level", "Labels [n]", "__l", "Normalization", "Gene selection", "Input to the classifier",
                    "in_primary_factorial", "is_published_cell"]].drop_duplicates()
    w = w.reset_index().merge(meta, on=key, validate="1:1")
    out = pd.DataFrame({
        "Cohort": w["Cohort"], "Label level": w["Label level"], "Labels [n]": w["Labels [n]"], "__l": w["__l"], "Endpoint": w.endpoint.map(EPN),
        "Normalization": w["Normalization"], "Gene selection": w["Gene selection"], "Input to the classifier": w["Input to the classifier"],
        "One of the 32 factorial configurations": w.in_primary_factorial.map({True: "yes", False: "no (unscaled-PC arm)"}),
        "Published configuration": w.is_published_cell.map({True: "yes", False: "no"}),
    })
    for k, nm in ENC.items():
        out[f"{nm} minus expression [percentage points]"] = 100 * w[f"encoder_minus_expression_cell__{k}"]
        out[f"{nm}: 95% interval lower [percentage points]"] = 100 * w[f"ci_low__{k}"]
        out[f"{nm}: 95% interval upper [percentage points]"] = 100 * w[f"ci_high__{k}"]
        out[f"{nm}: verdict"] = w[f"verdict__{k}"].map(VERDICT)
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, "Endpoint": list(EPN.values()), **CFG_ORDER}).drop(columns="__l")
    notes = ["Difference = encoder (stored logistic-regression predictions on the frozen embedding) minus the expression configuration of the row, "
             "paired by test donor; all query cells; " + DEF_INTERVAL.lower(),
             "Verdict: 'encoder higher' or 'encoder lower' when the 95% interval excludes 0.",
             "Only the expression side varies; the encoder predictions are the same in every row of a cohort, label level and endpoint.",
             DESIGN, DEF_ENDPOINT]
    return Sheet("S3e", "Table S3e. Each encoder against each expression configuration: paired differences with 95% intervals.", out, notes=notes,
                 sources=[rel(E2 / "encoder_vs_cells_long.tsv")], script=SCRIPT).finalize()


def s3f():
    s = _base(tsv(E2 / "encoder_vs_cells_summary.tsv"))
    out = pd.DataFrame({
        "Cohort": s["Cohort"], "Label level": s["Label level"], "Labels [n]": s["Labels [n]"], "__l": s["__l"], "Endpoint": s.endpoint.map(EPN),
        "Encoder": s.encoder.map(ENC),
        "Configurations compared": s.cell_set.map({"32 primary cells": "32 factorial configurations", "all 48 cells": "all 48 (with the unscaled-PC arm)"}),
        "Encoder minus published configuration [percentage points]": 100 * s.published_cell_contrast,
        "Smallest difference across configurations [percentage points]": 100 * s.min_contrast,
        "Largest difference across configurations [percentage points]": 100 * s.max_contrast,
        "Configurations with encoder higher [n]": s.cells_encoder_higher,
        "Configurations with interval including 0 [n]": s.cells_interval_includes_0,
        "Configurations with encoder lower [n]": s.cells_encoder_lower,
    })
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, "Endpoint": list(EPN.values()), "Encoder": ENC_ORDER,
                           "Configurations compared": ["32 factorial configurations", "all 48 (with the unscaled-PC arm)"]}).drop(columns="__l")
    notes = ["Counts summarize Table S3e: number of expression configurations against which the encoder is higher, not distinguishable "
             "(95% interval includes 0) or lower.", DESIGN, DEF_ENDPOINT]
    return Sheet("S3f", "Table S3f. Each encoder against the expression configurations: counts of higher, indistinguishable and lower.", out, notes=notes,
                 sources=[rel(E2 / "encoder_vs_cells_summary.tsv")], script=SCRIPT).finalize()


ARM = {f"{k}_{s}": f"{nm}, {lab}" for k, nm in ENC.items() for s, lab in (("full", "all embedding dimensions"), ("Ps", "50 PCs of the embedding"))}
REF = {**{f"{k}_full": f"{nm}, all embedding dimensions" for k, nm in ENC.items()},
       "expr:expression": "Expression, published baseline (stored fit)",
       "expr:log1p_cp10k-R1000-G": "Expression, log1p(CP10K), 1,000 genes by raw-count variance, standardized genes",
       "expr:log1p_cp10k-R1000-Ps": "Expression, log1p(CP10K), 1,000 genes by raw-count variance, 50 PCs",
       "expr:log1p_cp10k-R5000-G": "Expression, log1p(CP10K), 5,000 genes by raw-count variance, standardized genes",
       "expr:log1p_cp10k-R5000-Ps": "Expression, log1p(CP10K), 5,000 genes by raw-count variance, 50 PCs"}


def s3g():
    fs = [E2B / f"e2b_contrasts_{c}.tsv" for c in ("blood", "skin", "lung")]
    d = pd.concat([tsv(f) for f in fs], ignore_index=True)
    assert d[["cohort", "endpoint", "arm", "reference"]].duplicated().sum() == 0
    assert set(d.arm) <= set(ARM) and set(d.reference) <= set(REF), (set(d.arm) - set(ARM), set(d.reference) - set(REF))
    out = pd.DataFrame({
        "Cohort": d.cohort.map(COHORT), "Endpoint": d.endpoint.map(EPN), "Representation": d.arm.map(ARM), "Minus": d.reference.map(REF),
        "Representation [%]": d.arm_value, "Reference [%]": d.reference_value,
        "Difference [percentage points]": d.difference, "95% interval lower [percentage points]": d.ci_low,
        "95% interval upper [percentage points]": d.ci_high, "Test donors with representation higher [n]": d.donors_arm_higher,
        "Test donors [n]": d.donors,
    })
    out["__i"] = np.arange(len(out))
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Endpoint": list(EPN.values()), "__i": None}).drop(columns="__i")
    notes = ["Added after the factorial result had been seen (post hoc). The encoder embedding was standardized, reduced to its first 50 principal "
             "components, standardized again and given to the same logistic regression: the treatment that the factorial applies to the expression "
             "baseline. Fine labels, donor holdout, all query cells.",
             "Difference = representation minus the reference named in 'Minus', paired by test donor. Intervals: 2.5th to 97.5th percentile of 5,000 "
             "resamples of test donors drawn for this analysis (seed 20261129); they differ from the intervals of Tables S2 and S3e in the second decimal.",
             DEF_ENDPOINT]
    return Sheet("S3g", "Table S3g. Embedding-PC control (post hoc): encoder embeddings reduced to 50 principal components.", out, notes=notes,
                 sources=[rel(f) for f in fs], script=SCRIPT, posthoc=True).finalize()


E3 = L / "E3_input_truncation/results/tables"
MASK_OF = {"geneformer": "geneformer_v1", "scgpt": "scgpt_cp", "uce4": "uce", "uce33": "uce"}
MASK_NAME = {"geneformer_v1": "Geneformer", "scgpt_cp": "scGPT", "uce": "UCE (one input for both depths)"}
CONF = {"P": EXPR_PUB, "S": EXPR_5K}
LIBV = {"masked_totals": "masked counts (primary)", "unmasked_totals": "unmasked counts (sensitivity)"}
VERD = {"below": "encoder lower", "above": "encoder higher", "not_distinguishable": "interval includes 0"}
E3_POSTHOC = ("Added after the encoder results and the factorial experiment had been seen (post hoc). For each cohort and encoder, the expression "
              "baseline was refitted on counts in which every gene that did not reach the encoder's input in that cell was set to zero; the retained "
              "genes keep their exact counts. Input of Geneformer: the genes of its rank-value encoding (at most 2,048 per cell); scGPT: the genes "
              "sampled per cell in the stored run, at most 511 (replayed); UCE: the genes drawn at least once among its 1,024 sampled genes per cell (replayed; one "
              "input for both depths).")


def s3h():
    a = tsv(E3 / "arms_long.tsv")
    c = tsv(E3 / "contrasts_long.tsv")
    ka = ["cohort", "label_level", "endpoint"]
    enc = a[a.kind == "encoder (stored predictions)"].set_index(ka + ["arm"])
    unm = a[(a.kind == "expression, unmasked") & a.arm.isin(["P", "S"])].set_index(ka + ["arm"])
    msk = a[a.kind == "expression, masked"].set_index(ka + ["mask", "library_size", "arm"])
    cm = c[c.family == "masked_minus_unmasked"].set_index(ka + ["configuration", "mask", "library_size"])
    cu = c[c.family == "encoder_minus_unmasked"].set_index(ka + ["configuration", "encoder"])
    ce = c[c.family == "encoder_minus_masked_to_own_input"].set_index(ka + ["configuration", "encoder", "library_size"])
    for x in (enc, unm, msk, cm, cu, ce):
        assert not x.index.duplicated().any()
    assert (unm.threads == 1).all() and (msk.threads == 1).all()
    rows = []
    for (co, lv, ep), _ in a.groupby(ka, sort=False):
        for e in ENC:
            for cf in CONF:
                for lib in LIBV:
                    k = (co, lv, ep)
                    E, U, M = enc.loc[k + (e,)], unm.loc[k + (cf,)], msk.loc[k + (MASK_OF[e], lib, cf)]
                    dm, du, de = cm.loc[k + (cf, MASK_OF[e], lib)], cu.loc[k + (cf, e)], ce.loc[k + (cf, e, lib)]
                    assert abs((M.estimate - U.estimate) - dm.estimate) < 1e-12 and abs((E.estimate - U.estimate) - du.estimate) < 1e-12
                    assert abs((E.estimate - M.estimate) - de.estimate) < 1e-12
                    assert int(E.test_donors) == int(U.test_donors) == int(M.test_donors)
                    rows.append(dict(cohort=co, label_level=lv, endpoint=ep, enc=e, cf=cf, lib=lib, donors=int(E.test_donors),
                                     e=E.estimate, e_lo=E.ci_low, e_hi=E.ci_high, u=U.estimate, u_lo=U.ci_low, u_hi=U.ci_high,
                                     m=M.estimate, m_lo=M.ci_low, m_hi=M.ci_high, dm=dm.estimate, dm_lo=dm.ci_low, dm_hi=dm.ci_high,
                                     du=du.estimate, du_lo=du.ci_low, du_hi=du.ci_high, de=de.estimate, de_lo=de.ci_low, de_hi=de.ci_high,
                                     verdict=de.status))
    d = _base(pd.DataFrame(rows))
    assert len(d) == 224 and set(d.verdict) <= set(VERD)
    # cross-check against the fine-label summary of the result folder
    mn = tsv(E3 / "MAIN_NUMBERS.tsv")
    chk = d.merge(mn, left_on=["cohort", "label_level", "endpoint", "enc", "cf"], right_on=["cohort", "label_level", "endpoint", "encoder", "configuration"])
    chk = chk[chk.lib == "masked_totals"]
    assert len(chk) == len(mn) == 48
    assert (chk.de - chk.encoder_minus_masked).abs().max() < 1e-12 and (chk.du - chk.encoder_minus_unmasked).abs().max() < 1e-12
    assert (chk.m - chk.masked).abs().max() < 1e-12 and (chk.u - chk.unmasked).abs().max() < 1e-12
    out = pd.DataFrame({
        "Cohort": d["Cohort"], "Label level": d["Label level"], "Labels [n]": d["Labels [n]"], "__l": d["__l"], "Endpoint": d.endpoint.map(EPN),
        "Encoder": d.enc.map(ENC), "Expression baseline": d.cf.map(CONF), "Library size of the masked baseline from": d.lib.map(LIBV),
        "Test donors [n]": d.donors,
        "Encoder [%]": 100 * d.e, "Encoder, 95% interval lower [%]": 100 * d.e_lo, "Encoder, 95% interval upper [%]": 100 * d.e_hi,
        "Unmasked baseline [%]": 100 * d.u, "Unmasked baseline, 95% interval lower [%]": 100 * d.u_lo, "Unmasked baseline, 95% interval upper [%]": 100 * d.u_hi,
        "Baseline masked to the encoder input [%]": 100 * d.m, "Masked baseline, 95% interval lower [%]": 100 * d.m_lo,
        "Masked baseline, 95% interval upper [%]": 100 * d.m_hi,
        "Masked minus unmasked baseline [percentage points]": 100 * d.dm, "Masked minus unmasked, 95% interval lower [percentage points]": 100 * d.dm_lo,
        "Masked minus unmasked, 95% interval upper [percentage points]": 100 * d.dm_hi,
        "Encoder minus unmasked baseline [percentage points]": 100 * d.du, "Encoder minus unmasked, 95% interval lower [percentage points]": 100 * d.du_lo,
        "Encoder minus unmasked, 95% interval upper [percentage points]": 100 * d.du_hi,
        "Encoder minus masked baseline [percentage points]": 100 * d.de, "Encoder minus masked, 95% interval lower [percentage points]": 100 * d.de_lo,
        "Encoder minus masked, 95% interval upper [percentage points]": 100 * d.de_hi,
        "Encoder minus masked baseline: verdict": d.verdict.map(VERD),
    })
    out = order_by(out, **{"Cohort": COHORT_ORDER, "__l": None, "Endpoint": list(EPN.values()), "Encoder": ENC_ORDER,
                           "Expression baseline": list(CONF.values()), "Library size of the masked baseline from": list(LIBV.values())}).drop(columns="__l")
    tn = c[c.family == "thread_noise_unmasked"]
    big = tn.loc[tn.estimate.abs().idxmax()]
    notes = [E3_POSTHOC,
             "Library size of the masked baseline: computed from the masked counts, with gene selection, scaling and PCA also fitted on the masked "
             "counts (primary); or taken from the unmasked counts, everything else as in the primary variant (sensitivity). Share of counts in each "
             "encoder's input: Table S3i.",
             DEF_EXPR_PUB + " " + DEF_EXPR_5K + " Same class-balanced logistic regression, cells, labels and donor folds as in Table S2; encoder values are "
             "the stored predictions of Table S2.",
             "Every expression fit of this table uses one numerical thread. The published baseline of Table S2 was fitted with the thread count of the "
             f"production runs; the two differ by at most {100 * abs(big.estimate):.2f} percentage points "
             f"({COHORT[big.cohort].lower()}, {LEVEL_ROLE[big.label_level]} labels, {EPN[big.endpoint].lower()}), so encoder minus unmasked published "
             "baseline can differ from Table S2b by up to that amount. The 5,000-gene baseline is the same fit as in Table S2.",
             "Differences are paired by test donor. Verdict: 'encoder higher' or 'encoder lower' when the 95% interval of encoder minus masked baseline "
             "excludes 0.", DEF_ENDPOINT + " All query cells are scored.", DEF_INTERVAL]
    return Sheet("S3h", "Table S3h. Input truncation (post hoc): expression baselines on counts masked to each encoder's input, and each encoder "
                 "against the unmasked and the masked baseline.", out, notes=notes,
                 sources=[rel(E3 / "arms_long.tsv"), rel(E3 / "contrasts_long.tsv"), rel(E3 / "MAIN_NUMBERS.tsv") + " (cross-check)"],
                 script=SCRIPT, posthoc=True).finalize()


def s3i():
    m = tsv(E3 / "mask_summary.tsv")
    assert len(m) == 9 and (m.status == "PASS").all() and (m.cells_share_identical_to_e2_second_evaluation == m.cells).all()
    out = pd.DataFrame({
        "Cohort": m.cohort.map(COHORT), "Input of": m.model.map(MASK_NAME), "Cells [n]": m.cells, "Genes in the count matrix [n]": m.source_genes,
        "Genes in the input per cell, median [n]": m.genes_per_cell_median, "Genes in the input per cell, lowest [n]": m.genes_per_cell_min,
        "Genes in the input per cell, highest [n]": m.genes_per_cell_max,
        "Share of the cell's counts on genes in the input, median over cells [%]": 100 * m.median_count_share,
    })
    out = order_by(out, **{"Cohort": COHORT_ORDER, "Input of": list(MASK_NAME.values())})
    notes = [E3_POSTHOC, "Share of counts: counts of the cell on genes that reached the encoder's input divided by all counts of the cell; the median is "
             "taken over the cells of the cohort. These masks define the masked baselines of Table S3h."]
    return Sheet("S3i", "Table S3i. Input truncation (post hoc): genes and share of counts that reach each encoder's input, per cohort.", out,
                 notes=notes, sources=[rel(E3 / "mask_summary.tsv")], script=SCRIPT, posthoc=True).finalize()


def build():
    return [s3a(), s3b(), s3c(), s3d(), s3e(), s3f(), s3g(), s3h(), s3i()]


if __name__ == "__main__":
    for s in build():
        print(s.name, s.df.shape, "dups", int(s.df.duplicated().sum()))
        print(s.df.head(3).T.to_string()[:2500])

"""E3 analysis: arms, masked-minus-unmasked contrasts, encoder contrasts against masked and unmasked baselines,
change of each encoder's gap, MAIN_NUMBERS. Reads stored predictions only; fits nothing. Definitions: PROTOCOL.md 6.

Output: results/tables/ (an existing folder is moved aside, never overwritten).
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c
import e3stats as s

ENDPOINTS = ("macro_recall", "accuracy")
REFERENCE = {"P": "P", "S": "S"}                 # single-thread all-ones arm of the same configuration


def status(low, high):
    return "above" if low > 0 else ("below" if high < 0 else "not_distinguishable")


def level_role(cfg, level):
    return "fine (primary)" if level == cfg["fine"] else ("coarse (secondary)" if level == cfg["coarse"] else "intermediate (secondary)")


def complete(cohort, arm, config, level):
    return all((c.FITS / cohort / arm / config / f"fold{f}" / level / "COMPLETE.json").exists() for f in range(4))


def stored_encoder_contrasts(cohort, level):
    """Encoder minus published expression as stored by the production summaries (as in E2's analyze.py)."""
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


def verdict(enc_unmasked, masked_unmasked, enc_masked):
    """Reading rule of protocol section 6 (each argument = (estimate, low, high))."""
    if enc_unmasked[2] >= 0:
        return "no_deficit_to_explain"
    if masked_unmasked[2] < 0:
        return "accounts_for_part" if enc_masked[2] < 0 else "accounts_for_gap"
    return "inconclusive" if enc_masked[2] >= 0 else "does_not_account"


def analyse(cohort, T):
    cfg = c.COHORTS[cohort]
    a = s.assignments(cohort)
    donors = sorted(a.donor_id.unique())
    W = s.donor_weights(cohort, donors)
    wf = W.astype(np.float64)
    for level in cfg["levels"]:
        base = dict(cohort=cohort, label_level=level, level_role=level_role(cfg, level), test_donors=len(donors))
        sc = {}

        def load(key, frame):
            sc[key] = dict(zip(ENDPOINTS, s.donor_scores(frame, donors)))
            for i, d in enumerate(donors):
                T["per_donor_scores_long"].append(dict(base, arm="|".join(key), donor_id=d, macro_recall=float(sc[key]["macro_recall"][i]),
                                                       accuracy=float(sc[key]["accuracy"][i])))
        for folder in ("P", "P_anchor", "S"):
            load(("none", "none", folder), s.own_frame(cohort, a, "none", folder, level))
        for model in c.MODELS:
            for variant in c.VARIANTS:
                for config in c.CONFIGS:
                    if complete(cohort, f"{model}-{variant}", config, level):
                        load((model, variant, config), s.own_frame(cohort, a, f"{model}-{variant}", config, level))
        for e in c.ENCODERS:
            load(("encoder", "none", e), s.stored_frame(cohort, a, level, cfg["stored_encoder"], method=e))
        stored = stored_encoder_contrasts(cohort, level)
        for endpoint in ENDPOINTS:
            b = dict(base, endpoint=endpoint)
            v = lambda key: sc[key][endpoint]
            est = lambda x: s.estimate(x, W, donors)
            for key in sc:
                e0, lo, hi = est(v(key))
                kind = "encoder (stored predictions)" if key[0] == "encoder" else ("expression, unmasked" if key[0] == "none" else "expression, masked")
                T["arms_long"].append(dict(b, kind=kind, mask=key[0] if key[0] not in ("none", "encoder") else "none",
                    library_size=key[1], arm=key[2], threads=cfg["stored_threads"] if key[2] == "P_anchor" else (None if key[0] == "encoder" else 1),
                    estimate=e0, ci_low=lo, ci_high=hi))

            def row(family, config, mask, variant, encoder, left, right, values):
                e0, lo, hi = est(values)
                T["contrasts_long"].append(dict(b, family=family, configuration=config, mask=mask, library_size=variant, encoder=encoder,
                                                left=left, right=right, estimate=e0, ci_low=lo, ci_high=hi, status=status(lo, hi)))
                return e0, lo, hi
            for config in c.CONFIGS:
                ref = ("none", "none", REFERENCE[config])
                for model in c.MODELS:
                    for variant in c.VARIANTS:
                        key = (model, variant, config)
                        if key not in sc:
                            continue
                        row("masked_minus_unmasked", config, model, variant, None, f"expression {config} masked to {model}", f"expression {config} unmasked (1 thread)",
                            v(key) - v(ref))
                        if config == "P":
                            row("masked_minus_published_stored_threads", config, model, variant, None, f"expression P masked to {model}",
                                "expression P unmasked (stored thread count = published)", v(key) - v(("none", "none", "P_anchor")))
                if config == "P":
                    row("thread_noise_unmasked", config, "none", "none", None, "expression P unmasked (1 thread)",
                        "expression P unmasked (stored thread count = published)", v(ref) - v(("none", "none", "P_anchor")))
                for e in c.ENCODERS:
                    model = c.ENCODER_MASK[e]
                    enc = v(("encoder", "none", e))
                    eu = row("encoder_minus_unmasked", config, "none", "none", e, e, f"expression {config} unmasked (1 thread)", enc - v(ref))
                    main = dict(b, encoder=e, mask=model, configuration=config, unmasked=float(v(ref).mean()), encoder_estimate=float(enc.mean()),
                                encoder_minus_unmasked=eu[0], encoder_minus_unmasked_low=eu[1], encoder_minus_unmasked_high=eu[2])
                    if config == "P":
                        ep = row("encoder_minus_published_stored_threads", config, "none", "none", e, e,
                                 "expression P unmasked (stored thread count = published)", enc - v(("none", "none", "P_anchor")))
                        st = stored[e][endpoint]
                        ok = abs(ep[0] - st[0]) <= 1e-12 and (st[1] is None or (abs(ep[1] - st[1]) <= 1e-12 and abs(ep[2] - st[2]) <= 1e-12))
                        T["encoder_reference"].append(dict(b, encoder=e, stored_encoder_minus_expression=st[0], stored_ci_low=st[1],
                            stored_ci_high=st[2], recomputed=ep[0], recomputed_ci_low=ep[1], recomputed_ci_high=ep[2], recomputed_equals_stored=bool(ok)))
                        main.update(encoder_minus_published_stored=ep[0], encoder_minus_published_stored_low=ep[1], encoder_minus_published_stored_high=ep[2])
                    for variant in c.VARIANTS:
                        key = (model, variant, config)
                        if key not in sc:
                            continue
                        mu = est(v(key) - v(ref))
                        em = row("encoder_minus_masked_to_own_input", config, model, variant, e, e, f"expression {config} masked to {model}", enc - v(key))
                        gc = row("change_of_encoder_contrast_by_masking", config, model, variant, e, f"{e} minus masked expression {config}",
                                 f"{e} minus unmasked expression {config}", v(ref) - v(key))
                        num, den = v(ref) - v(key), v(ref) - enc
                        with np.errstate(divide="ignore", invalid="ignore"):
                            fr = (wf @ num) / (wf @ den)
                        fr = fr[np.isfinite(fr)]
                        deficit = eu[2] < 0
                        frac = dict(estimate=float(num.mean() / den.mean()) if deficit else None,
                                    low=float(np.quantile(fr, .025)) if deficit else None, high=float(np.quantile(fr, .975)) if deficit else None)
                        T["contrasts_long"].append(dict(b, family="fraction_of_deficit_removed_by_masking", configuration=config, mask=model,
                            library_size=variant, encoder=e, left="unmasked minus masked expression", right=f"unmasked expression minus {e}",
                            estimate=frac["estimate"], ci_low=frac["low"], ci_high=frac["high"],
                            status="defined (encoder below the unmasked baseline)" if deficit else "not defined (encoder not below the unmasked baseline)"))
                        tag = "" if variant == "masked_totals" else "__sensitivity_unmasked_totals"
                        main.update({"masked" + tag: float(v(key).mean()),
                                     "masked_minus_unmasked" + tag: mu[0], "masked_minus_unmasked_low" + tag: mu[1], "masked_minus_unmasked_high" + tag: mu[2],
                                     "encoder_minus_masked" + tag: em[0], "encoder_minus_masked_low" + tag: em[1], "encoder_minus_masked_high" + tag: em[2],
                                     "change_of_contrast" + tag: gc[0], "change_of_contrast_low" + tag: gc[1], "change_of_contrast_high" + tag: gc[2],
                                     "fraction_of_deficit_removed" + tag: frac["estimate"], "fraction_low" + tag: frac["low"], "fraction_high" + tag: frac["high"],
                                     "reading" + tag: verdict(eu, mu, em)})
                    if level == cfg["fine"]:
                        T["MAIN_NUMBERS"].append(main)


def inventory(T):
    for p in sorted(c.FITS.glob("*/*/*/fold*/*/COMPLETE.json")):
        r = c.read(p)
        T["fit_inventory"].append(dict(cohort=r["cohort"], mask=r["mask"], library_size=r["variant"], configuration=r["config"], role=r["role"],
            label_level=r["level"], fold=r["fold"], threads=r["threads"], converged=r["converged"], iterations=r["iterations"], seconds=r["seconds"],
            n_features=r["n_features"], n_panel=r["n_panel"], train_cells=r["train_cells"], query_cells=r["query_cells"],
            training_classes=r["training_classes"], unsupported_query_cells=r["unsupported_query_cells"],
            mean_masked_count_share=r["mean_masked_count_share"], pca_explained_variance_ratio_sum=r.get("pca_explained_variance_ratio_sum"),
            manual_replay_mismatches=r["manual_replay_mismatches"], complete_sha256=c.sha(p)))
    for p in sorted(c.MASKS.glob("mask_*.COMPLETE.json")):
        r = c.read(p)
        if "share_gate" not in r:
            continue
        gate = c.mask_gate(r["cohort"], r["model"])
        second = c.read(c.mask_recheck(r["cohort"], r["model"])) if c.mask_recheck(r["cohort"], r["model"]).exists() else {}
        T["mask_summary"].append(dict(cohort=r["cohort"], model=r["model"], status=gate["status"], status_basis=gate["basis"],
            first_evaluation_status=r["status"], second_evaluation_status=second.get("status"),
            cells_share_identical_to_e2_second_evaluation=second.get("cells_share_identical_round_trip_parser"),
            cells=r["cells"], source_genes=r["source_genes"],
            genes_per_cell_median=r["genes_per_cell_median"], genes_per_cell_min=r["genes_per_cell_min"], genes_per_cell_max=r["genes_per_cell_max"],
            median_count_share=r["share_gate"]["median_share"], cells_share_identical_to_e2_first_evaluation=r["share_gate"]["cells_share_identical"],
            max_abs_share_difference_first_evaluation=r["share_gate"]["max_abs_share_difference"], replay_exact_cells=r["replay_exact_cells"],
            mask_is_subset_of_nonzero_counts=r["mask_is_subset_of_nonzero_counts"], mask_sha256=r["mask_sha256"]))


def main():
    target = c.RESULTS / "tables"
    if target.exists():
        os.rename(target, c.RESULTS / ("tables.previous-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")))
    target.mkdir(parents=True)
    T = {k: [] for k in ("arms_long", "contrasts_long", "MAIN_NUMBERS", "encoder_reference", "per_donor_scores_long", "fit_inventory",
                         "mask_summary", "analysis_status")}
    for cohort in c.COHORTS:
        gate = c.RESULTS / "gate" / f"GATE_{cohort}.json"
        st = c.read(gate)["status"] if gate.exists() else "GATE_NOT_EVALUATED"
        if st != "PASS":
            T["analysis_status"].append(dict(cohort=cohort, gate=st, analysed=False))
            continue
        analyse(cohort, T)
        masked = sum(1 for u in c.units().values() if u["cohort"] == cohort and u["role"] == "main" and c.unit_marker(u).exists())
        T["analysis_status"].append(dict(cohort=cohort, gate=st, analysed=True, masked_units_complete=masked,
                                         masked_units_expected=sum(1 for u in c.units().values() if u["cohort"] == cohort and u["role"] == "main")))
    inventory(T)
    for name, rows in T.items():
        pd.DataFrame(rows).to_csv(target / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
    c.write_new(target / "COMPLETE.json", dict(utc=c.now(), status="ANALYSED", cohorts=T["analysis_status"],
        units="all estimates are proportions (multiply by 100 for percentage points)",
        intervals="percentile 2.5-97.5 of the 5,000 stored donor-multinomial resamples of each cohort, conditional on the fitted probes",
        protocol_sha256=c.read(c.BASE / "PROTOCOL.sha256.json")["sha256"],
        code_sha256={n: c.sha(c.HERE / n) for n in ("e3_analyze.py", "e3stats.py", "e3common.py")},
        outputs={p.name: c.sha(p) for p in sorted(target.iterdir())}))
    print((target / "COMPLETE.json").read_text()[:1200])


if __name__ == "__main__":
    main()

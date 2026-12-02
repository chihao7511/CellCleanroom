"""Gate of one cohort (protocol section 7). Usage: gate.py <cohort>. Writes results/gate/GATE_<cohort>.json once.

PASS requires, for the published cell of the design (anchor fits):
  * every out-of-fold prediction of every label level identical to the stored production prediction,
    identical training-fold gene panels;
  * endpoints recomputed here (pinned endpoint code and E2's own assembly) equal to the stored summary
    (macro recall, its interval, accuracy) within 1e-12;
and, for skin, the same for the three further cells of the earlier two-factor experiment and its five
stored contrasts. No setting is changed if the gate fails.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c
import e2stats as s

TOL = 1e-12


def compare_fits(cohort, a, sub, level, stored_dir_pattern, stored_name, **fmt):
    rows = []
    for fold in range(4):
        mine = c.FITS / cohort / sub / f"fold{fold}" / "G" / level
        ref = c.REV / stored_dir_pattern.format(level=level, fold=fold, **fmt)
        p = pd.read_csv(mine / "predictions.csv.gz", keep_default_na=False)
        q = pd.read_csv(ref / stored_name, keep_default_na=False)
        same_rows = p.cell_id.tolist() == q.cell_id.tolist() and p.true_label.astype(str).tolist() == q.true_label.astype(str).tolist()
        mism = int((p.prediction.astype(str).to_numpy() != q.prediction.astype(str).to_numpy()).sum()) if same_rows else None
        m, r = np.load(mine / "parameters.npz"), np.load(ref / "parameters.npz")
        record = c.read(mine / "COMPLETE.json")
        rows.append(dict(sub=sub, level=level, fold=fold, query_cells=len(p), same_cells_and_truth=bool(same_rows),
            prediction_mismatches=mism, eligible_identical=bool(same_rows and (p.eligible.to_numpy() == q.eligible.to_numpy()).all()),
            panel_identical=bool(np.array_equal(m["panel"], r["panel"])), classes_identical=bool(np.array_equal(m["classes"], r["classes"])),
            coef_bitwise_identical=bool(m["coef"].shape == r["coef"].shape and m["coef"].tobytes() == r["coef"].tobytes()),
            max_abs_coef_diff=float(np.abs(m["coef"] - r["coef"]).max()) if m["coef"].shape == r["coef"].shape else None,
            iterations=record["iterations"], converged=record["converged"], threads=record["threads"],
            stored_fit=str(ref)))
    return rows


def close(x, y):
    return x is not None and y is not None and abs(x - y) <= TOL


def main(cohort):
    cfg = c.COHORTS[cohort]
    out = c.RESULTS / "gate" / f"GATE_{cohort}.json"
    c.need(not out.exists(), "Gate already evaluated; it is never re-evaluated")
    a = s.assignments(cohort)
    donors = sorted(a.donor_id.unique())
    weights = s.donor_weights(cohort, donors)
    pub = "grid/" + c.spec_name(c.PUBLISHED[0], c.PUBLISHED[1])
    fits, endpoints, contrasts = [], [], []
    c.need(c.sha(c.REV / cfg["stored_summary"]) == cfg["stored_summary_sha256"], "Stored summary changed")
    for level in cfg["levels"]:
        fits += compare_fits(cohort, a, pub, level, cfg["stored_expression"], cfg["stored_predictions"])
        frame = s.own_frame(cohort, a, pub, "G", level)
        pinned = c.skin_statistics().endpoint(frame, None, weights, donors)["all"]
        macro, acc = s.donor_scores(frame, donors)
        mine = dict(zip(("macro", "low", "high"), s.estimate(macro, weights, donors)), accuracy=float(np.mean(acc)))
        if cohort == "blood":
            t = pd.read_csv(c.REV / cfg["stored_summary"])
            t = t[(t.arm == "expression") & (t.kind == "endpoint") & (t.level == level) & (t.left_split == "donor") & (t.comparator == "model")]
            m, acc_row = t[t.metric == "all_macro_recall"].iloc[0], t[t.metric == "all_accuracy"].iloc[0]
            stored = dict(macro=float(m.equal_donor_point), low=float(m.donor_low), high=float(m.donor_high), accuracy=float(acc_row.pooled_cell_point))
        else:
            rec = [r for r in c.read(c.REV / cfg["stored_summary"]) if r["kind"] == "endpoint" and r["method"] == "expression"
                   and r["level"] == level and r["split"] == "donor" and r["stratum"] == "all"]
            c.need(len(rec) == 1, "Stored endpoint row not unique")
            v = rec[0]["values"]["all"]
            stored = dict(macro=v["equal_donor_macro_recall"], low=v["low"], high=v["high"], accuracy=v["pooled_accuracy"])
        got = dict(macro=pinned["equal_donor_macro_recall"], low=pinned["low"], high=pinned["high"], accuracy=pinned["pooled_accuracy"])
        endpoints.append(dict(level=level, stored=stored, recomputed_pinned=got, recomputed_e2stats=mine,
            pinned_equals_stored=all(close(got[k], stored[k]) for k in stored),
            e2stats_equals_stored=all(close(mine[k], stored[k]) for k in stored),
            max_abs_difference=max(abs(got[k] - stored[k]) for k in stored)))
    if cohort == "skin":
        c.need(c.sha(c.REV / cfg["earlier_factorial_summary"]) == cfg["earlier_factorial_summary_sha256"], "Stored factorial summary changed")
        earlier = c.read(c.REV / cfg["earlier_factorial_summary"])
        arms = dict(c.SKIN_SHARED, N1S0=(c.PUBLISHED[0], c.PUBLISHED[1]))
        defs = {"N_at_S0": {"N1S0": 1, "N0S0": -1}, "N_at_S1": {"N1S1": 1, "N0S1": -1}, "S_at_N0": {"N0S1": 1, "N0S0": -1},
                "S_at_N1": {"N1S1": 1, "N1S0": -1}, "NxS": {"N1S1": 1, "N0S1": -1, "N1S0": -1, "N0S0": 1}}
        for level in cfg["levels"]:
            per = {}
            for arm, (norm, sel) in arms.items():
                sub = "grid/" + c.spec_name(norm, sel)
                if arm != "N1S0":
                    fits += [dict(r, arm=arm) for r in compare_fits(cohort, a, sub, level, cfg["earlier_factorial"], "predictions.csv", arm=arm)]
                per[arm] = s.donor_scores(s.own_frame(cohort, a, sub, "G", level), donors)
            def stored_values(kind, name):
                rec = [r for r in earlier if r["kind"] == kind and r["name"] == name and r["level"] == level and r["split"] == "donor"
                       and r["scope"] == "all" and r["stratum"] == "all"]
                c.need(len(rec) == 1, "Stored factorial row not unique")
                return rec[0]["values"]
            for name, coef in {**{arm: {arm: 1} for arm in arms}, **defs}.items():
                macro = sum(k * per[arm][0] for arm, k in coef.items())
                acc = sum(k * per[arm][1] for arm, k in coef.items())
                est, low, high = s.estimate(macro, weights, donors)
                v = stored_values("endpoint" if name in arms else "factorial", name)
                mine = dict(macro=est, low=low, high=high, accuracy=float(np.mean(acc)))
                stored = dict(macro=v["equal_donor_macro_recall"], low=v["low"], high=v["high"], accuracy=v["pooled_accuracy"])
                contrasts.append(dict(level=level, name=name, stored=stored, recomputed=mine,
                    equal=all(close(mine[k], stored[k]) for k in stored), max_abs_difference=max(abs(mine[k] - stored[k]) for k in stored)))
    ok_fits = all(r["same_cells_and_truth"] and r["prediction_mismatches"] == 0 and r["eligible_identical"] and r["panel_identical"]
                  and r["classes_identical"] for r in fits)
    ok_end = all(e["pinned_equals_stored"] and e["e2stats_equals_stored"] for e in endpoints)
    ok_con = all(r["equal"] for r in contrasts)
    status = "PASS" if ok_fits and ok_end and ok_con else "FAIL"
    c.write_new(out, dict(cohort=cohort, status=status, utc=c.now(), tolerance=TOL,
        fits_compared=len(fits), fits_with_identical_predictions=sum(r["prediction_mismatches"] == 0 for r in fits),
        total_prediction_mismatches=sum(r["prediction_mismatches"] or 0 for r in fits),
        fits_with_bitwise_identical_coefficients=sum(r["coef_bitwise_identical"] for r in fits),
        predictions_and_panels_identical=ok_fits, stored_endpoints_reproduced=ok_end,
        earlier_factorial_values_reproduced=ok_con if cohort == "skin" else None,
        endpoints=endpoints, earlier_factorial=contrasts, fits=fits,
        protocol_sha256=c.read(c.BASE / "PROTOCOL.sha256.json")["sha256"],
        code_sha256={n: c.sha(c.HERE / n) for n in ("gate.py", "e2stats.py", "e2common.py", "run_unit.py")}))
    print(status, cohort, "fits", len(fits), "mismatches", sum(r["prediction_mismatches"] or 0 for r in fits))


if __name__ == "__main__":
    main(sys.argv[1])

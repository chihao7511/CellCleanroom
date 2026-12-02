"""Gate of one cohort (protocol section 5). Usage: e3_gate.py <cohort>. Writes results/gate/GATE_<cohort>.json once.

All-ones mask (every stored count kept), fitted through the E3 masking code path:
  P, one thread          vs E2's stored single-thread fits of the published cell (rep G_t1diag)
  P, stored thread count vs E2's stored anchor fits of the published cell (rep G = the published predictions)
  S, one thread          vs E2's stored fits of (log1p_cp10k, R5000, Ps)
PASS = every out-of-fold prediction, support flag and gene panel identical in every fold and label level, and E2's
table values (cells_long.tsv for the published cell and the R5000-Ps cell; thread_sensitivity.tsv for the
single-thread published cell) reproduced within 1e-12. Nothing is changed if the gate fails.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c
import e3stats as s

TOL = 1e-12
PAIRS = (("P", "P", "G_t1diag"), ("P_anchor", "P", "G"), ("S", "S", "Ps"))      # (E3 config folder, configuration, E2 rep)


def main(cohort):
    cfg = c.COHORTS[cohort]
    out = c.RESULTS / "gate" / f"GATE_{cohort}.json"
    c.need(not out.exists(), "Gate already evaluated; it is never re-evaluated")
    a = s.assignments(cohort)
    donors = sorted(a.donor_id.unique())
    weights = s.donor_weights(cohort, donors)
    cells = pd.read_csv(c.E2REF / "results/tables/cells_long.tsv", sep="\t")
    threads = pd.read_csv(c.E2REF / "results/tables/thread_sensitivity.tsv", sep="\t")
    fits, endpoints = [], []
    for folder, config, rep in PAIRS:
        spec = c.CONFIGS[config]["e2_spec"]
        for level in cfg["levels"]:
            for fold in range(4):
                mine = c.FITS / cohort / "none" / folder / f"fold{fold}" / level
                ref = s.e2_folder(cohort, spec, rep, fold, level)
                p = pd.read_csv(mine / "predictions.csv.gz", keep_default_na=False)
                q = pd.read_csv(ref / "predictions.csv.gz", keep_default_na=False)
                same = p.cell_id.tolist() == q.cell_id.tolist() and p.true_label.astype(str).tolist() == q.true_label.astype(str).tolist()
                m, r = np.load(mine / "parameters.npz"), np.load(ref / "parameters.npz")
                rec, rec2 = c.read(mine / "COMPLETE.json"), c.read(ref / "COMPLETE.json")
                fits.append(dict(arm=folder, e2_cell=f"{spec}/{rep}", level=level, fold=fold, query_cells=len(p), same_cells_and_truth=bool(same),
                    prediction_mismatches=int((p.prediction.astype(str).to_numpy() != q.prediction.astype(str).to_numpy()).sum()) if same else None,
                    eligible_identical=bool(same and (p.eligible.to_numpy() == q.eligible.to_numpy()).all()),
                    panel_identical=bool(np.array_equal(m["panel"], r["panel"])),
                    coef_bitwise_identical=bool(m["coef"].shape == r["coef"].shape and m["coef"].tobytes() == r["coef"].tobytes()),
                    training_features_sha256_identical=rec["training_features_sha256"] == rec2["training_features_sha256"],
                    iterations=rec["iterations"], iterations_e2=rec2["iterations"], threads=rec["threads"], threads_e2=rec2["threads"],
                    e2_prediction_sha256=c.sha(ref / "predictions.csv.gz")))
            macro, acc = s.donor_scores(s.own_frame(cohort, a, "none", folder, level), donors)
            est, low, high = s.estimate(macro, weights, donors)
            mine = dict(macro_recall=est, macro_low=low, macro_high=high, accuracy=float(np.mean(acc)))
            if rep == "G_t1diag":
                t = threads[(threads.cohort == cohort) & (threads.label_level == level) & (threads.normalization == "log1p_cp10k")
                            & (threads.gene_selection == "R1000")].iloc[0]
                stored = dict(macro_recall=float(t.macro_recall_1_thread), accuracy=float(t.accuracy_1_thread))
            else:
                n, sl, r = c.CONFIGS[config]["e2_cell"]
                t = cells[(cells.cohort == cohort) & (cells.label_level == level) & (cells.normalization == n) & (cells.gene_selection == sl)
                          & (cells.representation == r)].set_index("endpoint")
                stored = dict(macro_recall=float(t.loc["macro_recall", "estimate"]), macro_low=float(t.loc["macro_recall", "ci_low"]),
                              macro_high=float(t.loc["macro_recall", "ci_high"]), accuracy=float(t.loc["accuracy", "estimate"]))
            diff = max(abs(mine[k] - stored[k]) for k in stored)
            endpoints.append(dict(arm=folder, level=level, recomputed=mine, e2_table=stored, max_abs_difference=diff, equal=bool(diff <= TOL)))
    ok_fits = all(f["same_cells_and_truth"] and f["prediction_mismatches"] == 0 and f["eligible_identical"] and f["panel_identical"] for f in fits)
    ok_end = all(e["equal"] for e in endpoints)
    status = "PASS" if ok_fits and ok_end else "FAIL"
    summary = {}
    for folder, _, rep in PAIRS:
        sub = [f for f in fits if f["arm"] == folder]
        summary[folder] = dict(e2_rep=rep, fits=len(sub), fits_identical=sum(f["prediction_mismatches"] == 0 for f in sub),
                               predictions_compared=sum(f["query_cells"] for f in sub),
                               predictions_differing=sum(f["prediction_mismatches"] or 0 for f in sub),
                               coefficients_bitwise_identical=sum(f["coef_bitwise_identical"] for f in sub),
                               feature_hash_identical=sum(f["training_features_sha256_identical"] for f in sub))
    c.write_new(out, dict(cohort=cohort, status=status, utc=c.now(), tolerance=TOL, summary=summary,
        predictions_and_panels_identical=ok_fits, e2_table_values_reproduced=ok_end, endpoints=endpoints, fits=fits,
        e2_tables_sha256={n: c.sha(c.E2REF / "results/tables" / n) for n in ("cells_long.tsv", "thread_sensitivity.tsv")},
        protocol_sha256=c.read(c.BASE / "PROTOCOL.sha256.json")["sha256"],
        code_sha256={n: c.sha(c.HERE / n) for n in ("e3_gate.py", "e3stats.py", "e3common.py", "e3_task.py")}))
    print(status, cohort, summary)


if __name__ == "__main__":
    main(sys.argv[1])

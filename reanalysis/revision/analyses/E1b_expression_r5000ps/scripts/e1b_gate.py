"""E1b gate for one cohort: the full-size logistic regression of the new arm must reproduce workstream E2's
stored fit of cell (log1p_cp10k, R5000, Ps), fine label, in every donor fold.

PASS = identical predictions and support flags for every held-out cell in all four folds, and the E2 table
values of that cell (fine-label macro recall and accuracy with their interval limits) reproduced within 1e-12.
Writes results/gate/<cohort>/{gate_fits.tsv, GATE.json}. Usage: e1b_gate.py <cohort>
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_common as b
e1 = b.e1
import e1_scoring as s

TOL = 1e-12


def e2_table(cohort):
    if cohort == "synth":
        return b.read(b.SYN / "e2_reference/summary.json")
    t = pd.read_csv(b.E2 / "results/tables/cells_long.tsv", sep="\t")
    t = t[(t.cohort == cohort) & (t.label_level == e1.COHORTS[cohort]["label"]) & (t.normalization == "log1p_cp10k")
          & (t.gene_selection == "R5000") & (t.representation == "Ps")].set_index("endpoint")
    b.need(len(t) == 2, "E2 table rows not found")
    return {name: {key: float(t.loc[name, key]) for key in ("estimate", "ci_low", "ci_high")} for name in ("macro_recall", "accuracy")}


def main(cohort):
    b.protocol_sha(cohort)
    out = b.owned(b.gate_dir(cohort))
    out.mkdir(parents=True, exist_ok=True)
    a = e1.load_assignments(cohort)
    ctx = s.Context(cohort, a)
    y = ctx.y
    pred_codes, eligible = np.full(len(a), -1, dtype=np.int64), np.zeros(len(a), dtype=bool)
    rows = []
    for fold in b.FOLDS:
        query = a.donor_fold.to_numpy() == fold
        npz, marker = b.unit_paths(cohort, fold, "lr__full")
        m = b.read(marker)
        b.need(b.sha(npz) == m["npz_sha256"], "E1b gate unit changed")
        mine = np.load(npz)
        folder = b.e2_fit(cohort, fold)
        complete = b.read(folder / "COMPLETE.json")
        b.need(b.sha(folder / "predictions.csv.gz") == complete["outputs"]["predictions.csv.gz"], "E2 prediction file differs from its receipt")
        ref = pd.read_csv(folder / "predictions.csv.gz", keep_default_na=False)
        b.need(ref.cell_id.tolist() == a.loc[query, "cell_id"].tolist() and ref.true_label.astype(str).tolist() == y[query].tolist(),
               "E2 fold cells or labels differ from the assignments")
        my_pred = np.array(ctx.universe)[mine["pred"]]
        ref_pred = ref.prediction.astype(str).to_numpy()
        rows.append(dict(cohort=cohort, fold=fold, query_cells=int(query.sum()), train_cells=m["train_cells"],
            e2_train_cells=int(complete["train_cells"]), prediction_mismatches=int((my_pred != ref_pred).sum()),
            predictions_identical=bool((my_pred == ref_pred).all()),
            support_flags_identical=bool((mine["eligible"].astype(int) == ref.eligible.to_numpy().astype(int)).all()),
            iterations=m["iterations"], e2_iterations=int(complete["iterations"]), converged=m["converged"],
            training_ids_sha256_identical=m["training_ids_sha256"] == complete["training_ids_sha256"],
            panel_sha256_identical=m["panel_sha256"] == complete["panel_sha256"],
            scaled_pc_training_features_sha256_identical=m["training_features_sha256"] == complete["training_features_sha256"],
            pca_explained_variance_ratio_sum=m["pca_explained_variance_ratio_sum"],
            e2_pca_explained_variance_ratio_sum=complete["pca_explained_variance_ratio_sum"],
            e2_threads=int(complete["threads"]), threads=m["threads"], e2_predictions_sha256=complete["outputs"]["predictions.csv.gz"]))
        pred_codes[query], eligible[query] = mine["pred"], mine["eligible"]
    fits = pd.DataFrame(rows)
    fits.to_csv(out / "gate_fits.tsv", sep="\t", index=False)
    scores = ctx.donor_scores(pred_codes, eligible)
    mine = dict(macro_recall=ctx.summarize(scores["macro_all"]), accuracy=ctx.summarize(scores["acc_all"]))
    stored = e2_table(cohort)
    comparison, worst = {}, 0.0
    for name in ("macro_recall", "accuracy"):
        for key, mykey in (("estimate", "estimate"), ("ci_low", "low"), ("ci_high", "high")):
            diff = abs(mine[name][mykey] - stored[name][key])
            worst = max(worst, diff)
            comparison[f"{name}.{key}"] = dict(e2=stored[name][key], e1b=mine[name][mykey], abs_difference=diff)
    ok = bool(fits.predictions_identical.all() and fits.support_flags_identical.all() and len(fits) == 4 and worst <= TOL)
    b.write_new(out / "GATE.json", dict(utc=b.now(), cohort=cohort, status="PASS" if ok else "FAIL", folds_compared=len(fits),
        folds_with_identical_predictions=int(fits.predictions_identical.sum()), cells_compared=int(fits.query_cells.sum()),
        prediction_mismatches_total=int(fits.prediction_mismatches.sum()),
        iterations_identical=bool((fits.iterations == fits.e2_iterations).all()),
        scaled_pc_features_identical_in_all_folds=bool(fits.scaled_pc_training_features_sha256_identical.all()),
        macro_recall=mine["macro_recall"]["estimate"], e2_macro_recall=stored["macro_recall"]["estimate"],
        endpoint_comparison=comparison, max_abs_endpoint_difference=worst, tolerance=TOL,
        code_sha256={n: b.sha(b.HERE / n) for n in ("e1b_gate.py", "e1b_common.py")},
        outputs={"gate_fits.tsv": b.sha(out / "gate_fits.tsv")}))
    print((out / "GATE.json").read_text())


if __name__ == "__main__":
    main(sys.argv[1])

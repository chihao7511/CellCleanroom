"""E1 reproduction gate for one cohort: the full-size logistic-regression donor-holdout fit of every
representation, refitted by the E1 worker, must equal the stored production fit.

PASS = every one of the 20 fits (5 representations x 4 folds) has identical predictions and support flags for
every held-out cell, AND the endpoints recomputed from the E1 predictions with the pinned scoring functions
equal the stored tables (absolute difference <= 1e-12) for every endpoint and encoder-minus-expression contrast.
Writes results/gate/<cohort>/{gate_fits.tsv, gate_endpoints.tsv, GATE.json}. Nothing is refitted or changed here.
Usage: e1_gate.py <cohort>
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
import e1_common as c
import e1_scoring as s

TOL = 1e-12


def stored_values(cohort, rep, label):
    """Stored donor-holdout fine-label endpoints (and contrast against expression) as flat dicts."""
    cfg = c.COHORTS[cohort]
    c.need(c.sha(cfg["stored_summary"]) == c.inputs()[cohort]["stored_summary_sha256"], "Stored summary changed")
    out = {}
    if cfg["stored_kind"] == "records":
        for r in c.read(cfg["stored_summary"]):
            if r["level"] == label and r["split"] == "donor" and r["stratum"] == "all" and r["method"] == rep \
                    and r["kind"] in ("endpoint", "method_minus_expression"):
                kind = "endpoint" if r["kind"] == "endpoint" else "minus_expression"
                for scope in ("all", "closed"):
                    v = r["values"][scope]
                    out[kind, scope, "pooled_accuracy"] = v["pooled_accuracy"]
                    out[kind, scope, "equal_donor_macro_recall"] = v["equal_donor_macro_recall"]
                    out[kind, scope, "macro_recall_low"] = v["low"]
                    out[kind, scope, "macro_recall_high"] = v["high"]
    else:
        t = pd.read_csv(cfg["stored_summary"], keep_default_na=False)
        t = t[(t.arm == rep) & (t.level == label) & (t.left_split == "donor") & (t.left_method == rep)]
        for kind, sel in (("endpoint", (t.kind == "endpoint") & (t.comparator == "model")),
                          ("minus_expression", t.kind == "encoder_minus_expression")):
            for r in t[sel].itertuples():
                scope, metric = r.metric.split("_", 1)
                if metric == "accuracy":
                    out[kind, scope, "pooled_accuracy"] = float(r.pooled_cell_point)
                    out[kind, scope, "equal_donor_accuracy"] = float(r.equal_donor_point)
                    out[kind, scope, "accuracy_low"] = float(r.donor_low)
                    out[kind, scope, "accuracy_high"] = float(r.donor_high)
                else:
                    out[kind, scope, "equal_donor_macro_recall"] = float(r.equal_donor_point)
                    out[kind, scope, "macro_recall_low"] = float(r.donor_low)
                    out[kind, scope, "macro_recall_high"] = float(r.donor_high)
    return out


def main(cohort):
    k = c.kernels()
    k.validate_environment()
    cfg = c.COHORTS[cohort]
    c.protocol_sha(cohort)
    out = c.owned(c.gate_dir(cohort))
    out.mkdir(parents=True, exist_ok=True)
    a = c.load_assignments(cohort)
    y = a[cfg["label"]].astype(str).to_numpy()
    ctx = s.Context(cohort, a)
    fits, frames, codes = [], {}, {}
    for rep in c.REPS:
        parts = []
        pred_codes, eligible = np.full(len(a), -1, dtype=np.int64), np.zeros(len(a), dtype=bool)
        for fold in c.FOLDS:
            query = a.donor_fold.to_numpy() == fold
            npz, marker = c.unit_paths(cohort, rep, fold, "lr__full__gate")
            m = c.read(marker)
            c.need(c.sha(npz) == m["npz_sha256"], "E1 gate fit changed")
            mine = np.load(npz)
            folder = cfg["stored_fit"](rep, fold)
            pinned = c.inputs()[cohort]["stored_fits"][rep][str(fold)]
            c.need(c.sha(folder / cfg["stored_predictions"]) == pinned["predictions_sha256"], "Stored predictions changed")
            ref = pd.read_csv(folder / cfg["stored_predictions"], keep_default_na=False)
            c.need(ref.cell_id.tolist() == a.loc[query, "cell_id"].tolist(), "Stored fold cell order differs from assignments")
            c.need(ref.true_label.astype(str).tolist() == y[query].tolist(), "Stored true labels differ from assignments")
            my_pred = np.array(ctx.universe)[mine["pred"]]
            ref_pred = ref.prediction.astype(str).to_numpy()
            p_mine = np.load(npz.with_name("lr__full__gate.params.npz"))
            p_ref = np.load(folder / "parameters.npz")
            complete, started = c.read(folder / "COMPLETE.json"), c.read(folder / "STARTED.json")
            same_shape = p_mine["coef"].shape == p_ref["coef"].shape
            row = dict(cohort=cohort, representation=rep, fold=fold, query_cells=int(query.sum()), train_cells=m["train_cells"],
                stored_train_cells=int(complete["train_cells"]),
                prediction_mismatches=int((my_pred != ref_pred).sum()), predictions_identical=bool((my_pred == ref_pred).all()),
                support_flags_identical=bool((mine["eligible"].astype(int) == ref.eligible.to_numpy().astype(int)).all()),
                classes_identical=bool(np.array_equal(p_mine["classes"], p_ref["classes"])),
                panel_identical=bool(np.array_equal(p_mine["panel"], p_ref["panel"])),
                scaler_mean_bitwise_identical=bool(p_mine["mean"].tobytes() == p_ref["mean"].tobytes()),
                coef_bitwise_identical=bool(same_shape and p_mine["coef"].tobytes() == p_ref["coef"].tobytes()),
                max_abs_coef_diff=float(np.abs(p_mine["coef"] - p_ref["coef"]).max()) if same_shape else float("nan"),
                iterations=m["iterations"], stored_iterations=int(complete["iterations"]), converged=m["converged"],
                stored_converged=bool(complete["converged"]), threads=m["threads"],
                scaled_training_features_sha256_identical=(m["training_features_sha256"] == started["training_features_sha256"])
                if "training_features_sha256" in started else "not_recorded_in_stored_fit",
                training_ids_sha256_identical=m["training_ids_sha256"] == started.get("training_ids_sha256"),
                stored_predictions_sha256=pinned["predictions_sha256"], e1_npz_sha256=m["npz_sha256"])
            fits.append(row)
            pred_codes[query], eligible[query] = mine["pred"], mine["eligible"]
        c.need((pred_codes >= 0).all(), "Incomplete out-of-fold predictions")
        codes[rep] = (pred_codes, eligible)
        frames[rep] = pd.DataFrame(dict(cell_id=a.cell_id, donor_id=a.donor_id, batch_id=a.donor_id, true_label=y,
                                        prediction=np.array(ctx.universe)[pred_codes], eligible=eligible.astype(int)))
    fits = pd.DataFrame(fits)
    fits.to_csv(out / "gate_fits.tsv", sep="\t", index=False)
    # endpoints from E1 predictions with the pinned production functions, against the stored tables
    endpoint = k.skin_statistics().endpoint
    rows = []
    for rep in c.REPS:
        stored = stored_values(cohort, rep, cfg["label"])
        mine = {}
        for kind, right in (("endpoint", None), ("minus_expression", None if rep == "expression" else frames["expression"])):
            if kind == "minus_expression" and right is None:
                continue
            v = endpoint(frames[rep], right, ctx.weights, ctx.donors)
            for scope in ("all", "closed"):
                mine[kind, scope, "pooled_accuracy"] = v[scope]["pooled_accuracy"]
                mine[kind, scope, "equal_donor_macro_recall"] = v[scope]["equal_donor_macro_recall"]
                mine[kind, scope, "macro_recall_low"] = v[scope]["low"]
                mine[kind, scope, "macro_recall_high"] = v[scope]["high"]
        # the E1 per-donor path (integer codes; used for all curves) must agree with the pinned endpoint function
        c.need(np.array_equal(codes[rep][1], codes["expression"][1]), "Support flags differ between representations")
        pd_rep = ctx.donor_scores(*codes[rep])
        pd_expr = ctx.donor_scores(*codes["expression"])
        for kind in ("endpoint", "minus_expression"):
            if kind == "minus_expression" and rep == "expression":
                continue
            for scope, col in (("all", "macro_all"), ("closed", "macro_closed")):
                values = pd_rep[col] if kind == "endpoint" else pd_rep[col] - pd_expr[col]
                est = ctx.summarize(values)
                for name, key in (("equal_donor_macro_recall", "estimate"), ("macro_recall_low", "low"), ("macro_recall_high", "high")):
                    c.need(abs(est[key] - mine[kind, scope, name]) <= TOL, "E1 per-donor path differs from pinned endpoint function")
            for scope, col in (("all", "acc_all"), ("closed", "acc_closed")):
                values = pd_rep[col] if kind == "endpoint" else pd_rep[col] - pd_expr[col]
                est = ctx.summarize(values)
                mine[kind, scope, "equal_donor_accuracy"] = est["estimate"]
                mine[kind, scope, "accuracy_low"], mine[kind, scope, "accuracy_high"] = est["low"], est["high"]
        expected = {key for key in stored if key[0] == "endpoint" or rep != "expression"}
        c.need(len(expected) >= (8 if rep == "expression" else 16), "Stored table rows missing for " + rep)
        for key in sorted(expected):
            rows.append(dict(cohort=cohort, representation=rep, kind=key[0], scope=key[1], quantity=key[2], stored=stored[key],
                             e1=mine[key], abs_difference=abs(stored[key] - mine[key]), agrees=bool(abs(stored[key] - mine[key]) <= TOL)))
    endpoints = pd.DataFrame(rows)
    endpoints.to_csv(out / "gate_endpoints.tsv", sep="\t", index=False, float_format="%.17g")
    ok_fits = bool(fits.predictions_identical.all() and fits.support_flags_identical.all() and len(fits) == 20)
    ok_end = bool(endpoints.agrees.all())
    c.write_new(out / "GATE.json", dict(utc=c.now(), cohort=cohort, status="PASS" if ok_fits and ok_end else "FAIL",
        fits_compared=len(fits), fits_with_identical_predictions=int(fits.predictions_identical.sum()),
        prediction_mismatches_total=int(fits.prediction_mismatches.sum()), cells_compared=int(fits.query_cells.sum()),
        fits_with_bitwise_identical_coefficients=int(fits.coef_bitwise_identical.sum()),
        max_abs_coef_diff=float(fits.max_abs_coef_diff.max()), iterations_identical=bool((fits.iterations == fits.stored_iterations).all()),
        endpoint_values_compared=len(endpoints), endpoint_values_agreeing=int(endpoints.agrees.sum()),
        max_abs_endpoint_difference=float(endpoints.abs_difference.max()), tolerance=TOL,
        threads=int(fits.threads.iloc[0]), stored_summary=str(cfg["stored_summary"]),
        code_sha256={n: c.sha(c.HERE / n) for n in ("e1_gate.py", "e1_scoring.py", "e1_common.py")},
        outputs={n: c.sha(out / n) for n in ("gate_fits.tsv", "gate_endpoints.tsv")}))
    print((out / "GATE.json").read_text())


if __name__ == "__main__":
    main(sys.argv[1])

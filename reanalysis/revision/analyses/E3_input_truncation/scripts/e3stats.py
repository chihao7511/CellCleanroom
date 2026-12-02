"""Out-of-fold assembly, per-donor endpoints and donor-resampling intervals for workstream E3
(copied from E2's e2stats.py, sha256 eabf0985...cb5d4; only the frame readers differ).

Scores come from the pinned `score`; intervals from the pinned `interval` (percentile 2.5 / 97.5 of the
donor-multinomial resamples that the stored analyses of each cohort used). No new statistic is defined here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c

DRAWS = 5000


def assignments(cohort):
    cfg = c.COHORTS[cohort]
    c.need(c.sha(c.REV / cfg["assignments"]) == cfg["assignments_sha256"], "Assignments changed")
    return pd.read_csv(c.REV / cfg["assignments"], keep_default_na=False)


def donor_weights(cohort, donors):
    """The same 5,000 donor-multinomial resamples as the stored analysis of the cohort."""
    cfg = c.COHORTS[cohort]["bootstrap"]
    c.need(list(donors) == sorted(set(donors)), "Donor order must be sorted/unique")
    if cfg["kind"] == "file":
        c.need(c.sha(c.REV / cfg["path"]) == cfg["sha256"], "Stored resampling weights changed")
        z = np.load(c.REV / cfg["path"], allow_pickle=False)
        c.need(z["donors"].tolist() == list(donors), "Stored resampling donors differ")
        w = z["donor_weights"]
    else:
        w = np.random.default_rng(cfg["seed"]).multinomial(len(donors), np.full(len(donors), 1 / len(donors)), size=DRAWS).astype(np.int16)
    c.need(w.shape == (DRAWS, len(donors)) and (w.sum(1) == len(donors)).all(), "Resampling weights shape")
    return w


def assemble(a, level, parts):
    """Four fold tables -> one out-of-fold frame in master order, with the checks of the stored scoring code."""
    frame = pd.concat(parts, ignore_index=True)
    c.need(frame.cell_id.is_unique and len(frame) == len(a) and set(frame.cell_id) == set(a.cell_id), "OOF coverage differs")
    frame = frame.set_index("cell_id").loc[a.cell_id].reset_index()
    c.need(frame.donor_id.tolist() == a.donor_id.tolist(), "OOF donors differ")
    c.need(frame.true_label.astype(str).tolist() == a[level].astype(str).tolist(), "OOF labels differ")
    frame["true_label"] = frame.true_label.astype(str)
    frame["prediction"] = frame.prediction.astype(str)
    for fold in range(4):
        query = a.donor_fold.to_numpy() == fold
        classes = set(a.loc[~query, level].astype(str))
        c.need(set(frame.loc[query, "prediction"]).issubset(classes), "Prediction outside training labels")
        c.need(frame.loc[query, "eligible"].tolist() == a.loc[query, level].astype(str).isin(classes).astype(int).tolist(), "Support not training-only")
    return frame[["cell_id", "donor_id", "true_label", "prediction", "eligible"]]


def _frame(a, level, folders):
    parts = []
    for folder in folders:
        record = c.read(folder / "COMPLETE.json")
        c.need(c.sha(folder / "predictions.csv.gz") == record["outputs"]["predictions.csv.gz"], "Prediction file changed: " + str(folder))
        parts.append(pd.read_csv(folder / "predictions.csv.gz", keep_default_na=False))
    return assemble(a, level, parts)


def own_frame(cohort, a, arm, config, level):
    """arm = 'none' or '<model>-<variant>'; config = 'P', 'P_anchor' or 'S'."""
    return _frame(a, level, [c.FITS / cohort / arm / config / f"fold{fold}" / level for fold in range(4)])


def e2_folder(cohort, spec, rep, fold, level):
    return c.E2REF / "results/fits" / cohort / "grid" / spec / f"fold{fold}" / rep / level


def e2_frame(cohort, a, spec, rep, level):
    """Stored E2 fits (read-only)."""
    return _frame(a, level, [e2_folder(cohort, spec, rep, fold, level) for fold in range(4)])


def stored_frame(cohort, a, level, pattern, **fmt):
    parts = [pd.read_csv(c.REV / pattern.format(level=level, fold=fold, **fmt), keep_default_na=False) for fold in range(4)]
    return assemble(a, level, [p[["cell_id", "donor_id", "true_label", "prediction", "eligible"]] for p in parts])


def donor_scores(frame, donors):
    """Per donor: all-query macro recall over the true labels observed in the donor, and accuracy."""
    score = c.core().score
    universe = sorted(frame.true_label.unique())
    valid = frame.eligible.to_numpy().astype(bool)
    donor = frame.donor_id.to_numpy()
    true, pred = frame.true_label.to_numpy(), frame.prediction.to_numpy()
    macro, acc = np.full(len(donors), np.nan), np.full(len(donors), np.nan)
    for i, d in enumerate(donors):
        m = donor == d
        s, _ = score(true[m], pred[m], valid[m], universe)
        macro[i], acc[i] = s["all_macro_recall"], s["all_accuracy"]
    c.need(np.isfinite(macro).all() and np.isfinite(acc).all(), "Donor without a defined score")
    return macro, acc


def interval(values, weights, donors):
    r = c.summary().interval(np.asarray(values, dtype=float), weights, donors)
    return r["low"], r["high"]


def estimate(values, weights, donors):
    low, high = interval(values, weights, donors)
    return float(np.mean(values)), low, high


def boot_means(matrix, weights):
    """matrix: donors x columns of per-donor values -> resampled equal-donor means (draws x columns)."""
    return (weights.astype(np.float64) @ matrix) / weights.sum(1, keepdims=True)
